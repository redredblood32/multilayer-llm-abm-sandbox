"""Launch, inspect, cancel, retry, and reconcile detached Simulation runs."""

from __future__ import annotations

import copy
import hashlib
import io
import os
import tempfile
import json
import re
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Mapping
from uuid import uuid4

import psutil
from filelock import FileLock, Timeout as FileLockTimeout
from simulation_engine.contracts.contract import (
    simulation_engine_run_report_path,
    simulation_engine_stage_paths,
)

from .backup_cleanup import PENDING, cleanup_completed
from .atomic_io import atomic_write_json, read_json_object, sha256_path
from .models import (
    CONTINUATION_HANDOFF_STATUSES,
    SimulationRunState,
    SimulationRunView,
    SimulationWorkerIdentity,
)
from .process_manager import (
    current_host_boot_time,
    current_host_id,
    launch_simulation_worker,
    simulation_worker_liveness,
)
from .progress import ensure_progress_snapshot, project_progress_phase
from .run_store import SimulationRunStore, SimulationRunStoreError, utc_now_iso
from .runner import restore_pre_attempt_output, safe_error, verify_success_output


DEFAULT_CHECKPOINT_FORMAT = 'chunked_v2'
_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9._-]+")
_SECRET_KEY = re.compile(
    r"(?i)^(?:api[_-]?key|apikey|authorization|credential|password|secret|"
    r"access[_-]?token|refresh[_-]?token|private[_-]?key|bearer)$"
)
_SECRET_VALUE = re.compile(
    r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}\b|\bsk-[A-Za-z0-9._-]{8,}\b"
)


def _safe_component(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text or text in {".", ".."} or _SAFE_COMPONENT.fullmatch(text) is None:
        raise ValueError(f"{label} is unsafe")
    return text


def _project_runtime(runtime_root: str | Path, project_id: str) -> Path:
    return (
        Path(runtime_root).resolve()
        / "simulation_headless"
        / _safe_component(project_id, "project_id")
        / "runtime"
    )


def _run_dir(runtime_root: str | Path, project_id: str, attempt_id: str) -> Path:
    return _project_runtime(runtime_root, project_id) / "runs" / _safe_component(
        attempt_id, "attempt_id"
    )


def simulation_response_preview_signature(
    runtime_root: str | Path, project_id: str, attempt_id: str,
) -> tuple[int, int, int] | None:
    """One stat call: unchanged signatures let pollers skip reading/parsing."""
    path = _run_dir(runtime_root, project_id, attempt_id) / "progress" / "response_preview.json"
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return (stat.st_ino, stat.st_mtime_ns, stat.st_size)


def read_simulation_response_preview(
    runtime_root: str | Path, project_id: str, attempt_id: str,
) -> dict[str, Any] | None:
    """Read only the bounded preview; never instantiate a store or acquire locks."""
    from .response_preview import SUPPORTED_SCHEMA_VERSIONS

    path = _run_dir(runtime_root, project_id, attempt_id) / "progress" / "response_preview.json"
    try:
        with path.open("rb") as handle:
            raw = handle.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise ValueError("Simulation response preview exceeds size limit")
        value = json.loads(raw)
    except FileNotFoundError:
        return None
    if (not isinstance(value, dict) or value.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS
            or value.get("project_id") != project_id or value.get("attempt_id") != attempt_id
            or not isinstance(value.get("entries"), list)
            or not isinstance(value.get("input_entries", []), list)):
        raise ValueError("Simulation response preview identity or schema mismatch")
    return value


def _active_path(runtime_root: str | Path, project_id: str) -> Path:
    return _project_runtime(runtime_root, project_id) / "active_run.json"


def _active_lock(runtime_root: str | Path, project_id: str) -> FileLock:
    path = _project_runtime(runtime_root, project_id) / "locks" / "active_run.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(path), timeout=30)


def _assert_credential_free(value: Any, *, path: str = "step_0_plan") -> None:
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            key = str(raw_key)
            normalized = key.casefold().replace("-", "_")
            if normalized != "api_key_status" and _SECRET_KEY.fullmatch(normalized):
                raise ValueError(f"Credential field is not allowed in {path}.{key}")
            _assert_credential_free(child, path=f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_credential_free(child, path=f"{path}[{index}]")
        return
    if isinstance(value, str) and _SECRET_VALUE.search(value):
        raise ValueError(f"Credential material is not allowed in {path}")


def _validated_step_0_plan(step_0_plan: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if not isinstance(step_0_plan, Mapping):
        raise TypeError("step_0_plan must be an object")
    try:
        detached = json.loads(
            json.dumps(step_0_plan, ensure_ascii=False, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise TypeError("step_0_plan must be JSON-compatible") from exc
    _assert_credential_free(detached)
    run_config = detached.get("run_config")
    if not isinstance(run_config, dict):
        raise ValueError("step_0_plan requires run_config")
    if "pathway_embeddings" in run_config:
        from simulation_engine.sub_agents.pathway_retrieval import normalize_pathway_embeddings
        run_config["pathway_embeddings"] = normalize_pathway_embeddings(run_config["pathway_embeddings"])
    run_id = _safe_component(run_config.get("run_id"), "run_id")
    return detached, run_id


def read_active_simulation_attempt_id(
    runtime_root: str | Path,
    project_id: str,
) -> str | None:
    path = _active_path(runtime_root, project_id)
    if not path.is_file():
        return None
    try:
        payload = read_json_object(path)
    except (
        OSError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
        SimulationRunStoreError,
    ):
        return None
    if payload.get("project_id") != str(project_id):
        return None
    try:
        return _safe_component(payload.get("attempt_id"), "attempt_id")
    except ValueError:
        return None


def _write_active(
    runtime_root: str | Path,
    *,
    project_id: str,
    run_id: str,
    attempt_id: str,
) -> None:
    atomic_write_json(
        _active_path(runtime_root, project_id),
        {
            "schema_version": "simulation_active_run.v1",
            "project_id": str(project_id),
            "run_id": run_id,
            "attempt_id": attempt_id,
            "updated_at": utc_now_iso(),
        },
    )


def _new_attempt_id() -> str:
    return f"simulation_attempt_{uuid4().hex}"


def _launch_failure(
    run_store: SimulationRunStore,
    *,
    message: str,
) -> None:
    state = run_store.read_state()
    error = {"type": "launch_failure", "message": message}
    if run_store.read_input().get("continuation"):
        run_store.record_progress("interrupted", state_changes={
            "status": "interrupted", "phase": "interrupted",
            "error": {**error, "message": "Worker launch failed; saved run can be continued. " + message},
        })
        return
    run_store.write_result(
        {
            "schema_version": "simulation_worker_result.v1",
            "attempt_id": state.attempt_id,
            "project_id": state.project_id,
            "run_id": state.run_id,
            "status": "failed",
            "input_fingerprint": state.input_fingerprint,
            "error": error,
            "output_manifest": None,
            "paths": {},
            "restoration": {"restored": False, "reason": "backend_not_started"},
        }
    )
    run_store.record_progress(
        "failed",
        state_changes={
            "status": "failed",
            "phase": "launch_failed",
            "finished_at": utc_now_iso(),
            "error": error,
        },
    )
    project_progress_phase(run_store, "failed")


def _continuation_environment(run_id: str, checkpoint_format: str = DEFAULT_CHECKPOINT_FORMAT, storage_root: str | Path | None = None) -> dict[str, Any]:
    """Resolve and prepare the durable store for a new resumable lineage.

    The store requires local, non-synchronized storage.
    ``SIMULATION_CONTINUATION_STORE_ROOT`` overrides the default
    LLM-ABM runtime folder for this account. The same location
    policy applies either way.
    """
    import os

    from simulation_engine.continuation import (
        ContinuationStore,
        new_lineage_id,
        prepare_storage_root,
        store_path_for_root,
    )

    root = prepare_storage_root(storage_root if storage_root is not None else os.environ.get("SIMULATION_CONTINUATION_STORE_ROOT"))
    lineage_id = new_lineage_id()
    store_path = store_path_for_root(root, lineage_id)
    if store_path.exists():
        raise RuntimeError("Continuation store path collision")
    store = ContinuationStore(store_path, create=True, checkpoint_format=checkpoint_format)
    try:
        store.initialize_lineage(lineage_id, run_id)
        store.meta_set(PENDING, "1")
        store.set_manifest({'checkpoint_format':checkpoint_format})
    finally:
        store.close()
    return {"store_path": str(store_path), "lineage_id": lineage_id, "storage_root": str(root),
            "cleanup_after_publish": True}


def _create_attempt(
    runtime_root: str | Path,
    repo_root: str | Path,
    project_id: str,
    *,
    step_0_plan: dict[str, Any],
    run_id: str,
    retries_attempt_id: str | None,
    operation: str = "simulate",
    source_attempt_id: str | None = None,
    design_artifact_id: str | None = None,
    continuation: dict[str, Any] | None = None,
    before_launch: Callable[[str], None] | None = None,
) -> str:
    attempt_id = _new_attempt_id()
    worker_instance_id = str(uuid4())
    created_at = utc_now_iso()
    run_store = SimulationRunStore(_run_dir(runtime_root, project_id, attempt_id))
    input_payload = {
        "schema_version": "simulation_worker_input.v1",
        "attempt_id": attempt_id,
        "project_id": str(project_id),
        "run_id": run_id,
        "worker_instance_id": worker_instance_id,
        "repo_root": str(Path(repo_root).resolve()),
        "runtime_root": str(Path(runtime_root).resolve()),
        "retries_attempt_id": retries_attempt_id,
        "created_at": created_at,
        "step_0_plan": copy.deepcopy(step_0_plan),
        "output_layout": "attempt.v1",
        "operation": operation,
        "source_attempt_id": source_attempt_id,
    }
    if continuation is not None:
        input_payload["continuation"] = dict(continuation)
    if design_artifact_id is not None:
        input_payload["design_artifact_id"] = _safe_component(
            design_artifact_id, "design_artifact_id",
        )
    input_fingerprint = run_store.create_input(input_payload)
    run_store.create_state(
        SimulationRunState(
            attempt_id=attempt_id,
            project_id=str(project_id),
            run_id=run_id,
            worker_instance_id=worker_instance_id,
            input_fingerprint=input_fingerprint,
            revision=0,
            status="queued",
            phase="launching",
            committed_sequence=0,
            created_at=created_at,
            updated_at=created_at,
            retries_attempt_id=retries_attempt_id,
        )
    )
    if (continuation or {}).get("cleanup_after_publish") or operation == "finalize_only":
        atomic_write_json(run_store.control_dir / PENDING, {"attempt_id": attempt_id})
    ensure_progress_snapshot(run_store)
    if operation == "finalize_only":
        project_progress_phase(run_store, "verifying_output")
    if continuation is not None:
        # Launch intent is persisted before spawn; a worker whose intent was
        # superseded exits before any scientific work.
        from simulation_engine.continuation import ContinuationStore

        intent_store = ContinuationStore(
            Path(str(continuation["store_path"])), create=False
        )
        try:
            intent_store.record_control(
                "launch_intent",
                {
                    "worker_instance_id": worker_instance_id,
                    "attempt_id": attempt_id,
                    "run_id": run_id,
                    "created_at": created_at,
                },
                admin=True,
            )
        finally:
            intent_store.close()
    _write_active(
        runtime_root,
        project_id=str(project_id),
        run_id=run_id,
        attempt_id=attempt_id,
    )
    if before_launch is not None:
        before_launch(attempt_id)
    try:
        process = launch_simulation_worker(
            run_dir=run_store.run_dir,
            repo_root=repo_root,
            log_path=run_store.worker_log_path,
        )
    except Exception as exc:
        _launch_failure(run_store, message=safe_error(exc))
        return attempt_id
    try:
        process_info = psutil.Process(process.pid)
        identity = SimulationWorkerIdentity(
            attempt_id=attempt_id,
            worker_instance_id=worker_instance_id,
            pid=process.pid,
            process_create_time=float(process_info.create_time()),
            host_boot_time=current_host_boot_time(),
        host_id=current_host_id(),
        )
        run_store.attach_worker_identity(identity)
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        # A fast worker can attach its own identity and even finish before the
        # launcher observes it. Reconciliation owns the eventual decision.
        pass
    return attempt_id


def start_simulation_run(
    runtime_root: str | Path,
    repo_root: str | Path,
    project_id: str,
    step_0_plan: Mapping[str, Any],
    *,
    save_design_artifact: Callable[[], str] | None = None,
    continuation_storage_root: str | Path | None = None,
    watcher_enabled: bool = False,
) -> str:
    """Optionally commit the UI's frozen design before creating or launching a run.

    The callback executes only after the active-run check, under the project
    launch lock. A save failure propagates without creating an attempt. Existing
    non-UI callers may omit it; computation and finalization never call it.
    """
    detached, run_id = _validated_step_0_plan(step_0_plan)
    from simulation_engine.sub_agents.decomposition_v2 import VERSION
    detached["run_config"]["decomposition_contract_version"] = VERSION
    continuation = None
    run_config = detached.get("run_config")
    project_id = _safe_component(project_id, "project_id")
    active = read_active_simulation_attempt_id(runtime_root, project_id)
    if active:
        reconcile_simulation_run(runtime_root, repo_root, project_id, active)
    with _active_lock(runtime_root, project_id):
        active = read_active_simulation_attempt_id(runtime_root, project_id)
        if active:
            active_state = SimulationRunStore(
                _run_dir(runtime_root, project_id, active)
            ).read_state()
            if not active_state.is_terminal:
                raise RuntimeError("A Simulation run is already active for this project")
        if isinstance(run_config, dict) and run_config.get("continuation_enabled"):
            checkpoint_format = run_config.setdefault('checkpoint_format', DEFAULT_CHECKPOINT_FORMAT)
            continuation = _continuation_environment(run_id, checkpoint_format=checkpoint_format,
                                                   storage_root=continuation_storage_root)
        artifact_reference = {}
        if save_design_artifact is not None:
            artifact_reference["design_artifact_id"] = _safe_component(
                save_design_artifact(), "design_artifact_id",
            )
        if continuation is not None:
            artifact_reference["continuation"] = continuation
        attempt_id = _create_attempt(
            runtime_root,
            repo_root,
            project_id,
            step_0_plan=detached,
            run_id=run_id,
            retries_attempt_id=None,
            **artifact_reference,
        )

    if watcher_enabled and continuation is not None:
        from .watcher import set_watcher_enabled
        try:
            set_watcher_enabled(runtime_root, project_id, attempt_id, True)
        except Exception:
            # Simulation launch already succeeded; watcher startup cannot cancel it.
            import logging
            logging.getLogger(__name__).exception('Watcher startup failed for %s', attempt_id)
    return attempt_id


def _result_matches_state(result: Mapping[str, Any], state: SimulationRunState) -> bool:
    return (
        result.get("schema_version") == "simulation_worker_result.v1"
        and result.get("attempt_id") == state.attempt_id
        and result.get("project_id") == state.project_id
        and result.get("run_id") == state.run_id
        and result.get("input_fingerprint") == state.input_fingerprint
        and result.get("status") in {"completed", "failed", "cancelled"}
    )


def _commit_reconciled_terminal(
    run_store: SimulationRunStore,
    *,
    status: str,
    error: dict[str, Any] | None,
    output_manifest: dict[str, Any] | None,
) -> SimulationRunState:
    state = run_store.read_state()
    if state.is_terminal:
        return state
    terminal_state = run_store.record_progress(
        status,
        state_changes={
            "status": status,
            "phase": status,
            "finished_at": utc_now_iso(),
            "error": error,
            "output_manifest": output_manifest,
        },
    )[0]
    project_progress_phase(run_store, status)
    if status == "completed":
        cleanup_completed(run_store)
    return terminal_state


def reconcile_simulation_run(
    runtime_root: str | Path,
    repo_root: str | Path,
    project_id: str,
    attempt_id: str,
) -> SimulationRunState:
    run_store = SimulationRunStore(_run_dir(runtime_root, project_id, attempt_id))
    state = run_store.read_state()
    if state.project_id != str(project_id) or state.attempt_id != str(attempt_id):
        raise ValueError("Simulation attempt identity mismatch")
    if state.status == "completed":
        cleanup_completed(run_store, runtime_root=runtime_root)
        return state
    if state.is_terminal or state.status in CONTINUATION_HANDOFF_STATUSES:
        return state
    if state.worker_identity is None:
        created = datetime.fromisoformat(state.created_at)
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        if (datetime.now(timezone.utc) - created).total_seconds() < 30:
            return state
        death_reason = "worker_identity_missing"
    else:
        liveness = simulation_worker_liveness(
            state.worker_identity,
            run_dir=run_store.run_dir,
        )
        if liveness.status in {"alive", "unknown"}:
            return state
        death_reason = liveness.reason
    try:
        with run_store.finalize_lock(timeout=1):
            state = run_store.read_state()
            if state.is_terminal:
                return state
            if state.worker_identity is not None:
                second = simulation_worker_liveness(
                    state.worker_identity,
                    run_dir=run_store.run_dir,
                )
                if second.status in {"alive", "unknown"}:
                    return state
                death_reason = second.reason
            domain_lock_path = (
                Path(runtime_root).resolve()
                / "simulation_headless"
                / "domain_locks"
                / f"{state.run_id}.lock"
            )
            domain_lock_path.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(domain_lock_path), timeout=1):
                if run_store.result_path.is_file():
                    result = read_json_object(run_store.result_path)
                    if _result_matches_state(result, state):
                        return _commit_reconciled_terminal(
                            run_store,
                            status=str(result["status"]),
                            error=(dict(result["error"]) if isinstance(result.get("error"), dict) else None),
                            output_manifest=(
                                dict(result["output_manifest"])
                                if isinstance(result.get("output_manifest"), dict)
                                else None
                            ),
                        )
                input_payload = run_store.read_input(
                    expected_fingerprint=state.input_fingerprint
                )
                step_0_plan = input_payload["step_0_plan"]
                cancelled = run_store.cancellation_requested()
                if input_payload.get("continuation") and not cancelled:
                    # Resumable run with verified worker death. Retained
                    # finalization evidence still wins (zero provider calls
                    # to publish); otherwise preserve the durable store and
                    # surface continuation availability as Interrupted.
                    from .output_store import recoverable

                    if not recoverable(run_store):
                        continuation_payload = dict(input_payload["continuation"])
                        error = {
                            "type": "interrupted",
                            "message": "Interrupted — continuation available.",
                            "reason": death_reason,
                            "continuation": continuation_payload,
                        }
                        run_store.record_progress(
                            "interrupted",
                            state_changes={
                                "status": "interrupted",
                                "phase": "interrupted",
                                "error": error,
                            },
                        )
                        return run_store.read_state()
                if input_payload.get("output_layout") == "attempt.v1":
                    from .runner import finalize_retained_output, fail_retained_attempt
                    try:
                        if cancelled:
                            raise RuntimeError("Simulation cancelled by the user.")
                        if input_payload.get("operation") == "finalize_only":
                            from .output_store import prepare_finalization
                            source_id = _safe_component(input_payload.get("source_attempt_id"), "source_attempt_id")
                            prepare_finalization(run_store, SimulationRunStore(run_store.run_dir.parent / source_id))
                        finalize_retained_output(run_store, Path(repo_root))
                        cleanup_completed(run_store)
                    except Exception as exc:
                        from .output_store import restore_publication_gap
                        try:
                            restore_publication_gap(run_store, Path(repo_root))
                        except Exception:
                            pass
                        fail_retained_attempt(run_store, exc)
                    return run_store.read_state()
                if not cancelled:
                    try:
                        output_manifest = verify_success_output(
                            repo_root=repo_root,
                            step_0_plan=step_0_plan,
                        )
                    except Exception:
                        output_manifest = None
                    if output_manifest is not None:
                        result = {
                            "schema_version": "simulation_worker_result.v1",
                            "attempt_id": state.attempt_id,
                            "project_id": state.project_id,
                            "run_id": state.run_id,
                            "status": "completed",
                            "input_fingerprint": state.input_fingerprint,
                            "error": None,
                            "output_manifest": output_manifest,
                            "paths": dict(output_manifest.get("paths") or {}),
                            "restoration": None,
                        }
                        run_store.write_result(result)
                        return _commit_reconciled_terminal(
                            run_store,
                            status="completed",
                            error=None,
                            output_manifest=output_manifest,
                        )
                restoration = restore_pre_attempt_output(
                    run_store,
                    repo_root=repo_root,
                    run_id=state.run_id,
                )
                status = "cancelled" if cancelled else "failed"
                error = {
                    "type": status if cancelled else "worker_death",
                    "message": (
                        "Simulation cancelled by the user."
                        if cancelled
                        else f"Verified Simulation worker death: {death_reason}"
                    ),
                    "reason": death_reason,
                }
                run_store.write_result(
                    {
                        "schema_version": "simulation_worker_result.v1",
                        "attempt_id": state.attempt_id,
                        "project_id": state.project_id,
                        "run_id": state.run_id,
                        "status": status,
                        "input_fingerprint": state.input_fingerprint,
                        "error": error,
                        "output_manifest": None,
                        "paths": {},
                        "restoration": restoration,
                    }
                )
                return _commit_reconciled_terminal(
                    run_store,
                    status=status,
                    error=error,
                    output_manifest=None,
                )
    except FileLockTimeout:
        return run_store.read_state()


def read_simulation_run_view(
    runtime_root: str | Path,
    project_id: str,
    attempt_id: str,
    after_sequence: int = 0,
) -> SimulationRunView:
    run_store = SimulationRunStore(_run_dir(runtime_root, project_id, attempt_id))
    state_before_reconcile = run_store.read_state()
    input_payload = run_store.read_input(
        expected_fingerprint=state_before_reconcile.input_fingerprint
    )
    repo_root = Path(str(input_payload.get("repo_root") or "")).resolve()
    state = reconcile_simulation_run(
        runtime_root,
        repo_root,
        project_id,
        attempt_id,
    )
    result = read_json_object(run_store.result_path) if run_store.result_path.is_file() else None
    # Finished and handed-off attempts have no running worker to monitor.
    # Their old heartbeat may be a cloud-only file whose read blocks on sync.
    heartbeat = None
    if state.is_terminal:
        health, reason = state.status, state.phase
    elif state.status in CONTINUATION_HANDOFF_STATUSES:
        # Committed handoff: the durable state — not a liveness probe — is
        # the authority for what the UI shows.
        health, reason = state.status, state.phase
    elif state.worker_identity is None:
        health, reason = "starting", "worker_identity_pending"
    else:
        if run_store.heartbeat_path.is_file():
            heartbeat = read_json_object(run_store.heartbeat_path)
        liveness = simulation_worker_liveness(
            state.worker_identity,
            run_dir=run_store.run_dir,
        )
        health, reason = liveness.status, liveness.reason
        if heartbeat is not None and liveness.status == "alive":
            try:
                heartbeat_at = datetime.fromisoformat(str(heartbeat["heartbeat_at"]))
                if heartbeat_at.tzinfo is None:
                    heartbeat_at = heartbeat_at.replace(tzinfo=timezone.utc)
                if (datetime.now(timezone.utc) - heartbeat_at).total_seconds() > 8:
                    reason = "heartbeat_stale_process_verified"
            except (KeyError, TypeError, ValueError):
                reason = "heartbeat_invalid_process_verified"
    try:
        progress_snapshot = run_store.read_progress_snapshot()
    except (
        OSError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
        SimulationRunStoreError,
    ):
        progress_snapshot = None
    return SimulationRunView(
        state=state,
        progress=run_store.read_progress(after_sequence=after_sequence),
        progress_snapshot=progress_snapshot,
        result=result,
        heartbeat=heartbeat,
        health=health,
        health_reason=reason,
        cancel_submitted=run_store.cancel_path.is_file(),
        finalization_available=(state.status == "failed" and _finalization_source(run_store) is not None),
        report_available=bool(state.is_terminal and (state.output_manifest or {}).get("paths", {}).get("canonical_run_report")),
        operation=str(input_payload.get("operation", "simulate")),
        continuation=(
            dict(input_payload["continuation"])
            if isinstance(input_payload.get("continuation"), Mapping)
            else None
        ),
    )


def _operator_target_locked(runtime_root, project_id, attempt_id):
    store = SimulationRunStore(_run_dir(runtime_root, project_id, attempt_id))
    state = store.read_state()
    payload = store.read_input(expected_fingerprint=state.input_fingerprint)
    active = read_active_simulation_attempt_id(runtime_root, project_id)
    if active and active != attempt_id:
        from .watcher import _read
        control = _read(payload)
        if (not control or attempt_id not in control['reservations']
                or (state.error or {}).get('continued_to') != active):
            raise RuntimeError('This attempt already handed off; reopen the active attempt')
        child = SimulationRunStore(_run_dir(runtime_root, project_id, active))
        child_state = child.read_state()
        child_payload = child.read_input(expected_fingerprint=child_state.input_fingerprint)
        if (child_state.run_id != state.run_id or
                child_payload.get('continuation') != payload.get('continuation')):
            raise RuntimeError('A different Simulation run is active; refresh the dashboard')
        store, payload = child, child_payload
    from .watcher import operator_hold_locked
    operator_hold_locked(payload)
    return store


def request_simulation_cancel(
    runtime_root: str | Path,
    project_id: str,
    attempt_id: str,
) -> bool:
    with _active_lock(runtime_root, project_id):
        store = _operator_target_locked(runtime_root, project_id, attempt_id)
        accepted = store.request_cancel(attempt_id=store.read_state().attempt_id)
        if not accepted:
            raise RuntimeError("Simulation cancellation is no longer available")
        project_progress_phase(store, "cancelling")
        return True


def retry_simulation_run(
    runtime_root: str | Path,
    repo_root: str | Path,
    project_id: str,
    prior_attempt_id: str,
    *,
    continuation_storage_root: str | Path | None = None,
    watcher_enabled: bool = False,
) -> str:
    prior = reconcile_simulation_run(
        runtime_root,
        repo_root,
        project_id,
        prior_attempt_id,
    )
    if prior.status not in {"failed", "cancelled"}:
        raise RuntimeError("Only failed or cancelled Simulation attempts can be retried")
    prior_store = SimulationRunStore(
        _run_dir(runtime_root, project_id, prior_attempt_id)
    )
    payload = prior_store.read_input(expected_fingerprint=prior.input_fingerprint)
    step_0_plan, run_id = _validated_step_0_plan(payload["step_0_plan"])
    with _active_lock(runtime_root, project_id):
        active = read_active_simulation_attempt_id(runtime_root, project_id)
        if active and active != prior_attempt_id:
            active_state = SimulationRunStore(
                _run_dir(runtime_root, project_id, active)
            ).read_state()
            if not active_state.is_terminal:
                raise RuntimeError("A Simulation run is already active for this project")
        attempt_id = _create_attempt(
            runtime_root,
            repo_root,
            project_id,
            step_0_plan=step_0_plan,
            run_id=run_id,
            retries_attempt_id=prior_attempt_id,
            # A plan with no recorded format predates the field and ran as full_v2.
            **({"continuation": _continuation_environment(
                run_id, checkpoint_format=step_0_plan.get('run_config',{}).get('checkpoint_format','full_v2'),
                storage_root=continuation_storage_root)}
               if payload.get("continuation") else {}),
            **({"design_artifact_id": payload["design_artifact_id"]}
               if payload.get("design_artifact_id") is not None else {}),
        )

    if watcher_enabled and payload.get('continuation'):
        from .watcher import set_watcher_enabled
        try:
            set_watcher_enabled(runtime_root, project_id, attempt_id, True)
        except Exception:
            import logging
            logging.getLogger(__name__).exception('Watcher startup failed for %s', attempt_id)
    return attempt_id


def _finalization_source(store: SimulationRunStore) -> SimulationRunStore | None:
    from .output_store import recoverable
    if recoverable(store):
        return store
    payload = store.read_input()
    if payload.get("operation") == "finalize_only":
        source_id = _safe_component(payload.get("source_attempt_id"), "source_attempt_id")
        path = store.run_dir.parent / source_id
        if path.is_dir() and not path.is_symlink() and path.resolve().parent == store.run_dir.parent:
            source = SimulationRunStore(path)
            if recoverable(source):
                return source
    return None


def request_simulation_pause(
    runtime_root: str | Path,
    project_id: str,
    attempt_id: str,
) -> bool:
    """Cooperative durable pause; the watcher cannot override operator intent."""
    with _active_lock(runtime_root, project_id):
        store = _operator_target_locked(runtime_root, project_id, attempt_id)
        accepted = store.request_pause(attempt_id=store.read_state().attempt_id)
        if not accepted:
            raise RuntimeError("Simulation pause is no longer available")
        return True


def _validated_continuation_store(payload: Mapping[str, Any]) -> Any:
    from simulation_engine.continuation import ContinuationStore

    continuation = payload.get("continuation")
    if not isinstance(continuation, Mapping) or not continuation.get("store_path"):
        raise RuntimeError("This attempt has no durable continuation store")
    store = ContinuationStore(Path(str(continuation["store_path"])), create=False)
    if str(continuation.get("lineage_id")) != store.lineage_id:
        store.close()
        raise RuntimeError("Continuation store lineage identity mismatch")
    return store


def _report_continuation_refusal(function: Callable[..., Any]) -> Callable[..., Any]:
    """Fail-closed stops derive from BaseException; hand callers a reportable error."""

    @wraps(function)
    def guarded(*args: Any, **kwargs: Any) -> Any:
        from simulation_engine.continuation.provider import (
            StateIntegrityError,
            UnsupportedRestoreContractError,
        )

        try:
            return function(*args, **kwargs)
        except (StateIntegrityError, UnsupportedRestoreContractError) as exc:
            raise RuntimeError(f"Continue refused: {exc}") from exc

    return guarded


@_report_continuation_refusal
def continue_simulation_run(
    runtime_root: str | Path,
    repo_root: str | Path,
    project_id: str,
    attempt_id: str,
    *,
    _watcher_generation: int | None = None,
) -> str:
    """Resume an interrupted/paused run as a linked continuation attempt.

    Verifies the saved state and configuration, acquires sole ownership
    (verified owner death + store session force-clear under the domain
    lock), hands the prior attempt off as terminal ``continued``, and
    launches one new worker against the same durable store. Repeated
    Continue clicks return the same linked attempt id.
    """
    prior = reconcile_simulation_run(runtime_root, repo_root, project_id, attempt_id)
    if prior.error and isinstance(prior.error.get("continued_to"), str):
        return str(prior.error["continued_to"])
    with _active_lock(runtime_root, project_id):
        prior_store = SimulationRunStore(_run_dir(runtime_root, project_id, attempt_id))
        prior = prior_store.read_state()
        if prior.error and isinstance(prior.error.get("continued_to"), str):
            return str(prior.error["continued_to"])
        if prior.status not in CONTINUATION_HANDOFF_STATUSES:
            raise RuntimeError("Only paused, waiting-provider, needs-attention or interrupted attempts can be continued")
        payload = prior_store.read_input(expected_fingerprint=prior.input_fingerprint)
        if _watcher_generation is not None:
            from .watcher import prepare_recovery_locked
            prepare_recovery_locked(payload, prior, _watcher_generation)
        if Path(payload["repo_root"]).resolve() != Path(repo_root).resolve():
            raise ValueError("Continuation repository differs from frozen input")
        active = read_active_simulation_attempt_id(runtime_root, project_id)
        # Recover a launch-before-link publication gap, including a fast child.
        fresh = None
        if active and active != attempt_id:
            active_store = SimulationRunStore(_run_dir(runtime_root, project_id, active))
            active_payload = active_store.read_input()
            if (active_payload.get("retries_attempt_id") == attempt_id
                    and active_payload.get("continuation") == payload.get("continuation")):
                fresh = active
            else:
                raise RuntimeError("A newer Simulation attempt exists; reopen it")
        domain = Path(runtime_root).resolve() / "simulation_headless" / "domain_locks"
        domain.mkdir(parents=True, exist_ok=True)
        # A live worker holds this for its full lifetime. Never clear an owner
        # outside this lock, and always verify the CURRENT session's identity.
        with FileLock(str(domain / f"{_safe_component(prior.run_id, 'run_id')}.lock"), timeout=1):
            with prior_store.finalize_lock(), prior_store.control_lock():
                prior = prior_store.read_state()
                if prior.cancellation_requested or prior.is_terminal:
                    if prior.error and prior.error.get("continued_to"):
                        return str(prior.error["continued_to"])
                    raise RuntimeError("This attempt was cancelled or finalized")
                def link_attempt(fresh_id):
                    prior_store._write_state_locked(prior, {
                        "status": "continued", "phase": "continued",
                        "error": {"type": "continued", "message": "Continued by a linked attempt.",
                                  "continued_to": fresh_id},
                    })
                if fresh is None:
                    continuation_store = _validated_continuation_store(payload)
                    try:
                        session = continuation_store.owner_session()
                        if session is not None:
                            try:
                                identity = SimulationWorkerIdentity.from_dict(session)
                                owner_dir = _run_dir(runtime_root, project_id, identity.attempt_id)
                            except (ValueError, TypeError, KeyError) as exc:
                                raise RuntimeError("Owner identity is incomplete; Continue is refused") from exc
                            verdict = simulation_worker_liveness(identity, run_dir=owner_dir)
                            if verdict.status != "dead":
                                raise RuntimeError("A worker may still be executing this run; Continue is refused")
                            continuation_store.clear_owner_session(
                                expected_session_id=str(session["session_id"]),
                                evidence={"reason": "verified_owner_death", "identity": identity.to_dict(),
                                          "death_reason": verdict.reason},
                            )
                        if (prior.status == "needs_attention" and prior.error
                                and prior.error.get("category") == "content_repair"):
                            from simulation_engine.continuation.content_recovery import grant_content_repair
                            grant_content_repair(continuation_store, prior.error.get("detail") or {},
                                                 actor=attempt_id)
                        if prior.status in {"paused", "interrupted"}:
                            # A real provider stop (waiting_provider) keeps its
                            # expired allowance until Retry unresolved operation.
                            from simulation_engine.continuation import InvocationLedger

                            InvocationLedger(
                                continuation_store, lineage_id=continuation_store.lineage_id
                            ).renew_allowance_after_stop(actor=attempt_id)
                    finally:
                        continuation_store.close()
                    fresh = _create_attempt(
                        runtime_root, repo_root, project_id,
                        step_0_plan=payload["step_0_plan"], run_id=prior.run_id,
                        retries_attempt_id=attempt_id, continuation=dict(payload["continuation"]),
                        before_launch=link_attempt,
                        **({"design_artifact_id": payload["design_artifact_id"]}
                           if payload.get("design_artifact_id") is not None else {}),
                    )
                else:
                    link_attempt(fresh)
                from .watcher import operator_hold_locked, recovered_locked
                if _watcher_generation is None:
                    operator_hold_locked(payload, clear=True)
                else:
                    recovered_locked(payload, attempt_id, fresh)
                return fresh


@_report_continuation_refusal
def retry_unresolved_operation(runtime_root: str | Path, project_id: str, attempt_id: str,
                               *, request_id: str, _watcher_generation: int | None = None) -> bool:
    with _active_lock(runtime_root, project_id):
        run = SimulationRunStore(_run_dir(runtime_root, project_id, attempt_id))
        state = run.read_state()
        if _watcher_generation is not None:
            from .watcher import prepare_recovery_locked
            payload = run.read_input(expected_fingerprint=state.input_fingerprint)
            prepare_recovery_locked(payload, state, _watcher_generation)
        domain = Path(runtime_root).resolve() / "simulation_headless" / "domain_locks"
        domain.mkdir(parents=True, exist_ok=True)
        with FileLock(str(domain / f"{_safe_component(state.run_id, 'run_id')}.lock"), timeout=1):
            return _retry_unresolved_operation_locked(runtime_root, project_id, attempt_id,
                                                      request_id=request_id)


def _retry_unresolved_operation_locked(
    runtime_root: str | Path,
    project_id: str,
    attempt_id: str,
    *,
    request_id: str,
) -> bool:
    """Grant one new bounded transport allowance for the unresolved call.

    Idempotent on ``request_id``; retains cumulative accounting and changes
    no scientific invocation identity. Requires the prior attempt to be in
    ``waiting_provider``.
    """
    request_id = _safe_component(request_id, "request_id")
    store = SimulationRunStore(_run_dir(runtime_root, project_id, attempt_id))
    state = store.read_state()
    if state.status != "waiting_provider":
        raise RuntimeError(
            "Only a waiting-for-provider Simulation attempt can grant a retry"
        )
    payload = store.read_input(expected_fingerprint=state.input_fingerprint)
    continuation_store = _validated_continuation_store(payload)
    try:
        from simulation_engine.continuation import InvocationLedger

        if continuation_store.owner_session() is not None:
            raise RuntimeError("Wait for the worker to release ownership before renewing")

        for record in continuation_store.control_records("retry_unresolved_request"):
            if str(record["payload"].get("request_id")) == request_id:
                return True  # Repeated clicks are idempotent on request id.
        suspensions = continuation_store.control_records("suspension")
        unresolved = None
        for record in reversed(suspensions):
            if record["payload"].get("invocation_id"):
                unresolved = str(record["payload"]["invocation_id"])
                break
        if unresolved is None:
            raise RuntimeError("No recorded unresolved operation is available")
        ledger = InvocationLedger(continuation_store, lineage_id=continuation_store.lineage_id)
        granted = ledger.grant_retry_allowance(unresolved, actor=request_id)
        continuation_store.record_control(
            "retry_unresolved_request",
            {"request_id": request_id, "invocation_id": unresolved, "granted": granted},
        )
        return granted
    finally:
        continuation_store.close()


def retry_simulation_finalization(
    runtime_root: str | Path,
    repo_root: str | Path,
    project_id: str,
    prior_attempt_id: str,
) -> str:
    """Launch a new finalizer for retained results, never a processor run."""
    prior = reconcile_simulation_run(runtime_root, repo_root, project_id, prior_attempt_id)
    if prior.status != "failed":
        raise RuntimeError("Only failed Simulation finalization can be retried")
    prior_store = SimulationRunStore(_run_dir(runtime_root, project_id, prior_attempt_id))
    source = _finalization_source(prior_store)
    if source is None:
        raise RuntimeError("No verified retained computation is available for finalization")
    payload = prior_store.read_input(expected_fingerprint=prior.input_fingerprint)
    if Path(payload["repo_root"]).resolve() != Path(repo_root).resolve():
        raise ValueError("Finalization repository differs from frozen input")
    with _active_lock(runtime_root, project_id):
        active = read_active_simulation_attempt_id(runtime_root, project_id)
        if active and active != prior_attempt_id:
            active_store = SimulationRunStore(_run_dir(runtime_root, project_id, active))
            active_payload = active_store.read_input()
            if (active_payload.get("operation") == "finalize_only"
                    and active_payload.get("retries_attempt_id") == prior_attempt_id):
                return active  # Repeated clicks return the same linked attempt.
            if not active_store.read_state().is_terminal:
                raise RuntimeError("A Simulation run is already active for this project")
            raise RuntimeError("A newer Simulation attempt exists; reopen its results")
        return _create_attempt(
            runtime_root, repo_root, project_id, step_0_plan=payload["step_0_plan"],
            run_id=prior.run_id, retries_attempt_id=prior_attempt_id,
            operation="finalize_only", source_attempt_id=source.read_state().attempt_id,
            **({"design_artifact_id": payload["design_artifact_id"]}
               if payload.get("design_artifact_id") is not None else {}),
        )


def _verified_artifact_transfer(
    runtime_root: str | Path, project_id: str, attempt_id: str, artifact: str, target=None,
) -> str:
    """Read only a fingerprinted terminal artifact at its derived expected path."""
    from simulation_engine.contracts.contract import (
        simulation_engine_reflection_signals_path, simulation_engine_reflection_signals_capture_path,
    )
    from .output_store import artifact_root
    store = SimulationRunStore(_run_dir(runtime_root, project_id, attempt_id))
    state = store.read_state()
    if state.project_id != project_id or state.attempt_id != attempt_id or not state.is_terminal:
        raise ValueError("Simulation artifact is not available for this attempt")
    payload = store.read_input(expected_fingerprint=state.input_fingerprint)
    result = read_json_object(store.result_path)
    if not _result_matches_state(result, state) or result.get("status") != state.status:
        raise ValueError("Simulation result identity is invalid")
    manifest = result.get("output_manifest")
    if not isinstance(manifest, dict) or manifest != state.output_manifest:
        raise ValueError("Verified output manifest is unavailable")
    root = artifact_root(store) if payload.get("output_layout") == "attempt.v1" else Path(payload["repo_root"])
    builders = {
        "canonical_run_report": simulation_engine_run_report_path,
        "canonical_reflection_signals": simulation_engine_reflection_signals_path,
        "reflection_capture": simulation_engine_reflection_signals_capture_path,
    }
    if artifact not in builders:
        raise ValueError("Unsupported Simulation artifact")
    path = builders[artifact](root, state.run_id)
    stage = simulation_engine_stage_paths(root, state.run_id).stage_dir
    if manifest.get("paths", {}).get(artifact) != str(path.resolve()):
        raise ValueError("Artifact is not a verified export")
    for parent in (root, root / "runtime_data", stage.parent):
        if parent.is_symlink():
            raise ValueError("Simulation artifact may not use symbolic links")
    relative = path.relative_to(stage).as_posix()
    entry = next((item for item in manifest.get("files", []) if item.get("path") == relative), None)
    if not entry:
        raise ValueError("Simulation artifact is missing from its manifest")
    candidates = [path]
    if payload.get("output_layout") != "attempt.v1":
        # A new publisher retains the old compatibility directory. Legacy
        # records remain immutable and can read their exact fingerprint there.
        candidates.extend(
            previous / relative
            for previous in sorted(stage.parent.glob(".simulation-previous-*"))
        )
    for candidate in candidates:
        if any(parent.is_symlink() for parent in (candidate.parent.parent, candidate.parent, candidate)):
            raise ValueError("Simulation artifact may not use symbolic links")
        if not candidate.is_file() or candidate.stat().st_size != entry.get("size"):
            continue
        digest = hashlib.sha256()
        total = 0
        if target is not None:
            target.seek(0)
            target.truncate()
        with candidate.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                total += len(chunk)
                if total > entry["size"]:
                    break
                digest.update(chunk)
                if target is not None:
                    target.write(chunk)
        if total == entry["size"] and digest.hexdigest() == entry["sha256"]:
            return path.name
    raise ValueError("Simulation artifact fingerprint mismatch")


def load_verified_simulation_artifact(runtime_root, project_id, attempt_id, artifact) -> tuple[str, bytes]:
    with io.BytesIO() as output:
        name = _verified_artifact_transfer(runtime_root, project_id, attempt_id, artifact, output)
        return name, output.getvalue()


def verify_simulation_report(runtime_root, project_id, attempt_id):
    _completed_simulation_report(runtime_root, project_id, attempt_id, verify_only=True)


def save_verified_artifact_to_downloads(runtime_root, project_id, attempt_id, artifact):
    """Expose a complete verified local copy, preserving any earlier download."""
    directory = Path.home() / "Downloads"
    directory.mkdir(exist_ok=True)
    output = tempfile.NamedTemporaryFile(dir=directory, prefix=".simulation-download-", delete=False)
    try:
        with output:
            name = _verified_artifact_transfer(runtime_root, project_id, attempt_id, artifact, output)
            output.flush()
            os.fsync(output.fileno())
        destination = directory / name
        index = 1
        while True:
            try:
                os.link(output.name, destination)
                return destination
            except FileExistsError:
                destination = directory / f"{Path(name).stem} ({index}){Path(name).suffix}"
                index += 1
    finally:
        Path(output.name).unlink(missing_ok=True)


def load_completed_simulation_report(
    runtime_root: str | Path,
    project_id: str,
    attempt_id: str,
) -> dict[str, Any]:
    return _completed_simulation_report(runtime_root, project_id, attempt_id, verify_only=False)


def _completed_simulation_report(runtime_root, project_id, attempt_id, *, verify_only):
    def verified_report():
        if verify_only:
            _verified_artifact_transfer(runtime_root, project_id, attempt_id, "canonical_run_report")
            return None
        return json.loads(load_verified_simulation_artifact(
            runtime_root, project_id, attempt_id, "canonical_run_report",
        )[1])

    run_store = SimulationRunStore(_run_dir(runtime_root, project_id, attempt_id))
    state = run_store.read_state()
    if state.status != "completed":
        raise RuntimeError("Simulation report is available only after completion")
    input_payload = run_store.read_input(
        expected_fingerprint=state.input_fingerprint
    )
    if input_payload.get("output_layout") == "attempt.v1":
        return verified_report()
    repo_root = Path(str(input_payload.get("repo_root") or "")).resolve()
    expected_report_path = simulation_engine_run_report_path(
        repo_root,
        state.run_id,
    )
    stage_dir = simulation_engine_stage_paths(repo_root, state.run_id).stage_dir
    expected_relative_path = expected_report_path.relative_to(stage_dir).as_posix()
    result = read_json_object(run_store.result_path)
    if not _result_matches_state(result, state):
        raise RuntimeError("Simulation result identity is invalid")
    manifest = result.get("output_manifest")
    if not isinstance(manifest, dict):
        raise RuntimeError("Simulation output manifest is missing")
    paths = manifest.get("paths")
    if not isinstance(paths, dict):
        raise RuntimeError("Simulation output paths are missing")
    report_path = Path(str(paths.get("canonical_run_report") or ""))
    expected_entry = next(
        (
            entry
            for entry in list(manifest.get("files") or [])
            if isinstance(entry, dict)
            and str(entry.get("path") or "") == expected_relative_path
        ),
        None,
    )
    path_chain = (
        repo_root / "runtime_data",
        stage_dir.parent,
        stage_dir,
        expected_report_path.parent,
        expected_report_path,
    )
    if (
        expected_entry is None
        or report_path != expected_report_path
        or report_path.resolve() != expected_report_path.resolve()
        or not report_path.is_file()
        or report_path.is_symlink()
        or any(path.exists() and path.is_symlink() for path in path_chain)
        or report_path.stat().st_size != int(expected_entry.get("size", -1))
        or sha256_path(report_path) != expected_entry.get("sha256")
    ):
        try:
            return verified_report()
        except (OSError, ValueError) as exc:
            raise RuntimeError("Simulation run-report fingerprint mismatch") from exc
    return None if verify_only else read_json_object(report_path)


__all__ = [
    "continue_simulation_run",
    "load_completed_simulation_report",
    "read_active_simulation_attempt_id",
    "read_simulation_run_view",
    "reconcile_simulation_run",
    "request_simulation_cancel",
    "request_simulation_pause",
    "retry_simulation_run",
    "retry_simulation_finalization",
    "retry_unresolved_operation",
    "load_verified_simulation_artifact",
    "verify_simulation_report",
    "save_verified_artifact_to_downloads",
    "start_simulation_run",
]
