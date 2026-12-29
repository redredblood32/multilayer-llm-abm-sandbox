"""Launch, command, inspect, retry, and reconcile durable Network runs."""

from __future__ import annotations

import copy
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

import psutil
from filelock import Timeout as FileLockTimeout

from pre_simulation.network_builder.runtime.execution_runtime import (
    safe_error,
    sanitize_llm_descriptor,
    active_network_scopes,
)
from pre_simulation.network_builder.runtime.progress_projection import terminal_snapshot
from pre_simulation.shared.contracts.agent_grounding_contract import (
    normalize_agent_grounding_manifest,
)
from pre_simulation.shared.project_manager import (
    PreSimulationProjectError,
    PreSimulationProjectStore,
)
from pre_simulation.shared.project_manager.models import sha256_path
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, read_json_object

from .models import (
    NetworkRunRequest,
    NetworkRunState,
    NetworkRunView,
    NetworkWorkerIdentity,
)
from .process_manager import (
    current_host_boot_time,
    launch_network_worker,
    network_worker_liveness,
)
from .result_codec import load_review_result
from .run_store import NetworkRunStore, utc_now_iso


_SECRET_KEY = re.compile(
    r"(?i)^(?:api[_-]?key|apikey|authorization|access[_-]?token|secret|password|bearer)$"
)
_SECRET_VALUE = re.compile(r"(?i)\bbearer\s+\S+|\bsk-[A-Za-z0-9_-]{8,}\b")


def _builder_dir(store: PreSimulationProjectStore, project_id: str) -> Path:
    return store.builder_paths(project_id, "network_builder").builder_dir


def _runtime_dir(store: PreSimulationProjectStore, project_id: str) -> Path:
    return _builder_dir(store, project_id) / "runtime"


def _run_dir(
    store: PreSimulationProjectStore, project_id: str, attempt_id: str
) -> Path:
    return _runtime_dir(store, project_id) / "runs" / str(attempt_id)


def _active_run_path(store: PreSimulationProjectStore, project_id: str) -> Path:
    return _runtime_dir(store, project_id) / "active_run.json"


def _assert_credential_free(value: Any, *, path: str = "request") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if _SECRET_KEY.search(str(key)):
                raise ValueError(f"Credential field is not allowed in {child_path}")
            _assert_credential_free(child, path=child_path)
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_credential_free(child, path=f"{path}[{index}]")
        return
    if isinstance(value, str) and _SECRET_VALUE.search(value):
        raise ValueError(f"Credential material is not allowed in {path}")


def _request_payload(
    request: NetworkRunRequest | Mapping[str, Any]
) -> dict[str, Any]:
    normalized = (
        request if isinstance(request, NetworkRunRequest) else NetworkRunRequest.from_dict(request)
    )
    payload = normalized.to_dict()
    payload["source_manifest"] = normalize_agent_grounding_manifest(
        payload["source_manifest"]
    )
    design = dict(payload["design"])
    if design.get("schema_version") != "pre_simulation_network_design.v2":
        raise ValueError("Unsupported Network design schema")
    for key in ("movement", "inter_layer_orders", "contract_assignments"):
        if not isinstance(design.get(key), Mapping):
            raise ValueError(f"Network design {key} must be an object")
    payload["design"] = design
    payload["llm_descriptor"] = sanitize_llm_descriptor(payload["llm_descriptor"])
    _assert_credential_free(payload)
    return payload


def _new_attempt_id() -> str:
    return f"network_attempt_{uuid4().hex}"


def read_active_network_run_id(
    project_store: PreSimulationProjectStore, project_id: str
) -> str | None:
    path = _active_run_path(project_store, project_id)
    if not path.is_file():
        return None
    try:
        payload = read_json_object(path)
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if payload.get("project_id") != str(project_id):
        return None
    attempt_id = str(payload.get("attempt_id") or "").strip()
    return attempt_id or None


def commit_network_export(
    project_store: PreSimulationProjectStore, project_id: str, *,
    request: NetworkRunRequest, publication: Mapping[str, Any], token: str,
) -> None:
    """Replace the active attempt pointer after a locked export-only publication."""
    payload = _request_payload(request)
    types = list(dict.fromkeys(agent["agent_type"] for agent in payload["source_manifest"]["agents"]))
    if any(active_network_scopes(payload["design"], types)):
        raise ValueError("Export-only publication cannot contain active network rules")
    lock = project_store.load_project(project_id).execution_lock or {}
    if lock.get("token") != token or lock.get("subsystem") != "network_builder":
        raise ValueError("Export-only publication requires the Network execution lock")
    atomic_write_json(_active_run_path(project_store, project_id), {
        "project_id": str(project_id), "attempt_id": None,
        "export_only_request": payload, "publication": dict(publication),
        "updated_at": utc_now_iso(),
    })


def read_network_export(
    project_store: PreSimulationProjectStore, project_id: str,
) -> dict[str, Any] | None:
    path = _active_run_path(project_store, project_id)
    if not path.is_file():
        return None
    payload = read_json_object(path)
    if payload.get("project_id") != str(project_id) or not payload.get("export_only_request"):
        return None
    publication = project_store.load_publication(project_id, "network_builder", required=False)
    if publication is None or publication.publication_fingerprint != dict(payload.get("publication") or {}).get("publication_fingerprint"):
        return None
    return payload


def _write_launch_failure_result(
    run_store: NetworkRunStore, state: NetworkRunState, error_text: str
) -> None:
    run_store.write_result(
        {
            "attempt_id": state.attempt_id,
            "project_id": state.project_id,
            "status": "failed",
            "publication": None,
            "error": {"type": "launch_failure", "message": error_text},
            "paths": {},
        }
    )


def _create_attempt(
    project_store: PreSimulationProjectStore,
    project_id: str,
    *,
    request_payload: dict[str, Any],
    retries_attempt_id: str | None,
) -> str:
    attempt_id = _new_attempt_id()
    worker_instance_id = str(uuid4())
    execution_token = str(uuid4())
    created_at = utc_now_iso()
    run_store = NetworkRunStore(_run_dir(project_store, project_id, attempt_id))
    input_payload = {
        "attempt_id": attempt_id,
        "project_id": str(project_id),
        "project_store_root": str(project_store.root_dir.resolve()),
        "worker_instance_id": worker_instance_id,
        "execution_token": execution_token,
        "request": copy.deepcopy(request_payload),
        "retries_attempt_id": retries_attempt_id,
        "created_at": created_at,
    }
    input_fingerprint = run_store.create_input(input_payload)
    run_store.create_state(
        NetworkRunState(
            attempt_id=attempt_id,
            project_id=str(project_id),
            worker_instance_id=worker_instance_id,
            input_fingerprint=input_fingerprint,
            revision=0,
            status="queued",
            phase="launching",
            created_at=created_at,
            updated_at=created_at,
            retries_attempt_id=retries_attempt_id,
        )
    )
    acquired = False
    try:
        # Keep the stable project input files as a readable copy of the frozen request.
        project_store.write_input_json(
            project_id,
            "network_builder",
            "source_manifest.json",
            request_payload["source_manifest"],
        )
        project_store.write_input_json(
            project_id,
            "network_builder",
            "network_design.json",
            request_payload["design"],
        )
        project_store.acquire_execution(
            project_id,
            "network_builder",
            owner="headless",
            run_id=attempt_id,
            worker_instance_id=worker_instance_id,
            token=execution_token,
            input_fingerprint=input_fingerprint,
        )
        acquired = True
        atomic_write_json(
            _active_run_path(project_store, project_id),
            {
                "project_id": str(project_id),
                "attempt_id": attempt_id,
                "worker_instance_id": worker_instance_id,
                "updated_at": utc_now_iso(),
            },
        )
        process = launch_network_worker(
            run_dir=run_store.run_dir,
            cwd=Path(__file__).resolve().parents[3],
            log_path=run_store.worker_log_path,
        )
        process_info = psutil.Process(process.pid)
        identity = NetworkWorkerIdentity(
            attempt_id=attempt_id,
            worker_instance_id=worker_instance_id,
            pid=process.pid,
            process_create_time=float(process_info.create_time()),
            host_boot_time=current_host_boot_time(),
        )
        run_store.attach_identity(identity)
        project_store.attach_worker(
            project_id,
            token=execution_token,
            run_id=attempt_id,
            worker_instance_id=worker_instance_id,
            pid=identity.pid,
            process_create_time=identity.process_create_time,
            host_boot_time=identity.host_boot_time,
        )
        return attempt_id
    except Exception as exc:
        error_text = safe_error(exc)
        try:
            state = run_store.read_state()
            if state.is_terminal:
                # A very small build may finish and release its project lock
                # before the launcher performs its redundant identity attach.
                return attempt_id
            if not state.is_terminal:
                _write_launch_failure_result(run_store, state, error_text)
                run_store.update_state(
                    status="failed",
                    phase="launching",
                    error={"type": "launch_failure", "message": error_text},
                )
        except Exception:
            pass
        if acquired:
            try:
                project_store.release_execution(
                    project_id,
                    execution_token,
                    run_id=attempt_id,
                    worker_instance_id=worker_instance_id,
                    status="failed",
                    phase="launching",
                    last_error=error_text,
                    resumable=False,
                )
            except Exception:
                pass
        raise RuntimeError(f"Could not start Network worker: {error_text}") from exc


def start_network_run(
    project_store: PreSimulationProjectStore,
    project_id: str,
    request: NetworkRunRequest | Mapping[str, Any],
) -> str:
    return _create_attempt(
        project_store,
        project_id,
        request_payload=_request_payload(request),
        retries_attempt_id=None,
    )


def retry_network_run(
    project_store: PreSimulationProjectStore,
    project_id: str,
    attempt_id: str,
) -> str:
    prior_store = NetworkRunStore(_run_dir(project_store, project_id, attempt_id))
    prior = reconcile_network_run(project_store, project_id, attempt_id)
    if prior.status not in {"failed", "cancelled"}:
        raise RuntimeError("Only a failed or cancelled Network attempt can be retried")
    prior_input = prior_store.read_input(expected_fingerprint=prior.input_fingerprint)
    return _create_attempt(
        project_store,
        project_id,
        request_payload=copy.deepcopy(dict(prior_input["request"])),
        retries_attempt_id=prior.attempt_id,
    )


def _release_matching_lock(
    project_store: PreSimulationProjectStore,
    project_id: str,
    state: NetworkRunState,
    *,
    status: str,
    phase: str,
    error: str | None,
    publication_fingerprint: str | None = None,
) -> None:
    try:
        payload = NetworkRunStore(
            _run_dir(project_store, project_id, state.attempt_id)
        ).read_input(expected_fingerprint=state.input_fingerprint)
        project_store.release_execution(
            project_id,
            str(payload["execution_token"]),
            run_id=state.attempt_id,
            worker_instance_id=state.worker_instance_id,
            status=status,
            phase=phase,
            last_error=error,
            resumable=False,
            publication_fingerprint=publication_fingerprint,
        )
    except (OSError, TypeError, ValueError, PreSimulationProjectError):
        pass


def _published_attempt_result(
    project_store: PreSimulationProjectStore,
    project_id: str,
    state: NetworkRunState,
    run_store: NetworkRunStore,
) -> dict[str, Any] | None:
    if not run_store.package_manifest_path.is_file():
        return None
    try:
        package = read_json_object(run_store.package_manifest_path)
        if (
            package.get("attempt_id") != state.attempt_id
            or package.get("worker_instance_id") != state.worker_instance_id
            or package.get("input_fingerprint") != state.input_fingerprint
        ):
            return None
        publication = project_store.load_publication(
            project_id,
            "network_builder",
            required=False,
            validate_artifacts=True,
        )
        if publication is None:
            return None
        execution = dict((publication.source or {}).get("execution") or {})
        if execution != {
            "attempt_id": state.attempt_id,
            "worker_instance_id": state.worker_instance_id,
            "input_fingerprint": state.input_fingerprint,
        }:
            return None
        return {
            "attempt_id": state.attempt_id,
            "project_id": state.project_id,
            "status": "completed",
            "publication": {
                "revision": publication.revision,
                "publication_fingerprint": publication.publication_fingerprint,
                "unified_network_json": str(
                    project_store.publication_artifact_path(
                        project_id, "network_builder", "unified_network"
                    )
                ),
            },
            "error": None,
            "paths": {
                "package_manifest": str(run_store.package_manifest_path),
                "review_result": str(run_store.review_result_path),
                "unified_network": str(run_store.unified_network_path),
                "run_report": str(run_store.run_report_path),
            },
            "reconciled_from_publication": True,
        }
    except (OSError, TypeError, ValueError, RuntimeError):
        return None


def reconcile_network_run(
    project_store: PreSimulationProjectStore,
    project_id: str,
    attempt_id: str,
) -> NetworkRunState:
    run_store = NetworkRunStore(_run_dir(project_store, project_id, attempt_id))
    state = run_store.read_state()
    if state.project_id != str(project_id) or state.attempt_id != str(attempt_id):
        raise ValueError("Network attempt identity mismatch")
    if state.is_terminal:
        return state
    if state.worker_identity is None:
        created = datetime.fromisoformat(state.created_at)
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        if (datetime.now(timezone.utc) - created).total_seconds() < 30.0:
            return state
        liveness_reason = "worker_identity_missing"
    else:
        liveness = network_worker_liveness(state.worker_identity, run_dir=run_store.run_dir)
        if liveness.status in {"alive", "unknown"}:
            return state
        liveness_reason = liveness.reason
    try:
        with run_store.finalize_lock(timeout=1.0):
            state = run_store.read_state()
            if state.is_terminal:
                return state
            if state.worker_identity is not None:
                second = network_worker_liveness(
                    state.worker_identity, run_dir=run_store.run_dir
                )
                if second.status in {"alive", "unknown"}:
                    return state
                liveness_reason = second.reason
            published = _published_attempt_result(
                project_store, project_id, state, run_store
            )
            if published is not None:
                run_store.write_result(published)
                publication = dict(published["publication"])
                completed = run_store.update_state(
                    status="completed",
                    phase="published",
                    latest_snapshot=terminal_snapshot(
                        state.latest_snapshot,
                        state="success",
                        label="Network build complete",
                        description="The committed network publication was recovered after worker exit.",
                    ),
                    error=None,
                    publication=publication,
                    package_manifest=read_json_object(run_store.package_manifest_path),
                )
                _release_matching_lock(
                    project_store,
                    project_id,
                    completed,
                    status="completed",
                    phase="published",
                    error=None,
                    publication_fingerprint=str(publication["publication_fingerprint"]),
                )
                return completed
            error_text = f"Verified Network worker death: {liveness_reason}"
            error_payload = {
                "type": "worker_death",
                "message": error_text,
                "reason": liveness_reason,
            }
            if not run_store.result_path.is_file():
                run_store.write_result(
                    {
                        "attempt_id": state.attempt_id,
                        "project_id": state.project_id,
                        "status": "failed",
                        "publication": None,
                        "error": error_payload,
                        "paths": {},
                    }
                )
            failed = run_store.update_state(
                status="failed",
                phase=state.phase,
                latest_snapshot=terminal_snapshot(
                    state.latest_snapshot,
                    state="error",
                    label="Network build stopped",
                    description="The detached worker exited before completing the build.",
                ),
                error=error_payload,
            )
            _release_matching_lock(
                project_store,
                project_id,
                failed,
                status="failed",
                phase=failed.phase,
                error=error_text,
            )
            return failed
    except FileLockTimeout:
        return run_store.read_state()


def read_network_run_view(
    project_store: PreSimulationProjectStore,
    project_id: str,
    attempt_id: str,
    after_sequence: int = 0,
) -> NetworkRunView:
    state = reconcile_network_run(project_store, project_id, attempt_id)
    run_store = NetworkRunStore(_run_dir(project_store, project_id, attempt_id))
    input_payload = run_store.read_input(expected_fingerprint=state.input_fingerprint)
    result = read_json_object(run_store.result_path) if run_store.result_path.is_file() else None
    heartbeat = read_json_object(run_store.heartbeat_path) if run_store.heartbeat_path.is_file() else None
    if state.is_terminal:
        health, health_reason = state.status, state.phase
    elif state.worker_identity is None:
        health, health_reason = "starting", "worker_identity_pending"
    else:
        liveness = network_worker_liveness(state.worker_identity, run_dir=run_store.run_dir)
        health, health_reason = liveness.status, liveness.reason
        if heartbeat is not None and liveness.status == "alive":
            try:
                heartbeat_at = datetime.fromisoformat(str(heartbeat["heartbeat_at"]))
                if heartbeat_at.tzinfo is None:
                    heartbeat_at = heartbeat_at.replace(tzinfo=timezone.utc)
                if (datetime.now(timezone.utc) - heartbeat_at).total_seconds() > 8.0:
                    health_reason = "heartbeat_stale_process_verified"
            except (KeyError, TypeError, ValueError):
                health_reason = "heartbeat_invalid_process_verified"
    return NetworkRunView(
        state=state,
        input_payload=input_payload,
        progress=run_store.read_progress(after_sequence=after_sequence),
        result=result,
        heartbeat=heartbeat,
        health=health,
        health_reason=health_reason,
        cancel_submitted=run_store.cancel_path.is_file(),
    )


def request_network_cancel(
    project_store: PreSimulationProjectStore,
    project_id: str,
    attempt_id: str,
) -> bool:
    accepted = NetworkRunStore(
        _run_dir(project_store, project_id, attempt_id)
    ).request_cancel(attempt_id=attempt_id)
    if not accepted:
        raise RuntimeError(
            "Network cancellation is stale, already submitted, or publication has started"
        )
    return True


def load_network_review_result(
    project_store: PreSimulationProjectStore,
    project_id: str,
    attempt_id: str,
) -> dict[str, Any]:
    state = reconcile_network_run(project_store, project_id, attempt_id)
    if state.status != "completed":
        raise RuntimeError("Network review results are available only after completion")
    run_store = NetworkRunStore(_run_dir(project_store, project_id, attempt_id))
    package = read_json_object(run_store.package_manifest_path)
    reference = dict(dict(package.get("artifacts") or {}).get("review_result") or {})
    if reference.get("sha256") != sha256_path(run_store.review_result_path):
        raise RuntimeError("Network review result fingerprint mismatch")
    return load_review_result(run_store.review_result_path)


__all__ = [
    "load_network_review_result",
    "read_active_network_run_id",
    "read_network_run_view",
    "reconcile_network_run",
    "request_network_cancel",
    "retry_network_run",
    "start_network_run",
]
