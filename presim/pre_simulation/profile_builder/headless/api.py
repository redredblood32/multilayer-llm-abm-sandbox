"""Launch, command, view, and reconciliation API for Profile headless runs."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from filelock import Timeout as FileLockTimeout
from shared_json_io import load_json as load_stored_json

from pre_simulation.profile_builder.orchestration.order_scheduler import (
    create_profile_order_batch,
    new_batch_run_id,
    normalize_profile_orders,
)
from pre_simulation.profile_builder.storage.store import FileStore
from pre_simulation.shared.project_manager import (
    PreSimulationProjectError,
    PreSimulationProjectStore,
)
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, read_json_object
from pre_simulation.shared.worker_runtime.models import RunState
from pre_simulation.shared.worker_runtime.process_manager import (
    launch_detached_worker,
    worker_liveness,
)
from pre_simulation.shared.worker_runtime.run_store import INPUT_SCHEMA, RunStore, utc_now_iso

from .runner import RESULT_SCHEMA, safe_error


WORKER_MODULE = "pre_simulation.profile_builder.headless.worker"
ACTIVE_RUN_SCHEMA = "profile_headless_active_run.v1"
_SECRET_KEY = re.compile(
    r"(?i)(?:api[_-]?key|authorization|access[_-]?token|secret|password|bearer)"
)
_SECRET_VALUE = re.compile(r"(?i)\bbearer\s+\S+|\bsk-[A-Za-z0-9_-]{8,}\b")


@dataclass(frozen=True, slots=True)
class ProfileRunView:
    state: RunState
    input_payload: dict[str, Any]
    progress: dict[str, list[dict[str, Any]]]
    result: dict[str, Any] | None
    heartbeat: dict[str, Any] | None
    health: str
    health_reason: str
    cancel_submitted: bool
    decision_submitted: bool


def _builder_dir(project_store: PreSimulationProjectStore, project_id: str) -> Path:
    return project_store.builder_paths(project_id, "profile_builder").builder_dir


def _run_dir(
    project_store: PreSimulationProjectStore, project_id: str, run_id: str
) -> Path:
    return _builder_dir(project_store, project_id) / "runs" / str(run_id)


def _active_run_path(
    project_store: PreSimulationProjectStore, project_id: str
) -> Path:
    return _builder_dir(project_store, project_id) / "runtime" / "active_run.json"


def read_active_profile_run_id(
    project_store: PreSimulationProjectStore, project_id: str
) -> str | None:
    path = _active_run_path(project_store, project_id)
    if not path.is_file():
        return None
    try:
        payload = read_json_object(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if payload.get("schema_version") != ACTIVE_RUN_SCHEMA:
        return None
    run_id = str(payload.get("run_id") or "").strip()
    return run_id or None


def _normalize_descriptor(role: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"LLM descriptor {role!r} must be an object")
    provider = str(value.get("provider") or "").strip()
    model = str(value.get("model") or "").strip()
    if not provider or not model:
        raise ValueError(f"LLM descriptor {role!r} requires provider and model")
    request_kwargs = copy.deepcopy(dict(value.get("request_kwargs", {}) or {}))
    serialized = json.dumps(request_kwargs, ensure_ascii=False, allow_nan=False)
    def contains_secret_key(item: Any) -> bool:
        if isinstance(item, Mapping):
            return any(
                _SECRET_KEY.search(str(key)) or contains_secret_key(child)
                for key, child in item.items()
            )
        if isinstance(item, (list, tuple)):
            return any(contains_secret_key(child) for child in item)
        return False

    if contains_secret_key(request_kwargs):
        raise ValueError(f"LLM descriptor {role!r} contains a credential field")
    if _SECRET_VALUE.search(serialized):
        raise ValueError(f"LLM descriptor {role!r} contains credential material")
    return {
        "provider": provider,
        "model": model,
        "timeout": int(value.get("timeout", 120) or 120),
        "request_kwargs": request_kwargs,
        "concurrent_requests": int(value.get("concurrent_requests", 1) or 1),
    }


def _normalize_descriptors(value: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, Mapping):
        raise ValueError("LLM descriptors must be an object")
    roles = ("rule_designer", "viability", "builder")
    return {role: _normalize_descriptor(role, value.get(role)) for role in roles}


def _assert_credential_free(value: Any, *, path: str = "input") -> None:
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


def start_profile_run(
    project_store: PreSimulationProjectStore,
    project_id: str,
    orders: list[dict[str, Any]],
    llm_descriptors: dict[str, dict[str, Any]],
) -> str:
    normalized_orders = normalize_profile_orders(copy.deepcopy(orders))
    descriptors = _normalize_descriptors(llm_descriptors)
    _assert_credential_free(normalized_orders, path="orders")
    _assert_credential_free(descriptors, path="llm_descriptors")
    run_id = new_batch_run_id()
    worker_instance_id = str(uuid4())
    token = str(uuid4())
    file_store_root = FileStore().root_dir.resolve()
    created_at = utc_now_iso()
    run_store = RunStore(_run_dir(project_store, project_id, run_id))
    input_payload = {
        "schema_version": INPUT_SCHEMA,
        "project_id": str(project_id),
        "project_store_root": str(project_store.root_dir.resolve()),
        "run_id": run_id,
        "worker_instance_id": worker_instance_id,
        "execution_token": token,
        "file_store_root": str(file_store_root),
        "orders": normalized_orders,
        "llm_descriptors": descriptors,
        "created_at": created_at,
    }
    input_fingerprint = run_store.create_input(input_payload)
    run_store.create_state(
        RunState(
            run_id=run_id,
            project_id=str(project_id),
            worker_instance_id=worker_instance_id,
            input_fingerprint=input_fingerprint,
            revision=0,
            status="queued",
            phase="launching",
            created_at=created_at,
            updated_at=created_at,
        )
    )

    acquired = False
    try:
        project_store.acquire_execution(
            project_id,
            "profile_builder",
            owner="headless",
            run_id=run_id,
            worker_instance_id=worker_instance_id,
            token=token,
            input_fingerprint=input_fingerprint,
        )
        acquired = True
        batch = create_profile_order_batch(
            normalized_orders,
            descriptors,
            lambda _order, _batch_id, _child_id: None,
            batch_run_id=run_id,
        )
        definition = batch.definition_payload()
        project_store.write_input_json(
            project_id, "profile_builder", "order_batch.json", definition
        )
        FileStore(root_dir=file_store_root).save_profile_order_batch_definition(definition)
        active_path = _active_run_path(project_store, project_id)
        atomic_write_json(
            active_path,
            {
                "schema_version": ACTIVE_RUN_SCHEMA,
                "project_id": str(project_id),
                "run_id": run_id,
                "worker_instance_id": worker_instance_id,
                "updated_at": utc_now_iso(),
            },
        )
        launch_detached_worker(
            module=WORKER_MODULE,
            run_dir=run_store.run_dir,
            cwd=Path(__file__).resolve().parents[3],
            log_path=run_store.worker_log_path,
        )
        return run_id
    except Exception as exc:
        try:
            if not run_store.read_state().is_terminal:
                run_store.update_state(
                    status="failed",
                    phase="launching",
                    error={"type": "launch_failure", "message": safe_error(exc)},
                )
        except Exception:
            pass
        if acquired:
            try:
                project_store.release_execution(
                    project_id,
                    token,
                    run_id=run_id,
                    worker_instance_id=worker_instance_id,
                    status="failed",
                    phase="launching",
                    last_error=safe_error(exc),
                    resumable=False,
                )
            except Exception:
                pass
        raise RuntimeError(f"Could not start Profile worker: {safe_error(exc)}") from exc


def _publication_for_run(
    project_store: PreSimulationProjectStore,
    project_id: str,
    state: RunState,
):
    try:
        publication = project_store.load_publication(
            project_id,
            "profile_builder",
            required=False,
            validate_artifacts=True,
        )
    except (OSError, ValueError, PreSimulationProjectError):
        return None
    if publication is None:
        return None
    source = publication.source or {}
    if (
        source.get("run_id") != state.run_id
        or source.get("worker_instance_id") != state.worker_instance_id
        or source.get("input_fingerprint") != state.input_fingerprint
    ):
        return None
    return publication


def _reconstruct_published_result(
    project_store: PreSimulationProjectStore,
    project_id: str,
    state: RunState,
    publication: Any,
) -> dict[str, Any]:
    batch_path = project_store.publication_artifact_path(
        project_id, "profile_builder", "batch_result"
    )
    batch_payload = load_stored_json(batch_path, expected_type=dict)
    paths = {
        key: str(
            project_store.builder_paths(project_id, "profile_builder").builder_dir
            / reference["path"]
        )
        for key, reference in publication.artifacts.items()
    }
    return {
        "schema_version": RESULT_SCHEMA,
        "run_id": state.run_id,
        "status": "completed",
        "batch": batch_payload,
        "publication": {
            "revision": publication.revision,
            "fingerprint": publication.publication_fingerprint,
        },
        "paths": paths,
        "reconciled_from_publication": True,
    }


def _release_matching_lock(
    project_store: PreSimulationProjectStore,
    project_id: str,
    state: RunState,
    *,
    status: str,
    phase: str,
    error: str | None = None,
    publication_fingerprint: str | None = None,
) -> None:
    project = project_store.load_project(project_id)
    lock = project.execution_lock or {}
    if (
        lock.get("owner") != "headless"
        or lock.get("run_id") != state.run_id
        or lock.get("worker_instance_id") != state.worker_instance_id
    ):
        return
    try:
        project_store.release_execution(
            project_id,
            str(lock.get("token")),
            run_id=state.run_id,
            worker_instance_id=state.worker_instance_id,
            status=status,
            phase=phase,
            last_error=error,
            resumable=False,
            publication_fingerprint=publication_fingerprint,
        )
    except PreSimulationProjectError:
        current = project_store.load_project(project_id).execution_lock or {}
        if (
            current.get("run_id") != state.run_id
            or current.get("worker_instance_id") != state.worker_instance_id
        ):
            return
        raise


def _age_seconds(timestamp: str) -> float:
    parsed = datetime.fromisoformat(timestamp)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - parsed).total_seconds())


def reconcile_profile_run(
    project_store: PreSimulationProjectStore,
    project_id: str,
    run_id: str,
) -> RunState:
    run_store = RunStore(_run_dir(project_store, project_id, run_id))
    state_before_lock = run_store.read_state()
    try:
        with run_store.finalize_lock(timeout=0):
            state = run_store.read_state()
            if state.is_terminal:
                fingerprint = None
                if state.status == "completed":
                    publication = _publication_for_run(project_store, project_id, state)
                    fingerprint = (
                        publication.publication_fingerprint if publication else None
                    )
                _release_matching_lock(
                    project_store,
                    project_id,
                    state,
                    status=state.status,
                    phase=state.phase,
                    error=(state.error or {}).get("message"),
                    publication_fingerprint=fingerprint,
                )
                return state

            publication = _publication_for_run(project_store, project_id, state)
            if publication is not None:
                if not run_store.result_path.is_file():
                    run_store.write_result(
                        _reconstruct_published_result(
                            project_store, project_id, state, publication
                        )
                    )
                state = run_store.update_state(
                    status="completed", phase="finalizing", pending_decision=None
                )
                _release_matching_lock(
                    project_store,
                    project_id,
                    state,
                    status="completed",
                    phase="finalizing",
                    publication_fingerprint=publication.publication_fingerprint,
                )
                return state

            if state.worker_identity is None:
                if _age_seconds(state.created_at) <= 30.0:
                    return state
                reason = "worker_attachment_timeout"
            else:
                liveness = worker_liveness(
                    state.worker_identity,
                    expected_module=WORKER_MODULE,
                    run_dir=run_store.run_dir,
                )
                if liveness.status != "dead":
                    return state
                reason = liveness.reason

            state = run_store.update_state(
                status="failed",
                phase="finalizing",
                pending_decision=None,
                error={
                    "type": "unexpected_worker_death",
                    "message": f"Profile worker stopped unexpectedly ({reason}).",
                },
            )
            _release_matching_lock(
                project_store,
                project_id,
                state,
                status="failed",
                phase="finalizing",
                error=(state.error or {}).get("message"),
            )
            return state

    except FileLockTimeout:
        return state_before_lock


def read_profile_run_view(
    project_store: PreSimulationProjectStore,
    project_id: str,
    run_id: str,
    *,
    after_sequences: Mapping[str, int] | None = None,
) -> ProfileRunView:
    run_store = RunStore(_run_dir(project_store, project_id, run_id))
    state = run_store.read_state()
    progress = {
        phase: run_store.read_progress(
            phase,
            after_sequence=int((after_sequences or {}).get(phase, 0) or 0),
        )
        for phase in ("stage1", "stage2", "builder")
    }
    result = None
    if run_store.result_path.is_file():
        result = read_json_object(run_store.result_path)
    heartbeat = None
    if run_store.heartbeat_path.is_file():
        try:
            heartbeat = read_json_object(run_store.heartbeat_path)
        except (OSError, ValueError, json.JSONDecodeError):
            heartbeat = None
    health = "terminal" if state.is_terminal else "attaching"
    reason = state.status if state.is_terminal else "worker_identity_pending"
    if not state.is_terminal and state.worker_identity is not None:
        liveness = worker_liveness(
            state.worker_identity,
            expected_module=WORKER_MODULE,
            run_dir=run_store.run_dir,
        )
        health, reason = liveness.status, liveness.reason
        if liveness.status == "alive" and heartbeat:
            heartbeat_at = str(heartbeat.get("heartbeat_at") or "")
            if heartbeat_at:
                try:
                    stale = _age_seconds(heartbeat_at) > 8.0
                except (TypeError, ValueError):
                    stale = True
                if stale:
                    health, reason = "unhealthy", "stale_heartbeat"
    pending = state.pending_decision or {}
    decision_submitted = bool(
        pending.get("decision_id")
        and run_store.decision_path(str(pending["decision_id"])).is_file()
    )
    return ProfileRunView(
        state=state,
        input_payload=run_store.read_input(expected_fingerprint=state.input_fingerprint),
        progress=progress,
        result=result,
        heartbeat=heartbeat,
        health=health,
        health_reason=reason,
        cancel_submitted=run_store.cancel_path.is_file(),
        decision_submitted=decision_submitted,
    )


def request_profile_cancel(
    project_store: PreSimulationProjectStore, project_id: str, run_id: str
) -> None:
    RunStore(_run_dir(project_store, project_id, run_id)).request_cancel(run_id=run_id)


def submit_profile_decision(
    project_store: PreSimulationProjectStore,
    project_id: str,
    run_id: str,
    decision_id: str,
    accepted: bool,
    expected_revision: int,
) -> None:
    RunStore(_run_dir(project_store, project_id, run_id)).submit_decision(
        run_id=run_id,
        decision_id=decision_id,
        accepted=accepted,
        expected_revision=expected_revision,
    )
