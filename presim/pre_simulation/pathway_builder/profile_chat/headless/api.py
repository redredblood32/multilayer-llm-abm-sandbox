"""Launch, inspect, control, retry, and reconcile durable profile chat."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

import psutil
from filelock import FileLock, Timeout as FileLockTimeout

from pre_simulation.pathway_builder.profile_chat.conversation_store import (
    ProfileChatConversationStore,
)
from pre_simulation.pathway_builder.profile_chat.models import (
    conversations_equivalent,
)
from pre_simulation.pathway_builder.retrieval.chat_rag import ChatRAGSettings
from pre_simulation.shared.project_manager.activity_lease import (
    attach_project_activity_worker,
    create_project_activity_lease,
    release_project_activity_lease,
)
from pre_simulation.shared.project_manager.models import PreSimulationProjectStore
from pre_simulation.shared.worker_runtime.atomic_io import (
    atomic_write_json,
    json_fingerprint,
    read_json_object,
)

from .models import (
    ProfileChatRunRequest,
    ProfileChatRunState,
    ProfileChatRunView,
    ProfileChatWorkerIdentity,
)
from .process_manager import (
    WORKER_MODULE,
    current_host_boot_time,
    launch_profile_chat_worker,
    profile_chat_worker_liveness,
)
from .run_store import ProfileChatRunStore, utc_now_iso


ACTIVITY_KIND = "profile_chat"
SENSITIVE_KEY = re.compile(
    r"(?:api[_-]?key|apikey|api[_-]?key[_-]?status|authorization|"
    r"access[_-]?token|secret|password|bearer)",
    re.IGNORECASE,
)


def _safe_component(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text or not all(
        character.isalnum() or character in {"-", "_"} for character in text
    ):
        raise ValueError(f"{label} is invalid")
    return text


def _builder_dir(
    project_store: PreSimulationProjectStore, project_id: str
) -> Path:
    return project_store.builder_paths(project_id, "pathway_builder").builder_dir


def _chatbot_root(
    project_store: PreSimulationProjectStore, project_id: str
) -> Path:
    return _builder_dir(project_store, project_id) / "chatbot"


def _conversation_store(
    project_store: PreSimulationProjectStore, project_id: str
) -> ProfileChatConversationStore:
    return ProfileChatConversationStore(_builder_dir(project_store, project_id))


def _runtime_dir(
    project_store: PreSimulationProjectStore, project_id: str
) -> Path:
    return _chatbot_root(project_store, project_id) / "runtime"


def _run_dir(
    project_store: PreSimulationProjectStore,
    project_id: str,
    operation_id: str,
    attempt_id: str,
) -> Path:
    return (
        _runtime_dir(project_store, project_id)
        / "operations"
        / _safe_component(operation_id, "operation_id")
        / "attempts"
        / _safe_component(attempt_id, "attempt_id")
    )


def _active_path(
    project_store: PreSimulationProjectStore, project_id: str
) -> Path:
    return _runtime_dir(project_store, project_id) / "active_run.json"


def _active_lock(
    project_store: PreSimulationProjectStore, project_id: str
) -> FileLock:
    path = _runtime_dir(project_store, project_id) / "locks" / "active_run.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(path), timeout=30)


def _presim_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _new_operation_id() -> str:
    return f"operation_{uuid4().hex}"


def _new_attempt_id() -> str:
    return f"attempt_{uuid4().hex}"


def _safe_error(exc: BaseException) -> dict[str, str]:
    message = str(exc).strip() or exc.__class__.__name__
    return {"type": exc.__class__.__name__, "message": message[:1000]}


def _clean_descriptor(value: Mapping[str, Any]) -> dict[str, Any]:
    clean = {
        "provider": str(value.get("provider") or "").strip(),
        "model": str(value.get("model") or "").strip(),
        "timeout": int(value.get("timeout", 120) or 120),
        "request_kwargs": copy.deepcopy(
            dict(value.get("request_kwargs") or {})
        ),
    }
    if value.get("concurrent_requests") is not None:
        clean["concurrent_requests"] = int(value["concurrent_requests"])
    if not clean["provider"] or not clean["model"]:
        raise ValueError("Every profile-chat LLM descriptor needs provider and model")
    return clean


def _clean_embedding_settings(value: Mapping[str, Any]) -> dict[str, Any]:
    settings = ChatRAGSettings.from_payload(value)
    payload = asdict(settings)
    if settings.effective_dimensions is not None:
        payload["effective_dimensions"] = settings.effective_dimensions
    return payload


def _assert_credential_free(value: Any, path: str = "request") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key)
            if SENSITIVE_KEY.search(key_text):
                raise ValueError(
                    f"Profile-chat worker input cannot contain {path}.{key_text}"
                )
            _assert_credential_free(item, f"{path}.{key_text}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_credential_free(item, f"{path}[{index}]")


def _validated_request(request: ProfileChatRunRequest) -> ProfileChatRunRequest:
    body = request.to_dict()
    body["planner_descriptor"] = _clean_descriptor(body["planner_descriptor"])
    body["decomposition_descriptor"] = _clean_descriptor(
        body["decomposition_descriptor"]
    )
    body["chat_descriptor"] = _clean_descriptor(body["chat_descriptor"])
    body["embedding_settings"] = _clean_embedding_settings(
        body["embedding_settings"]
    )
    _assert_credential_free(body)
    validated = ProfileChatRunRequest.from_dict(body)
    if json_fingerprint(validated.conversation_snapshot) != (
        validated.source_conversation_fingerprint
    ):
        raise ValueError("Conversation snapshot fingerprint mismatch")
    if json_fingerprint(
        {
            "profile": validated.frozen_profile,
            "variable_names": validated.variable_names,
            "pathways": validated.pathways,
        }
    ) != validated.source_profile_fingerprint:
        raise ValueError("Frozen completed-profile fingerprint mismatch")
    return validated


def read_active_profile_chat_attempt(
    project_store: PreSimulationProjectStore,
    project_id: str,
) -> tuple[str, str, str] | None:
    path = _active_path(project_store, project_id)
    if not path.is_file():
        return None
    try:
        payload = read_json_object(path)
        if payload.get("schema_version") != "pathway_profile_chat_active_run.v1":
            return None
        if payload.get("project_id") != str(project_id):
            return None
        return (
            _safe_component(payload.get("conversation_id"), "conversation_id"),
            _safe_component(payload.get("operation_id"), "operation_id"),
            _safe_component(payload.get("attempt_id"), "attempt_id"),
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _write_active(
    project_store: PreSimulationProjectStore,
    *,
    project_id: str,
    conversation_id: str,
    operation_id: str,
    attempt_id: str,
) -> None:
    atomic_write_json(
        _active_path(project_store, project_id),
        {
            "schema_version": "pathway_profile_chat_active_run.v1",
            "project_id": str(project_id),
            "conversation_id": conversation_id,
            "operation_id": operation_id,
            "attempt_id": attempt_id,
            "updated_at": utc_now_iso(),
        },
    )


def _current_task_summary(conversation: Mapping[str, Any]) -> dict[str, Any] | None:
    plan = conversation.get("active_plan")
    if not isinstance(plan, Mapping):
        return None
    tasks = plan.get("tasks")
    cursor = plan.get("current_task_index")
    if not isinstance(tasks, list) or not isinstance(cursor, int) or cursor >= len(tasks):
        return None
    task = tasks[cursor]
    if not isinstance(task, Mapping):
        return None
    return {
        "plan_id": str(plan.get("plan_id") or ""),
        "task_id": str(task.get("task_id") or ""),
        "title": str(task.get("title") or ""),
        "kind": str(task.get("kind") or ""),
        "status": str(task.get("status") or ""),
        "current_task_index": cursor,
        "task_count": len(tasks),
    }


def _release_lease(
    project_store: PreSimulationProjectStore,
    state: ProfileChatRunState,
) -> None:
    try:
        release_project_activity_lease(
            project_store.project_dir(state.project_id),
            kind=ACTIVITY_KIND,
            operation_id=state.operation_id,
            attempt_id=state.attempt_id,
        )
    except (OSError, RuntimeError, ValueError):
        pass


def _terminal_result(
    state: ProfileChatRunState,
    *,
    status: str,
    error: Mapping[str, Any] | None = None,
    checkpoint_fingerprint: str | None = None,
    resumable: bool = False,
) -> dict[str, Any]:
    return {
        "schema_version": "pathway_profile_chat_worker_result.v1",
        "project_id": state.project_id,
        "conversation_id": state.conversation_id,
        "operation_id": state.operation_id,
        "attempt_id": state.attempt_id,
        "input_fingerprint": state.input_fingerprint,
        "checkpoint_fingerprint": (
            checkpoint_fingerprint or state.checkpoint_fingerprint
        ),
        "status": status,
        "resumable": bool(resumable),
        "error": dict(error) if error else None,
        "finished_at": utc_now_iso(),
    }


def _commit_terminal_from_result(
    store: ProfileChatRunStore, result: Mapping[str, Any]
) -> ProfileChatRunState:
    state = store.read_state()
    if state.is_terminal:
        return state
    status = str(result["status"])
    changes: dict[str, Any] = {
        "status": status,
        "phase": status,
        "finished_at": str(result.get("finished_at") or utc_now_iso()),
        "error": (
            dict(result["error"])
            if isinstance(result.get("error"), Mapping)
            else None
        ),
        "resumable": bool(result.get("resumable", False)),
    }
    if result.get("checkpoint_fingerprint"):
        changes["checkpoint_fingerprint"] = str(
            result["checkpoint_fingerprint"]
        )
    return store.record_progress(status, state_changes=changes)[0]


def _result_matches_state(
    result: Mapping[str, Any], state: ProfileChatRunState
) -> bool:
    return (
        result.get("schema_version") == "pathway_profile_chat_worker_result.v1"
        and result.get("project_id") == state.project_id
        and result.get("conversation_id") == state.conversation_id
        and result.get("operation_id") == state.operation_id
        and result.get("attempt_id") == state.attempt_id
        and result.get("input_fingerprint") == state.input_fingerprint
        and result.get("status") in {"completed", "failed", "cancelled"}
    )


def _launch_failure(
    project_store: PreSimulationProjectStore,
    store: ProfileChatRunStore,
    exc: BaseException,
) -> None:
    state = store.read_state()
    error = _safe_error(exc)
    result = _terminal_result(state, status="failed", error=error, resumable=True)
    store.write_result(result)
    terminal = _commit_terminal_from_result(store, result)
    _release_lease(project_store, terminal)


def _create_attempt(
    project_store: PreSimulationProjectStore,
    *,
    operation_id: str,
    request: ProfileChatRunRequest,
    retries_attempt_id: str | None,
) -> str:
    attempt_id = _new_attempt_id()
    worker_instance_id = str(uuid4())
    created_at = utc_now_iso()
    store = ProfileChatRunStore(
        _run_dir(
            project_store,
            request.project_id,
            operation_id,
            attempt_id,
        )
    )
    input_fingerprint = store.create_input(
        {
            "schema_version": "pathway_profile_chat_worker_input.v1",
            "project_id": request.project_id,
            "conversation_id": request.conversation_id,
            "operation_id": operation_id,
            "attempt_id": attempt_id,
            "worker_instance_id": worker_instance_id,
            "retries_attempt_id": retries_attempt_id,
            "created_at": created_at,
            "pathway_builder_dir": str(
                _builder_dir(project_store, request.project_id)
            ),
            "project_dir": str(project_store.project_dir(request.project_id)),
            "request": request.to_dict(),
        }
    )
    store.create_state(
        ProfileChatRunState(
            conversation_id=request.conversation_id,
            operation_id=operation_id,
            attempt_id=attempt_id,
            project_id=request.project_id,
            worker_instance_id=worker_instance_id,
            input_fingerprint=input_fingerprint,
            revision=0,
            status="queued",
            phase="launching",
            current_task=_current_task_summary(request.conversation_snapshot),
            committed_sequence=0,
            checkpoint_fingerprint=request.source_conversation_fingerprint,
            created_at=created_at,
            updated_at=created_at,
            retries_attempt_id=retries_attempt_id,
        )
    )
    try:
        create_project_activity_lease(
            project_store.project_dir(request.project_id),
            kind=ACTIVITY_KIND,
            project_id=request.project_id,
            operation_id=operation_id,
            attempt_id=attempt_id,
            worker_instance_id=worker_instance_id,
            expected_module=WORKER_MODULE,
            run_dir=store.run_dir,
            created_at=created_at,
        )
        _write_active(
            project_store,
            project_id=request.project_id,
            conversation_id=request.conversation_id,
            operation_id=operation_id,
            attempt_id=attempt_id,
        )
        process = launch_profile_chat_worker(
            run_dir=store.run_dir,
            cwd=_presim_root(),
            log_path=store.worker_log_path,
        )
    except Exception as exc:
        _launch_failure(project_store, store, exc)
        raise RuntimeError(f"Could not launch profile-chat worker: {exc}") from exc
    try:
        process_info = psutil.Process(process.pid)
        identity = ProfileChatWorkerIdentity(
            attempt_id=attempt_id,
            worker_instance_id=worker_instance_id,
            pid=process.pid,
            process_create_time=float(process_info.create_time()),
            host_boot_time=current_host_boot_time(),
        )
        store.attach_worker_identity(identity)
        attach_project_activity_worker(
            project_store.project_dir(request.project_id),
            kind=ACTIVITY_KIND,
            operation_id=operation_id,
            attempt_id=attempt_id,
            identity=identity.to_dict(),
            updated_at=utc_now_iso(),
        )
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        pass
    return attempt_id


def start_profile_chat_turn(
    project_store: PreSimulationProjectStore,
    request: ProfileChatRunRequest,
) -> tuple[str, str]:
    validated = _validated_request(request)
    if validated.mode != "turn":
        raise ValueError("start_profile_chat_turn requires mode='turn'")
    project_store.load_project(validated.project_id)
    current = _conversation_store(
        project_store, validated.project_id
    ).load_snapshot(validated.conversation_id)
    if current.source_fingerprint != validated.source_conversation_fingerprint:
        raise RuntimeError("Conversation changed; reload before submitting")
    if current.conversation.get("active_plan") is not None:
        raise RuntimeError("Resolve the existing profile-chat plan first")
    active = read_active_profile_chat_attempt(project_store, validated.project_id)
    if active:
        reconcile_profile_chat_attempt(
            project_store,
            validated.project_id,
            active[1],
            active[2],
        )
    with _active_lock(project_store, validated.project_id):
        active = read_active_profile_chat_attempt(
            project_store, validated.project_id
        )
        if active:
            state = ProfileChatRunStore(
                _run_dir(
                    project_store,
                    validated.project_id,
                    active[1],
                    active[2],
                )
            ).read_state()
            if not state.is_terminal:
                raise RuntimeError("A profile-chat operation is already active")
            current = _conversation_store(
                project_store, validated.project_id
            ).load_snapshot(active[0])
            if state.status == "failed" and state.resumable:
                raise RuntimeError(
                    "Retry or dismiss the previous profile-chat request first"
                )
            if current.conversation.get("active_plan") is not None:
                raise RuntimeError("Resolve the previous profile-chat plan first")
        operation_id = _new_operation_id()
        attempt_id = _create_attempt(
            project_store,
            operation_id=operation_id,
            request=validated,
            retries_attempt_id=None,
        )
        return operation_id, attempt_id


def reconcile_profile_chat_attempt(
    project_store: PreSimulationProjectStore,
    project_id: str,
    operation_id: str,
    attempt_id: str,
) -> ProfileChatRunState:
    store = ProfileChatRunStore(
        _run_dir(project_store, project_id, operation_id, attempt_id)
    )
    state = store.read_state()
    if (
        state.project_id != str(project_id)
        or state.operation_id != str(operation_id)
        or state.attempt_id != str(attempt_id)
    ):
        raise ValueError("Profile-chat attempt identity mismatch")
    if state.is_terminal:
        _release_lease(project_store, state)
        return state
    if store.result_path.is_file():
        try:
            result = read_json_object(store.result_path)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            result = None
        if isinstance(result, Mapping) and _result_matches_state(result, state):
            terminal = _commit_terminal_from_result(store, result)
            _release_lease(project_store, terminal)
            return terminal
    if state.worker_identity is None:
        # Missing identity is unverifiable, not proof of death.  Keep ownership.
        return state
    liveness = profile_chat_worker_liveness(
        state.worker_identity, run_dir=store.run_dir
    )
    if liveness.status in {"alive", "unknown"}:
        return state
    death_reason = liveness.reason
    try:
        with store.finalize_lock(timeout=1):
            state = store.read_state()
            if state.is_terminal:
                _release_lease(project_store, state)
                return state
            if state.worker_identity is not None:
                second = profile_chat_worker_liveness(
                    state.worker_identity, run_dir=store.run_dir
                )
                if second.status in {"alive", "unknown"}:
                    return state
                death_reason = second.reason
            if store.result_path.is_file():
                result = read_json_object(store.result_path)
                if _result_matches_state(result, state):
                    terminal = _commit_terminal_from_result(store, result)
                    _release_lease(project_store, terminal)
                    return terminal

            candidate = store.read_candidate()
            current = _conversation_store(
                project_store, project_id
            ).load_snapshot(state.conversation_id)
            adopted_terminal_status: str | None = None
            if (
                isinstance(candidate, Mapping)
                and candidate.get("operation_id") == state.operation_id
                and candidate.get("attempt_id") == state.attempt_id
                and candidate.get("conversation_id") == state.conversation_id
                and isinstance(candidate.get("conversation"), Mapping)
                and conversations_equivalent(
                    candidate["conversation"], current.conversation
                )
            ):
                if state.checkpoint_fingerprint != current.source_fingerprint:
                    state = store.update_state(
                        checkpoint_fingerprint=current.source_fingerprint,
                        current_task=_current_task_summary(current.conversation),
                    )
                if candidate.get("outcome_status") in {"completed", "cancelled"}:
                    adopted_terminal_status = str(candidate["outcome_status"])
            if adopted_terminal_status:
                result = _terminal_result(
                    state,
                    status=adopted_terminal_status,
                    checkpoint_fingerprint=current.source_fingerprint,
                )
                store.write_result(result)
                terminal = _commit_terminal_from_result(store, result)
                _release_lease(project_store, terminal)
                return terminal

            conversation_conflict = (
                current.source_fingerprint != state.checkpoint_fingerprint
            )
            resumable = not conversation_conflict
            error = (
                {
                    "type": "conversation_conflict",
                    "message": (
                        "Conversation changed while the profile-chat worker "
                        "was publishing; reload before continuing."
                    ),
                    "reason": "compare_and_swap_conflict",
                }
                if conversation_conflict
                else {
                    "type": "worker_death",
                    "message": (
                        f"Verified profile-chat worker death: {death_reason}"
                    ),
                    "reason": death_reason,
                }
            )
            result = _terminal_result(
                state,
                status="failed",
                error=error,
                checkpoint_fingerprint=state.checkpoint_fingerprint,
                resumable=resumable,
            )
            store.write_result(result)
            terminal = _commit_terminal_from_result(store, result)
            _release_lease(project_store, terminal)
            return terminal
    except FileLockTimeout:
        return store.read_state()


def read_profile_chat_run_view(
    project_store: PreSimulationProjectStore,
    project_id: str,
    operation_id: str,
    attempt_id: str,
    *,
    after_sequence: int = 0,
) -> ProfileChatRunView:
    store = ProfileChatRunStore(
        _run_dir(project_store, project_id, operation_id, attempt_id)
    )
    state = reconcile_profile_chat_attempt(
        project_store, project_id, operation_id, attempt_id
    )
    result = (
        read_json_object(store.result_path) if store.result_path.is_file() else None
    )
    heartbeat = (
        read_json_object(store.heartbeat_path)
        if store.heartbeat_path.is_file()
        else None
    )
    if state.is_terminal:
        health, reason = state.status, state.phase
    elif state.worker_identity is None:
        health, reason = "unknown", "worker_identity_pending"
    else:
        liveness = profile_chat_worker_liveness(
            state.worker_identity, run_dir=store.run_dir
        )
        health, reason = liveness.status, liveness.reason
        if heartbeat is not None and liveness.status == "alive":
            try:
                heartbeat_at = datetime.fromisoformat(
                    str(heartbeat["heartbeat_at"])
                )
                if heartbeat_at.tzinfo is None:
                    heartbeat_at = heartbeat_at.replace(tzinfo=timezone.utc)
                if (
                    datetime.now(timezone.utc) - heartbeat_at
                ).total_seconds() > 8:
                    reason = "heartbeat_stale_process_verified"
            except (KeyError, TypeError, ValueError):
                reason = "heartbeat_invalid_process_verified"
    return ProfileChatRunView(
        state=state,
        progress=store.read_progress(after_sequence=after_sequence),
        result=result,
        heartbeat=heartbeat,
        health=health,
        health_reason=reason,
        cancel_submitted=store.cancel_path.is_file(),
    )


def request_profile_chat_cancel(
    project_store: PreSimulationProjectStore,
    project_id: str,
    operation_id: str,
    attempt_id: str,
) -> bool:
    accepted = ProfileChatRunStore(
        _run_dir(project_store, project_id, operation_id, attempt_id)
    ).request_cancel(attempt_id=attempt_id)
    if not accepted:
        raise RuntimeError("Cancellation is no longer available")
    return True


def _continue_request(
    project_store: PreSimulationProjectStore,
    *,
    project_id: str,
    operation_id: str,
    prior_attempt_id: str,
    mode: str,
) -> tuple[ProfileChatRunRequest, ProfileChatRunState]:
    prior = reconcile_profile_chat_attempt(
        project_store, project_id, operation_id, prior_attempt_id
    )
    if prior.status != "failed":
        raise RuntimeError("Only a failed profile-chat attempt can continue")
    prior_store = ProfileChatRunStore(
        _run_dir(project_store, project_id, operation_id, prior_attempt_id)
    )
    input_payload = prior_store.read_input(
        expected_fingerprint=prior.input_fingerprint
    )
    prior_request = ProfileChatRunRequest.from_dict(input_payload["request"])
    current = _conversation_store(project_store, project_id).load_snapshot(
        prior.conversation_id
    )
    if current.source_fingerprint != prior.checkpoint_fingerprint:
        raise RuntimeError("Conversation changed; reload before continuing")
    body = prior_request.to_dict()
    body.update(
        conversation_snapshot=current.conversation,
        source_conversation_fingerprint=current.source_fingerprint,
        mode=mode,
    )
    return _validated_request(ProfileChatRunRequest.from_dict(body)), prior


def retry_profile_chat_turn(
    project_store: PreSimulationProjectStore,
    project_id: str,
    operation_id: str,
    prior_attempt_id: str,
) -> str:
    request, prior = _continue_request(
        project_store,
        project_id=project_id,
        operation_id=operation_id,
        prior_attempt_id=prior_attempt_id,
        mode="retry",
    )
    if not prior.resumable:
        raise RuntimeError("This failed profile-chat attempt is not resumable")
    with _active_lock(project_store, project_id):
        active = read_active_profile_chat_attempt(project_store, project_id)
        if active and active != (
            request.conversation_id,
            operation_id,
            prior_attempt_id,
        ):
            active_store = ProfileChatRunStore(
                _run_dir(project_store, project_id, active[1], active[2])
            )
            active_state = active_store.read_state()
            if (
                not active_state.is_terminal
                and active_state.operation_id == operation_id
                and active_state.retries_attempt_id == prior_attempt_id
            ):
                return active_state.attempt_id
            if not active_state.is_terminal:
                raise RuntimeError("A profile-chat operation is already active")
        return _create_attempt(
            project_store,
            operation_id=operation_id,
            request=request,
            retries_attempt_id=prior_attempt_id,
        )


def finalize_failed_profile_chat_cancel(
    project_store: PreSimulationProjectStore,
    project_id: str,
    operation_id: str,
    prior_attempt_id: str,
) -> str:
    request, _prior = _continue_request(
        project_store,
        project_id=project_id,
        operation_id=operation_id,
        prior_attempt_id=prior_attempt_id,
        mode="cancel_failed",
    )
    with _active_lock(project_store, project_id):
        active = read_active_profile_chat_attempt(project_store, project_id)
        if active and active != (
            request.conversation_id,
            operation_id,
            prior_attempt_id,
        ):
            active_store = ProfileChatRunStore(
                _run_dir(project_store, project_id, active[1], active[2])
            )
            active_state = active_store.read_state()
            if (
                not active_state.is_terminal
                and active_state.operation_id == operation_id
                and active_state.retries_attempt_id == prior_attempt_id
            ):
                return active_state.attempt_id
            if not active_state.is_terminal:
                raise RuntimeError("A profile-chat operation is already active")
        return _create_attempt(
            project_store,
            operation_id=operation_id,
            request=request,
            retries_attempt_id=prior_attempt_id,
        )


def create_profile_chat_conversation(
    project_store: PreSimulationProjectStore,
    *,
    project_id: str,
    completed_run_id: str,
    agent_id: str,
    source_profile_fingerprint: str,
):
    active = read_active_profile_chat_attempt(project_store, project_id)
    if active:
        state = reconcile_profile_chat_attempt(
            project_store, project_id, active[1], active[2]
        )
        if not state.is_terminal:
            raise RuntimeError("A profile-chat operation is active")
        if state.status == "failed" and state.resumable:
            raise RuntimeError(
                "Retry or dismiss the previous profile-chat request first"
            )
        current = _conversation_store(project_store, project_id).load_snapshot(
            active[0]
        )
        if current.conversation.get("active_plan") is not None:
            raise RuntimeError("Resolve the existing profile-chat plan first")
    return _conversation_store(project_store, project_id).create_conversation(
        project_id=project_id,
        completed_run_id=completed_run_id,
        agent_id=agent_id,
        source_profile_fingerprint=source_profile_fingerprint,
    )


def get_or_create_active_profile_chat_conversation(
    project_store: PreSimulationProjectStore,
    *,
    project_id: str,
    completed_run_id: str,
    agent_id: str,
    source_profile_fingerprint: str,
):
    active = read_active_profile_chat_attempt(project_store, project_id)
    if active:
        state = reconcile_profile_chat_attempt(
            project_store, project_id, active[1], active[2]
        )
        active_snapshot = _conversation_store(
            project_store, project_id
        ).load_snapshot(active[0])
        unresolved = (
            not state.is_terminal
            or (state.status == "failed" and state.resumable)
            or active_snapshot.conversation.get("active_plan") is not None
        )
        requested_scope = (
            str(project_id),
            str(completed_run_id),
            str(agent_id),
        )
        active_scope = (
            active_snapshot.conversation["project_id"],
            active_snapshot.conversation["completed_run_id"],
            active_snapshot.conversation["agent_id"],
        )
        if unresolved and requested_scope != active_scope:
            raise RuntimeError(
                "Profile-chat scope is locked by the unresolved operation"
            )
    return _conversation_store(project_store, project_id).get_or_create_active(
        project_id=project_id,
        completed_run_id=completed_run_id,
        agent_id=agent_id,
        source_profile_fingerprint=source_profile_fingerprint,
    )


def load_profile_chat_conversation(
    project_store: PreSimulationProjectStore,
    project_id: str,
    conversation_id: str,
):
    return _conversation_store(project_store, project_id).load_snapshot(
        conversation_id
    )


def list_profile_chat_conversations(
    project_store: PreSimulationProjectStore,
    *,
    project_id: str,
    completed_run_id: str,
    agent_id: str,
):
    return _conversation_store(project_store, project_id).list_conversations(
        project_id=project_id,
        completed_run_id=completed_run_id,
        agent_id=agent_id,
    )


def select_profile_chat_conversation(
    project_store: PreSimulationProjectStore,
    conversation_id: str,
    *,
    project_id: str,
    completed_run_id: str,
    agent_id: str,
):
    active = read_active_profile_chat_attempt(project_store, project_id)
    if active:
        state = reconcile_profile_chat_attempt(
            project_store, project_id, active[1], active[2]
        )
        if not state.is_terminal:
            raise RuntimeError("Conversation selection is locked by an operation")
        if state.status == "failed" and state.resumable:
            raise RuntimeError(
                "Retry or dismiss the previous profile-chat request first"
            )
        active_snapshot = _conversation_store(
            project_store, project_id
        ).load_snapshot(state.conversation_id)
        if active_snapshot.conversation.get("active_plan") is not None:
            raise RuntimeError("Resolve the existing profile-chat plan first")
    return _conversation_store(project_store, project_id).select_conversation(
        conversation_id,
        project_id=project_id,
        completed_run_id=completed_run_id,
        agent_id=agent_id,
    )


__all__ = [
    "create_profile_chat_conversation",
    "finalize_failed_profile_chat_cancel",
    "get_or_create_active_profile_chat_conversation",
    "list_profile_chat_conversations",
    "load_profile_chat_conversation",
    "read_active_profile_chat_attempt",
    "read_profile_chat_run_view",
    "reconcile_profile_chat_attempt",
    "request_profile_chat_cancel",
    "retry_profile_chat_turn",
    "select_profile_chat_conversation",
    "start_profile_chat_turn",
]
