"""Detached profile-chat orchestration, checkpoints, and CAS publication."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Mapping

import psutil

from pre_simulation.pathway_builder.llm.llm_router_memory_pathway import LLMrouter
from pre_simulation.pathway_builder.profile_chat.conversation_store import (
    ConversationConflictError,
    ProfileChatConversationStore,
)
from pre_simulation.pathway_builder.profile_chat.execution_runtime import (
    ProfileChatCancelled,
    ProfileChatExecutionDependencies,
    ProfileChatPlanningFailed,
    ProfileChatTaskFailed,
    cancel_and_commit_runtime_plan,
    commit_runtime_plan_transcript,
    execute_current_plan_task,
    prepare_conversation_plan,
)
from pre_simulation.pathway_builder.profile_chat.models import (
    validate_profile_chat_conversation,
)
from pre_simulation.pathway_builder.retrieval.chat_rag import (
    ChatRAGRegistry,
    ChatRAGSettings,
)
from pre_simulation.pathway_builder.retrieval.openrouter_embeddings import (
    read_openrouter_config,
)
from pre_simulation.shared.project_manager.activity_lease import (
    attach_project_activity_worker,
    release_project_activity_lease,
)

from .models import ProfileChatRunRequest, ProfileChatWorkerIdentity
from .process_manager import current_host_boot_time
from .run_store import ProfileChatRunStore, ProfileChatRunStoreError, utc_now_iso


ACTIVITY_KIND = "profile_chat"


def safe_error(exc: BaseException) -> dict[str, str]:
    message = str(exc).strip() or exc.__class__.__name__
    return {"type": exc.__class__.__name__, "message": message[:1000]}


def _identity(
    payload: Mapping[str, Any],
) -> ProfileChatWorkerIdentity:
    process = psutil.Process(os.getpid())
    return ProfileChatWorkerIdentity(
        attempt_id=str(payload["attempt_id"]),
        worker_instance_id=str(payload["worker_instance_id"]),
        pid=os.getpid(),
        process_create_time=float(process.create_time()),
        host_boot_time=current_host_boot_time(),
    )


def _build_client(descriptor: Mapping[str, Any]) -> Any:
    return LLMrouter(
        request_timeout=int(descriptor.get("timeout", 120) or 120)
    ).bind_provider(
        str(descriptor["provider"]),
        str(descriptor["model"]),
    )


def _settings(payload: Mapping[str, Any]) -> ChatRAGSettings:
    return ChatRAGSettings.from_payload(payload)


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


class WorkerRuntime:
    def __init__(
        self, store: ProfileChatRunStore, input_payload: Mapping[str, Any]
    ) -> None:
        self.store = store
        self.input_payload = dict(input_payload)
        self.request = ProfileChatRunRequest.from_dict(input_payload["request"])
        self.conversation_store = ProfileChatConversationStore(
            str(input_payload["pathway_builder_dir"])
        )
        self.project_dir = Path(str(input_payload["project_dir"])).resolve()
        self.identity = _identity(input_payload)
        self.stop_heartbeat = threading.Event()
        self.heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            name=f"profile-chat-heartbeat-{self.identity.attempt_id}",
            daemon=True,
        )
        self.conversation = validate_profile_chat_conversation(
            self.request.conversation_snapshot
        )
        self.dependencies: ProfileChatExecutionDependencies | None = None

    def _heartbeat_loop(self) -> None:
        while not self.stop_heartbeat.is_set():
            try:
                self.store.write_heartbeat(self.identity)
            except Exception:
                pass
            self.stop_heartbeat.wait(2.0)

    def should_cancel(self) -> bool:
        return self.store.cancellation_requested()

    def progress(self, event: Mapping[str, Any]) -> None:
        if self.should_cancel():
            raise ProfileChatCancelled("Profile chat operation cancelled")
        phase = str(event.get("phase") or "running")
        task = _current_task_summary(self.conversation)
        self.store.record_progress(
            str(event.get("event") or "progress"),
            state_changes={
                "status": "running",
                "phase": phase,
                "current_task": task,
            },
            detail=dict(event.get("detail") or {}),
        )

    def _build_dependencies(self) -> ProfileChatExecutionDependencies:
        if self.dependencies is None:
            self.dependencies = ProfileChatExecutionDependencies(
                planner_client=_build_client(self.request.planner_descriptor),
                decomposition_client=_build_client(
                    self.request.decomposition_descriptor
                ),
                chat_client=_build_client(self.request.chat_descriptor),
                planner_descriptor=self.request.planner_descriptor,
                decomposition_descriptor=self.request.decomposition_descriptor,
                chat_descriptor=self.request.chat_descriptor,
                rag_registry=ChatRAGRegistry(
                    openrouter_config_provider=read_openrouter_config
                ),
                rag_settings=_settings(self.request.embedding_settings),
                should_cancel=self.should_cancel,
                on_progress=self.progress,
            )
        return self.dependencies

    def _checkpoint(
        self,
        conversation: Mapping[str, Any],
        *,
        outcome_status: str,
        allow_cancellation_publication: bool = False,
    ) -> None:
        if self.should_cancel() and not allow_cancellation_publication:
            raise ProfileChatCancelled("Profile chat operation cancelled")
        state = self.store.read_state()
        candidate_conversation = validate_profile_chat_conversation(conversation)
        candidate_conversation["last_operation_id"] = state.operation_id
        candidate_conversation["last_attempt_id"] = state.attempt_id
        candidate = {
            "schema_version": "pathway_profile_chat_candidate_conversation.v1",
            "project_id": state.project_id,
            "conversation_id": state.conversation_id,
            "operation_id": state.operation_id,
            "attempt_id": state.attempt_id,
            "expected_source_fingerprint": state.checkpoint_fingerprint,
            "conversation": candidate_conversation,
            "outcome_status": outcome_status,
            "written_at": utc_now_iso(),
        }
        self.store.write_candidate(candidate)
        if self.should_cancel() and not allow_cancellation_publication:
            raise ProfileChatCancelled("Profile chat operation cancelled")
        published = self.conversation_store.publish(
            candidate_conversation,
            expected_source_fingerprint=state.checkpoint_fingerprint,
        )
        self.conversation = published.conversation
        latest = self.store.read_state()
        state_changes: dict[str, Any] = {
            "phase": (
                "cancelling" if latest.status == "cancelling" else "checkpointed"
            ),
            "checkpoint_fingerprint": published.source_fingerprint,
            "current_task": _current_task_summary(self.conversation),
        }
        if latest.status != "cancelling":
            state_changes["status"] = "running"
        self.store.record_progress(
            "checkpoint",
            state_changes=state_changes,
            detail={
                "checkpoint_fingerprint": published.source_fingerprint,
                "conversation_revision": published.conversation["revision"],
                "outcome_status": outcome_status,
            },
        )

    def _terminal_result(
        self,
        *,
        status: str,
        error: Mapping[str, Any] | None,
        resumable: bool,
    ) -> dict[str, Any]:
        state = self.store.read_state()
        return {
            "schema_version": "pathway_profile_chat_worker_result.v1",
            "project_id": state.project_id,
            "conversation_id": state.conversation_id,
            "operation_id": state.operation_id,
            "attempt_id": state.attempt_id,
            "input_fingerprint": state.input_fingerprint,
            "checkpoint_fingerprint": state.checkpoint_fingerprint,
            "status": status,
            "resumable": bool(resumable),
            "error": dict(error) if error else None,
            "finished_at": utc_now_iso(),
        }

    def _finish(
        self,
        *,
        status: str,
        error: Mapping[str, Any] | None = None,
        resumable: bool = False,
    ) -> None:
        with self.store.finalize_lock():
            state = self.store.read_state()
            if state.is_terminal:
                return
            result = self._terminal_result(
                status=status, error=error, resumable=resumable
            )
            self.store.write_result(result)
            self.store.record_progress(
                status,
                state_changes={
                    "status": status,
                    "phase": status,
                    "finished_at": result["finished_at"],
                    "error": dict(error) if error else None,
                    "resumable": bool(resumable),
                    "current_task": _current_task_summary(self.conversation),
                },
            )

    def _cancel_from_checkpoint(self) -> None:
        if self.conversation.get("active_plan") is not None:
            cancelled = cancel_and_commit_runtime_plan(self.conversation)
            self._checkpoint(
                cancelled,
                outcome_status="cancelled",
                allow_cancellation_publication=True,
            )
        self._finish(
            status="cancelled",
            error={
                "type": "cancelled",
                "message": "Profile chat operation cancelled by the user.",
            },
        )

    def _run_plan(self) -> None:
        mode = self.request.mode
        if mode == "cancel_failed":
            cancelled = cancel_and_commit_runtime_plan(self.conversation)
            self._checkpoint(
                cancelled,
                outcome_status="cancelled",
                allow_cancellation_publication=True,
            )
            self._finish(status="cancelled")
            return

        dependencies = self._build_dependencies()
        if self.conversation.get("active_plan") is None:
            self.conversation = prepare_conversation_plan(
                self.conversation,
                prompt=self.request.prompt,
                memory_enabled=self.request.memory_enabled,
                dependencies=dependencies,
            )
            self._checkpoint(self.conversation, outcome_status="checkpoint")

        while self.conversation.get("active_plan") is not None:
            if self.should_cancel():
                raise ProfileChatCancelled("Profile chat operation cancelled")
            try:
                completed_task = execute_current_plan_task(
                    self.conversation,
                    frozen_profile=self.request.frozen_profile,
                    variable_names=self.request.variable_names,
                    pathways=self.request.pathways,
                    run_identity=(
                        f"project:{self.request.project_id}:"
                        f"run:{self.request.completed_run_id}"
                    ),
                    agent_id=self.request.agent_id,
                    dependencies=dependencies,
                )
            except ProfileChatTaskFailed as exc:
                self.conversation = exc.conversation
                self._checkpoint(self.conversation, outcome_status="failed")
                self._finish(
                    status="failed",
                    error=safe_error(exc),
                    resumable=True,
                )
                return
            self.conversation = completed_task
            self._checkpoint(self.conversation, outcome_status="checkpoint")
            plan = self.conversation.get("active_plan")
            if isinstance(plan, Mapping) and plan.get("status") == "completed":
                final_conversation = commit_runtime_plan_transcript(
                    self.conversation
                )
                self._checkpoint(
                    final_conversation, outcome_status="completed"
                )
                self._finish(status="completed")
                return

    def run(self) -> None:
        self.store.attach_worker_identity(self.identity)
        attach_project_activity_worker(
            self.project_dir,
            kind=ACTIVITY_KIND,
            operation_id=str(self.input_payload["operation_id"]),
            attempt_id=str(self.input_payload["attempt_id"]),
            identity=self.identity.to_dict(),
            updated_at=utc_now_iso(),
        )
        self.heartbeat_thread.start()
        try:
            current = self.conversation_store.load_snapshot(
                self.request.conversation_id
            )
            if (
                current.source_fingerprint
                != self.request.source_conversation_fingerprint
            ):
                raise ConversationConflictError(
                    "Conversation changed before worker startup"
                )
            self.conversation = current.conversation
            if self.should_cancel():
                raise ProfileChatCancelled(
                    "Profile chat operation cancelled before startup"
                )
            self.store.record_progress(
                "started",
                state_changes={
                    "status": "running",
                    "phase": (
                        "cancelling_failed_plan"
                        if self.request.mode == "cancel_failed"
                        else "planning"
                    ),
                },
            )
            self._run_plan()
        except ProfileChatCancelled:
            try:
                self._cancel_from_checkpoint()
            except Exception as exc:
                self._finish(
                    status="failed", error=safe_error(exc), resumable=True
                )
        except ProfileChatPlanningFailed as exc:
            self._finish(status="failed", error=safe_error(exc), resumable=True)
        except ConversationConflictError as exc:
            self._finish(status="failed", error=safe_error(exc), resumable=False)
        except Exception as exc:
            self._finish(status="failed", error=safe_error(exc), resumable=True)
        finally:
            registry = getattr(self.dependencies, "rag_registry", None)
            if isinstance(registry, ChatRAGRegistry):
                registry.close()
            self.stop_heartbeat.set()
            if self.heartbeat_thread.is_alive():
                self.heartbeat_thread.join(timeout=3)
            terminal_state = self.store.read_state()
            self.store.write_worker_exit(
                {
                    "schema_version": "pathway_profile_chat_worker_exit.v1",
                    **self.identity.to_dict(),
                    "exited_at": utc_now_iso(),
                    "terminal_status": terminal_state.status,
                }
            )
            if terminal_state.is_terminal:
                try:
                    release_project_activity_lease(
                        self.project_dir,
                        kind=ACTIVITY_KIND,
                        operation_id=terminal_state.operation_id,
                        attempt_id=terminal_state.attempt_id,
                    )
                except (OSError, RuntimeError, ValueError):
                    pass


def run_worker(run_dir: str | Path) -> None:
    store = ProfileChatRunStore(Path(run_dir).resolve())
    state = store.read_state()
    payload = store.read_input(expected_fingerprint=state.input_fingerprint)
    WorkerRuntime(store, payload).run()


__all__ = ["WorkerRuntime", "run_worker", "safe_error"]
