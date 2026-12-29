"""UI-free orchestration for one durable completed-profile chat turn.

This module deliberately owns no filesystem or Streamlit behavior.  Callers
provide model clients, retrieval settings, cancellation checks, progress
callbacks, and checkpoint publication.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Mapping

from pre_simulation.pathway_builder.agents.chat_agent import (
    CHAT_MEMORY_TOKEN_LIMIT,
    chat_agent_detailed,
    empty_chat_memory_state,
    prepare_chat_memory,
)
from pre_simulation.pathway_builder.agents.decomposition_agent import (
    DecompositionAgent,
    build_decomposition_conversation_context,
)
from pre_simulation.pathway_builder.agents.planner_agent import (
    PlannerAgent,
    PlannerValidationError,
    cancel_runtime_plan,
    complete_runtime_task,
    create_runtime_master_plan,
    current_runtime_task,
    fail_runtime_task,
    mark_runtime_task_running,
    render_runtime_plan_markdown,
    retry_runtime_task,
)
from pre_simulation.pathway_builder.retrieval.chat_rag import (
    ChatRAG,
    ChatRAGRegistry,
    ChatRAGSettings,
)
from pre_simulation.shared.contracts.profile_variable_contract import (
    project_profile_values,
)

from .models import validate_profile_chat_conversation


class ProfileChatCancelled(RuntimeError):
    """Raised when an attempt observes an immutable cancellation command."""


class ProfileChatPlanningFailed(RuntimeError):
    """Raised without returning a mutated conversation."""


class ProfileChatTaskFailed(RuntimeError):
    """Raised with a failed active plan ready for durable publication."""

    def __init__(self, message: str, conversation: Mapping[str, Any]):
        super().__init__(message)
        self.conversation = copy.deepcopy(dict(conversation))


ProgressCallback = Callable[[Mapping[str, Any]], None]
CancellationCheck = Callable[[], bool]


@dataclass(slots=True)
class ProfileChatExecutionDependencies:
    planner_client: Any
    decomposition_client: Any
    chat_client: Any
    planner_descriptor: Mapping[str, Any]
    decomposition_descriptor: Mapping[str, Any]
    chat_descriptor: Mapping[str, Any]
    rag_registry: ChatRAGRegistry
    rag_settings: ChatRAGSettings
    should_cancel: CancellationCheck = lambda: False
    on_progress: ProgressCallback = lambda _event: None
    memory_token_limit: int = CHAT_MEMORY_TOKEN_LIMIT


class _CancellationGuardedClient:
    """Apply cancellation immediately before and after every provider call."""

    def __init__(self, client: Any, should_cancel: CancellationCheck):
        self._client = client
        self._should_cancel = should_cancel

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        _check_cancel(self._should_cancel)
        response = self._client.generate(*args, **kwargs)
        _check_cancel(self._should_cancel)
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def _check_cancel(should_cancel: CancellationCheck) -> None:
    if should_cancel():
        raise ProfileChatCancelled("Profile chat operation cancelled")


def _progress(
    dependencies: ProfileChatExecutionDependencies,
    *,
    phase: str,
    event: str,
    detail: Mapping[str, Any] | None = None,
) -> None:
    _check_cancel(dependencies.should_cancel)
    dependencies.on_progress(
        {
            "phase": phase,
            "event": event,
            "detail": dict(detail or {}),
        }
    )


def _timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _runtime_plan_task_prompt(plan: Mapping[str, Any], task: Mapping[str, Any]) -> str:
    del plan
    return (
        "Execute only the current planned item below. It is self-contained; "
        "do not infer or answer sibling items.\n\n"
        f"Current {str(task.get('kind') or 'task')}:\n"
        f"{str(task.get('instruction') or '').strip()}"
    )


def _runtime_plan_memory_context(
    plan: dict[str, Any],
    conversation: Mapping[str, Any],
    dependencies: ProfileChatExecutionDependencies,
    survey_context=None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    context = dict(plan.get("runtime_context") or {})
    if not bool(plan.get("memory_enabled")):
        return [], [], {}
    _progress(
        dependencies,
        phase="memory",
        event="rebuild_task_memory",
        detail={"task_id": str((current_runtime_task(plan) or {}).get("task_id") or "")},
    )
    guarded_chat = _CancellationGuardedClient(
        dependencies.chat_client, dependencies.should_cancel
    )
    memory_context = prepare_chat_memory(
        [],
        conversation.get("interaction_nodes", []),
        context.get("memory_state", {}),
        True,
        guarded_chat,
        dependencies.chat_descriptor.get("model", ""),
        request_kwargs=dict(
            dependencies.chat_descriptor.get("request_kwargs") or {}
        ),
        token_limit=dependencies.memory_token_limit,
        **({"survey_context": survey_context} if survey_context is not None else {}),
    )
    _check_cancel(dependencies.should_cancel)
    context.update(
        {
            "history": memory_context["history"],
            "prior_interactions": memory_context["prior_interactions"],
            "operational_summary": memory_context["operational_summary"],
            "memory_state": memory_context["memory_state"],
            "compacted": bool(
                context.get("compacted") or memory_context.get("compacted")
            ),
            "compaction_failed": bool(
                context.get("compaction_failed")
                or memory_context.get("compaction_failed")
            ),
        }
    )
    plan["runtime_context"] = context
    return (
        memory_context["history"],
        memory_context["prior_interactions"],
        memory_context["operational_summary"],
    )


def runtime_plan_result_payload(
    chat_result: Any, decomposition_retrieval: Any
) -> dict[str, Any]:
    result = {
        "response": chat_result.response,
        "conclusion": chat_result.conclusion,
        "reasoning_steps": [dict(step) for step in chat_result.reasoning_steps],
        "evidence_chain": list(chat_result.evidence_chain),
        "activated_pathway_ids": list(chat_result.activated_pathway_ids),
        "pathway_chain": list(chat_result.pathway_chain),
        "used_profile_fact_ids": list(chat_result.used_profile_fact_ids),
        "selected_profile_facts": [
            dict(fact) for fact in decomposition_retrieval.profile_facts
        ],
        "candidate_pathways": [
            dict(pathway) for pathway in chat_result.candidate_pathways
        ],
        "context_interactions": [
            dict(item) for item in chat_result.context_interactions
        ],
        "interaction_points": list(chat_result.interaction_points),
        "retrieval_diagnostics": decomposition_retrieval.diagnostics(),
        "validation_error": chat_result.validation_error,
    }
    if hasattr(chat_result, "survey_answer"):
        result["survey_answer"] = dict(chat_result.survey_answer)
    return result


def append_runtime_plan_interaction(
    conversation: dict[str, Any],
    plan: Mapping[str, Any],
    task: Mapping[str, Any],
    result_payload: Mapping[str, Any],
) -> str:
    next_sequence = int(conversation.get("next_interaction_seq", 1) or 1)
    interaction_id = f"q{next_sequence}"
    conversation["next_interaction_seq"] = next_sequence + 1
    conversation.setdefault("interaction_nodes", []).append(
        {
            "interaction_id": interaction_id,
            "question_text": task["instruction"],
            "response_text": result_payload["response"],
            "activated_pathway_ids": result_payload["activated_pathway_ids"],
            "pathway_chain": result_payload["pathway_chain"],
            "evidence_chain": result_payload["evidence_chain"],
            "used_profile_fact_ids": result_payload["used_profile_fact_ids"],
            "selected_profile_facts": result_payload["selected_profile_facts"],
            "candidate_pathways": result_payload["candidate_pathways"],
            "reasoning_steps": result_payload["reasoning_steps"],
            "conclusion": result_payload["conclusion"],
            "interaction_points": result_payload["interaction_points"],
            "context_interactions": result_payload["context_interactions"],
            "validation_error": result_payload["validation_error"],
            "retrieval_diagnostics": result_payload["retrieval_diagnostics"],
            "plan_id": plan["plan_id"],
            "task_id": task["task_id"],
            "task_kind": task["kind"],
            "task_title": task["title"],
            "created_at": _timestamp(),
            **({"survey_answer": dict(result_payload["survey_answer"])}
               if "survey_answer" in result_payload else {}),
        }
    )
    return interaction_id


def prepare_conversation_plan(
    conversation: Mapping[str, Any],
    *,
    prompt: str,
    memory_enabled: bool,
    dependencies: ProfileChatExecutionDependencies,
) -> dict[str, Any]:
    """Prepare the same master plan without mutating input on planner failure."""
    clean_prompt = str(prompt or "").strip()
    if not clean_prompt:
        raise ProfileChatPlanningFailed("The chat request cannot be empty")
    original = validate_profile_chat_conversation(conversation)
    working = copy.deepcopy(original)
    _check_cancel(dependencies.should_cancel)
    try:
        _progress(dependencies, phase="memory", event="prepare_plan_memory")
        guarded_chat = _CancellationGuardedClient(
            dependencies.chat_client, dependencies.should_cancel
        )
        memory_context = prepare_chat_memory(
            working["messages"],
            working["interaction_nodes"],
            working["memory_state"],
            bool(memory_enabled),
            guarded_chat,
            dependencies.chat_descriptor.get("model", ""),
            request_kwargs=dict(
                dependencies.chat_descriptor.get("request_kwargs") or {}
            ),
        )
        _check_cancel(dependencies.should_cancel)
        conversation_context = build_decomposition_conversation_context(
            memory_context["history"],
            memory_context["prior_interactions"],
            memory_context["operational_summary"],
        )
        _progress(dependencies, phase="planning", event="plan_request")
        planner = PlannerAgent(
            _CancellationGuardedClient(
                dependencies.planner_client, dependencies.should_cancel
            ),
            request_kwargs=dict(
                dependencies.planner_descriptor.get("request_kwargs") or {}
            ),
        )
        planner_result = planner.plan(
            clean_prompt,
            conversation_context=conversation_context,
            memory_enabled=bool(memory_enabled),
        )
        _check_cancel(dependencies.should_cancel)
        working["active_plan"] = create_runtime_master_plan(
            planner_result,
            original_request=clean_prompt,
            memory_enabled=bool(memory_enabled),
            runtime_context={
                "history": memory_context["history"],
                "prior_interactions": memory_context["prior_interactions"],
                "operational_summary": memory_context["operational_summary"],
                "memory_state": memory_context["memory_state"],
                "compacted": bool(memory_context.get("compacted")),
                "compaction_failed": bool(
                    memory_context.get("compaction_failed")
                ),
            },
        )
        return validate_profile_chat_conversation(working)
    except ProfileChatCancelled:
        raise
    except Exception as exc:
        if dependencies.should_cancel():
            raise ProfileChatCancelled(
                "Profile chat operation cancelled"
            ) from exc
        raise ProfileChatPlanningFailed(str(exc)) from exc


def prepare_preplanned_conversation(conversation, planner_result, *, original_request):
    """Attach an already validated shared plan to a fresh independent agent."""
    working = validate_profile_chat_conversation(conversation)
    if working.get("active_plan") is not None:
        raise PlannerValidationError("Conversation already has a plan")
    working["active_plan"] = create_runtime_master_plan(
        planner_result, original_request=original_request, memory_enabled=True,
        runtime_context={"history": [], "prior_interactions": [],
                         "operational_summary": {}, "memory_state": empty_chat_memory_state()},
    )
    return validate_profile_chat_conversation(working)


def execute_current_plan_task(
    conversation: Mapping[str, Any],
    *,
    frozen_profile: Mapping[str, Any],
    variable_names: list[str],
    pathways: list[dict[str, Any]],
    run_identity: str,
    agent_id: str,
    dependencies: ProfileChatExecutionDependencies,
    survey_question: Mapping[str, Any] | None = None,
    survey_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one task and return either a completed or failed checkpoint."""
    working = validate_profile_chat_conversation(conversation)
    plan = working.get("active_plan")
    if not isinstance(plan, dict):
        raise PlannerValidationError("Conversation has no active plan")
    task = current_runtime_task(plan)
    if task is None:
        raise PlannerValidationError("The runtime plan has no current task")
    if plan.get("status") == "failed":
        retry_runtime_task(plan)
        task = current_runtime_task(plan)
        assert task is not None
    elif task.get("status") == "running":
        fail_runtime_task(
            plan, "Task execution was interrupted before it could be committed."
        )
        retry_runtime_task(plan)
        task = current_runtime_task(plan)
        assert task is not None
    _check_cancel(dependencies.should_cancel)
    mark_runtime_task_running(plan)
    try:
        profile_values = project_profile_values(
            dict(frozen_profile), variable_names
        )
        history, prior_interactions, operational_summary = (
            _runtime_plan_memory_context(plan, working, dependencies, survey_context)
        )
        survey_memory = None
        if survey_context is not None:
            from pre_simulation.pathway_builder.survey.prompts import check_context, memory_payload
            check_context(survey_context)
            if survey_question is None:
                raise PlannerValidationError("Survey prompt context requires a current question")
            survey_memory = memory_payload(history, prior_interactions, operational_summary)
        conversation_context = build_decomposition_conversation_context(
            history, prior_interactions, operational_summary
        )
        task_prompt = _runtime_plan_task_prompt(plan, task)
        rag = ChatRAG(dependencies.rag_registry, dependencies.rag_settings)
        decomposition = DecompositionAgent(
            _CancellationGuardedClient(
                dependencies.decomposition_client,
                dependencies.should_cancel,
            ),
            rag,
            request_kwargs=dict(
                dependencies.decomposition_descriptor.get("request_kwargs") or {}
            ),
        )
        _progress(
            dependencies,
            phase="decomposition",
            event="decompose_and_retrieve",
            detail={"task_id": task["task_id"], "title": task["title"]},
        )
        _check_cancel(dependencies.should_cancel)
        decomposition_retrieval = decomposition.decompose_and_retrieve(
            task=task_prompt,
            profile_domains=variable_names,
            conversation_context=conversation_context,
            run_identity=run_identity,
            agent_id=agent_id,
            pathways=pathways,
            profile_values=profile_values,
            **({"survey_context": survey_context, "survey_question": dict(survey_question),
                "survey_memory": survey_memory} if survey_context is not None else {}),
        )
        _check_cancel(dependencies.should_cancel)
        _progress(
            dependencies,
            phase="answering",
            event="draft_grounded_answer",
            detail={"task_id": task["task_id"], "title": task["title"]},
        )
        chat_result = chat_agent_detailed(
            pathways,
            task_prompt,
            history,
            prior_interactions,
            _CancellationGuardedClient(
                dependencies.chat_client, dependencies.should_cancel
            ),
            request_kwargs=dict(
                dependencies.chat_descriptor.get("request_kwargs") or {}
            ),
            operational_summary=operational_summary,
            enumerated_pathways=decomposition_retrieval.enumerated_pathways,
            profile_facts=decomposition_retrieval.profile_facts,
            **({"survey_question": dict(survey_question)} if survey_question is not None else {}),
            **({"survey_context": survey_context} if survey_context is not None else {}),
        )
        _check_cancel(dependencies.should_cancel)
        if not chat_result.valid:
            raise PlannerValidationError(
                chat_result.validation_error or "Chat result validation failed."
            )
        result = runtime_plan_result_payload(chat_result, decomposition_retrieval)
        interaction_id = f"q{int(working.get('next_interaction_seq', 1) or 1)}"
        complete_runtime_task(
            plan,
            task_id=task["task_id"],
            result=result,
            interaction_id=interaction_id,
        )
        appended_id = append_runtime_plan_interaction(
            working, plan, task, result
        )
        if appended_id != interaction_id:
            raise PlannerValidationError("Interaction sequence changed unexpectedly")
        return validate_profile_chat_conversation(working)
    except ProfileChatCancelled:
        raise
    except Exception as exc:
        if dependencies.should_cancel():
            raise ProfileChatCancelled(
                "Profile chat operation cancelled"
            ) from exc
        fail_runtime_task(plan, exc)
        failed = validate_profile_chat_conversation(working)
        raise ProfileChatTaskFailed(str(exc), failed) from exc


def commit_runtime_plan_transcript(
    conversation: Mapping[str, Any], *, cancelled: bool = False
) -> dict[str, Any]:
    """Commit exactly one user/assistant exchange and clear the active plan."""
    working = validate_profile_chat_conversation(conversation)
    plan = working.get("active_plan")
    if not isinstance(plan, dict):
        raise PlannerValidationError("Conversation has no active plan")
    rendered = render_runtime_plan_markdown(
        plan, include_cancellation=bool(cancelled)
    )
    runtime_context = dict(plan.get("runtime_context") or {})
    working["memory_state"] = dict(
        runtime_context.get("memory_state") or empty_chat_memory_state()
    )
    if runtime_context.get("compacted"):
        working["messages"].append(
            {
                "role": "system",
                "content": (
                    "Earlier conversation content was summarized to keep the "
                    "chat running."
                ),
                "event_type": "memory_compaction",
                "ui_only": True,
                "created_at": _timestamp(),
            }
        )
    elif runtime_context.get("compaction_failed"):
        working["messages"].append(
            {
                "role": "system",
                "content": (
                    "Memory compaction was unavailable, so the conversation "
                    "continued with the most recent context that fit."
                ),
                "event_type": "memory_compaction_fallback",
                "ui_only": True,
                "created_at": _timestamp(),
            }
        )
    completed = [
        task for task in plan.get("tasks", []) if task.get("status") == "completed"
    ]
    activated_ids = sorted(
        {
            int(pathway_id)
            for task in completed
            for pathway_id in (task.get("result") or {}).get(
                "activated_pathway_ids", []
            )
        }
    )
    fact_ids = sorted(
        {
            str(fact_id)
            for task in completed
            for fact_id in (task.get("result") or {}).get(
                "used_profile_fact_ids", []
            )
        }
    )
    working["messages"].extend(
        [
            {
                "role": "user",
                "content": plan["original_request"],
                "plan_id": plan["plan_id"],
            },
            {
                "role": "assistant",
                "content": rendered,
                "plan_id": plan["plan_id"],
                "plan_title": plan["plan_title"],
                "plan_status": plan["status"],
                "planned_tasks": [dict(task) for task in completed],
                "activated_ids": activated_ids,
                "used_profile_fact_ids": fact_ids,
            },
        ]
    )
    working["active_plan"] = None
    return validate_profile_chat_conversation(working)


def cancel_and_commit_runtime_plan(
    conversation: Mapping[str, Any]
) -> dict[str, Any]:
    working = validate_profile_chat_conversation(conversation)
    plan = working.get("active_plan")
    if not isinstance(plan, dict):
        return working
    cancel_runtime_plan(plan)
    return commit_runtime_plan_transcript(working, cancelled=True)


__all__ = [
    "ProfileChatCancelled",
    "ProfileChatExecutionDependencies",
    "ProfileChatPlanningFailed",
    "ProfileChatTaskFailed",
    "append_runtime_plan_interaction",
    "cancel_and_commit_runtime_plan",
    "commit_runtime_plan_transcript",
    "execute_current_plan_task",
    "prepare_conversation_plan",
    "runtime_plan_result_payload",
]
