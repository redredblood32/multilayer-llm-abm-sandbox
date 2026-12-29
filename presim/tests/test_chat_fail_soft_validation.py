from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
import json
from pathlib import Path
import sys

import pytest


PRESIM_ROOT = Path(__file__).resolve().parents[1]
if str(PRESIM_ROOT) not in sys.path:
    sys.path.insert(0, str(PRESIM_ROOT))

from pre_simulation.pathway_builder.agents.chat_agent import (
    CHAT_VALIDATION_ERROR_RESPONSE,
    ChatAgent,
    ChatResult,
    _parse_chat_result,
    _parse_chat_tool,
)
from pre_simulation.pathway_builder.agents.planner_agent import (
    PlannerResult,
    PlannerTask,
    complete_runtime_task,
    create_runtime_master_plan,
    mark_runtime_task_running,
)
from pre_simulation.pathway_builder.profile_chat import execution_runtime
from pre_simulation.pathway_builder.profile_chat.execution_runtime import (
    ProfileChatExecutionDependencies,
    ProfileChatTaskFailed,
    execute_current_plan_task,
)
from pre_simulation.pathway_builder.profile_chat.models import (
    new_profile_chat_conversation,
)


def _payload(**overrides) -> str:
    value = {
        "evidence_chain": ["P1", "V1"],
        "reasoning_steps": [
            {
                "evidence_id": "P1",
                "stage": "framing",
                "contribution": "The pathway provides the broad frame.",
            },
            {
                "evidence_id": "V1",
                "stage": "decision",
                "contribution": "The profile fact resolves the choice.",
            },
        ],
        "conclusion": "I would choose the safer option.",
        "context_interactions": [],
        "interaction_points": [],
        "response": "I would choose the safer option.",
    }
    value.update(overrides)
    return json.dumps(value)


def _parse(raw_response: str) -> ChatResult:
    return _parse_chat_result(
        raw_response,
        {1, 2},
        valid_profile_fact_ids={"V1", "V2"},
    )


def test_visible_profile_words_ids_and_assignments_do_not_fail() -> None:
    result = _parse(
        _payload(
            reasoning_steps=[
                {
                    "evidence_id": "V1",
                    "stage": "unexpected",
                    "contribution": "income: stable, so V1 supports the choice.",
                },
                {
                    "evidence_id": "P1",
                    "stage": "also_unexpected",
                    "contribution": "Pathway #1 makes the trade-off explicit.",
                },
            ],
            conclusion="My income would affect the decision.",
            response="My income = stable, and P1 reflects how I decide.",
        )
    )

    assert result.valid
    assert result.response == "My income = stable, and P1 reflects how I decide."
    assert [step["evidence_id"] for step in result.reasoning_steps] == [
        "P1",
        "V1",
    ]
    assert [step["stage"] for step in result.reasoning_steps] == [
        "framing",
        "decision",
    ]


def test_optional_metadata_is_sanitized_without_discarding_response() -> None:
    result = _parse(
        _payload(
            evidence_chain=["P1", "V1", "P999", "bad", "P1", "V2"],
            reasoning_steps=[
                "not an object",
                {
                    "evidence_id": "P999",
                    "stage": "decision",
                    "contribution": "Invented evidence.",
                },
                {
                    "evidence_id": "V2",
                    "stage": "wrong",
                    "contribution": "A later valid contribution.",
                },
                {
                    "evidence_id": "P1",
                    "stage": "wrong",
                    "contribution": "A first valid contribution.",
                },
                {
                    "evidence_id": "P1",
                    "stage": "wrong",
                    "contribution": "Duplicate contribution.",
                },
                {"evidence_id": "V1", "contribution": ""},
            ],
            candidate_pathways=[
                "bad candidate",
                {
                    "pid": 999,
                    "role": "invented",
                    "disposition": "selected",
                    "assessment": "Should be ignored.",
                },
            ],
        )
    )

    assert result.evidence_chain == ["P1", "V1", "V2"]
    assert result.pathway_chain == [1]
    assert result.activated_pathway_ids == [1]
    assert result.used_profile_fact_ids == ["V1", "V2"]
    assert [step.get("evidence_id") for step in result.reasoning_steps] == [
        "P1",
        "V2",
    ]
    assert [step["stage"] for step in result.reasoning_steps] == [
        "framing",
        "decision",
    ]
    assert result.candidate_pathways == [
        {
            "pid": 1,
            "role": "framing",
            "disposition": "selected",
            "assessment": "A first valid contribution.",
        }
    ]
    serialized = json.dumps(result.__dict__)
    assert "P999" not in serialized
    assert "Invented evidence" not in serialized


def test_malformed_reasoning_can_leave_an_empty_trace() -> None:
    result = _parse(
        _payload(
            reasoning_steps={"not": "a list"},
            response="A usable answer survives.",
            conclusion="",
        )
    )

    assert result.response == "A usable answer survives."
    assert result.conclusion == result.response
    assert result.reasoning_steps == []
    assert result.candidate_pathways == []
    assert result.evidence_chain == ["P1", "V1"]


def test_conclusion_is_used_when_response_is_missing() -> None:
    result = _parse(_payload(response="", conclusion="A usable conclusion."))
    assert result.response == "A usable conclusion."
    assert result.conclusion == "A usable conclusion."


def test_mismatched_legacy_lists_are_normalized_from_pathway_order() -> None:
    result = _parse(
        json.dumps({
            "activated_pathway_ids": [2, 1, 999],
            "pathway_chain": [1, 1, 999],
            "reasoning_steps": [
                {"pid": 2, "stage": "framing", "contribution": "Ignored."},
                {"pid": 1, "stage": "other", "contribution": "Used."},
            ],
            "conclusion": "Legacy conclusion.",
            "response": "Legacy response.",
        })
    )

    assert result.evidence_chain == ["P1"]
    assert result.activated_pathway_ids == [1]
    assert result.pathway_chain == [1]
    assert result.reasoning_steps == [
        {"stage": "decision", "contribution": "Used.", "pid": 1}
    ]


class _ResponseClient:
    structured_output_mode = "prompt_json"

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.call_count = 0

    def generate(self, *_args, **_kwargs) -> str:
        response = self.responses[self.call_count]
        self.call_count += 1
        return response


def _answer_detailed(client: _ResponseClient) -> ChatResult:
    return ChatAgent(client).answer_detailed(
        [],
        "What would you do?",
        [],
        [],
        enumerated_pathways=[{
            "pid": 1,
            "kind": "pathway",
            "label": "income",
            "reasoning": "Income shapes the available trade-offs.",
            "variables": ["income"],
            "group_size": 1,
            "source_item_index": 0,
            "mechanism_index": 0,
        }],
        profile_facts=[{
            "fact_id": "V1",
            "domain": "income",
            "value": "stable",
            "role": "context",
        }],
    )


def test_presentation_defects_complete_without_a_retry() -> None:
    client = _ResponseClient([
        _payload(
            reasoning_steps=[
                {
                    "evidence_id": "V1",
                    "stage": "decision",
                    "contribution": "income: stable",
                },
                {
                    "evidence_id": "P1",
                    "stage": "framing",
                    "contribution": "P1 is relevant.",
                },
            ],
            response="My income affects this decision.",
        )
    ])

    result = _answer_detailed(client)

    assert result.valid
    assert client.call_count == 1


def test_only_unusable_structured_output_consumes_the_retry() -> None:
    client = _ResponseClient([
        json.dumps({"evidence_chain": [], "response": "", "conclusion": ""}),
        _payload(response="Recovered on the retry."),
    ])

    result = _answer_detailed(client)

    assert result.valid
    assert result.response == "Recovered on the retry."
    assert client.call_count == 2


def test_repeated_unusable_output_returns_the_controlled_failure() -> None:
    invalid = json.dumps({"evidence_chain": [], "response": "", "conclusion": ""})
    client = _ResponseClient([invalid, invalid])

    result = _answer_detailed(client)

    assert not result.valid
    assert result.response == CHAT_VALIDATION_ERROR_RESPONSE
    assert "usable response or conclusion" in result.validation_error
    assert client.call_count == 2


def test_legacy_tuple_adapter_keeps_its_public_shape() -> None:
    result = _parse_chat_tool(
        _payload(response="Legacy adapter response."),
        {1},
        valid_profile_fact_ids={"V1"},
    )
    assert len(result) == 5
    assert result[0] == [1]
    assert result[1] == [1]
    assert result[4] == "Legacy adapter response."


def test_chat_result_public_fields_remain_unchanged() -> None:
    assert [item.name for item in fields(ChatResult)] == [
        "activated_pathway_ids",
        "pathway_chain",
        "used_profile_fact_ids",
        "evidence_chain",
        "candidate_pathways",
        "context_interactions",
        "interaction_points",
        "response",
        "reasoning_steps",
        "conclusion",
        "valid",
        "validation_error",
    ]


class _RuntimeRetrieval:
    enumerated_pathways = []
    profile_facts = []

    @staticmethod
    def diagnostics() -> dict:
        return {"source": "test"}


class _RuntimeDecompositionAgent:
    def __init__(self, *_args, **_kwargs) -> None:
        pass

    @staticmethod
    def decompose_and_retrieve(**_kwargs) -> _RuntimeRetrieval:
        return _RuntimeRetrieval()


def _runtime_dependencies(monkeypatch, chat_result: ChatResult):
    monkeypatch.setattr(execution_runtime, "ChatRAG", lambda *_args: object())
    monkeypatch.setattr(
        execution_runtime, "DecompositionAgent", _RuntimeDecompositionAgent
    )
    monkeypatch.setattr(
        execution_runtime,
        "chat_agent_detailed",
        lambda *_args, **_kwargs: chat_result,
    )
    descriptor = {"provider": "test", "model": "test", "request_kwargs": {}}
    return ProfileChatExecutionDependencies(
        planner_client=object(),
        decomposition_client=object(),
        chat_client=object(),
        planner_descriptor=descriptor,
        decomposition_descriptor=descriptor,
        chat_descriptor=descriptor,
        rag_registry=object(),
        rag_settings=object(),
    )


def _conversation_with_plan(plan: dict, *, next_sequence: int = 1) -> dict:
    conversation = new_profile_chat_conversation(
        project_id="1",
        completed_run_id="run_1",
        agent_id="agent-1",
        source_profile_fingerprint="source",
    )
    conversation["active_plan"] = plan
    conversation["next_interaction_seq"] = next_sequence
    return conversation


def _two_task_plan() -> dict:
    return create_runtime_master_plan(
        PlannerResult(
            plan_title="Two tasks",
            tasks=[
                PlannerTask("T1", "question", "First", "Answer first"),
                PlannerTask("T2", "question", "Second", "Answer second"),
            ],
        ),
        original_request="Answer both",
        memory_enabled=False,
    )


def test_sanitized_result_completes_and_appends_the_planned_task(
    monkeypatch,
) -> None:
    result = _parse(
        _payload(
            evidence_chain=["P1", "P999", "P1"],
            reasoning_steps="malformed optional trace",
            candidate_pathways=[{"pid": 999}],
            response="The usable answer is committed.",
        )
    )
    dependencies = _runtime_dependencies(monkeypatch, result)
    plan = create_runtime_master_plan(
        PlannerResult(
            plan_title="One task",
            tasks=[PlannerTask("T1", "question", "Only", "Answer it")],
        ),
        original_request="Answer it",
        memory_enabled=False,
    )
    conversation = execute_current_plan_task(
        _conversation_with_plan(plan),
        frozen_profile={"income": "stable"},
        variable_names=["income"],
        pathways=[],
        run_identity="source",
        agent_id="agent-1",
        dependencies=dependencies,
    )

    completed_plan = conversation["active_plan"]
    assert completed_plan["status"] == "completed"
    assert completed_plan["tasks"][0]["status"] == "completed"
    assert completed_plan["tasks"][0]["result"]["evidence_chain"] == ["P1"]
    assert conversation["interaction_nodes"][0]["response_text"] == (
        "The usable answer is committed."
    )
    assert set(completed_plan["tasks"][0]["result"]) == {
        "response",
        "conclusion",
        "reasoning_steps",
        "evidence_chain",
        "activated_pathway_ids",
        "pathway_chain",
        "used_profile_fact_ids",
        "selected_profile_facts",
        "candidate_pathways",
        "context_interactions",
        "interaction_points",
        "retrieval_diagnostics",
        "validation_error",
    }


def test_critical_chat_failure_preserves_completed_planned_tasks(
    monkeypatch,
) -> None:
    plan = _two_task_plan()
    mark_runtime_task_running(plan)
    complete_runtime_task(
        plan,
        task_id="T1",
        result={"response": "Completed result"},
        interaction_id="q1",
    )
    completed_snapshot = deepcopy(plan["tasks"][0])
    dependencies = _runtime_dependencies(
        monkeypatch,
        ChatResult(
            response=CHAT_VALIDATION_ERROR_RESPONSE,
            valid=False,
            validation_error="No usable structured response.",
        ),
    )

    with pytest.raises(ProfileChatTaskFailed) as caught:
        execute_current_plan_task(
            _conversation_with_plan(plan, next_sequence=2),
            frozen_profile={"income": "stable"},
            variable_names=["income"],
            pathways=[],
            run_identity="source",
            agent_id="agent-1",
            dependencies=dependencies,
        )

    failed_plan = caught.value.conversation["active_plan"]
    assert failed_plan["status"] == "failed"
    assert failed_plan["tasks"][0] == completed_snapshot
    assert failed_plan["tasks"][1]["status"] == "failed"
    assert failed_plan["current_task_index"] == 1
