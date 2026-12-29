from __future__ import annotations

import copy
import json

import pytest

from simulation_engine.sub_agents.agent_responder import (
    AgentResponderValidationError,
    Agent_responder,
)
from simulation_engine.sub_agents.agent_responder_contract import (
    contract as responder_contract,
)
from simulation_engine.sub_agents.agent_task_planner import (
    AgentTaskPlannerValidationError,
    Agent_task_planner,
)


def authored_item(
    item_id: str,
    text: str,
    *,
    options: list[dict[str, str]] | None = None,
) -> dict:
    return {
        "item_id": item_id,
        "kind": "question",
        "text": text,
        "authored_subitem_ordinal": 1,
        "outcome_contract": {
            "mode": "catalogue",
            "options": options
            or [
                {"key": "YES", "label": "Yes"},
                {"key": "NO", "label": "No"},
            ],
        },
    }


def planner_context(items: list[dict]) -> dict:
    return {
        "task_planner_instructions": "Select every applicable authored item.",
        "responder_instructions": "Answer directly.",
        "decision_point": 2,
        "tick": 1,
        "ABM_snapshot": {},
        "network_snapshot": {},
        "recent_decision_points": [],
        "task": "Descriptive author context only.",
        "authored_items": items,
        "agent_id": "agent-1",
        "element_type": "Agent",
        "agent_type": "household",
    }


def completed_decision_point(decision_point: int) -> dict:
    return {
        "decision_point": decision_point,
        "records": [
            {
                "tick": decision_point,
                "answers": [
                    {
                        "task_id": "T1",
                        "kind": "question",
                        "title": "Choice",
                        "assignment": "Choose.",
                        "answer": f"Completed at DP{decision_point}.",
                    }
                ],
            }
        ],
    }


def test_planner_accepts_one_sanitized_chronological_history_list() -> None:
    context = planner_context([authored_item("A1", "Choose.")])
    context["decision_point"] = 7
    context["recent_decision_points"] = [
        completed_decision_point(decision_point)
        for decision_point in (2, 3, 5, 6)
    ]
    context["recent_decision_points"][0]["records"][0]["answers"][0][
        "answer"
    ] = "api_key=private-value Completed at DP2."

    planner = Agent_task_planner(context)
    projected = planner._planner_context()
    assert [
        item["decision_point"] for item in projected["recent_decision_points"]
    ] == [2, 3, 5, 6]
    assert "private-value" not in str(projected)
    assert "memory_view" not in projected
    assert "reasoning_memory" not in projected
    assert "previous_decision_point" not in projected
    prompt, _system_message = planner.read_contract()
    assert prompt.count('"recent_decision_points"') == 1


@pytest.mark.parametrize(
    "mutate, error",
    [
        (
            lambda value: value.update(
                recent_decision_points=[
                    completed_decision_point(dp) for dp in range(1, 7)
                ]
            ),
            "cannot contain more than 5",
        ),
        (
            lambda value: value.update(
                recent_decision_points=[
                    completed_decision_point(2),
                    completed_decision_point(2),
                ]
            ),
            "unique and strictly ascending",
        ),
        (
            lambda value: value.update(
                recent_decision_points=[
                    completed_decision_point(3),
                    completed_decision_point(2),
                ]
            ),
            "unique and strictly ascending",
        ),
        (
            lambda value: value.update(
                recent_decision_points=[completed_decision_point(1)]
            ),
            "entry is malformed",
        ),
        (
            lambda value: value.update(
                recent_decision_points=[
                    {
                        "decision_point": 6,
                        "records": [{"tick": 6, "answers": []}],
                    }
                ]
            ),
            "answers must be non-empty",
        ),
    ],
)
def test_planner_rejects_invalid_recent_decision_history(
    mutate,
    error: str,
) -> None:
    context = planner_context([authored_item("A1", "Choose.")])
    context["decision_point"] = 7
    mutate(context)
    with pytest.raises(ValueError, match=error):
        Agent_task_planner(context)._planner_context()


def test_planner_rejects_removed_singular_history_field() -> None:
    context = planner_context([authored_item("A1", "Choose.")])
    context.pop("recent_decision_points")
    context["previous_decision_point"] = None
    with pytest.raises(ValueError, match="previous_decision_point is unsupported"):
        Agent_task_planner(context)._planner_context()


def test_planner_keeps_routed_tasks_literal_and_identity_private() -> None:
    items = [
        authored_item("A1", "Choose whether to evacuate."),
        authored_item("A2", "Choose whether to evacuate."),
    ]
    response = {
        "highlevel_plan": {
            "plan_title": "Choices",
            "tasks": [
                {
                    "task_id": "T1",
                    "authored_item_id": "A2",
                    "kind": "question",
                    "title": "Second choice",
                    "instruction": "Choose now.",
                    "outcome_contract": {
                        "mode": "catalogue",
                        "options": [{"key": "YES", "label": "Yes"}],
                    },
                },
                {
                    "task_id": "T2",
                    "authored_item_id": "A1",
                    "kind": "question",
                    "title": "First choice",
                    "instruction": "Choose for the current context.",
                    "outcome_contract": {
                        "mode": "catalogue",
                        "options": [{"key": "NO", "label": "No"}],
                    },
                },
            ],
        }
    }
    planner = Agent_task_planner(
        planner_context(items),
        llm=lambda _payload: response,
    )
    tasks = planner.plan_task()["tasks"]
    assert [task["authored_item_id"] for task in tasks] == ["A2", "A1"]
    assert tasks == response["highlevel_plan"]["tasks"]
    assert set(tasks[0]) == {
        "task_id",
        "authored_item_id",
        "kind",
        "title",
        "instruction",
        "outcome_contract",
    }
    runtime = planner.task_runtime_metadata
    assert runtime["T1"]["answer_slot_id"] != runtime["T2"]["answer_slot_id"]
    assert runtime["T1"]["answer_slot_basis"]["source_occurrence"] == 2
    assert runtime["T2"]["answer_slot_basis"]["source_occurrence"] == 1
    assert tasks[0]["outcome_contract"]["options"] == [
        {"key": "YES", "label": "Yes"}
    ]


def test_planner_requires_complete_executable_task_shape() -> None:
    planner = Agent_task_planner(
        planner_context([authored_item("A1", "Choose.")]),
    )
    with pytest.raises(AgentTaskPlannerValidationError, match="must contain exactly"):
        planner._validate_highlevel_plan(
            {
                "highlevel_plan": {
                    "plan_title": "Choice",
                    "tasks": [
                        {
                            "task_id": "T1",
                            "authored_item_id": "A1",
                            "kind": "question",
                            "title": "Choice",
                            "instruction": "Choose.",
                        }
                    ],
                }
            }
        )


def responder(
    *,
    task_id: str = "T1",
    ledger: list[dict] | None = None,
    instruction: str = "Choose whether to evacuate.",
) -> Agent_responder:
    return Agent_responder(
        {
            "agent_id": "agent-1",
            "decision_context_id": "ctx",
            "current_task": {
                "task_id": task_id,
                "authored_item_id": "A1",
                "kind": "question",
                "title": "Evacuation choice",
                "instruction": instruction,
                "outcome_contract": {
                    "mode": "catalogue",
                    "options": [
                        {"key": "EVACUATE", "label": "Evacuate"},
                        {"key": "WAIT", "label": "Wait"},
                    ],
                },
            },
            "answer_ledger": ledger or [],
            "grounding_package": {
                "evidence": {
                    "profile_facts": [],
                    "pathways": [],
                }
            },
            "memory_view": [],
            "surroundings": [],
            "responder_instructions": "Answer directly.",
        }
    )


def graph_responder() -> Agent_responder:
    return Agent_responder(
        {
            "agent_id": "agent-1",
            "decision_context_id": "ctx",
            "current_task": {
                "task_id": "T2",
                "authored_item_id": "A2",
                "kind": "question",
                "title": "Preparation choice",
                "instruction": "Choose whether to prepare.",
                "outcome_contract": {
                    "mode": "catalogue",
                    "options": [
                        {"key": "PREPARE", "label": "Prepare"},
                        {"key": "WAIT", "label": "Wait"},
                    ],
                },
            },
            "answer_ledger": [
                {
                    "ledger_id": "L1",
                    "source_answer_unit_id": "ctx::T1",
                    "source_task_id": "T1",
                    "source_answer_slot_id": "slot_" + "1" * 24,
                    "answer_key": "TRANSPORT_LIMITED",
                    "answer_raw": "Leaving later requires more preparation.",
                    "authority": "answer_ledger",
                }
            ],
            "grounding_package": {
                "evidence": {
                    "profile_facts": [
                        {
                            "fact_id": "V1",
                            "domain": "mobility",
                            "value": "limited",
                            "role": "context",
                        }
                    ],
                    "pathways": [
                        {
                            "pid": 1,
                            "kind": "pathway",
                            "depth": 1,
                            "label": "precaution before urgency",
                            "variables": ["risk", "mobility"],
                            "mechanism": (
                                "Elevated but non-immediate risk and constrained "
                                "response capacity favour early preparation."
                            ),
                        }
                    ],
                }
            },
            "memory_view": [],
            "surroundings": [
                {
                    "surrounding_id": "SURR1",
                    "source": "ABM",
                    "path": "ABM.current_subgrid[1]",
                    "value": {"risk": "elevated"},
                    "prompt_text": (
                        "[SURR1] Current risk is elevated but not immediate."
                    ),
                }
            ],
            "responder_instructions": "Answer directly.",
        }
    )


def graph_response() -> dict:
    return {
        "outcome": {"key": "PREPARE", "label": "Prepare"},
        "story": "I will prepare now while continuing to monitor the risk.",
        "evidence_chain": ["SURR1", "L1", "V1", "P1"],
        "reasoning_steps": [
            {
                "evidence_id": "SURR1",
                "stage": "framing",
                "contribution": (
                    "The current elevated but non-immediate risk establishes "
                    "the broad response frame."
                ),
            },
            {
                "evidence_id": "L1",
                "stage": "narrowing",
                "contribution": (
                    "The earlier answer records a preparation concern that "
                    "remains relevant to the current elevated-risk frame."
                ),
            },
            {
                "evidence_id": "V1",
                "stage": "narrowing",
                "contribution": (
                    "Limited mobility develops the same frame by making a "
                    "later urgent response harder."
                ),
            },
            {
                "evidence_id": "P1",
                "stage": "decision",
                "contribution": (
                    "The precautionary mechanism connects the current elevated risk "
                    "and response constraint, closing the argument for "
                    "preparation."
                ),
            },
        ],
    }


def test_responder_contract_defines_argument_graph_without_linear_dependency() -> None:
    payload = responder_contract()
    assert set(payload) == {"system_message", "prompt"}
    prompt = payload["prompt"]
    normalized = " ".join(prompt.casefold().split())

    assert prompt.count("{{task}}") == 1
    assert "f -> {n1, n2, ..., nk} -> d => o" in normalized
    assert normalized.index("task interpretation") < normalized.index("f — frame")
    assert "f means framing evidence" in normalized
    assert "each narrowing contribution develops f or an earlier narrowing contribution" in normalized
    assert "do not need to develop the immediately preceding item" in normalized
    assert "order supporting premises before contributions that depend on them" in normalized
    assert "explain each item's contribution to the developing argument" in normalized
    assert "each narrowing step must build on the preceding steps" not in normalized


def test_responder_accepts_topologically_serialized_parallel_narrowing() -> None:
    parsed = graph_responder().parse_response(graph_response())

    assert set(parsed) == {
        "outcome",
        "story",
        "evidence_chain",
        "reasoning_steps",
    }
    assert parsed["evidence_chain"] == ["SURR1", "L1", "V1", "P1"]
    assert [step["stage"] for step in parsed["reasoning_steps"]] == [
        "framing",
        "narrowing",
        "narrowing",
        "decision",
    ]
    assert all(
        set(step) == {"evidence_id", "stage", "contribution"}
        for step in parsed["reasoning_steps"]
    )


def test_responder_graph_redesign_rejects_wire_contract_regressions() -> None:
    response = graph_response()
    response["edges"] = []
    with pytest.raises(AgentResponderValidationError, match="must contain only"):
        graph_responder().parse_response(response)

    unsupported_status = graph_response()
    unsupported_status["answer_status"] = "unable_to_answer"
    with pytest.raises(AgentResponderValidationError, match="must contain only"):
        graph_responder().parse_response(unsupported_status)

    duplicate = graph_response()
    duplicate["evidence_chain"][2] = "L1"
    duplicate["reasoning_steps"][2]["evidence_id"] = "L1"
    with pytest.raises(AgentResponderValidationError, match="Duplicate evidence ID"):
        graph_responder().parse_response(duplicate)

    unknown = graph_response()
    unknown["evidence_chain"][2] = "V2"
    unknown["reasoning_steps"][2]["evidence_id"] = "V2"
    with pytest.raises(AgentResponderValidationError, match="Unknown evidence ID"):
        graph_responder().parse_response(unknown)

    wrong_stage = graph_response()
    wrong_stage["reasoning_steps"][1]["stage"] = "decision"
    with pytest.raises(AgentResponderValidationError, match="stage must be 'narrowing'"):
        graph_responder().parse_response(wrong_stage)


def test_responder_requires_exact_outcome_and_allows_empty_chain() -> None:
    parsed = responder().parse_response(
        {
            "outcome": {"key": "EVACUATE", "label": "Evacuate"},
            "story": "I will evacuate.",
            "evidence_chain": [],
            "reasoning_steps": [],
        }
    )
    assert parsed["outcome"] == {"key": "EVACUATE", "label": "Evacuate"}
    assert parsed["evidence_chain"] == []

    with pytest.raises(AgentResponderValidationError, match="exactly match"):
        responder().parse_response(
            {
                "outcome": {"key": "EVACUATE", "label": "Leave"},
                "story": "I will evacuate.",
                "evidence_chain": [],
                "reasoning_steps": [],
            }
        )


def test_responder_can_answer_exact_historical_question_from_ledger() -> None:
    ledger = [
        {
            "ledger_id": "L1",
            "source_answer_unit_id": "ctx::T1",
            "source_task_id": "T1",
            "source_answer_slot_id": "slot_" + "1" * 24,
            "answer_key": "EVACUATE",
            "answer_raw": "I will evacuate.",
            "authority": "answer_ledger",
        }
    ]
    worker = responder(
        task_id="T2", ledger=ledger,
        instruction="Which option did you select in the earlier task T1?",
    )
    parsed = worker.parse_response(
        {
            "outcome": {"key": "EVACUATE", "label": "Evacuate"},
            "story": "My earlier choice was to evacuate.",
            "evidence_chain": ["L1"],
            "reasoning_steps": [
                {
                    "evidence_id": "L1",
                    "stage": "decision",
                    "contribution": "The ledger directly records the earlier choice requested by this question.",
                }
            ],
        }
    )
    assert parsed["evidence_chain"] == ["L1"]


def test_responder_installed_prompt_generation_and_correction_preserve_context() -> None:
    """Exercise the real call/parser boundary, without evaluating model semantics."""
    worker = graph_responder()
    before = copy.deepcopy(worker.variables)
    expected = graph_response()
    expected["story"] = "I choose to prepare now.\n\nI will continue to monitor the risk."
    malformed = copy.deepcopy(expected)
    malformed["outcome"]["label"] = "An unauthored label"
    responses = iter([json.dumps(malformed), json.dumps(expected)])
    calls = []

    def fixture_llm(payload):
        calls.append(copy.deepcopy(payload))
        return next(responses)

    worker.llm = fixture_llm
    assert worker.generate_response() == expected
    assert [attempt["status"] for attempt in worker.attempts] == ["error", "ok"]
    assert len(calls) == 2
    assert "Correction required" not in calls[0]["prompt"]
    assert "Correction required" in calls[1]["prompt"]
    assert "outcome key and label must exactly match" in calls[1]["prompt"]
    for call in calls:
        assert call["system_message"] == responder_contract()["system_message"]
        assert "F means framing evidence" in call["prompt"]
        assert call["prompt"].count("CURRENT RESPONDER CONTEXT") == 1
        assert "{{task}}" not in call["prompt"]
        encoded = call["prompt"].split("CURRENT RESPONDER CONTEXT\n\n", 1)[1]
        context, _ = json.JSONDecoder().raw_decode(encoded)
        assert context == worker._prompt_context()
        assert list(context)[-1] == "current_task"
        assert context["agent_id"] == "agent-1"
        assert len(context["answer_ledger"]) == 1
        assert len(context["profile_facts"]) == len(context["pathways"]) == 1
    assert worker.variables == before


@pytest.mark.parametrize("story, error", [
    ("First.\n\nSecond.\n\nThird.", "one or two"),
    ("V1 determines my answer.", "evidence ID"),
    ("The pathway determines my answer.", "internal marker"),
])
def test_responder_keeps_simulation_story_restrictions(story, error) -> None:
    value = graph_response()
    value["story"] = story
    with pytest.raises(AgentResponderValidationError, match=error):
        graph_responder().parse_response(value)
