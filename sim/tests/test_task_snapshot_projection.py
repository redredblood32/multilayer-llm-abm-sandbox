from __future__ import annotations

from copy import deepcopy
import json
from typing import Any

import pytest

from reflection_engine.Reflection_engine_main import comparability_ingestion as ci
from simulation_engine.runtime.simulation_engine_v1_active_dev import Agent
from simulation_engine.runtime.reflection_ingestion_collector import (
    ReflectionIngestionCollector,
)
from simulation_engine.contracts.reflection_v2_contract import canonical_json_sha256
from simulation_engine.sub_agents.agent_decomposition import Agent_decomposition
from simulation_engine.sub_agents.agent_memory import project_answer_ledger_for_prompt
from simulation_engine.sub_agents.agent_responder import (
    AgentResponderValidationError,
    Agent_responder,
    normalize_surroundings,
)
from simulation_engine.sub_agents.agent_task_planner import Agent_task_planner
from simulation_engine.sub_agents.agent_tool_execution import Agent_tool_execution
from simulation_engine.sub_agents.agent_tool_planner import Agent_tool_planner
from simulation_engine.sub_agents.pathway_retrieval import PathwayRetrievalResult
from simulation_engine.sub_agents.task_planner_contract import contract


FULL_TASK_CANARY = "PRIVATE_FULL_AUTHORED_TASK_CANARY"
PLANNER_INSTRUCTION_CANARY = "PRIVATE_PLANNER_INSTRUCTION_CANARY"
SOURCE_TEXT_CANARY = "PRIVATE_A1_SOURCE_TEXT_CANARY"
RED_ITEM_CANARY = "INACTIVE_RED_OUTCOME_CANARY"
BLUE_OUTCOME_CANARY = "INACTIVE_BLUE_OUTCOME_CANARY"
BLUE_FUTURE_CANARY = "PRIVATE_FUTURE_TASK_CANARY"
PLANNER_DIAGNOSTIC_CANARY = "PRIVATE_PLANNER_DIAGNOSTIC_CANARY"
SELECTED_INSTRUCTION = (
    "What protective action will you take now? Choose NO_ACTION, "
    "PREPARE_SUPPLIES, or EARLY_EVACUATE."
)

ROUTED_OUTCOME_CONTRACT = {
    "mode": "catalogue",
    "options": [
        {"key": "NO_ACTION", "label": "No action"},
        {"key": "PREPARE_SUPPLIES", "label": "Prepare supplies"},
        {"key": "EARLY_EVACUATE", "label": "Evacuate early"},
    ],
}

ROUTED_TASK = {
    "task_id": "T1",
    "authored_item_id": "A1",
    "kind": "question",
    "title": "Protective action",
    "instruction": SELECTED_INSTRUCTION,
    "outcome_contract": ROUTED_OUTCOME_CONTRACT,
}

SHARING_INSTRUCTION = "Would you like to share your decision now?"
SHARING_TASK = {
    "task_id": "T2",
    "authored_item_id": "A2",
    "kind": "question",
    "title": "Decision sharing",
    "instruction": SHARING_INSTRUCTION,
    "outcome_contract": {
        "mode": "catalogue",
        "options": [
            {"key": "SHARING", "label": "Share"},
            {"key": "NOT_SHARING", "label": "Do not share"},
        ],
    },
}

ABM_SNAPSHOT = {
    "access_scope": "personal",
    "current_subgrid": {
        "subgrid_id": 10,
        "attributes": {
            "subgrid_colour": "yellow",
            "flood_depth": "moderate",
        },
    },
}
NETWORK_SNAPSHOT = {
    "connected_elements": [
        {
            "id": "receiver-1",
            "attributes": {
                "narrative": "Local receiver",
                "status": "available",
            },
        }
    ]
}


def _item(
    item_id: str,
    text: str,
    options: list[tuple[str, str]],
) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "kind": "question",
        "text": text,
        "authored_subitem_ordinal": 1,
        "outcome_contract": {
            "mode": "catalogue",
            "options": [
                {"key": key, "label": label} for key, label in options
            ],
        },
    }


def _prompt_design() -> dict[str, Any]:
    return {
        "schema_version": "simulation_agent_prompt_design.v3",
        "task_planner_instructions": (
            f"{PLANNER_INSTRUCTION_CANARY}: route A1's outcomes by current "
            "subgrid colour. The future A2 is inactive at this decision point."
        ),
        "responder_instructions": "Answer only the selected task.",
        "authored_task": (
            f"{FULL_TASK_CANARY}. Yellow asks for protective action; red asks "
            "about evacuation; blue asks for confirmation."
        ),
        "authored_items": [
            _item(
                "A1",
                (
                    f"{SOURCE_TEXT_CANARY}: What protective action will you "
                    "take now? Yellow permits NO_ACTION, PREPARE_SUPPLIES, or "
                    "EARLY_EVACUATE; red permits STAY or EVACUATE; blue permits "
                    "YES or NO."
                ),
                [
                    ("NO_ACTION", "No action"),
                    ("PREPARE_SUPPLIES", "Prepare supplies"),
                    ("EARLY_EVACUATE", "Evacuate early"),
                    ("STAY", f"Stay ({RED_ITEM_CANARY})"),
                    ("EVACUATE", f"Evacuate ({RED_ITEM_CANARY})"),
                    ("YES", f"Yes ({BLUE_OUTCOME_CANARY})"),
                    ("NO", f"No ({BLUE_OUTCOME_CANARY})"),
                ],
            ),
            _item(
                "A2",
                f"{BLUE_FUTURE_CANARY}: Share the future decision?",
                [("SHARING", "Share"), ("NOT_SHARING", "Do not share")],
            ),
        ],
    }


def _agent(
    *,
    abm_snapshot: dict[str, Any] | None = ABM_SNAPSHOT,
    network_snapshot: dict[str, Any] = NETWORK_SNAPSHOT,
) -> Agent:
    agent = Agent(
        id="agent-1",
        agent_type="household",
        profile={"risk tolerance": "cautious"},
        ABM_snapshot=deepcopy(abm_snapshot),
        network=deepcopy(network_snapshot),
        agent_prompt_design=_prompt_design(),
    )
    # Temporal state remains processor-owned and is deliberately not added to
    # the prompt-facing ABM projection.
    agent.ABM_snapshot_temporal = {"decision_point": 1, "tick": 1}
    return agent


class _CapturingRetriever:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def retrieve(self, **kwargs: Any) -> PathwayRetrievalResult:
        self.calls.append(deepcopy(kwargs))
        return PathwayRetrievalResult(
            queries=list(kwargs["queries"]),
            status="captured",
            pathspace_count=0,
        )


def _roles(captured_payloads: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    def capture(role: str, response: dict[str, Any]):
        def llm(payload: dict[str, Any]) -> dict[str, Any]:
            captured_payloads.setdefault(role, []).append(deepcopy(payload))
            return deepcopy(response)

        return llm

    return {
        "task_planner": capture(
            "task_planner",
            {
                "highlevel_plan": {
                    "plan_title": "Current protective action",
                    "tasks": [
                        {
                            **ROUTED_TASK,
                        }
                    ],
                }
            },
        ),
        "decomposition": capture(
            "decomposition",
            {
                "decomposition": {
                    "profile_fields": [
                        {"domain": "risk tolerance", "role": "context"}
                    ],
                    "queries": [
                        {
                            "query_id": "Q1",
                            "domains": ["risk tolerance"],
                            "question": (
                                "How could risk tolerance shape the selected "
                                "protective action?"
                            ),
                        }
                    ],
                }
            },
        ),
        "responder": capture(
            "responder",
            {
                "outcome": {
                    "key": "PREPARE_SUPPLIES",
                    "label": "Prepare supplies",
                },
                "story": "I will prepare supplies now.",
                "evidence_chain": ["SURR1"],
                "reasoning_steps": [
                    {
                        "evidence_id": "SURR1",
                        "stage": "decision",
                        "contribution": (
                            "The yellow subgrid supports taking a protective action."
                        ),
                    }
                ],
            },
        ),
        "summary": capture("summary", {}),
        "tool_planner": capture(
            "tool_planner",
            {
                "tool_plan": {
                    "plan_title": "Send protective action",
                    "dispositions": [
                        {
                            "source_task_id": "T1",
                            "decision": "action",
                            "reason": "Send the selected protective action.",
                            "group_id": "G1",
                        }
                    ],
                    "groups": [
                        {
                            "group_id": "G1",
                            "source_task_id": "T1",
                            "title": "Protective action message",
                            "objective": "Tell the connected receiver the decision.",
                            "tool_task_ids": ["TP1"],
                        }
                    ],
                    "tasks": [
                        {
                            "kind": "dock",
                            "tool_task_id": "TP1",
                            "group_id": "G1",
                            "source_task_id": "T1",
                            "receiver_id": "receiver-1",
                            "instruction": "Send the selected protective action.",
                        }
                    ],
                    "no_action_reason": None,
                    "termination_decision": {
                        "decision": "continue",
                        "reason": "No termination was requested.",
                        "tool_task_id": None,
                    },
                }
            },
        ),
        "tool_execution": capture(
            "tool_execution",
            {
                "tool": {
                    "receiver_id": "receiver-1",
                    "content": ["Prepare supplies."],
                }
            },
        ),
    }


def _as_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _active_memory(prompt_context: dict[str, Any]) -> dict[str, Any]:
    return prompt_context["memory_context"]["current_active_decision_point"]


def test_planner_contract_routes_yellow_action_space_before_downstream() -> None:
    prompt = contract()["prompt"]
    example = prompt.split("## Conditional-routing worked example", 1)[1]
    example = example.split("## Assigned Agent context", 1)[0]
    private_input, planner_output_text = example.split(
        "Correct example output:", 1
    )
    planner_output_text = planner_output_text.split(
        "The example demonstrates", 1
    )[0]
    planner_output = json.loads(planner_output_text)
    assert planner_output["highlevel_plan"]["plan_title"] == (
        "Protective action and sharing decision"
    )
    tasks = planner_output["highlevel_plan"]["tasks"]

    assert "subgrid_colour` equal to `yellow" in example
    for action_key in (
        "NO_ACTION",
        "PREPARE_SUPPLIES",
        "EARLY_EVACUATE",
        "STAY",
        "EVACUATE",
        "YES",
        "NO",
    ):
        assert action_key in private_input

    assert [(task["task_id"], task["authored_item_id"]) for task in tasks] == [
        ("T1", "A1"),
        ("T2", "A2"),
    ]
    routed_instruction = tasks[0]["instruction"]
    routed_contract = tasks[0]["outcome_contract"]
    assert tasks[0]["kind"] == "question"
    assert "Choose exactly one authorized outcome:" in routed_instruction
    assert routed_contract == {
        "mode": "catalogue",
        "options": [
            {"key": "NO_ACTION", "label": "No action"},
            {"key": "PREPARE_SUPPLIES", "label": "Prepare supplies"},
            {"key": "EARLY_EVACUATE", "label": "Evacuate early"},
        ],
    }
    for active_action in (
        "NO_ACTION",
        "PREPARE_SUPPLIES",
        "EARLY_EVACUATE",
    ):
        assert active_action in routed_instruction
    for inactive_text in (
        "Red",
        "Blue",
        "STAY",
        "EVACUATE (Evacuate)",
        "YES",
        "NO (No)",
        "depend on",
    ):
        assert inactive_text not in routed_instruction
    assert "SHARING" not in routed_instruction
    assert "SHARING" in tasks[1]["instruction"]
    assert "NOT_SHARING" in tasks[1]["instruction"]
    assert [option["key"] for option in tasks[1]["outcome_contract"]["options"]] == [
        "SHARING",
        "NOT_SHARING",
    ]


def test_planner_contract_states_optimized_authority_and_output_rules() -> None:
    payload = contract()
    assert set(payload) == {"system_message", "prompt"}

    prompt = payload["prompt"]
    normalized_prompt = " ".join(prompt.split())
    normalized_contract = " ".join(
        f"{payload['system_message']} {prompt}".casefold().split()
    )

    assert prompt.count("{{task}}") == 1
    assert "sole exception to the 1–50 task rule" in normalized_prompt
    assert '{"highlevel_plan":{"plan_title":"Routing unresolved","tasks":[]}}' in (
        normalized_prompt
    )
    assert "original array order" in normalized_prompt
    assert "preserve every selected key/label pair exactly" in normalized_prompt
    assert "in its original option order" in normalized_prompt
    assert (
        "Choose exactly one authorized outcome: KEY (Label); KEY (Label)."
        in prompt
    )
    assert "For `open_response`, retain its exact authored contract" in prompt
    assert "Provide an open response." in prompt
    assert "do not copy" not in normalized_contract
    assert "never output source text" not in normalized_contract


def test_responder_rejects_an_inactive_outcome_missing_from_routed_task() -> None:
    responder = Agent_responder(
        {
            "agent_id": "agent-1",
            "decision_context_id": "ctx-yellow",
            "current_task": ROUTED_TASK,
            "answer_ledger": [],
            "grounding_package": {
                "evidence": {"profile_facts": [], "pathways": []}
            },
            "memory_view": [],
            "surroundings": [],
            "responder_instructions": "Answer only the selected task.",
        }
    )

    with pytest.raises(AgentResponderValidationError, match="exactly match"):
        responder.parse_response(
            {
                "outcome": {"key": "STAY", "label": "Stay"},
                "story": "I will stay.",
                "evidence_chain": [],
                "reasoning_steps": [],
            }
        )


def test_selected_task_and_scoped_snapshots_are_the_only_downstream_context(
    monkeypatch,
) -> None:
    captured_payloads: dict[str, list[dict[str, Any]]] = {}
    captured_contexts: dict[str, list[dict[str, Any]]] = {}

    def spy_prompt_context(cls: type[Any], role: str) -> None:
        original = cls._prompt_context

        def wrapped(self: Any) -> dict[str, Any]:
            projected = original(self)
            captured_contexts.setdefault(role, []).append(deepcopy(projected))
            return projected

        monkeypatch.setattr(cls, "_prompt_context", wrapped)

    spy_prompt_context(Agent_decomposition, "decomposition")
    spy_prompt_context(Agent_responder, "responder")
    spy_prompt_context(Agent_tool_planner, "tool_planner")

    original_execution_projection = Agent_tool_execution._model_prompt_context

    def execution_projection(context: dict[str, Any]) -> dict[str, Any]:
        projected = original_execution_projection(context)
        captured_contexts.setdefault("tool_execution", []).append(
            deepcopy(projected)
        )
        return projected

    monkeypatch.setattr(
        Agent_tool_execution,
        "_model_prompt_context",
        staticmethod(execution_projection),
    )

    original_diagnostics = Agent._worker_diagnostics

    def diagnostics_with_canary(self: Agent, worker: Any) -> dict[str, Any]:
        if isinstance(worker, Agent_task_planner):
            return {
                "attempts": [
                    {
                        "attempt": 1,
                        "status": "ok",
                        "private_note": PLANNER_DIAGNOSTIC_CANARY,
                    }
                ],
                "last_error": None,
            }
        return original_diagnostics(self, worker)

    monkeypatch.setattr(Agent, "_worker_diagnostics", diagnostics_with_canary)

    retriever = _CapturingRetriever()
    agent = _agent()
    agent.configure_agentic_runtime(
        run_id="focused-projection-test",
        retriever=retriever,
        llm_roles=_roles(captured_payloads),
    )
    result = agent.run_agentic_generation(agent.build_task_from_json_task())

    assert result["tools"] == [
        {"receiver_id": "receiver-1", "content": ["Prepare supplies."]}
    ]
    assert PLANNER_DIAGNOSTIC_CANARY in _as_text(
        agent.generation_pipeline["diagnostics"]["task_planner"]
    )

    planner_prompt = captured_payloads["task_planner"][0]["prompt"]
    planner_input, _ = json.JSONDecoder().raw_decode(
        planner_prompt.split("## Assigned Agent context\n\n", 1)[1]
    )
    assert (planner_input["current_decision_point"], planner_input["current_tick"]) == (1, 1)
    assert "decision_point" not in planner_input and "tick" not in planner_input
    for canary in (
        FULL_TASK_CANARY,
        PLANNER_INSTRUCTION_CANARY,
        SOURCE_TEXT_CANARY,
        RED_ITEM_CANARY,
        BLUE_OUTCOME_CANARY,
        BLUE_FUTURE_CANARY,
    ):
        assert canary in planner_prompt

    forbidden_downstream = (
        FULL_TASK_CANARY,
        PLANNER_INSTRUCTION_CANARY,
        SOURCE_TEXT_CANARY,
        RED_ITEM_CANARY,
        BLUE_OUTCOME_CANARY,
        BLUE_FUTURE_CANARY,
        PLANNER_DIAGNOSTIC_CANARY,
    )
    for role in ("decomposition", "responder", "tool_planner", "tool_execution"):
        assert captured_contexts[role], f"missing captured {role} context"
        assert SELECTED_INSTRUCTION in _as_text(captured_contexts[role]) or role == (
            "tool_execution"
        )
        downstream_text = _as_text(captured_contexts[role]) + _as_text(
            captured_payloads[role]
        )
        for canary in forbidden_downstream:
            assert canary not in downstream_text

    for role, marker in (
        ("decomposition", "CURRENT CONTEXT\n\n"),
        ("responder", "CURRENT RESPONDER CONTEXT\n\n"),
        ("tool_planner", "CURRENT TOOL-PLANNING CONTEXT\n\n"),
    ):
        model_input, _ = json.JSONDecoder().raw_decode(
            captured_payloads[role][0]["prompt"].split(marker, 1)[1]
        )
        assert "current_decision_point" not in model_input
        assert "current_tick" not in model_input
        active = _active_memory(model_input)
        assert (active["decision_point"], active["tick"]) == (1, 1)

    retrieval_text = _as_text(retriever.calls)
    for canary in forbidden_downstream:
        assert canary not in retrieval_text

    for role in ("decomposition", "responder"):
        context = captured_contexts[role][0]
        assert context["current_task"] == ROUTED_TASK
        assert _as_text(context).count(SELECTED_INSTRUCTION) == 1
        assert captured_payloads[role][0]["prompt"].count(SELECTED_INSTRUCTION) == 1
        active = _active_memory(context)
        assert active["task_progress"] == {"active_task_id": "T1"}
        assert "active_task" not in active["task_progress"]
        assert active["ABM_snapshot"] == ABM_SNAPSHOT
        assert active["network_snapshot"] == NETWORK_SNAPSHOT
        assert active["surroundings"] == [
            {
                "surrounding_id": item["surrounding_id"],
                "prompt_text": item["prompt_text"],
            }
            for item in normalize_surroundings(ABM_SNAPSHOT, NETWORK_SNAPSHOT)
        ]
        assert "snapshot_fingerprint" not in _as_text(active)

    tool_planner_context = captured_contexts["tool_planner"][0]
    tool_planner_active = _active_memory(tool_planner_context)
    # The planner runs after every task completed, so populated history is
    # kept by the projection while fingerprints stay prompt-excluded.
    tool_planner_progress = tool_planner_active["task_progress"]
    assert tool_planner_progress["active_task_id"] is None
    # Keep outcome keys and task identity; the bundle already carries each
    # completed story, so its duplicate answer_raw is prompt-excluded.
    completed_rows = tool_planner_progress["completed_tasks"]
    assert completed_rows
    assert all(
        set(row) == {"ledger_id", "source_task_id", "answer_key"}
        for row in completed_rows
    )
    assert "source_answer_unit_id" not in _as_text(tool_planner_active)
    assert "source_answer_slot_id" not in _as_text(tool_planner_active)
    assert "active_task" not in tool_planner_progress
    assert "snapshot_fingerprint" not in _as_text(tool_planner_active)
    assert tool_planner_active["surroundings"] == [
        {
            "surrounding_id": item["surrounding_id"],
            "prompt_text": item["prompt_text"],
        }
        for item in normalize_surroundings(ABM_SNAPSHOT, NETWORK_SNAPSHOT)
    ]
    completed_task = tool_planner_context["response_bundle"]["tasks"][0]
    assert "grounding_summary" in completed_task
    assert completed_task["responder"] == {"story": "I will prepare supplies now."}
    assert completed_rows[0]["answer_key"] == "PREPARE_SUPPLIES"
    assert _as_text(tool_planner_context).count("I will prepare supplies now.") == 1
    assert captured_payloads["tool_planner"][0]["prompt"].count(
        "I will prepare supplies now."
    ) == 1
    tool_planner_text = _as_text(tool_planner_context) + _as_text(
        captured_payloads["tool_planner"][0]
    )
    assert "evidence_chain" not in tool_planner_text
    assert "reasoning_steps" not in tool_planner_text

    source_surroundings = normalize_surroundings(ABM_SNAPSHOT, NETWORK_SNAPSHOT)
    assert source_surroundings[0]["value"] == ABM_SNAPSHOT["current_subgrid"]
    assert source_surroundings[0]["path"] == "ABM.current_subgrid[10]"
    assert source_surroundings[1]["value"] == (
        NETWORK_SNAPSHOT["connected_elements"][0]
    )

    execution = captured_contexts["tool_execution"][0]
    assert (execution["current_decision_point"], execution["current_tick"]) == (1, 1)
    assert execution["ABM_snapshot"] == ABM_SNAPSHOT
    assert execution["network_snapshot"] == NETWORK_SNAPSHOT
    assert execution["current_tool_task"] == execution["tool_plan"]["tasks"][0]
    assert execution["current_tool_task"]["source_task_id"] == "T1"
    assert execution["current_tool_task"]["instruction"] == (
        "Send the selected protective action."
    )

    master_task = agent.generation_pipeline["tasks"][0]
    assert master_task["public_task"] == ROUTED_TASK
    assert master_task["outcome_contract"] == ROUTED_OUTCOME_CONTRACT
    assert master_task["outcome_contract_sha256"] == canonical_json_sha256(
        ROUTED_OUTCOME_CONTRACT
    )
    reflection_task = result["reflection_decision"]["decision"]["tasks"][0]
    assert reflection_task["outcome_contract"] == ROUTED_OUTCOME_CONTRACT
    assert reflection_task["outcome_contract_sha256"] == canonical_json_sha256(
        ROUTED_OUTCOME_CONTRACT
    )


def test_no_abm_access_and_empty_network_remain_non_misleading(
    monkeypatch,
) -> None:
    captured_payloads: dict[str, list[dict[str, Any]]] = {}
    captured_contexts: dict[str, list[dict[str, Any]]] = {}

    for cls, role in (
        (Agent_decomposition, "decomposition"),
        (Agent_responder, "responder"),
    ):
        original = cls._prompt_context

        def wrapped(self: Any, *, _original=original, _role=role):
            projected = _original(self)
            captured_contexts.setdefault(_role, []).append(deepcopy(projected))
            return projected

        monkeypatch.setattr(cls, "_prompt_context", wrapped)

    agent = _agent(
        abm_snapshot=None,
        network_snapshot={"connected_elements": []},
    )
    roles = _roles(captured_payloads)

    def responder(payload: dict[str, Any]) -> dict[str, Any]:
        captured_payloads.setdefault("responder", []).append(deepcopy(payload))
        return {
            "outcome": {
                "key": "NO_ACTION",
                "label": "No action",
            },
            "story": "I will take no action.",
            "evidence_chain": [],
            "reasoning_steps": [],
        }

    def tool_planner(payload: dict[str, Any]) -> dict[str, Any]:
        captured_payloads.setdefault("tool_planner", []).append(deepcopy(payload))
        return {
            "tool_plan": {
                "plan_title": "No external action",
                "dispositions": [
                    {
                        "source_task_id": "T1",
                        "decision": "no_action",
                        "reason": "No external message is required.",
                        "group_id": None,
                    }
                ],
                "groups": [],
                "tasks": [],
                "no_action_reason": "No external action is required.",
                "termination_decision": {
                    "decision": "continue",
                    "reason": "No termination was requested.",
                    "tool_task_id": None,
                },
            }
        }

    roles["responder"] = responder
    roles["tool_planner"] = tool_planner
    roles["tool_execution"] = lambda _payload: (_ for _ in ()).throw(
        AssertionError("a no-action plan must not execute a tool leaf")
    )
    agent.configure_agentic_runtime(
        run_id="no-access-projection-test",
        retriever=_CapturingRetriever(),
        llm_roles=roles,
    )
    context = agent.build_task_from_json_task()
    active = context["reasoning_memory"]["current_active_decision_point"]

    assert context["ABM_snapshot"] is None
    assert active["ABM_snapshot"] is None
    assert context["network_snapshot"] == {"connected_elements": []}
    assert active["network_snapshot"] == {"connected_elements": []}
    assert context["surroundings"] == []
    assert active["surroundings"] == []
    assert normalize_surroundings(None, {"connected_elements": []}) == []

    result = agent.run_agentic_generation(context)
    assert result["tools"] == []
    for role in ("decomposition", "responder"):
        downstream_active = _active_memory(captured_contexts[role][0])
        assert downstream_active["ABM_snapshot"] is None
        assert downstream_active["network_snapshot"] == {
            "connected_elements": []
        }
        assert downstream_active["surroundings"] == []


def test_multiple_planner_tasks_are_exposed_one_at_a_time(monkeypatch) -> None:
    captured_payloads: dict[str, list[dict[str, Any]]] = {}
    captured_contexts: dict[str, list[dict[str, Any]]] = {}

    for cls, role in (
        (Agent_decomposition, "decomposition"),
        (Agent_responder, "responder"),
    ):
        original = cls._prompt_context

        def wrapped(self: Any, *, _original=original, _role=role):
            projected = _original(self)
            captured_contexts.setdefault(_role, []).append(deepcopy(projected))
            return projected

        monkeypatch.setattr(cls, "_prompt_context", wrapped)

    roles = _roles(captured_payloads)
    roles["task_planner"] = lambda payload: (
        captured_payloads.setdefault("task_planner", []).append(deepcopy(payload))
        or {
            "highlevel_plan": {
                "plan_title": "Protective action then sharing",
                "tasks": [deepcopy(ROUTED_TASK), deepcopy(SHARING_TASK)],
            }
        }
    )
    response_number = 0

    def responder(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal response_number
        response_number += 1
        captured_payloads.setdefault("responder", []).append(deepcopy(payload))
        if response_number == 1:
            return {
                "outcome": {
                    "key": "PREPARE_SUPPLIES",
                    "label": "Prepare supplies",
                },
                "story": "I will prepare supplies now.",
                "evidence_chain": [],
                "reasoning_steps": [],
            }
        return {
            "outcome": {"key": "SHARING", "label": "Share"},
            "story": "I would like to share my decision.",
            "evidence_chain": ["L1"],
            "reasoning_steps": [
                {
                    "evidence_id": "L1",
                    "stage": "decision",
                    "contribution": "The earlier decision is the content to share.",
                }
            ],
        }

    roles["responder"] = responder
    roles["tool_planner"] = lambda payload: (
        captured_payloads.setdefault("tool_planner", []).append(deepcopy(payload))
        or {
            "tool_plan": {
                "plan_title": "No external action",
                "dispositions": [
                    {
                        "source_task_id": task_id,
                        "decision": "no_action",
                        "reason": "No external action is required.",
                        "group_id": None,
                    }
                    for task_id in ("T1", "T2")
                ],
                "groups": [],
                "tasks": [],
                "no_action_reason": "No external action is required.",
                "termination_decision": {
                    "decision": "continue",
                    "reason": "No termination was requested.",
                    "tool_task_id": None,
                },
            }
        }
    )
    roles["tool_execution"] = lambda _payload: (_ for _ in ()).throw(
        AssertionError("a no-action plan must not execute a tool leaf")
    )

    agent = _agent()
    prompt_design = _prompt_design()
    prompt_design["task_planner_instructions"] = (
        f"{PLANNER_INSTRUCTION_CANARY}: route A1 for yellow, then select "
        "unconditional A2."
    )
    agent.configure_prompt_design(prompt_design)
    agent.configure_agentic_runtime(
        run_id="two-task-projection-test",
        retriever=_CapturingRetriever(),
        llm_roles=roles,
    )
    result = agent.run_agentic_generation(agent.build_task_from_json_task())

    assert result["tools"] == []
    assert len(captured_contexts["decomposition"]) == 2
    assert len(captured_contexts["responder"]) == 2
    for role in ("decomposition", "responder"):
        first, second = captured_contexts[role]
        assert first["current_task"] == ROUTED_TASK
        assert SHARING_INSTRUCTION not in _as_text(first)
        assert captured_payloads[role][0]["prompt"].count(SELECTED_INSTRUCTION) == 1
        assert SHARING_INSTRUCTION not in captured_payloads[role][0]["prompt"]
        first_progress = _active_memory(first)["task_progress"]
        assert first_progress == {"active_task_id": "T1"}
        assert "active_task" not in first_progress

        assert second["current_task"] == SHARING_TASK
        assert _as_text(second).count(SHARING_INSTRUCTION) == 1
        assert captured_payloads[role][1]["prompt"].count(SHARING_INSTRUCTION) == 1
        # The ledger is shown exactly once: the duplicated completed_tasks
        # progress rows are dropped and the top-level answer_ledger is the
        # single view.
        second_progress = _active_memory(second)["task_progress"]
        assert second_progress == {"active_task_id": "T2"}
        assert "completed_tasks" not in second_progress
        assert "active_task" not in second_progress

    assert captured_contexts["responder"][1]["answer_ledger"] == [
        {
            "ledger_id": "L1",
            "source_task_id": "T1",
            "answer_key": "PREPARE_SUPPLIES",
            "answer_raw": "I will prepare supplies now.",
        }
    ]
    assert captured_contexts["decomposition"][1]["answer_ledger"] == [
        {
            "task_id": "T1",
            "kind": "question",
            "title": "Protective action",
            "assignment": SELECTED_INSTRUCTION,
            "answer_key": "PREPARE_SUPPLIES",
            "answer": "I will prepare supplies now.",
        }
    ]
    for role in ("decomposition", "responder"):
        second_text = _as_text(captured_contexts[role][1])
        assert "source_answer_unit_id" not in second_text
        assert "source_answer_slot_id" not in second_text


def test_seven_dp_run_exposes_only_five_completed_sheets_to_planner() -> None:
    captured_payloads: dict[str, list[dict[str, Any]]] = {}
    roles = _roles(captured_payloads)

    def no_action_tool_planner(payload: dict[str, Any]) -> dict[str, Any]:
        captured_payloads.setdefault("tool_planner", []).append(deepcopy(payload))
        return {
            "tool_plan": {
                "plan_title": "No external action",
                "dispositions": [
                    {
                        "source_task_id": "T1",
                        "decision": "no_action",
                        "reason": "No external message is required.",
                        "group_id": None,
                    }
                ],
                "groups": [],
                "tasks": [],
                "no_action_reason": "No external action is required.",
                "termination_decision": {
                    "decision": "continue",
                    "reason": "No termination was requested.",
                    "tool_task_id": None,
                },
            }
        }

    roles["tool_planner"] = no_action_tool_planner
    roles["tool_execution"] = lambda _payload: (_ for _ in ()).throw(
        AssertionError("a no-action plan must not execute a tool leaf")
    )
    agent = _agent()
    agent.configure_agentic_runtime(
        run_id="seven-dp-planner-history-test",
        retriever=_CapturingRetriever(),
        llm_roles=roles,
    )

    result: dict[str, Any] = {}
    for decision_point in range(1, 8):
        agent.ABM_snapshot_temporal = {
            "decision_point": decision_point,
            "tick": decision_point,
        }
        result = agent.run_agentic_generation(
            agent.build_task_from_json_task()
        )
        assert "reflection_decision_error" not in result
        assert result["tools"] == []

    planner_prompt = captured_payloads["task_planner"][-1]["prompt"]
    assigned_context = planner_prompt.split(
        "## Assigned Agent context\n\n", 1
    )[1].split("\n\nSilently verify", 1)[0]
    projected = json.loads(assigned_context)

    assert projected["recent_decision_points"]
    assert [
        item["decision_point"]
        for item in projected["recent_decision_points"]
    ] == [2, 3, 4, 5, 6]
    assert all(
        len(item["records"]) == 1
        for item in projected["recent_decision_points"]
    )
    assert planner_prompt.count('"recent_decision_points"') == 1
    assert "previous_decision_point" not in projected
    assert "memory_view" not in projected
    assert "reasoning_memory" not in projected
    assert result["reflection_decision"]["schema_version"] == (
        "simulation_reflection_decision.v2"
    )
    assert "recent_decision_points" not in _as_text(
        result["reflection_decision"]
    )
    for role in ("decomposition", "responder", "tool_planner"):
        assert "recent_decision_points" not in _as_text(
            captured_payloads[role][-1]
        )


def test_recent_history_excludes_failed_objectives() -> None:
    captured_payloads: dict[str, list[dict[str, Any]]] = {}
    roles = _roles(captured_payloads)
    roles["task_planner"] = lambda _payload: {
        "highlevel_plan": {
            "plan_title": "Protective action then sharing",
            "tasks": [deepcopy(ROUTED_TASK), deepcopy(SHARING_TASK)],
        }
    }
    responder_call = 0

    def responder(_payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal responder_call
        responder_call += 1
        if responder_call > 1:
            raise RuntimeError("second objective unavailable")
        return {
            "outcome": {
                "key": "PREPARE_SUPPLIES",
                "label": "Prepare supplies",
            },
            "story": "I will prepare supplies now.",
            "evidence_chain": ["SURR1"],
            "reasoning_steps": [
                {
                    "evidence_id": "SURR1",
                    "stage": "decision",
                    "contribution": "The current surroundings support this choice.",
                }
            ],
        }

    roles["responder"] = responder
    roles["tool_planner"] = lambda _payload: {
        "tool_plan": {
            "plan_title": "No external action",
            "dispositions": [
                {
                    "source_task_id": "T1",
                    "decision": "no_action",
                    "reason": "No external action is required.",
                    "group_id": None,
                }
            ],
            "groups": [],
            "tasks": [],
            "no_action_reason": "No external action is required.",
            "termination_decision": {
                "decision": "continue",
                "reason": "No termination was requested.",
                "tool_task_id": None,
            },
        }
    }
    roles["tool_execution"] = lambda _payload: (_ for _ in ()).throw(
        AssertionError("a no-action plan must not execute a tool leaf")
    )
    agent = _agent()
    agent.configure_prompt_design(
        {
            **_prompt_design(),
            "task_planner_instructions": "Select A1 and A2 in authored order.",
        }
    )
    agent.configure_agentic_runtime(
        run_id="completed-objectives-only-test",
        retriever=_CapturingRetriever(),
        llm_roles=roles,
    )

    result = agent.run_agentic_generation(agent.build_task_from_json_task())
    assert [
        task["status"]
        for task in result["reflection_decision"]["decision"]["tasks"]
    ] == ["completed", "failed"]
    assert [
        answer["task_id"]
        for answer in agent.memory_obj.events[-1]["content"]["items"]
    ] == ["T1"]

    agent.ABM_snapshot_temporal = {"decision_point": 2, "tick": 2}
    next_context = agent.build_task_from_json_task()
    assert [
        answer["task_id"]
        for answer in next_context["recent_decision_points"][0]["records"][0][
            "answers"
        ]
    ] == ["T1"]


def test_planner_history_changes_only_ingested_harness_provenance(tmp_path) -> None:
    agent = _agent()
    agent.configure_agentic_runtime(
        run_id="planner-history-ingestion-parity",
        retriever=_CapturingRetriever(),
        llm_roles=_roles({}),
    )
    updated_result = agent.run_agentic_generation(
        agent.build_task_from_json_task()
    )
    updated_result["generation_pipeline"] = deepcopy(agent.generation_pipeline)
    baseline_result = deepcopy(updated_result)

    updated_planner_input = updated_result["generation_pipeline"][
        "harness_trace"
    ][0]["input"]
    baseline_planner_input = baseline_result["generation_pipeline"][
        "harness_trace"
    ][0]["input"]
    assert updated_planner_input["recent_decision_points"] == []
    assert "previous_decision_point" not in updated_planner_input
    baseline_planner_input.pop("recent_decision_points")
    baseline_planner_input["previous_decision_point"] = None

    def collect(label: str, action_result: dict, *, include_context: bool):
        collector = ReflectionIngestionCollector(
            repo_root=tmp_path / label,
            run_id="planner-history-ingestion-parity",
            write_incremental=False,
            include_simulation_context=include_context,
        )
        begun = collector.begin_agent_execution(
            agent_id="agent-1",
            decision_point=1,
            tick=1,
            step_id="agent-cycle",
        )
        recorded = collector.record_agent_execution(
            execution_token=begun["capture_token"],
            agent_id="agent-1",
            action_result=action_result,
            decision_point=1,
            tick=1,
            step_id="agent-cycle",
        )
        assert recorded["accepted"] is True
        return collector._build_candidate_payload_view(), collector._metrics()

    baseline_without_context, baseline_metrics = collect(
        "baseline-without-context",
        baseline_result,
        include_context=False,
    )
    updated_without_context, updated_metrics = collect(
        "updated-without-context",
        updated_result,
        include_context=False,
    )
    assert updated_without_context == baseline_without_context
    assert updated_metrics == baseline_metrics

    baseline_with_context, baseline_context_metrics = collect(
        "baseline-with-context",
        baseline_result,
        include_context=True,
    )
    updated_with_context, updated_context_metrics = collect(
        "updated-with-context",
        updated_result,
        include_context=True,
    )
    assert updated_context_metrics == baseline_context_metrics
    assert updated_with_context["schema_version"] == "reflection_signals.v2"
    assert updated_with_context["agents"] == baseline_with_context["agents"]
    assert ci.build_comparability_index(updated_with_context) == (
        ci.build_comparability_index(baseline_with_context)
    )

    baseline_tables = baseline_with_context["simulation_context"]
    updated_tables = updated_with_context["simulation_context"]
    for table_name in baseline_tables:
        if table_name != "harness_trace_table":
            assert updated_tables[table_name] == baseline_tables[table_name]
    baseline_harness = baseline_tables["harness_trace_table"]
    updated_harness = updated_tables["harness_trace_table"]
    assert len(updated_harness) == len(baseline_harness)
    for baseline_row, updated_row in zip(baseline_harness, updated_harness):
        if updated_row["role"] == "task_planner":
            assert {
                key: value
                for key, value in updated_row.items()
                if key != "input"
            } == {
                key: value
                for key, value in baseline_row.items()
                if key != "input"
            }
            assert updated_row["input"]["recent_decision_points"] == []
            assert baseline_row["input"]["previous_decision_point"] is None
        else:
            assert updated_row == baseline_row


def test_answer_ledger_prompt_projection_keeps_only_prompt_fields() -> None:
    records = [
        {
            "ledger_id": "L1",
            "source_answer_unit_id": "ctx_dp1_tick1_" + "a" * 32 + "::T1",
            "source_task_id": "T1",
            "source_answer_slot_id": "slot_" + "b" * 24,
            "answer_key": "EVACUATE",
            "answer_raw": "I will evacuate immediately.",
            "authority": "answer_ledger",
        }
    ]
    assert project_answer_ledger_for_prompt(records) == [
        {
            "ledger_id": "L1",
            "source_task_id": "T1",
            "answer_key": "EVACUATE",
            "answer_raw": "I will evacuate immediately.",
        }
    ]
    # The original records keep their verification-only join keys.
    assert records[0]["authority"] == "answer_ledger"
    assert records[0]["source_answer_slot_id"] == "slot_" + "b" * 24
    # Defensive against malformed input rather than raising.
    assert project_answer_ledger_for_prompt("not-a-list") == []
    assert project_answer_ledger_for_prompt([{"ledger_id": "L1"}, "junk"]) == [
        {"ledger_id": "L1"}
    ]
