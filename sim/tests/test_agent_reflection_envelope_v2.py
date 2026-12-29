from __future__ import annotations

from copy import deepcopy
import json
import pytest

from simulation_engine.contracts.reflection_v2_contract import (
    validate_reflection_decision_envelope,
)
from simulation_engine.runtime.reflection_ingestion_collector import (
    ReflectionIngestionCollector,
)
from simulation_engine.runtime.simulation_engine_v1_active_dev import Agent
from simulation_engine.sub_agents import agent_main as agent_module
from simulation_engine.sub_agents.pathway_retrieval import (
    PathwayRetrievalResult,
    PathwayRetriever,
    PathwayRetrievalRegistry,
    enumerate_pathways,
)


@pytest.mark.parametrize("empty", [False, True])
def test_v2_real_retrieval_to_reflection_keeps_existing_schema(tmp_path, empty):
    import numpy as np
    from simulation_engine.sub_agents.decomposition_v2 import VERSION

    class Encoder:
        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 4))

    agent = _agent(1)
    agent.pathways = agent._normalize_owned_pathways([
        {"kind": "edge", "source_var": "mobility", "target_var": "choice",
         "reasoning": f"Mechanism {i}"} for i in range(80)])
    agent.json_task["pathway_package"] = agent._owned_pathway_copy()
    roles = _roles(1)
    seen = []
    def decomposition(payload):
        assert "TIER 1" in payload["system_message"]
        return {"decomposition": {"tier_1": [], "tier_2": [] if empty else [
            {"domain": "mobility", "queries": []}]}}
    roles["decomposition"] = decomposition
    def responder(payload):
        seen.append(payload)
        return {"outcome": {"key": "YES", "label": "Yes"}, "story": "I choose yes.",
                "evidence_chain": ["P1"], "reasoning_steps": [{"evidence_id": "P1",
                "stage": "decision", "contribution": "The mechanism informs the choice."}]}
    roles["responder"] = responder
    agent.configure_agentic_runtime(run_id="v2-integration", llm_roles=roles,
        decomposition_contract_version=VERSION,
        retriever=PathwayRetriever(PathwayRetrievalRegistry(encoder_factory=lambda _: Encoder())))
    result = agent.dock_and_send()
    envelope = validate_reflection_decision_envelope(result["reflection_decision"])
    task = envelope["decision"]["tasks"][0]
    assert len(task["pathways"]) == 60  # Default task-wide retained evidence.
    assert task["profile_facts"] == []
    assert task["responder"]["evidence_chain"] == ["P1"]
    assert "tier_" not in json.dumps([seen, result["generation_pipeline"], envelope])
    collector = ReflectionIngestionCollector(repo_root=tmp_path, run_id="v2-integration", write_incremental=False)
    capture = collector.begin_agent_execution(agent_id="agent-1", decision_point=1, tick=0, step_id="v2")
    accepted = collector.record_agent_execution(execution_token=capture["capture_token"],
        agent_id="agent-1", action_result=result, decision_point=1, tick=0, step_id="v2")
    assert accepted


def _authored_item(item_id: str, text: str) -> dict:
    return {
        "item_id": item_id,
        "kind": "question",
        "text": text,
        "authored_subitem_ordinal": 1,
        "outcome_contract": {
            "mode": "catalogue",
            "options": [
                {"key": "YES", "label": "Yes"},
                {"key": "NO", "label": "No"},
            ],
        },
    }


def _agent(item_count: int) -> Agent:
    items = [
        _authored_item(f"A{index}", f"Make decision {index}.")
        for index in range(1, item_count + 1)
    ]
    agent = Agent(
        id="agent-1",
        agent_type="household",
        profile={"mobility": "limited"},
        ABM_snapshot={
            "access_scope": "personal",
            "current_subgrid": {"subgrid_id": 1, "attributes": {"subgrid_colour": "north"}},
        },
        network={"connected_elements": []},
        agent_prompt_design={
            "schema_version": "simulation_agent_prompt_design.v3",
            "task_planner_instructions": "Select every authored item.",
            "responder_instructions": "Answer each selected item.",
            "authored_task": "Make the declared decisions.",
            "authored_items": items,
        },
    )
    agent.ABM_snapshot_temporal = {"decision_point": 1, "tick": 0}
    return agent


def _roles(
    item_count: int,
    *,
    fail_second_responder: bool = False,
) -> dict:
    responder_calls = 0

    def task_planner(_payload):
        return {
            "highlevel_plan": {
                "plan_title": "Declared decisions",
                "tasks": [
                    {
                        "task_id": f"T{index}",
                        "authored_item_id": f"A{index}",
                        "kind": "question",
                        "title": f"Decision {index}",
                        "instruction": f"Make decision {index} now.",
                        "outcome_contract": {
                            "mode": "catalogue",
                            "options": [
                                {"key": "YES", "label": "Yes"},
                                {"key": "NO", "label": "No"},
                            ],
                        },
                    }
                    for index in range(1, item_count + 1)
                ],
            }
        }

    def decomposition(_payload):
        return {
            "decomposition": {
                "profile_fields": [
                    {"domain": "mobility", "role": "direct_candidate"}
                ],
                "queries": [],
            }
        }

    def responder(_payload):
        nonlocal responder_calls
        responder_calls += 1
        task_number = 1 if item_count == 1 else min(responder_calls, 2)
        if fail_second_responder and task_number == 2:
            raise RuntimeError("second responder unavailable")
        chain = ["V1"] if task_number == 1 else ["L1"]
        return {
            "outcome": {"key": "YES", "label": "Yes"},
            "story": f"I choose yes for decision {task_number}.",
            "evidence_chain": chain,
            "reasoning_steps": [
                {
                    "evidence_id": chain[0],
                    "stage": "decision",
                    "contribution": "The selected evidence supports this choice.",
                }
            ],
        }

    def tool_planner(_payload):
        completed = 1 if fail_second_responder else item_count
        return {
            "tool_plan": {
                "plan_title": "No external action",
                "dispositions": [
                    {
                        "source_task_id": f"T{index}",
                        "decision": "no_action",
                        "reason": "No external message is required.",
                        "group_id": None,
                    }
                    for index in range(1, completed + 1)
                ],
                "groups": [],
                "tasks": [],
                "no_action_reason": "The decisions require no external action.",
                "termination_decision": {"decision": "continue", "reason": "Continue.", "tool_task_id": None},
            }
        }

    return {
        "task_planner": task_planner,
        "decomposition": decomposition,
        "responder": responder,
        "summary": lambda _payload: {},
        "tool_planner": tool_planner,
        "tool_execution": lambda _payload: (_ for _ in ()).throw(
            AssertionError("zero-tool plan must not execute a leaf")
        ),
    }


def test_zero_tool_action_result_contains_locally_valid_envelope() -> None:
    agent = _agent(1)
    agent.configure_agentic_runtime(
        run_id="agent-envelope-test",
        llm_roles=_roles(1),
    )
    action_result = agent.dock_and_send()

    assert action_result["tools_total"] == 0
    assert "reflection_decision_error" not in action_result
    envelope = validate_reflection_decision_envelope(
        action_result["reflection_decision"]
    )
    assert envelope["run_id"] == "agent-envelope-test"
    assert envelope["decision"]["tasks"][0]["answer"] == {
        "key": "YES",
        "label": "Yes",
        "raw": "I choose yes for decision 1.",
    }
    assert set(envelope["decision"]["tasks"][0]["responder"]) == {
        "story",
        "evidence_chain",
        "reasoning_steps",
    }


def test_generation_pipeline_exposes_sanitized_task_scoped_harness_stages() -> None:
    agent = _agent(1)
    roles = _roles(1)
    roles["responder"].provider_name = "openrouter"
    roles["responder"].model_name = "example/model"
    agent.configure_agentic_runtime(
        run_id="agent-harness-test",
        llm_roles=roles,
    )

    action_result = agent.dock_and_send()
    rows = action_result["generation_pipeline"]["harness_trace"]

    assert [row["role"] for row in rows] == [
        "task_planner",
        "decomposition",
        "responder",
        "tool_planner",
        "tool_execution",
    ]
    assert all(row["task_ids"] == ["T1"] for row in rows)
    assert [row["sequence"] for row in rows] == list(range(1, 6))
    assert rows[2]["provider"] == "openrouter"
    assert rows[2]["model"] == "example/model"
    assert rows[2]["input"]["current_task"]["task_id"] == "T1"
    assert rows[2]["output"]["story"] == "I choose yes for decision 1."
    assert "raw_response" not in json.dumps(rows, ensure_ascii=False)


def test_multi_task_envelope_freezes_l_and_rich_memory_before_mutation() -> None:
    agent = _agent(2)
    agent.configure_agentic_runtime(
        run_id="agent-envelope-test",
        llm_roles=_roles(2),
    )
    action_result = agent.dock_and_send()
    frozen = deepcopy(action_result["reflection_decision"])
    tasks = frozen["decision"]["tasks"]

    assert tasks[0]["answer_ledger"] == []
    assert tasks[1]["answer_ledger"] == [
        {
            "ledger_id": "L1",
            "source_answer_unit_id": (
                frozen["decision"]["decision_context_id"] + "::T1"
            ),
            "source_task_id": "T1",
            "source_answer_slot_id": tasks[0]["answer_slot_id"],
            "answer_key": "YES",
            "answer_raw": "I choose yes for decision 1.",
            "authority": "answer_ledger",
        }
    ]
    journal_answers = agent.memory_obj.events[-1]["content"]["items"]
    assert journal_answers[0]["task_ordinal"] == 1
    assert journal_answers[0]["answer"]["key"] == "YES"

    agent.profile["mobility"] = "changed"
    agent.ABM_snapshot["subgrid"] = "changed"
    agent.json_task["memory"].append({"unsafe": "later mutation"})
    assert action_result["reflection_decision"] == frozen


def test_failed_planner_task_is_retained_without_fabricated_answer() -> None:
    agent = _agent(2)
    agent.configure_agentic_runtime(
        run_id="agent-envelope-test",
        llm_roles=_roles(2, fail_second_responder=True),
    )
    action_result = agent.dock_and_send()
    tasks = action_result["reflection_decision"]["decision"]["tasks"]

    assert tasks[0]["status"] == "completed"
    assert tasks[1]["status"] == "failed"
    assert tasks[1]["error"]["stage"] == "responder"
    assert "answer" not in tasks[1]
    assert "responder" not in tasks[1]


def test_action_envelope_resolves_all_five_frozen_evidence_families(
    tmp_path,
) -> None:
    agent = _agent(2)
    agent.pathways = agent._normalize_owned_pathways(
        [
            {
                "kind": "edge",
                "source_var": "risk",
                "target_var": "protective_action",
                "reasoning": "Perceived danger increases protective action.",
            }
        ]
    )
    agent.json_task["pathway_package"] = agent._owned_pathway_copy()
    agent.build_memory_system().append_inbound(
        source_id="warning-system",
        source_type="signal",
        content=["A prior warning was received."],
        decision_point=0,
        tick=0,
    )

    class FrozenRetriever:
        @staticmethod
        def retrieve(*, pathways, queries, **_kwargs):
            return PathwayRetrievalResult(
                enumerated_pathways=enumerate_pathways(pathways),
                queries=list(queries),
                status="test_frozen_selection",
                pathspace_count=len(enumerate_pathways(pathways)),
            )

    responder_number = 0

    def decomposition(_payload):
        return {
            "decomposition": {
                "profile_fields": [
                    {"domain": "mobility", "role": "direct_candidate"}
                ],
                "queries": [
                    {
                        "query_id": "Q1",
                        "domains": ["mobility"],
                        "question": "How does mobility shape this choice?",
                    }
                ],
            }
        }

    def responder(_payload):
        nonlocal responder_number
        responder_number += 1
        chain = (
            ["M1", "SURR1", "V1", "P1"]
            if responder_number == 1
            else ["L1"]
        )
        stages = (
            ["framing", "narrowing", "narrowing", "decision"]
            if responder_number == 1
            else ["decision"]
        )
        return {
            "outcome": {"key": "YES", "label": "Yes"},
            "story": f"I choose yes for decision {responder_number}.",
            "evidence_chain": chain,
            "reasoning_steps": [
                {
                    "evidence_id": alias,
                    "stage": stage,
                    "contribution": "This evidence contributes to the choice.",
                }
                for alias, stage in zip(chain, stages)
            ],
        }

    roles = _roles(2)
    roles["decomposition"] = decomposition
    roles["responder"] = responder
    agent.configure_agentic_runtime(
        run_id="all-evidence-test",
        retriever=FrozenRetriever(),
        llm_roles=roles,
    )
    action_result = agent.dock_and_send()
    envelope = action_result["reflection_decision"]
    decision = envelope["decision"]
    first, second = decision["tasks"]

    assert first["responder"]["evidence_chain"] == [
        "M1",
        "SURR1",
        "V1",
        "P1",
    ]
    assert second["responder"]["evidence_chain"] == ["L1"]
    assert first["pathways"][0]["mechanism"] == (
        "Perceived danger increases protective action."
    )
    assert first["profile_facts"][0]["profile_fingerprint"] == (
        envelope["agent"]["profile_fingerprint"]
    )
    assert decision["surroundings"][0]["snapshot_fingerprint"] == (
        decision["snapshot_fingerprint"]
    )

    collector = ReflectionIngestionCollector(
        repo_root=tmp_path,
        run_id=envelope["run_id"],
        write_incremental=False,
    )
    begun = collector.begin_agent_execution(
        agent_id=envelope["agent"]["agent_id"],
        decision_point=decision["decision_point"],
        tick=decision["tick"],
        step_id="all-five-evidence",
    )
    accepted = collector.record_agent_execution(
        execution_token=begun["capture_token"],
        agent_id=envelope["agent"]["agent_id"],
        action_result=action_result,
        decision_point=decision["decision_point"],
        tick=decision["tick"],
        step_id="all-five-evidence",
    )
    assert accepted["accepted"] is True
    summary = collector.finalize(status="success")
    assert summary["saved_canonical"] is True

    from reflection_engine.Reflection_engine_main.v2_contract import (
        normalize_v2_payload,
    )

    payload = json.loads(
        collector.canonical_path.read_text(encoding="utf-8")
    )
    normalized = normalize_v2_payload(payload)
    evidence = {
        step.alias: (
            step.evidence.normalized_family,
            step.evidence.source_type,
        )
        for unit in normalized.answer_units
        for step in unit.chain_steps
    }
    assert set(evidence) == {"M1", "L1", "V1", "P1", "SURR1"}
    assert evidence["L1"] == ("memory", "current_decision_answer")
    assert evidence["V1"] == ("profile", "profile_fact")
    assert evidence["P1"] == ("pathway", "behavioral_pathway")
    assert evidence["SURR1"][0] == "surroundings"


def test_late_tool_planner_failure_does_not_erase_valid_envelope() -> None:
    agent = _agent(1)
    roles = _roles(1)
    roles["tool_planner"] = lambda _payload: (_ for _ in ()).throw(
        RuntimeError("tool planner unavailable")
    )
    agent.configure_agentic_runtime(
        run_id="late-tool-failure-test",
        llm_roles=roles,
    )

    action_result = agent.dock_and_send()
    assert "reflection_decision" in action_result
    assert "reflection_decision_error" not in action_result
    assert action_result["reflection_decision"]["decision"]["tasks"][0][
        "status"
    ] == "completed"


def test_reflection_artifacts_exclude_secret_and_private_source_surfaces(
    tmp_path,
) -> None:
    sentinel = "REFLECTION_TEST_SECRET"
    agent = _agent(1)
    agent.profile.update(
        {
            "api_key": sentinel,
            "embedding": [0.1, 0.2],
            "raw_prompt": sentinel,
            "retrieval_hit": {"score": 0.99, "text": sentinel},
        }
    )
    agent.ABM_snapshot.update(
        {
            "Authorization": f"Bearer {sentinel}",
            "raw_response": sentinel,
        }
    )
    agent.build_memory_system().append_inbound(
        source_id="warning-system",
        source_type="signal",
        content=[
            f"api_key={sentinel}",
            {
                "message": "A safe warning remains.",
                "raw_prompt": sentinel,
                "embedding": [0.1, 0.2],
            },
        ],
        decision_point=0,
        tick=0,
    )
    agent.configure_agentic_runtime(
        run_id="reflection-security-test",
        llm_roles=_roles(1),
    )
    action_result = agent.dock_and_send()
    action_result["results"] = [
        {
            "tool_id": 1,
            "allowed": False,
            "reason": f"password={sentinel}",
            "payload": {
                "receiver_id": "shelter-1",
                "element_type": "message",
                "narrative": "Safe tool narrative",
                "content": [
                    f"Authorization: Bearer {sentinel}",
                    {
                        "message": "Safe tool content",
                        "api_key": sentinel,
                        "embedding": [0.1, 0.2],
                        "raw_response": sentinel,
                    },
                ],
            },
        }
    ]

    collector = ReflectionIngestionCollector(
        repo_root=tmp_path,
        run_id="reflection-security-test",
        write_incremental=False,
    )
    assert "reflection_decision" in action_result, action_result.get(
        "reflection_decision_error"
    )
    decision = action_result["reflection_decision"]["decision"]
    begun = collector.begin_agent_execution(
        agent_id=agent.id,
        decision_point=decision["decision_point"],
        tick=decision["tick"],
        step_id="security",
    )
    recorded = collector.record_agent_execution(
        execution_token=begun["capture_token"],
        agent_id=agent.id,
        action_result=action_result,
        decision_point=decision["decision_point"],
        tick=decision["tick"],
        step_id="security",
    )
    assert recorded["accepted"] is True
    summary = collector.finalize(status="success")
    assert summary["saved_canonical"] is True

    raw_text = collector.raw_path.read_text(encoding="utf-8")
    canonical_text = collector.canonical_path.read_text(encoding="utf-8")
    serialized_reflection_fields = json.dumps(
        {
            key: value
            for key, value in action_result.items()
            if key.startswith("reflection_")
        },
        ensure_ascii=False,
    )
    serialized_summary = json.dumps(summary, ensure_ascii=False)
    for output in (
        raw_text,
        canonical_text,
        serialized_reflection_fields,
        serialized_summary,
    ):
        assert sentinel not in output
        assert '"embedding"' not in output
        assert '"raw_prompt"' not in output
        assert '"raw_response"' not in output
        assert '"retrieval_hit"' not in output

    canonical = json.loads(canonical_text)
    memory_text = canonical["agents"][0]["decisions"][0]["memory_view"][0][
        "reflection_text"
    ]
    tool_content = canonical["simulation_context"][
        "simulation_tool_call_table"
    ][0]["content"]
    assert "[REDACTED]" in memory_text
    assert "Safe tool content" in json.dumps(tool_content)


def test_dispatch_exception_returns_the_exact_prebuilt_envelope(
    monkeypatch,
) -> None:
    agent = _agent(1)
    network = {
        "connected_elements": [{"id": "receiver-1", "attributes": {"narrative": "Receiver"}}]
    }
    agent.update_network_snapshot_to_json_task(network)
    roles = _roles(1)
    roles["tool_planner"] = lambda _payload: {
        "tool_plan": {
            "plan_title": "Send",
            "dispositions": [
                {
                    "source_task_id": "T1",
                    "decision": "action",
                    "reason": "A message is required.",
                    "group_id": "G1",
                }
            ],
            "groups": [
                {
                    "group_id": "G1",
                    "source_task_id": "T1",
                    "title": "Notify",
                    "objective": "Notify the receiver.",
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
                    "instruction": "Send the notification.",
                }
            ],
            "no_action_reason": None,
            "termination_decision": {"decision": "continue", "reason": "Continue.", "tool_task_id": None},
        }
    }
    roles["tool_execution"] = lambda _payload: {
        "tool": {
            "receiver_id": "receiver-1",
            "content": ["Notification"],
        }
    }
    agent.configure_agentic_runtime(
        run_id="dispatch-failure-test",
        llm_roles=roles,
    )
    monkeypatch.setattr(
        agent_module,
        "Docking_procedure",
        lambda **_kwargs: (_ for _ in ()).throw(
            RuntimeError("dispatch unavailable")
        ),
    )

    action_result = agent.dock_and_send()
    envelope = action_result["reflection_decision"]
    assert envelope["run_id"] == "dispatch-failure-test"
    assert action_result["results"][0]["reason"] == (
        "post_narration_dispatch_failed"
    )
