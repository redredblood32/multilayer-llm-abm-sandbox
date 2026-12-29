from __future__ import annotations

import json
from types import SimpleNamespace

from simulation_engine.runtime.reflection_ingestion_collector import (
    ReflectionIngestionCollector,
)
from simulation_engine.runtime.simulation_engine_v1_active_dev import Agent, processor


def test_expected_execution_without_an_envelope_is_raw_only(tmp_path) -> None:
    collector = ReflectionIngestionCollector(
        repo_root=tmp_path,
        run_id="collector-entrypoint-test",
        write_incremental=False,
    )
    begun = collector.begin_agent_execution(
        agent_id="agent-1",
        decision_point=1,
        tick=0,
        step_id="agent-cycle",
    )
    recorded = collector.record_agent_execution(
        execution_token=begun["capture_token"],
        agent_id="agent-1",
        action_result={
            "results": [
                {
                    "payload": {
                        "sender_id": "agent-1",
                        "receiver_id": "agent-2",
                        "element_type": "tool",
                        "content": [{"message": "Attempted delivery"}],
                        "narrative": "Agent narrative.",
                    },
                    "docking_result": None,
                    "memory_delivery": {
                        "recorded": True,
                        "memory_event_id": "ME-OUT-1",
                    },
                }
            ]
        },
        decision_point=1,
        tick=0,
        step_id="agent-cycle",
    )
    summary = collector.finalize(status="success")

    assert recorded["reason"] == "missing_reflection_decision"
    assert recorded["docking_protocol_count"] == 1
    assert summary["saved_raw"] is True
    assert summary["saved_canonical"] is False
    assert summary["missing_envelope_count"] == 1
    assert summary["canonical_withheld_reason"] == "no_reflection_decisions"
    raw = json.loads(collector.raw_path.read_text(encoding="utf-8"))
    assert raw["readiness"]["canonical_ready"] is False
    row = raw["context_tables"]["docking_protocol_table"][0]
    assert row["payload"]["receiver_id"] == "agent-2"
    assert row["delivery_status"] == "rejected"
    assert row["sender_memory_event_id"] == "ME-OUT-1"


def test_generator_hook_captures_landed_rejected_and_nested_raw_payloads(
    tmp_path,
) -> None:
    collector = ReflectionIngestionCollector(
        repo_root=tmp_path,
        run_id="generator-docking-test",
        write_incremental=False,
    )
    runtime = processor.__new__(processor)
    runtime.reflection_collector = collector
    runtime._record_error = lambda **_kwargs: None
    generator = SimpleNamespace(id="generator-001", element_type="generator")
    landed_payload = {
        "sender_id": "generator-001",
        "receiver_id": "agent-1",
        "element_type": "tool",
        "content": [
            {
                "warning": {
                    "severity": "high",
                    "areas": ["north", "west"],
                }
            }
        ],
        "narrative": "Government warning.\nEvacuate if instructed.",
    }
    rejected_payload = {
        "sender_id": "generator-001",
        "receiver_id": "agent-2",
        "element_type": "tool",
        "content": [{"message": "Second warning"}],
        "narrative": "Rejected warning.",
    }
    action_result = {
        "results": [
            {
                "payload": landed_payload,
                "docking_result": {
                    "success": True,
                    "landing_result": {
                        "memory_event": {"memory_event_id": "ME-IN-1"}
                    },
                },
            },
            {
                "payload": rejected_payload,
                "docking_result": {
                    "success": False,
                    "landing_result": None,
                },
            },
            {
                "payload": {
                    "sender_id": "generator-001",
                    "receiver_id": "agent-3",
                    "content": [],
                    "narrative": "Missing element type.",
                },
                "docking_result": None,
            },
        ]
    }

    result = runtime._record_reflection_ingestion_event(
        execution_token=None,
        element_obj=generator,
        action="dock_and_send",
        action_result=action_result,
        dp=4,
        tick=7,
        step_id="generator-cycle",
    )

    assert result == {
        "enabled": True,
        "recorded": True,
        "docking_protocol_count": 2,
        "invalid_docking_protocol_count": 1,
    }
    rows = collector.build_capture_payload()["context_tables"][
        "docking_protocol_table"
    ]
    assert [row["delivery_status"] for row in rows] == [
        "landed",
        "rejected",
    ]
    assert rows[0]["payload"] == landed_payload
    assert rows[0]["receiver_memory_event_id"] == "ME-IN-1"
    assert rows[1]["payload"] == rejected_payload
    assert rows[1]["receiver_memory_event_id"] is None


def test_harness_projection_is_task_scoped_and_redacts_private_fields(tmp_path) -> None:
    collector = ReflectionIngestionCollector(
        repo_root=tmp_path,
        run_id="collector-harness-test",
        write_incremental=False,
    )
    envelope = {
        "agent": {"agent_id": "agent-1"},
        "decision": {
            "decision_context_id": "CTX-1",
            "tasks": [{"task_id": "T1"}, {"task_id": "T2"}],
        },
    }
    rows = collector._reflection_safe_harness_rows(
        {
            "generation_pipeline": {
                "harness_trace": [
                    {
                        "trace_id": "CTX-1::harness::1",
                        "sequence": 1,
                        "subagent_name": "Responder",
                        "role": "responder",
                        "provider": "openrouter",
                        "model": "example/model",
                        "status": "completed",
                        "task_ids": ["T1"],
                        "input": {
                            "question": "Choose a route",
                            "api_key": "must-not-escape",
                        },
                        "output": {
                            "answer": "south",
                            "raw_response": "must-not-escape",
                        },
                    }
                ]
            }
        },
        envelope=envelope,
        runtime={
            "decision_point": 4,
            "tick": 7,
            "step_id": "agent-cycle",
        },
    )

    assert rows == [
        {
            "agent_id": "agent-1",
            "decision_context_id": "CTX-1",
            "decision_point": 4,
            "input": {"question": "Choose a route"},
            "model": "example/model",
            "output": {"answer": "south"},
            "provider": "openrouter",
            "role": "responder",
            "sequence": 1,
            "status": "completed",
            "step_id": "agent-cycle",
            "subagent_name": "Responder",
            "task_ids": ["T1"],
            "tick": 7,
            "trace_id": "CTX-1::harness::1",
        }
    ]


def test_agent_harness_row_records_model_role_and_sanitized_structured_io() -> None:
    agent = Agent.__new__(Agent)

    def responder(_payload):
        return "unused"

    responder.provider_name = "openrouter"
    responder.model_name = "example/model"
    master = {
        "context": {"decision_context_id": "CTX-1"},
        "harness_trace": [],
    }

    agent._append_harness_trace(
        master,
        llm=responder,
        role="responder",
        subagent_name="Responder",
        task_ids=["T1"],
        input_payload={"question": "Choose", "raw_prompt": "private"},
        output_payload={"answer": "south", "raw_response": "private"},
    )

    assert master["harness_trace"] == [
        {
            "trace_id": "CTX-1::harness::1",
            "sequence": 1,
            "subagent_name": "Responder",
            "role": "responder",
            "provider": "openrouter",
            "model": "example/model",
            "status": "completed",
            "task_ids": ["T1"],
            "input": {"question": "Choose"},
            "output": {"answer": "south"},
        }
    ]
