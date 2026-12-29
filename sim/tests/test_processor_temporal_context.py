"""Offline processor-to-model clock coverage through a conditional contact chain."""

import json

from simulation_engine.runtime.simulation_engine_v1_active_dev import processor
from tests.test_agent_reflection_envelope_v2 import _agent, _roles


def _request_context(payload, key):
    decoder = json.JSONDecoder()
    prompt = payload["prompt"]
    for index, character in enumerate(prompt):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(prompt[index:])
        except ValueError:
            continue
        if isinstance(value, dict) and key in value:
            return value
    raise AssertionError(f"Model request is missing {key}")


def test_processor_clock_reaches_agent_and_conditional_generators_without_tick_pushes(tmp_path, monkeypatch):
    design = _agent(1).agent_prompt_design
    plan = {
        "elements": [
            {"id": "sender", "type": "agent", "agent_type": "household",
             "profile": {"mobility": "limited"}, "agent_prompt_design": design,
             "memory_summarize": False, "memory_token_limit": 100000},
            {"id": "g1", "type": "generator", "abm_snapshot_access": "none"},
            {"id": "g2", "type": "generator", "abm_snapshot_access": "none"},
        ],
        "network": {"signaling_payload_batch": [
            {"layer_id": 1, "task_type": "ADD", "element_id": "sender", "element_type": "Agent",
             "element_connections": [{"element_id": "g1", "element_type": "Generator", "narrative": "Relay"}]},
            {"layer_id": 1, "task_type": "ADD", "element_id": "g1", "element_type": "Generator",
             "element_connections": [{"element_id": "g2", "element_type": "Generator", "narrative": "Receiver"}]},
        ]},
        "abm": {"access_level": {element_id: {"scope": "none"} for element_id in ("sender", "g1", "g2")}},
        "lifecycle": {"rules": []},
        "run_config": {
            "run_id": "temporal-integration", "seed": 9,
            "decision_points": 2, "ticks_per_decision_point": 2,
            "execution_plan": [{"type": "element_cycle", "element_ids": ["sender"], "action": "dock_and_send"}],
            "conditional_execution": {"flows": [{"flow_id": "relay", "stages": [
                {"agent_ids": ["sender"], "action": "dock_and_send"},
                {"generator_id": "g1", "action": "dock_and_send"},
                {"generator_id": "g2", "action": "dock_and_send"},
            ]}]},
            "reflection_ingestion": {"enabled": False},
        },
    }
    engine = processor(plan, llm=lambda _: (_ for _ in ()).throw(AssertionError("Unscripted model call")),
                       artifact_repo_root=tmp_path, terminal_trace=False)
    engine.initialize()
    requests = []
    roles = _roles(1)
    roles["tool_planner"] = lambda _: {"tool_plan": {
        "plan_title": "Notify relay",
        "dispositions": [{"source_task_id": "T1", "decision": "action", "reason": "Send notification.", "group_id": "G1"}],
        "groups": [{"group_id": "G1", "source_task_id": "T1", "title": "Notify", "objective": "Notify relay.", "tool_task_ids": ["TP1"]}],
        "tasks": [{"kind": "dock", "tool_task_id": "TP1", "group_id": "G1", "source_task_id": "T1", "receiver_id": "g1", "instruction": "Send notification."}],
        "no_action_reason": None,
        "termination_decision": {"decision": "continue", "reason": "Continue.", "tool_task_id": None},
    }}
    roles["tool_execution"] = lambda _: {"tool": {"receiver_id": "g1", "content": ["Notification"]}}

    def capture_agent(role, call):
        def wrapped(payload):
            key = {"task_planner": "current_decision_point", "tool_execution": "current_tool_task"}.get(role, "memory_context")
            requests.append(("sender", role, _request_context(payload, key)))
            return call(payload)
        return wrapped

    engine.elements["sender"].configure_agentic_runtime(
        run_id=engine.run_id,
        llm_roles={role: capture_agent(role, call) for role, call in roles.items()},
    )

    def generator_llm(element_id, role):
        def call(payload):
            context = _request_context(payload, "activation_context")["activation_context"]
            requests.append((element_id, role, context))
            if role == "planner":
                active = element_id == "g1"
                return {"decision": {"status": "action_required" if active else "no_action",
                                     "objective": "Relay to g2." if active else None,
                                     "reason": "Relay the notice." if active else "Notice received."}}
            if role == "responder":
                return {"tool_plan": {"tasks": [{"tool_task_id": "GT1", "receiver_id": "g2", "instruction": "Relay notification."}]}}
            return {"tool": {"receiver_id": "g2", "content": ["Relayed notification"]}}
        return call

    for element_id in ("g1", "g2"):
        engine.elements[element_id].configure_generator_runtime(
            stage_llms={role: generator_llm(element_id, role) for role in ("planner", "responder", "tool")}
        )

    pushes = []
    original_push = engine.abm.push_ABM_snapshots_to_elements

    def record_push(*args, **kwargs):
        pushes.append(kwargs)
        return original_push(*args, **kwargs)

    monkeypatch.setattr(engine.abm, "push_ABM_snapshots_to_elements", record_push)
    report = engine.run()
    assert report["status"] == "success", report.get("run_summary")
    assert pushes and all(push["tick"] == 0 for push in pushes)

    expected = [(1, 1), (1, 2), (2, 1), (2, 2)]
    expected_roles = {
        "sender": ("task_planner", "decomposition", "responder", "tool_planner", "tool_execution"),
        "g1": ("planner", "responder", "tool"),
        "g2": ("planner",),
    }
    assert len(requests) == 4 * sum(map(len, expected_roles.values()))
    for element_id, roles_for_element in expected_roles.items():
        for role in roles_for_element:
            contexts = [context for owner, worker, context in requests if (owner, worker) == (element_id, role)]
            coordinates = []
            for context in contexts:
                if element_id == "sender" and role in {"decomposition", "responder", "tool_planner"}:
                    assert "current_decision_point" not in context and "current_tick" not in context
                    active = context["memory_context"]["current_active_decision_point"]
                    coordinates.append((active["decision_point"], active["tick"]))
                    assert active["ABM_snapshot"] is None
                else:
                    coordinates.append((context["current_decision_point"], context["current_tick"]))
                    assert context["ABM_snapshot"] is None
                    assert not {"decision_point", "tick", "schema_version"} & context.keys()
            assert coordinates == expected, (element_id, role, coordinates)
