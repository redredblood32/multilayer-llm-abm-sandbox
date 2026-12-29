"""Exercise the real DP hooks -> lifecycle -> planner -> docking -> export path."""
from copy import deepcopy
import json

import pytest

from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime
from simulation_engine.sub_agents.agent_task_planner import Agent_task_planner
from simulation_engine.contracts.contract import simulation_engine_run_report_path
from simulation_engine.contracts.reflection_v2_contract import validate_reflection_signals_payload
from reflection_engine.Reflection_engine_main.reflection_upload import parse_reflection_upload
from test_agent_reflection_envelope_v2 import _authored_item, _roles
from test_network_lifecycle_visibility import _add_edge


def _plan():
    return {
        "elements": [{
            "id": name, "type": "agent", "agent_type": "household",
            "profile": {"mobility": "limited"},
            "memory_summarize": False, "memory_token_limit": 100000,
            "agent_prompt_design": {
                "schema_version": "simulation_agent_prompt_design.v3",
                "task_planner_instructions": "Select every authored item.",
                "responder_instructions": "Answer each selected item.",
                "authored_task": "Make the declared decisions.",
                "authored_items": [_authored_item("A1", "Make decision 1.")],
            },
        } for name in ("a", "b", "c")],
        "abm": {
            "grid_size": 4, "subgrid_size": 2, "cell_capacity": 2,
            "initial_positions": {"a": [0, 0], "b": [0, 1], "c": [3, 3]},
        },
        "network": {"signaling_payload_batch": [{
            "layer_id": layer, "task_type": "ADD", "element_id": source,
            "element_type": "Agent", "element_connections": [
                {"element_id": target, "element_type": "Agent", "narrative": target}
                for target in ("a", "b", "c") if target != source
            ],
        } for layer in (1, 2) for source in ("a", "b", "c")]},
        "lifecycle": {"rules": [
            {"rule_id": color, "trigger_color": color, "budget": 1}
            for color in ("red", "yellow")
        ]},
        "run_config": {
            "run_id": "eligible-visibility", "decision_points": 3,
            "ticks_per_decision_point": 2, "seed": 1,
            "reflection_ingestion": {"enabled": True},
            "decision_point_hooks": {
                "1": {"abm_commands": {
                    "colors": [{"type": "subgrid", "index": 0, "color": "red"}],
                    "states": [{"element_id": "c", "element_active": True}],
                }},
                "3": {"abm_commands": {
                    "colors": [{"type": "subgrid", "index": 0, "color": "yellow"}],
                }},
            },
        },
    }


def _configure_roles(owner):
    for element_id, agent in owner.elements.items():
        roles = _roles(1)
        if element_id == "a":
            roles["tool_planner"] = lambda _: {"tool_plan": {
                "plan_title": "Send decision", "dispositions": [{
                    "source_task_id": "T1", "decision": "action",
                    "reason": "Share decision with b.", "group_id": "G1",
                }], "groups": [{
                    "group_id": "G1", "source_task_id": "T1", "title": "Share",
                    "objective": "Tell b the decision.", "tool_task_ids": ["TP1"],
                }], "tasks": [{
                    "kind": "dock", "tool_task_id": "TP1", "group_id": "G1",
                    "source_task_id": "T1", "receiver_id": "b",
                    "instruction": "Send the decision.",
                }], "no_action_reason": None,
                "termination_decision": {"decision": "continue", "reason": "Continue.", "tool_task_id": None},
            }}
            roles["tool_execution"] = lambda _: {"tool": {
                "receiver_id": "b", "content": ["VISIBLE_WAITING_MESSAGE"],
            }}
        agent.configure_agentic_runtime(run_id=owner.run_id, llm_roles=roles)


def _capture_planner(monkeypatch, owner):
    calls = []
    original = Agent_task_planner._planner_context

    def capture(planner):
        context = original(planner)
        agent_id = planner.Fulltask["agent_id"]
        calls.append({
            "id": agent_id, "dp": planner.Fulltask["decision_point"],
            "context": deepcopy(context),
            "routing": deepcopy(owner.network_obj.routing_index[agent_id]),
            "memory": deepcopy(owner.elements[agent_id].memory_obj.events),
        })
        return context

    monkeypatch.setattr(Agent_task_planner, "_planner_context", capture)
    return calls


@pytest.mark.parametrize("conditional", [False, True])
def test_eligible_waiting_agents_visible_in_actual_planner_and_postsim_handoff(tmp_path, monkeypatch, conditional):
    plan = _plan()
    if conditional:
        plan["run_config"]["conditional_execution"] = {"flows": [{
            "flow_id": "a-to-b", "stages": [
                {"agent_ids": ["a"], "action": "dock_and_send"},
                {"agent_ids": ["b"], "action": "dock_and_send"},
            ],
        }]}
    owner = runtime.processor(plan, llm=lambda _: {}, artifact_repo_root=tmp_path)
    owner.initialize()
    _configure_roles(owner)
    calls = _capture_planner(monkeypatch, owner)
    hook_views = []
    original_hooks = owner._apply_dp_hooks

    def hooks(dp):
        result = original_hooks(dp)
        hook_views.append((dp, len(calls), deepcopy(owner.network_obj.snapshot_index)))
        return result

    monkeypatch.setattr(owner, "_apply_dp_hooks", hooks)
    report = owner.run()
    assert report["status"] == "success", report["run_summary"]["errors"]
    assert [(c["dp"], c["id"]) for c in calls] == [(1, "a"), (1, "b"), (3, "a"), (3, "b")]
    first_a = report["decision_points"][1]["ticks"][1]["steps"]["agent_cycle"]["element_results"]["a"]
    assert bool(first_a.get("conditional_execution", {}).get("triggered")) is conditional
    # Hooks publish previous lifecycle state. No planner ran in that interval.
    assert hook_views[0][1] == 0
    assert hook_views[0][2]["a"]["connected_elements"] == []
    for call in calls:
        snapshot = call["context"]["network_snapshot"]
        visible = tuple(node["id"] for node in snapshot["connected_elements"])
        assert visible == call["routing"]
        assert visible == (("b",) if call["id"] == "a" else ())
        if call["id"] == "b":
            assert "VISIBLE_WAITING_MESSAGE" in json.dumps(call["memory"])
    assert not owner.elements["c"].element_active
    assert owner.elements["c"].lifecycle_runtime.remaining_executions == 0
    assert report["decision_points"][1]["hook_result"]["blocked_lifecycle_state_commands"]
    for layer in owner.network_obj.layer_index.values():
        assert set(layer.nodes) == {"a", "b", "c"}
        assert len(layer.edges) == 6
    # Real collector output must still be accepted by the post-simulation consumer.
    canonical = owner.reflection_collector.canonical_path
    assert canonical.exists(), report["run_summary"]["reflection_ingestion"]
    raw = canonical.read_bytes()
    payload = validate_reflection_signals_payload(json.loads(raw))
    assert payload["schema_version"] == "reflection_signals.v2"
    parsed = parse_reflection_upload(raw, canonical.name)
    assert parsed.decision_context_count == 4
    assert parsed.answer_count == 4
    assert len(payload["agents"]) == 2


@pytest.mark.parametrize("when", ["initialize", "snapshot_step", "after_action"])
def test_invalid_runtime_identity_stops_run_and_withholds_successful_handoff(tmp_path, monkeypatch, when):
    plan = _plan()
    if when == "initialize":
        plan["network"]["signaling_payload_batch"][0]["element_connections"].append({"element_id": "2"})
    owner = runtime.processor(plan, llm=lambda _: {}, artifact_repo_root=tmp_path)
    calls = _capture_planner(monkeypatch, owner)
    if when != "initialize":
        owner.initialize()
        _configure_roles(owner)
        if when == "snapshot_step":
            # Change topology after DP hooks/lifecycle, before an explicit snapshot step.
            original_tick = owner._run_tick
            def tick(dp, tick):
                _add_edge(owner.network_obj, layer_id=9, source_id="a", target_id="2")
                return original_tick(dp, tick)
            monkeypatch.setattr(owner, "_run_tick", tick)
            owner.execution_plan.insert(0, {"type": "network_snapshot", "step_id": "refresh"})
        else:
            original_action = owner.elements["a"].dock_and_send
            def action(**kwargs):
                result = original_action(**kwargs)
                _add_edge(owner.network_obj, layer_id=9, source_id="a", target_id="2")
                return result
            monkeypatch.setattr(owner.elements["a"], "dock_and_send", action)
    with pytest.raises(runtime.RuntimeNetworkIdentityError, match="'2' \\(str\\)"):
        owner.run()
    assert [c["id"] for c in calls] == (["a"] if when == "after_action" else [])
    report = json.loads(simulation_engine_run_report_path(tmp_path, owner.run_id).read_text())
    assert report["status"] == "error"
    assert any("RuntimeNetworkIdentityError" in row["error"] for row in report["run_summary"]["errors"])
    assert not owner.reflection_collector.canonical_path.exists()


@pytest.mark.parametrize("conditional", [False, True])
def test_failed_attempt_exhausts_budget_and_hides_agent_before_next_planner(tmp_path, monkeypatch, conditional):
    plan = _plan()
    plan["run_config"]["decision_points"] = 2
    owner = runtime.processor(plan, llm=lambda _: {}, artifact_repo_root=tmp_path)
    owner.initialize()
    _configure_roles(owner)
    calls = _capture_planner(monkeypatch, owner)
    attempts = []

    def failed_action():
        attempts.append("a")
        raise RuntimeError("deliberate action failure")

    monkeypatch.setattr(owner.elements["a"], "dock_and_send", failed_action)
    if conditional:
        # Dispatch through the real conditional executor inside the tick step.
        # B then retains its ordinary scheduled turn.
        original_cycle = owner._step_element_cycle
        def cycle(step, dp, tick, step_index=0):
            if step.get("element_type") == "Agent" and dp == 1 and tick == 1:
                request = owner._execute_conditional_element_request(
                    request={"flow_id": "test", "stage_index": 1,
                             "parent_element_id": "b", "element_id": "a",
                             "action": "dock_and_send"},
                    dp=dp, tick=tick, step_id="conditional-attempt", kwargs={},
                    include_docking_results=True,
                )
                assert request["ok"] is False
            return original_cycle(step, dp, tick, step_index)
        monkeypatch.setattr(owner, "_step_element_cycle", cycle)
    owner.run()
    assert attempts == ["a"]
    assert [(c["dp"], c["id"]) for c in calls] == [(1, "b")]
    assert calls[0]["routing"] == ()
    assert calls[0]["context"]["network_snapshot"]["connected_elements"] == []
    assert owner.elements["a"].lifecycle_runtime.remaining_executions == 0


def test_terminal_agent_never_reappears_when_colour_becomes_eligible(tmp_path, monkeypatch):
    plan = _plan()
    # C's subgrid becomes eligible, but its terminal state must take precedence.
    plan["run_config"]["decision_point_hooks"]["3"]["abm_commands"]["colors"].append(
        {"type": "subgrid", "index": 3, "color": "red"}
    )
    owner = runtime.processor(plan, llm=lambda _: {}, artifact_repo_root=tmp_path)
    owner.initialize()
    _configure_roles(owner)
    owner._apply_element_lifecycle_command(
        command={"target_element_id": "c", "terminal": True},
        dp=0, tick=0, step_id="terminate", source="test",
    )
    calls = _capture_planner(monkeypatch, owner)
    report = owner.run()
    assert report["status"] == "success"
    assert owner.abm.subgrid_colors[3] == "red"
    assert owner.elements["c"].lifecycle_runtime.terminated
    assert all(call["id"] != "c" and "c" not in call["routing"] for call in calls)
