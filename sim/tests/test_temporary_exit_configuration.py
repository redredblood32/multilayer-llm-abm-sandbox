from copy import deepcopy
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from simulation_engine.contracts.temporary_exit_configuration import (
    configured_abm_colors, validate_temporary_exit_configuration,
)
from simulation_engine.runtime.simulation_engine_v1_active_dev import processor
from test_temporary_exit import _runtime, _snapshot
from test_run_readiness import _agent, _prompt, _report

RULES = [{"rule_id": "evacuated", "exit_colors": ["red"],
          "condition": "I evacuated.", "return_colors": ["blue"]}]
ABM = {"dp_colors": {1: {0: " Red "}, 9: {0: "BLUE"}}}
POLICY = {"rules": [{"rule_id": "red", "trigger_color": "red", "budget": 2,
                      "action": "activate", "agent_type": "resident"}]}


def descriptor():
    return _agent("a", agent_type="resident", temporary_exit_access=True,
                  agent_prompt_design=_prompt(schema_version="simulation_agent_prompt_design.v4",
                                              temporary_exit_rules=deepcopy(RULES)))


def engine(policy=None, abm=None):
    plan = {"elements": [], "abm": abm or {}, "network": {}, "run_config": {
        "run_id": "config-regression", "decision_points": 1, "ticks_per_decision_point": 1,
        "reflection_ingestion": {"enabled": False}}, "lifecycle": policy or {"rules": []}}
    obj = processor(plan, llm=lambda *a, **k: "{}")
    obj._refresh_runtime_context_after_lifecycle_change = lambda **kw: {}
    return obj


@pytest.mark.parametrize("version,temporary,accepted", [
    ("v3", False, True), ("v3", True, True), ("v4", True, True),
    ("v4", False, False), ("v5", True, False),
])
def test_permanent_control_schema_through_processor(version, temporary, accepted):
    runtime = _runtime()
    runtime.calculate(_snapshot("red"), 1)
    request = {"type": "terminate_self", "requester_id": "a", "target_element_id": "a",
               "receiver_id": "terminate", "content": ["TRUE"], "tool_task_id": "TP1",
               "source_task_id": None, "decision_context_id": "dp-1",
               "plan_schema_version": "simulation_agent_tool_plan." + version,
               "termination_decision": {"decision": "terminate", "reason": "done", "tool_task_id": "TP1"},
               "final_leaf": True}
    agent = SimpleNamespace(id="a", element_type="Agent", element_active=True, llm=None,
                            self_termination_access=True, temporary_exit_access=temporary,
                            json_task={}, lifecycle_runtime=runtime,
                            dock_and_send=lambda: {"results": [], "tools_total": 0,
                                "tools_allowed": 0, "tools_rejected": 0, "lifecycle_requests": [request]})
    proc = engine()
    proc.elements = {"a": agent}
    report = proc._step_element_cycle({"step_id": "s", "type": "element_cycle", "element_ids": ["a"],
                                      "element_type": "Agent", "action": "dock_and_send"}, dp=1, tick=1)
    assert runtime.terminated is accepted
    if accepted:
        assert not agent.element_active
        assert not runtime.calculate(_snapshot("blue"), 2).element_active_for_current_dp
        assert not runtime.activate()["ok"]
    else:
        assert "invalid_tool_plan_schema_version" in str(report)


@pytest.mark.parametrize("rules", [[], [{"budget": 0}], [{"budget": 1, "action": "terminate"}],
                                     [{"budget": 1, "agent_type": "other"}]])
def test_invalid_policy_rejected_consistently_before_mutation(rules):
    policy = {"rules": rules}
    agents = {"a": descriptor()}
    issues = validate_temporary_exit_configuration(agents, policy, ABM)
    assert [i.code for i in issues] == ["activation"]
    readiness = _report(agent_descriptors=agents, lifecycle_payload=policy, abm_payload=ABM)
    assert not readiness.ready
    assert issues[0].message in readiness.blockers
    proc = engine(policy, ABM)
    agent = SimpleNamespace(**agents["a"], element_type="Agent", element_active=True, json_task={})
    other = SimpleNamespace(id="other", element_type="Agent", element_active=True, json_task={})
    proc.elements = {"other": other, "a": agent}
    with pytest.raises(ValueError, match="no positive-budget activation rule") as exc:
        proc.initialize_lifecycle_policy()
    assert issues[0].message in str(exc.value)
    for obj in (agent, other):
        assert obj.element_active
        assert not hasattr(obj, "lifecycle_runtime")
        assert obj.json_task == {}


def test_valid_policy_with_zero_budget_return_and_normalized_later_color():
    policy = deepcopy(POLICY)
    policy["rules"].append({"rule_id": "blue", "trigger_color": "blue", "budget": 0})
    agent = descriptor()
    agent["agent_prompt_design"]["temporary_exit_rules"][0]["return_colors"] = [" BLUE "]
    assert configured_abm_colors(ABM) == ("blue", "red", "white")
    assert not validate_temporary_exit_configuration({"a": agent}, policy, ABM)
    assert _report(agent_descriptors={"a": agent}, lifecycle_payload=policy, abm_payload=ABM).ready
    proc = engine(policy, ABM)
    proc.elements = {"a": SimpleNamespace(**agent, element_type="Agent", element_active=True, json_task={})}
    report = proc.initialize_lifecycle_policy()
    assert report["enabled"] is True and report["attached_agent_ids"] == ["a"]
    proc.elements = {}
    assert proc.initialize_lifecycle_policy()["enabled"] is False


@pytest.mark.parametrize("field", ["exit_colors", "return_colors"])
@pytest.mark.parametrize("color", ["bleu", "orange"])
def test_unconfigured_colors_block_run_readiness_and_backend(field, color):
    agent = descriptor()
    agent["agent_prompt_design"]["temporary_exit_rules"][0][field] = [color]
    issues = validate_temporary_exit_configuration({"a": agent}, POLICY, ABM)
    assert len(issues) == 1
    assert all(word in issues[0].message for word in ("Agent a", "evacuated", field, color))
    assert not _report(agent_descriptors={"a": agent}, lifecycle_payload=POLICY, abm_payload=ABM).ready
    proc = engine(POLICY, ABM)
    obj = SimpleNamespace(**agent, element_type="Agent", element_active=True, json_task={})
    proc.elements = {"a": obj}
    with pytest.raises(ValueError, match=color):
        proc.initialize_lifecycle_policy()
    assert obj.element_active and not hasattr(obj, "lifecycle_runtime")


def test_color_selector_preserves_saved_values_across_grid_change():
    def app():
        import streamlit as st
        from simulation_engine.interface_designs.element_settings_card_editor import _temporary_exit_color_selector
        available = tuple(st.session_state.get("colors", ["white", "red", "blue", "green"]))
        selected = st.session_state.get("saved", ["red", "bleu"])
        st.session_state["saved"] = _temporary_exit_color_selector("Exit colours", selected, available, key="colors_widget")
    at = AppTest.from_function(app).run()
    assert not at.exception
    assert at.multiselect[0].value == ["red", "bleu"]
    assert at.multiselect[0].options == [
        "white", "yellow", "orange", "red", "blue", "green", "bleu (saved colour)",
    ]
    assert not at.error
    at.multiselect[0].set_value(["red", "green"]).run()
    at.session_state["colors"] = ["white", "red"]
    at.run()
    assert not at.exception
    assert at.multiselect[0].value == ["red", "green"]
    assert "green (saved colour)" in at.multiselect[0].options
    assert not at.error
    at.multiselect[0].set_value(["yellow", "blue"]).run()
    assert at.session_state["saved"] == ["yellow", "blue"]
    assert not at.error and not at.exception


def test_cluster_and_agent_card_roundtrip_preserves_color_selection():
    from simulation_engine.interface_designs import element_settings_card_editor as cards
    design = descriptor()["agent_prompt_design"]
    draft = {"values": deepcopy(design)}
    session = {}
    state = cards.ensure_cluster_state(session, "cluster", draft=draft,
                                       self_termination_access=False, temporary_exit_access=True)
    saved = cards.cluster_values_from_state(state)
    cards.mark_cluster_saved(session, "cluster", draft={"values": saved},
                             self_termination_access=False, temporary_exit_access=True)
    restored = cards.ensure_cluster_state(session, "cluster", draft={"values": saved},
                                          self_termination_access=False, temporary_exit_access=True)
    assert restored["temporary_exit_rules"] == RULES
    child_design = {**design, "temporary_exit_rules": restored["temporary_exit_rules"]}
    child = cards.ensure_agent_state({}, "child", profile={"age": 30}, pathways=None,
                                     prompt_design=child_design, self_termination_access=False,
                                     temporary_exit_access=True)
    candidate = cards.agent_candidate_from_state(child, self_termination_access=False,
                                                 temporary_exit_access=True)
    assert candidate["prompt_design"]["temporary_exit_rules"] == RULES
    # Editing a child buffer must not mutate saved cluster rules.
    child["temporary_exit_rules"][0]["return_colors"].append("white")
    assert restored["temporary_exit_rules"] == RULES
