"""Permanent Tool Planner design panel: editors, drafts, saving and runtime prompt."""
from __future__ import annotations

from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import element_settings_card_editor as esc
from simulation_engine.sub_agents.agent_prompt_design import (
    AgentPromptDesignError,
    validate_agent_prompt_design,
)
from simulation_engine.sub_agents.agent_tool_planner import Agent_tool_planner
from tests.test_preview_element_workspace import _source_of
from tests.test_run_readiness import _prompt
from tests.test_temporary_exit_editor_sync import _cluster_app
from tests.test_tool_planner_prompt_optimization import _plan, _variables

HEADING = "ADDITIONAL TOOL PLANNER INSTRUCTIONS"
RULE = {"rule_id": "sheltered", "exit_colors": ["red"],
        "condition": "I reached shelter.", "return_colors": ["blue"]}
COMBINATIONS = list(product([False, True], repeat=2))


def _button(app, label):
    return next(w for w in app.button if w.label == label)


def _field(app, label):
    return next(w for w in app.text_area if w.label == label)


# ---------------------------------------------------------------------------
# Prompt-design schema
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("version", ["v3", "v4"])
def test_existing_designs_without_the_field_are_unchanged(version):
    design = _prompt()
    access = {}
    if version == "v4":
        design = _prompt(schema_version="simulation_agent_prompt_design.v4",
                         temporary_exit_rules=[RULE])
        access = {"temporary_exit_access": True}
    normalized = validate_agent_prompt_design(design, **access)
    assert "tool_planner_instructions" not in normalized
    assert validate_agent_prompt_design(
        {**design, "tool_planner_instructions": "   "}, **access
    ) == normalized
    assert validate_agent_prompt_design(
        {**design, "tool_planner_instructions": " Keep briefs short. "}, **access
    )["tool_planner_instructions"] == "Keep briefs short."
    with pytest.raises(AgentPromptDesignError):
        validate_agent_prompt_design({**design, "tool_planner_instructions": 5}, **access)


# ---------------------------------------------------------------------------
# Card editors in both layouts and all lifecycle-permission combinations
# ---------------------------------------------------------------------------

def _panel_app(kind, terminate, temporary, *, section_only, expanded="tool_planning"):
    return AppTest.from_string('''
import streamlit as st
from simulation_engine.interface_designs import element_settings_card_editor as esc
kind, terminate, temporary, section_only, expanded = KIND, TERM, TEMP, ONLY, EXPANDED
element = kind + "-test"
if kind == "agent":
    state = esc.ensure_agent_state(st.session_state, element, profile={"age": 30}, pathways=[],
        prompt_design=None, self_termination_access=terminate, temporary_exit_access=temporary)
else:
    state = esc.ensure_cluster_state(st.session_state, element, draft={"values": {}, "saved_pages": []},
        self_termination_access=terminate, temporary_exit_access=temporary)
if not st.session_state.get("seeded"):
    state["expanded_section"] = expanded
    st.session_state.seeded = True
for section, label in (esc.AGENT_SECTION_LABELS if kind == "agent" else esc.CLUSTER_SECTION_LABELS).items():
    st.button("Open " + label, on_click=esc.set_expanded_section, args=(element, section))
active = state["expanded_section"] if section_only else None
if kind == "agent":
    esc.render_agent_contract_cards(st.session_state, element, profile={"age": 30}, pathways=[],
        prompt_design=None, self_termination_access=terminate, temporary_exit_access=temporary,
        active_section=active)
else:
    esc.render_cluster_contract_cards(st.session_state, element, draft={"values": {}, "saved_pages": []},
        self_termination_access=terminate, temporary_exit_access=temporary, saved_pages=set(),
        invalid_pages=set(), child_grounding=[], ready_to_publish=False, active_section=active)
'''.replace("KIND", repr(kind)).replace("TERM", repr(terminate)).replace("TEMP", repr(temporary))
       .replace("ONLY", repr(section_only)).replace("EXPANDED", repr(expanded))).run()


@pytest.mark.parametrize("kind", ["agent", "cluster"])
@pytest.mark.parametrize("terminate,temporary", COMBINATIONS)
@pytest.mark.parametrize("section_only", [False, True])
def test_one_tool_planner_section_with_conditional_subsections(kind, terminate, temporary, section_only):
    app = _panel_app(kind, terminate, temporary, section_only=section_only)
    assert not app.exception
    headers = [m.value for m in app.markdown if "Tool Planner" in m.value]
    assert len(headers) == 1
    labels = [w.label for w in app.text_area]
    assert labels.count("Additional instructions (optional)") == 1
    assert ("Stopping condition" in labels) is terminate
    assert ("**Permanent termination**" in [m.value for m in app.markdown]) is terminate
    assert ("**Temporary exit**" in [m.value for m in app.markdown]) is temporary
    assert any(b.label == "Add temporary exit rule" for b in app.button) is temporary
    assert any("Leave empty to use the standard instructions." in w.proto.help for w in app.text_area)
    save = "Save agent design" if kind == "agent" else "Save Tool Planner draft"
    assert any(b.label == save for b in app.button)
    if kind == "cluster":
        required = 2 + int(terminate) + int(temporary)
        assert f"0 of {required} required drafts saved." in [c.value for c in app.caption]
    assert "Self-termination rule" not in esc.AGENT_SECTION_LABELS.values()
    assert "Temporary exit rules" not in esc.CLUSTER_SECTION_LABELS.values()


@pytest.mark.parametrize("kind", ["agent", "cluster"])
@pytest.mark.parametrize("legacy", ["self_termination", "temporary_exit", "Tool Planner"])
def test_legacy_and_restored_selections_open_the_combined_panel(kind, legacy):
    app = _panel_app(kind, True, True, section_only=True, expanded=legacy)
    assert not app.exception
    state = app.session_state[esc.CARD_STATE_REGISTRY_KEY][kind + "-test"]
    assert state["expanded_section"] == "tool_planning"
    assert _field(app, "Additional instructions (optional)")
    assert esc.normalize_section_id(kind, legacy) == "tool_planning"
    assert esc.normalize_section_id(kind, "decomposition") == "decomposition"


@pytest.mark.parametrize("kind", ["agent", "cluster"])
@pytest.mark.parametrize("section_only", [False, True])
def test_pending_instructions_survive_navigation_and_rule_actions(kind, section_only):
    app = _panel_app(kind, True, True, section_only=section_only)
    _field(app, "Additional instructions (optional)").set_value("Brief each recipient once.")
    _field(app, "Stopping condition").set_value("I have finished.")
    _button(app, "Add temporary exit rule").click().run()
    state = app.session_state[esc.CARD_STATE_REGISTRY_KEY][kind + "-test"]
    assert state["tool_planner_instructions"] == "Brief each recipient once."
    assert state["termination_condition"] == "I have finished."
    assert len(state["temporary_exit_rules"]) == 1
    _button(app, "Open Decomposition subagent").click().run()
    assert not any(w.label == "Stopping condition" for w in app.text_area)
    _button(app, "Open Tool Planner").click().run()
    assert _field(app, "Additional instructions (optional)").value == "Brief each recipient once."
    assert _field(app, "Stopping condition").value == "I have finished."
    assert state["dirty"] is True


def test_agent_candidate_includes_instructions_and_omits_blank_text():
    state = esc._new_agent_state({"age": 30}, [], _prompt(), False)
    assert esc.agent_candidate_from_state(state, self_termination_access=False)[
        "prompt_design"] == validate_agent_prompt_design(_prompt())
    state["tool_planner_instructions"] = " Name the recipient. "
    design = esc.agent_candidate_from_state(state, self_termination_access=False)["prompt_design"]
    assert design["tool_planner_instructions"] == "Name the recipient."


# ---------------------------------------------------------------------------
# Hidden lifecycle drafts across permission toggles
# ---------------------------------------------------------------------------

def test_disabled_lifecycle_drafts_stay_hidden_then_return_for_review():
    session: dict = {}
    full = _prompt(schema_version="simulation_agent_prompt_design.v4",
                   termination_condition="I have finished.",
                   temporary_exit_rules=[RULE], tool_planner_instructions="Keep briefs short.")
    kwargs = {"profile": {"age": 30}, "pathways": []}
    state = esc.ensure_agent_state(session, "a", prompt_design=full, self_termination_access=True,
                                   temporary_exit_access=True, **kwargs)
    state["expanded_section"] = "tool_planning"
    # Runtime save with both permissions off strips the lifecycle fields.
    stripped = _prompt(tool_planner_instructions="Keep briefs short.")
    state = esc.ensure_agent_state(session, "a", prompt_design=stripped, self_termination_access=False,
                                   temporary_exit_access=False, **kwargs)
    assert state["termination_condition"] == "I have finished."
    assert state["temporary_exit_rules"] == [RULE]
    assert state["dirty"] is False
    assert state["expanded_section"] == "tool_planning"
    candidate = esc.agent_candidate_from_state(state, self_termination_access=False)["prompt_design"]
    assert "termination_condition" not in candidate and "temporary_exit_rules" not in candidate
    assert candidate["tool_planner_instructions"] == "Keep briefs short."
    # Saving while disabled keeps the hidden drafts and leaves the buffer clean.
    esc.mark_agent_saved(session, "a", prompt_design=candidate, self_termination_access=False,
                         temporary_exit_access=False, **kwargs)
    state = session[esc.CARD_STATE_REGISTRY_KEY]["a"]
    assert state["termination_condition"] == "I have finished." and not state["dirty"]
    esc.reconcile_preview_agent_save(state, prompt_design=candidate, self_termination_access=False,
                                     temporary_exit_access=False, **kwargs)
    assert state["dirty"] is False
    # Re-enabling restores them as unsaved edits for review and saving.
    state = esc.ensure_agent_state(session, "a", prompt_design=candidate, self_termination_access=True,
                                   temporary_exit_access=True, **kwargs)
    assert state["termination_condition"] == "I have finished."
    assert state["temporary_exit_rules"] == [RULE]
    assert state["dirty"] is True
    saved = esc.agent_candidate_from_state(state, self_termination_access=True,
                                           temporary_exit_access=True)["prompt_design"]
    assert saved == validate_agent_prompt_design(full)


def test_cluster_draft_normalization_keeps_disabled_lifecycle_values_out_of_candidate():
    namespace = {"Any": object, "deepcopy": deepcopy}
    namespace.update(
        CLUSTER_PROMPT_DRAFT_KEY=pte.CLUSTER_PROMPT_DRAFT_KEY, CLUSTER_PROMPT_DRAFT_SCHEMA_VERSION=1,
        CLUSTER_PROMPT_PAGE_TASK_PLANNER="task_planner", CLUSTER_PROMPT_PAGE_SIMULATION_AGENT="simulation_agent",
        CLUSTER_PROMPT_PAGE_TOOL_PLANNER="tool_planner", CLUSTER_PROMPT_PAGE_TEMPORARY_EXIT="temporary_exit",
        AGENT_PROMPT_DESIGN_SCHEMA_VERSION="simulation_agent_prompt_design.v3",
        AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4="simulation_agent_prompt_design.v4",
    )
    for name in ("_cluster_prompt_required_pages", "_normalize_cluster_prompt_draft",
                 "_cluster_prompt_candidate"):
        exec(_source_of(name), namespace)
    values = _prompt(termination_condition="I have finished.", temporary_exit_rules=[RULE],
                     tool_planner_instructions="Keep briefs short.")
    form = {"self_termination_access": False, "temporary_exit_access": False,
            pte.CLUSTER_PROMPT_DRAFT_KEY: {"values": values, "saved_pages": [
                "task_planner", "simulation_agent", "tool_planner", "temporary_exit", "tool_planning"]}}
    draft = namespace["_normalize_cluster_prompt_draft"](form)
    assert draft["values"]["termination_condition"] == "I have finished."
    assert draft["values"]["temporary_exit_rules"] == [RULE]
    assert draft["saved_pages"] == ["simulation_agent", "task_planner", "tool_planning"]
    candidate = namespace["_cluster_prompt_candidate"](draft, self_termination_access=False)
    assert validate_agent_prompt_design(candidate, self_termination_access=False) == \
        validate_agent_prompt_design(_prompt(tool_planner_instructions="Keep briefs short."))
    enabled = namespace["_normalize_cluster_prompt_draft"](
        {**form, "self_termination_access": True, "temporary_exit_access": True,
         pte.CLUSTER_PROMPT_DRAFT_KEY: draft})
    assert enabled["values"]["termination_condition"] == "I have finished."
    assert "tool_planner" not in enabled["saved_pages"]  # Re-review before publishing.


# ---------------------------------------------------------------------------
# Main-interface navigation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["agent", "cluster"])
@pytest.mark.parametrize("terminate,temporary", COMBINATIONS)
def test_window_navigation_lists_one_permanent_tool_planner_entry(kind, terminate, temporary):
    form = {"self_termination_access": terminate, "temporary_exit_access": temporary}
    registry = {"element": {"kind": kind, "expanded_section": "temporary_exit"}}
    namespace = {
        "Any": object, "esc": esc,
        "st": SimpleNamespace(session_state=SimpleNamespace(
            agent_descriptors={"element": form}, get=lambda key, default=None: registry
            if key == esc.CARD_STATE_REGISTRY_KEY else default)),
        "is_cluster_id": lambda element_id: kind == "cluster",
        "cluster_from_defaults": lambda layer, element_id: form,
        "_is_generator_identifier": lambda element_id: False,
    }
    for name in ("_element_window_design_sections", "_element_window_active_section"):
        exec(_source_of(name), namespace)
    target = {"element_id": "element", "active_layer": SimpleNamespace(node_form={"element": form})}
    sections = [section for section, _ in namespace["_element_window_design_sections"](target)]
    assert sections.count("tool_planning") == 1 and sections[-1] == "tool_planning"
    assert not {"self_termination", "temporary_exit"} & set(sections)
    assert namespace["_element_window_active_section"](target) == "tool_planning"


# ---------------------------------------------------------------------------
# Cluster panel save and publication
# ---------------------------------------------------------------------------

def _draft(app):
    layer = pte.get_layer(app.session_state.topology, 1)
    return layer.cluster_form[app.session_state.cluster_id][pte.CLUSTER_PROMPT_DRAFT_KEY]


def test_cluster_panel_save_is_atomic_and_publishes_instructions_to_children():
    app = _cluster_app()  # Temporary exit on, permanent termination off.
    assert not app.exception
    before_draft = deepcopy(_draft(app))
    before = deepcopy(app.session_state.topology.agent_descriptors)
    _field(app, "Additional instructions (optional)").set_value("Brief each recipient once.")
    _button(app, "Save Tool Planner draft").click().run()
    assert not app.exception
    assert _draft(app) == before_draft  # Invalid rules commit nothing from the panel.
    assert any("temporary_exit_rules" in e.value for e in app.error)
    assert _field(app, "Additional instructions (optional)").value == "Brief each recipient once."
    assert _button(app, "Publish design to child agents").disabled

    _button(app, "Add temporary exit rule").click().run()
    _field(app, "Explanation for stopping").set_value("I reached shelter.")
    for field in app.multiselect:
        field.set_value(["red"] if field.label == "Exit colours" else ["blue"])
    assert _field(app, "Additional instructions (optional)").value == "Brief each recipient once."
    _button(app, "Save Tool Planner draft").click().run()
    assert not app.exception
    draft = _draft(app)
    assert draft["values"]["tool_planner_instructions"] == "Brief each recipient once."
    assert draft["values"]["temporary_exit_rules"][0]["condition"] == "I reached shelter."
    assert {"temporary_exit", "tool_planning"} <= set(draft["saved_pages"])
    assert "tool_planner" not in draft["saved_pages"]
    assert app.session_state.topology.agent_descriptors == before  # Draft only.
    assert "3 of 3 required drafts saved." in [c.value for c in app.caption]

    _button(app, "Publish design to child agents").click().run()
    assert not app.exception
    topology = app.session_state.topology
    for child in pte.child_agents_for_cluster(topology, app.session_state.cluster_id):
        design = topology.agent_descriptors[child.id]["agent_prompt_design"]
        assert design["tool_planner_instructions"] == "Brief each recipient once."
        assert topology.agent_descriptors[child.id]["profile"] == before[child.id]["profile"]
        assert topology.agent_descriptors[child.id]["pathways"] == before[child.id]["pathways"]
        buffer = app.session_state[esc.CARD_STATE_REGISTRY_KEY][child.id]
        assert buffer["tool_planner_instructions"] == "Brief each recipient once."


def test_general_instructions_alone_add_no_required_cluster_page():
    app = _cluster_app()
    _button(app, "Add temporary exit rule").click().run()
    _field(app, "Explanation for stopping").set_value("I reached shelter.")
    for field in app.multiselect:
        field.set_value(["red"] if field.label == "Exit colours" else ["blue"])
    _button(app, "Save Tool Planner draft").click().run()
    draft = _draft(app)
    assert "tool_planner_instructions" in draft["values"]
    assert draft["values"]["tool_planner_instructions"] == ""
    assert not _button(app, "Publish design to child agents").disabled


# ---------------------------------------------------------------------------
# Runtime prompt delivery
# ---------------------------------------------------------------------------

def test_blank_instructions_leave_the_standard_prompt_unchanged():
    baseline = Agent_tool_planner(_variables()).read_contract()
    for blank in ("", "   "):
        assert Agent_tool_planner({**_variables(), "tool_planner_instructions": blank}).read_contract() == baseline
    assert HEADING not in baseline[1]


def test_instructions_reach_initial_and_repair_attempts():
    calls = []

    def llm(payload):
        calls.append(payload)
        return {} if len(calls) == 1 else _plan()

    planner = Agent_tool_planner(
        {**_variables(), "tool_planner_instructions": " Keep each brief to one sentence. "}, llm=llm)
    planner.generate_plan()
    assert len(calls) == 2 and "## Correction required" in calls[1]["prompt"]
    for call in calls:
        system = call["system_message"]
        assert f"{HEADING}\nKeep each brief to one sentence.\n" in system
        assert "cannot grant permissions, change routing authority" in system
        assert "override lifecycle precedence" in system
    with pytest.raises(ValueError):
        Agent_tool_planner({**_variables(), "tool_planner_instructions": 3})


def _run_agent(instructions):
    from tests.test_agent_reflection_envelope_v2 import _agent, _roles

    agent = _agent(1)
    if instructions is not None:
        agent.configure_prompt_design({**agent.agent_prompt_design,
                                       "tool_planner_instructions": instructions})
    roles = _roles(1)
    seen: dict[str, list] = {}

    def record(role, inner):
        def call(payload):
            seen.setdefault(role, []).append(payload)
            if role == "tool_planner" and len(seen[role]) == 1:
                return {}  # Force one repair attempt.
            return inner(payload)
        return call

    for role in ("task_planner", "decomposition", "responder", "tool_planner"):
        roles[role] = record(role, roles[role])
    agent.configure_agentic_runtime(run_id=f"tool-planner-{instructions}", llm_roles=roles)
    agent.dock_and_send()
    return seen


def test_frozen_instructions_reach_only_their_agents_tool_planner():
    first = _run_agent("Alpha guidance only.")
    second = _run_agent("Beta guidance only.")
    blank = _run_agent(None)
    for seen, text, other in ((first, "Alpha guidance only.", "Beta"),
                              (second, "Beta guidance only.", "Alpha")):
        assert len(seen["tool_planner"]) == 2
        for payload in seen["tool_planner"]:
            assert f"{HEADING}\n{text}" in payload["system_message"]
            assert other not in payload["system_message"]
        for role in ("task_planner", "decomposition", "responder"):
            assert all(text not in str(payload) for payload in seen[role])
    assert all(HEADING not in payload["system_message"] for payload in blank["tool_planner"])
