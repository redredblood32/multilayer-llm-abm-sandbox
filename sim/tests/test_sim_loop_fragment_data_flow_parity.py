from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from streamlit.testing.v1 import AppTest

from simulation_engine.interface_designs.sim_loop_config import (
    normalize_conditional_execution_config,
)


ROOT = Path(__file__).resolve().parents[2]
SIM_LOOP_SOURCE = (
    ROOT
    / "sim"
    / "simulation_engine"
    / "interface_designs"
    / "sim_loop_config.py"
)
INTERFACE_SOURCE = SIM_LOOP_SOURCE.with_name("interface_v0.0004_1.py")
HARNESS = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "sim_loop_fragment_harness.py"
)


def _session_value(session_state: Any, key: str, default: Any = None) -> Any:
    try:
        return session_state[key]
    except KeyError:
        return default


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def canonical_sim_loop_snapshot(session_state: Any) -> dict[str, Any]:
    """Return draft, canonical, artifact, and runtime Simulation Loop state."""

    ordered_tags = list(
        _session_value(session_state, "sim_loop_ordered_tags", []) or []
    )
    conditional_rows = deepcopy(
        _session_value(session_state, "conditional_execution_rows", []) or []
    )
    locked_plan = deepcopy(
        _session_value(session_state, "locked_execution_plan")
    )
    locked_conditional = normalize_conditional_execution_config(
        _session_value(
            session_state,
            "locked_conditional_execution",
            {"flows": []},
        )
    )
    locked_hooks = deepcopy(
        _session_value(session_state, "locked_decision_point_hooks", {}) or {}
    )
    upstream = {
        key: bool(_session_value(session_state, key, False))
        for key in (
            "is_network_locked",
            "abm_design_locked",
            "lifecycle_locked",
            "exposure_locked",
            "llm_locked",
            "provider_locked",
        )
    }
    sim_loop_locked = bool(
        _session_value(session_state, "sim_loop_locked", False)
    )
    artifact_section = {
        "sim_loop_locked": sim_loop_locked,
        "sim_loop_ordered_tags": ordered_tags,
        "locked_execution_plan": locked_plan,
        "conditional_execution_rows": conditional_rows,
        "locked_conditional_execution": locked_conditional,
        "locked_decision_point_hooks": locked_hooks,
    }
    runtime_run_config = {
        "execution_plan": locked_plan,
        "conditional_execution": locked_conditional,
        "decision_point_hooks": locked_hooks,
    }
    return _json_safe(
        {
            "draft": {
                "ordered_tags": ordered_tags,
                "tag_picker": _session_value(
                    session_state, "sim_loop_tag_picker"
                ),
                "tags_version": int(
                    _session_value(
                        session_state,
                        "sim_loop_tags_version",
                        0,
                    )
                ),
                "tags_programmatic_update": bool(
                    _session_value(
                        session_state,
                        "sim_loop_tags_programmatic_update",
                        False,
                    )
                ),
                "conditional_rows": conditional_rows,
                "draft_stages": deepcopy(
                    _session_value(
                        session_state,
                        "sim_loop_draft_stages",
                        [],
                    )
                ),
                "agent_layer": _session_value(
                    session_state, "sim_loop_agent_layer"
                ),
                "agent_type": _session_value(
                    session_state, "sim_loop_agent_type"
                ),
                "agent_ids": list(
                    _session_value(
                        session_state,
                        "sim_loop_agent_ids",
                        [],
                    )
                    or []
                ),
                "lifecycle_operator": _session_value(
                    session_state,
                    "sim_loop_lifecycle_operator",
                    "any",
                ),
                "lifecycle_color": _session_value(
                    session_state, "sim_loop_lifecycle_color"
                ),
                "generator_picker": _session_value(
                    session_state, "sim_loop_generator_picker"
                ),
                "flows_to_remove": list(
                    _session_value(
                        session_state,
                        "sim_loop_flows_to_remove",
                        [],
                    )
                    or []
                ),
                "add_error": _session_value(
                    session_state, "conditional_execution_add_error"
                ),
            },
            "locked": {
                "sim_loop_locked": sim_loop_locked,
                "execution_plan": locked_plan,
                "conditional_execution": locked_conditional,
                "decision_point_hooks": locked_hooks,
            },
            "presentation": {
                "canvas_zoom": int(
                    _session_value(
                        session_state,
                        "sim_loop_canvas_zoom",
                        100,
                    )
                ),
                "canvas_fullscreen": bool(
                    _session_value(
                        session_state,
                        "sim_loop_canvas_fullscreen",
                        False,
                    )
                ),
            },
            "upstream": upstream,
            "readiness": all(upstream.values()) and sim_loop_locked,
            "artifact": artifact_section,
            "runtime_run_config": runtime_run_config,
        }
    )


def _fresh_app() -> AppTest:
    return AppTest.from_file(str(HARNESS), default_timeout=30).run(timeout=30)


def test_execution_picker_and_agent_filters_preserve_canonical_state() -> None:
    app = _fresh_app()
    before = canonical_sim_loop_snapshot(app.session_state)

    app.selectbox(key="sim_loop_tag_picker").set_value("generator-2").run(
        timeout=30
    )
    after_picker = canonical_sim_loop_snapshot(app.session_state)
    expected = deepcopy(before)
    expected["draft"]["tag_picker"] = "generator-2"
    assert after_picker == expected

    app.selectbox(key="sim_loop_agent_type").set_value("citizen").run(
        timeout=30
    )
    assert list(app.multiselect(key="sim_loop_agent_ids").options) == [
        "agent-1",
        "agent-3",
    ]
    app.selectbox(key="sim_loop_agent_layer").set_value(2).run(timeout=30)
    assert list(app.multiselect(key="sim_loop_agent_ids").options) == [
        "agent-3"
    ]
    assert app.session_state["sim_loop_agent_ids"] == []
    assert app.session_state["sim_loop_ordered_tags"] == []
    assert app.session_state["conditional_execution_rows"] == []
    assert app.session_state["locked_execution_plan"] is None


def test_stage_flow_and_targeted_removal_outcomes_are_stable() -> None:
    app = _fresh_app()
    app.selectbox(key="sim_loop_agent_type").set_value("citizen").run(
        timeout=30
    )
    app.selectbox(key="sim_loop_agent_layer").set_value(2).run(timeout=30)
    app.multiselect(key="sim_loop_agent_ids").set_value(["agent-3"]).run(
        timeout=30
    )
    app.selectbox(key="sim_loop_lifecycle_operator").set_value("equals").run(
        timeout=30
    )
    app.selectbox(key="sim_loop_lifecycle_color").set_value("red").run(
        timeout=30
    )
    app.button(key="sim_loop_commit_agent_condition_btn").click().run(
        timeout=30
    )
    app.button(key="sim_loop_commit_generator_stage_btn").click().run(
        timeout=30
    )
    assert app.session_state["sim_loop_draft_stages"] == [
        {
            "action": "dock_and_send",
            "layer_id": 2,
            "agent_type": "citizen",
            "agent_ids": ["agent-3"],
            "trigger_color": "red",
        },
        {
            "generator_id": "generator-1",
            "action": "dock_and_send",
        },
    ]

    app.button(key="sim_loop_add_flow_btn").click().run(timeout=30)
    assert app.session_state["sim_loop_draft_stages"] == []
    assert app.session_state["conditional_execution_rows"] == [
        {
            "flow_id": "flow_0",
            "stage_index": 0,
            "layer_id": 2,
            "trigger_color": "red",
            "agent_type": "citizen",
            "agent_ids": ["agent-3"],
            "action": "dock_and_send",
        },
        {
            "flow_id": "flow_0",
            "stage_index": 1,
            "generator_id": "generator-1",
            "action": "dock_and_send",
        },
    ]

    app.multiselect(key="sim_loop_flows_to_remove").set_value(["flow_0"]).run(
        timeout=30
    )
    staged = canonical_sim_loop_snapshot(app.session_state)
    assert staged["draft"]["flows_to_remove"] == ["flow_0"]
    assert len(staged["draft"]["conditional_rows"]) == 2
    app.button(key="sim_loop_clear_flows_btn").click().run(timeout=30)
    assert app.session_state["conditional_execution_rows"] == []
    assert app.session_state["sim_loop_flows_to_remove"] == []


def test_invalid_flow_does_not_mutate_saved_configuration() -> None:
    app = _fresh_app()
    app.button(key="sim_loop_commit_generator_stage_btn").click().run(
        timeout=30
    )
    before = canonical_sim_loop_snapshot(app.session_state)
    assert app.button(key="sim_loop_add_flow_btn").disabled
    assert before["draft"]["conditional_rows"] == []
    assert before["locked"]["conditional_execution"] == {"flows": []}


def test_lock_and_unlock_publish_the_same_artifact_and_runtime_fields() -> None:
    app = _fresh_app()
    app.button(key="sim_loop_add_tag_btn").click().run(timeout=30)
    app.selectbox(key="sim_loop_tag_picker").set_value("generator-1").run(
        timeout=30
    )
    app.button(key="sim_loop_add_tag_btn").click().run(timeout=30)
    app.button(key="sim_loop_commit_generator_stage_btn").click().run(
        timeout=30
    )
    app.selectbox(key="sim_loop_generator_picker").set_value(
        "generator-2"
    ).run(timeout=30)
    app.button(key="sim_loop_commit_generator_stage_btn").click().run(
        timeout=30
    )
    app.button(key="sim_loop_add_flow_btn").click().run(timeout=30)

    app.button(key="lock_sim_loop_btn").click().run(timeout=30)
    locked = canonical_sim_loop_snapshot(app.session_state)
    assert locked["locked"]["sim_loop_locked"] is True
    assert locked["locked"]["execution_plan"][1] == {
        "step_id": "generator_cycle_1_generator-1",
        "type": "element_cycle",
        "element_ids": ["generator-1"],
        "element_type": "Generator",
        "action": "dock_and_send",
    }
    assert set(locked["locked"]["execution_plan"][0]["element_ids"]) == {
        "agent-1",
        "agent-2",
        "agent-3",
    }
    assert locked["locked"]["conditional_execution"]["flows"][0][
        "flow_id"
    ] == "flow_0"
    assert locked["artifact"]["locked_execution_plan"] == locked[
        "runtime_run_config"
    ]["execution_plan"]
    assert locked["artifact"]["locked_conditional_execution"] == locked[
        "runtime_run_config"
    ]["conditional_execution"]
    assert locked["readiness"] is True
    assert any(
        success.value == "Run section available" for success in app.success
    )

    app.button(key="unlock_sim_loop_btn").click().run(timeout=30)
    unlocked = canonical_sim_loop_snapshot(app.session_state)
    assert unlocked["locked"] == {
        "sim_loop_locked": False,
        "execution_plan": None,
        "conditional_execution": {"flows": []},
        "decision_point_hooks": {},
    }
    assert unlocked["draft"]["ordered_tags"] == locked["draft"]["ordered_tags"]
    assert unlocked["draft"]["conditional_rows"] == locked["draft"]["conditional_rows"]
    assert unlocked["readiness"] is False
    assert not any(
        success.value == "Run section available" for success in app.success
    )


def test_canvas_controls_change_presentation_state_only() -> None:
    app = _fresh_app()
    before = canonical_sim_loop_snapshot(app.session_state)
    app.slider(key="sim_loop_canvas_zoom").set_value(130).run(timeout=30)
    zoomed = canonical_sim_loop_snapshot(app.session_state)
    expected = deepcopy(before)
    expected["presentation"]["canvas_zoom"] = 130
    assert zoomed == expected

    app.button(key="sim_loop_toggle_fullscreen_btn").click().run(timeout=30)
    fullscreen = canonical_sim_loop_snapshot(app.session_state)
    expected["presentation"]["canvas_fullscreen"] = True
    expected["draft"]["tag_picker"] = None
    expected["draft"]["generator_picker"] = None
    expected["draft"]["lifecycle_color"] = None
    assert fullscreen == expected
    assert app.button(key="sim_loop_toggle_fullscreen_btn").label == (
        "Exit full screen"
    )
    app.button(key="sim_loop_toggle_fullscreen_btn").click().run(timeout=30)
    assert app.session_state["sim_loop_canvas_fullscreen"] is False


def _function_node(module: ast.Module, name: str) -> ast.FunctionDef:
    return next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _has_fragment_decorator(node: ast.FunctionDef) -> bool:
    return any(
        isinstance(decorator, ast.Attribute)
        and isinstance(decorator.value, ast.Name)
        and decorator.value.id == "st"
        and decorator.attr == "fragment"
        for decorator in node.decorator_list
    )


def test_fragment_structure_layout_and_commit_contract() -> None:
    source = SIM_LOOP_SOURCE.read_text(encoding="utf-8")
    module = ast.parse(source)
    renderer = _function_node(module, "render_sim_loop_config")
    renderer_source = ast.get_source_segment(source, renderer) or ""
    assert _has_fragment_decorator(renderer)
    assert 'with st.container(key="sim_loop_workspace")' in renderer_source
    assert "_render_sim_loop_config_body(" in renderer_source
    assert source.count("@st.fragment") == 1
    assert "@st.cache_data" not in source
    assert "@st.cache_resource" not in source
    assert "st.form(" not in source
    assert 'st.columns([5, 7], gap="large")' in source
    assert 'key=f"sim_loop_tags_input_' in source

    lock_sync = ast.get_source_segment(
        source,
        _function_node(module, "_on_sim_loop_lock_and_sync"),
    ) or ""
    unlock_sync = ast.get_source_segment(
        source,
        _function_node(module, "_on_sim_loop_unlock_and_sync"),
    ) or ""
    barrier_source = ast.get_source_segment(
        source,
        _function_node(module, "_consume_sim_loop_full_rerun_request"),
    ) or ""
    assert "st.rerun()" not in lock_sync
    assert "st.rerun()" not in unlock_sync
    assert barrier_source.count("st.rerun()") == 1
    assert "_on_sim_loop_lock(content)" in lock_sync
    assert "unlock_sim_loop_for_edit()" in unlock_sync
    assert "require_runtime_authoring(st.session_state)" in source
    assert "_SIM_LOOP_FULL_RERUN_REQUEST_KEY" in lock_sync
    assert "_SIM_LOOP_FULL_RERUN_REQUEST_KEY" in unlock_sync
    assert "_consume_sim_loop_full_rerun_request()" in renderer_source
    assert "on_click=callback(_on_sim_loop_lock_and_sync)" in source
    assert "callback = callback_factory or (lambda fn: fn)" in source
    assert "callback_factory=None" in source
    assert "show_technical_plan: bool = True" in source
    assert "on_click=_queue_native_execution(_on_sim_loop_unlock_and_sync, configuration_fragment_key)" in source
    assert 'key="unlock_sim_loop_btn"' in source
    assert '"simulation_headless_project_active"' in source
    assert 'st.rerun(scope="fragment")' not in source

    interface_source = INTERFACE_SOURCE.read_text(encoding="utf-8")
    assert (
        'if sim_loop_content is not None:\n'
        '    with st.container(key="sim_loop_workspace"):'
        not in interface_source
    )
    assert (
        "if sim_loop_content is not None:\n"
        "            render_sim_loop_config("
        in interface_source
    )
