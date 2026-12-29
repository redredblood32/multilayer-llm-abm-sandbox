from __future__ import annotations

import ast
from copy import deepcopy
import os
from pathlib import Path
import tempfile
from typing import Any
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.shared.pre_simulation_project_reader import PROJECT_ROOT_ENV
from tests.test_toolbox_data_flow_parity import canonical_toolbox_snapshot
from tests.test_toolbox_fragment_app import _legacy_session_snapshot


INTERFACE_PATH = (
    Path(__file__).resolve().parents[1]
    / "simulation_engine"
    / "interface_designs"
    / "interface_v0.0004_1.py"
)


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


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


def _canonical_session_snapshot(session_state: Any) -> dict[str, Any]:
    topology = deepcopy(session_state["interface_plotly_topology_state"])
    return {
        "topology": canonical_toolbox_snapshot(topology),
        "legacy": _legacy_session_snapshot(session_state),
        "element_selection": {
            "layer_idx": session_state["element_settings_selected_layer_idx"],
            "element_id": session_state["element_settings_selected_element_id"],
        },
    }


def _assert_network_content_unchanged(
    before: dict[str, Any],
    after: dict[str, Any],
) -> None:
    for key in (
        "layers",
        "rendered",
        "agents",
        "generators",
        "imports",
        "visible",
        "collapsed",
        "next",
        "revision",
        "export",
    ):
        assert after["topology"][key] == before["topology"][key]
    for key in ("layers", "collapsed_by_layer", "agents", "generators", "imports"):
        assert after["legacy"][key] == before["legacy"][key]


def test_fragment_boundaries_preserve_layout_and_commit_barriers() -> None:
    source = INTERFACE_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)

    workspace = _function_node(module, "_render_topology_workspace_fragment")
    selected_panel = _function_node(
        module,
        "_render_selected_element_setup_fragment",
    )
    contract_editor = _function_node(module, "_render_contract_editor_body")
    assert _has_fragment_decorator(workspace)
    assert _has_fragment_decorator(selected_panel)
    assert _has_fragment_decorator(contract_editor)

    workspace_source = ast.get_source_segment(source, workspace) or ""
    assert "[3, 6, 5]" in workspace_source
    assert "_render_topology_toolbox_card()" in workspace_source
    assert "_render_topology_architecture_card()" in workspace_source
    assert "_render_topology_element_setup_card()" in workspace_source

    setup_card = _function_node(module, "_render_topology_element_setup_card")
    setup_source = ast.get_source_segment(source, setup_card) or ""
    assert "_render_element_settings_element_picker()" in setup_source
    assert "_render_selected_element_setup_fragment(" in setup_source

    selected_source = ast.get_source_segment(source, selected_panel) or ""
    assert "_resolve_element_settings_target(layer_idx, element_id)" in selected_source
    assert "element_setup_view.render_selected_element_setup_panel(" in selected_source
    assert "render_agent_panel=_render_agent_element_setup_panel" in selected_source
    assert "render_cluster_panel=_render_cluster_element_setup_panel" in selected_source
    assert "render_generator_panel=_render_generator_element_setup_panel" in selected_source

    for helper_name in (
        "_render_agent_element_setup_panel",
        "_render_cluster_element_setup_panel",
        "_render_generator_element_setup_panel",
    ):
        helper = _function_node(module, helper_name)
        helper_source = ast.get_source_segment(source, helper) or ""
        assert "_render_element_settings_view_selector(element_id)" in helper_source
        assert "_save_element_settings_transaction" in helper_source
        assert "st.rerun()" in helper_source

    assert "ELEMENT_SETTINGS_PANEL_HEIGHT = 937" in source
    assert 'key="topology_element_settings_card"' in source
    assert "st.cache_data" not in source
    assert "st.cache_resource" not in source


def test_element_picker_and_edit_area_preserve_canonical_data_flow() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        with patch.dict(
            os.environ,
            {
                PROJECT_ROOT_ENV: str(temp_root / "projects"),
                "MPLCONFIGDIR": str(temp_root / "matplotlib"),
            },
        ):
            app = AppTest.from_file(
                str(INTERFACE_PATH),
                default_timeout=30,
            ).run(timeout=30)
            app.session_state['_simulation_dashboard_layout_override'] = 'Original'
            app.run(timeout=30)
            _button(app, "Add Layer").click().run(timeout=30)
            _button(app, "Add Agent Node").click().run(timeout=30)
            _button(app, "Add Agent Node").click().run(timeout=30)
            _button(app, "Add Layer").click().run(timeout=30)
            _button(app, "Add Generator Node").click().run(timeout=30)
            assert list(app.exception) == []

            state = app.session_state["interface_plotly_topology_state"]
            layer_one_agents = sorted(
                node.id
                for node in pte.get_layer(state, 1).nodes
                if pte.node_kind(node) == pte.NODE_AGENT
            )
            generator_id = next(iter(state.generator_descriptors))
            assert len(layer_one_agents) == 2

            picker = app.selectbox(key="element_settings_element_picker")
            agent_options = [
                option for option in picker.options if "/ Agent /" in str(option)
            ]
            generator_option = next(
                option
                for option in picker.options
                if "/ Generator /" in str(option)
            )
            assert len(agent_options) == 2

            before_cross_layer = _canonical_session_snapshot(app.session_state)
            picker.select(agent_options[0]).run(timeout=30)
            after_cross_layer = _canonical_session_snapshot(app.session_state)
            first_agent_id = after_cross_layer["element_selection"]["element_id"]
            second_agent_id = next(
                element_id
                for element_id in layer_one_agents
                if element_id != first_agent_id
            )
            _assert_network_content_unchanged(before_cross_layer, after_cross_layer)
            assert after_cross_layer["topology"]["active"] == 1
            assert after_cross_layer["topology"]["selected"] == first_agent_id
            assert after_cross_layer["legacy"]["active_layer_idx"] == 0
            assert after_cross_layer["legacy"]["flow_selected"] == first_agent_id
            assert after_cross_layer["element_selection"] == {
                "layer_idx": 0,
                "element_id": first_agent_id,
            }

            before_same_layer = _canonical_session_snapshot(app.session_state)
            app.selectbox(key="element_settings_element_picker").select(
                agent_options[1]
            ).run(timeout=30)
            after_same_layer = _canonical_session_snapshot(app.session_state)
            _assert_network_content_unchanged(before_same_layer, after_same_layer)
            assert after_same_layer["topology"]["active"] == 1
            assert after_same_layer["topology"]["selected"] == second_agent_id
            assert after_same_layer["legacy"]["flow_selected"] == second_agent_id

            before_view_change = _canonical_session_snapshot(app.session_state)
            app.selectbox(
                key=f"element_settings_view_{second_agent_id}"
            ).select("runtime_settings").run(timeout=30)
            after_view_change = _canonical_session_snapshot(app.session_state)
            assert after_view_change == before_view_change

            # Public description belongs to Design/Identity, not Runtime.
            memory_limit = next(field for field in app.number_input
                                if field.label == "Memory limit (tokens)")
            memory_limit.set_value(1234).run(timeout=30)
            after_runtime_staging = _canonical_session_snapshot(app.session_state)
            assert after_runtime_staging == before_view_change

            app.selectbox(key="element_settings_element_picker").select(
                generator_option
            ).run(timeout=30)
            after_generator = _canonical_session_snapshot(app.session_state)
            _assert_network_content_unchanged(after_runtime_staging, after_generator)
            assert after_generator["topology"]["active"] == 2
            assert after_generator["topology"]["selected"] == generator_id
            assert after_generator["legacy"]["active_layer_idx"] == 1
            assert after_generator["legacy"]["flow_selected"] == generator_id
            assert list(app.exception) == []
