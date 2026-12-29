from __future__ import annotations

import ast
from pathlib import Path

from streamlit.testing.v1 import AppTest


UI = (
    Path(__file__).resolve().parents[1]
    / "pre_simulation/pathway_builder/memory_pathway_ui.py"
)


def _depth_app():
    """Render the actual depth control and callbacks without starting the app."""
    tree = ast.parse(UI.read_text())
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assignments = {
        target.id: node for node in ast.walk(tree) if isinstance(node, ast.Assign)
        for target in node.targets if isinstance(target, ast.Name)
    }
    definitions = "\n".join(ast.unparse(functions[name]) for name in (
        "_clamp_int", "_sync_pathway_depth_setting", "_hydrate_pathway_order",
        "_clear_pathway_order_composer",
    ))
    widget_map = ast.literal_eval(assignments["_PATHWAY_ORDER_WIDGET_MAP"].value)
    help_text = ast.literal_eval(assignments["ALGORITHM_CONTROL_HELP"].value)
    script = f'''
import copy
import streamlit as st
from pre_simulation.pathway_builder.algorithms.algo_1_optimise_sample import maximum_supported_depth
from pre_simulation.pathway_builder.algorithms.depth_stopping import fresh_stopping_settings
from pre_simulation.pathway_builder.orchestration.pathway_order_scheduler import PathwayOrderError
_PATHWAY_ORDER_WIDGET_MAP = {widget_map!r}
ALGORITHM_CONTROL_HELP = {help_text!r}
{definitions}

if "pathway_orders" not in st.session_state:
    st.session_state.pathway_orders = [{{
        "order_id": "O1", "agent_type": "Large",
        "source_manifest_fingerprint": "source-a",
        "type_schema_fingerprint": "schema-Large",
        "requirements": {{
            "focus_lens": "Test", "sample_budget": 12, "max_depth_ceiling": 5,
            "calibration_fraction": .05, "pathway_combination_batch_size": 1,
            "algo2_settings": {{}},
        }},
    }}]
st.button("Load saved order", key="fixture_load", on_click=_hydrate_pathway_order, args=("O1",))
st.button("New configuration", key="fixture_clear", on_click=_clear_pathway_order_composer)
source = st.selectbox("Fixture source", ["source-a", "source-b"], key="fixture_source")
agent_type = st.selectbox(
    "Fixture type", ["Large", "Small", "Two", "Missing", "One"],
    key="pathway_order_selected_type",
)
count = {{"Large": 84, "Small": 3, "Two": 2, "Missing": 0, "One": 1}}[agent_type]
entry = {{
    "agent_type": agent_type, "type_schema_fingerprint": "schema-" + agent_type,
    "variable_names": ["v" + str(i) for i in range(count)],
}}
schema_limits_ready = count >= 2
max_depth_limit = _sync_pathway_depth_setting(
    st.session_state, source_fingerprint=source, catalog_entry=entry,
    schema_ready=schema_limits_ready,
)
locked = st.checkbox("Fixture locked", key="fixture_locked")
sampler_controls_locked = locked or not schema_limits_ready
{ast.unparse(assignments["max_depth_ceiling"])}
'''
    app = AppTest.from_string(script).run()
    assert not app.exception
    return app


def test_depth_defaults_to_schema_count_and_preserves_edits_on_rerender():
    app = _depth_app()
    depth = app.number_input(key="max_depth_ceiling")
    assert depth.value == depth.max == 84
    assert depth.min == 2
    depth.set_value(6).run()
    app.run()
    assert not app.exception
    assert app.number_input(key="max_depth_ceiling").value == 6
    app.number_input(key="max_depth_ceiling").set_value(84).run()
    assert not app.exception
    assert app.number_input(key="max_depth_ceiling").value == 84
    app.checkbox(key="fixture_locked").check().run()
    assert not app.exception
    assert app.number_input(key="max_depth_ceiling").disabled


def test_source_and_type_changes_get_their_own_schema_default():
    app = _depth_app()
    app.number_input(key="max_depth_ceiling").set_value(6).run()
    app.selectbox(key="fixture_source").select("source-b").run()
    assert app.number_input(key="max_depth_ceiling").value == 84
    app.selectbox(key="pathway_order_selected_type").select("Small").run()
    depth = app.number_input(key="max_depth_ceiling")
    assert not app.exception
    assert depth.value == depth.max == 3
    app.selectbox(key="pathway_order_selected_type").select("Two").run()
    depth = app.number_input(key="max_depth_ceiling")
    assert not app.exception
    assert depth.value == depth.max == depth.min == 2
    app.selectbox(key="pathway_order_selected_type").select("Large").run()
    assert app.number_input(key="max_depth_ceiling").value == 84


def test_saved_order_depth_survives_hydration_across_type_contexts():
    app = _depth_app()
    app.selectbox(key="pathway_order_selected_type").select("Small").run()
    app.button(key="fixture_load").click().run()
    assert not app.exception
    assert app.selectbox(key="pathway_order_selected_type").value == "Large"
    assert app.number_input(key="max_depth_ceiling").value == 5
    assert app.number_input(key="max_depth_ceiling").max == 84
    app.run()
    assert app.number_input(key="max_depth_ceiling").value == 5
    app.button(key="fixture_clear").click().run()
    assert not app.exception
    assert app.number_input(key="max_depth_ceiling").value == 84


def test_saved_depth_is_only_clamped_when_outside_schema_range():
    app = _depth_app()
    orders = app.session_state.pathway_orders
    orders[0]["requirements"]["max_depth_ceiling"] = 85
    app.session_state.pathway_orders = orders
    app.button(key="fixture_load").click().run()
    assert not app.exception
    assert app.number_input(key="max_depth_ceiling").value == 84
    # The saved definition itself is never rewritten by UI clamping.
    assert app.session_state.pathway_orders[0]["requirements"]["max_depth_ceiling"] == 85


def test_missing_or_insufficient_schema_disables_control_and_recovers():
    app = _depth_app()
    for agent_type in ("Missing", "One"):
        app.selectbox(key="pathway_order_selected_type").select(agent_type).run()
        assert not app.exception
        depth = app.number_input(key="max_depth_ceiling")
        assert depth.disabled and depth.value == depth.max == 2
    app.selectbox(key="pathway_order_selected_type").select("Large").run()
    assert not app.exception
    depth = app.number_input(key="max_depth_ceiling")
    assert not depth.disabled and depth.value == depth.max == 84
