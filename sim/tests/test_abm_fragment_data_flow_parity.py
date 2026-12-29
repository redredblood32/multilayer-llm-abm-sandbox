from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from simulation_engine.interface_designs import abm_spawn_design as spawn_design
from simulation_engine.interface_designs.abm_grid_design_section import (
    _cached_abm_grid_png,
    build_locked_abm_payload,
)


ROOT = Path(__file__).resolve().parents[2]
ABM_SOURCE = (
    ROOT
    / "sim"
    / "simulation_engine"
    / "interface_designs"
    / "abm_grid_design_section.py"
)
SPAWN_SOURCE = ABM_SOURCE.with_name("abm_spawn_design.py")
INTERFACE_SOURCE = ABM_SOURCE.with_name("interface_v0.0004_1.py")
HARNESS = Path(__file__).resolve().parent / "fixtures" / "abm_fragment_harness.py"


def _session_value(session_state: Any, key: str, default: Any) -> Any:
    try:
        return session_state[key]
    except KeyError:
        return default


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def canonical_abm_snapshot(session_state: Any) -> dict[str, Any]:
    """Return the complete JSON-safe ABM authoring and handoff state."""

    spawn_keys = (
        "abm_spawn_design_locked",
        "abm_spawn_seed",
        "abm_spawn_layer_drafts",
        "abm_spawn_saved_layer_configs",
        "abm_spawn_initial_positions",
        "abm_spawn_required_cell_capacity",
        "abm_spawn_shape_cells_by_layer",
        "abm_spawn_shape_agent_ids_by_layer",
        "abm_spawn_selected_layer_id",
        "abm_spawn_preview_scope",
    )
    missing = object()
    plain_state = {}
    for key in spawn_keys:
        value = _session_value(session_state, key, missing)
        if value is not missing:
            plain_state[key] = value
    spawn_design.ensure_spawn_design_state(plain_state)
    layers = []
    for layer in list(_session_value(session_state, "layer_", []) or []):
        layers.append(
            {
                "layer_id": int(layer.layer_id),
                "layer_key": str(getattr(layer, "layer_key", "") or ""),
                "layer_label": str(getattr(layer, "layer_label", "") or ""),
                "nodes": sorted(str(node.id) for node in layer.nodes),
            }
        )
    spread_keys = (
        "spread_abm_crawl_colors_ordered",
        "spread_abm_crawl_colors_widget",
        "spread_abm_grid_cache",
        "spread_abm_seed_state",
        "spread_abm_selected_subgrid",
        "spread_abm_selected_state",
        "spread_abm_preview_decision_point",
        "spread_abm_seed_value",
        "spread_abm_gif_fps",
        "spread_abm_gif_dpi",
        "spread_abm_module_params",
        "spread_abm_transition_delays",
        "spread_abm_transition_probabilities",
        "spread_abm_transition_thresholds",
        "spread_abm_active_signature",
        "spread_abm_last_error",
        "spread_abm_gif_error",
    )
    rendered_gif = _session_value(
        session_state,
        "spread_abm_rendered_gif",
        None,
    )
    gif_bytes = getattr(rendered_gif, "gif_bytes", None)
    return _json_safe(
        {
            "grid": {
                "selection": _session_value(
                    session_state,
                    "grid_subgrid_size",
                    None,
                ),
                "simulation_type": _session_value(
                    session_state,
                    "simulation_type",
                    None,
                ),
                "locked": bool(
                    _session_value(session_state, "grid_lock", False)
                ),
                "locked_grid_size": _session_value(
                    session_state,
                    "locked_grid_size",
                    None,
                ),
                "locked_subgrid_size": _session_value(
                    session_state,
                    "locked_subgrid_size",
                    None,
                ),
                "locked_simulation_type": _session_value(
                    session_state,
                    "locked_simulation_type",
                    None,
                ),
            },
            "mode": _session_value(
                session_state,
                "abm_authoring_mode",
                "manual",
            ),
            "spawn": spawn_design.export_spawn_design_state(plain_state),
            "manual": {
                "decision_points": deepcopy(
                    _session_value(session_state, "decision_points", [])
                ),
                "dp_colors": deepcopy(
                    _session_value(session_state, "dp_colors", {})
                ),
                "dp_is_saved": deepcopy(
                    _session_value(session_state, "dp_is_saved", {})
                ),
            },
            "spread": {
                key: deepcopy(_session_value(session_state, key, None))
                for key in spread_keys
            },
            "spread_gif_sha256": (
                hashlib.sha256(bytes(gif_bytes)).hexdigest()
                if gif_bytes is not None
                else None
            ),
            "locked_abm_payload": deepcopy(
                _session_value(session_state, "locked_abm_payload", None)
            ),
            "abm_design_locked": bool(
                _session_value(session_state, "abm_design_locked", False)
            ),
            "topology": {
                "layers": layers,
                "agents": deepcopy(
                    _session_value(session_state, "agent_descriptors", {})
                ),
                "generators": deepcopy(
                    _session_value(session_state, "generator_descriptors", {})
                ),
            },
            "downstream": {
                "lifecycle_locked": bool(
                    _session_value(session_state, "lifecycle_locked", False)
                ),
                "lifecycle_payload": deepcopy(
                    _session_value(
                        session_state,
                        "lifecycle_locked_payload",
                        None,
                    )
                ),
                "exposure_locked": bool(
                    _session_value(session_state, "exposure_locked", False)
                ),
                "exposure_payload": deepcopy(
                    _session_value(
                        session_state,
                        "exposure_locked_payload",
                        None,
                    )
                ),
                "llm_locked": bool(
                    _session_value(session_state, "llm_locked", False)
                ),
                "sim_loop_locked": bool(
                    _session_value(session_state, "sim_loop_locked", False)
                ),
            },
        }
    )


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


def test_abm_fragment_boundaries_preserve_layout_and_commit_barriers() -> None:
    source = ABM_SOURCE.read_text(encoding="utf-8")
    module = ast.parse(source)
    for function_name in (
        "render_abm_design_section",
        "_render_abm_spawn_card_fragment",
        "_render_abm_color_card_fragment",
        "_render_spread_result_fragment",
    ):
        assert _has_fragment_decorator(_function_node(module, function_name))

    workspace_source = ast.get_source_segment(
        source,
        _function_node(module, "render_abm_design_section"),
    ) or ""
    assert 'key="abm_workspace"' in workspace_source
    assert "[0.8, 1.15, 1.45]" in workspace_source
    assert 'key="abm_parameters_card"' in workspace_source
    assert "_render_abm_spawn_card_fragment(configuration_fragment_key=configuration_fragment_key)" in workspace_source
    assert "_render_abm_color_card_fragment(configuration_fragment_key=configuration_fragment_key)" in workspace_source

    spawn_source = ast.get_source_segment(
        source,
        _function_node(module, "_render_abm_spawn_card_fragment"),
    ) or ""
    color_source = ast.get_source_segment(
        source,
        _function_node(module, "_render_abm_color_card_fragment"),
    ) or ""
    assert 'key="abm_spawn_card"' in spawn_source
    assert 'key="abm_color_card"' in color_source
    assert "st.session_state.get" in spawn_source
    assert "st.session_state.get" in color_source
    assert "spawn_result.just_locked" in spawn_source
    assert "spawn_result.just_unlocked" in spawn_source
    assert spawn_source.count("request_configuration_refresh(configuration_fragment_key)") == 2

    lock_source = ast.get_source_segment(
        source,
        _function_node(module, "_render_abm_lock_controls"),
    ) or ""
    assert "_on_lock_abm_design()" in lock_source
    assert "_on_unlock_abm_design()" in lock_source
    assert lock_source.count("request_configuration_refresh(configuration_fragment_key)") == 2

    interface_source = INTERFACE_SOURCE.read_text(encoding="utf-8")
    assert "abm_workspace = st.container" not in interface_source
    assert "render_abm_design_section(configuration_fragment_key=CONFIGURATION_FRAGMENT_KEY)" in interface_source
    assert 'with st.container(key="abm_workspace")' not in interface_source

    spawn_module_source = SPAWN_SOURCE.read_text(encoding="utf-8")
    assert 'on_click=_set_spawn_preview_scope' in spawn_module_source
    assert 'st.rerun(scope="fragment")' not in spawn_module_source


def test_abm_fragment_interactions_preserve_canonical_state_and_barriers() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        with patch.dict(
            os.environ,
            {"MPLCONFIGDIR": str(temp_root / "matplotlib")},
        ):
            app = AppTest.from_file(str(HARNESS), default_timeout=30).run(
                timeout=30
            )
            assert list(app.exception) == []
            assert app.session_state["abm_fragment_harness_full_runs"] == 1

            before_parameters = canonical_abm_snapshot(app.session_state)
            app.selectbox(key="grid_subgrid_size").set_value((12, 3)).run(
                timeout=30
            )
            after_parameters = canonical_abm_snapshot(app.session_state)
            assert after_parameters["grid"]["selection"] == [12, 3]
            before_parameters["grid"]["selection"] = [12, 3]
            assert after_parameters == before_parameters

            app.selectbox(key="grid_subgrid_size").set_value((8, 4)).run(
                timeout=30
            )
            next(
                button
                for button in app.button
                if button.label == "Lock grid size"
            ).click().run(timeout=30)
            assert app.session_state["grid_lock"] is True

            before_spawn_edit = canonical_abm_snapshot(app.session_state)
            app.selectbox(key="abm_spawn_pattern_1").set_value("linear").run(
                timeout=30
            )
            after_spawn_edit = canonical_abm_snapshot(app.session_state)
            assert after_spawn_edit["topology"] == before_spawn_edit["topology"]
            assert after_spawn_edit["downstream"] == before_spawn_edit["downstream"]
            assert after_spawn_edit["spawn"]["layer_drafts"]["1"]["pattern"] == "linear"
            assert after_spawn_edit["spawn"]["saved_layer_configs"] == {}

            app.button(key="abm_spawn_show_all_btn").click().run(timeout=30)
            assert app.session_state["abm_spawn_preview_scope"] == "all"

            app.button(key="abm_spawn_save_layer_1").click().run(timeout=30)
            saved_spawn = canonical_abm_snapshot(app.session_state)["spawn"]
            assert saved_spawn["saved_layer_configs"] == saved_spawn["layer_drafts"]

            app.button(key="abm_spawn_lock_btn").click().run(timeout=30)
            assert app.session_state["abm_spawn_design_locked"] is True
            assert len(app.session_state["abm_spawn_initial_positions"]) == 1

            dp_id = app.session_state["decision_points"][0]["id"]
            selection_key = f"subgrid_multiselect_{dp_id}"
            color_key = f"color_select_{dp_id}"
            colors_before = deepcopy(app.session_state["dp_colors"][dp_id])
            app.multiselect(key=selection_key).set_value([0, 2]).run(timeout=30)
            app.selectbox(key=color_key).set_value("red").run(timeout=30)
            assert dict(app.session_state["dp_colors"][dp_id]) == colors_before

            app.button(key=f"apply_color_{dp_id}").click().run(timeout=30)
            assert app.session_state["dp_colors"][dp_id][0] == "red"
            assert app.session_state["dp_colors"][dp_id][2] == "red"
            assert app.session_state["dp_is_saved"][dp_id] is False

            app.button(key=f"save_button_{dp_id}").click().run(timeout=30)
            app.button(key="lock_abm_design_btn").click().run(timeout=30)
            assert app.session_state["abm_design_locked"] is True
            expected_payload = build_locked_abm_payload(
                design_mode="manual",
                grid_size=8,
                subgrid_size=4,
                total_agents=1,
                dp_colors={
                    1: dict(app.session_state["dp_colors"][dp_id])
                },
                initial_positions=dict(
                    app.session_state["abm_spawn_initial_positions"]
                ),
                cell_capacity=int(
                    app.session_state["abm_spawn_required_cell_capacity"]
                ),
            )
            assert app.session_state["locked_abm_payload"] == expected_payload
            assert list(app.exception) == []


def test_manual_grid_png_cache_is_content_addressed_and_bounded() -> None:
    from simulation_engine.interface_designs import abm_grid_design_section as abm

    _cached_abm_grid_png.clear()
    base = {
        "grid_size": 8,
        "subgrid_size": 4,
        "color_rows": ((0, "white"), (1, "white"), (2, "white"), (3, "white")),
        "selected_subgrids": (0,),
        "dpi": 120,
        "spawn_position_rows": (),
        "spawn_layer_spec_rows": (),
    }
    with patch.object(
        abm,
        "render_figure_to_png_bytes",
        wraps=abm.render_figure_to_png_bytes,
    ) as render_png:
        first = _cached_abm_grid_png(**base)
        second = _cached_abm_grid_png(**base)
        assert first == second
        assert render_png.call_count == 1

        changed_colors = {
            **base,
            "color_rows": ((0, "red"), (1, "white"), (2, "white"), (3, "white")),
        }
        third = _cached_abm_grid_png(**changed_colors)
        assert third != first
        assert render_png.call_count == 2

        changed_overlay = {
            **changed_colors,
            "spawn_position_rows": ((1, "agent-1", 0, 0),),
            "spawn_layer_spec_rows": (
                (1, "layer-1", "Layer 1", ("agent-1",), ("Resident",)),
            ),
        }
        fourth = _cached_abm_grid_png(**changed_overlay)
        assert fourth != third
        assert render_png.call_count == 3
    _cached_abm_grid_png.clear()
