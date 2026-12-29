from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from simulation_engine.interface_designs import element_setup_view


INTERFACE_PATH = (
    Path(__file__).resolve().parents[1]
    / "simulation_engine"
    / "interface_designs"
    / "interface_v0.0004_1.py"
)

PANEL_TARGET: dict[str, Any] = {
    "layer_idx": 0,
    "active_layer": object(),
    "element_id": "element-1",
    "element_type": "Agent",
}


def _harness(
    *,
    agent: bool = False,
    generator: bool = False,
    cluster: bool = False,
) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, Any]]:
    """Build recording predicates/renderers plus the dispatch kwargs."""

    calls: list[tuple[str, dict[str, Any]]] = []

    def renderer(name: str):
        def _render(panel_target: dict[str, Any]) -> None:
            calls.append((name, panel_target))

        return _render

    kwargs = {
        "is_agent_identifier": lambda identifier: agent,
        "is_generator_identifier": lambda identifier: generator,
        "is_cluster_identifier": lambda identifier: cluster,
        "render_agent_panel": renderer("agent"),
        "render_generator_panel": renderer("generator"),
        "render_cluster_panel": renderer("cluster"),
    }
    return calls, kwargs


def test_agent_identity_reaches_only_agent_renderer() -> None:
    calls, kwargs = _harness(agent=True)
    dispatched = element_setup_view.render_selected_element_setup_panel(
        PANEL_TARGET, **kwargs
    )
    assert dispatched is True
    assert calls == [("agent", PANEL_TARGET)]


def test_generator_identity_reaches_only_generator_renderer() -> None:
    calls, kwargs = _harness(generator=True)
    dispatched = element_setup_view.render_selected_element_setup_panel(
        PANEL_TARGET, **kwargs
    )
    assert dispatched is True
    assert calls == [("generator", PANEL_TARGET)]


def test_cluster_identity_reaches_only_cluster_renderer() -> None:
    calls, kwargs = _harness(cluster=True)
    dispatched = element_setup_view.render_selected_element_setup_panel(
        PANEL_TARGET, **kwargs
    )
    assert dispatched is True
    assert calls == [("cluster", PANEL_TARGET)]


def test_agent_branch_keeps_precedence_over_generator_and_cluster() -> None:
    calls, kwargs = _harness(agent=True, generator=True, cluster=True)
    dispatched = element_setup_view.render_selected_element_setup_panel(
        PANEL_TARGET, **kwargs
    )
    assert dispatched is True
    assert calls == [("agent", PANEL_TARGET)]


def test_generator_branch_keeps_precedence_over_cluster() -> None:
    calls, kwargs = _harness(generator=True, cluster=True)
    dispatched = element_setup_view.render_selected_element_setup_panel(
        PANEL_TARGET, **kwargs
    )
    assert dispatched is True
    assert calls == [("generator", PANEL_TARGET)]


def test_unknown_target_is_a_silent_noop() -> None:
    calls, kwargs = _harness()
    dispatched = element_setup_view.render_selected_element_setup_panel(
        PANEL_TARGET, **kwargs
    )
    assert dispatched is False
    assert calls == []


def test_panel_target_reaches_renderer_by_original_identity() -> None:
    sentinel: dict[str, Any] = {"layer_idx": 1, "element_id": "cluster-x"}
    calls, kwargs = _harness(cluster=True)
    element_setup_view.render_selected_element_setup_panel(sentinel, **kwargs)
    assert len(calls) == 1
    assert calls[0][1] is sentinel


def test_adapter_module_is_stateless_presentation_only() -> None:
    source = Path(element_setup_view.__file__).read_text(encoding="utf-8")
    assert "import streamlit" not in source
    assert "session_state" not in source
    assert "st.rerun" not in source
    assert "_save_element_settings_transaction" not in source
    module = ast.parse(source)
    assignments = [
        node
        for node in module.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
    ]
    # Module level holds only the type aliases — no mutable state.
    assert all(
        (
            isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"PanelRenderer", "IdentifierPredicate"}
        )
        for node in assignments
        if isinstance(node, ast.Assign)
    )


def _function_node(module: ast.Module, name: str) -> ast.FunctionDef:
    return next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _source_segment(source: str, node: ast.FunctionDef) -> str:
    return ast.get_source_segment(source, node) or ""


def test_interface_fragment_dispatches_only_through_view_module() -> None:
    source = INTERFACE_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    fragment = _function_node(
        module,
        "_render_selected_element_setup_fragment",
    )
    assert any(
        isinstance(decorator, ast.Attribute)
        and isinstance(decorator.value, ast.Name)
        and decorator.value.id == "st"
        and decorator.attr == "fragment"
        for decorator in fragment.decorator_list
    )
    fragment_source = _source_segment(source, fragment)

    # Fresh resolution, stale cleanup, read-only fallback preserved.
    preserved_steps = (
        "_process_pending_cluster_profile_import_events()",
        "_drain_element_setup_feedback()",
        "_resolve_element_settings_target(layer_idx, element_id)",
        "_clear_stale_element_settings_selection()",
        "_is_cross_layer_synthetic(panel_layer)",
        'render_read_only("Edit this element on its source layer.")',
    )
    positions = [fragment_source.index(step) for step in preserved_steps]
    assert positions == sorted(positions)
    assert "st.rerun()" in fragment_source

    # Exactly one dispatch, through the view module, with the
    # interface's own predicates and panel renderers by name.
    dispatch_marker = "element_setup_view.render_selected_element_setup_panel("
    assert fragment_source.count(dispatch_marker) == 1
    dispatch_position = fragment_source.index(dispatch_marker)
    for kwarg in (
        "is_agent_identifier=_is_agent_identifier",
        "is_generator_identifier=_is_generator_identifier",
        "is_cluster_identifier=is_cluster_id",
        "render_agent_panel=_render_agent_element_setup_panel",
        "render_generator_panel=_render_generator_element_setup_panel",
        "render_cluster_panel=_render_cluster_element_setup_panel",
    ):
        kwarg_position = fragment_source.index(kwarg)
        assert kwarg_position > dispatch_position

    # No hidden direct editor calls remain in the fragment.
    for renderer_name in (
        "_render_agent_element_setup_panel(panel_target)",
        "_render_generator_element_setup_panel(panel_target)",
        "_render_cluster_element_setup_panel(panel_target)",
    ):
        assert renderer_name not in fragment_source


def test_panel_renderers_remain_in_their_interface_owner() -> None:
    source = INTERFACE_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    for helper_name in (
        "_render_agent_element_setup_panel",
        "_render_generator_element_setup_panel",
        "_render_cluster_element_setup_panel",
    ):
        helper = _function_node(module, helper_name)
        helper_source = _source_segment(source, helper)
        assert "_render_element_settings_view_selector(element_id)" in helper_source
        assert "_save_element_settings_transaction" in helper_source
        assert "st.rerun()" in helper_source
    assert "ELEMENT_SETTINGS_PANEL_HEIGHT = 937" in source


def test_setup_card_preserves_picker_and_fragment_mount() -> None:
    source = INTERFACE_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    setup_card = _function_node(module, "_render_topology_element_setup_card")
    setup_source = _source_segment(source, setup_card)
    assert "_render_element_settings_element_picker()" in setup_source
    assert "_resolve_element_settings_target(" in setup_source
    assert "_clear_stale_element_settings_selection()" in setup_source
    assert "_render_selected_element_setup_fragment(" in setup_source
    assert 'key="topology_element_settings_card"' in setup_source
