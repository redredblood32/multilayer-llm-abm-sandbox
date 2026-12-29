"""Presentation adapter for the embedded topology toolbox mount.

Bounded Step 3 integration: this module holds no editing logic, state or
algorithms of its own. It makes the Toolbox card's reuse explicit by
delegating one embedded toolbox pass to the existing
``cross_layer_plotly_editor.render_topology_toolbox`` with the mounted
production options (reset/debug controls hidden, committed view changes
requesting the surrounding synchronization pass) and the interface's
nested fragment renderers, so both the Original and Preview shells reach
the identical imported component without hidden duplicate rendering.
Canonical state ownership, hydration, transaction creation, pending
widget rollback and the empty Add Layer path stay in the interface
module, untouched.
"""

from __future__ import annotations

from typing import Any, Callable

from simulation_engine.interface_designs.cross_layer_plotly_editor import (
    TopologyActionCover,
    TopologyActionHooks,
    TopologyEditorState,
    render_topology_toolbox,
)


# Exactly the mounted production key prefix for the Toolbox card.
PRODUCTION_TOPOLOGY_KEY_PREFIX = "interface_plotly_topology"

FragmentRenderer = Callable[[Any, TopologyEditorState, bool], None]


def render_embedded_topology_toolbox(
    st: Any,
    state: TopologyEditorState,
    *,
    key_prefix: str = PRODUCTION_TOPOLOGY_KEY_PREFIX,
    disabled: bool = False,
    show_reset: bool = False,
    show_debug_edges: bool = False,
    action_hooks: TopologyActionHooks | None = None,
    action_cover: TopologyActionCover | None = None,
    cluster_visibility_callback: Callable[[TopologyEditorState], None] | None = None,
    full_rerun_on_view_change: bool = True,
    visibility_renderer: FragmentRenderer | None = None,
    edge_action_renderer: FragmentRenderer | None = None,
    removal_action_renderer: FragmentRenderer | None = None,
    layer_action_renderer: FragmentRenderer | None = None,
    before_add_layer: Callable[[], None] | None = None,
    show_add_layer: bool = True,
) -> TopologyEditorState:
    """Forward one embedded toolbox pass to the imported component.

    Every argument is preserved by identity; the defaults pin the mounted
    production options from contract 07 (reset/debug hidden, committed
    view changes crossing the synchronization barrier). The state object
    is returned unchanged; this adapter mutates nothing.
    """

    return render_topology_toolbox(
        st,
        state,
        key_prefix=key_prefix,
        disabled=disabled,
        show_reset=show_reset,
        show_debug_edges=show_debug_edges,
        show_add_layer=show_add_layer,
        action_hooks=action_hooks,
        action_cover=action_cover,
        cluster_visibility_callback=cluster_visibility_callback,
        full_rerun_on_view_change=full_rerun_on_view_change,
        visibility_renderer=visibility_renderer,
        edge_action_renderer=edge_action_renderer,
        removal_action_renderer=removal_action_renderer,
        layer_action_renderer=layer_action_renderer,
        **({"before_add_layer": before_add_layer} if before_add_layer is not None else {}),
    )
