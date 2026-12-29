"""Presentation adapter for the Element setup right-panel dispatch.

Bounded Step 4 integration: this module holds no editing logic, state,
forms, validation or algorithms of its own. It makes the selected
element panel's dispatch boundary explicit by routing the freshly
resolved panel target to the interface's own production panel
renderers (Agent, Generator, Cluster) through injected identifier
predicates, preserving the mounted Agent -> Generator -> Cluster
branch precedence. Canonical state ownership, fresh target resolution,
stale-selection cleanup, the synthetic-layer read-only fallback, the
picker, transactions, receipts, CSV import, per-element drafts and
rerun calls stay in the interface module, untouched.
"""

from __future__ import annotations

from typing import Any, Callable


PanelRenderer = Callable[[dict[str, Any]], None]
IdentifierPredicate = Callable[[str], bool]


def render_selected_element_setup_panel(
    panel_target: dict[str, Any],
    *,
    is_agent_identifier: IdentifierPredicate,
    is_generator_identifier: IdentifierPredicate,
    is_cluster_identifier: IdentifierPredicate,
    render_agent_panel: PanelRenderer,
    render_generator_panel: PanelRenderer,
    render_cluster_panel: PanelRenderer,
) -> bool:
    """Dispatch one freshly resolved panel target to its source editor.

    Exactly one injected callback runs per dispatch: the Agent branch
    keeps its precedence over Generator, and Generator over Cluster.
    An unknown target renders nothing and returns ``False`` — the same
    silent no-op as the interface's original final dispatch. The panel
    target and callbacks are preserved by identity; this adapter
    mutates nothing and reads no state.
    """

    element_id = str(panel_target["element_id"])
    if is_agent_identifier(element_id):
        render_agent_panel(panel_target)
        return True
    if is_generator_identifier(element_id):
        render_generator_panel(panel_target)
        return True
    if is_cluster_identifier(element_id):
        render_cluster_panel(panel_target)
        return True
    return False
