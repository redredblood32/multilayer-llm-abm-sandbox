"""Presentation adapter for the System Architecture topology canvas mounts.

Bounded Step 2 integration: this module holds no rendering logic of its own.
It makes the middle-panel reuse explicit by delegating the Plotly chart to the
existing ``cross_layer_plotly_editor.render_topology_chart`` and the Mermaid
sequence mounting (with its readable source fallback) to one shared mount, so
both the Original and Preview shells reach identical production components
without hidden duplicate rendering.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from simulation_engine.interface_designs.cross_layer_plotly_editor import (
    render_topology_chart,
)
from simulation_engine.interface_designs.ui_feedback import render_issue


_logger = logging.getLogger(__name__)

# Exactly the mounted production key prefix for the System Architecture card.
PRODUCTION_TOPOLOGY_KEY_PREFIX = "interface_plotly_topology"

IssueRenderer = Callable[..., None]
AfterRenderCallback = Callable[[Any], None]


def render_embedded_topology_plotly_chart(
    st: Any,
    state: Any,
    *,
    key_prefix: str = PRODUCTION_TOPOLOGY_KEY_PREFIX,
    selectable: bool = True,
    persist_camera: bool = True,
    show_debug_nodes: bool = False,
    after_render: AfterRenderCallback | None = None,
    html_reuse: Any = None,
) -> Any:
    """Mount the production Plotly topology renderer with card arguments.

    Delegates to ``cross_layer_plotly_editor.render_topology_chart``; the
    camera-persistent branch inside it keeps precedence over the selectable
    branch exactly as in the production mount. ``after_render`` receives the
    state once, after rendering, for the existing selection-sync callback.
    ``html_reuse`` is passed through unchanged (see ``TopologyChartHtmlReuse``).
    The state object is returned unchanged; this adapter mutates nothing.
    """

    render_topology_chart(
        st,
        state,
        key_prefix=key_prefix,
        selectable=selectable,
        persist_camera=persist_camera,
        show_debug_nodes=show_debug_nodes,
        **({} if html_reuse is None else {"html_reuse": html_reuse}),
    )
    if after_render is not None:
        after_render(state)
    return state


def mount_sequence_mermaid_source(
    st: Any,
    source: str,
    *,
    logger: logging.Logger | None = None,
    issue: IssueRenderer = render_issue,
) -> str:
    """Mount one Mermaid sequence source, falling back to readable source.

    Uses ``st.mermaid_chart`` at stretch width when the Streamlit runtime
    provides it. When it is unavailable or raises, renders the existing
    warning plus the Mermaid source in a code block. Returns ``"mounted"``
    or ``"fallback"`` so callers can distinguish the branch in tests.
    """

    effective_logger = logger if logger is not None else _logger
    renderer = getattr(st, "mermaid_chart", None)
    if not callable(renderer):
        version = str(getattr(st, "__version__", "unknown"))
        issue(
            "warning",
            "Sequence diagram unavailable",
            "Sequence diagrams require Streamlit 1.59 or newer. "
            f"Current version: {version}.",
        )
        st.code(source, language="mermaid")
        return "fallback"
    try:
        renderer(source, width="stretch")
    except Exception:
        effective_logger.exception("Topology Mermaid rendering failed")
        issue(
            "warning",
            "Sequence diagram could not be rendered",
            "Review the generated Mermaid source below.",
        )
        st.code(source, language="mermaid")
        return "fallback"
    return "mounted"
