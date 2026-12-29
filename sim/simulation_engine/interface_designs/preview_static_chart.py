"""Preview-only static topology images and their bounded session cache."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, MutableMapping

from simulation_engine.interface_designs import cross_layer_plotly_editor as topology


PREFERENCE_KEY = "simulation_preview_static_chart"
TOGGLE_KEY = "preview_static_chart_toggle"
CACHE_KEY = "preview_static_chart_cache"
RETRY_KEY = "preview_static_chart_retry"
DISPOSABLE_PREFIX = "preview_static_chart_"
IMAGE_WIDTH = 1200
IMAGE_HEIGHT = 760
IMAGE_SCALE = 1.5
RENDERER_VERSION = 1

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StaticChartEntry:
    key: tuple[Any, ...]
    png: bytes | None
    error: str | None = None


def enabled(session: MutableMapping[str, Any]) -> bool:
    return bool(session.get(PREFERENCE_KEY, False))


def _toggle_changed() -> None:
    import streamlit as st
    from simulation_engine.interface_designs import dashboard_preview

    if TOGGLE_KEY not in st.session_state:
        # A navigation click queued while leaving Layer view can replay the
        # toggle's stale browser value after the widget unmounted. Nothing
        # changed: keep the preference and let the queued interaction run.
        return
    st.session_state[PREFERENCE_KEY] = bool(st.session_state[TOGGLE_KEY])
    dashboard_preview.retain_editor_values()
    st.rerun(dashboard_preview.FRAGMENT_KEY)


def render_toggle(st: Any) -> None:
    # The durable preference is separate from the disposable widget: navigating
    # away can unmount the widget without forgetting the user's choice. Seed
    # it from the preference on every mount: a value replayed for the
    # unmounted widget by a queued navigation click must not linger and
    # leave the browser showing a state the preference does not hold.
    st.session_state[TOGGLE_KEY] = enabled(st.session_state)
    st.toggle(
        "Static chart",
        key=TOGGLE_KEY,
        help="Turn off to rotate, zoom and inspect the network chart.",
        on_change=_toggle_changed,
    )


def export_png(figure: Any) -> bytes:
    """Lazy Kaleido/Chrome export; interactive mode never starts an exporter."""
    return figure.to_image(
        format="png", width=IMAGE_WIDTH, height=IMAGE_HEIGHT, scale=IMAGE_SCALE,
    )


def get_static_chart(
    state: topology.TopologyEditorState,
    store: MutableMapping[str, Any],
    *,
    identity: tuple[Any, ...],
) -> tuple[StaticChartEntry, bool]:
    """Return one current image (or cached failure), plus whether it was reused."""
    inputs = topology.prepare_topology_render_inputs(state)
    key = (
        tuple(identity), inputs, IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_SCALE,
        RENDERER_VERSION, topology.topology_renderer_fingerprint(),
    )
    entry = store.get(CACHE_KEY)
    if isinstance(entry, StaticChartEntry) and entry.key == key:
        return entry, True
    # Drop the old image before attempting a different scene. A failed export
    # must never display a stale network or retry on every unrelated rerun.
    store.pop(CACHE_KEY, None)
    try:
        figure = topology.build_topology_figure(state, inputs=inputs)
        entry = StaticChartEntry(key=key, png=export_png(figure))
    except Exception as exc:
        _logger.exception("Static topology image export failed")
        entry = StaticChartEntry(key=key, png=None, error=type(exc).__name__)
    store[CACHE_KEY] = entry
    return entry, False


def _clear_cache(store: MutableMapping[str, Any]) -> None:
    store.pop(CACHE_KEY, None)


def render_static_chart(st: Any, state: Any, *, identity: tuple[Any, ...]) -> None:
    entry, _ = get_static_chart(state, st.session_state, identity=identity)
    if entry.png is not None:
        st.image(entry.png, width="stretch")
        return
    st.warning(
        "Static preview unavailable. Retry, or turn off Static chart to use "
        "the interactive view."
    )
    st.button(
        "Retry", key=RETRY_KEY, on_click=_clear_cache, args=(st.session_state,),
    )
