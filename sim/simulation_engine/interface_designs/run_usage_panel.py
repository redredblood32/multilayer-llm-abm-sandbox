"""Compact token and failure counters with independent fragment refreshes.

Storage editing stays outside periodic polling. Legacy figure construction is
retained as a compatibility helper and is no longer mounted in the dashboard.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from typing import Any, Mapping

import plotly.graph_objects as go
import streamlit as st

from simulation_engine.headless.usage import UsageSnapshot, read_simulation_usage


# Process-wide instrumentation for verification.
USAGE_PANEL_METRICS: Counter = Counter()
_FIGURES: OrderedDict[tuple[str, int], go.Figure] = OrderedDict()
_FIGURE_CAPACITY = 16
# Categorical slots 1 and 2 of the validated dark palette.
_SERIES = (("Input", "input", "#3987e5"), ("Output", "output", "#d95926"))


def format_millions(tokens: int) -> str:
    return f"{tokens / 1_000_000:.3f} M tokens"


def coverage_notice(snapshot: UsageSnapshot) -> str | None:
    """Visible partial-coverage text; never implies unrecorded usage is zero."""
    parts = []
    if snapshot.unavailable:
        parts.append(snapshot.unavailable)
    if snapshot.missing_usage_calls:
        parts.append(f"{snapshot.missing_usage_calls:,} completed call(s) reported no usage")
    if snapshot.unknown_outcome_attempts:
        parts.append(f"{snapshot.unknown_outcome_attempts:,} call attempt(s) ended with an unknown outcome")
    if snapshot.catching_up:
        parts.append("earlier calls are still being counted")
    if not parts:
        return None
    return "Partial usage coverage: " + "; ".join(parts) + ". Totals cover recorded usage only."


def usage_figure(lineage_id: str, snapshot: UsageSnapshot) -> go.Figure:
    """Cached per (lineage, revision): unchanged polling reuses the figure."""
    key = (lineage_id, snapshot.revision)
    figure = _FIGURES.get(key)
    if figure is not None:
        _FIGURES.move_to_end(key)
        return figure
    USAGE_PANEL_METRICS["figure_build"] += 1
    minutes = [point[0] / 60 for point in snapshot.points]
    figure = go.Figure()
    for index, (name, _, colour) in enumerate(_SERIES, start=1):
        figure.add_trace(go.Scatter(
            x=minutes, y=[point[index] for point in snapshot.points], name=name,
            mode="lines", line={"color": colour, "width": 2},
            hovertemplate=f"{name}: %{{y:,}} tokens<extra></extra>",
        ))
    figure.update_layout(
        height=280, margin={"l": 8, "r": 8, "t": 8, "b": 8}, hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        xaxis={"title": "Elapsed time (minutes)", "hoverformat": ".1f", "rangemode": "tozero"},
        yaxis={"title": "Cumulative tokens", "rangemode": "tozero", "tickformat": "~s"},
    )
    _FIGURES[key] = figure
    while len(_FIGURES) > _FIGURE_CAPACITY:
        _FIGURES.popitem(last=False)
    return figure


def _small_rows(rows):
    import html
    text = "<br>".join(f"{html.escape(label)}&nbsp; {html.escape(str(value))}" for label, value in rows)
    st.markdown(f'<div style="font-size:.85rem;line-height:1.35">{text}</div>', unsafe_allow_html=True)


def _continuation(runtime_root, project_id, fallback):
    if runtime_root is None or not project_id:
        return fallback
    from simulation_engine.headless.monitoring import read_monitoring_run
    run = read_monitoring_run(runtime_root, project_id)
    return run.continuation if run else None


def _render_tokens(runtime_root, project_id, continuation):
    USAGE_PANEL_METRICS["render"] += 1
    try:
        snapshot = read_simulation_usage(_continuation(runtime_root, project_id, continuation))
    except Exception:
        snapshot = None
    st.subheader("Token usage")
    for kind, column in zip(("agent", "generator"), st.columns(2, gap="small")):
        with column:
            available = snapshot is not None and not snapshot.unavailable
            value = format_millions(getattr(snapshot, kind + "_tokens")) if available else "—"
            st.metric(kind.title(), value, help=coverage_notice(snapshot) if snapshot else None)
            _small_rows([
                ("Input", format_millions(getattr(snapshot, kind + "_input_tokens")) if available else "—"),
                ("Output", format_millions(getattr(snapshot, kind + "_output_tokens")) if available else "—"),
            ])


def _render_failures(runtime_root, project_id, continuation):
    from simulation_engine.headless.failures import read_simulation_failures
    try:
        snapshot = read_simulation_failures(_continuation(runtime_root, project_id, continuation))
    except Exception:
        snapshot = None
    available = snapshot is not None and not snapshot.unavailable and not snapshot.catching_up
    st.metric("Failures", snapshot.failures if available else "—")
    _small_rows([(label, getattr(snapshot, key) if available else "—") for label, key in
                 [("Local helper", "local_helper"), ("Model retry", "model_retry"), ("Unresolved", "unresolved")]])


def render_token_usage(continuation: Mapping[str, Any] | None, *, attempt_id: str,
                       live: bool, runtime_root=None, project_id=None) -> None:
    """Sibling fragments: polling never remounts the storage path editor."""
    st.fragment(run_every=2.0 if live else None)(_render_tokens)(runtime_root, project_id, continuation)
    failures, storage = st.columns(2, gap="small")
    with failures:
        st.fragment(run_every=2.0 if live else None)(_render_failures)(runtime_root, project_id, continuation)
    with storage:
        if runtime_root is not None and project_id:
            from .run_operations_panel import render_run_storage
            render_run_storage(runtime_root, project_id)
