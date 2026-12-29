"""Shared live run-progress card and ephemeral activity indicator."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import Any

import streamlit as st


@dataclass(frozen=True)
class MinorStep:
    """One stable minor step within a major run phase."""

    key: str
    label: str


@dataclass(frozen=True)
class RunProgressView:
    """Serializable-input view rendered by the live progress card."""

    major_key: str
    major_label: str
    major_description: str
    minor_steps: tuple[MinorStep, ...]
    active_minor_key: str | None
    detail: str
    state: str = "running"
    completed_minor_keys: tuple[str, ...] = ()
    transition: str = "steady"
    active_only: bool = False
    detail_lines: tuple[str, ...] = ()
    compact_header: bool = False


RUN_PROGRESS_CSS = """
<style>
    .mp-compact-header { display: flex; align-items: flex-start; gap: 8px;
        padding: 12px; color: #eee; border-bottom: 1px solid #303030; }
    .mp-compact-header .mp-major-copy { flex: 1; overflow: hidden; }
    .mp-compact-header .mp-major-label { font-size: 12px; white-space: nowrap;
        overflow: hidden; text-overflow: ellipsis; }
    .mp-compact-header .mp-detail { font-size: 12px; white-space: nowrap;
        overflow: hidden; text-overflow: ellipsis; }
    .mp-compact-header .mp-spinner { width: 12px; height: 12px; }
    .mp-compact-header .mp-state-icon { width: 16px; height: 16px; font-size: 11px; }
    .mp-run-stage { min-height: 24rem; padding-top: .25rem; }
    .mp-run-card {
        box-sizing: border-box; min-height: 20rem; padding: 1.35rem 1.4rem;
        border: 1px solid rgba(128,128,128,.28); border-radius: 1rem;
        background: rgba(128,128,128,.055);
        box-shadow: 0 .65rem 1.8rem rgba(0,0,0,.07);
    }
    .mp-run-card.mp-enter, .mp-run-activity.mp-enter {
        animation: mp-run-enter 240ms ease-out both;
    }
    .mp-major-row, .mp-minor-row, .mp-terminal, .mp-run-activity {
        display: flex; align-items: flex-start; gap: .78rem;
    }
    .mp-run-activity {
        box-sizing: border-box; min-height: 3.65rem; padding: .9rem 1rem;
        border: 1px solid rgba(128,128,128,.28); border-radius: .85rem;
        background: rgba(128,128,128,.055);
        box-shadow: 0 .35rem 1rem rgba(0,0,0,.055);
    }
    .mp-major-copy, .mp-minor-copy { min-width: 0; }
    .mp-major-label { margin: -.05rem 0 .18rem; font-size: 1.15rem; font-weight: 700; line-height: 1.35; }
    .mp-run-activity .mp-major-label { font-size: 1rem; margin-top: 0; }
    .mp-description, .mp-detail { color: rgba(128,128,128,.96); line-height: 1.42; }
    .mp-detail { margin-top: .16rem; font-size: .86rem; }
    .mp-spinner {
        flex: 0 0 auto; width: 1.18rem; height: 1.18rem; margin-top: .15rem;
        border: .15rem solid rgba(128,128,128,.28); border-top-color: #ff4b4b;
        border-radius: 50%; animation: mp-run-spin 760ms linear infinite;
    }
    .mp-spinner.mp-minor-spinner { width: .86rem; height: .86rem; margin-top: .18rem; border-width: .12rem; }
    .mp-state-icon, .mp-check {
        display: grid; flex: 0 0 auto; place-items: center; border-radius: 50%;
        color: white; font-weight: 800;
    }
    .mp-state-icon { width: 1.4rem; height: 1.4rem; font-size: .8rem; }
    .mp-check { width: 1.05rem; height: 1.05rem; margin-top: .06rem; font-size: .64rem; }
    .mp-success, .mp-check { background: #21a179; }
    .mp-waiting { color: #7a5200; background: #ffd166; }
    .mp-error { background: #d64545; }
    .mp-cancelled { background: #7b8494; }
    .mp-minor-list { margin: 1.35rem 0 0 1.95rem; padding-left: .95rem; border-left: 1px solid rgba(128,128,128,.28); }
    .mp-minor-row { min-height: 2.45rem; animation: mp-minor-enter 180ms ease-out both; }
    .mp-minor-label { font-weight: 600; line-height: 1.35; }
    .mp-terminal { min-height: 6rem; align-items: center; }
    @keyframes mp-run-spin { to { transform: rotate(360deg); } }
    @keyframes mp-run-enter { from { opacity: 0; transform: translateY(.38rem); } to { opacity: 1; transform: translateY(0); } }
    @keyframes mp-minor-enter { from { opacity: 0; transform: translateX(-.2rem); } to { opacity: 1; transform: translateX(0); } }
    @media (prefers-reduced-motion: reduce) {
        .mp-run-card, .mp-run-activity, .mp-minor-row { animation-duration: 1ms !important; }
        .mp-spinner { animation-duration: 1.5s; }
    }
</style>
"""


def _major_icon(view: RunProgressView) -> str:
    if view.state == "running":
        return '<span class="mp-spinner" aria-hidden="true"></span>'
    icon, label = {
        "waiting": ("Ⅱ", "Waiting"),
        "success": ("✓", "Complete"),
        "error": ("!", "Error"),
        "cancelled": ("■", "Cancelled"),
    }[view.state]
    return (
        f'<span class="mp-state-icon mp-{view.state}" '
        f'aria-label="{label}">{icon}</span>'
    )


def _active_only_html(view: RunProgressView) -> str:
    """Render one transient running row without completed or terminal history."""
    if view.state != "running":
        return ""
    transition_class = "mp-enter" if view.transition == "enter" else ""
    activity_class = f"mp-run-activity {transition_class}".strip()
    label = escape(str(view.major_label))
    description = escape(str(view.major_description or ""))
    detail = escape(str(view.detail or ""))
    data_major = escape(str(view.major_key), quote=True)
    secondary = detail or description
    secondary_html = (
        f'<div class="mp-detail">{secondary}</div>' if secondary else ""
    )
    return (
        f'<section class="{activity_class}" data-major-key="{data_major}" '
        'role="status" aria-live="polite">'
        '<span class="mp-spinner" aria-hidden="true"></span>'
        '<div class="mp-major-copy">'
        f'<div class="mp-major-label">{label}</div>{secondary_html}'
        "</div></section>"
    )


def run_progress_view_html(view: RunProgressView) -> str:
    """Build the accessible HTML for one progress-card state."""
    if view.compact_header:
        label = escape(str(view.major_label), quote=True)
        detail = escape(str(view.detail or view.major_description), quote=True)
        return (f'<section class="mp-compact-header" data-state="{escape(view.state)}" '
                f'data-major-key="{escape(view.major_key, quote=True)}" role="status" aria-live="polite">'
                f'{_major_icon(view)}<div class="mp-major-copy">'
                f'<div class="mp-major-label" title="{label}">{label}</div>'
                f'<div class="mp-detail" title="{detail}">{detail}</div></div></section>')
    if view.active_only:
        return _active_only_html(view)

    transition_class = "mp-enter" if view.transition == "enter" else ""
    card_class = f"mp-run-card {transition_class}".strip()
    label = escape(str(view.major_label))
    description = escape(str(view.major_description))
    detail = escape(str(view.detail or ""))
    detail_lines = tuple(
        escape(str(line)) for line in view.detail_lines if str(line).strip()
    )
    data_major = escape(str(view.major_key), quote=True)

    if view.state in {"success", "error", "cancelled"}:
        return (
            '<div class="mp-run-stage">'
            f'<section class="{card_class}" data-major-key="{data_major}" '
            'role="status" aria-live="polite">'
            '<div class="mp-terminal">'
            f"{_major_icon(view)}"
            '<div class="mp-major-copy">'
            f'<div class="mp-major-label">{label}</div>'
            f'<div class="mp-description">{description}</div>'
            "</div></div></section></div>"
        )

    completed = set(view.completed_minor_keys)
    visible_steps: list[MinorStep] = []
    for step in view.minor_steps:
        if step.key in completed:
            visible_steps.append(step)
            continue
        if step.key == view.active_minor_key:
            visible_steps.append(step)
            break

    rows = []
    for step in visible_steps:
        step_label = escape(str(step.label))
        step_key = escape(str(step.key), quote=True)
        if step.key in completed:
            icon = '<span class="mp-check" aria-label="Complete">✓</span>'
        else:
            icon = (
                '<span class="mp-spinner mp-minor-spinner" '
                'aria-hidden="true"></span>'
            )
        step_detail = ""
        if step.key == view.active_minor_key:
            if detail_lines:
                step_detail = "".join(
                    f'<div class="mp-detail">{line}</div>'
                    for line in detail_lines
                )
            elif detail:
                step_detail = f'<div class="mp-detail">{detail}</div>'
        rows.append(
            f'<div class="mp-minor-row" data-minor-key="{step_key}">'
            f'{icon}<div class="mp-minor-copy">'
            f'<div class="mp-minor-label">{step_label}</div>{step_detail}'
            "</div></div>"
        )

    active_minor = escape(str(view.active_minor_key or ""), quote=True)
    return (
        '<div class="mp-run-stage">'
        f'<section class="{card_class}" data-major-key="{data_major}" '
        f'data-active-minor="{active_minor}" role="status" aria-live="polite">'
        '<div class="mp-major-row">'
        f"{_major_icon(view)}"
        '<div class="mp-major-copy">'
        f'<div class="mp-major-label">{label}</div>'
        f'<div class="mp-description">{description}</div>'
        "</div></div>"
        f'<div class="mp-minor-list">{"".join(rows)}</div>'
        "</section></div>"
    )


def render_run_progress(host: Any, view: RunProgressView | None) -> None:
    """Replace or clear a stable Streamlit host with one progress view."""
    if host is None:
        return
    if view is None or (view.active_only and view.state != "running"):
        host.empty()
        return
    with host.container():
        st.markdown(RUN_PROGRESS_CSS, unsafe_allow_html=True)
        st.markdown(run_progress_view_html(view), unsafe_allow_html=True)


__all__ = [
    "MinorStep",
    "RUN_PROGRESS_CSS",
    "RunProgressView",
    "render_run_progress",
    "run_progress_view_html",
]
