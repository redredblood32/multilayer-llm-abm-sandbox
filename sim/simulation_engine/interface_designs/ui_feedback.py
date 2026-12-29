"""Shared, text-first Streamlit feedback primitives for the Simulation Engine."""

from __future__ import annotations

from collections.abc import Iterable
import re
from typing import Any, Literal

import streamlit as st


IssueSeverity = Literal["warning", "error"]
_UNSAFE_PRIMARY_PATTERNS = (
    re.compile(r"\b(?:[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception)):\s"),
    re.compile(r"\bTraceback \(most recent call last\)"),
    re.compile(r"(?:^|\s)(?:/Users/|/home/|[A-Za-z]:\\)"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"),
    re.compile(r"(?:\[\s*['\"]|\{\s*['\"])[^\n]*(?:['\"]\s*\]|['\"]\s*\})"),
)


def is_safe_primary_copy(value: Any) -> bool:
    """Return whether text may appear in primary feedback without raising."""

    text = str(value or "").strip()
    return not any(pattern.search(text) for pattern in _UNSAFE_PRIMARY_PATTERNS)


def _safe_primary_copy(value: Any) -> str:
    text = str(value or "").strip()
    if not is_safe_primary_copy(text):
        raise ValueError("Primary feedback copy contains unsafe technical detail")
    return text


def compact_items(values: Iterable[Any], *, limit: int = 5) -> str:
    """Render a bounded, stable list for primary user-facing copy."""

    if limit < 1:
        raise ValueError("limit must be at least 1")
    items: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = _safe_primary_copy(value)
        if not item or item in seen:
            continue
        items.append(item)
        seen.add(item)
    visible = items[:limit]
    rendered = ", ".join(visible)
    remaining = len(items) - len(visible)
    if remaining:
        suffix = f"+{remaining} more"
        rendered = f"{rendered} · {suffix}" if rendered else suffix
    return _safe_primary_copy(rendered)


def metrics_line(*parts: Any) -> str:
    """Join non-empty metrics into one compact detail line."""

    return _safe_primary_copy(" · ".join(
        text
        for part in parts
        if (text := _safe_primary_copy(part))
    ))


def render_prerequisite(stage: str, instruction: str) -> None:
    """Render one neutral upstream-stage prerequisite."""

    st.badge(f"Waiting for {_safe_primary_copy(stage)}", color="gray")
    st.caption(_safe_primary_copy(instruction))


def render_locked_summary(detail: str) -> None:
    """Render a compact persistent locked-state summary."""

    st.badge("Locked", color="green")
    if safe_detail := _safe_primary_copy(detail):
        st.caption(safe_detail)


def render_read_only(instruction: str) -> None:
    """Render a compact read-only state."""

    st.badge("Read only", color="gray")
    st.caption(_safe_primary_copy(instruction))


def render_read_only_badge(label: str = "Read only") -> None:
    """Render a read-only state as one badge, without explanatory text."""

    st.badge(_safe_primary_copy(label), icon=":material/lock:", color="gray")


RUN_READ_ONLY_LABEL = "Read only during a run"


def render_empty_state(message: str) -> None:
    """Render an expected empty state without alert styling."""

    st.caption(_safe_primary_copy(message))


def render_issue(
    severity: IssueSeverity,
    title: str,
    guidance: str,
    *,
    target: Any | None = None,
) -> None:
    """Render one safe, actionable warning or error."""

    message = (
        f"**{_safe_primary_copy(title)}**\n\n"
        f"{_safe_primary_copy(guidance)}"
    )
    sink = target if target is not None else st
    if severity == "warning":
        sink.warning(message)
        return
    if severity == "error":
        sink.error(message)
        return
    raise ValueError(f"Unsupported feedback severity: {severity!r}")


def render_json_details(label: str, payload: Any) -> None:
    """Keep a technical payload available outside the primary reading flow."""

    with st.expander(_safe_primary_copy(label), expanded=False):
        st.json(payload)


def toast_success(message: str) -> None:
    """Render one transient success outcome."""

    st.toast(_safe_primary_copy(message), icon=":material/check_circle:")


__all__ = [
    "IssueSeverity",
    "compact_items",
    "is_safe_primary_copy",
    "metrics_line",
    "render_empty_state",
    "render_issue",
    "render_json_details",
    "render_locked_summary",
    "render_prerequisite",
    "render_read_only",
    "render_read_only_badge",
    "RUN_READ_ONLY_LABEL",
    "toast_success",
]
