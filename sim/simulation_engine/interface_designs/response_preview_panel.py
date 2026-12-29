"""Independent polling and stable, scroll-preserving input/response log components."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import streamlit as st

from simulation_engine.headless.api import (
    read_simulation_response_preview,
    simulation_response_preview_signature,
)
from shared_ui.response_preview import render_response_log


# Process-wide instrumentation for verification: refreshes vs. actual reads.
PREVIEW_METRICS: Counter = Counter()
_TRUNCATED_NOTICE = "Earlier text omitted to keep the latest 2,000 tokens."


def _read_snapshot(runtime_root, project_id: str, attempt_id: str, cache_key: str) -> bool:
    """Refresh the cached snapshot only when the file changed. Returns unavailable."""
    PREVIEW_METRICS["refresh"] += 1
    try:
        signature = simulation_response_preview_signature(runtime_root, project_id, attempt_id)
        if signature is None or st.session_state.get(cache_key + ":signature") == signature:
            return False
        snapshot = read_simulation_response_preview(runtime_root, project_id, attempt_id)
        PREVIEW_METRICS["read"] += 1
        if snapshot is not None:
            st.session_state[cache_key] = snapshot
            st.session_state[cache_key + ":signature"] = signature
    except Exception:
        return True
    return False


def _input_log_data(snapshot: dict, *, live: bool, unavailable: bool) -> dict:
    legacy = bool(snapshot) and "input_entries" not in snapshot
    return {
        "attempt_id": snapshot.get("attempt_id"), "revision": snapshot.get("revision"),
        "live": live, "unavailable": unavailable,
        "entries": snapshot.get("input_entries") or [],
        "dropped_updates": snapshot.get("input_dropped_updates", 0),
        "title": "Live input ", "aria_label": "Simulation model inputs",
        "empty_message": ("Input preview is unavailable for this run." if legacy
                          else "Waiting for model input…" if live else "No input preview was saved."),
        "preview_notice": _TRUNCATED_NOTICE if snapshot.get("input_truncated") else "",
    }


def render_response_preview(runtime_root: str | Path, project_id: str, attempt_id: str, *, live: bool,
                            include_input: bool = False) -> None:
    """Sibling of progress polling, so the faster log never rereads the run report.

    ``include_input`` adds the Live Input pane beside Live Response; both read
    the one snapshot fetched per refresh and share a matching height.
    """
    @st.fragment(run_every=0.5 if live else None)
    def render_log() -> None:
        current_attempt = attempt_id
        if include_input:
            try:
                from simulation_engine.headless.monitoring import read_monitoring_run
                current = read_monitoring_run(runtime_root, project_id)
                if current is not None:
                    current_attempt = current.attempt_id
            except Exception:
                pass
        render_attempt(runtime_root, project_id, current_attempt)

    def render_attempt(runtime_root, project_id, attempt_id):
        cache_key = f"simulation_response_preview:{project_id}:{attempt_id}"
        unavailable = _read_snapshot(runtime_root, project_id, attempt_id, cache_key)
        snapshot = st.session_state.get(cache_key) or {}
        response = {**snapshot, "live": live, "unavailable": unavailable}
        if include_input:
            response["preview_notice"] = _TRUNCATED_NOTICE if snapshot.get("truncated") else ""
            input_column, response_column = st.columns(2, gap="small")
            with input_column:
                render_response_log(key=f"input_preview:{project_id}:{attempt_id}",
                    data=_input_log_data(snapshot, live=live, unavailable=unavailable), height=500)
            with response_column:
                render_response_log(key=f"response_preview:{project_id}:{attempt_id}",
                                    data=response, height=500)
            return
        render_response_log(key=f"response_preview:{project_id}:{attempt_id}",
             data=response, height=500)

    render_log()
