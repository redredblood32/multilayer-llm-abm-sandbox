"""Stateless presentation boundary for the "Simulation Project" expander.

The production project manager, its dialogs, repository access and all
pending-action consumption remain in ``interface_v0.0004_1`` and are injected
here as callables. This module owns no canonical state; it only decides whether
the collapsed expander must mount its display this run, and keeps run-active
gating synchronized with the same production status read the manager performs.

Pending project switches and deferred artifact loads are consumed by the
application bootstrap before any widget mounts, so skipping the collapsed
display never defers that consumption; only discovery and widget work are
skipped. Lazy mounting applies only where the caller opts in (the Preview
layout); the Original layout keeps the always-mounted manager.

In Preview the expander lives in its own named fragment
(``PROJECT_PANEL_FRAGMENT_KEY``): an ordinary open/close reruns only that
panel. ``render_scoped_project_panel`` escalates to a full-app rerun when a
pending project switch or artifact load must reach the bootstrap, or when the
panel's status synchronization changed project identity or run-active gating
that controls outside the panel also read.
"""
from __future__ import annotations

from collections.abc import Callable, Collection, MutableMapping
from typing import Any
import inspect
import logging
from pathlib import Path
import re

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

logger = logging.getLogger(__name__)

EXPANDER_LABEL = "Simulation Project"
EXPANDER_WIDGET_KEY = "simulation_project_expander"
# Presentation-only bookkeeping mirrored from the expander widget so tests and
# reruns can pin the open state without a browser toggle. It is a display
# choice, not design state: project replacement never clears it.
EXPANDER_OPEN_KEY = "_simulation_project_expander_open"
ACTIVE_PROJECT_KEY = "active_simulation_project_id"
WORKER_ACTIVE_KEY = "simulation_headless_project_active"
PROJECT_PANEL_FRAGMENT_KEY = "simulation_preview_project_panel"
SUMMARY_CACHE_KEY = "_simulation_artifact_summary_cache"
PANEL_REFRESH_REQUEST_KEY = "_simulation_project_panel_refresh_requested"
# Disposable Preview listing summaries for published project networks; never
# payloads. Import always re-reads through the strict loader.
PUBLICATION_CACHE_KEY = "_simulation_network_publication_cache"
PUBLICATION_REFRESH_REQUEST_KEY = "_simulation_network_publication_refresh_requested"
PUBLICATION_SELECTION_TOKEN_KEY = "_simulation_network_publication_selection_token"


def publication_selection_token(
    state: MutableMapping[str, Any], *, root: Any, publication: Any,
    importing: bool = False,
) -> dict[str, Any] | None:
    """Keep the previously displayed selection through an Import rerun.

    Roots are already-resolved absolute listing identities; never resolve the
    saved token again. Presentation updates may replace it only after the
    pending Import has consumed it, or on a non-Import interaction.
    """
    previous = state.get(PUBLICATION_SELECTION_TOKEN_KEY)
    if importing:
        if (
            isinstance(previous, dict) and publication is not None
            and isinstance(previous.get("simulation_project_id"), str)
            and bool(previous["simulation_project_id"].strip())
            and previous.get("simulation_project_id") == state.get(ACTIVE_PROJECT_KEY)
            and previous.get("project_id") == publication.project_id
            and isinstance(previous.get("project_id"), str)
            and re.fullmatch(r"[1-9][0-9]*", previous["project_id"])
            and isinstance(previous.get("root"), str)
            and Path(previous["root"]).is_absolute()
            and type(previous.get("revision")) is int and previous["revision"] > 0
            and isinstance(previous.get("fingerprint"), str)
            and re.fullmatch(r"[0-9a-f]{64}", previous["fingerprint"])
        ):
            return dict(previous)
        return None
    if publication is None:
        state.pop(PUBLICATION_SELECTION_TOKEN_KEY, None)
        return None
    token = {
        "simulation_project_id": state.get(ACTIVE_PROJECT_KEY),
        "root": str(root), "project_id": publication.project_id,
        "revision": publication.revision,
        "fingerprint": publication.publication_fingerprint,
    }
    state[PUBLICATION_SELECTION_TOKEN_KEY] = token
    return dict(token)


def request_panel_refresh() -> None:
    """Let the panel finish synchronizing restrictions before refreshing."""
    st.session_state[PANEL_REFRESH_REQUEST_KEY] = True


def publication_cache() -> dict:
    """The reader cache for the active simulation project's context.

    The reader replaces its own context when the resolved publication root
    changes; a different active project replaces the whole context here.
    """

    project_id = st.session_state.get(ACTIVE_PROJECT_KEY)
    holder = st.session_state.get(PUBLICATION_CACHE_KEY)
    if not isinstance(holder, dict) or holder.get("project_id") != project_id:
        holder = {"project_id": project_id, "reader": {}}
        st.session_state[PUBLICATION_CACHE_KEY] = holder
    return holder["reader"]


def request_publication_refresh() -> None:
    """Refresh Networks callback: reread metadata on the next panel render."""
    st.session_state[PUBLICATION_REFRESH_REQUEST_KEY] = True


def consume_publication_refresh() -> bool:
    return bool(st.session_state.pop(PUBLICATION_REFRESH_REQUEST_KEY, False))


def expander_supports_lazy_mount() -> bool:
    """True only when this Streamlit exposes expander change callbacks."""

    try:
        parameters = inspect.signature(st.expander).parameters
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return False
    return "on_change" in parameters and "key" in parameters


def _open_state() -> bool:
    if EXPANDER_OPEN_KEY in st.session_state:
        return bool(st.session_state[EXPANDER_OPEN_KEY])
    return bool(st.session_state.get(EXPANDER_WIDGET_KEY, False))


def _on_expander_toggle(rerun_target: str | None = None) -> None:
    """Mirror the widget's expanded state, then rerun to apply lazy mounting.

    ``rerun_target`` names the fragment that owns the expander; only that
    fragment reruns. Without it the callback keeps the full-app rerun.
    """

    st.session_state[EXPANDER_OPEN_KEY] = bool(
        st.session_state.get(EXPANDER_WIDGET_KEY, False)
    )
    if rerun_target is None:
        st.rerun()
    st.rerun(rerun_target)


def _sync_worker_status(
    ensure_project: Callable[[], object],
    read_run_view: Callable,
    run_is_nonterminal: Callable[[object], bool],
) -> None:
    """Refresh run-active gating while the expander display stays collapsed.

    Mirrors the production manager's ordering exactly: a missing default
    project is initialized first (never with ``read_run_view(None)``), then the
    status is read for the established identity. A failed status read is
    treated as an active run, never as an idle one. A failure while
    initializing the project mirrors the manager's error path: it is reported
    through logs and the worker flag is left at its bootstrap value, so a new
    session is never gated as an active run.
    """

    if st.session_state.get(ACTIVE_PROJECT_KEY) is None:
        try:
            ensure_project()
        except Exception:
            logger.exception("Default simulation project could not be established")
            return
    project_id = st.session_state.get(ACTIVE_PROJECT_KEY)
    if project_id is None:  # pragma: no cover - ensure_project contract guard
        return
    try:
        view = read_run_view(project_id)
    except Exception:
        logger.exception("Detached Simulation state could not be opened")
        st.session_state[WORKER_ACTIVE_KEY] = True
        return
    st.session_state[WORKER_ACTIVE_KEY] = run_is_nonterminal(view)


def render_project_expander(
    topology_locked: bool,
    *,
    lazy: bool = False,
    render_manager: Callable[[bool], None],
    ensure_project: Callable[[], object],
    read_run_view: Callable,
    run_is_nonterminal: Callable[[object], bool],
    rerun_target: str | None = None,
) -> None:
    """Mount the collapsed project expander; render contents only when open.

    ``lazy`` opts into collapsed-display skipping and is supplied only where
    the caller routes through the Preview layout; the Original layout passes
    ``False`` and keeps the production behavior: the manager renders inside
    the collapsed expander on every run, exactly as before. The same fallback
    applies on Streamlit builds without expander change callbacks.
    ``rerun_target`` is forwarded to the toggle callback (see
    ``_on_expander_toggle``).
    """

    if not (lazy and expander_supports_lazy_mount()):
        with st.expander(EXPANDER_LABEL, expanded=False):
            render_manager(topology_locked)
        return
    toggle_kwargs = {"rerun_target": rerun_target}
    is_open = _open_state()
    if not is_open:
        st.expander(
            EXPANDER_LABEL,
            expanded=False,
            key=EXPANDER_WIDGET_KEY,
            on_change=_on_expander_toggle,
            kwargs=toggle_kwargs,
        )
        _sync_worker_status(ensure_project, read_run_view, run_is_nonterminal)
        return
    st.session_state[EXPANDER_OPEN_KEY] = True
    with st.expander(
        EXPANDER_LABEL,
        expanded=True,
        key=EXPANDER_WIDGET_KEY,
        on_change=_on_expander_toggle,
        kwargs=toggle_kwargs,
    ):
        render_manager(topology_locked)


def _app_refresh_signature() -> tuple[object, bool]:
    """State the panel synchronizes that controls outside it also read."""

    return (
        st.session_state.get(ACTIVE_PROJECT_KEY),
        bool(st.session_state.get(WORKER_ACTIVE_KEY, False)),
    )


def _fragment_scoped_run() -> bool:
    context = get_script_run_ctx()
    return bool(context and context.fragment_ids_this_run)


def render_scoped_project_panel(
    render_contents: Callable[[], None],
    *,
    pending_keys: Collection[str],
) -> None:
    """Body of the Preview project-panel fragment.

    Pending project switches and artifact loads are consumed only by the
    application bootstrap, so they are promoted to a full-app rerun before any
    panel widget mounts. After the panel's status synchronization, a changed
    project identity or run-active flag is promoted too, so controls outside
    the panel pick up the new restrictions. A full-app run already renders
    every control after this synchronization, so only fragment-scoped runs
    escalate; an unchanged signature (including a repeated failed status read
    that keeps the run gated) settles without another rerun.
    """

    if any(key in st.session_state for key in pending_keys):
        st.session_state.pop(PANEL_REFRESH_REQUEST_KEY, None)
        st.rerun(scope="app")
    before = _app_refresh_signature()
    render_contents()
    refresh_requested = st.session_state.pop(PANEL_REFRESH_REQUEST_KEY, False)
    if any(key in st.session_state for key in pending_keys) or (
        _fragment_scoped_run() and _app_refresh_signature() != before
    ):
        st.rerun(scope="app")
    if refresh_requested:
        # A full run must finish mounting the rest of the app before a local
        # refresh is safe; normal Preview Save opts in only in fragment runs.
        if not _fragment_scoped_run():
            st.rerun(scope="app")
        st.rerun(scope="fragment")
