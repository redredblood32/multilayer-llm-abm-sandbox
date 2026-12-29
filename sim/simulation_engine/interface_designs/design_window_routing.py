"""Route Preview design-window interactions to the window's own fragments.

Presentation only: canonical transactions, validation and rollback stay with
their existing owners. This module decides which part of the page reruns
after an interaction, following the project popup's host/content pattern and
the configuration routing's callback-intent pattern.

Rerun ownership policy. Every new design-window interaction must name its
owner and the consumers it affects here, and any full-app rerun in the window
paths goes through ``refresh_app`` with a reason from ``APP_REFRESH_REASONS``.

| Interaction | Owner that reruns | Affected consumers |
|---|---|---|
| Close | ``HOST_KEY`` only; commits nothing | the window |
| Section navigation, field edits | ``CONTENT_KEY`` (default fragment scope) | window body |
| Contract draft save, save, cluster publish | ``CONTENT_KEY``: one commit run plus one refresh run | window editor and navigation |
| Runtime-settings save | ``CONTENT_KEY``: one commit run plus one refresh run | window editor and navigation (sections can change) |
| A window commit that changed something rendered outside the window | app (``visible_change``) | hierarchy, canvas, toolbox, upstream controls |
| Identity save, cluster profile import, stale target | app (existing broader refresh) | header, hierarchy, canvas |
| Opening from an Elements row | app (selection synchronisation) | hierarchy, canvas, window |
| Project/design dialog handoff | app, one run, one dialog | both dialogs |
| Artefact load, project switch, network import | app (existing workspace replacement) | whole workspace |
| Worker ownership, lock availability, invalid workspace recovery | app (existing synchronisation barrier) | upstream controls |

Native dialogs live at the root of the event container, where a fragment
run never prunes stale blocks, so a host-only rerun alone leaves a closed
window on screen until the next full run. The window body records its dialog
block (``remember_dialog``) and the host, when it reruns without the window,
re-sends that block closed (``close_dialog``), the message ``Dialog.close()``
sends. Full-app runs clear the stale dialog themselves.

Installed Streamlit 1.63: keyed reruns (``st.rerun(key)``) are valid only
from widget callbacks, and ``scope="fragment"`` only during a fragment-scoped
run. Commits therefore run inline in the window body after a callback reruns
the body, and request one refresh that the body flushes after its nested
editors have returned.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import streamlit as st
from streamlit.delta_generator_singletons import context_dg_stack
from streamlit.elements.lib.dialog import Dialog
from streamlit.errors import StreamlitAPIException
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg
from streamlit.runtime.scriptrunner_utils.script_run_context import (
    enqueue_message,
    get_script_run_ctx,
)

# Named fragments: the host is the only design-window dialog owner and is
# registered on every Preview render; the content is the window body.
HOST_KEY = "simulation_design_window_host"
CONTENT_KEY = "simulation_design_window_content"
# Disposable intents. The preview_element_ prefix is dropped wholesale on a
# project/run generation replacement and never captured by checkpoints.
ACTION_KEY = "preview_element_window_action"
# The open dialog block: its event-container delta path and proto bytes.
DIALOG_SLOT_KEY = "preview_element_window_dialog_slot"

APP_REFRESH_REASONS = {
    "visible_change": "A window commit changed state rendered outside the window.",
    "identity_saved": "Identity labels and grounding are shown outside the window.",
    "profile_import": "A cluster profile import rewrote child agents.",
    "stale_target": "The selected element no longer exists; the selection was cleared.",
    "no_window_owner": "No window body fragment is running (inline harness or Original).",
    "original_layout": "The Original layout keeps its full-app refresh after a commit.",
    "legacy_close": "The window host was not registered, so Close keeps its legacy app rerun.",
    "row_select": "Opening from a row synchronises the selection across the page.",
}

# Per window-body run: whether a refresh was requested and what was visible
# outside the window when the action was consumed.
_RUN: ContextVar[dict[str, Any] | None] = ContextVar("design_window_run", default=None)
_visible_signature: Callable[[], Any] | None = None


def register_visible_signature(signature: Callable[[], Any]) -> None:
    """Install the page's summary of state rendered outside the window."""

    global _visible_signature
    _visible_signature = signature


def _generation() -> tuple[Any, Any]:
    state = st.session_state
    return (state.get("active_simulation_project_id"), state.get("active_run_id"))


def refresh_app(reason: str) -> None:
    """The one full-app rerun in the window paths; ``reason`` is required."""

    if reason not in APP_REFRESH_REASONS:
        raise ValueError(f"Unclassified design-window app rerun: {reason!r}")
    st.rerun(scope="app")


def _rerun_owner(key: str) -> bool:
    """Callback-only keyed rerun. Returns False when the owner never rendered."""

    try:
        st.rerun(key)
    except StreamlitAPIException:
        return False
    return True  # pragma: no cover - st.rerun halts the callback


def rerun_host(*, fallback: Callable[[], None]) -> None:
    """Callback-only: rerun the window host, else run the legacy ``fallback``."""

    if not _rerun_owner(HOST_KEY):
        fallback()


def discard_intents() -> None:
    st.session_state.pop(ACTION_KEY, None)


def remember_dialog() -> None:
    """In the dialog body: record the open dialog block for ``close_dialog``."""

    for dg in reversed(context_dg_stack.get()):
        if isinstance(dg, Dialog) and dg._delta_path and dg._current_proto is not None:
            st.session_state[DIALOG_SLOT_KEY] = (
                tuple(dg._delta_path), dg._current_proto.SerializeToString(),
            )
            return


def close_dialog() -> None:
    """In the host when the window is not rendered: close the stale dialog.

    Only in a fragment-scoped run. In a full run the path may already hold
    another element of this run, and the stale dialog is cleared anyway.
    """

    slot = st.session_state.pop(DIALOG_SLOT_KEY, None)
    ctx = get_script_run_ctx()
    if not slot or ctx is None or not ctx.fragment_ids_this_run:
        return
    path, proto = slot
    msg = ForwardMsg()
    msg.metadata.delta_path[:] = path
    msg.delta.add_block.ParseFromString(proto)
    msg.delta.add_block.dialog.is_open = False
    enqueue_message(msg)


# ---------------------------------------------------------------------------
# Save/publish actions
# ---------------------------------------------------------------------------

def route_action(action: str, element_id: str) -> None:
    """Widget callback: replay the click in the window body.

    Carries only the action identity, never a copied draft: the body
    reconciles its current editor inputs before consuming it.
    """

    st.session_state[ACTION_KEY] = (str(action), str(element_id), _generation())
    _rerun_owner(CONTENT_KEY)


def action_kwargs(action: str, element_id: str) -> dict[str, Any]:
    return {"on_click": route_action, "args": (str(action), str(element_id))}


def action_triggered(clicked: bool, action: str, element_id: str, *, allowed: bool = True) -> bool:
    """Consume one action after the editor reconciled its inputs.

    The keyed rerun resets the button's trigger value, so the routed intent
    stands in for it. It is used once; availability is rechecked here.
    """

    pending = st.session_state.get(ACTION_KEY)
    if pending == (str(action), str(element_id), _generation()):
        del st.session_state[ACTION_KEY]
        clicked = True
    if not (clicked and allowed):
        return False
    run = _RUN.get()
    if run is not None and "before" not in run and _visible_signature is not None:
        run["before"] = _visible_signature()
    return True


def request_refresh() -> None:
    """After a successful window commit (script body, never a callback)."""

    run = _RUN.get()
    if run is None:
        refresh_app("no_window_owner")
    run["refresh"] = True


def refresh_pending() -> bool:
    run = _RUN.get()
    return bool(run and run.get("refresh"))


@contextmanager
def render_context() -> Iterator[None]:
    """Mark the window body as the owner for one run."""

    token = _RUN.set({})
    try:
        yield
    finally:
        # A hidden or invalidated editor must never replay this action later.
        discard_intents()
        _RUN.reset(token)


def flush_refresh() -> None:
    """In the window body after its editors return: rerun only the body.

    Falls back to the app when the commit changed something rendered
    outside the window, or when the body is not running as its own
    fragment (a full-app or host-scoped run cannot scope to it).
    """

    run = _RUN.get()
    if run is None or not run.get("refresh"):
        return
    run["refresh"] = False
    if _visible_signature is not None and run.get("before", object()) != _visible_signature():
        refresh_app("visible_change")
    try:
        st.rerun(scope="fragment")
    except (StreamlitAPIException, RuntimeError):
        refresh_app("no_window_owner")
