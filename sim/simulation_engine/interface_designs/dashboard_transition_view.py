"""Waiting surface shown while the Preview workspace renders a new tab,
re-renders after an artifact load or project switch replaced it, or returns
from a closed element design window. A design window opened from an
Elements row shows it from the first output of that run until its editor
has rendered. An artifact load also shows it inside
the project popup while the artifact is read and validated, and a design
window Save or Publish shows it over the window until the window re-renders.

Presentation only: routing, availability and draft retention stay with
dashboard_workflow_view and dashboard_preview. The transition record is
disposable UI state. It is never retained as a draft, never captured by a
checkpoint, and dies with its project/run generation. Nothing here caches,
precomputes or delays a destination; the cover only hides the existing wait.
A toolbox fragment running one heavy structural action borrows the same
surface through ``WorkspaceActionCover``: the bridge marker paints before the
action's rollback snapshot or first mutation, and a committed change rides the
replacement cover through the full-app rebuild it already triggers.
"""
from __future__ import annotations

from collections.abc import Callable
import logging
import time

import streamlit as st
from streamlit.errors import FragmentHandledException
from streamlit.runtime.scriptrunner_utils.exceptions import RerunException
from streamlit.runtime.scriptrunner_utils.script_run_context import (
    ThreadState, get_script_run_ctx,
)

_LOG = logging.getLogger(__name__)

STATE_KEY = '_dashboard_transition'
FAILURE_KEY = '_dashboard_transition_failure'
SEQUENCE_KEY = '_dashboard_transition_sequence'
# Set by the bootstrap after it consumed a pending artifact load or project
# switch, or by a committed network import or toolbox action before the rerun
# that rebuilds the workspace; the next workspace render covers the replaced
# design once, and the bootstrap bridges that rerun until it does.
REPLACEMENT_KEY = '_dashboard_transition_replacement'
# Container keys are CSS hooks only; they hold no session state.
WRAPPER_KEY = 'dashboard_workspace'
COVER_KEY = 'dashboard_workspace_cover'
CONTENT_KEY = 'dashboard_workspace_content'
FAILURE_PANEL_KEY = 'dashboard_workspace_failure'
LOADING_TEXT = 'Loading content....'
REPLACING_CLASS = 'dashboard-workspace-replacing'
POPUP_COVER_CLASS = 'dashboard-popup-cover'
# Same-route presentation transition for the design-window Close; never a
# workspace replacement.
CLOSE_KIND = 'element-close'
# Bridge variant for a design window opening: covers the workspace like the
# replacement bridge but leaves the opening window visible.
OPENING_CLASS = 'dashboard-workspace-opening'

Route = tuple  # (main route, ABM stage or None)


def generation(state):
    return (state.get('active_simulation_project_id'), state.get('active_run_id'))


def request(state, source: Route, destination: Route, *, force: bool = False,
            kind: str | None = None) -> int | None:
    """Record a navigation request from a tab callback, before its rerun.

    A same-tab click is not a transition unless the tab is showing a failure
    or the caller retries explicitly. A newer request supersedes an older one.
    """
    source, destination = tuple(source), tuple(destination)
    if destination == source and not force and state.get(FAILURE_KEY) is None:
        return None
    ident = int(state.get(SEQUENCE_KEY) or 0) + 1
    state[SEQUENCE_KEY] = ident
    state[STATE_KEY] = {'id': ident, 'source': source, 'destination': destination,
                        'generation': generation(state), 'phase': 'requested'}
    if kind is not None:
        state[STATE_KEY]['kind'] = kind
    state.pop(FAILURE_KEY, None)
    return ident


def discard(state, *, replacement: bool = False) -> None:
    """Forget requests and failures, e.g. after a project/run replacement.

    The replacement marker is kept by default: it is set for the very
    generation change that makes the workspace discard its old requests.
    """
    state.pop(STATE_KEY, None)
    state.pop(FAILURE_KEY, None)
    if replacement:
        state.pop(REPLACEMENT_KEY, None)


def request_replacement(state) -> None:
    """Cover the next workspace render after an artifact load or project switch."""
    state[REPLACEMENT_KEY] = True


def request_close(state, route: Route) -> int:
    """Cover the return render after the design window's explicit Close.

    Presentation only: unlike a replacement it keeps the generation, every
    valid cache and the route; the next workspace render runs beneath the
    cover once and clears it through the normal completion path.
    """
    return request(state, route, route, force=True, kind=CLOSE_KIND)


def close_pending(state) -> bool:
    """Whether the bootstrap must bridge a pending Close until the cover."""
    current = state.get(STATE_KEY)
    return (isinstance(current, dict) and current.get('kind') == CLOSE_KIND
            and current.get('generation') == generation(state))


def discard_close(state) -> None:
    """Drop a pending Close cover (page departure); other requests stay."""
    current = state.get(STATE_KEY)
    if isinstance(current, dict) and current.get('kind') == CLOSE_KIND:
        state.pop(STATE_KEY, None)


def signal_replacement(slot, *, popup: bool = False, opening: bool = False,
                       before_rerun: bool = False) -> None:
    """Fill a stable placeholder with the bridge marker.

    The real cover can only be sent once the full run reaches the workspace
    wrapper; until then this marker, anywhere on the page or in the project
    popup, lets the CSS cover the old design. Callers own a placeholder
    present on every run, so the marker never shifts the delta paths of later
    elements, and send it while the run still has work to do: a full-app run
    discards messages that were not yet flushed when it starts.

    With ``popup`` the slot sits in the open project popup and also shows the
    shared loader over the popup, which otherwise hides the covered workspace.
    With ``opening`` a design window is about to mount in this run; it covers
    itself (``cover_dialog``) and must stay visible, so it is not hidden.
    With ``before_rerun`` only quick work follows before the caller reruns
    the app, so the script yields briefly to let the marker reach the browser
    first, exactly like ``cover_dialog``.
    """
    classes = f'{REPLACING_CLASS} {OPENING_CLASS}' if opening else REPLACING_CLASS
    marker = f'<div class="{classes}" hidden></div>'
    if popup:
        marker = f'<div class="{POPUP_COVER_CLASS}">{marker}{_COVER_HTML}</div>'
    slot.html(marker)
    if before_rerun:
        time.sleep(_DELIVERY_YIELD_S)


# Long enough for the server event loop to send queued output to the browser.
_DELIVERY_YIELD_S = 0.05


def cover_dialog(slot, *, before_rerun: bool = False) -> None:
    """Show the shared loader over the open dialog that holds ``slot``.

    Used while a design window opens, saves or publishes. Nothing is replaced, so
    unlike ``signal_replacement`` no workspace bridge marker is sent; the
    popup cover rules and their idle safety net apply unchanged.

    With ``before_rerun`` the caller is about to do quick work and rerun the
    app. A full rerun discards output the event loop has not yet sent, so the
    script yields briefly to let the cover reach the browser first.
    """
    slot.html(f'<div class="{POPUP_COVER_CLASS}">{_COVER_HTML}</div>')
    if before_rerun:
        time.sleep(_DELIVERY_YIELD_S)


class WorkspaceActionCover:
    """One heavy toolbox action's handshake with the shared loading surface.

    A toolbox fragment owns a cover for its own run: ``show`` paints the
    bridge marker into the fragment's stable placeholder slot and yields, so
    the browser covers the workspace before the action's rollback snapshot
    or first mutation starts. ``finish`` then hands the outcome to the same
    surface: with ``carry`` the marker stays and a workspace replacement is
    requested, so the committed change rides one cover through the full-app
    rebuild; without it the marker is emptied and the yield guarantees an
    immediately following rerun cannot leave the cover stuck over a failed,
    stale or no-change outcome.

    ``finish`` without a previous ``show`` is a no-op, so actions that keep
    their immediate behaviour (staging inputs, single-node additions) never
    gain or lose a cover. Like the transition record, a cover is disposable
    presentation state bound to one fragment run; it never touches drafts or
    checkpoints.
    """

    def __init__(self, slot, *, carry_request: Callable[[], None]) -> None:
        self._slot = slot
        self._carry_request = carry_request
        self._shown = False

    def show(self) -> None:
        """Cover the workspace before the action's heavy work starts."""
        if self._shown:
            return
        signal_replacement(self._slot, before_rerun=True)
        self._shown = True

    def finish(self, carry: bool) -> None:
        """Carry a committed change through the rebuild, or clear the cover."""
        if not self._shown:
            return
        self._shown = False
        if carry:
            self._carry_request()
        else:
            self._slot.empty()
            time.sleep(_DELIVERY_YIELD_S)


def _finish(state, ident) -> bool:
    """Only the active request may clear itself."""
    current = state.get(STATE_KEY)
    if isinstance(current, dict) and current.get('id') == ident:
        state.pop(STATE_KEY, None)
        return True
    return False


def reconcile(state, route: Route):
    """Fragment entry: the request still pending for this generation and route.

    Navigation reconciliation has already run, so a destination that was
    clamped away, or a request from a replaced generation, is obsolete.
    """
    route = tuple(route)
    current = state.get(STATE_KEY)
    if isinstance(current, dict) and (current.get('generation') != generation(state)
                                      or current.get('destination') != route):
        state.pop(STATE_KEY, None)
        current = None
    failure = state.get(FAILURE_KEY)
    if isinstance(failure, dict) and (failure.get('generation') != generation(state)
                                      or failure.get('destination') != route):
        state.pop(FAILURE_KEY, None)
    return current if isinstance(current, dict) else None


def _current_fragment_id():
    try:
        return ThreadState.get().fragment_id
    except Exception:
        return None


def _resumes_here(exc: BaseException, fragment_id) -> bool:
    """Whether the rerun behind ``exc`` will render this workspace again."""
    if not isinstance(exc, RerunException):
        return False
    queue = list(getattr(exc.rerun_data, 'fragment_id_queue', None) or ())
    return not queue or fragment_id in queue


def _rerun_queued_here(fragment_id) -> bool:
    """A navigation click queued behind this run will re-cover the workspace.

    Widget reruns inside a fragment do not preempt the running script, so a
    second tab click waits for this run. Keeping the cover until that run
    replaces it avoids revealing the obsolete destination in between.
    """
    ctx = get_script_run_ctx(suppress_warning=True)
    requests = getattr(ctx, 'script_requests', None)
    try:
        if getattr(getattr(requests, '_state', None), 'name', None) != 'RERUN':
            return False
        queue = list(requests._rerun_data.fragment_id_queue or ())
    except Exception:
        return False
    return not queue or fragment_id in queue


WORKSPACE_CSS = """
<style>
/* Scoped to the Preview workspace wrapper; Streamlit's own stale-element
   styling is untouched. */
.st-key-dashboard_workspace { position:relative; }
.st-key-dashboard_workspace_cover:not(:has(.dashboard-transition-cover)) { display:none; }
.st-key-dashboard_workspace:has(.dashboard-transition-cover),
body:has(.dashboard-workspace-replacing) .st-key-dashboard_workspace { min-height:60vh; }
/* Layout-preserving: hidden content keeps its size, receives no pointer
   events and drops out of the focus order and accessibility tree. */
.st-key-dashboard_workspace:has(.dashboard-transition-cover) .st-key-dashboard_workspace_content,
body:has(.dashboard-workspace-replacing) .st-key-dashboard_workspace .st-key-dashboard_workspace_content {
 visibility:hidden; pointer-events:none;
}
/* Bridge: an artifact load or project switch places the replacing marker
   (in the project popup while it validates, then in the bootstrap slot; a
   design-window Close or opening only in the bootstrap slot). The popup is
   a native dialog outside .stApp, so the marker is matched on body.
   Until the full run reaches the wrapper and sends the real cover (which
   then takes over), the empty cover host draws the same surface from
   pseudo-elements. */
body:has(.dashboard-workspace-replacing) .st-key-dashboard_workspace .st-key-dashboard_workspace_cover:not(:has(.dashboard-transition-cover)) {
 display:flex; flex-direction:column; align-items:center; gap:14px;
 padding-top:min(22vh, 200px); color:#c8c8c8;
}
body:has(.dashboard-workspace-replacing) .st-key-dashboard_workspace .st-key-dashboard_workspace_cover:not(:has(.dashboard-transition-cover)) > * { display:none; }
/* Once the bootstrap slot (inside .stApp) bridges the run, a closed design
   window or the loading popup is already dismissed server-side; Streamlit
   removes the stale dialog only when the run ends, so it is hidden now and
   the workspace loader shows through the return or restore render. An
   opening window covers itself instead and stays visible. */
body:has(.stApp .dashboard-workspace-replacing:not(.dashboard-workspace-opening)) [data-testid="stDialog"]:is(:has(.preview-element-window), :has(.dashboard-popup-cover)) { display:none; }
/* The marker's own slot takes no space (no flex gap); it still matches. */
[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > .dashboard-workspace-replacing) { display:none; }
body:has(.dashboard-workspace-replacing) .st-key-dashboard_workspace .st-key-dashboard_workspace_cover:not(:has(.dashboard-transition-cover))::before {
 content:''; width:120px; height:2px; border-radius:2px;
 background:linear-gradient(#f5f5f5, #f5f5f5) no-repeat #242424; background-size:40px 2px;
 animation:dashboard-transition-bridge 1.1s ease-in-out infinite;
}
body:has(.dashboard-workspace-replacing) .st-key-dashboard_workspace .st-key-dashboard_workspace_cover:not(:has(.dashboard-transition-cover))::after {
 content:'Loading content....'; color:#c8c8c8; font-size:.8rem; font-weight:560; letter-spacing:.02em;
}
/* Safety net: a cover left by a stopped or abandoned run is released once
   no script is running. The delay spans the brief idle gap between a run
   and a navigation rerun queued behind it, so that gap never reveals the
   obsolete destination; a new run restores the cover immediately. */
[data-testid="stApp"]:not(:is([data-test-script-state="running"],[data-test-script-state="rerunRequested"])) .st-key-dashboard_workspace_cover {
 visibility:hidden; transition:visibility 0s linear .4s;
}
[data-testid="stApp"]:not(:is([data-test-script-state="running"],[data-test-script-state="rerunRequested"])) .st-key-dashboard_workspace:has(.dashboard-transition-cover) .st-key-dashboard_workspace_content,
body:has(.dashboard-workspace-replacing) [data-testid="stApp"]:not(:is([data-test-script-state="running"],[data-test-script-state="rerunRequested"])) .st-key-dashboard_workspace .st-key-dashboard_workspace_content {
 visibility:visible; pointer-events:auto; transition:visibility 0s linear .4s;
}
.st-key-dashboard_workspace_cover {
 position:absolute; inset:0; z-index:20; background:#000; border-top:1px solid #242424;
}
/* Artifact load: the same loader over the open project popup while the
   artifact is read and validated. Covered controls keep their layout but
   take no pointer events and leave the focus order and accessibility tree.
   The dialog's layer scrolls inside an overflow-clipped box, so the loader
   is fixed at the usual offset from the viewport top, centred like the
   dialog, wherever the popup was scrolled. */
[role="dialog"]:has(.dashboard-popup-cover) { position:relative; }
[role="dialog"]:has(.dashboard-popup-cover) > * { visibility:hidden; pointer-events:none; }
/* Widget labels set visibility:visible themselves (with focusable help
   buttons); covered descendants follow their hidden parent instead. */
[role="dialog"]:has(.dashboard-popup-cover) > * * { visibility:inherit; }
[role="dialog"] [data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > .dashboard-popup-cover) {
 position:absolute; inset:0; z-index:20; width:auto; margin:0;
 visibility:visible; pointer-events:auto; background:#000; border-top:1px solid #242424;
}
[role="dialog"] [data-testid="stHtml"]:has(> .dashboard-popup-cover), .dashboard-popup-cover { height:100%; }
.dashboard-popup-cover .dashboard-transition-cover { position:fixed; top:0; left:0; right:0; pointer-events:none; }
/* The same idle safety net for a popup cover left by a stopped run. */
body:has([data-testid="stApp"]:not(:is([data-test-script-state="running"],[data-test-script-state="rerunRequested"]))) [role="dialog"]:has(.dashboard-popup-cover) > * {
 visibility:visible; pointer-events:auto; transition:visibility 0s linear .4s;
}
body:has([data-testid="stApp"]:not(:is([data-test-script-state="running"],[data-test-script-state="rerunRequested"]))) [role="dialog"] [data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > .dashboard-popup-cover) {
 visibility:hidden; pointer-events:none; transition:visibility 0s linear .4s;
}
.st-key-dashboard_workspace_cover > * { width:100%; }
.dashboard-transition-cover {
 display:flex; flex-direction:column; align-items:center; gap:14px;
 padding-top:min(22vh, 200px); color:#c8c8c8;
}
.dashboard-transition-indicator {
 position:relative; width:120px; height:2px; overflow:hidden; background:#242424; border-radius:2px;
}
.dashboard-transition-indicator span {
 position:absolute; top:0; left:0; width:40px; height:2px; background:#f5f5f5;
 animation:dashboard-transition-slide 1.1s ease-in-out infinite;
}
.dashboard-transition-text {
 margin:0; color:#c8c8c8; font-size:.8rem; font-weight:560; letter-spacing:.02em;
}
@keyframes dashboard-transition-slide {
 0% { transform:translateX(-40px); }
 100% { transform:translateX(120px); }
}
@keyframes dashboard-transition-bridge {
 0% { background-position:-40px 0; }
 100% { background-position:120px 0; }
}
@media (prefers-reduced-motion: reduce) {
 .dashboard-transition-indicator span { animation:none; width:100%; background:#8d8d8d; }
 .st-key-dashboard_workspace_cover::before { animation:none !important; background:#8d8d8d !important; }
}
/* Above the page-wide flat container border rule (0,3,1). */
.stApp .st-key-dashboard_workspace div.st-key-dashboard_workspace_failure[data-testid="stVerticalBlock"] {
 border:1px solid #343434; border-left:2px solid #ff9898; border-radius:2px;
 background:#050505; padding:16px; box-shadow:none;
}
</style>
"""

_COVER_HTML = (
    '<div class="dashboard-transition-cover" role="status" aria-live="polite">'
    '<div class="dashboard-transition-indicator" aria-hidden="true"><span></span></div>'
    f'<p class="dashboard-transition-text">{LOADING_TEXT}</p>'
    '</div>'
)


def _render_failure(failure, *, label: Callable[[Route], str],
                    open_route: Callable[[Route, Route], None]) -> None:
    destination, source = failure['destination'], failure['source']
    with st.container(key=FAILURE_PANEL_KEY):
        st.markdown(f"**Couldn’t open {label(destination)}.**")
        with st.container(horizontal=True, gap='small'):
            st.button('Try again', key='dashboard_transition_retry', type='primary',
                      on_click=open_route, args=(destination, source))
            # A workspace replacement has no previous view to return to.
            if source != destination:
                st.button('Return to previous view', key='dashboard_transition_return',
                          on_click=open_route, args=(source, destination))


def render_workspace(state, route: Route, render_destination: Callable[[], None], *,
                     label: Callable[[Route], str],
                     open_route: Callable[[Route, Route], None]) -> None:
    """Stable wrapper below the main navigation with cover and content hosts.

    The destination renders exactly once per run. Without a pending request
    this is a plain pass-through, so editing, polling and the first page
    render never show the cover and keep their own exception handling. A
    replacement marker becomes a same-route request, so the replaced design
    renders under the same cover.
    """
    pending = reconcile(state, route)
    if state.pop(REPLACEMENT_KEY, False) and pending is None:
        request(state, route, route, force=True, kind='replacement')
        pending = state[STATE_KEY]
    with st.container(key=WRAPPER_KEY):
        with st.container(key=COVER_KEY):
            cover = st.empty()
        with st.container(key=CONTENT_KEY):
            # Separate slots: replacing a container with another container
            # keeps its old children, so a failure empties the destination
            # slot to a plain element and reports in its own slot.
            notice = st.empty()
            content = st.empty()
    failure = state.get(FAILURE_KEY)
    if failure is not None:
        with notice.container():
            _render_failure(failure, label=label, open_route=open_route)
        return
    if pending is None:
        with content.container():
            render_destination()
        return
    ident = pending['id']
    pending['phase'] = 'rendering'
    # Sent before the destination starts, so the browser paints it while
    # Python is still producing the unfinished content underneath.
    cover.html(_COVER_HTML)
    fragment_id = _current_fragment_id()
    try:
        with content.container():
            render_destination()
    except Exception as exc:
        original = exc.args[0] if isinstance(exc, FragmentHandledException) and exc.args else exc
        _LOG.error('Dashboard transition %s to %s failed', ident, pending['destination'],
                   exc_info=(type(original), original, original.__traceback__))
        if _finish(state, ident):
            state[FAILURE_KEY] = {'id': ident, 'source': pending['source'],
                                  'destination': pending['destination'],
                                  'generation': pending['generation']}
        content.empty()
        cover.empty()
        if state.get(FAILURE_KEY) is not None:
            with notice.container():
                _render_failure(state[FAILURE_KEY], label=label, open_route=open_route)
        return
    except BaseException as exc:
        # Control flow, never swallowed. A rerun that renders this workspace
        # again keeps the request and the cover; anything else (stop, a
        # nested-only rerun) abandons it.
        if not _resumes_here(exc, fragment_id):
            _finish(state, ident)
            try:
                cover.empty()
            except BaseException:
                # A stop request rejects further output; the CSS run-state
                # guard hides the cover once the run has ended.
                pass
        raise
    _finish(state, ident)
    if not _rerun_queued_here(fragment_id):
        cover.empty()
