"""Opt-in Preview element hierarchy and full-width design window.

Presentation-only companion to the Element setup right panel. The
canonical selection machinery, cluster membership, descriptors, forms,
transactions, receipts, CSV import and stale-target cleanup stay in the
interface module; this module owns the disposable pieces of Preview
state (window open flag, runtime drafts, hierarchy expansion, the
one-use Close chart-reuse grant and its single cached chart) and never
touches canonical payloads. The window renders the
interface's own production panel renderers through injected callbacks;
the only deliberate seam is a single Preview runtime-save owner that
calls the same ``_save_element_settings_transaction`` with the same
field names as the native forms, because the pinned panel helpers keep
their original form branches unchanged.

All session keys start with ``preview_element_`` so a project/run
generation replacement discards them wholesale; they are UI drafts and
presentation state only.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping
from typing import Any

import streamlit as st

from simulation_engine.interface_designs import dashboard_transition_view
from simulation_engine.interface_designs import design_window_routing as routing

WINDOW_OPEN_KEY = "preview_element_window_open"
# One-use: the next window mount came from an Elements row and is covered by
# the shared loader until its editor has rendered.
WINDOW_OPENING_KEY = "preview_element_window_opening"
RUNTIME_DRAFTS_KEY = "preview_element_runtime_drafts"
# Open layer/cluster branch keys; anything absent is closed, so the
# hierarchy starts closed and only open layers load their elements.
EXPANDED_KEY = "preview_element_hierarchy_expanded"
# Explicit Close permits the following full-app render (only that one) to
# reuse the topology chart HTML when its complete inputs are unchanged.
CLOSE_CHART_REUSE_KEY = "preview_element_close_chart_reuse"
CLOSE_CHART_REUSE_GRANT_KEY = "preview_element_close_chart_reuse_grant"
# The single cached chart entry; disposable with the rest of this namespace.
CHART_HTML_CACHE_KEY = "preview_element_chart_html_cache"
SELECT_CALLBACK_ATTR = "preview_element_select_"
# Named fragment owning the Elements card; caret clicks rerun only this.
PREVIEW_ELEMENTS_FRAGMENT_KEY = "simulation_preview_elements"
# Everything this module stores is disposable presentation state; the
# shell drops the whole namespace when the project/run generation changes.
DISPOSABLE_PREFIXES = ("preview_element_",)

# The hierarchy window uses 24px desktop insets and 8px below 720px.
# Its scrollable tree is capped at 720px or the available viewport height.
WINDOW_CSS = """
<style>
/* Actual dialog DOM: DIV[data-testid=stDialog] > DIV > SECTION[role=dialog].
   Scope every rule through :has(.preview-element-window) so Original
   dialogs are never touched. */
div[data-testid="stDialog"]:has(.preview-element-window) > div {
 max-width: none !important; max-height: none !important;
 background: transparent; box-shadow: none;
}
section[role="dialog"]:has(.preview-element-window) {
 width: calc(100vw - 48px) !important; max-width: none !important;
 height: calc(100vh - 48px) !important;
 height: calc(100dvh - 48px) !important;
 max-height: calc(100vh - 48px) !important;
 max-height: calc(100dvh - 48px) !important;
 background: #050505; color: #f5f5f5; border: 1px solid #343434; border-radius: 2px;
}
section[role="dialog"]:has(.preview-element-window) [data-testid="stVerticalBlock"],
section[role="dialog"]:has(.preview-element-window) [data-testid="stVerticalBlockBorderWrapper"] {
 min-height: 0 !important; max-height: none !important;
}
/* Flat 2px controls and black surfaces inside this dialog only. */
section[role="dialog"]:has(.preview-element-window) [data-baseweb="select"] > div,
section[role="dialog"]:has(.preview-element-window) [data-baseweb="input"],
section[role="dialog"]:has(.preview-element-window) [data-testid="stTextArea"] > div,
section[role="dialog"]:has(.preview-element-window) [data-testid="stNumberInput"] > div,
section[role="dialog"]:has(.preview-element-window) [data-testid="stTextInput"] > div {
 background: #090909; border-color: #343434; border-radius: 2px; box-shadow: none;
}
section[role="dialog"]:has(.preview-element-window) [data-testid="stExpander"],
section[role="dialog"]:has(.preview-element-window) [data-testid="stVerticalBlockBorderWrapper"],
section[role="dialog"]:has(.preview-element-window) [data-testid="stForm"] {
 border-radius: 2px;
}
/* Native alerts keep their roles and messages, with the same flat palette as
   the editor. Dialogs are portalled outside the main page's theme scope. */
section[role="dialog"]:has(.preview-element-window) [data-testid="stAlert"],
section[role="dialog"]:has(.preview-element-window) [data-testid="stAlertContainer"] {
 background: #080808 !important; color: #c8c8c8 !important;
 border: 1px solid #343434 !important; border-radius: 2px !important;
 box-shadow: none !important;
}
section[role="dialog"]:has(.preview-element-window) [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
 border-left: 2px solid #ff9898 !important;
}
section[role="dialog"]:has(.preview-element-window) [data-testid="stAlert"] p,
section[role="dialog"]:has(.preview-element-window) [data-testid="stAlert"] li {
 color: #c8c8c8 !important;
}
section[role="dialog"]:has(.preview-element-window) [data-testid="stAlert"] strong {
 color: #f5f5f5 !important;
}
/* Stable header: compact identity block and a narrow Close column. */
.st-key-preview_element_window_head [data-testid="stHorizontalBlock"] { align-items: flex-start; flex-wrap: nowrap; }
.st-key-preview_element_window_head [data-testid="stColumn"]:last-child { flex: 0 0 110px; max-width: 110px; }
.st-key-preview_element_window_head .stButton button { width: 100%; }
.st-key-preview_element_window_head [data-testid="stCaption"], .st-key-preview_element_window_head p { margin-bottom: 0; }
/* Body grid: bounded scrolling editor; narrow nav stacks above at width. */
.st-key-preview_element_window_body { min-height: 0; }
.st-key-preview_element_window_body_cols > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] { flex-wrap: nowrap; align-items: stretch; }
.st-key-preview_element_window_body_cols [data-testid="stColumn"]:first-child { flex: 0 0 264px; max-width: 264px; min-width: 0; }
.st-key-preview_element_window_body_cols [data-testid="stColumn"]:last-child { min-width: 0; }
.st-key-preview_element_window_body_cols [data-testid="stColumn"] > div { min-height: 0; }
.st-key-preview_element_window_editor {
 overflow-y: auto; overflow-x: hidden; min-height: 0;
 max-height: calc(100vh - 260px); max-height: calc(100dvh - 260px);
 scrollbar-width: auto; scrollbar-color: #343434 #090909;
}
.st-key-preview_element_window_editor ::-webkit-scrollbar { width: 10px; }
.st-key-preview_element_window_editor ::-webkit-scrollbar-track { background: #090909; }
.st-key-preview_element_window_editor ::-webkit-scrollbar-thumb { background: #343434; }
/* Section navigation: flat dark full-width rows, bold selected row. */
.st-key-preview_element_window_nav { min-width: 0; }
.st-key-preview_element_window_nav p { margin-bottom: 0; }
[class*="st-key-preview_element_nav_"] .stButton button {
 width: 100%; justify-content: flex-start; text-align: left;
 background: transparent; border: 1px solid transparent; border-radius: 2px;
 box-shadow: none; color: #f5f5f5; font-weight: 400;
}
[class*="st-key-preview_element_nav_"] .stButton button p { color: #f5f5f5; font-weight: 400; margin: 0; }
[class*="st-key-preview_element_nav_"] .stButton button:hover { background: #121212; border-color: transparent; }
[class*="st-key-preview_element_nav_"][class*="_selected"] .stButton button {
 background: #181818; border-color: #343434;
}
[class*="st-key-preview_element_nav_"][class*="_selected"] .stButton button p { color: #fff; font-weight: 700; }
.st-key-preview_element_window_nav_sep { margin: 8px 0; }
.st-key-preview_element_window_nav_sep hr { margin: 0; }
@media (max-width: 720px) {
 section[role="dialog"]:has(.preview-element-window) {
  width: calc(100vw - 16px) !important;
  height: calc(100vh - 16px) !important;
  height: calc(100dvh - 16px) !important;
  max-height: calc(100vh - 16px) !important;
  max-height: calc(100dvh - 16px) !important;
 }
 .st-key-preview_element_window_body_cols > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] {
  flex-direction: column; flex-wrap: wrap;
 }
 .st-key-preview_element_window_body_cols [data-testid="stColumn"]:first-child { flex: 1 1 100%; max-width: 100%; }
 .st-key-preview_element_window_body_cols [data-testid="stColumn"]:last-child { flex: 1 1 100%; }
 .st-key-preview_element_window_editor { max-height: calc(100dvh - 180px); }
}

/* Match native modal wrappers and outrank the existing action-button theme. */
div[data-testid="stDialog"]:has(.preview-element-window) {
 align-items: center !important; justify-content: center !important; padding: 0 !important;
}
div[data-testid="stDialog"]:has(.preview-element-window) > div {
 width: calc(100vw - 48px) !important; margin: 0 !important;
}
section[role="dialog"]:has(.preview-element-window) {
 width: 100% !important; margin: 0 !important; padding: 16px !important;
 box-sizing: border-box !important; overflow: hidden !important;
 border-radius: 2px !important; background: #050505 !important;
}
section[role="dialog"]:has(.preview-element-window) [data-testid="stVerticalBlock"],
section[role="dialog"]:has(.preview-element-window) button {
 border-radius: 2px !important; box-shadow: none !important;
}
section[role="dialog"]:has(.preview-element-window) [data-baseweb="select"] > div,
section[role="dialog"]:has(.preview-element-window) [data-baseweb="input"],
section[role="dialog"]:has(.preview-element-window) [data-baseweb="textarea"] {
 background: #090909 !important; border-radius: 2px !important; border-color: #343434 !important;
}
.st-key-preview_element_window_nav [data-testid="stButton"] button {
 width: 100% !important; background: transparent !important; color: #f5f5f5 !important;
 border: 1px solid transparent !important; justify-content: flex-start !important;
}
.st-key-preview_element_window_nav [data-testid="stButton"] button p {color: #f5f5f5 !important;}
.st-key-preview_element_window_nav [class*="_selected"] [data-testid="stButton"] button {
 background: #181818 !important; border-color: #343434 !important;
}
.st-key-preview_element_window_editor {height: calc(100dvh - 260px); overflow-y: auto !important;}
@media(max-width:720px) {
 div[data-testid="stDialog"]:has(.preview-element-window) > div {width: calc(100vw - 16px) !important;}
 section[role="dialog"]:has(.preview-element-window) {width: 100% !important; padding: 12px !important;}
 .st-key-preview_element_window_nav {max-height: 130px; overflow-y: auto;}
 .st-key-preview_element_window_editor {height: calc(100dvh - 400px); max-height: calc(100dvh - 400px); min-height: 120px;}
}

section[role="dialog"]:has(.preview-element-window) > h2 {padding:0 !important;margin:0 0 12px !important;}
section[role="dialog"]:has(.preview-element-window) > div {padding:0 !important;}
section[role="dialog"]:has(.preview-element-window) .st-key-preview_element_window_head [data-testid="stColumn"] {width:auto !important;min-width:0 !important;}
section[role="dialog"]:has(.preview-element-window) .st-key-preview_element_window_head [data-testid="stColumn"]:first-child {flex:1 1 0 !important;}
section[role="dialog"]:has(.preview-element-window) .st-key-preview_element_window_head [data-testid="stColumn"]:last-child {flex:0 0 80px !important;max-width:80px !important;}
section[role="dialog"]:has(.preview-element-window) [data-testid="stSelectbox"] [role="group"] {background:#090909 !important;border-radius:2px !important;border:1px solid #343434 !important;}
section[role="dialog"]:has(.preview-element-window) [data-testid="stSelectbox"] input {background:transparent !important;}
section[role="dialog"]:has(.preview-element-window) [data-testid="stSelectbox"] [role="group"]:focus-within {outline:2px solid #8fb7ff;outline-offset:1px;}
.st-key-preview_element_window_nav [data-testid="stButton"] {width:100% !important;}
@media(max-width:720px) {
 section[role="dialog"]:has(.preview-element-window) .st-key-preview_element_window_nav {height:130px !important;max-height:130px !important;overflow-y:auto !important;}
 section[role="dialog"]:has(.preview-element-window) .st-key-preview_element_window_editor {height:calc(100dvh - 345px) !important;max-height:calc(100dvh - 345px) !important;min-height:120px !important;overflow-y:auto !important;}
}
.st-key-preview_element_window_nav button > div,
.st-key-preview_element_window_nav button [data-has-shortcut] {
 justify-content: flex-start !important; min-width: 0;
}
.st-key-preview_element_window_nav button p {text-align: left !important; white-space: normal !important; overflow-wrap: anywhere;}
section[role="dialog"]:has(.preview-element-window) button:focus-visible {
 outline: 2px solid #8fb7ff !important; outline-offset: 2px !important;
}
/* Bound the actual editor, not just its native auto-height wrapper. */
section[role="dialog"]:has(.preview-element-window) .st-key-preview_element_window_editor {
 height: calc(100dvh - 260px) !important; max-height: calc(100dvh - 260px) !important;
 flex: 0 0 auto !important; overflow-y: auto !important; overflow-x: hidden !important;
}
@media(max-width:720px) {
 section[role="dialog"]:has(.preview-element-window) .st-key-preview_element_window_editor {
  height: calc(100dvh - 345px) !important; max-height: calc(100dvh - 345px) !important;
 }
}
/* Tasks scroll independently; leave room for native save/publish actions.
   Keyed, dialog-scoped rules override the generic modal height reset above. */
section[role="dialog"]:has(.preview-element-window) .st-key-preview_element_tasks_scroll > * {
 flex-shrink: 0 !important;
}
section[role="dialog"]:has(.preview-element-window) div:has(> .st-key-preview_element_tasks_scroll) {
 height: auto !important; flex: 0 0 auto !important;
}
section[role="dialog"]:has(.preview-element-window) .st-key-preview_element_tasks_scroll {
 height: clamp(120px, calc(100dvh - 430px), 420px) !important;
 max-height: clamp(120px, calc(100dvh - 430px), 420px) !important;
 overflow-y: auto !important; overflow-x: hidden !important;
 scrollbar-gutter: stable;
}
section[role="dialog"]:has(.preview-element-window) [class*="st-key-element_settings_panel_cluster_"] .st-key-preview_element_tasks_scroll {
 height: clamp(120px, calc(100dvh - 560px), 420px) !important;
 max-height: clamp(120px, calc(100dvh - 560px), 420px) !important;
}
@media(max-width:720px) {
 section[role="dialog"]:has(.preview-element-window) .st-key-preview_element_tasks_scroll {
  height: clamp(120px, calc(100dvh - 510px), 420px) !important;
  max-height: clamp(120px, calc(100dvh - 510px), 420px) !important;
 }
 section[role="dialog"]:has(.preview-element-window) [class*="st-key-element_settings_panel_cluster_"] .st-key-preview_element_tasks_scroll {
  height: clamp(120px, calc(100dvh - 660px), 420px) !important;
  max-height: clamp(120px, calc(100dvh - 660px), 420px) !important;
 }
}
</style>
"""

HIERARCHY_CSS = """
<style>
.st-key-preview_element_hierarchy {
 --tree-step: 16px;
 --caret-width: 24px;
 --caret-gap: 4px;
 --item-start: calc(var(--tree-step) + var(--caret-width) + var(--caret-gap));
 max-height: max(240px, min(720px, calc(100vh - 250px)));
 max-height: max(240px, min(720px, calc(100dvh - 250px)));
 overflow-y: auto; scrollbar-width: auto; scrollbar-color: #343434 #090909;
}
.st-key-preview_element_hierarchy ::-webkit-scrollbar { width: 10px; }
.st-key-preview_element_hierarchy ::-webkit-scrollbar-track { background: #090909; }
.st-key-preview_element_hierarchy ::-webkit-scrollbar-thumb { background: #343434; }
.st-key-preview_element_hierarchy .stButton button { width: 100%; justify-content: flex-start; text-align: left; border-radius: 2px; }
.st-key-preview_element_layer_toggle button { font-weight: 700; }
.st-key-preview_element_category p {
 font-size: 10px; letter-spacing: .07em; text-transform: uppercase;
 color: #8d8d8d; margin: 6px 0 2px;
}
/* Row containers are keyed preview_element_row_number / row_number_selected, so
   match by class prefix instead of one fixed key. */
[class*="st-key-preview_element_row_"] .stButton button {
 padding-left: 22px; position: relative; border-radius: 2px;
}
[class*="st-key-preview_element_row_"] .stButton button::before {
 content: ""; position: absolute; left: 8px; top: 50%; transform: translateY(-50%);
 width: 9px; height: 9px; border: 1px solid #343434; border-radius: 50%; background: transparent;
}
[class*="st-key-preview_element_row_"][class*="_selected"] .stButton button {
 background: #181818; border-color: #343434;
}
[class*="st-key-preview_element_row_"][class*="_selected"] .stButton button::before {
 background: #f5f5f5; border-color: #f5f5f5; box-shadow: inset 0 0 0 2px #181818;
}
[class*="st-key-preview_element_row_"] .stCaption p { margin: -6px 0 2px 22px; color: #8d8d8d; font-size: 10px; }

.st-key-preview_element_hierarchy [class*="st-key-preview_element_row_"] [data-testid="stButton"] button {
 background: transparent !important; color: #f5f5f5 !important; border: 1px solid transparent !important;
}
.st-key-preview_element_hierarchy [class*="st-key-preview_element_row_"] [data-testid="stButton"] button p {color:#f5f5f5 !important;}
.st-key-preview_element_hierarchy [class*="_selected"] [data-testid="stButton"] button {background:#181818 !important;border-color:#343434 !important;}

.st-key-preview_element_hierarchy [data-testid="stButton"] {width:100% !important;}
.st-key-preview_element_hierarchy [class*="st-key-preview_element_layer_toggle_"] button,
.st-key-preview_element_hierarchy [class*="st-key-preview_element_cluster_toggle_"] button {
 background:transparent !important; color:#f5f5f5 !important; border-color:transparent !important;
}
.st-key-preview_element_hierarchy [class*="st-key-preview_element_layer_toggle_"] button p {font-weight:700;}

.st-key-preview_element_hierarchy [data-testid="stButton"] button p {color:#f5f5f5 !important;}
.st-key-preview_element_hierarchy {gap:6px !important;}
.st-key-preview_element_hierarchy [class*="st-key-preview_element_row_"],
.st-key-preview_element_hierarchy [class*="st-key-preview_element_children_"] {gap:3px !important;}

/* Keep text readable within the scroll well, including long friendly names. */
.st-key-preview_element_hierarchy,
.st-key-preview_element_hierarchy [data-testid="stVerticalBlock"],
.st-key-preview_element_hierarchy [data-testid="stElementContainer"],
.st-key-preview_element_hierarchy [data-testid="stColumn"] {
 min-width: 0 !important; max-width: 100%; box-sizing: border-box;
}
.st-key-preview_element_hierarchy {overflow-x: hidden;}
.st-key-preview_element_hierarchy [data-testid="stVerticalBlock"] {gap: 4px !important;}
.st-key-preview_element_hierarchy [data-testid="stHorizontalBlock"] {
 flex-wrap: nowrap !important; gap: var(--caret-gap) !important; padding-inline-start: var(--tree-step);
}
.st-key-preview_element_hierarchy [data-testid="stColumn"]:first-child {flex: 0 0 var(--caret-width) !important;}
.st-key-preview_element_hierarchy [data-testid="stColumn"]:last-child {flex: 1 1 0 !important;}
.st-key-preview_element_hierarchy [class*="st-key-preview_element_category_"] {padding-inline-start: calc(2 * var(--tree-step));}
.st-key-preview_element_hierarchy [class*="st-key-preview_element_category_"][class*="_sub"],
.st-key-preview_element_hierarchy [class*="st-key-preview_element_generator_leaf_"] {padding-inline-start: var(--item-start);}
.st-key-preview_element_hierarchy [class*="st-key-preview_element_single_leaf_"] {padding-inline-start: calc(var(--item-start) + var(--tree-step));}
.st-key-preview_element_hierarchy [class*="st-key-preview_element_children_"] {
 border-inline-start: 1px solid #242424; margin-inline-start: var(--item-start);
 padding-inline-start: calc(var(--tree-step) - 1px); width: calc(100% - var(--item-start)) !important;
}
.st-key-preview_element_hierarchy [data-testid="stButton"] button {
 min-height: 32px; padding-top: 4px; padding-bottom: 4px;
 justify-content: flex-start !important; text-align: left !important;
}
.st-key-preview_element_hierarchy [class*="st-key-preview_element_row_"] button {padding-left: 26px !important;}
.st-key-preview_element_hierarchy button [data-testid="stMarkdownContainer"],
.st-key-preview_element_window_nav button [data-testid="stMarkdownContainer"] {
 min-width: 0; width: 100%; text-align: left !important;
}
.st-key-preview_element_hierarchy button p,
.st-key-preview_element_window_nav button p {
 text-align: left !important; white-space: normal !important; overflow-wrap: anywhere;
}
.st-key-preview_element_hierarchy button:focus-visible,
.st-key-preview_element_window_nav button:focus-visible {
 outline: 2px solid #8fb7ff !important; outline-offset: 2px;
}
.st-key-preview_element_hierarchy button > div,
.st-key-preview_element_hierarchy button [data-has-shortcut] {
 justify-content: flex-start !important; min-width: 0;
}
.st-key-preview_element_hierarchy button p {text-align: left !important; white-space: normal !important; overflow-wrap: anywhere;}
</style>
"""


# ---------------------------------------------------------------------------
# Disposable window/draft/collapse state
# ---------------------------------------------------------------------------

def _get_value(
    session_state: Any,
    key: str,
    default: Any = None,
) -> Any:
    """Read one session value without assuming a dict-like ``.get``.

    Streamlit session state wrappers implement ``__getitem__`` only.
    """

    try:
        return session_state[key]
    except KeyError:
        return default


def _pop_value(session_state: Any, key: str) -> None:
    try:
        del session_state[key]
    except KeyError:
        pass


def window_requested(session_state: Any) -> bool:
    """Return whether the Preview design window should be open."""

    return bool(_get_value(session_state, WINDOW_OPEN_KEY))


def open_element_window(
    session_state: MutableMapping[str, Any], *, loading: bool = False
) -> None:
    """Request the window; ``loading`` covers it until its editor renders."""

    session_state[WINDOW_OPEN_KEY] = True
    if loading:
        session_state[WINDOW_OPENING_KEY] = True


def window_opening(session_state: Any) -> bool:
    """Whether this run mounts a window opened from an Elements row."""

    return bool(_get_value(session_state, WINDOW_OPENING_KEY))


def close_element_window(session_state: MutableMapping[str, Any]) -> None:
    """Close the window while keeping every disposable draft."""

    session_state[WINDOW_OPEN_KEY] = False


def request_close_chart_reuse(session_state: MutableMapping[str, Any]) -> None:
    """Let only the next full-app render reuse an unchanged topology chart."""

    session_state[CLOSE_CHART_REUSE_KEY] = True


def begin_full_app_render(session_state: Any) -> None:
    """Turn a pending Close request into a grant scoped to this full run.

    Called once at the top of every full-app run; the run consumes or
    discards the grant before it ends, so it never reaches a later
    fragment rerun or interaction.
    """

    requested = bool(_get_value(session_state, CLOSE_CHART_REUSE_KEY))
    _pop_value(session_state, CLOSE_CHART_REUSE_KEY)
    if requested:
        session_state[CLOSE_CHART_REUSE_GRANT_KEY] = True
    else:
        _pop_value(session_state, CLOSE_CHART_REUSE_GRANT_KEY)


def consume_close_chart_reuse(session_state: Any) -> bool:
    """Take this run's one-use Close grant; later renders always rebuild."""

    granted = bool(_get_value(session_state, CLOSE_CHART_REUSE_GRANT_KEY))
    _pop_value(session_state, CLOSE_CHART_REUSE_GRANT_KEY)
    return granted


def discard_chart_html_cache(session_state: Any) -> None:
    """Forget the cached chart and any pending reuse (artifact replacement)."""

    for key in (CHART_HTML_CACHE_KEY, CLOSE_CHART_REUSE_KEY, CLOSE_CHART_REUSE_GRANT_KEY):
        _pop_value(session_state, key)


def discard_element_window_state(session_state: Any) -> None:
    """Drop the whole disposable namespace after a generation replacement."""

    for key in list(session_state):
        if str(key).startswith(DISPOSABLE_PREFIXES):
            _pop_value(session_state, key)


def load_runtime_draft(
    session_state: Any,
    element_id: str,
) -> dict[str, Any]:
    """Return one element's staged runtime draft (never canonical data)."""

    drafts = _get_value(session_state, RUNTIME_DRAFTS_KEY)
    draft = drafts.get(str(element_id)) if isinstance(drafts, dict) else None
    return dict(draft) if isinstance(draft, dict) else {}


def stage_runtime_input(
    session_state: Any,
    element_id: str,
    field: str,
    value: Any,
) -> None:
    """Stage one runtime widget edit without any canonical save."""

    drafts = _get_value(session_state, RUNTIME_DRAFTS_KEY)
    if not isinstance(drafts, dict):
        drafts = {}
    draft = drafts.get(str(element_id))
    if not isinstance(draft, dict):
        draft = {}
    draft[str(field)] = value
    drafts[str(element_id)] = draft
    session_state[RUNTIME_DRAFTS_KEY] = drafts


def clear_runtime_draft(
    session_state: Any,
    element_id: str,
) -> None:
    """Forget staged values once the canonical runtime save committed."""

    drafts = _get_value(session_state, RUNTIME_DRAFTS_KEY)
    if isinstance(drafts, dict):
        drafts.pop(str(element_id), None)


def commit_runtime_draft(
    session_state: Any,
    element_id: str,
    save: Callable[[], Any],
) -> Any:
    """Run the native runtime save owner, then clear the draft.

    The disposable draft is cleared only AFTER the canonical transaction
    returned successfully; a failed transaction retains the staged input
    so nothing the user typed is lost.
    """

    result = save()
    clear_runtime_draft(session_state, element_id)
    return result


def rebase_runtime_fields(session_state, element_id, values):
    """Refresh published fields without discarding unrelated pending runtime edits."""
    drafts = _get_value(session_state, RUNTIME_DRAFTS_KEY)
    if isinstance(drafts, dict) and isinstance(drafts.get(str(element_id)), dict):
        for field in values:
            drafts[str(element_id)].pop(field, None)
    for field in values:
        for prefix in ("preview_element_runtime", "agent_runtime"):
            session_state.pop(f"{prefix}_{field}_{element_id}", None)
        session_state.pop(f"topology_{element_id}_{field}", None)


def staged_runtime_values(
    session_state: Mapping[str, Any],
    element_id: str,
    form_data: Mapping[str, Any],
    fields: Iterable[str],
    defaults: Mapping[str, Any],
) -> dict[str, Any]:
    """Merge staged draft over saved canonical values for one render.

    Staged draft values win so navigation never loses buffered input;
    the canonical value is used until the user edits that field. This
    never writes canonical state and never marks anything saved.
    """

    draft = load_runtime_draft(session_state, element_id)
    values: dict[str, Any] = {}
    for field in fields:
        if field in draft:
            values[field] = draft[field]
        else:
            values[field] = form_data.get(field, defaults.get(field))
    return values


# ---------------------------------------------------------------------------
# Hierarchy projection (pure)
# ---------------------------------------------------------------------------

def build_hierarchy(layers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project source-layer options into the fixed hierarchy shape.

    Input layers are ``{"layer_idx", "layer_label", "elements",
    "membership"}`` where elements keep stable source order and
    membership maps cluster id to child agent ids in source order.
    Output groups each layer into ``generators``, selectable
    ``clusters`` (each with its ``children``) and ``singles``. Cluster
    children never repeat under single agents, and only structural
    membership is used — no inferred adjacency. A closed layer may be
    passed unloaded (no elements) with an explicit ``has_content``
    flag, which the projection carries through for its heading.
    """

    projected: list[dict[str, Any]] = []
    for layer in layers:
        elements = [
            {
                "element_id": str(element["element_id"]),
                "element_label": str(
                    element.get("element_label") or element["element_id"]
                ),
                "element_type": str(element.get("element_type") or "Agent"),
            }
            for element in layer.get("elements", [])
        ]
        element_by_id = {element["element_id"]: element for element in elements}
        membership = layer.get("membership", {}) or {}
        children_of: dict[str, list[str]] = {}
        for cluster_id, child_ids in membership.items():
            child_set = {str(child_id) for child_id in (child_ids or [])}
            # Children keep the stable source order of the layer's elements.
            children_of[str(cluster_id)] = [
                element["element_id"]
                for element in elements
                if element["element_id"] in child_set
            ]
        clustered = {
            child_id
            for element in elements
            if element["element_type"] == "Cluster"
            for child_id in children_of.get(element["element_id"], [])
        }
        generators = [
            element for element in elements if element["element_type"] == "Generator"
        ]
        clusters: list[dict[str, Any]] = []
        singles: list[dict[str, Any]] = []
        for element in elements:
            if element["element_type"] == "Cluster":
                clusters.append(
                    {
                        "element": element,
                        "children": [
                            element_by_id[child_id]
                            for child_id in children_of.get(
                                element["element_id"], []
                            )
                        ],
                    }
                )
            elif (
                element["element_type"] == "Agent"
                and element["element_id"] not in clustered
            ):
                singles.append(element)
        layer_projection = {
            "layer_idx": int(layer["layer_idx"]),
            "branch_key": str(
                layer.get("branch_key") or f"layer:{int(layer['layer_idx'])}"
            ),
            "layer_label": str(layer["layer_label"]),
            "generators": generators,
            "clusters": clusters,
            "singles": singles,
        }
        if "has_content" in layer:
            layer_projection["has_content"] = bool(layer["has_content"])
        projected.append(layer_projection)
    return projected


def iter_hierarchy_rows(
    tree: list[dict[str, Any]],
    selected: tuple[int, str] | None,
    *,
    expanded: set[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Flatten the projected tree into ordered render row descriptors.

    With ``expanded``, only the listed layer/cluster branches are open:
    a closed layer yields only its heading and a closed cluster only its
    own row, so their descendants are never visited. ``None`` keeps the
    full traversal.
    """

    def is_open(node_key: str) -> bool:
        return expanded is None or node_key in expanded

    for layer in tree:
        generator_count = len(layer["generators"])
        has_content = layer.get(
            "has_content",
            bool(generator_count or layer["clusters"] or layer["singles"]),
        )
        yield {
            "kind": "layer",
            "key": layer["branch_key"],
            "layer_idx": layer["layer_idx"],
            "layer_label": layer["layer_label"],
            "selectable": False,
            "has_content": has_content,
        }
        if not has_content or not is_open(layer["branch_key"]):
            continue
        if generator_count:
            yield {"kind": "category", "label": "Generators"}
            for element in layer["generators"]:
                yield _selectable_row(layer, element, selected)
        yield {"kind": "category", "label": "Agents"}
        for cluster in layer["clusters"]:
            element = cluster["element"]
            yield {
                **_selectable_row(layer, element, selected),
                "collapsible": True,
                "child_count": len(cluster["children"]),
            }
            if not is_open(f"cluster:{element['element_id']}"):
                continue
            for child in cluster["children"]:
                yield {**_selectable_row(layer, child, selected), "nested": True}
        if layer["singles"]:
            yield {"kind": "category", "label": "Single agents", "sub": True}
            for element in layer["singles"]:
                yield _selectable_row(layer, element, selected)


def _render_select_row(
    target: Any,
    row: dict[str, Any],
    row_index: int,
    on_select: Callable[[str, str], None],
) -> None:
    """Render a friendly label with its technical ID available on hover."""

    container_key = f"preview_element_row_{row_index}"
    selected_class = (
        f"{container_key}_selected" if row["selected"] else container_key
    )
    with target:
        with st.container(key=selected_class):
            st.button(
                row["element_label"],
                width="stretch",
                key=f"{SELECT_CALLBACK_ATTR}{row['element_id']}",
                help=f"ID: {row['element_id']}",
                on_click=on_select,
                args=(row["branch_key"], row["element_id"]),
            )


def _selectable_row(
    layer: dict[str, Any],
    element: dict[str, Any],
    selected: tuple[int, str] | None,
) -> dict[str, Any]:
    return {
        "kind": "element",
        "selectable": True,
        "layer_idx": layer["layer_idx"],
        "branch_key": layer["branch_key"],
        "element_id": element["element_id"],
        "element_label": element["element_label"],
        "element_type": element["element_type"],
        "selected": bool(
            selected is not None
            and selected[0] == layer["layer_idx"]
            and selected[1] == element["element_id"]
        ),
    }


def layer_branch_keys(layers: list[Any]) -> list[str]:
    """Return one open/closed key per layer, aligned with ``layers``."""
    ids: list[int] = []
    for layer in layers:
        try:
            ids.append(int(getattr(layer, "layer_id", 0) or 0))
        except (TypeError, ValueError):
            ids.append(0)
    # All or nothing: the two key forms must never mix.
    if all(layer_id > 0 for layer_id in ids) and len(set(ids)) == len(ids):
        return [f"layer-id:{layer_id}" for layer_id in ids]
    return [f"layer:{index}" for index in range(len(ids))]


def prune_expanded(session_state: MutableMapping[str, Any], valid: set[str]) -> set[str]:
    """Forget branches that no longer exist and return the open ones."""
    expanded = load_expanded(session_state)
    kept = expanded & valid
    if kept != expanded:
        save_expanded(session_state, kept)
    return kept


def load_expanded(session_state: Mapping[str, Any]) -> set[str]:
    expanded = _get_value(session_state, EXPANDED_KEY)
    return {str(key) for key in expanded} if isinstance(expanded, set) else set()


def save_expanded(
    session_state: MutableMapping[str, Any],
    expanded: set[str],
) -> None:
    session_state[EXPANDED_KEY] = set(expanded)


def toggle_expanded(session_state: MutableMapping[str, Any], node_key: str) -> None:
    """Flip one layer/cluster caret without touching the selection."""

    expanded = load_expanded(session_state)
    if node_key in expanded:
        expanded.discard(node_key)
    else:
        expanded.add(node_key)
    save_expanded(session_state, expanded)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_hierarchy_panel(
    *,
    tree: list[dict[str, Any]],
    selected: tuple[int, str] | None,
    session_state: MutableMapping[str, Any],
    on_select: Callable[[str, str], None],
    on_toggle: Callable[[str], None] | None = None,
) -> None:
    """Render the scrollable Elements hierarchy. Selection only.

    Rows are native buttons with a radio-style indicator; clicking any
    selectable row (including the already-selected one) invokes
    ``on_select`` so the caller can synchronize the canonical selection
    and open the design window. Caret buttons open layers and clusters
    independently from selection, initially closed. The canvas never
    opens the window: callers only pass selection changes here.
    ``on_toggle(node_key)`` lets the caller route caret reruns; without
    it a caret only flips the expansion state.
    """

    if on_toggle is None:
        toggle_click, toggle_args = toggle_expanded, (session_state,)
    else:
        toggle_click, toggle_args = on_toggle, ()
    open_keys = load_expanded(session_state)
    st.html(HIERARCHY_CSS)
    st.html('<div class="preview-element-hierarchy-marker" hidden></div>')
    row_index = 0
    children_container = None
    layer_expanded = False
    with st.container(key="preview_element_hierarchy", border=True):
        # Closed branches are pruned before rendering; the layer/cluster
        # checks below stay as guards for the unpruned row contract.
        for row in iter_hierarchy_rows(tree, selected, expanded=open_keys):
            if row["kind"] == "layer":
                children_container = None
                layer_expanded = row["key"] in open_keys
                caret = "▾" if layer_expanded else "▸"
                st.button(
                    f"{caret}  {row['layer_label']}",
                    key=f"preview_element_layer_toggle_{row['key'].partition(':')[2]}",
                    on_click=toggle_click,
                    args=(*toggle_args, row["key"]),
                )
                if layer_expanded and not row["has_content"]:
                    st.caption("No editable elements on this layer yet.")
                continue
            if not layer_expanded:
                continue
            if row["kind"] == "category":
                children_container = None
                key = f"preview_element_category_{row_index}_{'sub' if row.get('sub') else 'top'}"
                with st.container(key=key):
                    st.caption(row["label"])
                row_index += 1
                continue
            if row.get("nested"):
                # Child rows render only while their cluster is expanded.
                if children_container is None:
                    continue
                row_index += 1
                _render_select_row(children_container, row, row_index, on_select)
                continue
            row_index += 1
            expanded = False
            if row.get("collapsible"):
                cluster_key = f"cluster:{row['element_id']}"
                expanded = cluster_key in open_keys
                caret = "▾" if expanded else "▸"
                line_cols = st.columns([1, 9], gap="small")
                with line_cols[0]:
                    st.button(
                        caret,
                        key=f"preview_element_cluster_toggle_{row['element_id']}",
                        on_click=toggle_click,
                        args=(*toggle_args, cluster_key),
                    )
                row_target = line_cols[1]
            else:
                leaf = "generator" if row["element_type"] == "Generator" else "single"
                row_target = st.container(key=f"preview_element_{leaf}_leaf_{row_index}")
            _render_select_row(row_target, row, row_index, on_select)
            if not row.get("collapsible") or not expanded:
                children_container = None
                continue
            if not row.get("child_count"):
                children_container = None
                with st.container(key=f"preview_element_children_empty_{row_index}"):
                    st.caption("No child agents in this cluster yet.")
                continue
            # The expanded cluster's child rows render into this container
            # as the flattened iteration continues.
            children_container = st.container(
                key=f"preview_element_children_{row_index}"
            )


@st.fragment(key=routing.HOST_KEY)
def render_window_host(
    render_window: Callable[[], None],
    *,
    blocked: Callable[[], bool],
) -> None:
    """The single design-window dialog owner; closed, it does no element work.

    Registered on every Preview render, like the project popup host, so
    Close reruns only this fragment and the page stays mounted. ``blocked``
    keeps the window unmounted while the other native dialog is open.
    Without the window, a host-only run closes the dialog it left mounted.
    """

    if window_requested(st.session_state) and not blocked():
        render_window()
    else:
        st.session_state.pop(WINDOW_OPENING_KEY, None)
        routing.close_dialog()


@st.dialog("Design window", width="large", dismissible=False)
def element_window(
    *,
    context: Callable[[], dict[str, Any] | None],
    render_content: Callable[[Any, Any], None],
    on_close: Callable[[], None],
) -> None:
    """Open the single full-width Preview design window.

    Explicit Close is the only way out (dismissible=False disables
    Escape and backdrop dismissal); ``on_close`` is its widget callback.
    The header is stable identity metadata resolved by the caller; the
    body is the caller's production renderers in a section-navigation/
    editor grid, owned by the window body fragment. The window is mounted
    only by ``render_window_host``.
    """

    routing.remember_dialog()
    st.html('<div class="preview-element-window"></div>' + WINDOW_CSS)
    # Stable slot: the shared loader covers a window opened from a row
    # until its editor has rendered below, in this same run.
    opening_cover = st.empty()
    opening = bool(st.session_state.pop(WINDOW_OPENING_KEY, False))
    if opening:
        dashboard_transition_view.cover_dialog(opening_cover)
    info = context() or {}
    with st.container(key="preview_element_window_head"):
        head_cols = st.columns([5, 2, 1], gap="small")
        with head_cols[0]:
            st.caption(
                f"{info.get('type', '')}  ·  {info.get('layer_label', '')}"
            )
            st.markdown(
                f"**{info.get('element_label', '')}**",
                help=f"ID: {info.get('element_id', '')}",
            )
        with head_cols[1]:
            # One window-level action, visible from every editor section. It
            # reruns only its own fragment, so the window stays open.
            from simulation_engine.interface_designs.checkpoint_action_view import (
                SURFACE_DESIGN_WINDOW,
                render_checkpoint_action,
            )
            render_checkpoint_action(
                origin_page="Design window",
                surface=SURFACE_DESIGN_WINDOW,
                design_section=lambda: (context() or {}).get("section"),
            )
        with head_cols[2]:
            st.button(
                "Close",
                key="preview_element_window_close",
                width="stretch",
                on_click=on_close,
            )
    _render_window_body(render_content)
    if opening:
        opening_cover.empty()


@st.fragment(key=routing.CONTENT_KEY)
def _render_window_body(render_content: Callable[[Any, Any], None]) -> None:
    """Window body owner: section navigation and the one active editor.

    Field edits and navigation rerun only this fragment. Save/publish
    callbacks rerun it too; a successful commit requests one refresh,
    flushed here once the nested editors have returned, so navigation
    and editor both show the committed state.
    """

    with routing.render_context():
        with st.container(key="preview_element_window_body"):
            body_cols = st.columns([1, 3], gap="small")
            with body_cols[0]:
                nav_container = st.container(key="preview_element_window_nav")
            with body_cols[1]:
                editor_container = st.container(key="preview_element_window_editor")
            # The caller renders its production navigation and editor panels
            # into these keyed containers so the scoped CSS applies to the
            # real content, not just empty wrappers.
            render_content(nav_container, editor_container)
        routing.flush_refresh()
