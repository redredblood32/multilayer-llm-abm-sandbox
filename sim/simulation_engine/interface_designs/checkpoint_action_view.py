"""Preview "Update checkpoint" action: one small fragment per mounted surface.

The click callback owns the whole capture: it rechecks project, generation and
run ownership, runs the registered draft sync hooks and freezes one
``CheckpointCapture`` on a single request, before any editor remounts. The
fragment body then consumes that request once, inside a local saving
indicator, and the request keeps its frozen capture so Retry after an
uncertain write reuses exactly the same request identity and snapshot.

Only this fragment reruns (plus, on Layer view, the already mounted project
panel so its artifact list shows the new checkpoint). The action never
applies drafts, completes stages, changes locks, navigates, starts execution,
reads published networks, rebuilds charts or commits topology. Request and
feedback state is UI-only (``CHECKPOINT_UI_KEY_PREFIX``) and never captured.
"""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
import importlib
import logging
from typing import Any
from uuid import uuid4

import streamlit as st
from simulation_artifacts import ArtifactValidationError

from simulation_engine.interface_designs.authoring_checkpoint_contract import (
    CHECKPOINT_BUTTON_LABEL,
    CHECKPOINT_REQUEST_KEY,
    CHECKPOINT_TOOLTIP,
    CHECKPOINT_UI_KEY_PREFIX,
    ORIGIN_DESIGN_WINDOW,
    CheckpointBlockedError,
    CheckpointCommittedRefreshError,
    CheckpointOrigin,
    DraftSyncError,
    checkpoint_bindings,
    register_draft_sync_hook,
)
from simulation_engine.interface_designs.ui_feedback import render_issue, toast_success

logger = logging.getLogger(__name__)

SURFACE_PAGE = "page"
SURFACE_DESIGN_WINDOW = "design_window"
SURFACES = (SURFACE_PAGE, SURFACE_DESIGN_WINDOW)
FRAGMENT_KEYS = {
    SURFACE_PAGE: "authoring_checkpoint_action_page",
    SURFACE_DESIGN_WINDOW: "authoring_checkpoint_action_design_window",
}
BUTTON_KEYS = {surface: f"checkpoint_action_{surface}_button" for surface in SURFACES}
RETRY_KEYS = {surface: f"checkpoint_action_{surface}_retry" for surface in SURFACES}

ACTIVE_PROJECT_KEY = "active_simulation_project_id"
RUN_ACTIVE_KEY = "simulation_headless_project_active"
LAYOUT_VIEW_KEY = "simulation_dashboard_view"
_SERVICE_MODULE = "simulation_engine.interface_designs.authoring_checkpoint_service"

STATUS_SAVING = "saving"          # captured; the next fragment run writes it
STATUS_COMMITTED = "committed"
STATUS_FAILED = "failed"          # write failed or uncertain; Retry reuses the capture
STATUS_BLOCKED = "blocked"        # rejected before writing; a new click is required

NO_LAYER_REASON = "Add a topology layer before creating a checkpoint."
RUN_ACTIVE_REASON = (
    "Checkpoints are unavailable while a simulation run is active or its "
    "status cannot be verified."
)
SAVING_REASON = "A checkpoint is being saved."


# ---------------------------------------------------------------------------
# Draft sync: replay allowlisted staging callbacks of this interaction
# ---------------------------------------------------------------------------

# Stable (module, qualname) identities, never function objects: the interface
# script re-registers its handlers on every full run, and holding those
# objects would retain each run's globals.
_STAGING_CALLBACKS: set[tuple[str, str]] = set()


def _callback_identity(callback: Any) -> tuple[str, str]:
    func = getattr(callback, "func", callback)  # functools.partial
    return (str(getattr(func, "__module__", "")), str(getattr(func, "__qualname__", "")))


def register_draft_staging_callback(callback: Callable[..., Any]) -> Callable[..., Any]:
    """Allowlist one pure draft-staging ``on_change`` handler for replay.

    Registered handlers only copy a widget value into its editor's explicit
    draft store and are idempotent. Apply/Save/Lock, compilation, structural
    commits and rerun-routing callbacks must never be registered. Only named
    module-level functions qualify; re-registration is idempotent.
    """
    identity = _callback_identity(callback)
    if not identity[1] or "<lambda>" in identity[1] or "<locals>" in identity[1]:
        raise ValueError("Only named module-level staging handlers can be allowlisted.")
    _STAGING_CALLBACKS.add(identity)
    return callback


def replay_interaction_staging_callbacks(state: MutableMapping[str, Any]) -> int:
    """Run allowlisted staging callbacks of widgets changed in this interaction.

    Streamlit runs every changed widget's callback before the script, but in
    no guaranteed order relative to the checkpoint button. Typing a final
    character and clicking at once must still be captured, so the latest
    widget values are folded into their drafts first. Staging handlers are
    idempotent; Streamlit running them again afterwards changes nothing.
    """
    if state is not st.session_state:
        # A detached mapping has no widget interaction to replay.
        return 0
    from streamlit.runtime.state import get_session_state

    internal = get_session_state()._state
    widget_state = internal._new_widget_state
    replayed = 0
    for widget_id in list(widget_state.states):
        if not internal._widget_changed(widget_id):
            continue
        metadata = widget_state.widget_metadata.get(widget_id)
        callback = getattr(metadata, "callback", None)
        if metadata is None or callback is None or getattr(metadata, "disabled", False):
            continue
        if _callback_identity(callback) not in _STAGING_CALLBACKS:
            continue
        callback(*(metadata.callback_args or ()), **(metadata.callback_kwargs or {}))
        replayed += 1
    return replayed


register_draft_sync_hook("interaction_draft_callbacks", replay_interaction_staging_callbacks)


# ---------------------------------------------------------------------------
# Request lifecycle (UI-only state)
# ---------------------------------------------------------------------------

def _service():
    return importlib.import_module(_SERVICE_MODULE)


def current_request(state: Any) -> dict[str, Any] | None:
    request = state.get(CHECKPOINT_REQUEST_KEY)
    return request if isinstance(request, dict) else None


def clear_checkpoint_ui_state(state: MutableMapping[str, Any]) -> None:
    """Forget every request/feedback key (project or generation replaced)."""
    for key in list(state):
        if str(key).startswith(CHECKPOINT_UI_KEY_PREFIX):
            state.pop(key, None)


def _generation(state: Any) -> tuple[Any, ...]:
    return tuple(checkpoint_bindings().generation(state))


def reconcile_request(state: MutableMapping[str, Any]) -> None:
    """Drop a request that belongs to another project or generation."""
    request = current_request(state)
    if request is None:
        return
    expected = (request.get("project_id"), request.get("generation"))
    if request.get("generation") is None:
        # Rejected before capture: feedback lives only while the project stays.
        # Do not require a working service binding just to display its failure.
        current = (state.get(ACTIVE_PROJECT_KEY), None)
    else:
        try:
            current = (state.get(ACTIVE_PROJECT_KEY), _generation(state))
        except Exception:
            current = None
    if current != expected:
        clear_checkpoint_ui_state(state)


def render_blocked_reason(state: Any) -> str | None:
    """Cheap render-time gate; consumption repeats the authoritative check."""
    if not list(state.get("layer_", []) or []):
        return NO_LAYER_REASON
    if bool(state.get(RUN_ACTIVE_KEY, False)):
        return RUN_ACTIVE_REASON
    request = current_request(state)
    if request is not None and request.get("status") == STATUS_SAVING:
        return SAVING_REASON
    return None


def consumption_blocked_reason(state: Any, project_id: Any) -> str | None:
    """Cheap state recheck when the action is consumed (UI state may be stale).

    The authoritative run-ownership read happens inside the service's capture
    and save (``CheckpointBlockedError``), surfaced as the same feedback.
    """
    if not project_id:
        return "Select a Simulation Project before creating a checkpoint."
    if not list(state.get("layer_", []) or []):
        return NO_LAYER_REASON
    if bool(state.get(RUN_ACTIVE_KEY, False)):
        return RUN_ACTIVE_REASON
    return None


def _set_feedback(request: dict[str, Any], status: str, title: str, guidance: str) -> None:
    request["status"] = status
    request["feedback"] = {"title": title, "guidance": guidance}


def request_checkpoint(
    state: MutableMapping[str, Any],
    *,
    surface: str,
    origin_page: str,
    design_section: str | None = None,
) -> dict[str, Any] | None:
    """Create one request and freeze its capture (the button callback body).

    A duplicate event while a request is saving is ignored. Returns the new
    request, or None when nothing was created.
    """
    existing = current_request(state)
    if existing is not None and existing.get("status") == STATUS_SAVING:
        return None
    project_id = state.get(ACTIVE_PROJECT_KEY)
    request: dict[str, Any] = {
        "request_id": str(uuid4()),
        "project_id": project_id,
        "generation": None,
        "surface": surface,
        "origin_page": origin_page,
        "design_section": design_section,
        "status": STATUS_SAVING,
        "capture": None,
        "receipt": None,
        "feedback": None,
        "toasted": False,
        "attempts": 0,
    }
    state[CHECKPOINT_REQUEST_KEY] = request
    reason = consumption_blocked_reason(state, project_id)
    if reason:
        _set_feedback(request, STATUS_BLOCKED, "Checkpoint not saved", reason)
        return request
    try:
        # The service runs the registered sync hooks before it captures.
        request["capture"] = _service().capture_checkpoint(
            state, CheckpointOrigin(page=origin_page, design_section=design_section),
        )
        # Recorded after capture: serializing may bind the session's first run
        # id, which is not a workspace replacement.
        request["generation"] = _generation(state)
    except DraftSyncError:
        logger.exception("Checkpoint draft synchronisation failed")
        _set_feedback(request, STATUS_BLOCKED, "Checkpoint not saved", "Your latest input could not be read. Your work is unchanged; try again.")
    except CheckpointBlockedError as exc:
        _set_feedback(request, STATUS_BLOCKED, "Checkpoint not saved", str(exc) or RUN_ACTIVE_REASON)
    except Exception:
        logger.exception("Checkpoint capture failed")
        _set_feedback(request, STATUS_BLOCKED, "Checkpoint not saved", "The current project could not be captured. Your work is unchanged.")
    return request


def retry_checkpoint(state: MutableMapping[str, Any]) -> bool:
    """Retry an uncertain write with the same request identity and capture."""
    request = current_request(state)
    if request is None or request.get("status") != STATUS_FAILED or request.get("capture") is None:
        return False
    request["status"] = STATUS_SAVING
    request["feedback"] = None
    return True


def success_message(receipt: Any) -> str:
    message = f"Checkpoint {int(receipt.sequence):03d} saved · {receipt.origin_page}"
    if bool(getattr(receipt, "includes_drafts", False)):
        message += " · Includes unfinished edits"
    return message


def process_request(state: MutableMapping[str, Any], *, surface: str) -> dict[str, Any] | None:
    """Consume this surface's saving request once (fragment body)."""
    request = current_request(state)
    if request is None or request.get("surface") != surface or request.get("status") != STATUS_SAVING:
        return request
    if request.get("capture") is None:
        _set_feedback(request, STATUS_BLOCKED, "Checkpoint not saved", "Nothing was captured. Your work is unchanged.")
        return request
    try:
        current = (state.get(ACTIVE_PROJECT_KEY), _generation(state))
    except Exception:
        current = None
    if current != (request["project_id"], request["generation"]):
        clear_checkpoint_ui_state(state)
        return None
    reason = consumption_blocked_reason(state, request["project_id"])
    if reason:
        _set_feedback(request, STATUS_BLOCKED, "Checkpoint not saved", reason)
        return request
    request["attempts"] = int(request.get("attempts", 0)) + 1
    try:
        receipt = _service().save_checkpoint(
            request["capture"], project_id=str(request["project_id"]),
            request_id=str(request["request_id"]),
        )
    except CheckpointCommittedRefreshError as exc:
        request["receipt"] = exc.receipt
        request["status"] = STATUS_COMMITTED
        request["feedback"] = {
            "title": f"Checkpoint {int(exc.receipt.sequence):03d} saved",
            "guidance": "The checkpoint list could not refresh. It appears the next time the project panel loads.",
        }
        return request
    except CheckpointBlockedError as exc:
        _set_feedback(request, STATUS_BLOCKED, "Checkpoint not saved", str(exc) or RUN_ACTIVE_REASON)
        return request
    except ArtifactValidationError:
        logger.exception("Checkpoint validation failed")
        _set_feedback(
            request, STATUS_BLOCKED, "Checkpoint not saved",
            "The checkpoint contains invalid settings. Review the configuration and save a new checkpoint. Your work is unchanged.",
        )
        return request
    except Exception:
        logger.exception("Checkpoint save failed")
        _set_feedback(
            request, STATUS_FAILED, "Checkpoint not saved",
            "The checkpoint could not be written. Your work is unchanged. Retry saves the same snapshot.",
        )
        return request
    request["receipt"] = receipt
    request["status"] = STATUS_COMMITTED
    request["feedback"] = None
    return request


def emit_success_once(request: dict[str, Any] | None) -> bool:
    """Toast a committed request exactly once; rerenders never replay it."""
    if request is None or request.get("status") != STATUS_COMMITTED or request.get("toasted"):
        return False
    request["toasted"] = True
    toast_success(success_message(request["receipt"]))
    return True


# ---------------------------------------------------------------------------
# Streamlit surface
# ---------------------------------------------------------------------------

def _mounted_fragment(key: str) -> str | None:
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    ctx = get_script_run_ctx()
    try:
        ctx.fragment_storage.resolve_target(key)
    except Exception:
        return None
    return key


def _panel_refresh_target(state: Any, surface: str) -> str | None:
    """The mounted project listing's fragment key on Layer view, when it is open."""
    if surface != SURFACE_PAGE or state.get(LAYOUT_VIEW_KEY, "Layer view") != "Layer view":
        return None
    from simulation_engine.interface_designs import project_workspace_view as panel

    if state.get("simulation_dashboard_layout") == "Preview":
        from simulation_engine.interface_designs import project_popup

        # Only mounted popup content is a target, never the retired expander.
        # A closed popup's listing re-checks its catalogue signature on the
        # next opening, so the new checkpoint appears without a refresh here.
        if not state.get(project_popup.OPEN_KEY):
            return None
        return _mounted_fragment(project_popup.CONTENT_KEY)
    if not bool(state.get(panel.EXPANDER_OPEN_KEY, False)):
        return None
    return _mounted_fragment(panel.PROJECT_PANEL_FRAGMENT_KEY)


def _on_click(surface: str, origin_page: str, design_section: Any) -> None:
    section = design_section() if callable(design_section) else design_section
    request_checkpoint(
        st.session_state, surface=surface, origin_page=origin_page,
        design_section=None if section is None else str(section),
    )
    targets = [FRAGMENT_KEYS[surface]]
    request = current_request(st.session_state)
    if request is not None and request.get("status") == STATUS_SAVING:
        # The open panel reruns after this fragment wrote the checkpoint.
        panel = _panel_refresh_target(st.session_state, surface)
        if panel is not None:
            targets.append(panel)
    # Explicit keyed rerun: a sibling callback's targeted rerun (e.g. an LLM
    # field committed in the same interaction) cannot starve this request.
    st.rerun(targets)


def _on_retry(surface: str) -> None:
    retrying = retry_checkpoint(st.session_state)
    targets = [FRAGMENT_KEYS[surface]]
    if retrying:
        panel = _panel_refresh_target(st.session_state, surface)
        if panel is not None:
            targets.append(panel)
    st.rerun(targets)


def _render_body(*, surface: str, origin_page: str, design_section: Any) -> None:
    state = st.session_state
    reconcile_request(state)
    request = current_request(state)
    if request is not None and request.get("surface") == surface and request.get("status") == STATUS_SAVING:
        with st.spinner("Saving checkpoint…", show_time=False):
            request = process_request(state, surface=surface)
    if request is not None and request.get("surface") == surface:
        emit_success_once(request)
    reason = render_blocked_reason(state)
    st.button(
        CHECKPOINT_BUTTON_LABEL,
        key=BUTTON_KEYS[surface],
        icon=":material/bookmark_add:",
        help=CHECKPOINT_TOOLTIP if reason is None else f"{CHECKPOINT_TOOLTIP} {reason}",
        disabled=reason is not None,
        on_click=_on_click,
        args=(surface, origin_page, design_section),
        width="content",
    )
    if request is None or request.get("surface") != surface or not request.get("feedback"):
        return
    feedback = request["feedback"]
    if request.get("status") == STATUS_COMMITTED:
        st.caption(f"{feedback['title']}. {feedback['guidance']}")
        return
    render_issue("error", feedback["title"], feedback["guidance"])
    if request.get("status") == STATUS_FAILED:
        st.button(
            "Retry checkpoint", key=RETRY_KEYS[surface],
            on_click=_on_retry, args=(surface,), width="content",
        )


@st.fragment(key=FRAGMENT_KEYS[SURFACE_PAGE])
def _page_action(origin_page: str) -> None:
    _render_body(surface=SURFACE_PAGE, origin_page=origin_page, design_section=None)


@st.fragment(key=FRAGMENT_KEYS[SURFACE_DESIGN_WINDOW])
def _design_window_action(design_section: Any) -> None:
    _render_body(
        surface=SURFACE_DESIGN_WINDOW, origin_page=ORIGIN_DESIGN_WINDOW,
        design_section=design_section,
    )


def render_checkpoint_action(
    *,
    origin_page: str,
    surface: str = SURFACE_PAGE,
    design_section: Any = None,
) -> None:
    """Mount the one Update checkpoint action for the active surface.

    ``design_section`` (Design window only) may be a value or a zero-argument
    callable resolved at click time, so section navigation inside the window
    never has to remount this fragment.
    """
    if surface == SURFACE_DESIGN_WINDOW:
        _design_window_action(design_section)
    elif surface == SURFACE_PAGE:
        _page_action(origin_page)
    else:
        raise ValueError(f"Unknown checkpoint surface: {surface!r}")


__all__ = [
    "BUTTON_KEYS", "FRAGMENT_KEYS", "RETRY_KEYS", "SURFACES", "SURFACE_DESIGN_WINDOW",
    "SURFACE_PAGE", "clear_checkpoint_ui_state", "consumption_blocked_reason",
    "current_request", "emit_success_once", "process_request", "reconcile_request",
    "register_draft_staging_callback", "render_blocked_reason",
    "render_checkpoint_action", "replay_interaction_staging_callbacks",
    "request_checkpoint", "retry_checkpoint", "success_message",
]
