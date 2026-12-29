"""Reflection Engine adapter for the shared run-progress card."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import streamlit as st

from reflection_engine.Reflection_engine_main import reflection_progress as _backend_progress

from presim.pre_simulation.shared.run_progress_panel import (
    MinorStep,
    RunProgressView,
    render_run_progress,
)


DETAIL_THROTTLE_SECONDS = 0.20

_PHASES = {
    "preparing": {
        "label": "Preparing analysis",
        "description": "Check the uploaded results and identify the agent types to analyse.",
        "steps": (
            MinorStep("preparing.validate", "Check uploaded results"),
            MinorStep("preparing.agent_types", "Find agent types"),
            MinorStep("preparing.observations", "Prepare responses"),
        ),
    },
    "profiles": {
        "label": "Analysing responses",
        "description": "Responses are analysed separately for each agent type.",
        "steps": (
            MinorStep("profiles.decompose", "Extract response themes"),
            MinorStep("profiles.consolidate", "Group related themes"),
            MinorStep("profiles.freeze", "Finalise response profiles"),
            MinorStep("profiles.catalogues", "Prepare theme catalogue"),
        ),
    },
    "saving": {
        "label": "Saving analysis",
        "description": "Save the analysis so cohort setup can be continued later.",
        "steps": (
            MinorStep("saving.validate", "Check analysed responses"),
            MinorStep("saving.persist", "Save cohort setup"),
        ),
    },
}
_MAJOR_ORDER = {key: index for index, key in enumerate(_PHASES)}
_TERMINAL_STATES = {"waiting", "success", "error", "cancelled"}


class ReflectionRunProgressEventError(ValueError):
    """Raised when a caller supplies an unsupported structured progress event."""


def build_context(
    *,
    file_name: str,
    answer_count: int,
    cohort_count: int,
    provider: str,
    model: str,
    run_id: str = "",
    agent_type_count: int | None = None,
) -> dict[str, Any]:
    """Freeze the small set of user-facing facts needed by the card."""

    return {
        "file_name": str(file_name or "Uploaded JSON"),
        "answer_count": max(0, int(answer_count or 0)),
        "cohort_count": max(0, int(cohort_count or 0)),
        "agent_type_count": max(
            0,
            int(
                cohort_count
                if agent_type_count is None
                else agent_type_count
            ),
        ),
        "provider": str(provider or "Configured provider"),
        "model": str(model or "Configured model"),
        "run_id": str(run_id or ""),
    }


def initial_snapshot(context: dict[str, Any]) -> dict[str, Any]:
    """Create the first serializable progress snapshot."""

    return {
        "major_key": "preparing",
        "active_minor_key": "preparing.validate",
        "completed_minor_keys": [],
        "detail": (
            f"{int(context.get('answer_count', 0) or 0)} routed responses"
        ),
        "state": "running",
        "terminal_label": "",
        "terminal_description": "",
        "event_counts": {},
    }


def advance_snapshot(
    snapshot: dict[str, Any] | None,
    *,
    major_key: str,
    active_minor_key: str | None,
    detail: str = "",
    complete_major: bool = False,
) -> dict[str, Any]:
    """Advance without permitting semantic regression."""

    current = dict(snapshot or {})
    if str(current.get("state") or "running") in _TERMINAL_STATES:
        return current
    if major_key not in _MAJOR_ORDER:
        return current

    current_major = str(current.get("major_key") or "")
    if (
        current_major in _MAJOR_ORDER
        and _MAJOR_ORDER[major_key] < _MAJOR_ORDER[current_major]
    ):
        return current

    steps = tuple(_PHASES[major_key]["steps"])
    step_keys = [step.key for step in steps]
    if active_minor_key is not None and active_minor_key not in step_keys:
        return current

    same_major = current_major == major_key
    if same_major and current.get("active_minor_key") is None:
        return current

    completed = set(current.get("completed_minor_keys", []) if same_major else [])
    current_active = str(current.get("active_minor_key") or "")
    if same_major and current_active in step_keys and active_minor_key in step_keys:
        if step_keys.index(active_minor_key) < step_keys.index(current_active):
            return current

    if complete_major:
        completed.update(step_keys)
        next_active = None
    else:
        next_active = active_minor_key
        if active_minor_key in step_keys:
            completed.update(step_keys[: step_keys.index(active_minor_key)])
            completed.discard(active_minor_key)

    return {
        "major_key": major_key,
        "active_minor_key": next_active,
        "completed_minor_keys": [key for key in step_keys if key in completed],
        "detail": str(detail or current.get("detail") or ""),
        "state": "running",
        "terminal_label": "",
        "terminal_description": "",
        "event_counts": dict(current.get("event_counts") or {}),
    }


def terminal_snapshot(
    snapshot: dict[str, Any] | None,
    *,
    state: str,
    label: str,
    description: str,
) -> dict[str, Any]:
    """Create a terminal outcome without exposing an exception payload."""

    current = dict(snapshot or {})
    if state not in _TERMINAL_STATES:
        return current
    terminal = {
        "major_key": state,
        "active_minor_key": None,
        "completed_minor_keys": list(current.get("completed_minor_keys", []) or []),
        "detail": "",
        "state": state,
        "terminal_label": str(label),
        "terminal_description": str(description),
        "event_counts": dict(current.get("event_counts") or {}),
    }
    if current.get("major_key") in _PHASES:
        terminal.update(
            resume_major_key=current.get("major_key"),
            resume_minor_key=current.get("active_minor_key"),
            resume_detail=str(current.get("detail") or ""),
        )
    return terminal


def resume_snapshot(
    snapshot: dict[str, Any] | None,
    *,
    durable_phase: str = "",
) -> dict[str, Any]:
    """Restore a durable waiting/error snapshot to its last active task."""

    current = dict(snapshot or {})
    phase_position = {
        "preparing": ("preparing", "preparing.validate"),
        "decomposition": ("profiles", "profiles.decompose"),
        "consolidation": ("profiles", "profiles.consolidate"),
        "finalizing": ("saving", "saving.validate"),
        "publishing": ("saving", "saving.persist"),
    }.get(str(durable_phase or ""))
    major_key = str(
        current.get("resume_major_key") or current.get("major_key") or ""
    )
    if major_key not in _PHASES:
        major_key = phase_position[0] if phase_position else "preparing"
    steps = tuple(_PHASES[major_key]["steps"])
    valid_keys = {step.key for step in steps}
    active_minor_key = current.get("resume_minor_key")
    if active_minor_key not in valid_keys:
        active_minor_key = (
            phase_position[1]
            if phase_position and phase_position[0] == major_key
            else None
        )
    if active_minor_key not in valid_keys:
        completed = set(current.get("completed_minor_keys", []) or [])
        active_minor_key = next(
            (step.key for step in steps if step.key not in completed),
            steps[-1].key if steps else None,
        )
    return {
        "major_key": major_key,
        "active_minor_key": active_minor_key,
        "completed_minor_keys": list(current.get("completed_minor_keys", []) or []),
        "detail": str(current.get("resume_detail") or current.get("detail") or "Resuming saved work"),
        "state": "running",
        "terminal_label": "",
        "terminal_description": "",
        "event_counts": dict(current.get("event_counts") or {}),
    }


def waiting_snapshot(
    snapshot: dict[str, Any] | None,
    *,
    label: str,
    description: str,
) -> dict[str, Any]:
    """Show a resumable pause while retaining the active semantic position."""

    current = dict(snapshot or {})
    return {
        "major_key": "waiting",
        "active_minor_key": None,
        "completed_minor_keys": list(current.get("completed_minor_keys", []) or []),
        "detail": "",
        "state": "waiting",
        "terminal_label": str(label),
        "terminal_description": str(description),
        "event_counts": dict(current.get("event_counts") or {}),
        "resume_major_key": str(current.get("major_key") or "preparing"),
        "resume_minor_key": current.get("active_minor_key"),
        "resume_detail": str(current.get("detail") or ""),
    }


def reduce_pipeline_event(
    snapshot: dict[str, Any] | None,
    context: dict[str, Any],
    event: dict[str, Any] | None,
) -> dict[str, Any]:
    """Map one backend event into a safe, monotonic UI snapshot."""

    current = dict(snapshot or {})
    if str(current.get("state") or "running") in _TERMINAL_STATES:
        return current
    if not isinstance(event, dict):
        return current

    phase = str(event.get("phase") or "")
    step = str(event.get("step") or "")
    mapping = {
        ("preparing", "validate"): (
            "preparing",
            "preparing.validate",
            "uploaded results checked",
            "",
        ),
        ("preparing", "agent_types"): (
            "preparing",
            "preparing.agent_types",
            "agent types found",
            "agent_type_count",
        ),
        ("preparing", "observations"): (
            "preparing",
            "preparing.observations",
            "responses prepared",
            "answer_count",
        ),
        ("profiles", "decompose"): (
            "profiles",
            "profiles.decompose",
            "response themes extracted",
            "answer_count",
        ),
        ("profiles", "consolidate"): (
            "profiles",
            "profiles.consolidate",
            "related themes grouped",
            "agent_type_count",
        ),
        ("profiles", "freeze"): (
            "profiles",
            "profiles.freeze",
            "response profiles finalised",
            "answer_count",
        ),
        ("profiles", "catalogues"): (
            "profiles",
            "profiles.catalogues",
            "catalogues built",
            "agent_type_count",
        ),
        ("saving", "validate"): (
            "saving",
            "saving.validate",
            "analysed responses checked",
            "",
        ),
        ("saving", "persist"): (
            "saving",
            "saving.persist",
            "cohort setup saved",
            "",
        ),
    }
    event_key = (phase, step)
    if event_key not in mapping:
        raise ReflectionRunProgressEventError(
            f"Unsupported Reflection progress event: {phase!r}/{step!r}."
        )

    try:
        completed = int(event.get("completed", 0) or 0)
        fallback_total = (
            int(context.get(mapping[event_key][3], 0) or 0)
            if mapping[event_key][3]
            else 1
        )
        total = int(event.get("total", fallback_total) or fallback_total)
    except (TypeError, ValueError):
        return current
    if completed < 0 or total < 0 or (total and completed > total):
        return current

    counts = dict(current.get("event_counts") or {})
    count_key = f"{phase}.{step}"
    previous = dict(counts.get(count_key) or {})
    if "total" in previous and total != int(previous["total"]):
        return current
    if completed < int(previous.get("completed", -1) or 0):
        return current

    major_key, minor_key, noun, _context_total_key = mapping[event_key]
    detail = str(event.get("detail") or "")
    if not detail:
        detail = f"{completed}/{total} {noun}" if total else noun.capitalize()

    advanced = advance_snapshot(
        current,
        major_key=major_key,
        active_minor_key=minor_key,
        detail=detail,
    )
    if advanced == current:
        return current
    counts[count_key] = {"completed": completed, "total": total}
    advanced["event_counts"] = counts
    return advanced


# The durable backend owns projection semantics. These aliases retain the
# established UI import surface while keeping the worker free of Streamlit.
ReflectionRunProgressEventError = _backend_progress.ReflectionRunProgressEventError
advance_snapshot = _backend_progress.advance_snapshot
build_context = _backend_progress.build_context
initial_snapshot = _backend_progress.initial_snapshot
reduce_pipeline_event = _backend_progress.reduce_pipeline_event
resume_snapshot = _backend_progress.resume_snapshot
terminal_snapshot = _backend_progress.terminal_snapshot
waiting_snapshot = _backend_progress.waiting_snapshot


def build_view(
    snapshot: dict[str, Any] | None,
    previous_ui_state: dict[str, Any] | None,
) -> tuple[RunProgressView | None, dict[str, Any]]:
    """Derive the canonical shared view from serializable state."""

    snapshot = dict(snapshot or {})
    previous_ui_state = dict(previous_ui_state or {})
    if not snapshot:
        return None, {}

    state = str(snapshot.get("state") or "running")
    major_key = str(snapshot.get("major_key") or "preparing")
    if state in _TERMINAL_STATES:
        view = RunProgressView(
            major_key=major_key,
            major_label=str(snapshot.get("terminal_label") or "Reflection run"),
            major_description=str(snapshot.get("terminal_description") or ""),
            minor_steps=(),
            active_minor_key=None,
            detail="",
            state=state,
            transition=(
                "enter"
                if previous_ui_state.get("major_key") != major_key
                or previous_ui_state.get("state") != state
                else "steady"
            ),
        )
    else:
        definition = _PHASES.get(major_key)
        if definition is None:
            return None, {}
        steps = tuple(definition["steps"])
        valid_keys = {step.key for step in steps}
        view = RunProgressView(
            major_key=major_key,
            major_label=str(definition["label"]),
            major_description=str(definition["description"]),
            minor_steps=steps,
            active_minor_key=(
                str(snapshot.get("active_minor_key"))
                if snapshot.get("active_minor_key") in valid_keys
                else None
            ),
            detail=str(snapshot.get("detail") or ""),
            state="running",
            completed_minor_keys=tuple(
                step.key
                for step in steps
                if step.key in set(snapshot.get("completed_minor_keys", []) or [])
            ),
            transition=(
                "enter"
                if previous_ui_state.get("major_key") != major_key
                or previous_ui_state.get("state") != state
                else "steady"
            ),
        )

    ui_state = {
        "major_key": view.major_key,
        "active_minor_key": view.active_minor_key,
        "completed_minor_keys": list(view.completed_minor_keys),
        "state": view.state,
    }
    return view, ui_state


def _active_step_complete(snapshot: dict[str, Any]) -> bool:
    """Whether the active minor step's event counts have reached their total."""

    counts = dict(snapshot.get("event_counts") or {})
    active_counts = dict(
        counts.get(str(snapshot.get("active_minor_key") or "")) or {}
    )
    try:
        total = int(active_counts.get("total", 0) or 0)
        completed = int(active_counts.get("completed", 0) or 0)
    except (TypeError, ValueError):
        return False
    return total > 0 and completed >= total


@dataclass
class ReflectionRunProgressPresenter:
    """Per-page-run renderer with no process-global Streamlit state."""

    host: Any
    last_render_at: float = 0.0
    last_semantic_signature: tuple[Any, ...] | None = None

    def render(
        self,
        snapshot: dict[str, Any] | None,
        previous_ui_state: dict[str, Any] | None,
        *,
        force: bool = False,
    ) -> dict[str, Any]:
        """Render one serializable snapshot and return its UI state."""

        view, ui_state = build_view(snapshot, previous_ui_state)
        if view is None:
            render_run_progress(self.host, None)
            return {}

        semantic_signature = (
            view.major_key,
            view.active_minor_key,
            view.state,
            view.completed_minor_keys,
            _active_step_complete(dict(snapshot or {})),
        )
        now = time.monotonic()
        if (
            not force
            and semantic_signature == self.last_semantic_signature
            and now - self.last_render_at < DETAIL_THROTTLE_SECONDS
        ):
            return dict(previous_ui_state or {})

        render_run_progress(self.host, view)
        self.last_render_at = now
        self.last_semantic_signature = semantic_signature
        return ui_state


_SESSION_PRESENTER_KEY = "_reflection_run_progress_presenter"


def set_host(host: Any) -> None:
    """Create a presenter owned by the current Streamlit session."""

    st.session_state[_SESSION_PRESENTER_KEY] = ReflectionRunProgressPresenter(host)


def reset_render_tracking() -> None:
    """Reset only the current session's presenter."""

    presenter = st.session_state.get(_SESSION_PRESENTER_KEY)
    if isinstance(presenter, ReflectionRunProgressPresenter):
        presenter.last_render_at = 0.0
        presenter.last_semantic_signature = None


def refresh(*, force: bool = False) -> None:
    """Compatibility boundary backed by session-local presenter state."""

    presenter = st.session_state.get(_SESSION_PRESENTER_KEY)
    if not isinstance(presenter, ReflectionRunProgressPresenter):
        return
    st.session_state["reflection_run_progress_ui_state"] = presenter.render(
        st.session_state.get("reflection_run_progress_snapshot") or {},
        st.session_state.get("reflection_run_progress_ui_state") or {},
        force=force,
    )


def apply_event_best_effort(
    event: dict[str, Any],
    *,
    on_error: Callable[[Exception], None] | None = None,
) -> None:
    """Compatibility callback that never shares state across sessions."""

    try:
        current = dict(
            st.session_state.get("reflection_run_progress_snapshot") or {}
        )
        updated = reduce_pipeline_event(
            current,
            dict(st.session_state.get("reflection_run_progress_context") or {}),
            event,
        )
        if updated == current:
            return
        st.session_state["reflection_run_progress_snapshot"] = updated
        refresh()
    except Exception as error:
        if on_error is not None:
            on_error(error)


__all__ = [
    "DETAIL_THROTTLE_SECONDS",
    "ReflectionRunProgressPresenter",
    "advance_snapshot",
    "apply_event_best_effort",
    "build_context",
    "build_view",
    "initial_snapshot",
    "reduce_pipeline_event",
    "refresh",
    "reset_render_tracking",
    "resume_snapshot",
    "set_host",
    "terminal_snapshot",
    "waiting_snapshot",
]
