"""Streamlit-free progress projection for durable Reflection executions."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


PHASE_DEFINITIONS: dict[str, dict[str, Any]] = {
    "preparing": {
        "label": "Preparing analysis",
        "description": "Check the uploaded results and identify the agent types to analyse.",
        "steps": (
            ("preparing.validate", "Check uploaded results"),
            ("preparing.agent_types", "Find agent types"),
            ("preparing.observations", "Prepare responses"),
        ),
    },
    "profiles": {
        "label": "Analysing responses",
        "description": "Responses are analysed separately for each agent type.",
        "steps": (
            ("profiles.decompose", "Extract response themes"),
            ("profiles.consolidate", "Group related themes"),
            ("profiles.freeze", "Finalise response profiles"),
            ("profiles.catalogues", "Prepare theme catalogue"),
        ),
    },
    "saving": {
        "label": "Saving analysis",
        "description": "Save the analysis so cohort setup can be continued later.",
        "steps": (
            ("saving.validate", "Check analysed responses"),
            ("saving.persist", "Save cohort setup"),
        ),
    },
}
MAJOR_ORDER = {key: index for index, key in enumerate(PHASE_DEFINITIONS)}
TERMINAL_STATES = frozenset({"waiting", "success", "error", "cancelled"})


class ReflectionRunProgressEventError(ValueError):
    """Raised when the pipeline emits an unsupported progress event."""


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
    return {
        "file_name": str(file_name or "Uploaded JSON"),
        "answer_count": max(0, int(answer_count or 0)),
        "cohort_count": max(0, int(cohort_count or 0)),
        "agent_type_count": max(
            0,
            int(cohort_count if agent_type_count is None else agent_type_count),
        ),
        "provider": str(provider or "Configured provider"),
        "model": str(model or "Configured model"),
        "run_id": str(run_id or ""),
    }


def initial_snapshot(context: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "major_key": "preparing",
        "active_minor_key": "preparing.validate",
        "completed_minor_keys": [],
        "detail": f"{int(context.get('answer_count', 0) or 0)} routed responses",
        "state": "running",
        "terminal_label": "",
        "terminal_description": "",
        "event_counts": {},
    }


def advance_snapshot(
    snapshot: Mapping[str, Any] | None,
    *,
    major_key: str,
    active_minor_key: str | None,
    detail: str = "",
    complete_major: bool = False,
) -> dict[str, Any]:
    current = deepcopy(dict(snapshot or {}))
    if str(current.get("state") or "running") in TERMINAL_STATES:
        return current
    if major_key not in MAJOR_ORDER:
        return current
    current_major = str(current.get("major_key") or "")
    if current_major in MAJOR_ORDER and MAJOR_ORDER[major_key] < MAJOR_ORDER[current_major]:
        return current
    step_keys = [row[0] for row in PHASE_DEFINITIONS[major_key]["steps"]]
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
        **({"grouping": dict(current["grouping"])} if current.get("grouping") else {}),
        "event_counts": deepcopy(dict(current.get("event_counts") or {})),
    }


def terminal_snapshot(
    snapshot: Mapping[str, Any] | None,
    *,
    state: str,
    label: str,
    description: str,
) -> dict[str, Any]:
    current = deepcopy(dict(snapshot or {}))
    if state not in TERMINAL_STATES:
        return current
    terminal = {
        "major_key": state,
        "active_minor_key": None,
        "completed_minor_keys": list(current.get("completed_minor_keys", []) or []),
        "detail": "",
        "state": state,
        "terminal_label": str(label),
        "terminal_description": str(description),
        **({"grouping": dict(current["grouping"])} if current.get("grouping") else {}),
        "event_counts": deepcopy(dict(current.get("event_counts") or {})),
    }
    if current.get("major_key") in PHASE_DEFINITIONS:
        terminal.update(
            resume_major_key=current.get("major_key"),
            resume_minor_key=current.get("active_minor_key"),
            resume_detail=str(current.get("detail") or ""),
        )
    return terminal


def resume_snapshot(
    snapshot: Mapping[str, Any] | None,
    *,
    durable_phase: str = "",
) -> dict[str, Any]:
    current = deepcopy(dict(snapshot or {}))
    phase_position = {
        "preparing": ("preparing", "preparing.validate"),
        "decomposition": ("profiles", "profiles.decompose"),
        "consolidation": ("profiles", "profiles.consolidate"),
        "finalizing": ("saving", "saving.validate"),
        "publishing": ("saving", "saving.persist"),
    }.get(str(durable_phase or ""))
    major_key = str(current.get("resume_major_key") or current.get("major_key") or "")
    if major_key not in PHASE_DEFINITIONS:
        major_key = phase_position[0] if phase_position else "preparing"
    step_keys = [row[0] for row in PHASE_DEFINITIONS[major_key]["steps"]]
    active_minor_key = current.get("resume_minor_key")
    if active_minor_key not in step_keys:
        active_minor_key = (
            phase_position[1]
            if phase_position and phase_position[0] == major_key
            else None
        )
    if active_minor_key not in step_keys:
        completed = set(current.get("completed_minor_keys", []) or [])
        active_minor_key = next(
            (key for key in step_keys if key not in completed),
            step_keys[-1] if step_keys else None,
        )
    return {
        "major_key": major_key,
        "active_minor_key": active_minor_key,
        "completed_minor_keys": list(current.get("completed_minor_keys", []) or []),
        "detail": str(current.get("resume_detail") or current.get("detail") or "Resuming saved work"),
        "state": "running",
        "terminal_label": "",
        "terminal_description": "",
        **({"grouping": dict(current["grouping"])} if current.get("grouping") else {}),
        "event_counts": deepcopy(dict(current.get("event_counts") or {})),
    }


def waiting_snapshot(
    snapshot: Mapping[str, Any] | None,
    *,
    label: str,
    description: str,
) -> dict[str, Any]:
    current = deepcopy(dict(snapshot or {}))
    return {
        "major_key": "waiting",
        "active_minor_key": None,
        "completed_minor_keys": list(current.get("completed_minor_keys", []) or []),
        "detail": "",
        "state": "waiting",
        "terminal_label": str(label),
        "terminal_description": str(description),
        **({"grouping": dict(current["grouping"])} if current.get("grouping") else {}),
        "event_counts": deepcopy(dict(current.get("event_counts") or {})),
        "resume_major_key": str(current.get("major_key") or "preparing"),
        "resume_minor_key": current.get("active_minor_key"),
        "resume_detail": str(current.get("detail") or ""),
    }


def grouping_detail(grouped, types, grouping=None):
    parts = [f"{grouped}/{types} agent types grouped"]
    if grouping:
        parts.append(grouping["agent_type"])
        activity = grouping["activity"]
        if activity in {"preparing", "profiles"}:
            parts.append("Preparing themes" if activity == "preparing" else "Finalising response profiles")
        else:
            parts.append(f"Pass {grouping['level']}")
            done, total = grouping["completed"], grouping.get("total")
            count = f"{done}/{total}" if total is not None else str(done)
            unit = "embedding batch" if activity == "embedding" else "batch"
            parts.append(f"{count} {unit}{'es' if (total or done) != 1 else ''} complete")
    return " · ".join(parts)


def _grouping_position(grouping):
    activity = grouping["activity"]
    return (activity == "profiles", grouping["level"],
            {"preparing": 0, "embedding": 1, "grouping": 2, "profiles": 3}[activity],
            grouping["completed"])


def reduce_pipeline_event(
    snapshot: Mapping[str, Any] | None,
    context: Mapping[str, Any],
    event: Mapping[str, Any] | None,
) -> dict[str, Any]:
    current = deepcopy(dict(snapshot or {}))
    if str(current.get("state") or "running") in TERMINAL_STATES:
        return current
    if not isinstance(event, Mapping):
        return current
    phase = str(event.get("phase") or "")
    step = str(event.get("step") or "")
    mapping = {
        ("preparing", "validate"): ("preparing", "preparing.validate", "uploaded results checked", ""),
        ("preparing", "agent_types"): ("preparing", "preparing.agent_types", "agent types found", "agent_type_count"),
        ("preparing", "observations"): ("preparing", "preparing.observations", "responses prepared", "answer_count"),
        ("profiles", "decompose"): ("profiles", "profiles.decompose", "response themes extracted", "answer_count"),
        ("profiles", "consolidate"): ("profiles", "profiles.consolidate", "related themes grouped", "agent_type_count"),
        ("profiles", "freeze"): ("profiles", "profiles.freeze", "response profiles finalised", "answer_count"),
        ("profiles", "catalogues"): ("profiles", "profiles.catalogues", "catalogues built", "agent_type_count"),
        ("saving", "validate"): ("saving", "saving.validate", "analysed responses checked", ""),
        ("saving", "persist"): ("saving", "saving.persist", "cohort setup saved", ""),
    }
    event_key = (phase, step)
    if event_key not in mapping:
        raise ReflectionRunProgressEventError(
            f"Unsupported Reflection progress event: {phase!r}/{step!r}."
        )
    major_key, minor_key, noun, context_total_key = mapping[event_key]
    try:
        completed = int(event.get("completed", 0) or 0)
        fallback_total = int(context.get(context_total_key, 0) or 0) if context_total_key else 1
        total = int(event.get("total", fallback_total) or fallback_total)
    except (TypeError, ValueError):
        return current
    if completed < 0 or total < 0 or (total and completed > total):
        return current
    counts = deepcopy(dict(current.get("event_counts") or {}))
    count_key = f"{phase}.{step}"
    previous = dict(counts.get(count_key) or {})
    if "total" in previous and total != int(previous["total"]):
        return current
    if completed < int(previous.get("completed", -1) or 0):
        return current
    detail = str(event.get("detail") or "") or (
        f"{completed}/{total} {noun}" if total else noun.capitalize()
    )
    grouping = event.get("grouping")
    if grouping is not None and minor_key == "profiles.consolidate":
        previous_group = current.get("grouping")
        if previous_group and completed == previous.get("completed"):
            if (previous_group["agent_type_id"] != grouping["agent_type_id"]
                    or _grouping_position(grouping) < _grouping_position(previous_group)):
                return current
        detail = grouping_detail(completed, total, grouping)
    advanced = advance_snapshot(
        current,
        major_key=major_key,
        active_minor_key=minor_key,
        detail=detail,
    )
    if advanced.get("active_minor_key") != minor_key:
        return current
    counts[count_key] = {"completed": completed, "total": total}
    advanced.pop("grouping", None)
    if grouping is not None and minor_key == "profiles.consolidate":
        advanced["grouping"] = dict(grouping)
    advanced["event_counts"] = counts
    return advanced


def live_worker_snapshot(snapshot, durable_counts, context, *, checkpoint_progress=None):
    """Present committed totals, including workers launched before count-aware copy."""
    view = dict(snapshot or {})
    if view.get("state") != "running":
        return view
    step = view.get("active_minor_key")
    if step not in {"profiles.decompose", "profiles.consolidate"}:
        return view
    responses = durable_counts.get("decomposition_completed", 0)
    total = durable_counts.get("decomposition_total", 0)
    grouped = durable_counts.get("consolidation_completed", 0)
    types = durable_counts.get("consolidation_total") or context.get("agent_type_count", 0)
    if step == "profiles.decompose" and total and responses == total and types:
        view = advance_snapshot(view, major_key="profiles", active_minor_key="profiles.consolidate")
        step = view["active_minor_key"]
    if step == "profiles.consolidate" and types:
        grouping = view.get("grouping")
        if checkpoint_progress:
            saved, active = checkpoint_progress
            if saved > grouped:
                grouping = None
            if saved >= grouped:
                grouped = saved
                if active and (not grouping or (
                    active["agent_type_id"] == grouping["agent_type_id"]
                    and _grouping_position(active) > _grouping_position(grouping)
                )):
                    grouping = active
        view["detail"] = grouping_detail(grouped, types, grouping)
    elif total and "evidence steps" not in view.get("detail", ""):
        view["detail"] = f"{responses}/{total} responses analysed"
    return view


__all__ = [
    "MAJOR_ORDER",
    "PHASE_DEFINITIONS",
    "TERMINAL_STATES",
    "ReflectionRunProgressEventError",
    "advance_snapshot",
    "build_context",
    "initial_snapshot",
    "reduce_pipeline_event",
    "resume_snapshot",
    "terminal_snapshot",
    "waiting_snapshot",
]
