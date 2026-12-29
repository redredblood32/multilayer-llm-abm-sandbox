"""Present saved decision-rule worker progress in the shared live card."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from shared_ui.run_progress_panel import MinorStep, RunProgressView


_PHASES = {
    "preparing": (
        "Preparing decision rules",
        "Check the results against the saved cohort design.",
        (
            MinorStep("preparing.check", "Check simulation results"),
            MinorStep("preparing.groups", "Prepare cohorts"),
        ),
    ),
    "analysing": (
        "Fitting decision rules",
        "Fit and test a rule for each eligible menu.",
        (
            MinorStep("analysing.groups", "Fit eligible menus"),
            MinorStep("analysing.finish", "Finish menu checks"),
        ),
    ),
    "finalizing": (
        "Checking findings across menus",
        "Correct for testing many menus at once.",
        (MinorStep("finalizing.verdicts", "Apply multiple-test correction"),),
    ),
    "publishing": (
        "Saving decision rules",
        "Save rule cards and decision functions for review.",
        (MinorStep("publishing.save", "Save rule cards"),),
    ),
}
# Older fixed-control jobs analysed one decision group per card.
_LEGACY = {
    "analysing": ("Fit and test a rule for each eligible decision group.",
                  (MinorStep("analysing.groups", "Fit decision groups"),
                   MinorStep("analysing.finish", "Finish group checks"))),
    "finalizing": ("Correct for testing many decision groups at once.", None),
}
_RESUME = "Resume rule generation to continue."  # matches the landing-page button


def _count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result >= 0 else None


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _unit(progress: Mapping[str, Any]) -> str:
    return "menu" if progress.get("unit") == "menu card" else "decision group"


def _operation(progress: Mapping[str, Any]) -> str:
    """Translate the worker's internal step into one plain phrase, with movement for long steps."""
    operation = str(progress.get("operation") or "")
    if operation.startswith("fit "):
        return "Fitting models"
    if operation.endswith(" shuffles"):
        name = "Permutation test"
    elif operation.endswith(" bootstrap"):
        name = "Bootstrap interval"
    else:
        return ""
    done, total = _count(progress.get("completed")), _count(progress.get("total"))
    return f"{name} {min(done, total):,}/{total:,}" if done is not None and total else name


def _summary(progress: Mapping[str, Any]) -> str | None:
    """Fitted and too-few-per-choice totals once every menu has been visited."""
    total, fits = _count(progress.get("cohorts_total")), _count(progress.get("fits_total"))
    if total is None:
        return None
    unit = _unit(progress)
    if fits is None or fits > total:
        return f"{_plural(total, unit)} checked"
    return f"{_plural(fits, unit)} fitted · {total - fits:,} too few per choice"


def _position(progress: Mapping[str, Any]) -> str:
    """Which menu is running, what it is, and what it is doing."""
    done, total = _count(progress.get("cohorts_completed")), _count(progress.get("cohorts_total"))
    if done is None or total is None:
        return ""
    if done >= total:
        return _summary(progress) or ""
    head = f"{_unit(progress).capitalize()} {done + 1}/{total}"
    label = progress.get("menu_label")
    if isinstance(label, str) and label:
        head += ": " + label
    status = progress.get("menu_status")
    if status == "counts only":
        return head + " · Too few per choice"
    if status == "unavailable":
        return head + " · Not fitted"
    operation = _operation(progress)
    return head + (" · " + operation if operation else "")


def build_rules_progress_view(
    status: Mapping[str, Any], previous_signature: tuple[str, str] | None = None,
) -> tuple[RunProgressView, tuple[str, str]]:
    """Project one durable worker status without carrying counts across attempts."""

    worker_state = str(status.get("status") or "starting")
    progress = status.get("progress") or {}
    if not isinstance(progress, Mapping):
        progress = {}
    phase = str(progress.get("phase") or "preparing")
    if phase not in _PHASES:
        phase = "preparing"
    label, description, steps = _PHASES[phase]
    if progress.get("unit") != "menu card" and phase in _LEGACY:
        description, steps = _LEGACY[phase][0], _LEGACY[phase][1] or steps
        if phase == "finalizing":
            label = "Checking findings across decision groups"
    active = steps[0].key
    completed: tuple[str, ...] = ()
    detail = ""
    state = "running"

    if phase == "preparing":
        if progress.get("phase") == "preparing":
            active = steps[1].key
            completed = (steps[0].key,)
    elif phase == "analysing":
        detail = _position(progress)
        done = _count(progress.get("cohorts_completed"))
        total = _count(progress.get("cohorts_total"))
        if total is not None and done is not None and done >= total:
            active = steps[1].key
            completed = (steps[0].key,)
    else:
        detail = _summary(progress) or ""

    if worker_state == "cancelling":
        label = "Stopping decision rules"
        detail = f"Stopping after the current {_unit(progress)}."
    elif worker_state == "completed":
        state = "success"
        label = "Decision rules ready"
        summary = _summary(progress)
        description = (f"{summary}. Open decision rules to review them." if summary
                       else "The results are saved. Open decision rules to review them.")
    elif worker_state in {"failed", "interrupted", "orphaned"}:
        state = "error"
        label = "Decision rules paused" if worker_state == "interrupted" else "Decision rules stopped"
        description = (
            "This saved job is no longer available. Start a new analysis."
            if worker_state == "orphaned"
            else "Saved progress is kept. " + _RESUME
        )
    elif worker_state == "cancelled":
        state = "cancelled"
        label = "Decision rules cancelled"
        description = "Nothing was published. " + _RESUME

    major_key = (
        "cancelling" if worker_state == "cancelling"
        else phase if state == "running" else worker_state
    )
    signature = (major_key, state)
    view = RunProgressView(
        major_key=major_key,
        major_label=label,
        major_description=description,
        minor_steps=steps,
        active_minor_key=active if state == "running" else None,
        completed_minor_keys=completed,
        detail=detail,
        state=state,
        transition="steady" if previous_signature == signature else "enter",
    )
    return view, signature
