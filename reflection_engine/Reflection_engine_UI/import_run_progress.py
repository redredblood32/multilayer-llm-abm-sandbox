"""Pure local-import progress adapter for the shared progress card."""
from __future__ import annotations

import time
from shared_ui.run_progress_panel import MinorStep, RunProgressView, render_run_progress

STAGES = ("copying", "indexing", "publishing")
COPY_STEPS = (MinorStep("copying.read", "Read source file"), MinorStep("copying.digest", "Check source identity"))
INDEX_STEPS = (MinorStep("indexing.validate", "Validate simulation records"), MinorStep("indexing.link", "Index answers and evidence"))
PUBLISH_STEPS = (MinorStep("publishing.freeze", "Freeze validated input"), MinorStep("publishing.save", "Save import reference"))
TASKS = {
    "copying": ("Copying simulation results", "Keep an auditable copy of the selected source.", COPY_STEPS),
    "indexing": ("Checking simulation results", "Check the records and prepare answers for analysis.", INDEX_STEPS),
    "publishing": ("Saving imported results", "Make the validated input available to the Reflection worker.", PUBLISH_STEPS),
}


def initial_snapshot():
    return {"phase": "copying", "state": "running", "detail": ""}


def advance(snapshot, event):
    result = dict(snapshot)
    phase = event.get("phase")
    if result["state"] != "running" or phase not in STAGES or STAGES.index(phase) < STAGES.index(result["phase"]):
        return result
    result["phase"] = phase
    if phase == "copying":
        count = max(int(event.get("bytes", 0)), int(result.get("copied_bytes", 0)))
        result.update(copied_bytes=count, detail=f"{count:,} bytes copied")
    elif phase == "indexing":
        count = max(int(event.get("records", 0)), int(result.get("indexed_records", 0)))
        result.update(indexed_records=count, detail=f"{count:,} records checked")
    else:
        result["detail"] = ""
    return result


def terminal(snapshot, *, state, description):
    if state not in ("success", "error", "cancelled"):
        raise ValueError("Invalid import outcome")
    return {**snapshot, "state": state, "description": description}


def build_view(snapshot, previous=None):
    phase, state = snapshot["phase"], snapshot["state"]
    label, description, steps = TASKS[phase]
    signature = (phase, state)
    if state == "success":
        label = "Simulation results imported"
    elif state == "error":
        label = "Import checked but could not be saved" if phase == "publishing" else "Simulation import stopped"
    elif state == "cancelled":
        label = "Simulation import cancelled"
    return RunProgressView(
        major_key=phase, major_label=label,
        major_description=snapshot.get("description", description),
        minor_steps=steps, active_minor_key=steps[0].key if state == "running" else None,
        completed_minor_keys=tuple(step.key for step in steps) if state == "success" else (),
        detail=snapshot.get("detail", ""), state=state,
        transition="steady" if (previous or {}).get("signature") == signature else "enter",
    ), {"signature": signature}


class ImportProgressPresenter:
    def __init__(self, host, *, clock=time.monotonic):
        self.host, self.clock, self.last_render = host, clock, float("-inf")
        self.previous = {}

    def render(self, snapshot, *, force=False):
        view, previous = build_view(snapshot, self.previous)
        now = self.clock()
        if force or previous != self.previous or now - self.last_render >= .2:
            render_run_progress(self.host, view)
            self.previous, self.last_render = previous, now
        return self.previous

