"""Pure progress adapter for the deterministic result export."""
from __future__ import annotations

from typing import Any
from presim.pre_simulation.shared.run_progress_panel import MinorStep, RunProgressView

STAGES = (
    ("Loading reflection", "preparing", "Load saved reflection"),
    ("Preparing tables", "preparing", "Join source data"),
    ("Saving tasks.xlsx", "saving", "Save tasks and guide"),
    ("Saving labels.xlsx", "saving", "Save labels and guide"),
    ("Saving profiles_pathways.xlsx", "saving", "Save profiles, pathways and guide"),
    ("Saving chart_data.xlsx", "saving", "Save chart data and guide"),
    ("Checking results", "publishing", "Check completed workbooks"),
    ("Publishing results", "publishing", "Publish result folder"),
)
INTERACTION_STAGE = ("Saving interactions.xlsx", "saving", "Save interactions and guide")
LABELS = {"preparing": ("Preparing results", "Read the saved reflection and match its source data."), "saving": ("Saving workbooks", "Write the analysis tables and their column guides."), "publishing": ("Finalising results", "Make the checked workbooks available in the selected folder.")}


def stages_for(include_interactions: bool = False) -> tuple[tuple[str, str, str], ...]:
    if not include_interactions:
        return STAGES
    return (*STAGES[:6], INTERACTION_STAGE, *STAGES[6:])


def advance(snapshot: dict[str, Any] | None, event: str, *, include_interactions: bool = False) -> dict[str, Any]:
    snapshot = dict(snapshot or {"position": -1, "state": "running"})
    if include_interactions or event == INTERACTION_STAGE[0]:
        snapshot["include_interactions"] = True
    if snapshot["state"] != "running":
        return snapshot
    active_stages = stages_for(bool(snapshot.get("include_interactions")))
    positions = {stage[0]: i for i, stage in enumerate(active_stages)}
    position = positions.get(event, -1)
    if position > snapshot["position"]:
        snapshot["position"] = position
    return snapshot


def terminal(snapshot: dict[str, Any], *, state: str, description: str, publication_error: bool = False) -> dict[str, Any]:
    labels = {"success": "Results saved", "error": "Results could not be saved" if publication_error else "Result export stopped", "cancelled": "Result export cancelled"}
    return {**snapshot, "state": state, "label": labels[state], "description": description}


def build_view(snapshot: dict[str, Any], previous: dict[str, Any] | None = None) -> tuple[RunProgressView, dict[str, Any]]:
    active_stages = stages_for(bool(snapshot.get("include_interactions")))
    position = min(max(0, int(snapshot["position"])), len(active_stages) - 1)
    _, major, _ = active_stages[position]
    state = snapshot["state"]
    signature = (major, state)
    transition = "steady" if (previous or {}).get("signature") == signature else "enter"
    label, description = LABELS[major]
    steps = tuple(MinorStep(str(i), title) for i, (_, group, title) in enumerate(active_stages) if group == major)
    view = RunProgressView(major_key=major, major_label=snapshot.get("label", label), major_description=snapshot.get("description", description), minor_steps=steps, active_minor_key=str(position) if state == "running" else None, completed_minor_keys=tuple(step.key for step in steps if int(step.key) < position), detail="", state=state, transition=transition)
    return view, {"signature": signature}
