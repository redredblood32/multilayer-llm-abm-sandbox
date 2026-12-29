"""Pure monotonic event projection into the canonical shared progress card."""
from pre_simulation.shared.run_progress_panel import MinorStep, RunProgressView

PHASES = ("memory", "decomposition", "answering", "saving")
LABELS = ("Prepare context", "Retrieve profile evidence", "Answer question", "Save answer")
ANSWER_PHASES = ("memory", "memory_summary", "decomposition", "answering", "saving")


def progress_position(snapshot):
    """Stage precedes question index: retrieval Q10 can advance to answering Q1."""
    snapshot = snapshot or {}
    stage, phase = snapshot.get("pipeline_stage"), snapshot.get("phase")
    index = snapshot.get("question_index", 0)
    if stage == "preparing" and phase in {"decomposition", "saving"}:
        return (0, snapshot.get("batch_index", 0), int(phase == "saving"))
    if stage == "retrieving" and phase in {"retrieval", "saving"}:
        return (1, index, int(phase == "saving"))
    if stage in {None, "answering"} and phase in ANSWER_PHASES:
        return (2, index, ANSWER_PHASES.index(phase))
    return (-1, -1, -1)


def accepts_progress(previous, event):
    if progress_position(event) == (-1, -1, -1):
        return False
    if not previous:
        return True
    old_generation = previous.get("retry_generation", 0)
    generation = event.get("retry_generation", 0)
    if generation != old_generation:
        # An unsaved preparation operation must rerun before its next save.
        # Only a new execution generation may reset semantic progress.
        return generation > old_generation
    return progress_position(event) >= progress_position(previous)


def reduce_progress(previous, event):
    previous = dict(previous or {})
    if not accepts_progress(previous, event):
        return previous
    if event.get("pipeline_stage"):
        return dict(event)
    return {"question_index": int(event.get("question_index", 0)), "phase": event["phase"]}


def agent_progress_view(agent_id, total, snapshot, previous=None):
    snapshot = snapshot or {"question_index": 0, "phase": "memory"}
    index, phase = snapshot["question_index"], snapshot["phase"]
    prefix = f"question.{index}"
    position = PHASES.index(phase)
    return RunProgressView(
        major_key=prefix, major_label=f"Agent {agent_id}",
        major_description=f"Answering question {index + 1} of {total}",
        minor_steps=tuple(MinorStep(f"{prefix}.{key}", label) for key, label in zip(PHASES, LABELS)),
        active_minor_key=f"{prefix}.{phase}",
        completed_minor_keys=tuple(f"{prefix}.{key}" for key in PHASES[:position]),
        detail=f"Question {index + 1}/{total}",
        transition="enter" if previous is None or previous.get("question_index") != index else "steady",
    )


def planning_progress_view():
    return RunProgressView(major_key="planning", major_label="Preparing survey",
        major_description="Create one shared plan for all selected agents.",
        minor_steps=(MinorStep("planning.validate", "Validate survey questions"),),
        active_minor_key="planning.validate", detail="All agents will use the same questions and options.")


def compact_agent_view(agent_id, total, record, snapshot, *, retry_queued=False, label=None):
    record, snapshot = record or {}, snapshot or {}
    status = record.get("status", "queued")
    index = max(0, min(snapshot.get("question_index", 0), max(0, total - 1)))
    phase = snapshot.get("phase", "memory")
    pipeline = snapshot.get("pipeline_stage")
    if pipeline:
        title = {"preparing": "Preparing questions", "retrieving": "Retrieving evidence",
                 "answering": "Answering questions"}.get(pipeline, "Preparing questions")
        if pipeline == "preparing":
            start = index + 1
            end = min(total, start + len(snapshot.get("question_ids", [])) - 1)
            detail = f"Batch {snapshot.get('batch_index', 0) + 1} of {snapshot.get('batch_count', 1)} · Questions {start}–{max(start, end)}"
        else:
            detail = f"Question {index + 1} of {total}"
            if pipeline == "answering":
                detail += " · " + {"memory": "Preparing context", "memory_summary": "Summarizing earlier answers",
                                   "answering": "Writing answer", "saving": "Saving answer"}.get(phase, "Preparing context")
        if phase == "saving" and pipeline != "answering":
            detail += " · Saving preparation"
        if status == "completed":
            title, detail = "Survey complete", f"{total} answers saved"
        elif retry_queued:
            detail = "Retry queued · Resume saved progress"
        elif status == "queued":
            detail = "Waiting to start"
        elif status == "cancelled":
            detail = "Cancelled · Saved progress retained"
        elif status == "failed":
            detail += " · " + ("Could not save · Retry" if phase == "saving" else "Stopped · Retry")
        state = {"completed": "success", "failed": "error", "cancelled": "cancelled",
                 "queued": "waiting", "running": "running"}[status]
        return RunProgressView(major_key=f"agent.{agent_id}.{pipeline}",
            major_label=f"Agent {label or agent_id} · {title}", major_description="", minor_steps=(),
            active_minor_key=None, detail=detail, state="waiting" if retry_queued else state, compact_header=True)
    detail = LABELS[PHASES.index(phase)] if phase in PHASES else "Prepare context"
    if status == "completed":
        index, detail = max(0, total - 1), "Completed"
    elif retry_queued:
        detail = "Retry queued"
    elif status == "queued":
        detail = "Waiting to start"
    elif status == "cancelled":
        detail = "Cancelled"
    state = {"completed": "success", "failed": "error", "cancelled": "cancelled",
             "queued": "waiting", "running": "running"}[status]
    return RunProgressView(major_key=f"agent.{agent_id}",
        major_label=f"Agent {label or agent_id} - question {index + 1 if total else 0} of {total}",
        major_description="", minor_steps=(), active_minor_key=None, detail=detail,
        state="waiting" if retry_queued else state, compact_header=True)
