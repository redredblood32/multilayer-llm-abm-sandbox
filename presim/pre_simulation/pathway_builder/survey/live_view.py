"""Pure stable-slot and preview-cache helpers; no worker or Streamlit access."""
import json

ROLE_LABELS = {"planner": "Shared planner", "decomposition": "Decomposition",
               "responder": "Responder", "memory_summary": "Memory summary"}


def assign_slots(previous, active_ids):
    active = list(dict.fromkeys(active_ids))
    slots = [aid if aid in active else None for aid in previous or []]
    for aid in active:
        if aid not in slots:
            if None in slots:
                slots[slots.index(None)] = aid
            else:
                slots.append(aid)
    while slots and slots[-1] is None:
        slots.pop()
    return slots


def merge_preview(previous, read, *, live=True, planner=False, deterministic=False, label=None):
    previous = previous or {}
    read = read or {}
    snapshot = read.get("snapshot")
    same_stream = snapshot is not None and (snapshot.get("attempt_id"), snapshot.get("retry_generation", 0)) == (
        previous.get("attempt_id"), previous.get("retry_generation", 0))
    if snapshot is None or (same_stream and snapshot.get("revision", -1) < previous.get("revision", -1)):
        snapshot = previous
    result = {**snapshot, "live": live, "unavailable": bool(read.get("unavailable")),
              "preview_notice": "Preview text has not necessarily passed answer validation.",
              "title": "Shared planning log " if planner else "Live model output ",
              "aria_label": "Shared survey planning responses" if planner else "Agent survey responses"}
    entries = []
    for original in snapshot.get("entries", []):
        entry = dict(original)
        if not planner and entry.get("question_ids"):
            identity = (f"Agent {label or entry['agent_id']} · Batch {entry.get('batch_index', 0) + 1}"
                        f"/{entry.get('batch_count', 1)} · " + ", ".join(entry["question_ids"]))
        else:
            identity = "Survey" if planner else f"Agent {label or entry['agent_id']} · {entry.get('question_id') or 'Context'}"
        entry["label"] = f"{identity} · {ROLE_LABELS.get(entry.get('role'), 'Model')} · call {entry.get('call_number', 1)}"
        entries.append(entry)
    result["entries"] = entries
    if deterministic:
        result["empty_message"] = "Questions are parsed directly; no model-generated planning text is needed."
    return result


def progress_signature(snapshot, *, planning=False):
    return json.dumps({"planning": planning, **(snapshot or {})}, sort_keys=True)


def effective_status(record, state, agent_id):
    status = (record or {}).get("status", "queued")
    if state["status"] not in {"completed", "failed", "cancelled"}:
        targets = state.get("target_agent_ids")
        if (record and record.get("attempt_id") != state["attempt_id"] and status != "completed"
                and (targets is None or str(agent_id) in targets)):
            return "queued"
    elif state["status"] in {"failed", "cancelled"} and status not in {"completed", "failed", "cancelled"}:
        return state["status"]
    return status


def retry_pending(state, agent_id, record):
    return any(c["agent_id"] == str(agent_id) and c["status"] in {"accepted", "scheduled"}
               and c["expected_revision"] == (record or {}).get("revision")
               for c in state.get("retry_commands", {}).values())
