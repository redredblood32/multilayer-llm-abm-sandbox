"""Canonical source-disposition classification shared by upload and measurement."""

from __future__ import annotations

from typing import Any, Mapping


def classify_reflection_source_statuses(
    source: Mapping[str, Any],
    execution: Mapping[str, Any],
) -> dict[str, int]:
    """Return counts for completed, failed, no-work, and unresolved tasks."""

    completed = 0
    failed = 0
    no_work = 0
    unresolved = 0
    no_work_statuses = {
        "no_work",
        "no-work",
        "not_routed",
        "not_applicable",
        "skipped_no_work",
    }
    unresolved_statuses = {
        "unresolved",
        "routing_unresolved",
        "route_failed",
        "unroutable",
    }
    for agent in execution.get("agents", []):
        if not isinstance(agent, Mapping):
            continue
        for decision in agent.get("decisions", []):
            if not isinstance(decision, Mapping):
                continue
            for task in decision.get("tasks", []):
                if not isinstance(task, Mapping):
                    continue
                status = str(task.get("status") or "").strip().casefold()
                if status == "completed":
                    completed += 1
                elif status == "failed":
                    failed += 1
                elif status in no_work_statuses:
                    no_work += 1
                elif status in unresolved_statuses or status:
                    unresolved += 1

    readiness = source.get("readiness")
    if isinstance(readiness, Mapping):
        failed = max(failed, int(readiness.get("failed_task_count", 0) or 0))
        unresolved += int(readiness.get("missing_envelope_count", 0) or 0)
        unresolved += int(readiness.get("rejected_envelope_count", 0) or 0)
        no_work = max(
            no_work,
            int(readiness.get("valid_no_work_route_count", 0) or 0),
        )

    for key in ("routing_records", "route_records", "routing_events"):
        rows = source.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            status = str(
                row.get("status") or row.get("disposition") or ""
            ).casefold()
            if status in no_work_statuses:
                no_work += 1
            elif status in unresolved_statuses:
                unresolved += 1
    return {
        "completed_task_count": completed,
        "failed_execution_count": failed,
        "valid_no_work_route_count": no_work,
        "unresolved_routing_count": unresolved,
    }


__all__ = ["classify_reflection_source_statuses"]
