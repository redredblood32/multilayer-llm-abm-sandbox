"""Independent project activity leases used only by destructive operations.

These leases intentionally do not participate in builder execution locking.
They let navigation, rename, and builder workers continue while preventing a
project directory from being moved during a live or unverifiable background
activity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from filelock import FileLock

from pre_simulation.shared.worker_runtime.atomic_io import (
    atomic_write_json,
    read_json_object,
)
from pre_simulation.shared.worker_runtime.models import WorkerIdentity
from pre_simulation.shared.worker_runtime.process_manager import worker_liveness


ACTIVITY_LEASE_SCHEMA = "pre_simulation_project_activity_lease.v1"
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


class ProjectActivityLeaseError(RuntimeError):
    pass


def _safe_kind(value: Any) -> str:
    text = str(value or "").strip()
    if not text or not all(
        character.isalnum() or character in {"-", "_"} for character in text
    ):
        raise ProjectActivityLeaseError("activity kind is invalid")
    return text


def _lease_dir(project_dir: str | Path) -> Path:
    return Path(project_dir).resolve() / ".activity_leases"


def activity_lease_path(project_dir: str | Path, kind: Any) -> Path:
    return _lease_dir(project_dir) / f"{_safe_kind(kind)}.json"


def _lock(project_dir: str | Path, kind: Any) -> FileLock:
    path = _lease_dir(project_dir) / "locks" / f"{_safe_kind(kind)}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(path), timeout=30)


def create_project_activity_lease(
    project_dir: str | Path,
    *,
    kind: str,
    project_id: str,
    operation_id: str,
    attempt_id: str,
    worker_instance_id: str,
    expected_module: str,
    run_dir: str | Path,
    created_at: str,
) -> None:
    target = activity_lease_path(project_dir, kind)
    with _lock(project_dir, kind):
        if target.is_file():
            current = read_json_object(target)
            if (
                current.get("operation_id") != operation_id
                or current.get("attempt_id") != attempt_id
            ):
                raise ProjectActivityLeaseError(
                    f"A {kind} activity lease already owns this project"
                )
            return
        atomic_write_json(
            target,
            {
                "schema_version": ACTIVITY_LEASE_SCHEMA,
                "kind": kind,
                "project_id": str(project_id),
                "operation_id": str(operation_id),
                "attempt_id": str(attempt_id),
                "worker_instance_id": str(worker_instance_id),
                "expected_module": str(expected_module),
                "run_dir": str(Path(run_dir).resolve()),
                "created_at": str(created_at),
                "updated_at": str(created_at),
                "worker_identity": None,
            },
        )


def attach_project_activity_worker(
    project_dir: str | Path,
    *,
    kind: str,
    operation_id: str,
    attempt_id: str,
    identity: Mapping[str, Any],
    updated_at: str,
) -> None:
    target = activity_lease_path(project_dir, kind)
    with _lock(project_dir, kind):
        lease = read_json_object(target)
        if (
            lease.get("operation_id") != str(operation_id)
            or lease.get("attempt_id") != str(attempt_id)
        ):
            raise ProjectActivityLeaseError("activity lease identity mismatch")
        lease["worker_identity"] = dict(identity)
        lease["updated_at"] = str(updated_at)
        atomic_write_json(target, lease)


def release_project_activity_lease(
    project_dir: str | Path,
    *,
    kind: str,
    operation_id: str,
    attempt_id: str,
) -> bool:
    """Release only after a terminal attempt or verified process death."""
    target = activity_lease_path(project_dir, kind)
    with _lock(project_dir, kind):
        if not target.is_file():
            return False
        lease = read_json_object(target)
        if (
            lease.get("operation_id") != str(operation_id)
            or lease.get("attempt_id") != str(attempt_id)
        ):
            return False
        if not _terminal_attempt(lease):
            raw_identity = lease.get("worker_identity")
            if not isinstance(raw_identity, Mapping):
                return False
            try:
                identity = WorkerIdentity(
                    run_id=str(raw_identity.get("attempt_id") or ""),
                    worker_instance_id=str(
                        raw_identity.get("worker_instance_id") or ""
                    ),
                    pid=int(raw_identity.get("pid")),
                    process_create_time=float(
                        raw_identity.get("process_create_time")
                    ),
                    host_boot_time=float(raw_identity.get("host_boot_time")),
                )
                liveness = worker_liveness(
                    identity,
                    expected_module=str(lease.get("expected_module") or ""),
                    run_dir=str(lease.get("run_dir") or ""),
                )
            except (TypeError, ValueError):
                return False
            if liveness.status != "dead":
                return False
        target.unlink()
        return True


def _terminal_attempt(lease: Mapping[str, Any]) -> bool:
    try:
        state = read_json_object(Path(str(lease["run_dir"])) / "state.json")
    except (KeyError, FileNotFoundError, OSError, ValueError):
        return False
    return (
        state.get("attempt_id") == lease.get("attempt_id")
        and state.get("operation_id") == lease.get("operation_id")
        and (state.get("status") in TERMINAL_STATUSES or (
            lease.get("kind") == "pathway_survey"
            and state.get("schema_version") == "pathway_survey_state.v2"
            and state.get("status") == "awaiting_review"
            and state.get("phase") == "review"
            and bool(state.get("plan_fingerprint"))
        ))
    )


def blocking_project_activity_leases(
    project_dir: str | Path,
) -> list[dict[str, str]]:
    """Return live/unknown leases and clear only terminal or verified-dead ones."""
    directory = _lease_dir(project_dir)
    if not directory.is_dir():
        return []
    blockers: list[dict[str, str]] = []
    for target in sorted(directory.glob("*.json")):
        kind = target.stem
        with _lock(project_dir, kind):
            try:
                lease = read_json_object(target)
            except (FileNotFoundError, OSError, ValueError):
                blockers.append({"kind": kind, "reason": "lease_unreadable"})
                continue
            if lease.get("schema_version") != ACTIVITY_LEASE_SCHEMA:
                blockers.append({"kind": kind, "reason": "lease_schema_unknown"})
                continue
            if _terminal_attempt(lease):
                target.unlink(missing_ok=True)
                continue
            raw_identity = lease.get("worker_identity")
            if not isinstance(raw_identity, Mapping):
                blockers.append(
                    {"kind": kind, "reason": "worker_identity_unknown"}
                )
                continue
            try:
                identity = WorkerIdentity(
                    run_id=str(raw_identity.get("attempt_id") or ""),
                    worker_instance_id=str(
                        raw_identity.get("worker_instance_id") or ""
                    ),
                    pid=int(raw_identity.get("pid")),
                    process_create_time=float(
                        raw_identity.get("process_create_time")
                    ),
                    host_boot_time=float(raw_identity.get("host_boot_time")),
                )
                liveness = worker_liveness(
                    identity,
                    expected_module=str(lease.get("expected_module") or ""),
                    run_dir=str(lease.get("run_dir") or ""),
                )
            except (TypeError, ValueError):
                blockers.append({"kind": kind, "reason": "identity_invalid"})
                continue
            if liveness.status == "dead":
                target.unlink(missing_ok=True)
                continue
            blockers.append({"kind": kind, "reason": liveness.reason})
    return blockers


__all__ = [
    "ACTIVITY_LEASE_SCHEMA",
    "ProjectActivityLeaseError",
    "activity_lease_path",
    "attach_project_activity_worker",
    "blocking_project_activity_leases",
    "create_project_activity_lease",
    "release_project_activity_lease",
]
