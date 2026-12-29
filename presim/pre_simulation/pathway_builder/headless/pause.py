"""Send a verified pause request to the worker that owns the attempt."""

from __future__ import annotations

import psutil

from pre_simulation.pathway_builder.orchestration.pathway_order_scheduler import (
    PathwayOrderBatchStore, current_order_runtime,
)
from pre_simulation.shared.project_manager import PreSimulationProjectStore
from pre_simulation.shared.project_manager.pathway_adapter import UnifiedPathwayProjectStore
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, read_json_object

from .models import PathwayRunState
from .process_manager import pathway_worker_liveness, signal_pathway_worker
from .run_store import PathwayRunStore, utc_now_iso
from .runner import attempt_is_resumable


class PauseWorkerExited(RuntimeError):
    """Verified death during delivery; reconcile outside the control lock."""


def _owns_worker(project_store: PreSimulationProjectStore, store: PathwayRunStore,
                 state: PathwayRunState) -> bool:
    identity = state.worker_identity
    if identity is None:
        return False
    lock = project_store.load_project(state.project_id).execution_lock or {}
    active = read_json_object(store.run_dir.parent.parent / "active_run.json")
    return (
        active.get("project_id") == state.project_id
        and active.get("attempt_id") == identity.attempt_id == state.attempt_id
        and active.get("worker_instance_id") == identity.worker_instance_id == state.worker_instance_id
        and active.get("pathway_batch_id") == state.pathway_batch_id
        and lock.get("subsystem") == "pathway_builder"
        and lock.get("owner") == "headless"
        and lock.get("run_id") == state.attempt_id
        and lock.get("worker_instance_id") == state.worker_instance_id
        and lock.get("pid") == identity.pid
        and lock.get("process_create_time") == identity.process_create_time
        and lock.get("host_boot_time") == identity.host_boot_time
    )


def _matches_request(marker: dict, state: PathwayRunState) -> bool:
    return (
        state.worker_identity is not None
        and marker.get("command") == "pause"
        and marker.get("project_id") == state.project_id
        and marker.get("attempt_id") == state.attempt_id
        and marker.get("worker_instance_id") == state.worker_instance_id
        and marker.get("worker_identity") == state.worker_identity.to_dict()
        and marker.get("delivery") in {"requested", "sent", "failed"}
    )


def submit_pause(project_store: PreSimulationProjectStore, store: PathwayRunStore,
                 project_id: str, attempt_id: str) -> None:
    """Serialize delivery with cancel, confirmation and worker state transitions."""
    with store.control_lock():
        state = store.read_state()
        identity = state.worker_identity
        if state.project_id != project_id or state.attempt_id != attempt_id:
            raise RuntimeError("Pathway pause attempt identity mismatch")
        if state.status not in {"running", "waiting"} or state.phase == "initializing":
            raise RuntimeError("Only a running Pathway order or publication can be paused")
        if identity is None or not _owns_worker(project_store, store, state):
            raise RuntimeError("This attempt does not own the current Pathway worker")
        pending = state.pending_confirmation or {}
        if state.cancellation_requested or store.cancel_path.exists():
            raise RuntimeError("Cancellation already requested")
        if pending and store.confirmation_submitted(pending["confirmation_id"]):
            raise RuntimeError("Confirmation already submitted")
        marker = read_json_object(store.pause_path) if store.pause_path.exists() else None
        if marker is not None and not _matches_request(marker, state):
            raise RuntimeError("Stored pause request does not match this worker")
        if marker and marker.get("delivery") == "sent":
            return
        verified = pathway_worker_liveness(identity, run_dir=store.run_dir)
        if verified.status == "dead":
            raise PauseWorkerExited(f"Pathway worker exited: {verified.reason}")
        if verified.status != "alive":
            raise RuntimeError(f"Cannot verify Pathway worker: {verified.reason}")
        if marker is None:
            marker = {
                "command": "pause",
                "project_id": project_id,
                "attempt_id": attempt_id,
                "worker_instance_id": state.worker_instance_id,
                "worker_identity": identity.to_dict(),
                "created_at": utc_now_iso(),
                "phase": state.phase,
                "committed_sequence": state.committed_sequence,
                "delivery": "requested",
            }
            atomic_write_json(store.pause_path, marker)
        try:
            if not _owns_worker(project_store, store, state):
                raise RuntimeError("Pathway execution ownership changed")
            signal_pathway_worker(identity, run_dir=store.run_dir)
        except (psutil.Error, OSError, RuntimeError) as exc:
            marker.update(delivery="failed", error=str(exc))
            atomic_write_json(store.pause_path, marker)
            if (_owns_worker(project_store, store, state)
                    and pathway_worker_liveness(identity, run_dir=store.run_dir).status == "dead"):
                raise PauseWorkerExited("Pathway worker exited during pause delivery") from exc
            raise RuntimeError(f"Pause signal could not be delivered: {exc}") from exc
        marker.update(delivery="sent", sent_at=utc_now_iso())
        marker.pop("error", None)
        atomic_write_json(store.pause_path, marker)


def _pause_checkpoint_ready(project_store: PreSimulationProjectStore, state: PathwayRunState) -> bool:
    if attempt_is_resumable(project_store=project_store, project_id=state.project_id,
                            batch_id=state.pathway_batch_id):
        return True
    # The original worker flags only active children and publication as resumable.
    # A safe boundary between two orders already has a durable next-order cursor.
    orders = PathwayOrderBatchStore(UnifiedPathwayProjectStore(project_store, state.project_id))
    try:
        batch = orders.load(state.project_id, state.pathway_batch_id)
        current = current_order_runtime(batch) or {}
        index = int(batch.get("current_order_index", 0))
    except (OSError, ValueError, TypeError, RuntimeError):
        return False
    return (
        batch.get("batch_run_id") == state.pathway_batch_id
        and batch.get("status") in {"planned", "running"}
        and current.get("status") == "pending"
        and not current.get("child_run_id")
        and all(order.get("status") == "completed" for order in batch["orders"][:index])
    )


def pause_status(project_store: PreSimulationProjectStore, store: PathwayRunStore,
                 state: PathwayRunState) -> str | None:
    if not store.pause_path.exists():
        return None
    controlled = (state.error or {}).get("type") == "controlled_shutdown"
    if state.is_terminal and not (state.status == "failed" and controlled):
        return None
    marker = read_json_object(store.pause_path)
    identity = state.worker_identity
    if identity is None or not _matches_request(marker, state):
        return "unverified"
    if marker.get("delivery") == "failed" and controlled:
        return None
    life = pathway_worker_liveness(identity, run_dir=store.run_dir)
    if life.status == "unknown":
        return "unverified"
    if not state.is_terminal:
        if life.status != "alive":
            return "unverified"
        return "pausing" if marker.get("delivery") == "sent" else "retry"
    if life.status == "alive":
        return "pausing"
    if not store.worker_exit_path.is_file():
        return "unverified"
    exit_record = read_json_object(store.worker_exit_path)
    if (
        exit_record.get("attempt_id") != state.attempt_id
        or exit_record.get("worker_instance_id") != state.worker_instance_id
        or exit_record.get("status") != "failed"
        or exit_record.get("controlled") is not True
    ):
        return "unverified"
    lock = project_store.load_project(state.project_id).execution_lock
    if lock and lock.get("run_id") == state.attempt_id:
        return "unverified"
    return "paused" if _pause_checkpoint_ready(project_store, state) else "unrecoverable"
