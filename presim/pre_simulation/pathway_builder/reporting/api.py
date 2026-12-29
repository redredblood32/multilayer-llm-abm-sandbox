"""Durable on-request report preparation and verified cached downloads."""
from __future__ import annotations

import json
import time
from pathlib import Path
from uuid import uuid4

from filelock import FileLock
import psutil

from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json
from pre_simulation.shared.worker_runtime.models import WorkerIdentity
from pre_simulation.shared.worker_runtime.process_manager import launch_detached_worker, worker_liveness, current_host_boot_time
from . import REPORT_VERSION
from .source import safe_id, inside, stamp, file_hash

MODULE = "pre_simulation.pathway_builder.reporting.worker"


def report_directory(project_store, project_id, run_id):
    builder = project_store.builder_paths(project_id, "pathway_builder").builder_dir.resolve()
    return inside(builder, builder / "reports" / safe_id(run_id))


def _read(directory):
    path = directory / "state.json"
    return json.loads(path.read_text()) if path.exists() else {"status": "idle"}


def _current(state):
    try:
        return state.get("version") == REPORT_VERSION and all(stamp(item["path"]) == item["stamp"] for item in state.get("sources", []))
    except OSError:
        return False


def report_status(project_store, project_id, run_id):
    directory = report_directory(project_store, project_id, run_id)
    state = _read(directory)
    if state.get("status") == "completed":
        if not _current(state) or not Path(state.get("archive_path", "")).is_file():
            return {**state, "status": "stale", "message": "Saved files changed. Prepare the report again."}
    if state.get("status") in {"starting", "running"}:
        identity = state.get("worker_identity")
        alive = worker_liveness(WorkerIdentity.from_dict(identity), expected_module=MODULE, run_dir=directory) if identity else None
        dead = alive is not None and alive.status == "dead"
        if dead and getattr(alive, "reason", None) == "host_boot_time_mismatch":
            # The shared launcher can capture an approximate boot epoch when
            # macOS denies sysctl. A real PID, creation time and command match
            # are stronger evidence than that approximate clock comparison.
            try:
                process = psutil.Process(identity["pid"])
                command = process.cmdline()
                dead = not (process.is_running() and process.status() != psutil.STATUS_ZOMBIE
                            and abs(process.create_time() - identity["process_create_time"]) <= .01
                            and MODULE in command and str(directory) in command)
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                dead = True
            except (psutil.AccessDenied, OSError):
                dead = False
        unstarted = identity is None and time.time() - state.get("started_at", time.time()) > 30
        if dead or unstarted:
            with FileLock(str(directory / "control.lock"), timeout=5):
                latest = _read(directory)
                if latest.get("attempt_id") == state.get("attempt_id") and latest.get("status") in {"starting", "running"}:
                    state = {**latest, "status": "failed", "message": "Report preparation stopped. Retry report to rebuild it."}
                    atomic_write_json(directory / "state.json", state)
    return state


def prepare_report(project_store, project_id, run_id):
    directory = report_directory(project_store, project_id, run_id)
    directory.mkdir(parents=True, exist_ok=True)
    report_status(project_store, project_id, run_id)
    with FileLock(str(directory / "control.lock"), timeout=10):
        latest = _read(directory)
        if latest.get("status") in {"starting", "running"}:
            return latest
        if latest.get("status") == "completed" and _current(latest) and Path(latest["archive_path"]).is_file():
            return latest
        attempt = uuid4().hex
        request = {"project_store_root": str(project_store.root_dir.resolve()), "project_id": str(project_id),
                   "run_id": safe_id(run_id), "attempt_id": attempt, "version": REPORT_VERSION}
        atomic_write_json(directory / "input.json", request)
        state = {**request, "status": "starting", "message": "Starting report preparation", "started_at": time.time()}
        atomic_write_json(directory / "state.json", state)
        try:
            process = launch_detached_worker(module=MODULE, run_dir=directory,
                cwd=Path(__file__).resolve().parents[3], log_path=directory / "worker.log")
            identity = WorkerIdentity(run_id=run_id, worker_instance_id=attempt, pid=process.pid,
                process_create_time=psutil.Process(process.pid).create_time(), host_boot_time=current_host_boot_time())
            state["worker_identity"] = identity.to_dict()
            atomic_write_json(directory / "state.json", state)
        except Exception:
            state.update(status="failed", message="Could not start report preparation. Retry report.")
            atomic_write_json(directory / "state.json", state)
            raise
        return state


def read_archive(project_store, project_id, run_id, fingerprint):
    state = report_status(project_store, project_id, run_id)
    if state.get("status") != "completed" or state.get("fingerprint") != fingerprint:
        raise ValueError("The report is unavailable or its source changed. Prepare it again.")
    directory = report_directory(project_store, project_id, run_id)
    path = inside(directory, state["archive_path"])
    builder = project_store.builder_paths(project_id, "pathway_builder").builder_dir
    for source in state["sources"]:
        source_path = inside(builder, source["path"])
        if stamp(source_path) != source["stamp"] or file_hash(source_path) != source["sha256"]:
            with FileLock(str(directory / "control.lock"), timeout=10):
                latest = _read(directory)
                if latest.get("fingerprint") == fingerprint:
                    latest.update(status="stale", message="Saved files changed. Prepare the report again.")
                    atomic_write_json(directory / "state.json", latest)
            raise ValueError("A saved source changed. Prepare the report again.")
    content = path.read_bytes()
    import hashlib
    if hashlib.sha256(content).hexdigest() != state["archive_sha256"]:
        with FileLock(str(directory / "control.lock"), timeout=10):
            latest = _read(directory)
            if latest.get("fingerprint") == fingerprint:
                latest.update(status="failed", message="The cached archive failed verification. Retry report.")
                atomic_write_json(directory / "state.json", latest)
        raise ValueError("The cached archive failed verification. Retry report.")
    return content
