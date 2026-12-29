"""Retryable reclamation for newly opted-in continuation lineages after publication."""
from contextlib import closing
import logging
import os
from pathlib import Path
import re
import sqlite3
import stat

from filelock import FileLock, Timeout

from simulation_engine.continuation.preflight import store_path_for_root
from simulation_engine.continuation.provider import StateIntegrityError
from simulation_engine.continuation.store import ContinuationStore
from .atomic_io import read_json_object
from .models import SimulationWorkerIdentity
from .process_manager import simulation_worker_liveness
from .run_store import SimulationRunStore
from .storage_usage import invalidate_storage_usage


PENDING = "backup_cleanup_pending"
_BACKUP_NAME = re.compile(r"continuation_backup_[0-9]{8}T[0-9]{12}Z\.db")
_LOG = logging.getLogger(__name__)


def _source(attempt, state):
    from .api import _run_dir

    seen = set()
    completion_input = attempt.read_input(expected_fingerprint=state.input_fingerprint)
    while attempt.run_dir not in seen:
        seen.add(attempt.run_dir)
        current = attempt.read_state()
        payload = attempt.read_input(expected_fingerprint=state.input_fingerprint)
        expected_dir = _run_dir(payload["runtime_root"], current.project_id, current.attempt_id)
        if (attempt.run_dir != expected_dir.resolve()
                or any(payload.get(key) != completion_input.get(key) for key in ("repo_root", "runtime_root"))
                or current.run_id != state.run_id or current.project_id != state.project_id
                or current.attempt_id != attempt.run_dir.name
                or any(payload.get(k) != getattr(current, k) for k in
                       ("run_id", "attempt_id", "project_id", "input_fingerprint", "worker_instance_id"))):
            raise ValueError("Finalization source identity mismatch")
        if payload.get("operation") != "finalize_only":
            return payload
        # read_input validates source_attempt_id as a single safe component.
        source = attempt.run_dir.parent / payload["source_attempt_id"]
        if source.is_symlink() or not source.is_dir():
            raise ValueError("Invalid finalization source directory")
        attempt = SimulationRunStore(source)
    raise ValueError("Cyclic finalization source chain")


def _remove_listed(store, row):
    folder = store.path.parent / "backups"
    path = Path(row["path"])
    if path.parent != folder or not _BACKUP_NAME.fullmatch(path.name):
        raise ValueError(f"Unsafe listed backup path {path}")
    try:
        directory = folder.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(directory.st_mode):
        raise ValueError(f"Unsafe backup directory {folder}")
    # Use the validated directory as the unlink anchor on systems with dir_fd.
    fd = None
    if os.unlink in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if fd is not None and not os.path.samestat(os.fstat(fd), directory):
            raise ValueError("Backup directory changed during cleanup")
        try:
            entry = path.lstat()
        except FileNotFoundError:
            store._sync_directory(folder)
            return
        if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
            raise ValueError(f"Unsafe backup file {path}")
        if any(os.path.lexists(str(path) + suffix) for suffix in ("-wal", "-shm", "-journal")):
            raise ValueError(f"Listed backup has SQLite companion files {path}")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
            identity = dict(conn.execute("SELECT key,value FROM meta WHERE key IN "
                                         "('lineage_id','run_id','commit_sequence')"))
        if (identity.get("lineage_id") != store.lineage_id
                or identity.get("run_id") != store.meta_get("run_id")
                or identity.get("commit_sequence") != str(row["commit_sequence"])):
            raise ValueError(f"Listed backup identity mismatch {path}")
        if not os.path.samestat(folder.lstat(), directory) or not os.path.samestat(path.lstat(), entry):
            raise ValueError("Listed backup changed during cleanup")
        if fd is None:
            path.unlink()
            store._sync_directory(folder)
        else:
            os.unlink(path.name, dir_fd=fd)
            os.fsync(fd)
    finally:
        if fd is not None:
            os.close(fd)


def _cleanup_locked(attempt, marker):
    from .api import _result_matches_state

    state = attempt.read_state()
    if state.status != "completed" or not marker.is_file():
        return
    result = read_json_object(attempt.result_path)
    manifest = state.output_manifest
    if (not _result_matches_state(result, state) or result["status"] != "completed"
            or not isinstance(manifest, dict) or manifest != result.get("output_manifest")):
        raise ValueError("Completed state and result disagree")
    journal = read_json_object(attempt.run_dir / "publication.json")
    excluded = set(manifest.get("unpublished_files", []))
    published = [entry for entry in manifest["files"] if entry["path"] not in excluded]
    if (journal.get("schema_version") != "simulation_publication.v1"
            or journal.get("phase") != "committed" or journal.get("files") != published
            or journal.get("input_fingerprint") != state.input_fingerprint
            or journal.get("attempt_id") != state.attempt_id):
        raise ValueError("Missing matching publication receipt")
    source = _source(attempt, state)
    cont = source.get("continuation") or {}
    if cont.get("cleanup_after_publish") is not True:
        marker.unlink(missing_ok=True)
        return
    path = store_path_for_root(cont["storage_root"], cont["lineage_id"])
    if path != Path(cont["store_path"]) or path.resolve(strict=True) != path:
        raise ValueError("Unsafe continuation store path")
    with ContinuationStore(path, create=False) as store:
        if store.lineage_id != cont["lineage_id"] or store.meta_get("run_id") != state.run_id:
            raise ValueError("Continuation store identity mismatch")
        if store.meta_get(PENDING) not in {"0", "1"}:
            raise ValueError("Continuation store has no cleanup eligibility")
        intents = store.control_records("launch_intent")
        if not intents or any(intents[-1]["payload"].get(key) != source[key] for key in
                              ("attempt_id", "run_id", "worker_instance_id")):
            raise ValueError("A newer or unknown launch owns this lineage")
        # The domain lock excludes a running worker and Continue. Clear only the
        # exact source worker's session and only with independent death evidence.
        session = store.owner_session()
        if session is not None:
            owner = SimulationWorkerIdentity.from_dict(session)
            if owner.attempt_id != source["attempt_id"] or owner.worker_instance_id != source["worker_instance_id"]:
                raise ValueError("Another worker owns this lineage")
            verdict = simulation_worker_liveness(owner, run_dir=attempt.run_dir.parent / owner.attempt_id)
            if verdict.status != "dead":
                raise ValueError("Continuation owner liveness is uncertain")
            store.clear_owner_session(expected_session_id=session["session_id"],
                                      evidence={"reason": verdict.reason, "identity": owner.to_dict()})
        with store.transaction(control_only=True) as conn:
            if store.owner_session() is not None:
                raise ValueError("Continuation owner changed during cleanup")
            if store.meta_get(PENDING) == "1":
                for row in conn.execute("SELECT * FROM backups WHERE verified=1 ORDER BY backup_id").fetchall():
                    _remove_listed(store, row)
                    conn.execute("DELETE FROM backups WHERE backup_id=?", (row["backup_id"],))
                conn.execute("UPDATE meta SET value='0' WHERE key=?", (PENDING,))
    invalidate_storage_usage(cont)
    marker.unlink(missing_ok=True)


def cleanup_completed(attempt, *, runtime_root=None):
    """With no runtime_root the caller already holds both domain and finalize locks."""
    marker = attempt.control_dir / PENDING
    try:
        if not marker.is_file():
            return
        if runtime_root is None:
            _cleanup_locked(attempt, marker)
            return
        from .api import _safe_component
        run_id = _safe_component(attempt.read_state().run_id, "run_id")
        domain = Path(runtime_root).resolve() / "simulation_headless" / "domain_locks" / f"{run_id}.lock"
        with FileLock(str(domain), timeout=0), attempt.finalize_lock(timeout=0):
            _cleanup_locked(attempt, marker)
    except (Exception, StateIntegrityError) as exc:
        _LOG.warning("Backup cleanup pending for %s: %s", attempt.run_dir.name,
                     "run locks are busy" if isinstance(exc, Timeout) else exc)
