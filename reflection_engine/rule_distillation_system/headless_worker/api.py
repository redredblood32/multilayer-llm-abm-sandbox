"""Detached distillation jobs. All callers share one slot per results workspace."""
import os
import time
from uuid import uuid4

import psutil

from ..contracts import digest
from . import process_manager
from .models import ANALYSIS_VERSION, TERMINAL, JobHandle, analysis_build, describe_request
from .run_store import RunStore, read, write

STARTUP_GRACE = 30
HEARTBEAT_STALE = 20


class DistillationWorker:
    def __init__(self, workspace):
        self.store = RunStore(workspace)

    def _reconcile(self, state):
        """Caller holds the control lock. Fence a delayed launch by attempt ID."""
        if state["status"] in TERMINAL:
            return
        worker = state["worker"]
        if worker is None:
            if time.time() - state["started_at"] < STARTUP_GRACE:
                return
        elif process_manager.liveness(worker, self.store.workspace, state["job_id"], state["attempt_id"]) != "dead":
            return
        if self.store.adopt_completion(state):
            return
        if state["status"] == "starting":
            error = "Worker exited during startup"
            log = self.store.attempt(state) / "worker.log"
            if log.is_file():
                with log.open("rb") as stream:
                    stream.seek(max(0, os.fstat(stream.fileno()).st_size - 2048))
                    diagnostic = stream.read(2048).decode(errors="replace").strip()
                if diagnostic:
                    error += ": " + diagnostic
            self.store.finish(state, status="failed", error=error)
        else:
            self.store.finish(state, status="interrupted", error="Worker exited before publication")

    def _active(self):
        if not self.store.active.exists():
            return None
        ref = read(self.store.active)
        try:
            state = self.store.state(ref["job_id"])
        except FileNotFoundError:
            # An operator may have pruned the active directory, even mid-run.
            # Keep the slot until we can prove the attempt no longer exists.
            if "attempt_id" not in ref and self.store.latest.is_file():
                # A v1 completed job could never launch another attempt.
                if read(self.store.latest)["job_id"] == ref["job_id"]:
                    self.store.active.unlink()
                    return None
            if not ref.get("worker"):
                owner = process_manager.legacy_owner(self.store.workspace, ref["job_id"])
                if owner:
                    ref.update(owner)
                    write(self.store.active, ref)
                else:
                    self.store.active.unlink()
                    return None
            if process_manager.liveness(ref["worker"], self.store.workspace, ref["job_id"],
                                        ref["attempt_id"]) == "dead":
                self.store.active.unlink()
                return None
            return dict(ref, status="orphaned", result=None,
                        error="Active worker's job directory is missing")
        self._reconcile(state)
        if state["status"] in TERMINAL:
            self.store.release(state)
            return None
        return state

    def _effective_status(self, state):
        if state["status"] in ("starting", "running") and (self.store.attempt(state) / "cancel.json").exists():
            return "cancelling"
        return state["status"]

    def _handle(self, state, disposition):
        status = self._effective_status(state)
        if disposition == "existing" and status == "cancelling":
            disposition = "cancelling"
        return JobHandle(state["job_id"], state["attempt_id"], status, disposition, state.get("error"))

    def _launch(self, state):
        job_id = state["job_id"]
        attempt_id = uuid4().hex
        state.setdefault("first_attempt_id", attempt_id)
        self.store.update(state, attempt_id=attempt_id, status="starting", worker=None,
                          error=None, started_at=time.time(), result=None)
        attempt = self.store.attempt(state)
        attempt.mkdir(parents=True)
        self.store.claim(state)
        try:
            child = process_manager.launch(self.store.workspace, job_id, attempt_id, attempt / "worker.log")
        except OSError as exc:
            self.store.finish(state, status="failed", error=str(exc))
            return self._handle(state, "launch_failed")
        else:
            try:
                worker = process_manager.identity(child.pid)
            except (psutil.Error, OSError):
                pass  # The child also registers itself under this lock.
            else:
                self.store.update(state, worker=worker)
                self.store.claim(state)
        return self._handle(state, "started")

    def start(self, handoff, study=None, *, repeat_evidence=None, expected_sha256=None, submission_id=None, design=None):
        """Accept a frozen mapping, JSON path, or Reflection imported dataset/reader.

        Pass a known SHA-256 for a large JSON file to defer its content scan to the
        child. In-memory mappings are snapshotted before returning. An optional
        reserved job ID gives detached launchers idempotency across completion.
        """
        request, inline = describe_request(handoff, study, repeat_evidence, expected_sha256, design)
        fingerprint = digest(request)
        with self.store.lock():
            if submission_id is not None:
                job = self.store.job(submission_id)
                if (job / "state.json").exists():
                    state = self.store.state(submission_id)
                    if state["fingerprint"] != fingerprint:
                        raise ValueError("Submission identity has different frozen inputs")
                    self._reconcile(state)
                    return self._handle(state, "existing")
            active = self._active()
            if active:
                same = submission_id is None and active.get("fingerprint") == fingerprint and active["status"] != "orphaned"
                return self._handle(active, "existing" if same else "busy")
            job_id = submission_id or uuid4().hex
            job = self.store.job(job_id)
            if inline is not None:
                write(job / "source.json", inline)
            write(job / "request.json", request)
            return self._launch(dict(job_id=job_id, fingerprint=fingerprint, created_at=time.time(),
                                     submission=self.store.next_submission()))

    def resume(self, job_id):
        with self.store.lock():
            active = self._active()
            if active:
                same = active["job_id"] == job_id and active["status"] != "orphaned"
                return self._handle(active, "existing" if same else "busy")
            state = self.store.state(job_id)
            self._reconcile(state)
            if state["status"] == "completed":
                return self._handle(state, "existing")
            request = read(self.store.job(job_id) / "request.json")
            if (request["analysis_version"] != ANALYSIS_VERSION or request.get("analysis_build") != analysis_build(fixed_controls="cohort_design" not in request, design=request.get("cohort_design"))
                    or digest(request) != state["fingerprint"]):
                raise ValueError("Cannot resume with changed request, analysis version or analysis build")
            return self._launch(state)

    def resumable(self, handoff, study=None, *, repeat_evidence=None, expected_sha256=None, design=None):
        """Matching retryable jobs, most recently submitted first."""
        request, _ = describe_request(handoff, study, repeat_evidence, expected_sha256, design)
        fingerprint = digest(request)
        with self.store.lock():
            self._active()
            matches = []
            for path in self.store.root.glob("jobs/*/state.json"):
                state = read(path)
                if (state["fingerprint"] == fingerprint and
                        state["status"] in {"cancelled", "interrupted", "failed"} and
                        digest(read(path.parent / "request.json")) == fingerprint):
                    matches.append(state)
            return [self._handle(s, "existing") for s in
                    sorted(matches, key=lambda s: s["submission"], reverse=True)]

    def _state(self, job_id):
        try:
            return self.store.state(job_id)
        except FileNotFoundError:
            active = self._active()
            if active and active["job_id"] == job_id:
                return active
            raise

    def status(self, job_id):
        with self.store.lock():
            state = self._state(job_id)
            if state["status"] == "orphaned":
                return dict(state, progress={}, heartbeat_at=None, heartbeat_stale=False, cancel_requested=False)
            self._reconcile(state)
            attempt = self.store.attempt(state)
            progress = attempt / "progress.json"
            snapshot = read(progress) if progress.is_file() else {}
            last = snapshot.pop("heartbeat_at", None)
            legacy = attempt / "heartbeat.json"
            if last is None and legacy.is_file():
                last = read(legacy)["time"]
            return dict(state, status=self._effective_status(state), progress=snapshot,
                        heartbeat_at=last, heartbeat_stale=state["status"] == "running" and
                        time.time() - (last or state["started_at"]) > HEARTBEAT_STALE,
                        cancel_requested=(attempt / "cancel.json").is_file())

    def force_stop(self, job_id, attempt_id, *, timeout=5):
        """Stop only this attempt. Confirm exit before releasing the slot."""
        with self.store.lock():
            active = self._active()
            if not active or (active["job_id"], active["attempt_id"]) != (job_id, attempt_id):
                return False
            worker = active.get("worker")
            if worker is None:
                raise PermissionError("No verified distillation worker identity yet")
            try:
                process_manager.kill_verified(worker, self.store.workspace, job_id, attempt_id)
            except psutil.NoSuchProcess:
                pass
        deadline = time.monotonic() + timeout
        while process_manager.liveness(worker, self.store.workspace, job_id, attempt_id) != "dead":
            if time.monotonic() >= deadline:
                raise TimeoutError("Could not confirm distillation worker exit")
            time.sleep(.05)
        with self.store.lock():
            self._active()  # reconcile only the current owner
        return True

    def cancel(self, job_id, *, expected_attempt_id=None):
        with self.store.lock():
            state = self._state(job_id)
            if expected_attempt_id is not None and state["attempt_id"] != expected_attempt_id:
                return False
            if state["status"] == "orphaned":
                return False
            self._reconcile(state)
            if state["status"] in TERMINAL:
                return False
            command = self.store.attempt(state) / "cancel.json"
            if not command.is_file():
                write(command, {"requested_at": time.time()})
            return True

    def result(self, job_id=None):
        """Return a completed job or the successful job with the newest submission sequence."""
        if job_id is None:
            with self.store.lock():
                if self.store.active.is_file():
                    job = read(self.store.active)["job_id"]
                    if (self.store.job(job) / "completion.json").is_file():
                        self._reconcile(self.store.state(job))
                ref = read(self.store.latest) if self.store.latest.is_file() else None
        else:
            ref = self.status(job_id)["result"]
        return read(self.store.published_path(ref)) if ref else None
