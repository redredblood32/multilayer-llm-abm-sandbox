"""Job data stays inside the workspace's rule_distillation directory."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
from tempfile import mkstemp
import time

from shared_json_io import platform_io

from ..contracts import digest
from .models import TERMINAL, file_sha


def read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write(path, value, *, durable=True):
    """Atomic replacement preserving JSON member order used by downstream projections."""
    if durable:
        path.parent.mkdir(exist_ok=True, parents=True)
    fd, name = mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.flush()
            if durable:
                os.fsync(stream.fileno())
        os.replace(name, path)
        if not durable:
            return
        platform_io.sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


class RunStore:
    def __init__(self, workspace):
        self.workspace = Path(workspace).resolve()
        self.root = self.workspace / "rule_distillation"
        self.root.mkdir(parents=True, exist_ok=True)
        self.active = self.root / "active.json"
        self.latest = self.root / "latest.json"

    @contextmanager
    def lock(self):
        with (self.root / "control.lock").open("a+") as handle:
            platform_io.lock(handle)
            try:
                yield
            finally:
                platform_io.unlock(handle)

    def job(self, job_id):
        if not isinstance(job_id, str) or not re.fullmatch("[a-f0-9]{32}", job_id):
            raise ValueError("Invalid distillation job ID")
        return self.root / "jobs" / job_id

    def state(self, job_id):
        return read(self.job(job_id) / "state.json")

    def update(self, state, **changes):
        state.update(changes, updated_at=time.time())
        write(self.job(state["job_id"]) / "state.json", state)

    def next_submission(self):
        # Only new jobs consume a sequence. A crash may leave a harmless gap.
        path = self.root / "submission_sequence.json"
        number = (read(path) if path.exists() else 0) + 1
        write(path, number)
        return number

    def claim(self, state):
        keys = ("job_id", "attempt_id", "worker", "started_at", "fingerprint")
        write(self.active, {key: state[key] for key in keys})

    def release(self, state):
        if self.active.exists():
            ref = read(self.active)
            if (ref["job_id"] == state["job_id"] and
                    ref.get("attempt_id", state["attempt_id"]) == state["attempt_id"]):
                self.active.unlink()

    def finish(self, state, **changes):
        assert changes["status"] in TERMINAL
        self.update(state, **changes)
        self.release(state)

    def adopt_completion(self, state):
        """Recover both sides of publication under the control lock."""
        record = self.job(state["job_id"]) / "completion.json"
        latest = read(self.latest) if self.latest.exists() else {}
        ref = read(record) if record.exists() else latest  # legacy publication
        if (ref.get("attempt_id") != state["attempt_id"] or
                ref.get("job_id") != state["job_id"]):
            return False
        self.published_path(ref)
        self.complete(state, ref, latest)
        return True

    def complete(self, state, ref, latest):
        if not latest or ref.get("submission", 0) > latest.get("submission", 0):
            write(self.latest, ref)
        self.finish(state, status="completed", error=None, result=ref)
        # Derived dashboard work must never change the completed analysis state.
        try:
            from reflection_engine.emergence_mock.dashboard.prepared.backfill import published
            published(self.workspace, job=state["job_id"])
        except Exception:
            import logging
            logging.getLogger(__name__).warning("Dashboard preparation deferred until the next visit.")


    def attempt(self, state):
        return self.job(state["job_id"]) / "attempts" / state["attempt_id"]

    def checkpoint(self, job_id, cohort_id):
        return self.job(job_id) / "checkpoints" / (digest(cohort_id) + ".json")

    def load_card(self, path, request_hash, decision):
        if not path.is_file():
            return None
        saved = read(path)
        card = saved["card"]
        if (saved["request"] != request_hash or card["decision"] != decision
                or saved["sha256"] != digest(card)):
            raise ValueError("Invalid distillation cohort checkpoint")
        return card

    def published_path(self, reference):
        path = self.job(reference["job_id"]) / "result.json"
        if file_sha(path) != reference["sha256"]:
            raise ValueError("Published distillation result digest mismatch")
        return path
