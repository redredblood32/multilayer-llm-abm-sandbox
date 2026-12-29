"""Schedule cohorts, checkpoint unadjusted analyses, then publish exactly once."""
from contextlib import ExitStack
from threading import Lock
import time

from ..contracts import digest
from ..pipeline import analyse, finalize_run, fit_summary, prepare_run
from ..settings import Study
from .models import ANALYSIS_VERSION, analysis_build, file_sha
from .run_store import read, write


class Cancelled(Exception):
    pass


class Progress:
    def __init__(self, attempt, stopped):
        self.attempt = attempt
        self.stopped = stopped
        self.phase = "preparing"
        self.cohort = None
        self.unit = "decision group"
        self.completed = 0
        self.total = None
        # Display-only fields for the live card; never part of job identity.
        self.menu_label = None
        self.menu_status = None
        self.fits_total = None
        self.fits_completed = 0
        self.last_write = float("-inf")
        self.snapshot = {}
        self.lock = Lock()

    def check(self):
        if (self.attempt / "cancel.json").is_file():
            raise Cancelled()
        if self.stopped.is_set():
            raise InterruptedError("Worker received a shutdown signal")

    def report(self, operation, done=0, total=None, *, force=False):
        self.check()
        with self.lock:
            self.snapshot = dict(phase=self.phase, unit=self.unit, cohort_id=self.cohort, cohorts_completed=self.completed,
                                 cohorts_total=self.total, operation=operation, completed=done, total=total,
                                 menu_label=self.menu_label, menu_status=self.menu_status,
                                 fits_total=self.fits_total, fits_completed=self.fits_completed)
            self.flush(force=force)

    def flush(self, *, force=False):
        # Caller owns self.lock. A heartbeat also flushes the latest counters.
        now = time.monotonic()
        if force or now - self.last_write >= 4:
            write(self.attempt / "progress.json", dict(self.snapshot, heartbeat_at=time.time()), durable=False)
            self.last_write = now

    def heartbeat(self):
        while not self.stopped.wait(8):
            with self.lock:
                try:
                    self.flush()
                except FileNotFoundError:
                    self.stopped.set()  # The attempt directory was removed.


def menu_label(meta):
    """Readable position for the live card: decision point · task · agent type · split values."""
    points = [p for p in (meta.get("decision_points") or [meta.get("decision_point")]) if p is not None]
    tasks = meta.get("tasks") or [meta.get("title") or meta.get("item_id")]
    parts = [("DP " if len(points) == 1 else "DPs ") + ", ".join(map(str, points)) if points else None,
             tasks[0] if tasks else None, meta.get("agent_type")]
    values = meta.get("enabled_values") or {}
    if "abm_colour" in values:
        parts.append(values["abm_colour"])
    if "contacted_before_decision" in values:
        parts.append("Contacted" if values["contacted_before_decision"] else "No prior contact")
    return " · ".join(str(part) for part in parts if part not in (None, ""))


def run_job(store, state, progress):
    job_id = state["job_id"]
    job = store.job(job_id)
    progress.report("verify handoff and prepare cohorts", force=True)
    request = read(job / "request.json")
    if (digest(request) != state["fingerprint"] or request["analysis_version"] != ANALYSIS_VERSION
            or request.get("analysis_build") != analysis_build(fixed_controls="cohort_design" not in request, design=request.get("cohort_design"))):
        raise ValueError("Request fingerprint, analysis version or analysis build changed")
    study = Study.read(request["study"])
    spec = request["source"]
    with ExitStack() as stack:
        if spec["kind"] == "indexed":
            from reflection_engine.Reflection_engine_main.imported_dataset import open_dataset
            source = stack.enter_context(open_dataset(spec["ref"]))
        elif spec["kind"] == "mapping":
            source = read(job / "source.json")
        else:
            source = spec["path"]
        prepared = prepare_run(source, study, request["repeats"], design=request.get("cohort_design"))
    if prepared.provenance["source_sha256"] != spec["sha256"]:
        raise ValueError("Frozen handoff digest changed")

    progress.phase = "analysing"
    if prepared.provenance.get("cohort_version") == 2:
        progress.unit = "menu card"
    progress.total = len(prepared.decisions)
    statuses = [(decision.meta.get("fit") or fit_summary(decision, study))["status"] for decision in prepared.decisions]
    progress.fits_total = statuses.count("eligible")
    cards = []
    for decision, repeat, fit_status in zip(prepared.decisions, prepared.scored, statuses):
        progress.cohort = decision.meta["cohort_id"]
        progress.menu_label = menu_label(decision.meta)
        progress.menu_status = fit_status
        progress.report("load cohort", force=True)
        path = store.checkpoint(job_id, progress.cohort)
        card = store.load_card(path, state["fingerprint"], decision.meta)
        if card is None:
            card = analyse(decision, study, repeat, prepared.noise, observe=progress.report)
            progress.check()
            write(path, dict(request=state["fingerprint"], sha256=digest(card), card=card))
        cards.append(card)
        progress.completed += 1
        progress.fits_completed += fit_status == "eligible"
        progress.report("cohort committed", force=True)

    progress.cohort = progress.menu_label = progress.menu_status = None
    progress.phase = "finalizing"
    progress.report("run-wide correction and verdicts", force=True)
    result = finalize_run(prepared, study, cards)
    progress.phase = "publishing"
    progress.report("write result", force=True)
    # completion.json commits this job independently of workspace publication.
    path = job / "result.json"
    write(path, result)
    ref = dict(job_id=job_id, submission=state["submission"], attempt_id=state["attempt_id"], run_id=prepared.run_id,
               sha256=file_sha(path), source_sha256=spec["sha256"],
               study_sha256=prepared.provenance["study_sha256"], request_sha256=state["fingerprint"])
    with store.lock():
        current = store.state(job_id)
        if current["attempt_id"] != state["attempt_id"] or current["status"] != "running":
            raise InterruptedError("Attempt no longer owns the job")
        progress.check()
        write(job / "completion.json", ref)
        latest = read(store.latest) if store.latest.exists() else {}
        store.complete(current, ref, latest)
