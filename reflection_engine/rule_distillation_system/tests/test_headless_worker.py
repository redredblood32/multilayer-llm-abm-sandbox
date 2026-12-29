"""Exercise the actual detached interpreter, durable slot, and statistical handoff."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import psutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file, open_dataset
from .. import run_rule_distillation
from ..headless_worker import DistillationWorker
from ..headless_worker import process_manager
from ..headless_worker.models import TERMINAL
from ..headless_worker.run_store import read, write
from .toy import fixture


def multi_cohort():
    source, study = fixture()
    for agent in source["agents"]:
        first = agent["decisions"][0]
        choice = "E" if study.profiles[agent["profile_fingerprint"]]["trust"] == "High" else "S"
        first["tasks"][0]["answer"] = dict(key=choice, label=choice, raw=choice)
        later = deepcopy(first)
        later.update(decision_point=2, decision_context_id="later" + later["decision_context_id"])
        agent["decisions"].append(later)
    settings = replace(study.settings, permutations=99, topup_permutations=99)
    return source, replace(study, layout="none", assignments=(), focus_traits=("trust",), settings=settings)


def json_value(result):
    return json.loads(json.dumps(result, allow_nan=False))


class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = Path(tmp.name)
        self.api = DistillationWorker(self.workspace)

    def wait_for(self, job, predicate):
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            state = self.api.status(job)
            if predicate(state):
                return state
            if state["status"] in TERMINAL:
                self.fail(f"Unexpected terminal state: {state}")
            time.sleep(.01)
        self.fail(f"Timed out waiting for {job}: {state}")

    def completed(self, job):
        self.wait_for(job, lambda state: state["status"] == "completed")
        return self.api.result(job)

    def test_client_exit_and_full_statistical_parity(self):
        source, study = multi_cohort()
        path = self.workspace / "handoff.json"
        path.write_text(json.dumps(source))
        study_path = self.workspace / "study.json"
        study_path.write_text(json.dumps(asdict(study)))
        script = """
from reflection_engine.rule_distillation_system.headless_worker import DistillationWorker
import json, pathlib, sys
api = DistillationWorker(sys.argv[1])
print(api.start(sys.argv[2], json.loads(pathlib.Path(sys.argv[3]).read_text())).job_id)
"""
        # Worker stdout/stderr must be independent of the launcher's inherited pipes.
        job = subprocess.check_output([sys.executable, "-c", script, str(self.workspace), str(path),
                                       str(study_path)], cwd=Path(__file__).resolve().parents[3],
                                      text=True, timeout=15).strip()
        result = self.completed(job)
        expected = json_value(run_rule_distillation(path, study))
        self.assertEqual(result, expected)
        self.assertEqual(len(result["decision_functions"]), 2)
        self.assertEqual([c["tests"]["profile"]["family_size"] for c in result["cards"]], [2, 2])
        self.assertEqual(self.api.result(), result)

    def test_slot_cancel_mid_analysis_and_resume(self):
        source, study = multi_cohort()
        with ThreadPoolExecutor(max_workers=3) as pool:
            handles = list(pool.map(lambda _: self.api.start(source, study), range(3)))
        job = handles[0].job_id
        self.assertEqual({h.job_id for h in handles}, {job})
        self.assertEqual(sorted(h.disposition for h in handles), ["existing", "existing", "started"])
        busy = self.api.start(source, replace(study, focus_traits=()))
        self.assertEqual((busy.job_id, busy.disposition), (job, "busy"))
        first = self.wait_for(job, lambda v: v["progress"].get("cohorts_completed") == 1)
        files = list(self.api.store.job(job).glob("checkpoints/*.json"))
        self.assertEqual(len(files), 1)
        checkpoint_time = files[0].stat().st_mtime_ns
        self.assertTrue(self.api.cancel(job))
        self.wait_for(job, lambda v: v["status"] == "cancelled")
        self.assertIsNone(self.api.result())
        resumed = self.api.resume(job)
        self.assertNotEqual(first["attempt_id"], resumed.attempt_id)
        self.assertEqual(self.completed(job), json_value(run_rule_distillation(source, study)))
        self.assertEqual(checkpoint_time, files[0].stat().st_mtime_ns)

    def test_confirmed_job_resumes_with_original_selection_and_export_identity(self):
        from ..cohort_design import freeze, preview
        from ..cohorts import CONTROLS

        source, study = multi_cohort()
        for agent in source["agents"]:
            task = agent["decisions"][1]["tasks"][0]
            task["outcome_contract"]["options"].append(dict(key="W", label="Wait"))
        catalog = preview(source, study, dict(CONTROLS, decision_point=False, action_space_id=False))
        self.assertEqual(len(catalog["cohorts"]), 1)
        self.assertEqual(catalog["summary"]["eligible_menus"], 2)
        design = freeze(catalog, catalog["cohorts"])
        job = self.api.start(source, study, design=design).job_id
        self.wait_for(job, lambda s: s["progress"].get("cohorts_completed") == 1)
        self.assertTrue(self.api.cancel(job))
        self.wait_for(job, lambda s: s["status"] == "cancelled")
        self.assertEqual(self.api.resumable(source, study), [])
        self.assertEqual(self.api.resumable(source, study, design=design)[0].job_id, job)
        self.api.resume(job)
        result = self.completed(job)
        self.assertEqual(result["provenance"]["cohort_design"], json_value(design))
        self.assertEqual(len(result["decision_functions"]), 2)
        from reflection_engine.emergence_mock.dashboard.views.rules import payload, export_response
        model = payload(result)
        parent_id, = design["selected"]
        self.assertEqual({c["decision"]["parent_cohort_id"] for c in result["cards"]}, {parent_id})
        self.assertEqual({c["id"] for c in model["cards"]},
                         {c["decision"]["cohort"]["cohort_id"] for c in result["cards"]})
        cards = set(catalog["cohorts"][parent_id]["menus"])
        self.assertEqual({c["decision"]["menu_card_id"] for c in result["cards"]}, cards)
        self.assertEqual([c["tests"]["profile"]["family_size"] for c in result["cards"]], [2, 2])
        event = dict(action="export", run_id=result["run_id"], agent_type="Citizen")
        functions = json.loads(export_response(result, event)["text"])
        self.assertEqual({f["source"]["menu_card_id"] for f in functions}, cards)
        for function in functions:
            self.assertEqual(function["source"]["parent_cohort_id"], parent_id)
            self.assertEqual(function["source"]["design_sha256"], design["design_sha256"])

    def test_verified_death_keeps_previous_publication(self):
        h, s = fixture()
        previous = self.completed(self.api.start(h, s).job_id)
        source, study = multi_cohort()
        job = self.api.start(source, study).job_id
        running = self.wait_for(job, lambda v: v["progress"].get("cohorts_completed") == 1)
        checkpoint = next(self.api.store.job(job).glob("checkpoints/*.json"))
        stamp = checkpoint.stat().st_mtime_ns
        worker = running["worker"]
        self.assertEqual(process_manager.liveness(worker, self.workspace.resolve(), job,
                                                  running["attempt_id"]), "alive")
        psutil.Process(worker["pid"]).kill()
        self.wait_for(job, lambda v: v["status"] == "interrupted")
        self.assertIsNone(self.api.result(job))
        self.assertEqual(self.api.result(), previous)
        self.api.resume(job)
        self.assertEqual(self.completed(job), json_value(run_rule_distillation(source, study)))
        self.assertEqual(checkpoint.stat().st_mtime_ns, stamp)

    def test_publication_adoption_and_changed_input(self):
        source, study = fixture()
        ref = import_local_file(self._json_path(source), self.workspace / "index")
        with open_dataset(ref) as reader:
            job = self.api.start(reader, study).job_id
            expected = json_value(run_rule_distillation(reader, study))
        self.assertEqual(self.completed(job), expected)
        # Recreate the commit boundary: publication durable, terminal state lost.
        state = self.api.store.state(job)
        self.api.store.update(state, status="running", result=None)
        self.wait_for(job, lambda v: v["status"] == "completed")
        self.assertEqual(self.api.result(job), expected)
        path = self._json_path(source)
        stale = self.api.start(path, study, expected_sha256="0"*64)
        failure = self.wait_for(stale.job_id, lambda v: v["status"] == "failed")
        self.assertIn("handoff digest", failure["error"])
        self.assertEqual(self.api.result(), expected)

    def test_cancel_during_shuffle_and_stale_heartbeat(self):
        source, study = fixture()
        settings = replace(study.settings, permutations=100000, topup_permutations=100000)
        study = replace(study, settings=settings)
        job = self.api.start(source, study).job_id
        state = self.wait_for(job, lambda s: "shuffles" in s["progress"].get("operation", "")
                              and s["progress"].get("completed", 0) > 0)
        with patch(DistillationWorker.__module__ + ".HEARTBEAT_STALE", 0):
            self.assertTrue(self.api.status(job)["heartbeat_stale"])
            self.assertEqual(self.api.start(source, study).attempt_id, state["attempt_id"])
        self.api.cancel(job)
        self.wait_for(job, lambda s: s["status"] == "cancelled")
        self.assertFalse(list(self.api.store.job(job).glob("checkpoints/*.json")))

    def test_tampered_checkpoint_and_old_analysis_version(self):
        source, study = multi_cohort()
        job = self.api.start(source, study).job_id
        self.wait_for(job, lambda v: v["progress"].get("cohorts_completed") == 1)
        self.api.cancel(job)
        self.wait_for(job, lambda v: v["status"] == "cancelled")
        with patch(DistillationWorker.__module__ + ".ANALYSIS_VERSION", "different"):
            with self.assertRaisesRegex(ValueError, "version"):
                self.api.resume(job)
        checkpoint = next(self.api.store.job(job).glob("checkpoints/*.json"))
        saved = read(checkpoint)
        saved["card"]["models"] = {}
        write(checkpoint, saved)
        self.api.resume(job)
        failed = self.wait_for(job, lambda v: v["status"] == "failed")
        self.assertIn("checkpoint", failed["error"])
        self.assertIsNone(self.api.result())

    def test_old_resume_and_both_publication_crash_orderings(self):
        source, study = multi_cohort()
        older = self.api.start(source, study).job_id
        self.wait_for(older, lambda s: s["progress"].get("cohorts_completed") == 1)
        self.api.cancel(older)
        self.wait_for(older, lambda s: s["status"] == "cancelled")
        newer = self.api.start(*fixture()).job_id
        expected_latest = self.completed(newer)
        self.api.resume(older)
        older_result = self.completed(older)
        self.assertEqual(older_result, json_value(run_rule_distillation(source, study)))
        self.assertEqual(self.api.result(), expected_latest)
        self.assertEqual(read(self.api.store.latest)["job_id"], newer)

        # Recreate a hard exit between a job's completion record and the pointer.
        for job in (older, newer):
            if job == newer:
                write(self.api.store.latest, self.api.status(older)["result"])
            state = self.api.store.state(job)
            with self.api.store.lock():
                self.api.store.update(state, status="running", result=None)
                self.api.store.claim(state)
            self.assertEqual(self.api.result(), expected_latest)
            self.assertEqual(self.api.status(job)["status"], "completed")
            self.assertEqual(read(self.api.store.latest)["job_id"], newer)
            self.assertFalse(self.api.store.active.exists())

    def test_pending_cancel_and_discovery_after_client_restart(self):
        source, study = multi_cohort()
        job = self.api.start(source, study)
        state = self.wait_for(job.job_id, lambda s: s["progress"].get("cohorts_completed") == 1)
        pid = state["worker"]["pid"]
        psutil.Process(pid).suspend()
        try:
            self.api.cancel(job.job_id)
            self.assertEqual(self.api.status(job.job_id)["status"], "cancelling")
            for handle in [self.api.start(source, study), self.api.resume(job.job_id)]:
                self.assertEqual((handle.status, handle.disposition, handle.attempt_id),
                                 ("cancelling", "cancelling", job.attempt_id))
        finally:
            psutil.Process(pid).resume()
        self.wait_for(job.job_id, lambda s: s["status"] == "cancelled")
        fresh = self.api.start(source, study)
        self.assertNotEqual(fresh.job_id, job.job_id)
        self.api.cancel(fresh.job_id)
        self.wait_for(fresh.job_id, lambda s: s["status"] == "cancelled")
        reopened = DistillationWorker(self.workspace)
        self.assertEqual([h.job_id for h in reopened.resumable(source, study)], [fresh.job_id, job.job_id])
        self.assertEqual(reopened.resumable(source, replace(study, layout="between_person")), [])
        checkpoint = next(reopened.store.job(job.job_id).glob("checkpoints/*.json"))
        stamp = checkpoint.stat().st_mtime_ns
        reopened.resume(job.job_id)
        self.completed(job.job_id)
        self.assertEqual(checkpoint.stat().st_mtime_ns, stamp)

    def test_deleted_job_retains_slot_until_verified_stop(self):
        import shutil
        source, study = multi_cohort()
        job = self.api.start(source, study)
        state = self.wait_for(job.job_id, lambda s: s["status"] == "running")
        psutil.Process(state["worker"]["pid"]).suspend()
        try:
            shutil.rmtree(self.api.store.job(job.job_id))
            self.assertEqual(self.api.start(source, study).disposition, "busy")
            self.assertEqual(self.api.status(job.job_id)["status"], "orphaned")
            self.assertFalse(self.api.force_stop(job.job_id, "stale attempt"))
            with patch.object(process_manager, "liveness", return_value="unknown"):
                with self.assertRaises(PermissionError):
                    self.api.force_stop(job.job_id, job.attempt_id)
        finally:
            self.assertTrue(self.api.force_stop(job.job_id, job.attempt_id))
        self.assertFalse(self.api.store.active.exists())
        resumed = self.api.start(*fixture())
        self.completed(resumed.job_id)
        # This is the legacy layout that retained a completed active pointer.
        write(self.api.store.active, {"job_id": resumed.job_id})
        shutil.rmtree(self.api.store.job(resumed.job_id))
        self.completed(self.api.start(*fixture()).job_id)

    def test_force_stop_is_attempt_scoped_and_resumable(self):
        source, study = multi_cohort()
        job = self.api.start(source, study)
        state = self.wait_for(job.job_id, lambda s: s["progress"].get("cohorts_completed") == 1)
        psutil.Process(state["worker"]["pid"]).suspend()
        try:
            reused = dict(state["worker"], created=state["worker"]["created"] - 1)
            with patch("psutil.Process.kill") as kill:
                process_manager.kill_verified(reused, self.workspace, job.job_id, job.attempt_id)
                kill.assert_not_called()
        finally:
            self.assertTrue(self.api.force_stop(job.job_id, job.attempt_id))
        self.assertEqual(self.api.status(job.job_id)["status"], "interrupted")
        self.api.resume(job.job_id)
        self.assertFalse(self.api.force_stop(job.job_id, job.attempt_id))
        self.assertEqual(self.completed(job.job_id), json_value(run_rule_distillation(source, study)))

    def test_launch_and_startup_diagnostics(self):
        source, study = fixture()
        with patch.object(process_manager, "launch", side_effect=OSError("launch denied")):
            job = self.api.start(source, study)
        self.assertEqual((job.status, job.disposition), ("failed", "launch_failed"))
        self.assertEqual(job.error, "launch denied")
        self.assertEqual(self.api.status(job.job_id)["error"], "launch denied")
        # Exit inside Python before the worker bootstrap even imports.
        with patch.object(process_manager, "MODULE", "reflection_engine.missing_distillation_worker"):
            early = self.api.start(source, study)
            state = self.wait_for(early.job_id, lambda s: s["status"] == "failed")
        self.assertIn("missing_distillation_worker", state["error"])
        self.assertFalse(self.api.store.active.exists())
        self.completed(self.api.start(source, study).job_id)

    def test_import_error_survives_launching_client_exit(self):
        # Shadow a numerical dependency only in the launching interpreter and its child.
        (self.workspace / "scipy.py").write_text("raise ImportError('broken scipy fixture')\n")
        script = """
from reflection_engine.rule_distillation_system.headless_worker import DistillationWorker
import sys
print(DistillationWorker(sys.argv[1]).start({}).job_id)
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(self.workspace), env.get("PYTHONPATH", "")])
        job = subprocess.check_output([sys.executable, "-c", script, str(self.workspace)], env=env,
                                      cwd=Path(__file__).resolve().parents[3], text=True, timeout=15).strip()
        state = self.wait_for(job, lambda s: s["status"] == "failed")
        self.assertIn("ImportError: broken scipy fixture", state["error"])
        self.assertFalse(self.api.store.active.exists())

    def test_analysis_build_blocks_mixed_checkpoints(self):
        from ..headless_worker import models
        source, study = multi_cohort()
        job = self.api.start(source, study)
        self.wait_for(job.job_id, lambda s: s["progress"].get("cohorts_completed") == 1)
        self.api.cancel(job.job_id)
        self.wait_for(job.job_id, lambda s: s["status"] == "cancelled")
        original = models.file_sha
        with patch.object(models, "file_sha", side_effect=lambda p: "changed" if p.name == "tree.py" else original(p)):
            self.assertEqual(self.api.resumable(source, study), [])
            with self.assertRaisesRegex(ValueError, "analysis build"):
                self.api.resume(job.job_id)
        self.assertEqual(self.api.resumable(source, study)[0].job_id, job.job_id)

    def test_progress_write_budget_and_cancel_responsiveness(self):
        from threading import Event
        from ..headless_worker import runner
        progress = runner.Progress(self.workspace, Event())
        with patch.object(runner, "write") as write_snapshot:
            for tick in range(601):
                with patch.object(runner.time, "monotonic", return_value=tick / 10):
                    progress.report("shuffles", tick, 600)
                    if tick % 80 == 0:
                        with progress.lock:
                            progress.flush()
            self.assertEqual(write_snapshot.call_count, 16)
            self.assertFalse(write_snapshot.call_args.kwargs["durable"])
            write(self.workspace / "cancel.json", {})
            with self.assertRaises(runner.Cancelled):
                progress.report("shuffles", 601, 602)

    def _json_path(self, source):
        path = self.workspace / "source.json"
        path.write_text(json.dumps(source))
        return path
