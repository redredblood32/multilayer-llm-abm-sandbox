"""End-to-end success, crash boundaries, and fail-closed cleanup on temporary lineages."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import psutil
import pytest

from simulation_engine.continuation.store import ContinuationStore
from simulation_engine.headless import api, backup_cleanup, output_store, runner
from simulation_engine.headless.models import SimulationWorkerIdentity, LIFECYCLE_STATUSES
from simulation_engine.headless.process_manager import current_host_boot_time, current_host_id
from simulation_engine.headless.run_store import SimulationRunStore
from simulation_engine.headless.storage_usage import read_storage_usage
from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime
from simulation_engine.llm.prepared_transport import StaticPreparedTransport
from test_continuation_execution import ENGINE, base


def offline_processor():
    original = runtime.processor
    transport = StaticPreparedTransport(default_response={"choices": [{"message": {"content": "{}"}}]})
    return lambda **kwargs: original(llm=base(transport), **kwargs)


@pytest.fixture
def attempt(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "processor", offline_processor())
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "simulation_engine").symlink_to(ENGINE, target_is_directory=True)
    root = tmp_path / "runtime"
    monkeypatch.setattr(api, "launch_simulation_worker", lambda **kw: SimpleNamespace(pid=2**30))
    plan = {"elements": [], "abm": {}, "network": {}, "lifecycle": {"rules": []},
            "run_config": {"run_id": "t021-run", "seed": 7, "decision_points": 1,
                           "ticks_per_decision_point": 1, "continuation_enabled": True,
                           "execution_plan": [{"type": "network_snapshot"}],
                           "reflection_ingestion": {"enabled": False}}}
    aid = api.start_simulation_run(root, repo, "project", plan, continuation_storage_root=tmp_path / "durable")
    return SimulationRunStore(api._run_dir(root, "project", aid))


def reconcile(attempt):
    payload = attempt.read_input()
    return api.reconcile_simulation_run(payload["runtime_root"], payload["repo_root"],
                                        payload["project_id"], payload["attempt_id"])


def files(attempt):
    cont = attempt.read_input()["continuation"]
    return sorted((Path(cont["store_path"]).parent / "backups").glob("*.db"))


def worker(attempt, point):
    def crash(*args, **kwargs):
        os._exit(78)

    state = attempt.read_state()
    identity = SimulationWorkerIdentity(attempt_id=state.attempt_id, worker_instance_id=state.worker_instance_id,
                                       pid=os.getpid(), process_create_time=psutil.Process().create_time(),
                                       host_boot_time=current_host_boot_time(), host_id=current_host_id())
    attempt.attach_worker_identity(identity)
    if point == "before_owner_release":
        ContinuationStore.end_owner_session = crash
    elif point == "before_publish":
        output_store.publish_output = crash
    elif point == "after_publish":
        attempt.write_result = crash
    elif point == "after_result":
        record = attempt.record_progress
        def stop_completed(event, **kwargs):
            if event == "completed":
                crash()
            return record(event, **kwargs)
        attempt.record_progress = stop_completed
    elif point == "after_completed":
        runner.cleanup_completed = crash
    elif point in {"after_unlink", "between_files"}:
        remove = backup_cleanup._remove_listed
        count = 0
        def stop_file(store, row):
            nonlocal count
            if count and point == "between_files":
                crash()
            remove(store, row)
            count += 1
            if point == "after_unlink":
                crash()
        backup_cleanup._remove_listed = stop_file
    with patch.object(runtime, "processor", offline_processor()):
        runner.run_simulation_attempt(attempt, worker_identity=identity)


def assert_clean(source, terminal):
    assert terminal.read_state().status == "completed"
    assert not (terminal.control_dir / backup_cleanup.PENDING).exists()
    assert files(source) == []
    cont = source.read_input()["continuation"]
    assert read_storage_usage(cont).backup_bytes == 0
    with ContinuationStore(cont["store_path"], create=False) as db:
        assert db.backup_records() == [] and db.meta_get(backup_cleanup.PENDING) == "0"
        for row in db.latest_snapshots():
            assert db.snapshot(row["snapshot_id"])
    manifest = terminal.read_state().output_manifest
    from simulation_engine.contracts.contract import simulation_engine_stage_paths
    stage = simulation_engine_stage_paths(source.read_input()["repo_root"], terminal.read_state().run_id).stage_dir
    for entry in manifest["files"]:
        if entry["path"] not in manifest.get("unpublished_files", []):
            assert hashlib.sha256((stage / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]


@pytest.mark.parametrize("point", ["normal", "before_owner_release", "before_publish", "after_publish", "after_result",
                                    "after_completed", "after_unlink", "between_files"])
def test_crash_and_double_reconcile(attempt, point):
    child = subprocess.run([sys.executable, __file__, str(attempt.run_dir), point],
                           capture_output=True, text=True, timeout=25)
    assert child.returncode == (0 if point == "normal" else 78), child.stderr + child.stdout
    if point != "normal":
        assert len(files(attempt)) == (1 if point in {"after_unlink", "between_files"} else 2)
        assert (attempt.control_dir / backup_cleanup.PENDING).is_file()
    for _ in range(2):
        reconcile(attempt)
        assert_clean(attempt, attempt)


@pytest.mark.parametrize("recover_retry", [False, True])
def test_finalization_only(attempt, recover_retry):
    attempt.update_state(status="starting", phase="starting")
    with patch.object(output_store, "publish_output", side_effect=OSError("publication fault")):
        runner.run_simulation_attempt(attempt)
    assert attempt.read_state().status == "failed" and len(files(attempt)) == 2
    p = attempt.read_input()
    retry_id = api.retry_simulation_finalization(p["runtime_root"], p["repo_root"], "project", p["attempt_id"])
    retry = SimulationRunStore(attempt.run_dir.parent / retry_id)
    assert "continuation" not in retry.read_input()
    retry.update_state(status="starting", phase="starting")
    if recover_retry:
        child = subprocess.run([sys.executable, __file__, str(retry.run_dir), "after_result"],
                               capture_output=True, text=True, timeout=25)
        assert child.returncode == 78, child.stderr
        assert len(files(attempt)) == 2
        reconcile(retry)
    else:
        runner.run_simulation_attempt(retry)
    assert_clean(attempt, retry)


@pytest.fixture
def pending(attempt):
    attempt.update_state(status="starting", phase="starting")
    with patch.object(runner, "cleanup_completed"):
        runner.run_simulation_attempt(attempt)
    assert attempt.read_state().status == "completed" and len(files(attempt)) == 2
    return attempt


@pytest.mark.parametrize("case", ["outside", "symlink", "foreign", "unlisted", "orphan_tmp",
                                  "missing", "permission", "directory_link", "owner", "superseded", "result", "journal", "companion", "wrong_runtime"])
def test_safety_and_retry(pending, case, monkeypatch, caplog):
    path, second = files(pending)
    cont = pending.read_input()["continuation"]
    marker = pending.control_dir / backup_cleanup.PENDING
    another = path.parent.parent / "other.db"
    if case == "outside":
        with sqlite3.connect(cont["store_path"]) as conn:
            conn.execute("UPDATE backups SET path=? WHERE path=?", (str(another), str(path)))
        another.write_bytes(b"outside")
    elif case == "symlink":
        path.rename(another)
        path.symlink_to(another)
    elif case == "foreign":
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("UPDATE meta SET value='foreign' WHERE key='lineage_id'")
    elif case == "directory_link":
        path.parent.rename(another)
        path.parent.symlink_to(another, target_is_directory=True)
    elif case == "permission":
        original_remove = backup_cleanup._remove_listed
        monkeypatch.setattr(backup_cleanup, "_remove_listed", lambda *args: (_ for _ in ()).throw(PermissionError()))
    elif case == "wrong_runtime":
        payload = pending.read_input()
        payload["runtime_root"] += "-other"
        pending.input_path.unlink()
        pending.create_input(payload)
    elif case == "companion":
        Path(str(path) + "-wal").write_bytes(b"retain")
    elif case == "superseded":
        with ContinuationStore(cont["store_path"], create=False) as db:
            db.record_control("launch_intent", {"attempt_id": "another-attempt"}, admin=True)
    elif case == "owner":
        with ContinuationStore(cont["store_path"], create=False) as db:
            db.begin_owner_session({"session_id": "new-owner"})
    elif case in {"result", "journal"}:
        target = pending.result_path if case == "result" else pending.run_dir / "publication.json"
        obj = json.loads(target.read_text())
        obj["attempt_id"] = "different"
        target.write_text(json.dumps(obj))
    elif case in {"unlisted", "orphan_tmp"}:
        another = path.parent / ("continuation_backup_20000101T000000000000Z.db" if case == "unlisted"
                                 else ".continuation_backup_orphan.tmp")
        another.write_bytes(b"retain")
    elif case == "missing":
        path.unlink()
    if case == "wrong_runtime":
        p = pending.read_input()
        api.reconcile_simulation_run(Path(p["runtime_root"].removesuffix("-other")), p["repo_root"],
                                     p["project_id"], p["attempt_id"])
    else:
        reconcile(pending)
    assert pending.read_state().status == "completed"
    if case in {"unlisted", "orphan_tmp", "missing"}:
        assert not marker.exists()
        assert not second.exists()
        if case != "missing":
            assert another.read_bytes() == b"retain"
    else:
        assert marker.is_file() and path.exists() and second.exists()
        with ContinuationStore(cont["store_path"], create=False) as db:
            assert db.meta_get(backup_cleanup.PENDING) == "1" and len(db.backup_records()) == 2
        assert "cleanup pending" in caplog.text
        if case == "permission":
            monkeypatch.setattr(backup_cleanup, "_remove_listed", original_remove)
            reconcile(pending)
            assert_clean(pending, pending)


@pytest.mark.parametrize("status", sorted(LIFECYCLE_STATUSES - {"completed"}))
def test_non_success_states_keep_files(attempt, status):
    cont = attempt.read_input()["continuation"]
    with ContinuationStore(cont["store_path"], create=False) as db:
        path = db.create_verified_backup(db.path.parent / "backups")
    if status == "running":
        attempt.update_state(status="starting", phase="starting")
    if status == "continued":
        attempt.update_state(status="paused", phase="paused")
    attempt.update_state(status=status, phase=status)
    backup_cleanup.cleanup_completed(attempt, runtime_root=attempt.read_input()["runtime_root"])
    assert path.is_file()


def test_historical_completed_attempt(attempt):
    attempt.update_state(status="starting", phase="starting")
    p = attempt.read_input()
    del p["continuation"]["cleanup_after_publish"]
    attempt.input_path.unlink()
    attempt.create_input(p)
    (attempt.control_dir / backup_cleanup.PENDING).unlink()
    runner.run_simulation_attempt(attempt)
    assert reconcile(attempt).status == "completed" and len(files(attempt)) == 2


def test_busy_domain_defers_then_retries(pending):
    from filelock import FileLock
    p = pending.read_input()
    domain = Path(p["runtime_root"]) / "simulation_headless" / "domain_locks" / "t021-run.lock"
    with FileLock(str(domain)):
        assert reconcile(pending).status == "completed"
        assert len(files(pending)) == 2
    reconcile(pending)
    assert_clean(pending, pending)


@pytest.mark.parametrize("pause", [False, True], ids=["uninterrupted", "continue"])
def test_published_scientific_hashes_match_a151826(tmp_path, monkeypatch, pause):
    from continuation_offline_worker import launch, plan
    from simulation_engine.contracts.contract import simulation_engine_stage_paths

    def wait_for(store, condition):
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            if condition():
                return
            if store.read_state().status in {"failed", "needs_attention", "cancelled"}:
                break
            time.sleep(.03)
        pytest.fail(str(store.read_state().to_dict()))

    monkeypatch.setattr(api, "launch_simulation_worker", launch)
    monkeypatch.setenv("CHECKPOINT_FIXTURE_FORMAT", "chunked_v2")
    monkeypatch.setenv("CHECKPOINT_FIXTURE_DELAY", "0.035")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "simulation_engine").symlink_to(ENGINE, target_is_directory=True)
    root = tmp_path / "runtime"
    aid = api.start_simulation_run(root, repo, "project", plan(), continuation_storage_root=tmp_path / "durable")
    attempt = SimulationRunStore(api._run_dir(root, "project", aid))
    if pause:
        wait_for(attempt, lambda: attempt.read_state().status == "running")
        api.request_simulation_pause(root, "project", aid)
        wait_for(attempt, lambda: attempt.read_state().status == "paused" and attempt.worker_exit_path.exists())
        aid = api.continue_simulation_run(root, repo, "project", aid)
        attempt = SimulationRunStore(api._run_dir(root, "project", aid))
    wait_for(attempt, lambda: attempt.read_state().status == "completed" and attempt.worker_exit_path.exists())
    report = api.load_completed_simulation_report(root, "project", aid)
    decisions = json.dumps(report["decision_points"], sort_keys=True, separators=(",", ":")).encode()
    stage = simulation_engine_stage_paths(repo, report["run_id"]).stage_dir
    reflection = stage / "canonical" / f"reflection_signals_simulation_engine_{report['run_id']}.json"
    # Golden hashes from the same two-agent offline fixture on the pre-change engine.
    assert hashlib.sha256(decisions).hexdigest() == "cb1c1026ddcceb35193506076a89724d8e2b47f522641f0a26112ea406377d0e"
    assert hashlib.sha256(reflection.read_bytes()).hexdigest() == "d9544f447e07ebf24a274833e0b54715467f0f502b4bc65d4cdb63f700a5db3c"
    assert_clean(attempt, attempt)


if __name__ == "__main__":
    worker(SimulationRunStore(Path(sys.argv[1])), sys.argv[2])
