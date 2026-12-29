"""Exercise the compatibility protocol with actual workers in temporary projects."""
import hashlib
import json
import os
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import pytest
from shared_json_io import load_json

from pre_simulation.pathway_builder.headless import api, pause
from pre_simulation.pathway_builder.headless.run_store import PathwayRunStore
from pre_simulation.pathway_builder.retrieval.chat_rag import enumerate_pathways
from pre_simulation.shared.project_manager import PreSimulationProjectStore
from test_pathway_builder_headless_runtime import _request


# Loaded by the child interpreter only. The worker entry point, signal handler,
# controller, scoring/review batches, storage, and publication are production code.
BOOTSTRAP = """
import json, os, time
from pathlib import Path
from test_pathway_builder_headless_runtime import _offline_transports, execution_runtime
root = Path(os.environ["PATHWAY_REPLAY"])
def gate(kind, payload):
    with (root / "calls").open("a") as stream:
        stream.write(json.dumps([kind, payload]) + "\\n")
    latch = root / ("hold-" + kind)
    if latch.exists():
        (root / ("entered-" + kind)).touch()
        deadline = time.monotonic() + 30
        while latch.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert not latch.exists(), kind
offline = _offline_transports(root / "projects", gate)
offline.__enter__()
execution_runtime.CLASSIFIER_CONFIRMATION_REQUEST_THRESHOLD = 0
from pre_simulation.pathway_builder.headless import runner
publish = runner.publish_pathway_order_batch
def publish_with_gate(*args, **kwargs):
    result = publish(*args, **kwargs)
    gate("published", [])
    return result
runner.publish_pathway_order_batch = publish_with_gate
"""


def wait_for(check, store=None):
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        if store and store.read_state().is_terminal and store.read_state().status != "completed":
            pytest.fail(str(store.read_state().error))
        time.sleep(.04)
    pytest.fail(f"Worker did not reach checkpoint: {store.read_state() if store else check}")


def test_detached_pause_replay(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    store = PreSimulationProjectStore(tmp_path / "projects")
    store.ensure_default_project()
    hook = tmp_path / "bootstrap"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(BOOTSTRAP)
    monkeypatch.setenv("PATHWAY_REPLAY", str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([
        str(hook), str(root / "tests"), str(root), os.environ.get("PYTHONPATH", "")
    ]))

    request = _request(depth_ceiling=3).to_dict()
    request["require_activation_confirmation"] = True
    request["orders"][0]["requirements"]["algo2_settings"].update(
        max_reasonings_per_group=2, analyze_within_group=True, population_qwen_only=False
    )
    processes = []
    launch = api.launch_pathway_worker
    def tracked_launch(**kwargs):
        # Use an untouched source tree for the first attempt when supplied.
        if not processes and os.environ.get("PATHWAY_LEGACY_ROOT"):
            kwargs["cwd"] = Path(os.environ["PATHWAY_LEGACY_ROOT"])
            with mock.patch.dict(os.environ, {"PYTHONPATH": os.environ["PYTHONPATH"].replace(
                os.pathsep + str(root) + os.pathsep, os.pathsep + str(kwargs["cwd"]) + os.pathsep
            )}):
                process = launch(**kwargs)
        else:
            process = launch(**kwargs)
        processes.append(process)
        return process
    monkeypatch.setattr(api, "launch_pathway_worker", tracked_launch)
    for kind in ["generation", "review", "flat_full_audit", "classifier", "published"]:
        (tmp_path / ("hold-" + kind)).touch()
    def run(attempt):
        return PathwayRunStore(api._run_dir(store, "1", attempt))
    def view(attempt):
        return api.read_pathway_run_view(store, "1", attempt)
    hashes = {}
    def verify_artifacts():
        files = [p for p in tmp_path.glob("projects/**/runs/*/**/*.json.gz")
                 if any(part in p.parts for part in ["generation", "reduction", "audit"])]
        current = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        assert hashes.items() <= current.items()
        hashes.update(current)
    def pause_resume(attempt, latch=None):
        original = run(attempt)
        frozen = original.input_path.read_bytes()
        worker = processes[-1]
        for _ in range(2 if latch else 1):
            api.request_pathway_pause(store, "1", attempt)
        marker = json.loads(original.pause_path.read_text())
        assert marker["worker_identity"]["pid"] == worker.pid
        if latch:
            assert view(attempt).pause_status == "pausing"
            with pytest.raises(RuntimeError, match="Pause already requested"):
                api.request_pathway_cancel(store, "1", attempt)
            (tmp_path / ("hold-" + latch)).unlink()
        assert worker.wait(timeout=25) == 0
        assert store.load_project("1").execution_lock is None
        assert view(attempt).pause_status == "paused"
        assert original.read_state().error["type"] == "controlled_shutdown"
        verify_artifacts()
        count = len(processes)
        with ThreadPoolExecutor(2) as pool:
            children = list(pool.map(lambda _: api.continue_pathway_run(store, "1", attempt), range(2)))
        assert children[0] == children[1] and len(processes) == count + 1
        child = run(children[0])
        assert original.input_path.read_bytes() == frozen
        assert child.read_input()["request"] == original.read_input()["request"]
        assert child.read_state().pathway_batch_id == original.read_state().pathway_batch_id
        assert child.read_state().resumes_attempt_id == attempt
        return children[0]
    try:
        attempt = api.start_pathway_run(store, "1", request)
        for kind in ["generation", "review", "flat_full_audit"]:
            wait_for((tmp_path / ("entered-" + kind)).exists, run(attempt))
            attempt = pause_resume(attempt, kind)
        assert any("reduction" in p.parts for p in hashes)
        for gate in ["classifier_workload", "publication_activation"]:
            if gate == "publication_activation":
                wait_for((tmp_path / "entered-classifier").exists, run(attempt))
                attempt = pause_resume(attempt, "classifier")
            parent = run(attempt)
            pending = wait_for(lambda: parent.read_state().pending_confirmation, parent)
            assert pending["kind"] == gate
            attempt = pause_resume(attempt)
            child = run(attempt)
            restored = wait_for(lambda: child.read_state().pending_confirmation, child)
            assert restored["kind"] == gate and restored["confirmation_id"] != pending["confirmation_id"]
            assert restored.get("workload") == pending.get("workload")
            assert store.load_publication("1", "pathway_builder", required=False) is None
            confirm = (api.confirm_pathway_classifier_workload if gate == "classifier_workload"
                       else api.confirm_pathway_publication_activation)
            confirm(store, "1", attempt, restored["confirmation_id"], restored["expected_revision"])
        wait_for((tmp_path / "entered-published").exists, child)
        api.request_pathway_pause(store, "1", attempt)
        (tmp_path / "hold-published").unlink()
        assert processes[-1].wait(timeout=25) == 0
        assert view(attempt).pause_status is None
        assert view(attempt).state.status == "completed"
        verify_artifacts()
        assert len({p.parts[p.parts.index("runs") + 1] for p in hashes}) == 1
        calls = [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]
        assert sorted(len(group) for kind, group in calls if kind == "generation") == [2, 3]
        assert [kind for kind, _ in calls].count("classifier") == 1
        assert [kind for kind, _ in calls].count("flat_full_audit") == 1
        assert len({p.name for p in hashes if "reduction" in p.parts}) == 2
        store.load_publication("1", "pathway_builder", required=True, validate_artifacts=True)
        manifest = load_json(store.publication_artifact_path("1", "pathway_builder", "agent_grounding_manifest"))
        assert len(enumerate_pathways(manifest["agents"][0]["pathways"])) == 4
        assert "Checking warnings" in store.publication_artifact_path("1", "pathway_builder", "pathways_csv").read_text()
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


@pytest.fixture
def owned_attempt(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pre_simulation.pathway_builder.headless.process_manager import LivenessResult

    store = PreSimulationProjectStore(tmp_path / "projects")
    store.ensure_default_project()
    monkeypatch.setattr(api, "launch_pathway_worker", lambda **kw: SimpleNamespace(pid=os.getpid()))
    attempt = api.start_pathway_run(store, "1", _request())
    run = PathwayRunStore(api._run_dir(store, "1", attempt))
    run.update_state(status="running", phase="generation")
    monkeypatch.setattr(pause, "pathway_worker_liveness", lambda *a, **kw: LivenessResult("alive", "verified"))
    signal = mock.Mock()
    monkeypatch.setattr(pause, "signal_pathway_worker", signal)
    return store, attempt, run, signal


@pytest.mark.parametrize("condition", ["cancel", "wrong_attempt", "wrong_owner", "unknown", "completed", "failed"])
def test_conflicting_or_stale_pause_never_signals(owned_attempt, condition, monkeypatch):
    from pre_simulation.pathway_builder.headless.process_manager import LivenessResult
    store, attempt, run, signal = owned_attempt
    if condition == "cancel":
        api.request_pathway_cancel(store, "1", attempt)
    elif condition == "wrong_attempt":
        attempt = "old-attempt"
    elif condition == "wrong_owner":
        pointer = api._active_run_path(store, "1")
        api.atomic_write_json(pointer, {**json.loads(pointer.read_text()), "worker_instance_id": "old-worker"})
    elif condition == "unknown":
        monkeypatch.setattr(pause, "pathway_worker_liveness", lambda *a, **kw: LivenessResult("unknown", "denied"))
    else:
        run.update_state(status=condition, phase=condition)
    with pytest.raises(RuntimeError):
        api.request_pathway_pause(store, "1", attempt)
    signal.assert_not_called()
    assert not run.pause_path.exists()


def test_failed_delivery_and_unrelated_error(owned_attempt):
    store, attempt, run, signal = owned_attempt
    signal.side_effect = PermissionError("denied")
    with pytest.raises(RuntimeError, match="denied"):
        api.request_pathway_pause(store, "1", attempt)
    assert pause.pause_status(store, run, run.read_state()) == "retry"
    signal.side_effect = None
    api.request_pathway_pause(store, "1", attempt)
    api.request_pathway_pause(store, "1", attempt)
    assert signal.call_count == 2
    assert pause.pause_status(store, run, run.read_state()) == "pausing"
    error = {"type": "child_failure", "message": "provider error"}
    state = run.update_state(status="failed", phase="generation", error=error, resumable=True)
    assert api.read_pathway_run_view(store, "1", attempt).state.error == error
    assert pause.pause_status(store, run, state) is None


@pytest.mark.parametrize("mismatch", ["pid_reuse", "boot", "module", "run_dir", "unknown"])
def test_verified_process_handle_refuses_mismatch(owned_attempt, mismatch, monkeypatch):
    from pre_simulation.pathway_builder.headless import process_manager as pm
    from pre_simulation.shared.worker_runtime import process_manager as shared
    _, _, run, _ = owned_attempt
    identity = run.read_state().worker_identity
    process = mock.Mock()
    process.is_running.return_value = True
    process.create_time.return_value = identity.process_create_time + (2 if mismatch == "pid_reuse" else 0)
    command = ["python", "-u", "-m", pm.WORKER_MODULE, "--run-dir", str(run.run_dir)]
    if mismatch == "module":
        command[3] = "different.worker"
    if mismatch == "run_dir":
        command[-1] = str(run.run_dir.parent)
    process.cmdline.return_value = command
    monkeypatch.setattr(pm.psutil, "Process", lambda pid: process)
    boot = mock.Mock(return_value=identity.host_boot_time + (2 if mismatch == "boot" else 0))
    if mismatch == "unknown":
        boot.side_effect = PermissionError()
    monkeypatch.setattr(shared.psutil, "boot_time", boot)
    with pytest.raises(RuntimeError):
        pm.signal_pathway_worker(identity, run_dir=run.run_dir)
    process.send_signal.assert_not_called()


def test_terminal_state_alone_cannot_enable_resume(owned_attempt, monkeypatch):
    from pre_simulation.pathway_builder.headless.process_manager import LivenessResult
    store, attempt, run, _ = owned_attempt
    api.request_pathway_pause(store, "1", attempt)
    state = run.update_state(status="failed", error={"type": "controlled_shutdown"}, resumable=True)
    assert pause.pause_status(store, run, state) == "pausing"
    with pytest.raises(RuntimeError):
        api.continue_pathway_run(store, "1", attempt)
    monkeypatch.setattr(pause, "pathway_worker_liveness", lambda *a, **kw: LivenessResult("dead", "missing"))
    assert pause.pause_status(store, run, state) == "unverified"
    run.write_worker_exit({"attempt_id": attempt, "worker_instance_id": state.worker_instance_id,
                           "status": "failed", "controlled": True})
    assert pause.pause_status(store, run, state) == "unverified"  # project lock still held


def test_windows_pause_only_reaches_matching_worker(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pre_simulation.pathway_builder.headless import process_manager as pm, worker

    store = PreSimulationProjectStore(tmp_path / "projects")
    store.ensure_default_project()
    monkeypatch.setattr(api, "launch_pathway_worker", lambda **kw: SimpleNamespace(pid=os.getpid()))
    attempt = api.start_pathway_run(store, "1", _request())
    run = PathwayRunStore(api._run_dir(store, "1", attempt))
    monkeypatch.setattr(pause, "pathway_worker_liveness", lambda *a, **kw: pm.LivenessResult("alive", "verified"))
    monkeypatch.setattr(worker, "os", SimpleNamespace(name="nt", getpid=os.getpid))
    monkeypatch.setattr(worker, "signal", mock.Mock())
    monkeypatch.setattr(pm, "os", SimpleNamespace(name="nt"))
    observed = []

    def batch(*, shutdown_requested, **kwargs):
        run.update_state(status="running", phase="generation")
        identity = run.read_state().worker_identity
        process = mock.Mock()
        process.create_time.return_value = identity.process_create_time
        process.cmdline.return_value = [
            "python", "-u", "-m", pm.WORKER_MODULE, "--run-dir", str(run.run_dir.resolve())
        ]
        with monkeypatch.context() as patch:
            patch.setattr(pm, "psutil", SimpleNamespace(Process=lambda pid: process))
            patch.setattr(pm, "pathway_worker_liveness", pause.pathway_worker_liveness)
            patch.setattr(pause, "signal_pathway_worker", pm.signal_pathway_worker)
            observed.append(shutdown_requested())
            api.request_pathway_pause(store, "1", attempt)
            process.send_signal.assert_not_called()
            observed.append(shutdown_requested())
        sent = json.loads(run.pause_path.read_text())
        for change in ({"delivery": "requested"}, {"worker_instance_id": "different"},
                       {"worker_identity": {**identity.to_dict(), "pid": -1}}):
            api.atomic_write_json(run.pause_path, {**sent, **change})
            observed.append(shutdown_requested())
        return SimpleNamespace(status="completed", phase="completed", resumable=False,
                               publication_fingerprint=None)

    monkeypatch.setattr(worker, "run_pathway_batch", batch)
    worker.run_pathway_worker(run.run_dir)
    assert observed == [False, True, False, False, False]
