"""Required design saves at launch, with no artifact work during execution."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import logging
from pathlib import Path
import threading
from types import SimpleNamespace
from uuid import uuid4

import pytest

from simulation_engine.headless import api
from simulation_engine.headless.atomic_io import json_fingerprint
from simulation_engine.headless.run_store import SimulationRunStore, SimulationRunStoreError
from test_simulation_headless_worker import _plan
from test_simulation_run_state import _interface_function


def test_save_precedes_worker_creation_and_is_checksummed(tmp_path, monkeypatch):
    calls = []
    def save():
        calls.append("save")
        assert not (api._project_runtime(tmp_path, "p") / "runs").exists()
        return "design-123"
    def launch(**kwargs):
        calls.append("launch")
        payload = SimulationRunStore(kwargs["run_dir"]).read_input()
        assert payload["design_artifact_id"] == "design-123"
        assert payload["input_fingerprint"] == json_fingerprint(_plan())
        return SimpleNamespace(pid=99999999)
    monkeypatch.setattr(api, "launch_simulation_worker", launch)
    attempt = api.start_simulation_run(tmp_path, tmp_path, "p", _plan(), save_design_artifact=save)
    assert calls == ["save", "launch"]
    store = SimulationRunStore(api._run_dir(tmp_path, "p", attempt))
    payload = json.loads(store.input_path.read_text())
    payload["design_artifact_id"] = "different-design"
    store.input_path.write_text(json.dumps(payload))
    with pytest.raises(SimulationRunStoreError, match="envelope fingerprint"):
        store.read_input()


def test_save_failure_creates_no_attempt_or_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "launch_simulation_worker", lambda **kwargs: pytest.fail("worker launched"))
    def save():
        raise OSError("artifact storage unavailable")
    with pytest.raises(OSError, match="artifact storage"):
        api.start_simulation_run(tmp_path, tmp_path, "p", _plan(), save_design_artifact=save)
    assert not (api._project_runtime(tmp_path, "p") / "runs").exists()
    assert api.read_active_simulation_attempt_id(tmp_path, "p") is None


@pytest.mark.parametrize("plan,project", [({**_plan(), "api_key": "secret"}, "p"), (_plan(), "../p")])
def test_invalid_launch_does_not_save(tmp_path, plan, project):
    with pytest.raises(ValueError):
        api.start_simulation_run(tmp_path, tmp_path, project, plan,
            save_design_artifact=lambda: pytest.fail("invalid launch saved an artifact"))


def test_concurrent_clicks_save_and_launch_only_once(tmp_path, monkeypatch):
    calls, gate = [], threading.Barrier(2)
    monkeypatch.setattr(api, "reconcile_simulation_run", lambda *args: None)
    def launch(**kwargs):
        calls.append("launch")
        return SimpleNamespace(pid=99999999)
    monkeypatch.setattr(api, "launch_simulation_worker", launch)
    def save():
        calls.append("save")
        return str(uuid4())
    def click():
        gate.wait(timeout=2)
        try:
            return api.start_simulation_run(tmp_path, tmp_path, "p", _plan(), save_design_artifact=save)
        except RuntimeError as exc:
            return str(exc)
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: click(), range(2)))
    assert calls == ["save", "launch"]
    assert sum("already active" in result for result in results) == 1


def test_launch_failure_preserves_reference_and_computation_retry_reuses_it(tmp_path, monkeypatch):
    saves = []
    def save():
        saves.append("design-123")
        return saves[-1]
    def failed_launch(**kwargs):
        raise OSError("worker launch unavailable")
    monkeypatch.setattr(api, "launch_simulation_worker", failed_launch)
    first = api.start_simulation_run(tmp_path, tmp_path, "p", _plan(), save_design_artifact=save)
    store = SimulationRunStore(api._run_dir(tmp_path, "p", first))
    assert store.read_state().status == "failed"
    assert store.read_input()["design_artifact_id"] == "design-123"
    retry = api.retry_simulation_run(tmp_path, tmp_path, "p", first)
    retried = SimulationRunStore(api._run_dir(tmp_path, "p", retry))
    assert retried.read_input()["design_artifact_id"] == "design-123"
    assert retried.read_input()["step_0_plan"] == store.read_input()["step_0_plan"]
    assert saves == ["design-123"]


def test_finalization_retry_inherits_reference(tmp_path, monkeypatch):
    from test_simulation_result_recovery import modern_store, install_processor
    from simulation_engine.headless import runner
    store, repo, root, _ = modern_store(tmp_path)
    payload = store.read_input()
    payload["design_artifact_id"] = "design-finalization"
    store.input_path.unlink()
    store.create_input(payload)
    install_processor(monkeypatch)
    with monkeypatch.context() as failure:
        def fail_verify(**kwargs):
            raise ValueError("verification unavailable")
        failure.setattr(runner, "verify_success_output", fail_verify)
        runner.run_simulation_attempt(store)
    assert store.read_state().error["finalization_available"]
    monkeypatch.setattr(api, "launch_simulation_worker", lambda **kwargs: SimpleNamespace(pid=99999999))
    attempt = api.retry_simulation_finalization(root, repo, "project-test", store.read_state().attempt_id)
    retry = SimulationRunStore(api._run_dir(root, "project-test", attempt))
    assert retry.read_input()["design_artifact_id"] == "design-finalization"
    assert retry.read_input()["operation"] == "finalize_only"


class Session(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def ui_harness(tmp_path):
    session = Session(active_project="p")
    snapshots, launches, issues, notices = [], [], [], []
    snapshot = SimpleNamespace(status="ready", source_run_id=_plan()["run_config"]["run_id"])
    def save(value, **kwargs):
        snapshots.append((value, kwargs))
        return SimpleNamespace(artifact_id=str(uuid4()), path=tmp_path / "saved.json")
    def start(*args, save_design_artifact, **options):
        artifact_id = save_design_artifact()
        launches.append((args, artifact_id))
        return "attempt-1"
    namespace = dict(
        Any=object, datetime=datetime, uuid4=uuid4,
        st=SimpleNamespace(session_state=session),
        logger=logging.getLogger(__name__), ACTIVE_SIMULATION_PROJECT_KEY="active_project",
        ARTIFACT_REPOSITORY=SimpleNamespace(runtime_root=tmp_path, save=save), PACKAGE_ROOT=tmp_path,
        _simulation_run_is_ready=lambda: True,
        build_step_0_plan=_plan, _serialize_simulation_design_artifact=lambda: snapshot,
        start_simulation_run=start, render_issue=lambda *args: issues.append(args),
        read_run_preferences=lambda *args: SimpleNamespace(storage_root=str(tmp_path / "continuation"), watcher_enabled=True),
        _set_simulation_project_notice=notices.append,
    )
    funcs = [_interface_function("_default_run_artifact_name"), _interface_function("_run_simulation_from_ui")]
    exec(compile(ast.Module(body=funcs, type_ignores=[]), "run_ui", "exec"), namespace)
    return namespace, session, snapshots, launches, issues, notices


def test_ui_forwards_saved_run_preferences_to_launch(tmp_path):
    ns, _, _, _, _, _ = ui_harness(tmp_path)
    options = []
    def launch(*args, save_design_artifact, **kwargs):
        options.append(kwargs)
        save_design_artifact()
        return 'attempt-1'
    ns['start_simulation_run'] = launch
    ns['read_run_preferences'] = lambda *args: SimpleNamespace(
        storage_root=str(tmp_path / 'chosen'), watcher_enabled=False)
    assert ns['_run_simulation_from_ui']() == 'attempt-1'
    assert options == [{'continuation_storage_root': str(tmp_path / 'chosen'), 'watcher_enabled': False}]


def test_ui_saves_ready_snapshot_with_unique_name_and_no_rerun(tmp_path):
    ns, session, snapshots, launches, issues, notices = ui_harness(tmp_path)
    assert ns["_run_simulation_from_ui"]() == "attempt-1"
    assert session.last_saved_artifact_path == str(tmp_path / "saved.json")
    assert notices == ["Settings artifact saved."]
    assert snapshots[0][0].status == "ready"
    assert snapshots[0][1]["project_id"] == "p"
    assert snapshots[0][1]["name"].startswith("Run settings · ")
    assert not issues
    # A separate accepted Run action must create another named snapshot.
    ns["_run_simulation_from_ui"]()
    assert len(snapshots) == len(launches) == 2
    assert snapshots[0][1]["name"] != snapshots[1][1]["name"]


@pytest.mark.parametrize("failure", ["not_ready", "no_project", "mismatched_run", "draft", "serialization", "save"])
def test_ui_invalid_design_or_save_failure_never_launches(tmp_path, failure):
    ns, session, snapshots, launches, issues, notices = ui_harness(tmp_path)
    def fail(*args, **kwargs):
        raise OSError("unavailable")
    if failure == "not_ready":
        ns["_simulation_run_is_ready"] = lambda: False
    elif failure == "no_project":
        session.active_project = ""
        ns["build_step_0_plan"] = lambda: pytest.fail("built plan without project")
    elif failure in {"mismatched_run", "draft"}:
        ns["_serialize_simulation_design_artifact"] = lambda: SimpleNamespace(
            status="draft" if failure == "draft" else "ready",
            source_run_id="wrong" if failure == "mismatched_run" else _plan()["run_config"]["run_id"])
    elif failure == "serialization":
        ns["_serialize_simulation_design_artifact"] = fail
    else:
        ns["ARTIFACT_REPOSITORY"].save = fail
    assert ns["_run_simulation_from_ui"]() is None
    assert not snapshots and not launches and not notices
    if failure not in {"not_ready", "no_project"}:
        assert session.simulation_last_run_error == "Settings artifact could not be saved. Simulation was not started."
        assert issues[-1] == ("error", "Settings artifact could not be saved", "Simulation was not started.")


def test_ui_retains_saved_artifact_when_attempt_creation_fails(tmp_path):
    ns, session, snapshots, launches, issues, notices = ui_harness(tmp_path)
    def start(*args, save_design_artifact, **options):
        save_design_artifact()
        raise OSError("attempt storage unavailable")
    ns["start_simulation_run"] = start
    assert ns["_run_simulation_from_ui"]() is None
    assert len(snapshots) == 1
    assert session.last_saved_artifact_path == str(tmp_path / "saved.json")
    assert "artifact was saved" in issues[-1][-1]


def test_ui_bookkeeping_failure_does_not_reclassify_committed_run(tmp_path):
    ns, session, snapshots, launches, issues, notices = ui_harness(tmp_path)
    def fail_notice(*args):
        raise RuntimeError("UI unavailable")
    ns["_set_simulation_project_notice"] = fail_notice
    assert ns["_run_simulation_from_ui"]() == "attempt-1"
    assert len(snapshots) == len(launches) == 1
    assert not issues
