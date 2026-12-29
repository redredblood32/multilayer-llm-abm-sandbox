from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import psutil
import pytest

from simulation_engine.contracts.contract import (
    simulation_engine_run_report_path,
    simulation_engine_stage_paths,
    simulation_engine_step_0_plan_path,
)
from simulation_engine.headless import api
from simulation_engine.headless.atomic_io import atomic_write_json, json_fingerprint
from simulation_engine.headless.models import (
    SimulationRunState,
    SimulationWorkerIdentity,
)
from simulation_engine.headless.process_manager import simulation_worker_liveness
from simulation_engine.headless.run_store import (
    SimulationRunStore,
    SimulationRunStoreError,
    utc_now_iso,
)
from simulation_engine.headless.runner import (
    run_simulation_attempt,
    snapshot_pre_attempt_output,
)
from simulation_engine.headless.worker import run_simulation_worker
from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime


def _plan(run_id: str = "headless_test_run") -> dict:
    return {
        "schema_version": "simulation_step_0_plan.v1",
        "run_config": {
            "run_id": run_id,
            "decision_points": 1,
            "ticks_per_decision_point": 1,
        },
        "elements": [],
        "network": {},
        "abm": {},
    }


def _attempt_store(
    root: Path,
    *,
    plan: dict | None = None,
    status: str = "starting",
) -> tuple[SimulationRunStore, Path, Path, dict]:
    repo_root = root / "repo" / "sim"
    runtime_root = root / "artifacts"
    repo_root.mkdir(parents=True)
    frozen = json.loads(json.dumps(plan or _plan()))
    attempt_id = f"simulation_attempt_{uuid4().hex}"
    worker_instance_id = str(uuid4())
    store = SimulationRunStore(
        runtime_root
        / "simulation_headless"
        / "project-test"
        / "runtime"
        / "runs"
        / attempt_id
    )
    payload = {
        "schema_version": "simulation_worker_input.v1",
        "attempt_id": attempt_id,
        "project_id": "project-test",
        "run_id": frozen["run_config"]["run_id"],
        "worker_instance_id": worker_instance_id,
        "repo_root": str(repo_root),
        "runtime_root": str(runtime_root),
        "retries_attempt_id": None,
        "created_at": utc_now_iso(),
        "step_0_plan": frozen,
    }
    fingerprint = store.create_input(payload)
    now = utc_now_iso()
    store.create_state(
        SimulationRunState(
            attempt_id=attempt_id,
            project_id="project-test",
            run_id=frozen["run_config"]["run_id"],
            worker_instance_id=worker_instance_id,
            input_fingerprint=fingerprint,
            revision=0,
            status=status,
            phase=status,
            committed_sequence=0,
            created_at=now,
            updated_at=now,
        )
    )
    return store, repo_root, runtime_root, frozen


def _write_success_artifacts(repo_root: Path, plan: dict, report: dict) -> None:
    run_id = plan["run_config"]["run_id"]
    stage = simulation_engine_stage_paths(repo_root, run_id)
    stage.raw_dir.mkdir(parents=True, exist_ok=True)
    stage.canonical_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(stage.raw_dir / "step_0_plan.json", plan)
    atomic_write_json(simulation_engine_step_0_plan_path(repo_root, run_id), plan)
    atomic_write_json(stage.raw_dir / "run_report.json", report)
    atomic_write_json(simulation_engine_run_report_path(repo_root, run_id), report)


def test_runner_uses_exact_processor_boundary_and_verifies_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, repo_root, runtime_root, frozen = _attempt_store(tmp_path)
    captured: dict[str, object] = {}
    report = {
        "run_id": frozen["run_config"]["run_id"],
        "status": "success",
        "decision_points": {},
        "run_summary": {
            "execution_failure_count": 0,
            "execution_failures": [],
        },
    }

    class ProcessorSpy:
        def __init__(self, *, step_0_plan, dashboard) -> None:
            captured["step_0_plan"] = step_0_plan
            captured["dashboard"] = dashboard

        def run(self) -> dict:
            captured["run_calls"] = int(captured.get("run_calls", 0)) + 1
            _write_success_artifacts(repo_root, frozen, report)
            return report

    monkeypatch.setattr(runtime, "processor", ProcessorSpy)
    run_simulation_attempt(store)

    state = store.read_state()
    assert state.status == "completed"
    assert captured == {
        "step_0_plan": frozen,
        "dashboard": None,
        "run_calls": 1,
    }
    assert store.read_input()["step_0_plan"] == frozen
    assert store.read_input()["input_fingerprint"] == json_fingerprint(frozen)
    assert json.loads(store.result_path.read_text("utf-8"))["status"] == "completed"
    assert api.load_completed_simulation_report(
        runtime_root,
        "project-test",
        store.read_state().attempt_id,
    ) == report


def test_runner_rejects_forged_success_with_execution_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, repo_root, _runtime_root, frozen = _attempt_store(tmp_path)
    report = {
        "run_id": frozen["run_config"]["run_id"],
        "status": "success",
        "decision_points": {
            "1": {
                "ok": False,
                "ticks": {},
            }
        },
        "run_summary": {
            "execution_failure_count": 1,
            "execution_failures": [
                {"scope": "step", "error": "silently_failed"}
            ],
        },
    }

    class ForgedSuccessProcessor:
        def __init__(self, *, step_0_plan, dashboard) -> None:
            assert step_0_plan == frozen
            assert dashboard is None

        def run(self) -> dict:
            _write_success_artifacts(repo_root, frozen, report)
            return report

    monkeypatch.setattr(runtime, "processor", ForgedSuccessProcessor)

    run_simulation_attempt(store)

    assert store.read_state().status == "failed"
    result = json.loads(store.result_path.read_text("utf-8"))
    assert result["status"] == "failed"
    assert result["error"]["type"] == "failed"
    assert "execution failures" in result["error"]["message"]


def test_progress_storage_failure_does_not_change_processor_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, repo_root, _runtime_root, frozen = _attempt_store(tmp_path)
    captured: dict[str, object] = {}
    report = {
        "run_id": frozen["run_config"]["run_id"],
        "status": "success",
        "decision_points": {},
        "run_summary": {
            "execution_failure_count": 0,
            "execution_failures": [],
        },
    }

    def fail_progress(*_args, **_kwargs):
        raise OSError("progress storage unavailable")

    monkeypatch.setattr(store, "mutate_progress_snapshot", fail_progress)

    class ProcessorSpy:
        def __init__(self, *, step_0_plan, dashboard) -> None:
            captured["step_0_plan"] = step_0_plan
            captured["dashboard"] = dashboard

        def run(self) -> dict:
            captured["run_calls"] = 1
            _write_success_artifacts(repo_root, frozen, report)
            return report

    monkeypatch.setattr(runtime, "processor", ProcessorSpy)
    run_simulation_attempt(store)

    assert store.read_state().status == "completed"
    assert captured == {
        "step_0_plan": frozen,
        "dashboard": None,
        "run_calls": 1,
    }


def test_failed_attempt_restores_preexisting_output_byte_for_byte(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, repo_root, _runtime_root, frozen = _attempt_store(tmp_path)
    stage = simulation_engine_stage_paths(
        repo_root,
        frozen["run_config"]["run_id"],
    ).stage_dir
    previous = {
        "raw/run_state.json": b'{"old":true}\n',
        "canonical/prior.json": b"prior-canonical\x00bytes",
        "raw/stale/legacy.json": b"legacy",
    }
    for relative, content in previous.items():
        path = stage / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    class FailingProcessor:
        def __init__(self, *, step_0_plan, dashboard) -> None:
            assert step_0_plan == frozen
            assert dashboard is None

        def run(self) -> dict:
            (stage / "raw" / "run_state.json").write_bytes(b"overwritten")
            (stage / "canonical" / "new.json").write_bytes(b"partial")
            (stage / "raw" / "stale" / "legacy.json").unlink()
            raise RuntimeError("provider failed")

    monkeypatch.setattr(runtime, "processor", FailingProcessor)
    run_simulation_attempt(store)

    assert store.read_state().status == "failed"
    observed = {
        path.relative_to(stage).as_posix(): path.read_bytes()
        for path in stage.rglob("*")
        if path.is_file()
    }
    assert observed == previous
    assert json.loads(store.result_path.read_text("utf-8"))["restoration"] == {
        "restored": True,
        "files": len(previous),
    }


def test_cancel_before_backend_start_is_idempotent_and_restores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, repo_root, _runtime_root, frozen = _attempt_store(tmp_path)
    stage = simulation_engine_stage_paths(
        repo_root,
        frozen["run_config"]["run_id"],
    ).stage_dir
    prior = stage / "canonical" / "prior.json"
    prior.parent.mkdir(parents=True, exist_ok=True)
    prior.write_bytes(b"valid-prior")
    constructed = False

    class MustNotStart:
        def __init__(self, **_kwargs) -> None:
            nonlocal constructed
            constructed = True

    monkeypatch.setattr(runtime, "processor", MustNotStart)
    assert store.request_cancel(attempt_id=store.read_state().attempt_id) is True
    assert store.request_cancel(attempt_id=store.read_state().attempt_id) is True
    run_simulation_attempt(store)

    assert constructed is False
    assert store.read_state().status == "cancelled"
    assert prior.read_bytes() == b"valid-prior"
    assert store.cancel_path.is_file()


def test_control_thread_interrupts_backend_and_restores_partial_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, repo_root, _runtime_root, frozen = _attempt_store(tmp_path)
    stage = simulation_engine_stage_paths(
        repo_root,
        frozen["run_config"]["run_id"],
    ).stage_dir
    prior = stage / "raw" / "prior.json"
    prior.parent.mkdir(parents=True, exist_ok=True)
    prior.write_bytes(b"prior")
    entered_backend = threading.Event()

    class BlockingProcessor:
        def __init__(self, *, step_0_plan, dashboard) -> None:
            assert step_0_plan == frozen
            assert dashboard is None

        def run(self) -> dict:
            (stage / "raw" / "partial.json").write_bytes(b"partial")
            prior.write_bytes(b"overwritten")
            entered_backend.set()
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                time.sleep(0.05)
            pytest.fail("Worker did not interrupt the blocking backend within 20 seconds")

    monkeypatch.setattr(runtime, "processor", BlockingProcessor)

    def cancel() -> None:
        assert entered_backend.wait(timeout=5)
        store.request_cancel(attempt_id=store.read_state().attempt_id)

    canceller = threading.Thread(target=cancel, daemon=True)
    # Match worker.main even when pytest inherits SIG_IGN from a background shell.
    import signal
    from simulation_engine.headless.worker import _signal_interrupt

    previous = signal.signal(signal.SIGINT, _signal_interrupt)
    try:
        canceller.start()
        run_simulation_worker(store.run_dir)
    finally:
        signal.signal(signal.SIGINT, previous)
        canceller.join(timeout=5)

    assert not canceller.is_alive()
    assert store.read_state().status == "cancelled"
    assert prior.read_bytes() == b"prior"
    assert not (stage / "raw" / "partial.json").exists()


def test_cancel_is_rejected_once_success_verification_has_started(
    tmp_path: Path,
) -> None:
    store, _repo_root, _runtime_root, _frozen = _attempt_store(tmp_path)
    store.record_progress(
        "running",
        state_changes={"status": "running", "phase": "processor"},
    )
    store.record_progress(
        "verifying",
        state_changes={"status": "running", "phase": "verifying"},
    )
    assert store.request_cancel(attempt_id=store.read_state().attempt_id) is False
    assert not store.cancel_path.exists()


@pytest.mark.parametrize("legacy", [False, True])
def test_retry_reuses_exact_frozen_input_with_new_attempt_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
) -> None:
    runtime_root = tmp_path / "runtime"
    repo_root = tmp_path / "repo" / "sim"
    repo_root.mkdir(parents=True)

    def fake_create(
        runtime_root_arg,
        repo_root_arg,
        project_id,
        *,
        step_0_plan,
        run_id,
        retries_attempt_id,
    ) -> str:
        attempt_id = f"simulation_attempt_{uuid4().hex}"
        store, _repo, _runtime, _frozen = _attempt_store(
            tmp_path / attempt_id,
            plan=step_0_plan,
            status="failed",
        )
        target = (
            runtime_root
            / "simulation_headless"
            / project_id
            / "runtime"
            / "runs"
            / attempt_id
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        store.run_dir.rename(target)
        moved = SimulationRunStore(target)
        state = moved.read_state()
        payload = moved.read_input(expected_fingerprint=state.input_fingerprint)
        payload["attempt_id"] = attempt_id
        payload["project_id"] = project_id
        payload["repo_root"] = str(repo_root_arg)
        payload["runtime_root"] = str(runtime_root_arg)
        payload["retries_attempt_id"] = retries_attempt_id
        payload["worker_instance_id"] = state.worker_instance_id
        moved.input_path.unlink()
        moved.create_input(payload)
        state_payload = state.to_dict()
        state_payload.update(
            attempt_id=attempt_id,
            project_id=project_id,
            run_id=run_id,
            retries_attempt_id=retries_attempt_id,
        )
        atomic_write_json(moved.state_path, state_payload)
        api._write_active(
            runtime_root_arg,
            project_id=project_id,
            run_id=run_id,
            attempt_id=attempt_id,
        )
        return attempt_id

    monkeypatch.setattr(api, "_create_attempt", fake_create)
    first = (fake_create(runtime_root, repo_root, "project-test", step_0_plan=_plan(),
                         run_id=_plan()["run_config"]["run_id"], retries_attempt_id=None)
             if legacy else api.start_simulation_run(runtime_root, repo_root, "project-test", _plan()))
    prior_store = SimulationRunStore(
        runtime_root
        / "simulation_headless"
        / "project-test"
        / "runtime"
        / "runs"
        / first
    )
    prior = prior_store.read_state()
    assert prior_store.read_input()["step_0_plan"]["run_config"].get("decomposition_contract_version") == (
        None if legacy else "mechanism_decomposition.v2")
    second = api.retry_simulation_run(
        runtime_root,
        repo_root,
        "project-test",
        first,
    )
    retry_store = SimulationRunStore(
        runtime_root
        / "simulation_headless"
        / "project-test"
        / "runtime"
        / "runs"
        / second
    )
    retried = retry_store.read_state()

    assert first != second
    assert retried.retries_attempt_id == first
    assert retried.input_fingerprint == prior.input_fingerprint
    assert retry_store.read_input()["step_0_plan"] == prior_store.read_input()["step_0_plan"]


@pytest.mark.parametrize(
    "secret_plan",
    [
        {**_plan(), "api_key": "abc"},
        {**_plan(), "nested": {"authorization": "Bearer hidden"}},
        {**_plan(), "nested": ["sk-secretvalue"]},
    ],
)
def test_start_rejects_credentials_before_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    secret_plan: dict,
) -> None:
    launched = False

    def launch(**_kwargs):
        nonlocal launched
        launched = True

    monkeypatch.setattr(api, "launch_simulation_worker", launch)
    with pytest.raises(ValueError, match="Credential"):
        api.start_simulation_run(tmp_path, tmp_path, "project-test", secret_plan)
    assert launched is False


def test_input_envelope_rejects_repo_root_tampering(tmp_path: Path) -> None:
    store, _repo_root, _runtime_root, _frozen = _attempt_store(tmp_path)
    payload = json.loads(store.input_path.read_text("utf-8"))
    payload["repo_root"] = str(tmp_path / "outside")
    atomic_write_json(store.input_path, payload)

    with pytest.raises(SimulationRunStoreError, match="envelope fingerprint"):
        store.read_input()


def test_snapshot_rejects_symlinks_inside_public_output(tmp_path: Path) -> None:
    store, repo_root, _runtime_root, frozen = _attempt_store(tmp_path)
    stage = simulation_engine_stage_paths(
        repo_root,
        frozen["run_config"]["run_id"],
    ).stage_dir
    stage.mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    (stage / "unsafe-link").symlink_to(outside)

    with pytest.raises(ValueError, match="symbolic links"):
        snapshot_pre_attempt_output(
            store,
            repo_root=repo_root,
            run_id=frozen["run_config"]["run_id"],
        )


def test_liveness_rejects_pid_creation_time_reuse(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    identity = SimulationWorkerIdentity(
        attempt_id="simulation_attempt_test",
        worker_instance_id="worker-test",
        pid=os.getpid(),
        process_create_time=1.0,
        host_boot_time=2.0,
    )
    monkeypatch.setattr(
        "simulation_engine.headless.process_manager.current_host_boot_time",
        lambda: 2.0,
    )
    monkeypatch.setattr(
        "simulation_engine.headless.process_manager.psutil.Process",
        lambda _pid: SimpleNamespace(
            status=lambda: psutil.STATUS_RUNNING,
            create_time=lambda: 3.0,
        ),
    )
    result = simulation_worker_liveness(identity, run_dir=tmp_path)
    assert result.status == "dead"
    assert result.reason == "process_creation_time_mismatch"
