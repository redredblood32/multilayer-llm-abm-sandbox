from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import pytest

from pre_simulation.profile_builder.headless import api
from pre_simulation.profile_builder.headless.runner import run_profile_batch
from pre_simulation.profile_builder.orchestration.order_scheduler import build_profile_order
from pre_simulation.shared.project_manager import (
    ArtifactInput,
    PreSimulationProjectError,
    PreSimulationProjectStore,
)
from pre_simulation.shared.worker_runtime.models import RunState, WorkerIdentity
from pre_simulation.shared.worker_runtime.run_store import RunStore, utc_now_iso


def _order(order_id: str, agent_type: str) -> dict:
    contract = {"compiled_markdown": "contract"}
    return build_profile_order(
        order_id=order_id,
        agent_type=agent_type,
        optimizer_input={"population": {"N": 1}},
        viability_contract=contract,
        rule_review_contract=contract,
        builder_contract=contract,
        confirmed_pruning_rules=[],
    )


def _descriptors() -> dict:
    return {
        role: {
            "provider": "ollama",
            "model": f"{role}-model",
            "timeout": 120,
            "request_kwargs": {},
            "concurrent_requests": 1,
            "api_key_status": "must-not-be-frozen",
        }
        for role in ("rule_designer", "viability", "builder")
    }


def _new_run_store(directory: Path, *, status: str = "starting") -> tuple[RunStore, dict]:
    store = RunStore(directory)
    payload = {
        "schema_version": "profile_headless_input.v1",
        "project_id": "1",
        "project_store_root": str(directory.parent / "projects"),
        "run_id": "run_test",
        "worker_instance_id": "worker_test",
        "execution_token": "local-token",
        "file_store_root": str(directory.parent / "outputs"),
        "orders": [_order("O1", "Researchers")],
        "llm_descriptors": api._normalize_descriptors(_descriptors()),
        "created_at": utc_now_iso(),
    }
    fingerprint = store.create_input(payload)
    now = utc_now_iso()
    store.create_state(
        RunState(
            run_id="run_test",
            project_id="1",
            worker_instance_id="worker_test",
            input_fingerprint=fingerprint,
            revision=0,
            status="queued",
            phase="launching",
            created_at=now,
            updated_at=now,
        )
    )
    if status == "starting":
        store.update_state(status="starting", phase="initializing")
    return store, payload


def test_progress_commit_ignores_partial_jsonl_tail() -> None:
    with TemporaryDirectory() as tmp:
        store, _payload = _new_run_store(Path(tmp) / "run")
        store.update_state(status="running", phase="stage1")
        state, _ = store.append_progress(
            "stage1",
            order_id="O1",
            scheduler_event="order_progress",
            controller_phase="stage1",
            snapshot={"step": 1},
        )
        with (store.progress_dir / "stage1.jsonl").open("ab") as handle:
            handle.write(b'{"sequence":2')
        assert state.committed_sequences["stage1"] == 1
        assert [row["sequence"] for row in store.read_progress("stage1")] == [1]


def test_commands_are_write_once_and_cancellation_precedes_decision() -> None:
    with TemporaryDirectory() as tmp:
        store, _payload = _new_run_store(Path(tmp) / "run")
        store.update_state(status="running", phase="stage1")
        next_revision = store.read_state().revision + 1
        pending = {
            "decision_id": "O1-stage1-10-300",
            "expected_revision": next_revision,
        }
        waiting = store.update_state(
            status="waiting", phase="stage1", pending_decision=pending
        )
        assert waiting.revision == next_revision
        assert store.submit_decision(
            run_id="run_test",
            decision_id=pending["decision_id"],
            accepted=True,
            expected_revision=waiting.revision,
        )
        assert not store.submit_decision(
            run_id="run_test",
            decision_id=pending["decision_id"],
            accepted=False,
            expected_revision=waiting.revision,
        )
        store.request_cancel(run_id="run_test")
        assert store.read_pending_command(pending["decision_id"]) == ("cancel", None)


def test_headless_project_lock_survives_missing_streamlit_token_and_is_identity_safe() -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        token = project_store.acquire_execution(
            "1",
            "profile_builder",
            owner="headless",
            run_id="run_a",
            worker_instance_id="worker_a",
            input_fingerprint="a" * 64,
        )
        recovered = project_store.recover_abandoned_execution("1", live_token=None)
        assert recovered.execution_lock["run_id"] == "run_a"
        with pytest.raises(PreSimulationProjectError):
            project_store.release_execution(
                "1",
                token,
                run_id="run_b",
                worker_instance_id="worker_a",
                status="failed",
                phase="test",
            )
        second_store = PreSimulationProjectStore(Path(tmp) / "projects")
        with pytest.raises(PreSimulationProjectError):
            second_store.acquire_execution("1", "network_builder")


def test_start_freezes_credential_free_input_and_reserves_headless_identity() -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        file_store_root = Path(tmp) / "outputs"

        class FakeFileStore:
            def __init__(self, root_dir=file_store_root):
                self.root_dir = Path(root_dir)

            def save_profile_order_batch_definition(self, _payload):
                return str(self.root_dir / "definition.json")

        with (
            mock.patch.object(api, "FileStore", FakeFileStore),
            mock.patch.object(api, "launch_detached_worker") as launch,
        ):
            run_id = api.start_profile_run(
                project_store, "1", [_order("O1", "Researchers")], _descriptors()
            )
        run_dir = project_store.builder_paths("1", "profile_builder").builder_dir / "runs" / run_id
        frozen = json.loads((run_dir / "input.json").read_text(encoding="utf-8"))
        frozen_text = json.dumps(frozen)
        assert "api_key_status" not in frozen_text
        assert "must-not-be-frozen" not in frozen_text
        assert Path(frozen["file_store_root"]).is_absolute()
        lock = project_store.load_project("1").execution_lock
        assert lock["owner"] == "headless"
        assert lock["run_id"] == run_id
        launch.assert_called_once()


def test_runner_continues_after_order_failure_and_blocks_publication() -> None:
    with TemporaryDirectory() as tmp:
        run_store, payload = _new_run_store(Path(tmp) / "run")
        payload["orders"] = [_order("O1", "Researchers"), _order("O2", "Writers")]
        # Recreate immutable input/state with the two-order payload.
        second_store = RunStore(Path(tmp) / "run_two")
        fingerprint = second_store.create_input(payload)
        now = utc_now_iso()
        second_store.create_state(
            RunState(
                run_id="run_test",
                project_id="1",
                worker_instance_id="worker_test",
                input_fingerprint=fingerprint,
                revision=0,
                status="queued",
                phase="launching",
                created_at=now,
                updated_at=now,
            )
        )
        second_store.update_state(status="starting", phase="initializing")

        output = SimpleNamespace(profiles=[object()], source="stage1_success")
        child_state = SimpleNamespace(
            stage1_output=output,
            builder_errors=[],
            config=SimpleNamespace(population=SimpleNamespace(N=1)),
        )
        child = SimpleNamespace(state=child_state, phase="stage1")

        def factory(order, _batch_id, _child_id):
            if order["order_id"] == "O1":
                raise RuntimeError("deterministic initialization failure")
            return child

        def advance(_controller, *, cancel_requested=False):
            assert not cancel_requested
            return SimpleNamespace(
                event_kind="completed",
                snapshot={
                    "step": 1,
                    "marginals": [
                        {"var_name": "age", "value": "a", "target": 1.0, "achieved": 1.0}
                    ],
                },
                phase="completed",
                run_complete=True,
            )

        project_store = PreSimulationProjectStore(payload["project_store_root"])
        project_store.ensure_default_project()
        outcome = run_profile_batch(
            run_store=second_store,
            input_payload=payload,
            project_store=project_store,
            controller_factory=factory,
            advance_child=advance,
        )
        assert outcome.status == "failed"
        orders = outcome.result["batch"]["orders"]
        assert [order["status"] for order in orders] == ["failed", "completed"]
        assert not outcome.result["batch"]["canonical_ready"]


def test_worker_acknowledges_pre_start_cancellation_and_releases_project() -> None:
    from pre_simulation.profile_builder.headless.worker import run_profile_worker

    with TemporaryDirectory() as tmp:
        run_store, payload = _new_run_store(Path(tmp) / "run", status="queued")
        project_store = PreSimulationProjectStore(payload["project_store_root"])
        project_store.ensure_default_project()
        project_store.acquire_execution(
            "1",
            "profile_builder",
            owner="headless",
            run_id=payload["run_id"],
            worker_instance_id=payload["worker_instance_id"],
            token=payload["execution_token"],
            input_fingerprint=run_store.read_state().input_fingerprint,
        )
        run_store.request_cancel(run_id=payload["run_id"])
        with mock.patch("pre_simulation.profile_builder.headless.worker.signal.signal"):
            run_profile_worker(run_store.run_dir)
        assert run_store.read_state().status == "cancelled"
        assert json.loads(run_store.result_path.read_text())["status"] == "cancelled"
        assert project_store.load_project("1").execution_lock is None
        assert run_store.worker_exit_path.is_file()


def test_boot_mismatch_proves_worker_death() -> None:
    from pre_simulation.shared.worker_runtime import process_manager

    identity = WorkerIdentity("run", "worker", 123, 10.0, 20.0)
    with mock.patch.object(process_manager.psutil, "boot_time", return_value=21.5):
        result = process_manager.worker_liveness(
            identity,
            expected_module=api.WORKER_MODULE,
            run_dir="/tmp/run",
        )
    assert result.status == "dead"
    assert result.reason == "host_boot_time_mismatch"


def test_reconciliation_adopts_committed_publication_and_reconstructs_result() -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        run_dir = (
            project_store.builder_paths("1", "profile_builder").builder_dir
            / "runs"
            / "run_adopt"
        )
        run_store = RunStore(run_dir)
        input_payload = {
            "schema_version": "profile_headless_input.v1",
            "project_id": "1",
            "project_store_root": str(project_store.root_dir),
            "run_id": "run_adopt",
            "worker_instance_id": "worker_adopt",
            "execution_token": "token_adopt",
            "file_store_root": str(Path(tmp) / "outputs"),
            "orders": [_order("O1", "Researchers")],
            "llm_descriptors": api._normalize_descriptors(_descriptors()),
            "created_at": utc_now_iso(),
        }
        fingerprint = run_store.create_input(input_payload)
        now = utc_now_iso()
        run_store.create_state(
            RunState(
                run_id="run_adopt",
                project_id="1",
                worker_instance_id="worker_adopt",
                input_fingerprint=fingerprint,
                revision=0,
                status="queued",
                phase="launching",
                created_at=now,
                updated_at=now,
            )
        )
        run_store.update_state(status="starting", phase="initializing")
        run_store.update_state(status="running", phase="publishing")
        project_store.acquire_execution(
            "1",
            "profile_builder",
            owner="headless",
            run_id="run_adopt",
            worker_instance_id="worker_adopt",
            token="token_adopt",
            input_fingerprint=fingerprint,
        )
        publication = project_store.publish(
            "1",
            "profile_builder",
            {
                "batch_result": ArtifactInput.json(
                    "output/batch_result.json",
                    {
                        "schema_version": "profile_sampler_batch_result.v1",
                        "batch_run_id": "run_adopt",
                        "status": "completed",
                        "canonical_ready": True,
                        "orders": [],
                    },
                    artifact_type="profile_batch_result",
                )
            },
            source={
                "run_id": "run_adopt",
                "worker_instance_id": "worker_adopt",
                "input_fingerprint": fingerprint,
            },
        )
        state = api.reconcile_profile_run(project_store, "1", "run_adopt")
        assert state.status == "completed"
        result = json.loads(run_store.result_path.read_text(encoding="utf-8"))
        assert result["reconciled_from_publication"] is True
        assert result["publication"]["fingerprint"] == publication.publication_fingerprint
        assert project_store.load_project("1").execution_lock is None
