from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from pre_simulation.pathway_builder.headless import api
from pre_simulation.pathway_builder.headless.models import (
    PathwayRunRequest,
    PathwayRunState,
    PathwayWorkerIdentity,
)
from pre_simulation.pathway_builder.headless.run_store import (
    PathwayRunStore,
    utc_now_iso,
)
from pre_simulation.pathway_builder.orchestration.pathway_order_scheduler import (
    PathwayOrderBatchStore,
    build_pathway_order,
    create_pathway_order_batch,
    detect_agent_type_catalog,
    pause_current_order,
    reopen_failed_order,
)
from pre_simulation.pathway_builder.orchestration import execution_runtime
from pre_simulation.shared.contracts.agent_grounding_contract import (
    build_agent_grounding_manifest,
)
from pre_simulation.shared.project_manager import PreSimulationProjectStore
from pre_simulation.shared.project_manager.pathway_adapter import (
    UnifiedPathwayProjectStore,
)


def _request(
    *, reverse_variables: bool = False, depth_ceiling: int = 2,
    adjudicator_model: str | None = None,
) -> PathwayRunRequest:
    profiles = [
        {
            "id": 1,
            "element_id": "agent-1",
            "agent_type": "Researchers",
            "age": "35-44",
            "region": "North",
        }
    ]
    if depth_ceiling == 3:
        profiles[0]["income"] = "limited"
    manifest = build_agent_grounding_manifest(
        run_id="profile_run",
        producer_stage="profile_builder",
        agents=[
            {
                "source_profile_id": 1,
                "element_id": "agent-1",
                "agent_type": "Researchers",
                "profile": {k: v for k, v in profiles[0].items() if k in {"age", "region", "income"}},
                "pathways": None,
            }
        ],
    )
    if reverse_variables:
        manifest["agents"][0]["profile"] = {"region": "North", "age": "35-44"}
    catalog = detect_agent_type_catalog(profiles, source_manifest=manifest)
    entry = catalog["types"][0]
    order = build_pathway_order(
        order_id="O1",
        agent_type="Researchers",
        source_manifest_fingerprint=catalog["source_manifest_fingerprint"],
        type_schema_fingerprint=entry["type_schema_fingerprint"],
        agent_count=1,
        requirements={
            "focus_lens": "Explain likely adaptation pathways.",
            "sample_budget": 1,
            "max_depth_ceiling": depth_ceiling,
            "calibration_fraction": 1.0,
            "pathway_combination_batch_size": 1,
            "algo2_settings": {
                "theta_mu": 0.7,
                "theta_mu_upper": 0.9,
                "max_reasonings_per_group": 1,
            },
        },
        catalog_entry=entry,
    )
    descriptor = {
        "provider": "ollama",
        "model": "test-model",
        "timeout": 120,
        "request_kwargs": {"max_tokens": 20000},
        "concurrent_requests": 1,
        "api_key_status": "available",
    }
    adjudicator = descriptor
    if adjudicator_model:
        adjudicator = {**descriptor, "provider": "openrouter", "model": adjudicator_model}
    return PathwayRunRequest(
        orders=[order],
        catalog=catalog,
        source_run_id="profile_run",
        source_profiles=profiles,
        source_manifest=manifest,
        pathway_builder_llm_descriptor=descriptor,
        algo2_llm_descriptor=adjudicator,
        llm_task_descriptors={
            "pathway_builder": descriptor,
            "redundancy_adjudicator": adjudicator,
            "planner": None,
            "decomposition": None,
            "chat": None,
        },
        shared_algo2_settings={
            "encoder_backend": "cross_encoder",
            "bi_encoder_provider": "local",
        },
    )


def _new_store(
    directory: Path, *, require_activation_confirmation: bool = False,
    reverse_variables: bool = False, adjudicator_model: str | None = None,
) -> PathwayRunStore:
    store = PathwayRunStore(directory)
    payload = {
        "attempt_id": "attempt-a",
        "pathway_batch_id": "batch-a",
        "project_id": "1",
        "project_store_root": str(directory.parent / "projects"),
        "worker_instance_id": "worker-a",
        "execution_token": "local-token",
        "request": {
            **_request(reverse_variables=reverse_variables, adjudicator_model=adjudicator_model).to_dict(),
            "require_activation_confirmation": require_activation_confirmation,
        },
        "created_at": utc_now_iso(),
    }
    fingerprint = store.create_input(payload)
    now = utc_now_iso()
    store.create_state(
        PathwayRunState(
            attempt_id="attempt-a",
            pathway_batch_id="batch-a",
            project_id="1",
            worker_instance_id="worker-a",
            input_fingerprint=fingerprint,
            revision=0,
            status="queued",
            phase="launching",
            created_at=now,
            updated_at=now,
        )
    )
    return store


def _mark_resumable_failure(store: PathwayRunStore) -> None:
    store.update_state(status="starting", phase="initializing")
    store.update_state(status="running", phase="flat_full_audit_classifier")
    store.update_state(
        status="failed",
        phase="flat_full_audit_classifier",
        error={"type": "worker_death", "message": "test interruption"},
        resumable=True,
    )


def _save_test_batch(project_store: PreSimulationProjectStore, adjudicator_model: str | None = None) -> None:
    request = _request(adjudicator_model=adjudicator_model).to_dict()
    batch = create_pathway_order_batch(
        orders=request["orders"],
        catalog=request["catalog"],
        source_run_id=request["source_run_id"],
        batch_run_id="batch-a",
        shared_runtime={
            "source_profiles": request["source_profiles"],
            "source_manifest": request["source_manifest"],
            "catalog": request["catalog"],
            "pathway_builder_llm_descriptor": request[
                "pathway_builder_llm_descriptor"
            ],
            "algo2_llm_descriptor": request["algo2_llm_descriptor"],
            "llm_task_descriptors": request["llm_task_descriptors"],
            "shared_algo2_settings": request["shared_algo2_settings"],
        },
    )
    PathwayOrderBatchStore(
        UnifiedPathwayProjectStore(project_store, "1")
    ).save("1", batch)


def test_recoverable_order_failure_keeps_batch_cursor_for_resume() -> None:
    request = _request().to_dict()
    batch = create_pathway_order_batch(
        orders=request["orders"],
        catalog=request["catalog"],
        source_run_id=request["source_run_id"],
        batch_run_id="batch-a",
        shared_runtime={},
    )
    batch["status"] = "running"
    batch["orders"][0].update(status="running", child_run_id="child-a")

    pause_current_order(
        batch,
        stage="calibration_depth_reduction",
        error="missing decision",
    )

    assert batch["status"] == "running"
    assert batch["current_order_index"] == 0
    assert batch["orders"][0]["status"] == "running"
    assert batch["orders"][0]["error"]["stage"] == "calibration_depth_reduction"


def test_legacy_failed_order_can_be_reopened_without_losing_child_lineage() -> None:
    request = _request().to_dict()
    batch = create_pathway_order_batch(
        orders=request["orders"],
        catalog=request["catalog"],
        source_run_id=request["source_run_id"],
        batch_run_id="batch-a",
        shared_runtime={},
    )
    batch["status"] = "failed"
    batch["current_order_index"] = 1
    batch["orders"][0].update(
        status="failed",
        child_run_id="child-a",
        error={"stage": "calibration_generation", "message": "old failure"},
    )

    reopen_failed_order(batch, child_run_id="child-a")

    assert batch["status"] == "running"
    assert batch["current_order_index"] == 0
    assert batch["orders"][0]["status"] == "running"
    assert batch["orders"][0]["child_run_id"] == "child-a"
    assert batch["orders"][0]["error"] is None


def test_progress_ignores_uncommitted_jsonl_tail() -> None:
    with TemporaryDirectory() as tmp:
        store = _new_store(Path(tmp) / "run")
        store.update_state(status="starting", phase="initializing")
        store.update_state(status="running", phase="generation")
        state, _event = store.append_progress(
            phase="Algorithm 1 sampling",
            active_order_id="O1",
            snapshot={"depth": 2},
        )
        with store.progress_path.open("ab") as handle:
            handle.write(b'{"sequence":2')
        assert state.committed_sequence == 1
        assert [row["sequence"] for row in store.read_progress()] == [1]


def test_confirmation_is_immutable_revision_bound_and_cancel_wins() -> None:
    with TemporaryDirectory() as tmp:
        store = _new_store(Path(tmp) / "run")
        store.update_state(status="starting", phase="initializing")
        store.update_state(status="running", phase="audit")
        expected_revision = store.read_state().revision + 1
        waiting = store.update_state(
            status="waiting",
            phase="flat_full_audit_confirmation",
            pending_confirmation={
                "confirmation_id": "confirm-a",
                "expected_revision": expected_revision,
            },
        )
        assert waiting.revision == expected_revision
        assert store.submit_classifier_confirmation(
            attempt_id="attempt-a",
            confirmation_id="confirm-a",
            expected_revision=waiting.revision,
        )
        assert not store.submit_classifier_confirmation(
            attempt_id="attempt-a",
            confirmation_id="confirm-a",
            expected_revision=waiting.revision,
        )
        assert store.request_cancel(attempt_id="attempt-a")
        assert not store.read_pending_confirmation("confirm-a")


def test_publication_activation_confirmation_is_separate_and_revision_bound() -> None:
    with TemporaryDirectory() as tmp:
        store = _new_store(Path(tmp) / "run")
        store.update_state(status="starting", phase="initializing")
        store.update_state(status="running", phase="staging")
        expected_revision = store.read_state().revision + 1
        waiting = store.update_state(
            status="waiting",
            phase="publication_activation_confirmation",
            pending_confirmation={
                "kind": "publication_activation",
                "confirmation_id": "activate-a",
                "expected_revision": expected_revision,
                "batch_id": "batch-a",
                "manifest_fingerprint": "f" * 64,
            },
        )
        assert not store.submit_classifier_confirmation(
            attempt_id="attempt-a",
            confirmation_id="activate-a",
            expected_revision=waiting.revision,
        )
        assert store.submit_activation_confirmation(
            attempt_id="attempt-a",
            confirmation_id="activate-a",
            expected_revision=waiting.revision,
        )
        assert store.read_activation_confirmation("activate-a")
        assert not store.read_pending_confirmation("activate-a")


def test_repair_activation_flag_round_trips_without_changing_default() -> None:
    ordinary = _request()
    assert ordinary.require_activation_confirmation is False
    payload = ordinary.to_dict()
    payload["require_activation_confirmation"] = True
    staged = PathwayRunRequest.from_dict(payload)
    assert staged.require_activation_confirmation is True


def test_staged_batch_does_not_publish_until_activation_is_confirmed() -> None:
    from pre_simulation.pathway_builder.headless import runner

    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        run_store = _new_store(
            Path(tmp) / "run", require_activation_confirmation=True
        )
        run_store.update_state(status="starting", phase="initializing")
        batch = {
            "batch_run_id": "batch-a",
            "status": "completed",
            "orders": [
                {
                    "order": {
                        "order_id": "O1",
                        "agent_type": "Researchers",
                        "agent_count": 1,
                    },
                    "status": "completed",
                    "produced_count": 1,
                    "child_run_id": "child-a",
                }
            ],
            "shared_runtime": {"source_manifest": {"placeholder": True}},
        }
        published = {
            "paths": {"agent_grounding_manifest": "staged"},
            "publication": {"fingerprint": "a" * 64, "revision": 2},
        }
        outcome: list[object] = []

        def run() -> None:
            outcome.append(
                runner.run_pathway_batch(
                    run_store=run_store,
                    input_payload=run_store.read_input(),
                    project_store=project_store,
                    shutdown_requested=lambda: False,
                )
            )

        with (
            mock.patch.object(
                runner.PathwayOrderBatchStore, "load", return_value=batch
            ),
            mock.patch.object(
                runner,
                "aggregate_pathway_order_batch",
                return_value={
                    "manifest": {"manifest_fingerprint": "b" * 64}
                },
            ),
            mock.patch.object(
                runner, "publish_pathway_order_batch", return_value=published
            ) as publish,
        ):
            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                state = run_store.read_state()
                if state.phase == "publication_activation_confirmation":
                    break
                time.sleep(0.02)
            else:
                pytest.fail("worker did not reach staged activation gate")
            publish.assert_not_called()
            pending = dict(state.pending_confirmation or {})
            assert pending["kind"] == "publication_activation"
            assert run_store.submit_activation_confirmation(
                attempt_id="attempt-a",
                confirmation_id=pending["confirmation_id"],
                expected_revision=pending["expected_revision"],
            )
            worker.join(timeout=5)
            assert not worker.is_alive()
            publish.assert_called_once()
        assert outcome[0].status == "completed"
        assert run_store.read_state().phase == "published"


@pytest.mark.parametrize("population_qwen_only", [None, False, True])
def test_start_creates_isolated_attempt_batch_and_headless_lock(population_qwen_only) -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        fake_process = SimpleNamespace(pid=os.getpid())
        request = _request().to_dict()
        if population_qwen_only is not None:
            request["orders"][0]["requirements"]["algo2_settings"]["population_qwen_only"] = population_qwen_only
        with mock.patch.object(
            api, "launch_pathway_worker", return_value=fake_process
        ):
            attempt_id = api.start_pathway_run(
                project_store, "1", request
            )
        run_dir = (
            project_store.builder_paths("1", "pathway_builder").builder_dir
            / "runtime"
            / "runs"
            / attempt_id
        )
        frozen = json.loads((run_dir / "input.json").read_text(encoding="utf-8"))
        assert frozen["attempt_id"] == attempt_id
        assert frozen["pathway_batch_id"] != attempt_id
        assert frozen["worker_instance_id"] != attempt_id
        assert "api_key_status" not in json.dumps(frozen)
        stop_settings = frozen["request"]["orders"][0]["requirements"]["algo2_settings"]
        assert stop_settings["depth_stop_rule"] == "novelty_yield_v1"
        assert stop_settings["novelty_yield_threshold"] == .30
        assert stop_settings["depth_patience"] == 1
        assert stop_settings["population_qwen_only"] is (population_qwen_only is not False)
        batch = PathwayOrderBatchStore(UnifiedPathwayProjectStore(project_store, "1")).load("1", frozen["pathway_batch_id"])
        assert batch["orders"][0]["order"]["requirements"]["algo2_settings"] == stop_settings
        assert "depth_stop_rule" not in _request().orders[0]["requirements"]["algo2_settings"]
        assert api.read_active_pathway_run_id(project_store, "1") == attempt_id
        lock = project_store.load_project("1").execution_lock
        assert lock["owner"] == "headless"
        assert lock["run_id"] == attempt_id
        assert lock["worker_instance_id"] == frozen["worker_instance_id"]
        restarted_store = PreSimulationProjectStore(Path(tmp) / "projects")
        restarted_store.recover_abandoned_execution("1", live_token=None)
        assert api.read_active_pathway_run_id(restarted_store, "1") == attempt_id
        assert restarted_store.load_project("1").execution_lock["run_id"] == attempt_id


def test_resume_override_is_atomic_and_does_not_start_worker() -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        run_store = _new_store(
            project_store.builder_paths("1", "pathway_builder").builder_dir
            / "runtime"
            / "runs"
            / "attempt-a"
        )
        _mark_resumable_failure(run_store)
        api.atomic_write_json(
            api._active_run_path(project_store, "1"),
            {"project_id": "1", "attempt_id": "attempt-a"},
        )
        before = run_store.read_state().to_dict()
        with mock.patch.object(api, "launch_pathway_worker") as launch:
            saved = api.set_pathway_resume_max_tokens(
                project_store,
                "1",
                "attempt-a",
                max_tokens=40000,
            )
        launch.assert_not_called()
        assert run_store.read_state().to_dict() == before
        assert saved["llm_task_request_kwargs"] == {
            "redundancy_adjudicator": {"max_tokens": 40000}
        }
        assert api.read_pathway_resume_override(
            project_store, "1", "attempt-a"
        ) == saved


def test_resume_override_rejects_invalid_or_stale_attempts() -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        run_store = _new_store(
            project_store.builder_paths("1", "pathway_builder").builder_dir
            / "runtime"
            / "runs"
            / "attempt-a"
        )
        _mark_resumable_failure(run_store)
        api.atomic_write_json(
            api._active_run_path(project_store, "1"),
            {"project_id": "1", "attempt_id": "another-attempt"},
        )
        with mock.patch.object(api, "launch_pathway_worker") as launch:
            with pytest.raises(ValueError, match="1 to 131072"):
                api.set_pathway_resume_max_tokens(
                    project_store, "1", "attempt-a", max_tokens=0
                )
            with pytest.raises(RuntimeError, match="current Pathway attempt"):
                api.set_pathway_resume_max_tokens(
                    project_store, "1", "attempt-a", max_tokens=40000
                )
        launch.assert_not_called()
        assert not run_store.resume_override_path.exists()


@pytest.mark.parametrize("model,limit", [
    (None, 131072),
    ("mistralai/mistral-large-4-0", 262144),
    ("mistralai/mistral-small-2603", 209715),
])
def test_continue_consumes_similarity_override_without_changing_builder(model, limit) -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        run_store = _new_store(
            project_store.builder_paths("1", "pathway_builder").builder_dir
            / "runtime"
            / "runs"
            / "attempt-a", adjudicator_model=model,
        )
        _mark_resumable_failure(run_store)
        _save_test_batch(project_store, model)
        api.atomic_write_json(
            api._active_run_path(project_store, "1"),
            {"project_id": "1", "attempt_id": "attempt-a"},
        )
        with pytest.raises(ValueError, match=str(limit)):
            api.set_pathway_resume_max_tokens(project_store, "1", "attempt-a", max_tokens=limit + 1)
        api.set_pathway_resume_max_tokens(
            project_store, "1", "attempt-a", max_tokens=limit
        )
        fake_process = SimpleNamespace(pid=os.getpid())
        with mock.patch.object(
            api, "launch_pathway_worker", return_value=fake_process
        ):
            resumed_attempt_id = api.continue_pathway_run(
                project_store, "1", "attempt-a"
            )

        resumed_store = PathwayRunStore(
            project_store.builder_paths("1", "pathway_builder").builder_dir
            / "runtime"
            / "runs"
            / resumed_attempt_id
        )
        resumed_state = resumed_store.read_state()
        resumed_input = resumed_store.read_input(
            expected_fingerprint=resumed_state.input_fingerprint
        )
        request = resumed_input["request"]
        assert "depth_stop_rule" not in request["orders"][0]["requirements"]["algo2_settings"]
        assert request["algo2_llm_descriptor"]["request_kwargs"]["max_tokens"] == limit
        assert (
            request["llm_task_descriptors"]["redundancy_adjudicator"]
            ["request_kwargs"]["max_tokens"]
            == limit
        )
        assert (
            request["pathway_builder_llm_descriptor"]["request_kwargs"]
            ["max_tokens"]
            == 20000
        )
        assert resumed_input["resume_overrides"]["llm_task_request_kwargs"] == {
            "redundancy_adjudicator": {"max_tokens": limit}
        }
        batch = PathwayOrderBatchStore(
            UnifiedPathwayProjectStore(project_store, "1")
        ).load("1", "batch-a")
        assert batch["orders"][0]["status"] == "pending"
        assert "depth_stop_rule" not in batch["orders"][0]["order"]["requirements"]["algo2_settings"]
        assert (
            batch["shared_runtime"]["algo2_llm_descriptor"]
            ["request_kwargs"]["max_tokens"]
            == limit
        )
        assert (
            batch["shared_runtime"]["pathway_builder_llm_descriptor"]
            ["request_kwargs"]["max_tokens"]
            == 20000
        )


def test_continue_reloaded_completed_batch_retries_only_publication() -> None:
    from pre_simulation.pathway_builder.headless import runner

    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        prior_store = _new_store(
            api._run_dir(project_store, "1", "attempt-a"), reverse_variables=True
        )
        _mark_resumable_failure(prior_store)
        prior_input_bytes = prior_store.input_path.read_bytes()
        request = prior_store.read_input()["request"]
        assert request["catalog"]["types"][0]["variable_names"] == ["region", "age"]
        assert list(request["source_manifest"]["agents"][0]["profile"]) == ["age", "region"]
        batch = create_pathway_order_batch(
            orders=request["orders"], catalog=request["catalog"],
            source_run_id=request["source_run_id"], batch_run_id="batch-a",
            shared_runtime={"source_manifest": request["source_manifest"]},
        )
        batch["status"] = "completed"
        batch["current_order_index"] = 1
        batch["orders"][0].update(
            status="completed", produced_count=1, child_run_id="child-a"
        )
        order_store = PathwayOrderBatchStore(UnifiedPathwayProjectStore(project_store, "1"))
        order_store.save("1", batch)
        batch_before = order_store.load("1", "batch-a")
        with mock.patch.object(
            api, "launch_pathway_worker", return_value=SimpleNamespace(pid=os.getpid())
        ):
            resumed_id = api.continue_pathway_run(project_store, "1", "attempt-a")
        assert prior_store.input_path.read_bytes() == prior_input_bytes
        assert order_store.load("1", "batch-a") == batch_before
        resumed_store = PathwayRunStore(api._run_dir(project_store, "1", resumed_id))
        assert resumed_store.read_state().resumes_attempt_id == "attempt-a"
        published = {"paths": {}, "publication": {"fingerprint": "a" * 64}}
        with (
            mock.patch.object(runner, "publish_pathway_order_batch", return_value=published) as publish,
            mock.patch.object(runner, "start_pathway_order_controller", side_effect=AssertionError("generation restarted")) as start,
            mock.patch.object(runner, "advance_pathway_order_controller", side_effect=AssertionError("generation advanced")) as advance,
        ):
            outcome = runner.run_pathway_batch(
                run_store=resumed_store, input_payload=resumed_store.read_input(),
                project_store=project_store, shutdown_requested=lambda: False,
            )
        publish.assert_called_once()
        start.assert_not_called()
        advance.assert_not_called()
        assert outcome.status == "completed"
        assert resumed_store.read_state().phase == "published"


@pytest.mark.parametrize("field,value", [
    ("variable_names", ["age"]),
    ("variable_names", ["age", "region", "income"]),
    ("variable_names", ["age", "location"]),
    ("variable_names", ["Age", "region"]),
    ("variable_names", ["age", "region", "region"]),
    ("agent_count", 2),
    ("source_profile_ids", [2]),
    ("profile_positions", [1]),
])
def test_resume_request_rejects_real_catalog_changes(field, value) -> None:
    request = json.loads(json.dumps(_request().to_dict(), sort_keys=True))
    request["catalog"]["types"][0][field] = value
    with pytest.raises(ValueError, match="Pathway catalog differs"):
        api._request_payload(request)


def test_continue_without_override_keeps_existing_request() -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        run_store = _new_store(
            project_store.builder_paths("1", "pathway_builder").builder_dir
            / "runtime"
            / "runs"
            / "attempt-a"
        )
        _mark_resumable_failure(run_store)
        with mock.patch.object(
            api, "_create_attempt", return_value="attempt-b"
        ) as create_attempt:
            assert (
                api.continue_pathway_run(project_store, "1", "attempt-a")
                == "attempt-b"
            )
        kwargs = create_attempt.call_args.kwargs
        assert kwargs["batch_payload"] is None
        assert kwargs["resume_overrides"] is None
        assert (
            kwargs["request_payload"]["algo2_llm_descriptor"]
            ["request_kwargs"]["max_tokens"]
            == 20000
        )


def test_controller_resume_override_commits_without_moving_cursor() -> None:
    builder_descriptor = {
        "provider": "openrouter",
        "model": "builder-model",
        "request_kwargs": {"max_tokens": 20000},
        "concurrent_requests": 15,
    }
    similarity_descriptor = {
        "provider": "openrouter",
        "model": "deepseek/deepseek-v4-pro",
        "request_kwargs": {"max_tokens": 20000},
        "concurrent_requests": 15,
    }
    controller = {
        "run_phase": "flat_full_audit_classifier",
        "audit_global_classifier_batch_index": 45,
        "audit_classifier_set_cursor": 1800,
        "pathway_builder_llm_descriptor_memory_pathway": builder_descriptor,
        "algo2_llm_descriptor_memory_pathway": similarity_descriptor,
        "llm_task_descriptors_memory_pathway": {
            "pathway_builder": builder_descriptor,
            "redundancy_adjudicator": similarity_descriptor,
        },
    }
    with mock.patch.object(
        execution_runtime, "_commit_durable_controller"
    ) as commit:
        changed = execution_runtime.apply_pathway_order_resume_llm_overrides(
            controller,
            {
                "schema_version": "pathway_resume_override.v1",
                "command": "resume_override",
                "llm_task_request_kwargs": {
                    "redundancy_adjudicator": {"max_tokens": 40000}
                }
            },
        )
    assert changed
    commit.assert_called_once()
    assert controller["audit_global_classifier_batch_index"] == 45
    assert controller["audit_classifier_set_cursor"] == 1800
    assert (
        controller["algo2_llm_descriptor_memory_pathway"]
        ["request_kwargs"]["max_tokens"]
        == 40000
    )
    assert (
        controller["llm_task_descriptors_memory_pathway"]
        ["redundancy_adjudicator"]["request_kwargs"]["max_tokens"]
        == 40000
    )
    assert (
        controller["pathway_builder_llm_descriptor_memory_pathway"]
        ["request_kwargs"]["max_tokens"]
        == 20000
    )


def test_stale_heartbeat_does_not_fail_a_verified_live_worker() -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        run_store = _new_store(
            project_store.builder_paths("1", "pathway_builder").builder_dir
            / "runtime"
            / "runs"
            / "attempt-a"
        )
        identity = PathwayWorkerIdentity(
            attempt_id="attempt-a",
            worker_instance_id="worker-a",
            pid=os.getpid(),
            process_create_time=1.0,
            host_boot_time=1.0,
        )
        run_store.update_state(
            status="starting", phase="initializing", worker_identity=identity
        )
        running = run_store.update_state(status="running", phase="generation")
        with mock.patch.object(
            api,
            "pathway_worker_liveness",
            return_value=SimpleNamespace(status="alive", reason="verified"),
        ):
            reconciled = api.reconcile_pathway_run(
                project_store, "1", "attempt-a"
            )
        assert reconciled.status == running.status == "running"


def test_verified_worker_death_marks_only_the_attempt_failed() -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        run_store = _new_store(
            project_store.builder_paths("1", "pathway_builder").builder_dir
            / "runtime"
            / "runs"
            / "attempt-a"
        )
        identity = PathwayWorkerIdentity(
            attempt_id="attempt-a",
            worker_instance_id="worker-a",
            pid=999_999,
            process_create_time=1.0,
            host_boot_time=1.0,
        )
        run_store.update_state(
            status="starting", phase="initializing", worker_identity=identity
        )
        run_store.update_state(status="running", phase="generation")
        dead = SimpleNamespace(status="dead", reason="process_creation_time_mismatch")
        with (
            mock.patch.object(api, "pathway_worker_liveness", return_value=dead),
            mock.patch.object(api, "_published_batch_result", return_value=None),
            mock.patch.object(api, "_interrupt_current_domain_run"),
            mock.patch.object(api, "attempt_is_resumable", return_value=False),
        ):
            reconciled = api.reconcile_pathway_run(
                project_store, "1", "attempt-a"
            )
        assert reconciled.status == "failed"
        assert not reconciled.resumable
        assert reconciled.error["reason"] == "process_creation_time_mismatch"


def test_worker_death_reconstructs_completed_attempt_from_verified_publication() -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        run_store = _new_store(
            project_store.builder_paths("1", "pathway_builder").builder_dir
            / "runtime"
            / "runs"
            / "attempt-a"
        )
        identity = PathwayWorkerIdentity(
            attempt_id="attempt-a",
            worker_instance_id="worker-a",
            pid=999_999,
            process_create_time=1.0,
            host_boot_time=1.0,
        )
        run_store.update_state(
            status="starting", phase="initializing", worker_identity=identity
        )
        run_store.update_state(status="running", phase="publication")
        published = {
            "attempt_id": "attempt-a",
            "pathway_batch_id": "batch-a",
            "status": "completed",
            "batch": {"status": "completed"},
            "paths": {"manifest": "verified"},
            "publication": {"fingerprint": "f" * 64, "revision": 2},
            "reconciled_from_publication": True,
        }
        dead = SimpleNamespace(status="dead", reason="process_missing")
        with (
            mock.patch.object(api, "pathway_worker_liveness", return_value=dead),
            mock.patch.object(
                api, "_published_batch_result", return_value=published
            ),
            mock.patch.object(api, "_release_matching_lock") as release,
        ):
            reconciled = api.reconcile_pathway_run(
                project_store, "1", "attempt-a"
            )
        assert reconciled.status == "completed"
        assert reconciled.phase == "published"
        assert json.loads(run_store.result_path.read_text(encoding="utf-8")) == published
        release.assert_called_once()


def test_extracted_dispatch_preserves_controller_identity_and_phase_order() -> None:
    controller = {"run_phase": "calibration_generation"}

    def advance(received):
        assert received is controller
        received["run_phase"] = "calibration_depth_reduction"
        return False

    with mock.patch.object(
        execution_runtime,
        "_advance_durable_builder_batch",
        side_effect=advance,
    ) as advance_call:
        outcome = execution_runtime.advance_pathway_order_controller(controller)
    assert outcome.kind == "continue"
    assert outcome.phase == "calibration_depth_reduction"
    advance_call.assert_called_once_with(controller)


def test_classifier_confirmation_is_a_structured_non_advancing_outcome() -> None:
    workload = {"projected_classifier_requests": 101, "classifier_set_count": 5}
    controller = {
        "run_phase": "flat_full_audit_confirmation",
        "classifier_workload_summary": workload,
    }
    outcome = execution_runtime.advance_pathway_order_controller(controller)
    assert outcome.kind == "waiting"
    assert outcome.phase == "flat_full_audit_confirmation"
    assert outcome.pending_confirmation == {"workload": workload}


def test_handoff_csv_fixture_remains_byte_identical() -> None:
    profile = {
        "id": 1,
        "element_id": "agent-1",
        "agent_type": "Researchers",
        "age": "35-44",
        "region": "North",
    }
    pathways = [
        {
            "kind": "edge",
            "source_var": "age",
            "target_var": "region",
            "mechanism": "Balances experience with local constraints",
            "group_size": 2,
        }
    ]
    row, normalized = execution_runtime._build_batch_rows_for_profile(
        profile, pathways, ["age", "region"]
    )
    pathway_csv = execution_runtime.pd.DataFrame([row]).to_csv(index=False)
    simulation_csv = execution_runtime.pd.DataFrame([normalized]).to_csv(
        index=False
    )
    assert pathway_csv == (
        "id,element_id,agent_type,vars_and_values,pathways\n"
        '1,agent-1,Researchers,"{""age"": ""35-44"", ""region"": '
        '""North""}","[{""kind"": ""edge"", ""source_var"": '
        '""age"", ""target_var"": ""region"", ""mechanism"": '
        '""Balances experience with local constraints"", ""group_size"": 2}]"\n'
    )
    assert simulation_csv == (
        "profile_id,element_id,agent_type,profile_var_value,profile\n"
        '1,agent-1,Researchers,"{""age"": ""35-44"", ""region"": '
        '""North""}","age, region : Balances experience with local constraints"\n'
    )


@contextmanager
def _offline_transports(projects, on_call=lambda kind, payload: None):
    """Deterministic providers usable by real detached worker tests."""
    from pre_simulation.pathway_builder.algorithms.algo_2_redundancy import SemanticPairScore

    class Provider:
        def generate(self, prompt, **kwargs):
            if "## Independent agent requests" in prompt:
                assert "explanation" not in prompt
                [request] = json.JSONDecoder().raw_decode(
                    prompt.split("## Independent agent requests\n", 1)[1]
                )[0]["agent_requests"]
                [group] = request["exact_groups"]
                variables = group["variables"]
                on_call("generation", variables)
                sentences = (
                    ("Checking warnings changes the weight placed on travel time.",
                     "Uncertain access makes postponing a decision less acceptable.")
                    if len(variables) == 2 else
                    ("Concern about expense makes a costly precaution harder to justify.",
                     "When supplies are scarce, credible reports raise the priority of early preparation.")
                )
                entries = [{"mechanis": text, "reasoning": "unsolicited alternative"} for text in sentences]
                record = {"Agent_Ref": request["agent_ref"]}
                if len(variables) == 2:
                    record["edges"] = [dict(entry, source_var=variables[0], target_var=variables[1])
                                       for entry in entries]
                else:
                    record["pathways"] = [{"variables": variables, "entries": entries}]
                return json.dumps({"parameters": {"agentResults": [record]}})
            if "Pairs:" in prompt:
                pairs, _ = json.JSONDecoder().raw_decode(prompt.split("Pairs:\n", 1)[1])
                on_call("review", pairs)
                return json.dumps({"decisions": [{"Pair_ID": pair["pair_id"], "decisio": "include"}
                                                  for pair in pairs]})
            if "Comparison sets:" in prompt:
                sets = json.JSONDecoder().raw_decode(prompt.split("Comparison sets:\n", 1)[1])[0]["sets"]
                on_call("classifier", sets)
                return json.dumps({"sets": [{"set": item["set"], "duplicates": []} for item in sets]})
            raise AssertionError("Unexpected offline provider request")

        async def async_generate(self, *args, **kwargs):
            return self.generate(*args, **kwargs)

    class Scorer:
        def score_pairs(self, pairs, *, stage, settings):
            on_call(stage, [(l.record_id, r.record_id) for l, r in pairs])
            return [SemanticPairScore(stage, l.record_id, r.record_id, l.depth, r.depth,
                                      l.group, r.group, .8, similarity_source="bi_encoder")
                    for l, r in pairs]

    with (mock.patch.object(execution_runtime.LLMrouter, "bind_provider", return_value=Provider()),
          mock.patch.object(execution_runtime, "_get_algo2_scorer", return_value=Scorer()),
          mock.patch.object(execution_runtime, "agent_grounding_memory_pathway_path",
                            return_value=Path(projects).parent / "canonical.json")):
        yield


def _offline_mechanism_worker(projects):
    from pre_simulation.pathway_builder.headless.worker import run_pathway_worker

    store = PreSimulationProjectStore(projects)
    store.ensure_default_project()
    with mock.patch.object(api, "launch_pathway_worker", return_value=SimpleNamespace(pid=os.getpid())):
        request = _request(depth_ceiling=3).to_dict()
        request["orders"][0]["requirements"]["algo2_settings"].update(
            max_reasonings_per_group=2, analyze_within_group=True,
        )
        attempt = api.start_pathway_run(store, "1", request)
    run_dir = store.builder_paths("1", "pathway_builder").builder_dir / "runtime" / "runs" / attempt
    with _offline_transports(projects):
        run_pathway_worker(run_dir)
    state = PathwayRunStore(run_dir).read_state()
    assert state.status == "completed", (state.phase, state.error)


def test_fresh_worker_replays_and_publishes_mechanisms(tmp_path):
    import multiprocessing
    from shared_json_io import load_json
    from pre_simulation.pathway_builder.retrieval.chat_rag import enumerate_pathways

    projects = tmp_path / "projects"
    worker = multiprocessing.get_context("spawn").Process(target=_offline_mechanism_worker, args=(projects,))
    worker.start()
    try:
        worker.join(35)
        assert worker.exitcode == 0, "Offline worker failed or did not finish within 35 seconds"
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()
    store = PreSimulationProjectStore(projects)
    store.load_publication("1", "pathway_builder", required=True, validate_artifacts=True)
    manifest = load_json(store.publication_artifact_path("1", "pathway_builder", "agent_grounding_manifest"))
    items = manifest["agents"][0]["pathways"]
    assert {row["group_size"] for row in items} == {2, 3}
    entries = [entry for row in items for entry in row.get("entries", [row])]
    assert all(row["mechanism"] == row["reasoning"] and row["explanation"] == "" for row in entries)
    assert len(enumerate_pathways(items)) == 4
    exported = store.publication_artifact_path("1", "pathway_builder", "pathways_csv").read_text()
    assert "unsolicited" not in exported and all(row["mechanism"] in exported for row in entries)
    # Reopen durable request artifacts, not the in-memory builder diagnostic.
    requests = [load_json(path)["data"] for path in projects.glob("**/physical_requests/*.json.gz")]
    attempts = [a for req in requests for a in req.get("attempt_diagnostics", [])]
    assert len(attempts) == 2 and all(a["attempt"] == 1 for a in attempts)
    assert {r["replacement"] for a in attempts for r in a["envelope"]["field_repairs"]} == {
        "agent_results", "agent_ref", "mechanism",
    }
