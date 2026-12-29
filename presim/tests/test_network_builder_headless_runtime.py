from __future__ import annotations

import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import pytest
from shared_json_io import atomic_write_json_gzip, load_json, sha256_path

from pre_simulation.network_builder.headless import api
from pre_simulation.network_builder.headless.models import (
    NetworkRunRequest,
    NetworkRunState,
    NetworkWorkerIdentity,
)
from pre_simulation.network_builder.headless.result_codec import (
    decode_review_result,
    encode_review_result,
)
from pre_simulation.network_builder.headless.run_store import (
    NetworkRunStore,
    utc_now_iso,
)
from pre_simulation.network_builder.headless.runner import run_network_build
from pre_simulation.network_builder.runtime.execution_runtime import (
    build_unified_payload,
    run_network_request,
)
from pre_simulation.shared.contracts.agent_grounding_contract import (
    build_agent_grounding_manifest,
)
from pre_simulation.shared.project_manager import (
    ArtifactInput,
    PreSimulationProjectStore,
)
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json


def _request(*, seed: int | None = 7) -> NetworkRunRequest:
    manifest = build_agent_grounding_manifest(
        run_id="profile-run",
        producer_stage="profile_builder",
        agents=[
            {
                "source_profile_id": 1,
                "element_id": "agent-1",
                "agent_type": "Researchers",
                "profile": {"region": "North", "age": "35-44"},
            },
            {
                "source_profile_id": 2,
                "element_id": "agent-2",
                "agent_type": "Researchers",
                "profile": {"region": "South", "age": "45-54"},
            },
        ],
    )
    return NetworkRunRequest(
        source_manifest=manifest,
        source={
            "subsystem": "external",
            "manifest_fingerprint": manifest["manifest_fingerprint"],
        },
        llm_descriptor=None,
        design={
            "schema_version": "pre_simulation_network_design.v2",
            "movement": {
                "grid_size": 4,
                "subgrid_size": 2,
                "max_steps": 2,
                "seed": seed,
                "movement_assignments": {
                    "Researchers": {"module_id": "random_walk", "params": {}}
                },
                "logic_assignments": {
                    "Researchers": {
                        "enabled_modules": [
                            {
                                "module_id": "density",
                                "params": {"ideal_density": 0.0},
                            }
                        ],
                        "operators": [],
                    }
                },
            },
            "inter_layer_orders": {"orders": [], "order_count": 0},
            "contract_assignments": {
                "Researchers": {
                    "name": "no_llm",
                    "include_profiles": False,
                    "editable_content": "",
                }
            },
        },
    )


def _new_run_store(path: Path) -> NetworkRunStore:
    store = NetworkRunStore(path)
    payload = {
        "attempt_id": "attempt-a",
        "project_id": "1",
        "project_store_root": str(path.parent / "projects"),
        "worker_instance_id": "worker-a",
        "execution_token": "token-a",
        "request": _request().to_dict(),
        "created_at": utc_now_iso(),
    }
    fingerprint = store.create_input(payload)
    now = utc_now_iso()
    store.create_state(
        NetworkRunState(
            attempt_id="attempt-a",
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


def test_progress_ignores_uncommitted_tail_and_cancel_closes_at_publish() -> None:
    with TemporaryDirectory() as temporary:
        store = _new_run_store(Path(temporary) / "run")
        store.update_state(status="starting", phase="loading_population")
        store.update_state(status="running", phase="isolated_execution")
        state, _event = store.append_progress(
            phase="isolated_execution",
            event={"kind": "movement_progress", "step_index": 1},
            snapshot={"major_key": "within", "state": "running"},
        )
        with store.progress_path.open("ab") as handle:
            handle.write(b'{"sequence":2')
        assert state.committed_sequence == 1
        assert [row["sequence"] for row in store.read_progress()] == [1]

        store.begin_publishing(snapshot={"major_key": "saving", "state": "running"})
        assert not store.request_cancel(attempt_id="attempt-a")


def test_request_is_manifest_only_and_rejects_credential_material() -> None:
    payload = _request().to_dict()
    payload["source_manifest"] = {"agents": []}
    with pytest.raises(ValueError):
        api._request_payload(payload)

    payload = _request().to_dict()
    payload["llm_descriptor"] = {
        "provider": "openai",
        "model": "gpt-4.1-mini",
        "request_kwargs": {"api_key": "not-allowed"},
    }
    with pytest.raises(ValueError, match="Credential field"):
        api._request_payload(payload)


def test_fixed_seed_runtime_and_review_codec_preserve_handoff_behavior() -> None:
    request = _request(seed=11).to_dict()
    first = run_network_request(request)
    second = run_network_request(request)
    assert first["metadata"] == second["metadata"]
    first_payload = build_unified_payload(
        first["result"], first["metadata"], first["manifest"]
    )
    second_payload = build_unified_payload(
        second["result"], second["metadata"], second["manifest"]
    )
    assert first_payload == second_payload

    decoded = decode_review_result(
        encode_review_result(first["result"], first["metadata"])
    )
    assert decoded["metadata"] == first["metadata"]
    original_layer = first["result"].isolated_layer_results[0]
    restored_layer = decoded["result"].isolated_layer_results[0]
    assert restored_layer.final_positions == original_layer.final_positions
    assert list(restored_layer.directed_graph.edges(data=True)) == list(
        original_layer.directed_graph.edges(data=True)
    )


def test_start_freezes_inputs_and_uses_headless_project_identity() -> None:
    with TemporaryDirectory() as temporary:
        project_store = PreSimulationProjectStore(Path(temporary) / "projects")
        project_store.ensure_default_project()
        fake_process = SimpleNamespace(pid=os.getpid())
        with mock.patch.object(api, "launch_network_worker", return_value=fake_process):
            attempt_id = api.start_network_run(project_store, "1", _request())
        run_dir = (
            project_store.builder_paths("1", "network_builder").builder_dir
            / "runtime"
            / "runs"
            / attempt_id
        )
        frozen = json.loads((run_dir / "input.json").read_text(encoding="utf-8"))
        assert frozen["request"]["source_manifest"]["schema_version"] == (
            "simulation_agent_grounding_manifest.v1"
        )
        assert api.read_active_network_run_id(project_store, "1") == attempt_id
        lock = project_store.load_project("1").execution_lock
        assert lock["owner"] == "headless"
        assert lock["run_id"] == attempt_id
        assert lock["worker_instance_id"] == frozen["worker_instance_id"]
        restarted = PreSimulationProjectStore(Path(temporary) / "projects")
        restarted.recover_abandoned_execution("1", live_token=None)
        assert restarted.load_project("1").execution_lock["run_id"] == attempt_id


def test_detached_worker_completes_packages_publishes_and_hydrates() -> None:
    with TemporaryDirectory() as temporary:
        project_store = PreSimulationProjectStore(Path(temporary) / "projects")
        project_store.ensure_default_project()
        attempt_id = api.start_network_run(project_store, "1", _request())
        deadline = time.monotonic() + 10.0
        while True:
            view = api.read_network_run_view(project_store, "1", attempt_id)
            if view.state.is_terminal or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        assert view.state.status == "completed", (
            Path(view.input_payload["project_store_root"])
            / "project_1"
            / "network_builder_1"
            / "runtime"
            / "runs"
            / attempt_id
            / "worker.log"
        ).read_text(encoding="utf-8")
        assert view.state.phase == "published"
        assert view.state.committed_sequence > 0
        assert view.result["publication"]["revision"] == 1
        publication = project_store.load_publication(
            "1", "network_builder", validate_artifacts=True
        )
        assert publication.source["execution"]["attempt_id"] == attempt_id
        assert set(publication.artifacts) == {"unified_network", "run_report"}
        assert all(
            reference["path"].endswith(".json.gz")
            for reference in publication.artifacts.values()
        )
        run_store = NetworkRunStore(
            Path(view.input_payload["project_store_root"])
            / "project_1"
            / "network_builder_1"
            / "runtime"
            / "runs"
            / attempt_id
        )
        package = load_json(run_store.package_manifest_path, expected_type=dict)
        for key, path in (
            ("unified_network", run_store.unified_network_path),
            ("run_report", run_store.run_report_path),
        ):
            reference = package["artifacts"][key]
            assert path.name.endswith(".json.gz") and path.is_file()
            assert reference["path"] == path.name
            assert reference["sha256"] == sha256_path(path)
            assert reference["size"] == path.stat().st_size
        for control_path in (
            run_store.input_path,
            run_store.state_path,
            run_store.result_path,
            run_store.package_manifest_path,
        ):
            assert control_path.suffix == ".json" and control_path.is_file()
        hydrated = api.load_network_review_result(
            project_store, "1", attempt_id
        )
        assert hydrated["metadata"]["agent_count"] == 2
        assert project_store.load_project("1").execution_lock is None


def test_dead_worker_reconciliation_adopts_matching_publication() -> None:
    with TemporaryDirectory() as temporary:
        project_store = PreSimulationProjectStore(Path(temporary) / "projects")
        project_store.ensure_default_project()
        run_store = _new_run_store(
            project_store.builder_paths("1", "network_builder").builder_dir
            / "runtime"
            / "runs"
            / "attempt-a"
        )
        state = run_store.read_state()
        project_store.acquire_execution(
            "1",
            "network_builder",
            owner="headless",
            run_id=state.attempt_id,
            worker_instance_id=state.worker_instance_id,
            token="token-a",
            input_fingerprint=state.input_fingerprint,
        )
        dead = NetworkWorkerIdentity(
            attempt_id=state.attempt_id,
            worker_instance_id=state.worker_instance_id,
            pid=999_999,
            process_create_time=1.0,
            host_boot_time=1.0,
        )
        run_store.update_state(
            status="starting", phase="loading_population", worker_identity=dead
        )
        run_store.update_state(status="running", phase="publishing")
        atomic_write_json_gzip(
            run_store.unified_network_path,
            {"meta": {"kind": "unified_network"}},
        )
        atomic_write_json_gzip(
            run_store.run_report_path,
            {"status": "completed"},
        )
        run_store.review_result_path.write_bytes(b"review")
        package = {
            "schema_version": "network_worker_package.v1",
            "attempt_id": state.attempt_id,
            "worker_instance_id": state.worker_instance_id,
            "input_fingerprint": state.input_fingerprint,
            "artifacts": {},
        }
        atomic_write_json(run_store.package_manifest_path, package)
        publication = project_store.publish(
            "1",
            "network_builder",
            {
                "unified_network": ArtifactInput.json(
                    "output/unified_network.json",
                    {"meta": {"kind": "unified_network"}},
                    artifact_type="simulation_network_handoff",
                ),
                "run_report": ArtifactInput.json(
                    "output/run_report.json",
                    {"status": "completed"},
                    artifact_type="network_run_report",
                ),
            },
            source={
                "subsystem": "external",
                "execution": {
                    "attempt_id": state.attempt_id,
                    "worker_instance_id": state.worker_instance_id,
                    "input_fingerprint": state.input_fingerprint,
                },
            },
        )
        reconciled = api.reconcile_network_run(
            project_store, "1", state.attempt_id
        )
        assert reconciled.status == "completed"
        assert reconciled.publication["publication_fingerprint"] == (
            publication.publication_fingerprint
        )
        assert project_store.load_project("1").execution_lock is None


def test_publication_failure_keeps_prior_publication_and_committed_package() -> None:
    with TemporaryDirectory() as temporary:
        project_store = PreSimulationProjectStore(Path(temporary) / "projects")
        project_store.ensure_default_project()
        previous = project_store.publish(
            "1",
            "network_builder",
            {
                "unified_network": ArtifactInput.json(
                    "output/unified_network.json",
                    {"meta": {"kind": "previous"}},
                    artifact_type="simulation_network_handoff",
                ),
                "run_report": ArtifactInput.json(
                    "output/run_report.json",
                    {"status": "completed", "generation": "previous"},
                    artifact_type="network_run_report",
                ),
            },
            source={"subsystem": "external"},
        )
        run_store = _new_run_store(
            project_store.builder_paths("1", "network_builder").builder_dir
            / "runtime"
            / "runs"
            / "attempt-a"
        )
        state = run_store.read_state()
        payload = run_store.read_input(expected_fingerprint=state.input_fingerprint)
        project_store.acquire_execution(
            "1",
            "network_builder",
            owner="headless",
            run_id=state.attempt_id,
            worker_instance_id=state.worker_instance_id,
            token="token-a",
            input_fingerprint=state.input_fingerprint,
        )
        run_store.update_state(status="starting", phase="loading_population")
        with mock.patch.object(
            project_store, "publish", side_effect=RuntimeError("simulated publish failure")
        ):
            with pytest.raises(RuntimeError, match="simulated publish failure"):
                run_network_build(
                    run_store=run_store,
                    input_payload=payload,
                    project_store=project_store,
                    shutdown_requested=lambda: False,
                )
        assert run_store.package_manifest_path.is_file()
        current = project_store.load_publication(
            "1", "network_builder", validate_artifacts=True
        )
        assert current.publication_fingerprint == previous.publication_fingerprint
        assert load_json(
            project_store.publication_artifact_path(
                "1", "network_builder", "unified_network"
            ),
            expected_type=dict,
        )["meta"]["kind"] == "previous"


def test_ui_launch_path_does_not_call_synchronous_engine_or_publication() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "pre_simulation"
        / "network_builder"
        / "interface_network_toolbox.py"
    ).read_text(encoding="utf-8")
    start = source.index("def _render_network_run_interface()")
    end = source.index("\ndef render_project_workspace()", start)
    launch_body = source[start:end]
    assert "start_network_run(" in launch_body
    assert "_run_network_engine_from_locked_state(" not in launch_body
    assert "_publish_network_project_result(" not in launch_body
