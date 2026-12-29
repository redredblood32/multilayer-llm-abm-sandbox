from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
from uuid import uuid4
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from simulation_engine.headless import api, runner, output_store
from simulation_engine.headless.atomic_io import atomic_write_json, read_json_object
from simulation_engine.headless.models import SimulationRunView, SimulationWorkerIdentity
from simulation_engine.headless.run_store import SimulationRunStore
from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime
from simulation_engine.runtime.reflection_ingestion_collector import ReflectionIngestionCollector
from simulation_engine.contracts.contract import (
    simulation_engine_reflection_signals_capture_path,
    simulation_engine_reflection_signals_path,
    simulation_engine_run_report_path,
    simulation_engine_stage_paths,
)
from simulation_engine.shared.report_json import normalize_report_json, report_mismatch
from simulation_engine.continuation.store import ContinuationStore
from simulation_engine.llm.prepared_transport import StaticPreparedTransport
from test_continuation_execution import ENGINE, base as continuation_transport_base
from test_simulation_headless_worker import _attempt_store, _write_success_artifacts
from test_simulation_run_state import _bare_runtime_processor, _interface_function, _load_progress_view_builder
from test_reflection_v2_contract import surroundings_envelope, _capture
from reflection_engine.Reflection_engine_main.reflection_upload import parse_reflection_upload
from reflection_engine.Reflection_engine_main.reflection_pipeline import (
    normalize_reflection_signals_v2,
)


def modern_store(tmp_path, *, operation="simulate", source=None):
    store, repo, root, plan = _attempt_store(tmp_path)
    payload = store.read_input()
    payload.update(output_layout="attempt.v1", operation=operation, source_attempt_id=source)
    store.input_path.unlink()
    store.create_input(payload)
    return store, repo, root, plan


def install_processor(monkeypatch, *, reflection=False, fail=False, model_calls=None):
    calls = []
    original_processor = runtime.processor

    class Processor:
        def __init__(self, *, step_0_plan, dashboard, artifact_repo_root):
            assert dashboard is None
            self.plan, self.root = step_0_plan, artifact_repo_root

        def run(self):
            calls.append(self.plan)
            # Run the actual orchestration/persistence with deterministic work.
            owner = original_processor.__new__(original_processor)
            owner.__dict__.update(_bare_runtime_processor([]).__dict__)
            owner.run_id = self.plan["run_config"]["run_id"]
            owner._step_0_plan = self.plan
            owner.artifact_repo_root = self.root
            owner.decision_points = 1
            owner._initialized = False
            network = runtime.network()
            landing = network.network_object_landing({
                "layer_id": 1, "element_id": "agent-a", "element_type": "Agent",
                "element_connections": [{"element_id": "agent-b", "weight": np.int64(2)}],
            })
            owner.initialize = lambda: {"initialized": True, "network_signaling_applied": {
                "payloads": 1, "results": [{"ok": True, "result": landing}],
            }}
            owner._run_decision_point = lambda **kwargs: {
                "ok": True, "ticks": {1: {"ok": True, "steps": {}}},
                "dp_summary": {"ticks_run": 1}, "execution_failures": [],
            }
            for name in ("_persist_step_0_plan_artifacts", "_persist_run_report_artifacts", "_write_run_state"):
                setattr(owner, name, getattr(original_processor, name).__get__(owner))
            if reflection:
                collector = ReflectionIngestionCollector(repo_root=self.root, run_id=owner.run_id)
                if model_calls is None:
                    envelope = surroundings_envelope()
                    envelope["run_id"] = owner.run_id
                    assert _capture(collector, envelope)["accepted"]
                else:
                    from test_agent_reflection_envelope_v2 import _authored_item, _roles
                    from simulation_engine.sub_agents.agent_prompt_design import AGENT_PROMPT_DESIGN_SCHEMA_VERSION
                    agent = runtime.Agent(
                        id="agent-1", agent_type="household", profile={"mobility": "limited"},
                        ABM_snapshot={"access_scope": "personal", "current_subgrid": {
                            "subgrid_id": 10, "attributes": {"subgrid_colour": "yellow"},
                        }},
                        network={"connected_elements": []}, agent_prompt_design={
                            "schema_version": AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
                            "task_planner_instructions": "Select every authored item.",
                            "responder_instructions": "Answer each selected item.",
                            "authored_task": "Make the declared decisions.",
                            "authored_items": [_authored_item("A1", "Make decision 1.")],
                        },
                    )
                    agent.ABM_snapshot_temporal = {"decision_point": 1, "tick": 0}
                    def wrapped_role(name, role):
                        def call(payload):
                            model_calls.append(name)
                            return role(payload)
                        return call
                    agent.configure_agentic_runtime(run_id=owner.run_id, llm_roles={
                        name: wrapped_role(name, role) for name, role in _roles(1).items()
                    })
                    begun = collector.begin_agent_execution(agent_id=agent.id, decision_point=1, tick=0, step_id="agent-cycle")
                    action = agent.dock_and_send()
                    assert "reflection_decision" in action, action
                    captured = collector.record_agent_execution(
                        execution_token=begun["capture_token"], agent_id=agent.id,
                        action_result=action, decision_point=1, tick=0, step_id="agent-cycle",
                    )
                    assert captured["accepted"], captured
                owner._finalize_reflection_ingestion = lambda status: collector.finalize(status)
            else:
                owner._finalize_reflection_ingestion = lambda status: {"enabled": False}
            if fail:
                def fail_dp(**kwargs):
                    raise RuntimeError("model fixture failed")
                owner._run_decision_point = fail_dp
            return original_processor.run(owner)

    # _bare_runtime_processor uses the runtime name to allocate its object.
    monkeypatch.setattr(runtime, "processor", Processor)
    return calls


@dataclass
class Example:
    count: object


def test_shared_serialization_preserves_graph_and_supported_types():
    graph = nx.DiGraph()
    graph.add_edge("a", "b", count=np.int64(3), labels={"y", "x"})
    value = {1: (graph, Example(np.float32(2.5)), Path("test.json"), np.bool_(True))}
    normalized = normalize_report_json(value)
    assert runner._json_detach(value) == json.loads(json.dumps(runtime._to_jsonable(value)))
    assert normalized["1"][1:] == [{"count": 2.5}, "test.json", True]
    graph_json = normalized["1"][0]
    edge = (graph_json.get("edges") or graph_json["links"])[0]
    assert edge["count"] == 3 and edge["labels"] == ["x", "y"]
    assert normalize_report_json({Path("path"): 1, (2, "a"): 3}) == {"path": 1, "(2, 'a')": 3}
    assert report_mismatch({"nested": {"ok": True}}, {"nested": {"ok": 1}}) == "$.nested.ok (bool != int)"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), np.float32("nan"), object(),
                                 {1: "x", "1": "y"}, {Path("path"): 1, "path": 2},
                                 {np.complex128(1j): "unsupported key"}])
def test_shared_serialization_rejects_lossy_values(bad):
    with pytest.raises((TypeError, ValueError)):
        normalize_report_json({"field": bad})


def test_completed_simulation_output_matches_reflection_input_end_to_end(tmp_path, monkeypatch):
    store, repo, root, _plan = modern_store(tmp_path)
    calls = install_processor(monkeypatch, reflection=True)
    runner.run_simulation_attempt(store)

    state = store.read_state()
    assert state.status == "completed", state.error
    assert len(calls) == 1
    assert state.output_manifest["reflection"]["status"] == "ready"

    attempt_id = state.attempt_id
    run_id = state.run_id
    report_name, report_bytes = api.load_verified_simulation_artifact(
        root, "project-test", attempt_id, "canonical_run_report",
    )
    reflection_name, reflection_bytes = api.load_verified_simulation_artifact(
        root, "project-test", attempt_id, "canonical_reflection_signals",
    )
    capture_name, capture_bytes = api.load_verified_simulation_artifact(
        root, "project-test", attempt_id, "reflection_capture",
    )

    report = json.loads(report_bytes)
    reflection = json.loads(reflection_bytes)
    capture = json.loads(capture_bytes)
    assert report == api.load_completed_simulation_report(root, "project-test", attempt_id)
    assert report["status"] == "success"

    private_root = output_store.artifact_root(store)
    private_stage = simulation_engine_stage_paths(private_root, run_id)
    public_stage = simulation_engine_stage_paths(repo, run_id)
    report_copies = (
        private_stage.raw_dir / "run_report.json",
        simulation_engine_run_report_path(private_root, run_id),
        public_stage.raw_dir / "run_report.json",
        simulation_engine_run_report_path(repo, run_id),
    )
    assert all(path.read_bytes() == report_bytes for path in report_copies)
    assert report_name == report_copies[1].name

    graph = report["initialize_result"]["network_signaling_applied"]["results"][0]["result"]["handler_result"]
    assert isinstance(graph, dict) and len(graph["nodes"]) == 2

    canonical_parsed = parse_reflection_upload(reflection_bytes, reflection_name)
    capture_parsed = parse_reflection_upload(capture_bytes, capture_name)
    canonical_context = normalize_reflection_signals_v2(canonical_parsed.uploaded_json)
    capture_context = normalize_reflection_signals_v2(capture_parsed.uploaded_json)
    assert capture["readiness"]["canonical_ready"] is True
    assert capture["candidate_reflection_payload"] == reflection
    assert canonical_parsed.uploaded_json == capture_parsed.uploaded_json == reflection
    assert canonical_context == capture_context
    assert {
        report["run_id"], reflection["run_id"], capture["run_id"],
        canonical_parsed.uploaded_json["run_id"], capture_parsed.uploaded_json["run_id"],
    } == {run_id}

    summary = report["run_summary"]["reflection_ingestion"]
    readiness = capture["readiness"]
    assert summary["saved_canonical"] is True
    assert summary["canonical_ready"] is True
    assert summary["accepted_envelope_count"] == readiness["accepted_envelope_count"] == len(capture["accepted_envelopes"])
    assert summary["decision_context_count"] == readiness["decision_context_count"] == canonical_parsed.decision_context_count
    assert summary["task_count"] == readiness["task_count"] == canonical_parsed.answer_count == 2
    assert summary["agent_count"] == canonical_parsed.agent_count
    assert canonical_parsed.comparability_index
    assert capture_parsed.comparability_index

    expected_units = set()
    for envelope in capture["accepted_envelopes"]:
        agent = envelope["agent"]
        decision = envelope["decision"]
        projected_agent = next(
            item for item in reflection["agents"] if item["agent_id"] == agent["agent_id"]
        )
        projected_decision = next(
            item for item in projected_agent["decisions"]
            if item["decision_context_id"] == decision["decision_context_id"]
        )
        assert projected_agent["agent_type"] == agent["agent_type"]
        assert projected_agent["profile_fingerprint"] == agent["profile_fingerprint"]
        assert projected_agent["pathway_package_fingerprint"] == agent["pathway_package_fingerprint"]
        for task in decision["tasks"]:
            projected_task = next(
                item for item in projected_decision["tasks"] if item["task_id"] == task["task_id"]
            )
            for field in (
                "answer_slot_id", "answer_slot_basis", "profile_fingerprint",
                "pathway_package_fingerprint", "outcome_contract_sha256",
            ):
                assert projected_task[field] == task[field]
            expected_units.add((
                agent["agent_id"], decision["decision_context_id"],
                decision["decision_point"], decision["tick"],
                task["task_id"], task["answer_slot_id"],
            ))
    observed_units = {
        (
            unit.agent_id, unit.decision_context_id, unit.decision_point,
            unit.tick, unit.task_id, unit.answer_slot_id,
        )
        for unit in canonical_context.answer_units
    }
    assert observed_units == expected_units

    downloaded = {
        "canonical_run_report": report_bytes,
        "canonical_reflection_signals": reflection_bytes,
        "reflection_capture": capture_bytes,
    }
    expected_paths = {
        "canonical_run_report": simulation_engine_run_report_path(private_root, run_id),
        "canonical_reflection_signals": simulation_engine_reflection_signals_path(private_root, run_id),
        "reflection_capture": simulation_engine_reflection_signals_capture_path(private_root, run_id),
    }
    manifest = state.output_manifest
    for artifact, data in downloaded.items():
        relative = expected_paths[artifact].relative_to(private_stage.stage_dir).as_posix()
        entry = next(item for item in manifest["files"] if item["path"] == relative)
        assert manifest["paths"][artifact] == str(expected_paths[artifact].resolve())
        assert len(data) == entry["size"]
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]

    assert output_store.validate_completion(store)


@pytest.mark.parametrize("mismatch", ["candidate", "run_id"])
def test_reflection_mismatch_is_not_published_as_canonical(tmp_path, monkeypatch, mismatch):
    store, repo, root, plan = modern_store(tmp_path)
    calls = install_processor(monkeypatch, reflection=True)
    private_root = output_store.artifact_root(store)
    runtime.processor(
        step_0_plan=plan, dashboard=None, artifact_repo_root=private_root,
    ).run()

    capture_path = simulation_engine_reflection_signals_capture_path(
        private_root, store.read_state().run_id,
    )
    reflection_path = simulation_engine_reflection_signals_path(
        private_root, store.read_state().run_id,
    )
    if mismatch == "candidate":
        capture = read_json_object(capture_path)
        capture["candidate_reflection_payload"]["agents"][0]["agent_type"] = "mismatched-type"
        atomic_write_json(capture_path, capture)
    else:
        reflection = read_json_object(reflection_path)
        reflection["run_id"] = "different-run"
        atomic_write_json(reflection_path, reflection)

    output_store.capture_completion(store)
    runner.finalize_retained_output(store, repo)

    state = store.read_state()
    assert len(calls) == 1
    assert state.status == "completed", state.error
    assert state.output_manifest["reflection"]["status"] == "diagnostic_only"
    assert reflection_path.is_file()  # Invalid/mismatched evidence remains retained.
    assert not simulation_engine_reflection_signals_path(repo, state.run_id).exists()
    report = api.load_completed_simulation_report(
        root, "project-test", state.attempt_id,
    )
    assert report["status"] == "success" and report["run_id"] == state.run_id
    with pytest.raises(ValueError, match="verified export"):
        api.load_verified_simulation_artifact(
            root, "project-test", state.attempt_id, "canonical_reflection_signals",
        )
    capture_name, capture_bytes = api.load_verified_simulation_artifact(
        root, "project-test", state.attempt_id, "reflection_capture",
    )
    assert parse_reflection_upload(capture_bytes, capture_name).answer_count == 2


def retry_store(monkeypatch, store, repo, root):
    # Exercise the actual API/envelopes without launching a real background process.
    monkeypatch.setattr(api, "launch_simulation_worker", lambda **kwargs: SimpleNamespace(pid=-1))
    monkeypatch.setattr(api.psutil, "Process", lambda pid: (_ for _ in ()).throw(api.psutil.NoSuchProcess(pid)))
    attempt = api.retry_simulation_finalization(root, repo, "project-test", store.read_state().attempt_id)
    retry = SimulationRunStore(store.run_dir.parent / attempt)
    retry.update_state(status="starting", phase="starting")
    return retry


@pytest.mark.parametrize("failure", ["report_write", "verification", "publication", "result_write"])
def test_finalization_failure_retains_results_and_retry_does_not_run_processor(tmp_path, monkeypatch, failure):
    store, repo, root, plan = modern_store(tmp_path)
    public = simulation_engine_stage_paths(repo, plan["run_config"]["run_id"]).stage_dir
    public.mkdir(parents=True)
    (public / "old.json").write_bytes(b"previous result")
    calls = install_processor(monkeypatch, reflection=True)
    with monkeypatch.context() as fault:
        if failure == "report_write":
            from simulation_engine.headless import report_artifacts
            write = report_artifacts._atomic_writer
            def fail_write(path, **kwargs):
                if Path(path).name.startswith("run_report_simulation_engine_"):
                    raise OSError("simulated report copy error")
                return write(path, **kwargs)
            fault.setattr(report_artifacts, "_atomic_writer", fail_write)
        elif failure == "verification":
            fault.setattr(runner, "verify_success_output", lambda **kwargs: (_ for _ in ()).throw(ValueError("simulated verification error")))
        elif failure == "publication":
            rename = output_store._rename
            def fail_publish(source, target):
                if source.name.startswith(".simulation-prepared"):
                    raise OSError("simulated publication error")
                return rename(source, target)
            fault.setattr(output_store, "_rename", fail_publish)
        else:
            write = store.write_result
            def fail_result(payload):
                if payload["status"] == "completed":
                    raise OSError("simulated terminal result error")
                return write(payload)
            fault.setattr(store, "write_result", fail_result)
        runner.run_simulation_attempt(store)
    assert len(calls) == 1
    state = store.read_state()
    assert state.status == "failed", state
    assert state.error["finalization_available"]
    assert output_store.evidence_path(store).is_file()
    if failure != "result_write":
        assert (public / "old.json").read_bytes() == b"previous result"
    original = store.state_path.read_bytes(), store.result_path.read_bytes(), output_store.completion_path(store).read_bytes()
    if failure in {"publication", "result_write"}:
        assert api.load_verified_simulation_artifact(root, "project-test", state.attempt_id, "canonical_run_report")[1]
    retry = retry_store(monkeypatch, store, repo, root)
    assert api.retry_simulation_finalization(root, repo, "project-test", state.attempt_id) == retry.read_state().attempt_id
    # Any processor construction on recovery is a regression.
    monkeypatch.setattr(runtime, "processor", lambda **kwargs: pytest.fail("Recovery constructed a processor"))
    runner.run_simulation_attempt(retry)
    assert retry.read_state().status == "completed", retry.read_state().error
    assert len(calls) == 1
    assert original == (store.state_path.read_bytes(), store.result_path.read_bytes(), output_store.completion_path(store).read_bytes())
    assert api.load_completed_simulation_report(root, "project-test", retry.read_state().attempt_id)["status"] == "success"
    name, data = api.load_verified_simulation_artifact(root, "project-test", retry.read_state().attempt_id, "canonical_reflection_signals")
    assert parse_reflection_upload(data, name).answer_count == 2


def test_execution_failure_retains_diagnostics_and_previous_publication(tmp_path, monkeypatch):
    store, repo, root, plan = modern_store(tmp_path)
    public = simulation_engine_stage_paths(repo, plan["run_config"]["run_id"]).stage_dir
    public.mkdir(parents=True)
    (public / "old.json").write_text("previous")
    install_processor(monkeypatch, fail=True)
    runner.run_simulation_attempt(store)
    assert store.read_state().status == "failed"
    assert store.read_state().error["type"] == "execution_failure"
    assert (public / "old.json").read_text() == "previous"
    assert simulation_engine_run_report_path(output_store.artifact_root(store), plan["run_config"]["run_id"]).is_file()
    with pytest.raises(RuntimeError, match="No verified retained"):
        api.retry_simulation_finalization(root, repo, "project-test", store.read_state().attempt_id)


def test_worker_death_after_computation_recovers_without_processor(tmp_path, monkeypatch):
    store, repo, root, plan = modern_store(tmp_path)
    install_processor(monkeypatch, reflection=True)
    runtime.processor(step_0_plan=plan, dashboard=None, artifact_repo_root=output_store.artifact_root(store)).run()
    identity = SimulationWorkerIdentity(store.read_state().attempt_id, store.read_state().worker_instance_id, 99, 1, 1)
    store.attach_worker_identity(identity)
    monkeypatch.setattr(api, "simulation_worker_liveness", lambda *a, **k: SimpleNamespace(status="dead", reason="process_missing"))
    monkeypatch.setattr(runtime, "processor", lambda **kwargs: pytest.fail("reconciliation reran computation"))
    assert api.reconcile_simulation_run(root, repo, "project-test", store.read_state().attempt_id).status == "completed"


def test_terminal_state_write_failure_reconciles_committed_result(tmp_path, monkeypatch):
    store, repo, root, plan = modern_store(tmp_path)
    install_processor(monkeypatch)
    record = store.record_progress
    def fail_terminal(event, **kwargs):
        if event == "completed":
            raise OSError("state write failed")
        return record(event, **kwargs)
    monkeypatch.setattr(store, "record_progress", fail_terminal)
    runner.run_simulation_attempt(store)
    assert read_json_object(store.result_path)["status"] == "completed"
    assert not store.read_state().is_terminal
    identity = SimulationWorkerIdentity(store.read_state().attempt_id, store.read_state().worker_instance_id, 99, 1, 1)
    store.attach_worker_identity(identity)
    monkeypatch.setattr(api, "simulation_worker_liveness", lambda *a, **k: SimpleNamespace(status="dead", reason="process_missing"))
    assert api.reconcile_simulation_run(root, repo, "project-test", store.read_state().attempt_id).status == "completed"


def test_stale_heartbeat_is_not_worker_death(tmp_path, monkeypatch):
    store, repo, root, _ = modern_store(tmp_path)
    identity = SimulationWorkerIdentity(store.read_state().attempt_id, store.read_state().worker_instance_id, 99, 1, 1)
    store.attach_worker_identity(identity)
    atomic_write_json(store.heartbeat_path, {"heartbeat_at": "2000-01-01T00:00:00Z"})
    monkeypatch.setattr(api, "simulation_worker_liveness", lambda *a, **k: SimpleNamespace(status="alive", reason="verified"))
    view = api.read_simulation_run_view(root, "project-test", store.read_state().attempt_id)
    assert not view.state.is_terminal
    assert view.health_reason == "heartbeat_stale_process_verified"


def test_completed_report_is_independent_of_later_publication_and_detects_tampering(tmp_path, monkeypatch):
    store, repo, root, plan = modern_store(tmp_path)
    install_processor(monkeypatch)
    runner.run_simulation_attempt(store)
    report = api.load_completed_simulation_report(root, "project-test", store.read_state().attempt_id)
    simulation_engine_run_report_path(repo, plan["run_config"]["run_id"]).write_text('{"new":"result"}')
    assert api.load_completed_simulation_report(root, "project-test", store.read_state().attempt_id) == report
    private = simulation_engine_run_report_path(output_store.artifact_root(store), plan["run_config"]["run_id"])
    private.write_text('{"tampered":true}')
    with pytest.raises(ValueError, match="fingerprint"):
        api.load_verified_simulation_artifact(root, "project-test", store.read_state().attempt_id, "canonical_run_report")
    assert not output_store.recoverable(store)


def test_finalization_card_and_downloads_use_verified_bytes(tmp_path, monkeypatch):
    store, repo, root, _ = modern_store(tmp_path)
    install_processor(monkeypatch, reflection=True)
    runner.run_simulation_attempt(store)
    view = api.read_simulation_run_view(root, "project-test", store.read_state().attempt_id)
    downloads = []
    namespace = {
        "SimulationRunView": SimulationRunView,
        "ARTIFACT_REPOSITORY": SimpleNamespace(runtime_root=root),
        "load_verified_simulation_artifact": api.load_verified_simulation_artifact,
        "Path": Path,
        "st": SimpleNamespace(download_button=lambda label, **kwargs: downloads.append((label, kwargs)), caption=lambda text: None),
        "logger": SimpleNamespace(exception=lambda text: None),
    }
    function = _interface_function("_render_simulation_downloads")
    exec(compile(ast.Module(body=[function], type_ignores=[]), "downloads", "exec"), namespace)
    namespace["_render_simulation_downloads"]("project-test", view)
    assert [label for label, _ in downloads] == ["Download report", "Download Reflection data", "Download diagnostic capture"]
    assert json.loads(downloads[0][1]["data"]())["status"] == "success"
    builder = _load_progress_view_builder()
    card = builder("failed", finalization_available=True)
    assert card.major_label == "Simulation finished; results need verification"
    assert "does not rerun agents" in card.major_description


def test_save_exception_does_not_finalize_reflection_again_as_error(tmp_path, monkeypatch):
    owner = _bare_runtime_processor([])
    statuses = []
    owner._finalize_reflection_ingestion = lambda status: statuses.append(status) or {}
    owner._persist_run_report_artifacts = lambda report: (_ for _ in ()).throw(OSError("disk full"))
    with pytest.raises(OSError):
        runtime.processor.run(owner)
    assert statuses == ["success"]


def test_missing_completion_manifest_can_be_rebuilt_from_atomic_evidence(tmp_path, monkeypatch):
    store, repo, root, _ = modern_store(tmp_path)
    calls = install_processor(monkeypatch)
    write = output_store.atomic_write_json
    with monkeypatch.context() as fault:
        def fail_manifest(path, body):
            if Path(path).name == "completion.json":
                raise OSError("manifest storage unavailable")
            return write(path, body)
        fault.setattr(output_store, "atomic_write_json", fail_manifest)
        runner.run_simulation_attempt(store)
    assert store.read_state().status == "failed"
    assert not output_store.completion_path(store).exists()
    assert output_store.recoverable(store)
    retry = retry_store(monkeypatch, store, repo, root)
    runner.run_simulation_attempt(retry)
    assert retry.read_state().status == "completed", retry.read_state().error
    assert len(calls) == 1


def test_reconciliation_finishes_interrupted_publication_rename_pair(tmp_path, monkeypatch):
    store, repo, root, plan = modern_store(tmp_path)
    public = simulation_engine_stage_paths(repo, plan["run_config"]["run_id"]).stage_dir
    public.mkdir(parents=True)
    (public / "prior.json").write_text("prior")
    calls = install_processor(monkeypatch)
    runtime.processor(step_0_plan=plan, dashboard=None, artifact_repo_root=output_store.artifact_root(store)).run()
    output_store.capture_completion(store)
    manifest = runner.verify_success_output(repo_root=output_store.artifact_root(store), step_0_plan=plan, separate_reflection=True)
    rename = output_store._rename
    with monkeypatch.context() as fault:
        def crash_between_renames(source, target):
            rename(source, target)
            if target.name.startswith(".simulation-previous"):
                raise KeyboardInterrupt("simulated abrupt process death")
        fault.setattr(output_store, "_rename", crash_between_renames)
        with pytest.raises(KeyboardInterrupt):
            output_store.publish_output(store, repo, manifest)
    assert not public.exists()
    identity = SimulationWorkerIdentity(store.read_state().attempt_id, store.read_state().worker_instance_id, 99, 1, 1)
    store.attach_worker_identity(identity)
    monkeypatch.setattr(api, "simulation_worker_liveness", lambda *a, **k: SimpleNamespace(status="dead", reason="process_missing"))
    assert api.reconcile_simulation_run(root, repo, "project-test", store.read_state().attempt_id).status == "completed"
    assert simulation_engine_run_report_path(repo, plan["run_config"]["run_id"]).is_file()
    previous = output_store._publication_paths(store, repo)[2]
    assert (previous / "prior.json").read_text() == "prior"
    assert len(calls) == 1


@pytest.mark.parametrize("mode", ["invalid_capture", "invalid_canonical", "withheld"])
def test_reflection_problems_do_not_discard_verified_report(tmp_path, monkeypatch, mode):
    store, repo, root, plan = modern_store(tmp_path)
    install_processor(monkeypatch, reflection=True)
    runtime.processor(step_0_plan=plan, dashboard=None, artifact_repo_root=output_store.artifact_root(store)).run()
    from simulation_engine.contracts.contract import simulation_engine_reflection_signals_path, simulation_engine_reflection_signals_capture_path
    private_root = output_store.artifact_root(store)
    capture = simulation_engine_reflection_signals_capture_path(private_root, store.read_state().run_id)
    canonical = simulation_engine_reflection_signals_path(private_root, store.read_state().run_id)
    if mode == "invalid_capture":
        capture.write_bytes(b"invalid JSON")
    elif mode == "invalid_canonical":
        canonical.write_bytes(b"invalid JSON")
    else:
        body = read_json_object(capture)
        body["readiness"]["canonical_ready"] = False
        body["readiness"]["canonical_withheld_reason"] = "invalid_reflection_envelope"
        atomic_write_json(capture, body)
    output_store.capture_completion(store)
    runner.finalize_retained_output(store, repo)
    assert api.load_completed_simulation_report(root, "project-test", store.read_state().attempt_id)["status"] == "success"
    assert not simulation_engine_reflection_signals_path(repo, store.read_state().run_id).exists()
    with pytest.raises(ValueError, match="verified export"):
        api.load_verified_simulation_artifact(root, "project-test", store.read_state().attempt_id, "canonical_reflection_signals")
    if mode != "invalid_capture":
        name, data = api.load_verified_simulation_artifact(root, "project-test", store.read_state().attempt_id, "reflection_capture")
        assert parse_reflection_upload(data, name).answer_count == 2
    else:
        name, data = api.load_verified_simulation_artifact(root, "project-test", store.read_state().attempt_id, "reflection_capture")
        assert data == b"invalid JSON"
        assert store.read_state().output_manifest["reflection"]["status"] == "diagnostic_only"
        with pytest.raises(ValueError):
            parse_reflection_upload(data, name)


def test_modern_cancel_retains_partial_outputs(tmp_path, monkeypatch):
    store, repo, root, plan = modern_store(tmp_path)
    class CancellingProcessor:
        def __init__(self, **kwargs):
            self.root = kwargs["artifact_repo_root"]
        def run(self):
            stage = simulation_engine_stage_paths(self.root, plan["run_config"]["run_id"]).stage_dir
            stage.mkdir(parents=True)
            (stage / "partial.json").write_text("saved evidence")
            store.request_cancel(attempt_id=store.read_state().attempt_id)
            raise KeyboardInterrupt("cancel")
    monkeypatch.setattr(runtime, "processor", CancellingProcessor)
    runner.run_simulation_attempt(store)
    assert store.read_state().status == "cancelled"
    stage = simulation_engine_stage_paths(output_store.artifact_root(store), plan["run_config"]["run_id"]).stage_dir
    assert (stage / "partial.json").read_text() == "saved evidence"
    assert not simulation_engine_stage_paths(repo, plan["run_config"]["run_id"]).stage_dir.exists()


def test_changed_report_is_not_silently_repaired_or_published(tmp_path, monkeypatch):
    store, repo, root, plan = modern_store(tmp_path)
    install_processor(monkeypatch)
    runtime.processor(step_0_plan=plan, dashboard=None, artifact_repo_root=output_store.artifact_root(store)).run()
    path = simulation_engine_run_report_path(output_store.artifact_root(store), store.read_state().run_id)
    report = read_json_object(path)
    report["seed"] = "DO_NOT_PRINT_RESPONSE"
    atomic_write_json(path, report)
    output_store.capture_completion(store)
    with pytest.raises(RuntimeError, match="reports differ") as failure:
        runner.finalize_retained_output(store, repo)
    assert "$.seed" in str(failure.value)
    assert "DO_NOT_PRINT_RESPONSE" not in str(failure.value)
    assert path.is_file()
    assert not simulation_engine_stage_paths(repo, store.read_state().run_id).stage_dir.exists()


def test_forged_completed_record_rejected_when_decision_point_missing(tmp_path, monkeypatch):
    store, repo, root, plan = modern_store(tmp_path)
    install_processor(monkeypatch)
    runtime.processor(step_0_plan=plan, dashboard=None, artifact_repo_root=output_store.artifact_root(store)).run()
    evidence = read_json_object(output_store.evidence_path(store))
    evidence["report"]["decision_points"] = {}
    from simulation_engine.headless.atomic_io import json_fingerprint
    evidence["report_fingerprint"] = json_fingerprint(evidence["report"])
    atomic_write_json(output_store.evidence_path(store), evidence)
    assert not output_store.recoverable(store)


def test_legacy_rollback_archives_the_failed_attempts_files(tmp_path, monkeypatch):
    store, repo, root, plan = _attempt_store(tmp_path)
    stage = simulation_engine_stage_paths(repo, plan["run_config"]["run_id"]).stage_dir
    stage.mkdir(parents=True)
    (stage / "prior.json").write_text("prior")
    runner.snapshot_pre_attempt_output(store, repo_root=repo, run_id=store.read_state().run_id)
    (stage / "prior.json").write_text("changed")
    (stage / "new.json").write_text("new evidence")
    runner.restore_pre_attempt_output(store, repo_root=repo, run_id=store.read_state().run_id)
    archived = store.recovery_dir / "interrupted_output"
    assert (archived / "new.json").read_text() == "new evidence"
    assert (archived / "prior.json").read_text() == "changed"
    assert (stage / "prior.json").read_text() == "prior"


def test_retry_finalization_refuses_conflicting_active_attempt(tmp_path, monkeypatch):
    store, repo, root, _ = modern_store(tmp_path)
    install_processor(monkeypatch)
    with monkeypatch.context() as fault:
        fault.setattr(runner, "verify_success_output", lambda **kwargs: (_ for _ in ()).throw(ValueError("verification failed")))
        runner.run_simulation_attempt(store)
    retry = retry_store(monkeypatch, store, repo, root)
    # An unrelated active simulation cannot be replaced by a stale recovery click.
    body = retry.read_input()
    body["operation"] = "simulate"
    body["retries_attempt_id"] = None
    retry.input_path.unlink()
    retry.create_input(body)
    with pytest.raises(RuntimeError, match="already active"):
        api.retry_simulation_finalization(root, repo, "project-test", store.read_state().attempt_id)


def test_symlinked_prepared_directory_cannot_receive_publication_writes(tmp_path, monkeypatch):
    store, repo, root, plan = modern_store(tmp_path)
    install_processor(monkeypatch)
    runtime.processor(step_0_plan=plan, dashboard=None, artifact_repo_root=output_store.artifact_root(store)).run()
    output_store.capture_completion(store)
    manifest = runner.verify_success_output(repo_root=output_store.artifact_root(store), step_0_plan=plan, separate_reflection=True)
    target, prepared, previous = output_store._publication_paths(store, repo)
    prepared.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (prepared / "raw").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic links"):
        output_store.publish_output(store, repo, manifest)
    assert list(outside.iterdir()) == []


def test_legacy_report_remains_downloadable_after_new_publication(tmp_path, monkeypatch):
    legacy, repo, root, plan = _attempt_store(tmp_path)
    report = {"run_id": plan["run_config"]["run_id"], "status": "success",
              "decision_points": {}, "run_summary": {
                  "execution_failure_count": 0, "execution_failures": [],
              }}
    class LegacyProcessor:
        def __init__(self, **kwargs):
            pass
        def run(self):
            _write_success_artifacts(repo, plan, report)
            return report
    with monkeypatch.context() as legacy_patch:
        legacy_patch.setattr(runtime, "processor", LegacyProcessor)
        runner.run_simulation_attempt(legacy)
    original = legacy.state_path.read_bytes(), legacy.result_path.read_bytes()
    # A separate new-layout attempt publishes into the same compatibility path.
    new, _new_repo, _new_root, _ = modern_store(tmp_path / "new")
    payload = new.read_input()
    payload["repo_root"] = str(repo)
    new.input_path.unlink()
    new.create_input(payload)
    install_processor(monkeypatch)
    runtime.processor(step_0_plan=plan, dashboard=None,
                      artifact_repo_root=output_store.artifact_root(new)).run()
    runner.finalize_retained_output(new, repo)
    assert api.load_completed_simulation_report(root, "project-test", legacy.read_state().attempt_id) == report
    name, data = api.load_verified_simulation_artifact(
        root, "project-test", legacy.read_state().attempt_id, "canonical_run_report",
    )
    assert json.loads(data) == report
    assert original == (legacy.state_path.read_bytes(), legacy.result_path.read_bytes())


def test_recoverable_ui_click_launches_only_finalization(tmp_path, monkeypatch):
    from contextlib import nullcontext
    store, repo, root, _ = modern_store(tmp_path)
    install_processor(monkeypatch)
    with monkeypatch.context() as fault:
        fault.setattr(runner, "verify_success_output", lambda **kwargs: (_ for _ in ()).throw(ValueError("verification failed")))
        runner.run_simulation_attempt(store)
    view = api.read_simulation_run_view(root, "project-test", store.read_state().attempt_id)
    buttons, recovery_calls = [], []
    session = SimpleNamespace()
    namespace = {
        "SimulationRunView": SimulationRunView,
        "ARTIFACT_REPOSITORY": SimpleNamespace(runtime_root=root), "PACKAGE_ROOT": repo,
        "st": SimpleNamespace(session_state=session, empty=lambda: None, rerun=lambda: None,
                              columns=lambda *args, **kwargs: (nullcontext(), nullcontext()),
                              button=lambda label, **kwargs: buttons.append(label) or True),
        "render_response_preview": lambda *args, **kwargs: None,
        "render_run_progress": lambda *args: None,
        "_simulation_run_progress_view": _load_progress_view_builder(),
        "_render_simulation_downloads": lambda *args: None,
        "retry_simulation_run": lambda *args: pytest.fail("UI requested computation"),
        "retry_simulation_finalization": lambda *args: recovery_calls.append(args) or "linked-finalizer",
    }
    function = _interface_function("_render_project_simulation_run")
    exec(compile(ast.Module(body=[function], type_ignores=[]), "recovery_ui", "exec"), namespace)
    namespace[function.name]("project-test", initial_view=view)
    assert buttons == ["Retry finalization"]
    assert len(recovery_calls) == 1
    assert session.simulation_headless_attempt_id == "linked-finalizer"


def test_repeated_worker_dispatch_cannot_rerun_a_terminal_attempt(tmp_path, monkeypatch):
    store, repo, root, _ = modern_store(tmp_path)
    calls = install_processor(monkeypatch)
    runner.run_simulation_attempt(store)
    original = store.state_path.read_bytes(), store.result_path.read_bytes()
    runner.run_simulation_attempt(store)
    assert len(calls) == 1
    assert original == (store.state_path.read_bytes(), store.result_path.read_bytes())


def test_forged_success_cannot_hide_nested_execution_failures(tmp_path, monkeypatch):
    store, repo, root, plan = modern_store(tmp_path)
    install_processor(monkeypatch)
    runtime.processor(step_0_plan=plan, dashboard=None,
                      artifact_repo_root=output_store.artifact_root(store)).run()
    evidence = read_json_object(output_store.evidence_path(store))
    evidence["report"]["decision_points"]["1"]["execution_failures"] = [{"scope": "tick"}]
    from simulation_engine.headless.atomic_io import json_fingerprint
    evidence["report_fingerprint"] = json_fingerprint(evidence["report"])
    atomic_write_json(output_store.evidence_path(store), evidence)
    assert not output_store.recoverable(store)


def test_stubbed_agent_answers_survive_recovery_and_reflection_upload(tmp_path, monkeypatch):
    store, repo, root, _ = modern_store(tmp_path)
    model_calls = []
    calls = install_processor(monkeypatch, reflection=True, model_calls=model_calls)
    with monkeypatch.context() as fault:
        fault.setattr(runner, "verify_success_output", lambda **kwargs: (_ for _ in ()).throw(ValueError("verification failed")))
        runner.run_simulation_attempt(store)
    assert store.read_state().error["finalization_available"], store.read_state().error
    assert "responder" in model_calls
    before = list(model_calls)
    retry = retry_store(monkeypatch, store, repo, root)
    monkeypatch.setattr(runtime, "processor", lambda **kwargs: pytest.fail("Recovery constructed a processor"))
    runner.run_simulation_attempt(retry)
    assert retry.read_state().status == "completed", retry.read_state().error
    assert model_calls == before and len(calls) == 1
    for artifact in ("canonical_reflection_signals", "reflection_capture"):
        name, data = api.load_verified_simulation_artifact(root, "project-test", retry.read_state().attempt_id, artifact)
        assert parse_reflection_upload(data, name).answer_count == 1


def test_failed_computation_can_download_only_its_diagnostic_capture(tmp_path, monkeypatch):
    store, repo, root, _ = modern_store(tmp_path)
    install_processor(monkeypatch, reflection=True, fail=True)
    runner.run_simulation_attempt(store)
    view = api.read_simulation_run_view(root, "project-test", store.read_state().attempt_id)
    assert view.state.status == "failed"
    assert not view.report_available and not view.finalization_available
    name, data = api.load_verified_simulation_artifact(root, "project-test", view.state.attempt_id, "reflection_capture")
    assert json.loads(data)["readiness"]["canonical_ready"] is False
    with pytest.raises(ValueError, match="verified export"):
        api.load_verified_simulation_artifact(root, "project-test", view.state.attempt_id, "canonical_reflection_signals")


def _offline_continuation_plan(run_id: str) -> dict:
    return {
        "schema_version": "simulation_step_0_plan.v1",
        "run_config": {"run_id": run_id, "seed": 7, "decision_points": 1,
                       "ticks_per_decision_point": 1,
                       "execution_plan": [{"type": "network_snapshot"}],
                       "reflection_ingestion": {"enabled": False}},
        "elements": [], "network": {}, "abm": {}, "lifecycle": {"rules": []},
    }


def _continuation_attempt(tmp_path, plan, *, checkpoint_format="chunked_v1"):
    """Attempt store wired to a real durable store, launch intent and scientific tree."""
    store, repo, root, _prior = _attempt_store(tmp_path, plan=plan)
    payload = store.read_input()
    payload.update(output_layout="attempt.v1")
    frozen = json.loads(json.dumps(plan))
    frozen["run_config"]["checkpoint_format"] = checkpoint_format
    payload["step_0_plan"] = frozen
    durable_dir = tmp_path / "durable"
    durable_dir.mkdir(parents=True, exist_ok=True)
    cont_path = durable_dir / "continuation.db"
    with ContinuationStore(cont_path, checkpoint_format=checkpoint_format) as durable:
        durable.initialize_lineage("lineage", frozen["run_config"]["run_id"])
    payload["continuation"] = {"store_path": str(cont_path), "lineage_id": "lineage"}
    store.input_path.unlink()
    fingerprint = store.create_input(payload)
    store.update_state(input_fingerprint=fingerprint)
    with ContinuationStore(cont_path, create=False) as durable:
        # Launch intent is persisted before spawn; the runner verifies it first.
        durable.record_control("launch_intent", {
            "worker_instance_id": store.read_state().worker_instance_id,
            "attempt_id": store.read_state().attempt_id,
            "run_id": frozen["run_config"]["run_id"],
        }, admin=True)
    engine_link = repo / "simulation_engine"
    engine_link.symlink_to(ENGINE, target_is_directory=True)
    return store, repo, root, frozen


@pytest.mark.parametrize("mode", ["gap_restored", "gap_restore_also_fails"])
def test_continuation_publication_failure_restores_previous_output_and_recovers(tmp_path, monkeypatch, mode):
    plan = _offline_continuation_plan(f"continuation_publication_gap_{uuid4().hex[:8]}")
    store, repo, root, frozen = _continuation_attempt(tmp_path, plan)
    run_id = frozen["run_config"]["run_id"]
    public = simulation_engine_stage_paths(repo, run_id).stage_dir
    public.mkdir(parents=True)
    (public / "old.json").write_text("previous")
    transport = StaticPreparedTransport(default_response={"choices": [{"message": {"content": "{}"}}]})
    constructed = []
    real_processor = runtime.processor

    class RunnerProcessor:
        def __init__(self, *, step_0_plan, dashboard, artifact_repo_root, continuation):
            constructed.append(step_0_plan)
            self._engine = real_processor(step_0_plan=step_0_plan,
                                          llm=continuation_transport_base(transport),
                                          artifact_repo_root=artifact_repo_root,
                                          continuation=continuation)

        def run(self):
            return self._engine.run()

    monkeypatch.setattr(runtime, "processor", RunnerProcessor)
    rename = output_store._rename
    with monkeypatch.context() as fault:
        def fail_publish(source, target):
            if source.name.startswith(".simulation-prepared"):
                raise OSError("simulated publication error")
            if mode == "gap_restore_also_fails" and source.name.startswith(".simulation-previous"):
                raise OSError("gap restore unavailable")
            return rename(source, target)
        fault.setattr(output_store, "_rename", fail_publish)
        runner.run_simulation_attempt(store)
    assert len(constructed) == 1 and not transport.dispatched
    state = store.read_state()
    assert state.status == "failed", state
    assert state.error["type"] == "publication_failure"
    assert state.error["finalization_available"]
    previous = output_store._publication_paths(store, repo)[2]
    if mode == "gap_restored":
        # The caught failure immediately re-exposes the previous publication.
        assert (public / "old.json").read_text() == "previous"
        assert not previous.exists()
    else:
        # A failed gap restore still records the failure and retains the previous output.
        assert not public.exists()
        assert (previous / "old.json").read_text() == "previous"
    with ContinuationStore(Path(store.read_input()["continuation"]["store_path"]), create=False) as durable:
        assert durable.owner_session() is None
    # Retained-evidence recovery republishes without a new processor or provider dispatch.
    retry = retry_store(monkeypatch, store, repo, root)
    monkeypatch.setattr(runtime, "processor",
                        lambda **kwargs: pytest.fail("Recovery constructed a processor"))
    runner.run_simulation_attempt(retry)
    assert retry.read_state().status == "completed", retry.read_state().error
    assert len(constructed) == 1 and not transport.dispatched
    report = api.load_completed_simulation_report(root, "project-test", retry.read_state().attempt_id)
    assert report["status"] == "success" and report["run_id"] == run_id
    if mode == "gap_restored":
        retry_previous = output_store._publication_paths(retry, repo)[2]
        assert (retry_previous / "old.json").read_text() == "previous"
    else:
        assert (previous / "old.json").read_text() == "previous"
