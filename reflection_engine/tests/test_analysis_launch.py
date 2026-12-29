"""Real detached dispatch, worker ownership, source identity and crash recovery."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import psutil
import time
from uuid import uuid4

import pytest

from reflection_engine.Reflection_engine_main.analysis_launch import AnalysisLaunchAPI
from reflection_engine.Reflection_engine_main.analysis_launch import launcher
from reflection_engine.Reflection_engine_main.headless_worker import ReflectionHeadlessAPI
from reflection_engine.Reflection_engine_main.headless_worker.run_store import ReflectionWorkerStoreError
from reflection_engine.Reflection_engine_main.reflection_execution_store import canonical_sha256
from reflection_engine.rule_distillation_system import Study, run_rule_distillation
from reflection_engine.rule_distillation_system.headless_worker import DistillationWorker
from reflection_engine.rule_distillation_system.tests.test_headless_worker import multi_cohort
from reflection_engine.tests.test_reflection_execution_resume import _payload, default_reflection_llm_configuration

from reflection_engine.rule_distillation_system.cohort_design import freeze
from reflection_engine.rule_distillation_system.cohorts import CONTROLS


def confirmed(api, *, study=None, **source):
    catalog = api.preview_rules(**source, study=study, controls=CONTROLS)
    return freeze(catalog, catalog["cohorts"])


ROOT = Path(__file__).resolve().parents[2]

# Inject only the model callbacks in the fresh thematic interpreter. The actual
# worker, checkpoint store, numerical analysis and both publications run normally.
MOCK_PROVIDER = """
import sys
if 'reflection_engine.Reflection_engine_main.headless_worker.worker' in sys.orig_argv:
    import json
    import os
    from types import SimpleNamespace
    from reflection_engine.Reflection_engine_main.llm import async_runtime_reflection
    async_runtime_reflection.time = SimpleNamespace(perf_counter=lambda: 0.0)
    from reflection_engine.Reflection_engine_main import reflection_execution_runner as execution
    from reflection_engine.Reflection_engine_main import dataset_measurement as dataset
    from reflection_engine.Reflection_engine_main.reflection_execution_store import canonical_sha256
    from reflection_engine.tests.test_reflection_execution_resume import _atomic_batch, _highlevel, distinct_label_embeddings
    def trace(fn):
        def call(req):
            with open(os.environ["REFLECTION_TEST_REQUESTS"], "a") as stream:
                stream.write(json.dumps([fn.__name__, canonical_sha256(req)]) + "\\n")
            return fn(req)
        return call
    def inject(measure):
        def controlled(*args, **kwargs):
            kwargs["llm_options"].update(atomic_batch_labeler=trace(_atomic_batch), hierarchical_llm=trace(_highlevel),
                                         semantic_embedding_callable=distinct_label_embeddings)
            return measure(*args, **kwargs)
        return controlled
    execution.run_reflection_measurement = inject(execution.run_reflection_measurement)
    dataset.run_dataset_measurement = inject(dataset.run_dataset_measurement)
"""


@pytest.fixture
def providers(tmp_path, monkeypatch):
    mocks = tmp_path / "provider-fixture"
    mocks.mkdir()
    (mocks / "sitecustomize.py").write_text(MOCK_PROVIDER)
    requests = tmp_path / "model-requests.jsonl"
    monkeypatch.setenv("REFLECTION_TEST_REQUESTS", str(requests))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(mocks), str(ROOT), os.environ.get("PYTHONPATH", ""))))
    return requests


def wait_for_results(api, launch_id, branches):
    deadline = time.monotonic() + 60
    results = {}
    while time.monotonic() < deadline:
        record = api.read(launch_id)
        for branch in branches:
            if branch in results:
                continue
            entry = record["branches"][branch]
            if entry["state"] == "pending":
                continue
            assert entry["state"] == "accepted", entry
            handle = entry["handle"]
            if branch == "rules":
                status = DistillationWorker(api.store.workspace).status(handle["job_id"])
            else:
                status = ReflectionHeadlessAPI(base_dir=api.store.workspace).read_attempt(
                    handle["execution_id"], handle["attempt_id"], include_events=False).state.to_dict()
            assert status["status"] not in {"cancelled", "failed", "interrupted"}, status.get("error")
            if status["status"] == "completed":
                results[branch] = api.result(launch_id, branch)
        if results.keys() == set(branches):
            return results
        time.sleep(.1)
    pytest.fail(f"Timed out waiting for {record}")


def capture(source):
    return dict(schema_version="simulation_reflection_capture.v2", run_id=source["run_id"],
                contract_revision=source["contract_revision"], candidate_reflection_payload=source)


@pytest.mark.parametrize("indexed", [False, True])
def test_detached_pair_after_caller_exit(tmp_path, providers, indexed):
    source = _payload()
    raw = json.dumps(source if indexed else capture(source), indent=1).encode()
    original = tmp_path / "original.json"
    original.write_bytes(raw)
    workspace = tmp_path / "results"
    script = """
from pathlib import Path
import sys
from reflection_engine.Reflection_engine_main.analysis_launch import AnalysisLaunchAPI
from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file
from reflection_engine.tests.test_reflection_execution_resume import default_reflection_llm_configuration
path, workspace = map(Path, sys.argv[1:3])
args = dict(dataset_ref=import_local_file(path, workspace / "imports")) if sys.argv[3] == "True" else dict(upload=path.read_bytes(), filename=path.name)
from reflection_engine.tests.test_analysis_launch import confirmed
api = AnalysisLaunchAPI(workspace)
print(api.submit(**args, rules=True, design=confirmed(api, **args), llm_configuration=default_reflection_llm_configuration()))
"""
    launch_id = subprocess.check_output([sys.executable, "-c", script, str(original), str(workspace), str(indexed)],
                                        cwd=ROOT, text=True, timeout=20).strip()
    original.unlink()
    api = AnalysisLaunchAPI(workspace)
    results = wait_for_results(api, launch_id, ["thematic", "rules"])
    record = api.read(launch_id)
    frozen = record["request"]["source"]
    digest = hashlib.sha256(raw).hexdigest()
    assert frozen["raw_sha256"] == results["rules"]["provenance"]["source_sha256"] == digest
    assert record["request"]["analyses"]["rules"]["study"] == json.loads(json.dumps(asdict(Study())))
    execution_id = record["branches"]["thematic"]["handle"]["execution_id"]
    draft = ReflectionHeadlessAPI(base_dir=workspace).run_store.load_measurement_draft(execution_id)
    if indexed:
        assert draft.uploaded_json == frozen["dataset_ref"]
        assert draft.measurement["counts"]["realised_observation_count"] == 12
        assert not (api.store.root / "uploads").exists()
    else:
        assert draft.source_uploaded_json == capture(source) and draft.uploaded_json == source
        assert Path(frozen["path"]).read_bytes() == raw
        assert frozen["raw_sha256"] != frozen["source_json_sha256"]
    print("RECONNECTED", launch_id, record["branches"], draft.measurement["measurement_sha256"],
          len(results["rules"]["cards"]), "workspace", workspace)


def test_replay_after_acceptance_on_either_side(tmp_path, providers):
    api = AnalysisLaunchAPI(tmp_path)
    raw = json.dumps(_payload()).encode()
    launch_id = api.prepare(upload=raw, rules=True, design=confirmed(api, upload=raw),
                            llm_configuration=default_reflection_llm_configuration())
    for branch in ("thematic", "rules"):
        # Exit the launcher between worker acceptance and its SQLite commit.
        script = """
import os,sys
from reflection_engine.Reflection_engine_main.analysis_launch import launcher
original = launcher.LaunchStore.save_branches
def crash(self, key, branches):
    if branches[sys.argv[3]]['state'] == 'accepted':
        os._exit(71)
    return original(self, key, branches)
launcher.LaunchStore.save_branches = crash
launcher.dispatch(sys.argv[1],sys.argv[2])
"""
        child = subprocess.run([sys.executable, "-c", script, str(tmp_path), launch_id, branch], cwd=ROOT)
        assert child.returncode == 71
        assert api.read(launch_id)["branches"][branch]["state"] == "pending"
    declaration = api.read(launch_id)["request"]["analyses"]["rules"]
    worker = DistillationWorker(tmp_path)
    end = time.monotonic() + 30
    while worker.result(declaration["job_id"]) is None:
        assert time.monotonic() < end
        time.sleep(.05)
    assert api.recover_pending() == [launch_id]
    results = wait_for_results(api, launch_id, ["thematic", "rules"])
    handles = api.read(launch_id)["branches"]
    launcher.dispatch(tmp_path, launch_id)
    assert api.read(launch_id)["branches"] == handles
    assert len(list(worker.store.root.glob("jobs/*/attempts/*"))) == 1
    assert len(list(tmp_path.glob("run_*/measurement_execution/runtime/attempts/*/state.json"))) == 1
    assert results["thematic"]["measurement_sha256"] == "55794c9e7bdf8f057eab890a2e0b23d8d9b7a984aa377986a15d0c63422cb33f"
    assert canonical_sha256(sorted(map(json.loads, providers.read_text().splitlines()))) == (
        "de137f0025105bc6b3423cf01d59b426d5dab70803ef0bade40d6b04b667c108")
    print("RECOVERED", launch_id, handles)


def test_busy_slot_retry_keeps_sibling(tmp_path, providers):
    api = AnalysisLaunchAPI(tmp_path)
    source, study = multi_cohort()
    raw = json.dumps(source).encode()
    kwargs = dict(upload=raw, rules=True, study=study, design=confirmed(api, upload=raw, study=study))
    owner = api.prepare(**kwargs, thematic=False)
    target = api.prepare(**kwargs, llm_configuration=default_reflection_llm_configuration())
    # Keep the competing real job in the slot during dispatch of the target.
    worker = DistillationWorker(tmp_path)
    first = api.read(owner)["request"]["analyses"]["rules"]["job_id"]
    launcher.dispatch(tmp_path, owner)
    pid = worker.status(first)["worker"]["pid"]
    psutil.Process(pid).suspend()
    try:
        launcher.dispatch(tmp_path, target)
        branches = api.read(target)["branches"]
        assert branches["rules"]["state"] == "busy"
        assert branches["rules"]["blocking_job_id"] == first
        assert api.result(target, "rules") is None
        assert branches["thematic"]["state"] == "accepted"
    finally:
        psutil.Process(pid).resume()
    wait_for_results(api, owner, ["rules"])
    api.dispatch(target, retry="rules")
    results = wait_for_results(api, target, ["thematic", "rules"])
    after = api.read(target)["branches"]
    assert after["thematic"] == branches["thematic"]
    assert after["rules"]["handle"]["job_id"] != first
    path = api.read(target)["request"]["source"]["path"]
    assert results["rules"] == json.loads(json.dumps(run_rule_distillation(path, study, design=kwargs["design"])))
    assert len(results["rules"]["decision_functions"]) == 2


def test_validation_replay_and_input_replacement(tmp_path):
    api = AnalysisLaunchAPI(tmp_path)
    raw = json.dumps(_payload()).encode()
    kwargs = dict(upload=raw, rules=True, thematic=False, launch_id=uuid4().hex, design=confirmed(api, upload=raw))
    launch_id = api.prepare(**kwargs)
    assert api.prepare(**kwargs) == launch_id
    with pytest.raises(ValueError, match="source or study"):
        api.prepare(**kwargs, study={"settings": {"seed": 12}})
    for changes in ({"upload": b"null"}, {"rules": False}, {"thematic": True},
                    {"repeat_evidence": [{"run_id": "different"}]}):
        with pytest.raises((TypeError, ValueError)):
            api.submit(**{**kwargs, **changes})
    with pytest.raises(ReflectionWorkerStoreError, match="Credential"):
        api.prepare(upload=raw, llm_configuration={**default_reflection_llm_configuration(),
                                                   "report": {"api_key": "forbidden"}})
    assert api.store.pending() == [launch_id]
    assert not list(tmp_path.glob("run_*")) and not (tmp_path / "rule_distillation").exists()


def test_same_click_from_two_clients_and_different_content_with_same_run_id(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    source, study = multi_cohort()
    api = AnalysisLaunchAPI(tmp_path)
    key = uuid4().hex
    options = dict(upload=json.dumps(source).encode(), thematic=False, rules=True, study=study, launch_id=key)
    options["design"] = confirmed(api, upload=options["upload"], study=study)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(lambda _: AnalysisLaunchAPI(tmp_path).submit(**options), range(2))) == [key, key]
    first = wait_for_results(api, key, ["rules"])["rules"]
    options.pop("launch_id")
    options["upload"] = json.dumps({**source, "producer": "different input"}).encode()
    with pytest.raises(ValueError, match="source or study"):
        api.submit(**options)
    options["design"] = confirmed(api, upload=options["upload"], study=study)
    second_key = api.submit(**options)
    second = wait_for_results(api, second_key, ["rules"])["rules"]
    assert first["run_id"] == second["run_id"]
    assert first["provenance"]["source_sha256"] != second["provenance"]["source_sha256"]
    assert api.result(key, "rules") == first
    assert len(list((tmp_path / "rule_distillation/jobs").glob("*/attempts/*"))) == 2


def test_changed_upload_after_commit_is_rejected_by_both_workers(tmp_path):
    raw = json.dumps(_payload()).encode()
    api = AnalysisLaunchAPI(tmp_path)
    key = api.prepare(upload=raw, rules=True, design=confirmed(api, upload=raw), llm_configuration=default_reflection_llm_configuration())
    path = Path(api.read(key)["request"]["source"]["path"])
    path.write_bytes(raw + b" ")
    launcher.dispatch(tmp_path, key)
    branches = api.read(key)["branches"]
    assert branches["thematic"]["state"] == "failed" and not list(tmp_path.glob("run_*"))
    assert branches["rules"]["state"] == "accepted"
    job = branches["rules"]["handle"]["job_id"]
    worker = DistillationWorker(tmp_path)
    end = time.monotonic() + 15
    while worker.status(job)["status"] != "failed":
        assert time.monotonic() < end
        time.sleep(.05)
    assert "source or study" in worker.status(job)["error"]
    assert api.result(key, "rules") is None


def test_thematic_result_survives_continue_and_finalize(tmp_path, providers, monkeypatch):
    from reflection_engine.tests.test_reflection_v3_measurement import _apply_all_controls

    api = AnalysisLaunchAPI(tmp_path)
    key = api.prepare(upload=json.dumps(_payload()).encode(), llm_configuration=default_reflection_llm_configuration())
    def unavailable(**kwargs):
        raise OSError("Simulated worker startup failure")
    with monkeypatch.context() as patch:
        patch.setattr("reflection_engine.Reflection_engine_main.headless_worker.api.launch_reflection_worker", unavailable)
        launcher.dispatch(tmp_path, key)
    accepted = api.read(key)["branches"]["thematic"]["handle"]
    assert api.result(key, "thematic") is None
    worker = ReflectionHeadlessAPI(base_dir=tmp_path)
    resumed = worker.continue_execution(accepted["execution_id"])
    assert resumed.attempt_id != accepted["attempt_id"]
    deadline = time.monotonic() + 45
    while True:
        state = worker.read_attempt(resumed.execution_id, resumed.attempt_id, include_events=False).state
        if state.is_terminal:
            break
        assert time.monotonic() < deadline
        time.sleep(.05)
    assert state.status == "completed", state.error
    draft = worker.run_store.load_measurement_draft(resumed.execution_id)
    assert api.result(key, "thematic") == draft.measurement
    ready = _apply_all_controls(worker.run_store, draft, draft.measurement)
    final = worker.run_store.finalize_measurement_draft(ready.run_id, expected_revision=ready.revision)
    assert not draft.draft_path.exists()
    assert AnalysisLaunchAPI(tmp_path).result(key, "thematic") == final.measurement
    assert api.read(key)["branches"]["thematic"]["handle"] == accepted

    attempt_store = worker.registry.attempt_store(resumed.execution_id, resumed.attempt_id)
    stored = json.loads(attempt_store.state_path.read_text())
    stored["resumes_attempt_id"] = None
    attempt_store.state_path.write_text(json.dumps(stored))
    with pytest.raises(ValueError, match="does not continue"):
        api.result(key, "thematic")


@pytest.mark.parametrize("ready", ["rules", "thematic"])
def test_export_resolves_sibling_independently_for_same_input(tmp_path, monkeypatch, ready):
    """Two launches share a simulation; a pending sibling never supplies another job's output."""
    import streamlit as st
    from reflection_engine.Reflection_engine_UI.current_outputs import current_outputs, select_execution
    from reflection_engine.Reflection_engine_main import reflection_run_store

    api = AnalysisLaunchAPI(tmp_path)
    raw = json.dumps(_payload()).encode()
    first, second = [api.prepare(upload=raw, rules=True, design=confirmed(api, upload=raw), llm_configuration=default_reflection_llm_configuration())
                     for _ in range(2)]
    store = reflection_run_store.ReflectionRunStore(tmp_path)
    monkeypatch.setattr(reflection_run_store, "ReflectionRunStore", lambda: store)
    state = {}
    monkeypatch.setattr(st, "session_state", state)
    monkeypatch.setattr(st, "query_params", {})
    execution = api.read(second)["request"]["analyses"]["thematic"]["execution_id"]
    select_execution(store, execution)
    assert state["reflection_output_launch"] == second != first
    from types import SimpleNamespace
    record = SimpleNamespace(run_id=execution, measurement=_payload())
    published = dict(run_id=record.measurement["run_id"], cards=[], decision_functions=[])
    def resolve_rules(self, launch_id, branch):
        assert launch_id == second and branch == "rules"
        return published if ready == "rules" else None
    def resolve_thematic(self, launch_id):
        assert launch_id == second
        return record if ready == "thematic" else None
    monkeypatch.setattr(AnalysisLaunchAPI, "result", resolve_rules)
    monkeypatch.setattr(AnalysisLaunchAPI, "thematic_record", resolve_thematic)
    selection = current_outputs()
    assert selection.record is (record if ready == "thematic" else None)
    assert selection.rules is (published if ready == "rules" else None)
    assert len(selection.notices) == 1
