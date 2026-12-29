from __future__ import annotations

from copy import deepcopy
import csv
import gzip
import io
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from shared_json_io import load_json

from pre_simulation.profile_builder.domain.config import (
    Config, DegeneracyConfig, MMRConfig, PopulationConfig, SteeringConfig,
    TerminationConfig, ValueConfig, VariableConfig,
)
from pre_simulation.profile_builder.domain.state import Profile, State
from pre_simulation.profile_builder.headless.runner import _phase_for_snapshot, publish_profile_batch
from pre_simulation.profile_builder.optimization import engine, stage_two_optimizer_algo as stage_two
from pre_simulation.profile_builder.orchestration import backened_orchesrtator as backend
from pre_simulation.profile_builder.storage import result_download as downloads
from pre_simulation.profile_builder.storage.stage1_results import candidate_records, candidate_csv_rows, pool_payload
from pre_simulation.profile_builder.storage.store import FileStore
from pre_simulation.shared.project_manager import ArtifactInput, PreSimulationProjectStore


def config(n=2):
    return Config(
        population=PopulationConfig(N=n, variables=(VariableConfig(variable="age", values=(
            ValueConfig("young", .5, n // 2, .03, None), ValueConfig("old", .5, n // 2, .03, None),
        )),)),
        steering=SteeringConfig(5., 6.8, 30., 1.),
        termination=TerminationConfig(.07, .03, None, 25, .002, 1., 300),
        degeneracy=DegeneracyConfig(.08, 3, 15), mmr=MMRConfig(.65, 6., 1e-8),
    )


def state_with_pool(size=4, n=2):
    state = State.initialise(config(n))
    state.run_id = "run_pool__o1"
    state.batch_run_id, state.order_id, state.agent_type = "run_pool", "O1", "citizen"
    state.Gt = [Profile(("young" if i % 2 == 0 else "old",), {"original": [i]}, f"viability-{i}", i) for i in range(size)]
    state.Mt = state.t = size
    for profile in state.Gt:
        state.nt[("age", profile.path[0])] += 1
    engine.compute_realised_proportions(state, state.config)
    state.fit_metrics = engine.compute_fit_metrics(state, state.config)
    state.termination.terminated = True
    state.termination.needs_mmr = size > n
    state.termination.success = size == n
    return state


def test_boundary_persistence_builder_isolation_and_checkpoint_roundtrip(tmp_path):
    store = FileStore(tmp_path / "store")
    state = state_with_pool()
    controller = backend.RunController(state.config, state, SimpleNamespace(), store, builder_agent=object())
    event = backend._finalise_stage_one_termination(controller, state.snapshot())
    assert event.phase == "stage2" and event.snapshot["accepted_count"] == 4
    assert _phase_for_snapshot(event.snapshot, "stage2") == "stage1"
    original = deepcopy(state.stage1_pool)
    boundary = load_json(store.runs_dir / state.run_id / "stage1_pool.json.gz")
    assert len(boundary["stage1_pool"]) == 4
    selector = stage_two.create_selector_state(state, state.config)
    # Both selected candidates have identical attributes, but distinct indices.
    selector.selected_indices = [2, 0]
    selector.selected_profiles = [state.Gt[2], state.Gt[0]]
    stage_two.finalise_selector(selector, state, state.config)
    backend._transition_to_builder_or_complete(controller, None, "stage2_mmr")
    backend._apply_builder_batch_result(controller.builder_state, ("young",), [0, 1],
        SimpleNamespace(narratives=[{"new": 1}, {"new": 2}], errors=[], raw_response="builder-response"))
    backend._finalise_builder(controller)
    assert state.stage1_pool == original
    assert state.stage1_output.stage1_pool == original
    assert state.selected_candidate_indices == (2, 0)
    assert [p.raw_response for p in state.stage1_output.profiles] == ["builder-response"] * 2
    store.save_run(state)
    store.save_checkpoint(state, {}, state.t)
    restored, cache = store.load_checkpoint(state.run_id)
    assert cache == {} and restored.stage1_pool == original
    assert restored.stage1_output.selected_candidate_indices == (2, 0)
    assert restored.stage1_terminal_snapshot["accepted_count"] == 4
    restored.Gt[0].narrative["altered"] = True
    assert restored.stage1_pool == original
    saved = store.load_run(state.run_id)
    assert saved["selected_candidate_indices"] == [2, 0]
    assert saved["stage1_pool"][0]["raw_response"] == "viability-0"


@pytest.mark.parametrize("surplus", [False, True])
def test_selection_with_or_without_mmr_preserves_pool_and_final_size(tmp_path, surplus):
    state = state_with_pool(100 if surplus else 20, n=20)
    controller = backend.RunController(state.config, state, SimpleNamespace(cache={}), FileStore(tmp_path / "store"))
    event = backend._finalise_stage_one_termination(controller, state.snapshot())
    while not event.run_complete:
        event = backend.advance_run(controller)
    assert len(state.stage1_output.profiles) == 20
    assert len(state.stage1_pool) == (100 if surplus else 20)
    assert len(state.selected_candidate_indices) == 20
    assert len(set(state.selected_candidate_indices)) == 20
    assert [state.stage1_pool[i].path for i in state.selected_candidate_indices] == [p.path for p in state.stage1_output.profiles]


def test_old_checkpoint_defaults_are_backward_compatible(tmp_path):
    store = FileStore(tmp_path / "store")
    original = state_with_pool()
    backend._package_output(original, "stage1_success")
    payload = store._serialise_state(original)
    for key in ("stage1_pool", "selected_candidate_indices", "stage1_terminal_snapshot"):
        payload.pop(key)
        payload["stage1_output"].pop(key)
    restored = store._deserialise_state(payload)
    assert restored.stage1_pool is None and restored.selected_candidate_indices is None
    assert restored.stage1_output.stage1_pool is None
    assert restored.Gt == original.Gt


def test_synchronous_run_preserves_original_pool_and_selected_population(tmp_path, monkeypatch):
    state = state_with_pool(100, n=20)
    monkeypatch.setattr(backend, "_initialise_or_resume", lambda *args, **kwargs: state)
    completed = backend.run(state.config, SimpleNamespace(cache={}), FileStore(tmp_path / "store"))
    assert len(completed.stage1_pool) == 100
    assert len(completed.stage1_output.profiles) == 20
    assert len(completed.selected_candidate_indices) == 20


def test_duplicate_paths_and_multiple_orders_have_exact_final_links():
    profiles = [{"path": ["same"], "narrative": {}, "raw_response": "", "step_accepted": i} for i in range(4)]
    first = candidate_records(profiles, ["age"], [2, 0], batch_run_id="batch", child_run_id="batch__o1", order_id="O1", agent_type="citizen")
    second = candidate_records(profiles, ["age"], [1, 3], batch_run_id="batch", child_run_id="batch__o2", order_id="O2", agent_type="citizen", first_profile_id=2)
    assert len({row["candidate_id"] for row in first + second}) == 8
    assert [row["final_profile_id"] for row in first] == [1, None, 0, None]
    assert [row["final_profile_id"] for row in second] == [None, 2, None, 3]
    assert [row["acceptance_step"] for row in first] == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="invalid"):
        candidate_records(profiles, ["age"], [0, 0], batch_run_id="b", child_run_id="c", order_id="O1", agent_type="citizen")


def test_categorical_names_cannot_overwrite_analysis_metadata_or_each_other():
    records = candidate_records(
        [{"path": ["category-id", "prefixed-category", "original-narrative-category"], "step_accepted": 0}],
        ["candidate_id", "attribute:candidate_id", "narrative_json"], [],
        batch_run_id="b", child_run_id="c", order_id="O1", agent_type="citizen",
    )
    row = candidate_csv_rows(records)[0]
    assert row["candidate_id"] == "c:candidate-1"
    assert row["attribute:attribute:candidate_id"] == "category-id"
    assert row["attribute:candidate_id"] == "prefixed-category"
    assert row["attribute:narrative_json"] == "original-narrative-category"


def test_batch_single_export_publication_and_zip_preserve_handoffs(tmp_path, monkeypatch):
    from test_profile_builder_report import _runtime
    from pre_simulation.profile_builder.storage import store as store_module
    # Redirect every generated reporting/canonical artifact away from the repo.
    monkeypatch.setattr(store_module, "__file__", str(tmp_path / "repo/pre_simulation/profile_builder/storage/store.py"))
    store = FileStore(tmp_path / "store")
    runtime = _runtime("citizen", with_mmr=False, with_rules=False)
    baseline = store.save_profile_order_batch(batch_run_id="run_baseline", order_runtimes=[runtime])
    before = {key: Path(baseline[key]).read_bytes() for key in ("profiles_csv", "ready_for_infusion_csv", "profiles_profile_builder_memory_pathway_csv", "agents_profile_builder_network_builder_csv")}
    final = runtime.result_state.stage1_output.profiles
    pool = deepcopy([final[1], final[3], final[0], final[0], final[2], final[3]])
    runtime.child_run_id = "run_new__o1"
    runtime.result_state.stage1_pool = tuple(pool)
    runtime.result_state.selected_candidate_indices = (2, 0, 4, 1)
    terminal = deepcopy(runtime.stage1_progress_history[-1])
    terminal["accepted_count"], terminal["step"] = 6, 6
    runtime.result_state.stage1_terminal_snapshot = terminal
    paths = store.save_profile_order_batch(batch_run_id="run_new", order_runtimes=[runtime])
    for key, value in before.items():
        assert Path(paths[key]).read_bytes() == value
    payload = load_json(paths["stage1_profiles_json"])
    assert payload["accepted_count"] == 6 and payload["selected_count"] == 4
    assert len(list(csv.DictReader(Path(paths["stage1_profiles_csv"]).open()))) == 6
    projects = PreSimulationProjectStore(tmp_path / "projects")
    project = projects.ensure_default_project()
    publication = publish_profile_batch(project_store=projects, project_id=project.project_id, paths=paths, batch=SimpleNamespace(orders=[runtime]), source={"run_id": "run_new"})
    result = downloads.prepare_profile_result_download(projects, project.project_id)
    assert downloads.read_stage1_candidate_result(result) == payload
    _, archive_bytes = downloads.build_profile_result_archive(projects, project.project_id, "run_new", publication["publication_fingerprint"])
    with ZipFile(io.BytesIO(archive_bytes)) as archive:
        assert archive.read("run_new/stage1_profiles.json.gz") == Path(paths["stage1_profiles_json"]).read_bytes()
        assert archive.read("run_new/stage1_profiles.csv") == Path(paths["stage1_profiles_csv"]).read_bytes()
        readme = archive.read("run_new/README.txt").decode()
        assert "acceptance_step" in readme and "final_profile_id" in readme
    # Legacy single-run reporting path exports the same analysis contract.
    single = {
        "run_id": "run_single", "config": store._to_jsonable(runtime.result_state.config),
        "profiles": [store._serialise_profile(p) for p in final], "agent_type": "citizen", "order_id": "O1",
        "stage1_pool": [store._serialise_profile(p) for p in pool], "selected_candidate_indices": [2, 0, 4, 1],
    }
    single_paths = store.save_restructured_output("run_single", single, runtime.stage1_progress_history)
    assert load_json(single_paths["stage1_profiles_json"])["accepted_count"] == 6
    second = deepcopy(runtime)
    second.order["order_id"] = "O2"
    second.child_run_id = "run_multi__o2"
    runtime.child_run_id = "run_multi__o1"
    multiple = store.save_profile_order_batch(batch_run_id="run_multi", order_runtimes=[runtime, second])
    combined = load_json(multiple["stage1_profiles_json"])
    assert combined["accepted_count"] == 12 and combined["selected_count"] == 8
    assert len({row["candidate_id"] for row in combined["candidates"]}) == 12
    assert sorted(row["final_profile_id"] for row in combined["candidates"] if row["selected_for_final"]) == list(range(8))
    assert len(list(csv.DictReader(Path(multiple["ready_for_infusion_csv"]).open()))) == 8


def test_pool_artifacts_are_a_pair_and_read_bytes_are_verified(tmp_path):
    from test_profile_builder_result_download import publish
    projects = PreSimulationProjectStore(tmp_path / "projects")
    project = projects.ensure_default_project()
    publish(projects, project.project_id)
    paths = projects.builder_paths(project.project_id, "profile_builder")
    # Extend a genuine publication through the normal API.
    old = projects.load_publication(project.project_id, "profile_builder")
    artifacts = {key: ArtifactInput.file(ref["path"], paths.builder_dir / ref["path"], artifact_type=ref["artifact_type"]) for key, ref in old.artifacts.items()}
    artifacts["stage1_profiles_csv"] = ArtifactInput.text("output/stage1_profiles.csv", "candidate_id\n1\n", artifact_type="csv")
    projects.publish(project.project_id, "profile_builder", artifacts, source=old.source)
    with pytest.raises(downloads.ProfileResultDownloadError, match="incomplete"):
        downloads.prepare_profile_result_download(projects, project.project_id)
    artifacts["stage1_profiles_json"] = ArtifactInput.json("output/stage1_profiles.json", pool_payload(old.source["run_id"], []))
    projects.publish(project.project_id, "profile_builder", artifacts, source=old.source)
    result = downloads.prepare_profile_result_download(projects, project.project_id)
    assert downloads.read_stage1_candidate_result(result)["accepted_count"] == 0
    next(a.path for a in result.artifacts if a.key == "stage1_profiles_json").write_bytes(b"invalid")
    with pytest.raises(downloads.ProfileResultDownloadError):
        downloads.read_stage1_candidate_result(result)
    with pytest.raises(downloads.ProfileResultDownloadError):
        downloads.build_profile_result_archive(projects, project.project_id, result.run_id, result.publication_fingerprint)
