"""Compact wire references must never escape into durable audit results."""

import asyncio
from copy import deepcopy
import json

import pytest
from shared_json_io import load_json

from pre_simulation.pathway_builder.algorithms import algo_2_redundancy as algo
from pre_simulation.pathway_builder.algorithms.algo_2_llm_adjudicator import (
    LLMRedundancyAdjudicator,
)


def comparison_set(profile=0):
    ids = [f"agent-{profile}:d2:i{i}:r0" for i in range(3)]
    return {
        "classifier_contract_version": 3,
        "audit_input_contract_version": 1,
        "audit_input_digest": f"{profile:064x}",
        "set_id": f"classifier-set-p{profile:05d}-audit-s00000000",
        "set_index": 0,
        "profile_index": profile,
        "agent_id": f"agent-{profile}",
        "audit_scope": "final_flat_full_audit",
        "stage": "flat_full_audit",
        "items": [{"item_id": item_id, "sentence": "Same text — unchanged.\n" * 100}
                  for item_id in ids],
        "owned_pairs": [{"left_id": ids[0], "right_id": ids[1],
                         "pair_key": algo.canonical_classifier_pair_key(ids[0], ids[1]),
                         "score_position": 0}],
    }


def wire(prompt):
    return json.loads(prompt.split("Comparison sets:\n", 1)[1].split("\n\nReturn JSON:", 1)[0])["sets"]


class Provider:
    def __init__(self, replies=None):
        self.prompts = []
        self.replies = iter(replies) if replies is not None else None

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if self.replies is not None:
            return json.dumps(next(self.replies))
        return json.dumps({"sets": [{"set": item["set"], "duplicates": [[0, 1]]}
                                    for item in wire(prompt)]})

    async def async_generate(self, prompt, **kwargs):
        await asyncio.sleep(0)
        return self.generate(prompt, **kwargs)


def test_prompt_preserves_text_and_hides_identity():
    sets = [comparison_set(1), comparison_set(2)]
    adjudicator = LLMRedundancyAdjudicator(Provider())
    prompt = adjudicator.build_set_prompt(sets)
    assert wire(prompt) == [
        {"set": i, "items": [item["sentence"] for item in payload["items"]]}
        for i, payload in enumerate(sets)
    ]
    for payload in sets:
        for secret in [payload["set_id"], payload["agent_id"], payload["audit_input_digest"]]:
            assert secret not in prompt
        for item in payload["items"]:
            assert item["item_id"] not in prompt


@pytest.mark.parametrize("concurrency", [1, 2])
def test_partial_retry_stable_refs_and_exact_durable_output(concurrency):
    sets = [comparison_set(i) for i in range(3)]
    original = deepcopy(sets)
    provider = Provider([
        {"sets": [{"set": 2, "duplicates": []}, {"set": 0, "duplicates": [[0, 1, 2]]}]},
        {"sets": [{"set": 1, "duplicates": [[0, 1]]}]},
    ])
    adjudicator = LLMRedundancyAdjudicator(provider, concurrent_requests=concurrency,
                                         retry_delays=(0,), sleep_fn=lambda _: None)
    results = adjudicator.adjudicate_set_batch(sets, batch_index=7)
    assert [row["set"] for row in wire(provider.prompts[1])] == [1]
    assert json.loads(provider.prompts[1].split("Return JSON:\n", 1)[1])["sets"][0]["set"] == 1
    assert sets == original
    for i, groups in enumerate([[ [0, 1, 2] ], [[0, 1]], []]):
        expected = adjudicator._apply_duplicate_groups(
            sets[i], [[sets[i]["items"][n]["item_id"] for n in group] for group in groups],
            request_id="classifier-batch-7", batch_index=7, batch_position=i + 1,
            batch_size=3, attempt_count=2 if i == 1 else 1,
        )
        assert results[i] == expected
        assert "set" not in results[i] and "duplicates" not in results[i]
    assert len(results[0]["ignored_relationships"]) == 2
    assert len(results[0]["pair_decisions"]) == 1
    assert adjudicator.telemetry_snapshot()["classifier_attempt_sizes"] == [3, 1]


@pytest.mark.parametrize("bad", [None, {}, "bad", [[0]], [[0, 0]], [[-1, 0]],
    [[0, 3]], [[0, "1"]], [[False, 1]], [[0, 1.0]], [[0, 1], [1, 2]]])
def test_invalid_group_does_not_discard_valid_sibling(bad):
    adjudicator = LLMRedundancyAdjudicator(Provider())
    sets = [comparison_set(), comparison_set(1)]
    parsed, error = adjudicator._parse_available_duplicate_groups(json.dumps({"sets": [
        {"set": 0, "duplicates": bad}, {"set": 1, "duplicates": []},
    ]}), sets)
    assert parsed == {1: []}
    assert error == "invalid_duplicate_groups"


@pytest.mark.parametrize("ref", [-1, 2, "0", False, 0.0, None])
def test_unknown_or_noninteger_set_cannot_bind(ref):
    adjudicator = LLMRedundancyAdjudicator(Provider())
    parsed, error = adjudicator._parse_available_duplicate_groups(json.dumps({"sets": [
        {"set": ref, "duplicates": [[0, 1]]}, {"set": 1, "duplicates": []},
    ]}), [comparison_set(), comparison_set(1)])
    assert parsed == {1: []}
    assert error == "invalid_duplicate_groups"


def test_duplicate_set_rejected_and_resolved_refs_ignored_on_retry():
    adjudicator = LLMRedundancyAdjudicator(Provider())
    parsed, error = adjudicator._parse_available_duplicate_groups(json.dumps({"sets": [
        {"set": 0, "duplicates": []}, {"set": 0, "duplicates": [[0, 1]]},
        {"set": 1, "duplicates": []},
    ]}), [comparison_set(), comparison_set(1)])
    assert parsed == {1: []} and error == "invalid_duplicate_groups"
    parsed, error = adjudicator._parse_available_duplicate_groups(json.dumps({"sets": [
        {"set": 0, "duplicates": [[0, 1]]}, {"set": 1, "duplicates": []},
    ]}), [comparison_set(1)], set_refs=[1])
    assert parsed == {0: []} and not error


@pytest.mark.parametrize("response,error", [("[]", "invalid_json"),
    ('{"sets":{}}', "missing_sets"), ('{}', "missing_set")])
def test_outer_schema_errors(response, error):
    assert LLMRedundancyAdjudicator(Provider())._parse_available_duplicate_groups(
        response, [comparison_set()]) == ({}, error)


@pytest.mark.parametrize("policy", ["include", "exclude"])
@pytest.mark.parametrize("concurrency", [1, 2])
def test_exhaustion_preserves_policy_and_error(policy, concurrency):
    provider = Provider([{}, {}])
    result = LLMRedundancyAdjudicator(provider, fail_policy=policy,
        concurrent_requests=concurrency, retry_delays=(0,), sleep_fn=lambda _: None
    ).adjudicate_set_batch([comparison_set()], batch_index=1)[0]
    assert result["pair_decisions"][0]["decision"] == policy
    assert result["llm_error"] == "missing_set"
    assert not result["llm_adjudicated"]
    assert result["classifier_attempt_count"] == 2


@pytest.mark.parametrize("count,sizes", [(1, [1]), (40, [40]), (41, [40, 1])])
@pytest.mark.parametrize("concurrency", [1, 3])
def test_set_count_batching_and_result_order(count, sizes, concurrency):
    provider = Provider()
    adjudicator = LLMRedundancyAdjudicator(provider, batch_size=40,
                                         concurrent_requests=concurrency)
    sets = [comparison_set(i) for i in range(count)]
    results = adjudicator.adjudicate_sets(sets)
    assert [row["set_id"] for row in results] == [row["set_id"] for row in sets]
    assert [len(wire(prompt)) for prompt in provider.prompts] == sizes
    assert adjudicator.telemetry_snapshot()["classifier_batch_sizes"] == sizes
    for source, result in zip(sets, results):
        assert result["profile_index"] == source["profile_index"]
        assert result["duplicate_groups"] == [[item["item_id"] for item in source["items"][:2]]]


def test_caller_mutation_during_request_cannot_change_mapping():
    sets = [comparison_set()]
    original = deepcopy(sets)
    class MutatingProvider(Provider):
        def generate(self, prompt, **kwargs):
            sets[0]["items"][0]["item_id"] = "other-agent"
            return super().generate(prompt, **kwargs)
    result = LLMRedundancyAdjudicator(MutatingProvider()).adjudicate_set_batch(sets, batch_index=1)[0]
    assert result["items"] == original[0]["items"]
    assert "other-agent" not in str(result)


def test_concurrent_batches_finish_out_of_order_with_private_namespaces():
    class ReversedProvider(Provider):
        async def async_generate(self, prompt, **kwargs):
            if not hasattr(self, "second_done"):
                self.second_done = asyncio.Event()
            if wire(prompt)[0]["items"][0] == "first batch":
                await self.second_done.wait()
            else:
                self.second_done.set()
            return self.generate(prompt, **kwargs)
    first, second = comparison_set(1), comparison_set(2)
    first["items"][0]["sentence"] = "first batch"
    second["items"][0]["sentence"] = "second batch"
    provider = ReversedProvider()
    results = LLMRedundancyAdjudicator(provider, concurrent_requests=2).adjudicate_set_batches(
        [(10, [first]), (11, [second])])
    assert wire(provider.prompts[0])[0]["items"][0] == "second batch"
    assert [batch[0]["agent_id"] for batch in results] == ["agent-1", "agent-2"]
    assert [batch[0]["classifier_batch_index"] for batch in results] == [10, 11]
    assert all(wire(prompt)[0]["set"] == 0 for prompt in provider.prompts)


def test_invalid_and_duplicate_pair_decisions_keep_existing_guards():
    settings, raw, scored, manifests, sets = audit_fixture()
    result = LLMRedundancyAdjudicator(Provider()).adjudicate_sets(sets)[0]
    decision = result["pair_decisions"][0]
    dirty = deepcopy(result)
    dirty["pair_decisions"] = [{**decision, "pair_key": "unknown"},
                              {**decision, "decision": "invalid"}, decision,
                              {**decision, "decision": "include"}]
    assert algo.restore_flat_classifier_set_scores(scored[0], [dirty], settings=settings) == (
        algo.restore_flat_classifier_set_scores(scored[0], [result], settings=settings))
    for version in (2, 3):
        compatible = {**result, "classifier_contract_version": version}
        assert algo.restore_flat_classifier_set_scores(scored[0], [compatible], settings=settings)[0]["llm_adjudicated"]


class FixedScorer:
    """Deterministic provider substitute; production scoring/restoration stays real."""
    def score_pairs(self, pairs, *, stage, settings):
        return [algo.SemanticPairScore(
            stage=stage, left_id=left.record_id, right_id=right.record_id,
            left_depth=left.depth, right_depth=right.depth,
            left_group=left.group, right_group=right.group,
            similarity_score=.8, similarity_source="bi_encoder",
        ) for left, right in pairs]


def audit_fixture():
    settings = algo.RedundancySettings(max_reasonings_per_group=2, analyze_within_group=True)
    raw, scored, manifests, sets = [], [], [], []
    for index in range(2):
        items = [{"kind": "edge", "source_var": "age", "target_var": "region",
                  "mechanism": (f"Agent {index + 1} responds to financial constraints" if i == 0
                                else f"Agent {index + 1} changes behaviour after community advice"),
                  "explanation": "Age and region jointly influence behaviour.", "group_size": 2}
                 for i in range(2)]
        batch = algo.score_flat_full_audit_batch(agent_id=index + 1, raw_items=items,
            settings=settings, scorer=FixedScorer(), pair_start=0, maximum_unique_texts=20)
        manifest = algo.flat_full_audit_manifest(agent_id=index + 1, raw_items=items, settings=settings)
        local = algo.build_bounded_classifier_sets(batch["scores"], settings=settings,
            profile_index=index, agent_id=index + 1, audit_input_digest=manifest["audit_input_digest"])
        assert len(local) == 1
        raw.append(items)
        scored.append(batch["scores"])
        manifests.append(manifest)
        sets.extend(local)
    return settings, raw, scored, manifests, sets


def test_active_lineage_restoration_and_resume(monkeypatch):
    from pre_simulation.pathway_builder.orchestration import execution_runtime as runtime
    settings, raw, scored, manifests, sets = audit_fixture()
    results = LLMRedundancyAdjudicator(Provider()).adjudicate_sets(sets)
    artifacts = {
        "audit_classifier_set_manifest": [(f"manifest-{i}", {
            "classifier_contract_version": 3, "profile_index": i,
            "audit_input_digest": manifests[i]["audit_input_digest"], "sets": [sets[i]],
        }) for i in range(2)],
        "audit_classifier_set_batch": [],
    }
    monkeypatch.setattr(runtime, "_audit_artifact_entries_for_selection",
        lambda controller, kind, profile_index=None: artifacts.get(kind, []))
    monkeypatch.setattr(runtime, "_audit_profile_manifest", lambda controller, index: manifests[index])
    monkeypatch.setattr(runtime, "_active_qwen_batch_entries", lambda *args: None)
    controller = {"profiles": [{"id": 1}, {"id": 2}],
                  "algo2_settings": runtime._algo2_settings_to_payload(settings)}
    monkeypatch.setattr(runtime, "_algo2_llm_descriptor_memory_pathway_from_controller",
                        lambda _: {"concurrent_requests": 2})
    assert runtime._classifier_v2_workload(controller)["pending_classifier_set_count"] == 2
    artifacts["audit_classifier_set_batch"] = [("batch-1", {
        "classifier_contract_version": 3, "set_results": [results[0]],
    })]
    # JSON round-trip mimics the persisted artifact boundary, with no local references.
    artifacts = json.loads(json.dumps(artifacts))
    assert runtime._classifier_v2_workload(controller)["pending_classifier_set_count"] == 1
    stale = {**results[1], "audit_input_digest": "stale"}
    unknown = {**results[1], "set_id": "unknown"}
    artifacts["audit_classifier_set_batch"].append(("batch-2", {
        "classifier_contract_version": 3, "set_results": [stale, unknown, results[1]],
    }))
    assert runtime._classifier_v2_workload(controller)["pending_classifier_set_count"] == 0
    for index in range(2):
        selected = runtime._durable_classifier_set_results(controller, index)
        assert selected == [results[index]]
        restored = algo.restore_flat_classifier_set_scores(scored[index], selected, settings=settings)
        result = algo.finalize_flat_full_audit_batches(agent_id=index + 1, profile_index=index,
            raw_items=raw[index], pair_score_payloads=restored, settings=settings)
        assert len(result.retained_records) == 1
        assert all(record.agent_id == str(index + 1) for record in result.retained_records)
        assert algo.restore_flat_classifier_set_scores(scored[index], [results[1-index]], settings=settings)[0]["llm_error"] == "classifier_set_missing_decision"
    assert algo.CLASSIFIER_CONTRACT_VERSION == 3
    assert algo.COMPATIBLE_CLASSIFIER_CONTRACT_VERSIONS == {2, 3}


@pytest.mark.parametrize("qwen_only", [False, True])
def test_compact_results_publish_to_network_and_simulation(tmp_path, monkeypatch, qwen_only):
    from dataclasses import replace
    from pre_simulation.pathway_builder.orchestration import execution_runtime as runtime
    from pre_simulation.pathway_builder.orchestration import pathway_order_scheduler as scheduler
    from pre_simulation.pathway_builder.algorithms.algo_1_optimise_sample import SAMPLER_CONTRACT_VERSION
    from pre_simulation.pathway_builder.checkpoints.runtime import MemoryPathwayRunRepository
    from pre_simulation.shared.contracts.agent_grounding_contract import build_agent_grounding_manifest
    from pre_simulation.shared.contracts.profile_variable_contract import validate_canonical_pathways
    from pre_simulation.shared.project_manager import PreSimulationProjectStore
    from pre_simulation.shared.project_manager.pathway_adapter import UnifiedPathwayProjectStore
    from pre_simulation.network_builder.runtime.execution_runtime import manifest_dataframe
    from simulation_engine.contracts.agent_grounding_contract import normalize_agent_grounding_manifest

    settings, raw, scored, manifests, sets = audit_fixture()
    settings = algo._flat_full_audit_effective_settings(replace(settings, population_qwen_only=qwen_only))
    results = [] if qwen_only else LLMRedundancyAdjudicator(Provider(), concurrent_requests=2).adjudicate_sets(sets)
    profiles = [{"id": i + 1, "element_id": f"agent-{i+1}", "agent_type": "Researchers",
                 "age": "35-44", "region": "North"} for i in range(2)]
    source = build_agent_grounding_manifest(run_id="profile-run", producer_stage="profile_builder",
        agents=[{"source_profile_id": p["id"], "element_id": p["element_id"],
                 "agent_type": p["agent_type"], "profile": {"age": p["age"], "region": p["region"]},
                 "pathways": None} for p in profiles])
    catalog = scheduler.detect_agent_type_catalog(profiles, source_manifest=source)
    entry = catalog["types"][0]
    order = scheduler.build_pathway_order(order_id="O1", agent_type="Researchers",
        source_manifest_fingerprint=catalog["source_manifest_fingerprint"],
        type_schema_fingerprint=entry["type_schema_fingerprint"], agent_count=2,
        requirements={"focus_lens": "Infer pathways", "sample_budget": 1, "max_depth_ceiling": 2,
                      "calibration_fraction": 1.0, "pathway_combination_batch_size": 1,
                      "algo2_settings": {"max_reasonings_per_group": 2}}, catalog_entry=entry)
    batch = scheduler.create_pathway_order_batch(orders=[order], catalog=catalog,
        source_run_id="profile-run", shared_runtime={"source_profiles": profiles,
            "source_manifest": source, "catalog": catalog}, batch_run_id="compact-test")
    scheduler.mark_current_order_running(batch, child_run_id="compact-child")
    rows, normalized = [], []
    for index, profile in enumerate(profiles):
        restored = algo.restore_flat_classifier_set_scores(scored[index], [] if qwen_only else [results[index]], settings=settings)
        result = algo.finalize_flat_full_audit_batches(agent_id=profile["id"], profile_index=index,
            raw_items=raw[index], pair_score_payloads=restored, settings=settings)
        assert len(result.retained_items) == (2 if qwen_only else 1)
        validate_canonical_pathways(result.retained_items, ["age", "region"],
                                    max_reasonings_per_group=settings.max_reasonings_per_group)
        row, normal = runtime._build_batch_rows_for_profile(profile, result.retained_items, ["age", "region"])
        rows.append(row)
        normalized.append(normal)
    scheduler.complete_current_order(batch, rows=rows, normalized_rows=normalized, execution_contract={
        "schema_version": scheduler.PATHWAY_ORDER_EXECUTION_CONTRACT_VERSION,
        "schema_fingerprint": entry["type_schema_fingerprint"], "variable_names": ["age", "region"],
        "calibrated_depth": 2, "selected_groups_by_depth": {"2": [["age", "region"]]},
        "sampler_results_by_depth": {"2": {"contract_version": SAMPLER_CONTRACT_VERSION,
            "schema_fingerprint": entry["type_schema_fingerprint"], "depth": 2,
            "selected_count": 1, "selected_groups": [["age", "region"]], "selected_ranks": [0],
            "overlap_units": 0, "lower_bound_units": 0, "optimality_gap_units": 0}},
        "generation_coverage_by_depth": {"2": {str(i+1): {"status": "parsed",
            "expected_count": 1, "accepted_count": 1, "missing_count": 0, "missing_groups": []}
            for i in range(2)}},
    })
    store = PreSimulationProjectStore(tmp_path / "projects")
    store.ensure_default_project()
    legacy = UnifiedPathwayProjectStore(store, "1")
    context = runtime.PathwayExecutionContext(project_store=store,
        repository=MemoryPathwayRunRepository(legacy), order_store=scheduler.PathwayOrderBatchStore(legacy),
        presim_root=tmp_path)
    canonical = tmp_path / "canonical.json"
    monkeypatch.setattr(runtime, "agent_grounding_memory_pathway_path", lambda *args: canonical)
    runtime.publish_pathway_order_batch(context, project_id="1", batch=batch)
    publication = store.load_publication("1", "pathway_builder", required=True, validate_artifacts=True)
    published_path = store.publication_artifact_path("1", "pathway_builder", "agent_grounding_manifest")
    manifest = load_json(published_path, expected_type=dict)
    assert load_json(canonical, expected_type=dict) == manifest
    assert normalize_agent_grounding_manifest(manifest) == manifest
    loaded, frame = manifest_dataframe(manifest)
    assert len(frame) == 2 and loaded == manifest
    for index, agent in enumerate(manifest["agents"]):
        assert agent["source_profile_id"] == index + 1
        assert agent["element_id"] == profiles[index]["element_id"]
        assert agent["profile"] == source["agents"][index]["profile"]
        assert f"Agent {index + 1}" in agent["pathways"][0]["mechanism"]
    for artifact, columns in [("pathways_csv", runtime.DETAILED_PATHWAY_COLUMNS),
                              ("simulation_ready_csv", runtime.SIMULATION_READY_COLUMNS)]:
        assert store.publication_artifact_path("1", "pathway_builder", artifact).read_text().splitlines()[0] == ",".join(columns)
    previous = canonical.read_bytes()
    def fail_publish(*args, **kwargs):
        raise RuntimeError("injected failure")
    monkeypatch.setattr(store, "publish", fail_publish)
    with pytest.raises(RuntimeError, match="injected failure"):
        runtime.publish_pathway_order_batch(context, project_id="1", batch=batch)
    assert canonical.read_bytes() == previous
    assert store.load_publication("1", "pathway_builder", required=True, validate_artifacts=True).publication_fingerprint == publication.publication_fingerprint


def test_real_checkpoint_resume_across_classifier_and_elimination(tmp_path, monkeypatch):
    from dataclasses import replace
    from pre_simulation.pathway_builder.orchestration import execution_runtime as runtime
    from pre_simulation.pathway_builder.orchestration.pathway_order_scheduler import PathwayOrderBatchStore
    from pre_simulation.pathway_builder.checkpoints.runtime import MemoryPathwayRunRepository, ArtifactWrite
    from pre_simulation.shared.project_manager import PreSimulationProjectStore
    from pre_simulation.shared.project_manager.pathway_adapter import UnifiedPathwayProjectStore

    settings, raw, scores, manifests, sets = audit_fixture()
    settings = replace(settings, llm_prompt_batch_size=1)
    store = PreSimulationProjectStore(tmp_path / "projects")
    store.ensure_default_project()
    legacy = UnifiedPathwayProjectStore(store, "1")
    repo = MemoryPathwayRunRepository(legacy)
    context = runtime.PathwayExecutionContext(project_store=store, repository=repo,
        order_store=PathwayOrderBatchStore(legacy), presim_root=tmp_path)
    controller = {"profiles": [{"id": 1}, {"id": 2}], "run_phase": "flat_full_audit_classifier",
        "algo2_settings": runtime._algo2_settings_to_payload(settings), "classifier_contract_version": 3,
        "total_steps": 2, "completed_steps": 0}
    repo.start_run("1", frozen_input={"profiles": controller["profiles"]},
        controller=controller, cursor={"run_phase": controller["run_phase"]})
    writes = []
    for i in range(2):
        payloads = {
            "builder_batch": {"scope": "population", "depth": 2, "profile_index": i,
                              "batch_index": 0, "batch_count": 1, "items": raw[i]},
            "audit_qwen_batch": {"profile_index": i, "batch_index": 0,
                "audit_input_contract_version": 1, "audit_input_digest": manifests[i]["audit_input_digest"],
                "pair_start": 0, "pair_end": 1, "pair_total": 1, "scores": scores[i]},
            "audit_classifier_set_manifest": {"classifier_contract_version": 3, "profile_index": i,
                "audit_input_digest": manifests[i]["audit_input_digest"], "sets": [sets[i]]},
        }
        for kind, data in payloads.items():
            writes.append(ArtifactWrite(key=f"{kind}.p{i}", relative_path=f"audit/{kind}_{i}.json",
                                        artifact_type=kind, data=data))
    repo.commit("1", phase="flat_full_audit_classifier", controller=controller,
        cursor={"run_phase": "flat_full_audit_classifier"}, artifact_writes=writes)
    provider = Provider()
    monkeypatch.setattr(runtime, "_algo2_llm_descriptor_memory_pathway_from_controller",
                        lambda _: {"concurrent_requests": 1})
    monkeypatch.setattr(runtime, "_build_algo2_pair_adjudicator",
        lambda settings, descriptor, **kwargs: LLMRedundancyAdjudicator(provider, batch_size=1))
    for remaining in (2, 1):
        controller = runtime.restore_pathway_order_controller(context, project_id="1")
        assert controller["raw_items_by_profile_index"] == raw
        assert runtime._classifier_v2_workload(controller)["pending_classifier_set_count"] == remaining
        runtime._advance_durable_audit_classifier(controller)
    controller = runtime.restore_pathway_order_controller(context, project_id="1")
    assert controller["run_phase"] == "flat_full_audit_elimination"
    assert runtime._classifier_v2_workload(controller)["pending_classifier_set_count"] == 0
    assert len(provider.prompts) == 2
    for index in range(2):
        assert controller["audit_agent_index"] == index
        runtime._advance_durable_audit_elimination(controller)
        controller = runtime.restore_pathway_order_controller(context, project_id="1")
        assert len(controller["items_by_profile_index"][index]) == 1
    assert controller["run_phase"] == "flat_full_audit_aggregate"
    runtime._advance_durable_audit_aggregate(controller)
    controller = runtime.restore_pathway_order_controller(context, project_id="1")
    assert controller["final_flat_full_audit"]["classifier_contract_version"] == 3
    assert len(controller["final_flat_full_audit"]["agents"]) == 2


@pytest.mark.parametrize("concurrency", [1, 2])
def test_review_repairs_fields_and_retries_only_invalid_values(concurrency):
    provider = Provider([
        {"Sets": [{"Set": 0, "duplicate": [[0, 1]]}, {"set": 1, "duplicates": [["0", 1]]}]},
        {"sets": [{"set": 1, "duplicates": []}]},
    ])
    reviewer = LLMRedundancyAdjudicator(provider, concurrent_requests=concurrency,
                                        retry_delays=(0,), sleep_fn=lambda _: None)
    rows = reviewer.adjudicate_set_batch([comparison_set(0), comparison_set(1)], batch_index=1)
    assert rows[0]["pair_decisions"][0]["decision"] == "exclude"
    assert rows[1]["pair_decisions"][0]["decision"] == "include"
    [batch] = reviewer.telemetry_snapshot()["classifier_batches"]
    assert batch["attempt_sizes"] == [2, 1]
    assert [r["path"] for r in batch["field_repairs"]] == ["/Sets", "/sets/0/Set", "/sets/0/duplicate"]
    assert all(r["attempt"] == 1 and r["score"] >= .90 for r in batch["field_repairs"])

    score = algo.SemanticPairScore("review", "a", "b", 2, 2, (), (), .8)
    provider = Provider([
        {"decisionS": [{"Pair_ID": "p0", "decisio": "exclude"},
                       {"pair_id": "p1", "decision": "inclde"}]},
        {"decisions": [{"pair_id": "p0", "decision": "include"}]},
    ])
    reviewer = LLMRedundancyAdjudicator(provider, concurrent_requests=concurrency,
                                        retry_delays=(0,), sleep_fn=lambda _: None)
    rows = reviewer.adjudicate_batch([score, score], batch_index=1)
    assert [(s.llm_decision, s.classifier_attempt_count) for s in rows] == [("exclude", 1), ("include", 2)]
    [batch] = reviewer.telemetry_snapshot()["classifier_batches"]
    assert [r["replacement"] for r in batch["field_repairs"]] == ["decisions", "pair_id", "decision"]
