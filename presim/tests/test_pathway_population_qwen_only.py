"""Population-only bypass preserves calibration, frozen settings and handoffs."""
import ast
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from pre_simulation.pathway_builder.algorithms import algo_2_redundancy as algo
from pre_simulation.pathway_builder.orchestration import execution_runtime as runtime
from test_pathway_compact_adjudicator import FixedScorer, audit_fixture


class NeverAdjudicate:
    def adjudicate(self, *args, **kwargs):
        raise AssertionError("Population LLM must not run")


class Score(FixedScorer):
    def __init__(self, similarity):
        self.similarity = similarity

    def score_pairs(self, pairs, **kwargs):
        return [replace(row, similarity_score=self.similarity,
                        bi_encoder_similarity=self.similarity)
                for row in super().score_pairs(pairs, **kwargs)]


@pytest.mark.parametrize(
    "similarity,kept",
    [(.69, 2), (.70, 2), (.8, 2), (.90, 2), (.9000000000000001, 1), (.91, 1)],
)
@pytest.mark.parametrize("cohort", [False, True])
def test_qwen_threshold_direct_entrypoints(similarity, kept, cohort):
    settings, raw, *_ = audit_fixture()
    settings = replace(settings, population_qwen_only=True)
    if cohort:
        results = algo.evaluate_flat_full_audit_cohort(jobs=[
            {"profile_index": i, "agent_id": i + 1, "raw_items": items}
            for i, items in enumerate(raw)], settings=settings, scorer=Score(similarity),
            pair_adjudicator=NeverAdjudicate())
    else:
        results = [algo.evaluate_flat_full_audit(agent_id=1, raw_items=raw[0],
            settings=settings, scorer=Score(similarity), pair_adjudicator=None)]
    for result in results:
        assert len(result.retained_records) == kept
        assert result.metrics["classifier_request_count"] == 0
        assert result.metrics["automatic_exclusion_pair_count"] == (kept == 1)
        for row in result.pair_scores:
            assert not row.llm_adjudicated and not row.llm_error and not row.llm_decision
            assert not row.classifier_request_id


def test_text_duplicates_and_structural_opt_out_still_apply():
    settings, raw, *_ = audit_fixture()
    settings = replace(settings, population_qwen_only=True)
    raw[0][1]["mechanism"] = raw[0][0]["mechanism"]
    duplicate = algo.evaluate_flat_full_audit(agent_id=1, raw_items=raw[0],
        settings=settings, scorer=Score(.1), pair_adjudicator=None)
    assert len(duplicate.retained_records) == 1
    assert duplicate.pair_scores[0].similarity_source == "text_duplicate"
    skipped = algo.evaluate_flat_full_audit(agent_id=1, raw_items=raw[0],
        settings=replace(settings, analyze_within_group=False), scorer=Score(.99), pair_adjudicator=None)
    assert len(skipped.retained_records) == 2 and not skipped.pair_scores


def test_qwen_only_finalizer_rederives_stale_persisted_decision():
    settings, raw, *_ = audit_fixture()
    settings = replace(settings, population_qwen_only=True)
    batch = algo.score_flat_full_audit_batch(
        agent_id=1,
        raw_items=raw[0],
        settings=settings,
        scorer=Score(.8),
        pair_start=0,
        maximum_unique_texts=10,
    )
    batch["scores"][0]["is_redundant"] = True

    result = algo.finalize_flat_full_audit_batches(
        agent_id=1,
        profile_index=0,
        raw_items=raw[0],
        pair_score_payloads=batch["scores"],
        settings=settings,
    )

    assert len(result.retained_records) == 2
    assert not result.pair_scores[0].is_redundant
    assert result.metrics["automatic_exclusion_pair_count"] == 0


def test_calibration_review_is_identical_with_population_toggle():
    settings, raw, *_ = audit_fixture()
    class KeepBoth:
        calls = 0
        def adjudicate(self, scores):
            self.calls += 1
            return [replace(row, is_redundant=False, llm_adjudicated=True, llm_decision="include")
                    for row in scores]
    outputs = []
    for enabled in (False, True):
        reviewer = KeepBoth()
        result = algo.evaluate_depth_redundancy(agent_id=1, current_items=raw[0], lower_retained_records=[],
            depth=2, settings=replace(settings, population_qwen_only=enabled),
            scorer=Score(.8), pair_adjudicator=reviewer)
        assert reviewer.calls > 0
        outputs.append(result)
    assert outputs[0] == outputs[1]


def test_settings_legacy_and_digest_identity():
    settings, raw, *_ = audit_fixture()
    legacy = runtime._algo2_settings_to_payload(settings)
    legacy.pop("population_qwen_only")
    assert not runtime._normalise_algo2_settings(legacy).population_qwen_only
    digests = []
    for enabled in (False, True):
        configured = replace(settings, population_qwen_only=enabled)
        payload = runtime._algo2_settings_to_payload(configured)
        assert runtime._normalise_algo2_settings(payload) == configured
        effective = runtime._durable_audit_settings({"algo2_settings": payload})
        assert effective.use_llm_adjudicator is (not enabled)
        digest_settings = algo._flat_full_audit_digest_settings(effective)
        assert ("population_qwen_only" in digest_settings) is enabled
        digests.append(algo.flat_full_audit_manifest(agent_id=1, raw_items=raw[0], settings=configured)["audit_input_digest"])
    assert digests[0] != digests[1]
    assert digests[0] == algo.flat_full_audit_manifest(agent_id=1, raw_items=raw[0],
        settings=runtime._normalise_algo2_settings(legacy))["audit_input_digest"]
    for invalid in (None, 1, "false"):
        with pytest.raises(ValueError, match="must be a boolean"):
            runtime._normalise_algo2_settings({"population_qwen_only": invalid})


def test_toggle_default_locking_and_order_restore():
    from streamlit.testing.v1 import AppTest
    from pre_simulation.pathway_builder.algorithms.depth_stopping import fresh_stopping_settings
    ui = Path(runtime.__file__).parents[1] / "memory_pathway_ui.py"
    tree = ast.parse(ui.read_text())
    assignments = {target.id: node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   for target in node.targets if isinstance(target, ast.Name)}
    script = "import streamlit as st\nsampler_controls_locked = st.session_state.get('locked', False)\n" + ast.unparse(assignments["population_qwen_only"])
    app = AppTest.from_string(script).run()
    assert not app.exception and app.toggle[0].value is True
    app.toggle[0].set_value(False).run()
    assert app.toggle[0].value is False
    app.session_state["locked"] = True
    app.run()
    assert app.toggle[0].disabled
    hydrate = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_hydrate_pathway_order")
    widget_map = ast.literal_eval(assignments["_PATHWAY_ORDER_WIDGET_MAP"].value)
    for saved, expected in [({}, False), ({"population_qwen_only": True}, True), ({"population_qwen_only": False}, False)]:
        order = {"order_id": "O1", "agent_type": "Test", "requirements": {
            "focus_lens": "Test", "sample_budget": 1, "max_depth_ceiling": 2,
            "calibration_fraction": 1, "pathway_combination_batch_size": 1, "algo2_settings": saved}}
        state = {"pathway_orders": [deepcopy(order)], "algo2_population_qwen_only": not expected}
        namespace = {"st": SimpleNamespace(session_state=state), "copy": __import__("copy"),
                     "fresh_stopping_settings": fresh_stopping_settings, "_PATHWAY_ORDER_WIDGET_MAP": widget_map}
        exec(compile(ast.Module(body=[hydrate], type_ignores=[]), str(ui), "exec"), namespace)
        namespace["_hydrate_pathway_order"]("O1")
        assert state["algo2_population_qwen_only"] is expected
        assert state["pathway_orders"][0] == order


def test_durable_qwen_only_resume_without_classifier(tmp_path, monkeypatch):
    from pre_simulation.pathway_builder.checkpoints.models import MemoryPathwayProjectStore
    from pre_simulation.pathway_builder.checkpoints.runtime import MemoryPathwayRunRepository, ArtifactWrite
    settings, raw, *_ = audit_fixture()
    settings = replace(settings, population_qwen_only=True)
    store = MemoryPathwayProjectStore(tmp_path / "projects")
    project = store.create_project("Qwen only")
    repo = MemoryPathwayRunRepository(store)
    context = runtime.PathwayExecutionContext(None, repo, None, tmp_path)
    controller = {"profiles": [{"id": 1}, {"id": 2}], "run_phase": "flat_full_audit_prepare",
                  "algo2_settings": runtime._algo2_settings_to_payload(settings),
                  "total_steps": 2, "completed_steps": 0}
    repo.start_run(project.project_id, frozen_input={"profiles": controller["profiles"]},
                   controller=controller, cursor={"run_phase": "flat_full_audit_prepare"})
    writes = [ArtifactWrite(key=f"builder.p{i}", relative_path=f"generation/builder_{i}.json",
        artifact_type="builder_batch", data={"scope": "population", "depth": 2, "profile_index": i,
            "batch_index": 0, "batch_count": 1, "items": items}) for i, items in enumerate(raw)]
    repo.commit(project.project_id, phase="flat_full_audit_prepare", controller=controller,
                cursor={"run_phase": "flat_full_audit_prepare"}, artifact_writes=writes)
    def forbidden(*args, **kwargs):
        raise AssertionError("Classifier infrastructure must be bypassed")
    monkeypatch.setattr(runtime, "_build_algo2_pair_adjudicator", forbidden)
    monkeypatch.setattr(runtime, "build_bounded_classifier_sets", forbidden)
    monkeypatch.setattr(runtime, "_algo2_llm_descriptor_memory_pathway_from_controller", forbidden)
    monkeypatch.setattr(runtime, "_get_algo2_scorer", lambda _: Score(.8))
    phases = []
    for _ in range(10):
        controller = runtime.restore_pathway_order_controller(context, project_id=project.project_id)
        phase = controller["run_phase"]
        phases.append(phase)
        if phase == "saving":
            break
        {"flat_full_audit_prepare": runtime._advance_durable_audit_prepare,
         "flat_full_audit_qwen": runtime._advance_durable_audit_qwen,
         "flat_full_audit_elimination": runtime._advance_durable_audit_elimination,
         "flat_full_audit_aggregate": runtime._advance_durable_audit_aggregate}[phase](controller)
    assert phases.count("flat_full_audit_qwen") == 2
    assert phases.count("flat_full_audit_elimination") == 2
    assert phases[-1] == "saving"
    audit = controller["final_flat_full_audit"]
    assert audit["settings"]["population_qwen_only"]
    assert audit["classifier_telemetry"]["classifier_http_attempt_count"] == 0
    assert audit["classifier_workload"]["projected_classifier_requests"] == 0
    assert audit["aggregate_metrics"]["classifier_fail_safe_count"] == 0
    assert [len(bucket) for bucket in controller["items_by_profile_index"]] == [2, 2]
    assert not runtime._durable_audit_artifacts(controller, "audit_classifier_set_manifest")
    assert not runtime._durable_audit_artifacts(controller, "audit_classifier_set_batch")
    rows = runtime._build_flat_full_audit_rows(audit)
    assert all(row["qwen_threshold_decision"] == "at_or_below_upper:keep" for row in rows)
