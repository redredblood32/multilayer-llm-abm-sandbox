from __future__ import annotations

import ast
import copy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import plotly.graph_objects as go
import pytest

from pre_simulation.pathway_builder.algorithms import algo_2_redundancy as algo
from pre_simulation.pathway_builder.algorithms.depth_stopping import (
    CalibrationReviewError, LEGACY_DEPTH_STOP_RULE, NOVELTY_DEPTH_STOP_RULE,
    fresh_stopping_settings,
)
from pre_simulation.pathway_builder.orchestration import execution_runtime as runtime

UI = Path(__file__).parents[1] / "pre_simulation/pathway_builder/memory_pathway_ui.py"


def settings(**kwargs):
    return algo.RedundancySettings(depth_stop_rule=NOVELTY_DEPTH_STOP_RULE, **kwargs)


def decide(raw=100, kept=30, depth=3, ceiling=10, history=None, **kwargs):
    return algo.decide_depth_permission(
        completed_depth=depth, max_depth=ceiling,
        metrics={"raw_count": raw, "retained_count": kept,
                 "k_rate": 999, "delta_efficiency": -999},
        settings=settings(**kwargs), permission_history=history,
    )


@pytest.mark.parametrize("kept,continues", [(0, False), (29, False), (30, True), (31, True), (100, True)])
def test_default_uses_unrounded_actual_yield(kept, continues):
    result = decide(kept=kept)
    assert result["can_continue"] is continues
    assert result["observed_yield"] == kept / 100
    assert result["depth_stop_rule"] == NOVELTY_DEPTH_STOP_RULE
    assert result["novelty_yield_threshold"] == .30


def test_incomplete_similarity_review_reports_failed_pair_lineage() -> None:
    record = algo.PathwayRecord(
        record_id="r1", agent_id="1", depth=2,
        group=("age", "region"), reasoning="A mechanism",
    )
    score = algo.SemanticPairScore(
        stage="same_depth", left_id="r1", right_id="r2",
        left_depth=2, right_depth=2,
        left_group=("age", "region"), right_group=("age", "region"),
        similarity_score=0.8, similarity_source="bi_encoder",
        llm_error="missing_decision", classifier_request_id="request-7",
        classifier_batch_index=3, classifier_batch_position=4,
        classifier_batch_size=40, classifier_attempt_count=2,
    )
    result = algo.DepthRedundancyResult(
        agent_id="1", depth=2,
        raw_records=[record], retained_records=[record], removed_records=[],
        pair_scores=[score], retained_items=[],
        metrics={"raw_count": 1, "retained_count": 1},
    )

    with pytest.raises(CalibrationReviewError) as caught:
        algo.validate_calibration_result(result, settings())

    diagnostics = caught.value.diagnostics
    assert diagnostics["reason"] == "incomplete_similarity_review"
    assert diagnostics["affected_pairs"][0]["classifier_request_id"] == "request-7"
    assert diagnostics["affected_pairs"][0]["classifier_attempt_count"] == 2


def test_streak_resets_and_replayed_depth_does_not_count_twice():
    history = {}
    for depth, kept, expected in [(3, 10, 1), (4, 40, 0), (5, 20, 1), (6, 20, 2)]:
        result = decide(depth=depth, kept=kept, history=history, depth_patience=2)
        history[str(depth)] = result
        assert result["consecutive_low_yield_count"] == expected
        assert decide(depth=depth, kept=kept, history=history, depth_patience=2) == result
    assert history["5"]["can_continue"]
    assert not history["6"]["can_continue"]
    # A missing intervening depth cannot count as consecutive evidence.
    assert decide(depth=8, kept=20, history=history, depth_patience=2)["can_continue"]


def test_baseline_and_ceiling_are_separate_from_low_yield():
    baseline = decide(depth=2, kept=0)
    assert baseline["can_continue"] and baseline["reason"] == "depth2_bootstrap"
    for depth, kept in [(2, 0), (3, 0), (3, 100)]:
        result = decide(depth=depth, ceiling=depth, kept=kept)
        assert not result["can_continue"]
        assert result["reason"] == "max_depth_ceiling_reached"


@pytest.mark.parametrize("raw,kept", [(0, 0), (-1, 0), (10, 11), (10, -1), (10.0, 3), (10, 3.0), (True, 1), (10, None)])
def test_invalid_counts_are_retryable(raw, kept):
    with pytest.raises(CalibrationReviewError):
        decide(raw=raw, kept=kept)


@pytest.mark.parametrize("threshold", [-.1, 1.1, float("nan"), float("inf"), "0.3", None, True])
def test_invalid_thresholds_are_rejected_without_coercion(threshold):
    with pytest.raises(ValueError):
        runtime._normalise_algo2_settings({"depth_stop_rule": NOVELTY_DEPTH_STOP_RULE, "novelty_yield_threshold": threshold})


@pytest.mark.parametrize("patience", [0, 11, 1.5, "2", None, True])
def test_invalid_patience_is_rejected_without_coercion(patience):
    with pytest.raises(ValueError):
        runtime._normalise_algo2_settings({"depth_stop_rule": NOVELTY_DEPTH_STOP_RULE, "depth_patience": patience})


def test_zero_and_full_thresholds():
    assert decide(kept=0, novelty_yield_threshold=0)["can_continue"]
    assert decide(kept=100, novelty_yield_threshold=1)["can_continue"]
    assert not decide(kept=99, novelty_yield_threshold=1)["can_continue"]


def test_actual_denominator_and_pooled_counts():
    results = [SimpleNamespace(metrics={"raw_count": 5, "retained_count": 5}),
               SimpleNamespace(metrics={"raw_count": 30, "retained_count": 3})]
    metrics = algo.aggregate_depth_metrics(results, depth=3, sample_budget=100)
    assert metrics["k_rate"] == 8 / 35
    result = algo.decide_depth_permission(completed_depth=3, max_depth=10, metrics=metrics, settings=settings())
    assert not result["can_continue"]
    assert decide(raw=5, kept=5)["can_continue"]
    assert decide(raw=300, kept=300)["observed_yield"] == 1


def test_legacy_semantics_and_fresh_upgrade():
    old = {"theta_delta": .05, "theta_k": .8, "depth_patience": 2}
    legacy = runtime._normalise_algo2_settings(old)
    assert legacy.depth_stop_rule == LEGACY_DEPTH_STOP_RULE
    result = algo.decide_depth_permission(completed_depth=5, max_depth=10,
        metrics={"delta_efficiency": 0}, settings=legacy, recent_stop_history=[True, False])
    assert not result["can_continue"]
    fresh = fresh_stopping_settings(old)
    assert fresh["novelty_yield_threshold"] == .30 and fresh["depth_patience"] == 1
    assert "depth_stop_rule" not in old
    assert fresh_stopping_settings({**fresh, "novelty_yield_threshold": .4, "depth_patience": 3})["depth_patience"] == 3


def test_ui_and_runtime_settings_roundtrip_agree():
    tree = ast.parse(UI.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"_normalise_algo2_settings", "_algo2_settings_to_payload"}]
    namespace = dict(vars(runtime))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(UI), "exec"), namespace)
    for payload in [{}, {"theta_k": .5}, fresh_stopping_settings({}), fresh_stopping_settings({"depth_stop_rule": NOVELTY_DEPTH_STOP_RULE, "novelty_yield_threshold": 0, "depth_patience": 2})]:
        expected = runtime._algo2_settings_to_payload(runtime._normalise_algo2_settings(payload))
        actual = namespace["_algo2_settings_to_payload"](namespace["_normalise_algo2_settings"](payload))
        assert expected == actual
        assert runtime._algo2_settings_to_payload(runtime._normalise_algo2_settings(json.loads(json.dumps(actual)))) == expected


class Scorer:
    def __init__(self, mode="good"):
        self.mode = mode

    def score_pairs(self, pairs, *, stage, settings):
        result = [algo._make_pair_score(left, right, stage=stage, settings=settings,
                  similarity_score=.8, similarity_source="bi_encoder") for left, right in pairs]
        if self.mode == "missing":
            return result[:-1]
        if self.mode == "fallback":
            return [replace(score, similarity_source="lexical_fallback") for score in result]
        if self.mode == "nan":
            return [replace(score, similarity_score=float("nan")) for score in result]
        return result


class Adjudicator:
    def __init__(self, fail=False):
        self.fail = fail

    def adjudicate(self, scores):
        if self.fail:
            raise RuntimeError("test classifier failure")
        return [replace(score, llm_decision="include", llm_adjudicated=True, is_redundant=False) for score in scores]


def path(group, text="mechanism"):
    return {"kind": "pathway", "group_size": len(group), "variables": group,
            "entries": [{"mechanism": text, "explanation": "explanation"}], "reasonings": [text]}


def controller():
    groups = [["a", "b", "c"], ["a", "b", "d"]]
    value = {"profiles": [{"id": 1}, {"id": 2}], "mode": "batch", "group_size": 3,
             "var_depth": 6, "sample_budget": 100, "calibration_profile_indices": [0, 1],
             "algo2_settings": runtime._algo2_settings_to_payload(settings()),
             "algo2_llm_descriptor_memory_pathway": {"provider": "test", "model": "test"},
             "raw_items_by_profile_index": [[path(g, str(i)) for i, g in enumerate(groups)] for _ in range(2)],
             "items_by_profile_index": [[], []], "retained_records_by_profile_index": [[], []],
             "selected_groups_by_depth": {3: groups}, "depth_permission_by_depth": {},
             "algo2_metrics_by_depth": {}, "run_phase": "calibration_depth_reduction", "pending_reduction_depth": 3,
             "_algo2_scorer": Scorer()}
    runtime.attach_execution_context(value, runtime.PathwayExecutionContext(None, None, None, Path("/tmp")))
    return value


@pytest.mark.parametrize("failure", ["missing", "fallback", "nan", "classifier", "coverage", "empty"])
def test_failed_cohort_review_leaves_generation_and_reduction_unchanged(failure):
    value = controller()
    if failure in {"missing", "fallback", "nan"}:
        value["_algo2_scorer"] = Scorer(failure)
    if failure == "coverage":
        value["selected_groups_by_depth"][3].append(["b", "c", "d"])
    if failure == "empty":
        value["raw_items_by_profile_index"][1] = []
    raw = copy.deepcopy(value["raw_items_by_profile_index"])
    with mock.patch.object(runtime, "_build_algo2_pair_adjudicator", return_value=Adjudicator(failure == "classifier")):
        with pytest.raises(CalibrationReviewError):
            runtime._record_depth_permission(value, 3)
    assert value["raw_items_by_profile_index"] == raw
    assert value["retained_records_by_profile_index"] == [[], []]
    assert value["items_by_profile_index"] == [[], []]
    assert value["depth_permission_by_depth"] == {}
    assert value["algo2_metrics_by_depth"] == {}
    assert value["pending_reduction_depth"] == 3


def test_successful_retry_and_repeated_reduction_are_idempotent():
    value = controller()
    with mock.patch.object(runtime, "_build_algo2_pair_adjudicator", return_value=Adjudicator(True)):
        with pytest.raises(CalibrationReviewError):
            runtime._record_depth_permission(value, 3)
    with mock.patch.object(runtime, "_build_algo2_pair_adjudicator", return_value=Adjudicator()):
        first = runtime._record_depth_permission(value, 3)
        records = copy.deepcopy(value["retained_records_by_profile_index"])
        second = runtime._record_depth_permission(value, 3)
    assert first == second
    assert value["retained_records_by_profile_index"] == records
    assert len(value["depth_permission_by_depth"]) == 1
    assert [len(bucket) for bucket in records] == [2, 2]


def test_gate_chart_uses_saved_rule_and_threshold():
    tree = ast.parse(UI.read_text())
    renderer = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_render_algo_2_redundancy_results")
    start = next(i for i, n in enumerate(renderer.body) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "gate_fig" for t in n.targets))
    end = next(i for i in range(start, len(renderer.body)) if isinstance(renderer.body[i], ast.Expr) and isinstance(renderer.body[i].value, ast.Call) and isinstance(renderer.body[i].value.func, ast.Name) and renderer.body[i].value.func.id == "_apply_compact_chart_layout")
    code = compile(ast.Module(body=renderer.body[start:end], type_ignores=[]), str(UI), "exec")
    frame = pd.DataFrame({"depth": [2, 3], "xred": [.1, .2], "k_rate": [.9, .3], "delta_efficiency": [.9, -.6]})
    for config in [settings(novelty_yield_threshold=.4), algo.RedundancySettings()]:
        namespace = {"go": go, "summary_df": frame, "settings": config, "NOVELTY_DEPTH_STOP_RULE": NOVELTY_DEPTH_STOP_RULE}
        exec(code, namespace)
        fig = namespace["gate_fig"]
        if config.depth_stop_rule == NOVELTY_DEPTH_STOP_RULE:
            assert [trace.name for trace in fig.data] == ["XRed", "Retained yield"]
            assert [shape.y0 for shape in fig.layout.shapes] == [.55, .4]
            assert fig.layout.xaxis.dtick == 1
        else:
            assert "DeltaEff" in [trace.name for trace in fig.data]
            assert len(fig.layout.shapes) == 3


def test_actual_controls_defaults_conversion_locking_and_legacy_composer():
    from streamlit.testing.v1 import AppTest

    tree = ast.parse(UI.read_text())
    assignments = {
        target.id: node for node in ast.walk(tree) if isinstance(node, ast.Assign)
        for target in node.targets if isinstance(target, ast.Name)
    }
    controls = [assignments[name] for name in ("novelty_yield_percent", "depth_patience")]
    script = '\n'.join([
        'import streamlit as st',
        'sampler_controls_locked = st.session_state.get("locked", False)',
        'ALGORITHM_CONTROL_HELP = {"depth_patience": "Consecutive depths"}',
        *(ast.unparse(node) for node in controls),
        'st.json({"threshold": novelty_yield_percent / 100.0, "patience": depth_patience})',
    ])
    app = AppTest.from_string(script).run()
    assert not app.exception
    assert app.number_input(key="algo2_novelty_yield_percent").label == "Minimum novelty yield (%)"
    assert app.number_input(key="algo2_novelty_yield_percent").value == 30
    assert app.number_input(key="algo2_depth_patience").value == 1
    app.number_input(key="algo2_novelty_yield_percent").set_value(40).run()
    assert json.loads(app.json[0].value) == {"threshold": .4, "patience": 1}
    app.session_state["locked"] = True
    app.run()
    assert not app.exception and all(control.disabled for control in app.number_input)

    hydrate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_hydrate_pathway_order")
    widget_map = ast.literal_eval(assignments["_PATHWAY_ORDER_WIDGET_MAP"].value)
    for stop_settings, expected_percent, expected_patience in [
        ({"theta_k": .8, "theta_delta": -.1, "depth_patience": 4}, 30, 1),
        ({"depth_stop_rule": NOVELTY_DEPTH_STOP_RULE, "novelty_yield_threshold": .4, "depth_patience": 2}, 40, 2),
    ]:
        order = {"order_id": "O1", "agent_type": "Test", "requirements": {
            "focus_lens": "Test", "sample_budget": 12, "max_depth_ceiling": 5,
            "calibration_fraction": .05, "pathway_combination_batch_size": 1,
            "algo2_settings": stop_settings}}
        state = {"pathway_orders": [copy.deepcopy(order)]}
        namespace = {"st": SimpleNamespace(session_state=state), "copy": copy,
                     "fresh_stopping_settings": fresh_stopping_settings,
                     "_PATHWAY_ORDER_WIDGET_MAP": widget_map}
        exec(compile(ast.Module(body=[hydrate], type_ignores=[]), str(UI), "exec"), namespace)
        namespace["_hydrate_pathway_order"]("O1")
        assert state["algo2_novelty_yield_percent"] == expected_percent
        assert state["algo2_depth_patience"] == expected_patience
        assert state["pathway_orders"][0] == order


def test_durable_failure_resume_reuses_generation_and_keeps_stopping_depth(tmp_path):
    from pre_simulation.pathway_builder.checkpoints.models import ArtifactReference, MemoryPathwayProjectStore
    from pre_simulation.pathway_builder.checkpoints.runtime import MemoryPathwayRunRepository, ArtifactWrite

    store = MemoryPathwayProjectStore(tmp_path / "projects")
    project = store.create_project("Stopping regression")
    repository = MemoryPathwayRunRepository(store)
    value = controller()
    value["algo2_settings"]["novelty_yield_threshold"] = .60
    context = runtime.PathwayExecutionContext(None, repository, None, tmp_path)
    runtime.attach_execution_context(value, context)
    value["durable_project_id"] = project.project_id
    initial = repository.start_run(project.project_id, frozen_input={"profiles": value["profiles"], "task": "test"},
        controller=runtime._serialise_durable_controller(value), cursor=runtime._durable_cursor_payload(value), progress={})
    value["durable_run_id"] = initial.checkpoint.run_id
    writes = [ArtifactWrite(key=f"builder.{i}", relative_path=f"generation/profile_{i}.json", artifact_type="builder_batch",
        data={"scope": "calibration", "depth": 3, "profile_index": i, "batch_index": 0, "batch_count": 1,
              "items": items, "parse_diagnostic": {"status": "parsed", "missing_count": 0}})
        for i, items in enumerate(value["raw_items_by_profile_index"])]
    runtime._commit_durable_controller(value, artifact_writes=writes)
    generated = {p: p.read_bytes() for p in tmp_path.glob("**/generation/*.json*")}
    assert len(generated) == 2
    with mock.patch.object(runtime, "_build_algo2_pair_adjudicator", return_value=Adjudicator(True)):
        failure = runtime.advance_pathway_order_controller(value)
    assert failure.kind == "child_failed"
    restored = repository.restore(project.project_id)
    diagnostic_keys = [
        key for key in restored.state["artifacts"]
        if key.startswith("diagnostic.failure.")
    ]
    assert len(diagnostic_keys) == 1
    diagnostic = repository.load_artifact_data(
        project.project_id,
        restored.checkpoint.run_id,
        ArtifactReference.from_dict(
            restored.state["artifacts"][diagnostic_keys[0]]
        ),
        expected_type="failure_diagnostic",
    )
    assert diagnostic["error_type"] == "CalibrationReviewError"
    assert diagnostic["phase"] == "calibration_depth_reduction"
    resumed = runtime._hydrate_durable_controller(restored, repository, context=context)
    assert resumed["pending_reduction_depth"] == 3
    assert resumed["depth_permission_by_depth"] == {}
    assert [len(items) for items in resumed["raw_items_by_profile_index"]] == [2, 2]

    class RemoveDuplicates:
        def adjudicate(self, scores):
            return [replace(s, is_redundant=True, llm_decision="exclude", llm_adjudicated=True) for s in scores]

    resumed["_algo2_scorer"] = Scorer()
    with mock.patch.object(runtime, "_build_algo2_pair_adjudicator", return_value=RemoveDuplicates()), \
         mock.patch.object(runtime, "_advance_durable_builder_batch", side_effect=AssertionError("regenerated pathways")):
        result = runtime.advance_pathway_order_controller(resumed)
    assert result.kind == "continue" and result.phase == "flat_full_audit_prepare"
    assert resumed["calibrated_depth"] == 3
    assert resumed["calibration_stop_reason"] == "novelty_yield_stop"
    assert [len(records) for records in resumed["retained_records_by_profile_index"]] == [1, 1]
    again = runtime._hydrate_durable_controller(repository.restore(project.project_id), repository, context=context)
    assert again["depth_permission_by_depth"] == resumed["depth_permission_by_depth"]
    assert [len(records) for records in again["retained_records_by_profile_index"]] == [1, 1]
    assert all(p.read_bytes() == content for p, content in generated.items())
