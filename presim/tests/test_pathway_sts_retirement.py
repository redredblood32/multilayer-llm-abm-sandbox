"""Offline regression coverage for removal of the optional STS scorer."""
import ast
import copy
import json
from pathlib import Path
from unittest import mock

import pytest

from pre_simulation.pathway_builder.algorithms import algo_2_redundancy as algo
from pre_simulation.pathway_builder.algorithms.depth_stopping import NOVELTY_DEPTH_STOP_RULE
from pre_simulation.pathway_builder.orchestration import execution_runtime as runtime
from pre_simulation.pathway_builder.orchestration import memory_pathway_backened as facade
from pre_simulation.pathway_builder.headless.run_store import PathwayRunStoreError
import test_pathway_builder_headless_runtime as headless

UI = Path(__file__).parents[1] / 'pre_simulation/pathway_builder/memory_pathway_ui.py'


def ui_functions():
    nodes = [n for n in ast.parse(UI.read_text()).body if isinstance(n, ast.FunctionDef)
             and n.name in {'_normalise_algo2_settings', '_algo2_settings_to_payload'}]
    namespace = dict(vars(runtime))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(UI), 'exec'), namespace)
    return namespace


@pytest.mark.parametrize('retired', [{}, {'use_sts': True, 'encoder_backend': 'cross_encoder'},
    {'use_sts': True, 'sts_model_name': None, 'batch_size': 'bad', 'bi_encoder_threshold': []},
    {'use_sts': 'yes', 'sts_model_name': {}, 'batch_size': float('inf'), 'bi_encoder_threshold': None}])
def test_retired_settings_are_inert_and_roundtrip_without_mutating_input(retired):
    original = copy.deepcopy(retired)
    ui = ui_functions()
    expected = runtime._algo2_settings_to_payload(retired)
    assert ui['_algo2_settings_to_payload'](retired) == expected
    assert retired == original
    assert expected['use_sts'] is False
    assert expected['encoder_backend'] == 'bi_encoder'
    assert expected['batch_size'] == 64 and expected['bi_encoder_threshold'] == .3
    assert runtime._algo2_settings_to_payload(json.loads(json.dumps(expected))) == expected
    direct = algo.RedundancySettings(**retired)
    assert direct.use_sts is False and direct.encoder_backend == 'bi_encoder'


@pytest.mark.parametrize('payload', [
    {'theta_mu': .95, 'theta_mu_upper': .7},
    {'depth_stop_rule': NOVELTY_DEPTH_STOP_RULE, 'novelty_yield_threshold': float('nan')},
    {'depth_stop_rule': NOVELTY_DEPTH_STOP_RULE, 'depth_patience': 1.5},
    {'bi_encoder_batch_size': 'invalid'},
])
def test_active_validation_still_rejects_invalid_settings(payload):
    for normalise in [runtime._normalise_algo2_settings, ui_functions()['_normalise_algo2_settings']]:
        with pytest.raises((ValueError, TypeError)):
            normalise(dict(payload, use_sts=True))


def pairs():
    return [(algo.PathwayRecord('a', 'agent', 3, ('x', 'y', 'z'), 'first', generation_order=0),
             algo.PathwayRecord('b', 'agent', 3, ('x', 'y', 'w'), 'second', generation_order=1))]


@pytest.mark.parametrize('value', [0, .3, .69, .7, .8, .9, 1])
def test_legacy_sts_setting_and_alias_produce_embedding_scores(value):
    settings = algo.RedundancySettings(use_sts=True, encoder_backend='cross_encoder')
    assert facade.CrossEncoderSemanticScorer is algo.SemanticModelScorer
    scorer = facade.CrossEncoderSemanticScorer(settings)
    with mock.patch.object(scorer, '_score_bi_encoder_pairs', return_value=[value]):
        scores = scorer.score_pairs(pairs(), stage='same_depth', settings=settings)
    score = scores[0]
    assert score.similarity_score == value and score.bi_encoder_similarity == value
    assert score.similarity_source == 'bi_encoder'
    assert score.is_redundant == (value >= .7)
    assert score.sts_evaluated is False and score.sts_similarity == 0
    assert score.bi_encoder_gate_decision == 'primary_score'
    assert not hasattr(scorer, '_sts_model') and not hasattr(scorer, '_sts_score_cache')
    assert scorer.cache_metrics()['sts_pair_cache_hit_count'] == 0


def test_no_cross_encoder_import_or_predict_path():
    tree = ast.parse(Path(algo.__file__).read_text())
    assert not any(isinstance(n, ast.ImportFrom) and any(a.name == 'CrossEncoder' for a in n.names)
                   for n in ast.walk(tree))
    for name in ['_load_sts_model', '_predict_sts_scores', '_sts_cache_key', '_bi_encoder_skipped_score']:
        assert not hasattr(algo.SemanticModelScorer, name)
    scorer = algo.SemanticModelScorer(algo.RedundancySettings(use_sts=True))
    with mock.patch.object(scorer, '_score_bi_encoder_pairs', side_effect=RuntimeError('offline')):
        score = scorer.score_pairs(pairs(), stage='same_depth', settings=scorer.settings)[0]
    assert score.similarity_source == 'lexical_fallback'
    assert not score.sts_evaluated


def test_historical_scores_and_records_keep_sts_diagnostics():
    score = algo.SemanticPairScore('same_depth', 'a', 'b', 3, 3, ('x',), ('y',), .91,
                                  similarity_source='sts_cross_encoder', sts_similarity=.91,
                                  sts_evaluated=True, bi_encoder_similarity=.6)
    payload = algo.pair_scores_to_dicts([score])
    assert algo.pair_scores_to_dicts(algo.pair_scores_from_dicts(payload)) == payload
    record = algo.PathwayRecord('a', 'agent', 3, ('x',), 'first', sts_similarity=.91)
    records = algo.records_to_dicts([record])
    assert algo.records_to_dicts(algo.records_from_dicts(records)) == records


@pytest.mark.parametrize("model,limit", [
    (None, 131072),
    ("mistralai/mistral-large-4-0", 262144),
    ("mistralai/mistral-small-2603", 209715),
])
def test_actual_continue_preserves_frozen_sts_request_and_pending_order(monkeypatch, model, limit):
    original = headless._request
    def legacy_request(**kwargs):
        request = original(**kwargs)
        request.orders[0]['requirements']['algo2_settings']['use_sts'] = True
        return request
    monkeypatch.setattr(headless, '_request', legacy_request)
    original_continue = headless.api.continue_pathway_run
    def checked_continue(store, project_id, attempt_id):
        old_store = headless.PathwayRunStore(headless.api._run_dir(store, project_id, attempt_id))
        before = old_store.input_path.read_bytes()
        result = original_continue(store, project_id, attempt_id)
        assert old_store.input_path.read_bytes() == before
        new_store = headless.PathwayRunStore(headless.api._run_dir(store, project_id, result))
        request = new_store.read_input(expected_fingerprint=new_store.read_state().input_fingerprint)['request']
        retired = request['orders'][0]['requirements']['algo2_settings']
        assert retired['use_sts'] is True
        assert runtime._normalise_algo2_settings(retired).use_sts is False
        assert request['shared_algo2_settings']['encoder_backend'] == 'cross_encoder'
        batch = headless.PathwayOrderBatchStore(headless.UnifiedPathwayProjectStore(store, project_id)).load(project_id, 'batch-a')
        pending = batch['orders'][0]['order']['requirements']['algo2_settings']
        assert pending['use_sts'] is True
        effective = dict(batch['shared_runtime']['shared_algo2_settings'], **pending)
        assert runtime._normalise_algo2_settings(effective).encoder_backend == 'bi_encoder'
        return result
    monkeypatch.setattr(headless.api, 'continue_pathway_run', checked_continue)
    headless.test_continue_consumes_similarity_override_without_changing_builder(model, limit)


def test_frozen_request_fingerprint_still_detects_tampering(tmp_path):
    store = headless._new_store(tmp_path / 'run')
    fingerprint = store.read_state().input_fingerprint
    original = store.read_input(expected_fingerprint=fingerprint)
    payload = copy.deepcopy(original)
    payload['request']['shared_algo2_settings']['use_sts'] = True
    store.input_path.write_text(json.dumps(payload))
    with pytest.raises(PathwayRunStoreError, match='fingerprint mismatch'):
        store.read_input(expected_fingerprint=fingerprint)


def test_ui_keeps_device_and_hides_retired_controls_and_columns():
    tree = ast.parse(UI.read_text())
    strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    for label in ['Refine similarity scores with STS', 'STS model name', 'STS review threshold', 'Comparisons per STS batch']:
        assert label not in strings
    assert 'Processing device' in strings
    source = UI.read_text()
    assert 'llm_col, bi_encoder_col = st.columns(2)' in source
    assert 'if column not in {"sts_evaluated", "sts_score", "sts_gate_decision"}' in source
    assert '"sts_score"' in source  # Stored/exported diagnostic column is retained.


def test_fresh_api_stamps_embedding_settings_before_freezing(monkeypatch):
    original_start = headless.api.start_pathway_run
    def checked_start(store, project_id, request):
        request_payload = request if isinstance(request, dict) else request.to_dict()
        request_payload['orders'][0]['requirements']['algo2_settings']['use_sts'] = True
        before = copy.deepcopy(request_payload['orders'])
        attempt = original_start(store, project_id, request)
        run_store = headless.PathwayRunStore(headless.api._run_dir(store, project_id, attempt))
        frozen = run_store.read_input(expected_fingerprint=run_store.read_state().input_fingerprint)
        effective = frozen['request']
        assert effective['orders'][0]['requirements']['algo2_settings']['use_sts'] is False
        assert effective['shared_algo2_settings']['encoder_backend'] == 'bi_encoder'
        after = request if isinstance(request, dict) else request.to_dict()
        assert after['orders'] == before
        assert after['shared_algo2_settings']['encoder_backend'] == 'cross_encoder'
        return attempt
    monkeypatch.setattr(headless.api, 'start_pathway_run', checked_start)
    headless.test_start_creates_isolated_attempt_batch_and_headless_lock(None)


def test_schema_and_contract_versions_unchanged():
    from pre_simulation.pathway_builder.checkpoints import models
    from pre_simulation.pathway_builder.orchestration import pathway_order_scheduler as scheduler
    assert models.PROJECT_SCHEMA_VERSION == 'memory_pathway_project.v1'
    assert models.RUN_SCHEMA_VERSION == 'memory_pathway_run.v1'
    assert models.ARTIFACT_SCHEMA_VERSION == 'memory_pathway_artifact.v1'
    assert models.STATE_SCHEMA_VERSION == 'memory_pathway_run_state.v1'
    assert models.CHECKPOINT_SCHEMA_VERSION == 'memory_pathway_checkpoint.v1'
    assert scheduler.ORDER_SCHEMA_VERSION == 'memory_pathway_order.v1'
    assert scheduler.BATCH_SCHEMA_VERSION == 'memory_pathway_order_batch.v1'
    assert scheduler.BATCH_RESULT_SCHEMA_VERSION == 'memory_pathway_order_batch_result.v1'
    assert algo.CLASSIFIER_CONTRACT_VERSION == 3
    assert algo.AUDIT_INPUT_CONTRACT_VERSION == 1
