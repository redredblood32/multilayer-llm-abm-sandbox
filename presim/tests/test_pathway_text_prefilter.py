"""Offline tests for text decisions, streaming identity, and bounded preparation."""
import ast
import copy
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import random
import tracemalloc
from unittest import mock

import pytest

from pre_simulation.pathway_builder.algorithms import algo_2_redundancy as algo
from pre_simulation.pathway_builder.algorithms.text_duplicate_prefilter import (
    AgentTextCache, PAIR_BATCH_LIMIT, duplicate_similarity, prepare_text,
)
from pre_simulation.pathway_builder.algorithms.depth_stopping import NOVELTY_DEPTH_STOP_RULE, CalibrationReviewError
from pre_simulation.pathway_builder.algorithms.pair_stream import PairStream
from pre_simulation.pathway_builder.orchestration import execution_runtime as runtime


def item(text, group=('x', 'y')):
    return {'kind': 'pathway', 'group_size': len(group), 'variables': list(group), 'reasonings': [text]}


def settings(**kw):
    return algo.RedundancySettings(depth_stop_rule=NOVELTY_DEPTH_STOP_RULE, **kw)


class Scorer:
    def __init__(self, value=.2):
        self.value = value
        self.calls = []
        self.warm = []
    def warm_embeddings(self, texts, *, settings):
        self.warm.append(list(texts))
    def score_pairs(self, pairs, *, stage, settings):
        self.calls.append(list(pairs))
        return [algo._make_pair_score(a, b, stage=stage, settings=settings,
                    similarity_score=self.value, similarity_source='bi_encoder') for a, b in pairs]


class NoModels:
    def warm_embeddings(self, *a, **kw):
        raise AssertionError('Unexpected embedding warm-up')
    def score_pairs(self, *a, **kw):
        raise AssertionError('Unexpected model scoring')
    def adjudicate(self, *a, **kw):
        raise AssertionError('Unexpected classifier request')


@pytest.mark.parametrize('edits,matched', [(0, True), (49, True), (50, True), (51, False)])
def test_inclusive_integer_boundary(edits, matched):
    result = duplicate_similarity(prepare_text('a' * 1000), prepare_text('b' * edits + 'a' * (1000-edits)))
    assert (result is not None) is matched
    if matched:
        assert result == 1 - edits / 1000


@pytest.mark.parametrize('a,b,expected', [
    ('  Café\n TRANSPORT ', 'Cafe\u0301 transport', 1), ('', '', None), ('   ', 'word', None),
    ('1 2', '2 1', None), ('word', 'words', None), ('not', 'yes', None),
])
def test_normalization_and_empty_text(a, b, expected):
    assert duplicate_similarity(prepare_text(a), prepare_text(b)) == expected


def test_cache_is_agent_local_bounded_and_eviction_is_semantically_inert():
    cache = AgentTextCache('A', budget=2048)
    for index in range(100):
        text = f'Pathway {index} ' + 'x' * 100
        assert cache.prepare('A', text) == prepare_text(text)
        assert cache.retained_bytes <= 2048
    huge = 'z' * 10000
    assert cache.prepare('A', huge) == prepare_text(huge)
    assert cache.retained_bytes <= 2048
    with pytest.raises(ValueError, match='different agents'):
        cache.prepare('B', huge)


def test_cross_depth_example_skips_models_and_preserves_lower_depth():
    raw = [item('Prefers affordable transport when household finances are constrained.'),
           item('Prefers affordable transport when household finances are constrained!', ('x', 'y', 'z'))]
    result = algo.evaluate_flat_full_audit(agent_id='A', raw_items=raw, settings=settings(theta_mu=1, theta_mu_upper=1),
                                         scorer=NoModels(), pair_adjudicator=NoModels())
    assert [r.depth for r in result.retained_records] == [2]
    assert [r.depth for r in result.removed_records] == [3]
    score = result.pair_scores[0]
    assert score.similarity_source == 'text_duplicate' and .95 <= score.similarity_score < 1
    assert not score.llm_adjudicated and not score.classifier_request_id
    assert not algo._is_classifier_candidate(score, settings(theta_mu=1, theta_mu_upper=1))
    assert result.metrics['raw_count'] == 2 and result.metrics['qwen_pair_count'] == 0
    assert result.metrics['max_qwen_similarity'] == 0


@pytest.mark.parametrize('enabled,count', [(False, 2), (True, 1)])
def test_within_group_opt_in(enabled, count):
    result = algo.evaluate_flat_full_audit(agent_id='A', raw_items=[item('same text'), item('same text')],
        settings=settings(analyze_within_group=enabled, max_reasonings_per_group=2), scorer=NoModels(), pair_adjudicator=NoModels())
    assert len(result.retained_records) == count


def test_disjoint_variables_and_cross_agent_pairs_are_not_text_deduplicated():
    raw = [item('same text'), item('same text', ('a', 'b'))]
    result = algo.evaluate_flat_full_audit(agent_id='A', raw_items=raw, settings=settings(), scorer=NoModels(), pair_adjudicator=NoModels())
    assert len(result.retained_records) == 2 and not result.pair_scores
    records = algo.flatten_pathway_items(raw, agent_id='A')
    with pytest.raises(ValueError, match='cross-profile'):
        algo._score_prefiltered_pairs(NoModels(), [(records[0], replace(records[1], agent_id='B'))], stage='same_depth', settings=settings())


def test_connected_chain_keeps_existing_component_elimination_and_all_pairs():
    raw = [item('a' * 100, ('x', 'a')), item('b'*5+'a'*95, ('x','b')), item('b'*10+'a'*90, ('x','c'))]
    scorer = Scorer()
    result = algo.evaluate_flat_full_audit(agent_id='A', raw_items=raw, settings=settings(), scorer=scorer, pair_adjudicator=NoModels())
    assert len(result.retained_records) == 1
    assert len(result.pair_scores) == 3  # AC is still checked despite AB and BC text matches.
    assert [s.similarity_source for s in result.pair_scores] == ['text_duplicate', 'bi_encoder', 'text_duplicate']
    assert len(scorer.calls) == 1 and len(scorer.calls[0]) == 1
    assert len(scorer.warm[0]) == 2


def test_calibration_cohort_is_agent_isolated_and_denominator_counts_removed_text():
    jobs = [{'profile_index': i, 'agent_id': str(i), 'depth': 3,
             'current_items': [item('same text', ('x','y','z')), item('same text', ('x','y','w'))],
             'lower_retained_records': []} for i in range(2)]
    results = algo.evaluate_depth_redundancy_full_audit_cohort(jobs=jobs, settings=settings(), scorer=NoModels(), pair_adjudicator=NoModels())
    for result in results:
        algo.validate_calibration_result(result, settings())
        assert len(result.retained_records) == 1
    metrics = algo.aggregate_depth_metrics(results, depth=3, sample_budget=999)
    assert metrics['raw_count'] == 4 and metrics['retained_count'] == 2 and metrics['k_rate'] == .5
    bad = replace(results[0], pair_scores=[replace(results[0].pair_scores[0], similarity_score=.96)])
    with pytest.raises(CalibrationReviewError, match='Invalid text duplicate'):
        algo.validate_calibration_result(bad, settings())


def reference(records, enabled):
    return sorted([(a,b) for a,b in combinations(records,2)
                   if set(a.group).intersection(b.group) and (enabled or a.group != b.group)],
                  key=lambda p:(p[0].generation_order,p[1].generation_order,p[0].record_id,p[1].record_id))


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('ties', [False, True])
def test_stream_matches_reference_order_for_randomized_records(enabled, ties):
    randomizer = random.Random(75)
    records = [algo.PathwayRecord(str(i), 'A', 2, tuple(sorted(randomizer.sample('abcde', 2))), str(i),
               generation_order=(randomizer.randrange(3) if ties else i)) for i in range(40)]
    randomizer.shuffle(records)
    stream = algo._candidate_flat_full_audit_pairs(records, analyze_within_group=enabled)
    assert isinstance(stream, PairStream)
    expected = reference(records, enabled)
    assert list(stream) == expected and len(stream) == len(expected)
    assert stream[3:11] == expected[3:11]
    assert stream[-1] == expected[-1]
    assert list(stream) == expected


def test_bounded_batches_resume_exactly_and_compatibility_keeps_old_scores():
    raw = [item('same text', ('shared', str(i))) for i in range(48)]
    config = settings()
    batch = algo.score_flat_full_audit_batch(agent_id='A', raw_items=raw, settings=config,
        scorer=NoModels(), pair_start=0, maximum_unique_texts=200)
    assert batch['pair_end'] == PAIR_BATCH_LIMIT
    tail = algo.score_flat_full_audit_batch(agent_id='A', raw_items=raw, settings=config,
        scorer=NoModels(), pair_start=batch['pair_end'], maximum_unique_texts=200)
    scores = batch['scores'] + tail['scores']
    assert tail['pair_end'] == batch['pair_total'] == 1128
    assert len({(s['left_id'],s['right_id']) for s in scores}) == 1128
    assert algo.flat_full_audit_score_compatibility(agent_id='A', raw_items=raw, pair_score_payloads=scores, settings=config)['compatible']
    historic = copy.deepcopy(batch['scores'])
    for score in historic:
        score.update(similarity_source='bi_encoder', similarity_score=.8, bi_encoder_similarity=.8)
    assert algo.flat_full_audit_score_compatibility(agent_id='A', raw_items=raw, pair_score_payloads=historic, settings=config, allow_partial=True)['compatible']
    assert algo.score_flat_full_audit_batch(agent_id='A', raw_items=raw, settings=config,
        scorer=NoModels(), pair_start=batch['pair_end'], maximum_unique_texts=200) == tail


def test_unresolved_embedding_text_limit_and_mixed_pair_order():
    records = algo.flatten_pathway_items([item('Distinct mechanism '+str(i)*20, ('x',str(i))) for i in range(20)], agent_id='A')
    scorer = Scorer()
    pairs = algo._candidate_flat_full_audit_pairs(records)
    result = algo._score_prefiltered_pairs(scorer, pairs, stage='same_depth', settings=settings(bi_encoder_batch_size=4))
    assert len(result) == len(pairs)
    assert all(len(set(texts)) <= 4 for texts in scorer.warm)
    assert [(s.left_id,s.right_id) for s in result] == [(a.record_id,b.record_id) for a,b in pairs]


def test_pair_generation_peak_memory_does_not_scale_as_pair_count():
    records = [algo.PathwayRecord(str(i), 'A', 2, ('x',str(i)), 'same', generation_order=i) for i in range(600)]
    tracemalloc.start()
    stream = algo._candidate_flat_full_audit_pairs(records)
    assert len(stream) == 600*599//2
    assert len(stream[:1024]) == 1024
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 2_000_000  # A materialized 179,700-pair list alone exceeds this.


def test_text_diagnostics_do_not_fabricate_qwen_or_classifier_calls():
    result = algo.evaluate_flat_full_audit(agent_id='A', raw_items=[item('same',('x','y')),item('same',('x','z'))],
                                         settings=settings(), scorer=NoModels(), pair_adjudicator=NoModels())
    payload = {2: {'agents':[{'agent_id':'A', 'raw_records':algo.records_to_dicts(result.raw_records),
        'retained_records':algo.records_to_dicts(result.retained_records),
        'removed_records':algo.records_to_dicts(result.removed_records),
        'pair_scores':algo.pair_scores_to_dicts(result.pair_scores)}]}}
    ui = Path(__file__).parents[1]/'pre_simulation/pathway_builder/memory_pathway_ui.py'
    namespace = dict(vars(runtime))
    nodes = [n for n in ast.parse(ui.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='_build_algo2_audit_rows']
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(ui),'exec'),namespace)
    for builder in [runtime._build_algo2_audit_rows, namespace['_build_algo2_audit_rows']]:
        row = builder(payload, settings(theta_mu=1, theta_mu_upper=1))[0]
        assert row['qwen_score'] is None and row['bi_encoder_score'] is None
        assert row['qwen_threshold_decision'] == 'not_run:text_duplicate'
        assert row['classifier_batch_index'] is None
        assert row['decision_score_source'] == 'text_duplicate'


def test_durable_mixed_review_failure_resume_keeps_generation_and_patience(tmp_path):
    import test_pathway_depth_stopping as prior
    from pre_simulation.pathway_builder.checkpoints.models import MemoryPathwayProjectStore
    from pre_simulation.pathway_builder.checkpoints.runtime import MemoryPathwayRunRepository, ArtifactWrite
    store = MemoryPathwayProjectStore(tmp_path/'projects')
    project = store.create_project('Text retry regression')
    repository = MemoryPathwayRunRepository(store)
    value = prior.controller()
    groups = [['a','b','c'], ['a','b','d'], ['a','c','d']]
    texts = ['Prefers affordable transport when household finances are constrained.',
             'Prefers affordable transport when household finances are constrained!',
             'Social support encourages participation in neighbourhood activities.']
    value['selected_groups_by_depth'] = {3:groups}
    value['raw_items_by_profile_index'] = [[prior.path(g,t) for g,t in zip(groups,texts)] for _ in range(2)]
    value['algo2_settings']['novelty_yield_threshold'] = .7
    value['_algo2_scorer'] = Scorer(.8)
    context = runtime.PathwayExecutionContext(None, repository, None, tmp_path)
    runtime.attach_execution_context(value, context)
    value['durable_project_id'] = project.project_id
    initial = repository.start_run(project.project_id, frozen_input={'profiles':value['profiles']},
        controller=runtime._serialise_durable_controller(value), cursor=runtime._durable_cursor_payload(value), progress={})
    value['durable_run_id'] = initial.checkpoint.run_id
    writes = [ArtifactWrite(key=f'builder.{i}', relative_path=f'generation/profile_{i}.json', artifact_type='builder_batch',
        data={'scope':'calibration','depth':3,'profile_index':i,'batch_index':0,'batch_count':1,
              'items':items,'parse_diagnostic':{'status':'parsed','missing_count':0}})
        for i,items in enumerate(value['raw_items_by_profile_index'])]
    runtime._commit_durable_controller(value, artifact_writes=writes)
    generated = {p:p.read_bytes() for p in tmp_path.glob('**/generation/*.json')}
    with mock.patch.object(runtime,'_build_algo2_pair_adjudicator',return_value=prior.Adjudicator(True)):
        assert runtime.advance_pathway_order_controller(value).kind == 'child_failed'
    resumed = runtime._hydrate_durable_controller(repository.restore(project.project_id),repository,context=context)
    assert resumed['depth_permission_by_depth'] == {}
    assert [len(x) for x in resumed['raw_items_by_profile_index']] == [3,3]
    resumed['_algo2_scorer'] = Scorer(.8)
    with mock.patch.object(runtime,'_build_algo2_pair_adjudicator',return_value=prior.Adjudicator()), \
         mock.patch.object(runtime,'_advance_durable_builder_batch',side_effect=AssertionError('regeneration')):
        outcome = runtime.advance_pathway_order_controller(resumed)
    assert outcome.kind == 'continue'
    assert [len(x) for x in resumed['retained_records_by_profile_index']] == [2,2]
    assert resumed['calibration_stop_reason'] == 'novelty_yield_stop'
    again = runtime._hydrate_durable_controller(repository.restore(project.project_id),repository,context=context)
    assert again['depth_permission_by_depth'] == resumed['depth_permission_by_depth']
    decision = next(iter(again['depth_permission_by_depth'].values()))
    assert decision['consecutive_low_yield_count'] == 1
    assert decision['observed_yield'] == 4/6
    assert all(p.read_bytes() == data for p,data in generated.items())


def test_persisted_text_scores_finalize_without_classifier_and_count_as_automatic():
    raw = [item('same text', ('x',str(i))) for i in range(8)]
    config = settings(theta_mu=1, theta_mu_upper=1)
    batch = algo.score_flat_full_audit_batch(agent_id='A', raw_items=raw, settings=config,
        scorer=NoModels(), pair_start=0, maximum_unique_texts=2)
    assert algo.build_bounded_classifier_sets(batch['scores'], settings=config, profile_index=0, agent_id='A') == []
    restored = algo.restore_flat_classifier_set_scores(batch['scores'], [], settings=config)
    result = algo.finalize_flat_full_audit_batches(agent_id='A', profile_index=0, raw_items=raw,
        pair_score_payloads=restored, settings=config)
    assert len(result.retained_records) == 1 and len(result.removed_records) == 7
    assert result.metrics['automatic_exclusion_pair_count'] == 28
    assert algo._is_automatic_exclusion(result.pair_scores[0], replace(config,use_llm_adjudicator=False))
