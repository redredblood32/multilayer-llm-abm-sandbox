"""Independent world fits, local identities and evidence-unit regressions."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from reflection_engine.rule_distillation_system import run_rule_distillation
from reflection_engine.rule_distillation_system.cohort_design import freeze, preview
from reflection_engine.rule_distillation_system.cohorts import CONTROLS
from reflection_engine.rule_distillation_system.features.inputs import input_columns
from reflection_engine.rule_distillation_system.interpretation.activation import analyse
from reflection_engine.rule_distillation_system.pipeline import prepare_run
from reflection_engine.rule_distillation_system.results.verdicts import finalize
from reflection_engine.rule_distillation_system.tests.test_worlds import three_worlds


def test_world_fit_isolated_from_other_worlds():
    source, study, _ = three_worlds()
    first = run_rule_distillation(source, study)
    changed = deepcopy(source)
    profiles = dict(study.profiles)
    for agent in changed['agents']:
        if agent['agent_type'] != 'Citizen__copy__2':
            continue
        old = agent['profile_fingerprint']
        agent['profile_fingerprint'] = old + '-different'
        profiles[old + '-different'] = {'unrelated': 'yes'}
        task = agent['decisions'][0]['tasks'][0]
        task.update(answer={'key': 'S', 'label': 'S'}, responder={'evidence_chain': [], 'reasoning_steps': []})
    changed_study = replace(study, profiles=profiles)
    second = run_rule_distillation(changed, changed_study)
    from reflection_engine.rule_distillation_system.pipeline import Sample
    from reflection_engine.rule_distillation_system.worlds import local_decisions
    encoded = []
    for data, declaration in ((source, study), (changed, changed_study)):
        prepared = prepare_run(data, declaration, [], controls=CONTROLS)
        control = local_decisions(prepared.decisions[0])
        encoded.append(Sample(control[0].rows, control[0].meta['options'], declaration, profiles=True, chains=True))
    assert np.array_equal(encoded[0].fold, encoded[1].fold)
    for name in encoded[0].blocks:
        assert np.array_equal(encoded[0].blocks[name].matrix, encoded[1].blocks[name].matrix)
    a, b = first['cards'][0]['world_rules'][0], second['cards'][0]['world_rules'][0]
    cid = a['decision']['cohort']['cohort_id']
    assert cid == b['decision']['cohort']['cohort_id']
    assert first['analysis_by_cohort'][cid] == second['analysis_by_cohort'][cid]
    for family, test in a['tests'].items():
        if isinstance(test, dict) and 'p' in test:
            assert test['p'] == b['tests'][family]['p']
    assert not second['provenance']['design_checks']['paired_available']
    assert second['provenance']['design_checks']['matched_all'] == 0
    assert second['cards'][0]['worlds']['pairs'] == []
    assert second['cards'][0]['tests']['selection_reached']['p'] is None


@pytest.mark.parametrize('problem', ['duplicate', 'missing', 'task_conflict'])
def test_one_bad_local_identity_blocks_only_its_world(problem):
    source, study, _ = three_worlds()
    copies = [a for a in source['agents'] if a['agent_type'] == 'Citizen__copy__2']
    if problem == 'duplicate':
        copies[0]['profile_fingerprint'] = copies[1]['profile_fingerprint']
    elif problem == 'missing':
        copies[0]['profile_fingerprint'] = None
    else:
        copies[0]['decisions'][0]['tasks'][0]['profile_fingerprint'] = copies[1]['profile_fingerprint']
    result = run_rule_distillation(source, study)
    cards = result['cards'][0]['world_rules']
    assert cards[0]['models']['chosen_size']
    assert cards[2]['models']['chosen_size'] == {}
    assert cards[2]['decision']['fit']['status'] == 'unavailable'
    assert 'identity' in cards[2]['unavailable']['fit'].lower()


def test_preview_records_world_scope_and_local_eligibility():
    source, study, _ = three_worlds(lambda world, citizen: 'E' if world == 0 or citizen % 2 else 'S')
    cat = preview(source, study, CONTROLS)
    menu = next(iter(next(iter(cat['cohorts'].values()))['menus'].values()))
    assert cat['analysis_scope'] == menu['analysis_scope'] == 'per_world.v1'
    assert [w['fit']['status'] for w in menu['world_fits']] == ['counts only', 'eligible', 'eligible']
    result = run_rule_distillation(source, design=freeze(cat, cat['cohorts']))
    assert result['cards'][0]['world_rules'][0]['status'] == 'counts_only'
    tests = [c['tests']['profile'] for c in result['cards'][0]['world_rules'][1:]]
    assert all(t['family_size'] == 2 for t in tests)


def test_all_supported_categories_and_citizen_numeric_edges():
    records = [{'category': f'level {p // 10}', 'age': p} for p in range(120)]
    _, fields, _ = input_columns(records, 'profile', persons=list(range(120)))
    assert len([f for f in fields if f['source'] == 'category']) == 12
    records = [{'category': f'level {p}' if p < 60 else 'common'} for p in range(100)]
    _, fields, dropped = input_columns(records, 'profile', persons=list(range(100)))
    assert 'category' not in dropped and len(fields) == 1
    edges = []
    for copies in (1, 3):
        people = list(range(12)) * copies
        _, fields, _ = input_columns([{'age': p} for p in people], 'profile', persons=people)
        edges.append(fields[0]['edges'])
    assert edges[0] == edges[1]


def activation_rows(n):
    return [SimpleNamespace(person=str(p), agent=str(p), arm='C', context=(context, 'T'),
        tokens=['M:cue'] if p < 5 else [], shown={'M1': 'M:cue'},
        aliases=['M1'] if p < 5 else [], polarity={}, choice='E' if p < 5 else 'S', profile={})
        for p in range(n) for context in (1, 2)]


def test_activation_requires_ten_citizens_and_can_credit_guarded_repeats():
    def run(n):
        rows = activation_rows(n)
        return analyse(rows, ['E', 'S'], np.zeros(len(rows), int), 'within_person', 20,
                       np.random.default_rng(4), permutation_draws=199)
    assert run(9)['tests'] == []
    activation = run(10)
    test = activation['tests'][0]
    assert test['comparable_persons'] == 10
    assert test['conditional_p'] <= .05 and test['citizen_guard_p'] <= .05
    test['q'] = test['p']
    card = {'tests': {}, 'activation': activation, 'unavailable': {}, 'decision': {'flags': [], 'gate_passed': True},
            'models': {}, 'reask': {'interventions': []}}
    finalize(card)
    assert test['status'] == 'credited'
    card['decision']['flags'] = ['selection']
    finalize(card)
    assert test['status'] == 'candidate'


def test_unavailable_citizen_guard_cannot_earn_credit():
    rows = activation_rows(10)
    # Unique length-band trajectories remove every whole-citizen exchange.
    bands = np.asarray([[p % 2, p // 2] for p in range(10)]).ravel()
    result = analyse(rows, ['E', 'S'], bands, 'within_person', 10,
                     np.random.default_rng(5), permutation_draws=19)
    assert result['tests'] and all(t['p'] is None and t['citizen_guard_minimum_p'] == 1 for t in result['tests'])


def test_exposure_flag_uses_shown_counts_and_empty_world_is_unknown():
    from reflection_engine.rule_distillation_system.worlds import cue_table
    rows = activation_rows(20)
    for r in rows:
        r.arm = 'T'
    control = deepcopy(rows)
    for r in control:
        r.arm = 'C'; r.shown = {}; r.tokens = []
    cue = cue_table(control + rows, ['M:cue'], ['E', 'S'], ['C', 'T'])[0]
    assert cue['exposure_varies_by_world'] and not cue['citation_separates_worlds']
    cue = cue_table(control + rows, ['M:cue'], ['E', 'S'], ['C', 'T', 'empty'])[0]
    assert not cue['exposure_varies_by_world']


def test_detached_worker_dashboard_and_world_export(tmp_path):
    import json
    import time
    from reflection_engine.rule_distillation_system.headless_worker import DistillationWorker
    from reflection_engine.rule_distillation_system.results.decision_function import predict_decision_function
    from reflection_engine.emergence_mock.dashboard.views.rules import payload, export_response
    source, study, _ = three_worlds()
    for agent in source['agents']:
        profile = study.profiles[agent['profile_fingerprint']]
        key = 'E' if profile['trust'] == 'High' else 'S'
        agent['decisions'][0]['tasks'][0]['answer'] = {'key': key, 'label': key}
    study = replace(study, settings=replace(study.settings, permutations=99, topup_permutations=99))
    catalog = preview(source, study, CONTROLS)
    design = freeze(catalog, catalog['cohorts'])
    api = DistillationWorker(tmp_path)
    job = api.start(source, study, design=design).job_id
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status = api.status(job)
        if status['status'] in ('completed', 'failed', 'cancelled', 'interrupted'):
            break
        time.sleep(.05)
    assert status['status'] == 'completed', status
    result = api.result(job)
    assert result == json.loads(json.dumps(run_rule_distillation(source, design=design)))
    view = payload(result)
    assert len(view['cards']) == 3
    assert len(result['decision_functions']) == view['export']['count'] == 3
    exported = export_response(result, {'action': 'export', 'run_id': result['run_id']})
    assert len(json.loads(exported['text'])) == 3
    for function in result['decision_functions']:
        assert function['source']['world'] in ('Control', 'Treatment 1', 'Treatment 2')
        prediction = predict_decision_function(function, {'trust': 'High', 'kit': 'No'}, arm=function['source']['world'])
        assert prediction['E'] > prediction['S']
        fit = result['analysis_by_cohort'][function['source']['card']]['models'][function['source']['model']]
        for row in fit['predictions']:
            restored = predict_decision_function(function, study.profiles[row['person']], arm=function['source']['world'])
            np.testing.assert_allclose(list(restored.values()), fit['rule'][row['leaf']]['p'])
        with pytest.raises(ValueError, match='world'):
            predict_decision_function(function, {'trust': 'High', 'kit': 'No'}, arm='other')


def _two_trait_fixture(world_count, seed):
    """Generate the original synthetic design without external calibration files."""
    from reflection_engine.rule_distillation_system import worlds
    from reflection_engine.rule_distillation_system.settings import Study
    from reflection_engine.rule_distillation_system.tests.toy import fixture

    rng = np.random.default_rng(seed)
    n = 100
    template, _ = fixture()
    base = template['agents'][0]
    traits = np.column_stack([rng.permutation(np.arange(n) % 2) for _ in range(90)])
    profiles = {f'p{p}': {f'trait_{j:03d}': int(v) for j, v in enumerate(values)} for p, values in enumerate(traits)}
    rng.random(n)  # Preserve the seeded calibration schedule.
    schedule = rng.permutation(n)
    agents, names = [], {}
    for w in range(world_count):
        kind = 'Citizen' if w == 0 else f'Citizen__copy__{w}'
        names[kind] = 'Control' if w == 0 else f'Treatment {w}'
        for p in range(n):
            agent = deepcopy(base)
            agent.update(agent_id=f'w{w}-p{p}', agent_type=kind, profile_fingerprint=f'p{p}')
            dc = agent['decisions'][0]
            dc.update(decision_context_id=f'synthetic-{w}-{p}', surroundings=[],
                      memory_view=[dict(memory_id=f'M{i}', event_type=f'signal_{i}') for i in range(4)])
            choice = 'E' if traits[p, 0] and traits[p, 1] else 'S'
            task = dc['tasks'][0]
            code = int(schedule[p]); length = 1 + (code // 4) % 4; start = code % 4
            aliases = [f'M{(start + i) % 4}' for i in range(length)]
            stages = ['decision'] if length == 1 else ['framing'] + ['narrowing'] * (length - 2) + ['decision']
            task.update(profile_facts=[], pathways=[], answer_ledger=[], answer=dict(key=choice, label=choice),
                        responder=dict(evidence_chain=aliases, reasoning_steps=[dict(evidence_id=a, stage=s) for a, s in zip(aliases, stages)]))
            agents.append(agent)
    source = dict(schema_version='reflection_signals.v2', contract_revision='T015.synthetic.v1',
                  run_id=f't015-{world_count}-two_traits-{seed}', agents=agents)
    scan = worlds.scan(source)
    return source, Study(profiles=profiles, **worlds.build_study(scan['agents'], 'Citizen', names))


@pytest.mark.parametrize('world_count', [3, 4])
def test_noise_free_two_trait_rule_gets_its_own_budget_in_every_world(world_count):
    from reflection_engine.rule_distillation_system.pipeline import Sample
    from reflection_engine.rule_distillation_system.worlds import local_decisions
    source, study = _two_trait_fixture(world_count, 1234)
    prepared = prepare_run(source, study, [], controls=CONTROLS)
    for child in local_decisions(prepared.decisions[0]):
        sample = Sample(child.rows, child.meta['options'], study, profiles=True)
        fit = sample.model('P')
        assert fit.score.mean() < .01
        assert 0 < fit.chosen <= 3
        assert np.array_equal(fit.predicted, sample.y)
