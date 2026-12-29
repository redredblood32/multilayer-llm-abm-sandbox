"""Tests for citizens, conditional support and downstream selection."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from .test_worlds import three_worlds, row
from ..features.inputs import input_columns
from ..features.chains import chain_columns
from ..models.tree import fit, prep
from ..pipeline import option_support, prepare_run
from ..cohorts import CONTROLS
from .. import worlds
from ..inference.permutations import world_blocks, exchange, exchange_space


def test_gate_counts_citizens_not_copies():
    rows = [row(str(p), str(w), 'E' if p < 2 else 'S') for p in range(20) for w in range(3)]
    assert option_support(rows)[2]
    counts, threshold, enough = option_support(rows, distinct=True)
    assert counts == {'E': 2, 'S': 18} and threshold == 5 and not enough


def test_profile_and_chain_pooling_count_distinct_citizens():
    persons = np.repeat(np.arange(20), 3)
    records = [{'rare': 'yes' if p < 2 else 'no'} for p in persons]
    assert input_columns(records, 'profile')[0].shape[1] == 1
    assert input_columns(records, 'profile', persons=persons)[0].shape[1] == 0
    rows = [SimpleNamespace(tokens=['V:rare=yes' if p < 2 else 'V:common=yes'], expanded=[], person=p) for p in persons]
    _, meta, _ = chain_columns(rows, persons=persons)
    assert not any(m.get('token') == 'V:rare=yes' for m in meta)
    assert any(m.get('token') == 'V:other' for m in meta)


def test_tree_leaf_minimum_is_three_citizens():
    persons = np.repeat(np.arange(10), 3)
    x = (persons < 2).astype(int)[:, None]
    B, _ = prep(x)
    Y = np.eye(2)[(persons < 2).astype(int)]
    train = np.ones(len(persons), bool)
    assert len(fit(B, Y, np.full(len(persons), ''), train, False)[1]) == 2
    assert len(fit(B, Y, np.full(len(persons), ''), train, False, persons)[1]) == 1


def test_conditional_exchange_preserves_context_world_and_band():
    rows = [row(str(p), str(w), 'S', context=(1, 'task')) for w in range(3) for p in range(8)]
    bands = np.tile(np.repeat([0, 1], 4), 3)
    blocks = world_blocks(rows, bands)
    order = exchange(blocks, len(rows), np.random.default_rng(3))
    assert any(i != j for i, j in enumerate(order))
    assert all(rows[i].arm == rows[j].arm and rows[i].context == rows[j].context and bands[i] == bands[j] for i, j in enumerate(order))
    assert len(blocks) == 6


def test_exact_support_floor_accounts_for_ties():
    groups = [np.arange(4)[:, None]]
    assert exchange_space(groups, np.array([0, 0, 1, 1]))['minimum_p'] == pytest.approx(1/6)
    assert exchange_space(groups, np.ones(4))['minimum_p'] == pytest.approx(1)
    assert exchange_space(groups, np.arange(4))['minimum_p'] == pytest.approx(1/24)


def test_world_only_citation_flag_and_rates():
    rows = []
    for w in ('C','T','U'):
        for p in range(5):
            r = row(str(p), w, 'S'); r.tokens = [] if w == 'C' else ['M:broadcast']; r.shown = {'M1':'M:broadcast'} if w != 'C' else {}
            rows.append(r)
    cue = worlds.cue_table(rows, ['M:broadcast'], ['S'], ['C','T','U'])[0]
    assert cue['tracks_world'] and [v['citation_rate'] for v in cue['by_world']] == [0, 1, 1]


def test_paired_reach_detects_routing_on_counts_only_menu():
    source, study, _ = three_worlds()
    # Retain all control tasks, omit every treatment task for 12 matched citizens.
    for agent in source['agents']:
        if str(agent['agent_id']).startswith('c') and int(str(agent['agent_id']).split('-')[-1]) <= 12:
            agent['decisions'] = []
    study = replace(study, settings=replace(study.settings, permutations=199, topup_permutations=199))
    prepared = prepare_run(source, study, [], controls=CONTROLS)
    d = next(d for d in prepared.decisions if 'worlds' in d.meta)
    reach = d.meta['worlds']['reached_test']
    assert reach['reached'] == {'Control':24, 'Treatment 1':12, 'Treatment 2':12}
    assert reach['q'] <= .05 and 'selected_by_treatment' in d.meta['flags']


def test_recorded_unanswered_task_counts_as_reached():
    rows = [row(str(p), w, 'S') for p in range(10) for w in ('C','T')]
    roster = [dict(agent_id=r.agent, person=r.person, arm=r.arm) for r in rows]
    missing_row = rows.pop()
    settings = SimpleNamespace(seed=5, permutations=19)
    test = worlds.reached_test(rows, [dict(agent_id=missing_row.agent)], roster, ['C','T'], settings, 'unanswered')
    assert test['p'] == 1 and test['reached'] == {'C':10,'T':10}


def test_guard_preserves_every_citizens_reason_trajectory():
    from ..inference.permutations import matched_blocks
    rows = [row(str(p), str(w), 'S') for p in range(6) for w in range(3)]
    order = exchange(matched_blocks(rows, np.zeros(len(rows), int)), len(rows), np.random.default_rng(5))
    for p in range(6):
        sources = [rows[order[i]].person for i, r in enumerate(rows) if r.person == str(p)]
        assert len(set(sources)) == 1


def test_reason_test_is_unavailable_when_citizen_guard_cannot_reach_five_percent():
    from ..inference.permutations import test
    from ..settings import MethodSettings
    rows=[row(str(p),str(w),'S') for p in range(4) for w in range(3)]
    # Every citizen has a distinct band trajectory: each per-world band is large,
    # but no complete citizen trajectory is exchangeable with another citizen.
    bands=np.array([0,0,0, 0,0,1, 0,1,0, 0,1,1])
    matrix=np.arange(12)[:,None]
    model=SimpleNamespace(block=SimpleNamespace(matrix=matrix))
    result=test('chain_beyond_length',model,np.zeros(12,int),2,np.array([r.arm for r in rows]),
                np.array([r.person for r in rows]),np.repeat(np.arange(4),3),MethodSettings(),
                np.random.default_rng(3),layout='within_person',strata=bands,rows=rows)
    assert result['citizen_guard_minimum_p']==1 and result['minimum_p']==1
    assert 'too few exchangeable citizens' in result['unavailable'].lower()


def test_selected_subset_retains_catalogue_wide_reach_family():
    from ..inference.multiplicity import adjust
    reach=dict(family='selection_reached',p=.01,q=.06,family_size=6)
    cards=[dict(tests=dict(selection_reached=reach),activation={})]
    adjust(cards)
    assert reach['q']==.06 and reach['family_size']==6


def test_guard_rejects_shared_citizen_multicue_false_positive():
    from ..contracts import Answer
    from ..pipeline import Sample
    from ..settings import Study, MethodSettings
    from ..inference.permutations import test
    seed=3
    rng=np.random.default_rng(522200+seed); y=rng.integers(0,2,20); cues=rng.integers(0,2,(20,20));rows=[]
    for p in range(20):
        tokens=[f'V:cue{j}={v}' for j,v in enumerate(cues[p])]
        for w in range(3):
            rows.append(Answer(f'{p}-{w}',f'{w}-{p}',str(p),str(w),str(y[p]),None,{},dict(enumerate(tokens)),list(range(20)),tokens,[[t] for t in tokens],{},True,0,(1,'T')))
    settings=MethodSettings(permutations=99,topup_permutations=99)
    study=Study(layout='within_person',assignments=({'agent_id':0,'arm':'0'},),settings=settings)
    sample=Sample(rows,['0','1'],study,chains=True)
    result=test('chain_beyond_length',sample.model('C'),sample.y,sample.k,sample.arm,sample.person,sample.fold,settings,np.random.default_rng(seed),layout='within_person',base=sample.model('L'),strata=np.zeros(len(rows),int),rows=rows)
    assert result['conditional_p']<=.05 and result['citizen_guard_p']>.05
    assert result['p']==max(result['conditional_p'],result['citizen_guard_p'])


def test_activation_citizen_guard_null_calibration():
    from ..contracts import Answer
    from ..interpretation.activation import analyse
    ps=[]
    for seed in range(100):
        rng=np.random.default_rng(seed+712345); ys=rng.integers(0,2,24); cues=rng.integers(0,2,24); rows=[]
        for p in range(24):
            for w in range(3):
                token='M:cue' if cues[p] else 'M:filler'
                rows.append(Answer(f'{p}-{w}',f'{w}-{p}',str(p),str(w),str(ys[p]),None,{}, {'M1':'M:cue','M2':'M:filler'}, ['M1'] if cues[p] else ['M2'],[token],[[token]],{},True,0,(1,'T')))
        out=analyse(rows,['0','1'],np.zeros(len(rows),int),'within_person',1,rng,permutation_draws=199)
        result=next(t for t in out['tests'] if t['token']=='M:cue')
        assert result['p']==max(result['conditional_p'],result['citizen_guard_p'])
        ps.append(result['p'])
    assert sum(p<=.05 for p in ps)<=10


def test_vector_citizen_leaf_counts_match_reference_sets(monkeypatch):
    from ..models import tree
    original=tree._best_split
    def reference(B,Y,m,train,ntr,persons=None):
        # Compare the final selected split to the former per-column set counts
        # by replacing only the aggregation primitive with an independent oracle.
        tm=m & train
        if persons is None or tm.sum()<6 or not B.shape[1]:
            return original(B,Y,m,train,ntr,persons)
        split=B[tm];members=persons[tm]
        left=np.array([len(set(members[c])) for c in split.T])
        right=np.array([len(set(members[~c])) for c in split.T])
        candidate=original(B,Y,m,train,ntr,persons)
        if candidate is not None:
            assert left[candidate[1]]>=3 and right[candidate[1]]>=3
        # An independent Gini objective with the reference support mask.
        y=Y[tm];nl=len(y);cl=split.astype(float).T @ y;cr=y.sum(0)-cl
        nleft=split.sum(0);nright=nl-nleft
        def impurity(counts,n):
            return 1-np.square(np.divide(counts,n[:,None],out=np.zeros_like(counts),where=n[:,None]>0)).sum(1)
        parent=1-np.square(y.sum(0)/nl).sum()
        gain=nl/ntr*(parent-nleft/nl*impurity(cl,nleft)-nright/nl*impurity(cr,nright))
        ok=(left>=3)&(right>=3)&(gain>1e-12)
        expected=None if not ok.any() else int(np.argmax(np.where(ok,gain,-np.inf)>=gain[ok].max()-1e-12))
        assert (None if candidate is None else candidate[1])==expected
        return candidate
    rng=np.random.default_rng(739)
    for n in (12,60,300):
        for repeated in (False,True):
            persons=np.arange(n) if not repeated else rng.integers(0,max(4,n//3),n)
            B=rng.random((n,37))<.5;Y=np.eye(3)[rng.integers(3,size=n)]
            for _ in range(6):
                train=rng.random(n)<.8;m=rng.random(n)<.7
                reference(B,Y,m,train,int(train.sum()),persons)
