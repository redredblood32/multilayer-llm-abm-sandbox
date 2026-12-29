"""Monitoring polls neither create attempt trees nor retain frozen plans."""
import json
from dataclasses import replace
from pathlib import Path

import pytest

from simulation_engine.headless import monitoring as monitor
from simulation_engine.headless.atomic_io import atomic_write_json
from simulation_engine.headless.models import SimulationRunState
from simulation_engine.headless.run_store import SimulationRunStore


@pytest.fixture(autouse=True)
def reset_cache():
    monitor._INPUTS.clear();monitor.MONITORING_METRICS.clear()
    yield
    monitor._INPUTS.clear()


def attempt(root, name='attempt', *, extra=''):
    project=root/'simulation_headless/project/runtime'
    store=SimulationRunStore(project/'runs'/name)
    payload={'schema_version':'simulation_worker_input.v1','run_id':'run', 'project_id':'project',
             'attempt_id':name,'repo_root':str(root/'repo'), 'runtime_root':str(root),
             'continuation':{'store_path':str(root/'storage/runs/lineage/continuation.db'),'lineage_id':'lineage'},
             'step_0_plan':{'elements':[], 'run_config':{'run_id':'run'},'large_model_content':extra}}
    fp=store.create_input(payload)
    state=SimulationRunState(attempt_id=name,project_id='project',run_id='run',worker_instance_id='worker',
        input_fingerprint=fp,revision=0,status='paused',phase='paused',committed_sequence=0,
        created_at='2026-11-02T00:00:00Z',updated_at='2026-11-02T00:00:00Z')
    store.create_state(state)
    atomic_write_json(project/'active_run.json',{'run_id':'run','project_id':'project','attempt_id':name})
    return store


def test_missing_project_poll_creates_nothing(tmp_path):
    root=tmp_path/'absent'
    assert monitor.read_monitoring_run(root,'project') is None
    assert not root.exists()


def test_dangling_pointer_does_not_create_ghost_attempt(tmp_path):
    project=tmp_path/'simulation_headless/project/runtime'
    atomic_write_json(project/'active_run.json',{'run_id':'run','project_id':'project','attempt_id':'ghost'})
    before={str(p.relative_to(tmp_path)) for p in tmp_path.rglob('*')}
    with pytest.raises(FileNotFoundError):monitor.read_monitoring_run(tmp_path,'project')
    assert {str(p.relative_to(tmp_path)) for p in tmp_path.rglob('*')}==before
    assert not (project/'runs').exists()


def test_existing_poll_uses_no_owner_constructor_or_mkdir(tmp_path,monkeypatch):
    store=attempt(tmp_path)
    # Remove optional owner directories: a read must not restore them.
    for name in ['progress','control','locks','recovery']:(store.run_dir/name).rmdir()
    monkeypatch.setattr(SimulationRunStore,'__init__',lambda *a,**k:pytest.fail('owning constructor'))
    monkeypatch.setattr(Path,'mkdir',lambda *a,**k:pytest.fail('mkdir during monitor read'))
    assert monitor.read_monitoring_run(tmp_path,'project').attempt_id=='attempt'


def test_cache_retains_only_small_metadata_and_reads_input_once(tmp_path):
    attempt(tmp_path,extra='not-needed-in-cache-'*100000)
    for _ in range(12):assert monitor.read_monitoring_run(tmp_path,'project').continuation['lineage_id']=='lineage'
    assert monitor.MONITORING_METRICS['input_reads']==1
    cached=next(iter(monitor._INPUTS.values()))
    assert 'step_0_plan' not in cached
    assert len(json.dumps(cached))<2000
    assert all(key in monitor._METADATA_FIELDS for key in cached)


def test_metadata_reader_follows_linked_attempt_and_does_not_leak_cache_mutations(tmp_path):
    first=attempt(tmp_path)
    state,payload=monitor.read_attempt_metadata(tmp_path,'project','attempt')
    payload['continuation']['lineage_id']='changed';payload['run_id']='changed'
    _,again=monitor.read_attempt_metadata(tmp_path,'project','attempt')
    assert again['continuation']['lineage_id']=='lineage' and again['run_id']=='run'
    attempt(tmp_path,'child')
    assert monitor.read_monitoring_run(tmp_path,'project').attempt_id=='child'
    assert monitor.MONITORING_METRICS['input_reads']==2


def test_input_fingerprint_checks_are_preserved(tmp_path):
    store=attempt(tmp_path)
    payload=json.loads(store.input_path.read_text());payload['step_0_plan']['changed']=True
    store.input_path.write_text(json.dumps(payload))
    with pytest.raises(Exception,match='fingerprint'):monitor.read_monitoring_run(tmp_path,'project')


@pytest.mark.parametrize('corrupt',['state_attempt','input_attempt','pointer_run'])
def test_mismatched_attempt_metadata_is_not_followed(tmp_path,corrupt):
    store=attempt(tmp_path)
    if corrupt=='state_attempt':
        atomic_write_json(store.state_path,replace(store.read_state(),attempt_id='other').to_dict())
    elif corrupt=='input_attempt':
        payload=json.loads(store.input_path.read_text());payload['attempt_id']='other';store.input_path.unlink();store.create_input(payload)
    else:
        atomic_write_json(store.run_dir.parent.parent/'active_run.json',{'run_id':'other','project_id':'project','attempt_id':'attempt'})
    with pytest.raises(ValueError,match='identity'):monitor.read_monitoring_run(tmp_path,'project')
