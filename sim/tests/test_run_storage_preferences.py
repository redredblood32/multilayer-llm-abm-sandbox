"""Offline operational preferences and frozen-continuation disk reporting."""
from dataclasses import replace
import json
from pathlib import Path
import sqlite3

import pytest

from simulation_engine.headless import run_preferences as prefs
from simulation_engine.headless import storage_usage as usage
from simulation_engine.headless.models import SimulationRunState
from simulation_engine.headless.atomic_io import atomic_write_json


def state(status='paused'):
    return SimulationRunState(attempt_id='attempt', project_id='project', run_id='run',
        worker_instance_id='worker', input_fingerprint='a'*64, revision=1,
        status=status, phase=status, committed_sequence=0,
        created_at='2026-11-02T00:00:00Z', updated_at='2026-11-02T00:00:00Z')


def active(root, status='paused'):
    project = root/'simulation_headless/project/runtime'
    atomic_write_json(project/'active_run.json', {'project_id':'project','run_id':'run','attempt_id':'attempt'})
    atomic_write_json(project/'runs/attempt/state.json', state(status).to_dict())
    return project


def test_default_reads_are_noncreating_and_follow_env(monkeypatch, tmp_path):
    root=tmp_path/'runtime'; target=tmp_path/'chosen'
    monkeypatch.setenv('SIMULATION_CONTINUATION_STORE_ROOT',str(target))
    assert prefs.read_run_preferences(root,'project') == prefs.RunPreferences(str(target),True)
    assert not root.exists() and not target.exists()
    monkeypatch.delenv('SIMULATION_CONTINUATION_STORE_ROOT')
    assert prefs.read_run_preferences(root,'project').storage_root == str(prefs.home_runtime_root())


def test_preferences_are_per_project_and_do_not_mutate_environment(monkeypatch,tmp_path):
    first=tmp_path/'first';second=tmp_path/'second';root=tmp_path/'runtime'
    monkeypatch.setenv('SIMULATION_CONTINUATION_STORE_ROOT', str(first))
    before=dict(__import__('os').environ)
    actual=prefs.update_run_preferences(root,'project',storage_root=second,watcher_enabled=False)
    assert actual==prefs.RunPreferences(str(second),False)
    assert prefs.read_run_preferences(root,'other')==prefs.RunPreferences(str(first),True)
    assert dict(__import__('os').environ)==before
    assert not second.exists()
    assert (root/'simulation_headless/project/runtime/locks/active_run.lock').exists()
    assert (root/'simulation_headless/project/run_preferences.json').is_file()


@pytest.mark.parametrize('status',['queued','starting','running','paused','interrupted','needs_attention',
                                  'waiting_provider','cancelling','continued'])
def test_root_change_refuses_active_and_handoff_states(tmp_path,status):
    root=tmp_path/'runtime';active(root,status)
    with pytest.raises(prefs.RunPreferencesError):
        prefs.update_run_preferences(root,'project',storage_root=tmp_path/'new')
    assert prefs.update_run_preferences(root,'project',watcher_enabled=False).watcher_enabled is False


def test_completed_run_keeps_frozen_location_after_preference_change(tmp_path):
    root=tmp_path/'runtime';project=active(root,'completed')
    frozen={'continuation':{'storage_root':str(tmp_path/'A'), 'store_path':str(tmp_path/'A/runs/lineage/continuation.db'), 'lineage_id':'lineage'}}
    atomic_write_json(project/'runs/attempt/input.json',frozen)
    assert prefs.update_run_preferences(root,'project',storage_root=tmp_path/'B').storage_root==str(tmp_path/'B')
    assert json.loads((project/'runs/attempt/input.json').read_text())==frozen


@pytest.mark.parametrize('broken',['invalid_json','missing_state','missing_pointer','wrong_project','wrong_run','traversal'])
def test_uncertain_active_ownership_refuses_path_change(tmp_path,broken):
    root=tmp_path/'runtime';p=active(root)
    if broken=='invalid_json':(p/'active_run.json').write_text('{')
    elif broken=='missing_state':(p/'runs/attempt/state.json').unlink()
    elif broken=='missing_pointer':(p/'active_run.json').unlink()
    else:
        a=json.loads((p/'active_run.json').read_text())
        a[{'wrong_project':'project_id','wrong_run':'run_id','traversal':'attempt_id'}[broken]]='../other'
        atomic_write_json(p/'active_run.json',a)
    with pytest.raises(prefs.RunPreferencesError):prefs.update_run_preferences(root,'project',storage_root=tmp_path/'new')


def test_policy_check_only_on_change_and_no_disk_probe(monkeypatch,tmp_path):
    calls=[];original=prefs.validate_storage_root
    def validate(value):calls.append(value);return original(value)
    monkeypatch.setattr(prefs,'validate_storage_root',validate)
    monkeypatch.setattr('simulation_engine.continuation.preflight.prepare_storage_root',lambda *a,**k:pytest.fail('disk probe'))
    selected=tmp_path/'target'
    prefs.update_run_preferences(tmp_path,'project',storage_root=selected)
    assert len(calls)==1 and not selected.exists()
    for _ in range(10):prefs.read_run_preferences(tmp_path,'project')
    assert len(calls)==1
    with pytest.raises(Exception):prefs.update_run_preferences(tmp_path,'project',storage_root=tmp_path/'OneDrive/bad')


@pytest.mark.parametrize('project',['../outside','..','a/b','', '.', 'a\\b'])
def test_unsafe_project_ids_are_rejected(tmp_path,project):
    with pytest.raises(prefs.RunPreferencesError):prefs.read_run_preferences(tmp_path,project)


def test_corrupt_saved_preferences_do_not_silently_reset(tmp_path):
    p=tmp_path/'simulation_headless/project/run_preferences.json';p.parent.mkdir(parents=True);p.write_text('{')
    with pytest.raises(prefs.RunPreferencesError):prefs.read_run_preferences(tmp_path,'project')


@pytest.fixture(autouse=True)
def clear_storage_cache():
    usage.invalidate_storage_usage();usage.STORAGE_USAGE_METRICS.clear()
    yield
    usage.invalidate_storage_usage()


def database(tmp_path):
    p=tmp_path/'run/continuation.db';p.parent.mkdir()
    backup=p.parent/'backups/one.db';backup.parent.mkdir();backup.write_bytes(b'backup')
    ignored=backup.parent/'unlisted.db';ignored.write_bytes(b'ignored')
    with sqlite3.connect(p) as c:
        c.executescript('CREATE TABLE meta(key TEXT,value TEXT); CREATE TABLE backups(path TEXT,verified INTEGER);')
        c.execute("INSERT INTO meta VALUES ('lineage_id','lineage')")
        c.execute('INSERT INTO backups VALUES (?,1)',(str(backup),))
        c.execute('INSERT INTO backups VALUES (?,0)',(str(ignored),))
    return {'store_path':str(p),'lineage_id':'lineage'},backup


def test_storage_counts_database_companions_and_only_verified_backups(monkeypatch,tmp_path):
    continuation,backup=database(tmp_path);db=Path(continuation['store_path'])
    monkeypatch.setattr(Path,'rglob',lambda *a,**k:pytest.fail('recursive scan'))
    monkeypatch.setattr(Path,'glob',lambda *a,**k:pytest.fail('directory scan'))
    result=usage.read_storage_usage(continuation)
    assert result.checkpoint_bytes==db.stat().st_size
    assert result.backup_bytes==len(b'backup')
    assert result.run_folder==str(db.parent) and result.unavailable is None


def test_unchanged_storage_refreshes_do_not_reopen_or_restat(monkeypatch,tmp_path):
    continuation,_=database(tmp_path);now=[10.0]
    monkeypatch.setattr(usage.time,'monotonic',lambda:now[0])
    first=usage.read_storage_usage(continuation)
    stats=dict(usage.STORAGE_USAGE_METRICS)
    for _ in range(5):assert usage.read_storage_usage(continuation) is first
    assert usage.STORAGE_USAGE_METRICS['read']==stats['read']==1
    assert usage.STORAGE_USAGE_METRICS['stat']==stats['stat']
    now[0]+=10.1
    assert usage.read_storage_usage(continuation)==first
    assert usage.STORAGE_USAGE_METRICS['read']==2
    usage.invalidate_storage_usage(continuation)
    usage.read_storage_usage(continuation)
    assert usage.STORAGE_USAGE_METRICS['read']==3


def test_missing_store_is_not_created_or_counted_as_zero(tmp_path):
    folder=tmp_path/'never'
    result=usage.read_storage_usage({'store_path':str(folder/'continuation.db'),'lineage_id':'lineage'})
    assert result.checkpoint_bytes is result.backup_bytes is None and result.unavailable
    assert not folder.exists()


def test_wrong_lineage_hides_all_sizes(tmp_path):
    c,_=database(tmp_path);c['lineage_id']='other'
    result=usage.read_storage_usage(c)
    assert result.checkpoint_bytes is result.backup_bytes is None and result.unavailable


def test_missing_backup_is_unavailable_not_zero(tmp_path):
    c,backup=database(tmp_path);backup.unlink();result=usage.read_storage_usage(c)
    assert result.checkpoint_bytes is not None and result.backup_bytes is None and result.unavailable


def test_storage_reader_uses_query_only_and_never_constructs_store(monkeypatch,tmp_path):
    c,_=database(tmp_path);db=Path(c['store_path']);before=db.read_bytes()
    from simulation_engine.continuation import store
    monkeypatch.setattr(store.ContinuationStore,'__init__',lambda *a,**k:pytest.fail('write-capable store'))
    trace=[];original=sqlite3.connect
    def connect(*a,**k):
        assert a[0].endswith('?mode=ro') and k.get('uri')
        conn=original(*a,**k);conn.set_trace_callback(trace.append);return conn
    monkeypatch.setattr(usage.sqlite3,'connect',connect)
    assert usage.read_storage_usage(c).unavailable is None
    assert db.read_bytes()==before and 'PRAGMA query_only=ON' in trace
    assert not any('SELECT *' in sql or 'responses' in sql or 'requests' in sql for sql in trace)


def test_concurrent_preference_updates_do_not_lose_other_fields(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    root=tmp_path/'runtime';destination=tmp_path/'destination'
    with ThreadPoolExecutor(max_workers=2) as executor:
        first=executor.submit(prefs.update_run_preferences,root,'project',storage_root=destination)
        second=executor.submit(prefs.update_run_preferences,root,'project',watcher_enabled=False)
        first.result();second.result()
    assert prefs.read_run_preferences(root,'project')==prefs.RunPreferences(str(destination),False)


def test_missing_pointer_does_not_hide_continued_publication_gap(tmp_path):
    root=tmp_path/'runtime';project=active(root,'continued');(project/'active_run.json').unlink()
    with pytest.raises(prefs.RunPreferencesError):
        prefs.update_run_preferences(root,'project',storage_root=tmp_path/'new')
