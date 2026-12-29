"""Independent content, mutation, atomicity and cold-recovery oracles."""
from collections import OrderedDict, UserDict, defaultdict
from pathlib import Path
import json
import os
import random
import signal
import sqlite3
import subprocess
import sys
from types import MappingProxyType

import numpy as np
import pytest

from simulation_engine.continuation.chunks import (Builder, JsonCopyView, Reader,
    Staging, MAX_NODE_BYTES, node_hash)
from simulation_engine.continuation.codecs import encode_state, decode_state
from simulation_engine.continuation.controller import ContinuationController
from simulation_engine.continuation.provider import StateIntegrityError
from simulation_engine.continuation.store import ContinuationStore, StaleEpochError
from simulation_engine.continuation.snapshot import export_processor_state


def owned(path,fmt='chunked_v1'):
    store=ContinuationStore(path,checkpoint_format=fmt)
    store.initialize_lineage('lineage','test')
    store.begin_owner_session({'session_id':'owner'})
    store.bind_epoch(store.epoch())
    return store


def save(store,value,name='unit'):
    payload={'value':value,'run_cursor':{'next':1}}
    store.save_snapshot(name,kind='work_unit',state_payload=payload)
    state=store.snapshot(name)['state']
    assert state==encode_state(payload)
    return store.last_checkpoint_metrics.copy()


@pytest.mark.parametrize('value',[
    None,True,False,1,'1',-0.0,float('inf'),float('-inf'),float('nan'),
    {(1,2):'tuple',1:'integer','1':'string'},
    {'ordered':{'z':1,'a':2},'tuple':(1,'a')},
    {'set':{1,'1',(1,2)},'frozen':frozenset([1,'a'])},
    np.arange(24,dtype=np.float32).reshape(4,6)[:,::2],
    np.ma.array([1.,2.,3.],mask=[False,True,False]),
    np.matrix([[1,2],[3,4]]),
    np.array([['1',2],[(3,4),None]],dtype=object),
    np.random.RandomState(7),np.random.Generator(np.random.MT19937(7)),
    random.Random(11),'a\n"🌏\\'*40000,
    list(range(16)),list(range(17)),list(range(2048)),list(range(2049)),
])
def test_typed_digest_round_trip(tmp_path,value):
    with owned(tmp_path/'store.db') as store:
        save(store,value)
        restored = store.restore_snapshot('unit')
        assert 'state' not in restored
        assert encode_state(restored['payload']) == encode_state(store.snapshot('unit')['payload'])
        assert store._conn.execute('SELECT MAX(byte_count) FROM checkpoint_nodes').fetchone()[0]<=MAX_NODE_BYTES


@pytest.mark.parametrize('generator',[False,True])
def test_json_export_normalization_matches_original(tmp_path,generator):
    raw={'z':(1,2),'a':{'q':[{'z':1,'a':True}]},'many':[{'z':i,'a':str(i)} for i in range(100)]}
    if generator:
        raw['set']={'a','b'}
        from simulation_engine.sub_agents.generator_main import _json_copy
    else:
        from simulation_engine.sub_agents.agent_memory import _json_copy
    expected=_json_copy(raw,label='oracle')
    with owned(tmp_path/'store.db') as store:
        payload={'value':JsonCopyView(raw,generator=generator),'run_cursor':{}}
        store.save_snapshot('x',kind='work_unit',state_payload=payload)
        assert store.snapshot('x')['state']==encode_state({'value':expected,'run_cursor':{}})


@pytest.mark.parametrize('generator',[False,True])
def test_oversized_normalized_message_is_fragmented_losslessly(tmp_path,generator):
    raw={'history':[{'message':'a\n"🌏\\'*40000,'metadata':{'order':(1,2)}}]}
    if generator:
        from simulation_engine.sub_agents.generator_main import _json_copy
    else:
        from simulation_engine.sub_agents.agent_memory import _json_copy
    expected={'value':_json_copy(raw,label='large message'),'run_cursor':{}}
    with owned(tmp_path/'store.db') as store:
        store.save_snapshot('x',kind='work_unit',state_payload={
            'value':JsonCopyView(raw,generator=generator),'run_cursor':{}})
        assert store.snapshot('x')['state']==encode_state(expected)
        assert store._conn.execute('SELECT MAX(byte_count) FROM checkpoint_nodes').fetchone()[0]<=MAX_NODE_BYTES
        store.save_snapshot('x',kind='work_unit',state_payload={
            'value':JsonCopyView(raw,generator=generator),'run_cursor':{}})
        assert store.last_checkpoint_metrics['inserted_nodes']==0


@pytest.mark.parametrize('raw',[UserDict({'a':1}),MappingProxyType({'a':1})])
def test_memory_mode_refuses_non_dict_mappings_like_the_original_exporter(tmp_path,raw):
    from simulation_engine.sub_agents.agent_memory import _json_copy
    with pytest.raises(TypeError):_json_copy(raw,label='oracle')
    with owned(tmp_path/'store.db') as store:
        first=save(store,{'ok':1})
        committed=store.snapshot('unit')['state']
        nodes_before=store._conn.execute('SELECT COUNT(*) FROM checkpoint_nodes').fetchone()[0]
        revision_before=store.world_revision()
        sequence_before=store.commit_sequence()
        # Rejection must hold at nested normalization locations, not only at the root.
        nested={'nested':{'deep':raw}}
        with pytest.raises(TypeError):_json_copy(nested,label='nested oracle')
        with pytest.raises(StateIntegrityError):
            store.save_snapshot('unit',kind='work_unit',state_payload={
                'value':JsonCopyView(nested,generator=False),'run_cursor':{'next':1}})
        assert store.snapshot('unit')['state']==committed
        assert store._conn.execute('SELECT COUNT(*) FROM checkpoint_nodes').fetchone()[0]==nodes_before
        assert store.world_revision()==revision_before
        assert store.commit_sequence()==sequence_before
        # The aborted capture leaves no cached staging claims behind.
        assert not store._checkpoint_staging.cache
        assert save(store,{'ok':2})['root_hash']!=first['root_hash']
        assert store.snapshot('unit')['state']==encode_state({'value':{'ok':2},'run_cursor':{'next':1}})


def test_memory_mode_still_normalizes_supported_dict_subclasses(tmp_path):
    from simulation_engine.sub_agents.agent_memory import _json_copy
    raw=OrderedDict([('z',1),('a',defaultdict(list,[('q',(1,2))]))])
    expected=_json_copy(raw,label='oracle')
    with owned(tmp_path/'store.db') as store:
        store.save_snapshot('x',kind='work_unit',state_payload={
            'value':JsonCopyView(raw,generator=False),'run_cursor':{}})
        assert store.snapshot('x')['state']==encode_state({'value':expected,'run_cursor':{}})


@pytest.mark.parametrize('kind',[UserDict,MappingProxyType])
def test_generator_mode_keeps_broad_mapping_support_like_the_original(tmp_path,kind):
    from simulation_engine.sub_agents.generator_main import _json_copy
    raw=kind({'z':(1,2),'a':1})
    expected=_json_copy(raw,label='oracle')
    with owned(tmp_path/'store.db') as store:
        store.save_snapshot('x',kind='work_unit',state_payload={
            'value':JsonCopyView(raw,generator=True),'run_cursor':{}})
        assert store.snapshot('x')['state']==encode_state({'value':expected,'run_cursor':{}})


def test_typed_string_subclass_uses_json_base_string_semantics(tmp_path):
    class ScientificText(str):
        def __getitem__(self,key):return 'wrong slice'
        def __str__(self):return 'wrong display'
        def __len__(self):return 0
    with owned(tmp_path/'store.db') as store:
        save(store,ScientificText('original 🌏 content'*10000))


def test_identical_state_has_no_new_nodes_and_order_is_scientific(tmp_path):
    with owned(tmp_path/'store.db') as store:
        original=save(store,{'z':1,'a':2})
        identical=save(store,{'z':1,'a':2})
        assert identical['inserted_nodes']==identical['inserted_node_bytes']==0
        assert identical['root_hash']==original['root_hash']
        reordered=save(store,{'a':2,'z':1})
        assert reordered['root_hash']!=original['root_hash']


def test_same_mutable_objects_are_reobserved_including_arrays(tmp_path):
    value={'memory':[{'message':'first'}],'routing':{1:[2]},'array':np.arange(4),'rng':random.Random(8)}
    with owned(tmp_path/'store.db') as store:
        first=save(store,value)
        value['memory'][0]['message']='edited'
        value['routing'][1].append(3)
        value['array'][2]=100
        value['rng'].gauss(0,1)
        changed=save(store,value)
        assert first['root_hash']!=changed['root_hash']
        assert save(store,value)['inserted_nodes']==0


@pytest.mark.parametrize('size',[15,16,17,127,128,129,2047,2048,2049])
def test_append_only_adds_record_and_bounded_reference_metadata(tmp_path,size):
    records=[{'id':i,'message':str(i)+'x'*1000} for i in range(size)]
    with owned(tmp_path/'store.db') as store:
        save(store,{'events':records})
        old={r[0] for r in store._conn.execute('SELECT hash FROM checkpoint_nodes')}
        record={'id':size,'message':'new'+'y'*1000};records.append(record)
        result=save(store,{'events':records})
        assert result['inserted_node_bytes']<20000
        for row in store._conn.execute('SELECT hash,kind,canonical_payload FROM checkpoint_nodes'):
            if row['hash'] in old or row['kind']!='value':continue
            # No unchanged old message payload is embedded in a new node.
            assert b'xxxxxxxxxxxxxxxx' not in row['canonical_payload']


def test_edits_deletes_compaction_and_reorder(tmp_path):
    events=[{'id':i,'message':'content '+str(i)} for i in range(140)]
    with owned(tmp_path/'store.db') as store:
        save(store,events)
        events[10]['message']='edited';save(store,events)
        del events[3];save(store,events)
        events[:20]=[{'summary':'first twenty compacted'}];save(store,events)
        events.reverse();save(store,events)
        del events[16:];save(store,events)


def test_cache_and_staging_are_bounded_and_not_authoritative(tmp_path):
    with owned(tmp_path/'store.db') as store:
        store._checkpoint_staging=Staging(store._conn,cache_bytes=4096)
        save(store,[{'body':str(i)*200} for i in range(100)])
        assert store._checkpoint_staging.cache_size<=4096
        assert store._conn.execute('SELECT COUNT(*) FROM temp.checkpoint_staging').fetchone()[0]==0
        root=store.last_checkpoint_metrics['root_hash']
    with ContinuationStore(tmp_path/'store.db',create=False) as reopened:
        assert Reader(reopened._conn).load_envelope(root)['digest']==reopened.snapshot('unit')['state']['digest']


@pytest.mark.parametrize('damage',['missing','bytes','kind','length','root_shape','logical_digest'])
def test_corruption_fails_closed_without_older_snapshot_fallback(tmp_path,damage):
    with owned(tmp_path/'store.db') as store:
        save(store,{'old':1},'older');save(store,{'new':2},'newer')
        root=store.last_checkpoint_metrics['root_hash']
        if damage=='missing':store._conn.execute('DELETE FROM checkpoint_nodes WHERE hash=?',(root,))
        elif damage=='bytes':store._conn.execute('UPDATE checkpoint_nodes SET canonical_payload=? WHERE hash=?',(b'bad',root))
        elif damage=='kind':store._conn.execute("UPDATE checkpoint_nodes SET kind='array' WHERE hash=?",(root,))
        elif damage=='length':store._conn.execute('UPDATE checkpoint_nodes SET byte_count=0 WHERE hash=?',(root,))
        else:
            body=json.loads(store._conn.execute('SELECT canonical_payload FROM checkpoint_nodes WHERE hash=?',(root,)).fetchone()[0])
            if damage=='root_shape':body['unexpected']=True
            else:body['logical_state_digest']='0'*64
            from simulation_engine.continuation.codecs import canonical_json_bytes
            payload=canonical_json_bytes(body);replacement=node_hash('root',payload)
            store._conn.execute('INSERT INTO checkpoint_nodes VALUES (?,?,?,?)',(replacement,'root',payload,len(payload)))
            store._conn.execute('UPDATE snapshots SET root_hash=?,state_sha256=? WHERE snapshot_id=?',(replacement,replacement,'newer'))
        controller=ContinuationController(store,lineage_id='lineage',engine_root=Path(__file__).parents[1]/'simulation_engine')
        with pytest.raises(StateIntegrityError):controller._latest_boundary_snapshot()


def test_new_owner_rejects_staged_stale_writer_and_keeps_nodes_atomic(tmp_path):
    with owned(tmp_path/'store.db') as first:
        save(first,1)
        before=first._conn.execute('SELECT COUNT(*) FROM checkpoint_nodes').fetchone()[0]
        def revoke(point):
            if point=='staged':
                with ContinuationStore(first.path,create=False) as second:
                    second.end_owner_session('owner',reason='test_release')
        first._checkpoint_test_hook=revoke
        with pytest.raises(StaleEpochError):save(first,2)
        assert first._conn.execute('SELECT COUNT(*) FROM checkpoint_nodes').fetchone()[0]==before
        assert decode_state(first.snapshot('unit')['state'])['value']==1


@pytest.mark.parametrize('point',['staging','publish','commit'])
def test_sqlite_write_failures_preserve_committed_root_and_allow_clean_retry(tmp_path,monkeypatch,point):
    with owned(tmp_path/'store.db') as store:
        original=save(store,1)
        before=store._conn.execute('SELECT COUNT(*) FROM checkpoint_nodes').fetchone()[0]
        revision=store.world_revision();sequence=store.commit_sequence()
        execute=store._conn.execute
        def fault(sql,parameters=()):
            matches=(point=='staging' and 'INSERT OR IGNORE INTO temp.checkpoint_staging' in sql or
                     point=='publish' and 'INSERT OR IGNORE INTO checkpoint_nodes' in sql or
                     point=='commit' and sql=='COMMIT')
            if matches:raise sqlite3.OperationalError('database or disk is full')
            return execute(sql,parameters)
        with monkeypatch.context() as patch:
            patch.setattr(store._conn,'execute',fault)
            with pytest.raises(StateIntegrityError):save(store,2)
        assert store.world_revision()==revision and store.commit_sequence()==sequence
        assert store._conn.execute('SELECT COUNT(*) FROM checkpoint_nodes').fetchone()[0]==before
        assert store.snapshot('unit')['state']==encode_state({'value':1,'run_cursor':{'next':1}})
        assert not store._checkpoint_staging.cache
        assert save(store,2)['root_hash']!=original['root_hash']
    with ContinuationStore(tmp_path/'store.db',create=False) as cold:
        assert decode_state(cold.snapshot('unit')['state'])['value']==2


def test_backup_disk_failure_keeps_both_verified_generations(tmp_path,monkeypatch):
    from simulation_engine.continuation import store as store_module
    with owned(tmp_path/'store.db') as store:
        save(store,1)
        first=store.create_verified_backup(tmp_path/'backups')
        save(store,2)
        second=store.create_verified_backup(tmp_path/'backups')
        records=store.backup_records()
        def fail(*args,**kwargs):raise sqlite3.OperationalError('unable to open database file')
        with monkeypatch.context() as patch:
            patch.setattr(store_module.sqlite3,'connect',fail)
            with pytest.raises(StateIntegrityError):store.create_verified_backup(tmp_path/'backups')
        assert store.backup_records()==records
        assert first.is_file() and second.is_file()
        assert not list((tmp_path/'backups').glob('*.tmp'))
        with ContinuationStore(second,create=False) as cold:
            assert decode_state(cold.snapshot('unit')['state'])['value']==2


def test_backup_is_self_contained_and_verifies_referenced_nodes(tmp_path):
    with owned(tmp_path/'store.db') as store:
        save(store,{'messages':[{'body':str(i)} for i in range(50)]})
        expected=store.snapshot('unit')['state']
        backup=store.create_verified_backup(tmp_path/'backups')
        save(store,{'later':'state'})
        with ContinuationStore(backup,create=False) as copy:
            assert copy.snapshot('unit')['state']==expected
        root=store.last_checkpoint_metrics['root_hash']
        store._conn.execute('DELETE FROM checkpoint_nodes WHERE hash=?',(root,))
        with pytest.raises(StateIntegrityError):store.create_verified_backup(tmp_path/'backups')


@pytest.mark.parametrize('fmt',['full_v2','chunked_v1'])
def test_backup_connections_close_before_promotion(tmp_path,monkeypatch,fmt):
    from simulation_engine.continuation import store as store_module
    with owned(tmp_path/'store.db',fmt) as store:
        if fmt=='chunked_v1':
            save(store,{'messages':[{'body':str(i)} for i in range(5)]})
        else:
            store.save_snapshot('unit',kind='work_unit',cursor={'next':1},
                                state_envelope=encode_state({'value':1}))
        tracked=[]
        real_connect=sqlite3.connect
        def tracking_connect(*args,**kwargs):
            connection=real_connect(*args,**kwargs)
            tracked.append(connection)
            return connection
        def open_states():
            states=[]
            for connection in tracked:
                try:
                    connection.execute('SELECT 1');states.append(False)
                except sqlite3.ProgrammingError:
                    states.append(True)
            return states
        promotions=[]
        real_replace=Path.replace
        def tracking_replace(path,target):
            promotions.append(tuple(open_states()))
            return real_replace(path,target)
        with monkeypatch.context() as patch:
            patch.setattr(store_module.sqlite3,'connect',tracking_connect)
            patch.setattr(Path,'replace',tracking_replace)
            backup=store.create_verified_backup(tmp_path/'backups')
        assert backup.is_file()
        assert promotions and all(all(states) for states in promotions),promotions
        assert all(open_states())
        with ContinuationStore(backup,create=False) as cold:
            if fmt=='chunked_v1':
                assert cold.snapshot('unit')['state']==store.snapshot('unit')['state']


def test_backup_verification_failure_closes_connections_before_cleanup(tmp_path,monkeypatch):
    from simulation_engine.continuation import store as store_module
    with owned(tmp_path/'store.db') as store:
        save(store,1)
        first=store.create_verified_backup(tmp_path/'backups')
        save(store,2)
        second=store.create_verified_backup(tmp_path/'backups')
        records=store.backup_records()
        root=store.last_checkpoint_metrics['root_hash']
        store._conn.execute('DELETE FROM checkpoint_nodes WHERE hash=?',(root,))
        tracked=[]
        real_connect=sqlite3.connect
        def tracking_connect(*args,**kwargs):
            connection=real_connect(*args,**kwargs)
            tracked.append(connection)
            return connection
        def open_states():
            states=[]
            for connection in tracked:
                try:
                    connection.execute('SELECT 1');states.append(False)
                except sqlite3.ProgrammingError:
                    states.append(True)
            return states
        promotions=[]
        cleanups=[]
        real_replace=Path.replace
        real_unlink=Path.unlink
        def tracking_replace(path,target):
            promotions.append(path)
            return real_replace(path,target)
        def tracking_unlink(path,*args,**kwargs):
            if path.suffix=='.tmp' and tracked:
                cleanups.append(tuple(open_states()))
            return real_unlink(path,*args,**kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(store_module.sqlite3,'connect',tracking_connect)
            patch.setattr(Path,'replace',tracking_replace)
            patch.setattr(Path,'unlink',tracking_unlink)
            with pytest.raises(StateIntegrityError):
                store.create_verified_backup(tmp_path/'backups')
        assert tracked
        assert cleanups and all(all(states) for states in cleanups),cleanups
        assert all(open_states())
        assert promotions==[]
        assert not list((tmp_path/'backups').glob('*.tmp'))
        assert store.backup_records()==records
        assert first.is_file() and second.is_file()


def test_format_validation_and_v2_not_modified(tmp_path):
    path=tmp_path/'v2.db'
    with owned(path,'full_v2') as store:
        store.save_snapshot('x',kind='work_unit',cursor={},state_envelope=encode_state({'value':1}))
        store._conn.execute("DELETE FROM meta WHERE key='checkpoint_format'")
        store.end_owner_session('owner',reason='test')
    before=path.read_bytes()
    with pytest.raises(StateIntegrityError):ContinuationStore(path,create=False,checkpoint_format='chunked_v1')
    assert path.read_bytes()==before
    with ContinuationStore(path,create=False) as store:
        assert store.checkpoint_format=='full_v2'
        with pytest.raises(StateIntegrityError):store.set_manifest({'checkpoint_format':'chunked_v1'})


def test_metadata_selection_only_loads_newest(tmp_path,monkeypatch):
    with owned(tmp_path/'store.db') as store:
        save(store,1,'old');save(store,2,'new')
        original=store.restore_snapshot;called=[]
        def load(name):called.append(name);return original(name)
        monkeypatch.setattr(store,'restore_snapshot',load)
        controller=ContinuationController(store,lineage_id='lineage',engine_root=tmp_path)
        assert controller.has_snapshot() and called == []
        assert controller._latest_boundary_snapshot()['snapshot_id']=='new'
        assert called==['new']


def test_real_processor_matches_reference_at_every_boundary(tmp_path):
    from test_continuation_execution import _plan,base
    from simulation_engine.llm.prepared_transport import StaticPreparedTransport
    from simulation_engine.runtime.simulation_engine_v1_active_dev import processor
    plan=_plan();plan['run_config']['checkpoint_format']='chunked_v1'
    with owned(tmp_path/'store.db') as store:
        controller=ContinuationController(store,lineage_id='lineage',engine_root=Path(__file__).parents[1]/'simulation_engine',
                                          backup_per_barrier=False)
        engine=processor(plan,llm=base(StaticPreparedTransport()),artifact_repo_root=tmp_path/'output',continuation=controller)
        original=controller._save_boundary;verified=[]
        def boundary(name,**kwargs):
            original(name,**kwargs)
            assert store.snapshot(name)['state']==export_processor_state(engine)
            verified.append(name)
        controller._save_boundary=boundary
        assert engine.run()['status']=='success'
        assert len(verified)>=8


def test_populated_world_matches_full_export_at_every_boundary(tmp_path,monkeypatch):
    import continuation_process_fixture as fixture
    monkeypatch.setenv('CHECKPOINT_FIXTURE_FORMAT','chunked_v1')
    monkeypatch.setenv('CHECKPOINT_FIXTURE_PATHWAYS','1')
    # The subprocess fixture replaces this method when installing its offline
    # vector encoder. Register its original here so pytest restores it too.
    monkeypatch.setattr(fixture.processor,'_materialize_elements',fixture.processor._materialize_elements)
    initialize=fixture.processor.__init__
    def with_graph(self,plan,*args,**kwargs):
        plan['network']={'signaling_payload_batch':[{
            'layer_id':1,'task_type':'ADD','element_id':'earlier','element_type':'Agent',
            'element_connections':[{'element_id':317,'element_type':'Agent','narrative':'peer'}]}]}
        initialize(self,plan,*args,**kwargs)
    monkeypatch.setattr(fixture.processor,'__init__',with_graph)
    boundary=ContinuationController._save_boundary;verified=[]
    def oracle(self,name,**kwargs):
        boundary(self,name,**kwargs)
        assert self.store.snapshot(name)['state']==export_processor_state(self._processor)
        verified.append(name)
    monkeypatch.setattr(ContinuationController,'_save_boundary',oracle)
    fixture.run(tmp_path,'plain')
    state=decode_state(json.loads((tmp_path/'state.json').read_text()))
    assert len(verified)>=8
    assert {actor['element_id'][1] for actor in state['elements']}=={'earlier',317}
    assert set(state['abm']['agent_positions'])=={'earlier',317}
    assert sum(len(layer['graph']['edges']) for layer in state['network']['layers'])==1
    for actor in state['elements']:
        decisions=[event for event in actor['memory']['events'] if event['event_type']=='self_decision']
        assert len(decisions)==1 and decisions[0]['status']['state']=='completed'
        items=decisions[0]['content']['items']
        assert [item['task_id'] for item in items]==['T1','T2','T3','T4']
        assert all(item['answer']['key']=='YES' for item in items)
        indexes=actor['retrieval_registry']['indexes']
        assert len(indexes)==1 and indexes[0]['embeddings'].shape==(80,4)


@pytest.mark.parametrize('point',['staged','nodes_inserted','root_inserted','committed'])
def test_sigkill_atomic_graph_cursor_and_work_unit(tmp_path,point):
    script=Path(__file__).with_name('checkpoint_graph_process_fixture.py')
    setup=subprocess.run([sys.executable,str(script),str(tmp_path),'setup'],capture_output=True,text=True,timeout=30)
    assert setup.returncode==0,setup.stderr
    crash=subprocess.run([sys.executable,str(script),str(tmp_path),point],capture_output=True,text=True,timeout=30)
    assert crash.returncode==(137 if sys.platform == "win32" else -signal.SIGKILL),crash.stderr
    with ContinuationStore(tmp_path/'store.db',create=False) as store:
        state=decode_state(store.snapshot('unit')['state'])
        expected=2 if point=='committed' else 1
        assert state=={'value':expected,'run_cursor':{'next':expected}}
        assert store.work_unit_committed('second')==(expected==2)


@pytest.mark.parametrize('pathways',[False,True])
def test_real_agent_fresh_process_four_answers(tmp_path,pathways):
    fixture=Path(__file__).with_name('continuation_process_fixture.py')
    env={**os.environ,'CHECKPOINT_FIXTURE_FORMAT':'chunked_v1'}
    if pathways:env['CHECKPOINT_FIXTURE_PATHWAYS']='1'
    def child(root,mode):
        return subprocess.run([sys.executable,str(fixture),str(root),mode],env=env,capture_output=True,text=True,timeout=60)
    plain=tmp_path/'plain';resumed=tmp_path/'resumed'
    first=child(plain,'plain');assert first.returncode==0,first.stderr
    crash=child(resumed,'kill_before_fourth');assert crash.returncode==73,crash.stderr
    continued=child(resumed,'continue');assert continued.returncode==0,continued.stderr
    assert (plain/'calls.jsonl').read_text()==(resumed/'calls.jsonl').read_text()
    a=decode_state(json.loads((plain/'state.json').read_text()))
    b=decode_state(json.loads((resumed/'state.json').read_text()))
    for key in ('elements','abm','network','reflection'):
        assert encode_state(a[key])==encode_state(b[key])


@pytest.mark.parametrize('scenario',['delivery','conditional'])
def test_chunked_delivery_and_conditional_group_sigkill(tmp_path,scenario):
    from test_continuation_execution import test_real_docking_and_pending_children_survive_sigkill
    prior=os.environ.get('CHECKPOINT_FIXTURE_FORMAT')
    os.environ['CHECKPOINT_FIXTURE_FORMAT']='chunked_v1'
    try:test_real_docking_and_pending_children_survive_sigkill(tmp_path,scenario)
    finally:
        if prior is None:os.environ.pop('CHECKPOINT_FIXTURE_FORMAT',None)
        else:os.environ['CHECKPOINT_FIXTURE_FORMAT']=prior


def test_chunked_hermes_raw_response_sigkill(tmp_path,monkeypatch):
    from test_continuation_execution import test_hermes_raw_response_survives_sigkill_before_parse
    monkeypatch.setenv('CHECKPOINT_FIXTURE_FORMAT','chunked_v1')
    test_hermes_raw_response_survives_sigkill_before_parse(tmp_path)


def test_content_observation_never_invokes_custom_pickle_reducer(tmp_path):
    class Dangerous:
        def __reduce__(self):raise AssertionError('Custom reducer was invoked')
    with owned(tmp_path/'store.db') as store:
        with pytest.raises(StateIntegrityError):save(store,{'nested':Dangerous()})


def test_restart_preserves_format_but_creates_new_lineage(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from simulation_engine.headless import api
    monkeypatch.setenv('SIMULATION_CONTINUATION_STORE_ROOT',str(tmp_path/'durable'))
    monkeypatch.setattr(api,'launch_simulation_worker',lambda **kw:SimpleNamespace(pid=99999999))
    plan={'elements':[],'abm':{},'network':{},'run_config':{
        'run_id':'restart-chunked','continuation_enabled':True,'checkpoint_format':'chunked_v1'}}
    first=api.start_simulation_run(tmp_path/'runtime',tmp_path,'project',plan)
    old=api.SimulationRunStore(api._run_dir(tmp_path/'runtime','project',first))
    old.update_state(status='cancelled',phase='cancelled')
    second=api.retry_simulation_run(tmp_path/'runtime',tmp_path,'project',first)
    new=api.SimulationRunStore(api._run_dir(tmp_path/'runtime','project',second))
    a=old.read_input()['continuation'];b=new.read_input()['continuation']
    assert a['lineage_id']!=b['lineage_id']
    assert new.read_input()['step_0_plan']['run_config']['checkpoint_format']=='chunked_v1'
    with ContinuationStore(b['store_path'],create=False) as store:
        assert store.checkpoint_format=='chunked_v1'


def _start_without_launch(tmp_path,monkeypatch,**run_config):
    from types import SimpleNamespace
    from simulation_engine.headless import api
    monkeypatch.setenv('SIMULATION_CONTINUATION_STORE_ROOT',str(tmp_path/'durable'))
    monkeypatch.setattr(api,'launch_simulation_worker',lambda **kw:SimpleNamespace(pid=99999999))
    plan={'elements':[],'abm':{},'network':{},'run_config':{
        'run_id':'default-format','continuation_enabled':True,**run_config}}
    attempt=api.start_simulation_run(tmp_path/'runtime',tmp_path,'project',plan)
    return api,attempt,api.SimulationRunStore(api._run_dir(tmp_path/'runtime','project',attempt))


def test_new_run_defaults_to_chunked_v2_and_retry_keeps_it(tmp_path,monkeypatch):
    api,first,old=_start_without_launch(tmp_path,monkeypatch)
    payload=old.read_input()
    assert payload['step_0_plan']['run_config']['checkpoint_format']=='chunked_v2'
    with ContinuationStore(payload['continuation']['store_path'],create=False) as store:
        assert store.checkpoint_format=='chunked_v2' and store.embeddings is not None
    old.update_state(status='cancelled',phase='cancelled')
    second=api.retry_simulation_run(tmp_path/'runtime',tmp_path,'project',first)
    new=api.SimulationRunStore(api._run_dir(tmp_path/'runtime','project',second)).read_input()
    assert new['step_0_plan']['run_config']['checkpoint_format']=='chunked_v2'
    with ContinuationStore(new['continuation']['store_path'],create=False) as store:
        assert store.checkpoint_format=='chunked_v2'


@pytest.mark.parametrize('fmt',['full_v2','chunked_v1'])
def test_explicit_format_overrides_new_run_default(tmp_path,monkeypatch,fmt):
    _,_,store=_start_without_launch(tmp_path,monkeypatch,checkpoint_format=fmt)
    payload=store.read_input()
    assert payload['step_0_plan']['run_config']['checkpoint_format']==fmt
    with ContinuationStore(payload['continuation']['store_path'],create=False) as reopened:
        assert reopened.checkpoint_format==fmt


def test_retry_of_plan_without_recorded_format_stays_full_v2(tmp_path,monkeypatch):
    api,first,old=_start_without_launch(tmp_path,monkeypatch,checkpoint_format='full_v2')
    old.update_state(status='cancelled',phase='cancelled')
    read_input=api.SimulationRunStore.read_input
    def predates_field(self,*args,**kwargs):
        payload=read_input(self,*args,**kwargs)
        payload['step_0_plan']['run_config'].pop('checkpoint_format',None)
        return payload
    monkeypatch.setattr(api.SimulationRunStore,'read_input',predates_field)
    second=api.retry_simulation_run(tmp_path/'runtime',tmp_path,'project',first)
    new=api.SimulationRunStore(api._run_dir(tmp_path/'runtime','project',second)).read_input()
    with ContinuationStore(new['continuation']['store_path'],create=False) as store:
        assert store.checkpoint_format=='full_v2'


def test_detached_worker_with_default_format_runs_chunked_v2(tmp_path,monkeypatch):
    import continuation_offline_worker as worker
    from test_continuation_execution import test_detached_worker_pause_continue_and_publish
    plan=worker.plan
    def default_plan(*args,**kwargs):
        value=plan(*args,**kwargs)
        value['run_config'].pop('checkpoint_format')
        return value
    monkeypatch.setattr(worker,'plan',default_plan)
    test_detached_worker_pause_continue_and_publish(monkeypatch,tmp_path)
    stores=list((tmp_path/'durable').rglob('continuation.db'))
    assert stores
    for path in stores:
        with ContinuationStore(path,create=False) as store:
            assert store.checkpoint_format=='chunked_v2'


def test_frozen_format_manifest_mismatch_refuses_open(tmp_path):
    path=tmp_path/'store.db'
    with owned(path) as store:
        store._conn.execute("UPDATE manifest SET value='\"full_v2\"' WHERE key='checkpoint_format'")
    with pytest.raises(StateIntegrityError):ContinuationStore(path,create=False)


def test_chunked_detached_worker_pause_continue(monkeypatch,tmp_path):
    from test_continuation_execution import test_detached_worker_pause_continue_and_publish
    monkeypatch.setenv('CHECKPOINT_FIXTURE_FORMAT','chunked_v1')
    test_detached_worker_pause_continue_and_publish(monkeypatch,tmp_path)


def test_chunked_embedding_outage_and_exact_vector_reuse(monkeypatch,tmp_path):
    import test_continuation_review_regressions as regressions
    def session(path,name='owner'):
        store=ContinuationStore(path,checkpoint_format='chunked_v1')
        store.initialize_lineage('lineage','continuation-test')
        store.begin_owner_session({'session_id':name});store.bind_epoch(store.epoch())
        return store
    monkeypatch.setattr(regressions,'owned',session)
    regressions.test_openrouter_embedding_503_suspends_and_resumes_exact_saved_vector(monkeypatch,tmp_path)


def test_chunked_restore_reestablishes_dp_backup_before_next_dp(tmp_path):
    from test_continuation_execution import _plan,base
    from simulation_engine.continuation.provider import ProviderSuspension
    from simulation_engine.llm.prepared_transport import StaticPreparedTransport
    from simulation_engine.runtime.simulation_engine_v1_active_dev import processor
    plan=_plan();plan['run_config']['checkpoint_format']='chunked_v1'
    path=tmp_path/'store.db';engine_root=Path(__file__).parents[1]/'simulation_engine'
    with owned(path) as store:
        controller=ContinuationController(store,lineage_id='lineage',engine_root=engine_root,backup_per_barrier=False)
        engine=processor(plan,llm=base(StaticPreparedTransport()),artifact_repo_root=tmp_path/'out',continuation=controller)
        def pause_after_barrier(point):
            if point=='committed' and store.latest_snapshots()[-1]['snapshot_id']=='dp_barrier:1':
                raise ProviderSuspension('paused')
        store._checkpoint_test_hook=pause_after_barrier
        with pytest.raises(ProviderSuspension):engine.run()
        assert not store.backup_records()
        store.end_owner_session('owner',reason='paused')
    with ContinuationStore(path,create=False) as store:
        store.begin_owner_session({'session_id':'resumed'});store.bind_epoch(store.epoch())
        controller=ContinuationController(store,lineage_id='lineage',engine_root=engine_root)
        engine=processor(plan,llm=base(StaticPreparedTransport()),artifact_repo_root=tmp_path/'out',continuation=controller)
        original=engine._apply_dp_hooks
        def hooks(dp,*args,**kwargs):
            assert store.backup_records(),'DP work started before restoring the backup barrier'
            return original(dp,*args,**kwargs)
        engine._apply_dp_hooks=hooks
        assert engine.run()['status']=='success'


@pytest.mark.parametrize('item',[np.ma.array([1.,2.],mask=[False,True]),np.ma.masked])
def test_object_array_keeps_inner_masked_scientific_values(tmp_path,item):
    value=np.empty(1,dtype=object);value[0]=item
    with owned(tmp_path/'store.db') as store:save(store,value)


def test_outer_object_mask_only_normalizes_its_own_positions(tmp_path):
    values=np.empty(2,dtype=object)
    values[0]=np.ma.array([1.,2.],mask=[False,True]);values[1]='hidden'
    value=np.ma.array(values,mask=[False,True])
    with owned(tmp_path/'store.db') as store:save(store,value)


def test_custom_ndarray_subclass_refused_without_stale_commit(tmp_path):
    class CustomArray(np.ndarray):pass
    value=np.arange(3).view(CustomArray)
    with owned(tmp_path/'store.db') as store:
        with pytest.raises(StateIntegrityError):save(store,value)
        assert not store.latest_snapshots()
