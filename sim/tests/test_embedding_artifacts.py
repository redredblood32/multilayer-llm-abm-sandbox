"""Independent binary identity, atomicity, replay and recovery guarantees."""
import gc
import hashlib
import json
import sqlite3
import weakref
from pathlib import Path

import numpy as np
import pytest

from simulation_engine.continuation.embedding_artifacts import freeze, CHUNK_BYTES, REF_KIND
from simulation_engine.continuation.embedding import durable_encode, EmbeddingTransport
from simulation_engine.continuation.ledger import InvocationLedger
from simulation_engine.continuation.store import ContinuationStore, StaleEpochError
from simulation_engine.continuation.provider import StateIntegrityError
from simulation_engine.sub_agents.pathway_retrieval import PathwayRetrievalSettings, PathwayRetrievalRegistry, _PathwayIndex, _cosine_similarity


def owned(path):
    store = ContinuationStore(path, checkpoint_format='chunked_v2')
    store.initialize_lineage('binary-lineage', 'binary-test')
    store.begin_owner_session({'session_id':'owner'})
    store.bind_epoch(store.epoch())
    return store


def settings():
    return PathwayRetrievalSettings(embedding_provider='local', model_name='offline').normalized()


def contract():
    return {'parser_version':'embedding_parser.v1','settings_fingerprint':settings().embedding_fingerprint()}


def accept(store, value, name='one'):
    return store.record_embedding_stage(invocation_id=name, request_id=name+'#r0', matrix=value, contract=contract())


def descriptor(store, name='one'):
    return store.stage_row(name)['accepted_return']


@pytest.mark.parametrize('shape', [(0,0),(1,1),(4,4096),(5,4096),(279,4096),(280,4096)])
def test_bitwise_roundtrip_and_immutable_backing(tmp_path, shape):
    original = np.random.default_rng(7).normal(size=shape).astype(np.float32)
    if original.size: original.flat[0] = -0.0
    with owned(tmp_path/'s.db') as store:
        result = accept(store, original)
        assert result.tobytes() == original.tobytes()
        ref = descriptor(store)
        assert json.dumps(ref).count('artifact_id') == 1
        del result
        result = store.embeddings.resolve(ref, fresh=True)
        assert result.tobytes() == original.tobytes()
        for view in (result, result.view(), result.reshape(-1)):
            with pytest.raises(ValueError): view.setflags(write=True)
        if result.size:
            with pytest.raises(ValueError): result.flat[0] = 1
        rows = store._conn.execute('SELECT length(payload) FROM embedding_artifact_chunks').fetchall()
        assert all(0 < row[0] <= CHUNK_BYTES for row in rows)
        assert sum(row[0] for row in rows) == original.nbytes


def test_noncontiguous_endian_signed_zero_and_dedup(tmp_path):
    value = np.arange(50,dtype=np.float32).reshape(5,10)[:,::2]
    value[0,0] = -0.0
    with owned(tmp_path/'s.db') as store:
        first = accept(store,value)
        second = accept(store,value.astype('>f4'), 'two')
        assert first is second
        assert first.tobytes() == value.tobytes(order='C')
        assert store._conn.execute('SELECT COUNT(*) FROM embedding_artifacts').fetchone()[0] == 1
        assert _cosine_similarity(first,first).tobytes() == _cosine_similarity(value,value).tobytes()
        ref=weakref.ref(first)
        del first,second
        gc.collect()
        assert ref() is None and len(store.embeddings.pool) == 0


@pytest.mark.parametrize('value',[np.ones((2,2),dtype=np.float64), np.ones(2,dtype=np.float32),
    np.ones((0,2),dtype=np.float32), np.array([[np.inf]],dtype=np.float32), np.array([[np.nan]],dtype=np.float32)])
def test_reject_invalid_arrays(value):
    with pytest.raises(StateIntegrityError): freeze(value)


@pytest.mark.parametrize('point',['embedding_artifact_inserted','embedding_stage_inserted'])
def test_stage_and_artifact_rollback_together(tmp_path,point):
    with owned(tmp_path/'s.db') as store:
        old_revision=store.world_revision(); old_seq=store.commit_sequence()
        def crash(where):
            if where == point: raise RuntimeError('fault')
        store._checkpoint_test_hook=crash
        with pytest.raises(RuntimeError): accept(store,np.ones((10,4096),np.float32))
        assert store.stage_row('one') is None
        assert store._conn.execute('SELECT COUNT(*) FROM embedding_artifacts').fetchone()[0] == 0
        assert store._conn.execute('SELECT COUNT(*) FROM embedding_artifact_chunks').fetchone()[0] == 0
        assert store.world_revision()==old_revision and store.commit_sequence()==old_seq
        assert not store.embeddings.pool


@pytest.mark.parametrize('corrupt', ['payload','missing','extra','shape','hash','ordinal','stage_digest','stage_fk','provenance'])
def test_corruption_fails_closed(tmp_path,corrupt):
    with owned(tmp_path/'s.db') as store:
        result=accept(store,np.ones((5,4096),np.float32)); ref=descriptor(store)
        conn=store._conn
        if corrupt=='payload': conn.execute("UPDATE embedding_artifact_chunks SET payload=zeroblob(byte_length) WHERE ordinal=0")
        if corrupt=='missing': conn.execute('DELETE FROM embedding_artifact_chunks WHERE ordinal=0')
        if corrupt=='extra': conn.execute('INSERT INTO embedding_artifact_chunks SELECT artifact_id,99,payload,byte_length,chunk_sha256 FROM embedding_artifact_chunks WHERE ordinal=0')
        if corrupt=='shape': conn.execute('UPDATE embedding_artifacts SET rows=5000000000000000')
        if corrupt=='hash': conn.execute("UPDATE embedding_artifacts SET payload_sha256=?",('0'*64,))
        if corrupt=='ordinal': conn.execute('UPDATE embedding_artifact_chunks SET ordinal=ordinal+10')
        if corrupt=='stage_digest': conn.execute("UPDATE stages SET accepted_return='{}'")
        if corrupt=='stage_fk':
            conn.execute('PRAGMA ignore_check_constraints=ON')
            conn.execute('UPDATE stages SET embedding_artifact_id=NULL')
        if corrupt=='provenance': conn.execute("UPDATE stages SET validation=json_set(validation,'$.embedding_contract.parser_version','wrong')")
        with pytest.raises(StateIntegrityError):
            row=store.stage_row('one');store.embeddings.resolve(row['accepted_return'],fresh=True)
        with pytest.raises(StateIntegrityError): store.create_verified_backup(tmp_path/'backup')
        assert not list((tmp_path/'backup').glob('*.db'))


def test_accepted_stage_immutable_and_owner_fenced(tmp_path):
    path=tmp_path/'s.db'
    with owned(path) as store:
        result=accept(store,np.ones((2,2),np.float32))
        assert accept(store,result) is result
        with pytest.raises(StateIntegrityError): accept(store,np.zeros((2,2),np.float32))
        with pytest.raises(StateIntegrityError): store.record_stage(invocation_id='one',request_id='one#r0',status='invalid_response',accepted_return=None)
        with ContinuationStore(path,create=False) as other:
            other.clear_owner_session(evidence={'reason':'dead'})
            other.begin_owner_session({'session_id':'new'})
            with pytest.raises(StaleEpochError): accept(store,np.ones((2,2),np.float32),'new')
        assert store.stage_row('new') is None


class Encoder:
    def __init__(self): self.calls=0
    def encode(self,texts,**kwargs):
        self.calls+=1
        return np.arange(len(texts)*8,dtype=np.float32).reshape(len(texts),8)


def test_typed_ledger_accept_replay_raw_only_recovery(tmp_path,monkeypatch):
    encoder=Encoder()
    with owned(tmp_path/'s.db') as store:
        ledger=InvocationLedger(store,lineage_id=store.lineage_id)
        matrix=durable_encode(ledger,encoder,['a','b'],settings())
        assert encoder.calls==1
        def forbidden(*args,**kwargs): raise AssertionError('replay loaded raw body')
        original=store.response_row
        monkeypatch.setattr(store,'response_row',forbidden)
        assert durable_encode(ledger,encoder,['a','b'],settings()) is matrix
        monkeypatch.setattr(store,'response_row',original)
        # Model death after durable raw response, before accepted publication.
        store._conn.execute('DELETE FROM stages')
        again=durable_encode(ledger,encoder,['a','b'],settings())
        assert again.tobytes()==matrix.tobytes() and encoder.calls==1
        assert store._conn.execute('SELECT COUNT(*) FROM transport_attempts').fetchone()[0]==1


def registry(array):
    result=PathwayRetrievalRegistry(encoder_factory=lambda _:Encoder())
    result._indexes={'agent-key':_PathwayIndex('agent-key',tuple({'pid':str(i)} for i in range(len(array))),array,7)}
    result._index_build_count=7
    return result


def save_registry(store,reg,name='unit'):
    value=reg.export_continuation_state(artifacts=store.embeddings)
    store.save_snapshot(name,kind='work_unit',state_payload=registry_payload(value))


def registry_payload(*states):
    return {'elements':[{'retrieval_registry':state} for state in states], 'run_cursor':{'dp':2}}


def reference_registry(ref):
    return {'schema_version':'pathway_retrieval_registry.v2', 'index_build_count':1,
            'encoder_settings':[], 'indexes':[{'index_key':'key', 'entries':(),
            'build_number':1, 'embeddings_ref':ref}]}


def test_snapshot_references_share_and_checkpoint_does_not_reread_payloads(tmp_path):
    with owned(tmp_path/'s.db') as store:
        a=np.ones((280,4096),np.float32)
        reg=registry(a);save_registry(store,reg)
        assert reg._indexes['agent-key'].embeddings.flags.writeable is False
        statements=[];store._conn.set_trace_callback(statements.append)
        save_registry(store,reg)
        store._conn.set_trace_callback(None)
        assert not any('FROM embedding_artifact_chunks' in sql for sql in statements)
        backup=store.create_verified_backup(tmp_path/'backups')
    with ContinuationStore(backup,create=False) as cold:
        snap=cold.snapshot('unit');left=registry(np.empty((0,0),np.float32));right=registry(np.empty((0,0),np.float32))
        state=snap['payload']['elements'][0]['retrieval_registry']
        left.import_continuation_state(state,artifacts=cold.embeddings)
        right.import_continuation_state(state,artifacts=cold.embeddings)
        assert left._indexes['agent-key'].embeddings is right._indexes['agent-key'].embeddings
        assert left._indexes['agent-key'].embeddings.tobytes()==a.tobytes()
        assert left.index_build_count==7


def test_snapshot_upsert_ownership_and_rollback(tmp_path):
    with owned(tmp_path/'s.db') as store:
        first=registry(np.ones((2,4),np.float32));save_registry(store,first)
        original=store.snapshot('unit')['state_sha256']
        owners=lambda: [row[0] for row in store._conn.execute('SELECT artifact_id FROM snapshot_embedding_refs')]
        old=owners()
        def crash(point):
            if point=='root_inserted': raise RuntimeError('disk full')
        store._checkpoint_test_hook=crash
        second=registry(np.zeros((2,4),np.float32))
        with pytest.raises(RuntimeError):save_registry(store,second)
        assert store.snapshot('unit')['state_sha256']==original and owners()==old
        assert not store.embeddings.pending
        store._checkpoint_test_hook=None
        save_registry(store,second)
        assert len(owners())==1 and owners()!=old
        assert store.snapshot('unit')['payload']['run_cursor']=={'dp':2}


def test_new_and_old_format_selection_is_frozen(tmp_path):
    with owned(tmp_path/'s.db'): pass
    with pytest.raises(StateIntegrityError): ContinuationStore(tmp_path/'s.db',checkpoint_format='chunked_v1')
    with ContinuationStore(tmp_path/'s.db',create=False) as store:
        assert store.checkpoint_format=='chunked_v2'
        assert store.meta_get('schema_version')=='simulation_continuation_store.v4'


def test_fresh_process_partial_real_processor_replay(tmp_path,monkeypatch):
    # Existing scientific-state oracle includes RNG, Memory, Reflection, ABM,
    # reports and ordered pathway hits, and compares exact provider dispatches.
    monkeypatch.setenv('CHECKPOINT_FIXTURE_FORMAT','chunked_v2')
    from test_continuation_execution import test_fresh_process_partial_four_answers_match_uninterrupted
    test_fresh_process_partial_four_answers_match_uninterrupted(tmp_path,monkeypatch,True)


@pytest.mark.parametrize('point',['embedding_artifact_inserted','embedding_stage_inserted','embedding_committed','nodes_inserted','root_inserted','committed'])
def test_os_death_publication_boundaries(tmp_path,point):
    import os,subprocess,sys,signal
    code='''
import os,signal,sys,numpy as np
from simulation_engine.continuation.store import ContinuationStore
from simulation_engine.continuation.embedding_artifacts import freeze
with ContinuationStore(sys.argv[1],checkpoint_format='chunked_v2') as s:
 s.initialize_lineage('lineage','test');s.begin_owner_session({'session_id':'child'});s.bind_epoch(s.epoch())
 def kill(p):
  if p==sys.argv[2]: os.kill(os.getpid(),137 if os.name == "nt" else signal.SIGKILL)
 s._checkpoint_test_hook=kill
 a=s.record_embedding_stage(invocation_id='i',request_id='i#r0',matrix=np.ones((5,4096),np.float32),contract={'parser_version':'embedding_parser.v1','settings_fingerprint':'a'*64})
 ref=s.stage_row('i')['accepted_return']
 registry={'schema_version':'pathway_retrieval_registry.v2','indexes':[{'index_key':'k','entries':(),'build_number':1,'embeddings_ref':ref}]}
 s.save_snapshot('unit',kind='work_unit',state_payload={'elements':[{'retrieval_registry':registry}],'run_cursor':{'next':2}},work_unit={'work_unit_id':'wu','dp':1,'tick':1,'step_index':1,'element_type':'agent','element_id':1,'ordinal':1})
'''
    path=tmp_path/'s.db'
    child=subprocess.run([sys.executable,'-c',code,str(path),point],env=os.environ.copy(),capture_output=True,timeout=20)
    assert child.returncode==(137 if sys.platform == "win32" else -signal.SIGKILL),child.stderr
    with ContinuationStore(path,create=False) as store:
        accepted=point not in ('embedding_artifact_inserted','embedding_stage_inserted')
        assert (store.stage_row('i') is not None)==accepted
        assert store._conn.execute('SELECT COUNT(*) FROM embedding_artifacts').fetchone()[0]==int(accepted)
        assert (store.snapshot('unit') is not None)==(point=='committed')
        assert store.work_unit_committed('wu')==(point=='committed')


def test_conflicting_descriptors_across_graph_leaves_never_commit(tmp_path):
    with owned(tmp_path/'s.db') as store:
        matrix=accept(store,np.ones((2,4),np.float32));ref=descriptor(store)
        bad=dict(ref,shape=[4,2]);revision=store.world_revision()
        with pytest.raises(StateIntegrityError):
            store.save_snapshot('bad',kind='work_unit',state_payload=registry_payload(reference_registry(bad),reference_registry(ref)),
                work_unit={'work_unit_id':'bad','dp':1,'tick':1,'step_index':1,'element_type':'agent','element_id':1,'ordinal':1})
        assert store.snapshot('bad') is None and store.world_revision()==revision
        assert not store.work_unit_committed('bad')


def test_allocation_failure_is_integrity_stop_not_provider_repair(tmp_path,monkeypatch):
    import simulation_engine.continuation.embedding_artifacts as artifacts
    with owned(tmp_path/'s.db') as store:
        matrix=accept(store,np.ones((2,4),np.float32));ref=descriptor(store)
        del matrix
        gc.collect()
        def exhausted(*a,**k): raise MemoryError('fixture resource limit')
        monkeypatch.setattr(artifacts,'bytearray',exhausted,raising=False)
        with pytest.raises(StateIntegrityError,match='resource limit'):
            store.embeddings.resolve(ref,fresh=True)


@pytest.mark.parametrize('kind',['embedding_matrix_ref.v1','unknown'])
def test_text_api_cannot_return_typed_or_unknown_result(tmp_path,kind):
    from simulation_engine.continuation.ledger import InvocationScope,invocation_scope
    with owned(tmp_path/'s.db') as store:
        transport=EmbeddingTransport(Encoder(),settings(),binary=True)
        transport.result_kind=kind;ledger=InvocationLedger(store,lineage_id=store.lineage_id)
        with pytest.raises(StateIntegrityError):ledger.wrap('responder',lambda _:None,transport)
        with invocation_scope(InvocationScope(1,1,1,'test','agent',1)),pytest.raises(StateIntegrityError):
            ledger._execute(role='responder',transport=transport,prompt='{}',system_message='',request_kwargs={},on_text_delta=None)
        assert store._conn.execute('SELECT COUNT(*) FROM invocations').fetchone()[0]==0
        assert store._conn.execute('SELECT COUNT(*) FROM requests').fetchone()[0]==0


def test_binary_store_rejects_legacy_embedding_transport_and_invalid_contract(tmp_path):
    with owned(tmp_path/'s.db') as store:
        ledger=InvocationLedger(store,lineage_id=store.lineage_id)
        with pytest.raises(StateIntegrityError):
            ledger._execute(role='embedding',transport=EmbeddingTransport(Encoder(),settings()),prompt='{}',system_message='',request_kwargs={},on_text_delta=None)
        with pytest.raises(StateIntegrityError):
            store.record_embedding_stage(invocation_id='bad',request_id='bad#r0',matrix=np.ones((2,4),np.float32),contract={})
        assert store.stage_row('bad') is None


def test_identical_unregistered_registries_share_first_capture(tmp_path):
    with owned(tmp_path/'s.db') as store:
        left=registry(np.ones((2,4),np.float32));right=registry(np.ones((2,4),np.float32))
        payload=registry_payload(left.export_continuation_state(artifacts=store.embeddings),
                                 right.export_continuation_state(artifacts=store.embeddings))
        store.save_snapshot('unit',kind='work_unit',state_payload=payload)
        assert left._indexes['agent-key'].embeddings is right._indexes['agent-key'].embeddings
        assert store._conn.execute('SELECT COUNT(*) FROM embedding_artifacts').fetchone()[0]==1


def test_export_descriptor_mutation_cannot_publish_invalid_artifact(tmp_path):
    with owned(tmp_path/'s.db') as store:
        reg=registry(np.ones((2,4),np.float32))
        state=reg.export_continuation_state(artifacts=store.embeddings)
        state['indexes'][0]['embeddings_ref']['shape'][:]=[4,2]
        with pytest.raises(StateIntegrityError):
            store.save_snapshot('bad',kind='work_unit',state_payload=registry_payload(state))
        assert store.snapshot('bad') is None
        assert store._conn.execute('SELECT COUNT(*) FROM embedding_artifacts').fetchone()[0]==0


@pytest.mark.parametrize('change',['shape','dtype'])
def test_live_array_metadata_mutation_is_detected(tmp_path,change):
    with owned(tmp_path/'s.db') as store:
        value=accept(store,np.ones((2,4),np.float32));ref=descriptor(store)
        if change=='shape':value.shape=(4,2)
        else:value.dtype=np.float64
        with pytest.raises(StateIntegrityError):store.embeddings.resolve(ref)
        with pytest.raises(StateIntegrityError):store.embeddings.capture(value)


def test_fresh_verification_preserves_existing_live_buffer(tmp_path):
    with owned(tmp_path/'s.db') as store:
        array=accept(store,np.ones((5,4096),np.float32));ref=descriptor(store)
        assert store.embeddings.resolve(ref,fresh=True) is array
        store.save_snapshot('unit',kind='work_unit',state_payload=registry_payload(reference_registry(ref)))
        assert store.snapshot('unit')['embedding_arrays'][ref['artifact_id']] is array
        store._conn.execute('UPDATE embedding_artifact_chunks SET payload=zeroblob(byte_length) WHERE ordinal=0')
        with pytest.raises(StateIntegrityError):store.embeddings.resolve(ref,fresh=True)


def test_retrieval_ties_query_batching_and_diagnostics_match_legacy(tmp_path):
    from dataclasses import asdict
    from simulation_engine.sub_agents.pathway_retrieval import PathwayRetriever,RetrievalQuery
    class TiesEncoder:
        def encode(self,texts,**kwargs):
            values=np.ones((len(texts),8),np.float32)
            if not texts[0].startswith('Question'):
                values[1::2,0]=np.nextafter(np.float32(1),np.float32(2))
            return values
    pathways=[{'kind':'edge','source_var':'x','target_var':'y','reasoning':f'mechanism {i}'} for i in range(40)]
    queries=[RetrievalQuery(f'Q{i+1}',('x',),f'Question {i}') for i in range(33)]
    observed=[]
    for fmt in ('full_v2','chunked_v2'):
        with ContinuationStore(tmp_path/(fmt+'.db'),checkpoint_format=fmt) as store:
            store.initialize_lineage('same','run');store.begin_owner_session({'session_id':'s'});store.bind_epoch(store.epoch())
            reg=PathwayRetrievalRegistry(encoder_factory=lambda _:TiesEncoder())
            reg.continuation_ledger=InvocationLedger(store,lineage_id='same')
            retriever=PathwayRetriever(reg,settings())
            args=dict(run_identity='run',agent_id='a',pathways=pathways,queries=queries,
                      allow_full_pathspace_fallback=False,per_query_limit=6,total_pathway_limit=8)
            first=retriever.retrieve(**args);second=retriever.retrieve(**args)
            assert [hit.pid for hit in first.hits[:6]]==[2,4,6,8,10,12]
            assert len({hit.similarity for hit in first.hits[:6]})==1
            assert second.index_cache_hit and second.index_build_count==1
            assert store._conn.execute('SELECT COUNT(*) FROM requests').fetchone()[0]==3
            observed.append((asdict(first),asdict(second)))
    assert observed[0]==observed[1]
