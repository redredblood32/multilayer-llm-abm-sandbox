"""Embedding storage, retry, registry integrity and export regression tests."""
from pathlib import Path

import numpy as np
import pytest

from simulation_engine.continuation.chunks import JsonCopyView, SequenceView
from simulation_engine.continuation.codecs import canonical_json_bytes, encode_value
from simulation_engine.continuation.embedding import durable_encode
from simulation_engine.continuation.ledger import InvocationLedger
from simulation_engine.continuation.provider import StateIntegrityError
from simulation_engine.continuation.store import ContinuationStore
from test_embedding_artifacts import Encoder, accept, descriptor, owned, registry, settings


@pytest.mark.parametrize('error', [MemoryError, ValueError])
@pytest.mark.parametrize('seam', ['prepare', 'chunk_insert'])
def test_storage_failure_never_repairs_provider_and_retry_uses_raw(tmp_path, monkeypatch, error, seam):
    encoder = Encoder()
    with owned(tmp_path/'s.db') as store:
        ledger = InvocationLedger(store, lineage_id=store.lineage_id)
        execute = store._conn.execute
        def fault(sql, parameters=()):
            if 'INSERT INTO embedding_artifact_chunks' in sql:
                raise error('fixture storage failure')
            return execute(sql, parameters)
        def unavailable(*args, **kwargs):
            raise error('fixture storage failure')
        with monkeypatch.context() as patch:
            if seam == 'chunk_insert':
                patch.setattr(store._conn, 'execute', fault)
            else:
                patch.setattr(store.embeddings.pool, 'get', unavailable)
            with pytest.raises(StateIntegrityError, match='fixture storage failure'):
                durable_encode(ledger, encoder, ['a', 'b'], settings())
        assert encoder.calls == 1
        for table in ('stages', 'embedding_artifacts', 'embedding_artifact_chunks'):
            assert store._conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0] == 0
        result = durable_encode(ledger, encoder, ['a', 'b'], settings())
        assert result.tobytes() == np.arange(16, dtype=np.float32).tobytes()
        assert encoder.calls == 1
        assert store._conn.execute('SELECT COUNT(*) FROM requests').fetchone()[0] == 1
        assert store._conn.execute('SELECT repair_count FROM stages').fetchone()[0] == 0


@pytest.mark.parametrize('generator', [False, True])
@pytest.mark.parametrize('large', [False, True])
def test_marker_and_complete_descriptor_outside_registry_are_plain_data(tmp_path, generator, large):
    with owned(tmp_path/'s.db') as store:
        accept(store, np.ones((2,4), np.float32))
        ref = descriptor(store)
        ordinary = {'kind':'embedding_matrix_ref.v1', 'text':'hello'}
        # Even a complete schema-looking registry nested in Memory is data.
        data = {'accepted':dict(ref), 'note':ordinary,
                'retrieval_registry':{'schema_version':'pathway_retrieval_registry.v2',
                                      'indexes':[{'embeddings_ref':ordinary}]}}
        if large:
            data['padding'] = 'x' * 70000
        state = {'elements':[{'memory':JsonCopyView(data, generator=generator)}],
                 'note':ordinary, 'run_cursor':{}}
        store.save_snapshot('unit', kind='work_unit', state_payload=state)
        expected = {'elements':[{'memory':data}], 'note':ordinary, 'run_cursor':{}}
        assert store.snapshot('unit')['payload'] == expected
        assert store.snapshot('unit')['embedding_arrays'] == {}
        assert store._conn.execute('SELECT COUNT(*) FROM snapshot_embedding_refs').fetchone()[0] == 0
        backup = store.create_verified_backup(tmp_path/'backups')
    with ContinuationStore(backup, create=False) as cold:
        assert cold.snapshot('unit')['payload'] == expected


@pytest.mark.parametrize('corruption', ['missing_kind', 'invalid_shape', 'missing_ref', 'json_view'])
def test_real_registry_reference_corruption_rejected_before_commit(tmp_path, corruption):
    with owned(tmp_path/'s.db') as store:
        original = {'run_cursor':{'next':1}}
        store.save_snapshot('unit', kind='work_unit', state_payload=original)
        revision = store.world_revision()
        exported = registry(np.ones((2,4),np.float32)).export_continuation_state(artifacts=store.embeddings)
        row = exported['indexes'][0]
        if corruption == 'missing_kind': del row['embeddings_ref']['kind']
        if corruption == 'invalid_shape': row['embeddings_ref']['shape'] = [2,5]
        if corruption == 'missing_ref': del row['embeddings_ref']
        if corruption == 'json_view': row['embeddings_ref'] = JsonCopyView(row['embeddings_ref'])
        with pytest.raises(StateIntegrityError):
            store.save_snapshot('unit', kind='work_unit', state_payload={
                'elements':[{'retrieval_registry':exported}], 'run_cursor':{'next':2}})
        assert store.snapshot('unit')['payload'] == original
        assert store.world_revision() == revision
        assert not store.embeddings.pending
        assert store._conn.execute('SELECT COUNT(*) FROM embedding_artifacts').fetchone()[0] == 0


def test_streamed_registry_ownership_collected_once_and_cold_verified(tmp_path):
    visits = []
    with owned(tmp_path/'s.db') as store:
        def elements():
            for i in range(2):
                visits.append(i)
                yield {'retrieval_registry':registry(np.ones((2,4),np.float32)).export_continuation_state(artifacts=store.embeddings)}
        store.save_snapshot('unit', kind='work_unit', state_payload={
            'elements':SequenceView(elements, force_items=True), 'run_cursor':{}})
        assert visits == [0,1]
        assert store._conn.execute('SELECT COUNT(*) FROM snapshot_embedding_refs').fetchone()[0] == 1
    with ContinuationStore(tmp_path/'s.db', create=False) as cold:
        snapshot = cold.snapshot('unit')
        assert len(snapshot['embedding_arrays']) == 1
        array = next(iter(snapshot['embedding_arrays'].values()))
        assert array.tobytes() == np.ones((2,4),np.float32).tobytes()
        cold._conn.execute('UPDATE embedding_artifact_chunks SET payload=zeroblob(byte_length)')
        with pytest.raises(StateIntegrityError): cold.snapshot('unit')


def test_legacy_export_matches_actual_baseline_bytes_and_new_order_is_stable(tmp_path):
    reg = registry(np.arange(16,dtype=np.float32).reshape(2,8))
    state = reg.export_continuation_state()
    assert list(state['indexes'][0]) == ['index_key','entries','embeddings','build_number']
    fixture = Path(__file__).parent/'fixtures/legacy_registry_baseline.json'
    assert canonical_json_bytes(encode_value(state)) == fixture.read_bytes()
    with owned(tmp_path/'s.db') as store:
        binary = reg.export_continuation_state(artifacts=store.embeddings)
        assert list(binary['indexes'][0]) == ['index_key','entries','build_number','embeddings_ref']


def test_binary_processor_every_boundary_matches_full_numeric_export_with_backups(tmp_path, monkeypatch):
    import continuation_process_fixture as fixture
    from simulation_engine.continuation.controller import ContinuationController
    from simulation_engine.continuation.codecs import encode_state
    from simulation_engine.continuation.snapshot import export_processor_state
    monkeypatch.setenv('CHECKPOINT_FIXTURE_FORMAT', 'chunked_v2')
    monkeypatch.setenv('CHECKPOINT_FIXTURE_PATHWAYS', '1')
    monkeypatch.setattr(fixture.processor, '_materialize_elements', fixture.processor._materialize_elements)
    initialize = ContinuationController.__init__
    def with_backups(self, *args, **kwargs):
        kwargs['backup_per_barrier'] = True
        initialize(self, *args, **kwargs)
    monkeypatch.setattr(ContinuationController, '__init__', with_backups)
    boundary = ContinuationController._save_boundary
    verified = []
    def oracle(self, name, **kwargs):
        boundary(self, name, **kwargs)
        snap = self.store.snapshot(name)
        numeric = snap['payload']
        numeric['schema_version'] = 'simulation_processor_snapshot.v2'
        for element in numeric['elements']:
            state = element.get('retrieval_registry')
            if state is None: continue
            del state['schema_version']
            state['indexes'] = [
                {'index_key':row['index_key'], 'entries':row['entries'],
                 'embeddings':snap['embedding_arrays'][row['embeddings_ref']['artifact_id']],
                 'build_number':row['build_number']} for row in state['indexes']]
        assert encode_state(numeric) == export_processor_state(self._processor)
        verified.append(bool(snap['embedding_arrays']))
    monkeypatch.setattr(ContinuationController, '_save_boundary', oracle)
    fixture.run(tmp_path, 'plain')
    assert len(verified) >= 8 and sum(verified) >= 6
    with ContinuationStore(tmp_path/'store.db', create=False) as cold:
        assert cold.backup_records()
        for row in cold.latest_snapshots():
            cold.snapshot(row['snapshot_id'])
