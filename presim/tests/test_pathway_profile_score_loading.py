"""Durable Qwen reads use committed references, exact ownership and the existing lineage selector."""
from dataclasses import replace

import pytest

from pre_simulation.pathway_builder.checkpoints.models import MemoryPathwayProjectStore
from pre_simulation.pathway_builder.checkpoints.runtime import ArtifactWrite, MemoryPathwayRunRepository
from pre_simulation.pathway_builder.orchestration import execution_runtime as runtime
from test_pathway_compact_adjudicator import audit_fixture


DIGEST = 'e' * 64


def current(index, batch=0, digest=DIGEST, **overrides):
    tag = digest[:16]
    return ArtifactWrite(
        key=f'audit.qwen.p{index}.a{tag}.b{batch}',
        relative_path=f'audit/agent_{index:05d}/qwen_a{tag}_batch_{batch:08d}.json',
        artifact_type='audit_qwen_batch',
        data={'profile_index': index, 'agent_id': f'citizen-{index}', 'batch_index': batch,
              'audit_input_digest': digest, 'scores': [], **overrides},
    )


@pytest.fixture
def project(tmp_path):
    store = MemoryPathwayProjectStore(tmp_path)
    project_id = store.create_project('audit').project_id
    repo = MemoryPathwayRunRepository(store)
    profiles = [{'id': f'citizen-{i}'} for i in range(11)]
    context = runtime.PathwayExecutionContext(None, repo, None, tmp_path)
    phase = 'flat_full_audit_elimination'
    restored = repo.start_run(project_id, frozen_input={'profiles': profiles},
                              controller={'run_phase': phase}, cursor={'run_phase': phase})
    def commit(writes):
        repo.commit(project_id, phase=phase, controller={'run_phase': phase},
                    cursor={'run_phase': phase}, artifact_writes=writes)
        return runtime.restore_pathway_order_controller(context, project_id=project_id)
    return repo, commit, store.run_dir(project_id, restored.checkpoint.run_id)


def entries(c, i):
    return runtime._durable_audit_artifact_entries(c, 'audit_qwen_batch', i)


def test_committed_scores_cached_per_type_and_filtered_by_profile(project, monkeypatch):
    repo, commit, directory = project
    writes = [current(i, b) for i in (0, 1, 10) for b in (10, 0, 1)]
    c = commit(writes)
    (directory / 'audit/agent_00001/unregistered.json').write_text('broken json')
    calls = []
    original = repo.load_artifact_data

    def counted(*args, **kwargs):
        if kwargs.get('expected_type') == 'audit_qwen_batch':
            calls.append(args[2].path)
        return original(*args, **kwargs)

    monkeypatch.setattr(repo, 'load_artifact_data', counted)
    for i in (0, 1, 10, 1):
        selected = entries(c, i)
        assert [key for key, _ in selected] == [current(i, b).key for b in (0, 1, 10)]
        assert [data['batch_index'] for _, data in selected] == [0, 1, 10]
        assert all(data['agent_id'] == f'citizen-{i}' for _, data in selected)
    assert len(entries(c, None)) == len(calls) == len(writes)
    assert set(calls) == {w.relative_path + '.gz' for w in writes}


def active_case():
    settings, raw, scores, manifests, _ = audit_fixture()
    record = current(0, digest=manifests[0]['audit_input_digest'], pair_start=0,
                     pair_end=1, pair_total=1, scores=scores[0], agent_id='1')
    return record, dict(profiles=[{'id': 1}], raw_items_by_profile_index=[raw[0]],
                        algo2_settings=runtime._algo2_settings_to_payload(settings))


@pytest.mark.parametrize('field,value', [
    ('profile_index', 10), ('audit_input_digest', 'a' * 64),
    ('pair_start', 1), ('pair_total', 3), ('pair_end', 2),
])
def test_incompatible_score_never_selected_for_current_profile(project, field, value):
    _, commit, _ = project
    record, params = active_case()
    c = commit([replace(record, data={**record.data, field: value})])
    c.update(params)
    assert runtime._durable_audit_incompatible_profiles(c) == [0]
    assert runtime._durable_qwen_score_payloads(c, 0) == []


def test_cannot_overwrite_artifact_committed_by_another_profile(project):
    _, commit, _ = project
    c = commit([current(10)])
    with pytest.raises(ValueError, match='Cannot overwrite committed artifact'):
        commit([replace(current(1), relative_path=current(10).relative_path)])
    assert entries(c, 10) == [(current(10).key, current(10).data)]


def test_corrupt_file_is_rejected_on_reload(project):
    repo, commit, directory = project
    record = current(1)
    c = commit([current(0), record])
    # Obtain a valid registry snapshot before tampering with its backing file.
    restored = repo.restore(c['durable_project_id'])
    path = directory / (record.relative_path + '.gz')
    content = bytearray(path.read_bytes())
    content[-1] ^= 1
    path.write_bytes(content)
    with pytest.raises((OSError, ValueError, RuntimeError)):
        repo.artifact_data_by_key(restored, record.key)


def test_legacy_score_referencing_another_agents_record_is_rejected(project):
    _, commit, _ = project
    record, params = active_case()
    data = dict(record.data)
    data.pop('audit_input_digest')
    data.pop('agent_id')
    data['scores'] = [dict(data['scores'][0], right_id='citizen-10:d2:i2:r0')]
    legacy = replace(record, key='legacy.p0', relative_path='legacy/batch.json', data=data)
    c = commit([legacy, current(10)])
    c.update(params)
    assert [k for k, _ in entries(c, 0)] == [legacy.key]
    assert [k for k, _ in entries(c, 10)] == [current(10).key]
    assert runtime._durable_audit_incompatible_profiles(c) == [0]
    assert not runtime._durable_qwen_score_payloads(c, 0)


def test_full_fingerprint_and_gap_invalidate_older_validation(project):
    _, commit, _ = project
    active, params = active_case()
    # The shortened key tag alone is insufficient for a match.
    stale = replace(active, key='old.score', relative_path='legacy/stale.json',
                    data={**active.data, 'audit_input_digest': active.data['audit_input_digest'][:16] + 'b'*48})
    c = commit([active, stale])
    c.update(params)
    selected, _ = runtime._active_qwen_batch_entries(c, 0)
    assert [k for k, _ in selected] == [active.key]
    assert c['audit_superseded_artifact_keys'] == [stale.key]
    # Use the actual receipt for the last validated checkpoint, before the gap.
    receipt = c['audit_validated_qwen_lineages_by_profile']
    assert receipt['0']['artifact_keys'] == [active.key]
    gap = current(0, batch=2, digest=active.data['audit_input_digest'], agent_id='1',
                  pair_start=2, pair_end=3, pair_total=3, scores=active.data['scores'])
    updated = commit([gap])
    updated.update(params, audit_validated_qwen_lineages_by_profile=receipt)
    assert runtime._durable_audit_incompatible_profiles(updated) == [0]
    assert updated['audit_qwen_source_by_profile']['0'] == 'incompatible'


def test_new_checkpoint_reloads_changed_score_content(project, monkeypatch):
    repo, commit, _ = project
    active, params = active_case()
    c = commit([active])
    c.update(params)
    assert runtime._durable_audit_incompatible_profiles(c) == []
    calls = []
    original = repo.load_artifact_data

    def counted(*args, **kwargs):
        if kwargs.get('expected_type') == 'audit_qwen_batch':
            calls.append(args[2].path)
        return original(*args, **kwargs)

    monkeypatch.setattr(repo, 'load_artifact_data', counted)
    assert runtime._durable_audit_incompatible_profiles(c) == []
    assert calls == []
    invalid = replace(active, relative_path='recovered/batch.json',
                      data={**active.data, 'scores': []})
    updated = commit([invalid])
    updated.update(params)
    assert runtime._durable_audit_incompatible_profiles(updated) == [0]
    assert calls == ['recovered/batch.json.gz']


@pytest.mark.parametrize('field', ['project_id','run_id','artifact_type'])
def test_checksum_valid_but_wrong_artifact_envelope(project, field):
    import gzip
    import hashlib
    import json
    repo, commit, directory = project
    record = current(0)
    c = commit([record])
    # Use a hash-valid registry snapshot so this exercises the validated payload
    # loader's envelope checks separately from checkpoint recovery.
    from pre_simulation.pathway_builder.checkpoints.models import ArtifactReference
    restored = repo.restore(c['durable_project_id'])
    reference = restored.state['artifacts'][record.key]
    path = directory/reference['path']
    body = json.loads(gzip.decompress(path.read_bytes()))
    body[field] = 'wrong'
    path.write_bytes(gzip.compress(json.dumps(body).encode()))
    reference['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='identity mismatch|type mismatch'):
        repo.load_artifact_data(restored.checkpoint.project_id, restored.checkpoint.run_id,
                                ArtifactReference.from_dict(reference), expected_type='audit_qwen_batch')


@pytest.mark.parametrize('compressed', [False, True])
def test_legacy_logical_json_reference_to_plain_or_migrated_gzip(project, compressed):
    import gzip
    import hashlib
    import json
    from pre_simulation.pathway_builder.checkpoints.models import ArtifactReference

    repo, commit, directory = project
    c = commit([current(0)])
    template = directory/(current(0).relative_path+'.gz')
    body = json.loads(gzip.decompress(template.read_bytes()))
    body.update(artifact_key='audit_qwen_batch.p1', data={
        'profile_index':1, 'batch_index':0, 'pair_start':0, 'pair_end':1, 'pair_total':1,
        'scores':[{'left_id':'citizen-1:d2:i0:r0','right_id':'citizen-1:d2:i1:r0'}]})
    content = json.dumps(body).encode()
    logical = 'audit/audit_qwen_batch_1.json'
    physical = directory/(logical+'.gz' if compressed else logical)
    physical.write_bytes(gzip.compress(content) if compressed else content)
    reference = ArtifactReference(path=logical, sha256=hashlib.sha256(content).hexdigest(),
                                  artifact_type='audit_qwen_batch')
    repo.commit(c['durable_project_id'], phase=c['run_phase'], cursor={'run_phase':c['run_phase']},
                controller={'run_phase':c['run_phase']}, artifact_references={body['artifact_key']:reference})
    hydrated = runtime.restore_pathway_order_controller(c['_execution_context'], project_id=c['durable_project_id'])
    assert entries(hydrated,1) == [(body['artifact_key'],body['data'])]


def test_legacy_batch_cache_reuses_registered_scores_across_profiles(project, monkeypatch):
    repo, commit, _ = project
    writes = [replace(current(i), key=f'legacy.p{i}', relative_path=f'old/batch{i}.json') for i in (0, 1, 10)]
    c = commit(writes)
    decoded = []
    original = repo.load_artifact_data
    def counted(*args, **kwargs):
        if kwargs.get('expected_type') == 'audit_qwen_batch':
            decoded.append(args[2].path)
        return original(*args, **kwargs)
    monkeypatch.setattr(repo, 'load_artifact_data', counted)
    assert entries(c, 0)[0][0] == 'legacy.p0'
    assert len(decoded) == 3
    decoded.clear()
    assert entries(c, 10)[0][0] == 'legacy.p10'
    assert not decoded
