"""Verify the path-backed upload through durable execution without provider calls."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from reflection_engine.Reflection_engine_main import dataset_measurement
from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file, ImportedDatasetRef
from reflection_engine.tests.test_reflection_execution_resume import _payload, _create_execution, _atomic_batch, _highlevel
from reflection_engine.tests.semantic_embedding_test_support import distinct_label_embeddings


def imported(tmp_path):
    source = tmp_path / 'smoke.json'
    source.write_text(json.dumps(_payload()))
    return import_local_file(source, tmp_path / 'imports')


def test_indexed_upload_freezes_measures_publishes_and_reloads(tmp_path, monkeypatch):
    reference = imported(tmp_path)
    runner, execution, runs, record, configuration = _create_execution(tmp_path / 'reflection', reference.to_dict())
    assert ImportedDatasetRef.from_dict(execution.load_frozen_input(record.run_id)['uploaded']['execution_json']) == reference
    original = dataset_measurement.run_dataset_measurement
    calls = []
    def controlled(ref, **kwargs):
        calls.append(ref)
        kwargs['llm_options'] = {**kwargs.get('llm_options', {}), 'atomic_batch_labeler': _atomic_batch,
            'hierarchical_llm': _highlevel, 'semantic_embedding_callable': distinct_label_embeddings}
        return original(ref, **kwargs)
    monkeypatch.setattr(dataset_measurement, 'run_dataset_measurement', controlled)
    draft = runner.execute(record.run_id)
    assert len(calls) == 1
    assert draft.measurement['schema'] == 'reflection_measurement_dataset.v1'
    assert draft.measurement['counts']['realised_observation_count'] == 12
    assert runs.load_measurement_draft(record.run_id).measurement == draft.measurement
    second = runs.promote_measurement_execution(record.run_id, measurement=draft.measurement)
    assert second.run_id == draft.run_id and second.measurement == draft.measurement
    assert len(calls) == 1
    uploaded = draft.uploaded_content_path
    assert uploaded.stat().st_size < 20000


@pytest.mark.parametrize('field', ['source_path', 'index_path'])
def test_descriptor_continuation_rejects_changed_backing_file(tmp_path, field):
    reference = imported(tmp_path)
    _, execution, _, record, _ = _create_execution(tmp_path / 'reflection', reference.to_dict())
    path = Path(getattr(reference, field))
    with path.open('ab') as stream:
        stream.write(b' ')
    with pytest.raises(ValueError, match='changed'):
        execution.load_frozen_input(record.run_id)


def test_published_measurement_refuses_changed_sql_rows(tmp_path, monkeypatch):
    import sqlite3
    reference = imported(tmp_path)
    runner, _, runs, record, _ = _create_execution(tmp_path / 'reflection', reference.to_dict())
    original = dataset_measurement.run_dataset_measurement
    def controlled(ref, **kwargs):
        kwargs['llm_options'] = {**kwargs.get('llm_options', {}), 'atomic_batch_labeler': _atomic_batch,
            'hierarchical_llm': _highlevel, 'semantic_embedding_callable': distinct_label_embeddings}
        return original(ref, **kwargs)
    monkeypatch.setattr(dataset_measurement, 'run_dataset_measurement', controlled)
    draft = runner.execute(record.run_id)
    with sqlite3.connect(draft.measurement['dataset_path']) as db:
        key, body = db.execute("SELECT item_key,payload FROM rows WHERE kind='observations' LIMIT 1").fetchone()
        value = json.loads(body)
        value['agent_id'] = 'altered-owner'
        db.execute("UPDATE rows SET payload=? WHERE kind='observations' AND item_key=?", (json.dumps(value), key))
    with pytest.raises(ValueError, match='identity|changed|hash|digest|Unsupported'):
        runs.load_measurement_draft(record.run_id)


def test_publication_retry_reuses_indexed_final_result(tmp_path, monkeypatch):
    from reflection_engine.Reflection_engine_main.reflection_failure import ReflectionFailureError
    reference = imported(tmp_path)
    runner, execution, runs, record, _ = _create_execution(tmp_path / 'reflection', reference.to_dict())
    original = dataset_measurement.run_dataset_measurement
    calls = []
    def controlled(ref, **kwargs):
        calls.append(ref)
        kwargs['llm_options'] = {**kwargs.get('llm_options', {}), 'atomic_batch_labeler': _atomic_batch,
            'hierarchical_llm': _highlevel, 'semantic_embedding_callable': distinct_label_embeddings}
        return original(ref, **kwargs)
    monkeypatch.setattr(dataset_measurement, 'run_dataset_measurement', controlled)
    publish = runs.promote_measurement_execution
    monkeypatch.setattr(runs, 'promote_measurement_execution', lambda *a, **k: (_ for _ in ()).throw(OSError('disk offline')))
    with pytest.raises(ReflectionFailureError):
        runner.execute(record.run_id)
    assert execution.load(record.run_id).status == 'interrupted'
    final = execution.checkpoint_session(record.run_id).load_final_measurement()
    monkeypatch.setattr(runs, 'promote_measurement_execution', publish)
    recovered = runner.execute(record.run_id)
    assert recovered.measurement == final and len(calls) == 1
