from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import pytest

from reflection_engine.Reflection_engine_main.imported_dataset import (
    ImportedDatasetRef, import_local_file, open_dataset, MAX_IMPORT_BYTES,
)
from reflection_engine.Reflection_engine_main.v2_contract import normalize_v2_payload
from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import build_fixture


def source(tmp_path,payload=None):
    path=tmp_path/'source.json';path.write_text(json.dumps(payload or build_fixture('smoke')),encoding='utf-8')
    return path


def test_import_pages_immutability_and_normalized_answers(tmp_path):
    payload=build_fixture('smoke'); path=source(tmp_path,payload);before=path.read_bytes();events=[]
    ref=import_local_file(path,tmp_path/'imports',progress_callback=events.append)
    assert ref.source_size==len(before) and path.read_bytes()==before
    assert ref==ImportedDatasetRef.from_dict(ref.to_dict()) and events
    assert events[-1]=={"phase":"publishing","bytes":len(before),"total_bytes":len(before)}
    expected=normalize_v2_payload(payload).answer_units
    with open_dataset(ref) as reader:
        actual=[u for context in reader.iter_normalized_contexts() for u in context.answer_units]
        assert len(actual)==len(expected)==12
        assert [(u.answer_unit_id,u.answer_raw,u.status,u.evidence_chain,u.canonical_y) for u in actual]==[(u.answer_unit_id,u.answer_raw,u.status,u.evidence_chain,u.canonical_y) for u in expected]
        assert sum(1 for _ in reader.iter_records('profile_fact',page_size=1))==60
        assert len(list(reader.iter_decisions()))==4
        assert len(list(reader.iter_tasks()))==12
        with pytest.raises(sqlite3.OperationalError): reader.db.execute('DELETE FROM records')


def test_diagnostic_capture_uses_candidate_and_retains_source(tmp_path):
    payload=build_fixture('smoke')
    wrapper={'schema_version':'simulation_reflection_capture.v2','run_id':payload['run_id'],'contract_revision':payload['contract_revision'],'candidate_reflection_payload':payload,'accepted_envelopes':[{'unused':'audit' * 1000}]}
    ref=import_local_file(source(tmp_path,wrapper),tmp_path/'imports')
    assert ref.source_schema_version=='simulation_reflection_capture.v2'
    assert json.loads(Path(ref.source_path).read_text())==wrapper
    with open_dataset(ref) as reader:
        assert len([u for c in reader.iter_normalized_contexts() for u in c.answer_units])==12


@pytest.mark.parametrize('content',[b'{"schema_version":"reflection_signals.v2","agents":[',b'not-json',b'[]',b'\xff',b'{"schema_version":"unknown"}'])
def test_invalid_import_is_never_published(tmp_path,content):
    path=tmp_path/'broken.json';path.write_bytes(content)
    with pytest.raises(Exception):import_local_file(path,tmp_path/'imports')
    assert not list((tmp_path/'imports').iterdir())


def test_size_limit_boundary_without_large_allocation(tmp_path):
    path=source(tmp_path);length=path.stat().st_size
    assert MAX_IMPORT_BYTES==40*1024**3
    import_local_file(path,tmp_path/'ok',max_bytes=length)
    with pytest.raises(ValueError,match='limit'):import_local_file(path,tmp_path/'bad',max_bytes=length-1)
    assert not (tmp_path/'bad').exists()


def test_changed_source_and_index_fail_verification(tmp_path):
    ref=import_local_file(source(tmp_path),tmp_path/'imports')
    index=Path(ref.index_path)
    with sqlite3.connect(index) as db:db.execute("UPDATE metadata SET value='\"tampered\"' WHERE key='run_id'")
    with pytest.raises(ValueError,match='hash changed'):open_dataset(ref)


def test_duplicate_context_rejected_before_publication(tmp_path):
    payload=build_fixture('smoke');payload['agents'][1]['decisions'][0]['decision_context_id']=payload['agents'][0]['decisions'][0]['decision_context_id']
    with pytest.raises(sqlite3.IntegrityError):import_local_file(source(tmp_path,payload),tmp_path/'imports')
    assert not list((tmp_path/'imports').iterdir())


def test_source_mutation_during_copy_cleans_stage(tmp_path):
    path=source(tmp_path)
    def mutate(event):
        if event['phase']=='copying':path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError,match='changed during import'):
        import_local_file(path,tmp_path/'imports',progress_callback=mutate)
    assert not list((tmp_path/'imports').iterdir())


def test_key_order_does_not_drop_provenance(tmp_path):
    payload=build_fixture('smoke')
    ordered={key:payload[key] for key in ("simulation_context","producer","run_id","contract_revision","agents","schema_version")}
    ref=import_local_file(source(tmp_path,ordered),tmp_path/'imports')
    with open_dataset(ref) as reader:
        assert len(list(reader.iter_records('simulation_tool_call_table')))==len(payload['simulation_context']['simulation_tool_call_table'])
        assert reader.metadata['producer']==payload['producer']


def test_capture_identity_cannot_silently_change(tmp_path):
    payload=build_fixture('smoke')
    wrapper={'schema_version':'simulation_reflection_capture.v2','run_id':'wrong','contract_revision':payload['contract_revision'],'candidate_reflection_payload':payload}
    with pytest.raises(ValueError,match='identities differ'):
        import_local_file(source(tmp_path,wrapper),tmp_path/'imports')
    assert not list((tmp_path/'imports').iterdir())


def test_record_working_bound_is_explicit(tmp_path,monkeypatch):
    from reflection_engine.Reflection_engine_main import imported_dataset
    monkeypatch.setattr(imported_dataset,'MAX_RECORD_WORKING_BYTES',64)
    with pytest.raises(ValueError,match='working size'):
        import_local_file(source(tmp_path),tmp_path/'imports')
    assert not list((tmp_path/'imports').iterdir())


def test_disk_failure_preserves_existing_import_and_cleans_stage(tmp_path,monkeypatch):
    from reflection_engine.Reflection_engine_main import imported_dataset
    path=source(tmp_path);root=tmp_path/'imports'
    first=import_local_file(path,root)
    def fail(*args,**kwargs): raise OSError(28,'No space left on device')
    monkeypatch.setattr(imported_dataset,'_index',fail)
    with pytest.raises(OSError):import_local_file(path,root)
    assert [p.name for p in root.iterdir()]==[first.import_id]
    with open_dataset(first) as dataset:assert dataset.counts['task']==12


def test_import_never_reads_entire_source_into_bytes(tmp_path,monkeypatch):
    path=source(tmp_path)
    def refuse(*args,**kwargs):raise AssertionError('Whole-file bytes read')
    monkeypatch.setattr(Path,'read_bytes',refuse)
    ref=import_local_file(path,tmp_path/'imports')
    with open_dataset(ref) as dataset:assert dataset.counts['task']==12


def test_40gib_capacity_boundary_uses_metadata_only():
    from reflection_engine.Reflection_engine_main.imported_dataset import import_capacity_requirements, DISK_RESERVE_BYTES
    assert import_capacity_requirements(40*1024**3)==120*1024**3+DISK_RESERVE_BYTES
    with pytest.raises(ValueError,match='limit'):
        import_capacity_requirements(40*1024**3+1)


def test_disk_preflight_refuses_before_source_copy(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from reflection_engine.Reflection_engine_main import imported_dataset as module
    path=source(tmp_path);root=tmp_path/'imports'
    first=import_local_file(path,root)
    monkeypatch.setattr(module.shutil,'disk_usage',lambda path:SimpleNamespace(free=0))
    with pytest.raises(module.ImportCapacityError,match='Free disk space and retry'):
        import_local_file(path,root)
    assert [entry.name for entry in root.iterdir()]==[first.import_id]


def test_index_growth_capacity_refusal_cleans_partial_import(tmp_path,monkeypatch):
    from reflection_engine.Reflection_engine_main import imported_dataset as module
    path=source(tmp_path);root=tmp_path/'imports'
    checks=[]
    def require(path,required=module.DISK_RESERVE_BYTES):
        checks.append(required)
        if len(checks)==2:raise module.ImportCapacityError(28,'index capacity')
    monkeypatch.setattr(module,'_require_disk_space',require)
    with pytest.raises(module.ImportCapacityError,match='index capacity'):
        import_local_file(path,root)
    assert not list(root.iterdir()) and path.is_file()


@pytest.mark.parametrize("style", ["items", "catalogue", "catalog", "records", "events", "summaries", "keyed", "precedence"])
def test_wrapped_catalogues_retain_all_records_and_order(tmp_path, style):
    payload = build_fixture("smoke")
    expected = deepcopy(payload)
    def wrap(items):
        if style == "keyed":
            return {f"slot.{i}": item for i, item in enumerate(items)}
        if style == "precedence":
            return {"unrelated": {}, "events": [{"unexpected": True}], "items": items}
        return {style: items}

    for agent in payload["agents"]:
        for decision in agent["decisions"]:
            for field in ("memory_view", "memory_events", "surroundings"):
                decision[field] = wrap(decision.get(field, []))
            for task in decision["tasks"]:
                for field in ("profile_facts", "pathways", "answer_ledger"):
                    task[field] = wrap(task.get(field, []))
    ref = import_local_file(source(tmp_path, payload), tmp_path / "imports")
    with open_dataset(ref) as reader:
        decisions = list(reader.iter_decisions())
        for actual, original in zip(decisions, (d for a in expected["agents"] for d in a["decisions"]), strict=True):
            for field in ("memory_view", "memory_events", "surroundings"):
                assert actual[field] == original.get(field, [])
            for task, original_task in zip(actual["tasks"], original["tasks"], strict=True):
                for field in ("profile_facts", "pathways", "answer_ledger"):
                    assert task[field] == original_task.get(field, [])
        assert ref.counts["profile_fact"] == 60
