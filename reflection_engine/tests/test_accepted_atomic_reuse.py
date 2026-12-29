"""Opt-in derived executions retain only source-verified accepted atomic work."""
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from reflection_engine.Reflection_engine_main import reflection_measurement as core,dataset_measurement
from reflection_engine.Reflection_engine_main.headless_worker.api import ReflectionHeadlessAPI
from reflection_engine.Reflection_engine_main.headless_worker.process_manager import LivenessResult
from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import default_reflection_llm_configuration
from reflection_engine.Reflection_engine_main.processing.answer_signal_processing import _atomic_item_input_sha256
from reflection_engine.Reflection_engine_main.llm_agents.agent_atomic_labeler import AtomicSignalLabeler,validate_atomic_response
from reflection_engine.Reflection_engine_main.reflection_execution_store import ReflectionExecutionIncompatible,ReflectionExecutionBusy
from reflection_engine.tests.test_reflection_execution_resume import _payload,_atomic_batch,_highlevel
from reflection_engine.tests.semantic_embedding_test_support import distinct_label_embeddings


def fixture(tmp_path,monkeypatch):
    payload=_payload();source=tmp_path/'source.json';source.write_text(json.dumps(payload))
    ref=import_local_file(source,tmp_path/'imports').to_dict()
    api=ReflectionHeadlessAPI(base_dir=tmp_path/'reflection',repo_root=Path(__file__).resolve().parents[2])
    config=default_reflection_llm_configuration()
    api.execution_store.start(run_id='donor',uploaded_file_name='source.json',uploaded_file_hash=ref['raw_sha256'],
        source_uploaded_json=ref,execution_json=ref,llm_configuration=config,progress_context={},progress_snapshot={})
    checkpoint=api.execution_store.checkpoint_session('donor')
    prepared=core._prepare_measurement_inputs(payload)
    items=[(unit,step) for unit in prepared.context.answer_units for step in unit.chain_steps]
    for unit,step in items[:2]:
        text=AtomicSignalLabeler._context(unit,step)['segment_text']
        atom={'text':text,'source_start':0,'source_end':len(text),'local_label':'durable signal',
              'semantic_label':'mixed','atomic_note':'Durable test signal.','confidence':'high'}
        checkpoint.save_work('atomic_items',step.chain_step_id,_atomic_item_input_sha256(unit,step),{'atoms':[atom],'attempts':[{'ok':True,'attempt_index':1,'atomic_batch_id':'atomic-batch-000001',
                'chain_step_id':step.chain_step_id,'attempt_total':3}]})
    unit,step=items[2]
    checkpoint.save_work('atomic_attempts',step.chain_step_id,_atomic_item_input_sha256(unit,step),
        {'chain_step_id':step.chain_step_id,'unresolved':True,'attempts':[{'ok':False,'attempt_index':i,'error':'bad crop','atomic_batch_id':'atomic-batch-000001','chain_step_id':step.chain_step_id} for i in range(1,4)]})
    api.execution_store.mark_interrupted('donor',error_code='atomic_response_invalid',detail='bounded repair exhausted')
    monkeypatch.setattr('reflection_engine.Reflection_engine_main.headless_worker.api.launch_reflection_worker',lambda **kwargs:SimpleNamespace(pid=os.getpid()))
    monkeypatch.setattr('reflection_engine.Reflection_engine_main.headless_worker.api.reflection_worker_liveness',lambda *a,**k:LivenessResult('alive','verified'))
    return api,ref,config,items


def derive(api,ref,config,**kwargs):
    return api.start_from_import(run_id='derived',dataset_ref=ref,llm_configuration=config,
        progress_context={},progress_snapshot={},accepted_atomic_source_execution_id='donor',**kwargs)


def _interrupt_copy(process_exit, copied):
    from reflection_engine.Reflection_engine_main.reflection_execution_store import ReflectionExecutionCheckpointSession
    save_work = ReflectionExecutionCheckpointSession.save_work
    def interrupt_second_item(session, stage, key, *args, **kwargs):
        if session.run_id == 'derived' and stage == 'atomic_items':
            if copied:
                if process_exit:
                    os._exit(23)  # Skip cleanup to exercise the publication boundary.
                raise OSError(28, 'disk full during seed')
            copied.append(key)
        return save_work(session, stage, key, *args, **kwargs)

    return interrupt_second_item


def _exit_during_seed(root, ref, config):
    # A spawned process needs its own store handles and interruption hook.
    from reflection_engine.Reflection_engine_main.reflection_execution_store import ReflectionExecutionCheckpointSession
    api = ReflectionHeadlessAPI(base_dir=root / 'reflection', repo_root=Path(__file__).resolve().parents[2])
    ReflectionExecutionCheckpointSession.save_work = _interrupt_copy(True, [])
    derive(api, ref, config)


@pytest.mark.parametrize("process_exit", [False, True], ids=["disk-full", "process-exit"])
def test_partial_seed_is_never_published_and_same_id_can_retry(tmp_path, monkeypatch, process_exit):
    from reflection_engine.Reflection_engine_main.reflection_execution_store import ReflectionExecutionCheckpointSession
    from reflection_engine.Reflection_engine_main.accepted_atomic_reuse import assert_unreferenced
    api, ref, config, _ = fixture(tmp_path, monkeypatch)
    store = api.execution_store
    copied = []
    interrupt_second_item = _interrupt_copy(process_exit, copied)
    with monkeypatch.context() as patch:
        patch.setattr(ReflectionExecutionCheckpointSession, 'save_work', interrupt_second_item)
        if process_exit:
            import multiprocessing
            child = multiprocessing.get_context("spawn").Process(target=_exit_during_seed, args=(tmp_path, ref, config))
            child.start()
            child.join(timeout=15)
            try:
                assert child.exitcode == 23
            finally:
                if child.is_alive():
                    child.kill()
                    child.join()
        else:
            with pytest.raises(OSError, match='disk full during seed'):
                derive(api, ref, config)
            assert len(copied) == 1
    assert not store.run_dir('derived').exists()
    assert_unreferenced(store.base_dir, 'donor')
    assert api.registry.latest_attempt('derived') is None
    assert derive(api, ref, config).execution_id == 'derived'
    assert store.load_frozen_input('derived')['frozen']['accepted_atomic_source']['accepted_item_count'] == 2


def test_derived_requests_only_unresolved_items_with_fresh_bounded_attempts(tmp_path,monkeypatch):
    api,ref,config,items=fixture(tmp_path,monkeypatch)
    donor_paths={p:p.read_bytes() for p in api.execution_store.run_dir('donor').rglob('*') if p.is_file()}
    first=derive(api,ref,config)
    assert derive(api,ref,config)==first
    changed=deepcopy(config);changed['signal_decomposition']['request_kwargs']['max_tokens']=8192
    with pytest.raises(ReflectionExecutionIncompatible,match='inputs differ'):
        derive(api,ref,changed)
    seeded=api.execution_store.load_frozen_input('derived')
    marker=seeded['frozen']['accepted_atomic_source']
    assert marker==seeded['record'].progress_context['accepted_atomic_source']
    assert marker['accepted_item_count']==2
    assert marker['donor_recorded_provider_attempt_count']==3
    assert marker['reused_recorded_provider_attempt_count']==1
    assert not (api.execution_store.run_dir('derived')/'measurement_execution/atomic_attempts').exists()
    assert all(path.read_bytes()==body for path,body in donor_paths.items())
    calls={}; failed=items[2][1].chain_step_id
    def batch(request):
        result=_atomic_batch(request)
        for row in result['results']:
            key=row['item_id'];calls[key]=calls.get(key,0)+1
            if key==failed and calls[key]<3:row['atoms'][0]['text']='not the source text'
        return result
    original=dataset_measurement.run_dataset_measurement
    def measured(reference,**kwargs):
        kwargs['llm_options']={**kwargs.get('llm_options',{}),'atomic_batch_labeler':batch,
            'hierarchical_llm':_highlevel,'semantic_embedding_callable':distinct_label_embeddings}
        return original(reference,**kwargs)
    monkeypatch.setattr(dataset_measurement,'run_dataset_measurement',measured)
    result=api.execution_runner.execute('derived')
    assert result.measurement['counts']['realised_observation_count']==12
    with dataset_measurement.open_measurement(result.measurement) as reader:
        events=list(reader.iter_rows('processing_event_table'))
    reused=[row for row in events if row.get('source_execution_id')=='donor']
    assert len(reused)==2 and all(row['reused_from_execution_id']=='donor' for row in reused)
    assert core._atomic_attempt_facts(events)['submitted']==15
    # Actual total physical requests also includes donor failures that were not
    # copied into this execution's accepted processing events.
    assert marker['donor_recorded_provider_attempt_count'] + 14 == 17
    assert 'atomic_reuse_accounting' not in result.measurement  # Report-only adapter; frozen producer stays untouched.
    from reflection_engine.Reflection_engine_main.dataset_measurement import build_dataset_cohorts
    from reflection_engine.Reflection_engine_main.dataset_reporting import build_dataset_report
    from reflection_engine.Reflection_engine_main.result_export import build_export_tables
    for scope in result.measurement['agent_types']:
        build_dataset_cohorts(result.measurement,agent_type=scope['agent_type'],
            configuration={'run_id':result.measurement['run_id'],'agent_type':scope['agent_type'],
              'context_controls':dict(core.DEFAULT_CONTEXT_CONTROLS),'controlled_highlevel_ids':[]},
            output_dir=result.run_dir/'dataset_cohorts')
    report=build_dataset_report(result)
    accounting=report.measurement['atomic_reuse_accounting']
    assert accounting['new_recorded_atomic_provider_attempts']==14
    assert accounting['reused_recorded_atomic_provider_attempts']==1
    assert accounting['total_lineage_recorded_atomic_provider_attempts']==17
    assert accounting['accepted_atomic_items_reused']==2
    tables=build_export_tables(record=report,repo_root=tmp_path)
    audit=next(sheet for sheet in tables.workbooks['chart_data.xlsx'] if sheet.name=='Execution audit')
    assert audit.rows==[accounting]
    assert all(step.chain_step_id not in calls for unit,step in items[:2])
    assert calls[failed]==3
    assert set(calls)=={step.chain_step_id for unit,step in items[2:]}
    assert all(n==1 for key,n in calls.items() if key!=failed)
    before=dict(calls)
    assert api.run_store.load_measurement_draft('derived').measurement==result.measurement
    api.execution_store.load_frozen_input('derived')
    assert calls==before
    assert all(path.read_bytes()==body for path,body in donor_paths.items())
    api.registry.attempt_store(first.execution_id,first.attempt_id).finish(status='cancelled',phase='cancelled')
    api.start_from_import(run_id='derived-2',dataset_ref=ref,llm_configuration=config,
        progress_context={},progress_snapshot={},accepted_atomic_source_execution_id='derived')
    chained=api.execution_store.load_frozen_input('derived-2')['frozen']['accepted_atomic_source']
    assert chained['donor_recorded_provider_attempt_count']==15
    assert chained['donor_lineage_recorded_provider_attempt_count']==17
    assert chained['reused_recorded_provider_attempt_count']==15
    receiver=api.execution_store.checkpoint_session('derived-2')
    unit,step=items[0]
    old=receiver.load_work('atomic_items',step.chain_step_id,_atomic_item_input_sha256(unit,step))
    assert old['attempts'][0]['source_execution_id']=='donor'
    assert old['attempts'][0]['reused_from_execution_id']=='derived'
    # Every ancestral unresolved audit remains pinned even through two repairs.
    audit=next((api.execution_store.run_dir('donor')/'measurement_execution/atomic_attempts').glob('*.json'))
    body=json.loads(audit.read_text());body['output']['attempts'][0]['error']='changed ancestor audit';audit.write_text(json.dumps(body))
    with pytest.raises(ReflectionExecutionIncompatible):api.execution_store.load_frozen_input('derived-2')


@pytest.mark.parametrize('change',['model','source','running','policy','atom','checksum'])
def test_reuse_rejects_mismatch_active_ownership_and_corrupt_donor(tmp_path,monkeypatch,change):
    api,ref,config,items=fixture(tmp_path,monkeypatch)
    if change=='model':
        config=deepcopy(config)
        config['signal_decomposition']['request_kwargs']['max_tokens']=8192
    elif change=='source':
        changed=tmp_path/'changed.json';body=_payload();body['run_id']='other-source';changed.write_text(json.dumps(body))
        ref=import_local_file(changed,tmp_path/'other-imports').to_dict()
    elif change=='running':api.execution_store.mark_running('donor')
    elif change=='policy':
        path=api.execution_store._input_path('donor');body=json.loads(path.read_text());body['policy_sha256']='0'*64;path.write_text(json.dumps(body))
    elif change in {'atom','checksum'}:
        checkpoint=api.execution_store.checkpoint_session('donor');unit,step=items[0]
        path=checkpoint._work_path('atomic_items',step.chain_step_id,_atomic_item_input_sha256(unit,step))
        body=json.loads(path.read_text());body['output']['atoms'][0]['text']='tampered'
        if change=='atom':body.pop('output_sha256',None) # Simulates a historical envelope without output checksums.
        path.write_text(json.dumps(body))
    with pytest.raises((ReflectionExecutionIncompatible,ReflectionExecutionBusy)):
        derive(api,ref,config)
    assert not api.execution_store.run_dir('derived').exists()


@pytest.mark.parametrize('target',['manifest','seed','donor','origin'])
def test_derived_load_refuses_changed_manifest_seed_or_origin(tmp_path,monkeypatch,target):
    api,ref,config,items=fixture(tmp_path,monkeypatch);derive(api,ref,config)
    if target=='manifest':
        path=api.execution_store.run_dir('derived')/'measurement_execution/accepted_atomic_source.jsonl'
        with path.open('ab') as stream:stream.write(b'\n')
    elif target=='origin':
        path=api.execution_store._input_path('derived');body=json.loads(path.read_text());body['accepted_atomic_source']['donor_execution_id']='different';path.write_text(json.dumps(body))
    else:
        checkpoint=api.execution_store.checkpoint_session('derived' if target=='seed' else 'donor')
        unit,step=items[0];path=checkpoint._work_path('atomic_items',step.chain_step_id,_atomic_item_input_sha256(unit,step))
        body=json.loads(path.read_text());body['output']['atoms'][0]['local_label']='changed valid label';path.write_text(json.dumps(body))
    with pytest.raises(ReflectionExecutionIncompatible):api.execution_store.load_frozen_input('derived')


def test_derived_refuses_execution_lock_and_self_donor(tmp_path,monkeypatch):
    api,ref,config,items=fixture(tmp_path,monkeypatch)
    with api.execution_store.lease('donor'):
        with pytest.raises(ReflectionExecutionBusy):derive(api,ref,config)
    with pytest.raises(ReflectionExecutionIncompatible):
        api.start_from_import(run_id='donor',dataset_ref=ref,llm_configuration=config,
            progress_context={},progress_snapshot={},accepted_atomic_source_execution_id='donor')


def test_referenced_donor_cannot_resume_launch_or_delete_until_children_removed(tmp_path,monkeypatch):
    api,ref,config,items=fixture(tmp_path,monkeypatch)
    handle=derive(api,ref,config)
    api.registry.attempt_store(handle.execution_id,handle.attempt_id).finish(status='cancelled',phase='cancelled')
    assert api.read_active() is None
    donor=api.execution_store.run_dir('donor')
    unchanged={p:p.read_bytes() for p in donor.rglob('*') if p.is_file()}
    for operation in (lambda:api.continue_execution('donor'),
                      lambda:api.execution_store.mark_running('donor'),
                      lambda:api.execution_store.delete('donor'),
                      lambda:api.run_store.delete_run('donor')):
        with pytest.raises(ReflectionExecutionIncompatible,match='immutable accepted atomic source'):
            operation()
    # The ordinary compatible-input dedup path must also refuse donor launch.
    monkeypatch.setattr(api.execution_runner,'create',lambda **kwargs:api.execution_store.load('donor'))
    with pytest.raises(ReflectionExecutionIncompatible,match='immutable accepted atomic source'):
        api.start(run_id='ordinary-request',uploaded_file_name='source.json',uploaded_file_hash=ref['raw_sha256'],
                  source_uploaded_json=ref,execution_json=ref,llm_configuration=config,progress_context={},progress_snapshot={})
    assert all(path.read_bytes()==body for path,body in unchanged.items())
    api.execution_store.delete('derived')
    # The guard is shared by both deletion interfaces; after the final child
    # goes, the normal saved-artifact validator is reached again.
    reached=[]
    monkeypatch.setattr(api.run_store,'_delete_run_unlocked',lambda run_id:reached.append(run_id))
    api.run_store.delete_run('donor')
    assert reached==['donor']
    resumed=api.continue_execution('donor')
    assert resumed.execution_id=='donor'
    api.registry.attempt_store(resumed.execution_id,resumed.attempt_id).finish(status='cancelled',phase='cancelled')
    api.read_active()
    api.execution_store.delete('donor')
    assert not donor.exists()


def test_donor_with_unverifiable_attempt_is_refused_without_new_execution(tmp_path,monkeypatch):
    api,ref,config,items=fixture(tmp_path,monkeypatch)
    directory=api.registry.attempt_dir('donor','damaged-attempt')
    directory.mkdir(parents=True)
    (directory/'state.json').write_text('{damaged')
    with pytest.raises(ReflectionExecutionIncompatible,match='ownership cannot be verified'):
        derive(api,ref,config)
    assert not api.execution_store.run_dir('derived').exists()
