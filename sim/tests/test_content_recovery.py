"""Offline semantic recovery, identity, replay and API handoff regression tests."""
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from simulation_engine.continuation.content_recovery import ContentStage, grant_content_repair
from simulation_engine.continuation.ledger import InvocationLedger, InvocationScope, invocation_scope
from simulation_engine.continuation.provider import NeedsAttentionError, ProviderSuspension, StateIntegrityError
from simulation_engine.continuation.store import ContinuationStore
from simulation_engine.llm.prepared_transport import DispatchResult, StaticPreparedTransport
from simulation_engine.sub_agents.agent_decomposition import Agent_decomposition


SCOPE = InvocationScope(3, 1, 3, 'citizens', 'agent', 'agent-8')


def owned(path, owner):
    store = ContinuationStore(path)
    store.initialize_lineage('lineage', 'test-run')
    store.begin_owner_session({'session_id': owner})
    store.bind_epoch(store.epoch())
    return store


def wrapped(store, transport, role='decomposition'):
    return InvocationLedger(store, lineage_id=store.lineage_id).wrap(role, lambda p: None, transport)


def response(content):
    return {'choices': [{'message': {'content': json.dumps(content)}}]}


INVALID = {'decomposition': {'tier_1': [{'domain': 'favourite colour',
              'role': 'context', 'queries': []}], 'tier_2': []}}
VALID = {'decomposition': {'tier_1': [{'domain': 'has an emergency contacts list',
              'role': 'context', 'queries': []}], 'tier_2': []}}


def decomposition(llm, task='T1', retries=3):
    # Run the real generation loop and validator without loading a retriever.
    worker = Agent_decomposition.__new__(Agent_decomposition)
    worker.llm, worker.retry_count, worker.modern = llm, retries, True
    worker.profile = {'has an emergency contacts list': 'Yes'}
    worker.current_task = {'task_id': task, 'instruction': 'Would you evacuate early?'}
    worker.read_contract = lambda: ('Frozen task ' + task, 'Exact supplied names only')
    return worker.generate_decomposition()


def fail(store, transport):
    with invocation_scope(SCOPE), pytest.raises(NeedsAttentionError) as caught:
        decomposition(wrapped(store, transport))
    return caught.value.detail


def test_exhausted_generation_gets_fresh_bounded_repair_and_replays_valid_result(tmp_path):
    path = tmp_path/'db'
    transport = StaticPreparedTransport(default_response=response(INVALID))
    with owned(path, 'first') as store:
        detail = fail(store, transport)
        assert len(transport.dispatched) == 3
        assert [r['payload']['status'] for r in store.control_records('content_validation')] == ['invalid']*3
        # Transport parsing succeeded; semantic validation explicitly did not.
        assert all(store.stage_row(r['payload']['invocation_id'])['status'] == 'accepted'
                   for r in store.control_records('content_validation'))
        store.end_owner_session('first', reason='needs_attention')
    with ContinuationStore(path) as admin:
        assert grant_content_repair(admin, detail, actor='continue')
        assert not grant_content_repair(admin, detail, actor='double-click')
    transport.default_response = response(VALID)
    with owned(path, 'second') as store:
        with invocation_scope(SCOPE):
            assert decomposition(wrapped(store, transport))['attempts'] == 1
        assert len(transport.dispatched) == 4
        assert 'favourite colour' in transport.dispatched[-1].decode()
        assert b'Correction required' in transport.dispatched[-1]
        store.end_owner_session('second', reason='pause')
    with owned(path, 'third') as store:
        with invocation_scope(SCOPE):
            decomposition(wrapped(store, transport))
        assert len(transport.dispatched) == 4


def test_fresh_invalid_outputs_exhaust_again_and_next_grant_is_new_episode(tmp_path):
    transport = StaticPreparedTransport(default_response=response(INVALID))
    with owned(tmp_path/'db', 'first') as store:
        first = fail(store, transport)
        assert grant_content_repair(store, first, actor='continue')
        second = fail(store, transport)
        assert len(transport.dispatched) == 6
        assert second['episode'] == 1 and second['failure_id'] != first['failure_id']
        assert grant_content_repair(store, second, actor='next-continue')
        assert not grant_content_repair(store, first, actor='stale-double-click')


def test_pause_mid_repair_reuses_same_requests_and_allowance(tmp_path):
    path=tmp_path/'db'
    transport=StaticPreparedTransport(default_response=response(INVALID))
    with owned(path, 'first') as store:
        detail=fail(store, transport)
        grant_content_repair(store, detail, actor='continue')
        llm=wrapped(store, transport)
        with invocation_scope(SCOPE):
            stage=ContentStage(llm, 'agent_decomposition', 'T1',
                               {'prompt':'Frozen task T1','system_message':'Exact supplied names only'})
            stage.call({'prompt':'first recovery call','system_message':'system'})
            stage.reject(ValueError('invalid domain'))
        store.end_owner_session('first',reason='paused')
    with owned(path, 'second') as store:
        llm=wrapped(store, transport)
        with invocation_scope(SCOPE):
            stage=ContentStage(llm,'agent_decomposition','T1',
                               {'prompt':'Frozen task T1','system_message':'Exact supplied names only'})
            stage.call({'prompt':'first recovery call','system_message':'system'})
            stage.reject(ValueError('invalid domain'))
        assert len(transport.dispatched)==4
        assert stage.episode==1 and len(store.control_records('content_repair_grant'))==1


def test_task_identity_is_independent_of_sibling_repairs_and_base_context_stays_frozen(tmp_path):
    transport=StaticPreparedTransport(default_response=response(INVALID))
    with owned(tmp_path/'db','first') as store:
        detail=fail(store,transport)
        transport.default_response=response(VALID)
        llm=wrapped(store,transport)
        with invocation_scope(SCOPE): decomposition(llm,'T2')
        grants_before=len(transport.dispatched)
        grant_content_repair(store,detail,actor='continue')
        with invocation_scope(SCOPE):
            decomposition(wrapped(store,transport),'T1')
            decomposition(wrapped(store,transport),'T2')
            with pytest.raises(StateIntegrityError):
                ContentStage(llm,'agent_decomposition','T1',{'prompt':'changed'})
        assert len(transport.dispatched)==grants_before+1


@pytest.mark.parametrize('stage,role,key',[
    ('agent_task_planner','task_planner','plan'),
    ('agent_responder','responder','T1'),
    ('agent_tool_planner','tool_planner','global_tools'),
    ('agent_tool_execution','tool_execution','TP1'),
    ('agent_summary','summary',{'from_decision_point':1,'to_decision_point':2}),
    ('generator_planner','planner','planner'),
    ('generator_responder','responder','responder'),
    ('generator_tool_builder:1','tool','GT1')])
def test_each_role_has_semantic_validation_provenance(tmp_path,stage,role,key):
    transport=StaticPreparedTransport(default_response=response({'valid':True}))
    with owned(tmp_path/'db','first') as store, invocation_scope(SCOPE):
        recovery=ContentStage(wrapped(store,transport,role),stage,key,{'prompt':'same input'})
        value=recovery.call({'prompt':'same input'})
        recovery.accept(json.loads(value))
        record=store.control_records('content_validation')[-1]['payload']
        assert record['status']=='valid' and record['task_key']==key
        assert record['request_id'] and record['validator']==stage+':semantic.v1'


def test_double_continue_creates_one_content_grant(monkeypatch,tmp_path):
    from simulation_engine.headless import api
    monkeypatch.setenv('SIMULATION_CONTINUATION_STORE_ROOT',str(tmp_path/'durable'))
    launched=[]
    def launch(**kwargs):
        launched.append(kwargs)
        return SimpleNamespace(pid=99999999)
    monkeypatch.setattr(api,'launch_simulation_worker',launch)
    attempt=api.start_simulation_run(tmp_path/'runtime',tmp_path,'project',{
        'elements':[],'abm':{},'network':{},'run_config':{'run_id':'test-run','continuation_enabled':True}})
    run=api.SimulationRunStore(api._run_dir(tmp_path/'runtime','project',attempt))
    payload=run.read_input()
    with ContinuationStore(payload['continuation']['store_path']) as store:
        store.begin_owner_session({'session_id':'fixture'})
        store.bind_epoch(store.epoch())
        detail=fail(store,StaticPreparedTransport(default_response=response(INVALID)))
        store.end_owner_session('fixture',reason='needs_attention')
    run.update_state(status='needs_attention',phase='needs_attention',
        error={'category':'content_repair','detail':detail,'message':'invalid content'})
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(api.continue_simulation_run,tmp_path/'runtime',tmp_path,'project',attempt)
              for _ in range(2)]
        results=[job.result() for job in jobs]
    assert results[0]==results[1] and len(launched)==2
    with ContinuationStore(payload['continuation']['store_path']) as store:
        assert len(store.control_records('content_repair_grant'))==1


def test_unknown_content_failure_cannot_be_silently_granted(tmp_path):
    with owned(tmp_path/'db','first') as store:
        with pytest.raises(StateIntegrityError):
            grant_content_repair(store,{'stage':'agent_decomposition'},actor='continue')


def test_grant_survives_launch_failure_without_duplicate_allowance(monkeypatch,tmp_path):
    from simulation_engine.headless import api
    monkeypatch.setenv('SIMULATION_CONTINUATION_STORE_ROOT',str(tmp_path/'durable'))
    monkeypatch.setattr(api,'launch_simulation_worker',lambda **k:SimpleNamespace(pid=99999999))
    attempt=api.start_simulation_run(tmp_path/'runtime',tmp_path,'project',{
        'elements':[],'abm':{},'network':{},'run_config':{'run_id':'test-run','continuation_enabled':True}})
    run=api.SimulationRunStore(api._run_dir(tmp_path/'runtime','project',attempt))
    payload=run.read_input()
    with ContinuationStore(payload['continuation']['store_path']) as store:
        store.begin_owner_session({'session_id':'fixture'})
        store.bind_epoch(store.epoch())
        detail=fail(store,StaticPreparedTransport(default_response=response(INVALID)))
        store.end_owner_session('fixture',reason='needs_attention')
    run.update_state(status='needs_attention',phase='needs_attention',
        error={'category':'content_repair','detail':detail,'message':'invalid content'})
    create=api._create_attempt
    def crash(*a,**k):
        raise RuntimeError('simulated crash after grant')
    monkeypatch.setattr(api,'_create_attempt',crash)
    with pytest.raises(RuntimeError,match='simulated crash'):
        api.continue_simulation_run(tmp_path/'runtime',tmp_path,'project',attempt)
    monkeypatch.setattr(api,'_create_attempt',create)
    api.continue_simulation_run(tmp_path/'runtime',tmp_path,'project',attempt)
    with ContinuationStore(payload['continuation']['store_path']) as store:
        assert len(store.control_records('content_repair_grant'))==1


def test_real_generator_stage_recovers_with_same_activation_context(monkeypatch,tmp_path):
    from simulation_engine.sub_agents.generator_main import Generator,_DECISION_REPAIR_POLICY
    import simulation_engine.sub_agents.generator_main as module
    monkeypatch.setattr(module,'DEFAULT_RETRY_INITIAL_DELAY',0)
    transport=StaticPreparedTransport(default_response=response({'bad':True}))
    with owned(tmp_path/'db','first') as store:
        gen=Generator.__new__(Generator)
        gen.internal_memory_stream={'stage_attempts':{}};gen.local_repairs=[]
        gen._stage_llm=lambda stage:wrapped(store,transport,'planner')
        def validate(value):
            if set(value)!={'decision'}:raise ValueError('decision envelope required')
            return value
        arguments=dict(stage='decision',contract={'system_message':'system','prompt':'{{task}}'},
                       context={'activation_context':{'decision_point':3}},validator=validate,
                       repair_policy=_DECISION_REPAIR_POLICY)
        with invocation_scope(SCOPE),pytest.raises(NeedsAttentionError) as failure:
            gen._call_stage(**arguments)
        grant_content_repair(store,failure.value.detail,actor='continue')
        transport.default_response=response({'decision':'stay'})
        with invocation_scope(SCOPE):assert gen._call_stage(**arguments)=={'decision':'stay'}
        assert len(transport.dispatched)==4
        assert b'previous_error' in transport.dispatched[-1]


def test_provider_pause_does_not_turn_into_content_failure(tmp_path):
    transport=StaticPreparedTransport(default_response=response(INVALID))
    with owned(tmp_path/'db','first') as store:
        def suspend(*a,**k):raise ProviderSuspension('paused')
        transport.dispatch=suspend
        with invocation_scope(SCOPE),pytest.raises(ProviderSuspension):
            decomposition(wrapped(store,transport))
        assert not store.control_records('content_validation')
        assert not store.control_records('content_exhausted')


def test_tool_planner_schema_failure_recovers_without_changing_exit_or_sharing(tmp_path):
    from copy import deepcopy
    from simulation_engine.sub_agents.agent_tool_planner import Agent_tool_planner, temporary_exit_instruction
    bad={'tool_plan':{'plan_title':'Early evacuation without sharing','dispositions':[
        {'source_task_id':t,'decision':'no_action','reason':'Sharing declined.','group_id':None,'rule_id':'exit_1'}
        for t in ['T1','T2']], 'groups':[], 'tasks':[
        {'kind':'temporary_exit','tool_task_id':'TP1','group_id':None,'source_task_id':None,
         'receiver_id':'temporary_exit','rule_id':'exit_1',
         'instruction':temporary_exit_instruction('exit_1')[:-1]+' .'}],
        'no_action_reason':'Sharing declined.','termination_decision':{
            'decision':'continue','reason':'Disabled.','tool_task_id':None},
        'temporary_exit_decision':{'decision':'temporary_exit','reason':'Early evacuation selected.',
                                  'tool_task_id':'TP1','rule_id':'exit_1'}}}
    good=deepcopy(bad)
    for d in good['tool_plan']['dispositions']:d.pop('rule_id')
    good['tool_plan']['tasks'][0]['instruction']=temporary_exit_instruction('exit_1')
    transport=StaticPreparedTransport(default_response=response(bad))
    with owned(tmp_path/'db','first') as store:
        worker=Agent_tool_planner.__new__(Agent_tool_planner)
        worker.completed_task_ids=['T1','T2'];worker.parent_task_ids=['T1','T2']
        worker._completed_task_id_set={'T1','T2'};worker.max_tool_tasks=50
        worker._visible_receiver_keys=set();worker.self_termination={'enabled':False,'condition':None}
        worker.temporary_exit={'enabled':True,'current_color':'yellow','rules':[
            {'rule_id':'exit_1','exit_colors':['yellow'],'return_colors':['blue'],
             'condition':'EVACUATE_EARLY selected.'}]}
        worker.retry_count=3;worker.read_contract=lambda:('Frozen tool plan context','system')
        worker.llm=wrapped(store,transport,'tool_planner')
        with invocation_scope(SCOPE),pytest.raises(NeedsAttentionError) as failure:worker.generate_plan()
        assert failure.value.detail['stage']=='agent_tool_planner'
        grant_content_repair(store,failure.value.detail,actor='continue')
        transport.default_response=response(good);worker.llm=wrapped(store,transport,'tool_planner')
        with invocation_scope(SCOPE):result=worker.generate_plan()
        assert len(transport.dispatched)==4
        assert all(d['decision']=='no_action' for d in result['dispositions'])
        assert result['tasks'][0]['kind']=='temporary_exit'
        assert result['temporary_exit_decision']['rule_id']=='exit_1'


class RawBodyTransport(StaticPreparedTransport):
    body=b'<html>gateway</html>'
    def dispatch(self,prepared):
        if self.body is None:return super().dispatch(prepared)
        self.dispatched.append(prepared.payload_bytes)
        return DispatchResult(data={},raw_bytes=self.body)


def test_non_json_response_is_registered_once_across_replays(tmp_path):
    path=tmp_path/'db'
    transport=RawBodyTransport()
    with owned(path,'first') as store:
        detail=fail(store,transport)
        rows=store._conn.execute("SELECT invocation_id,status,updated_at FROM stages").fetchall()
        before=[tuple(row) for row in rows]
        assert {row[1] for row in before}=={'invalid_response'} and len(before)==3
        store.end_owner_session('first',reason='needs_attention')
    with owned(path,'second') as store:
        assert fail(store,transport)==detail
        rows=store._conn.execute("SELECT invocation_id,status,updated_at FROM stages").fetchall()
        assert [tuple(row) for row in rows]==before
        assert len(transport.dispatched)==3
        assert len(store.control_records('content_validation'))==3
        assert len(store.control_records('content_exhausted'))==1
        assert grant_content_repair(store,detail,actor='continue')
        transport.body,transport.default_response=None,response(VALID)
        with invocation_scope(SCOPE):
            assert decomposition(wrapped(store,transport))['attempts']==1
        assert len(transport.dispatched)==4


def test_crash_after_exhaustion_replays_same_failure_without_model_calls(tmp_path,monkeypatch):
    path=tmp_path/'db'
    transport=StaticPreparedTransport(default_response=response(INVALID))
    with owned(path,'first') as store:
        detail=fail(store,transport)
        store.end_owner_session('first',reason='crash_before_handoff')
    # Earlier wording is frozen into the retry prompts; the last attempt's is not,
    # and rewording it must not cost the failure its grant.
    original,calls=Agent_decomposition.parse_response,[]
    def reworded(self,raw):
        calls.append(raw)
        if len(calls)==3:raise ValueError('same verdict, different wording')
        return original(self,raw)
    monkeypatch.setattr(Agent_decomposition,'parse_response',reworded)
    with owned(path,'second') as store:
        replayed=fail(store,transport)
        assert replayed==detail and len(transport.dispatched)==3
        assert grant_content_repair(store,replayed,actor='continue')


def test_replay_reaching_a_different_verdict_stays_stopped(tmp_path,monkeypatch):
    path=tmp_path/'db'
    transport=StaticPreparedTransport(default_response=response(INVALID))
    with owned(path,'first') as store:
        fail(store,transport)
        store.end_owner_session('first',reason='needs_attention')
    monkeypatch.setattr(Agent_decomposition,'parse_response',lambda self,raw:VALID['decomposition'])
    with owned(path,'second') as store:
        with invocation_scope(SCOPE),pytest.raises(StateIntegrityError):
            decomposition(wrapped(store,transport))


def test_repair_after_a_long_gap_has_a_full_retry_allowance(tmp_path,monkeypatch):
    from datetime import datetime,timedelta,timezone
    import simulation_engine.continuation.ledger as ledger
    path=tmp_path/'db'
    transport=StaticPreparedTransport(default_response=response(INVALID))
    with owned(path,'first') as store:
        detail=fail(store,transport)
        store.end_owner_session('first',reason='needs_attention')
    with ContinuationStore(path) as admin:
        grant_content_repair(admin,detail,actor='continue')
    later=datetime.now(timezone.utc)+timedelta(days=2)
    monkeypatch.setattr(ledger,'utc_now_iso',lambda:later.isoformat().replace('+00:00','Z'))
    transport.default_response=response(VALID)
    with owned(path,'second') as store,invocation_scope(SCOPE):
        assert decomposition(wrapped(store,transport))['attempts']==1
    assert len(transport.dispatched)==4


def embedding_owned(path,owner):
    store=ContinuationStore(path,checkpoint_format='chunked_v2')
    store.initialize_lineage('lineage','test-run')
    store.begin_owner_session({'session_id':owner})
    store.bind_epoch(store.epoch())
    return store


def test_exhausted_embedding_is_repaired_by_a_grant_and_then_replays(tmp_path,monkeypatch):
    from simulation_engine.continuation.embedding import EmbeddingTransport,durable_encode
    from simulation_engine.sub_agents.pathway_retrieval import PathwayRetrievalSettings
    settings=PathwayRetrievalSettings(embedding_provider='local',model_name='offline').normalized()
    path,encoder=tmp_path/'db',SimpleNamespace(calls=0,valid=False)
    def dispatch(self,prepared):
        encoder.calls+=1
        rows=len(prepared.payload['input'])+(0 if encoder.valid else 1)
        return DispatchResult({'data':[{'index':i,'embedding':[1.0]*8} for i in range(rows)]})
    monkeypatch.setattr(EmbeddingTransport,'dispatch',dispatch)
    with embedding_owned(path,'first') as store:
        ledger=InvocationLedger(store,lineage_id=store.lineage_id)
        with pytest.raises(NeedsAttentionError) as failure:
            durable_encode(ledger,encoder,['a','b'],settings)
        assert failure.value.category=='content_repair' and encoder.calls==3
        store.end_owner_session('first',reason='needs_attention')
    with ContinuationStore(path,checkpoint_format='chunked_v2') as admin:
        assert grant_content_repair(admin,failure.value.detail,actor='continue')
    encoder.valid=True
    with embedding_owned(path,'second') as store:
        ledger=InvocationLedger(store,lineage_id=store.lineage_id)
        assert durable_encode(ledger,encoder,['a','b'],settings).shape==(2,8)
        assert encoder.calls==4
        store.end_owner_session('second',reason='pause')
    with embedding_owned(path,'third') as store:
        ledger=InvocationLedger(store,lineage_id=store.lineage_id)
        durable_encode(ledger,encoder,['a','b'],settings)
        assert encoder.calls==4


def summary_worker(llm):
    from simulation_engine.sub_agents.agent_summary import Agent_summary
    class Worker(Agent_summary):
        def __init__(self):self.llm,self.retry_count=llm,3
        def _validate_input(self,payload):return dict(payload)
        def read_contract(self,context):return 'Frozen summary input','system'
        @staticmethod
        def _normalize(raw,context):return json.loads(raw)
    return Worker()


def test_summary_rejected_by_memory_is_retried_not_replayed(tmp_path):
    payload={'range':{'from_decision_point':1,'to_decision_point':2}}
    def reduces(candidate):
        if candidate.get('memory_summary')!='short':raise ValueError('summary_did_not_reduce_context')
    transport=StaticPreparedTransport(default_response=response({'memory_summary':'long'}))
    with owned(tmp_path/'db','first') as store:
        worker=summary_worker(wrapped(store,transport,'summary'))
        with invocation_scope(SCOPE),pytest.raises(NeedsAttentionError) as failure:
            worker.summarize(payload,reduces)
        assert failure.value.category=='content_repair' and len(transport.dispatched)==3
        assert grant_content_repair(store,failure.value.detail,actor='continue')
        transport.default_response=response({'memory_summary':'short'})
        worker=summary_worker(wrapped(store,transport,'summary'))
        with invocation_scope(SCOPE):
            assert worker.summarize(payload,reduces)=={'memory_summary':'short'}
        assert len(transport.dispatched)==4
        assert b'summary_did_not_reduce_context' in transport.dispatched[-1]


def test_memory_hands_its_reduction_check_to_the_summary_stage(monkeypatch):
    from simulation_engine.sub_agents.agent_memory import AgentMemoryError,Memory
    from simulation_engine.sub_agents.agent_summary import Agent_summary
    class Recording(Agent_summary):
        def __init__(self):self.rejected=None
        def __call__(self,payload,acceptance_check=None):
            with pytest.raises(AgentMemoryError,match='summary_did_not_reduce_context') as caught:
                acceptance_check({'memory_summary':payload})
            self.rejected=caught.value
            raise ValueError('fixture stops after inspecting the check')
    summarizer=Recording()
    monkeypatch.setattr(Memory,'_summary_output_tokens',lambda self,semantic:10**9)
    memory=Memory(element_id=24,profile={'role':'resident'},tokens_limit=70,summarize=True,
                  summarizer=summarizer)
    memory.append_inbound(source_id=12,source_type='Agent',source_agent_type='citizen',
                          narrative='Flood warning',decision_point=1,tick=1,
                          content=[{'message':'My street is flooded. I cannot reach the clinic.',
                                    'severity':'high'}])
    memory.append_outbound_delivery(target_id=7,delivered=False,reason='receiver_not_found',
        content=[{'message':'Please arrange assistance at the southern crossing.'}],
        decision_context_id='ctx_dp1_tick1_'+'a'*32,source_task_id='T1',tool_task_id='TP1',
        decision_point=1,tick=1)
    memory.finalize_decision_point(decision_point=1,final_abm_snapshot=None)
    assert summarizer.rejected is not None


def attention_attempt(monkeypatch,tmp_path,error):
    from simulation_engine.headless import api
    monkeypatch.setenv('SIMULATION_CONTINUATION_STORE_ROOT',str(tmp_path/'durable'))
    monkeypatch.setattr(api,'launch_simulation_worker',lambda **k:SimpleNamespace(pid=99999999))
    attempt=api.start_simulation_run(tmp_path/'runtime',tmp_path,'project',{
        'elements':[],'abm':{},'network':{},'run_config':{'run_id':'test-run','continuation_enabled':True}})
    run=api.SimulationRunStore(api._run_dir(tmp_path/'runtime','project',attempt))
    run.update_state(status='needs_attention',phase='needs_attention',error=error)
    return api,attempt,run.read_input()['continuation']['store_path']


def test_unrecoverable_content_failure_is_a_reportable_refusal(monkeypatch,tmp_path):
    api,attempt,_=attention_attempt(monkeypatch,tmp_path,
        {'category':'content_repair','detail':{},'message':'no identity'})
    with pytest.raises(RuntimeError,match='Continue refused: .*Content failure lacks'):
        api.continue_simulation_run(tmp_path/'runtime',tmp_path,'project',attempt)


@pytest.mark.parametrize('category',['auth_error','credit_error','config_error','provider_error'])
def test_provider_stops_continue_without_a_content_grant(monkeypatch,tmp_path,category):
    api,attempt,store_path=attention_attempt(monkeypatch,tmp_path,
        {'category':category,'detail':{},'message':'operator action needed'})
    assert api.continue_simulation_run(tmp_path/'runtime',tmp_path,'project',attempt)!=attempt
    with ContinuationStore(store_path) as store:
        assert not store.control_records('content_repair_grant')
