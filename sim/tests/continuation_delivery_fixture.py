"""Real Agent -> two Generator deliveries and optional conditional activation."""
from pathlib import Path
import json
import os
import signal
import sys
sys.path.insert(0, str(Path(__file__).parent))
from test_agent_reflection_envelope_v2 import _agent, _roles
from simulation_engine.continuation.controller import ContinuationController
from simulation_engine.continuation.store import ContinuationStore
from simulation_engine.continuation.snapshot import export_processor_state
from simulation_engine.llm.prepared_transport import StaticPreparedTransport, DispatchResult
from simulation_engine.runtime.simulation_engine_v1_active_dev import processor
from simulation_engine.sub_agents.generator_main import Generator

root, mode = Path(sys.argv[1]), sys.argv[2]
root.mkdir(parents=True, exist_ok=True)
conditional = sys.argv[3] == 'conditional'
roles = _roles(1)
roles['tool_planner'] = lambda _: {'tool_plan': {
    'plan_title':'Notify two receivers',
    'dispositions':[{'source_task_id':'T1','decision':'action','reason':'Notify both.','group_id':'G1'}],
    'groups':[{'group_id':'G1','source_task_id':'T1','title':'Notify','objective':'Notify both.',
               'tool_task_ids':['TP1','TP2']}],
    'tasks':[{'kind':'dock','tool_task_id':f'TP{i}','group_id':'G1','source_task_id':'T1',
              'receiver_id':f'g{i}','instruction':'Send notification.'} for i in (1,2)],
    'no_action_reason':None,'termination_decision':{'decision':'continue','reason':'Continue.','tool_task_id':None}}}
def executor(payload):
    prompt = payload['prompt']
    decoder = json.JSONDecoder()
    for index, ch in enumerate(prompt):
        if ch != '{': continue
        try: data, end = decoder.raw_decode(prompt[index:])
        except ValueError: continue
        if isinstance(data, dict) and 'current_tool_task' in data:
            return {'tool':{'receiver_id':data['current_tool_task']['receiver_id'],'content':['Notification']}}
    raise AssertionError('Current tool task missing')
roles['tool_execution'] = executor
roles['decision'] = lambda _: {'decision':{'status':'no_action','objective':None,'reason':'Received notice.'}}
roles['planner'] = roles['decision']
class Transport(StaticPreparedTransport):
    def __init__(self, role): super().__init__(); self.role=role
    def dispatch(self, prepared):
        if mode=='kill' and conditional and self.role=='planner':
            prior=(root/'calls.jsonl').read_text().splitlines() if (root/'calls.jsonl').exists() else []
            if sum(json.loads(row)['role']=='planner' for row in prior)==1:
                os.kill(os.getpid(), 137 if os.name == "nt" else signal.SIGKILL)
        with (root/'calls.jsonl').open('a') as f:
            f.write(json.dumps({'role':self.role,'wire':prepared.payload_bytes.decode()})+'\n'); f.flush(); os.fsync(f.fileno())
        result=roles[self.role]({'prompt':prepared.payload['messages'][1]['content'],
                                'system_message':prepared.payload['messages'][0]['content']})
        return DispatchResult({'choices':[{'message':{'content':json.dumps(result)}}]})
class Controller(ContinuationController):
    def wrap_role(self, role, base): return self.ledger.wrap(role,base,Transport(role))
if mode=='kill' and not conditional:
    landing=Generator.content_landing
    def kill_after_second(self,*a,**kw):
        result=landing(self,*a,**kw)
        if self.id=='g2': os.kill(os.getpid(),137 if os.name == "nt" else signal.SIGKILL)
        return result
    Generator.content_landing=kill_after_second
agent=_agent(1)
plan={'elements':[{'id':'sender','type':'agent','agent_type':'household','profile':{'mobility':'limited'},
                   'agent_prompt_design':agent.agent_prompt_design,'memory_summarize':False,'memory_token_limit':100000},
                  {'id':'g1','type':'generator'},{'id':'g2','type':'generator'}],
      'network':{'signaling_payload_batch':[{'layer_id':1,'task_type':'ADD','element_id':'sender','element_type':'Agent',
                 'element_connections':[{'element_id':gid,'element_type':'Generator','narrative':gid} for gid in ('g1','g2')]}]},
      'abm':{}, 'lifecycle':{'rules':[]},
      'run_config':{'run_id':'delivery-test','decision_points':1,'ticks_per_decision_point':1,'seed':9,
                    'execution_plan':[{'type':'element_cycle','element_ids':['sender'],'action':'dock_and_send'}],
                    'reflection_ingestion':{'enabled':True}}}
if conditional:
    plan['conditional_execution']={'flows':[{'flow_id':'notifications','stages':[
        {'agent_ids':['sender'],'action':'dock_and_send'}, {'generator_id':'g1','action':'dock_and_send'},
        {'generator_id':'g2','action':'dock_and_send'}]}]}
    # A flow follows actual contact edges. g1 no-action cannot contact g2;
    # use two separate parent->child branches to test pending child order.
    plan['conditional_execution']={'flows':[{'flow_id':gid,'stages':[
        {'agent_ids':['sender'],'action':'dock_and_send'},{'generator_id':gid,'action':'dock_and_send'}]}
        for gid in ('g1','g2')]}
if conditional:
    plan['run_config']['conditional_execution'] = plan.pop('conditional_execution')
checkpoint_format=os.environ.get('CHECKPOINT_FIXTURE_FORMAT','full_v2')
plan['run_config']['checkpoint_format']=checkpoint_format
with ContinuationStore(root/'store.db',checkpoint_format=checkpoint_format) as store:
    store.initialize_lineage('delivery','delivery-test')
    if store.owner_session(): store.clear_owner_session(evidence={'reason':'fixture_child_dead'})
    store.begin_owner_session({'session_id':mode});store.bind_epoch(store.epoch())
    controller=Controller(store,lineage_id='delivery',engine_root=Path(__file__).parents[1]/'simulation_engine',backup_per_barrier=False)
    engine=processor(plan,llm=lambda _: '{}',artifact_repo_root=root/'output',continuation=controller)
    report=engine.run()
    if report['status']!='success': raise AssertionError(str(report['run_summary']))
    (root/'state.json').write_text(json.dumps(export_processor_state(engine)))
    (root/'report.json').write_text(json.dumps(report,default=str))
