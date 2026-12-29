"""Offline worker fixture: production worker/processor, scripted provider boundary only."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).parent))
from test_agent_reflection_envelope_v2 import _agent, _roles
from simulation_engine.llm.prepared_transport import StaticPreparedTransport, DispatchResult, ProviderTransportError


def plan(decision_points=2):
    agent = _agent(4)
    return {'elements': [{'id': aid, 'type': 'agent', 'agent_type': 'household',
                          'memory_summarize': False, 'memory_token_limit': 100000,
                          'profile': {'mobility': 'limited'}, 'agent_prompt_design': agent.agent_prompt_design}
                         for aid in ['earlier', 317]],
            'network': {}, 'abm': {}, 'lifecycle': {'rules': []},
            'run_config': {'run_id': 'continuation-offline', 'seed': 7, 'decision_points': decision_points,
                           'ticks_per_decision_point': 1, 'continuation_enabled': True,
                           'checkpoint_format': os.environ.get('CHECKPOINT_FIXTURE_FORMAT','full_v2'),
                           'execution_plan': [{'type': 'element_cycle', 'action': 'dock_and_send',
                                               'element_ids': ['earlier', 317]}],
                           'reflection_ingestion': {'enabled': True}}}


def launch(*, run_dir, repo_root, log_path):
    env = os.environ.copy()
    root = Path(__file__).parents[2]
    env['PYTHONPATH'] = os.pathsep.join(map(str, [root/'sim', root/'presim', root, root/'shared_json_io/src', Path(__file__).parent, os.environ.get('PYTHONPATH', '')]))
    with Path(log_path).open('ab', buffering=0) as log:
        return subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--run-dir',
                                 str(run_dir), 'simulation_engine.headless.worker'],
                                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def main():
    from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime

    if os.environ.get('CHECKPOINT_FIXTURE_CONTROL'):
        from simulation_engine.continuation import controller as controller_module
        from simulation_engine.continuation.provider import TransportRetryPolicy
        controller_module.TransportRetryPolicy = lambda: TransportRetryPolicy(
            max_attempts=1, delays_seconds=(0,), jitter_seconds=0)
    scripted = _roles(4)
    scripted['decomposition'] = lambda _: {'decomposition': {'tier_1': [{'domain': 'mobility', 'role': 'direct_candidate', 'queries': []}], 'tier_2': []}}
    if os.environ.get('CHECKPOINT_BENCH_PATHWAYS') == '1':
        import numpy as np
        scripted['decomposition'] = lambda _: {'decomposition': {
            'tier_1':[{'domain':'mobility','role':'direct_candidate',
                       'queries':['How does mobility shape this choice?']}], 'tier_2':[]}}
        class Encoder:
            def encode(self,texts,**kwargs):return np.ones((len(texts),4),dtype=np.float32)
        original_materialize=runtime.processor._materialize_elements
        def materialize_elements(self):
            result=original_materialize(self)
            for element in self.elements.values():
                registry=getattr(element,'pathway_retrieval_registry',None)
                if registry is not None:registry.encoder_factory=lambda _:Encoder()
            return result
        runtime.processor._materialize_elements=materialize_elements
    scripted['responder'] = lambda _: {
        'outcome': {'key': 'YES', 'label': 'Yes'}, 'story': 'I choose yes.',
        'evidence_chain': ['V1'], 'reasoning_steps': [{'evidence_id': 'V1', 'stage': 'decision',
        'contribution': 'The selected evidence supports this choice.'}]}
    class Transport(StaticPreparedTransport):
        def __init__(self, role):
            super().__init__()
            self.role = role
        def dispatch(self, prepared):
            time.sleep(float(os.environ.get('CHECKPOINT_FIXTURE_DELAY', '0.02')))
            control = os.environ.get('CHECKPOINT_FIXTURE_CONTROL')
            status = json.loads(Path(control).read_text()).get('status') if control and Path(control).exists() else None
            if status:
                raise ProviderTransportError('offline injected provider outage', status_code=int(status))
            body = scripted[self.role]({'prompt': prepared.payload['messages'][1]['content'],
                                        'system_message': prepared.payload['messages'][0]['content']})
            return DispatchResult({'choices': [{'message': {'content': json.dumps(body)}}]})
    def materialize(self):
        def role_callable(role):
            def base(payload):
                return json.dumps(scripted[role](payload))
            base.continuation_transport = Transport(role)
            return self._continuation_wrap_role(role, base)
        self.agent_llms = {role: role_callable(role) for role in runtime.SIM_ENGINE_AGENT_LLM_ROLES}
        self.generator_llms = {role: role_callable(role) for role in runtime.SIM_ENGINE_GENERATOR_LLM_ROLES}
        self.llm = self.generator_llms['planner']
        self.generator_llm = self.llm
    runtime.processor.materialize_llm = materialize
    from simulation_engine.headless.worker import main as worker_main
    return worker_main(['--run-dir', sys.argv[2]])

if __name__ == '__main__':
    raise SystemExit(main())
