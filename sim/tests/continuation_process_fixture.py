"""Offline subprocess fixture. Uses real Agent pipeline and processor; provider responses are scripted."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from test_agent_reflection_envelope_v2 import _agent, _roles
from simulation_engine.continuation.controller import ContinuationController
from simulation_engine.continuation.ledger import InvocationLedger
from simulation_engine.continuation.store import ContinuationStore
from simulation_engine.llm.prepared_transport import StaticPreparedTransport, DispatchResult
from simulation_engine.runtime.simulation_engine_v1_active_dev import processor
from simulation_engine.continuation.codecs import decode_state


def run(root, mode):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    calls = root / 'calls.jsonl'
    scripted = _roles(4)
    scripted['responder'] = lambda _: {
        'outcome': {'key': 'YES', 'label': 'Yes'}, 'story': 'I choose yes.',
        'evidence_chain': ['V1'], 'reasoning_steps': [{'evidence_id': 'V1', 'stage': 'decision',
        'contribution': 'The selected evidence supports this choice.'}]}
    class Transport(StaticPreparedTransport):
        def __init__(self, role):
            super().__init__()
            self.role = role
        def dispatch(self, prepared):
            body = scripted[self.role]({'prompt': prepared.payload['messages'][1]['content'],
                                        'system_message': prepared.payload['messages'][0]['content']})
            prior = [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []
            count = sum(row['role'] == 'responder' for row in prior)
            if mode == 'kill_before_fourth' and self.role == 'responder' and count == 7:
                os._exit(73)
            with calls.open('a') as f:
                f.write(json.dumps({'role': self.role, 'bytes': prepared.payload_bytes.decode()})+'\n')
                f.flush(); os.fsync(f.fileno())
            return DispatchResult({'choices': [{'message': {'content': json.dumps(body)}}]})
    class Controller(ContinuationController):
        def wrap_role(self, role, base):
            return self.ledger.wrap(role, base, Transport(role))
    agent = _agent(4)
    if os.environ.get('CHECKPOINT_FIXTURE_PATHWAYS'):
        scripted['decomposition'] = lambda _: {'decomposition': {
            'profile_fields': [{'domain': 'mobility', 'role': 'direct_candidate'}],
            'queries': [{'query_id': 'Q1', 'domains': ['mobility'], 'question': 'How does mobility shape this choice?'}]}}
        import numpy as np
        class Encoder:
            def encode(self, texts, **kwargs):
                return np.ones((len(texts), 4), dtype=np.float32)
        original_materialize = processor._materialize_elements
        def materialize(self):
            result = original_materialize(self)
            for element in self.elements.values():
                registry = getattr(element, 'pathway_retrieval_registry', None)
                if registry is not None: registry.encoder_factory = lambda _: Encoder()
            return result
        processor._materialize_elements = materialize
    descriptors = [{'id': aid, 'type': 'agent', 'agent_type': 'household',
                    'memory_summarize': False, 'memory_token_limit': 100000,
                    'profile': {'mobility': 'limited'}, 'agent_prompt_design': agent.agent_prompt_design}
                   for aid in ['earlier', 317]]
    if os.environ.get('CHECKPOINT_FIXTURE_PATHWAYS'):
        for desc in descriptors:
            desc['pathways'] = [{'kind':'edge','source_var':'mobility','target_var':'choice',
                                 'reasoning':f'Mechanism {i}'} for i in range(80)]
    plan = {'elements': descriptors, 'network': {}, 'abm': {}, 'lifecycle': {'rules': []},
            'run_config': {'run_id': 'continuation-test', 'seed': 7, 'decision_points': 1,
                           'ticks_per_decision_point': 1,
                           'execution_plan': [{'type': 'element_cycle', 'element_ids': ['earlier', 317],
                                               'action': 'dock_and_send'}],
                           'reflection_ingestion': {'enabled': True}}}
    checkpoint_format = os.environ.get('CHECKPOINT_FIXTURE_FORMAT','full_v2')
    plan['run_config']['checkpoint_format'] = checkpoint_format
    with ContinuationStore(root / 'store.db',checkpoint_format=checkpoint_format) as store:
        store.initialize_lineage('lineage', 'continuation-test')
        if store.owner_session():
            store.clear_owner_session(evidence={'reason': 'fixture_child_exit_verified'})
        store.begin_owner_session({'session_id': mode})
        store.bind_epoch(store.epoch())
        controller = Controller(store, lineage_id='lineage', engine_root=Path(__file__).parents[1]/'simulation_engine',
                                backup_per_barrier=False)
        engine = processor(plan, llm=lambda _: '{}', artifact_repo_root=root/'output', continuation=controller)
        report = engine.run()
        (root/'result.json').write_text(json.dumps(report, default=str))
        from simulation_engine.continuation.snapshot import export_processor_state
        (root/'state.json').write_text(json.dumps(export_processor_state(engine)))
        store.end_owner_session(mode, reason='finished')
        if report['status'] != 'success':
            raise RuntimeError(str(report.get('run_summary')))

if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
