"""Actual two-citizen Memory compaction must not share a processor stage identity."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from simulation_engine.continuation.controller import ContinuationController
from simulation_engine.continuation.ledger import InvocationLedger, InvocationScope, invocation_scope, current_scope
from simulation_engine.continuation.store import ContinuationStore
from simulation_engine.headless.failures import FailureAggregator
from simulation_engine.headless.usage import UsageAggregator
from simulation_engine.llm.prepared_transport import StaticPreparedTransport
from simulation_engine.runtime.simulation_engine_v1_active_dev import Agent, processor
from simulation_engine.sub_agents.agent_summary import SUMMARY_SCHEMA_VERSION
from tests.test_agent_reflection_envelope_v2 import _agent


PARENT = InvocationScope(1, 0, 0, 'dp_summary', 'processor', 'summaries', ('phase',))


def owner_store(path, name):
    store = ContinuationStore(path)
    store.initialize_lineage('summary-lineage', 'summary-run')
    store.begin_owner_session({'session_id': name})
    store.bind_epoch(store.epoch())
    return store


def citizens(store, transport):
    design = _agent(1).agent_prompt_design
    llm = InvocationLedger(store, lineage_id='summary-lineage').wrap('summary', lambda p: None, transport)
    result = {}
    for actor, direction in [(1, 'north'), ('1', 'south')]:
        agent = Agent(id=actor, agent_type='household', profile={'mobility': 'limited'},
                      agent_prompt_design=deepcopy(design), memory_token_limit=30,
                      memory_summarize=True, llm_roles={role: llm for role in Agent.LLM_ROLES})
        memory = agent.build_memory_system()
        memory.append_inbound(source_id='source', source_type='Agent', source_agent_type='neighbour',
            narrative='Flood warning', content=[{'message': f'Flood warning at the {direction} crossing. ' * 80}],
            decision_point=1, tick=1)
        result[actor] = agent
    owner = object.__new__(processor)
    owner.elements = result
    owner.continuation = SimpleNamespace(store=store)
    owner.abm = None
    owner.ticks_per_decision_point = 1
    return owner


def test_two_real_citizens_compact_under_separate_typed_scopes_and_replay(tmp_path):
    # A known property typo deliberately exercises the local repair journal too.
    content = {'schema_version': SUMMARY_SCHEMA_VERSION, 'memory_summary': {
        'range': {'from_decision_point': 1, 'to_decision_point': 1},
        'decision_points': [{'decision_point': 1, 'final_ABM_snapshot': None,
            'summary_contents': {'messages_received': ['Agent source reported flood warning.'],
                'tasks_and_decisions': [], 'delivery_outcomes': [], 'unresolved_items': []}}]}}
    import json
    transport = StaticPreparedTransport(default_response={'choices':[{'message':{'content':json.dumps(content)}}],
        'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}})
    path = tmp_path/'continuation.db'
    first_scopes = None
    for session in ['first', 'replay']:
        with owner_store(path, session) as store:
            engine = citizens(store, transport)
            with invocation_scope(PARENT):
                report = engine._finalize_agent_decision_point(1)
                assert current_scope() == PARENT
            assert report['degraded'] is False
            assert len(report['agents']) == 2
            assert all(row['summary_registered'] for row in report['agents'])
            opened = [r['payload'] for r in store.control_records('content_stage_open')]
            assert len(opened) == 2
            scopes = [r['scope'] for r in opened]
            assert {type(s['element_id_encoded']) for s in scopes} == {str, int}
            assert all(s['element_type'] == 'agent' and s['ancestry'] == ['phase']
                       and s['step_id'] == 'dp_summary' for s in scopes)
            if first_scopes is None:
                first_scopes = scopes
            else:
                assert scopes == first_scopes
            assert len(store.control_records('content_local_repair')) == 2
            assert len(store.control_records('content_validation')) == 2
            store.end_owner_session(session, reason='completed')
    assert len(transport.dispatched) == 2
    usage, failures = UsageAggregator(path, 'summary-lineage'), FailureAggregator(path, 'summary-lineage')
    try:
        tokens = usage.refresh()
        assert (tokens.agent_input_tokens, tokens.agent_output_tokens, tokens.agent_tokens) == (20, 10, 30)
        stats = failures.refresh()
        assert (stats.failures, stats.local_helper, stats.model_retry, stats.unresolved) == (2, 2, 0, 0)
    finally:
        usage.close(); failures.close()


def test_noncontinuation_summary_finalization_keeps_existing_scope():
    seen = []
    owner = object.__new__(processor)
    owner.abm = None
    owner.elements = {1: SimpleNamespace(element_type='Agent',
        finalize_decision_point=lambda **k: (seen.append(current_scope()) or {}))}
    with invocation_scope(PARENT):
        result = owner._finalize_agent_decision_point(1)
        assert current_scope() == PARENT
    assert seen == [PARENT] and result['degraded'] is False
