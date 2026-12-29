"""Continuation and retry regression tests."""
from dataclasses import replace
from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np
import pytest

from simulation_engine.continuation.controller import ContinuationController, scientific_fingerprint
from simulation_engine.continuation.ledger import InvocationLedger, invocation_scope
from simulation_engine.continuation.provider import ProviderSuspension, NeedsAttentionError, TransportRetryPolicy, StateIntegrityError
from simulation_engine.continuation.snapshot import export_processor_state, restore_processor_state
from simulation_engine.continuation.store import ContinuationStore, parse_utc, utc_now_iso
from simulation_engine.headless import api
from simulation_engine.llm.prepared_transport import ProviderTransportError, RouterPreparedTransport, StaticPreparedTransport
from simulation_engine.llm.llm_router_sim_engine import SimulationEngineOpenAIProvider, SimulationEngineOllamaProvider
from simulation_engine.sub_agents.pathway_retrieval import PathwayRetrievalRegistry, PathwayRetrievalSettings
from test_continuation_execution import owned, ENGINE, base, scope
from test_continuation_parent_adversarial import _paused_attempt


@pytest.mark.parametrize('client,provider,data,expected', [
    (SimulationEngineOpenAIProvider('gpt-5.6-luna', {'apikey':'fixture'}), 'openai',
     {'choices':[{'message':{'content':'openai-answer'}}]}, 'openai-answer'),
    (SimulationEngineOllamaProvider('qwen3:8b', {}), 'ollama', {'response':'ollama-answer'}, 'ollama-answer'),
])
def test_provider_specific_prepare_and_parse(client, provider, data, expected):
    transport = RouterPreparedTransport(client, provider)
    prepared = transport.prepare('frozen prompt', request_kwargs={'timeout':17})
    assert prepared.timeout == 17
    assert transport.parse(prepared, data)['content'] == expected


def test_restored_agent_keeps_routing_and_temporary_exit_state(tmp_path):
    from test_agent_reflection_envelope_v2 import _agent
    from simulation_engine.runtime.life_cycle_engine import LifeCycleRuntime
    first, second = _agent(1), _agent(1)
    first.routing_network_snapshot = {'connected_elements':[{'id':317,'attributes':{'weight':2}}]}
    first.lifecycle_runtime = LifeCycleRuntime(element_id=first.id, rules=[])
    second.lifecycle_runtime = LifeCycleRuntime(element_id=second.id, rules=[])
    first.lifecycle_runtime.temporarily_exited = True
    first.lifecycle_runtime.hold_rule_id = 'hold-until-blue'
    first.lifecycle_runtime.hold_departed_exit_color = True
    def engine(agent):
        return SimpleNamespace(run_id='run', seed=4, decision_points=2, ticks_per_decision_point=1,
                               elements={agent.id:agent}, element_lifecycle_state={}, _initialized=True)
    restore_processor_state(engine(second), export_processor_state(engine(first)))
    assert second.routing_network_snapshot == first.routing_network_snapshot
    assert second.lifecycle_runtime.export_state() == first.lifecycle_runtime.export_state()


def test_openrouter_embedding_503_suspends_and_resumes_exact_saved_vector(monkeypatch, tmp_path):
    import simulation_engine.llm.prepared_transport as http
    sent = []
    available = [False]
    def post(url, **kwargs):
        sent.append(kwargs['data'])
        if not available[0]:
            return SimpleNamespace(status_code=503, text='outage', headers={}, content=b'outage')
        return SimpleNamespace(status_code=200, headers={}, content=b'{"data":[{"index":0,"embedding":[0.2,0.8]}]}')
    monkeypatch.setattr(http.requests, 'post', post)
    settings = PathwayRetrievalSettings()
    with owned(tmp_path/'store.db') as store:
        registry = PathwayRetrievalRegistry(openrouter_config_provider={'apikey':'fixture'})
        ledger = InvocationLedger(store, lineage_id='lineage', transport_policy=TransportRetryPolicy(
            max_attempts=1, delays_seconds=(0,), jitter_seconds=0))
        registry.continuation_ledger = ledger
        with pytest.raises(ProviderSuspension):
            registry.encode_queries(['fixed query'], settings)
        assert store._conn.execute('SELECT COUNT(*) FROM stages').fetchone()[0] == 0
        row = store._conn.execute('SELECT invocation_id FROM invocations').fetchone()
        ledger.grant_retry_allowance(row[0], actor='operator-request')
        store.end_owner_session('owner', reason='waiting')
    available[0] = True
    with owned(tmp_path/'store.db', 'next') as store:
        registry = PathwayRetrievalRegistry(openrouter_config_provider={'apikey':'fixture'})
        registry.continuation_ledger = InvocationLedger(store, lineage_id='lineage')
        result, _ = registry.encode_queries(['fixed query'], settings)
        again, _ = registry.encode_queries(['fixed query'], settings)
        assert np.array_equal(result, np.array([[0.2,0.8]], dtype=np.float32))
        assert np.array_equal(result, again)
        assert sent[0] == sent[1]
        assert len(sent) == 2


def test_failed_continue_launch_can_continue_same_lineage(monkeypatch, tmp_path):
    attempt, old, launched = _paused_attempt(monkeypatch, tmp_path)
    original_continuation = old.read_input()['continuation']
    monkeypatch.setattr(api, 'launch_simulation_worker', lambda **kw: (_ for _ in ()).throw(OSError('fixture spawn failure')))
    failed = api.continue_simulation_run(tmp_path/'runtime', tmp_path, 'project', attempt)
    child = api.SimulationRunStore(api._run_dir(tmp_path/'runtime', 'project', failed))
    assert child.read_state().status == 'interrupted'
    assert child.read_input()['continuation'] == original_continuation
    monkeypatch.setattr(api, 'launch_simulation_worker', lambda **kw: SimpleNamespace(pid=99999999))
    fresh = api.continue_simulation_run(tmp_path/'runtime', tmp_path, 'project', failed)
    assert fresh != failed
    assert api.SimulationRunStore(api._run_dir(tmp_path/'runtime','project',fresh)).read_input()['continuation'] == original_continuation


def test_contract_resource_drift_is_fingerprinted_and_ui_only_changes_are_not(tmp_path):
    (tmp_path/'sub_agents').mkdir()
    schema = tmp_path/'sub_agents'/'contract.json'
    schema.write_text('{"required":["answer"]}')
    original = scientific_fingerprint(tmp_path)
    (tmp_path/'interface_designs').mkdir()
    (tmp_path/'interface_designs'/'page.py').write_text('label="changed"')
    assert scientific_fingerprint(tmp_path) == original
    schema.write_text('{"required":["answer","source"]}')
    assert scientific_fingerprint(tmp_path) != original


def test_strict_summary_suspension_keeps_watermark_pending_and_original_input(tmp_path):
    from simulation_engine.sub_agents.agent_memory import Memory
    from test_agent_memory_attribution import _CapturingSummarizer, FLOOD_MESSAGE
    seen = []
    def fail(payload):
        seen.append(payload)
        raise ProviderSuspension('waiting_provider', {'reason':'fixture outage'})
    memory = Memory(element_id=24, profile={'role':'resident'}, tokens_limit=70,
                    summarize=True, summarizer=fail)
    memory.strict_finalization_policy = True
    memory.append_inbound(source_id=12,source_type='Agent',source_agent_type='citizen',
                          narrative='Flood warning',content=[{'message':FLOOD_MESSAGE,'severity':'high'}],
                          decision_point=1,tick=1)
    memory.append_outbound_delivery(target_id=7,content=[{'message':'Please arrange assistance at the southern crossing.'}],
                                   delivered=False,reason='receiver_not_found',decision_context_id='ctx_dp1_tick1_'+'a'*32,
                                   source_task_id='T1',tool_task_id='TP1',decision_point=1,tick=1)
    before = memory.export_continuation_state()
    with pytest.raises(ProviderSuspension):
        memory.finalize_decision_point(decision_point=1,final_abm_snapshot=None)
    assert memory.finalized_decision_point == 0
    assert memory.export_continuation_state()['finalization_results'] == []
    resumed = Memory(element_id=24,profile={'role':'resident'},tokens_limit=70,summarize=True)
    resumed.import_continuation_state(before)
    success = _CapturingSummarizer()
    def compact(payload):
        response = success(payload)
        for point in response['memory_summary']['decision_points']:
            content = point['summary_content']
            content['messages_received'] = ['Citizen 12 reports flooding.']
            content['delivery_outcomes'] = ['Delivery to 7 failed.']
        return response
    resumed.summarizer = compact
    result = resumed.finalize_decision_point(decision_point=1,final_abm_snapshot=None)
    assert success.captured[0] == seen[0]
    assert result['summary_registered']
    assert resumed.finalized_decision_point == 1


def test_invalid_saved_json_and_cursor_step_faults_are_integrity_stops(tmp_path):
    import sqlite3
    from simulation_engine.llm.prepared_transport import StaticPreparedTransport
    from simulation_engine.continuation.ledger import invocation_scope
    transport = StaticPreparedTransport(default_response={'choices':[{'message':{'content':'accepted'}}]})
    with owned(tmp_path/'store.db') as store:
        call=InvocationLedger(store,lineage_id='lineage').wrap('responder',base(transport),transport)
        with invocation_scope(scope()): assert call('same') == 'accepted'
        store._conn.execute("UPDATE stages SET accepted_return='not-json'")
        call=InvocationLedger(store,lineage_id='lineage').wrap('responder',base(transport),transport)
        with invocation_scope(scope()), pytest.raises(StateIntegrityError): call('same')
        assert len(transport.dispatched)==1
        store._conn.execute("UPDATE stages SET accepted_return='\"accepted\"', validation='[]'")
        call=InvocationLedger(store,lineage_id='lineage').wrap('responder',base(transport),transport)
        with invocation_scope(scope()), pytest.raises(StateIntegrityError): call('same')
        assert len(transport.dispatched)==1
        def fail_second(value):
            if value==2: raise ValueError('offline cursor stepping fault')
            return value
        store._conn.create_function('fixture_fault',1,fail_second)
        cursor=store._conn.execute('SELECT fixture_fault(x) FROM (SELECT 1 AS x UNION ALL SELECT 2)')
        with pytest.raises(StateIntegrityError): cursor.fetchall()


@pytest.mark.parametrize('step', [
    {'type':'element_cycle','action':'update_profile_to_json_task'},
    {'type':'plugin','plugin_id':'external-effect'},
])
def test_custom_actions_refused_before_materialization_or_provider_dispatch(tmp_path, step):
    from simulation_engine.continuation.provider import UnsupportedRestoreContractError
    with owned(tmp_path/'store.db') as store:
        controller=ContinuationController(store,lineage_id='lineage',engine_root=ENGINE)
        engine=SimpleNamespace(run_id='continuation-test',execution_plan=[step])
        with pytest.raises(UnsupportedRestoreContractError): controller.verify_support(engine)
        assert store._conn.execute('SELECT COUNT(*) FROM requests').fetchone()[0] == 0


# Retry allowance after an operator stop.

EXPIRED_AT = '2026-10-31T02:12:12Z'


class _SlowTimeoutTransport(StaticPreparedTransport):
    def prepare(self, prompt, **kwargs):
        return replace(super().prepare(prompt, **kwargs), timeout=300)


def _stopped_attempt(monkeypatch, tmp_path, status):
    monkeypatch.setenv('SIMULATION_CONTINUATION_STORE_ROOT', str(tmp_path/'durable'))
    launched = []
    def fake_launch(**kwargs):
        launched.append(kwargs)
        return SimpleNamespace(pid=99999999)
    monkeypatch.setattr(api, 'launch_simulation_worker', fake_launch)
    attempt = api.start_simulation_run(tmp_path/'runtime', tmp_path, 'project', {
        'elements': [], 'abm': {}, 'network': {},
        'run_config': {'run_id': 'race-run', 'continuation_enabled': True},
    })
    store = api.SimulationRunStore(api._run_dir(tmp_path/'runtime', 'project', attempt))
    store.update_state(status=status, phase=status)
    return attempt, store, launched


def _seed_open_call(run_store, *, attempts):
    with ContinuationStore(Path(run_store.read_input()['continuation']['store_path']), create=False) as durable:
        durable.save_budget('transport::inv-open', {
            'allowance_id': 'allowance::inv-open',
            'allowance_started_at': '2026-10-31T01:57:12Z',
            'allowance_deadline_at': EXPIRED_AT,
            'attempts_in_allowance': attempts,
            'cumulative_attempts': attempts,
            'next_eligible_at': None,
        }, admin=True)


def _open_budget(run_store):
    with ContinuationStore(Path(run_store.read_input()['continuation']['store_path']), create=False) as durable:
        return durable.budget('transport::inv-open')


def _seconds_left(budget):
    return parse_utc(budget['allowance_deadline_at']).timestamp() - parse_utc(utc_now_iso()).timestamp()


def test_pause_past_the_window_blocks_without_renewal_then_keeps_tries_after_it(tmp_path):
    path = tmp_path / 'store.db'
    policy = TransportRetryPolicy(max_attempts=6, delays_seconds=(0,), jitter_seconds=0)
    transport = StaticPreparedTransport(default_response=ProviderTransportError('timeout'))

    def run(name, pause_probe=None):
        with owned(path, name) as store:
            call = InvocationLedger(store, lineage_id='lineage', transport_policy=policy,
                                    pause_probe=pause_probe).wrap('responder', base(transport), transport)
            with invocation_scope(scope()), pytest.raises(ProviderSuspension) as stopped:
                call('frozen input')
            store.end_owner_session(name, reason='stopped')
        return stopped.value

    assert run('first', lambda: len(transport.dispatched) >= 4).kind == 'paused'
    assert len(transport.dispatched) == 4
    with ContinuationStore(path, create=False) as admin:
        scope_key = admin.open_transport_budgets()[0]['scope']
        admin.save_budget(scope_key, {'allowance_deadline_at': EXPIRED_AT}, admin=True)

    # Resuming over an expired window sends nothing.
    blocked = run('second')
    assert (blocked.kind, blocked.detail['reason']) == ('waiting_provider', 'allowance_exhausted')
    assert len(transport.dispatched) == 4

    with ContinuationStore(path, create=False) as admin:
        ledger = InvocationLedger(admin, lineage_id='lineage', transport_policy=policy)
        assert len(ledger.renew_allowance_after_stop(actor='attempt')) == 1
        renewed = admin.budget(scope_key)
        assert renewed['attempts_in_allowance'] == 4
        assert renewed['cumulative_attempts'] == 4
    assert run('third').kind == 'waiting_provider'
    assert len(transport.dispatched) == 6


@pytest.mark.parametrize('status', ['paused', 'interrupted'])
def test_continue_renews_an_open_call_and_keeps_its_tries(monkeypatch, tmp_path, status):
    attempt, store, _ = _stopped_attempt(monkeypatch, tmp_path, status)
    _seed_open_call(store, attempts=4)
    api.continue_simulation_run(tmp_path/'runtime', tmp_path, 'project', attempt)
    budget = _open_budget(store)
    assert 890 < _seconds_left(budget) <= 900
    assert (budget['attempts_in_allowance'], budget['cumulative_attempts']) == (4, 4)
    with ContinuationStore(Path(store.read_input()['continuation']['store_path']), create=False) as durable:
        records = durable.control_records('allowance_renewed_after_stop')
    assert [record['payload']['invocation_id'] for record in records] == ['inv-open']
    assert records[0]['payload']['actor'] == attempt


def test_continue_from_waiting_provider_does_not_renew(monkeypatch, tmp_path):
    attempt, store, _ = _stopped_attempt(monkeypatch, tmp_path, 'waiting_provider')
    _seed_open_call(store, attempts=4)
    api.continue_simulation_run(tmp_path/'runtime', tmp_path, 'project', attempt)
    assert _open_budget(store)['allowance_deadline_at'] == EXPIRED_AT


def test_retry_unresolved_still_renews_a_waiting_provider_call(monkeypatch, tmp_path):
    attempt, store, _ = _stopped_attempt(monkeypatch, tmp_path, 'waiting_provider')
    _seed_open_call(store, attempts=6)
    with ContinuationStore(Path(store.read_input()['continuation']['store_path']), create=False) as durable:
        durable.record_control('suspension', {'invocation_id': 'inv-open', 'kind': 'waiting_provider'})
    assert api.retry_unresolved_operation(tmp_path/'runtime', 'project', attempt, request_id='retry-1')
    budget = _open_budget(store)
    assert budget['attempts_in_allowance'] == 0
    assert budget['cumulative_attempts'] == 6
    assert _seconds_left(budget) > 890


def test_continue_does_not_renew_a_call_with_no_tries_left(monkeypatch, tmp_path):
    attempt, store, _ = _stopped_attempt(monkeypatch, tmp_path, 'paused')
    _seed_open_call(store, attempts=6)
    api.continue_simulation_run(tmp_path/'runtime', tmp_path, 'project', attempt)
    assert _open_budget(store)['allowance_deadline_at'] == EXPIRED_AT


def test_repeated_continue_returns_the_same_attempt_without_renewing_again(monkeypatch, tmp_path):
    attempt, store, _ = _stopped_attempt(monkeypatch, tmp_path, 'paused')
    _seed_open_call(store, attempts=4)
    fresh = api.continue_simulation_run(tmp_path/'runtime', tmp_path, 'project', attempt)
    first = _open_budget(store)
    assert api.continue_simulation_run(tmp_path/'runtime', tmp_path, 'project', attempt) == fresh
    assert _open_budget(store) == first


def test_renewal_skips_calls_with_an_accepted_result(tmp_path):
    transport = StaticPreparedTransport(default_response={'choices': [{'message': {'content': 'answer'}}]})
    with owned(tmp_path / 'store.db') as store:
        ledger = InvocationLedger(store, lineage_id='lineage')
        with invocation_scope(scope()):
            ledger.wrap('responder', base(transport), transport)('frozen input')
        assert store.open_transport_budgets() == []
        assert ledger.renew_allowance_after_stop(actor='attempt') == []


def test_renewal_keeps_a_pending_retry_after_cooldown(tmp_path):
    path = tmp_path / 'store.db'
    transport = StaticPreparedTransport(default_response=ProviderTransportError('timeout'))
    policy = TransportRetryPolicy(max_attempts=2, delays_seconds=(0,), jitter_seconds=0)
    with owned(path) as store:
        with invocation_scope(scope()), pytest.raises(ProviderSuspension):
            InvocationLedger(store, lineage_id='lineage', transport_policy=policy,
                             pause_probe=lambda: len(transport.dispatched) >= 1).wrap(
                'responder', base(transport), transport)('frozen input')
        store.end_owner_session('owner', reason='stopped')
    with ContinuationStore(path, create=False) as admin:
        scope_key = admin.open_transport_budgets()[0]['scope']
        admin.save_budget(scope_key, {'next_eligible_at': '2030-01-01T00:00:00Z'}, admin=True)
        ledger = InvocationLedger(admin, lineage_id='lineage', transport_policy=policy)
        assert len(ledger.renew_allowance_after_stop(actor='attempt')) == 1
        assert admin.budget(scope_key)['next_eligible_at'] == '2030-01-01T00:00:00Z'


def test_allowance_is_sized_so_every_try_fits_the_timeout():
    policy = TransportRetryPolicy()
    assert policy.allowance_seconds_for(120) == 900
    assert policy.allowance_seconds_for(300) == pytest.approx(1915)
    assert policy.allowance_seconds_for(600) == pytest.approx(3715)


def test_budget_deadline_and_retry_grant_use_the_requests_own_timeout(tmp_path):
    transport = _SlowTimeoutTransport(default_response=ProviderTransportError('timeout'))
    policy = TransportRetryPolicy(max_attempts=6, delays_seconds=(0,), jitter_seconds=0)
    window = policy.allowance_seconds_for(300)
    assert window == pytest.approx(1800)

    def span(budget):
        return (parse_utc(budget['allowance_deadline_at']).timestamp()
                - parse_utc(budget['allowance_started_at']).timestamp())

    path = tmp_path / 'store.db'
    with owned(path) as store:
        ledger = InvocationLedger(store, lineage_id='lineage', transport_policy=policy)
        with invocation_scope(scope()), pytest.raises(ProviderSuspension):
            ledger.wrap('responder', base(transport), transport)('frozen input')
        assert len(transport.dispatched) == 6
        budget = store.open_transport_budgets()[0]
        assert span(budget) == pytest.approx(window, abs=1)
        store.end_owner_session('owner', reason='stopped')
    with ContinuationStore(path, create=False) as admin:
        ledger = InvocationLedger(admin, lineage_id='lineage', transport_policy=policy)
        invocation_id = budget['scope'].removeprefix('transport::')
        assert ledger.grant_retry_allowance(invocation_id, actor='operator')
        assert span(admin.budget(budget['scope'])) == pytest.approx(window, abs=1)
