"""Offline continuation integration: real processor, lossless state and durable calls."""
from pathlib import Path
import json
import os
import random
import subprocess
import sys

import pytest

from simulation_engine.continuation.controller import ContinuationController
from simulation_engine.continuation.ledger import InvocationLedger, InvocationScope, invocation_scope
from simulation_engine.continuation.provider import ProviderSuspension, TransportRetryPolicy
from simulation_engine.continuation.store import ContinuationStore
from simulation_engine.llm.prepared_transport import StaticPreparedTransport, ProviderTransportError
from simulation_engine.runtime.simulation_engine_v1_active_dev import processor

ENGINE = Path(__file__).resolve().parents[1] / 'simulation_engine'


def owned(path, name='owner'):
    store = ContinuationStore(path)
    store.initialize_lineage('lineage', 'continuation-test')
    store.begin_owner_session({'session_id': name})
    store.bind_epoch(store.epoch())
    return store


def base(transport):
    def llm(*args, **kwargs):
        raise AssertionError('legacy dispatch bypassed the durable transport')
    llm.continuation_transport = transport
    return llm


def scope(actor=1):
    return InvocationScope(1, 1, 1, 'decide', 'agent', actor)


def test_real_ledger_dispatch_and_replay(tmp_path):
    transport = StaticPreparedTransport(default_response={'choices': [{'message': {'content': 'answer'}}]})
    with owned(tmp_path / 'store.db') as store:
        first = InvocationLedger(store, lineage_id='lineage').wrap('responder', base(transport), transport)
        with invocation_scope(scope('already-completed')):
            assert first('first actor') == 'answer'
        with invocation_scope(scope(317)):
            assert first('frozen input') == 'answer'
        store.end_owner_session('owner', reason='pause')
    with owned(tmp_path / 'store.db', 'next') as store:
        resumed = InvocationLedger(store, lineage_id='lineage').wrap('responder', base(transport), transport)
        with invocation_scope(scope(317)):
            assert resumed('frozen input') == 'answer'
        assert len(transport.dispatched) == 2


def test_retry_exhaustion_survives_new_process_handle(tmp_path):
    transport = StaticPreparedTransport(default_response=ProviderTransportError('timeout'))
    policy = TransportRetryPolicy(max_attempts=2, delays_seconds=(0,), jitter_seconds=0)
    for name in ['owner', 'next']:
        with owned(tmp_path / 'store.db', name) as store:
            call = InvocationLedger(store, lineage_id='lineage', transport_policy=policy).wrap(
                'responder', base(transport), transport)
            with invocation_scope(scope()), pytest.raises(ProviderSuspension):
                call('frozen input')
            store.end_owner_session(name, reason='waiting_provider')
    assert len(transport.dispatched) == 2


def _plan():
    return {'elements': [], 'network': {}, 'abm': {}, 'lifecycle': {'rules': []},
            'run_config': {'run_id': 'continuation-test', 'decision_points': 2,
                           'ticks_per_decision_point': 2, 'seed': 7,
                           'execution_plan': [{'type': 'network_snapshot'}],
                           'reflection_ingestion': {'enabled': False}}}


def test_real_processor_restores_completed_dps(tmp_path):
    transport = StaticPreparedTransport(default_response={'choices': [{'message': {'content': '{}'}}]})
    with owned(tmp_path / 'store.db') as store:
        controller = ContinuationController(store, lineage_id='lineage', engine_root=ENGINE,
                                            backup_per_barrier=False)
        engine = processor(_plan(), llm=base(transport), artifact_repo_root=tmp_path / 'output',
                           continuation=controller)
        first = engine.run()
        assert first['status'] == 'success'
        state = engine.abm.export_continuation_state()
        store.end_owner_session('owner', reason='test_crash_before_publication')
    with owned(tmp_path / 'store.db', 'next') as store:
        controller = ContinuationController(store, lineage_id='lineage', engine_root=ENGINE,
                                            backup_per_barrier=False)
        engine = processor(_plan(), llm=base(transport), artifact_repo_root=tmp_path / 'restored',
                           continuation=controller)
        engine._apply_dp_hooks = lambda *a, **k: pytest.fail('committed DP was rerun')
        second = engine.run()
        assert second['status'] == 'success'
        assert json.loads(json.dumps(second["decision_points"])) == json.loads(json.dumps(first["decision_points"]))
        assert engine.abm.export_continuation_state() == state
        assert not transport.dispatched


def _child(root, mode):
    return subprocess.run([sys.executable, str(Path(__file__).with_name('continuation_process_fixture.py')),
                           str(root), mode], env=os.environ.copy(), capture_output=True, text=True, timeout=45)


@pytest.mark.parametrize('with_pathways', [False, True])
def test_fresh_process_partial_four_answers_match_uninterrupted(tmp_path, monkeypatch, with_pathways):
    if with_pathways: monkeypatch.setenv('CHECKPOINT_FIXTURE_PATHWAYS', '1')
    baseline = tmp_path / 'baseline'
    resumed = tmp_path / 'resumed'
    plain = _child(baseline, 'plain')
    assert plain.returncode == 0, plain.stdout + plain.stderr
    crash = _child(resumed, 'kill_before_fourth')
    assert crash.returncode == 73, crash.stdout + crash.stderr
    continued = _child(resumed, 'continue')
    assert continued.returncode == 0, continued.stdout + continued.stderr
    # A genuinely fresh process restores UI progress from the same boundary
    # that skipped the first citizen, without rerunning that citizen's calls.
    from simulation_engine.headless.progress import parse_terminal_progress_line, _restored_keys
    resumed_rosters = [event for i, line in enumerate(continued.stdout.splitlines(), start=1)
                       if (event := parse_terminal_progress_line(line, source_log_offset=i))
                       and event['event'] == 'dp_roster']
    assert len(resumed_rosters) == 1
    fields = resumed_rosters[0]['fields']
    assert fields['work_total'] == '2'
    assert len(_restored_keys(fields, 'completed_keys')) == 1
    assert _restored_keys(fields, 'excluded_keys') == set()
    original_calls = [json.loads(row) for row in (baseline/'calls.jsonl').read_text().splitlines()]
    resumed_calls = [json.loads(row) for row in (resumed/'calls.jsonl').read_text().splitlines()]
    assert resumed_calls == original_calls
    from simulation_engine.continuation.codecs import decode_state
    first = decode_state(json.loads((baseline/'state.json').read_text()))
    second = decode_state(json.loads((resumed/'state.json').read_text()))
    from simulation_engine.continuation.codecs import encode_state
    assert encode_state(second['elements']) == encode_state(first['elements'])
    assert second['abm'] == first['abm']
    assert second['network'] == first['network']
    assert second['reflection'] == first['reflection']
    if with_pathways:
        assert first['elements'][0]['retrieval_registry']['indexes']
        assert first['elements'][0]['retrieval_registry']['indexes'][0]['embeddings'].shape[0] == 80


def test_detached_worker_pause_continue_and_publish(monkeypatch, tmp_path):
    import time
    from continuation_offline_worker import launch, plan
    from simulation_engine.headless import api
    from simulation_engine.headless.run_store import SimulationRunStore
    monkeypatch.setenv('SIMULATION_CONTINUATION_STORE_ROOT', str(tmp_path/'durable'))
    monkeypatch.setenv('CHECKPOINT_FIXTURE_DELAY', '0.05')
    monkeypatch.setattr(api, 'launch_simulation_worker', launch)
    root = Path(__file__).parents[2]
    draft = plan()
    draft['elements'].extend([
        {'id': 'feedback', 'type': 'generator', 'max_tool_tasks': 150},
        {'id': 'government', 'type': 'generator'},
    ])
    attempt = api.start_simulation_run(tmp_path/'runtime', root, 'fixture-project', draft)
    draft['elements'][-2]['max_tool_tasks'] = 50
    store = SimulationRunStore(api._run_dir(tmp_path/'runtime', 'fixture-project', attempt))
    def wait_for(predicate):
        deadline = time.monotonic()+25
        while time.monotonic()<deadline:
            if predicate():
                return
            time.sleep(0.05)
        pytest.fail(store.worker_log_path.read_text())
    wait_for(lambda: store.read_state().status == 'running')
    api.request_simulation_pause(tmp_path/'runtime', 'fixture-project', attempt)
    wait_for(lambda: store.read_state().status == 'paused')
    wait_for(lambda: store.worker_exit_path.exists())
    assert store.read_input()['step_0_plan']['elements'][-2]['max_tool_tasks'] == 150
    fresh = api.continue_simulation_run(tmp_path/'runtime', root, 'fixture-project', attempt)
    assert api.continue_simulation_run(tmp_path/'runtime', root, 'fixture-project', attempt) == fresh
    store = SimulationRunStore(api._run_dir(tmp_path/'runtime', 'fixture-project', fresh))
    wait_for(lambda: store.read_state().is_terminal)
    assert store.read_state().status == 'completed', store.worker_log_path.read_text()
    assert store.read_state().worker_identity.worker_instance_id != attempt
    frozen = store.read_input()['step_0_plan']
    check = processor(frozen, llm=lambda *_: pytest.fail('Unexpected model call'),
                      artifact_repo_root=tmp_path/'materialization')
    check._materialize_elements()
    assert check.elements['feedback'].max_tool_tasks == 150
    assert check.elements['government'].max_tool_tasks == 50
    report = api.load_completed_simulation_report(tmp_path/'runtime', 'fixture-project', fresh)
    assert report['status'] == 'success'
    assert len(report['decision_points']) == 2


def test_hermes_raw_response_survives_sigkill_before_parse(tmp_path):
    fixture = Path(__file__).with_name('continuation_hermes_fixture.py')
    def child(mode):
        return subprocess.run([sys.executable, str(fixture), str(tmp_path), mode],
                              capture_output=True, text=True, timeout=20)
    killed = child('kill_after_raw')
    assert killed.returncode == (137 if sys.platform == "win32" else -9), killed.stdout+killed.stderr
    continued = child('continue')
    assert continued.returncode == 0, continued.stdout+continued.stderr
    assert (tmp_path/'success').is_file()


def test_unknown_dispatched_call_is_counted_and_late_result_is_discarded(tmp_path):
    import threading
    entered, release = threading.Event(), threading.Event()
    class Slow(StaticPreparedTransport):
        def dispatch(self, prepared):
            entered.set()
            release.wait(5)
            return super().dispatch(prepared)
    transport = Slow(default_response={'choices': [{'message': {'content': 'late'}}]})
    with owned(tmp_path/'store.db') as store:
        ledger = InvocationLedger(store, lineage_id='lineage', pause_probe=entered.is_set)
        ledger.pause_drain_seconds = 0
        call = ledger.wrap('responder', base(transport), transport)
        with invocation_scope(scope()), pytest.raises(ProviderSuspension):
            call('frozen input')
        assert store._conn.execute('SELECT COUNT(*) FROM transport_attempts').fetchone()[0] == 1
        assert store._conn.execute('SELECT COUNT(*) FROM responses').fetchone()[0] == 0
        store.end_owner_session('owner', reason='paused')
        release.set()
    with owned(tmp_path/'store.db', 'next') as store:
        assert store._conn.execute('SELECT COUNT(*) FROM responses').fetchone()[0] == 0


@pytest.mark.parametrize('scenario', ['delivery','conditional'])
def test_real_docking_and_pending_children_survive_sigkill(tmp_path, scenario):
    fixture = Path(__file__).with_name('continuation_delivery_fixture.py')
    def child(root, mode):
        return subprocess.run([sys.executable,str(fixture),str(root),mode,scenario],
                              capture_output=True,text=True,timeout=25)
    baseline,resumed=tmp_path/'baseline',tmp_path/'resumed'
    first=child(baseline,'plain')
    assert first.returncode==0, first.stdout+first.stderr
    killed=child(resumed,'kill')
    assert killed.returncode == (137 if sys.platform == "win32" else -9), killed.stdout+killed.stderr
    continued=child(resumed,'continue')
    assert continued.returncode==0, continued.stdout+continued.stderr
    assert (resumed/'calls.jsonl').read_text()==(baseline/'calls.jsonl').read_text()
    from simulation_engine.continuation.codecs import decode_state
    a=decode_state(json.loads((baseline/'state.json').read_text()))
    b=decode_state(json.loads((resumed/'state.json').read_text()))
    assert b['elements']==a['elements']
    assert b['reflection']==a['reflection']
    assert b['network']==a['network']
    assert json.loads((resumed/'report.json').read_text())['decision_points']==json.loads((baseline/'report.json').read_text())['decision_points']
