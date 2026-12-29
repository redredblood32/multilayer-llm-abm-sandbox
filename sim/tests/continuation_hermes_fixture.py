"""Actual boundary adapter + abrupt kill after durable complete response, before parse."""
import json
import os
from pathlib import Path
import signal
import sys
from simulation_engine.continuation.ledger import InvocationLedger, InvocationScope, invocation_scope
from simulation_engine.continuation.store import ContinuationStore
from simulation_engine.llm.prepared_transport import RouterPreparedTransport, DispatchResult
from simulation_engine.llm.llm_router_sim_engine import SimulationEngineOpenRouterProvider
from simulation_engine.llm.final_answer_boundary import BOUNDARY_MODEL, OPTION_KEY, POLICY

root = Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=True)
mode = sys.argv[2]
class Transport(RouterPreparedTransport):
    def prepare(self, *a, **kw):
        if mode == 'continue':
            raise AssertionError('Do not regenerate the journaled nonce')
        return super().prepare(*a, **kw)
    def dispatch(self, prepared):
        if mode == 'continue':
            raise AssertionError('Complete raw response already exists')
        (root/'wire.bin').write_bytes(prepared.payload_bytes)
        b = prepared.boundary()
        return DispatchResult({'choices': [{'message': {'content': f'{b.start}\nanswer\n{b.end}'}, 'finish_reason': 'stop'}]})
transport = Transport(SimulationEngineOpenRouterProvider(BOUNDARY_MODEL, {'apikey': 'fixture-placeholder'}), 'openrouter')
with ContinuationStore(root/'store.db',checkpoint_format=os.environ.get('CHECKPOINT_FIXTURE_FORMAT','full_v2')) as store:
    store.initialize_lineage('hermes', 'run')
    if store.owner_session(): store.clear_owner_session(evidence={'reason': 'child_dead'})
    store.begin_owner_session({'session_id': mode}); store.bind_epoch(store.epoch())
    real_record = store.record_response
    def save_then_kill(**kwargs):
        real_record(**kwargs)
        os.kill(os.getpid(), 137 if os.name == "nt" else signal.SIGKILL)
    if mode == 'kill_after_raw': store.record_response = save_then_kill
    call = InvocationLedger(store, lineage_id='hermes').wrap('responder', lambda _: None, transport)
    with invocation_scope(InvocationScope(1,1,1,'step','agent',317)):
        assert call('frozen prompt', request_kwargs={OPTION_KEY: POLICY}) == 'answer'
    (root/'success').write_text('original nonce and raw response reused')
