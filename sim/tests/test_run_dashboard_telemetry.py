"""Offline metadata-only dashboard telemetry: no providers, workers or UI."""
import json
import sqlite3

import pytest

from simulation_engine.headless import failures as module
from simulation_engine.headless.failures import FailureAggregator, read_simulation_failures, FAILURE_METRICS
from simulation_engine.headless.usage import UsageAggregator
from tests.test_simulation_live_input_and_usage import Store, openai_usage


@pytest.fixture(autouse=True)
def isolated_failure_readers(monkeypatch):
    readers = type(module._AGGREGATORS)()
    monkeypatch.setattr(module, '_AGGREGATORS', readers)
    yield
    for reader in readers.values():
        reader.close()


def event(store, kind, stage='a', **payload):
    store.connection.execute(
        'INSERT INTO control(created_at,kind,epoch,payload) VALUES (?,?,0,?)',
        ('2026-11-02T00:00:00Z', kind, json.dumps({'content_stage_id': stage, **payload})))
    store.commit()


def opened(store, stage='a', element_type='agent'):
    event(store, 'content_stage_open', stage, scope={'element_type': element_type})


def verdict(store, status, stage='a', episode=0, attempt=1):
    event(store, 'content_validation', stage, status=status, episode=episode, attempt=attempt)


def repair(store, stage='a', status='accepted', episode=0, attempt=1):
    event(store, 'content_local_repair', stage, status=status, episode=episode, attempt=attempt)


def test_token_subtotals_split_types_without_adding_reasoning_twice(tmp_path):
    store = Store(tmp_path/'usage.db')
    store.response('a', 0, openai_usage(10, 20, 8))
    store.response('a', 1, openai_usage(4, 6, 2))
    store.response('g', 0, openai_usage(100, 50, 30), element_type='generator')
    store.response('e', 0, openai_usage(1000, 0), element_type='embedding')
    reader = UsageAggregator(store.path, store.lineage)
    try:
        snapshot = reader.refresh()
        assert (snapshot.agent_input_tokens, snapshot.agent_output_tokens) == (14, 26)
        assert (snapshot.generator_input_tokens, snapshot.generator_output_tokens) == (100, 50)
        assert snapshot.agent_tokens == 40 and snapshot.generator_tokens == 150
        assert snapshot.input_tokens == 114 and snapshot.output_tokens == 76
        assert reader.refresh() is snapshot
    finally:
        reader.close()
        store.connection.close()


def test_new_empty_store_has_zero_and_legacy_actor_calls_are_unavailable(tmp_path):
    store = Store(tmp_path/'usage.db')
    first = read_simulation_failures(store.continuation())
    assert first.failures == 0 and first.unavailable is None
    store.invocation('legacy', 'agent')
    store.commit()
    assert read_simulation_failures(store.continuation()).unavailable


def test_local_correction_waits_for_final_semantic_verdict(tmp_path):
    store = Store(tmp_path/'usage.db')
    opened(store)
    repair(store)
    snapshot = read_simulation_failures(store.continuation())
    assert (snapshot.failures, snapshot.local_helper, snapshot.unresolved) == (1, 0, 1)
    verdict(store, 'valid')
    snapshot = read_simulation_failures(store.continuation())
    assert (snapshot.failures, snapshot.local_helper, snapshot.model_retry, snapshot.unresolved) == (1, 1, 0, 0)


def test_model_retry_and_continue_are_one_affected_stage(tmp_path):
    store = Store(tmp_path/'usage.db')
    opened(store, 'retry')
    verdict(store, 'invalid', 'retry')
    verdict(store, 'valid', 'retry', attempt=2)
    opened(store, 'continue', 'generator')
    verdict(store, 'invalid', 'continue')
    event(store, 'content_exhausted', 'continue', episode=0)
    event(store, 'content_repair_grant', 'continue', episode=1)
    before = read_simulation_failures(store.continuation())
    assert (before.failures, before.model_retry, before.unresolved) == (2, 1, 1)
    repair(store, 'continue', episode=1)
    verdict(store, 'valid', 'continue', episode=1)
    after = read_simulation_failures(store.continuation())
    assert (after.failures, after.local_helper, after.model_retry, after.unresolved) == (2, 0, 2, 0)
    assert read_simulation_failures(store.continuation()) is after


def test_repair_after_new_generation_classifies_as_model_retry(tmp_path):
    store = Store(tmp_path/'usage.db')
    opened(store)
    verdict(store, 'invalid')
    repair(store, attempt=2)
    verdict(store, 'valid', attempt=2)
    snapshot = read_simulation_failures(store.continuation())
    assert (snapshot.local_helper, snapshot.model_retry, snapshot.unresolved) == (0, 1, 0)


def test_rejected_candidate_is_unresolved_and_embedding_is_excluded(tmp_path):
    store = Store(tmp_path/'usage.db')
    opened(store)
    repair(store, status='rejected')
    verdict(store, 'invalid')
    opened(store, 'g', 'generator')
    repair(store, 'g')
    verdict(store, 'valid', 'g')
    opened(store, 'embedding', 'embedding')
    verdict(store, 'invalid', 'embedding')
    verdict(store, 'valid', 'embedding', attempt=2)
    snapshot = read_simulation_failures(store.continuation())
    assert (snapshot.failures, snapshot.local_helper, snapshot.model_retry, snapshot.unresolved) == (2, 1, 0, 1)
    assert snapshot.failures == snapshot.local_helper + snapshot.model_retry + snapshot.unresolved


def test_reads_are_incremental_cached_and_do_not_select_raw_payloads(tmp_path):
    store = Store(tmp_path/'usage.db')
    opened(store)
    verdict(store, 'invalid')
    reader = FailureAggregator(store.path, store.lineage)
    try:
        reader.refresh()
        statements = []
        reader._connection.set_trace_callback(statements.append)
        before = FAILURE_METRICS.copy()
        cached = reader.refresh()
        for _ in range(5):
            assert reader.refresh() is cached
        assert FAILURE_METRICS['aggregate'] == before['aggregate']
        assert FAILURE_METRICS['rows'] == before['rows']
        verdict(store, 'valid', attempt=2)
        updated = reader.refresh()
        assert updated.model_retry == 1
        assert FAILURE_METRICS['rows'] == before['rows'] + 1
        assert all('responses' not in sql.lower() and 'prepared_bytes' not in sql.lower()
                   and 'checkpoint' not in sql.lower() for sql in statements)
        assert reader._connection.total_changes == 0
        with pytest.raises(sqlite3.OperationalError):
            reader._connection.execute('DELETE FROM control')
    finally:
        reader.close()


def test_batch_catchup_is_bounded_and_counts_each_stage_once(tmp_path, monkeypatch):
    store = Store(tmp_path/'usage.db')
    for i in range(3):
        opened(store, str(i))
        verdict(store, 'invalid', str(i))
    monkeypatch.setattr(module, 'ROW_BATCH', 2)
    monkeypatch.setattr(module, 'MAX_ROWS_PER_REFRESH', 3)
    first = read_simulation_failures(store.continuation())
    assert first.catching_up and first.failures == 1
    final = read_simulation_failures(store.continuation())
    assert not final.catching_up and final.failures == 3
    assert final.unresolved == 3


def test_wrong_lineage_missing_file_and_absent_continuation_are_unavailable(tmp_path):
    store = Store(tmp_path/'usage.db')
    wrong = {**store.continuation(), 'lineage_id': 'different'}
    assert read_simulation_failures(wrong).unavailable
    assert read_simulation_failures({'store_path': str(tmp_path/'missing'), 'lineage_id':'x'}).unavailable
    assert read_simulation_failures(None).unavailable
    assert not (tmp_path/'missing').exists()


def test_malformed_semantic_record_marks_partial_without_rejecting_real_stages(tmp_path):
    store = Store(tmp_path/'usage.db')
    opened(store)
    verdict(store, 'invalid')
    store.connection.execute('INSERT INTO control(created_at,kind,epoch,payload) VALUES (?,?,0,?)',
                             ('2026-11-02T00:00:00Z', 'content_validation', '{bad'))
    store.commit()
    snapshot = read_simulation_failures(store.continuation())
    assert snapshot.failures == 1 and snapshot.unavailable
