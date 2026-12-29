"""Provider pauses and continuation exercise real stores, never user results."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from reflection_engine.Reflection_engine_main.llm import provider_recovery as recovery
from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import AsyncRequestLimiter
from reflection_engine.Reflection_engine_main.llm.llm_router_reflection import ReflectionProviderHTTPError
from reflection_engine.Reflection_engine_main.reflection_failure import ReflectionFailureError
from reflection_engine.Reflection_engine_main.reflection_continuation import assess_continuation
from reflection_engine.Reflection_engine_main import reflection_execution_runner as runner_module
from reflection_engine.Reflection_engine_main.reflection_measurement import run_reflection_measurement
from reflection_engine.tests.test_reflection_execution_resume import _create_execution, _payload, _atomic_batch, _highlevel, _measurement
from reflection_engine.tests.semantic_embedding_test_support import distinct_label_embeddings


def http_error(status):
    return ReflectionProviderHTTPError('safe provider failure', status_code=status)


@pytest.mark.parametrize('status,calls,code,recoverable', [
    (402, 1, 'provider_credit_limit', True), (401, 1, 'provider_access_denied', True),
    (403, 1, 'provider_access_denied', True), (400, 1, 'provider_request_invalid', False),
    (408, 3, 'provider_unavailable', True), (429, 3, 'provider_unavailable', True),
    (503, 3, 'provider_unavailable', True),
])
@pytest.mark.parametrize('asynchronous', [False, True])
def test_transport_budget_is_separate_from_semantic_retries(monkeypatch, status, calls, code, recoverable, asynchronous):
    attempts = []
    delays = []
    def request():
        attempts.append(1)
        raise http_error(status)
    monkeypatch.setattr(recovery.time, 'sleep', delays.append)
    async def sleep(delay):
        delays.append(delay)
    monkeypatch.setattr(asyncio, 'sleep', sleep)
    with pytest.raises(recovery.ProviderPaused) as raised:
        if asynchronous:
            asyncio.run(AsyncRequestLimiter(1).invoke(request, request_context={'stage': 'atomic'}))
        else:
            recovery.call_provider(request, stage='atomic')
    assert len(attempts) == calls
    assert delays == ([1, 2] if calls == 3 else [])
    assert raised.value.failure.code == code
    assert raised.value.failure.recoverable is recoverable


def test_retry_after_is_capped_and_success_does_not_pause(monkeypatch):
    delays = []
    monkeypatch.setattr(recovery.time, 'sleep', delays.append)
    calls = 0
    def request():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ReflectionProviderHTTPError('busy', status_code=429, retry_after_seconds=900)
        return 'ok'
    assert recovery.call_provider(request, stage='atomic') == 'ok'
    assert delays == [300]


def test_pause_stops_queued_calls_and_drains_started_successes():
    @recovery.provider_attempt
    async def attempt():
        limiter = AsyncRequestLimiter(2)
        entered = asyncio.Event()
        release = asyncio.Event()
        saved = []
        dispatched = []
        async def failing():
            dispatched.append('failed')
            await entered.wait()
            raise http_error(402)
        async def successful():
            dispatched.append('success')
            entered.set()
            await release.wait()
            return 'saved'
        async def save():
            value, _ = await limiter.invoke(successful)
            saved.append(value)
        async def queued():
            dispatched.append('must not dispatch')
        task = asyncio.create_task(recovery.gather_settled(
            limiter.invoke(failing), save(), limiter.invoke(queued)))
        await entered.wait()
        # Wait for the explicit gate, not a wall-clock timing assumption.
        while limiter.provider_gate.failure is None:
            await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(recovery.ProviderPaused):
            await task
        assert saved == ['saved']
        assert dispatched == ['failed', 'success']
        assert limiter.snapshot()['active'] == limiter.snapshot()['queued'] == 0
    asyncio.run(attempt())


def install_pipeline(monkeypatch, atomic, hierarchy=_highlevel, embed=distinct_label_embeddings):
    def pipeline(payload, *, llm_options, progress_callback, **kwargs):
        return run_reflection_measurement(payload, llm_options={
            **llm_options, 'atomic_batch_labeler': atomic,
            'hierarchical_llm': hierarchy, 'semantic_embedding_callable': embed,
            'async_retry_delays_seconds': [0, 0, 0],
        }, progress_callback=progress_callback)
    monkeypatch.setattr(runner_module, 'run_reflection_measurement', pipeline)


def test_credit_pause_during_atomic_work_retries_only_unfinished_items(tmp_path, monkeypatch):
    payload = _payload()
    runner, store, _, record, _ = _create_execution(tmp_path, payload)
    saved_ids = set()
    calls = 0
    def first(request):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise http_error(402)
        saved_ids.update(item['item_id'] for item in request['items'])
        return _atomic_batch(request)
    install_pipeline(monkeypatch, first)
    with pytest.raises(recovery.ProviderPaused):
        runner.execute(record.run_id)
    saved = store.load(record.run_id)
    assert saved.recoverable
    assert saved.payload['failure_code'] == 'provider_credit_limit'
    assert not list((saved.run_dir / 'measurement_execution/atomic_stage').glob('*.json'))
    resumed_ids = set()
    def resumed(request):
        resumed_ids.update(item['item_id'] for item in request['items'])
        return _atomic_batch(request)
    install_pipeline(monkeypatch, resumed)
    runner.execute(record.run_id)
    assert saved_ids and resumed_ids and saved_ids.isdisjoint(resumed_ids)
    assert store.load(record.run_id).status == 'completed'


def test_repeated_credit_pause_after_decomposition_keeps_continue_and_zero_atomic_calls(tmp_path, monkeypatch):
    runner, store, _, record, _ = _create_execution(tmp_path, _payload())
    calls = 0
    def atomic(request):
        nonlocal calls
        calls += 1
        return _atomic_batch(request)
    def unavailable(_):
        raise http_error(402)
    install_pipeline(monkeypatch, atomic, unavailable)
    for _ in range(2):
        before = calls
        with pytest.raises(recovery.ProviderPaused):
            runner.execute(record.run_id)
        saved = store.load(record.run_id)
        assert saved.phase == 'consolidation'
        assert saved.counts['decomposition_completed'] == 12
        assert assess_continuation(saved).allowed
        if before:
            assert calls == before
    before = calls
    install_pipeline(monkeypatch, atomic)
    runner.execute(record.run_id)
    assert calls == before
    assert store.load(record.run_id).status == 'completed'


@pytest.mark.parametrize('phase', ['decomposition', 'consolidation', 'finalizing', 'publishing'])
def test_replayed_progress_is_monotonic_at_both_stores(tmp_path, monkeypatch, phase):
    runner, store, _, record, _ = _create_execution(tmp_path, _payload())
    store.update_progress(record.run_id, phase=phase, counts={'decomposition_completed': 7, 'decomposition_total': 12})
    store.mark_interrupted(record.run_id, error_code='worker_process_exited', detail='fixture')
    measurement = _measurement(_payload())
    def pipeline(*args, progress_callback, **kwargs):
        progress_callback({'phase': 'preparing', 'step': 'validate'})
        for count in (0, 1, 7, 12):
            progress_callback({'phase': 'profiles', 'step': 'decompose', 'completed': count, 'total': 12})
        return measurement
    monkeypatch.setattr(runner_module, 'run_reflection_measurement', pipeline)
    observed = []
    runner.execute(record.run_id, event_observer=lambda e,s,p,c: observed.append((p,c)))
    order = runner_module.EXECUTION_PHASE_ORDER
    assert all(order.index(p) >= order.index(phase) for p,c in observed)
    assert all(c['decomposition_completed'] >= 7 for p,c in observed)
    assert store.load(record.run_id).status == 'completed'


@pytest.mark.parametrize('invalid', ['unknown', 'total', 'runtime'])
def test_programming_errors_are_not_checkpoint_corruption(tmp_path, monkeypatch, invalid):
    runner, store, _, record, _ = _create_execution(tmp_path, _payload())
    store.update_progress(record.run_id, phase='decomposition', counts={'decomposition_completed': 1, 'decomposition_total': 12})
    def pipeline(*args, progress_callback, **kwargs):
        if invalid == 'runtime':
            raise RuntimeError('implementation failure')
        progress_callback({'phase':'unknown','step':'unknown'} if invalid == 'unknown' else
                          {'phase':'profiles','step':'decompose','completed':2,'total':13})
    monkeypatch.setattr(runner_module, 'run_reflection_measurement', pipeline)
    with pytest.raises(Exception):
        runner.execute(record.run_id)
    saved = store.load(record.run_id)
    assert saved.payload['failure_code'] == ('execution_error' if invalid == 'runtime' else 'progress_event_invalid')
    assert not saved.recoverable


def test_atomic_semantic_repair_budget_survives_provider_pause(tmp_path, monkeypatch):
    runner, store, _, record, _ = _create_execution(tmp_path, _payload())
    target = []
    count = 0
    def first(request):
        nonlocal count
        count += 1
        target[:] = [item['item_id'] for item in request['items']]
        if count == 3:
            raise http_error(402)
        return {'results': []}
    install_pipeline(monkeypatch, first)
    with pytest.raises(recovery.ProviderPaused):
        runner.execute(record.run_id)
    requests = []
    def resumed(request):
        requests.append([item['item_id'] for item in request['items']])
        return {'results': []} if any(item['item_id'] in target for item in request['items']) else _atomic_batch(request)
    install_pipeline(monkeypatch, resumed)
    runner.execute(record.run_id)
    assert sum(any(item in target for item in request) for request in requests) == 1


def test_boot_estimate_mismatch_does_not_kill_verified_worker(monkeypatch):
    from reflection_engine.Reflection_engine_main.headless_worker import process_manager as manager
    from pathlib import Path
    identity = SimpleNamespace(pid=123, process_create_time=10, host_boot_time=1)
    process = SimpleNamespace(status=lambda:'running', create_time=lambda:10,
        cmdline=lambda:[manager.WORKER_MODULE, str(Path('/tmp/fixture-attempt').resolve())], is_running=lambda:True)
    monkeypatch.setattr(manager, 'current_host_boot_time', lambda:9999)
    monkeypatch.setattr(manager.psutil, 'Process', lambda pid:process)
    assert manager.reflection_worker_liveness(identity, run_dir='/tmp/fixture-attempt').status == 'alive'
    def inaccessible(pid):
        raise manager.psutil.AccessDenied(pid)
    monkeypatch.setattr(manager.psutil, 'Process', inaccessible)
    assert manager.reflection_worker_liveness(identity, run_dir='/tmp/fixture-attempt').status == 'unknown'


def test_embedding_credit_pause_reuses_completed_batches(tmp_path):
    from reflection_engine.Reflection_engine_main.processing.semantic_similarity_merge import (
        SemanticMergeItem, SemanticSimilarityMergePolicy, merge_semantically_async,
    )
    items = [SemanticMergeItem(label, label) for label in 'ABCD']
    vectors = {label: [float(i == j) for j in range(4)] for i, label in enumerate('ABCD')}
    calls = []
    def first(labels):
        calls.append(labels)
        if 'C' in labels:
            raise http_error(402)
        return [vectors[label] for label in labels]
    kwargs = dict(stage_key='embedding-test', checkpoint_dir=tmp_path,
                  policy=SemanticSimilarityMergePolicy(batch_size=2, dimension=4))
    with pytest.raises(recovery.ProviderPaused):
        asyncio.run(merge_semantically_async(items, options={'semantic_embedding_callable':first}, **kwargs))
    assert calls == [['A', 'B'], ['C', 'D']]
    resumed = []
    def success(labels):
        resumed.append(labels)
        return [vectors[label] for label in labels]
    asyncio.run(merge_semantically_async(items, options={'semantic_embedding_callable':success}, **kwargs))
    assert resumed == [['C', 'D']]


def test_async_pipeline_drains_and_checkpoints_inflight_atomic_success(tmp_path, monkeypatch):
    runner, store, _, record, _ = _create_execution(tmp_path, _payload())
    dispatched = []
    successful = set()
    async def first(request):
        index = len(dispatched)
        dispatched.append(request)
        if index == 0:
            await asyncio.sleep(0.01)
            raise http_error(402)
        await asyncio.sleep(0.02)
        successful.update(item['item_id'] for item in request['items'])
        return _atomic_batch(request)
    from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import default_reflection_llm_configuration
    configuration = default_reflection_llm_configuration()
    for role in ('signal_decomposition', 'consolidation'):
        configuration[role]['concurrent_requests'] = 2
    def pipeline(payload, *, llm_options, progress_callback, **kwargs):
        return run_reflection_measurement(payload, llm_configuration=configuration, llm_options={
            **llm_options, 'atomic_batch_labeler':first, 'hierarchical_llm':_highlevel,
            'semantic_embedding_callable':distinct_label_embeddings,
        }, progress_callback=progress_callback)
    monkeypatch.setattr(runner_module, 'run_reflection_measurement', pipeline)
    with pytest.raises(recovery.ProviderPaused):
        runner.execute(record.run_id)
    assert len(dispatched) == 2 and successful
    paths = list((record.run_dir / 'measurement_execution/atomic_items').glob('*.json'))
    assert len(paths) == len(successful)
    requested = set()
    def success(request):
        requested.update(item['item_id'] for item in request['items'])
        return _atomic_batch(request)
    install_pipeline(monkeypatch, success)
    runner.execute(record.run_id)
    assert requested.isdisjoint(successful)


def test_continue_api_launch_is_idempotent_and_failures_remain_retryable(tmp_path, monkeypatch):
    from reflection_engine.Reflection_engine_main.headless_worker.api import ReflectionHeadlessAPI
    from reflection_engine.Reflection_engine_main.headless_worker import api as api_module
    from reflection_engine.Reflection_engine_main.headless_worker.runner import run_reflection_attempt
    _, store, _, record, _ = _create_execution(tmp_path, _payload())
    api = ReflectionHeadlessAPI(base_dir=tmp_path)
    launched = []
    monkeypatch.setattr(api_module, 'launch_reflection_worker', lambda **kw: launched.append(kw) or SimpleNamespace(pid=-1))
    def unavailable(request):
        raise http_error(402)
    install_pipeline(monkeypatch, unavailable)
    handle = api.continue_execution(record.run_id)
    assert api.continue_execution(record.run_id) == handle
    assert len(launched) == 1
    attempt = api.registry.attempt_store(handle.execution_id, handle.attempt_id)
    run_reflection_attempt(attempt)
    assert attempt.read_state().is_terminal
    assert store.load(record.run_id).recoverable
    assert api.read_active() is None
    install_pipeline(monkeypatch, _atomic_batch)
    next_handle = api.continue_execution(record.run_id)
    assert next_handle.attempt_id != handle.attempt_id
    next_attempt = api.registry.attempt_store(next_handle.execution_id, next_handle.attempt_id)
    run_reflection_attempt(next_attempt)
    assert store.load(record.run_id).status == 'completed'
    assert next_attempt.read_state().status == 'completed'
    assert len(launched) == 2


def test_launch_failure_does_not_disable_continue(tmp_path, monkeypatch):
    from reflection_engine.Reflection_engine_main.headless_worker.api import ReflectionHeadlessAPI
    _, store, _, record, _ = _create_execution(tmp_path, _payload())
    api = ReflectionHeadlessAPI(base_dir=tmp_path)
    def fail(**kwargs):
        raise OSError('fixture launch failed')
    monkeypatch.setattr('reflection_engine.Reflection_engine_main.headless_worker.api.launch_reflection_worker', fail)
    handle = api.continue_execution(record.run_id)
    assert api.registry.attempt_store(handle.execution_id, handle.attempt_id).read_state().is_terminal
    assert assess_continuation(store.load(record.run_id)).allowed
    second = api.continue_execution(record.run_id)
    assert handle.attempt_id != second.attempt_id


def test_sync_router_preserves_safe_http_metadata(monkeypatch):
    import httpx
    from reflection_engine.Reflection_engine_main.llm import llm_router_reflection as router
    monkeypatch.setattr(router.requests, 'post', lambda *a, **k: httpx.Response(402, headers={'Retry-After':'120'}, json={'error':'secret raw response'}))
    with pytest.raises(ReflectionProviderHTTPError) as caught:
        router._post_reflection_json('OpenRouter', 'https://fixture.invalid', {}, {}, 1)
    assert caught.value.status_code == 402
    assert caught.value.retry_after_seconds == 120
    assert 'secret' not in str(caught.value)


def test_context_rejection_keeps_replanning_without_exposing_raw_body():
    import httpx
    from reflection_engine.Reflection_engine_main.llm.llm_router_reflection import provider_http_error
    from reflection_engine.Reflection_engine_main.processing.hierarchical_consolidator import _is_provider_context_length_error
    error = provider_http_error('OpenRouter', httpx.Response(400, json={'error':{
        'code':'context_length_exceeded', 'message':'private input text'}}))
    assert recovery.classify_provider_failure(error) is None
    assert _is_provider_context_length_error(error)
    assert 'private' not in str(error)
