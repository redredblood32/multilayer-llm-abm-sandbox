"""Offline production-watcher controls and automatic recovery fencing."""
from pathlib import Path
from types import SimpleNamespace
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from simulation_engine.headless import api, watcher, monitoring
from simulation_engine.continuation.store import ContinuationStore
from simulation_engine.llm.prepared_transport import StaticPreparedTransport
from tests.test_content_recovery import fail, INVALID, response


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv('SIMULATION_CONTINUATION_STORE_ROOT', str(tmp_path/'default_store'))
    launched = []
    monkeypatch.setattr(api, 'launch_simulation_worker', lambda **k: launched.append(k) or SimpleNamespace(pid=99999999))
    watchers = []
    monkeypatch.setattr(watcher, '_launch', lambda *a: watchers.append(a) or {'fake': True})
    monkeypatch.setattr(watcher, '_live_process', lambda identity: SimpleNamespace(send_signal=lambda s: None) if identity else None)
    runtime, repo, project = tmp_path/'runtime', tmp_path/'repo', 'project'
    repo.mkdir()
    attempt = api.start_simulation_run(runtime, repo, project, {
        'elements': [], 'network': {}, 'abm': {},
        'run_config': {'run_id': 'watcher-test', 'continuation_enabled': True}})
    _, state, payload = watcher._run(runtime, project, attempt)
    store = api.SimulationRunStore(api._run_dir(runtime, project, attempt))
    return SimpleNamespace(runtime=runtime, repo=repo, project=project, attempt=attempt,
                           store=store, state=state, payload=payload, launches=launched, watchers=watchers)


def enable(rig):
    return watcher.set_watcher_enabled(rig.runtime, rig.project, rig.attempt, True)


def attention(rig):
    with ContinuationStore(rig.payload['continuation']['store_path']) as db:
        db.begin_owner_session({'session_id': 'fixture'})
        db.bind_epoch(db.epoch())
        detail = fail(db, StaticPreparedTransport(default_response=response(INVALID)))
        db.end_owner_session('fixture', reason='needs_attention')
    rig.store.update_state(status='needs_attention', phase='needs_attention',
        error={'category': 'content_repair', 'detail': detail, 'message': 'invalid content'})
    return detail


def control(rig):
    return watcher.read_watcher_control(rig.runtime, rig.project, rig.attempt)


def test_default_api_does_not_start_watcher_and_reads_do_not_create_metadata(rig):
    assert rig.watchers == []
    assert control(rig) is None
    assert not watcher._folder(rig.payload).exists()


def test_explicit_root_is_frozen_without_mutating_environment(rig, tmp_path, monkeypatch):
    original = __import__('os').environ['SIMULATION_CONTINUATION_STORE_ROOT']
    attempt = api.start_simulation_run(rig.runtime, rig.repo, 'another', {
        'elements': [], 'abm': {}, 'network': {},
        'run_config': {'run_id': 'new', 'continuation_enabled': True}},
        continuation_storage_root=tmp_path/'chosen', watcher_enabled=True)
    _, _, payload = watcher._run(rig.runtime, 'another', attempt)
    assert payload['continuation']['storage_root'] == str(tmp_path/'chosen')
    assert Path(payload['continuation']['store_path']).is_relative_to(tmp_path/'chosen')
    assert __import__('os').environ['SIMULATION_CONTINUATION_STORE_ROOT'] == original
    assert len(rig.watchers) == 1


def test_toggle_is_singleton_and_stop_does_not_pause_or_cancel_worker(rig):
    enabled = enable(rig)
    assert enabled['enabled'] and len(rig.watchers) == 1
    assert enable(rig)['generation'] == enabled['generation']
    assert len(rig.watchers) == 1
    stopped = watcher.set_watcher_enabled(rig.runtime, rig.project, rig.attempt, False)
    assert not stopped['enabled'] and stopped['generation'] > enabled['generation']
    assert rig.store.read_state().status == 'queued'
    assert not rig.store.pause_path.exists() and not rig.store.cancel_path.exists()


def test_pause_hold_survives_off_on_and_watcher_cannot_continue(rig):
    enable(rig)
    api.request_simulation_pause(rig.runtime, rig.project, rig.attempt)
    rig.store.update_state(status='paused', phase='paused', pause_requested=False)
    watcher.set_watcher_enabled(rig.runtime, rig.project, rig.attempt, False)
    enabled = enable(rig)
    assert enabled['hold']
    assert watcher.tick(rig.runtime, rig.project, rig.attempt, enabled['generation'])
    assert len(rig.launches) == 1
    assert rig.store.read_state().status == 'paused'


def test_disabled_and_stale_generation_cannot_grant_content_recovery(rig):
    detail = attention(rig)
    enabled = enable(rig)
    watcher.set_watcher_enabled(rig.runtime, rig.project, rig.attempt, False)
    with pytest.raises(watcher.WatcherRecoveryRefused):
        api.continue_simulation_run(rig.runtime, rig.repo, rig.project, rig.attempt,
                                   _watcher_generation=enabled['generation'])
    enable(rig)
    with pytest.raises(watcher.WatcherRecoveryRefused):
        api.continue_simulation_run(rig.runtime, rig.repo, rig.project, rig.attempt,
                                   _watcher_generation=enabled['generation'])
    with ContinuationStore(rig.payload['continuation']['store_path']) as db:
        assert not db.control_records('content_repair_grant')


def test_one_content_allowance_and_crash_safe_reservation(rig, monkeypatch):
    detail = attention(rig)
    generation = enable(rig)['generation']
    create = api._create_attempt
    monkeypatch.setattr(api, '_create_attempt', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('crash after grant')))
    with pytest.raises(RuntimeError, match='crash after grant'):
        api.continue_simulation_run(rig.runtime, rig.repo, rig.project, rig.attempt, _watcher_generation=generation)
    assert control(rig)['total_continues'] == 1
    monkeypatch.setattr(api, '_create_attempt', create)
    child = api.continue_simulation_run(rig.runtime, rig.repo, rig.project, rig.attempt, _watcher_generation=generation)
    assert control(rig)['total_continues'] == 1
    with ContinuationStore(rig.payload['continuation']['store_path']) as db:
        assert len(db.control_records('content_repair_grant')) == 1
    _, child_state, payload = watcher._run(rig.runtime, rig.project, child)
    child_store = api.SimulationRunStore(api._run_dir(rig.runtime, rig.project, child))
    child_store.update_state(status='needs_attention', phase='needs_attention',
        error={'category': 'content_repair', 'detail': detail, 'message': 'invalid again'})
    with pytest.raises(watcher.WatcherRecoveryRefused, match='content recovery allowance exhausted'):
        api.continue_simulation_run(rig.runtime, rig.repo, rig.project, child, _watcher_generation=generation)
    assert control(rig)['total_continues'] == 1


def test_pause_racing_linked_child_targets_that_child(rig):
    attention(rig)
    generation = enable(rig)['generation']
    child = api.continue_simulation_run(rig.runtime, rig.repo, rig.project, rig.attempt, _watcher_generation=generation)
    api.request_simulation_pause(rig.runtime, rig.project, rig.attempt)
    assert control(rig)['hold']
    child_store = api.SimulationRunStore(api._run_dir(rig.runtime, rig.project, child))
    assert child_store.pause_path.exists()


def test_durable_global_limit_and_no_progress_limits(rig):
    attention(rig)
    generation = enable(rig)['generation']
    c = control(rig); c['total_continues'] = 40; watcher._write(rig.payload, c)
    with pytest.raises(watcher.WatcherRecoveryRefused, match='limit reached'):
        api.continue_simulation_run(rig.runtime, rig.repo, rig.project, rig.attempt, _watcher_generation=generation)
    c = control(rig); c['total_continues'] = 0; c['last_commits'] = 0; c['continues_without_commit'] = 3
    watcher._write(rig.payload, c)
    with pytest.raises(watcher.WatcherRecoveryRefused, match='without progress'):
        api.continue_simulation_run(rig.runtime, rig.repo, rig.project, rig.attempt, _watcher_generation=generation)
    assert len(rig.launches) == 1


def test_cooldown_is_durable_and_does_not_reserve_early(rig):
    attention(rig)
    generation = enable(rig)['generation']
    c = control(rig); c.update(last_commits=0, continues_without_commit=1); watcher._write(rig.payload, c)
    with api._active_lock(rig.runtime, rig.project):
        with pytest.raises(watcher.WatcherRecoveryRefused, match='cooldown'):
            watcher.prepare_recovery_locked(rig.payload, rig.store.read_state(), generation, now=1000)
    assert control(rig)['due'][rig.attempt] == 1300
    with api._active_lock(rig.runtime, rig.project):
        with pytest.raises(watcher.WatcherRecoveryRefused):
            watcher.prepare_recovery_locked(rig.payload, rig.store.read_state(), generation, now=1200)
        watcher.prepare_recovery_locked(rig.payload, rig.store.read_state(), generation, now=1300)
    assert control(rig)['total_continues'] == 1


def test_missing_store_and_wrong_lineage_are_not_created_or_followed(rig):
    path = Path(rig.payload['continuation']['store_path'])
    path.unlink()
    with pytest.raises(sqlite3.OperationalError):
        enable(rig)
    assert not path.exists() and not watcher._folder(rig.payload).exists()


def test_existing_control_with_wrong_identity_is_refused(rig):
    enable(rig)
    c = control(rig); c['lineage_id'] = 'wrong'; watcher._write(rig.payload, c)
    with pytest.raises(RuntimeError, match='different run'):
        control(rig)


def test_watcher_failure_does_not_fail_a_successful_simulation_launch(rig, tmp_path, monkeypatch):
    def failure(*a):raise OSError('launch denied')
    monkeypatch.setattr(watcher, '_launch', failure)
    c = enable(rig)
    assert 'launch denied' in c['issue']
    assert rig.store.read_state().status == 'queued'


def test_cancel_records_hold_before_cancellation(rig):
    enable(rig)
    api.request_simulation_cancel(rig.runtime, rig.project, rig.attempt)
    assert control(rig)['hold'] and rig.store.cancel_path.exists()


def test_pid_reuse_is_not_a_watcher_process(monkeypatch):
    identity = dict(host_id=watcher.current_host_id(), host_boot_time=watcher.current_host_boot_time(),
                    pid=123, process_create_time=1, instance_id='instance')
    monkeypatch.setattr(watcher.psutil, 'Process', lambda pid: SimpleNamespace(create_time=lambda:2))
    assert watcher._live_process(identity) is None


def test_pause_before_first_enable_survives_worker_interruption(rig):
    assert control(rig) is None
    api.request_simulation_pause(rig.runtime, rig.project, rig.attempt)
    assert control(rig)['hold'] and not control(rig)['enabled']
    rig.store.update_state(status='interrupted', phase='interrupted', pause_requested=False)
    generation = enable(rig)['generation']
    assert control(rig)['hold']
    assert watcher.tick(rig.runtime, rig.project, rig.attempt, generation)
    assert len(rig.launches) == 1


def test_unexpected_stale_monitor_is_reported_read_only(rig, monkeypatch):
    enable(rig)
    c = control(rig)
    c['process'] = {'process_create_time': 1000, 'instance_id': 'expected'}
    watcher._write(rig.payload, c)
    path = watcher._folder(rig.payload)/'control.json'
    before = path.read_bytes()
    monkeypatch.setattr(watcher.time, 'time', lambda:2000)
    assert 'stale' in control(rig)['issue']
    assert path.read_bytes() == before


def test_old_generation_releases_poll_wait_even_when_pid_cannot_be_verified(rig, monkeypatch):
    from simulation_engine.headless.watch_worker import wait_for_next_poll
    generation = enable(rig)['generation']
    monkeypatch.setattr(watcher, '_live_process', lambda identity:None)
    now = [0]
    def sleep(seconds):
        now[0] += seconds
        # Toggle may not signal an unverifiable PID; generation fencing suffices.
        watcher.set_watcher_enabled(rig.runtime, rig.project, rig.attempt, False)
        watcher.set_watcher_enabled(rig.runtime, rig.project, rig.attempt, True)
    assert not wait_for_next_poll(rig.payload, generation, lambda:False,
                                  clock=lambda:now[0], sleep=sleep)
    assert now[0] <= 1
    assert control(rig)['generation'] > generation


@pytest.mark.parametrize('liveness', ['alive', 'unknown'])
def test_automatic_recovery_does_not_reserve_while_worker_death_is_unverified(rig, monkeypatch, liveness):
    from simulation_engine.headless.models import SimulationWorkerIdentity
    from simulation_engine.headless import process_manager
    attention(rig)
    rig.store.attach_worker_identity(SimulationWorkerIdentity(
        attempt_id=rig.attempt, worker_instance_id=rig.state.worker_instance_id,
        pid=42, process_create_time=1, host_boot_time=1, host_id='fixture'))
    generation = enable(rig)['generation']
    monkeypatch.setattr(process_manager, 'simulation_worker_liveness',
                        lambda *a, **k:SimpleNamespace(status=liveness))
    with api._active_lock(rig.runtime, rig.project):
        with pytest.raises(watcher.WatcherRecoveryRefused, match='death has not been verified'):
            watcher.prepare_recovery_locked(rig.payload, rig.store.read_state(), generation)
    assert control(rig)['total_continues'] == 0


@pytest.mark.parametrize('category', ['auth_error', 'config_error', 'state_integrity_error'])
def test_non_content_attention_does_not_receive_an_automatic_grant(rig, category):
    rig.store.update_state(status='needs_attention', phase='needs_attention',
                          error={'category':category, 'detail':{}, 'message':'attention'})
    generation = enable(rig)['generation']
    with pytest.raises(watcher.WatcherRecoveryRefused):
        api.continue_simulation_run(rig.runtime, rig.repo, rig.project, rig.attempt,
                                   _watcher_generation=generation)
    assert control(rig)['total_continues'] == 0 and len(rig.launches) == 1


def test_restart_accepts_new_storage_without_rewriting_old_input(rig, tmp_path):
    original = rig.store.input_path.read_bytes()
    rig.store.update_state(status='cancelled', phase='cancelled')
    child = api.retry_simulation_run(rig.runtime, rig.repo, rig.project, rig.attempt,
            continuation_storage_root=tmp_path/'restart_root', watcher_enabled=True)
    _, _, new = watcher._run(rig.runtime, rig.project, child)
    assert new['continuation']['storage_root'] == str(tmp_path/'restart_root')
    assert new['continuation']['lineage_id'] != rig.payload['continuation']['lineage_id']
    assert rig.store.input_path.read_bytes() == original
    assert len(rig.watchers) == 1


def test_unchanged_monitor_reads_do_not_reread_or_rehash_frozen_input(rig, monkeypatch):
    with monitoring._LOCK:
        monitoring._INPUTS.clear()
    calls = []
    original = api.SimulationRunStore.read_input
    def counted(self, *args, **kwargs):
        calls.append(self.input_path)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(api.SimulationRunStore, 'read_input', counted)
    for _ in range(10):
        assert control(rig) is None
    assert len(calls) == 1
    assert not watcher._folder(rig.payload).exists()


def test_live_stall_warning_never_continues_or_kills_worker(rig):
    from simulation_engine.headless.atomic_io import atomic_write_json
    enable(rig)
    state = rig.store.read_state()
    c = control(rig); c['last_commits'] = 0; c['last_progress_at'] = 1000
    watcher._write(rig.payload, c)
    atomic_write_json(rig.store.heartbeat_path, {'heartbeat_at':'1970-01-01T01:06:40+00:00'})
    watcher.monitor_live(rig.runtime, rig.project, rig.payload, state, now=4000)
    assert '45 minutes' in control(rig)['issue']
    assert len(rig.launches) == 1 and control(rig)['total_continues'] == 0
    watcher.monitor_live(rig.runtime, rig.project, rig.payload, state, now=4400)
    assert 'heartbeat is stale' in control(rig)['issue']
    assert len(rig.launches) == 1


def test_first_monitor_poll_starts_progress_clock_and_hold_skips_checks(rig):
    from simulation_engine.headless.atomic_io import atomic_write_json
    enable(rig)
    atomic_write_json(rig.store.heartbeat_path, {'heartbeat_at':'1970-01-01T01:06:40+00:00'})
    watcher.monitor_live(rig.runtime, rig.project, rig.payload, rig.store.read_state(), now=4000)
    assert control(rig)['last_progress_at'] == 4000
    assert control(rig)['issue'] is None
    api.request_simulation_pause(rig.runtime, rig.project, rig.attempt)
    before = (watcher._folder(rig.payload)/'control.json').read_bytes()
    watcher.monitor_live(rig.runtime, rig.project, rig.payload, rig.store.read_state(), now=999999)
    assert (watcher._folder(rig.payload)/'control.json').read_bytes() == before


def test_progress_marker_reads_only_latest_committed_work_without_count_scan(rig, monkeypatch):
    statements = []
    original = watcher.sqlite3.connect
    def observed(*args, **kwargs):
        conn = original(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn
    monkeypatch.setattr(watcher.sqlite3, 'connect', observed)
    assert watcher._commits(rig.payload) == 0
    assert any('ORDER BY rowid DESC LIMIT 1' in sql for sql in statements)
    assert not any('COUNT(' in sql.upper() for sql in statements)


def test_passive_watcher_reads_missing_attempt_without_creating_directories(tmp_path, monkeypatch):
    def forbid_owner(*args, **kwargs):
        raise AssertionError('passive watcher read constructed an owning store')
    monkeypatch.setattr(api.SimulationRunStore, '__init__', forbid_owner)
    runtime = tmp_path/'missing-runtime'
    with pytest.raises(FileNotFoundError):
        watcher.read_watcher_control(runtime, 'project', 'missing-attempt')
    with pytest.raises(FileNotFoundError):
        watcher._run(runtime, 'project', 'missing-attempt')
    assert not runtime.exists()


def test_watcher_reads_share_only_minimal_metadata_cache(rig, monkeypatch):
    with monitoring._LOCK:
        monitoring._INPUTS.clear()
    def forbid_owner(*args, **kwargs):
        raise AssertionError('watcher read constructed an owning store')
    monkeypatch.setattr(api.SimulationRunStore, '__init__', forbid_owner)
    assert control(rig) is None
    _, state, payload = watcher._run(rig.runtime, rig.project, rig.attempt)
    assert state.run_id == 'watcher-test'
    assert payload['continuation'] == rig.payload['continuation']
    assert {'runtime_root', 'repo_root', 'run_id', 'project_id', 'attempt_id', 'continuation'} <= payload.keys()
    with monitoring._LOCK:
        cached = list(monitoring._INPUTS.values())
    assert len(cached) == 1
    assert 'step_0_plan' not in cached[0]
    assert set(cached[0]) <= monitoring._METADATA_FIELDS
    assert not hasattr(watcher, '_INPUTS')


def test_real_detached_watcher_singleton_and_verified_stop(tmp_path, monkeypatch):
    """Real daemon/process ownership on a disposable paused run; no model calls."""
    import time
    monkeypatch.setattr(api, 'launch_simulation_worker',
                        lambda **kwargs: SimpleNamespace(pid=99999999))
    runtime, repo, project = tmp_path/'runtime', Path(__file__).resolve().parents[1], 'daemon-smoke'
    attempt = api.start_simulation_run(runtime, repo, project, {
        'elements': [], 'network': {}, 'abm': {},
        'run_config': {'run_id': 'daemon-smoke', 'continuation_enabled': True}},
        continuation_storage_root=tmp_path/'continuation')
    store = api.SimulationRunStore(api._run_dir(runtime, project, attempt))
    api.request_simulation_pause(runtime, project, attempt)
    store.update_state(status='paused', phase='paused', pause_requested=False)
    process = None
    try:
        enabled = watcher.set_watcher_enabled(runtime, project, attempt, True)
        assert enabled['issue'] is None
        process = watcher._live_process(enabled['process'])
        assert process is not None
        _, _, payload = watcher._run(runtime, project, attempt)
        heartbeat_path = watcher._folder(payload)/'heartbeat.json'
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                heartbeat = json.loads(heartbeat_path.read_text())
                if heartbeat.get('state') == 'monitoring':
                    break
            except (OSError, ValueError):
                pass
            time.sleep(0.05)
        else:
            pytest.fail('real watcher did not emit its first heartbeat')
        assert heartbeat['pid'] == process.pid
        second = watcher.set_watcher_enabled(runtime, project, attempt, True)
        assert second['generation'] == enabled['generation']
        assert second['process'] == enabled['process']
        watcher.set_watcher_enabled(runtime, project, attempt, False)
        process.wait(timeout=5)
        assert watcher._live_process(enabled['process']) is None
        assert store.read_state().status == 'paused'
        assert not store.cancel_path.exists()
    finally:
        watcher.set_watcher_enabled(runtime, project, attempt, False)
        if process is not None:
            try:
                process.wait(timeout=5)
            except watcher.psutil.TimeoutExpired:
                # Only our fully verified disposable watcher may be terminated.
                verified = watcher._live_process(enabled['process'])
                if verified is not None:
                    verified.terminate()
                    verified.wait(timeout=5)
