"""Durable, run-scoped watcher controls. Operational state never edits run inputs."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time
from uuid import uuid4
from types import SimpleNamespace

import psutil

from shared_json_io import platform_io

from .atomic_io import atomic_write_json
from .monitoring import read_attempt_metadata
from .process_manager import current_host_id, current_host_boot_time

BACKOFF_SECONDS = (0, 300, 900)
MAX_AUTO_CONTINUES = 40
POLL_SECONDS = 30
class WatcherRecoveryRefused(RuntimeError):
    pass


def _run(runtime_root, project_id, attempt_id):
    from . import api
    state, payload = read_attempt_metadata(runtime_root, project_id, attempt_id)
    run_dir = api._run_dir(runtime_root, project_id, attempt_id)
    store = SimpleNamespace(run_dir=run_dir, input_path=run_dir/'input.json',
                            state_path=run_dir/'state.json', heartbeat_path=run_dir/'heartbeat.json')
    continuation = payload.get('continuation') or {}
    if not continuation.get('store_path') or not continuation.get('lineage_id'):
        raise RuntimeError('This run has no continuation store to watch')
    return store, state, payload


def _folder(payload):
    return Path(payload['continuation']['store_path']).parent / 'watcher'


def _read(payload):
    if not (payload.get('continuation') or {}).get('store_path'):
        return None
    path = _folder(payload) / 'control.json'
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if (data.get('run_id') != payload['run_id'] or
            data.get('lineage_id') != payload['continuation']['lineage_id'] or
            data.get('project_id') != payload['project_id']):
        raise RuntimeError('Watcher belongs to a different run')
    return data


def _write(payload, data):
    atomic_write_json(_folder(payload) / 'control.json', data)


def _new(payload):
    return dict(version=1, run_id=payload['run_id'], project_id=payload['project_id'],
                lineage_id=payload['continuation']['lineage_id'], enabled=False,
                generation=0, hold=False, issue=None, process=None,
                total_continues=0, continues_without_commit=0, last_commits=None, last_progress_at=time.time(),
                content_stages={}, reservations={}, due={})


def _commits(payload):
    path = Path(payload['continuation']['store_path'])
    conn = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=0.5)
    try:
        conn.execute('PRAGMA query_only=ON')
        lineage = conn.execute("SELECT value FROM meta WHERE key='lineage_id'").fetchone()
        if lineage is None or lineage[0] != payload['continuation']['lineage_id']:
            raise RuntimeError('Watcher continuation lineage differs')
        row = conn.execute(
            "SELECT commit_sequence FROM work_units WHERE status='committed' ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        return int(row[0]) if row is not None else 0
    finally:
        conn.close()


def _live_process(identity):
    if not identity or identity.get('host_id') != current_host_id():
        return None
    if abs(float(identity.get('host_boot_time', -1)) - current_host_boot_time()) > 1:
        return None
    try:
        process = psutil.Process(int(identity['pid']))
        if abs(process.create_time() - float(identity['process_create_time'])) > 0.01:
            return None
        command = process.cmdline()
        if ('simulation_engine.headless.watch_worker' not in command or
                identity.get('instance_id') not in command):
            return None
        return process
    except (KeyError, ValueError, psutil.Error, OSError):
        return None


def _launch(runtime_root, payload, generation):
    folder = _folder(payload)
    folder.mkdir(parents=True, exist_ok=True)
    instance = uuid4().hex
    package_root = Path(payload['repo_root']).resolve()
    if not (package_root / 'simulation_engine').is_dir():
        package_root /= 'sim'
    environment = os.environ.copy()
    environment['PYTHONPATH'] = os.pathsep.join(filter(None, [str(package_root), environment.get('PYTHONPATH')]))
    command = [sys.executable, '-u', '-m', 'simulation_engine.headless.watch_worker',
               '--runtime-root', str(Path(runtime_root).resolve()), '--project-id', payload['project_id'],
               '--attempt-id', payload['attempt_id'], '--generation', str(generation), '--instance-id', instance]
    with (folder / 'watcher.log').open('ab') as log:
        child = platform_io.launch_worker(command, cwd=payload['repo_root'], env=environment,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 close_fds=True, **platform_io.detached_process_options())
    process = psutil.Process(child.pid)
    return dict(pid=child.pid, process_create_time=process.create_time(), host_id=current_host_id(),
                host_boot_time=current_host_boot_time(), instance_id=instance)


def read_watcher_control(runtime_root, project_id, attempt_id):
    """Read-only operational state; absent legacy state is not created."""
    state, payload = read_attempt_metadata(runtime_root, project_id, attempt_id)
    control = _read(payload)
    if control and control['enabled'] and not state.is_terminal and not control.get('issue'):
        process = control.get('process') or {}
        started = float(process.get('process_create_time', time.time()))
        try:
            heartbeat = json.loads((_folder(payload)/'heartbeat.json').read_text())
            healthy = (heartbeat.get('generation') == control['generation']
                       and heartbeat.get('instance_id') == process.get('instance_id')
                       and heartbeat.get('state') == 'monitoring'
                       and time.time() - float(heartbeat['at']) <= 90)
        except (OSError, ValueError, TypeError, KeyError):
            healthy = False
        if not healthy and time.time() - started > 90:
            control = {**control, 'issue': 'Watcher heartbeat is unavailable or stale; toggle the watcher to restart monitoring.'}
    return control


def set_watcher_enabled(runtime_root, project_id, attempt_id, enabled):
    from . import api
    if not isinstance(enabled, bool):
        raise ValueError('Watcher enabled must be a boolean')
    with api._active_lock(runtime_root, project_id):
        store, state, payload = _run(runtime_root, project_id, attempt_id)
        # A stale checkbox may refer to a parent, but never to another lineage.
        active = api.read_active_simulation_attempt_id(runtime_root, project_id)
        if active and active != attempt_id:
            _, active_state, active_payload = _run(runtime_root, project_id, active)
            if (active_state.run_id != state.run_id or
                    active_payload['continuation'] != payload['continuation']):
                raise RuntimeError('A different run is active; refresh the dashboard')
            store, state, payload = _run(runtime_root, project_id, active)
        if enabled:
            _commits(payload)  # Missing/wrong stores are never silently created.
        control = _read(payload) or _new(payload)
        process = _live_process(control.get('process'))
        if control['enabled'] == enabled and (not enabled or process is not None):
            return control
        if enabled and not control['enabled']:
            control['last_progress_at'] = time.time()
        control['enabled'] = enabled
        control['generation'] += 1
        control['issue'] = None
        _write(payload, control)  # Fence old daemons before spawning/stopping.
        if enabled and not state.is_terminal:
            try:
                control['process'] = _launch(runtime_root, payload, control['generation'])
            except Exception as exc:
                control['issue'] = f'Watcher could not start: {exc}'
            _write(payload, control)
        elif not enabled and process is not None and os.name != "nt":
            try:
                process.send_signal(signal.SIGTERM)
            except psutil.Error:
                pass  # Durable disabled intent still ends cooperative polling.
        return control


def operator_hold_locked(payload, *, clear=False):
    """Caller holds the same project lock used by automatic actions."""
    control = _read(payload)
    if control is None and not clear and (payload.get('continuation') or {}).get('store_path'):
        control = _new(payload)
    if control is not None:
        control['hold'] = not clear
        if clear:
            control['last_progress_at'] = time.time()
        control['issue'] = None
        _write(payload, control)


def prepare_recovery_locked(payload, state, generation, *, now=None):
    """Reserve at most one automatic action for this attempt before side effects."""
    now = time.time() if now is None else now
    control = _read(payload)
    if (control is None or not control['enabled'] or control['generation'] != generation
            or control['hold']):
        raise WatcherRecoveryRefused('Watcher is stopped or the run is held by the user')
    if state.pause_requested or state.cancellation_requested or state.phase in {'pausing', 'cancelling'}:
        raise WatcherRecoveryRefused('User pause or cancellation is pending')
    if state.status not in {'interrupted', 'waiting_provider', 'needs_attention'}:
        raise WatcherRecoveryRefused('This run state is not eligible for automatic recovery')
    if state.worker_identity is not None:
        from . import api
        from .process_manager import simulation_worker_liveness
        verdict = simulation_worker_liveness(
            state.worker_identity,
            run_dir=api._run_dir(payload['runtime_root'], payload['project_id'], state.attempt_id))
        if verdict.status != 'dead':
            raise WatcherRecoveryRefused('Worker death has not been verified')
    content_stage = None
    if state.status == 'needs_attention':
        error = state.error or {}
        content_stage = (error.get('detail') or {}).get('content_stage_id')
        if error.get('category') != 'content_repair' or not content_stage:
            raise WatcherRecoveryRefused('This failure requires user attention')
    key = state.attempt_id
    if key in control['reservations']:
        return control
    commits = _commits(payload)
    if control['last_commits'] is None or commits > control['last_commits']:
        control['continues_without_commit'] = 0
        control['last_commits'] = commits
    reason = None
    if control['total_continues'] >= MAX_AUTO_CONTINUES:
        reason = 'Automatic recovery limit reached for this run'
    elif control['continues_without_commit'] >= len(BACKOFF_SECONDS):
        reason = 'Automatic recovery stopped after three continuations without progress'
    elif content_stage and content_stage in control['content_stages']:
        reason = 'Automatic content recovery allowance exhausted; Continue requires user action'
    if reason:
        control['issue'] = reason
        _write(payload, control)
        raise WatcherRecoveryRefused(reason)
    due = control['due'].setdefault(key, now + BACKOFF_SECONDS[control['continues_without_commit']])
    if now < due:
        _write(payload, control)
        raise WatcherRecoveryRefused('Automatic recovery is waiting for its cooldown')
    control['reservations'][key] = dict(status='reserved', at=now,
        request_id='watcher_' + state.attempt_id, content_stage=content_stage)
    if content_stage:
        control['content_stages'][content_stage] = key
    control['total_continues'] += 1
    control['continues_without_commit'] += 1
    control['issue'] = None
    _write(payload, control)
    return control


def recovered_locked(payload, attempt_id, child_id):
    control = _read(payload)
    if control and attempt_id in control['reservations']:
        control['reservations'][attempt_id].update(status='continued', child_id=child_id)
        _write(payload, control)


def monitor_live(runtime_root, project_id, payload, state, *, now=None):
    """Warn on stalled live work; never terminate or recover a live worker."""
    from . import api
    now = time.time() if now is None else now
    with api._active_lock(runtime_root, project_id):
        control = _read(payload)
        if not control or not control['enabled'] or control['hold']:
            return
        commits = _commits(payload)
        if control['last_commits'] is None or commits > control['last_commits']:
            control['last_commits'] = commits
            control['last_progress_at'] = now
            control['continues_without_commit'] = 0
        heartbeat_path = api._run_dir(runtime_root, project_id, state.attempt_id)/'heartbeat.json'
        heartbeat_at = state.created_at
        try:
            heartbeat_at = json.loads(heartbeat_path.read_text())['heartbeat_at']
        except (OSError, ValueError, KeyError):
            pass
        try:
            heartbeat_age = now - datetime.fromisoformat(heartbeat_at.replace('Z', '+00:00')).timestamp()
        except (ValueError, TypeError, AttributeError):
            heartbeat_age = 301
        issue = None
        if heartbeat_age > 300:
            issue = 'Worker heartbeat is stale; the watcher has left the worker unchanged.'
        elif now - control.get('last_progress_at', now) > 2700:
            issue = 'No new work has committed for 45 minutes; the watcher has left the worker unchanged.'
        if not control.get('issue') or control['issue'].startswith(('Worker heartbeat', 'No new work')):
            control['issue'] = issue
        _write(payload, control)


def tick(runtime_root, project_id, attempt_id, generation):
    """One bounded monitoring iteration; no direct provider or response edits."""
    from . import api
    _, initial_state, initial_payload = _run(runtime_root, project_id, attempt_id)
    active = api.read_active_simulation_attempt_id(runtime_root, project_id)
    if not active:
        raise RuntimeError('Run pointer is unavailable')
    _, state, payload = _run(runtime_root, project_id, active)
    if state.run_id != initial_state.run_id or payload['continuation'] != initial_payload['continuation']:
        raise RuntimeError('Watcher will not follow another run')
    control = _read(payload)
    if not control or not control['enabled'] or control['generation'] != generation:
        return False
    if state.is_terminal:
        return False
    if control['hold'] or state.status == 'paused' or state.pause_requested or state.cancellation_requested:
        return True
    # Reconciliation is the engine's verified-death handoff, never kill a worker.
    state = api.reconcile_simulation_run(runtime_root, payload['repo_root'], project_id, active)
    if state.status in {'queued', 'starting', 'running'}:
        monitor_live(runtime_root, project_id, payload, state)
    elif state.status == 'waiting_provider':
        api.retry_unresolved_operation(runtime_root, project_id, active,
            request_id='watcher_' + active, _watcher_generation=generation)
        api.continue_simulation_run(runtime_root, payload['repo_root'], project_id, active,
                                   _watcher_generation=generation)
    elif state.status in {'interrupted', 'needs_attention'}:
        try:
            api.continue_simulation_run(runtime_root, payload['repo_root'], project_id, active,
                                       _watcher_generation=generation)
        except WatcherRecoveryRefused:
            pass
    return True
