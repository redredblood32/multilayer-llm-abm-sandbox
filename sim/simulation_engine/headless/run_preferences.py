"""Project-scoped operational preferences, separate from frozen run inputs.

Reads create no directories or locks. Folder edits use the existing project
launch lock and current storage policy, without performing disk probes.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re

from filelock import FileLock

from .atomic_io import atomic_write_json, read_json_object
from .models import SimulationRunState
from simulation_engine.continuation.preflight import home_runtime_root, validate_storage_root

_COMPONENT = re.compile(r"[A-Za-z0-9._-]+")
SCHEMA_VERSION = 'simulation_run_preferences.v1'


class RunPreferencesError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class RunPreferences:
    storage_root: str
    watcher_enabled: bool = True


def _component(value: str) -> str:
    if not isinstance(value, str) or not _COMPONENT.fullmatch(value) or value in {'.', '..'}:
        raise RunPreferencesError('Invalid project or attempt identifier')
    return value


def _project_runtime(runtime_root: str | Path, project_id: str) -> Path:
    return Path(runtime_root).resolve() / 'simulation_headless' / _component(project_id) / 'runtime'


def _preference_path(runtime_root: str | Path, project_id: str) -> Path:
    return _project_runtime(runtime_root, project_id).parent / 'run_preferences.json'


def read_run_preferences(runtime_root: str | Path, project_id: str) -> RunPreferences:
    path = _preference_path(runtime_root, project_id)
    try:
        value = read_json_object(path)
    except FileNotFoundError:
        candidate = os.environ.get('SIMULATION_CONTINUATION_STORE_ROOT') or home_runtime_root()
        return RunPreferences(str(Path(candidate).expanduser().resolve(strict=False)))
    except (OSError, ValueError) as exc:
        raise RunPreferencesError('Run preferences could not be read') from exc
    if (value.get('schema_version') != SCHEMA_VERSION or value.get('project_id') != project_id
            or not isinstance(value.get('storage_root'), str) or not value['storage_root'].strip()
            or not isinstance(value.get('watcher_enabled'), bool)):
        raise RunPreferencesError('Run preference identity or fields are invalid')
    return RunPreferences(value['storage_root'], value['watcher_enabled'])


def _assert_storage_editable(project_runtime: Path, project_id: str) -> None:
    pointer = project_runtime / 'active_run.json'
    try:
        active = read_json_object(pointer)
    except FileNotFoundError:
        # A new project has no pointer. A missing pointer must not conceal an
        # interrupted/corrupt existing run; this scan occurs on save, never poll.
        runs = project_runtime / 'runs'
        if not runs.exists():
            return
        for attempt in runs.iterdir():
            if not attempt.is_dir():
                continue
            try:
                state = SimulationRunState.from_dict(read_json_object(attempt / 'state.json'))
                if state.project_id != project_id or not state.is_terminal or state.status == 'continued':
                    raise RunPreferencesError('Run ownership is unavailable; storage cannot change')
            except (OSError, ValueError) as exc:
                raise RunPreferencesError('Run ownership is unavailable; storage cannot change') from exc
        return
    except (OSError, ValueError) as exc:
        raise RunPreferencesError('Run ownership is unavailable; storage cannot change') from exc
    if active.get('project_id') != project_id or not isinstance(active.get('run_id'), str):
        raise RunPreferencesError('Active run identity is invalid; storage cannot change')
    attempt_id = _component(active.get('attempt_id'))
    try:
        state = SimulationRunState.from_dict(read_json_object(project_runtime / 'runs' / attempt_id / 'state.json'))
    except (OSError, ValueError) as exc:
        raise RunPreferencesError('Run ownership is unavailable; storage cannot change') from exc
    if state.project_id != project_id or state.attempt_id != attempt_id or state.run_id != active['run_id']:
        raise RunPreferencesError('Active run identity differs; storage cannot change')
    if not state.is_terminal:
        raise RunPreferencesError('Storage location cannot change while a run can still continue')
    # An incomplete publication gap may leave the old attempt marked continued.
    # Do not infer an idle project from that terminal handoff state.
    if state.status == 'continued':
        raise RunPreferencesError('A linked run must be opened before storage can change')


def update_run_preferences(runtime_root: str | Path, project_id: str, *,
                           storage_root: str | Path | None = None,
                           watcher_enabled: bool | None = None) -> RunPreferences:
    if watcher_enabled is not None and not isinstance(watcher_enabled, bool):
        raise RunPreferencesError('Watcher preference must be boolean')
    if storage_root is None and watcher_enabled is None:
        return read_run_preferences(runtime_root, project_id)
    project_runtime = _project_runtime(runtime_root, project_id)
    lock = project_runtime / 'locks' / 'active_run.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock), timeout=30):
        previous = read_run_preferences(runtime_root, project_id)
        root = previous.storage_root
        if storage_root is not None:
            candidate = str(validate_storage_root(storage_root)['root'])
            if candidate != root:
                _assert_storage_editable(project_runtime, project_id)
                root = candidate
        enabled = previous.watcher_enabled if watcher_enabled is None else watcher_enabled
        updated = RunPreferences(root, enabled)
        if updated != previous or not _preference_path(runtime_root, project_id).exists():
            atomic_write_json(_preference_path(runtime_root, project_id), {
                'schema_version': SCHEMA_VERSION, 'project_id': project_id,
                'storage_root': updated.storage_root, 'watcher_enabled': updated.watcher_enabled,
            })
        return updated
