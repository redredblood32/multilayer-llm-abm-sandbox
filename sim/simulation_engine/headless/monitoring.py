"""Small read-only monitoring identity; never reconcile or create a run."""
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
import re
import threading
from types import SimpleNamespace
from typing import Any

from .atomic_io import read_json_object
from .models import SimulationRunState
from .run_store import SimulationRunStore

MONITORING_METRICS = Counter()
_INPUTS = OrderedDict()
_LOCK = threading.Lock()
# Keep only operational identity after the one-time full fingerprint check.
# Frozen plans may be tens of MB and must not be retained for every attempt.
_METADATA_FIELDS = frozenset({
    'schema_version', 'run_id', 'project_id', 'attempt_id', 'repo_root', 'runtime_root',
    'continuation', 'input_fingerprint', 'envelope_fingerprint',
})


def _component(value):
    if not isinstance(value, str) or value in {'.', '..'} or not re.fullmatch(r'[A-Za-z0-9._-]+', value):
        raise ValueError('Invalid monitoring identity')
    return value


@dataclass(frozen=True)
class MonitoringRun:
    state: SimulationRunState
    continuation: dict[str, Any] | None

    @property
    def attempt_id(self):
        return self.state.attempt_id


def read_attempt_metadata(runtime_root, project_id, attempt_id):
    """Read one existing attempt without mkdir, locks, reconciliation or writes.

    Reuse the existing frozen-input validator without constructing its owning
    store: read_input only needs input_path. Cache only its operational projection.
    """
    project_id, attempt_id = _component(project_id), _component(attempt_id)
    root = Path(runtime_root)/'simulation_headless'/project_id/'runtime/runs'/attempt_id
    state = SimulationRunState.from_dict(read_json_object(root/'state.json'))
    if state.project_id != project_id or state.attempt_id != attempt_id:
        raise ValueError('Monitoring attempt identity differs')
    input_path = root/'input.json'
    stat = input_path.stat()
    key = (str(input_path), stat.st_ino, stat.st_mtime_ns, stat.st_size, state.input_fingerprint)
    with _LOCK:
        payload = _INPUTS.get(key)
        if payload is None:
            # SimulationRunStore.__init__ creates five directories. Its input
            # reader is pure and uses only input_path; do not invoke the owner.
            frozen = SimulationRunStore.read_input(
                SimpleNamespace(input_path=input_path), expected_fingerprint=state.input_fingerprint)
            MONITORING_METRICS['input_reads'] += 1
            payload = {name: frozen[name] for name in _METADATA_FIELDS if name in frozen}
            _INPUTS[key] = payload
            while len(_INPUTS) > 16:
                _INPUTS.popitem(last=False)
        else:
            _INPUTS.move_to_end(key)
    if (payload.get('run_id') != state.run_id or payload.get('project_id') != project_id
            or payload.get('attempt_id') != attempt_id):
        raise ValueError('Monitoring input identity differs')
    # Callers cannot mutate the cached operational projection through its result.
    result = dict(payload)
    if isinstance(result.get('continuation'), dict):
        result['continuation'] = dict(result['continuation'])
    return state, result


def read_monitoring_run(runtime_root, project_id, *, expected_run_id=None):
    project_id = _component(project_id)
    pointer = Path(runtime_root)/'simulation_headless'/project_id/'runtime/active_run.json'
    try:
        active = read_json_object(pointer)
    except FileNotFoundError:
        return None
    attempt_id = _component(active.get('attempt_id'))
    if active.get('project_id') != project_id:
        raise ValueError('Monitoring project identity differs')
    state, payload = read_attempt_metadata(runtime_root, project_id, attempt_id)
    if (state.run_id != active.get('run_id')
            or (expected_run_id is not None and state.run_id != expected_run_id)):
        raise ValueError('Monitoring run identity differs')
    continuation = payload.get('continuation')
    return MonitoringRun(state, dict(continuation) if isinstance(continuation, dict) else None)
