"""Inactive runs must load without hydrating an obsolete cloud heartbeat."""

from dataclasses import replace
from pathlib import Path

import pytest

from simulation_engine.headless import api
from simulation_engine.headless.atomic_io import atomic_write_json
from simulation_engine.headless.models import (
    CONTINUATION_HANDOFF_STATUSES,
    TERMINAL_STATUSES,
    SimulationWorkerIdentity,
)
from test_simulation_headless_worker import _attempt_store


@pytest.mark.parametrize("status", sorted(TERMINAL_STATUSES | CONTINUATION_HANDOFF_STATUSES))
def test_inactive_run_does_not_read_heartbeat(tmp_path, monkeypatch, status):
    store, _repo, root, _plan = _attempt_store(tmp_path)
    state = store.read_state()
    identity = SimulationWorkerIdentity(state.attempt_id, state.worker_instance_id, 99, 1, 1)
    state = replace(state, status=status, phase=status, worker_identity=identity)
    atomic_write_json(store.state_path, state.to_dict())
    atomic_write_json(store.heartbeat_path, {"heartbeat_at": "2000-01-01T00:00:00Z"})

    original_read = api.read_json_object

    def read_without_hydration(path):
        if Path(path) == store.heartbeat_path:
            pytest.fail("Inactive run tried to read its obsolete heartbeat")
        return original_read(path)

    monkeypatch.setattr(api, "read_json_object", read_without_hydration)
    monkeypatch.setattr(api, "simulation_worker_liveness",
                        lambda *a, **k: pytest.fail("Inactive run probed worker liveness"))

    view = api.read_simulation_run_view(root, "project-test", state.attempt_id)

    assert view.health == status
    assert view.health_reason == status
    assert view.heartbeat is None
