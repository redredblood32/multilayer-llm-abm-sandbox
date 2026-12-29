"""Continuation ownership, concurrent requests and random state recovery."""
from pathlib import Path
import random
from types import SimpleNamespace

import pytest

from simulation_engine.continuation.codecs import decode_state, encode_state
from simulation_engine.continuation.store import ContinuationStore, StaleEpochError
from simulation_engine.headless import api


def _owned(path: Path, owner: str) -> ContinuationStore:
    store = ContinuationStore(path)
    store.initialize_lineage("parent-lineage", "parent-run")
    store.begin_owner_session({"session_id": owner, "worker_instance_id": owner})
    store.bind_epoch(store.epoch())
    return store


def test_released_worker_cannot_commit_before_next_owner(tmp_path):
    with _owned(tmp_path / "execution.sqlite", "old") as old:
        old.end_owner_session("old", reason="paused")
        revision = old.world_revision()
        with pytest.raises(StaleEpochError):
            old.save_snapshot("late", kind="test", cursor={},
                              state_envelope=encode_state({"unexpected": True}))
        assert old.world_revision() == revision


def test_superseded_worker_cannot_commit(tmp_path):
    path = tmp_path / "execution.sqlite"
    with _owned(path, "old") as old:
        old.end_owner_session("old", reason="paused")
        with _owned(path, "new") as new:
            revision = new.world_revision()
            with pytest.raises(StaleEpochError):
                old.save_snapshot("late", kind="test", cursor={},
                                  state_envelope=encode_state({"unexpected": True}))
            assert new.world_revision() == revision


def test_repeated_continue_returns_existing_link_without_launch(monkeypatch, tmp_path):
    prior = SimpleNamespace(status="continued", error={"continued_to": "existing-attempt"})
    monkeypatch.setattr(api, "reconcile_simulation_run", lambda *a, **k: prior)
    monkeypatch.setattr(api, "_create_attempt", lambda *a, **k: pytest.fail("duplicate launch"))
    assert api.continue_simulation_run(tmp_path, tmp_path, "project", "prior") == "existing-attempt"


def test_rng_roundtrip_preserves_cached_gaussian():
    original = random.Random(3)
    original.gauss(0, 1)
    restored = decode_state(encode_state(original))
    assert restored.getstate() == original.getstate()
    assert [restored.gauss(0, 1) for _ in range(10)] == [original.gauss(0, 1) for _ in range(10)]


def test_numpy_randomstate_roundtrip_preserves_next_values():
    import numpy as np

    original = np.random.RandomState(11)
    original.normal()
    restored = decode_state(encode_state(original))
    assert np.array_equal(restored.normal(size=10), original.normal(size=10))


def _paused_attempt(monkeypatch, tmp_path):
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
    store.update_state(status='paused', phase='paused')
    return attempt, store, launched


def test_simultaneous_continue_has_one_linked_attempt(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    attempt, store, launched = _paused_attempt(monkeypatch, tmp_path)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(api.continue_simulation_run, tmp_path/'runtime', tmp_path,
                               'project', attempt) for _ in range(2)]
        results = [future.result() for future in futures]
    assert results[0] == results[1]
    assert len(launched) == 2  # original attempt plus exactly one continuation
    assert store.read_state().error['continued_to'] == results[0]


def test_cancel_wins_before_continue_and_no_new_worker(monkeypatch, tmp_path):
    attempt, store, launched = _paused_attempt(monkeypatch, tmp_path)
    api.request_simulation_cancel(tmp_path/'runtime', 'project', attempt)
    with pytest.raises(RuntimeError):
        api.continue_simulation_run(tmp_path/'runtime', tmp_path, 'project', attempt)
    assert len(launched) == 1
    assert store.read_state().status == 'cancelled'


def test_continue_link_is_committed_before_spawn_and_cancel_cannot_win_late(monkeypatch, tmp_path):
    attempt, store, launched = _paused_attempt(monkeypatch, tmp_path)
    def inspect_launch(**kwargs):
        assert store.read_state().status == 'continued'
        # This process is already handed off before spawn; late Cancel refuses.
        # Do not call cancel synchronously here: prior control lock is held.
        launched.append(kwargs)
        return SimpleNamespace(pid=99999999)
    monkeypatch.setattr(api, 'launch_simulation_worker', inspect_launch)
    fresh = api.continue_simulation_run(tmp_path/'runtime', tmp_path, 'project', attempt)
    with pytest.raises(RuntimeError):
        api.request_simulation_cancel(tmp_path/'runtime', 'project', attempt)
    assert store.read_state().error['continued_to'] == fresh


@pytest.mark.parametrize('verdict', ['alive', 'unknown'])
def test_continue_never_clears_live_or_unknown_current_owner(monkeypatch, tmp_path, verdict):
    from simulation_engine.headless.models import SimulationWorkerIdentity
    attempt, store, launched = _paused_attempt(monkeypatch, tmp_path)
    payload = store.read_input()
    owner = SimulationWorkerIdentity(attempt, 'current-worker', 12345, 1.0, 1.0, 'test-host')
    with api._validated_continuation_store(payload) as continuation:
        continuation.begin_owner_session({'session_id': 'current-session', **owner.to_dict()})
    seen = []
    def liveness(identity, *, run_dir):
        seen.append(identity)
        return SimpleNamespace(status=verdict, reason=verdict)
    monkeypatch.setattr(api, 'simulation_worker_liveness', liveness)
    with pytest.raises(RuntimeError, match='still be executing'):
        api.continue_simulation_run(tmp_path/'runtime', tmp_path, 'project', attempt)
    assert seen == [owner]
    assert len(launched) == 1
    with api._validated_continuation_store(payload) as continuation:
        assert continuation.owner_session()['session_id'] == 'current-session'
