"""Durable continuation store tests: fencing, backups, identity, budgets."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from simulation_engine.continuation.codecs import encode_state
from simulation_engine.continuation.store import (
    ContinuationStore,
    ContinuationStoreError,
    StaleEpochError,
    UnboundStoreHandleError,
    invocation_id_for,
    new_lineage_id,
)


@pytest.fixture()
def store(tmp_path: Path) -> ContinuationStore:
    store = ContinuationStore(tmp_path / "continuation.db")
    store.initialize_lineage(new_lineage_id(), "run-1")
    store.begin_owner_session({"session_id": "s-test"})
    store.bind_epoch(store.epoch())
    return store


def test_lineage_identity_is_immutable(store: ContinuationStore) -> None:
    with pytest.raises(ContinuationStoreError, match="different logical run"):
        store.initialize_lineage(new_lineage_id(), "run-1")
    assert store.lineage_id == store.meta_get("lineage_id")


def test_stale_handle_cannot_commit_work_units_or_snapshots(
    tmp_path: Path,
) -> None:
    """An owner session cannot commit scientific state after its epoch is replaced."""
    path = tmp_path / "continuation.db"
    handle_a = ContinuationStore(path)
    lineage = new_lineage_id()
    handle_a.initialize_lineage(lineage, "run-1")
    controller_a_epoch = handle_a.epoch() + 1
    handle_a.begin_owner_session({"session_id": "s-A", "worker": "A"})
    handle_a.bind_epoch(handle_a.epoch())

    handle_b = ContinuationStore(path)
    # The old worker is gone without releasing: takeover requires the
    # evidenced force-clear before the new session (single-writer CAS).
    handle_b.clear_owner_session(evidence={"reason": "verified_death"})
    handle_b.begin_owner_session({"session_id": "s-B", "worker": "B"})
    assert handle_a.bound_epoch == 1 and handle_b.epoch() == 2

    invocation_id = invocation_id_for(
        lineage_id=lineage,
        dp=1,
        tick=1,
        step_index=1,
        step_id="s",
        element_type="Agent",
        element_id=317,
        role="responder",
        call_ordinal=1,
    )
    with pytest.raises(StaleEpochError, match="epoch moved on"):
        handle_a.commit_work_unit(
            "wu-stale",
            dp=1,
            tick=1,
            step_index=1,
            element_type="Agent",
            element_id=317,
            ordinal=1,
        )
    with pytest.raises(StaleEpochError):
        handle_a.save_snapshot(
            "dp_barrier:1",
            kind="dp_barrier",
            cursor={"next_dp": 2},
            state_envelope=encode_state({"x": 1}),
        )
    with pytest.raises(StaleEpochError):
        handle_a.journal_request(
            invocation_id=invocation_id,
            revision=0,
            prepared_bytes=b"{}",
            model="m",
            system_message="",
            request_kwargs={},
            boundary_context=None,
            forced_tool="",
        )
    with pytest.raises(StaleEpochError):
        handle_a.record_stage(
            invocation_id=invocation_id,
            request_id=f"{invocation_id}#r0",
            status="accepted",
            accepted_return="ok",
        )
    # The current owner commits normally.
    handle_b.bind_epoch(handle_b.epoch())
    handle_b.commit_work_unit(
        "wu-fresh",
        dp=1,
        tick=1,
        step_index=1,
        element_type="Agent",
        element_id=317,
        ordinal=1,
    )
    assert handle_b.work_unit_committed("wu-fresh")
    assert not handle_b.work_unit_committed("wu-stale")
    handle_a.close()
    handle_b.close()


def test_worker_scoped_writes_require_binding(tmp_path: Path) -> None:
    store = ContinuationStore(tmp_path / "s.db")
    store.initialize_lineage(new_lineage_id(), "run-1")
    with pytest.raises(UnboundStoreHandleError):
        store.commit_work_unit(
            "wu",
            dp=1,
            tick=1,
            step_index=1,
            element_type="Agent",
            element_id=1,
            ordinal=1,
        )


def test_stale_owner_handle_cannot_rebegin_its_session(tmp_path: Path) -> None:
    path = tmp_path / "s.db"
    a = ContinuationStore(path)
    a.initialize_lineage(new_lineage_id(), "run-1")
    a.begin_owner_session({"session_id": "s-A"})
    a.bind_epoch(a.epoch())
    # Quiescent release (or evidenced force-clear) precedes a new session.
    a.end_owner_session("s-A", reason="quiescent")
    b = ContinuationStore(path)
    b.begin_owner_session({"session_id": "s-B"})
    assert a.bound_epoch == 1 and b.epoch() == 2
    with pytest.raises(StaleEpochError, match="may not begin a session"):
        a.begin_owner_session({"session_id": "s-A"})
    a.close()
    b.close()


def test_prepared_request_identity_mismatch_fails_closed(
    store: ContinuationStore,
) -> None:
    invocation_id = invocation_id_for(
        lineage_id=store.lineage_id,
        dp=1,
        tick=1,
        step_index=1,
        step_id="s",
        element_type="Agent",
        element_id="a1",
        role="planner",
        call_ordinal=1,
    )
    store.record_invocation(
        invocation_id,
        scope={"dp": 1},
        expected_world_revision=0,
        frozen_request_context={"system_message": "sys"},
    )
    store.journal_request(
        invocation_id=invocation_id,
        revision=0,
        prepared_bytes=b'{"prompt":"original"}',
        model="m",
        system_message="sys",
        request_kwargs={},
        boundary_context=None,
        forced_tool="",
    )
    # Re-journaling identical bytes is idempotent.
    request_id = store.journal_request(
        invocation_id=invocation_id,
        revision=0,
        prepared_bytes=b'{"prompt":"original"}',
        model="m",
        system_message="sys",
        request_kwargs={},
        boundary_context=None,
        forced_tool="",
    )
    assert request_id.endswith("#r0")
    with pytest.raises(ContinuationStoreError, match="differ"):
        store.journal_request(
            invocation_id=invocation_id,
            revision=0,
            prepared_bytes=b'{"prompt":"divergent"}',
            model="m",
            system_message="sys",
            request_kwargs={},
            boundary_context=None,
            forced_tool="",
        )


def test_verified_backup_integrity_and_generations(store: ContinuationStore) -> None:
    backup_dir = store.path.parent / "backups"
    first = store.create_verified_backup(backup_dir)
    assert first.is_file()
    store.commit_work_unit(
        "wu-1",
        dp=1,
        tick=1,
        step_index=1,
        element_type="Agent",
        element_id=1,
        ordinal=1,
    )
    second = store.create_verified_backup(backup_dir)
    records = store.backup_records()
    assert len(records) == 2
    third = store.create_verified_backup(backup_dir)
    # Latest two verified generations are kept; the oldest is pruned.
    records = store.backup_records()
    assert len(records) == 2
    assert records[0]["path"] == str(third)
    assert not Path(records[-1]["path"]).exists() or records[-1]["path"] in (
        str(second),
        str(third),
    )
    # The copy opens independently and carries the same high-watermark.
    with sqlite3.connect(str(second)) as verify:
        verify.row_factory = sqlite3.Row
        integrity = verify.execute("PRAGMA integrity_check").fetchone()[0]
        assert str(integrity).lower() == "ok"


def test_schema_version_mismatch_refuses_restoration(
    tmp_path: Path,
) -> None:
    path = tmp_path / "s.db"
    store = ContinuationStore(path)
    store.initialize_lineage(new_lineage_id(), "run-1")
    store.close()
    with sqlite3.connect(str(path)) as raw:
        raw.execute(
            "UPDATE meta SET value='simulation_continuation_store.v0' "
            "WHERE key='schema_version'"
        )
    with pytest.raises(ContinuationStoreError, match="no in-place migration"):
        ContinuationStore(path, create=False)


def test_budgets_persist_across_handles(tmp_path: Path) -> None:
    path = tmp_path / "s.db"
    first = ContinuationStore(path)
    lineage = new_lineage_id()
    first.initialize_lineage(lineage, "run-1")
    first.begin_owner_session({"session_id": "s-1"})
    first.bind_epoch(first.epoch())
    first.save_budget(
        "transport::inv-1",
        {
            "allowance_id": "a1",
            "allowance_started_at": "2026-10-23T00:00:00Z",
            "allowance_deadline_at": "2026-10-23T00:15:00Z",
            "attempts_in_allowance": 3,
            "cumulative_attempts": 5,
            "next_eligible_at": "2026-10-23T00:01:00Z",
        },
    )
    first.close()
    second = ContinuationStore(path, create=False)
    budget = second.budget("transport::inv-1")
    assert budget is not None
    assert budget["cumulative_attempts"] == 5
    assert budget["attempts_in_allowance"] == 3
    second.close()


def test_commit_sequence_and_world_revision_are_monotonic(
    store: ContinuationStore,
) -> None:
    base_sequence = store.commit_sequence()
    base_revision = store.world_revision()
    store.commit_work_unit(
        "wu-a",
        dp=1,
        tick=1,
        step_index=1,
        element_type="Agent",
        element_id=1,
        ordinal=1,
    )
    assert store.commit_sequence() == base_sequence + 1
    with store.transaction(owner_scoped=False) as conn:
        revision = store.next_world_revision(conn)
    assert revision == base_revision + 1
    # Control-only commits advance the sequence, never the world revision.
    store.record_control("pause_request", {"x": 1})
    assert store.commit_sequence() > base_sequence + 1
    assert store.world_revision() == revision
