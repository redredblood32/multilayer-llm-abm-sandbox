from __future__ import annotations

from copy import deepcopy
import gc
import weakref
from typing import Any

import pytest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs.topology_action_transaction import (
    LazyRollbackTransaction,
)


class _WeakPayload:
    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values


def test_constructor_and_repeated_begin_copy_counts_are_deterministic() -> None:
    copy_count = 0
    source = _WeakPayload({"topology": [1, 2, 3]})

    def counted_copy(value: Any) -> Any:
        nonlocal copy_count
        copy_count += 1
        return deepcopy(value)

    transaction = LazyRollbackTransaction(
        capture_payload=lambda: source,
        commit_action=lambda: None,
        restore_payload=lambda _snapshot: None,
        copier=counted_copy,
    )

    assert copy_count == 0
    assert transaction.active is False
    transaction.begin()
    transaction.begin()
    transaction.begin()

    assert copy_count == 1
    assert transaction.active is True


@pytest.mark.parametrize("finish", ["commit", "rollback"])
def test_snapshot_is_released_after_transaction_finishes(finish: str) -> None:
    snapshot_refs: list[weakref.ReferenceType[_WeakPayload]] = []

    def tracked_copy(value: _WeakPayload) -> _WeakPayload:
        snapshot = deepcopy(value)
        snapshot_refs.append(weakref.ref(snapshot))
        return snapshot

    transaction = LazyRollbackTransaction(
        capture_payload=lambda: _WeakPayload({"topology": [1, 2, 3]}),
        commit_action=lambda: None,
        restore_payload=lambda _snapshot: None,
        copier=tracked_copy,
    )
    transaction.begin()
    assert snapshot_refs[0]() is not None

    getattr(transaction, finish)()
    gc.collect()

    assert transaction.active is False
    assert snapshot_refs[0]() is None


def test_mutation_and_commit_failures_restore_the_composite_payload() -> None:
    live = {
        "canonical": {"nodes": ["agent-001"]},
        "legacy": {"layers": [1]},
        "widgets": {"selection": ["agent-001"]},
    }
    expected = deepcopy(live)
    commit_errors: list[str] = []

    def restore(snapshot: _WeakPayload) -> None:
        live.clear()
        live.update(snapshot.values)

    transaction = LazyRollbackTransaction(
        capture_payload=lambda: _WeakPayload(live),
        commit_action=lambda: (_ for _ in ()).throw(RuntimeError("commit")),
        restore_payload=restore,
        on_commit_error=lambda exc: commit_errors.append(str(exc)),
    )
    transaction.begin()
    live["canonical"]["nodes"].append("agent-002")
    live["legacy"]["layers"].append(2)
    live["widgets"]["new"] = True

    assert transaction.commit() is False
    assert live == expected
    assert commit_errors == ["commit"]
    assert transaction.active is False

    transaction.begin()
    live["canonical"]["nodes"].clear()
    live["new_session_key"] = {"created": True}
    assert transaction.rollback() is True

    assert live == expected
    assert "new_session_key" not in live
    assert transaction.active is False


def test_capture_failure_does_not_leave_a_partial_transaction() -> None:
    transaction = LazyRollbackTransaction(
        capture_payload=lambda: (_ for _ in ()).throw(RuntimeError("capture")),
        commit_action=lambda: None,
        restore_payload=lambda _snapshot: None,
    )

    with pytest.raises(RuntimeError, match="capture"):
        transaction.begin()

    assert transaction.active is False


def test_no_action_full_and_micro_renderers_never_begin_or_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = pte.build_default_state()
    counters = {"begin": 0, "commit": 0, "rollback": 0}

    def increment(key: str) -> None:
        counters[key] += 1

    hooks = pte.TopologyActionHooks(
        begin=lambda: increment("begin"),
        commit=lambda: increment("commit"),
        rollback=lambda: increment("rollback"),
    )

    class FakeStreamlit:
        session_state: dict[str, Any] = {}

    monkeypatch.setattr(
        pte,
        "_render_layer_visibility_control",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        pte,
        "_render_layer_action_tools",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        pte,
        "_render_edge_tools",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        pte,
        "_render_removal_tools",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        pte,
        "_render_toolbox",
        lambda *_args, **_kwargs: None,
    )

    pte.render_layer_visibility_controls(FakeStreamlit, state, action_hooks=hooks)
    pte.render_layer_action_controls(FakeStreamlit, state, action_hooks=hooks)
    pte.render_edge_action_controls(FakeStreamlit, state, action_hooks=hooks)
    pte.render_removal_action_controls(FakeStreamlit, state, action_hooks=hooks)
    pte.render_topology_toolbox(FakeStreamlit, state, action_hooks=hooks)

    assert counters == {"begin": 0, "commit": 0, "rollback": 0}


def test_visibility_action_uses_one_begin_and_one_commit() -> None:
    state = pte.build_default_state()
    second_layer = pte.add_layer(state)
    pte.set_full_view(state)
    counters = {"begin": 0, "commit": 0, "rollback": 0}

    def increment(key: str) -> None:
        counters[key] += 1

    hooks = pte.TopologyActionHooks(
        begin=lambda: increment("begin"),
        commit=lambda: increment("commit"),
        rollback=lambda: increment("rollback"),
    )

    class FakeStreamlit:
        session_state = {pte.VISIBLE_LAYERS_WIDGET_KEY: [second_layer.layer_id]}

        @classmethod
        def multiselect(cls, _label: str, **_kwargs: Any) -> list[int]:
            return [second_layer.layer_id]

        @staticmethod
        def button(_label: str, **_kwargs: Any) -> bool:
            return True

        @staticmethod
        def caption(_message: str) -> None:
            return None

        @staticmethod
        def rerun() -> None:
            return None

    pte.render_layer_visibility_controls(
        FakeStreamlit,
        state,
        action_hooks=hooks,
    )

    assert state.visible_layer_ids == {second_layer.layer_id}
    assert counters == {"begin": 1, "commit": 1, "rollback": 0}


def test_mid_mutation_exception_invokes_rollback_before_error_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = pte.build_default_state()
    second_layer = pte.add_layer(state)
    pte.set_full_view(state)
    before = deepcopy(state)
    restored_before_notice: list[bool] = []

    def begin() -> None:
        return None

    def rollback() -> None:
        state.__dict__.clear()
        state.__dict__.update(deepcopy(before.__dict__))
        restored_before_notice.append(pte.NOTICE_KEY not in FakeStreamlit.session_state)

    hooks = pte.TopologyActionHooks(
        begin=begin,
        commit=lambda: pytest.fail("commit must not run"),
        rollback=rollback,
    )

    def fail_after_mutation(
        candidate: pte.TopologyEditorState,
        visible_ids: Any,
    ) -> None:
        candidate.visible_layer_ids = set(visible_ids)
        raise RuntimeError("mid-mutation")

    monkeypatch.setattr(pte, "set_visible_layers", fail_after_mutation)

    class FakeStreamlit:
        session_state = {pte.VISIBLE_LAYERS_WIDGET_KEY: [second_layer.layer_id]}

        @classmethod
        def multiselect(cls, _label: str, **_kwargs: Any) -> list[int]:
            return [second_layer.layer_id]

        @staticmethod
        def button(_label: str, **_kwargs: Any) -> bool:
            return True

        @staticmethod
        def caption(_message: str) -> None:
            return None

        @staticmethod
        def rerun() -> None:
            return None

    pte.render_layer_visibility_controls(
        FakeStreamlit,
        state,
        action_hooks=hooks,
    )

    assert state == before
    assert restored_before_notice == [True]
    assert FakeStreamlit.session_state[pte.NOTICE_KEY]["level"] == "error"


def test_overlapping_toolbox_sessions_own_their_cover_commit_and_widget_keys():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    first_showing, second_showing, first_finished = Event(), Event(), Event()

    def add(prefix, showing, wait_for):
        events = []
        session = {}
        def show():
            showing.set()
            assert wait_for.wait(10)
            events.append("show")

        def commit():
            events.append("commit")
            return True

        hooks = pte.TopologyActionHooks(
            lambda: events.append("begin"), commit, lambda: pytest.fail("rollback")
        )
        cover = SimpleNamespace(show=show, finish=lambda carry: events.append(("finish", carry)))
        ui = SimpleNamespace(session_state=session, button=lambda *a, **kw: True, rerun=lambda: None)
        state = pte.build_default_state()
        pte.render_add_layer_control(ui, state, key_prefix=prefix, action_hooks=hooks, action_cover=cover)
        return events, session

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(add, "first", first_showing, second_showing)
        assert first_showing.wait(10)
        second = workers.submit(add, "second", second_showing, first_finished)
        try:
            first_result = first.result(timeout=10)
        finally:
            first_finished.set()
        second_result = second.result(timeout=10)

    for prefix, (events, session) in (("first", first_result), ("second", second_result)):
        assert events == ["show", "begin", "commit", ("finish", True)]
        assert session[f"{prefix}_notice"]["level"] == "success"
        assert all(key.startswith(f"{prefix}_") for key in session)
