"""Content, lifecycle and UI regression checks for saved-session reuse."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from reflection_engine.Reflection_engine_UI import saved_sessions as sessions
from reflection_engine.Reflection_engine_UI import state
from reflection_engine.Reflection_engine_main.headless_worker.api import ReflectionHeadlessAPI
from reflection_engine.Reflection_engine_main.headless_worker.models import ReflectionAttemptHandle
from reflection_engine.Reflection_engine_main.reflection_execution_store import ReflectionExecutionStore
from reflection_engine.Reflection_engine_main.llm_client import ReflectionLLMClient
from reflection_engine.Reflection_engine_main.reflection_run_store import ReflectionRunStore
from reflection_engine.Reflection_engine_main.reflection_upload import make_file_hash, parse_reflection_upload
from reflection_engine.Reflection_engine_main.regression_csv_export import build_reflection_regression_csv
from reflection_engine.tests.test_reflection_v3_measurement import (
    _apply_all_controls, _configuration, _measurement, _synthetic_payload,
)


UI_ROOT = Path(__file__).resolve().parents[1] / "Reflection_engine_UI"


@pytest.fixture(scope="module")
def source():
    payload = _synthetic_payload()
    return payload, _measurement(payload)


def create_run(root, source, name="one", *, completed=False):
    payload, _ = deepcopy(source)
    payload["run_id"] = name
    measurement = _measurement(payload)
    store = ReflectionRunStore(root)
    draft = store.create_measurement_draft(
        run_id=name, uploaded_file_name=f"{name}.json", uploaded_file_hash="fixture-hash",
        uploaded_json=payload, source_uploaded_json=payload, measurement=measurement,
    )
    if completed:
        draft = _apply_all_controls(store, draft, measurement)
        return store, store.finalize_measurement_draft(name, expected_revision=draft.revision)
    return store, draft


@pytest.fixture
def session_state(monkeypatch):
    values = {}
    monkeypatch.setattr(st, "session_state", values)
    state.init_state()
    return values


def hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*.json")}


@pytest.mark.parametrize("draft", [True, False])
def test_cold_warm_content_and_call_counts(tmp_path, source, session_state, monkeypatch, draft):
    store, expected = create_run(tmp_path, source, completed=not draft)
    before = hashes(tmp_path)
    method = "load_measurement_draft" if draft else "load_run"
    load = Mock(wraps=getattr(store, method))
    build = Mock(wraps=sessions.ActiveReflectionView.build)
    monkeypatch.setattr(store, method, load)
    monkeypatch.setattr(sessions.ActiveReflectionView, "build", build)
    monkeypatch.setattr(ReflectionHeadlessAPI, "start", Mock(side_effect=AssertionError("worker launch")))
    monkeypatch.setattr(ReflectionHeadlessAPI, "continue_execution", Mock(side_effect=AssertionError("worker resume")))
    model = Mock(side_effect=AssertionError("model request"))
    monkeypatch.setattr(ReflectionLLMClient, "from_config", model)
    first = sessions.prepare_saved_session(store, expected.run_id, draft=draft)
    assert first.record == expected
    sessions.activate_saved_session(first)
    session_state["cohort_builder_edits"] = {"unapplied": {"context_controls": {"tick": True}}}
    for _ in range(3):
        again = sessions.prepare_saved_session(store, expected.run_id, draft=draft)
        assert again is first
        sessions.activate_saved_session(again, reset=False)
    assert session_state["cohort_builder_edits"] == {"unapplied": {"context_controls": {"tick": True}}}
    assert load.call_count == 1
    assert build.call_count == (0 if draft else 1)
    model.assert_not_called()
    if not draft:
        assert first.view.result == expected.result
        assert first.view.measurement == expected.measurement
        assert first.view.run_id == expected.run_id
    assert hashes(tmp_path) == before


def test_storage_roots_are_part_of_identity(tmp_path, source, session_state):
    left, a = create_run(tmp_path / "left", source)
    right, b = create_run(tmp_path / "right", source, completed=True)
    first = sessions.prepare_saved_session(left, "one", draft=True)
    second = sessions.prepare_saved_session(right, "one", draft=False)
    assert first.record.run_dir == a.run_dir
    assert second.record.run_dir == b.run_dir
    sessions.invalidate_saved_session(left, "one")
    assert list(session_state[sessions.CACHE_KEY]) == [second.identity]


def test_external_revision_refreshes_active_state(tmp_path, source, session_state):
    store, draft = create_run(tmp_path, source)
    sessions.activate_saved_session(sessions.prepare_saved_session(store, "one", draft=True))
    session_state["cohort_builder_edits"] = {"old": "unapplied"}
    updated = store.apply_measurement_controls(
        "one", agent_type="Citizen", configuration=_configuration(draft.measurement, "Citizen"),
        expected_revision=draft.revision,
    )
    record = sessions.activate_saved_session(
        sessions.prepare_saved_session(store, "one", draft=True), reset=False,
    )
    assert record == updated
    assert session_state["measurement_draft"].revision == updated.revision
    assert session_state["cohort_builder_edits"] == {}


def test_switching_isolated_snapshots_and_lru(tmp_path, source, session_state, monkeypatch):
    store, a = create_run(tmp_path, source, "a", completed=True)
    _, b = create_run(tmp_path, source, "b", completed=True)
    _, c = create_run(tmp_path, source, "c", completed=True)
    load = Mock(wraps=store.load_run)
    monkeypatch.setattr(store, "load_run", load)
    first = sessions.prepare_saved_session(store, "a", draft=False)
    sessions.activate_saved_session(first)
    first.record.cohort_results.clear()  # Simulate a consumer editing its active copy.
    for name in ("b", "a"):
        bundle = sessions.prepare_saved_session(store, name, draft=False)
        sessions.activate_saved_session(bundle)
    assert bundle.record == a
    assert bundle.view.run_id == "a"
    assert bundle.view.result == a.result
    assert load.call_count == 2
    sessions.activate_saved_session(sessions.prepare_saved_session(store, "c", draft=False))
    assert len(session_state[sessions.CACHE_KEY]) == 2
    sessions.prepare_saved_session(store, "b", draft=False)
    assert load.call_count == 4  # b was evicted, a was most recently used.


@pytest.mark.parametrize("target", ["artifact", "uploaded_content"])
def test_same_size_same_timestamp_tampering_never_hits(tmp_path, source, session_state, target):
    store, record = create_run(tmp_path, source, completed=True)
    bundle = sessions.prepare_saved_session(store, "one", draft=False)
    sessions.activate_saved_session(bundle)
    path = record.run_dir / f"run_one_{target}.json"
    stat = path.stat()
    data = path.read_bytes()
    field = b'"measurement_sha256": "' if target == "artifact" else b'"source_json_sha256": "'
    position = data.index(field) + len(field)
    replacement = b"0" if data[position:position+1] != b"0" else b"1"
    path.write_bytes(data[:position] + replacement + data[position+1:])
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError):
        sessions.prepare_saved_session(store, "one", draft=False)
    assert not session_state[sessions.CACHE_KEY]
    assert sessions.ACTIVE_KEY not in session_state


@pytest.mark.parametrize("damage", ["delete", "corrupt", "redesign"])
def test_unavailable_content_invalidates(tmp_path, source, session_state, damage):
    store, record = create_run(tmp_path, source, completed=True)
    sessions.activate_saved_session(sessions.prepare_saved_session(store, "one", draft=False))
    if damage == "delete":
        record.artifact_path.unlink()
    elif damage == "corrupt":
        record.artifact_path.write_text("{")
    else:
        store.restart_measurement_controls("one", expected_revision=record.revision)
    with pytest.raises((OSError, ValueError)):
        sessions.prepare_saved_session(store, "one", draft=False)
    assert not session_state[sessions.CACHE_KEY]
    assert sessions.ACTIVE_KEY not in session_state


@pytest.mark.parametrize("always_changing", [False, True])
def test_replacement_during_load_retries_once(tmp_path, source, session_state, monkeypatch, always_changing):
    store, record = create_run(tmp_path, source)
    original = store.load_measurement_draft
    calls = []
    def changing(run_id):
        loaded = original(run_id)
        calls.append(run_id)
        if len(calls) == 1 or always_changing:
            with record.draft_path.open("a") as handle:
                handle.write(" ")
        return loaded
    monkeypatch.setattr(store, "load_measurement_draft", changing)
    if always_changing:
        with pytest.raises(ValueError, match="changing"):
            sessions.prepare_saved_session(store, "one", draft=True)
        assert not session_state[sessions.CACHE_KEY]
    else:
        assert sessions.prepare_saved_session(store, "one", draft=True).record == record
    assert len(calls) == 2


def test_lifecycle_matches_uncached_and_exports(tmp_path, source, session_state):
    cached, original = create_run(tmp_path / "cached", source)
    shutil.copytree(cached.base_dir, tmp_path / "uncached")
    uncached = ReflectionRunStore(tmp_path / "uncached")
    before_measurement = deepcopy(original.measurement)

    def load(store, *, draft=True):
        if store is cached:
            return sessions.activate_saved_session(
                sessions.prepare_saved_session(store, "one", draft=draft), reset=False,
            )
        return store.load_measurement_draft("one") if draft else store.load_run("one")

    for store in (cached, uncached):
        draft = load(store)
        applied = _apply_all_controls(store, draft, draft.measurement)
        if store is cached:
            state.set_reflection_draft(applied)
            assert not session_state[sessions.CACHE_KEY]
        draft = load(store)
        type_id = next(iter(draft.agent_type_states))
        cleared = store.clear_measurement_controls("one", agent_type_id=type_id, expected_revision=draft.revision)
        if store is cached:
            state.set_reflection_draft(cleared)
        draft = load(store)
        reset = store.reset_measurement_controls("one", expected_revision=draft.revision)
        if store is cached:
            state.load_reflection_draft(reset)
        with pytest.raises(ValueError, match="changed since"):
            store.apply_measurement_controls(
                "one", agent_type="Citizen", configuration=_configuration(draft.measurement, "Citizen"),
                expected_revision=draft.revision,
            )
        draft = load(store)
        applied = _apply_all_controls(store, draft, draft.measurement)
        completed = store.finalize_measurement_draft("one", expected_revision=applied.revision)
        if store is cached:
            state.load_reflection_run(completed)
        completed = load(store, draft=False)
        restarted = store.restart_measurement_controls("one", expected_revision=completed.revision)
        if store is cached:
            state.load_reflection_draft(restarted)
        draft = load(store)
        applied = _apply_all_controls(store, draft, draft.measurement)
        completed = store.finalize_measurement_draft("one", expected_revision=applied.revision)
        if store is cached:
            state.load_reflection_run(completed)
    left, right = load(cached, draft=False), load(uncached, draft=False)
    assert left.measurement == right.measurement == before_measurement
    assert left.cohort_results == right.cohort_results
    assert left.result == right.result
    assert left.revision == right.revision
    exports = [build_reflection_regression_csv(
        reflection_run_id=r.run_id, uploaded_json=r.uploaded_json, measurement=r.measurement,
    ).content for r in (left, right)]
    assert exports[0] == exports[1]


def test_upload_preview_retains_current_and_discards_failed_replacement(session_state):
    parse = Mock(side_effect=lambda digest, name, raw: SimpleNamespace(name=name, raw=raw))
    summarize = Mock(return_value=[{"Responses": 12}])
    arguments = dict(parse=parse, summarize=summarize)
    first = sessions.upload_preview("hash-a", "a.json", b"a", **arguments)
    assert sessions.upload_preview("hash-a", "a.json", b"a", **arguments) == first
    assert parse.call_count == summarize.call_count == 1
    renamed = sessions.upload_preview("hash-a", "renamed.json", b"a", **arguments)
    assert renamed[0].name == "renamed.json"
    parse.side_effect = ValueError("invalid upload")
    with pytest.raises(ValueError):
        sessions.upload_preview("hash-b", "b.json", b"bad", **arguments)
    assert "_reflection_upload_preview" not in session_state
    parse.side_effect = lambda *args: SimpleNamespace()
    sessions.upload_preview("hash-c", "c.json", b"c", **arguments)
    sessions.clear_upload_preview()
    assert "_reflection_upload_preview" not in session_state


def test_real_upload_preview_is_identical_to_uncached_parser(source, session_state):
    payload, _ = source
    raw = json.dumps(payload).encode()
    digest = make_file_hash(raw)
    expected = parse_reflection_upload(raw, "source.json")
    parse = Mock(side_effect=lambda file_hash, name, data: parse_reflection_upload(data, name))
    summarize = Mock(return_value=[{"Responses": expected.answer_count}])
    actual, counts = sessions.upload_preview(digest, "source.json", raw, parse=parse, summarize=summarize)
    again, repeated_counts = sessions.upload_preview(digest, "source.json", raw, parse=parse, summarize=summarize)
    assert actual == expected
    assert again is actual
    assert counts == repeated_counts == [{"Responses": expected.answer_count}]
    assert parse.call_count == summarize.call_count == 1


@pytest.mark.parametrize("status", ["running", "failed", "cancelled", "completed"])
def test_progress_cursor_scoped_to_attempt_and_advances_only_on_success(session_state, status):
    api = SimpleNamespace(read_attempt=Mock(return_value=SimpleNamespace(
        state=SimpleNamespace(status=status, committed_sequence=7),
    )))
    sessions.read_attempt_since_last(api, "execution-a", "attempt-a")
    api.read_attempt.assert_called_with("execution-a", "attempt-a", after_sequence=0)
    sessions.read_attempt_since_last(api, "execution-a", "attempt-a")
    api.read_attempt.assert_called_with("execution-a", "attempt-a", after_sequence=7)
    api.read_attempt.side_effect = OSError("temporarily unavailable")
    with pytest.raises(OSError):
        sessions.read_attempt_since_last(api, "execution-a", "attempt-a")
    assert session_state["_reflection_progress_cursor"] == (("execution-a", "attempt-a"), 7)
    api.read_attempt.side_effect = None
    sessions.read_attempt_since_last(api, "execution-b", "attempt-b")
    api.read_attempt.assert_called_with("execution-b", "attempt-b", after_sequence=0)


@pytest.fixture
def ui_store(tmp_path, source, monkeypatch):
    store, completed = create_run(tmp_path, source, "done", completed=True)
    _, draft = create_run(tmp_path, source, "draft")
    original = ReflectionRunStore.__init__
    def init(self, base_dir=None, **kwargs):
        original(self, store.base_dir if base_dir is None else base_dir, **kwargs)
    monkeypatch.setattr(ReflectionRunStore, "__init__", init)
    monkeypatch.setattr(ReflectionHeadlessAPI, "read_active", lambda self: None)
    monkeypatch.setattr(ReflectionExecutionStore, "list", lambda self, **kw: [])
    monkeypatch.setattr(ReflectionHeadlessAPI, "start", Mock(side_effect=AssertionError("model work")))
    monkeypatch.setattr(ReflectionHeadlessAPI, "continue_execution", Mock(side_effect=AssertionError("model work")))
    return store, completed, draft


def test_landing_open_callback_renders_once_and_failed_open_keeps_selection(ui_store, monkeypatch):
    store, completed, draft = ui_store
    from reflection_engine.Reflection_engine_main.llm import llm_config_panel_reflection as panel
    monkeypatch.setattr(st, "switch_page", Mock())
    forbidden = Mock(side_effect=AssertionError("Saved dashboard selection hydrated the source"))
    monkeypatch.setattr(sessions, "prepare_saved_session", forbidden)
    monkeypatch.setattr(ReflectionRunStore, "load_measurement_draft", forbidden)
    monkeypatch.setattr(ReflectionRunStore, "load_run", forbidden)
    renders = []
    monkeypatch.setattr(panel, "render_reflection_llm_configuration", lambda: renders.append(1) or {})
    app = AppTest.from_file(str(UI_ROOT / "reflection_landing.py"), default_timeout=20).run()
    renders.clear()
    app.button(key="open_run_done").click().run()
    assert not list(app.exception)
    assert renders == [1]
    assert app.session_state["reflection_output_run"] == completed.run_id
    assert app.session_state["active_reflection_view"] is None
    assert app.session_state["measurement"] is None
    assert not app.button(key="open_run_done").disabled
    route = store.base_dir / "dashboard" / f"reflection-{draft.run_id}" / "binding.json"
    route.parent.mkdir(parents=True, exist_ok=True)
    route.write_text('{"kind":"reflection","key":"another"}')
    app.button(key="open_draft_draft").click().run()
    assert not list(app.exception)
    assert app.session_state["reflection_output_run"] == completed.run_id
    assert any("could not be opened" in caption.value for caption in app.caption)
    st.switch_page.assert_called_once_with("pages/reflection_dashboard.py")
    forbidden.assert_not_called()


def test_landing_delete_keeps_confirmation_and_invalidates_selection(ui_store, monkeypatch):
    monkeypatch.setattr(st, "switch_page", Mock())
    store, completed, _ = ui_store
    app = AppTest.from_file(str(UI_ROOT / "reflection_landing.py"), default_timeout=20).run()
    app.button(key="open_run_done").click().run()
    app.button(key="delete_run_done").click().run()
    assert completed.artifact_path.exists()
    app.button(key="cancel_delete_done").click().run()
    assert completed.artifact_path.exists()
    app.button(key="delete_run_done").click().run()
    app.button(key="confirm_delete_done").click().run()
    assert not list(app.exception)
    assert not completed.run_dir.exists()
    assert app.session_state["reflection_output_run"] is None
    assert app.session_state["selected_run"] is None
    assert app.session_state["active_reflection_view"] is None
    assert not app.session_state[sessions.CACHE_KEY]


@pytest.mark.parametrize("status", ["running", "failed", "cancelled", "completed"])
def test_landing_worker_snapshots_and_terminal_handoff(ui_store, monkeypatch, status):
    from reflection_engine.Reflection_engine_UI.run_progress import build_context, initial_snapshot
    store, _, draft = ui_store
    handle = ReflectionAttemptHandle("draft", "attempt-one", "worker-one")
    snapshot = initial_snapshot(build_context(
        file_name="draft.json", answer_count=12, cohort_count=3, agent_type_count=3,
        provider="fixture", model="fixture", run_id="draft",
    ))
    active = [True]
    monkeypatch.setattr(ReflectionHeadlessAPI, "read_active", lambda self: handle if active[0] else None)
    reads = []
    def read(self, execution_id, attempt_id, after_sequence=0, *, include_events=True):
        assert not include_events
        reads.append((execution_id, attempt_id, after_sequence))
        terminal = status != "running"
        if terminal:
            active[0] = False
        return SimpleNamespace(health="terminal" if terminal else "healthy", state=SimpleNamespace(
            status=status, revision=1, committed_sequence=9, progress_snapshot=snapshot,
            publication_closed=False, cancellation_requested=False, is_terminal=terminal,
        ))
    monkeypatch.setattr(ReflectionHeadlessAPI, "read_attempt", read)
    app = AppTest.from_file(str(UI_ROOT / "reflection_landing.py"), default_timeout=20).run()
    assert not list(app.exception)
    assert reads == [("draft", "attempt-one", 0)]
    assert app.session_state["reflection_run_progress_snapshot"] == snapshot
    if status == "completed":
        assert app.session_state["reflection_output_run"] == draft.run_id
        assert app.session_state["measurement"] is None
    elif status in {"failed", "cancelled"}:
        assert app.session_state["active_reflection_execution_id"] is None
        assert app.session_state["selected_draft_run_id"] is None
