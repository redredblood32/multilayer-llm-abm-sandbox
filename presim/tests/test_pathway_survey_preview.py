import asyncio
import copy
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import tiktoken

from pre_simulation.pathway_builder.survey import response_preview as preview
from pre_simulation.pathway_builder.survey.live_view import assign_slots, merge_preview, progress_signature
from pre_simulation.pathway_builder.llm.preview_context import ObservedClient, preview_scope, preview_role
from pre_simulation.pathway_builder.survey.api import read_survey_response_previews
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json
from test_pathway_survey import setup_run, Harness


def writer(tmp_path):
    obj = preview.ResponsePreviewWriter(tmp_path, project_id="1", sim_id="sim_1", attempt_id="attempt_1", agent_ids=["A", "B"])
    obj.encoder = tiktoken.get_encoding("cl100k_base")
    return obj


def event(text, aid="A", call="c1", status="streaming", role="responder", qid="Q1"):
    return dict(project_id="1", sim_id="sim_1", attempt_id="attempt_1", agent_id=aid,
                question_id=qid, call_id=call, call_number=1, role=role, text=text, status=status)


def test_per_agent_and_planner_windows_unicode_and_snapshot_identity(tmp_path):
    obj = writer(tmp_path)
    for aid in ("A", "B", None):
        for _ in range(5):
            obj.submit(event((str(aid) + "🌏中文 ") * 400, aid=aid, call=str(aid)))
        obj.submit(event("", aid=aid, call=str(aid), status="received"))
    obj._publish(obj._drain())
    for aid in ("A", "B", None):
        read = preview.read_preview(tmp_path, project_id="1", sim_id="sim_1", attempt_id="attempt_1", agent_id=aid)
        data = read["snapshot"]
        assert 0 < data["token_count"] <= 2000
        assert all(e["agent_id"] == aid and e["status"] == "received" for e in data["entries"])
        assert "�" not in json.dumps(data, ensure_ascii=False)
        assert not preview.read_preview(tmp_path, project_id="1", sim_id="wrong", attempt_id="attempt_1", agent_id=aid)["snapshot"]


def test_callback_never_waits_on_disk_or_queue_lock_and_stop_does_not_join(tmp_path, monkeypatch):
    obj = writer(tmp_path)
    started, release = threading.Event(), threading.Event()
    def stalled(*args):
        started.set()
        release.wait(3)
    monkeypatch.setattr(preview, "atomic_write_json", stalled)
    obj.start()
    obj.submit(event("first"))
    assert started.wait(2)
    begin = time.monotonic()
    obj.lock.acquire()
    try:
        for _ in range(200):
            obj.submit(event("skipped"))
    finally:
        obj.lock.release()
    obj.stop()
    assert time.monotonic() - begin < .2
    assert obj.dropped["A"] == 200
    release.set()


def test_failed_stream_write_does_not_block_other_agents_and_recovers(tmp_path, monkeypatch):
    obj = writer(tmp_path)
    original = preview.atomic_write_json
    def fail_a(path, data):
        if data["agent_id"] == "A":
            raise OSError("disk failure")
        original(path, data)
    monkeypatch.setattr(preview, "atomic_write_json", fail_a)
    obj.submit(event("A text")); obj.submit(event("B text", aid="B"))
    obj._publish(obj._drain())
    assert preview.preview_path(tmp_path, "B").exists()
    assert not preview.preview_path(tmp_path, "A").exists()
    monkeypatch.setattr(preview, "atomic_write_json", original)
    obj._publish(obj._drain())
    assert preview.preview_path(tmp_path, "A").exists()


def test_overflow_is_bounded_and_reported_on_affected_stream(tmp_path):
    obj = writer(tmp_path)
    for _ in range(300):
        obj.submit(event("x" * 10000))
    assert len(obj.queue) == preview.QUEUE_CAPACITY
    obj._publish(obj._drain())
    data = json.loads(preview.preview_path(tmp_path, "A").read_text())
    assert data["dropped_updates"] > 0 and data["token_count"] <= 2000


def test_role_and_question_identity_is_bound_in_executor_thread():
    events, barrier = [], threading.Barrier(2)
    class Client:
        model = "configured model"
        def generate(self, prompt, *, on_text_delta=None):
            on_text_delta(prompt)
            return prompt
    def run(aid):
        client = ObservedClient(Client(), events.append, "responder")
        assert client.model == "configured model"
        with preview_scope(project_id="1", sim_id="sim_1", attempt_id="attempt_1", agent_id=aid, question_id="Q1"):
            barrier.wait()
            client.generate(aid + " response")
            client.generate(aid + " correction")
            with preview_role("memory_summary"):
                client.generate(aid + " summary")
        with preview_scope(project_id="1", sim_id="sim_1", attempt_id="attempt_1", agent_id=aid, question_id="Q2"):
            client.generate(aid + " next question")
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(run, ["A", "B"]))
    text = [e for e in events if e["text"]]
    assert all(e["text"].startswith(e["agent_id"]) for e in text)
    assert len({e["call_id"] for e in text}) == 8
    assert sorted(e["call_number"] for e in text if e["agent_id"] == "A" and e["role"] == "responder") == [1, 1, 2]
    assert len([e for e in text if e["role"] == "memory_summary"]) == 2
    assert all(e["status"] == "received" for e in events if not e["text"] and e["status"] != "streaming")


def test_broken_call_marks_preview_incomplete_and_propagates_error():
    events = []
    class Client:
        def generate(self, prompt, on_text_delta):
            on_text_delta("partial")
            raise RuntimeError("broken stream")
    client = ObservedClient(Client(), events.append, "decomposition")
    with pytest.raises(RuntimeError, match="broken"):
        with preview_scope(agent_id="A", question_id="Q1"):
            client.generate("not logged")
    assert events[-1]["status"] == "incomplete"
    assert "not logged" not in json.dumps(events)


def test_stable_slots_odd_population_and_replacement():
    slots = assign_slots([], ["A", "B", "C"])
    assert slots == ["A", "B", "C"]
    assert assign_slots(slots, ["B", "C", "D"]) == ["D", "B", "C"]
    assert assign_slots(slots, ["C"]) == [None, None, "C"]
    assert assign_slots(slots, []) == []


def test_preview_retains_last_good_snapshot_and_ignores_old_revision():
    previous = {"revision": 3, "entries": [event("kept")]}
    for read in ({"snapshot": None, "unavailable": True}, {"snapshot": {"revision": 2}, "unavailable": False}):
        result = merge_preview(previous, read)
        assert result["revision"] == 3 and result["entries"][0]["text"] == "kept"
        assert "Agent A · Q1 · Responder · call 1" in result["entries"][0]["label"]
    assert progress_signature({"question_index": 2, "phase": "answering"}) == progress_signature({"phase": "answering", "question_index": 2})


def test_read_only_batch_does_not_open_store_or_reconcile(tmp_path, monkeypatch):
    from pre_simulation.pathway_builder.survey import api
    monkeypatch.setattr(api, "survey_root", lambda *args: tmp_path)
    monkeypatch.setattr(api, "get_store", lambda *args: pytest.fail("full store read"))
    monkeypatch.setattr(api, "reconcile_survey", lambda *args: pytest.fail("reconciliation"))
    directory = tmp_path / "runs/sim_1/attempts/attempt_1"
    obj = writer(directory); obj.submit(event("data")); obj._publish(obj._drain())
    result = read_survey_response_previews(None, "1", "sim_1", "attempt_1", ["A", "B"], True)
    assert result["agents"]["A"]["snapshot"]["entries"][0]["text"] == "data"
    assert result["agents"]["B"]["snapshot"] is None
    assert result["planner"]["snapshot"] is None
    preview.preview_path(directory, "A").write_text("bad JSON")
    assert read_survey_response_previews(None, "1", "sim_1", "attempt_1", ["A"])["agents"]["A"]["unavailable"]


def test_real_coordinator_finishes_while_preview_disk_is_stalled(tmp_path, monkeypatch):
    _, _, store, payload, _ = setup_run(tmp_path, monkeypatch, n=2, concurrency=2)
    harness = Harness(monkeypatch, store, payload)
    started, release = threading.Event(), threading.Event()
    def stalled(*args):
        started.set(); release.wait(4)
    monkeypatch.setattr(preview, "atomic_write_json", stalled)
    original = harness.dependencies
    def dependencies(aid, callback):
        deps = original(aid, callback)
        generate = deps.chat_client.generate
        def streaming(prompt, on_text_delta=None, **kwargs):
            response = generate(prompt, **kwargs)
            on_text_delta(response)
            assert started.wait(2)
            return response
        deps.chat_client.generate = streaming
        return deps
    harness.dependencies = dependencies
    begin = time.monotonic()
    try:
        harness.run()
        assert started.is_set()
        assert store.state()["status"] == "completed"
        assert all(len(store.agent(a)["conversation"]["interaction_nodes"]) == 3 for a in ("a0", "a1"))
        assert time.monotonic() - begin < 2
    finally:
        release.set()


def test_tokenizer_failure_publishes_unavailable_notice(tmp_path, monkeypatch):
    obj = writer(tmp_path)
    monkeypatch.setattr(tiktoken, "get_encoding", lambda *args: (_ for _ in ()).throw(RuntimeError("unavailable")))
    obj._run()
    read = preview.read_preview(tmp_path, project_id="1", sim_id="sim_1", attempt_id="attempt_1", agent_id="A")
    assert read["unavailable"] and not read["snapshot"]["entries"]


def test_component_imports_and_uses_canonical_renderer_and_plain_text():
    from shared_ui.survey_progress_grid import _GRID_CSS, _GRID_JS
    from shared_ui.response_preview import UPDATE_LOG_JS
    assert all(f"width >= {width}px" in _GRID_CSS for width in (496, 752, 1008))
    assert "384px" in _GRID_CSS
    assert "slot.dataset.progress !== pair.progress_signature" in _GRID_JS
    assert "text.textContent = entry.text" in UPDATE_LOG_JS
    assert "log.scrollHeight - log.scrollTop" in UPDATE_LOG_JS
