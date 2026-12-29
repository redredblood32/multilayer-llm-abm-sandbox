"""Storage parity, crash boundaries, polling work and bounded preview/retrieval."""
import copy
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from shared_json_io import resolve_json_path
import tiktoken

from test_pathway_survey_native import Fixture
from test_pathway_survey_preview import event
from pre_simulation.pathway_builder.survey import api, store as store_module
from pre_simulation.pathway_builder.survey.reader import SurveyReader
from pre_simulation.pathway_builder.survey.storage_v2 import CHECKPOINT_V2, IntegrityError
from pre_simulation.pathway_builder.survey.response_preview import ResponsePreviewWriter
from pre_simulation.pathway_builder.survey.harness import memory, CHECKPOINT_VERSION
from pre_simulation.pathway_builder.survey.results import export_csv, question_results
from pre_simulation.pathway_builder.retrieval.chat_rag import ChatRAGRegistry, ChatRAGSettings
from pre_simulation.pathway_builder.retrieval.openrouter_embeddings import OPENROUTER_EMBEDDING_PROVIDER
from pre_simulation.shared import json_repair
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, json_fingerprint


def old_format(f):
    request = f.store.input()
    request.pop("storage_format")
    atomic_write_json(f.store.directory / "input.json", request)
    f.store.update(f.store.state()["attempt_id"], input_fingerprint=json_fingerprint(request))


@pytest.mark.parametrize("words", [30, 400])
def test_production_15_by_50_commits_with_bounded_polling(tmp_path, monkeypatch, words):
    from fixtures.survey_performance_runtime import PerformanceRun
    from pre_simulation.pathway_builder.survey import storage_v2
    run = PerformanceRun(tmp_path, words=words)
    reader = SurveyReader(run.store.directory)
    writes = set()
    original = storage_v2.atomic_write_json
    def write_once(path, value):
        assert path not in writes, "An immutable object was rewritten"
        writes.add(path)
        return original(path, value)
    monkeypatch.setattr(storage_v2, "atomic_write_json", write_once)
    monkeypatch.setattr(reader.store.objects, "read", lambda *_: pytest.fail("Polling read an answer history"))
    monkeypatch.setattr(store_module.SurveyStore, "view", lambda *_args, **_kwargs: pytest.fail("Polling used full view"))
    run.start()
    samples = 0
    deadline = time.monotonic() + 90
    while run.thread.is_alive() and time.monotonic() < deadline:
        view = reader.progress()
        assert all("answers" not in (value or {}) for value in view["agents"].values())
        samples += 1
        time.sleep(.05)
    run.thread.join(timeout=1)
    assert not run.thread.is_alive(), "Production fixture failed to finish"
    assert run.store.state()["status"] == "completed"
    assert run.calls == 750 and samples > 2
    assert reader.progress()["counts"]["completed"] == 15
    assert run.runtime.registry.index_count == 0
    assert not run.runtime.preview.entries
    if words == 400:
        states = [run.store.objects.memory_read(run.store.checkpoint(aid)["memory_ref"]) for aid in run.ids]
        assert sum(s["compaction_count"] for s in states) > 0
        assert max(s["estimated_tokens"] for s in states) <= 65000


def test_direct_json_never_enters_repair_scanners(monkeypatch):
    monkeypatch.setattr(json_repair, "_complete_candidates", lambda _: pytest.fail("Valid JSON entered repair"))
    for value in ({"a": [1, "🌏", {"b": True}]}, [1, 2, 3]):
        outcomes = []
        assert json_repair.repair_json_value(json.dumps(value), strict=True, on_repair=outcomes.append) == value
        assert outcomes == ["direct"]
    for raw in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}'):
        with pytest.raises(json_repair.JsonRepairError):
            json_repair.repair_json_value(raw, strict=True)


def test_new_storage_reuses_immutable_objects_and_old_format_stays_old(tmp_path, monkeypatch):
    for legacy in (False, True):
        f = Fixture(tmp_path / str(legacy), monkeypatch, count=1)
        if legacy:
            old_format(f)
        f.approve()
        f.fail = ("owner0", "follow")
        f.run()
        before = f.store.agent("owner0")["answers"]
        objects = {
            p: (p.stat().st_mtime_ns, p.read_bytes())
            for p in (f.store.directory / "objects").rglob("*.json.gz")
        }
        api.retry_survey(f.projects, f.pid, f.sid, f.store.state()["attempt_id"])
        f.fail = None
        f.run()
        assert f.store.state()["status"] == "completed"
        assert f.store.agent("owner0")["answers"][:1] == before
        for p, saved in objects.items():
            assert (p.stat().st_mtime_ns, p.read_bytes()) == saved
        raw = f.store.checkpoint("owner0")
        assert raw["schema_version"] == (CHECKPOINT_VERSION if legacy else CHECKPOINT_V2)
        if legacy:
            # Existing answer/checkpoint storage remains v1; new stage outputs
            # are independently stored as immutable objects for exact retries.
            assert 'answers' in raw and 'answer_refs' not in raw
            assert (f.store.directory / "resume").exists()
        else:
            assert "answers" not in raw and "memory" not in raw
            assert "response" not in json.dumps(raw)
            assert len(raw["answer_refs"]) == 3
            third = f.store.objects.read(raw["answer_refs"][2]["object_ref"])
            assert third["catalogue"]["L1"]["source"]["visible_ref"] == raw["answer_refs"][0]["ledger_ref"]


def test_formats_have_identical_logical_outputs_and_reader_results(tmp_path, monkeypatch):
    saved = []
    for legacy in (False, True):
        # Per-response cache-hit/build-count diagnostics depend on which agent runs first.
        # Serialize the fixture so that changing storage is the only independent variable.
        f = Fixture(tmp_path / str(legacy), monkeypatch, count=2, concurrency=1)
        if legacy:
            old_format(f)
        f.approve(); f.run()
        reader = SurveyReader(f.store.directory)
        view = f.store.view()
        assert reader.export_csv() == export_csv(view)
        for q in view["plan"]["questions"]:
            assert reader.question_results(q["question_id"]) == question_results(view, q["question_id"])
        units = copy.deepcopy(f.store.agent("owner0")["answers"])
        for unit in units:
            for item in unit["catalogue"].values():
                item["owner"].pop("sim_id")
        saved.append(units)
    assert saved[0] == saved[1]


@pytest.mark.parametrize("when", ["before_objects", "during_objects"])
def test_accepted_cancellation_blocks_publication(tmp_path, monkeypatch, when):
    f = Fixture(tmp_path, monkeypatch, count=1)
    f.approve()
    original = f.store.objects.put
    seen = []
    ready, release = threading.Event(), threading.Event()
    def put(value):
        if "storage_owner" in value and not seen:
            seen.append(True)
            if when == "during_objects":
                result = original(value)
            ready.set()
            assert release.wait(5), "Cancellation did not release the staging writer"
            return result if when == "during_objects" else original(value)
        return original(value)
    monkeypatch.setattr(f.store.objects, "put", put)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(f.run)
        try:
            assert ready.wait(5)
            api.cancel_survey(f.projects, f.pid, f.sid, f.store.state()["attempt_id"])
        finally:
            release.set()
        future.result(timeout=5)
    assert seen and f.store.state()["status"] == "cancelled"
    assert not f.store.agent("owner0")["answers"]


def test_cancellation_after_commit_preserves_the_answer(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=1)
    f.approve()
    original = f.store.commit_agent
    ready, release = threading.Event(), threading.Event()
    def commit(*args, **kwargs):
        value = original(*args, **kwargs)
        if value["next_question_index"] == 1 and not ready.is_set():
            ready.set()
            assert release.wait(5)
        return value
    monkeypatch.setattr(f.store, "commit_agent", commit)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(f.run)
        try:
            assert ready.wait(5)
            api.cancel_survey(f.projects, f.pid, f.sid, f.store.state()["attempt_id"])
        finally:
            release.set()
        future.result(timeout=5)
    assert f.store.state()["status"] == "cancelled"
    assert len(f.store.agent("owner0")["answers"]) == 1
    assert f.calls == [("owner0", "start")]


def test_legacy_cancel_race_saves_only_previously_committed_conversation(tmp_path, monkeypatch):
    from test_pathway_survey import setup_run, Harness
    projects, pid, store, payload, _ = setup_run(tmp_path, monkeypatch, n=1, concurrency=1)
    harness = Harness(monkeypatch, store, payload)
    original = store.commit_agent
    ready, release = threading.Event(), threading.Event()
    def commit(attempt, candidate, **kwargs):
        if candidate["conversation"]["active_plan"]["current_task_index"] == 1 and not ready.is_set():
            ready.set()
            assert release.wait(5)
        return original(attempt, candidate, **kwargs)
    monkeypatch.setattr(store, "commit_agent", commit)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(harness.run)
        try:
            assert ready.wait(5)
            api.cancel_survey(projects, pid, store.state()["sim_id"], store.state()["attempt_id"])
        finally:
            release.set()
        future.result(timeout=5)
    assert store.state()["status"] == "cancelled"
    record = store.agent("a0")
    assert record["status"] == "cancelled" and not record["conversation"]["interaction_nodes"]


def test_failed_object_publication_is_uncommitted_and_retryable(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=1)
    f.approve()
    original = f.store.objects.put
    def put(value):
        if "storage_owner" in value:
            raise OSError("Injected object write failure")
        return original(value)
    monkeypatch.setattr(f.store.objects, "put", put)
    f.run()
    assert f.store.state()["status"] == "failed"
    assert not f.store.agent("owner0")["answers"]
    monkeypatch.setattr(f.store.objects, "put", original)
    api.retry_survey(f.projects, f.pid, f.sid, f.store.state()["attempt_id"])
    f.run()
    assert f.store.state()["status"] == "completed"


@pytest.mark.parametrize("after_replace", [False, True])
def test_interrupted_checkpoint_resumes_at_commit_point(tmp_path, monkeypatch, after_replace):
    f = Fixture(tmp_path, monkeypatch, count=1)
    f.approve()
    original = store_module.atomic_write_json
    injected = []
    def write(path, value):
        if path == f.store.agent_path("owner0") and value.get("next_question_index") == 1 and not injected:
            injected.append(True)
            if after_replace:
                original(path, value)
            raise OSError("Injected checkpoint interruption")
        return original(path, value)
    monkeypatch.setattr(store_module, "atomic_write_json", write)
    f.run()
    assert len(f.store.agent("owner0")["answers"]) == (3 if after_replace else 0)
    before_calls = len([q for aid, q in f.calls if q == "start"])
    monkeypatch.setattr(store_module, "atomic_write_json", original)
    if not after_replace:
        api.retry_survey(f.projects, f.pid, f.sid, f.store.state()["attempt_id"])
        f.run()
    assert f.store.state()["status"] == "completed"
    assert len([q for aid, q in f.calls if q == "start"]) == before_calls


def test_object_integrity_and_cross_agent_references(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=2)
    f.approve(); f.run()
    a, b = (f.store.checkpoint(aid) for aid in f.ids)
    with pytest.raises(IntegrityError, match="Cross-agent"):
        f.store.objects.answer_read(b["answer_refs"][0], a)
    path = resolve_json_path(
        f.store.objects.path(a["answer_refs"][0]["object_ref"])
    )
    path.write_text('{}')
    with pytest.raises(IntegrityError, match="fingerprint"):
        f.store.answer(f.ids[0], "start")
    path.unlink()
    with pytest.raises(IntegrityError, match="unavailable"):
        f.store.answer(f.ids[0], "start")


def test_swapped_headers_and_ledger_references_are_rejected_on_resume(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=2)
    f.approve(); f.run()
    a, b = (f.store.checkpoint(aid) for aid in f.ids)
    atomic_write_json(f.store.agent_path(f.ids[0]), b)
    with pytest.raises(IntegrityError, match="owner/source"):
        f.store.agent(f.ids[0], runtime=True)
    a["answer_refs"][0]["ledger_ref"] = b["answer_refs"][0]["ledger_ref"]
    atomic_write_json(f.store.agent_path(f.ids[0]), a)
    with pytest.raises(IntegrityError, match="Ledger reference"):
        f.store.agent(f.ids[0], runtime=True)


@pytest.mark.parametrize("legacy", [False, True])
def test_polling_retains_only_summaries_and_does_no_unchanged_parsing(tmp_path, monkeypatch, legacy):
    f = Fixture(tmp_path, monkeypatch, count=3)
    if legacy:
        old_format(f)
    f.approve(); f.run()
    reader = SurveyReader(f.store.directory)
    reader.progress()
    original = reader.store.checkpoint
    assert all("answers" not in value[1] and "catalogue" not in json.dumps(value[1]) for value in reader.headers.values())
    monkeypatch.setattr(reader.store, "checkpoint", lambda *args: pytest.fail("Unchanged checkpoint was parsed"))
    monkeypatch.setattr(reader.store.objects, "read", lambda *args: pytest.fail("Progress read an answer object"))
    for _ in range(10):
        assert reader.progress()["counts"]["completed"] == 3
    calls = []
    monkeypatch.setattr(reader.store, "checkpoint", lambda aid: (calls.append(aid), original(aid))[1])
    changed = original(f.ids[0])
    changed["revision"] += 1
    atomic_write_json(reader.store.agent_path(f.ids[0]), changed)
    reader.progress()
    assert calls == [f.ids[0]], "Only the changed checkpoint should be reparsed"


def test_memory_tail_exact_parity_and_logarithmic_counting(monkeypatch):
    rows = [{"id": f"L{i}", "question": "🌏 \\\" ,} 中文", "answer_status": "answered", "answer": ["Yes"],
             "explanation": ("a " if i % 2 else "中文😀 ") * (i + 1)} for i in range(50)]
    def reference(budget):
        result = []
        for row in reversed(rows):
            candidate = [row] + result
            if memory.tokens(candidate, "fixture") > budget:
                break
            result = candidate
        return result
    boundaries = [memory.tokens(rows[-n:], "fixture") for n in range(1, 51)]
    for budget in [0, 1, *[b + delta for b in boundaries for delta in (-1, 0, 1)]]:
        assert memory._tail(rows, budget, "fixture") == reference(budget)
    original, calls = memory.tokens, []
    monkeypatch.setattr(memory, "tokens", lambda value, model: (calls.append(len(value)), original(value, model))[1])
    assert memory._tail(rows, 1000000, "fixture") == rows
    assert len(calls) <= 6


def test_memory_row_cache_is_exact_bounded_and_mutation_safe(monkeypatch):
    rows = [{"id": f"L{i}", "question": "中文🌏", "answer_status": "answered", "answer": ["A", "B"],
             "explanation": "a,}\\\" 🌏" * 100} for i in range(50)]
    cache = memory.RowSerializationCache()
    expected = memory.tokens(rows, "fixture")
    assert memory.tokens(rows, "fixture", cache=cache) == expected
    original, calls = memory.dumps, []
    monkeypatch.setattr(memory, "dumps", lambda value: (calls.append(value), original(value))[1])
    for _ in range(4):
        assert memory.tokens(rows, "fixture", cache=cache) == expected
    assert not calls
    rows[-1]["answer"].append("new")
    assert memory.tokens(rows, "fixture", cache=cache) == memory.tokens(rows, "fixture")
    small = memory.RowSerializationCache(max_bytes=10000, max_rows=3)
    for row in rows:
        small.dumps([row])
    assert small.size <= 10000 and len(small.entries) <= 3
    monkeypatch.setattr(memory, "encoding", lambda _: None)
    for budget in (0, 1, 2000, 12000, 65000):
        expected = []
        for row in reversed(rows):
            if memory.tokens([row] + expected) > budget:
                break
            expected = [row] + expected
        assert memory._tail(rows, budget, "", cache=cache) == expected


def test_preview_coalesces_and_releases_after_final_drain(tmp_path):
    class CountingEncoder:
        def __init__(self):
            self.enc = tiktoken.get_encoding("cl100k_base")
            self.calls = 0
        def encode(self, *args, **kwargs):
            self.calls += 1
            return self.enc.encode(*args, **kwargs)
        def decode(self, *args, **kwargs):
            return self.enc.decode(*args, **kwargs)
    writer = ResponsePreviewWriter(tmp_path, project_id="1", sim_id="sim_1", attempt_id="attempt_1", agent_ids=["A"])
    writer.encoder = CountingEncoder()
    for i in range(200):
        writer.submit(event(f" chunk{i}🌏"))
    writer.submit(event("", status="received"))
    writer.release_agent("A")
    writer._publish(writer._drain())
    assert writer.encoder.calls <= 4
    assert not writer.entries and not writer.revisions
    raw = next((tmp_path / "progress/response_previews").glob('*.json'))
    value = json.loads(raw.read_text())
    assert value["token_count"] <= 2000 and value["entries"][-1]["status"] == "received"
    assert value["entries"][-1]["text"].endswith("chunk199🌏")


def test_stop_performs_a_final_drain_and_releases_buffers(tmp_path):
    writer = ResponsePreviewWriter(tmp_path, project_id="1", sim_id="sim_1", attempt_id="attempt_1", agent_ids=["A"])
    writer.submit(event("Final Unicode 🌏 text"))
    writer.submit(event("", status="received"))
    writer.release_agent("A")
    writer.stop()
    writer.start()
    writer.wait()
    assert not writer.thread.is_alive()
    assert not writer.entries and not writer.queue
    value = json.loads(next((tmp_path / "progress/response_previews").glob("*.json")).read_text())
    assert value["entries"][-1]["status"] == "received"


def test_stalled_preview_storage_does_not_delay_durable_completion(tmp_path, monkeypatch):
    from pre_simulation.pathway_builder.survey import runner, response_preview
    f = Fixture(tmp_path, monkeypatch, count=1)
    f.approve()
    entered, release = threading.Event(), threading.Event()
    writers = []
    original_writer = runner.ResponsePreviewWriter
    def writer(*args, **kwargs):
        value = original_writer(*args, **kwargs)
        writers.append(value)
        return value
    def stalled(*args):
        entered.set()
        assert release.wait(8)
        raise OSError("Injected preview failure")
    monkeypatch.setattr(runner, "ResponsePreviewWriter", writer)
    monkeypatch.setattr(response_preview, "atomic_write_json", stalled)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(f.run)
        try:
            assert entered.wait(3)
            future.result(timeout=3)
            assert f.store.state()["status"] == "completed"
            assert writers[0].thread.is_alive(), "Preview storage is still stalled"
            assert len(f.store.agent("owner0")["answers"]) == 3
        finally:
            release.set()
            writers[0].wait()


@pytest.mark.parametrize("remote", [False, True])
def test_embedding_concurrency_and_single_index_build(remote):
    lock = threading.Lock()
    active = peak = builds = 0
    class Encoder:
        def encode(self, texts, **kwargs):
            nonlocal active, peak, builds
            with lock:
                active += 1; peak = max(peak, active); builds += 1
            time.sleep(.025)
            with lock:
                active -= 1
            return np.ones((len(texts), 3))
    registry = ChatRAGRegistry(encoder_factory=lambda _: Encoder(), remote_concurrency=2)
    settings = ChatRAGSettings(embedding_provider=OPENROUTER_EMBEDDING_PROVIDER) if remote else ChatRAGSettings()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: registry.encode_queries(["query"], settings), range(4)))
    assert peak == (2 if remote else 1)
    before = builds
    path = [{"kind": "pathway", "variables": ["x"], "reasonings": ["A mechanism"]}]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: registry.get_or_build_index(run_identity="run", agent_id="a", pathways=path, settings=settings), range(4)))
    assert builds == before + 1 and registry.index_count == 1
    assert len({id(result[0]) for result in results}) == 1
    registry.release_agent("a")
    assert registry.index_count == 0


def test_openai_retrieval_configuration_survives_both_worker_boundaries():
    from pre_simulation.pathway_builder.profile_chat.headless import api as chat_api, runner as chat_runner
    from pre_simulation.pathway_builder.survey import clients
    from pre_simulation.pathway_builder.retrieval.openrouter_embeddings import (
        OPENROUTER_EMBEDDING_MODEL, OPENROUTER_OPENAI_EMBEDDING_MODEL,
    )

    openai = {"embedding_provider": "openrouter", "model_name": OPENROUTER_OPENAI_EMBEDDING_MODEL}
    frozen = chat_api._clean_embedding_settings(openai)
    assert (frozen["batch_size"], frozen["parallel_requests"], frozen["truncate_dim"]) == (400, 12, 0)
    fast = chat_api._clean_embedding_settings(dict(openai, batch_size=512, parallel_requests=16))
    for restore in (chat_runner._settings, clients.settings):
        original = restore(frozen)
        retuned = restore(fast)
        assert original.model_name == retuned.model_name == OPENROUTER_OPENAI_EMBEDDING_MODEL
        assert original.embedding_fingerprint() == retuned.embedding_fingerprint()
        assert (retuned.batch_size, retuned.parallel_requests) == (512, 16)
        legacy = restore({"embedding_provider": "openrouter", "truncate_dim": 256})
        assert (legacy.model_name, legacy.truncate_dim, legacy.parallel_requests) == (OPENROUTER_EMBEDDING_MODEL, 256, 1)
        assert legacy.embedding_fingerprint() != original.embedding_fingerprint()


def test_openai_survey_requests_share_worker_limit_across_respondents(monkeypatch):
    from pre_simulation.pathway_builder.retrieval import openrouter_embeddings as hosted

    active = peak = calls = 0
    lock = threading.Lock()
    reached_limit = threading.Event()
    class Reply:
        status_code = 200
        def __init__(self, rows):
            self.rows = rows
        def json(self):
            return {"data": self.rows}
    def fake_post(url, *, json, **kwargs):
        nonlocal active, peak, calls
        assert url == hosted.OPENROUTER_EMBEDDINGS_ENDPOINT
        assert json["model"] == hosted.OPENROUTER_OPENAI_EMBEDDING_MODEL
        assert "dimensions" not in json
        with lock:
            active += 1
            calls += 1
            peak = max(active, peak)
            if active == 2:
                reached_limit.set()
        try:
            assert reached_limit.wait(5)
            time.sleep(.02)
            return Reply([{"index": i, "embedding": [1.] * 3072} for i in range(len(json["input"]))])
        finally:
            with lock:
                active -= 1
    monkeypatch.setattr(hosted.requests, "post", fake_post)
    registry = ChatRAGRegistry(openrouter_config_provider={"apikey": "fixture"}, remote_concurrency=4)
    settings = ChatRAGSettings(embedding_provider="openrouter", model_name=hosted.OPENROUTER_OPENAI_EMBEDDING_MODEL,
                               batch_size=1, parallel_requests=2)
    def respondent(owner):
        texts = [f"owner {owner} question {i}" for i in range(4)]
        return registry.encode_queries(texts, settings)[0].shape
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(respondent, range(4))) == [(4, 3072)] * 4
    assert (peak, calls) == (2, 16)
