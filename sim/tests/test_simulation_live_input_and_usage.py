"""Live Input preview and token-usage monitoring.

Temporary storage, fixture credentials and recorded transports only: no
provider is called and no worker is dispatched.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time

import pytest
import tiktoken

from simulation_engine.continuation.ledger import InvocationLedger, InvocationScope, invocation_scope
from simulation_engine.continuation.store import ContinuationStore
from simulation_engine.headless import api, usage as usage_module
from simulation_engine.headless.response_preview import (
    INPUT_CHAR_LIMIT, INPUT_QUEUE_CAPACITY, ResponsePreviewWriter, TOKEN_LIMIT,
)
from simulation_engine.headless.usage import (
    POINT_LIMIT, USAGE_METRICS, UsageAggregator, downsample, normalize_usage, read_simulation_usage,
)
from simulation_engine.llm import llm_router_sim_engine as router
from simulation_engine.llm.prepared_transport import StaticPreparedTransport
from simulation_engine.llm.response_preview_context import (
    bind_preview_role, bounded_input_text, emit_input_preview, input_preview_callback, preview_sink,
    text_delta_callback,
)
from test_simulation_response_preview import choice, fake_http, sse


# --- Live Input capture --------------------------------------------------------


def writer(tmp_path):
    run_dir = tmp_path / "simulation_headless" / "p" / "runtime" / "runs" / "a"
    result = ResponsePreviewWriter(run_dir, project_id="p", attempt_id="a")
    result._encoder = tiktoken.get_encoding("cl100k_base")
    return result


def flush(preview):
    preview._drain()
    preview._publish()
    return api.read_simulation_response_preview(preview.path.parents[6], "p", "a")


def test_bounded_input_keeps_latest_text_and_flags_truncation():
    assert bounded_input_text("rules", "hello") == ("System\nrules\n\nPrompt\nhello", False)
    assert bounded_input_text("", "hello") == ("Prompt\nhello", False)
    text, truncated = bounded_input_text("s" * 10, "p" * (INPUT_CHAR_LIMIT * 40))
    assert truncated and len(text) == INPUT_CHAR_LIMIT and text.endswith("p" * 100)


def test_concurrent_calls_tag_inputs_and_responses_with_their_own_call():
    events = []

    async def llm(prompt):
        emit_input_preview(f"system for {prompt}", prompt)
        await asyncio.sleep(0)
        text_delta_callback.get()(f"reply to {prompt}")
        return prompt

    token = preview_sink.set(events.append)
    try:
        agent = bind_preview_role(llm, element_type="Agent", element_id="a", role="responder")
        generator = bind_preview_role(llm, element_type="Generator", element_id="g", role="planner")

        async def run():
            return await asyncio.gather(agent("agent prompt"), generator("generator prompt"))

        assert asyncio.run(run()) == ["agent prompt", "generator prompt"]
    finally:
        preview_sink.reset(token)
    assert input_preview_callback.get() is None and text_delta_callback.get() is None
    inputs = {e["element_id"]: e for e in events if e.get("channel") == "input"}
    replies = {e["element_id"]: e for e in events if e.get("channel") != "input" and e["text"]}
    assert inputs["a"]["text"] == "System\nsystem for agent prompt\n\nPrompt\nagent prompt"
    assert inputs["g"]["text"].endswith("generator prompt")
    for element in ("a", "g"):
        assert inputs[element]["call_id"] == replies[element]["call_id"]
    assert inputs["a"]["call_id"] != inputs["g"]["call_id"]


def test_input_emission_outside_a_bound_call_or_with_broken_sink_is_harmless():
    emit_input_preview("system", "prompt")  # No bound call: nothing happens.

    def broken(event):
        raise OSError("preview failed")

    token = preview_sink.set(broken)
    try:
        bound = bind_preview_role(lambda prompt: emit_input_preview("s", prompt) or "ok",
                                  element_type="Agent", element_id=1, role="responder")
        assert bound("prompt") == "ok"
    finally:
        preview_sink.reset(token)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_observation_does_not_change_request_payload_or_result(monkeypatch, asynchronous):
    calls = fake_http(monkeypatch, sse([choice({"content": "same answer"}), choice(finish="stop")]))

    def run(observed):
        # Baseline keeps the existing response preview (streaming) and only
        # disables input observation, isolating its effect.
        if not observed:
            monkeypatch.setattr(router, "emit_input_preview", lambda *args: None)
        else:
            monkeypatch.setattr(router, "emit_input_preview", emit_input_preview)
        calls.clear()
        owner = router.SimulationEngineLLMRouter()
        monkeypatch.setattr(owner, "_canonical_model", lambda provider, model: model)
        monkeypatch.setattr(owner, "_provider", lambda *args: router.SimulationEngineOpenAIProvider(
            "test-model", {"apikey": "fixture-secret"}))
        route = owner.route_async if asynchronous else owner.route
        llm = route("openai", "test-model", system_message="You are a fixture.")
        events = []
        token = preview_sink.set(events.append)
        try:
            llm = bind_preview_role(llm, element_type="Agent", element_id=1, role="responder")
            prompt = {"prompt": "Describe the tick.", "system_message": "Override system."}
            result = asyncio.run(llm(prompt)) if asynchronous else llm(prompt)
        finally:
            preview_sink.reset(token)
        return result, calls[0]["json"], events

    plain_result, plain_payload, plain_events = run(False)
    assert not [e for e in plain_events if e.get("channel") == "input"]
    observed_result, observed_payload, events = run(True)
    assert observed_result == plain_result == "same answer"
    assert observed_payload == plain_payload
    inputs = [e for e in events if e.get("channel") == "input"]
    assert [e["text"] for e in inputs] == ["System\nOverride system.\n\nPrompt\nDescribe the tick."]
    # Credentials and transport headers never reach the preview.
    assert "fixture-secret" not in json.dumps(events)


def test_ledger_publishes_journaled_input_once_and_replay_publishes_none(tmp_path):
    transport = StaticPreparedTransport(
        default_response={"choices": [{"message": {"content": "answer"}}]},
        system_message="Transport default system.")

    def base(*args, **kwargs):
        raise AssertionError("legacy dispatch bypassed the durable transport")

    events = []
    for name in ("owner", "next"):
        store = ContinuationStore(tmp_path / "store.db")
        store.initialize_lineage("lineage", "test")
        store.begin_owner_session({"session_id": name})
        store.bind_epoch(store.epoch())
        try:
            call = InvocationLedger(store, lineage_id="lineage").wrap("responder", base, transport)
            token = preview_sink.set(events.append)
            try:
                observed = bind_preview_role(call, element_type="Agent", element_id=7, role="responder")
                with invocation_scope(InvocationScope(1, 1, 1, "decide", "agent", 7)):
                    assert observed("the prompt") == "answer"
            finally:
                preview_sink.reset(token)
            store.end_owner_session(name, reason="pause")
        finally:
            store.close()
    inputs = [e for e in events if e.get("channel") == "input"]
    # The first process prepared and published; the replay made no model call.
    assert [e["text"] for e in inputs] == [
        "System\nTransport default system.\n\nPrompt\nthe prompt"]
    assert len(transport.dispatched) == 1


def test_writer_bounds_oversized_unicode_input_and_shares_call_labels(tmp_path):
    preview = writer(tmp_path)
    identity = dict(call_id="c1", element_type="Agent", element_id=3, role="responder")
    huge = "🌏 café 中文 " * 200_000
    preview.submit({**identity, "text": "", "status": "streaming"})
    preview.submit({**identity, "channel": "input", "text": huge, "status": "sent"})
    assert len(preview._input_queue[0]["text"]) <= INPUT_CHAR_LIMIT
    preview.submit({**identity, "text": "reply", "status": "streaming"})
    other = dict(call_id="c2", element_type="Generator", element_id=9, role="planner")
    preview.submit({**other, "channel": "input", "text": "short", "status": "sent"})
    snapshot = flush(preview)
    assert snapshot["schema_version"] == "simulation_response_preview.v2"
    assert snapshot["input_token_count"] <= TOKEN_LIMIT
    assert snapshot["input_truncated"] is True
    assert "�" not in "".join(e["text"] for e in snapshot["input_entries"])
    labels = {e["call_id"]: e["label"] for e in snapshot["input_entries"]}
    assert labels["c1"] == "Agent · responder · 3 · call 1" == snapshot["entries"][0]["label"]
    assert labels["c2"] == "Generator · planner · 9 · call 2"
    assert snapshot["input_entries"][-1]["text"] == "short"


def test_input_tokenized_once_and_trim_reuses_cached_counts(tmp_path):
    preview = writer(tmp_path)
    real = preview._encoder
    encoded = []

    class Counting:
        def encode(self, text, **kwargs):
            encoded.append(text)
            return real.encode(text, **kwargs)

        def decode(self, *args, **kwargs):
            return real.decode(*args, **kwargs)

    preview._encoder = Counting()
    for n in range(10):
        preview.submit({"call_id": str(n), "element_type": "Agent", "element_id": n, "role": "r",
                        "channel": "input", "text": f"input {n} " * 50, "status": "sent"})
        preview._drain()
    preview._publish()
    inputs_encoded = [text for text in encoded if text.startswith("input")]
    # Ten entries encoded once each on arrival; trimming and publishing reuse counts.
    assert len(inputs_encoded) == 10


def test_input_queue_saturation_drops_and_never_blocks(tmp_path):
    preview = writer(tmp_path)
    event = {"call_id": "c", "element_type": "Agent", "element_id": 1, "role": "r",
             "channel": "input", "text": "x" * 1000, "status": "sent"}
    for _ in range(INPUT_QUEUE_CAPACITY + 10):
        preview.submit(event)
    assert len(preview._input_queue) == INPUT_QUEUE_CAPACITY
    with preview._lock:
        start = time.monotonic()
        preview.submit(event)
        assert time.monotonic() - start < 0.1
    snapshot = flush(preview)
    assert snapshot["input_dropped_updates"] == 11
    assert snapshot["dropped_updates"] == 0


def test_stalled_preview_never_delays_input_publication_on_model_thread(tmp_path, monkeypatch):
    preview = writer(tmp_path)
    entered, release = threading.Event(), threading.Event()

    def stalled(*args):
        entered.set()
        release.wait(5)

    monkeypatch.setattr("simulation_engine.headless.response_preview.atomic_write_json", stalled)
    preview.submit({"call_id": "c", "element_type": "Agent", "element_id": 1, "role": "r",
                    "text": "first", "status": "streaming"})
    preview.start()
    try:
        assert entered.wait(2)
        start = time.monotonic()
        for n in range(500):
            preview.submit({"call_id": str(n), "element_type": "Agent", "element_id": 1, "role": "r",
                            "channel": "input", "text": "p" * 50_000, "status": "sent"})
        assert time.monotonic() - start < 1
        assert len(preview._input_queue) <= INPUT_QUEUE_CAPACITY
    finally:
        release.set()
        preview.stop()
        preview._thread.join(timeout=2)


def test_legacy_response_only_snapshot_reads_and_shows_input_unavailable(tmp_path):
    from simulation_engine.interface_designs.response_preview_panel import _input_log_data

    path = tmp_path / "simulation_headless/p/runtime/runs/a/progress/response_preview.json"
    path.parent.mkdir(parents=True)
    legacy = {"schema_version": "simulation_response_preview.v1", "project_id": "p", "attempt_id": "a",
              "revision": 4, "entries": [], "dropped_updates": 0}
    path.write_text(json.dumps(legacy))
    snapshot = api.read_simulation_response_preview(tmp_path, "p", "a")
    assert snapshot == legacy
    data = _input_log_data(snapshot, live=True, unavailable=False)
    assert data["entries"] == [] and data["empty_message"] == "Input preview is unavailable for this run."
    assert _input_log_data({}, live=True, unavailable=False)["empty_message"] == "Waiting for model input…"
    signature = api.simulation_response_preview_signature(tmp_path, "p", "a")
    assert signature == api.simulation_response_preview_signature(tmp_path, "p", "a")
    assert api.simulation_response_preview_signature(tmp_path, "p", "missing") is None


def test_many_long_calls_keep_the_published_preview_bounded(tmp_path):
    preview = writer(tmp_path)
    for n in range(300):
        identity = dict(call_id=str(n), element_type="Agent" if n % 2 else "Generator",
                        element_id=n, role="responder")
        preview.submit({**identity, "channel": "input", "text": f"prompt {n} " * 5000, "status": "sent"})
        preview.submit({**identity, "text": f"reply {n} " * 400, "status": "streaming"})
        preview._drain()
    preview._publish()
    size = preview.path.stat().st_size
    snapshot = api.read_simulation_response_preview(tmp_path, "p", "a")
    assert snapshot["input_token_count"] <= TOKEN_LIMIT and snapshot["token_count"] <= TOKEN_LIMIT
    assert size < 64 * 1024
    assert len(preview._call_numbers) <= 4096


# --- Token usage -------------------------------------------------------------


class Store:
    """A continuation store populated with raw metadata rows (no owner epoch)."""

    def __init__(self, path, lineage="lineage-1"):
        self.path = path
        handle = ContinuationStore(path)
        handle.initialize_lineage(lineage, "usage-test")
        handle.close()
        self.connection = sqlite3.connect(str(path), isolation_level=None)
        self.lineage = lineage
        self.sequence = 0
        self.attempt = 0

    def continuation(self):
        return {"store_path": str(self.path), "lineage_id": self.lineage}

    def commit(self):
        self.sequence += 1
        self.connection.execute(
            "INSERT INTO meta(key, value) VALUES ('last_control_commit_sequence', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(self.sequence),))

    def invocation(self, invocation_id, element_type, created="2026-10-30T00:00:00Z"):
        self.connection.execute(
            "INSERT OR IGNORE INTO invocations VALUES (?, ?, 0, 0, NULL, ?)",
            (invocation_id, json.dumps({"element_type": element_type}), created))

    def response(self, invocation_id, revision, usage, element_type="agent",
                 recorded="2026-10-30T00:01:00Z"):
        self.invocation(invocation_id, element_type)
        request_id = f"{invocation_id}#r{revision}"
        self.connection.execute(
            "INSERT INTO requests(request_id, invocation_id, revision, prepared_bytes, prepared_sha256, "
            "model, created_at) VALUES (?, ?, ?, '{}', 'x', 'm', ?)",
            (request_id, invocation_id, revision, recorded))
        self.connection.execute(
            "INSERT INTO responses VALUES (?, ?, 'x', 1, NULL, NULL, ?, ?)",
            (request_id, b"raw response bytes", json.dumps(usage) if usage else None, recorded))
        self.commit()
        return request_id

    def attempt_row(self, request_id, outcome, ambiguous, started="2026-10-30T00:00:30Z"):
        self.attempt += 1
        self.connection.execute(
            "INSERT INTO transport_attempts(request_id, attempt_index, started_at, outcome, "
            "ambiguous_outcome) VALUES (?, ?, ?, ?, ?)",
            (request_id, self.attempt, started, outcome, int(ambiguous)))
        self.commit()
        return self.connection.execute("SELECT max(id) FROM transport_attempts").fetchone()[0]


def openai_usage(prompt, completion, reasoning=0):
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "completion_tokens_details": {"reasoning_tokens": reasoning}}


@pytest.fixture(autouse=True)
def isolated_usage_cache(monkeypatch):
    monkeypatch.setattr(usage_module, "_AGGREGATORS", type(usage_module._AGGREGATORS)())


def test_usage_normalization_treats_reasoning_as_a_subset():
    assert normalize_usage(openai_usage(100, 50, 40)) == (100, 50, 40)
    assert normalize_usage({"input_tokens": 7, "output_tokens": 3,
                            "output_tokens_details": {"reasoning_tokens": 9}}) == (7, 3, 3)
    assert normalize_usage({"prompt_eval_count": 4, "eval_count": 6}) == (4, 6, 0)
    assert normalize_usage({"prompt_tokens": 10, "total_tokens": 25}) == (10, 15, 0)
    assert normalize_usage({"completion_tokens_details": {"reasoning_tokens": 5}}) is None
    assert normalize_usage(None) is None and normalize_usage({"prompt_tokens": True}) is None


def test_usage_counts_each_revision_once_and_splits_agent_generator(tmp_path):
    store = Store(tmp_path / "store.db")
    store.response("inv-a", 0, openai_usage(1000, 500, 400))
    store.response("inv-a", 1, openai_usage(1200, 300))  # Repair of a rejected answer.
    store.response("inv-g", 0, openai_usage(2000, 100), element_type="generator")
    store.response("inv-e", 0, {"prompt_tokens": 50, "total_tokens": 50}, element_type="embedding")
    snapshot = read_simulation_usage(store.continuation())
    assert snapshot.agent_tokens == 1000 + 500 + 1200 + 300
    assert snapshot.generator_tokens == 2100
    assert (snapshot.input_tokens, snapshot.output_tokens) == (4200, 900)
    assert snapshot.reasoning_tokens == 400  # Reported, never added to output.
    assert snapshot.counted_calls == 3 and not snapshot.partial
    assert snapshot.points[-1][1:] == (4200, 900)


def test_continuation_replay_and_linked_attempts_accumulate_without_double_counting(tmp_path):
    transport = StaticPreparedTransport(default_response={
        "choices": [{"message": {"content": "answer"}}], "usage": openai_usage(300, 30, 10)})

    def base(*args, **kwargs):
        raise AssertionError("legacy dispatch")

    path = tmp_path / "store.db"
    continuation = {"store_path": str(path), "lineage_id": "lineage"}
    totals = []
    for name, actors in (("owner", (1, 2)), ("continued", (2, 3))):
        store = ContinuationStore(path)
        store.initialize_lineage("lineage", "test")
        store.begin_owner_session({"session_id": name})
        store.bind_epoch(store.epoch())
        call = InvocationLedger(store, lineage_id="lineage").wrap("responder", base, transport)
        for actor in actors:
            with invocation_scope(InvocationScope(1, 1, 1, "decide", "agent", actor)):
                assert call("prompt") == "answer"
        store.end_owner_session(name, reason="pause")
        store.close()
        totals.append(read_simulation_usage(continuation).agent_tokens)
    # Actor 2 replayed from the ledger in the continued attempt: no new usage.
    assert len(transport.dispatched) == 3
    assert totals == [660, 990]


def test_new_lineage_starts_a_new_series(tmp_path):
    first = Store(tmp_path / "first.db", "lineage-1")
    first.response("inv-1", 0, openai_usage(10, 5))
    second = Store(tmp_path / "second.db", "lineage-2")
    assert read_simulation_usage(first.continuation()).agent_tokens == 15
    fresh = read_simulation_usage(second.continuation())
    assert fresh.agent_tokens == 0 and fresh.points == ()


def test_missing_usage_and_unknown_outcomes_are_partial_not_zero(tmp_path):
    from simulation_engine.interface_designs.run_usage_panel import coverage_notice

    store = Store(tmp_path / "store.db")
    request = store.response("inv-1", 0, openai_usage(100, 10))
    store.response("inv-2", 0, None)
    store.attempt_row(request, "completed", False)
    store.attempt_row(request, "error", True)          # Timeout: provider may have billed.
    in_flight = store.attempt_row(request, "started", True,
                                  started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    later = store.attempt_row(request, "error", True)   # Settled behind an in-flight row.
    snapshot = read_simulation_usage(store.continuation())
    assert snapshot.counted_calls == 1 and snapshot.missing_usage_calls == 1
    assert snapshot.unknown_outcome_attempts == 2
    assert snapshot.partial
    notice = coverage_notice(snapshot)
    assert "1 completed call(s) reported no usage" in notice
    assert "2 call attempt(s) ended with an unknown outcome" in notice
    # The in-flight attempt completes; the tail is recounted, never double counted.
    store.connection.execute("UPDATE transport_attempts SET outcome='completed', ambiguous_outcome=0 "
                             "WHERE id=?", (in_flight,))
    store.commit()
    assert read_simulation_usage(store.continuation()).unknown_outcome_attempts == 2
    assert later > in_flight


def test_store_without_lineage_or_missing_file_reports_unavailable(tmp_path):
    store = Store(tmp_path / "store.db", "lineage-1")
    wrong = read_simulation_usage({"store_path": str(store.path), "lineage_id": "other"})
    assert wrong.unavailable and wrong.partial and wrong.agent_tokens == 0
    missing = read_simulation_usage({"store_path": str(tmp_path / "none.db"), "lineage_id": "x"})
    assert missing.unavailable == "Usage store is not available yet."
    assert read_simulation_usage(None).unavailable


def test_reader_is_read_only_and_never_selects_raw_responses(tmp_path):
    store = Store(tmp_path / "store.db")
    store.response("inv-1", 0, openai_usage(10, 5))
    aggregator = UsageAggregator(store.path, store.lineage)
    aggregator.refresh()
    with pytest.raises(sqlite3.OperationalError):
        aggregator._connection.execute("DELETE FROM responses")
    traced = []
    aggregator._connection.set_trace_callback(traced.append)
    store.response("inv-2", 0, openai_usage(10, 5))
    aggregator.refresh()
    assert traced and not any("raw_bytes" in statement or "prepared_bytes" in statement
                              for statement in traced)


def test_unchanged_refreshes_skip_aggregation_and_figure_rebuilds(tmp_path):
    from simulation_engine.interface_designs import run_usage_panel as panel

    store = Store(tmp_path / "store.db")
    store.response("inv-1", 0, openai_usage(10, 5))
    USAGE_METRICS.clear()
    panel.USAGE_PANEL_METRICS.clear()
    first = read_simulation_usage(store.continuation())
    panel.usage_figure(store.lineage, first)
    for _ in range(25):
        same = read_simulation_usage(store.continuation())
        assert same is first
        panel.usage_figure(store.lineage, same)
    assert USAGE_METRICS["refresh"] == 26 and USAGE_METRICS["aggregate"] == 1
    assert panel.USAGE_PANEL_METRICS["figure_build"] == 1
    store.response("inv-2", 0, openai_usage(10, 5))
    changed = read_simulation_usage(store.continuation())
    assert changed.revision != first.revision and changed.agent_tokens == 30
    panel.usage_figure(store.lineage, changed)
    assert USAGE_METRICS["aggregate"] == 2 and panel.USAGE_PANEL_METRICS["figure_build"] == 2
    # Only new rows were read on the change: incremental, not a rescan.
    assert USAGE_METRICS["rows"] == 2


def test_chart_history_is_bounded_and_keeps_first_and_last_cumulative_values(tmp_path):
    points = [(float(n), n * 10, n) for n in range(5003)]
    sampled = downsample(points)
    assert len(sampled) == POINT_LIMIT and sampled[0] == points[0] and sampled[-1] == points[-1]
    assert [p[0] for p in sampled] == sorted(p[0] for p in sampled)

    store = Store(tmp_path / "store.db")
    for n in range(2500):
        minute, second = divmod(n, 60)
        store.invocation(f"inv-{n}", "agent")
        store.response(f"inv-{n}", 0, openai_usage(10, 1),
                       recorded=f"2026-10-30T{minute // 60:02d}:{minute % 60:02d}:{second:02d}Z")
    snapshot = read_simulation_usage(store.continuation())
    assert len(snapshot.points) <= POINT_LIMIT
    assert snapshot.points[-1][1:] == (25_000, 2_500)  # Totals stay exact.
    assert snapshot.input_tokens == 25_000
    elapsed = [p[0] for p in snapshot.points]
    assert elapsed == sorted(elapsed)

    from simulation_engine.interface_designs.run_usage_panel import usage_figure
    figure = usage_figure(store.lineage, snapshot)
    assert all(len(trace.x) <= POINT_LIMIT for trace in figure.data)
    assert len(figure.to_json()) < 200_000


def test_unchanged_preview_file_is_not_reread_or_reparsed(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from simulation_engine.interface_designs import response_preview_panel as panel

    preview = writer(tmp_path)
    preview.submit({"call_id": "c", "element_type": "Agent", "element_id": 1, "role": "r",
                    "channel": "input", "text": "prompt", "status": "sent"})
    flush(preview)
    monkeypatch.setattr(panel, "st", SimpleNamespace(session_state={}))
    panel.PREVIEW_METRICS.clear()
    for _ in range(40):
        assert panel._read_snapshot(tmp_path, "p", "a", "key") is False
    assert panel.PREVIEW_METRICS == {"refresh": 40, "read": 1}
    assert panel.st.session_state["key"]["input_entries"][0]["text"] == "prompt"
    preview.submit({"call_id": "c", "element_type": "Agent", "element_id": 1, "role": "r",
                    "text": "reply", "status": "streaming"})
    flush(preview)  # Atomic replace: a new file identity is read exactly once.
    for _ in range(5):
        panel._read_snapshot(tmp_path, "p", "a", "key")
    assert panel.PREVIEW_METRICS["read"] == 2
    assert panel._read_snapshot(tmp_path, "p", "missing", "other") is False
