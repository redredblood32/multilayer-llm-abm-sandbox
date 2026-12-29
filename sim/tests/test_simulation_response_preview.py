from __future__ import annotations

import asyncio
from io import BytesIO
import json
from pathlib import Path
import threading
import time

import httpx
import pytest
import requests
import tiktoken

from simulation_engine.headless import api
from simulation_engine.headless.response_preview import ResponsePreviewWriter, QUEUE_CAPACITY, CHUNK_CHARS
from simulation_engine.llm import llm_router_sim_engine as router
from simulation_engine.llm.llm_model_capabilities_sim_engine import SIM_ENGINE_AGENT_LLM_ROLES, SIM_ENGINE_GENERATOR_LLM_ROLES
from simulation_engine.llm.response_preview_context import bind_preview_role, preview_sink, text_delta_callback


def sse(chunks, *, done=True):
    return (": keepalive\n\n" + "".join("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n" for chunk in chunks)
            + ("data: [DONE]\n\n" if done else "")).encode()


def choice(delta=None, finish=None):
    return {"id": "response-1", "model": "test-model", "choices": [
        {"index": 0, "delta": delta or {}, "finish_reason": finish}]}


def fake_http(monkeypatch, body):
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(body)
        response.encoding = "utf-8"
        return response

    original_client = httpx.AsyncClient

    def handler(request):
        calls.append({"json": json.loads(request.content)})
        return httpx.Response(200, content=body)

    monkeypatch.setattr(router.requests, "post", post)
    monkeypatch.setattr(router.httpx, "AsyncClient", lambda **kwargs: original_client(
        **kwargs, transport=httpx.MockTransport(handler)))
    return calls


@pytest.mark.parametrize("provider_cls", [router.SimulationEngineOpenAIProvider,
    router.SimulationEngineOpenRouterProvider, router.SimulationEngineOllamaProvider])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_provider_streams_unicode_and_returns_complete_response(monkeypatch, provider_cls, asynchronous):
    parts = ["a" * 61 + "🌏", " café 中文", "\nlast line"]
    ollama = provider_cls is router.SimulationEngineOllamaProvider
    body = ("".join(json.dumps({"response": part, "done": False}, ensure_ascii=False) + "\n" for part in parts)
            + json.dumps({"response": "", "done": True}) + "\n").encode() if ollama else sse(
                [*[choice({"content": part}) for part in parts], choice(finish="stop"),
                 {"choices": [], "usage": {"completion_tokens": 24}}])
    calls = fake_http(monkeypatch, body)
    client = provider_cls("test-model", {"apikey": "test-secret"})
    seen = []
    kwargs = {"on_text_delta": seen.append}
    result = asyncio.run(client.async_generate("prompt", **kwargs)) if asynchronous else client.generate("prompt", **kwargs)
    assert result == "".join(parts) == "".join(seen)
    assert calls[0]["json"]["stream"] is True
    if provider_cls is router.SimulationEngineOpenRouterProvider:
        assert client.last_response_package["usage"] == {"completion_tokens": 24}
        assert client.last_response_package["response_id"] == "response-1"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_forced_tool_stream_preserves_package_and_hides_reasoning(monkeypatch, asynchronous):
    chunks = [choice({"reasoning": "private", "reasoning_details": [{"index": 0, "type": "reasoning.text", "text": "first "}]}),
              choice({"reasoning": " thought", "reasoning_details": [{"index": 0, "type": "reasoning.text", "text": "second"}],
                      "tool_calls": [{"index": 0, "id": "call-1", "type": "function", "function": {"name": "answer", "arguments": '{"x":'}}]}),
              choice({"tool_calls": [{"index": 0, "function": {"arguments": '"🌏"}'}}]}),
              choice(finish="tool_calls"), {"choices": [], "usage": {"completion_tokens_details": {"reasoning_tokens": 7}}}]
    fake_http(monkeypatch, sse(chunks))
    client = router.SimulationEngineOpenRouterProvider("test-model", {"apikey": "test-secret"})
    options = {"tool_choice": {"type": "function", "function": {"name": "answer"}},
               "tools": [{"type": "function", "function": {"name": "answer", "parameters": {"type": "object"}}}]}
    seen = []
    kwargs = dict(request_kwargs=options, on_text_delta=seen.append)
    result = asyncio.run(client.async_generate("prompt", **kwargs)) if asynchronous else client.generate("prompt", **kwargs)
    # The stream explicitly ends with tool_calls; the complete expected packet
    # must retain that finish reason as well as the accumulated message.
    expected = {"id": "response-1", "model": "test-model", "usage": chunks[-1]["usage"], "choices": [{"finish_reason": "tool_calls", "message": {
        "content": "", "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "answer", "arguments": '{"x":"🌏"}'}}],
        "reasoning": "private thought", "reasoning_details": [{"index": 0, "type": "reasoning.text", "text": "first second"}]}}]}
    package = router._extract_response_package(expected)
    router._enforce_forced_tool(package, "answer")
    assert client.last_response_package == package
    assert result == '{"x":"🌏"}' == "".join(seen)


@pytest.mark.parametrize("body", [sse([choice({"content": '{"partial":'})], done=False),
    sse([choice({"content": "partial"}), {"error": {"message": "failed"}}]),
    b'data: invalid\n\n', b'{"response":"partial","done":false}\n'])
def test_incomplete_stream_never_returns_partial_success(monkeypatch, body):
    fake_http(monkeypatch, body)
    cls = router.SimulationEngineOllamaProvider if body.startswith(b'{') else router.SimulationEngineOpenRouterProvider
    with pytest.raises(RuntimeError, match="stream"):
        cls("test-model", {"apikey": "secret"}).generate("prompt", on_text_delta=lambda _: None)


def test_preview_exception_does_not_change_provider_result(monkeypatch):
    fake_http(monkeypatch, sse([choice({"content": "complete"}), choice(finish="stop")]))
    def broken(_):
        raise OSError("preview failed")
    assert router.SimulationEngineOpenAIProvider("test-model", {"apikey": "secret"}).generate("prompt", on_text_delta=broken) == "complete"


def test_every_role_has_independent_identity_and_preserves_provider_attributes():
    events = []
    def llm(prompt):
        text_delta_callback.get()("reply")
        return "reply"
    llm.provider_client = object()
    sink_token = preview_sink.set(events.append)
    try:
        for kind, roles in [("Agent", SIM_ENGINE_AGENT_LLM_ROLES), ("Generator", SIM_ENGINE_GENERATOR_LLM_ROLES)]:
            for role in roles:
                bound = bind_preview_role(llm, element_type=kind, element_id=42, role=role)
                assert bound.provider_client is llm.provider_client
                assert bound("prompt") == bound("prompt") == "reply"
    finally:
        preview_sink.reset(sink_token)
    text_events = [e for e in events if e["text"]]
    assert len(text_events) == len({e["call_id"] for e in text_events}) == 18
    assert all(e["element_id"] == 42 for e in events)
    assert text_delta_callback.get() is None


def test_async_identity_is_task_local_and_failures_are_incomplete():
    events = []
    async def llm(prompt):
        text_delta_callback.get()(prompt)
        await asyncio.sleep(0)
        if prompt == "bad":
            raise ValueError("provider failed")
        text_delta_callback.get()(prompt)
        return prompt
    token = preview_sink.set(events.append)
    try:
        a = bind_preview_role(llm, element_type="Agent", element_id="a", role="responder")
        b = bind_preview_role(llm, element_type="Generator", element_id="b", role="planner")
        async def run():
            return await asyncio.gather(a("good"), b("bad"), return_exceptions=True)
        results = asyncio.run(run())
    finally:
        preview_sink.reset(token)
    assert results[0] == "good" and isinstance(results[1], ValueError)
    assert [e["status"] for e in events if e["element_id"] == "b"][-1] == "incomplete"
    assert all(e["element_id"] == ("a" if e["text"] == "good" else "b") for e in events if e["text"])


def event(text, *, call_id="call", status="streaming", element_id="agent-1"):
    return dict(text=text, call_id=call_id, status=status, element_id=element_id, element_type="Agent", role="responder")


def writer(tmp_path):
    run_dir = tmp_path / "simulation_headless" / "p" / "runtime" / "runs" / "a"
    result = ResponsePreviewWriter(run_dir, project_id="p", attempt_id="a")
    result._encoder = tiktoken.get_encoding("cl100k_base")
    return result


def test_rolling_token_limit_unicode_special_tokens_and_reconnect(tmp_path):
    preview = writer(tmp_path)
    for n in range(80):
        preview.submit(event(("🌏 café 中文 <|endoftext|> " * 20), call_id=str(n), element_id=n))
        preview._drain()
    preview.submit(event("", call_id="79", status="completed"))
    preview._drain()
    preview._publish()
    snapshot = api.read_simulation_response_preview(tmp_path, "p", "a")
    assert snapshot["token_count"] <= 2000
    assert snapshot["token_count"] == sum(len(preview._encoder.encode(e["text"], disallowed_special=())) for e in snapshot["entries"])
    assert snapshot["entries"][-1]["element_id"] == 79
    assert snapshot["entries"][-1]["status"] == "completed"
    assert "�" not in "".join(e["text"] for e in snapshot["entries"])
    preview.stop()
    assert api.read_simulation_response_preview(tmp_path, "p", "a") == snapshot
    assert api.read_simulation_response_preview(tmp_path, "p", "new") is None
    assert not (tmp_path / "simulation_headless/p/runtime/runs/new").exists()


def test_queue_is_bounded_drops_oldest_and_never_waits_on_lock(tmp_path):
    preview = writer(tmp_path)
    for n in range(QUEUE_CAPACITY + 20):
        preview.submit(event(str(n)))
    assert len(preview._queue) == QUEUE_CAPACITY
    assert preview._queue[0]["text"] == "20"
    with preview._lock:
        start = time.monotonic()
        preview.submit(event("dropped"))
        assert time.monotonic() - start < 0.1
    preview.submit(event("x" * 100_000))
    assert all(len(e["text"]) <= CHUNK_CHARS for e in preview._queue)
    preview._drain()
    preview._publish()
    assert api.read_simulation_response_preview(tmp_path, "p", "a")["dropped_updates"] > 0


def test_stalled_writer_cannot_block_generation_or_stop(tmp_path, monkeypatch):
    preview = writer(tmp_path)
    entered, release = threading.Event(), threading.Event()
    def stalled_write(*args):
        entered.set()
        release.wait(5)
    monkeypatch.setattr("simulation_engine.headless.response_preview.atomic_write_json", stalled_write)
    preview.submit(event("first"))
    preview.start()
    try:
        assert entered.wait(2)
        body = sse([*[choice({"content": "text "}) for _ in range(1000)], choice(finish="stop")])
        fake_http(monkeypatch, body)
        client = router.SimulationEngineOpenAIProvider("test-model", {"apikey": "secret"})
        start = time.monotonic()
        result = client.generate("prompt", on_text_delta=lambda text: preview.submit(event(text)))
        preview.stop()
        assert result == "text " * 1000
        assert time.monotonic() - start < 1
        assert not release.is_set() and preview._thread.is_alive()
        assert len(preview._queue) == QUEUE_CAPACITY
    finally:
        release.set()
        preview.stop()
        preview._thread.join(timeout=2)


def test_disk_failure_and_snapshot_identity_are_isolated(tmp_path, monkeypatch):
    preview = writer(tmp_path)
    preview.submit(event("saved"))
    preview._drain()
    preview._publish()
    content = json.loads(preview.path.read_text())
    content["attempt_id"] = "wrong"
    preview.path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="identity"):
        api.read_simulation_response_preview(tmp_path, "p", "a")
    with pytest.raises(ValueError, match="unsafe"):
        api.read_simulation_response_preview(tmp_path, "p", "../a")


def test_detached_worker_finishes_while_preview_write_is_stalled(tmp_path, monkeypatch):
    from test_simulation_headless_worker import _attempt_store, _write_success_artifacts
    from simulation_engine.headless.worker import run_simulation_worker
    from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime

    store, repo, _, plan = _attempt_store(tmp_path)
    entered, release = threading.Event(), threading.Event()
    def stalled_write(*args):
        entered.set()
        release.wait(5)
    monkeypatch.setattr("simulation_engine.headless.response_preview.atomic_write_json", stalled_write)
    fake_http(monkeypatch, sse([choice({"content": "the full response"}), choice(finish="stop")]))
    llm_router = router.SimulationEngineLLMRouter()
    monkeypatch.setattr(llm_router, "_canonical_model", lambda provider, model: model)
    monkeypatch.setattr(llm_router, "_provider", lambda *args: router.SimulationEngineOpenAIProvider("test-model", {"apikey": "secret"}))
    report = {"run_id": plan["run_config"]["run_id"], "status": "success", "decision_points": {},
              "run_summary": {"execution_failure_count": 0, "execution_failures": []}}
    class Processor:
        def __init__(self, **kwargs):
            pass
        def run(self):
            observed = bind_preview_role(llm_router.route("openai", "test-model"),
                element_type="Agent", element_id="test-agent", role="responder")
            assert observed("prompt") == "the full response"
            assert entered.wait(2)
            _write_success_artifacts(repo, plan, report)
            return report
    monkeypatch.setattr(runtime, "processor", Processor)
    try:
        run_simulation_worker(store.run_dir)
        assert not release.is_set()
        assert store.read_state().status == "completed"
        assert store.worker_exit_path.is_file()
        assert preview_sink.get() is None
    finally:
        release.set()


def test_async_router_uses_bound_preview_without_changing_result(monkeypatch):
    fake_http(monkeypatch, sse([choice({"content": "async response"}), choice(finish="stop")]))
    owner = router.SimulationEngineLLMRouter()
    monkeypatch.setattr(owner, "_canonical_model", lambda provider, model: model)
    monkeypatch.setattr(owner, "_provider", lambda *args: router.SimulationEngineOpenAIProvider("test-model", {"apikey": "secret"}))
    events = []
    token = preview_sink.set(events.append)
    try:
        observed = bind_preview_role(owner.route_async("openai", "test-model"),
            element_type="Agent", element_id="async-agent", role="summary")
        assert asyncio.run(observed("prompt")) == "async response"
    finally:
        preview_sink.reset(token)
    responses = [e for e in events if e.get("channel") != "input"]
    inputs = [e for e in events if e.get("channel") == "input"]
    assert "".join(e["text"] for e in responses) == "async response"
    assert responses[-1]["status"] == "completed"
    # The direct router path publishes its input once, tagged with the same call.
    assert [e["text"] for e in inputs] == ["Prompt\nprompt"]
    assert inputs[0]["call_id"] == responses[-1]["call_id"]


def test_failed_preview_write_can_recover_without_losing_latest_text(tmp_path, monkeypatch):
    import simulation_engine.headless.response_preview as module
    preview = writer(tmp_path)
    failed, recovered = threading.Event(), threading.Event()
    real_write = module.atomic_write_json
    def flaky_write(path, value):
        if not failed.is_set():
            failed.set()
            raise OSError("disk unavailable")
        real_write(path, value)
        recovered.set()
    monkeypatch.setattr(module, "atomic_write_json", flaky_write)
    preview.submit(event("before "))
    preview.start()
    try:
        assert failed.wait(2)
        preview.submit(event("after"))
        assert recovered.wait(2)
        assert api.read_simulation_response_preview(tmp_path, "p", "a")["entries"][-1]["text"] == "before after"
    finally:
        preview.stop()
        preview._thread.join(timeout=2)
