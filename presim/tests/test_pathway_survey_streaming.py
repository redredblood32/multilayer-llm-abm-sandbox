"""Provider parity fixtures adapted from the simulation preview tests."""
import asyncio
from io import BytesIO
import json
import httpx
import pytest
import requests
from pre_simulation.pathway_builder.llm import llm_router_memory_pathway as router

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


@pytest.mark.parametrize("provider_cls", [router.MemoryPathwayOpenAIProvider,
    router.MemoryPathwayOpenRouterProvider, router.MemoryPathwayOllamaProvider])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_provider_streams_unicode_and_returns_complete_response(monkeypatch, provider_cls, asynchronous):
    parts = ["a" * 61 + "🌏", " café 中文", "\nlast line"]
    ollama = provider_cls is router.MemoryPathwayOllamaProvider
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
    if provider_cls is router.MemoryPathwayOpenRouterProvider:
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
    client = router.MemoryPathwayOpenRouterProvider("test-model", {"apikey": "test-secret"})
    options = {"tool_choice": {"type": "function", "function": {"name": "answer"}},
               "tools": [{"type": "function", "function": {"name": "answer", "parameters": {"type": "object"}}}]}
    seen = []
    kwargs = dict(request_kwargs=options, on_text_delta=seen.append)
    result = asyncio.run(client.async_generate("prompt", **kwargs)) if asynchronous else client.generate("prompt", **kwargs)
    expected = {"id": "response-1", "model": "test-model", "usage": chunks[-1]["usage"], "choices": [{"finish_reason": "tool_calls", "message": {
        "content": "", "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "answer", "arguments": '{"x":"🌏"}'}}],
        "reasoning": "private thought", "reasoning_details": [{"index": 0, "type": "reasoning.text", "text": "first second"}]}}]}
    package = router._extract_chat_response_package(expected)
    router._enforce_forced_tool_response(package, "answer")
    assert client.last_response_package == package
    assert result == '{"x":"🌏"}' == "".join(seen)


@pytest.mark.parametrize("body", [sse([choice({"content": '{"partial":'})], done=False),
    sse([choice({"content": "partial"}), {"error": {"message": "failed"}}]),
    b'data: invalid\n\n', b'{"response":"partial","done":false}\n'])
def test_incomplete_stream_never_returns_partial_success(monkeypatch, body):
    fake_http(monkeypatch, body)
    cls = router.MemoryPathwayOllamaProvider if body.startswith(b'{') else router.MemoryPathwayOpenRouterProvider
    with pytest.raises(RuntimeError, match="stream"):
        cls("test-model", {"apikey": "secret"}).generate("prompt", on_text_delta=lambda _: None)


def test_preview_exception_does_not_change_provider_result(monkeypatch):
    fake_http(monkeypatch, sse([choice({"content": "complete"}), choice(finish="stop")]))
    def broken(_):
        raise OSError("preview failed")
    assert router.MemoryPathwayOpenAIProvider("test-model", {"apikey": "secret"}).generate("prompt", on_text_delta=broken) == "complete"
