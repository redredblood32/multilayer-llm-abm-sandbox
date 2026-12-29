"""Offline boundary tests shared across all five project-owned modules.

Covers the reference extraction contract, strict JSON loading, each OpenRouter
provider integration (mocked HTTP only), the Reflection pooled and legacy
paths, survey correction routing, and descriptor preservation.
"""
from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _sub in ("presim", "sim", str(ROOT)):
    _p = str(ROOT / _sub) if _sub != str(ROOT) else _sub
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pre_simulation.profile_builder.llm import final_answer_boundary as profile_boundary
from pre_simulation.profile_builder.llm.llm_router_data_sampler import (
    DataSamplerOpenRouterProvider,
)
from pre_simulation.network_builder.llm import final_answer_boundary as network_boundary
from pre_simulation.network_builder.llm.llm_router_network_engine import (
    NetworkEngineOpenRouterProvider,
)
from pre_simulation.network_builder.runtime.execution_runtime import (
    NetworkSandboxLLMCallable,
)
from pre_simulation.pathway_builder.llm import final_answer_boundary as pathway_boundary
from pre_simulation.pathway_builder.llm import llm_router_memory_pathway as pathway_router_module
from pre_simulation.pathway_builder.llm.llm_router_memory_pathway import (
    MemoryPathwayOpenRouterProvider,
)
from pre_simulation.pathway_builder.llm.streaming import ResponseStream as PathwayResponseStream
from pre_simulation.pathway_builder.llm.preview_context import ObservedClient
from pre_simulation.pathway_builder.survey.harness import policy as survey_policy
from pre_simulation.pathway_builder.survey.harness import prompts as survey_prompts
from pre_simulation.pathway_builder.survey.harness import calls as survey_calls
from pre_simulation.pathway_builder.survey import json_io as survey_json_io

from simulation_engine.llm import final_answer_boundary as sim_boundary
from simulation_engine.llm import llm_router_sim_engine as sim_router_module
from simulation_engine.llm.llm_router_sim_engine import SimulationEngineOpenRouterProvider
from simulation_engine.llm.llm_model_capabilities_sim_engine import (
    validate_sim_engine_llm_descriptor,
)

from reflection_engine.Reflection_engine_main.llm import (
    final_answer_boundary as reflection_boundary,
    llm_router_reflection as reflection_router,
)
from reflection_engine.Reflection_engine_main.llm.llm_router_reflection import (
    AsyncOpenRouterReflectionSession,
    ReflectionOpenRouterProvider,
    ReflectionLLMRouter,
)
from reflection_engine.Reflection_engine_main import llm_client as reflection_legacy
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    validate_reflection_llm_descriptor,
)


ALL_MODULES = [
    pytest.param(profile_boundary, id="profile"),
    pytest.param(network_boundary, id="network"),
    pytest.param(pathway_boundary, id="pathway"),
    pytest.param(sim_boundary, id="sim_engine"),
    pytest.param(reflection_boundary, id="reflection"),
]

HERMES = "nousresearch/hermes-4-405b"
BOUNDARY_KWARGS = {
    "reasoning_effort": "on",
    "final_answer_boundary": "hermes_final_answer.v1",
    "temperature": 0.2,
    "max_tokens": 3600,
}


def markers_from_system(system: str) -> tuple[str, str]:
    start = end = None
    for line in system.splitlines():
        if line.startswith("BEGIN_FINAL_ANSWER_"):
            start = line.strip()
        if line.startswith("END_FINAL_ANSWER_"):
            end = line.strip()
    assert start and end, "markers missing from augmented system message"
    return start, end


def marked(start: str, end: str, body: str, prefix: str = "Reasoning first. Draft: {\"draft\": true}") -> str:
    return f"{prefix}\n{start}\n{body}\n{end}\n"


def openrouter_response(content: str, finish_reason: str = "stop") -> dict:
    return {
        "id": "gen-test-1",
        "model": HERMES,
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 22, "total_tokens": 33},
    }


# ---------------------------------------------------------------------------
# Reference extraction contract, parametrized over all five local modules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module", ALL_MODULES)
class TestBoundaryContract:
    def test_valid_answer_with_prose_and_json_drafts(self, module):
        boundary = module.Boundary.create()
        raw = marked(boundary.start, boundary.end, '{"answer": "B"}')
        separated = module.extract_final_answer(raw, boundary, finish_reason="stop")
        assert separated.final_content == '{"answer": "B"}'
        assert '"draft": true' in separated.pre_answer_content
        assert separated.raw_content == raw

    def test_json_object_array_and_plain_text(self, module):
        boundary = module.Boundary.create()
        obj = module.extract_final_answer(
            marked(boundary.start, boundary.end, '{"a": 1}'), boundary, finish_reason="stop"
        )
        arr = module.extract_final_answer(
            marked(boundary.start, boundary.end, '[1, 2, 3]'), boundary, finish_reason="stop"
        )
        txt = module.extract_final_answer(
            marked(boundary.start, boundary.end, 'Just a plain answer.'), boundary, finish_reason="stop"
        )
        assert obj.final_content == '{"a": 1}'
        assert arr.final_content == "[1, 2, 3]"
        assert txt.final_content == "Just a plain answer."

    def test_missing_opening_or_closing_marker(self, module):
        boundary = module.Boundary.create()
        body = '{"a": 1}'
        with pytest.raises(module.FinalAnswerBoundaryError) as exc:
            module.extract_final_answer(f"noise\n{body}\n{boundary.end}\n", boundary, finish_reason="stop")
        assert exc.value.code == "missing_or_duplicate_start"
        with pytest.raises(module.FinalAnswerBoundaryError) as exc:
            module.extract_final_answer(f"noise\n{boundary.start}\n{body}\n", boundary, finish_reason="stop")
        assert exc.value.code == "missing_or_duplicate_end"

    def test_duplicate_markers_and_multiple_blocks(self, module):
        boundary = module.Boundary.create()
        body = '{"a": 1}'
        duplicated = marked(boundary.start, boundary.end, body) + "\n" + marked(boundary.start, boundary.end, body)
        with pytest.raises(module.FinalAnswerBoundaryError) as exc:
            module.extract_final_answer(duplicated, boundary, finish_reason="stop")
        assert exc.value.code in {"missing_or_duplicate_start", "missing_or_duplicate_end"}

    def test_reversed_markers(self, module):
        boundary = module.Boundary.create()
        raw = f"thoughts\n{boundary.end}\n{{'a': 1}}\n{boundary.start}\n"
        with pytest.raises(module.FinalAnswerBoundaryError) as exc:
            module.extract_final_answer(raw, boundary, finish_reason="stop")
        assert exc.value.code in {"missing_or_duplicate_end", "reversed_markers"}

    def test_marker_embedded_inside_another_line(self, module):
        boundary = module.Boundary.create()
        raw = f"prefix {boundary.start} suffix\n{{'a': 1}}\n{boundary.end}\n"
        with pytest.raises(module.FinalAnswerBoundaryError) as exc:
            module.extract_final_answer(raw, boundary, finish_reason="stop")
        assert exc.value.code in {"missing_or_duplicate_start", "marker_not_on_its_own_line"}

    def test_empty_final_body(self, module):
        boundary = module.Boundary.create()
        with pytest.raises(module.FinalAnswerBoundaryError) as exc:
            module.extract_final_answer(
                f"thinking\n{boundary.start}\n   \n{boundary.end}\n", boundary, finish_reason="stop"
            )
        assert exc.value.code == "empty_final_answer"

    def test_trailing_content_after_closing_marker(self, module):
        boundary = module.Boundary.create()
        raw = marked(boundary.start, boundary.end, '{"a": 1}') + "One more thing.\n"
        with pytest.raises(module.FinalAnswerBoundaryError) as exc:
            module.extract_final_answer(raw, boundary, finish_reason="stop")
        assert exc.value.code == "trailing_content"

    @pytest.mark.parametrize("finish", ["length", "max_tokens", "content_filter", None])
    def test_truncated_or_unexpected_finish(self, module, finish):
        boundary = module.Boundary.create()
        with pytest.raises(module.FinalAnswerBoundaryError) as exc:
            module.extract_final_answer(
                marked(boundary.start, boundary.end, '{"a": 1}'), boundary, finish_reason=finish
            )
        assert exc.value.code == "incomplete_or_unexpected_finish"

    def test_streaming_chunks_split_at_every_marker_character(self, module):
        boundary = module.Boundary.create()
        full = marked(boundary.start, boundary.end, '{"answer": "A"}')
        chunks = [full[i : i + 1] for i in range(len(full))]
        reassembled = "".join(chunks)
        separated = module.extract_final_answer(reassembled, boundary, finish_reason="stop")
        assert separated.final_content == '{"answer": "A"}'

    def test_prepare_boundary_augments_system_and_keeps_reasoning(self, module):
        system, options, boundary = module.prepare_boundary(
            provider="openrouter",
            model=HERMES,
            system_message="You are a survey respondent.",
            request_kwargs=dict(BOUNDARY_KWARGS),
        )
        assert boundary is not None
        assert "final_answer_boundary" not in options
        assert options["reasoning_effort"] == "on"
        assert boundary.start in system and boundary.end in system
        assert "You are a survey respondent." in system

    def test_prepare_boundary_rejects_misuse(self, module):
        with pytest.raises(ValueError):
            module.prepare_boundary(
                provider="openrouter", model=HERMES, system_message="s",
                request_kwargs={"final_answer_boundary": "other.v9"},
            )
        with pytest.raises(ValueError):
            module.prepare_boundary(
                provider="openrouter", model="openai/gpt-5.6-luna", system_message="s",
                request_kwargs=dict(BOUNDARY_KWARGS),
            )
        with pytest.raises(ValueError):
            module.prepare_boundary(
                provider="openrouter", model=HERMES, system_message="s",
                request_kwargs={**BOUNDARY_KWARGS, "tools": [{"type": "function", "function": {}}]},
            )
        with pytest.raises(ValueError):
            module.prepare_boundary(
                provider="openrouter", model=HERMES, system_message="s",
                request_kwargs={"reasoning_effort": "on", "final_answer_boundary": "hermes_final_answer.v1",
                                "response_format": {"type": "json_schema"}},
            )
        with pytest.raises(ValueError):
            module.prepare_boundary(
                provider="openrouter", model=HERMES, system_message="s",
                request_kwargs={"reasoning": {"enabled": False}, "final_answer_boundary": "hermes_final_answer.v1"},
            )

    def test_prepare_boundary_passthrough_without_option(self, module):
        system, options, boundary = module.prepare_boundary(
            provider="openrouter", model=HERMES, system_message="s", request_kwargs={"temperature": 0.1}
        )
        assert boundary is None
        assert system == "s"
        assert options == {"temperature": 0.1}


@pytest.mark.parametrize("module", ALL_MODULES)
class TestStrictJson:
    def test_malformed_json(self, module):
        with pytest.raises(ValueError):
            module.strict_json_loads('{"a": 1')

    def test_multiple_json_values_rejected_by_extraction_body(self, module):
        boundary = module.Boundary.create()
        raw = marked(boundary.start, boundary.end, '{"a": 1} {"b": 2}')
        separated = module.extract_final_answer(raw, boundary, finish_reason="stop")
        with pytest.raises(ValueError):
            module.strict_json_loads(separated.final_content)

    def test_commentary_inside_final_block(self, module):
        boundary = module.Boundary.create()
        raw = marked(boundary.start, boundary.end, 'Here you go: {"a": 1}')
        separated = module.extract_final_answer(raw, boundary, finish_reason="stop")
        with pytest.raises(ValueError):
            module.strict_json_loads(separated.final_content)

    def test_duplicate_keys(self, module):
        with pytest.raises(ValueError):
            module.strict_json_loads('{"a": 1, "a": 2}')

    def test_nan_and_infinity(self, module):
        for text in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with pytest.raises(ValueError):
                module.strict_json_loads(text)

    def test_schema_violation_after_strict_load(self, module):
        boundary = module.Boundary.create()
        raw = marked(boundary.start, boundary.end, '{"wrong": "shape"}')
        value = module.strict_json_loads(
            module.extract_final_answer(raw, boundary, finish_reason="stop").final_content
        )
        with pytest.raises(KeyError):
            _ = value["answer"]


# ---------------------------------------------------------------------------
# Provider integrations with mocked HTTP transports
# ---------------------------------------------------------------------------

PROVIDERS = [
    pytest.param(
        DataSamplerOpenRouterProvider,
        profile_boundary,
        "profile",
        id="profile",
    ),
    pytest.param(
        NetworkEngineOpenRouterProvider,
        network_boundary,
        "network",
        id="network",
    ),
    pytest.param(
        MemoryPathwayOpenRouterProvider,
        pathway_boundary,
        "pathway",
        id="pathway",
    ),
    pytest.param(
        SimulationEngineOpenRouterProvider,
        sim_boundary,
        "sim_engine",
        id="sim_engine",
    ),
    pytest.param(
        ReflectionOpenRouterProvider,
        reflection_boundary,
        "reflection",
        id="reflection",
    ),
]


def make_provider(cls, model=HERMES):
    return cls(model=model, config={"apikey": "sk-test-key"}, request_timeout=30)


class TransportStub:
    """Records payloads and returns a correctly marked completion per call."""

    def __init__(self, module_of_provider, body='{"answer": "B"}', finish="stop"):
        self.payloads = []
        self.module = module_of_provider
        self.body = body
        self.finish = finish

    def _content(self, payload):
        system = payload["messages"][0]["content"]
        if "BEGIN_FINAL_ANSWER_" in system:
            start, end = markers_from_system(system)
            return marked(start, end, self.body)
        return self.body

    def __call__(self, provider_name, url, headers, payload, timeout):
        self.payloads.append(payload)
        return openrouter_response(self._content(payload), finish_reason=self.finish)


class AsyncTransportStub(TransportStub):
    async def __call__(self, provider_name, url, headers, payload, timeout):
        self.payloads.append(payload)
        return openrouter_response(self._content(payload), finish_reason=self.finish)


@pytest.mark.parametrize("provider_cls,boundary_mod,project", PROVIDERS)
class TestProviderIntegration:
    def make_stub(self, monkeypatch, provider, body='{"answer": "B"}', finish="stop"):
        stub = TransportStub(None, body=body, finish=finish)
        # Reflection owns its synchronous transport and inherits async_generate.
        if isinstance(provider, ReflectionOpenRouterProvider):
            router = sim_router_module
            monkeypatch.setattr(reflection_router, "_post_reflection_json", stub)
        else:
            import importlib

            router = importlib.import_module(type(provider).__module__)
            monkeypatch.setattr(router, "_post_json", stub)
        async_stub = AsyncTransportStub(None, body=body, finish=finish)
        monkeypatch.setattr(router, "_post_json_async", async_stub)
        return stub, async_stub

    def test_sync_boundary_request_shape_and_extraction(self, monkeypatch, provider_cls, boundary_mod, project):
        provider = make_provider(provider_cls)
        stub, _ = self.make_stub(monkeypatch, provider)
        result = provider.generate("What is the answer?", system_message="Be precise.",
                                   request_kwargs=dict(BOUNDARY_KWARGS))
        assert result == '{"answer": "B"}'
        payload = stub.payloads[0]
        # Local policy never leaves the application.
        assert "final_answer_boundary" not in payload
        assert "final_answer_boundary" not in json.dumps(payload)
        assert payload["reasoning"] == {"enabled": True}
        assert "response_format" not in payload
        assert "tools" not in payload
        assert "tool_choice" not in payload
        package = provider.last_response_package
        assert package["boundary_status"] == "valid"
        assert package["boundary_policy"] == "hermes_final_answer.v1"
        assert package["final_content"] == '{"answer": "B"}'
        assert '"draft": true' in package["pre_answer_content"]
        assert package["finish_reason"] == "stop"

    def test_async_boundary_request_uses_own_module(self, monkeypatch, provider_cls, boundary_mod, project):
        provider = make_provider(provider_cls)
        assert provider.BOUNDARY_MODULE is boundary_mod
        _, async_stub = self.make_stub(monkeypatch, provider)
        result = asyncio.run(provider.async_generate("Q?", system_message="s",
                                                     request_kwargs=dict(BOUNDARY_KWARGS)))
        assert result == '{"answer": "B"}'
        payload = async_stub.payloads[0]
        assert "final_answer_boundary" not in json.dumps(payload)
        assert payload["reasoning"] == {"enabled": True}
        assert provider.last_response_package["boundary_status"] == "valid"

    def test_policy_disabled_keeps_existing_behavior(self, monkeypatch, provider_cls, boundary_mod, project):
        provider = make_provider(provider_cls)
        stub, _ = self.make_stub(monkeypatch, provider, body="RAW UNSEPARATED CONTENT")
        result = provider.generate("Q?", system_message="s",
                                   request_kwargs={"temperature": 0.2, "max_tokens": 100})
        assert result == "RAW UNSEPARATED CONTENT"
        payload = stub.payloads[0]
        assert "final_answer_boundary" not in payload
        assert "reasoning" in payload  # Hermes toggle default stays enabled
        package = provider.last_response_package
        assert "boundary_status" not in package
        assert package["content"] == "RAW UNSEPARATED CONTENT"

    def test_invalid_boundary_keeps_raw_diagnostics(self, monkeypatch, provider_cls, boundary_mod, project):
        provider = make_provider(provider_cls)

        def broken(provider_name, url, headers, payload, timeout):
            system = payload["messages"][0]["content"]
            start, _ = markers_from_system(system)
            return openrouter_response(f"no markers at all\n{start}\n")  # end marker missing

        if isinstance(provider, ReflectionOpenRouterProvider):
            monkeypatch.setattr(reflection_router, "_post_reflection_json", broken)
        else:
            import importlib

            router = importlib.import_module(type(provider).__module__)
            monkeypatch.setattr(router, "_post_json", broken)
        with pytest.raises(boundary_mod.FinalAnswerBoundaryError):
            provider.generate("Q?", system_message="s", request_kwargs=dict(BOUNDARY_KWARGS))
        package = provider.last_response_package
        assert package["boundary_status"] == "invalid"
        assert "no markers at all" in package["raw_content"]
        assert package["content"] == ""

    def test_provider_routing_passthrough(self, monkeypatch, provider_cls, boundary_mod, project):
        provider = make_provider(provider_cls)
        stub, _ = self.make_stub(monkeypatch, provider)
        routing = {"order": ["nebius"], "allow_fallbacks": False}
        provider.generate("Q?", system_message="s",
                          request_kwargs={**BOUNDARY_KWARGS, "provider": routing})
        assert stub.payloads[0]["provider"] == routing


def test_out_of_order_concurrent_calls_keep_own_answers(monkeypatch):
    provider = make_provider(SimulationEngineOpenRouterProvider)
    results = {}
    started = threading.Event()
    release = threading.Event()
    calls = []

    def fake(provider_name, url, headers, payload, timeout):
        system = payload["messages"][0]["content"]
        start, end = markers_from_system(system)
        calls.append(system)
        index = len(calls)
        if index == 1:
            started.set()
            release.wait(2.0)  # first request finishes last
        body = '{"order": %d}' % index
        return openrouter_response(marked(start, end, body))

    monkeypatch.setattr(sim_router_module, "_post_json", fake)

    def run(name):
        results[name] = provider.generate(f"Q for {name}", system_message="s",
                                          request_kwargs=dict(BOUNDARY_KWARGS))

    t1 = threading.Thread(target=run, args=("slow",))
    t1.start()
    started.wait(2.0)
    t2 = threading.Thread(target=run, args=("fast",))
    t2.start()
    t2.join(5.0)
    release.set()
    t1.join(5.0)
    # Each caller receives its own request's final answer despite shared state.
    assert results["fast"] == '{"order": 2}'
    assert results["slow"] == '{"order": 1}'


def test_streaming_deltas_withheld_in_boundary_mode(monkeypatch):
    provider = make_provider(MemoryPathwayOpenRouterProvider)
    seen_deltas = []

    def fake_stream(**kwargs):
        callback = kwargs["on_text_delta"]
        system = kwargs["payload"]["messages"][0]["content"]
        start, end = markers_from_system(system)
        full = marked(start, end, '{"answer": "S"}')
        for i in range(0, len(full), 7):
            callback(full[i : i + 7])
        return openrouter_response(full)

    monkeypatch.setattr(pathway_router_module, "post_stream", fake_stream)
    result = provider.generate("Q?", system_message="s",
                               request_kwargs=dict(BOUNDARY_KWARGS),
                               on_text_delta=seen_deltas.append)
    assert result == '{"answer": "S"}'
    # Preview callbacks never observed raw deliberation or markers.
    assert seen_deltas == []
    assert provider.last_response_package["boundary_status"] == "valid"
    # Non-boundary streaming still forwards deltas.
    seen_deltas.clear()

    def fake_stream_plain(**kwargs):
        callback = kwargs["on_text_delta"]
        callback('{"plain": true}')
        return openrouter_response('{"plain": true}')

    monkeypatch.setattr(pathway_router_module, "post_stream", fake_stream_plain)
    result = provider.generate("Q?", system_message="s",
                               request_kwargs={"reasoning_effort": "on"},
                               on_text_delta=seen_deltas.append)
    assert result == '{"plain": true}'
    assert seen_deltas == ['{"plain": true}']


def test_pathway_stream_has_no_independent_output_size_limit() -> None:
    decoder = PathwayResponseStream(ollama=False, on_text_delta=lambda _text: None)
    content = "x" * (4 * 1024 * 1024 + 1)
    decoder.line("data: " + json.dumps({
        "choices": [{"delta": {"content": content}, "finish_reason": "stop"}]
    }))
    decoder.line("")
    decoder.line("data: [DONE]")
    decoder.line("")
    assert decoder.result()["choices"][0]["message"]["content"] == content


def test_sim_engine_streaming_normalizes_finish_reason(monkeypatch):
    """The reconstructed streamed choice must carry finish_reason for extraction."""
    provider = make_provider(SimulationEngineOpenRouterProvider)
    seen_deltas = []

    def fake_stream(provider_name, url, headers, payload, timeout, on_text_delta):
        system = payload["messages"][0]["content"]
        start, end = markers_from_system(system)
        full = marked(start, end, '{"streamed": true}')
        for i in range(0, len(full), 5):
            on_text_delta(full[i : i + 5])
        # SSE-style reconstruction: decoder.result() rebuilds the completion.
        decoder = sim_router_module.ResponseStream(ollama=False, on_text_delta=lambda _t: None)
        for chunk in (
            {"id": "gen-stream", "model": HERMES, "choices": [{"delta": {"content": full}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 2}},
            {"choices": [{"delta": {}}]},
        ):
            decoder.line("data: " + json.dumps(chunk))
            decoder.line("")
        decoder.line("data: [DONE]")
        decoder.line("")
        return decoder.result()

    monkeypatch.setattr(sim_router_module, "_post_stream", fake_stream)
    result = provider.generate("Q?", system_message="s",
                               request_kwargs=dict(BOUNDARY_KWARGS),
                               on_text_delta=seen_deltas.append)
    assert result == '{"streamed": true}'
    assert seen_deltas == []  # raw deltas withheld in boundary mode
    package = provider.last_response_package
    assert package["finish_reason"] == "stop"
    assert package["boundary_status"] == "valid"

    # A truncated stream must fail extraction, not silently pass.
    def fake_stream_length(provider_name, url, headers, payload, timeout, on_text_delta):
        decoder = sim_router_module.ResponseStream(ollama=False, on_text_delta=lambda _t: None)
        decoder.line("data: " + json.dumps({"choices": [{"delta": {"content": "partial"}}]}))
        decoder.line("")
        decoder.line("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}]}))
        decoder.line("")
        decoder.line("data: [DONE]")
        decoder.line("")
        return decoder.result()

    monkeypatch.setattr(sim_router_module, "_post_stream", fake_stream_length)
    with pytest.raises(sim_boundary.FinalAnswerBoundaryError) as exc:
        provider.generate("Q?", system_message="s", request_kwargs=dict(BOUNDARY_KWARGS),
                          on_text_delta=lambda _t: None)
    assert exc.value.code == "incomplete_or_unexpected_finish"


# ---------------------------------------------------------------------------
# Reflection pooled session and legacy client
# ---------------------------------------------------------------------------


def write_openrouter_config(tmp_path):
    config_dir = tmp_path / "llm API"
    config_dir.mkdir()
    (config_dir / "openrouter.json").write_text(json.dumps({"apikey": "sk-test-key"}))
    return config_dir


def test_reflection_pooled_session_extracts_boundary(tmp_path):
    import httpx

    bodies = []

    def handler(request):
        payload = json.loads(request.content)
        bodies.append(payload)
        system = payload["messages"][0]["content"]
        start, end = markers_from_system(system)
        return httpx.Response(200, json=openrouter_response(marked(start, end, '{"role": "ok"}')))

    descriptor = {
        "provider": "openrouter",
        "model": HERMES,
        "timeout": 30,
        "request_kwargs": dict(BOUNDARY_KWARGS),
        "concurrent_requests": 2,
        "api_key_status": "available",
    }
    session = AsyncOpenRouterReflectionSession(
        descriptor, config_dir=write_openrouter_config(tmp_path), transport=httpx.MockTransport(handler)
    )

    async def run():
        async with session:
            return await session.generate("Summarise.", system_message="You summarise.")

    result = asyncio.run(run())
    assert result == '{"role": "ok"}'
    assert "final_answer_boundary" not in json.dumps(bodies[0])
    assert bodies[0]["reasoning"] == {"enabled": True}
    assert "response_format" not in bodies[0]
    assert session.last_response_package["boundary_status"] == "valid"
    assert session.last_response_package["final_content"] == '{"role": "ok"}'


def test_reflection_pooled_session_preserves_boundary_failure_diagnostics(tmp_path):
    import httpx

    def handler(request):
        return httpx.Response(
            200,
            json=openrouter_response("deliberation without final markers"),
        )

    descriptor = {
        "provider": "openrouter",
        "model": HERMES,
        "timeout": 30,
        "request_kwargs": dict(BOUNDARY_KWARGS),
        "concurrent_requests": 2,
        "api_key_status": "available",
    }
    session = AsyncOpenRouterReflectionSession(
        descriptor,
        config_dir=write_openrouter_config(tmp_path),
        transport=httpx.MockTransport(handler),
    )

    async def run():
        async with session:
            await session.generate("Summarise.", system_message="You summarise.")

    with pytest.raises(reflection_boundary.FinalAnswerBoundaryError):
        asyncio.run(run())
    assert session.last_response_package["boundary_status"] == "invalid"
    assert "deliberation" in session.last_response_package["raw_content"]
    assert session.last_response_package["content"] == ""


class FakeHTTPResponse:
    def __init__(self, payload):
        self._payload = payload
        self.status_code = 200
        self.text = json.dumps(payload)

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_reflection_legacy_client_boundary(tmp_path, monkeypatch):
    config = reflection_legacy.OpenRouterReflectionConfig(
        model=HERMES,
        api_key="sk-test-key",
        response_format={"type": "json_object"},  # inherited legacy JSON mode
    )
    client = reflection_legacy.OpenRouterReflectionClient(config)
    captured = {}

    def fake_post(url, headers=None, data=None, timeout=None):
        body = json.loads(data)
        captured["body"] = body
        system = body["messages"][0]["content"]
        start, end = markers_from_system(system)
        return FakeHTTPResponse(openrouter_response(marked(start, end, '{"legacy": true}')))

    monkeypatch.setattr(reflection_legacy.requests, "post", fake_post)
    original_messages = [{"role": "system", "content": "You are reflective."},
                         {"role": "user", "content": "Reflect."}]
    frozen_messages = [dict(m) for m in original_messages]
    result = client.generate_messages(
        original_messages,
        request_kwargs={"final_answer_boundary": "hermes_final_answer.v1", "reasoning_effort": "on"},
    )
    assert result == '{"legacy": true}'
    body = captured["body"]
    assert body["model"] == HERMES
    assert body["reasoning"] == {"enabled": True}
    assert "response_format" not in body  # suppressed in boundary mode
    assert "final_answer_boundary" not in body
    assert "OUTPUT BOUNDARY FOR THIS REQUEST" in body["messages"][0]["content"]
    assert original_messages == frozen_messages  # message list preserved
    assert client.last_response_package["boundary_status"] == "valid"


def test_reflection_legacy_client_boundary_failure(monkeypatch):
    config = reflection_legacy.OpenRouterReflectionConfig(model=HERMES, api_key="sk-test-key")
    client = reflection_legacy.OpenRouterReflectionClient(config)

    def fake_post(url, headers=None, data=None, timeout=None):
        return FakeHTTPResponse(openrouter_response("deliberation with no markers at all"))

    monkeypatch.setattr(reflection_legacy.requests, "post", fake_post)
    with pytest.raises(reflection_boundary.FinalAnswerBoundaryError):
        client.generate_messages(
            [{"role": "user", "content": "hi"}],
            request_kwargs={"final_answer_boundary": "hermes_final_answer.v1"},
        )
    assert client.last_response_package["boundary_status"] == "invalid"
    assert "deliberation" in client.last_response_package["raw_content"]


def test_reflection_legacy_client_rejects_boundary_output_conflicts():
    config = reflection_legacy.OpenRouterReflectionConfig(
        model=HERMES,
        api_key="sk-test-key",
        reasoning={},
    )
    client = reflection_legacy.OpenRouterReflectionClient(config)
    body, _boundary_value = client._build_request_body(
        [{"role": "user", "content": "x"}],
        request_kwargs={"final_answer_boundary": "hermes_final_answer.v1"},
    )
    assert body["reasoning"] == {"enabled": True}

    with pytest.raises(ValueError, match="tool options"):
        client._build_request_body(
            [{"role": "user", "content": "x"}],
            request_kwargs={
                "final_answer_boundary": "hermes_final_answer.v1",
                "tools": [],
            },
        )
    with pytest.raises(ValueError, match="response_format"):
        client._build_request_body(
            [{"role": "user", "content": "x"}],
            request_kwargs={
                "final_answer_boundary": "hermes_final_answer.v1",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "schema": {}},
                },
            },
        )


def test_reflection_legacy_client_locked_keys_still_enforced():
    config = reflection_legacy.OpenRouterReflectionConfig(model=HERMES, api_key="k")
    client = reflection_legacy.OpenRouterReflectionClient(config)
    with pytest.raises(ValueError):
        client._build_request_body(
            [{"role": "user", "content": "x"}],
            request_kwargs={"model": "other/model"},
        )


def test_reflection_router_uses_own_provider_mapping():
    assert ReflectionOpenRouterProvider.BOUNDARY_MODULE is reflection_boundary
    assert ReflectionLLMRouter.PROVIDER_CLASSES["openrouter"] is ReflectionOpenRouterProvider
    # Parent mapping is untouched.
    assert sim_router_module.SimulationEngineLLMRouter.PROVIDER_CLASSES["openrouter"] is SimulationEngineOpenRouterProvider


# ---------------------------------------------------------------------------
# Descriptor validation and freezing
# ---------------------------------------------------------------------------


def hermes_descriptor(**overrides):
    descriptor = {
        "provider": "openrouter",
        "model": HERMES,
        "timeout": 120,
        "request_kwargs": {"temperature": 0.2, "max_tokens": 3600, "reasoning_effort": "on"},
        "concurrent_requests": 1,
        "api_key_status": "available",
    }
    descriptor["request_kwargs"].update(overrides.pop("request_kwargs", {}))
    descriptor.update(overrides)
    return descriptor


def test_sim_engine_descriptor_preserves_boundary_option():
    detached = validate_sim_engine_llm_descriptor(
        hermes_descriptor(request_kwargs={"final_answer_boundary": "hermes_final_answer.v1"})
    )
    assert detached["request_kwargs"]["final_answer_boundary"] == "hermes_final_answer.v1"
    assert detached["request_kwargs"]["reasoning_effort"] == "on"
    # JSON round-trip (freezing) keeps the local option.
    frozen = json.loads(json.dumps(detached))
    assert frozen["request_kwargs"]["final_answer_boundary"] == "hermes_final_answer.v1"


def test_sim_engine_descriptor_boundary_rejections():
    with pytest.raises(ValueError):
        validate_sim_engine_llm_descriptor(
            hermes_descriptor(request_kwargs={"final_answer_boundary": "other.v9"})
        )
    with pytest.raises(ValueError):
        validate_sim_engine_llm_descriptor(
            hermes_descriptor(model="deepseek/deepseek-v4-pro",
                              request_kwargs={"final_answer_boundary": "hermes_final_answer.v1"})
        )
    with pytest.raises(ValueError):
        validate_sim_engine_llm_descriptor(
            hermes_descriptor(request_kwargs={"reasoning_effort": "off",
                                              "final_answer_boundary": "hermes_final_answer.v1"})
        )


def test_sim_engine_descriptor_legacy_unchanged():
    detached = validate_sim_engine_llm_descriptor(hermes_descriptor())
    assert "final_answer_boundary" not in detached["request_kwargs"]
    assert detached["request_kwargs"]["reasoning_effort"] == "on"


def test_reflection_descriptor_preserves_boundary_option():
    detached = validate_reflection_llm_descriptor(
        hermes_descriptor(request_kwargs={"final_answer_boundary": "hermes_final_answer.v1"},
                          concurrent_requests=4)
    )
    assert detached["request_kwargs"]["final_answer_boundary"] == "hermes_final_answer.v1"
    assert detached["concurrent_requests"] == 4


# ---------------------------------------------------------------------------
# Survey harness: correction routing, prompts, policy bundles, preview
# ---------------------------------------------------------------------------


class FlakyBoundaryClient:
    """Raises boundary failures before eventually succeeding."""

    def __init__(self, module, failures, final='{"question_id": "q1", "answer": "ok"}'):
        self.module = module
        self.failures = failures
        self.final = final
        self.calls = 0
        self.last_response_package = {"finish_reason": "stop"}

    def generate(self, prompt, system_message="", request_kwargs=None):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.module.FinalAnswerBoundaryError("missing_or_duplicate_end")
        return self.final


@pytest.fixture()
def survey_events():
    events = []
    with survey_json_io.diagnostic_scope(events.append):
        yield events


def test_survey_call_routes_boundary_into_correction(survey_events):
    client = FlakyBoundaryClient(pathway_boundary, failures=2)
    deps = SimpleNamespace(should_cancel=lambda: False)
    value = survey_calls.call(
        client, "prompt payload", "system", {"final_answer_boundary": "hermes_final_answer.v1"},
        lambda v: v, "responder", deps,
    )
    assert value == {"question_id": "q1", "answer": "ok"}
    assert client.calls == 3
    assert any(e.get("category") == "boundary_failure" for e in survey_events)


def test_survey_call_boundary_exhaustion_is_bounded(survey_events):
    client = FlakyBoundaryClient(pathway_boundary, failures=99)
    deps = SimpleNamespace(should_cancel=lambda: False)
    with pytest.raises(survey_calls.QuestionFailed):
        survey_calls.call(
            client, "prompt payload", "system", {}, lambda v: v, "responder", deps,
        )
    assert client.calls == 3  # bounded content budget, not transport retries


def test_survey_call_json_routes_boundary_into_correction(survey_events):
    client = FlakyBoundaryClient(pathway_boundary, failures=1)
    value = survey_json_io.call_json(
        client, "prompt", system_message="s",
        request_kwargs={"final_answer_boundary": "hermes_final_answer.v1"},
        validate=lambda v: v, stage="planner",
    )
    assert value == {"question_id": "q1", "answer": "ok"}
    assert client.calls == 2


def test_survey_call_json_boundary_exhaustion_raises(survey_events):
    client = FlakyBoundaryClient(pathway_boundary, failures=99)
    with pytest.raises(pathway_boundary.FinalAnswerBoundaryError):
        survey_json_io.call_json(
            client, "prompt", system_message="s", request_kwargs={},
            validate=lambda v: v, stage="planner",
        )
    # One bounded correction, then the failure stands; no transport retries.
    assert client.calls == 2


def test_survey_policy_versions():
    legacy = survey_policy.freeze_responder()
    boundary = survey_policy.freeze_responder(boundary=True)
    assert legacy["version"] == "pathway_survey_responder.v2"
    assert boundary["version"] == "pathway_survey_responder.v3"
    survey_policy.validate_responder(legacy)
    survey_policy.validate_responder(boundary)
    assert legacy["fingerprint"] != boundary["fingerprint"]
    legacy_text = legacy["prompts"]["free_text"]["text"]
    boundary_text = boundary["prompts"]["free_text"]["text"]
    assert "Return only the JSON answer object" in legacy_text
    assert "Your final answer must be the JSON answer object" in boundary_text
    # A legacy bundle cannot be re-labelled as the boundary variant.
    mislabelled = {**legacy, "version": "pathway_survey_responder.v3"}
    with pytest.raises(ValueError):
        survey_policy.validate_responder(mislabelled)


def test_survey_prompts_boundary_clause_replacement():
    text = survey_prompts.boundary_responder_text()
    assert "Your final answer must be the JSON answer object" in text
    assert "Do not add fields to this JSON object." in text
    assert "Return only the JSON answer object" not in text
    assert "Do not add fields or surrounding commentary." not in text
    # Non-boundary prompt keeps the established wording.
    plain = survey_prompts.responder_system({"question_type": "free_text"})
    assert "Return only the JSON answer object" in plain


def test_observed_client_defers_boundary_answers():
    events = []

    class StreamingStub:
        def generate(self, prompt, system_message="", request_kwargs=None, on_text_delta=None):
            return '{"deferred": true}'

    observed = ObservedClient(StreamingStub(), events.append, "responder")
    result = observed.generate(
        "q", system_message="s",
        request_kwargs={"final_answer_boundary": "hermes_final_answer.v1"},
    )
    assert result == '{"deferred": true}'
    texts = [e for e in events if e.get("text")]
    assert texts == []  # no unvalidated answer text reaches the preview
    assert any(e["status"] == "received" for e in events)
    observed.publish_validated(result)
    assert any(e.get("text") == result for e in events)
    assert any(e.get("status") == "validated" for e in events)
    # Non-boundary calls keep emitting the returned string.
    events.clear()
    result = observed.generate("q", system_message="s", request_kwargs={})
    assert result == '{"deferred": true}'
    assert any(e.get("text") == '{"deferred": true}' for e in events)


# ---------------------------------------------------------------------------
# Network sandbox classification
# ---------------------------------------------------------------------------


def test_network_sandbox_preserves_boundary_classification():
    class FailingProvider:
        def generate(self, prompt, system_message="", request_kwargs=None):
            raise network_boundary.FinalAnswerBoundaryError("empty_final_answer")

    callable_ = NetworkSandboxLLMCallable(
        provider_client=FailingProvider(),
        provider_name="openrouter",
        model_name=HERMES,
        request_kwargs={"final_answer_boundary": "hermes_final_answer.v1"},
        concurrent_requests=1,
    )
    with pytest.raises(network_boundary.FinalAnswerBoundaryError):
        callable_("system", "user")

    class TransportFailure(RuntimeError):
        pass

    class TransportFailingProvider:
        def generate(self, prompt, system_message="", request_kwargs=None):
            raise TransportFailure("boom")

    callable_ = NetworkSandboxLLMCallable(
        provider_client=TransportFailingProvider(),
        provider_name="openrouter",
        model_name=HERMES,
        request_kwargs={},
        concurrent_requests=1,
    )
    with pytest.raises(RuntimeError) as exc:
        callable_("system", "user")
    assert "LLM call failed" in str(exc.value)  # other errors stay contextual


# ---------------------------------------------------------------------------
# Cross-module independence
# ---------------------------------------------------------------------------


def test_boundary_modules_do_not_import_each_other():
    import ast

    paths = {
        "profile": profile_boundary, "network": network_boundary, "pathway": pathway_boundary,
        "sim_engine": sim_boundary, "reflection": reflection_boundary,
    }
    code_bodies = {}
    for name, module in paths.items():
        source = Path(module.__file__).read_text()
        # No module may import a sibling project's boundary implementation.
        for line in source.splitlines():
            stripped = line.strip()
            assert not (
                stripped.startswith(("import ", "from "))
                and "final_answer_boundary" in stripped
            ), f"{name} imports another boundary module"
        tree = ast.parse(source)
        tree.body = tree.body[1:]  # drop the per-project docstring
        code_bodies[name] = ast.dump(tree)
    # Identical reference implementation across projects.
    first = code_bodies["profile"]
    for name, body in code_bodies.items():
        assert body == first, f"{name} drifted from the reference implementation"
