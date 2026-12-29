"""Offline GPT-6 Luna and GPT-6.1 Terra contracts for Pre-Simulation."""

from __future__ import annotations

import asyncio
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parent))

FORKS = (
    ("profile_builder", "data_sampler", "DataSampler"),
    ("pathway_builder", "memory_pathway", "MemoryPathway"),
    ("network_builder", "network_engine", "NetworkEngine"),
)
MODELS = (
    ("openai", "gpt-6-luna", "gpt6luna"),
    ("openrouter", "openai/gpt-6-luna", "gpt6luna"),
    ("openai", "gpt-6.1-terra", "gpt61terra"),
    ("openrouter", "openai/gpt-6.1-terra", "gpt61terra"),
)


@pytest.fixture(params=FORKS, ids=[item[0] for item in FORKS])
def fork(request):
    builder, suffix, prefix = request.param
    package = f"pre_simulation.{builder}.llm"
    module = importlib.import_module(f"{package}.llm_router_{suffix}")
    return SimpleNamespace(
        builder=builder,
        router=getattr(module, f"{prefix}LLMRouter"),
        direct=getattr(module, f"{prefix}OpenAIProvider"),
        hosted=getattr(module, f"{prefix}OpenRouterProvider"),
        module=module,
        caps=importlib.import_module(f"{package}.llm_model_capabilities_{suffix}"),
    )


@pytest.mark.parametrize("provider,model,alias", MODELS)
def test_catalogue_aliases_and_old_luna_compatibility(fork, provider, model, alias):
    capability = fork.caps.get_model_capability(provider, model)
    assert capability.selectable and capability.structured_output_mode == "prompt_json"
    assert capability.reasoning.choices == ("off", "low", "medium", "high", "xhigh", "max")
    assert capability.reasoning.default == "medium"
    assert capability.max_output_tokens == 128000
    assert capability.request_fields == {"max_tokens", "seed"}
    assert model in fork.caps.provider_models(provider)
    router = fork.router()
    assert router._canonical_model(provider, alias) == model
    old = "gpt-5.6-luna" if provider == "openai" else "openai/gpt-5.6-luna"
    assert router._canonical_model(provider, "luna") == old
    assert router._canonical_model(provider, old) == old


@pytest.mark.parametrize("provider,model,alias", [
    ("openai", "gpt-5.6-luna", "luna"),
    ("openrouter", "openai/gpt-5.6-luna", "luna"),
])
def test_old_luna_saved_request_still_works(fork, provider, model, alias):
    cls = fork.direct if provider == "openai" else fork.hosted
    payload, _ = cls(model, {"apikey": "offline"})._payload(
        "prompt", request_kwargs={"reasoning_effort": "high", "max_tokens": 4096},
    )
    assert payload["model"] == model
    assert payload["max_completion_tokens" if provider == "openai" else "max_tokens"] == 4096
    assert fork.router()._canonical_model(provider, alias) == model


@pytest.mark.parametrize("provider,model,alias", MODELS)
@pytest.mark.parametrize("effort,native", [("off", "none"), ("high", "high")])
def test_payload_reasoning_and_token_fields(fork, provider, model, alias, effort, native):
    cls = fork.direct if provider == "openai" else fork.hosted
    payload, timeout = cls(model, {"apikey": "offline"})._payload(
        "Candidate path", system_message="Viability task",
        request_kwargs={"reasoning_effort": effort, "max_tokens": 40000, "seed": 17},
    )
    assert timeout == 120 and payload["model"] == model
    assert payload["messages"] == [
        {"role": "system", "content": "Viability task"},
        {"role": "user", "content": "Candidate path"},
    ]
    assert payload["max_completion_tokens"] == 40000 and payload["seed"] == 17
    assert not {"max_tokens", "temperature", "top_p", "tools", "tool_choice"}.intersection(payload)
    if provider == "openai":
        assert payload["reasoning_effort"] == native and "reasoning" not in payload
    else:
        assert payload["reasoning"] == {"effort": native} and "reasoning_effort" not in payload


@pytest.mark.parametrize("provider,model,alias", MODELS)
@pytest.mark.parametrize("bad", [
    {"temperature": 0.1}, {"top_p": 1.0}, {"presence_penalty": 0},
    {"max_tokens": 128001}, {"max_tokens": True}, {"max_tokens": 0},
    {"reasoning_effort": "minimal"}, {"tools": [{"type": "function"}]},
    {"tool_choice": "auto"}, {"reasoning": {"effort": "high"}},
])
def test_unsupported_requests_fail_before_http(fork, provider, model, alias, bad):
    cls = fork.direct if provider == "openai" else fork.hosted
    with pytest.raises((ValueError, TypeError)):
        cls(model, {"apikey": "offline"})._payload("prompt", request_kwargs=bad)


@pytest.mark.parametrize("provider,model,alias", MODELS)
def test_sync_async_generation_uses_same_payload(fork, provider, model, alias, monkeypatch):
    captured = []

    def post(*args, **kwargs):
        captured.append(kwargs["payload"] if "payload" in kwargs else args[3])
        return {"choices": [{"message": {"content": '{"verdict":"accepted"}'}}]}

    async def post_async(*args, **kwargs):
        return post(*args, **kwargs)

    monkeypatch.setattr(fork.module, "_post_json", post)
    monkeypatch.setattr(fork.module, "_post_json_async", post_async)
    cls = fork.direct if provider == "openai" else fork.hosted
    client = cls(model, {"apikey": "offline"})
    kwargs = {"request_kwargs": {"reasoning_effort": "high", "max_tokens": 4096}}
    assert client.generate("prompt", **kwargs) == '{"verdict":"accepted"}'
    assert asyncio.run(client.async_generate("prompt", **kwargs)) == '{"verdict":"accepted"}'
    assert captured[0] == captured[1]


@pytest.mark.parametrize("builder,name,render", [
    ("profile_builder", "llm_config_panel_data_sampler", "render_llm_config_panel_data_sampler"),
    ("pathway_builder", "llm_config_panel", "render_llm_config_panel"),
    ("pathway_builder", "llm_config_panel_memory_pathway", "render_llm_config_panel_memory_pathway"),
    ("network_builder", "llm_config_panel_network_engine", "render_llm_config_panel_network_engine"),
])
@pytest.mark.parametrize("provider,model", [
    ("OpenAI", "gpt-6-luna"),
    ("OpenRouter", "openai/gpt-6-luna"),
    ("OpenAI", "gpt-6.1-terra"),
    ("OpenRouter", "openai/gpt-6.1-terra"),
])
def test_all_model_panels_show_supported_controls(builder, name, render, provider, model):
    from streamlit.testing.v1 import AppTest

    shared = name == "llm_config_panel"
    suffix = "" if shared else "_gpt6_test"
    invocation = f"panel.{render}()" if shared else f'panel.{render}(namespace="gpt6_test")'
    script = f'''
import streamlit as st
from pre_simulation.{builder}.llm import {name} as panel
panel._read_provider_config = lambda provider: {{"apikey": "offline"}}
st.session_state.setdefault("provider_locked{suffix}", True)
st.session_state.setdefault("locked_provider{suffix}", "{provider.lower()}")
st.session_state.setdefault("provider_selectbox{suffix}", "{provider}")
st.session_state.setdefault("model_selectbox{suffix}", "{model}")
{invocation}
'''
    app = AppTest.from_string(script).run()
    assert not app.exception
    descriptor = app.session_state["llm_payload_descriptor" + suffix]
    assert descriptor["model"] == model
    assert descriptor["request_kwargs"] == {"reasoning_effort": "medium", "max_tokens": 4096}
    assert not any(item.label in {"Temperature", "Top-p"} for item in app.slider)
    maximum = next(item for item in app.number_input if item.label == "Maximum response tokens")
    assert maximum.max == 128000


def test_viability_panel_locks_luna_high():
    from streamlit.testing.v1 import AppTest

    script = '''
import streamlit as st
from pre_simulation.profile_builder.llm import llm_config_panel_data_sampler as panel
panel._read_provider_config = lambda provider: {"apikey": "offline"}
st.session_state.setdefault("provider_locked_data_sampler_viability", True)
st.session_state.setdefault("locked_provider_data_sampler_viability", "openrouter")
st.session_state.setdefault("provider_selectbox_data_sampler_viability", "OpenRouter")
st.session_state.setdefault("model_selectbox_data_sampler_viability", "openai/gpt-6-luna")
panel.render_llm_config_panel_data_sampler(namespace="data_sampler_viability")
'''
    app = AppTest.from_string(script).run()
    assert not app.exception
    next(item for item in app.selectbox if item.label == "Reasoning effort").select("high").run()
    next(item for item in app.button if item.label == "Lock LLM Configuration").click().run()
    locked = app.session_state["llm_config_locked_data_sampler_viability"]
    assert locked["model"] == "openai/gpt-6-luna"
    assert locked["request_kwargs"]["reasoning_effort"] == "high"
    assert "temperature" not in locked["request_kwargs"]
