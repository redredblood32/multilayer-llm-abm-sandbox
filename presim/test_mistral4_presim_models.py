"""Mistral OpenRouter contracts exercised at the builder router and UI entry points."""
import asyncio
import importlib
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

FORKS = (
    ("profile_builder", "data_sampler", "DataSampler"),
    ("pathway_builder", "memory_pathway", "MemoryPathway"),
    ("network_builder", "network_engine", "NetworkEngine"),
)
LARGE = "mistralai/mistral-large-4-0"
SMALL = "mistralai/mistral-small-2603"
MODELS = (
    (LARGE, "mistrallarge4", ("low", "medium", "high"), "high", 262144),
    (SMALL, "mistralsmall4", ("off", "high"), "off", 209715),
)


@pytest.fixture(params=FORKS, ids=[fork[0] for fork in FORKS])
def fork(request):
    builder, suffix, prefix = request.param
    package = f"pre_simulation.{builder}.llm"
    module = importlib.import_module(f"{package}.llm_router_{suffix}")
    caps = importlib.import_module(f"{package}.llm_model_capabilities_{suffix}")
    return module, getattr(module, prefix + "LLMRouter"), getattr(module, prefix + "OpenRouterProvider"), caps


@pytest.mark.parametrize("model,alias,efforts,default,limit", MODELS)
def test_selection_wire_contract_and_validation(fork, model, alias, efforts, default, limit):
    _, router, provider, caps = fork
    assert caps.provider_models("openrouter").count(model) == 1
    assert caps.get_model_capability("openai", model) is None
    assert router()._canonical_model("openrouter", alias) == model
    assert router()._canonical_model("openrouter", model) == model
    client = provider(model, {"apikey": "offline"})
    assert client.structured_output_mode == "json_object"
    plain, _ = client._payload("Give a free-text answer")
    assert plain["model"] == model and plain["reasoning"] == {"effort": "none" if default == "off" else default}
    assert not {"response_format", "tools", "tool_choice", "max_completion_tokens"}.intersection(plain)
    for effort in efforts:
        options = {
            "reasoning_effort": effort, "max_tokens": limit, "seed": 7,
            "temperature": .5, "top_p": .9, "frequency_penalty": .1,
            "presence_penalty": .2, "stop": ["END"],
            "provider": {"order": ["Mistral"]},
        }
        payload, _ = client._payload("prompt", request_kwargs=options)
        native_effort = "none" if effort == "off" else effort
        assert payload["reasoning"] == {"effort": native_effort}
        assert payload["provider"] == {"order": ["Mistral"], "require_parameters": True}
        for key in options.keys() - {"reasoning_effort", "provider"}:
            assert payload[key] == options[key]
        native, _ = client._payload("prompt", request_kwargs={"reasoning": {"effort": native_effort, "exclude": True}})
        assert native["reasoning"] == {"effort": native_effort, "exclude": True}

    enabled, _ = client._payload("prompt", request_kwargs={"reasoning": {"enabled": True}})
    assert enabled["reasoning"] == {"effort": "high"}
    if model == SMALL:
        disabled, _ = client._payload("prompt", request_kwargs={"reasoning": {"enabled": False}})
        assert disabled["reasoning"] == {"effort": "none"}
    else:
        with pytest.raises(ValueError):
            client._payload("prompt", request_kwargs={"reasoning": {"enabled": False}})
    invalid_effort = "off" if model == LARGE else "medium"
    for bad in ({"reasoning_effort": invalid_effort}, {"reasoning": {"effort": "none" if model == LARGE else "medium"}},
                {"reasoning": {"enabled": False, "effort": "high"}}, {"reasoning_max_tokens": 99}, {"reasoning": {"max_tokens": 99}},
                {"reasoning_effort": "high", "reasoning": {"effort": "high"}}, {"reasoning": None},
                {"max_tokens": limit + 1}, {"max_tokens": True}, {"max_tokens": 0},
                {"top_k": 3}, {"min_p": .2}, {"repetition_penalty": 1.0}):
        with pytest.raises((ValueError, TypeError)):
            client._payload("prompt", request_kwargs=bad)
    for structured in (
        {"response_format": {"type": "json_object"}},
        {"response_format": {"type": "json_schema", "json_schema": {"name": "result", "schema": {"type": "object"}}}},
        {"tools": [{"type": "function", "function": {"name": "record", "parameters": {"type": "object"}}}], "tool_choice": "auto"},
    ):
        payload, _ = client._payload("structured", request_kwargs=structured)
        for key, value in structured.items():
            assert payload[key] == value


@pytest.mark.parametrize("model,alias,efforts,default,limit", MODELS)
def test_sync_and_async_final_text(fork, model, alias, efforts, default, limit, monkeypatch, tmp_path):
    module, router_class, _, _ = fork
    (tmp_path / "openrouter.json").write_text('{"apikey": "offline"}')
    captured = []

    def post(*args, **kwargs):
        captured.append(kwargs["payload"] if "payload" in kwargs else args[3])
        return {"choices": [{"message": {"content": "final answer", "reasoning": "trace"}}]}

    async def apost(*args, **kwargs):
        return post(*args, **kwargs)

    monkeypatch.setattr(module, "_post_json", post)
    monkeypatch.setattr(module, "_post_json_async", apost)
    router = router_class(config_dir=tmp_path)
    assert router.route("openrouter", alias)("prompt") == "final answer"
    assert asyncio.run(router.route_async("openrouter", model)("prompt")) == "final answer"
    assert captured[0] == captured[1] and captured[0]["model"] == model


@pytest.mark.parametrize("builder,panel_name", [
    ("profile_builder", "llm_config_panel_data_sampler"),
    ("pathway_builder", "llm_config_panel_memory_pathway"),
    ("pathway_builder", "llm_config_panel"),
    ("network_builder", "llm_config_panel_network_engine"),
])
@pytest.mark.parametrize("model,alias,efforts,default,limit", MODELS)
def test_panel_restores_descriptor_and_output_limit(builder, panel_name, model, alias, efforts, default, limit):
    from streamlit.testing.v1 import AppTest

    shared = panel_name == "llm_config_panel"
    suffix = "" if shared else "_mistral_test"
    args = "" if shared else 'namespace="mistral_test"'
    saved = {"reasoning_effort": efforts[0] if model == LARGE else "high", "max_tokens": limit, "temperature": .5}
    script = f'''
import streamlit as st
from pre_simulation.{builder}.llm import {panel_name} as panel
panel._read_provider_config = lambda provider: {{"apikey": "offline"}}
st.session_state.setdefault("provider_locked{suffix}", True)
st.session_state.setdefault("locked_provider{suffix}", "openrouter")
st.session_state.setdefault("provider_selectbox{suffix}", "OpenRouter")
st.session_state.setdefault("model_selectbox{suffix}", "{model}")
st.session_state.setdefault("llm_payload_descriptor{suffix}", {{"provider":"openrouter","model":"{model}","request_kwargs":{saved!r}}})
panel.render_{panel_name}({args})
'''
    app = AppTest.from_string(script).run()
    assert not app.exception
    assert next(widget for widget in app.selectbox if widget.label == "Reasoning effort").options == list(efforts)
    assert app.session_state["llm_payload_descriptor" + suffix]["request_kwargs"] == saved
    assert next(widget for widget in app.number_input if widget.label == "Maximum response tokens").max == limit
    lock = "Lock LLM settings" if builder == "network_builder" else "Lock LLM Configuration"
    next(widget for widget in app.button if widget.label == lock).click().run()
    assert not app.exception
    assert app.session_state["llm_config_locked" + suffix]["request_kwargs"] == saved
