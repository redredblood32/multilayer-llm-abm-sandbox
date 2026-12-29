"""Offline Qwen3.8 payload, transport, and Streamlit state tests for all builders."""
from __future__ import annotations

import asyncio
import copy
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "presim"))

FORKS = [
    ("profile_builder", "data_sampler", "DataSampler"),
    ("pathway_builder", "memory_pathway", "MemoryPathway"),
    ("network_builder", "network_engine", "NetworkEngine"),
]
OR27 = "qwen/qwen3.8-27b"
FLASH = "qwen/qwen3.8-flash"
LOCAL = "qwen3.8:27b"
THINKING = {"thinking": {"values": [False, "low", "medium", "xhigh"], "default": "xhigh"}}


@pytest.fixture(params=FORKS, ids=[fork[0] for fork in FORKS])
def fork(request):
    builder, suffix, prefix = request.param
    package = f"pre_simulation.{builder}.llm"
    router_module = importlib.import_module(f"{package}.llm_router_{suffix}")
    return SimpleNamespace(
        builder=builder, suffix=suffix, prefix=prefix, router_module=router_module,
        router=getattr(router_module, prefix + "LLMRouter"),
        hosted=getattr(router_module, prefix + "OpenRouterProvider"),
        local=getattr(router_module, prefix + "OllamaProvider"),
        caps=importlib.import_module(f"{package}.llm_model_capabilities_{suffix}"),
        ui=importlib.import_module(f"{package}.qwen38_controls"),
    )


def test_model_registration_defaults_and_legacy_fields(fork):
    for provider, model in [("openrouter", OR27), ("openrouter", FLASH), ("ollama", LOCAL)]:
        assert model in fork.caps.provider_models(provider)
        assert fork.caps.get_model_capability(provider, model).structured_output_mode == "prompt_json"
    assert fork.caps.get_model_capability("openrouter", OR27).reasoning.choices == ("off", "low", "medium", "xhigh")
    assert fork.caps.generation_defaults_for_model("openrouter", OR27)["temperature"] == 1.0
    assert fork.caps.generation_defaults_for_model("openrouter", OR27, "off")["presence_penalty"] == 1.5
    assert fork.caps.generation_defaults_for_model("openrouter", FLASH, "off") == {}
    # Extending the field vocabulary must not turn on new fields for other models.
    assert "min_p" not in fork.caps.get_model_capability("openrouter", "z-ai/glm-5.3-flash").request_fields
    legacy, _ = fork.hosted("openai/gpt-oss-20b", {"apikey": "offline"})._payload("text", request_kwargs={"min_p": .2, "top_k": 30})
    assert "min_p" not in legacy and "top_k" not in legacy


@pytest.mark.parametrize("mode,native,temp,presence", [("off", "none", .7, 1.5), ("low", "low", 1., 0.), ("medium", "medium", 1., 0.), ("xhigh", "xhigh", 1., 0.)])
def test_hosted_27_modes_sampling_and_contract(fork, mode, native, temp, presence):
    options = {**fork.caps.generation_defaults_for_model("openrouter", OR27, mode), "reasoning_effort": mode, "provider": {"order": ["DeepInfra"], "allow_fallbacks": False, "require_parameters": False}, "temperature": .9}
    original = copy.deepcopy(options)
    payload, _ = fork.hosted(OR27, {"apikey": "offline"})._payload("free text", system_message="task", request_kwargs=options)
    assert options == original
    assert payload["reasoning"] == {"effort": native}
    assert payload["temperature"] == .9
    assert payload["presence_penalty"] == presence
    assert payload["provider"] == {"order": ["DeepInfra"], "allow_fallbacks": False, "require_parameters": True}
    assert payload["top_k"] == 20 and payload["min_p"] == 0 and payload["repetition_penalty"] == 1
    assert payload["messages"] == [{"role": "system", "content": "task"}, {"role": "user", "content": "free text"}]
    assert "response_format" not in payload and "tools" not in payload


def test_flash_toggle_budget_and_optional_parameters(fork):
    provider = fork.hosted(FLASH, {"apikey": "offline"})
    default, _ = provider._payload("text")
    assert default["reasoning"] == {"enabled": True}
    assert "temperature" not in default
    assert not {"top_p", "top_k", "presence_penalty", "frequency_penalty", "min_p", "repetition_penalty"}.intersection(default)
    budget, _ = provider._payload("text", request_kwargs={"reasoning_max_tokens": 2000, "max_tokens": 4000})
    assert budget["reasoning"] == {"enabled": True, "max_tokens": 2000}
    off, _ = provider._payload("text", request_kwargs={"reasoning_effort": "off", "reasoning_max_tokens": 2000})
    assert off["reasoning"] == {"enabled": False} and "temperature" not in off
    native, _ = provider._payload("text", request_kwargs={"reasoning": {"enabled": False, "max_tokens": 2000}})
    assert native["reasoning"] == {"enabled": False}


@pytest.mark.parametrize("model,options", [
    (OR27, {"reasoning_effort": "high"}), (OR27, {"reasoning_max_tokens": 10}),
    (OR27, {"max_tokens": 262145}), (OR27, {"temperature": float("nan")}),
    (OR27, {"top_k": 1.2}), (OR27, {"repetition_penalty": 0}),
    (FLASH, {"reasoning_effort": "medium"}), (FLASH, {"min_p": .1}),
    (FLASH, {"temperature": .5}), (FLASH, {"reasoning_max_tokens": 262145}),
    (FLASH, {"reasoning": {"effort": "xhigh"}}), (FLASH, {"max_tokens": 131073}),
])
def test_invalid_explicit_options_rejected(fork, model, options):
    with pytest.raises((ValueError, TypeError)):
        fork.hosted(model, {"apikey": "offline"})._payload("text", request_kwargs=options)


@pytest.mark.parametrize("mode,native", [("off", False), ("low", "low"), ("medium", "medium"), ("xhigh", "xhigh")])
def test_ollama_options_and_exact_thinking(fork, mode, native):
    options = {**fork.caps.generation_defaults_for_model("ollama", LOCAL, mode), "reasoning_effort": mode, "max_tokens": 321, "repetition_penalty": 1.1}
    payload, _ = fork.local(LOCAL, {})._payload("prompt", request_kwargs=options)
    assert type(payload["think"]) is type(native) and payload["think"] == native
    assert payload["options"]["num_predict"] == 321
    assert payload["options"]["repeat_penalty"] == 1.1
    assert payload["options"]["top_k"] == 20 and "presence_penalty" in payload["options"]
    assert "frequency_penalty" not in payload["options"]


def test_ollama_verification_rejects_substitution_and_is_cached(fork, monkeypatch):
    calls = []
    def post(provider_name, url, headers, payload, timeout):
        calls.append((url, payload))
        if url.endswith("/api/show"):
            return THINKING
        return {"response": "final", "thinking": "private"}
    monkeypatch.setattr(fork.router_module, "_post_json", post)
    client = fork.local(LOCAL, {})
    assert client.generate("prompt") == "final"
    assert client.generate("prompt", request_kwargs={"reasoning_effort": "low"}) == "final"
    assert len([url for url, _ in calls if url.endswith("/api/show")]) == 1
    client._thinking_metadata = {"thinking": {"values": [False, "low", "medium", "high"], "default": "high"}}
    with pytest.raises(ValueError, match="advertise"):
        client.generate("prompt")
    with pytest.raises(ValueError):
        fork.caps.validate_ollama_thinking_metadata(LOCAL, {"thinking": {"values": [0, "low", "medium", "xhigh"], "default": "xhigh"}})


@pytest.mark.parametrize("model", [OR27, FLASH])
def test_sync_async_router_parity(fork, model, monkeypatch, tmp_path):
    (tmp_path / "openrouter.json").write_text(json.dumps({"apikey": "offline"}))
    captured = []
    def post(*args, **kwargs):
        payload = kwargs.get("payload", args[3] if len(args) > 3 else None)
        captured.append(payload)
        return {"choices": [{"message": {"content": "free text"}}]}
    async def apost(*args, **kwargs):
        return post(*args, **kwargs)
    monkeypatch.setattr(fork.router_module, "_post_json", post)
    monkeypatch.setattr(fork.router_module, "_post_json_async", apost)
    router = fork.router(config_dir=tmp_path)
    options = {"reasoning_effort": "off", "temperature": .8}
    assert router.route("openrouter", model, request_kwargs=options)("prompt") == "free text"
    assert asyncio.run(router.route_async("openrouter", model, request_kwargs=options)("prompt")) == "free text"
    assert captured[0] == captured[1]


def test_qwen_state_initialization_isolated_and_restored(fork):
    state = {}
    _, prefix, initial = fork.ui.initialize_qwen38_state(state, "openrouter", OR27, "builder")
    assert initial["temperature"] == 1 and state[prefix + "_temperature"] == 1
    state[prefix + "_temperature"] = 1.3
    fork.ui.initialize_qwen38_state(state, "openrouter", OR27, "builder")
    assert state[prefix + "_temperature"] == 1.3
    scope = fork.ui._scope("builder", "openrouter", OR27)
    state[scope + "_reasoning_effort"] = "off"
    _, off_prefix, _ = fork.ui.initialize_qwen38_state(state, "openrouter", OR27, "builder")
    assert state[off_prefix + "_temperature"] == .7
    assert state[off_prefix + "_presence_penalty"] == 1.5
    state[scope + "_reasoning_effort"] = "xhigh"
    fork.ui.initialize_qwen38_state(state, "openrouter", OR27, "builder")
    assert state[prefix + "_temperature"] == 1.3
    _, sibling, _ = fork.ui.initialize_qwen38_state(state, "openrouter", OR27, "chat")
    assert sibling != prefix and state[sibling + "_temperature"] == 1
    saved = {"provider": "openrouter", "model": FLASH, "request_kwargs": {"reasoning_effort": "on", "temperature": .85, "top_p": .82}}
    _, flash_prefix, _ = fork.ui.initialize_qwen38_state(state, "openrouter", FLASH, "builder", saved)
    assert state[flash_prefix + "_temperature"] == .85 and state[flash_prefix + "_top_p_enabled"]


def test_streamlit_controls_preserve_values_after_widget_cleanup(fork):
    from streamlit.testing.v1 import AppTest
    script = f'''
import streamlit as st
from pre_simulation.{fork.builder}.llm.qwen38_controls import render_qwen38_controls
model = st.selectbox("Model", ["{OR27}", "{FLASH}"])
options = render_qwen38_controls("openrouter", model, "builder")
st.session_state["result"] = options
'''
    app = AppTest.from_string(script).run()
    assert not app.exception
    assert app.session_state["result"]["temperature"] == 1
    temperature = next(widget for widget in app.number_input if widget.label == "Temperature")
    temperature.set_value(1.25).run()
    assert not app.exception
    next(widget for widget in app.selectbox if widget.label == "Reasoning effort").select("off").run()
    assert app.session_state["result"]["temperature"] == .7
    next(widget for widget in app.selectbox if widget.label == "Reasoning effort").select("xhigh").run()
    assert app.session_state["result"]["temperature"] == 1.25
    app.selectbox[0].select(FLASH).run()
    assert not app.exception
    assert app.session_state["result"] == {"reasoning_effort": "on", "temperature": .6, "max_tokens": 4096}
    assert not any(widget.label == "Reasoning effort" for widget in app.selectbox)
    app.selectbox[0].select(OR27).run()
    assert not app.exception
    assert app.session_state["result"]["temperature"] == 1.25


@pytest.mark.parametrize("provider,model", [("openrouter", OR27), ("openrouter", FLASH), ("ollama", LOCAL)])
def test_sparse_transport_leaves_sampling_provider_owned(fork, provider, model):
    client = fork.hosted(model, {"apikey": "offline"}) if provider == "openrouter" else fork.local(model, {})
    payload, _ = client._payload("prompt", request_kwargs={"reasoning_effort": "off"})
    sampling = payload if provider == "openrouter" else payload["options"]
    assert not {"temperature", "top_p", "top_k", "min_p", "repetition_penalty", "repeat_penalty", "presence_penalty", "max_tokens", "num_predict"}.intersection(sampling)


def test_flash_budget_independent_of_output_limit(fork):
    payload, _ = fork.hosted(FLASH, {"apikey": "offline"})._payload("text", request_kwargs={"reasoning_max_tokens": 262144, "max_tokens": 4096})
    assert payload["reasoning"]["max_tokens"] == 262144 and payload["max_tokens"] == 4096


def test_sparse_restored_ui_remains_sparse(fork):
    from streamlit.testing.v1 import AppTest
    script = f'''
import streamlit as st
from pre_simulation.{fork.builder}.llm.qwen38_controls import render_qwen38_controls
saved = {{"provider": "openrouter", "model": "{OR27}", "request_kwargs": {{"reasoning_effort": "low", "top_p": .81}}}}
st.session_state["result"] = render_qwen38_controls("openrouter", "{OR27}", "restored", restored_descriptor=saved)
'''
    app = AppTest.from_string(script).run()
    assert not app.exception
    assert app.session_state["result"] == {"reasoning_effort": "low", "top_p": .81}
    app.run()
    assert not app.exception
    assert app.session_state["result"] == {"reasoning_effort": "low", "top_p": .81}


@pytest.mark.parametrize("builder,name", [
    ("profile_builder", "llm_config_panel_data_sampler"),
    ("pathway_builder", "llm_config_panel"),
    ("pathway_builder", "llm_config_panel_memory_pathway"),
    ("network_builder", "llm_config_panel_network_engine"),
])
def test_lock_verifies_installed_ollama_model(builder, name, monkeypatch):
    panel = importlib.import_module(f"pre_simulation.{builder}.llm.{name}")
    descriptor = {"provider": "ollama", "model": LOCAL, "request_kwargs": {"reasoning_effort": "xhigh"}}
    key = "llm_payload_descriptor" if name == "llm_config_panel" else panel.LLM_PAYLOAD_DESCRIPTOR_KEY
    locked = "llm_locked" if name == "llm_config_panel" else panel.LLM_LOCKED_KEY
    # SessionStateProxy supports both attribute and item access in the shared panel.
    class State(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__
    state = State({key: descriptor, locked: False})
    errors = []
    monkeypatch.setattr(panel, "st", SimpleNamespace(session_state=state, error=errors.append))
    monkeypatch.setattr(panel, "_read_provider_config", lambda _: {"host": "http://offline"})
    calls = []
    monkeypatch.setattr(panel, "_test_ollama_connection", lambda *args: (calls.append(args) or False, "incompatible advertised thinking values"))
    panel._lock_llm()
    assert not state[locked] and calls == [("http://offline", LOCAL, "xhigh")]
    assert errors == ["incompatible advertised thinking values"]
    monkeypatch.setattr(panel, "_test_ollama_connection", lambda *args: (True, "verified"))
    panel._lock_llm()
    assert state[locked]


@pytest.mark.parametrize("builder,name,render", [
    ("profile_builder", "llm_config_panel_data_sampler", "render_llm_config_panel_data_sampler"),
    ("pathway_builder", "llm_config_panel", "render_llm_config_panel"),
    ("pathway_builder", "llm_config_panel_memory_pathway", "render_llm_config_panel_memory_pathway"),
    ("network_builder", "llm_config_panel_network_engine", "render_llm_config_panel_network_engine"),
])
def test_complete_panel_uses_qwen_controls(builder, name, render):
    from streamlit.testing.v1 import AppTest
    shared = name == "llm_config_panel"
    suffix = "" if shared else "_qwen_test"
    invocation = f"panel.{render}()" if shared else f'panel.{render}(namespace="qwen_test")'
    script = f'''
import streamlit as st
from pre_simulation.{builder}.llm import {name} as panel
panel._read_provider_config = lambda provider: {{"apikey": "offline"}}
st.session_state.setdefault("provider_locked{suffix}", True)
st.session_state.setdefault("locked_provider{suffix}", "openrouter")
st.session_state.setdefault("provider_selectbox{suffix}", "OpenRouter")
st.session_state.setdefault("model_selectbox{suffix}", "{OR27}")
{invocation}
'''
    app = AppTest.from_string(script).run()
    assert not app.exception
    descriptor = app.session_state["llm_payload_descriptor" + suffix]
    assert descriptor["model"] == OR27
    assert descriptor["request_kwargs"]["reasoning_effort"] == "xhigh"
    assert descriptor["request_kwargs"]["temperature"] == 1
    assert descriptor["request_kwargs"]["top_k"] == 20
    assert descriptor["request_kwargs"]["max_tokens"] == 4096



def test_task_output_cap_preserved_without_overriding_qwen_sampling(fork):
    state = {}
    _, prefix, initial = fork.ui.initialize_qwen38_state(state, "openrouter", OR27, "builder", default_request_kwargs={"temperature": .1, "max_tokens": 13000})
    assert initial["max_tokens"] == 13000 and initial["temperature"] == 1
    assert state[prefix + "_max_tokens_enabled"]
    saved = {"provider": "openrouter", "model": OR27, "request_kwargs": {"reasoning_effort": "low"}}
    _, sparse_prefix, sparse = fork.ui.initialize_qwen38_state(state, "openrouter", OR27, "sparse", saved, {"max_tokens": 13000})
    assert "max_tokens" not in sparse and not state[sparse_prefix + "_max_tokens_enabled"]
