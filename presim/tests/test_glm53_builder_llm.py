"""Offline GLM-5.3 integration tests for each independent pre-simulation builder."""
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
MODEL = "z-ai/glm-5.3"
QWEN = "qwen/qwen3.8-27b"


@pytest.fixture(params=FORKS, ids=[item[0] for item in FORKS])
def fork(request):
    builder, suffix, prefix = request.param
    package = f"pre_simulation.{builder}.llm"
    module = importlib.import_module(f"{package}.llm_router_{suffix}")
    return SimpleNamespace(
        builder=builder, suffix=suffix, module=module,
        router=getattr(module, prefix + "LLMRouter"),
        hosted=getattr(module, prefix + "OpenRouterProvider"),
        caps=importlib.import_module(f"{package}.llm_model_capabilities_{suffix}"),
        ui=importlib.import_module(f"{package}.qwen38_controls"),
    )


def test_catalog_metadata_and_existing_model_defaults(fork):
    capability = fork.caps.get_model_capability("openrouter", MODEL)
    assert capability.selectable and capability.reasoning_mandatory
    assert capability.reasoning.choices == ("low", "high", "max")
    assert capability.reasoning.default == "max"
    assert capability.structured_output_mode == "prompt_json"
    assert not capability.reasoning_budget
    assert not fork.caps.reasoning_budget_supported("openrouter", MODEL)
    assert fork.caps.uses_model_specific_controls("openrouter", MODEL)
    assert not fork.caps.is_qwen38_model("openrouter", MODEL)
    assert fork.caps.is_qwen38_model("openrouter", QWEN)
    assert fork.caps.provider_models("openrouter")[0] == QWEN
    flash = fork.caps.get_model_capability("openrouter", "z-ai/glm-5.3-flash")
    assert flash is not capability and flash.reasoning.choices == ("low", "high", "max")
    assert not flash.reasoning_mandatory
    for effort in ("low", "high", "max"):
        assert fork.caps.generation_defaults_for_model("openrouter", MODEL, effort) == {"temperature": 1., "top_p": .95}
    assert fork.caps.parameter_bounds_for_model("openrouter", MODEL)["max_tokens"] == (1, 262144)


@pytest.mark.parametrize("alias", [MODEL, "glm53", "glm5.3", "zaiglm53"])
def test_canonical_aliases(fork, alias):
    router = fork.router()
    assert router._canonical_model("openrouter", alias) == MODEL
    assert router._canonical_model("openrouter", "glm53flash") == "z-ai/glm-5.3-flash"


@pytest.mark.parametrize("effort", ["low", "high", "max"])
def test_effort_payload_and_provider_preferences(fork, effort):
    request = {"reasoning_effort": effort, "temperature": .8, "max_tokens": 262144,
               "provider": {"order": ["Z.AI"], "allow_fallbacks": False, "require_parameters": False}}
    original = copy.deepcopy(request)
    payload, timeout = fork.hosted(MODEL, {"apikey": "offline"})._payload("free text", system_message="task", request_kwargs=request)
    assert request == original and timeout == 120
    assert payload["reasoning"] == {"effort": effort}
    assert payload["temperature"] == .8 and payload["max_tokens"] == 262144
    assert payload["provider"] == {"order": ["Z.AI"], "allow_fallbacks": False, "require_parameters": True}
    assert payload["messages"] == [{"role": "system", "content": "task"}, {"role": "user", "content": "free text"}]
    assert "response_format" not in payload and "tools" not in payload
    assert not {"top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"}.intersection(payload)


def test_default_payload_is_sparse_but_reasoning_mandatory(fork):
    payload, _ = fork.hosted(MODEL, {"apikey": "offline"})._payload("prompt")
    assert payload["reasoning"] == {"effort": "max"}
    assert payload["provider"] == {"require_parameters": True}
    assert not set(fork.caps.generation_fields_for_model("openrouter", MODEL)).intersection(payload)


@pytest.mark.parametrize("native,canonical,expected", [
    ({"effort": "low"}, {}, {"effort": "low"}),
    ({"enabled": True}, {}, {"effort": "max"}),
    ({"exclude": True}, {}, {"effort": "max", "exclude": True}),
    ({"exclude": False, "enabled": True}, {"reasoning_effort": "high"}, {"effort": "high", "exclude": False}),
])
def test_native_reasoning_and_output_filtering(fork, native, canonical, expected):
    request = {"reasoning": native, **canonical}
    original = copy.deepcopy(request)
    payload, _ = fork.hosted(MODEL, {"apikey": "offline"})._payload("prompt", request_kwargs=request)
    assert payload["reasoning"] == expected and request == original


@pytest.mark.parametrize("options", [
    {"reasoning_effort": "off"}, {"reasoning_effort": "none"}, {"reasoning_effort": "medium"},
    {"reasoning_effort": "xhigh"}, {"reasoning_max_tokens": 10}, {"reasoning_max_tokens": None},
    {"reasoning": {"enabled": False}}, {"reasoning": {"enabled": 1}},
    {"reasoning": {"effort": "none"}}, {"reasoning": {"effort": "off"}},
    {"reasoning": {"max_tokens": 10}}, {"reasoning": {"exclude": "true"}},
    {"reasoning": {"effort": "low"}, "reasoning_effort": "high"}, {"reasoning": None},
    {"max_tokens": 262145}, {"max_tokens": True}, {"temperature": float("nan")},
    {"temperature": 2.1}, {"top_p": -1}, {"min_p": 2}, {"top_k": 1.5},
    {"repetition_penalty": 0}, {"unsupported": 1},
])
def test_invalid_requests_rejected_before_http(fork, options):
    with pytest.raises((ValueError, TypeError)):
        fork.hosted(MODEL, {"apikey": "offline"})._payload("text", request_kwargs=options)


def test_task_response_contract_and_sampling_passthrough(fork):
    request = {"reasoning_effort": "max", "top_k": 22, "min_p": .01, "presence_penalty": .3,
               "frequency_penalty": .4, "repetition_penalty": 1.1, "seed": 3, "stop": ["END"],
               "response_format": {"type": "json_object"}}
    payload, _ = fork.hosted(MODEL, {"apikey": "offline"})._payload("JSON task", request_kwargs=request)
    for name in request.keys() - {"reasoning_effort"}:
        assert payload[name] == request[name]


def test_sync_async_route_alias_parity(fork, monkeypatch, tmp_path):
    (tmp_path / "openrouter.json").write_text(json.dumps({"apikey": "offline"}))
    captured = []
    def post(*args, **kwargs):
        captured.append(kwargs.get("payload", args[3] if len(args) > 3 else None))
        return {"choices": [{"message": {"content": "final text"}}]}
    async def apost(*args, **kwargs):
        return post(*args, **kwargs)
    monkeypatch.setattr(fork.module, "_post_json", post)
    monkeypatch.setattr(fork.module, "_post_json_async", apost)
    router = fork.router(config_dir=tmp_path)
    options = {"reasoning_effort": "low", "temperature": 1., "max_tokens": 4096}
    assert router.route("openrouter", "glm53", request_kwargs=options)("prompt") == "final text"
    assert asyncio.run(router.route_async("openrouter", "glm5.3", request_kwargs=options)("prompt")) == "final text"
    assert captured[0] == captured[1] and captured[0]["model"] == MODEL


def test_fresh_task_defaults_and_sparse_restoration(fork):
    state = {}
    _, prefix, initial = fork.ui.initialize_model_specific_state(state, "openrouter", MODEL, "builder", default_request_kwargs={"temperature": .1, "max_tokens": 13000})
    assert initial == {"temperature": 1., "top_p": .95, "max_tokens": 13000}
    assert state[prefix + "_max_tokens_enabled"] and not state[prefix + "_top_k_enabled"]
    assert prefix.startswith("glm53_")
    assert fork.ui._scope("builder", "openrouter", QWEN).startswith("qwen38_")
    state[prefix + "_temperature"] = 1.2
    fork.ui.initialize_model_specific_state(state, "openrouter", MODEL, "builder")
    assert state[prefix + "_temperature"] == 1.2
    _, sibling, _ = fork.ui.initialize_model_specific_state(state, "openrouter", MODEL, "chat")
    assert state[sibling + "_temperature"] == 1 and sibling != prefix
    saved = {"provider": "openrouter", "model": MODEL, "request_kwargs": {"reasoning_effort": "high", "top_p": .82}}
    _, sparse_prefix, initial = fork.ui.initialize_model_specific_state(state, "openrouter", MODEL, "restored", saved)
    assert initial == saved["request_kwargs"]
    assert not state[sparse_prefix + "_temperature_enabled"] and not state[sparse_prefix + "_max_tokens_enabled"]


def test_streamlit_modes_models_and_sparse_state(fork):
    from streamlit.testing.v1 import AppTest
    script = f'''
import streamlit as st
from pre_simulation.{fork.builder}.llm.qwen38_controls import render_model_specific_controls
model = st.selectbox("Model", ["{MODEL}", "{QWEN}"])
st.session_state["result"] = render_model_specific_controls("openrouter", model, "builder", default_request_kwargs={{"max_tokens": 13000}})
'''
    app = AppTest.from_string(script).run()
    assert not app.exception
    assert app.session_state["result"] == {"reasoning_effort": "max", "temperature": 1., "top_p": .95, "max_tokens": 13000}
    reasoning = next(item for item in app.selectbox if item.label == "Reasoning effort")
    assert reasoning.options == ["low", "high", "max"]
    next(item for item in app.number_input if item.label == "Temperature").set_value(1.25).run()
    next(item for item in app.selectbox if item.label == "Reasoning effort").select("low").run()
    assert app.session_state["result"]["temperature"] == 1
    next(item for item in app.selectbox if item.label == "Reasoning effort").select("max").run()
    assert app.session_state["result"]["temperature"] == 1.25
    app.selectbox[0].select(QWEN).run()
    assert not app.exception and app.session_state["result"]["reasoning_effort"] == "xhigh"
    app.selectbox[0].select(MODEL).run()
    assert not app.exception and app.session_state["result"]["temperature"] == 1.25
    assert not any("reasoning token" in item.label.lower() for item in app.checkbox)


@pytest.mark.parametrize("builder,name,render", [
    ("profile_builder", "llm_config_panel_data_sampler", "render_llm_config_panel_data_sampler"),
    ("pathway_builder", "llm_config_panel", "render_llm_config_panel"),
    ("pathway_builder", "llm_config_panel_memory_pathway", "render_llm_config_panel_memory_pathway"),
    ("network_builder", "llm_config_panel_network_engine", "render_llm_config_panel_network_engine"),
])
def test_all_four_panels_dispatch_glm_controls(builder, name, render):
    from streamlit.testing.v1 import AppTest
    shared = name == "llm_config_panel"
    suffix = "" if shared else "_glm_test"
    invocation = f"panel.{render}()" if shared else f'panel.{render}(namespace="glm_test")'
    script = f'''
import streamlit as st
from pre_simulation.{builder}.llm import {name} as panel
panel._read_provider_config = lambda provider: {{"apikey": "offline"}}
st.session_state.setdefault("provider_locked{suffix}", True)
st.session_state.setdefault("locked_provider{suffix}", "openrouter")
st.session_state.setdefault("provider_selectbox{suffix}", "OpenRouter")
st.session_state.setdefault("model_selectbox{suffix}", "{MODEL}")
{invocation}
'''
    app = AppTest.from_string(script).run()
    assert not app.exception
    assert app.session_state["llm_payload_descriptor" + suffix]["request_kwargs"] == {"reasoning_effort": "max", "temperature": 1., "top_p": .95, "max_tokens": 4096}


def test_sparse_restored_glm_panel_keeps_explicit_omissions(fork):
    from streamlit.testing.v1 import AppTest
    script = f'''
import streamlit as st
from pre_simulation.{fork.builder}.llm.qwen38_controls import render_model_specific_controls
saved = {{"provider": "openrouter", "model": "{MODEL}", "request_kwargs": {{"reasoning_effort": "high", "top_p": .82}}}}
st.session_state["result"] = render_model_specific_controls("openrouter", "{MODEL}", "restored", restored_descriptor=saved, default_request_kwargs={{"max_tokens": 13000}})
'''
    app = AppTest.from_string(script).run()
    assert not app.exception
    assert app.session_state["result"] == {"reasoning_effort": "high", "top_p": .82}
    app.run()
    assert not app.exception
    assert app.session_state["result"] == {"reasoning_effort": "high", "top_p": .82}
