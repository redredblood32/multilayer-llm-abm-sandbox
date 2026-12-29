"""GLM-5.3 reflection controls and two-role transport regressions; no live calls."""
from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from reflection_engine.Reflection_engine_main.llm import llm_config_panel_reflection as panel
from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import open_reflection_async_sessions
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    REFLECTION_LLM_ROLES, REFLECTION_LLM_SCHEMA_VERSION, get_model_capability,
    is_qwen38_model, llm_options_from_reflection_configuration,
    model_aliases_by_provider, uses_model_specific_controls,
    validate_reflection_llm_configuration,
)
from reflection_engine.Reflection_engine_main.llm.llm_router_reflection import LockedReflectionLLMClient

MODEL = "z-ai/glm-5.3"
APP = '''
import streamlit as st
from reflection_engine.Reflection_engine_main.llm import llm_config_panel_reflection as panel
panel._read_provider_config = lambda provider: {"apikey": "fixture-key"}
panel._write_provider_config = lambda provider, config: None
st.session_state["test_bundle"] = panel.render_reflection_llm_configuration()
'''


@pytest.fixture(autouse=True)
def restore_panel_hooks(monkeypatch):
    for name in ("_read_provider_config", "_write_provider_config", "_test_ollama_connection"):
        monkeypatch.setattr(panel, name, getattr(panel, name))


def widgets(app, kind, label):
    return [item for item in getattr(app, kind) if item.label == label]


def select(app, model=MODEL, role=0):
    widgets(app, "selectbox", "Model")[role].set_value(model).run()
    assert not list(app.exception)


def descriptor(effort="max", **settings):
    return {"provider": "openrouter", "model": MODEL, "timeout": 120,
            "request_kwargs": {"reasoning_effort": effort, **settings},
            "concurrent_requests": 4, "api_key_status": "available"}


def bundle(first, second):
    return validate_reflection_llm_configuration({
        "schema": REFLECTION_LLM_SCHEMA_VERSION,
        "signal_decomposition": first, "consolidation": second, "all_locked": True,
    })


def payload(app, role=0):
    namespace = panel.REFLECTION_LLM_ROLE_NAMESPACES[REFLECTION_LLM_ROLES[role]]
    return app.session_state[panel._state_keys(namespace)["payload"]]


def test_glm53_fresh_controls_modes_models_and_roles_keep_independent_edits():
    app = AppTest.from_string(APP).run()
    widgets(app, "button", "Confirm provider")[0].click().run()
    widgets(app, "button", "Confirm provider")[0].click().run()
    for role in range(2):
        select(app, role=role)
    assert [w.value for w in widgets(app, "selectbox", "Reasoning effort")] == ["max", "max"]
    assert [w.options for w in widgets(app, "selectbox", "Reasoning effort")] == [["low", "high", "max"]] * 2
    assert not widgets(app, "toggle", "Reasoning")
    assert not widgets(app, "checkbox", "Set reasoning token budget")
    assert not widgets(app, "number_input", "Reasoning token budget")
    for role in range(2):
        assert payload(app, role)["request_kwargs"] == {
            "reasoning_effort": "max", "temperature": 1.0, "top_p": .95, "max_tokens": 10000,
        }
    assert widgets(app, "number_input", "Maximum output tokens")[0].max == get_model_capability("openrouter", MODEL).max_output_tokens
    widgets(app, "slider", "Temperature")[0].set_value(1.3).run()
    for effort in ("low", "high"):
        widgets(app, "selectbox", "Reasoning effort")[0].set_value(effort).run()
        assert widgets(app, "slider", "Temperature")[0].value == 1.0
    widgets(app, "slider", "Temperature")[0].set_value(.8).run()
    widgets(app, "selectbox", "Reasoning effort")[0].set_value("max").run()
    assert widgets(app, "slider", "Temperature")[0].value == 1.3
    select(app, "qwen/qwen3.8-27b")
    assert widgets(app, "slider", "Temperature")[0].value == 1.0
    widgets(app, "slider", "Temperature")[0].set_value(.85).run()
    select(app)
    assert widgets(app, "slider", "Temperature")[0].value == 1.3
    assert widgets(app, "slider", "Temperature")[1].value == 1.0
    widgets(app, "selectbox", "Reasoning effort")[0].set_value("high").run()
    assert widgets(app, "slider", "Temperature")[0].value == .8
    widgets(app, "checkbox", "Set Top k")[0].check().run()
    widgets(app, "number_input", "Top-k")[0].set_value(35).run()
    assert payload(app)["request_kwargs"]["top_k"] == 35
    assert "top_k" not in payload(app, 1)["request_kwargs"]
    assert not list(app.exception)


@pytest.mark.parametrize("settings", [
    {"reasoning_effort": "low", "max_tokens": 24000},
    {"reasoning_effort": "max"},
    {"reasoning_effort": "high", "temperature": 1.5, "top_p": .7, "max_tokens": 18000,
     "top_k": 35, "min_p": .1, "repetition_penalty": 1.1,
     "frequency_penalty": .2, "presence_penalty": .4, "seed": 42, "stop": ["END"]},
])
def test_glm53_restored_explicit_and_sparse_settings_roundtrip_after_edit(settings):
    first = descriptor()
    first["request_kwargs"] = settings
    saved = bundle(first, copy.deepcopy(first))
    app = AppTest.from_string('''
import streamlit as st
from reflection_engine.Reflection_engine_main.llm import llm_config_panel_reflection as panel
panel._read_provider_config = lambda provider: {"apikey": "fixture-key"}
panel._write_provider_config = lambda provider, config: None
if not st.session_state.get("restored"):
    panel.restore_reflection_llm_configuration_state(''' + repr(saved) + ''')
    st.session_state["restored"] = True
st.session_state["test_bundle"] = panel.render_reflection_llm_configuration()
''').run()
    assert not list(app.exception)
    assert app.session_state["test_bundle"] == saved
    for role in range(2):
        widgets(app, "button", "Edit model settings")[role].click().run()
        widgets(app, "button", "Save model settings")[0].click().run()
    assert not list(app.exception)
    assert app.session_state["test_bundle"] == saved


@pytest.mark.parametrize("effort", ["off", "none", "medium", "xhigh", "on"])
def test_glm53_rejects_unsupported_efforts_and_budget(effort):
    with pytest.raises(ValueError):
        bundle(descriptor(effort), descriptor())
    with pytest.raises(ValueError):
        bundle(descriptor(reasoning_max_tokens=5000), descriptor())


def test_glm53_alias_and_neutral_controls_leave_qwen_predicate_unchanged():
    aliases = model_aliases_by_provider()["openrouter"]
    assert any(value == MODEL for value in aliases.values())
    assert uses_model_specific_controls("openrouter", MODEL)
    assert not is_qwen38_model("openrouter", MODEL)
    assert get_model_capability("openrouter", MODEL).reasoning_mandatory is True
    assert panel._generation_scope("openrouter", "qwen/qwen3.8-27b", "low") == "openrouter_qwen_qwen3_8_27b_low"


@pytest.mark.parametrize("effort", ["low", "high", "max"])
@pytest.mark.parametrize("content", ["A clear final answer.", '{"ok":true}'])
def test_glm53_locked_clients_and_pooled_sessions_keep_two_role_contracts(tmp_path, monkeypatch, effort, content):
    (tmp_path / "openrouter.json").write_text(json.dumps({"apikey": "fixture-key"}))
    config = bundle(descriptor(effort, max_tokens=10000), descriptor(effort, max_tokens=20000))
    options = {**llm_options_from_reflection_configuration(config), "config_dir": str(tmp_path),
               "semantic_embedding_callable": lambda texts: []}
    body = {"choices": [{"message": {"content": content, "reasoning": "private trace"}}]}
    payloads = []
    def post(url, **kwargs):
        payloads.append(kwargs["json"])
        return SimpleNamespace(status_code=200, json=lambda: body)
    monkeypatch.setattr("reflection_engine.Reflection_engine_main.llm.llm_router_reflection.requests.post", post)
    for role in REFLECTION_LLM_ROLES:
        client = LockedReflectionLLMClient(config[role], config_dir=tmp_path)
        assert client.generate("Return an answer") == content
        with pytest.raises(ValueError, match="cannot be overridden"):
            client.route(model="different-model")
    async def handler(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json=body)
    async def exercise():
        options["_async_transport"] = httpx.MockTransport(handler)
        async with open_reflection_async_sessions(options) as sessions:
            owned = [sessions[role] for role in REFLECTION_LLM_ROLES]
            assert owned[0] is not owned[1]
            assert await asyncio.gather(*(s.generate("Return an answer") for s in owned)) == [content, content]
        assert all(s.closed for s in owned)
    asyncio.run(exercise())
    assert [p["max_tokens"] for p in payloads] == [10000, 20000, 10000, 20000]
    for p in payloads:
        assert p["model"] == MODEL
        assert p["reasoning"]["effort"] == effort
        assert p["provider"]["require_parameters"] is True
        assert "reasoning_effort" not in p
        assert "reasoning_max_tokens" not in p
        assert "response_format" not in p
        assert "tools" not in p


@pytest.mark.parametrize("overrides", [
    {"reasoning_effort": "off"},
    {"reasoning_max_tokens": 1000},
    {"reasoning": {"enabled": False}},
    {"reasoning": {"effort": "none"}},
    {"reasoning": {"max_tokens": 1000}},
    {"thinking": {"type": "disabled"}},
    {"enable_thinking": False},
])
def test_glm53_locked_client_rejects_disabling_and_budget_before_dispatch(tmp_path, monkeypatch, overrides):
    (tmp_path / "openrouter.json").write_text(json.dumps({"apikey": "fixture-key"}))
    def unexpected_post(*args, **kwargs):
        raise AssertionError("invalid controls must fail before transport")
    monkeypatch.setattr("reflection_engine.Reflection_engine_main.llm.llm_router_reflection.requests.post", unexpected_post)
    client = LockedReflectionLLMClient(descriptor(), config_dir=tmp_path)
    with pytest.raises(ValueError):
        client.generate("Return an answer", request_kwargs=overrides)


def test_glm53_native_exclusion_keeps_provider_routing_preferences(tmp_path, monkeypatch):
    (tmp_path / "openrouter.json").write_text(json.dumps({"apikey": "fixture-key"}))
    requests = []
    def post(url, **kwargs):
        requests.append(kwargs["json"])
        return SimpleNamespace(status_code=200, json=lambda: {
            "choices": [{"message": {"content": "Final answer", "reasoning": "private"}}],
        })
    monkeypatch.setattr("reflection_engine.Reflection_engine_main.llm.llm_router_reflection.requests.post", post)
    client = LockedReflectionLLMClient(descriptor("low"), config_dir=tmp_path)
    assert client.generate("Return an answer", request_kwargs={
        "reasoning": {"exclude": True},
        "provider": {"sort": "price", "allow_fallbacks": False, "require_parameters": False},
    }) == "Final answer"
    assert requests[0]["reasoning"] == {"effort": "low", "exclude": True}
    assert requests[0]["provider"] == {"sort": "price", "allow_fallbacks": False, "require_parameters": True}
