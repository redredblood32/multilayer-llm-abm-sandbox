"""Qwen3.8 reflection role panels and shared transports (no live calls)."""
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
    REFLECTION_LLM_ROLES, REFLECTION_LLM_SCHEMA_VERSION,
    generation_defaults_for_model, llm_options_for_role,
    llm_options_from_reflection_configuration, validate_reflection_llm_configuration,
)
from reflection_engine.Reflection_engine_main.llm.llm_router_reflection import (
    LockedReflectionLLMClient,
)

APP = '''
import streamlit as st
from reflection_engine.Reflection_engine_main.llm import llm_config_panel_reflection as panel
panel._read_provider_config = lambda provider: {"apikey": "fixture-key", "host": "http://localhost:11434"}
panel._write_provider_config = lambda provider, config: None
bundle = panel.render_reflection_llm_configuration()
st.session_state["test_bundle"] = bundle
'''


@pytest.fixture(autouse=True)
def restore_panel_hooks(monkeypatch):
    # AppTest executes imports in the same interpreter; fixture replacements
    # must not become the connection helpers of a later test or app.
    for name in ("_read_provider_config", "_write_provider_config", "_test_ollama_connection"):
        monkeypatch.setattr(panel, name, getattr(panel, name))


def widgets(app, kind, label):
    return [item for item in getattr(app, kind) if item.label == label]


def choose(app, model, role=0):
    widgets(app, "selectbox", "Model")[role].set_value(model).run()
    assert not list(app.exception)


def descriptor(model, effort, *, provider="openrouter", **kwargs):
    request = generation_defaults_for_model(provider, model, effort)
    request.update(max_tokens=10000, reasoning_effort=effort)
    request.update(kwargs)
    return {"provider": provider, "model": model, "timeout": 120,
            "request_kwargs": request, "concurrent_requests": 3 if provider == "openrouter" else 1,
            "api_key_status": "available"}


def bundle(first, second):
    return validate_reflection_llm_configuration({
        "schema": REFLECTION_LLM_SCHEMA_VERSION,
        "signal_decomposition": first, "consolidation": second, "all_locked": True,
    })


def test_qwen38_presets_modes_models_and_role_state_are_independent():
    app = AppTest.from_string(APP).run()
    widgets(app, "button", "Confirm provider")[0].click().run()
    widgets(app, "button", "Confirm provider")[0].click().run()
    choose(app, "qwen/qwen3.8-27b")
    assert widgets(app, "selectbox", "Reasoning effort")[0].value == "xhigh"
    assert widgets(app, "slider", "Temperature")[0].value == 1.0
    assert widgets(app, "slider", "Top-p")[0].value == .95
    assert widgets(app, "number_input", "Top-k")[0].value == 20
    assert widgets(app, "number_input", "Maximum output tokens")[0].max == 262144
    widgets(app, "slider", "Temperature")[0].set_value(.85).run()
    widgets(app, "selectbox", "Reasoning effort")[0].set_value("off").run()
    assert widgets(app, "slider", "Temperature")[0].value == .7
    assert widgets(app, "slider", "Top-p")[0].value == .8
    assert widgets(app, "slider", "Presence penalty")[0].value == 1.5
    widgets(app, "selectbox", "Reasoning effort")[0].set_value("xhigh").run()
    assert widgets(app, "slider", "Temperature")[0].value == .85
    choose(app, "qwen/qwen3.8-flash")
    # Only the other role has an effort selector; Flash offers a toggle.
    assert len(widgets(app, "selectbox", "Reasoning effort")) == 1
    assert widgets(app, "toggle", "Reasoning")[0].value is True
    assert widgets(app, "slider", "Temperature")[0].value == .6
    assert widgets(app, "slider", "Temperature")[0].min == .6
    assert widgets(app, "number_input", "Maximum output tokens")[0].max == 131072
    ns = panel.REFLECTION_LLM_ROLE_NAMESPACES["signal_decomposition"]
    payload_key = panel._state_keys(ns)["payload"]
    assert app.session_state[payload_key]["request_kwargs"] == {
        "reasoning_effort": "on", "temperature": .6, "max_tokens": 10000,
    }
    widgets(app, "checkbox", "Set reasoning token budget")[0].check().run()
    assert widgets(app, "number_input", "Reasoning token budget")[0].max == 262144
    widgets(app, "number_input", "Reasoning token budget")[0].set_value(200000).run()
    assert app.session_state[payload_key]["request_kwargs"]["reasoning_max_tokens"] == 200000
    widgets(app, "number_input", "Reasoning token budget")[0].set_value(2048).run()
    widgets(app, "toggle", "Reasoning")[0].set_value(False).run()
    assert "reasoning_max_tokens" not in app.session_state[payload_key]["request_kwargs"]
    assert "temperature" not in app.session_state[payload_key]["request_kwargs"]
    widgets(app, "toggle", "Reasoning")[0].set_value(True).run()
    assert app.session_state[payload_key]["request_kwargs"]["reasoning_max_tokens"] == 2048
    choose(app, "qwen/qwen3.8-27b")
    assert widgets(app, "slider", "Temperature")[0].value == .85
    choose(app, "qwen/qwen3.8-27b", 1)
    assert widgets(app, "slider", "Temperature")[1].value == 1.0
    assert not list(app.exception)


@pytest.mark.parametrize("sparse_model,sparse_mode", [("qwen/qwen3.8-flash", "off"), ("qwen/qwen3.8-27b", "xhigh")])
def test_restored_qwen38_values_and_omissions_survive_edit_and_save(sparse_model, sparse_mode):
    first = descriptor("qwen/qwen3.8-27b", "low", temperature=1.35, top_k=42)
    second = descriptor(sparse_model, sparse_mode)
    second["request_kwargs"] = {"reasoning_effort": sparse_mode, "max_tokens": 24000}
    saved = bundle(first, second)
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
    assert widgets(app, "slider", "Temperature")[0].value == 1.35
    assert widgets(app, "number_input", "Top-k")[0].value == 42
    widgets(app, "button", "Edit model settings")[1].click().run()
    widgets(app, "button", "Save model settings")[0].click().run()
    assert app.session_state["test_bundle"] == saved


def test_ollama_verification_checks_exact_show_metadata(monkeypatch):
    monkeypatch.setattr(panel.requests, "get", lambda *a, **k: SimpleNamespace(status_code=200))
    calls = []
    def post(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {
            "thinking": {"values": [False, "low", "medium", "xhigh"], "default": "xhigh"},
        })
    monkeypatch.setattr(panel.requests, "post", post)
    ok, _ = panel._test_ollama_connection("http://localhost:11434/", "qwen3.8:27b", "medium")
    assert ok
    assert calls[0][0].endswith("/api/show")
    assert calls[0][1]["json"] == {"model": "qwen3.8:27b"}
    monkeypatch.setattr(panel.requests, "post", lambda *a, **k: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: {"thinking": {"values": [False, True], "default": True}},
    ))
    ok, message = panel._test_ollama_connection("http://localhost:11434", "qwen3.8:27b")
    assert not ok
    assert "thinking.values" in message


@pytest.mark.parametrize("model,effort,native", [
    ("qwen/qwen3.8-27b", "off", "none"),
    ("qwen/qwen3.8-27b", "low", "low"),
    ("qwen/qwen3.8-27b", "medium", "medium"),
    ("qwen/qwen3.8-27b", "xhigh", "xhigh"),
    ("qwen/qwen3.8-flash", "on", True),
    ("qwen/qwen3.8-flash", "off", False),
])
@pytest.mark.parametrize("content", ["A clear final answer.", '{"ok":true}'])
def test_locked_clients_and_pooled_roles_share_canonical_requests(tmp_path, monkeypatch, model, effort, native, content):
    (tmp_path / "openrouter.json").write_text(json.dumps({"apikey": "fixture-key"}))
    desc = descriptor(model, effort)
    if model.endswith("flash") and effort == "on":
        desc["request_kwargs"]["reasoning_max_tokens"] = 1024
    config = bundle(desc, copy.deepcopy(desc))
    options = {**llm_options_from_reflection_configuration(config), "config_dir": str(tmp_path),
               "semantic_embedding_callable": lambda texts: []}
    payloads = []
    body = {"choices": [{"message": {"content": content, "reasoning": "private trace"}}]}
    def fake_post(url, **kwargs):
        payloads.append(kwargs["json"])
        return SimpleNamespace(status_code=200, json=lambda: body)
    monkeypatch.setattr("reflection_engine.Reflection_engine_main.llm.llm_router_reflection.requests.post", fake_post)
    for role in REFLECTION_LLM_ROLES:
        scoped = llm_options_for_role(options, role)
        locked = LockedReflectionLLMClient(scoped["llm_configuration"], config_dir=tmp_path)
        assert locked.route()("Return an answer") == content
        with pytest.raises(ValueError, match="cannot be overridden"):
            locked.route(model="different-model")
    async def handler(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json=body)
    async def exercise():
        options["_async_transport"] = httpx.MockTransport(handler)
        async with open_reflection_async_sessions(options) as sessions:
            owned = [sessions[role] for role in REFLECTION_LLM_ROLES]
            assert owned[0] is not owned[1]
            assert all(session._client is not None for session in owned)
            results = await asyncio.gather(*(session.generate("Return JSON") for session in owned))
            assert results == [content, content]
        assert all(session.closed for session in owned)
    asyncio.run(exercise())
    for payload in payloads:
        assert payload["provider"]["require_parameters"] is True
        assert payload["model"] == model
        assert "reasoning_effort" not in payload
        if model.endswith("27b"):
            assert payload["reasoning"]["effort"] == native
        else:
            assert payload["reasoning"]["enabled"] is native
            assert payload["reasoning"].get("max_tokens") == (1024 if effort == "on" else None)
        assert "response_format" not in payload
        assert "tools" not in payload


@pytest.mark.parametrize("mode,native", [("off", False), ("low", "low"), ("medium", "medium"), ("xhigh", "xhigh")])
@pytest.mark.parametrize("content", ["A clear final answer.", '{"ok":true}'])
def test_ollama_locked_role_payloads_keep_native_controls_and_final_content(tmp_path, monkeypatch, mode, native, content):
    (tmp_path / "ollama.json").write_text(json.dumps({"host": "http://localhost:11434"}))
    payloads = []
    def post(url, **kwargs):
        payloads.append(kwargs["json"])
        return SimpleNamespace(status_code=200, json=lambda: {"response": content, "thinking": "private trace"})
    monkeypatch.setattr("reflection_engine.Reflection_engine_main.llm.llm_router_reflection.requests.post", post)
    config = bundle(*(descriptor("qwen3.8:27b", mode, provider="ollama") for _ in REFLECTION_LLM_ROLES))
    for role in REFLECTION_LLM_ROLES:
        locked = LockedReflectionLLMClient(config[role], config_dir=tmp_path)
        assert locked.generate("Return an answer") == content
    for payload in payloads:
        assert payload["think"] == native
        assert type(payload["think"]) is type(native)
        assert "format" not in payload
        expected = generation_defaults_for_model("ollama", "qwen3.8:27b", mode)
        assert payload["options"]["temperature"] == expected["temperature"]
        assert payload["options"]["top_k"] == 20
        assert payload["options"]["repeat_penalty"] == 1.0
        assert payload["options"]["presence_penalty"] == (1.5 if mode == "off" else 0.0)


def test_ollama_role_panel_refuses_mismatched_thinking_installation():
    app = AppTest.from_string(APP.replace(
        'bundle = panel.render_reflection_llm_configuration()',
        '''compatible = st.checkbox("Compatible model metadata", value=False)
panel._test_ollama_connection = lambda *args: (compatible, "Compatible" if compatible else "Thinking metadata mismatch")
bundle = panel.render_reflection_llm_configuration()''',
    )).run()
    for role in range(2):
        widgets(app, "selectbox", "Provider")[role].set_value("Ollama").run()
        widgets(app, "button", "Confirm provider")[0].click().run()
        choose(app, "qwen3.8:27b", role)
    assert [w.value for w in widgets(app, "selectbox", "Reasoning effort")] == ["xhigh", "xhigh"]
    assert widgets(app, "selectbox", "Reasoning effort")[0].options == ["off", "low", "medium", "xhigh"]
    widgets(app, "button", "Save model settings")[0].click().run()
    assert app.session_state["test_bundle"]["signal_decomposition"] is None
    assert not app.error and not app.exception
    assert any("Check the model and thinking mode" in e.value for e in app.markdown)
    assert all("Thinking metadata mismatch" not in e.value for e in [*app.caption, *app.markdown])
    widgets(app, "checkbox", "Compatible model metadata")[0].check().run()
    widgets(app, "button", "Save model settings")[0].click().run()
    widgets(app, "button", "Save model settings")[0].click().run()
    assert app.session_state["test_bundle"]["all_locked"] is True
    assert all(app.session_state["test_bundle"][role]["concurrent_requests"] == 1 for role in REFLECTION_LLM_ROLES)
