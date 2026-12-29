"""Exercise the Mistral models through Reflection's saved roles and config-file client."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from reflection_engine.Reflection_engine_main import llm_client
from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import open_reflection_async_sessions
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    REFLECTION_LLM_ROLES,
    REFLECTION_LLM_SCHEMA_VERSION,
    llm_options_from_reflection_configuration,
)
from reflection_engine.Reflection_engine_main.llm.llm_router_reflection import LockedReflectionLLMClient


LARGE = "mistralai/mistral-large-4-0"
SMALL = "mistralai/mistral-small-2603"


def _widgets(app, kind, label):
    return [widget for widget in getattr(app, kind) if widget.label == label]


def _panel(saved=None):
    return AppTest.from_string(f"""
import streamlit as st
from reflection_engine.Reflection_engine_main.llm import llm_config_panel_reflection as panel
saved = {saved!r}
if saved and not st.session_state.get("restored"):
    panel.restore_reflection_llm_configuration_state(saved)
    st.session_state.restored = True
st.session_state.bundle = panel.render_reflection_llm_configuration()
""").run()


def test_both_roles_select_lock_and_restore_their_own_model_settings():
    app = _panel()
    for _ in REFLECTION_LLM_ROLES:
        _widgets(app, "button", "Confirm provider")[0].click().run()
    for index, model in enumerate((LARGE, SMALL)):
        _widgets(app, "selectbox", "Model")[index].set_value(model).run()
    effort = _widgets(app, "selectbox", "Reasoning effort")
    assert [widget.options for widget in effort] == [["low", "medium", "high"], ["off", "high"]]
    assert [widget.value for widget in effort] == ["high", "off"]
    assert [widget.max for widget in _widgets(app, "number_input", "Maximum output tokens")] == [262144, 209715]
    assert not _widgets(app, "checkbox", "Set reasoning token budget")
    effort[0].set_value("medium").run()
    for _ in REFLECTION_LLM_ROLES:
        _widgets(app, "button", "Save model settings")[0].click().run()
    assert not list(app.exception)
    saved = app.session_state.bundle
    assert saved["all_locked"] is True
    assert [saved[role]["request_kwargs"]["reasoning_effort"] for role in REFLECTION_LLM_ROLES] == ["medium", "off"]
    restored = _panel(saved)
    for role_index in range(len(REFLECTION_LLM_ROLES)):
        _widgets(restored, "button", "Edit model settings")[role_index].click().run()
        _widgets(restored, "button", "Save model settings")[0].click().run()
    assert not list(restored.exception)
    assert restored.session_state.bundle == saved


@pytest.mark.parametrize("response_format", [None, {"type": "json_object"}])
def test_mixed_roles_send_identical_sync_and_pooled_payloads(tmp_path, monkeypatch, response_format):
    (tmp_path / "openrouter.json").write_text(json.dumps({"apikey": "fixture-key"}))
    config = {"schema": REFLECTION_LLM_SCHEMA_VERSION, "all_locked": True}
    for role, model, effort in zip(REFLECTION_LLM_ROLES, (LARGE, SMALL), ("medium", "off"), strict=True):
        config[role] = {
            "provider": "openrouter", "model": model, "timeout": 120,
            "request_kwargs": {"reasoning_effort": effort, "max_tokens": 512},
            "concurrent_requests": 2, "api_key_status": "available",
        }
    options = llm_options_from_reflection_configuration(config)
    options.update(config_dir=str(tmp_path), semantic_embedding_callable=lambda texts: [])
    requests = []
    content = '{"ok":true}' if response_format else "A plain answer."
    body = {"choices": [{"message": {"content": content, "reasoning": "private"}}]}
    kwargs = {"response_format": response_format} if response_format else {}

    def sync_post(url, **options):
        requests.append(options["json"])
        return SimpleNamespace(status_code=200, json=lambda: body)

    async def async_post(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=body)

    monkeypatch.setattr(llm_client.requests, "post", sync_post)
    for role in REFLECTION_LLM_ROLES:
        client = LockedReflectionLLMClient(config[role], config_dir=tmp_path)
        assert client.generate("Answer.", request_kwargs=kwargs) == content

    async def run_pooled():
        options["_async_transport"] = httpx.MockTransport(async_post)
        async with open_reflection_async_sessions(options) as sessions:
            for role in REFLECTION_LLM_ROLES:
                assert await sessions[role].generate("Answer.", request_kwargs=kwargs) == content

    asyncio.run(run_pooled())
    assert requests[:2] == requests[2:]
    assert [request["model"] for request in requests[:2]] == [LARGE, SMALL]
    assert [request["reasoning"] for request in requests[:2]] == [{"effort": "medium"}, {"effort": "none"}]
    for request in requests:
        assert request["provider"] == {"require_parameters": True}
        assert request.get("response_format") == response_format


@pytest.mark.parametrize("model,default,invalid,limit", [
    (LARGE, "high", "off", 262144), (SMALL, "none", "medium", 209715),
])
def test_config_file_client_uses_model_defaults_and_honours_overrides(tmp_path, model, default, invalid, limit):
    path = tmp_path / "legacy.json"
    settings = {"model": model, "api_key": "fixture-key", "max_tokens": 1000}
    path.write_text(json.dumps({"active_provider": "openrouter", "openrouter": settings}))
    client = llm_client.ReflectionLLMClient.from_config(config_path=path)
    messages = [{"role": "user", "content": "First"}, {"role": "assistant", "content": "Second"},
                {"role": "user", "content": "Third"}]
    body, _ = client._build_request_body(messages)
    assert body["messages"] == messages
    assert body["provider"] == {"require_parameters": True}
    assert body["reasoning"] == {"effort": default}
    assert "response_format" not in body
    for kwargs in ({"max_tokens": limit + 1}, {"reasoning_effort": invalid}, {"reasoning": {"max_tokens": 80}}):
        with pytest.raises(ValueError):
            client._build_request_body(messages, request_kwargs=kwargs)

    settings.update(provider={"order": ["mistral"], "allow_fallbacks": False},
                    reasoning={"effort": "high"}, response_format={"type": "json_object"})
    path.write_text(json.dumps({"active_provider": "openrouter", "openrouter": settings}))
    client = llm_client.ReflectionLLMClient.from_config(config_path=path)
    assert client.route(model=model).model_name == model
    effort = "low" if model == LARGE else "off"
    body, _ = client._build_request_body(messages, request_kwargs={"reasoning_effort": effort, "max_tokens": limit})
    assert body["provider"] == {**settings["provider"], "require_parameters": True}
    assert body["reasoning"] == {"effort": "low" if model == LARGE else "none"}
    assert body["response_format"] == settings["response_format"]
    assert body["max_tokens"] == limit
