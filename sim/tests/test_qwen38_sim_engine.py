"""Qwen3.8 simulation controls preserve exact modes and task output contracts."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from simulation_engine.llm import llm_config_panel_sim_engine as panel
from simulation_engine.llm import llm_model_capabilities_sim_engine as caps
from simulation_engine.llm import llm_router_sim_engine as router
from simulation_engine.llm.prepared_transport import RouterPreparedTransport

OR27 = "qwen/qwen3.8-27b"
FLASH = "qwen/qwen3.8-flash"
LOCAL = "qwen3.8:27b"


@pytest.fixture(autouse=True)
def restore_reader_after_app_test():
    reader = panel._read_provider_config
    yield
    panel._read_provider_config = reader


def descriptor(provider="openrouter", model=OR27, mode="xhigh", **kwargs):
    return dict(provider=provider, model=model, timeout=120, concurrent_requests=1,
                api_key_status="available", request_kwargs={"reasoning_effort": mode, **kwargs})


@pytest.mark.parametrize("provider,model", [("openrouter", OR27), ("openrouter", FLASH), ("ollama", LOCAL)])
def test_every_generator_and_agent_role_accepts_new_descriptors(provider, model):
    mode = "on" if model == FLASH else "xhigh"
    item = descriptor(provider, model, mode, **caps.generation_defaults_for_model(provider, model, mode))
    configuration = dict(schema_version=caps.SIM_ENGINE_LLM_SCHEMA_VERSION,
                         generator={role: item for role in caps.SIM_ENGINE_GENERATOR_LLM_ROLES},
                         agent={role: item for role in caps.SIM_ENGINE_AGENT_LLM_ROLES}, all_locked=False)
    validated = caps.validate_sim_engine_llm_configuration(configuration)
    assert validated["all_locked"]
    assert validated["schema_version"] == "simulation_engine_llm_configuration.v2"
    assert all(value["model"] == model for value in validated["agent"].values())
    assert validated["generator"]["planner"] is not item


@pytest.mark.parametrize("provider,model,mode", [("openrouter", OR27, "xhigh"), ("ollama", LOCAL, "medium")])
def test_27b_presets_and_provider_payloads(provider, model, mode):
    client = router.SimulationEngineOllamaProvider(model, {}) if provider == "ollama" else router.SimulationEngineOpenRouterProvider(model, {"apikey": "test"})
    for choice in ("off", mode):
        payload, _ = client._payload("answer freely", request_kwargs={**caps.generation_defaults_for_model(provider, model, choice), "reasoning_effort": choice, "max_tokens": 3000})
        expected = caps.generation_defaults_for_model(provider, model, choice)
        sampling = payload["options"] if provider == "ollama" else payload
        for field, value in expected.items():
            assert sampling["repeat_penalty" if provider == "ollama" and field == "repetition_penalty" else field] == value
        assert "response_format" not in payload and "format" not in payload and "tools" not in payload
        if provider == "ollama":
            assert payload["think"] is False if choice == "off" else payload["think"] == choice
            assert payload["options"]["num_predict"] == 3000
        else:
            assert payload["reasoning"] == {"effort": "none" if choice == "off" else choice}
            assert payload["provider"] == {"require_parameters": True}


def test_flash_uses_toggle_and_optional_budget_without_effort_invention():
    client = router.SimulationEngineOpenRouterProvider(FLASH, {"apikey": "test"})
    off, _ = client._payload("p", request_kwargs={"reasoning_effort": "off", "reasoning_max_tokens": 256})
    assert off["reasoning"] == {"enabled": False}
    assert "temperature" not in off
    on, _ = client._payload("p", request_kwargs={"reasoning_effort": "on", "reasoning_max_tokens": 256, "max_tokens": 512,
                            "provider": {"only": ["Alibaba"], "allow_fallbacks": False, "require_parameters": False}})
    assert on["reasoning"] == {"enabled": True, "max_tokens": 256}
    assert "temperature" not in on
    assert set(on) == {"model", "messages", "stream", "provider", "reasoning", "max_tokens"}
    assert on["provider"] == {"only": ["Alibaba"], "allow_fallbacks": False, "require_parameters": True}
    native, _ = client._payload("p", request_kwargs={"reasoning": {"enabled": False, "max_tokens": 20}})
    assert native["reasoning"] == {"enabled": False}


@pytest.mark.parametrize("model,kwargs", [
    (OR27, {"reasoning_effort": "high"}), (OR27, {"reasoning_max_tokens": 10}),
    (FLASH, {"reasoning_effort": "medium"}), (FLASH, {"min_p": .1}),
    (FLASH, {"repetition_penalty": 1}), (FLASH, {"temperature": .5}),
    (FLASH, {"reasoning_max_tokens": True}), (FLASH, {"reasoning_max_tokens": 262145}),
    (FLASH, {"max_tokens": 131073}), (OR27, {"repetition_penalty": 0}),
    (OR27, {"top_k": 2.5}), (OR27, {"min_p": float("nan")}),
    (OR27, {"reasoning": {"effort": "high"}}), (FLASH, {"reasoning": {"effort": "low"}}),
])
def test_invalid_or_unsupported_controls_fail_before_dispatch(model, kwargs):
    client = router.SimulationEngineOpenRouterProvider(model, {"apikey": "test"})
    with pytest.raises((TypeError, ValueError)):
        client._payload("p", request_kwargs=kwargs)


def test_descriptor_validation_does_not_bypass_new_bounds_or_capabilities():
    for item in (descriptor(repetition_penalty=0), descriptor(model=FLASH, mode="on", temperature=.5),
                 descriptor(model=FLASH, mode="on", reasoning_max_tokens=262145),
                 descriptor("ollama", LOCAL, "xhigh", frequency_penalty=.1)):
        with pytest.raises((TypeError, ValueError)):
            caps.validate_sim_engine_llm_descriptor(item)


@pytest.mark.parametrize("metadata", [
    {}, {"thinking": {"values": [False, "low", "medium", "high"], "default": "high"}},
    {"thinking": {"values": [0, "low", "medium", "xhigh"], "default": "xhigh"}},
    {"thinking": {"values": [False, "low", "medium", "xhigh"], "default": "high"}},
])
def test_ollama_metadata_mismatch_is_reported(metadata):
    with pytest.raises(ValueError, match="Incompatible Ollama"):
        caps.validate_ollama_thinking_metadata(LOCAL, metadata)


def test_ollama_connection_verification_fetches_model_controls():
    valid = {"thinking": {"values": [False, "low", "medium", "xhigh"], "default": "xhigh"}}
    with patch.object(panel.requests, "get") as get, patch.object(panel.requests, "post") as post:
        get.return_value.status_code = 200
        post.return_value.json.return_value = valid
        assert panel._test_ollama_connection("http://localhost:11434", LOCAL)[0]
        assert post.call_args.kwargs["json"] == {"model": LOCAL}
        post.return_value.json.return_value = {}
        ok, message = panel._test_ollama_connection("http://localhost:11434", LOCAL)
        assert not ok and "thinking.values" in message


@pytest.mark.parametrize("model", [OR27, FLASH])
def test_sync_async_streaming_and_prepared_requests_use_same_payload(model):
    client = router.SimulationEngineOpenRouterProvider(model, {"apikey": "test"})
    options = {"reasoning_effort": "on" if model == FLASH else "medium", "max_tokens": 512,
               "response_format": {"type": "json_object"}}
    expected, _ = client._payload("p", request_kwargs=options)
    response = {"choices": [{"message": {"content": '{"answer":1}', "reasoning": "private"}}]}
    sent = []
    def post(*args):
        sent.append(args[3])
        return response
    async def apost(*args):
        return post(*args)
    with patch.object(router, "_post_json", side_effect=post), patch.object(router, "_post_json_async", side_effect=apost), \
         patch.object(router, "_post_stream", side_effect=post), patch.object(router, "_post_stream_async", side_effect=apost):
        assert client.generate("p", request_kwargs=options) == '{"answer":1}'
        assert asyncio.run(client.async_generate("p", request_kwargs=options)) == '{"answer":1}'
        assert client.generate("p", request_kwargs=options, on_text_delta=lambda text: None) == '{"answer":1}'
        assert asyncio.run(client.async_generate("p", request_kwargs=options, on_text_delta=lambda text: None)) == '{"answer":1}'
    assert sent == [expected, expected, {**expected, "stream": True}, {**expected, "stream": True}]
    prepared_transport = RouterPreparedTransport(client, "openrouter")
    prepared = prepared_transport.prepare("p", request_kwargs=options)
    assert json.loads(prepared.payload_bytes) == expected
    assert prepared_transport.parse(prepared, response)["reasoning"] == "private"
    assert prepared_transport.parse(prepared, response)["content"] == '{"answer":1}'


APP = '''
import streamlit as st
from simulation_engine.llm import llm_config_panel_sim_engine as p
p._read_provider_config = lambda provider: {"apikey": "test"}
p.render_llm_config_panel_sim_engine("Test", namespace="qwen_test", fixed_provider="openrouter", default_model="qwen/qwen3.8-27b", render_lock_control=False, show_concurrency=False)
'''


def test_ui_presets_edits_modes_models_and_widget_cleanup_survive():
    app = AppTest.from_string(APP).run()
    assert not app.exception
    temp_on = panel._qwen_parameter_key("qwen_test", "openrouter", OR27, "xhigh", "temperature")
    assert app.slider(key=temp_on).value == 1.0
    app.slider(key=temp_on).set_value(.9).run()
    effort_key = panel._key("reasoning_openrouter_qwen_qwen3_8_27b", "qwen_test")
    app.selectbox(key=effort_key).set_value("off").run()
    temp_off = panel._qwen_parameter_key("qwen_test", "openrouter", OR27, "off", "temperature")
    assert app.slider(key=temp_off).value == .7
    assert app.slider(key=panel._qwen_parameter_key("qwen_test", "openrouter", OR27, "off", "presence_penalty")).value == 1.5
    app.slider(key=temp_off).set_value(.4).run()
    app.selectbox(key=effort_key).set_value("xhigh").run()
    assert app.slider(key=temp_on).value == .9
    model_key = panel._key("model_selectbox", "qwen_test")
    app.selectbox(key=model_key).set_value(FLASH).run()
    assert not app.exception
    flash_payload = app.session_state[panel._state_keys("qwen_test")["payload"]]
    assert flash_payload["request_kwargs"] == {"reasoning_effort": "on", "temperature": .6, "max_tokens": 4096}
    app.selectbox(key=model_key).set_value(OR27).run()
    assert app.slider(key=temp_on).value == .9
    app.selectbox(key=effort_key).set_value("off").run()
    assert app.slider(key=temp_off).value == .4


def test_restore_preserves_optional_flash_values_and_mode_keys():
    item = descriptor(model=FLASH, mode="on", temperature=.8, top_p=.88, reasoning_max_tokens=500, max_tokens=1000)
    app_source = APP.replace('p.render_llm_config_panel_sim_engine', '''if not st.session_state.get("restored"):
    p._restore_locked_descriptor("qwen_test", '''+repr(item)+''')
    st.session_state["restored"] = True
p.render_llm_config_panel_sim_engine''')
    app = AppTest.from_string(app_source).run()
    assert not app.exception
    restored = app.session_state[panel._state_keys("qwen_test")["payload"]]
    assert restored == item
    app.run()
    assert not app.exception
    assert app.session_state[panel._state_keys("qwen_test")["payload"]] == item


def test_flash_budget_limit_is_separate_from_completion_limit_and_off_ignores_stale_budget():
    client = router.SimulationEngineOpenRouterProvider(FLASH, {"apikey": "test"})
    payload, _ = client._payload("p", request_kwargs={"reasoning_effort": "on", "reasoning_max_tokens": 262144, "max_tokens": 131072})
    assert payload["reasoning"]["max_tokens"] == 262144
    assert payload["max_tokens"] == 131072
    payload, _ = client._payload("p", request_kwargs={"reasoning_effort": "off", "reasoning_max_tokens": -1})
    assert payload["reasoning"] == {"enabled": False}


@pytest.mark.parametrize("model,mode", [(OR27, "medium"), (FLASH, "on")])
def test_sparse_restored_descriptor_stays_sparse_after_unlock(model, mode):
    item = descriptor(model=model, mode=mode)
    app_source = APP.replace('p.render_llm_config_panel_sim_engine', '''if not st.session_state.get("restored"):
    p._restore_locked_descriptor("qwen_test", '''+repr(item)+''')
    p._unlock_llm("qwen_test")
    st.session_state["restored"] = True
p.render_llm_config_panel_sim_engine''')
    app = AppTest.from_string(app_source).run()
    assert not app.exception
    assert app.session_state[panel._state_keys("qwen_test")["payload"]] == item
    app.run()
    assert not app.exception
    assert app.session_state[panel._state_keys("qwen_test")["payload"]] == item


@pytest.mark.parametrize("provider,model,mode", [("openrouter", OR27, "low"), ("openrouter", FLASH, "on"), ("ollama", LOCAL, "medium")])
def test_sparse_requests_preserve_explicit_omission_of_sampling_defaults(provider, model, mode):
    client = router.SimulationEngineOllamaProvider(model, {}) if provider == "ollama" else router.SimulationEngineOpenRouterProvider(model, {"apikey": "test"})
    payload, _ = client._payload("p", request_kwargs={"reasoning_effort": mode})
    sampling = payload["options"] if provider == "ollama" else payload
    assert not set(caps.generation_fields_for_model(provider, model)).intersection(sampling)


def test_restore_27b_stop_tokens_uses_text_widget_without_changing_descriptor():
    item = descriptor(mode="medium", stop=["END", "DONE"])
    app_source = APP.replace('p.render_llm_config_panel_sim_engine', '''if not st.session_state.get("restored"):
    p._restore_locked_descriptor("qwen_test", '''+repr(item)+''')
    p._unlock_llm("qwen_test")
    st.session_state["restored"] = True
p.render_llm_config_panel_sim_engine''')
    app = AppTest.from_string(app_source).run()
    assert not app.exception
    assert app.session_state[panel._state_keys("qwen_test")["payload"]] == item


def test_ollama_sync_async_streaming_and_prepared_keep_reasoning_separate():
    client = router.SimulationEngineOllamaProvider(LOCAL, {})
    options = {"reasoning_effort": "low", "max_tokens": 512, "repetition_penalty": 1.2, "format": "json"}
    expected, _ = client._payload("p", request_kwargs=options)
    response = {"response": '{"answer":1}', "thinking": "private"}
    sent = []
    def post(*args):
        sent.append(args[3])
        return response
    async def apost(*args):
        return post(*args)
    with patch.object(router, "_post_json", side_effect=post), patch.object(router, "_post_json_async", side_effect=apost), \
         patch.object(router, "_post_stream", side_effect=post), patch.object(router, "_post_stream_async", side_effect=apost):
        assert client.generate("p", request_kwargs=options) == '{"answer":1}'
        assert asyncio.run(client.async_generate("p", request_kwargs=options)) == '{"answer":1}'
        assert client.generate("p", request_kwargs=options, on_text_delta=lambda text: None) == '{"answer":1}'
        assert asyncio.run(client.async_generate("p", request_kwargs=options, on_text_delta=lambda text: None)) == '{"answer":1}'
    assert sent == [expected, expected, {**expected, "stream": True}, {**expected, "stream": True}]
    transport = RouterPreparedTransport(client, "ollama")
    prepared = transport.prepare("p", request_kwargs=options)
    assert json.loads(prepared.payload_bytes) == expected
    assert transport.parse(prepared, response) == {"content": '{"answer":1}'}


def test_combined_lock_requires_compatible_ollama_model_without_mutating_state():
    from copy import deepcopy
    from simulation_engine.interface_designs import llm_workspace_view as view
    state = {"is_network_locked": True, "abm_design_locked": True,
             panel._key("provider_selectbox", panel.SHARED_PROVIDER_NAMESPACE): "Ollama"}
    view.ensure_role_drafts(state, "ollama")
    first = panel._state_keys(panel.GENERATOR_ROLE_NAMESPACES["planner"])["payload"]
    state[first] = descriptor("ollama", LOCAL, "xhigh")
    snapshot = deepcopy(state)
    with patch.object(panel, "_test_ollama_connection", return_value=(False, "Incompatible Ollama model")) as verify:
        result, issues = view.commit_configuration(state)
    assert result is None and issues == ["Incompatible Ollama model"]
    assert state == snapshot
    verify.assert_called_once()
