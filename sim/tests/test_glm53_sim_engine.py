"""GLM-5.3 preserves mandatory reasoning and sparse simulation task settings."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from simulation_engine.llm import llm_config_panel_sim_engine as panel
from simulation_engine.llm import llm_model_capabilities_sim_engine as caps
from simulation_engine.llm import llm_router_sim_engine as router
from simulation_engine.llm.prepared_transport import RouterPreparedTransport

MODEL = "z-ai/glm-5.3"
NAMESPACE = "glm53_test"


@pytest.fixture(autouse=True)
def restore_reader_after_app_test():
    reader = panel._read_provider_config
    yield
    panel._read_provider_config = reader


def descriptor(effort="max", **kwargs):
    return dict(provider="openrouter", model=MODEL, timeout=120, concurrent_requests=1,
                api_key_status="available", request_kwargs={"reasoning_effort": effort, **kwargs})


def client():
    return router.SimulationEngineOpenRouterProvider(MODEL, {"apikey": "test"})


def test_catalog_metadata_aliases_and_neutral_policy_do_not_change_qwen_or_flash():
    capability = caps.get_model_capability("openrouter", MODEL)
    assert capability.reasoning.choices == ("low", "high", "max")
    assert capability.reasoning.default == "max"
    assert capability.reasoning_mandatory
    assert not caps.reasoning_budget_supported("openrouter", MODEL)
    assert caps.parameter_bounds_for_model("openrouter", MODEL)["max_tokens"] == (1, 262144)
    assert caps.generation_defaults_for_model("openrouter", MODEL) == {"temperature": 1.0, "top_p": .95}
    assert set(caps.generation_fields_for_model("openrouter", MODEL)) == caps.GENERATION_REQUEST_FIELDS
    assert caps.uses_model_specific_controls("openrouter", MODEL)
    assert not caps.is_qwen38_model("openrouter", MODEL)
    assert not caps.uses_model_specific_controls("openrouter", "z-ai/glm-5.3-flash")
    assert not caps.get_model_capability("openrouter", "z-ai/glm-5.3-flash").reasoning_mandatory
    bound = router.SimulationEngineLLMRouter()
    for alias in ("glm53", "glm5.3", "zaiglm53", MODEL):
        assert bound._canonical_model("openrouter", alias) == MODEL
    assert bound._canonical_model("openrouter", "glm53flash") == "z-ai/glm-5.3-flash"


@pytest.mark.parametrize("effort", ["low", "high", "max"])
def test_all_roles_lock_each_effort_without_changing_schema(effort):
    item = descriptor(effort)
    aggregate = dict(schema_version=caps.SIM_ENGINE_LLM_SCHEMA_VERSION,
                     generator={role: item for role in caps.SIM_ENGINE_GENERATOR_LLM_ROLES},
                     agent={role: item for role in caps.SIM_ENGINE_AGENT_LLM_ROLES}, all_locked=False)
    normalized = caps.validate_sim_engine_llm_configuration(aggregate)
    assert normalized["schema_version"] == "simulation_engine_llm_configuration.v2"
    assert normalized["all_locked"]
    assert all(value == item for value in normalized["generator"].values())
    assert all(value == item for value in normalized["agent"].values())


@pytest.mark.parametrize("effort", ["low", "high", "max"])
def test_payload_maps_effort_without_forcing_sampling_or_output(effort):
    payload, _ = client()._payload("free text", request_kwargs={"reasoning_effort": effort,
        "provider": {"only": ["Z.AI"], "allow_fallbacks": False, "require_parameters": False}})
    assert payload["reasoning"] == {"effort": effort}
    assert payload["provider"] == {"only": ["Z.AI"], "allow_fallbacks": False, "require_parameters": True}
    assert not set(caps.GENERATION_REQUEST_FIELDS).intersection(payload)
    assert "response_format" not in payload and "tools" not in payload
    task, _ = client()._payload("json", request_kwargs={"reasoning_effort": effort, "response_format": {"type": "json_object"},
        "temperature": .2, "top_p": .8, "top_k": 25, "min_p": .02, "presence_penalty": .1,
        "frequency_penalty": -.2, "repetition_penalty": 1.1, "stop": ["END"], "seed": 12, "max_tokens": 262144})
    assert task["response_format"] == {"type": "json_object"}
    assert task["temperature"] == .2 and task["max_tokens"] == 262144
    assert task["top_k"] == 25 and task["repetition_penalty"] == 1.1


def test_native_reasoning_preserves_exclusion_and_never_disables_thinking():
    payload, _ = client()._payload("p", request_kwargs={"reasoning": {"effort": "low", "enabled": True, "exclude": True}})
    assert payload["reasoning"] == {"effort": "low", "enabled": True, "exclude": True}
    payload, _ = client()._payload("p", request_kwargs={"reasoning_effort": "high", "reasoning": {"exclude": False}})
    assert payload["reasoning"] == {"effort": "high", "exclude": False}
    assert client()._payload("p", request_kwargs={"reasoning": {"exclude": True}})[0]["reasoning"] == {"effort": "max", "exclude": True}
    assert client()._payload("p")[0]["reasoning"] == {"effort": "max"}


@pytest.mark.parametrize("kwargs", [
    {"reasoning_effort": "off"}, {"reasoning_effort": "none"}, {"reasoning_effort": "medium"},
    {"reasoning_effort": "xhigh"}, {"reasoning_max_tokens": 100},
    {"reasoning": {"enabled": False}}, {"reasoning": {"enabled": 0}},
    {"reasoning": {"effort": "none"}}, {"reasoning": {"effort": "medium"}},
    {"reasoning": {"effort": "xhigh"}}, {"reasoning": {"max_tokens": 100}},
    {"reasoning": {"exclude": "true"}}, {"reasoning_effort": "max", "reasoning": {"effort": "low"}},
    {"max_tokens": 262145}, {"top_k": 2.5}, {"min_p": 1.01}, {"repetition_penalty": 0},
])
def test_unsupported_settings_and_disabling_fail_before_transport(kwargs):
    with pytest.raises((ValueError, TypeError)):
        client()._payload("p", request_kwargs=kwargs)


@pytest.mark.parametrize("kwargs", [{"max_tokens": 262145}, {"reasoning_max_tokens": 100}, {"top_k": -1}, {"min_p": 2}])
def test_locked_descriptor_enforces_capabilities_and_application_bounds(kwargs):
    with pytest.raises((ValueError, TypeError)):
        caps.validate_sim_engine_llm_descriptor(descriptor(**kwargs))


@pytest.mark.parametrize("effort", ["low", "high", "max"])
def test_sync_async_stream_and_prepared_transport_share_payload_and_reasoning_boundaries(effort):
    provider = client()
    options = {"reasoning_effort": effort, "max_tokens": 1000, "response_format": {"type": "json_object"}}
    expected, _ = provider._payload("p", request_kwargs=options)
    response = {"choices": [{"message": {"content": '{"answer":1}', "reasoning": "private"}}]}
    sent = []
    def post(*args):
        sent.append(deepcopy(args[3]))
        return response
    async def apost(*args):
        return post(*args)
    with patch.object(router, "_post_json", side_effect=post), patch.object(router, "_post_json_async", side_effect=apost), \
         patch.object(router, "_post_stream", side_effect=post), patch.object(router, "_post_stream_async", side_effect=apost):
        assert provider.generate("p", request_kwargs=options) == '{"answer":1}'
        assert asyncio.run(provider.async_generate("p", request_kwargs=options)) == '{"answer":1}'
        assert provider.generate("p", request_kwargs=options, on_text_delta=lambda _: None) == '{"answer":1}'
        assert asyncio.run(provider.async_generate("p", request_kwargs=options, on_text_delta=lambda _: None)) == '{"answer":1}'
    assert sent == [expected, expected, {**expected, "stream": True}, {**expected, "stream": True}]
    transport = RouterPreparedTransport(provider, "openrouter")
    prepared = transport.prepare("p", request_kwargs=options)
    assert json.loads(prepared.payload_bytes) == expected
    package = transport.parse(prepared, response)
    assert package["content"] == '{"answer":1}' and package["reasoning"] == "private"


APP = '''
import streamlit as st
from simulation_engine.llm import llm_config_panel_sim_engine as p
p._read_provider_config = lambda provider: {"apikey": "test"}
p.render_llm_config_panel_sim_engine("Test", namespace="glm53_test", fixed_provider="openrouter", default_model="z-ai/glm-5.3", default_request_kwargs={"max_tokens":30000,"temperature":.1}, render_lock_control=False, show_concurrency=False)
'''


def key(mode, name):
    return panel._qwen_parameter_key(NAMESPACE, "openrouter", MODEL, mode, name)


def test_ui_new_mode_presets_optional_fields_and_explicit_edits_survive_model_switch():
    app = AppTest.from_string(APP).run()
    assert not app.exception
    effort_key = panel._key("reasoning_openrouter_z_ai_glm_5_3", NAMESPACE)
    assert app.selectbox(key=effort_key).options == ["Low", "High", "Max"]
    assert app.selectbox(key=effort_key).value == "max"
    assert app.slider(key=key("max", "temperature")).value == 1.0
    assert app.slider(key=key("max", "top_p")).value == .95
    payload_key = panel._state_keys(NAMESPACE)["payload"]
    assert app.session_state[payload_key]["request_kwargs"] == {"reasoning_effort": "max", "temperature": 1.0, "top_p": .95, "max_tokens": 30000}
    app.slider(key=key("max", "temperature")).set_value(.4).run()
    app.selectbox(key=key("max", "top_k") + "_mode").set_value("Custom").run()
    app.number_input(key=key("max", "top_k")).set_value(25).run()
    app.selectbox(key=effort_key).set_value("low").run()
    assert app.slider(key=key("low", "temperature")).value == 1.0
    app.slider(key=key("low", "temperature")).set_value(.7).run()
    app.selectbox(key=effort_key).set_value("max").run()
    assert app.slider(key=key("max", "temperature")).value == .4
    assert app.number_input(key=key("max", "top_k")).value == 25
    model_key = panel._key("model_selectbox", NAMESPACE)
    app.selectbox(key=model_key).set_value("qwen/qwen3.8-27b").run()
    assert not app.exception
    app.selectbox(key=model_key).set_value(MODEL).run()
    assert not app.exception
    assert app.slider(key=key("max", "temperature")).value == .4
    assert app.number_input(key=key("max", "top_k")).value == 25


@pytest.mark.parametrize("kwargs", [{}, {"temperature": .3, "top_p": .8, "max_tokens": 500, "stop": ["END"]}])
def test_restored_sparse_and_explicit_values_survive_unlock_and_rerun(kwargs):
    item = descriptor("high", **kwargs)
    app_source = APP.replace('p.render_llm_config_panel_sim_engine', '''if not st.session_state.get("restored"):
    p._restore_locked_descriptor("glm53_test", '''+repr(item)+''')
    p._unlock_llm("glm53_test")
    st.session_state["restored"] = True
p.render_llm_config_panel_sim_engine''')
    app = AppTest.from_string(app_source).run()
    assert not app.exception
    payload_key = panel._state_keys(NAMESPACE)["payload"]
    assert app.session_state[payload_key] == item
    app.run()
    assert not app.exception
    assert app.session_state[payload_key] == item
