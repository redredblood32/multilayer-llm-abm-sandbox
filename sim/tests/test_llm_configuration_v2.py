"""Tests for the v2 Generator-stage LLM configuration schema."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from simulation_engine.llm import llm_config_panel_sim_engine as panel
from simulation_engine.llm.llm_config_panel_sim_engine import (
    AGENT_LLM_DEFAULTS,
    GENERATOR_LLM_DEFAULTS,
    GENERATOR_ROLE_NAMESPACES,
    _default_reasoning_choice,
    validate_sim_engine_llm_artifact_state,
)
from simulation_engine.llm.llm_model_capabilities_sim_engine import (
    LEGACY_SIM_ENGINE_LLM_SCHEMA_VERSION,
    SIM_ENGINE_AGENT_LLM_ROLES,
    SIM_ENGINE_GENERATOR_LLM_ROLES,
    SIM_ENGINE_LLM_SCHEMA_VERSION,
    get_model_capability,
    model_aliases_by_provider,
    provider_models,
    validate_sim_engine_llm_configuration,
    validate_sim_engine_llm_descriptor,
)
from simulation_engine.llm.llm_router_sim_engine import (
    SimulationEngineOllamaProvider,
    SimulationEngineOpenRouterProvider,
)
from simulation_engine.llm.prepared_transport import RouterPreparedTransport
from simulation_engine.sub_agents.generator_main import Generator


def _descriptor(
    provider: str = "openrouter",
    model: str = "z-ai/glm-5.2",
    reasoning_effort: str = "high",
) -> dict:
    return {
        "provider": provider,
        "model": model,
        "timeout": 120,
        "request_kwargs": {
            "temperature": 0.7,
            "max_tokens": 40000,
            "reasoning_effort": reasoning_effort,
        },
        "concurrent_requests": 1,
        "api_key_status": "available",
    }


def _complete_bundle(
    schema_version: str = SIM_ENGINE_LLM_SCHEMA_VERSION,
    generator: object = None,
) -> dict:
    if generator is None:
        generator = {
            role: _descriptor() for role in SIM_ENGINE_GENERATOR_LLM_ROLES
        }
    return {
        "schema_version": schema_version,
        "generator": generator,
        "agent": {role: _descriptor() for role in SIM_ENGINE_AGENT_LLM_ROLES},
        "all_locked": True,
    }


class LlmConfigurationV2Tests(unittest.TestCase):
    def test_v2_bundle_validates_generator_role_dict(self) -> None:
        normalized = validate_sim_engine_llm_configuration(_complete_bundle())

        self.assertEqual(
            normalized["schema_version"], SIM_ENGINE_LLM_SCHEMA_VERSION
        )
        self.assertEqual(
            set(normalized["generator"]), set(SIM_ENGINE_GENERATOR_LLM_ROLES)
        )
        self.assertTrue(normalized["all_locked"])

    def test_v1_single_generator_descriptor_expands_to_three_roles(self) -> None:
        legacy_descriptor = _descriptor()
        bundle = _complete_bundle(
            schema_version=LEGACY_SIM_ENGINE_LLM_SCHEMA_VERSION,
            generator=legacy_descriptor,
        )

        normalized = validate_sim_engine_llm_configuration(bundle)

        self.assertEqual(
            normalized["schema_version"], SIM_ENGINE_LLM_SCHEMA_VERSION
        )
        for role in SIM_ENGINE_GENERATOR_LLM_ROLES:
            self.assertEqual(normalized["generator"][role], legacy_descriptor)

    def test_artifact_state_v1_partial_bundle_migrates(self) -> None:
        legacy = {
            "schema_version": LEGACY_SIM_ENGINE_LLM_SCHEMA_VERSION,
            "generator": None,
            "agent": {role: None for role in SIM_ENGINE_AGENT_LLM_ROLES},
            "all_locked": False,
        }

        normalized = validate_sim_engine_llm_artifact_state(legacy)

        self.assertEqual(
            set(normalized["generator"]), set(SIM_ENGINE_GENERATOR_LLM_ROLES)
        )
        self.assertFalse(normalized["all_locked"])

    def test_generator_role_namespaces_cover_every_role(self) -> None:
        self.assertEqual(
            set(GENERATOR_ROLE_NAMESPACES), set(SIM_ENGINE_GENERATOR_LLM_ROLES)
        )


class Qwen36RegistrationTests(unittest.TestCase):
    OPENROUTER_MODEL = "qwen/qwen3.6-35b-a3b"
    OLLAMA_MODEL = "qwen3.6:35b-a3b"

    def test_models_are_selectable_with_reasoning_on_by_default(self) -> None:
        for provider, model in (
            ("openrouter", self.OPENROUTER_MODEL),
            ("ollama", self.OLLAMA_MODEL),
        ):
            self.assertIn(model, provider_models(provider))
            capability = get_model_capability(provider, model)
            self.assertIsNotNone(capability)
            self.assertTrue(capability.selectable)
            self.assertEqual(capability.structured_output_mode, "json_object")
            self.assertEqual(capability.reasoning.choices, ("off", "on"))
            self.assertEqual(capability.reasoning.default, "on")
            self.assertEqual(capability.reasoning.native_value("off"), False)
            self.assertEqual(capability.reasoning.native_value("on"), True)

        aliases = model_aliases_by_provider()
        for alias in ("qwen36", "qwen36a3b", "qwen3635ba3b"):
            self.assertEqual(
                aliases["openrouter"][alias],
                self.OPENROUTER_MODEL,
            )
            self.assertEqual(aliases["ollama"][alias], self.OLLAMA_MODEL)

    def test_descriptors_accept_both_reasoning_toggle_values(self) -> None:
        for provider, model in (
            ("openrouter", self.OPENROUTER_MODEL),
            ("ollama", self.OLLAMA_MODEL),
        ):
            for selection in ("off", "on"):
                descriptor = validate_sim_engine_llm_descriptor(
                    _descriptor(provider, model, selection)
                )
                self.assertEqual(
                    descriptor["request_kwargs"]["reasoning_effort"],
                    selection,
                )

            missing = _descriptor(provider, model, "on")
            missing["request_kwargs"].pop("reasoning_effort")
            with self.assertRaisesRegex(ValueError, "must include reasoning_effort"):
                validate_sim_engine_llm_descriptor(missing)

            with self.assertRaisesRegex(ValueError, "reasoning_effort"):
                validate_sim_engine_llm_descriptor(
                    _descriptor(provider, model, "medium")
                )

    def test_alternate_model_uses_documented_default_for_every_stage(self) -> None:
        capability = get_model_capability("openrouter", self.OPENROUTER_MODEL)
        stage_defaults = list(GENERATOR_LLM_DEFAULTS.values()) + list(
            AGENT_LLM_DEFAULTS.values()
        )
        self.assertEqual(len(stage_defaults), 9)
        for defaults in stage_defaults:
            self.assertEqual(
                _default_reasoning_choice(
                    capability.reasoning,
                    selected_model=self.OPENROUTER_MODEL,
                    default_model=defaults["default_model"],
                    requested=defaults["default_reasoning_effort"],
                ),
                "on",
            )

    def test_openrouter_payload_maps_reasoning_and_json_mode(self) -> None:
        provider = SimulationEngineOpenRouterProvider(
            self.OPENROUTER_MODEL,
            {"apikey": "test-key"},
        )
        enabled, _timeout = provider._payload(
            "question",
            request_kwargs={"reasoning_effort": "on"},
        )
        disabled, _timeout = provider._payload(
            "question",
            request_kwargs={"reasoning_effort": "off"},
        )

        self.assertEqual(enabled["reasoning"], {"enabled": True})
        self.assertEqual(disabled["reasoning"], {"enabled": False})
        self.assertEqual(enabled["response_format"], {"type": "json_object"})

    def test_ollama_payload_maps_reasoning_json_mode_and_options(self) -> None:
        provider = SimulationEngineOllamaProvider(
            self.OLLAMA_MODEL,
            {"host": "http://localhost:11434"},
        )
        enabled, _timeout = provider._payload(
            "question",
            request_kwargs={
                "max_tokens": 512,
                "temperature": 0.4,
                "reasoning_effort": "on",
            },
        )
        disabled, _timeout = provider._payload(
            "question",
            request_kwargs={"reasoning_effort": "off"},
        )

        self.assertIs(enabled["think"], True)
        self.assertIs(disabled["think"], False)
        self.assertEqual(enabled["format"], "json")
        self.assertEqual(enabled["options"]["num_predict"], 512)
        self.assertEqual(enabled["options"]["temperature"], 0.4)


class GeneratorStageLlmRoutingTests(unittest.TestCase):
    def test_stage_llm_routes_each_stage_to_its_role(self) -> None:
        calls: list[str] = []

        def planner(_payload):
            calls.append("planner")
            return "{}"

        def responder(_payload):
            calls.append("responder")
            return "{}"

        def tool(_payload):
            calls.append("tool")
            return "{}"

        generator = Generator(id="generator-1", llm=None)
        generator.configure_generator_runtime(
            stage_llms={"planner": planner, "responder": responder, "tool": tool}
        )

        self.assertIs(generator._stage_llm("decision"), planner)
        self.assertIs(generator._stage_llm("tool_planning"), responder)
        self.assertIs(generator._stage_llm("tool_builder:2"), tool)
        self.assertIs(generator.llm, planner)

    def test_stage_llm_falls_back_to_single_injected_llm(self) -> None:
        def llm(_payload):
            return "{}"

        generator = Generator(id="generator-2", llm=llm)

        for stage in ("decision", "tool_planning", "tool_builder:1"):
            self.assertIs(generator._stage_llm(stage), llm)


MISTRAL_LARGE = "mistralai/mistral-large-4-0"
MISTRAL_SMALL = "mistralai/mistral-small-2603"
MISTRAL_MODELS = [(MISTRAL_LARGE, ("low", "medium", "high"), "high", 262144), (MISTRAL_SMALL, ("off", "high"), "off", 209715)]


def _mistral_descriptor(model, effort, max_tokens):
    return {
        "provider": "openrouter", "model": model, "timeout": 120, "concurrent_requests": 1,
        "api_key_status": "available", "request_kwargs": {"reasoning_effort": effort, "max_tokens": max_tokens},
    }


@pytest.mark.parametrize("model,efforts,default,limit", MISTRAL_MODELS)
def test_native_and_canonical_options_are_validated_before_dispatch(model, efforts, default, limit):
    provider = SimulationEngineOpenRouterProvider(model, {"apikey": "test-key"})
    args = {"reasoning_effort": default, "reasoning": {"exclude": True}, "provider": {"allow_fallbacks": False}}
    payload, _ = provider._payload("text", request_kwargs=args)
    assert args["reasoning"] == {"exclude": True}
    assert args["provider"] == {"allow_fallbacks": False}
    assert payload["reasoning"] == {"effort": "none" if default == "off" else default, "exclude": True}
    assert payload["provider"] == {"require_parameters": True, "allow_fallbacks": False}

    for effort in efforts:
        native = "none" if effort == "off" else effort
        payload, _ = provider._payload("text", request_kwargs={"reasoning": {"effort": native}})
        assert payload["reasoning"] == {"effort": native}
    invalid = [
        {"reasoning_effort": default, "reasoning": {"effort": "high"}},
        {"reasoning": {"effort": "none" if model == MISTRAL_LARGE else "low"}},
        {"reasoning": {"max_tokens": 64}}, {"reasoning_max_tokens": 64},
        {"parallel_tool_calls": True}, {"min_p": .1}, {"max_tokens": limit + 1},
        {"reasoning": {"enabled": True, "effort": "none"}},
    ]
    for kwargs in invalid:
        with pytest.raises(ValueError):
            provider._payload("text", request_kwargs=kwargs)


@pytest.mark.parametrize("model,efforts,default,limit", MISTRAL_MODELS)
def test_role_artifact_roundtrip_and_prepared_requests(model, efforts, default, limit):
    provider = SimulationEngineOpenRouterProvider(model, {"apikey": "test-key"})
    transport = RouterPreparedTransport(provider, "openrouter")
    for effort in efforts:
        item = _mistral_descriptor(model, effort, limit)
        config = {
            "schema_version": SIM_ENGINE_LLM_SCHEMA_VERSION, "all_locked": True,
            "agent": dict.fromkeys(SIM_ENGINE_AGENT_LLM_ROLES, item),
            "generator": dict.fromkeys(SIM_ENGINE_GENERATOR_LLM_ROLES, item),
        }
        restored = json.loads(json.dumps(config))
        assert validate_sim_engine_llm_configuration(restored) == config
        assert validate_sim_engine_llm_artifact_state(restored) == config
        prepared = transport.prepare("Write a reply", request_kwargs=item["request_kwargs"])
        payload = json.loads(prepared.payload_bytes)
        assert payload["model"] == model and payload["max_tokens"] == limit
        assert payload["reasoning"] == {"effort": "none" if effort == "off" else effort}
        assert "response_format" not in payload

    with pytest.raises(ValueError, match="max_tokens"):
        validate_sim_engine_llm_descriptor(_mistral_descriptor(model, default, limit + 1))
    with pytest.raises(ValueError, match="reasoning"):
        validate_sim_engine_llm_descriptor(_mistral_descriptor(model, "off" if model == MISTRAL_LARGE else "medium", limit))


@pytest.mark.parametrize("model,efforts,default,limit", MISTRAL_MODELS)
def test_unified_role_panel_restores_sparse_model_settings(model, efforts, default, limit):
    item = _mistral_descriptor(model, default, limit)
    namespace = "mistral_roundtrip"
    source = f"""
import streamlit as st
from simulation_engine.llm import llm_config_panel_sim_engine as panel
if "restored" not in st.session_state:
    panel._restore_locked_descriptor({namespace!r}, {item!r})
    panel._unlock_llm({namespace!r})
    st.session_state["restored"] = True
panel.render_llm_config_panel_sim_engine("Role", namespace={namespace!r}, fixed_provider="openrouter",
    default_model="qwen/qwen3.8-27b", render_lock_control=False, show_concurrency=False)
"""
    with patch.object(panel, "_read_provider_config", return_value={"apikey": "test"}):
        app = AppTest.from_string(source).run()
        assert not app.exception
        effort_key = panel._reasoning_key(namespace, "openrouter", model)
        assert app.selectbox(key=effort_key).options == [effort.title() for effort in efforts]
        assert app.selectbox(key=effort_key).value == default
        assert app.session_state[panel._state_keys(namespace)["payload"]] == item
        app.run()
        assert not app.exception
        assert app.session_state[panel._state_keys(namespace)["payload"]] == item


def test_sim_role_can_switch_to_a_model_with_a_smaller_output_limit():
    source = f"""
from simulation_engine.llm import llm_config_panel_sim_engine as panel
panel.render_llm_config_panel_sim_engine("Role", namespace="role_limit_switch", fixed_provider="openrouter",
    default_model={MISTRAL_LARGE!r}, default_request_kwargs={{"max_tokens": 262144}},
    render_lock_control=False, show_concurrency=False)
"""
    with patch.object(panel, "_read_provider_config", return_value={"apikey": "test"}):
        app = AppTest.from_string(source).run()
        for model, expected in ((MISTRAL_SMALL, 4096), (MISTRAL_LARGE, 262144)):
            app.selectbox(key="model_selectbox_role_limit_switch").set_value(model).run()
            assert not app.exception
            item = app.session_state[panel._state_keys("role_limit_switch")["payload"]]
            assert item["request_kwargs"]["max_tokens"] == expected


if __name__ == "__main__":
    unittest.main()
