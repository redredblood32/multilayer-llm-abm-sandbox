"""Qwen3.8 provider contracts across the five production routing stacks.

Provider metadata sources
https://openrouter.ai/api/v1/models
https://huggingface.co/Qwen/Qwen3.8-27B
https://docs.qwencloud.com/developer-guides/getting-started/latest-model
https://docs.ollama.com/capabilities/thinking
"""

from __future__ import annotations

from copy import deepcopy
import importlib
import json

import pytest
import requests


STACKS = (
    ("profile", "pre_simulation.profile_builder.llm", "data_sampler", "DataSampler"),
    ("pathway", "pre_simulation.pathway_builder.llm", "memory_pathway", "MemoryPathway"),
    ("network", "pre_simulation.network_builder.llm", "network_engine", "NetworkEngine"),
    ("simulation", "simulation_engine.llm", "sim_engine", "SimulationEngine"),
    ("reflection", "reflection_engine.Reflection_engine_main.llm", "reflection", "Reflection"),
)
MODEL_27B = "qwen/qwen3.8-27b"
MODEL_FLASH = "qwen/qwen3.8-flash"
MODEL_OLLAMA = "qwen3.8:27b"


@pytest.fixture(params=STACKS, ids=[item[0] for item in STACKS])
def stack(request):
    name, package, suffix, prefix = request.param
    caps = importlib.import_module(f"{package}.llm_model_capabilities_{suffix}")
    router = importlib.import_module(f"{package}.llm_router_{suffix}")
    return name, caps, getattr(router, f"{prefix}OpenRouterProvider"), getattr(router, f"{prefix}OllamaProvider")


def test_selectable_models_and_provider_specific_reasoning(stack):
    _, caps, _, _ = stack
    for provider, model in (("openrouter", MODEL_27B), ("openrouter", MODEL_FLASH), ("ollama", MODEL_OLLAMA)):
        assert model in caps.provider_models(provider)
        capability = caps.get_model_capability(provider, model)
        assert capability.structured_output_mode == "prompt_json"
        if model == MODEL_FLASH:
            assert capability.reasoning.choices == ("off", "on")
            assert capability.reasoning.default == "on"
            assert caps.reasoning_budget_supported(provider, model)
        else:
            assert capability.reasoning.choices == ("off", "low", "medium", "xhigh")
            assert capability.reasoning.default == "xhigh"
            assert not caps.reasoning_budget_supported(provider, model)


def test_ollama_metadata_does_not_treat_numeric_zero_as_boolean_false(stack):
    _, caps, _, _ = stack
    metadata = {"thinking": {"values": [False, "low", "medium", "xhigh"], "default": 0}}
    with pytest.raises(ValueError, match="thinking.default"):
        caps.validate_ollama_thinking_metadata(MODEL_OLLAMA, metadata)


@pytest.mark.parametrize("provider,model", [("openrouter", MODEL_27B), ("ollama", MODEL_OLLAMA)])
def test_27b_guide_presets_match_across_stacks(stack, provider, model):
    _, caps, _, _ = stack
    expected = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
    assert caps.generation_defaults_for_model(provider, model, "xhigh") == expected
    assert caps.generation_defaults_for_model(provider, model, "off") == {**expected, "temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}


@pytest.mark.parametrize("effort,native", [("off", "none"), ("low", "low"), ("medium", "medium"), ("xhigh", "xhigh")])
def test_openrouter_27b_payload_preserves_supported_controls(stack, effort, native):
    _, caps, provider_class, _ = stack
    provider = provider_class(MODEL_27B, {"apikey": "fixture-key"})
    options = {
        **caps.generation_defaults_for_model("openrouter", MODEL_27B, effort),
        "reasoning_effort": effort,
        "max_tokens": 2048,
        "provider": {"order": ["DeepInfra"], "allow_fallbacks": True, "require_parameters": False},
    }
    original = deepcopy(options)
    payload, _ = provider._payload("Return a short answer", request_kwargs=options)
    assert options == original
    assert payload["reasoning"] == {"effort": native}
    assert payload["provider"] == {**options["provider"], "require_parameters": True}
    for field in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty", "max_tokens"):
        assert payload[field] == options[field]
    assert "reasoning_effort" not in payload
    assert "response_format" not in payload and "tools" not in payload


@pytest.mark.parametrize("enabled", [False, True])
def test_flash_uses_toggle_and_optional_native_budget(stack, enabled):
    _, _, provider_class, _ = stack
    provider = provider_class(MODEL_FLASH, {"apikey": "fixture-key"})
    options = {"temperature": 0.6, "max_tokens": 4096, "reasoning_effort": "on" if enabled else "off", "reasoning_max_tokens": 1024}
    payload, _ = provider._payload("Return a short answer", request_kwargs=options)
    expected = {"enabled": enabled}
    if enabled:
        expected["max_tokens"] = 1024
    assert payload["reasoning"] == expected
    assert "reasoning_max_tokens" not in payload
    assert "reasoning_effort" not in payload
    assert payload["provider"]["require_parameters"] is True
    assert "min_p" not in payload and "repetition_penalty" not in payload
    assert "response_format" not in payload and "tools" not in payload
    payload, _ = provider._payload("Default budget", request_kwargs={"reasoning_effort": "on"})
    assert payload["reasoning"] == {"enabled": True}


def test_flash_budget_has_its_own_documented_limit(stack):
    _, caps, provider_class, _ = stack
    options = {"reasoning_effort": "on", "reasoning_max_tokens": 200000, "max_tokens": 10000}
    caps.validate_model_request_kwargs("openrouter", MODEL_FLASH, options)
    payload, _ = provider_class(MODEL_FLASH, {"apikey": "fixture-key"})._payload("p", request_kwargs=options)
    assert payload["reasoning"]["max_tokens"] == 200000
    assert payload["max_tokens"] == 10000
    with pytest.raises((TypeError, ValueError)):
        caps.validate_model_request_kwargs("openrouter", MODEL_FLASH, {**options, "reasoning_max_tokens": 262145})


@pytest.mark.parametrize("provider,model", [("openrouter", MODEL_27B), ("openrouter", MODEL_FLASH), ("ollama", MODEL_OLLAMA)])
def test_sparse_explicit_settings_do_not_acquire_sampling_presets_at_dispatch(stack, provider, model):
    _, _, hosted, local = stack
    client = local(model, {}) if provider == "ollama" else hosted(model, {"apikey": "fixture-key"})
    options = {"reasoning_effort": "off", "max_tokens": 1000}
    payload, _ = client._payload("A saved sparse descriptor", request_kwargs=options)
    sampling = payload["options"] if provider == "ollama" else payload
    assert not set(("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "repeat_penalty")) & sampling.keys()


@pytest.mark.parametrize("effort,native", [("off", False), ("low", "low"), ("medium", "medium"), ("xhigh", "xhigh")])
def test_ollama_uses_exact_model_levels_and_native_options(stack, effort, native):
    _, caps, _, provider_class = stack
    provider = provider_class(MODEL_OLLAMA, {"host": "http://localhost:11434"})
    options = {**caps.generation_defaults_for_model("ollama", MODEL_OLLAMA, effort), "reasoning_effort": effort, "max_tokens": 2048}
    original = deepcopy(options)
    payload, _ = provider._payload("Plain text is permitted", request_kwargs=options)
    assert options == original
    assert payload["think"] == native
    assert payload["options"]["num_predict"] == 2048
    assert payload["options"]["repeat_penalty"] == 1.0
    assert payload["options"]["top_k"] == 20
    assert payload["options"]["presence_penalty"] == options["presence_penalty"]
    assert "max_tokens" not in payload["options"]
    assert "repetition_penalty" not in payload["options"]
    assert "format" not in payload and "reasoning" not in payload


@pytest.mark.parametrize("provider,model,options", [
    ("openrouter", MODEL_27B, {"reasoning_effort": "high"}),
    ("ollama", MODEL_OLLAMA, {"reasoning_effort": "max"}),
    ("openrouter", MODEL_FLASH, {"reasoning_effort": "xhigh"}),
    ("openrouter", MODEL_FLASH, {"reasoning_effort": "on", "temperature": 0.1}),
    ("openrouter", MODEL_FLASH, {"min_p": 0.1}),
    ("openrouter", MODEL_27B, {"reasoning_max_tokens": 1024}),
    ("openrouter", MODEL_FLASH, {"reasoning_max_tokens": True}),
    ("openrouter", MODEL_FLASH, {"reasoning_max_tokens": -1}),
    ("openrouter", MODEL_FLASH, {"max_tokens": 131073}),
    ("ollama", MODEL_OLLAMA, {"top_k": 1.5}),
    ("openrouter", MODEL_27B, {"repetition_penalty": 0.0}),
    ("openrouter", MODEL_27B, {"temperature": float("nan")}),
])
def test_invalid_explicit_controls_fail_before_dispatch(stack, provider, model, options):
    _, caps, _, _ = stack
    with pytest.raises((TypeError, ValueError)):
        caps.validate_model_request_kwargs(provider, model, options)


@pytest.mark.parametrize("model", [MODEL_27B, MODEL_FLASH])
@pytest.mark.parametrize("content", ["A plain-text answer.", '{"ok":true}'])
def test_final_text_and_task_json_are_preserved_without_reasoning_leaks(stack, monkeypatch, model, content):
    _, _, provider_class, _ = stack
    body = {"choices": [{"message": {"content": content, "reasoning": "Separate provider reasoning"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 10}}
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(body).encode()
    response.headers["Content-Type"] = "application/json"
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: response)
    provider = provider_class(model, {"apikey": "fixture-key"})
    result = provider.generate("Return an answer", request_kwargs={"reasoning_effort": "low" if model == MODEL_27B else "on"})
    assert result == content
    assert "Separate provider reasoning" not in result
