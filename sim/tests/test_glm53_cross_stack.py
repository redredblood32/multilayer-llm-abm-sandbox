"""GLM-5.3 contracts across all five production stacks, excluding designer chat.

Provider metadata sources
https://openrouter.ai/api/v1/models
https://openrouter.ai/api/v1/models/z-ai/glm-5.3/endpoints
https://docs.z.ai/guides/capabilities/thinking
"""
from __future__ import annotations

from copy import deepcopy
import importlib
import json

import pytest
import requests


MODEL = "z-ai/glm-5.3"
STACKS = (
    ("profile", "pre_simulation.profile_builder.llm", "data_sampler", "DataSampler"),
    ("pathway", "pre_simulation.pathway_builder.llm", "memory_pathway", "MemoryPathway"),
    ("network", "pre_simulation.network_builder.llm", "network_engine", "NetworkEngine"),
    ("simulation", "simulation_engine.llm", "sim_engine", "SimulationEngine"),
    ("reflection", "reflection_engine.Reflection_engine_main.llm", "reflection", "Reflection"),
)


@pytest.fixture(params=STACKS, ids=[item[0] for item in STACKS])
def stack(request):
    name, package, suffix, prefix = request.param
    caps = importlib.import_module(f"{package}.llm_model_capabilities_{suffix}")
    routers = importlib.import_module(f"{package}.llm_router_{suffix}")
    return name, caps, getattr(routers, f"{prefix}OpenRouterProvider"), getattr(routers, f"{prefix}LLMRouter")


def test_catalog_mandatory_reasoning_and_sampling_defaults(stack):
    _, caps, _, _ = stack
    assert MODEL in caps.provider_models("openrouter")
    assert MODEL not in caps.provider_models("ollama")
    capability = caps.get_model_capability("openrouter", MODEL)
    assert capability.reasoning_mandatory is True
    assert capability.reasoning.choices == ("low", "high", "max")
    assert capability.reasoning.default == "max"
    assert capability.structured_output_mode == "prompt_json"
    assert caps.uses_model_specific_controls("openrouter", MODEL)
    assert not caps.is_qwen38_model("openrouter", MODEL)
    assert not caps.reasoning_budget_supported("openrouter", MODEL)
    assert caps.generation_defaults_for_model("openrouter", MODEL, "max") == {"temperature": 1.0, "top_p": 0.95}
    assert caps.parameter_bounds_for_model("openrouter", MODEL)["max_tokens"][1] == 262144


@pytest.mark.parametrize("alias", [MODEL, "glm53", "glm5.3", "zaiglm53"])
def test_router_resolves_each_requested_alias(stack, tmp_path, alias):
    _, _, _, router_class = stack
    (tmp_path / "openrouter.json").write_text(json.dumps({"apikey": "fixture-key"}))
    provider = router_class(config_dir=tmp_path).bind_provider("openrouter", alias)
    assert provider.model == MODEL


@pytest.mark.parametrize("effort", ["low", "high", "max"])
def test_native_payload_maps_effort_and_preserves_endpoint_preferences(stack, effort):
    _, _, provider_class, _ = stack
    options = {"reasoning_effort": effort, "temperature": 1.0, "top_p": .95,
               "max_tokens": 4096, "top_k": 20, "min_p": .05, "repetition_penalty": 1.1,
               "provider": {"order": ["DeepInfra"], "allow_fallbacks": True, "require_parameters": False}}
    before = deepcopy(options)
    payload, _ = provider_class(MODEL, {"apikey": "fixture-key"})._payload("p", request_kwargs=options)
    assert options == before
    assert payload["reasoning"] == {"effort": effort}
    assert payload["provider"] == {**options["provider"], "require_parameters": True}
    for key in ("temperature", "top_p", "max_tokens", "top_k", "min_p", "repetition_penalty"):
        assert payload[key] == options[key]
    assert "reasoning_effort" not in payload
    assert "reasoning_max_tokens" not in payload
    assert "response_format" not in payload and "tools" not in payload


def test_sparse_requests_keep_sampling_omitted_and_default_reasoning_to_max(stack):
    _, _, provider_class, _ = stack
    payload, _ = provider_class(MODEL, {"apikey": "fixture-key"})._payload("p", request_kwargs={"max_tokens": 1000})
    assert payload["reasoning"] == {"effort": "max"}
    assert not {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"} & payload.keys()


@pytest.mark.parametrize("options", [
    {"reasoning_effort": "off"}, {"reasoning_effort": "none"},
    {"reasoning_effort": "medium"}, {"reasoning_effort": "xhigh"},
    {"reasoning_effort": "on"}, {"reasoning_effort": False},
    {"reasoning_max_tokens": 1000}, {"max_tokens": 262145},
    {"max_tokens": 0}, {"temperature": 3}, {"temperature": float("nan")},
    {"top_p": 2}, {"top_k": 1.5}, {"min_p": -.1},
    {"repetition_penalty": 0}, {"seed": True},
])
def test_invalid_canonical_settings_are_rejected(stack, options):
    _, caps, provider_class, _ = stack
    with pytest.raises((TypeError, ValueError)):
        caps.validate_model_request_kwargs("openrouter", MODEL, options)
    with pytest.raises((TypeError, ValueError)):
        provider_class(MODEL, {"apikey": "fixture-key"})._payload("p", request_kwargs=options)


@pytest.mark.parametrize("reasoning", [
    {"enabled": False}, {"effort": "none"}, {"effort": "off"},
    {"effort": "medium"}, {"effort": "xhigh"}, {"max_tokens": 1000},
    {"effort": "max", "enabled": False}, {"enabled": 0},
])
def test_native_reasoning_cannot_disable_or_allocate_a_token_budget(stack, reasoning):
    _, _, provider_class, _ = stack
    with pytest.raises((TypeError, ValueError)):
        provider_class(MODEL, {"apikey": "fixture-key"})._payload("p", request_kwargs={"reasoning": reasoning})


def test_reasoning_exclusion_is_output_filtering_and_preserves_effort(stack):
    _, _, provider_class, _ = stack
    payload, _ = provider_class(MODEL, {"apikey": "fixture-key"})._payload(
        "p", request_kwargs={"reasoning_effort": "high", "reasoning": {"exclude": True}})
    assert payload["reasoning"] == {"effort": "high", "exclude": True}


@pytest.mark.parametrize("content", ["A plain-text answer.", '{"ok":true}'])
def test_plain_text_and_json_keep_reasoning_separate(stack, monkeypatch, content):
    _, _, provider_class, _ = stack
    body = {"choices": [{"message": {"content": content, "reasoning": "Separate reasoning"}, "finish_reason": "stop"}]}
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(body).encode()
    response.headers["Content-Type"] = "application/json"
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: response)
    result = provider_class(MODEL, {"apikey": "fixture-key"}).generate("p", request_kwargs={"reasoning_effort": "low"})
    assert result == content
    assert "Separate reasoning" not in result
