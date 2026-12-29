"""Cross-stack regression coverage for LLM catalogue additions."""

from __future__ import annotations

from pathlib import Path
import asyncio
import importlib
import inspect
from io import BytesIO
import json
import sys

import httpx
import pytest
import requests


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
for project_root in (
    WORKSPACE_ROOT,
    WORKSPACE_ROOT / "presim",
    WORKSPACE_ROOT / "sim",
):
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from pre_simulation.network_builder.llm import (  # noqa: E402
    llm_model_capabilities_network_engine as network_caps,
)
from pre_simulation.network_builder.llm import (  # noqa: E402
    llm_router_network_engine as network_router,
)
from pre_simulation.pathway_builder.llm import (  # noqa: E402
    llm_model_capabilities_memory_pathway as pathway_caps,
)
from pre_simulation.pathway_builder.llm import (  # noqa: E402
    llm_router_memory_pathway as pathway_router,
)
from pre_simulation.profile_builder.llm import (  # noqa: E402
    llm_model_capabilities_data_sampler as profile_caps,
)
from pre_simulation.profile_builder.llm import (  # noqa: E402
    llm_router_data_sampler as profile_router,
)
from reflection_engine.Reflection_engine_main.llm import (  # noqa: E402
    llm_model_capabilities_reflection as reflection_caps,
)
from reflection_engine.Reflection_engine_main.llm import (  # noqa: E402
    llm_router_reflection as reflection_router,
)
from simulation_engine.llm import llm_model_capabilities_sim_engine as sim_caps  # noqa: E402
from simulation_engine.llm import llm_router_sim_engine as sim_router  # noqa: E402


CAPABILITY_MODULES = (
    profile_caps,
    network_caps,
    pathway_caps,
    sim_caps,
)

PROVIDER_MODULES = (
    (
        profile_router.DataSamplerOpenAIProvider,
        profile_router.DataSamplerOllamaProvider,
        profile_router.DataSamplerOpenRouterProvider,
    ),
    (
        network_router.NetworkEngineOpenAIProvider,
        network_router.NetworkEngineOllamaProvider,
        network_router.NetworkEngineOpenRouterProvider,
    ),
    (
        pathway_router.MemoryPathwayOpenAIProvider,
        pathway_router.MemoryPathwayOllamaProvider,
        pathway_router.MemoryPathwayOpenRouterProvider,
    ),
    (
        sim_router.SimulationEngineOpenAIProvider,
        sim_router.SimulationEngineOllamaProvider,
        sim_router.SimulationEngineOpenRouterProvider,
    ),
)

ALL_HOSTED_FIELDS = (
    "temperature",
    "max_tokens",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "stop",
)

MODEL_PANEL_PATHS = (
    WORKSPACE_ROOT
    / "presim/pre_simulation/profile_builder/llm/llm_config_panel_data_sampler.py",
    WORKSPACE_ROOT
    / "presim/pre_simulation/network_builder/llm/llm_config_panel_network_engine.py",
    WORKSPACE_ROOT
    / "presim/pre_simulation/pathway_builder/llm/llm_config_panel.py",
    WORKSPACE_ROOT
    / "presim/pre_simulation/pathway_builder/llm/llm_config_panel_memory_pathway.py",
    WORKSPACE_ROOT / "sim/simulation_engine/llm/llm_config_panel_sim_engine.py",
    WORKSPACE_ROOT
    / "reflection_engine/Reflection_engine_main/llm/llm_config_panel_reflection.py",
)


@pytest.mark.parametrize("capabilities", CAPABILITY_MODULES)
def test_requested_models_and_reasoning_are_registered(capabilities) -> None:
    expected = {
        ("openai", "gpt-5.6-luna"): (
            ("off", "low", "medium", "high", "xhigh", "max"),
            "medium",
        ),
        ("openrouter", "openai/gpt-5.6-luna"): (
            ("off", "low", "medium", "high", "xhigh", "max"),
            "medium",
        ),
        ("openrouter", "z-ai/glm-5.3-flash"): (
            ("low", "high", "max"),
            "max",
        ),
        ("ollama", "glm-5.3-flash:cloud"): (
            ("low", "high", "max"),
            "max",
        ),
        ("ollama", "gemma4:cloud"): (("off", "on"), "on"),
        ("ollama", "gemma4:31b"): (("off", "on"), "on"),
        ("openrouter", "google/gemini-3.7-flash"): (
            ("low", "medium", "high"),
            "medium",
        ),
    }

    for (provider, model), (choices, default) in expected.items():
        assert model in capabilities.provider_models(provider)
        capability = capabilities.get_model_capability(provider, model)
        assert capability is not None and capability.selectable
        assert capability.reasoning.choices == choices
        assert capability.reasoning.default == default

    aliases = capabilities.model_aliases_by_provider()
    assert aliases["openai"]["gpt56luna"] == "gpt-5.6-luna"
    assert aliases["ollama"]["glm53flash"] == "glm-5.3-flash:cloud"
    assert aliases["openrouter"]["glm53flash"] == "z-ai/glm-5.3-flash"
    assert aliases["openrouter"]["gpt56luna"] == "openai/gpt-5.6-luna"
    assert aliases["openrouter"]["gemini37flash"] == "google/gemini-3.7-flash"


@pytest.mark.parametrize("capabilities", CAPABILITY_MODULES)
def test_model_specific_request_field_filters(capabilities) -> None:
    assert capabilities.request_fields_for_model(
        "openrouter", "z-ai/glm-5.3-flash", ALL_HOSTED_FIELDS
    ) == ALL_HOSTED_FIELDS
    assert capabilities.request_fields_for_model(
        "openrouter", "google/gemini-3.7-flash", ALL_HOSTED_FIELDS
    ) == ("temperature", "max_tokens", "top_p", "seed", "stop")
    assert capabilities.request_fields_for_model(
        "openrouter", "openai/gpt-5.6-luna", ALL_HOSTED_FIELDS
    ) == ("max_tokens", "seed")
    assert capabilities.request_fields_for_model(
        "openai", "gpt-5.6-luna", ALL_HOSTED_FIELDS
    ) == ("max_tokens", "seed")


def test_descriptor_validation_rejects_invalid_model_specific_fields() -> None:
    validator = sim_caps.validate_sim_engine_llm_descriptor
    luna = {
        "provider": "openai",
        "model": "gpt-5.6-luna",
        "timeout": 120,
        "request_kwargs": {
            "temperature": 0.7,
            "max_tokens": 4096,
            "reasoning_effort": "medium",
        },
        "concurrent_requests": 1,
        "api_key_status": "available",
    }
    with pytest.raises(ValueError, match="unsupported fields.*temperature"):
        validator(luna)

    glm = {
        **luna,
        "provider": "openrouter",
        "model": "z-ai/glm-5.3-flash",
        "request_kwargs": {"max_tokens": 4096, "reasoning_effort": "off"},
    }
    with pytest.raises(ValueError, match="reasoning_effort"):
        validator(glm)


@pytest.mark.parametrize(
    "openai_provider,ollama_provider,openrouter_provider",
    PROVIDER_MODULES,
)
def test_provider_payloads_translate_reasoning_and_filter_parameters(
    openai_provider,
    ollama_provider,
    openrouter_provider,
) -> None:
    luna = openai_provider("gpt-5.6-luna", {"apikey": "test-key"})
    luna_payload, _ = luna._payload(
        "prompt",
        request_kwargs={
            "temperature": 0.4,
            "max_tokens": 2048,
            "seed": 7,
            "stop": ["END"],
            "reasoning_effort": "off",
        },
    )
    assert luna_payload["reasoning_effort"] == "none"
    assert luna_payload["max_completion_tokens"] == 2048
    assert luna_payload["seed"] == 7
    assert "max_tokens" not in luna_payload
    assert "temperature" not in luna_payload
    assert "stop" not in luna_payload

    glm = ollama_provider("glm-5.3-flash:cloud", {"host": "localhost:11434"})
    glm_payload, _ = glm._payload(
        "prompt",
        request_kwargs={
            "temperature": 0.2,
            "max_tokens": 1024,
            "reasoning_effort": "high",
        },
    )
    assert glm_payload["think"] == "high"
    assert glm_payload["options"] == {"temperature": 0.2, "num_predict": 1024}

    gemini = openrouter_provider(
        "google/gemini-3.7-flash",
        {"apikey": "test-key"},
    )
    gemini_payload, _ = gemini._payload(
        "prompt",
        request_kwargs={
            "temperature": 0.3,
            "max_tokens": 4096,
            "top_p": 0.9,
            "presence_penalty": 0.5,
            "frequency_penalty": 0.5,
            "seed": 11,
            "stop": ["END"],
            "reasoning_effort": "medium",
        },
    )
    assert gemini_payload["reasoning"] == {"effort": "medium"}
    assert "presence_penalty" not in gemini_payload
    assert "frequency_penalty" not in gemini_payload
    for field in ("temperature", "max_tokens", "top_p", "seed", "stop"):
        assert field in gemini_payload


def test_reflection_reuses_the_updated_simulation_catalogue() -> None:
    assert reflection_caps.MODEL_CAPABILITIES is sim_caps.MODEL_CAPABILITIES
    assert reflection_caps.provider_model_map() == sim_caps.provider_model_map()
    assert reflection_caps.request_fields_for_model(
        "openrouter", "openai/gpt-5.6-luna", ALL_HOSTED_FIELDS
    ) == ("max_tokens", "seed")


@pytest.mark.parametrize("panel_path", MODEL_PANEL_PATHS)
def test_every_model_panel_applies_model_specific_request_fields(panel_path) -> None:
    source = panel_path.read_text(encoding="utf-8")
    assert "request_fields_for_model(" in source


OLLAMA_ADDITIONS = ("gemma4:cloud", "gemma4:31b", "glm-5.3-flash:cloud")
OLLAMA_PROVIDERS = tuple(row[1] for row in PROVIDER_MODULES) + (
    reflection_router.ReflectionOllamaProvider,
)
OLLAMA_ROUTERS = (
    profile_router.DataSamplerLLMRouter,
    network_router.NetworkEngineLLMRouter,
    pathway_router.MemoryPathwayLLMRouter,
    sim_router.SimulationEngineLLMRouter,
    reflection_router.ReflectionLLMRouter,
)


@pytest.mark.parametrize("capabilities", CAPABILITY_MODULES + (reflection_caps,))
def test_ollama_additions_are_adjacent_and_keep_prompt_json(capabilities):
    models = capabilities.provider_models("ollama")
    start = models.index("gemma4:cloud")
    assert tuple(models[start:start + 3]) == OLLAMA_ADDITIONS
    assert "glm-5.3-flash:latest" not in models
    for model in OLLAMA_ADDITIONS:
        assert models.count(model) == 1
        assert capabilities.get_model_capability("ollama", model).structured_output_mode == "prompt_json"
        assert capabilities.request_fields_for_model("ollama", model, ALL_HOSTED_FIELDS) == (
            "temperature", "max_tokens", "top_p", "seed",
        )


@pytest.mark.parametrize("router_class", OLLAMA_ROUTERS)
def test_gemma_aliases_preserve_cloud_and_local_tags(router_class, tmp_path):
    router = router_class(config_dir=tmp_path)
    for alias, model in (("gemma4cloud", "gemma4:cloud"), ("gemma431b", "gemma4:31b")):
        assert router._canonical_model("ollama", alias) == model
        assert router._canonical_model("ollama", model) == model
    assert router._canonical_model("ollama", "glm53flash") == "glm-5.3-flash:cloud"


@pytest.mark.parametrize("provider_class", OLLAMA_PROVIDERS)
@pytest.mark.parametrize("model", OLLAMA_ADDITIONS)
def test_ollama_addition_payloads_and_reasoning(provider_class, model):
    client = provider_class(model, {"host": "localhost:11434"})
    choices = {"off": False, "on": True} if model.startswith("gemma4:") else {
        "low": "low", "high": "high", "max": "max",
    }
    default = True if model.startswith("gemma4:") else "max"
    assert client._payload("prompt")[0]["think"] == default
    for effort, native in choices.items():
        options = {"temperature": 0.3, "max_tokens": 512, "top_p": 0.9,
                   "seed": 7, "reasoning_effort": effort, "timeout": 45}
        payload, timeout = client._payload("prompt", system_message="system", request_kwargs=options)
        assert client.url == "http://localhost:11434/api/generate"
        assert payload == {
            "model": model, "prompt": "prompt", "system": "system", "stream": False,
            "think": native,
            "options": {"temperature": 0.3, "num_predict": 512, "top_p": 0.9, "seed": 7},
        }
        assert timeout == 45
        assert options["reasoning_effort"] == effort and options["timeout"] == 45
    invalid = ("low", "max") if model.startswith("gemma4:") else ("off", "on", "medium")
    for effort in invalid:
        with pytest.raises(ValueError, match="reasoning_effort"):
            client._payload("prompt", request_kwargs={"reasoning_effort": effort})


@pytest.mark.parametrize("validator", (
    sim_caps.validate_sim_engine_llm_descriptor,
    reflection_caps.validate_reflection_llm_descriptor,
))
@pytest.mark.parametrize("model", OLLAMA_ADDITIONS)
def test_ollama_addition_descriptors(validator, model):
    descriptor = {
        "provider": "ollama", "model": model, "timeout": 120,
        "concurrent_requests": 1, "api_key_status": "available",
        "request_kwargs": {"temperature": 0.3, "max_tokens": 512, "top_p": 0.9,
                           "seed": 7, "reasoning_effort": "on" if model.startswith("gemma4:") else "low"},
    }
    assert validator(descriptor) == descriptor
    descriptor["request_kwargs"]["reasoning_effort"] = "medium"
    with pytest.raises(ValueError, match="reasoning_effort"):
        validator(descriptor)


@pytest.mark.parametrize("panel_name", (
    "pre_simulation.profile_builder.llm.llm_config_panel_data_sampler",
    "pre_simulation.network_builder.llm.llm_config_panel_network_engine",
    "pre_simulation.pathway_builder.llm.llm_config_panel",
    "pre_simulation.pathway_builder.llm.llm_config_panel_memory_pathway",
    "simulation_engine.llm.llm_config_panel_sim_engine",
    "reflection_engine.Reflection_engine_main.llm.llm_config_panel_reflection",
))
def test_ollama_addition_panel_parameters(panel_name):
    panel = importlib.import_module(panel_name)
    models = panel.PROVIDER_MODELS["ollama"]
    start = models.index("gemma4:cloud")
    assert tuple(models[start:start + 3]) == OLLAMA_ADDITIONS
    for model in OLLAMA_ADDITIONS:
        if hasattr(panel, "_get_ollama_params_for_model"):
            fields = panel._get_ollama_params_for_model(model)
        elif hasattr(panel, "OLLAMA_OPTION_MAP"):
            fields = [source for source, native in panel.OLLAMA_OPTION_MAP.items()
                      if native in panel.OLLAMA_MODEL_ALLOWLIST[model]]
        else:
            fields = panel.OLLAMA_PARAMS
        assert set(fields) == {
            "temperature", "max_tokens", "top_p", "seed",
        }


# Exercise each provider's real HTTP serialization and response decoder, with
# an in-memory transport. Only include asynchronous/streaming modes it exposes.
OLLAMA_TRANSPORT_CASES = tuple(
    (provider_class, asynchronous, streaming)
    for provider_class in OLLAMA_PROVIDERS
    for asynchronous in (False, True)
    if not asynchronous or hasattr(provider_class, "async_generate")
    for streaming in (False, True)
    if not streaming or "on_text_delta" in inspect.signature(provider_class.generate).parameters
)


def capture_http_requests(monkeypatch, body):
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs["json"]))
        response = requests.Response()
        response.status_code = 200
        response._content = body
        response.raw = BytesIO(body)
        response.encoding = "utf-8"
        return response

    def handler(request):
        calls.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, content=body)

    original_client = httpx.AsyncClient
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original_client(
        **kwargs, transport=httpx.MockTransport(handler)))
    return calls


@pytest.mark.parametrize("provider_class,asynchronous,streaming", OLLAMA_TRANSPORT_CASES)
@pytest.mark.parametrize("model", OLLAMA_ADDITIONS)
def test_ollama_addition_transports(monkeypatch, provider_class, asynchronous, streaming, model):
    final = '{"answer":"café 🌏"}'
    body = (
        "\n".join(json.dumps(chunk, ensure_ascii=False) for chunk in (
            {"thinking": "private reasoning", "response": "", "done": False},
            {"response": final[:12], "done": False},
            {"response": final[12:], "done": False},
            {"response": "", "done": True},
        )) + "\n"
        if streaming else json.dumps({"response": final, "thinking": "private reasoning", "done": True})
    ).encode("utf-8")
    calls = capture_http_requests(monkeypatch, body)
    client = provider_class(model, {"host": "localhost:11434"})
    deltas = []
    kwargs = {"request_kwargs": {"max_tokens": 512}}
    if streaming:
        kwargs["on_text_delta"] = deltas.append
    result = asyncio.run(client.async_generate("synthetic prompt", **kwargs)) if asynchronous else client.generate(
        "synthetic prompt", **kwargs)
    assert result == final
    if streaming:
        assert "".join(deltas) == final
    assert len(calls) == 1
    url, payload = calls[0]
    assert url == "http://localhost:11434/api/generate"
    assert payload["model"] == model
    assert payload["options"] == {"num_predict": 512}
    assert payload["stream"] is streaming
    assert "format" not in payload


MISTRAL_PROVIDERS = tuple(row[2] for row in PROVIDER_MODULES) + (
    reflection_router.ReflectionOpenRouterProvider,
)
MISTRAL_TRANSPORT_CASES = [
    (provider, asynchronous, streaming)
    for provider in MISTRAL_PROVIDERS
    for asynchronous in (False, True)
    for streaming in (False, True)
    if not streaming or "on_text_delta" in inspect.signature(provider.generate).parameters
]


@pytest.mark.parametrize("provider_class,asynchronous,streaming", MISTRAL_TRANSPORT_CASES)
@pytest.mark.parametrize("model,effort", [
    ("mistralai/mistral-large-4-0", "high"),
    ("mistralai/mistral-small-2603", "none"),
])
@pytest.mark.parametrize("output", ["text", "json", "tool"])
def test_mistral_transports(monkeypatch, provider_class, asynchronous, streaming, model, effort, output):
    final = "blue" if output == "text" else '{"answer":"blue"}'
    options = {"max_tokens": 256}
    message = {"content": final}
    finish = "stop"
    if output == "json":
        options["response_format"] = {"type": "json_object"}
    if output == "tool":
        function = {"name": "record_answer", "parameters": {"type": "object"}}
        options["tools"] = [{"type": "function", "function": function}]
        options["tool_choice"] = {"type": "function", "function": {"name": function["name"]}}
        message = {"tool_calls": [{"id": "call_1", "type": "function",
                                   "function": {"name": function["name"], "arguments": final}}]}
        finish = "tool_calls"

    if streaming:
        events = [
            {"choices": [{"delta": {"reasoning": "internal"}}]},
            {"choices": [{"delta": message, "finish_reason": finish}]},
        ]
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    else:
        body = json.dumps({"choices": [{"message": {**message, "reasoning": "internal"},
                                        "finish_reason": finish}]})
    calls = capture_http_requests(monkeypatch, body.encode())
    client = provider_class(model, {"apikey": "test-key"})
    deltas = []
    kwargs = {"request_kwargs": options}
    if streaming:
        kwargs["on_text_delta"] = deltas.append
    if asynchronous:
        answer = asyncio.run(client.async_generate("Give an answer.", **kwargs))
    else:
        answer = client.generate("Give an answer.", **kwargs)

    assert answer == final
    if streaming:
        assert "".join(deltas) == final
    [(url, payload)] = calls
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert payload["model"] == model
    assert payload["reasoning"] == {"effort": effort}
    assert "reasoning_effort" not in payload
    assert payload.get("stream", False) is streaming
    assert payload["max_tokens"] == options["max_tokens"]
    for field in ("response_format", "tools", "tool_choice"):
        assert payload.get(field) == options.get(field)


@pytest.mark.parametrize("catalogue", (*CAPABILITY_MODULES, reflection_caps))
def test_gemini_38_flash_catalogue(catalogue):
    model = "google/gemini-3.8-flash"
    capability = catalogue.get_model_capability("openrouter", model)
    assert model in catalogue.provider_models("openrouter")
    assert catalogue.model_aliases_by_provider()["openrouter"]["gemini38flash"] == model
    assert capability.reasoning.choices == ("low", "medium", "high")
    assert capability.reasoning.default == "medium"
    assert capability.max_output_tokens == 65536
    assert capability.request_fields == {"max_tokens", "seed"}


@pytest.mark.parametrize("adapter", [
    *(providers[2] for providers in PROVIDER_MODULES), reflection_router.ReflectionOpenRouterProvider,
])
def test_gemini_38_flash_payloads(adapter):
    model = "google/gemini-3.8-flash"
    provider = adapter(model, {"apikey": "offline"})
    schema = {"type": "json_schema", "json_schema": {"name": "citizen", "strict": True,
              "schema": {"type": "object", "properties": {"choice": {"type": "string"}},
                         "required": ["choice"], "additionalProperties": False}}}
    for effort, transport in [(None, {}), ("low", {}), ("medium", {"response_format": schema}),
                              ("high", {"tools": [{"type": "function", "function": {"name": "report"}}]})]:
        options = {"max_tokens": 65536, "seed": 7, **transport}
        if effort:
            options["reasoning_effort"] = effort
        body, _ = provider._payload("Choose a weekday plan.", request_kwargs=options)
        assert body["model"] == model and body["reasoning"] == {"effort": effort or "medium"}
        assert body["provider"]["require_parameters"] is True
        assert body["max_tokens"] == 65536 and body["seed"] == 7
        assert all(body[key] == value for key, value in transport.items())
        assert not {"temperature", "top_p", "top_k", "stop", "reasoning_effort",
                    "frequency_penalty", "presence_penalty"} & body.keys()

    for bad in ({"max_tokens": 65537}, {"reasoning_max_tokens": 100},
                {"reasoning": {"max_tokens": 100}}, {"reasoning": {"enabled": False}},
                {"temperature": 0.7}, {"top_p": 0.95}, {"stop": ["END"]},
                *({"reasoning_effort": mode} for mode in ("off", "minimal", "xhigh"))):
        with pytest.raises((TypeError, ValueError)):
            provider._payload("Choose.", request_kwargs=bad)


@pytest.mark.parametrize("catalogue", (profile_caps, network_caps, pathway_caps))
def test_gemini_builder_switch_clamps_task_default_and_rejects_bad_import(catalogue):
    controls = importlib.import_module(catalogue.__package__ + ".qwen38_controls")
    model = "google/gemini-3.8-flash"
    state = {}
    _, prefix, _ = controls.initialize_model_specific_state(
        state, "openrouter", model, "test",
        restored_descriptor={"provider": "openrouter", "model": "z-ai/glm-5.3-flash"},
        default_request_kwargs={"max_tokens": 90000, "temperature": 0.7, "top_p": 0.95},
    )
    assert state[prefix + "_max_tokens"] == 65536
    assert not any(key.startswith(prefix) and key.endswith(("_temperature", "_top_p")) for key in state)
    for invalid in ({"temperature": 0.7}, {"max_tokens": 65537}):
        with pytest.raises(ValueError):
            controls.initialize_model_specific_state(
                {}, "openrouter", model, "test", restored_descriptor={
                    "provider": "openrouter", "model": model,
                    "request_kwargs": {"reasoning_effort": "medium", **invalid},
                },
            )


@pytest.mark.parametrize("structured", [False, True])
def test_gemini_citizen_response_through_offline_transport(monkeypatch, structured):
    answer = '{"choice":"STAY_HOME"}' if structured else "I will stay home."
    reply = {"choices": [{"message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]}
    calls = capture_http_requests(monkeypatch, json.dumps(reply).encode())
    model = "google/gemini-3.8-flash"
    client = sim_router.SimulationEngineOpenRouterProvider(model, {"apikey": "offline"})
    settings = {"max_tokens": 65536, "reasoning_effort": "medium"}
    if structured:
        settings["response_format"] = {"type": "json_object"}
    result = client.generate("Would you go shopping?", request_kwargs=settings)
    assert result == answer
    assert len(calls) == 1
    _, sent = calls[0]
    assert sent["model"] == model and sent["reasoning"] == {"effort": "medium"}
    assert ("response_format" in sent) == structured
