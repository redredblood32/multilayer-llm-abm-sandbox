"""Simulation-owned LLM model capabilities and provider-neutral controls."""

from __future__ import annotations

from dataclasses import dataclass
import copy
import json
from typing import Any

from simulation_engine import gemini_openrouter
from simulation_engine.mistral_openrouter import (
    MISTRAL_DEFAULT_EFFORT,
    MISTRAL_EFFORTS,
    MISTRAL_GENERATION_FIELDS,
    MISTRAL_LARGE_4,
    MISTRAL_OUTPUT_LIMITS,
    MISTRAL_SMALL_4,
)


SIM_ENGINE_LLM_SCHEMA_VERSION = "simulation_engine_llm_configuration.v2"
LEGACY_SIM_ENGINE_LLM_SCHEMA_VERSION = "simulation_engine_llm_configuration.v1"
SIM_ENGINE_AGENT_LLM_ROLES = (
    "task_planner",
    "decomposition",
    "responder",
    "summary",
    "tool_planner",
    "tool_execution",
)
SIM_ENGINE_GENERATOR_LLM_ROLES = (
    "planner",
    "responder",
    "tool",
)
MAX_REQUEST_TOKENS = 262144
DESCRIPTOR_FIELDS = {
    "provider",
    "model",
    "timeout",
    "request_kwargs",
    "concurrent_requests",
    "api_key_status",
}
COMMON_REQUEST_FIELDS = {
    "temperature",
    "max_tokens",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "stop",
    "reasoning_effort",
}
OLLAMA_REQUEST_FIELDS = {
    "temperature",
    "max_tokens",
    "top_p",
    "seed",
    "reasoning_effort",
}
GENERATION_REQUEST_FIELDS = frozenset(
    {
        "temperature",
        "max_tokens",
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "seed",
        "stop",
        "top_k",
        "min_p",
        "repetition_penalty",
    }
)


@dataclass(frozen=True)
class ReasoningCapability:
    choices: tuple[str, ...]
    default: str
    mode: str
    native_values: tuple[tuple[str, Any], ...]

    def __post_init__(self) -> None:
        if not self.choices:
            raise ValueError("Reasoning choices cannot be empty")
        if self.default not in self.choices:
            raise ValueError("Reasoning default must be one of the choices")
        if tuple(key for key, _value in self.native_values) != self.choices:
            raise ValueError(
                "Reasoning native values must match choices in the same order"
            )
        if self.mode not in {"toggle", "effort"}:
            raise ValueError(f"Unsupported reasoning mode: {self.mode}")

    def native_value(self, selection: str) -> Any:
        normalized = str(selection or "").strip().lower()
        for choice, value in self.native_values:
            if choice == normalized:
                return value
        raise ValueError(
            f"Unsupported reasoning effort {normalized!r}; expected one of: "
            + ", ".join(self.choices)
        )


@dataclass(frozen=True)
class ModelCapability:
    provider: str
    model: str
    aliases: tuple[str, ...] = ()
    reasoning: ReasoningCapability | None = None
    request_fields: frozenset[str] | None = None
    structured_output_mode: str = "prompt_json"
    selectable: bool = True
    generation_defaults: tuple[tuple[str, Any], ...] = ()
    nonthinking_defaults: tuple[tuple[str, Any], ...] = ()
    parameter_bounds: tuple[tuple[str, tuple[float, float]], ...] = ()
    reasoning_budget: bool = False
    max_output_tokens: int | None = None
    reasoning_mandatory: bool = False

    def __post_init__(self) -> None:
        if self.structured_output_mode not in {
            "prompt_json",
            "json_object",
            "forced_tool",
        }:
            raise ValueError(
                f"Unsupported structured output mode: {self.structured_output_mode}"
            )
        if self.request_fields is not None:
            unsupported = self.request_fields - GENERATION_REQUEST_FIELDS
            if unsupported:
                raise ValueError(
                    f"Unsupported model request fields: {sorted(unsupported)}"
                )


TOGGLE_ON = ReasoningCapability(
    choices=("off", "on"),
    default="on",
    mode="toggle",
    native_values=(("off", False), ("on", True)),
)

GPT_OSS_EFFORT = ReasoningCapability(
    choices=("low", "medium", "high"),
    default="medium",
    mode="effort",
    native_values=(("low", "low"), ("medium", "medium"), ("high", "high")),
)

OPENAI_GPT_52_EFFORT = ReasoningCapability(
    choices=("off", "low", "medium", "high", "xhigh"),
    default="off",
    mode="effort",
    native_values=(
        ("off", "none"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
    ),
)

GPT_56_LUNA_EFFORT = ReasoningCapability(
    choices=("off", "low", "medium", "high", "xhigh", "max"),
    default="medium",
    mode="effort",
    native_values=(
        ("off", "none"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),
    ),
)

GLM_53_FLASH_REASONING = ReasoningCapability(
    choices=("low", "high", "max"),
    default="max",
    mode="effort",
    native_values=(("low", "low"), ("high", "high"), ("max", "max")),
)

GEMINI_FLASH_REASONING = ReasoningCapability(
    choices=("low", "medium", "high"),
    default="medium",
    mode="effort",
    native_values=(("low", "low"), ("medium", "medium"), ("high", "high")),
)

FULL_HOSTED_REQUEST_FIELDS = GENERATION_REQUEST_FIELDS - {"top_k", "min_p", "repetition_penalty"}
OLLAMA_STANDARD_REQUEST_FIELDS = frozenset(
    {"temperature", "max_tokens", "top_p", "seed"}
)
LUNA_REQUEST_FIELDS = frozenset({"max_tokens", "seed"})
GEMINI_37_FLASH_REQUEST_FIELDS = frozenset(
    {"temperature", "max_tokens", "top_p", "seed", "stop"}
)

OPENROUTER_GLM_51_REASONING = ReasoningCapability(
    choices=("off", "on"),
    default="off",
    mode="effort",
    native_values=(("off", "none"), ("on", "high")),
)

OPENROUTER_GLM_52_REASONING = ReasoningCapability(
    choices=("high", "xhigh"),
    default="high",
    mode="effort",
    native_values=(("high", "high"), ("xhigh", "xhigh")),
)

DEEPSEEK_V4_PRO_OPENROUTER_REASONING = ReasoningCapability(
    choices=("high", "xhigh"),
    default="high",
    mode="effort",
    native_values=(("high", "high"), ("xhigh", "xhigh")),
)

DEEPSEEK_V4_PRO_OLLAMA_REASONING = ReasoningCapability(
    choices=("off", "high", "max"),
    default="high",
    mode="effort",
    native_values=(("off", False), ("high", "high"), ("max", "max")),
)

QWEN_3_5_REASONING = ReasoningCapability(
    choices=("off", "on"),
    default="off",
    mode="toggle",
    native_values=(("off", False), ("on", True)),
)

QWEN_3_6_REASONING = ReasoningCapability(
    choices=("off", "on"),
    default="on",
    mode="toggle",
    native_values=(("off", False), ("on", True)),
)


# Official model/provider metadata checked 2026-10-26:
# https://huggingface.co/Qwen/Qwen3.8-27B
# https://docs.qwencloud.com/developer-guides/getting-started/latest-model
# https://openrouter.ai/api/v1/models (and model /endpoints metadata)
# https://docs.ollama.com/capabilities/thinking
# OpenRouter endpoint
# completion limits vary; the catalog limit is the largest advertised output
# allowance, not the context length. Routing still determines the actual limit.
QWEN_38_27_REASONING = ReasoningCapability(
    choices=("off", "low", "medium", "xhigh"), default="xhigh", mode="effort",
    native_values=(("off", "none"), ("low", "low"), ("medium", "medium"), ("xhigh", "xhigh")),
)
QWEN_38_OLLAMA_REASONING = ReasoningCapability(
    choices=("off", "low", "medium", "xhigh"), default="xhigh", mode="effort",
    native_values=(("off", False), ("low", "low"), ("medium", "medium"), ("xhigh", "xhigh")),
)
QWEN_38_DEFAULTS = (("temperature", 1.0), ("top_p", .95), ("top_k", 20),
                    ("min_p", 0.0), ("presence_penalty", 0.0), ("repetition_penalty", 1.0))
QWEN_38_OFF_DEFAULTS = (("temperature", .7), ("top_p", .8), ("top_k", 20),
                        ("min_p", 0.0), ("presence_penalty", 1.5), ("repetition_penalty", 1.0))
QWEN_38_BOUNDS = (("top_k", (0, 1000)), ("min_p", (0.0, 1.0)),
                  ("repetition_penalty", (0.01, 2.0)))
QWEN_38_HOSTED_FIELDS = GENERATION_REQUEST_FIELDS
QWEN_38_OLLAMA_FIELDS = frozenset({"temperature", "max_tokens", "top_p", "seed",
                                  "top_k", "min_p", "presence_penalty", "repetition_penalty"})
QWEN_38_FLASH_FIELDS = GENERATION_REQUEST_FIELDS - {"min_p", "repetition_penalty"}


MODEL_CAPABILITIES: tuple[ModelCapability, ...] = (
    ModelCapability(
        provider="openai",
        model="gpt-5.2",
        aliases=("gpt52", "gpt5", "gpt"),
        reasoning=OPENAI_GPT_52_EFFORT,
    ),
    ModelCapability(
        provider="openai",
        model="gpt-5.6-luna",
        aliases=("gpt56luna", "gpt5.6luna", "luna"),
        reasoning=GPT_56_LUNA_EFFORT,
        request_fields=LUNA_REQUEST_FIELDS,
    ),
    ModelCapability(
        provider="openai",
        model="gpt-6-luna",
        aliases=("gpt6luna", "gpt6.0luna"),
        reasoning=GPT_56_LUNA_EFFORT,
        request_fields=LUNA_REQUEST_FIELDS,
        max_output_tokens=128000,
    ),
    ModelCapability(
        provider="ollama",
        model="hermes-4:405b",
        aliases=("hermes4405b", "hermes4405"),
        reasoning=TOGGLE_ON,
    ),
    ModelCapability(
        provider="ollama",
        model="hermes-4:70b",
        aliases=("hermes470b", "hermes470"),
        reasoning=TOGGLE_ON,
    ),
    ModelCapability(
        provider="ollama",
        model="gpt-oss:20b-cloud",
        aliases=("gptoss20bcloud", "gptoss20"),
        reasoning=GPT_OSS_EFFORT,
    ),
    ModelCapability(
        provider="ollama",
        model="gpt-oss:120b-cloud",
        aliases=("gptoss120bcloud", "gptoss120"),
        reasoning=GPT_OSS_EFFORT,
    ),
    ModelCapability(
        provider="ollama",
        model="deepseek-v4-pro:cloud",
        aliases=("deepseekv4procloud", "deepseekv4pro", "deepseek4pro"),
        reasoning=DEEPSEEK_V4_PRO_OLLAMA_REASONING,
    ),
    # Ollama model docs: https://ollama.com/library/gemma4
    # Keep the installed cloud tag distinct from the optional local 31B model.
    ModelCapability(
        provider="ollama",
        model="gemma4:cloud",
        aliases=("gemma4cloud",),
        reasoning=TOGGLE_ON,
        request_fields=OLLAMA_STANDARD_REQUEST_FIELDS,
    ),
    ModelCapability(
        provider="ollama",
        model="gemma4:31b",
        aliases=("gemma431b",),
        reasoning=TOGGLE_ON,
        request_fields=OLLAMA_STANDARD_REQUEST_FIELDS,
    ),
    ModelCapability(
        provider="ollama",
        model="glm-5.3-flash:cloud",
        aliases=("glm53flashcloud", "glm53flash", "glm5.3flash"),
        reasoning=GLM_53_FLASH_REASONING,
        request_fields=OLLAMA_STANDARD_REQUEST_FIELDS,
    ),
    ModelCapability(
        provider="openrouter",
        model="nousresearch/hermes-4-405b",
        aliases=("nousresearchhermes4405b", "hermes4405b", "hermes4405"),
        reasoning=TOGGLE_ON,
        structured_output_mode="json_object",
    ),
    ModelCapability(
        provider="openrouter",
        model="nousresearch/hermes-4-70b",
        aliases=("nousresearchhermes470b", "hermes470b", "hermes470"),
        reasoning=TOGGLE_ON,
        structured_output_mode="json_object",
    ),
    *(
        ModelCapability(
            provider="openrouter",
            model=model,
            aliases=(alias,),
            reasoning=ReasoningCapability(
                choices=tuple(MISTRAL_EFFORTS[model]),
                default=MISTRAL_DEFAULT_EFFORT[model],
                mode="effort",
                native_values=tuple(MISTRAL_EFFORTS[model].items()),
            ),
            request_fields=MISTRAL_GENERATION_FIELDS,
            max_output_tokens=MISTRAL_OUTPUT_LIMITS[model],
            reasoning_mandatory=model == MISTRAL_LARGE_4,
        )
        for model, alias in ((MISTRAL_LARGE_4, "mistrallarge4"), (MISTRAL_SMALL_4, "mistralsmall4"))
    ),
    ModelCapability(
        provider="openrouter",
        model="openai/gpt-oss-20b",
        aliases=("openaigptoss20b", "gptoss20b", "gptoss20"),
        reasoning=GPT_OSS_EFFORT,
    ),
    ModelCapability(
        provider="openrouter",
        model="openai/gpt-oss-120b",
        aliases=("openaigptoss120b", "gptoss120b", "gptoss120"),
        reasoning=GPT_OSS_EFFORT,
    ),
    ModelCapability(
        provider="openrouter",
        model="z-ai/glm-5",
        aliases=("zaiglm5", "glm5"),
        reasoning=TOGGLE_ON,
    ),
    ModelCapability(
        provider="openrouter",
        model="z-ai/glm-5.1",
        aliases=("zaiglm51", "glm51", "glm5.1"),
        reasoning=OPENROUTER_GLM_51_REASONING,
    ),
    ModelCapability(
        provider="openrouter",
        model="z-ai/glm-5.2",
        aliases=("zaiglm52", "glm52", "glm5.2"),
        reasoning=OPENROUTER_GLM_52_REASONING,
    ),
    # OpenRouter /api/v1/models and model /endpoints, verified 2026-10-26:
    # mandatory low/high/max reasoning, temperature=1 and top_p=.95.
    # Provider completion allowances vary (top_provider: 943718); retain the
    # existing application output cap, independently of model context length.
    ModelCapability(
        provider="openrouter",
        model="z-ai/glm-5.3",
        aliases=("glm53", "glm5.3", "zaiglm53"),
        reasoning=GLM_53_FLASH_REASONING,
        request_fields=GENERATION_REQUEST_FIELDS,
        generation_defaults=(("temperature", 1.0), ("top_p", .95)),
        max_output_tokens=MAX_REQUEST_TOKENS,
        reasoning_mandatory=True,
    ),
    ModelCapability(
        provider="openrouter",
        model="z-ai/glm-5.3-flash",
        aliases=("zaiglm53flash", "glm53flash", "glm5.3flash"),
        reasoning=GLM_53_FLASH_REASONING,
        request_fields=FULL_HOSTED_REQUEST_FIELDS,
    ),
    ModelCapability(
        provider="openrouter",
        model="openai/gpt-5.6-luna",
        aliases=("openaigpt56luna", "gpt56luna", "gpt5.6luna", "luna"),
        reasoning=GPT_56_LUNA_EFFORT,
        request_fields=LUNA_REQUEST_FIELDS,
    ),
    ModelCapability(
        provider="openrouter",
        model="openai/gpt-6-luna",
        aliases=("openaigpt6luna", "gpt6luna", "gpt6.0luna"),
        reasoning=GPT_56_LUNA_EFFORT,
        request_fields=LUNA_REQUEST_FIELDS,
        max_output_tokens=128000,
    ),
    ModelCapability(
        provider="openrouter",
        model="google/gemini-3.7-flash",
        aliases=("googlegemini37flash", "gemini37flash", "gemini3.7flash"),
        reasoning=GEMINI_FLASH_REASONING,
        request_fields=GEMINI_37_FLASH_REQUEST_FIELDS,
    ),
    ModelCapability(
        provider="openrouter",
        model=gemini_openrouter.GEMINI_38_FLASH,
        aliases=("googlegemini38flash", "gemini38flash", "gemini3.8flash"),
        reasoning=GEMINI_FLASH_REASONING,
        request_fields=gemini_openrouter.GENERATION_FIELDS,
        max_output_tokens=gemini_openrouter.MAX_OUTPUT_TOKENS,
        reasoning_mandatory=True,
    ),
    ModelCapability(
        provider="openrouter",
        model="deepseek/deepseek-v4-pro",
        aliases=("deepseekdeepseekv4pro", "deepseekv4pro", "deepseek4pro"),
        reasoning=DEEPSEEK_V4_PRO_OPENROUTER_REASONING,
    ),
    ModelCapability(
        provider="openrouter",
        model="qwen/qwen3.5-9b",
        aliases=("qwen359b", "qwen9b"),
        reasoning=QWEN_3_5_REASONING,
        structured_output_mode="json_object",
    ),
    ModelCapability(
        provider="ollama",
        model="qwen3.5:9b",
        aliases=("qwen359b", "qwen9b"),
        reasoning=QWEN_3_5_REASONING,
        structured_output_mode="json_object",
    ),
    ModelCapability(
        provider="openrouter",
        model="qwen/qwen3.6-35b-a3b",
        aliases=("qwen36", "qwen36a3b", "qwen3635ba3b"),
        reasoning=QWEN_3_6_REASONING,
        structured_output_mode="json_object",
    ),
    ModelCapability(
        provider="ollama",
        model="qwen3.6:35b-a3b",
        aliases=("qwen36", "qwen36a3b", "qwen3635ba3b"),
        reasoning=QWEN_3_6_REASONING,
        structured_output_mode="json_object",
    ),
    ModelCapability(provider="openrouter", model="qwen/qwen3.8-27b",
        aliases=("qwen3827b", "qwen38"), reasoning=QWEN_38_27_REASONING,
        request_fields=QWEN_38_HOSTED_FIELDS, generation_defaults=QWEN_38_DEFAULTS,
        nonthinking_defaults=QWEN_38_OFF_DEFAULTS, parameter_bounds=QWEN_38_BOUNDS,
        max_output_tokens=262144),
    ModelCapability(provider="openrouter", model="qwen/qwen3.8-flash",
        aliases=("qwen38flash",), reasoning=TOGGLE_ON,
        request_fields=QWEN_38_FLASH_FIELDS, generation_defaults=(("temperature", .6),),
        reasoning_budget=True, max_output_tokens=131072),
    ModelCapability(provider="ollama", model="qwen3.8:27b",
        aliases=("qwen3827b", "qwen38"), reasoning=QWEN_38_OLLAMA_REASONING,
        request_fields=QWEN_38_OLLAMA_FIELDS, generation_defaults=QWEN_38_DEFAULTS,
        nonthinking_defaults=QWEN_38_OFF_DEFAULTS, parameter_bounds=QWEN_38_BOUNDS),
    ModelCapability(
        provider="openrouter",
        model="qwen/qwen3.5-35b-a3b",
        aliases=("qwen35", "qwen35a3b", "qwen3535ba3b"),
        selectable=False,
    ),
)

ASYNC_PROVIDERS = frozenset({"openai", "ollama", "openrouter"})


def provider_models(provider: str, *, selectable_only: bool = True) -> list[str]:
    normalized = str(provider or "").strip().lower()
    return [
        capability.model
        for capability in MODEL_CAPABILITIES
        if capability.provider == normalized
        and (capability.selectable or not selectable_only)
    ]


def provider_model_map(*, selectable_only: bool = True) -> dict[str, list[str]]:
    providers = dict.fromkeys(item.provider for item in MODEL_CAPABILITIES)
    return {
        provider: provider_models(provider, selectable_only=selectable_only)
        for provider in providers
    }


def get_model_capability(provider: str, model: str) -> ModelCapability | None:
    normalized_provider = str(provider or "").strip().lower()
    normalized_model = str(model or "").strip()
    for capability in MODEL_CAPABILITIES:
        if (
            capability.provider == normalized_provider
            and capability.model == normalized_model
        ):
            return capability
    return None


def is_qwen38_model(provider: str, model: str) -> bool:
    return (provider, model) in {
        ("openrouter", "qwen/qwen3.8-27b"), ("openrouter", "qwen/qwen3.8-flash"),
        ("ollama", "qwen3.8:27b"),
    }


def uses_model_specific_controls(provider: str, model: str) -> bool:
    """Models with strict generation controls and persistent mode-scoped UI."""
    return is_qwen38_model(provider, model) or (provider, model) in {
        ("openrouter", MISTRAL_LARGE_4),
        ("openrouter", MISTRAL_SMALL_4),
        ("openrouter", "z-ai/glm-5.3"),
        ("openrouter", gemini_openrouter.GEMINI_38_FLASH),
        ("openai", "gpt-6-luna"),
        ("openrouter", "openai/gpt-6-luna"),
    }


def generation_fields_for_model(provider: str, model: str) -> tuple[str, ...]:
    capability = get_model_capability(provider, model)
    fallback = (OLLAMA_STANDARD_REQUEST_FIELDS if provider == "ollama" else
                GENERATION_REQUEST_FIELDS - {"top_k", "min_p", "repetition_penalty"})
    return tuple(sorted(capability.request_fields if capability and capability.request_fields is not None else fallback))


def generation_defaults_for_model(provider: str, model: str, reasoning_effort: str | None = None) -> dict[str, Any]:
    capability = get_model_capability(provider, model)
    if capability is None:
        return {}
    if provider == "openrouter" and model == "qwen/qwen3.8-flash" and str(reasoning_effort).strip().lower() == "off":
        return {}
    defaults = capability.nonthinking_defaults if str(reasoning_effort).strip().lower() == "off" and capability.nonthinking_defaults else capability.generation_defaults
    return dict(defaults)


def reasoning_budget_supported(provider: str, model: str) -> bool:
    capability = get_model_capability(provider, model)
    return bool(capability and capability.reasoning_budget)


def parameter_bounds_for_model(provider: str, model: str, reasoning_effort: str | None = None) -> dict[str, tuple[float, float]]:
    capability = get_model_capability(provider, model)
    bounds = {"temperature": (0.0, 2.0), "top_p": (0.0, 1.0),
              "presence_penalty": (-2.0, 2.0), "frequency_penalty": (-2.0, 2.0),
              "max_tokens": (1, capability.max_output_tokens if capability and capability.max_output_tokens else MAX_REQUEST_TOKENS),
              "top_k": (0, 1000), "min_p": (0.0, 1.0), "repetition_penalty": (0.01, 2.0),
              "reasoning_max_tokens": (1, 262144)}
    if capability:
        bounds.update(dict(capability.parameter_bounds))
    if model == "qwen/qwen3.8-flash" and provider == "openrouter" and str(reasoning_effort).strip().lower() != "off":
        bounds["temperature"] = (.6, 2.0)
    return bounds


def validate_ollama_thinking_metadata(model: str, metadata: Any, reasoning_effort: str = "xhigh") -> None:
    """Reject installations that would silently substitute an unsupported level."""
    if model != "qwen3.8:27b":
        return
    thinking = metadata.get("thinking") if isinstance(metadata, dict) else None
    values = thinking.get("values") if isinstance(thinking, dict) else None
    capability = get_model_capability("ollama", model)
    expected = dict(capability.reasoning.native_values)
    if not isinstance(values, list) or any(not any(type(value) is type(actual) and value == actual for actual in values) for value in expected.values()):
        raise ValueError("Incompatible Ollama qwen3.8:27b: /api/show thinking.values must advertise false, low, medium, xhigh")
    if "default" not in thinking or not any(type(thinking["default"]) is type(actual) and thinking["default"] == actual for actual in values):
        raise ValueError("Incompatible Ollama qwen3.8:27b: /api/show thinking.default must be one of thinking.values")
    capability.reasoning.native_value(reasoning_effort)


def validate_model_request_kwargs(provider: str, model: str, request_kwargs: dict[str, Any], *, require_reasoning: bool = False) -> dict[str, Any]:
    """Validate canonical generation settings without transport/task-only fields."""
    if not isinstance(request_kwargs, dict):
        raise TypeError("request_kwargs must be a dictionary")
    capability = get_model_capability(provider, model)
    if capability is None:
        raise ValueError(f"Unsupported provider/model: {provider}/{model}")
    allowed = set(generation_fields_for_model(provider, model))
    if capability.reasoning:
        allowed.add("reasoning_effort")
    if capability.reasoning_budget:
        allowed.add("reasoning_max_tokens")
    unsupported = set(request_kwargs) - allowed
    if unsupported:
        raise ValueError(f"Unsupported request settings for {provider}/{model}: {sorted(unsupported)}")
    selection = str(request_kwargs.get("reasoning_effort", capability.reasoning.default if capability.reasoning else "")).strip().lower()
    if require_reasoning and capability.reasoning and "reasoning_effort" not in request_kwargs:
        raise ValueError("Descriptor must include reasoning_effort")
    if capability.reasoning:
        capability.reasoning.native_value(selection)
    bounds = parameter_bounds_for_model(provider, model, selection)
    for name, value in request_kwargs.items():
        if name in bounds:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if name in {"max_tokens", "reasoning_max_tokens", "top_k"} and not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            lower, upper = bounds[name]
            if not lower <= value <= upper:
                raise ValueError(f"{name} must be between {lower} and {upper}")
        if name == "seed" and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
            raise ValueError("seed must be a positive integer")
        if name == "stop" and (not isinstance(value, list) or not value or any(not isinstance(item, str) or not item.strip() for item in value)):
            raise ValueError("stop must be a non-empty list of strings")
    return copy.deepcopy(request_kwargs)



def request_fields_for_model(
    provider: str,
    model: str,
    fallback: tuple[str, ...] | list[str] | set[str] | frozenset[str],
) -> tuple[str, ...]:
    """Filter provider request fields through model-specific generation support."""
    capability = get_model_capability(provider, model)
    if capability is None or capability.request_fields is None:
        return tuple(fallback)
    return tuple(
        field
        for field in fallback
        if field not in GENERATION_REQUEST_FIELDS
        or field in capability.request_fields
    )


def model_aliases_by_provider() -> dict[str, dict[str, str]]:
    aliases: dict[str, dict[str, str]] = {}
    for capability in MODEL_CAPABILITIES:
        provider_aliases = aliases.setdefault(capability.provider, {})
        for alias in capability.aliases:
            provider_aliases[alias] = capability.model
    return aliases


def validate_sim_engine_llm_descriptor(
    descriptor: Any,
    *,
    label: str = "LLM descriptor",
) -> dict[str, Any]:
    """Validate and detach one locked, credential-free completion descriptor."""
    if not isinstance(descriptor, dict):
        raise TypeError(f"{label} must be a dictionary")
    extra = set(descriptor) - DESCRIPTOR_FIELDS
    missing = DESCRIPTOR_FIELDS - set(descriptor)
    if extra or missing:
        raise ValueError(
            f"{label} fields are invalid; missing={sorted(missing)}, extra={sorted(extra)}"
        )

    provider = str(descriptor.get("provider") or "").strip().lower()
    model = str(descriptor.get("model") or "").strip()
    capability = get_model_capability(provider, model)
    if capability is None or not capability.selectable:
        raise ValueError(f"{label} uses unsupported provider/model: {provider}/{model}")

    timeout = descriptor.get("timeout")
    if isinstance(timeout, bool) or not isinstance(timeout, int) or not 10 <= timeout <= 600:
        raise ValueError(f"{label}.timeout must be an integer from 10 through 600")
    concurrency = descriptor.get("concurrent_requests")
    if concurrency != 1 or isinstance(concurrency, bool):
        raise ValueError(f"{label}.concurrent_requests must equal 1")
    if descriptor.get("api_key_status") != "available":
        raise ValueError(f"{label}.api_key_status must be 'available'")

    request_kwargs = descriptor.get("request_kwargs")
    if not isinstance(request_kwargs, dict):
        raise TypeError(f"{label}.request_kwargs must be a dictionary")
    # The final-answer boundary is local application configuration, never a
    # model generation parameter, so it is validated separately from the
    # generation-field allowlist and preserved verbatim in the frozen copy.
    boundary_policy = request_kwargs.get("final_answer_boundary")
    provider_fields = (
        OLLAMA_REQUEST_FIELDS if provider == "ollama" else COMMON_REQUEST_FIELDS
    )
    allowed = set(request_fields_for_model(provider, model, provider_fields))
    if uses_model_specific_controls(provider, model):
        allowed = set(generation_fields_for_model(provider, model)) | {"reasoning_effort"}
        if reasoning_budget_supported(provider, model):
            allowed.add("reasoning_max_tokens")
        validate_model_request_kwargs(provider, model, {key: value for key, value in request_kwargs.items() if key != "final_answer_boundary"}, require_reasoning=True)
    unsupported = set(request_kwargs) - allowed - {"final_answer_boundary"}
    if unsupported:
        raise ValueError(
            f"{label}.request_kwargs contains unsupported fields: {sorted(unsupported)}"
        )
    if "reasoning" in request_kwargs:
        raise ValueError(f"{label} must store reasoning as reasoning_effort only")
    for name in ("temperature", "top_p", "presence_penalty", "frequency_penalty"):
        if name not in request_kwargs:
            continue
        value = request_kwargs[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{label}.{name} must be numeric")
        lower, upper = ((0.0, 2.0) if name == "temperature" else
                        (0.0, 1.0) if name == "top_p" else (-2.0, 2.0))
        if not lower <= float(value) <= upper:
            raise ValueError(f"{label}.{name} must be between {lower} and {upper}")
    output_limit = capability.max_output_tokens or MAX_REQUEST_TOKENS
    for name, upper in (("max_tokens", output_limit), ("seed", None)):
        if name not in request_kwargs:
            continue
        value = request_kwargs[name]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{label}.{name} must be a positive integer")
        if upper is not None and value > upper:
            raise ValueError(f"{label}.{name} must not exceed {upper}")
    if "stop" in request_kwargs:
        stop = request_kwargs["stop"]
        if (
            not isinstance(stop, list)
            or not stop
            or any(not isinstance(item, str) or not item.strip() for item in stop)
        ):
            raise ValueError(f"{label}.stop must be a non-empty list of strings")
    reasoning = capability.reasoning
    if reasoning is None:
        if "reasoning_effort" in request_kwargs:
            raise ValueError(f"{label} model does not support reasoning_effort")
    else:
        if "reasoning_effort" not in request_kwargs:
            raise ValueError(f"{label} must include reasoning_effort")
        selection = str(request_kwargs.get("reasoning_effort") or "").strip().lower()
        if selection not in reasoning.choices:
            raise ValueError(
                f"{label}.reasoning_effort must be one of {list(reasoning.choices)}"
            )
    if boundary_policy is not None:
        if boundary_policy != "hermes_final_answer.v1":
            raise ValueError(
                f"{label}.final_answer_boundary must be 'hermes_final_answer.v1'"
            )
        if provider != "openrouter" or model != "nousresearch/hermes-4-405b":
            raise ValueError(
                f"{label}.final_answer_boundary requires openrouter/"
                "nousresearch/hermes-4-405b"
            )
        if request_kwargs.get("reasoning_effort") != "on":
            raise ValueError(
                f"{label}.final_answer_boundary requires reasoning_effort='on'"
            )

    try:
        detached = json.loads(json.dumps(descriptor, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be JSON-compatible") from exc
    detached["provider"] = provider
    detached["model"] = model
    if reasoning is not None:
        detached["request_kwargs"]["reasoning_effort"] = str(
            detached["request_kwargs"]["reasoning_effort"]
        ).strip().lower()
    return detached


def validate_sim_engine_llm_configuration(configuration: Any) -> dict[str, Any]:
    """Validate the complete Generator plus six-stage Agent configuration."""
    if not isinstance(configuration, dict):
        raise TypeError("step_0_plan['llm'] must be an aggregate dictionary")
    expected = {"schema_version", "generator", "agent", "all_locked"}
    extra = set(configuration) - expected - {"pathway_embeddings"}
    missing = expected - set(configuration)
    if extra or missing:
        raise ValueError(
            "LLM configuration fields are invalid; "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )
    schema_version = configuration.get("schema_version")
    if schema_version not in (SIM_ENGINE_LLM_SCHEMA_VERSION, LEGACY_SIM_ENGINE_LLM_SCHEMA_VERSION):
        raise ValueError(
            "Unsupported LLM configuration schema; expected "
            f"{SIM_ENGINE_LLM_SCHEMA_VERSION}"
        )
    agent = configuration.get("agent")
    if not isinstance(agent, dict):
        raise TypeError("LLM configuration agent section must be a dictionary")
    if set(agent) != set(SIM_ENGINE_AGENT_LLM_ROLES):
        raise ValueError(
            "LLM configuration agent roles must be exactly: "
            + ", ".join(SIM_ENGINE_AGENT_LLM_ROLES)
        )
    generator = configuration.get("generator")
    if schema_version == LEGACY_SIM_ENGINE_LLM_SCHEMA_VERSION:
        # v1 stored one Generator descriptor; v2 splits it across three
        # Generator stage roles so every internal step can use its own model.
        generator = {
            role: copy.deepcopy(generator)
            for role in SIM_ENGINE_GENERATOR_LLM_ROLES
        }
    if not isinstance(generator, dict) or set(generator) != set(
        SIM_ENGINE_GENERATOR_LLM_ROLES
    ):
        raise ValueError(
            "LLM configuration generator roles must be exactly: "
            + ", ".join(SIM_ENGINE_GENERATOR_LLM_ROLES)
        )

    normalized_agent = {
        role: validate_sim_engine_llm_descriptor(
            agent[role], label=f"Agent {role} LLM descriptor"
        )
        for role in SIM_ENGINE_AGENT_LLM_ROLES
    }
    normalized = {
        "schema_version": SIM_ENGINE_LLM_SCHEMA_VERSION,
        "generator": {
            role: validate_sim_engine_llm_descriptor(
                generator[role], label=f"Generator {role} LLM descriptor"
            )
            for role in SIM_ENGINE_GENERATOR_LLM_ROLES
        },
        "agent": normalized_agent,
        # Completion is derived from successful validation, never trusted from input.
        "all_locked": True,
    }
    if "pathway_embeddings" in configuration:
        from simulation_engine.sub_agents.pathway_retrieval import normalize_pathway_embeddings
        normalized["pathway_embeddings"] = normalize_pathway_embeddings(configuration["pathway_embeddings"])
    return copy.deepcopy(normalized)


__all__ = [
    "uses_model_specific_controls", "is_qwen38_model", "generation_defaults_for_model", "generation_fields_for_model",
    "parameter_bounds_for_model", "reasoning_budget_supported", "validate_model_request_kwargs",
    "validate_ollama_thinking_metadata",
    "ASYNC_PROVIDERS",
    "GENERATION_REQUEST_FIELDS",
    "LEGACY_SIM_ENGINE_LLM_SCHEMA_VERSION",
    "MAX_REQUEST_TOKENS",
    "SIM_ENGINE_AGENT_LLM_ROLES",
    "SIM_ENGINE_GENERATOR_LLM_ROLES",
    "SIM_ENGINE_LLM_SCHEMA_VERSION",
    "MODEL_CAPABILITIES",
    "ModelCapability",
    "ReasoningCapability",
    "get_model_capability",
    "model_aliases_by_provider",
    "provider_model_map",
    "provider_models",
    "request_fields_for_model",
    "validate_sim_engine_llm_configuration",
    "validate_sim_engine_llm_descriptor",
]
