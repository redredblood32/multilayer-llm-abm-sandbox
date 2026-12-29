"""Static model capabilities for the data-sampler LLM router and UI.

Profile Builder uses this registry for selectable models, router aliases,
reasoning controls and providers with native asynchronous requests.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from pre_simulation.shared import mistral_openrouter


GENERATION_REQUEST_FIELDS = frozenset(
    {
        "temperature",
        "max_tokens",
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "seed",
        "stop",
    }
)


LEGACY_GENERATION_REQUEST_FIELDS = GENERATION_REQUEST_FIELDS
GENERATION_REQUEST_FIELDS = GENERATION_REQUEST_FIELDS | {"top_k", "min_p", "repetition_penalty"}


@dataclass(frozen=True)
class ReasoningCapability:
    """Provider-neutral reasoning choices with model-native values."""

    choices: tuple[str, ...]
    default: str
    mode: str
    native_values: tuple[tuple[str, Any], ...]

    def __post_init__(self) -> None:
        if not self.choices:
            raise ValueError("Reasoning choices cannot be empty")
        if self.default not in self.choices:
            raise ValueError("Reasoning default must be one of the choices")
        native_keys = tuple(key for key, _value in self.native_values)
        if native_keys != self.choices:
            raise ValueError(
                "Reasoning native values must match choices in the same order"
            )
        if self.mode not in {"toggle", "effort"}:
            raise ValueError(f"Unsupported reasoning mode: {self.mode}")

    def native_value(self, selection: str) -> Any:
        selection = str(selection or "").strip().lower()
        for choice, native_value in self.native_values:
            if choice == selection:
                return native_value
        supported = ", ".join(self.choices)
        raise ValueError(
            f"Unsupported reasoning effort {selection!r}; expected one of: {supported}"
        )


@dataclass(frozen=True)
class ModelCapability:
    """One model exposed by or retained for the data-sampler router."""

    provider: str
    model: str
    aliases: tuple[str, ...] = ()
    reasoning: ReasoningCapability | None = None
    request_fields: frozenset[str] | None = None
    structured_output_mode: str = "prompt_json"
    selectable: bool = True
    generation_defaults: tuple[tuple[str, Any], ...] = ()
    nonthinking_defaults: tuple[tuple[str, Any], ...] = ()
    parameter_bounds: tuple[tuple[str, tuple[int | float, int | float]], ...] = ()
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
                "Unsupported structured output mode: "
                f"{self.structured_output_mode}"
            )
        if self.request_fields is not None:
            unsupported = self.request_fields - GENERATION_REQUEST_FIELDS
            if unsupported:
                raise ValueError(
                    "Unsupported model request fields: "
                    f"{sorted(unsupported)}"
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

FULL_HOSTED_REQUEST_FIELDS = LEGACY_GENERATION_REQUEST_FIELDS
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



# Each builder owns its registry. Prompt and free-text contracts stay
# separate from task-specific JSON contracts.
# Qwen, OpenRouter and Ollama metadata
# https://huggingface.co/Qwen/Qwen3.8-27B
# https://openrouter.ai/api/v1/models
# https://docs.qwencloud.com/developer-guides/getting-started/latest-model
QWEN38_OPENROUTER_EFFORT = ReasoningCapability(
    choices=("off", "low", "medium", "xhigh"), default="xhigh", mode="effort",
    native_values=(("off", "none"), ("low", "low"), ("medium", "medium"), ("xhigh", "xhigh")),
)
QWEN38_OLLAMA_EFFORT = ReasoningCapability(
    choices=("off", "low", "medium", "xhigh"), default="xhigh", mode="effort",
    native_values=(("off", False), ("low", "low"), ("medium", "medium"), ("xhigh", "xhigh")),
)
QWEN38_FIELDS = frozenset({
    "temperature", "max_tokens", "top_p", "top_k", "min_p", "presence_penalty",
    "frequency_penalty", "repetition_penalty", "seed", "stop",
})
QWEN38_FLASH_FIELDS = QWEN38_FIELDS - {"min_p", "repetition_penalty"}
QWEN38_OLLAMA_FIELDS = QWEN38_FIELDS - {"frequency_penalty"}
QWEN38_THINKING_DEFAULTS = (
    ("temperature", 1.0), ("top_p", .95), ("top_k", 20), ("min_p", 0.0),
    ("presence_penalty", 0.0), ("repetition_penalty", 1.0),
)
QWEN38_OFF_DEFAULTS = (
    ("temperature", .7), ("top_p", .8), ("top_k", 20), ("min_p", 0.0),
    ("presence_penalty", 1.5), ("repetition_penalty", 1.0),
)
QWEN38_BOUNDS = (
    ("temperature", (0.0, 2.0)), ("top_p", (0.0, 1.0)),
    ("top_k", (0, 1000)), ("min_p", (0.0, 1.0)),
    ("presence_penalty", (-2.0, 2.0)), ("frequency_penalty", (-2.0, 2.0)),
    ("repetition_penalty", (.01, 2.0)), ("seed", (1, 4294967295)),
)


# GLM model, endpoint and sampling defaults
# https://openrouter.ai/api/v1/models/z-ai/glm-5.3/endpoints
# https://huggingface.co/zai-org/GLM-5.3/blob/main/generation_config.json
GLM53_REASONING = ReasoningCapability(
    choices=("low", "high", "max"), default="max", mode="effort",
    native_values=(("low", "low"), ("high", "high"), ("max", "max")),
)
GLM53_REQUEST_FIELDS = frozenset({
    "temperature", "max_tokens", "top_p", "top_k", "min_p", "presence_penalty",
    "frequency_penalty", "repetition_penalty", "seed", "stop",
})
GLM53_BOUNDS = (
    ("temperature", (0.0, 2.0)), ("top_p", (0.0, 1.0)),
    ("top_k", (0, 1000)), ("min_p", (0.0, 1.0)),
    ("presence_penalty", (-2.0, 2.0)), ("frequency_penalty", (-2.0, 2.0)),
    ("repetition_penalty", (.01, 2.0)), ("seed", (1, 4294967295)),
)


MODEL_CAPABILITIES: tuple[ModelCapability, ...] = (
    ModelCapability(
        provider="openrouter", model="qwen/qwen3.8-27b",
        aliases=("qwen38", "qwen3827b", "qwenqwen3827b"),
        reasoning=QWEN38_OPENROUTER_EFFORT, request_fields=QWEN38_FIELDS,
        generation_defaults=QWEN38_THINKING_DEFAULTS,
        nonthinking_defaults=QWEN38_OFF_DEFAULTS, parameter_bounds=QWEN38_BOUNDS,
        max_output_tokens=262144,
    ),
    ModelCapability(
        provider="openrouter", model="qwen/qwen3.8-flash",
        aliases=("qwen38flash", "qwenqwen38flash"), reasoning=TOGGLE_ON,
        request_fields=QWEN38_FLASH_FIELDS, generation_defaults=(("temperature", .6),),
        parameter_bounds=QWEN38_BOUNDS, reasoning_budget=True, max_output_tokens=131072,
    ),
    ModelCapability(
        provider="ollama", model="qwen3.8:27b", aliases=("qwen38", "qwen3827b"),
        reasoning=QWEN38_OLLAMA_EFFORT, request_fields=QWEN38_OLLAMA_FIELDS,
        generation_defaults=QWEN38_THINKING_DEFAULTS,
        nonthinking_defaults=QWEN38_OFF_DEFAULTS, parameter_bounds=QWEN38_BOUNDS,
    ),

    *(
        ModelCapability(
            provider="openrouter", model=model, aliases=(alias,),
            reasoning=ReasoningCapability(
                choices=tuple(choice for choice, _ in efforts), default=default,
                mode="effort", native_values=efforts,
            ),
            reasoning_mandatory=model == mistral_openrouter.LARGE, max_output_tokens=limit,
            request_fields=FULL_HOSTED_REQUEST_FIELDS, parameter_bounds=mistral_openrouter.SAMPLING_BOUNDS,
            structured_output_mode="json_object",
        )
        for model, alias, limit, default, efforts in mistral_openrouter.MODEL_SPECS
    ),
    ModelCapability(
        provider="openrouter", model="z-ai/glm-5.3",
        aliases=("glm53", "glm5.3", "zaiglm53"), reasoning=GLM53_REASONING,
        request_fields=GLM53_REQUEST_FIELDS, reasoning_mandatory=True,
        generation_defaults=(("temperature", 1.0), ("top_p", .95)),
        parameter_bounds=GLM53_BOUNDS, max_output_tokens=262144,
    ),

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
        provider="openai", model="gpt-6-luna",
        aliases=("gpt6luna", "gpt6.0luna"),
        reasoning=GPT_56_LUNA_EFFORT, request_fields=LUNA_REQUEST_FIELDS,
        max_output_tokens=128000,
    ),
    ModelCapability(
        provider="openai", model="gpt-6.1-terra",
        aliases=("gpt61terra", "gpt6.1terra", "terra61"),
        reasoning=GPT_56_LUNA_EFFORT, request_fields=LUNA_REQUEST_FIELDS,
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
        provider="openrouter", model="openai/gpt-6-luna",
        aliases=("openaigpt6luna", "gpt6luna", "gpt6.0luna"),
        reasoning=GPT_56_LUNA_EFFORT, request_fields=LUNA_REQUEST_FIELDS,
        max_output_tokens=128000,
    ),
    ModelCapability(
        provider="openrouter", model="openai/gpt-6.1-terra",
        aliases=("openaigpt61terra", "gpt61terra", "gpt6.1terra", "terra61"),
        reasoning=GPT_56_LUNA_EFFORT, request_fields=LUNA_REQUEST_FIELDS,
        max_output_tokens=128000,
    ),
    ModelCapability(
        provider="openrouter",
        model="google/gemini-3.7-flash",
        aliases=(
            "googlegemini37flash",
            "gemini37flash",
            "gemini3.7flash",
        ),
        reasoning=GEMINI_FLASH_REASONING,
        request_fields=GEMINI_37_FLASH_REQUEST_FIELDS,
    ),
    ModelCapability(
        provider="openrouter",
        model="google/gemini-3.8-flash",
        aliases=("googlegemini38flash", "gemini38flash", "gemini3.8flash"),
        reasoning=GEMINI_FLASH_REASONING,
        request_fields=frozenset({"max_tokens", "seed"}),
        max_output_tokens=65536,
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
        model="qwen/qwen3.5-35b-a3b",
        aliases=("qwen35", "qwen35a3b", "qwen3535ba3b"),
        selectable=False,
    ),
)


ASYNC_PROVIDERS = frozenset({"openai", "openrouter"})
BUILDER_REQUEST_PROFILE_CAPACITY = 10
HOSTED_BUILDER_CONCURRENCY_DEFAULT = 15
HOSTED_BUILDER_CONCURRENCY_MAX = 30


def normalise_builder_concurrency(provider: str, value: object = None) -> int:
    """Return the effective Builder request concurrency for one provider."""
    provider = str(provider or "").strip().lower()
    if provider not in ASYNC_PROVIDERS:
        return 1
    if value is None:
        return HOSTED_BUILDER_CONCURRENCY_DEFAULT
    try:
        concurrency = int(value)
    except (TypeError, ValueError):
        concurrency = HOSTED_BUILDER_CONCURRENCY_DEFAULT
    return max(1, min(HOSTED_BUILDER_CONCURRENCY_MAX, concurrency))


def provider_models(provider: str, *, selectable_only: bool = True) -> list[str]:
    provider = str(provider or "").strip().lower()
    return [
        capability.model
        for capability in MODEL_CAPABILITIES
        if capability.provider == provider
        and (capability.selectable or not selectable_only)
    ]


def provider_model_map(*, selectable_only: bool = True) -> dict[str, list[str]]:
    providers = dict.fromkeys(capability.provider for capability in MODEL_CAPABILITIES)
    return {
        provider: provider_models(provider, selectable_only=selectable_only)
        for provider in providers
    }


def get_model_capability(provider: str, model: str) -> ModelCapability | None:
    provider = str(provider or "").strip().lower()
    model = str(model or "").strip()
    for capability in MODEL_CAPABILITIES:
        if capability.provider == provider and capability.model == model:
            return capability
    return None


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


__all__ = [
    "uses_model_specific_controls",
    "is_qwen38_model", "generation_fields_for_model", "generation_defaults_for_model",
    "parameter_bounds_for_model", "reasoning_budget_supported", "validate_model_request_kwargs",
    "validate_ollama_thinking_metadata",
    "ASYNC_PROVIDERS",
    "BUILDER_REQUEST_PROFILE_CAPACITY",
    "HOSTED_BUILDER_CONCURRENCY_DEFAULT",
    "HOSTED_BUILDER_CONCURRENCY_MAX",
    "GENERATION_REQUEST_FIELDS",
    "MODEL_CAPABILITIES",
    "ModelCapability",
    "ReasoningCapability",
    "get_model_capability",
    "model_aliases_by_provider",
    "normalise_builder_concurrency",
    "provider_model_map",
    "provider_models",
    "request_fields_for_model",
]


def is_qwen38_model(provider: str, model: str) -> bool:
    return (str(provider).strip().lower(), str(model).strip()) in {
        ("openrouter", "qwen/qwen3.8-27b"), ("openrouter", "qwen/qwen3.8-flash"),
        ("ollama", "qwen3.8:27b"),
    }


def model_specific_controls_family(provider: str, model: str) -> str | None:
    if is_qwen38_model(provider, model):
        return "qwen38"
    if str(provider).strip().lower() == "openrouter":
        model = str(model).strip()
        if model == "z-ai/glm-5.3":
            return "glm53"
        if model == "google/gemini-3.8-flash":
            return "gemini38"
        if model in {mistral_openrouter.LARGE, mistral_openrouter.SMALL}:
            return "mistral4"
    return None


def uses_model_specific_controls(provider: str, model: str) -> bool:
    return model_specific_controls_family(provider, model) is not None


def generation_fields_for_model(provider: str, model: str) -> tuple[str, ...]:
    capability = get_model_capability(provider, model)
    fields = capability.request_fields if capability and capability.request_fields is not None else GENERATION_REQUEST_FIELDS
    order = ("temperature", "max_tokens", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "seed", "stop")
    return tuple(field for field in order if field in fields)


def generation_defaults_for_model(provider: str, model: str, reasoning_effort: str | None = None) -> dict[str, Any]:
    capability = get_model_capability(provider, model)
    if capability is None:
        return {}
    selection = reasoning_effort or (capability.reasoning.default if capability.reasoning else "")
    defaults = capability.nonthinking_defaults if selection == "off" else capability.generation_defaults
    return dict(defaults)


def reasoning_budget_supported(provider: str, model: str) -> bool:
    capability = get_model_capability(provider, model)
    return bool(capability and capability.reasoning_budget)


def parameter_bounds_for_model(provider: str, model: str, reasoning_effort: str | None = None) -> dict[str, tuple[int | float, int | float]]:
    capability = get_model_capability(provider, model)
    if capability is None:
        return {}
    if not uses_model_specific_controls(provider, model):
        return ({"max_tokens": (1, capability.max_output_tokens)}
                if capability.max_output_tokens is not None else {})
    fields = generation_fields_for_model(provider, model)
    bounds = {key: value for key, value in capability.parameter_bounds if key in fields}
    bounds["max_tokens"] = (1, capability.max_output_tokens or 262144)
    if reasoning_budget_supported(provider, model):
        bounds["reasoning_max_tokens"] = (1, 262144)
        if reasoning_effort != "off":
            bounds["temperature"] = (.6, 2.0)
    return bounds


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
    selection = request_kwargs.get("reasoning_effort", capability.reasoning.default if capability.reasoning else None)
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


def validate_ollama_thinking_metadata(model: str, metadata: dict[str, Any], reasoning_effort: str = "xhigh") -> None:
    """Require exact advertised thinking values; Ollama otherwise falls back silently."""
    if model != "qwen3.8:27b":
        return
    QWEN38_OLLAMA_EFFORT.native_value(reasoning_effort)
    thinking = metadata.get("thinking") if isinstance(metadata, dict) else None
    values = thinking.get("values") if isinstance(thinking, dict) else None
    expected = (False, "low", "medium", "xhigh")
    if not isinstance(values, list) or any(not any(type(value) is type(item) and value == item for value in values) for item in expected):
        raise ValueError(f"Incompatible Ollama qwen3.8:27b: /api/show thinking.values must advertise false, low, medium, xhigh; advertised: {values!r}")
    default = thinking.get("default")
    if not any(type(value) is type(default) and value == default for value in values):
        raise ValueError("Incompatible Ollama qwen3.8:27b: /api/show thinking.default must be one of thinking.values")
