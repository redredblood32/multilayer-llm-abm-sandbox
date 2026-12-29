"""OpenRouter's Mistral 4 contract shared by the three pre-simulation builders."""

from typing import Any, Callable

# https://openrouter.ai/api/v1/models/mistralai/mistral-large-4-0/endpoints
# https://openrouter.ai/api/v1/models/mistralai/mistral-small-2603/endpoints
# https://docs.mistral.ai/inference/conversations/reasoning
LARGE = "mistralai/mistral-large-4-0"
SMALL = "mistralai/mistral-small-2603"
# The builders allow low, medium and high effort for Large 4. OpenRouter
# rejected "none" with HTTP 400 despite listing it in the catalog.
# model, alias, maximum output tokens, default effort, canonical-to-native efforts
MODEL_SPECS = (
    (LARGE, "mistrallarge4", 262144, "high", (("low", "low"), ("medium", "medium"), ("high", "high"))),
    (SMALL, "mistralsmall4", 209715, "off", (("off", "none"), ("high", "high"))),
)
SAMPLING_BOUNDS = (
    ("temperature", (0.0, 2.0)), ("top_p", (0.0, 1.0)),
    ("presence_penalty", (-2.0, 2.0)), ("frequency_penalty", (-2.0, 2.0)),
    ("seed", (1, 4294967295)),
)


def _normalize_native_reasoning(options: dict[str, Any], native_values: tuple[tuple[str, Any], ...]) -> None:
    """Translate a native effort to the builder's canonical value before validation."""
    if "reasoning" not in options:
        return
    native = options["reasoning"]
    if not isinstance(native, dict) or set(native) - {"effort", "enabled", "exclude"}:
        raise ValueError("Mistral 4 accepts reasoning.effort, reasoning.enabled and reasoning.exclude")
    for key in ("exclude", "enabled"):
        if key in native and not isinstance(native[key], bool):
            raise ValueError(f"reasoning.{key} must be boolean")
    if "enabled" not in native and "effort" not in native:
        return
    if "reasoning_effort" in options:
        raise ValueError("Use canonical or native reasoning selection, not both")
    effort = native.get("effort", "high" if native.get("enabled") else "none")
    if "enabled" in native and native["enabled"] != (effort != "none"):
        raise ValueError("reasoning.enabled conflicts with reasoning.effort")
    for choice, value in native_values:
        if effort == value:
            options["reasoning_effort"] = choice
            return
    raise ValueError(f"Unsupported Mistral reasoning effort: {effort!r}")


def prepare_request(options: dict[str, Any], capability: Any, validate: Callable) -> dict[str, Any]:
    """Validate generation settings with the owning builder's capability registry."""
    _normalize_native_reasoning(options, capability.reasoning.native_values)
    native = options.pop("reasoning", {})
    task_fields = {"provider", "timeout", "response_format", "tools", "tool_choice"}
    transport = {key: options.pop(key) for key in options.keys() & task_fields}
    request = validate("openrouter", capability.model, options)
    if "exclude" in native:
        effort = request.pop("reasoning_effort", capability.reasoning.default)
        request["reasoning"] = {"effort": capability.reasoning.native_value(effort), "exclude": native["exclude"]}
    return {**request, **transport}
