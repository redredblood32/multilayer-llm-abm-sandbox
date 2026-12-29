"""Mistral 4 contracts shared by the simulation, Designer and Reflection routers.

OpenRouter's model endpoint records give the completion limits and supported
parameters. Live chat-completions probes on 2026-11-24 with require_parameters
accepted low, medium and high for Large 4. The provider rejected none (HTTP 400),
despite its presence in OpenRouter's model catalog.
https://openrouter.ai/api/v1/models/mistralai/mistral-large-4-0/endpoints
https://openrouter.ai/api/v1/models/mistralai/mistral-small-2603/endpoints
https://docs.mistral.ai/inference/conversations/reasoning
"""

from typing import Any


MISTRAL_LARGE_4 = "mistralai/mistral-large-4-0"
MISTRAL_SMALL_4 = "mistralai/mistral-small-2603"
MISTRAL_OUTPUT_LIMITS = {MISTRAL_LARGE_4: 262144, MISTRAL_SMALL_4: 209715}
MISTRAL_EFFORTS = {
    MISTRAL_LARGE_4: {"low": "low", "medium": "medium", "high": "high"},
    MISTRAL_SMALL_4: {"off": "none", "high": "high"},
}
MISTRAL_DEFAULT_EFFORT = {MISTRAL_LARGE_4: "high", MISTRAL_SMALL_4: "off"}
MISTRAL_GENERATION_FIELDS = frozenset({
    "temperature", "top_p", "max_tokens", "stop", "seed", "frequency_penalty", "presence_penalty",
})


def _native_reasoning(model: str, options: dict[str, Any]) -> dict[str, Any]:
    native = options.pop("reasoning", {})
    efforts = MISTRAL_EFFORTS[model]
    if not isinstance(native, dict) or set(native) - {"effort", "enabled", "exclude"}:
        raise ValueError(f"{model} reasoning supports effort, enabled and exclude only")
    for name in ("enabled", "exclude"):
        if name in native and not isinstance(native[name], bool):
            raise ValueError(f"reasoning.{name} must be a boolean")

    if "reasoning_effort" in options:
        if "effort" in native or "enabled" in native:
            raise ValueError("Supply reasoning_effort or a native reasoning selection")
        selection = str(options.pop("reasoning_effort")).strip().lower()
        if selection not in efforts:
            raise ValueError(f"{model} reasoning_effort must be one of {tuple(efforts)}")
        effort = efforts[selection]
    else:
        effort = native.get("effort", efforts[MISTRAL_DEFAULT_EFFORT[model]])
        if "enabled" in native:
            if "effort" not in native:
                effort = "high" if native["enabled"] else "none"
            elif native["enabled"] != (effort != "none"):
                raise ValueError("reasoning.enabled conflicts with reasoning.effort")
        if effort not in efforts.values():
            raise ValueError(f"{model} reasoning.effort must be one of {tuple(efforts.values())}")
    result = {"effort": effort}
    if "exclude" in native:
        result["exclude"] = native["exclude"]
    return result


def prepare_mistral_options(model: str, options: dict[str, Any]) -> dict[str, Any]:
    """Validate generation settings and return a detached OpenRouter option map."""
    prepared = dict(options)
    reasoning = _native_reasoning(model, prepared)
    transport = {"provider", "response_format", "tools", "tool_choice"}
    unknown = prepared.keys() - MISTRAL_GENERATION_FIELDS - transport
    if unknown:
        raise ValueError(f"Unsupported request settings for {model}: {sorted(unknown)}")
    for field, (lower, upper) in {
        "temperature": (0, 2), "top_p": (0, 1),
        "frequency_penalty": (-2, 2), "presence_penalty": (-2, 2),
        "max_tokens": (1, MISTRAL_OUTPUT_LIMITS[model]),
    }.items():
        if field in prepared:
            value = prepared[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not lower <= value <= upper:
                raise ValueError(f"{field} must be between {lower} and {upper} for {model}")
            if field == "max_tokens" and not isinstance(value, int):
                raise ValueError("max_tokens must be an integer")
    if "seed" in prepared:
        seed = prepared["seed"]
        if type(seed) is not int or seed <= 0:
            raise ValueError("seed must be a positive integer")
    if "stop" in prepared:
        stop = prepared["stop"]
        if not isinstance(stop, list) or not stop or any(not isinstance(s, str) or not s.strip() for s in stop):
            raise ValueError("stop must be a non-empty list of strings")
    routing = prepared.get("provider", {})
    if not isinstance(routing, dict):
        raise ValueError("OpenRouter provider routing must be a dictionary")
    prepared["provider"] = {**routing, "require_parameters": True}
    prepared["reasoning"] = reasoning
    return prepared
