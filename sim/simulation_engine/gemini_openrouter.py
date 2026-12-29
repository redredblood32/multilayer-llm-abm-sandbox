"""Gemini 3.8 Flash wire settings shared by the simulation and Designer.

https://openrouter.ai/api/v1/models/google/gemini-3.8-flash/endpoints
https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/guides/gemini-3-8-flash
"""

from typing import Any

GEMINI_38_FLASH = "google/gemini-3.8-flash"
MAX_OUTPUT_TOKENS = 65536
GENERATION_FIELDS = frozenset({"max_tokens", "seed"})


def prepare_gemini_flash_options(options: dict[str, Any], reasoning: Any) -> dict[str, Any]:
    """Validate before transport, preserving structured-output and routing options."""
    prepared = dict(options)
    native = prepared.pop("reasoning", {})
    if not isinstance(native, dict) or set(native) - {"effort", "enabled", "exclude"}:
        raise ValueError("Gemini 3.8 Flash reasoning accepts effort, enabled and exclude only")
    if native.get("enabled", True) is not True:
        raise ValueError("Gemini 3.8 Flash reasoning cannot be disabled")
    if "exclude" in native and not isinstance(native["exclude"], bool):
        raise ValueError("reasoning.exclude must be a boolean")
    if "effort" in native and "reasoning_effort" in prepared:
        raise ValueError("Use either canonical reasoning_effort or native reasoning.effort")
    effort = prepared.pop("reasoning_effort", native.get("effort", reasoning.default))
    transport = {"provider", "response_format", "tools", "tool_choice", "parallel_tool_calls"}
    unknown = prepared.keys() - GENERATION_FIELDS - transport
    if unknown:
        raise ValueError(f"Unsupported request settings for {GEMINI_38_FLASH}: {sorted(unknown)}")
    if "max_tokens" in prepared:
        tokens = prepared["max_tokens"]
        if type(tokens) is not int or not 1 <= tokens <= MAX_OUTPUT_TOKENS:
            raise ValueError(f"max_tokens must be an integer from 1 through {MAX_OUTPUT_TOKENS}")
    if "seed" in prepared and (type(prepared["seed"]) is not int or prepared["seed"] < 1):
        raise ValueError("seed must be a positive integer")
    prepared["reasoning"] = {**native, "effort": reasoning.native_value(effort)}
    return prepared
