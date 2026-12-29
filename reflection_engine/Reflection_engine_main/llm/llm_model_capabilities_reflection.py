"""Reflection-owned LLM catalogue and locked configuration contract.

The catalogue deliberately references the simulation engine's canonical model
capabilities. This keeps provider/model availability, reasoning mappings, and
structured-output behaviour identical while giving reflection its own
configuration schema and validation boundary.

Configuration contract: one locked descriptor per reflection role. At
orchestrator level ``options["llm_configuration"]`` holds the full multi-role
bundle and the flat option keys mirror the primary role; in role-scoped views
produced by :func:`llm_options_for_role` it is a bare role descriptor.
:func:`llm_options_for_role` is the only sanctioned producer of leaf views.
"""

from __future__ import annotations

import copy
import sys
from typing import Any

try:
    import simulation_engine  # noqa: F401
except ModuleNotFoundError:  # Repository-root execution exposes it as sim.simulation_engine.
    from sim import simulation_engine as _simulation_engine

    sys.modules.setdefault("simulation_engine", _simulation_engine)

from simulation_engine.llm.llm_model_capabilities_sim_engine import (
    ASYNC_PROVIDERS,
    MODEL_CAPABILITIES,
    ModelCapability,
    ReasoningCapability,
    get_model_capability,
    generation_defaults_for_model,
    generation_fields_for_model,
    is_qwen38_model,
    uses_model_specific_controls,
    model_aliases_by_provider,
    provider_model_map,
    provider_models,
    parameter_bounds_for_model,
    reasoning_budget_supported,
    request_fields_for_model,
    validate_sim_engine_llm_descriptor,
    validate_ollama_thinking_metadata,
    validate_model_request_kwargs,
)


REFLECTION_LLM_SCHEMA_VERSION = "reflection_llm_configuration"
REFLECTION_LLM_ROLES = ("signal_decomposition", "consolidation")
PRIMARY_REFLECTION_LLM_ROLE = "signal_decomposition"
DEFAULT_PROVIDER = "openrouter"
DEFAULT_MODEL = "deepseek/deepseek-v4-pro"
DEFAULT_TIMEOUT = 120
DEFAULT_CONCURRENT_REQUESTS = 8
MAX_OPENROUTER_CONCURRENT_REQUESTS = 30
DEFAULT_REQUEST_KWARGS = {
    "temperature": 0.0,
    "max_tokens": 10000,
    "top_p": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "reasoning_effort": "xhigh",
}


def validate_reflection_llm_descriptor(
    descriptor: Any,
    *,
    label: str = "Reflection LLM descriptor",
) -> dict[str, Any]:
    """Validate one credential-free descriptor against the shared catalogue."""

    if not isinstance(descriptor, dict):
        raise TypeError(f"{label} must be a dictionary")
    concurrency = descriptor.get("concurrent_requests")
    if isinstance(concurrency, bool) or not isinstance(concurrency, int):
        raise TypeError(f"{label}.concurrent_requests must be an integer")

    # Reuse the simulation catalogue and request-parameter validation without
    # inheriting its intentionally fixed single-request runtime policy.
    validation_copy = copy.deepcopy(descriptor)
    validation_copy["concurrent_requests"] = 1
    normalized = validate_sim_engine_llm_descriptor(
        validation_copy,
        label=label,
    )
    provider = normalized["provider"]
    if provider == "openrouter":
        if not 1 <= concurrency <= MAX_OPENROUTER_CONCURRENT_REQUESTS:
            raise ValueError(
                f"{label}.concurrent_requests must be from 1 through "
                f"{MAX_OPENROUTER_CONCURRENT_REQUESTS} for OpenRouter"
            )
    elif concurrency != 1:
        raise ValueError(
            f"{label}.concurrent_requests must equal 1 for {provider}"
        )
    normalized["concurrent_requests"] = concurrency
    return normalized


def validate_reflection_llm_configuration(configuration: Any) -> dict[str, Any]:
    """Validate the one canonical multi-role LLM configuration bundle."""

    if not isinstance(configuration, dict):
        raise TypeError("Reflection LLM configuration must be a dictionary")
    schema = configuration.get("schema")
    expected = {"schema", *REFLECTION_LLM_ROLES, "all_locked"}
    # Older immutable execution bundles retain their unused report descriptor.
    # Accept it without validating credentials or rewriting stored identities.
    extra = set(configuration) - expected - {"report", "labelling_codebook"}
    missing = expected - set(configuration)
    if extra or missing:
        raise ValueError(
            "Reflection LLM configuration fields are invalid; "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )
    if schema != REFLECTION_LLM_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported Reflection LLM configuration schema; expected "
            f"{REFLECTION_LLM_SCHEMA_VERSION}"
        )
    if configuration.get("all_locked") is not True:
        raise ValueError("Reflection LLM configuration must be locked")

    role_descriptors = {
        role: configuration.get(role) for role in REFLECTION_LLM_ROLES
    }

    normalized: dict[str, Any] = {"schema": REFLECTION_LLM_SCHEMA_VERSION}
    for role in REFLECTION_LLM_ROLES:
        normalized[role] = validate_reflection_llm_descriptor(
            role_descriptors[role],
            label=f"{role} LLM descriptor",
        )
    # Derived from successful validation; never trust a truthy input alone.
    normalized["all_locked"] = True
    if "labelling_codebook" in configuration:
        from ..labelling_codebook import LabellingCodebook
        normalized["labelling_codebook"] = LabellingCodebook(configuration["labelling_codebook"]).document
    if "report" in configuration:
        normalized["report"] = copy.deepcopy(configuration["report"])
    return copy.deepcopy(normalized)


def coerce_reflection_llm_descriptor(
    value: Any,
    *,
    label: str = "Reflection LLM descriptor",
) -> dict[str, Any]:
    """Validate a bare role descriptor.

    Single-model consumers (locked clients, async sessions) are role-scoped in
    the canonical schema; handing them the multi-role bundle is a wiring bug,
    so it fails fast with an actionable message.
    """

    if isinstance(value, dict) and value.get("schema") == REFLECTION_LLM_SCHEMA_VERSION:
        raise ValueError(
            f"{label} received a multi-role reflection configuration; pass one "
            f"role's descriptor (bundle['<role>']) instead"
        )
    if isinstance(value, dict) and "schema" in value:
        raise ValueError(
            f"{label} received a configuration bundle; pass one role's "
            "descriptor instead"
        )
    return validate_reflection_llm_descriptor(value, label=label)


def llm_options_from_reflection_configuration(
    configuration: Any,
    *,
    role: str = PRIMARY_REFLECTION_LLM_ROLE,
) -> dict[str, Any]:
    """Translate the locked UI bundle into the pipeline's compatibility options.

    The returned view is orchestrator-shaped: ``llm_configuration`` keeps the
    full multi-role bundle and the flat keys mirror ``role`` (the primary role
    by default).
    """

    normalized = validate_reflection_llm_configuration(configuration)
    if role not in REFLECTION_LLM_ROLES:
        raise ValueError(
            f"Unknown reflection LLM role {role!r}; expected one of "
            f"{list(REFLECTION_LLM_ROLES)}"
        )
    descriptor = normalized[role]
    request_kwargs = copy.deepcopy(descriptor["request_kwargs"])
    return {
        "llm_configuration": normalized,
        **({"labelling_codebook": normalized["labelling_codebook"]} if "labelling_codebook" in normalized else {}),
        "timeout": descriptor["timeout"],
        "max_tokens": request_kwargs.get("max_tokens"),
        "request_kwargs": request_kwargs,
        "concurrent_requests": descriptor["concurrent_requests"],
    }


def llm_options_for_role(options: dict[str, Any], role: str) -> dict[str, Any]:
    """Return a role-scoped leaf view of orchestrator options.

    The leaf view keeps every base option (injected callables, retry delays,
    config paths) and replaces ``llm_configuration`` with the bare role
    descriptor plus the flat model keys mirroring that role, so agent classes
    can keep reading flat option keys unchanged.
    """

    if role not in REFLECTION_LLM_ROLES:
        raise ValueError(
            f"Unknown reflection LLM role {role!r}; expected one of "
            f"{list(REFLECTION_LLM_ROLES)}"
        )
    configuration = options.get("llm_configuration")
    if not isinstance(configuration, dict) or "schema" not in configuration:
        return dict(options)
    normalized = validate_reflection_llm_configuration(configuration)
    descriptor = normalized[role]
    request_kwargs = copy.deepcopy(descriptor["request_kwargs"])
    view = dict(options)
    view["llm_configuration"] = copy.deepcopy(descriptor)
    view["timeout"] = descriptor["timeout"]
    view["max_tokens"] = request_kwargs.get("max_tokens")
    view["request_kwargs"] = request_kwargs
    view["concurrent_requests"] = descriptor["concurrent_requests"]
    return view


def default_reflection_llm_descriptor(
    *,
    api_key_status: str = "available",
) -> dict[str, Any]:
    """Return the documented default descriptor, primarily for tests/restoration."""

    return {
        "provider": DEFAULT_PROVIDER,
        "model": DEFAULT_MODEL,
        "timeout": DEFAULT_TIMEOUT,
        "request_kwargs": copy.deepcopy(DEFAULT_REQUEST_KWARGS),
        "concurrent_requests": DEFAULT_CONCURRENT_REQUESTS,
        "api_key_status": api_key_status,
    }


def default_reflection_llm_configuration(
    *,
    api_key_status: str = "available",
) -> dict[str, Any]:
    """Return the validated default bundle with one descriptor per role."""

    return validate_reflection_llm_configuration(
        {
            "schema": REFLECTION_LLM_SCHEMA_VERSION,
            **{
                role: default_reflection_llm_descriptor(
                    api_key_status=api_key_status,
                )
                for role in REFLECTION_LLM_ROLES
            },
            "all_locked": True,
        }
    )


__all__ = [
    "ASYNC_PROVIDERS",
    "DEFAULT_CONCURRENT_REQUESTS",
    "DEFAULT_MODEL",
    "DEFAULT_PROVIDER",
    "DEFAULT_REQUEST_KWARGS",
    "DEFAULT_TIMEOUT",
    "MAX_OPENROUTER_CONCURRENT_REQUESTS",
    "MODEL_CAPABILITIES",
    "ModelCapability",
    "PRIMARY_REFLECTION_LLM_ROLE",
    "REFLECTION_LLM_ROLES",
    "REFLECTION_LLM_SCHEMA_VERSION",
    "ReasoningCapability",
    "coerce_reflection_llm_descriptor",
    "default_reflection_llm_configuration",
    "default_reflection_llm_descriptor",
    "get_model_capability",
    "generation_defaults_for_model",
    "generation_fields_for_model",
    "is_qwen38_model",
    "uses_model_specific_controls",
    "llm_options_for_role",
    "llm_options_from_reflection_configuration",
    "model_aliases_by_provider",
    "provider_model_map",
    "provider_models",
    "parameter_bounds_for_model",
    "reasoning_budget_supported",
    "request_fields_for_model",
    "validate_reflection_llm_configuration",
    "validate_reflection_llm_descriptor",
    "validate_ollama_thinking_metadata",
    "validate_model_request_kwargs",
]
