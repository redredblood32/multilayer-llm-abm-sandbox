"""Namespaced, role-per-tab Streamlit LLM panels owned by the Reflection Engine.

Mirrors the simulation engine's multi-tab panel language: one reusable
role-parameterized panel renders a complete provider/model/params lock state
machine, and the tab wrapper calls it once per reflection role
(signal decomposition and consolidation).
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import requests
import streamlit as st

from .final_answer_boundary import (
    BOUNDARY_MODEL,
    POLICY as FINAL_ANSWER_BOUNDARY_POLICY,
)
from .llm_model_capabilities_reflection import (
    DEFAULT_CONCURRENT_REQUESTS,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    DEFAULT_REQUEST_KWARGS,
    MAX_OPENROUTER_CONCURRENT_REQUESTS,
    REFLECTION_LLM_ROLES,
    REFLECTION_LLM_SCHEMA_VERSION,
    get_model_capability,
    generation_defaults_for_model,
    generation_fields_for_model,
    is_qwen38_model,
    uses_model_specific_controls,
    parameter_bounds_for_model,
    reasoning_budget_supported,
    provider_model_map,
    request_fields_for_model,
    validate_reflection_llm_configuration,
    validate_reflection_llm_descriptor,
    validate_ollama_thinking_metadata,
)


CONFIG_DIR = Path(__file__).resolve().parents[2] / "llm API"
PROVIDER_DISPLAY_MAP = {
    "Ollama": "ollama",
    "OpenAI": "openai",
    "OpenRouter": "openrouter",
}
PROVIDER_MODELS = provider_model_map()
OPENAI_OPENROUTER_PARAMS = [
    "temperature",
    "max_tokens",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "stop",
]
OLLAMA_PARAMS = ["temperature", "max_tokens", "top_p", "seed"]

REFLECTION_LLM_ROLE_NAMESPACES = {
    "signal_decomposition": "reflection_signal_decomposition",
    "consolidation": "reflection_consolidation",
}
REFLECTION_LLM_ROLE_LABELS = [
    ("signal_decomposition", "Response Analysis"),
    ("consolidation", "Theme Grouping"),
]
ROLE_DESCRIPTIONS = {
    "signal_decomposition": "Extracts evidence and detailed themes from each response.",
}
ROLE_LLM_DEFAULTS: dict[str, dict[str, Any]] = {
    role: {
        "default_provider": DEFAULT_PROVIDER,
        "default_model": DEFAULT_MODEL,
        "default_request_kwargs": copy.deepcopy(DEFAULT_REQUEST_KWARGS),
        "default_reasoning_effort": "xhigh",
    }
    for role in REFLECTION_LLM_ROLES
}


def _suffix(namespace: str) -> str:
    normalized = str(namespace or "").strip()
    if not normalized:
        raise ValueError("LLM panel namespace must be non-empty")
    return re.sub(r"[^A-Za-z0-9_]+", "_", normalized).strip("_")


def _key(base: str, namespace: str) -> str:
    return f"{base}_{_suffix(namespace)}"


def _state_keys(namespace: str) -> dict[str, str]:
    return {
        "provider_locked": _key("provider_locked", namespace),
        "locked_provider": _key("locked_provider", namespace),
        "llm_locked": _key("llm_locked", namespace),
        "payload": _key("llm_payload_descriptor", namespace),
        "locked": _key("llm_config_locked", namespace),
        "ollama_ok": _key("ollama_connection_ok", namespace),
        "ollama_message": _key("ollama_connection_msg", namespace),
        "concurrency": _key("llm_concurrent_requests", namespace),
    }


def _init_state(
    namespace: str,
    concurrency_default: int = DEFAULT_CONCURRENT_REQUESTS,
) -> dict[str, str]:
    keys = _state_keys(namespace)
    defaults = {
        keys["provider_locked"]: False,
        keys["locked_provider"]: None,
        keys["llm_locked"]: False,
        keys["payload"]: {},
        keys["locked"]: None,
        keys["ollama_ok"]: None,
        keys["ollama_message"]: "",
        keys["concurrency"]: max(
            1,
            min(
                MAX_OPENROUTER_CONCURRENT_REQUESTS,
                int(concurrency_default or 1),
            ),
        ),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    return keys


def _provider_path(provider: str) -> Path:
    return CONFIG_DIR / f"{provider}.json"


def _read_provider_config(provider: str) -> dict[str, Any]:
    path = _provider_path(provider)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid JSON object in {path}")
    return value


def _write_provider_config(provider: str, config: dict[str, Any]) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path = _provider_path(provider)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)


def _test_ollama_connection(
    host: str, model: str | None = None, reasoning_effort: str = "xhigh",
) -> tuple[bool, str]:
    try:
        response = requests.get(str(host).rstrip("/"), timeout=5)
    except requests.RequestException as exc:
        return False, "Check that Ollama is running and the address is correct."
    if response.status_code >= 400:
        return False, "Check the Ollama address and access settings."
    if model and is_qwen38_model("ollama", model):
        try:
            shown = requests.post(
                str(host).rstrip("/") + "/api/show",
                json={"model": model}, timeout=5,
            )
            shown.raise_for_status()
            validate_ollama_thinking_metadata(model, shown.json(), reasoning_effort)
        except (requests.RequestException, ValueError, TypeError) as exc:
            return False, "thinking.values incompatible" if "thinking.values" in str(exc) else "model verification unavailable"
        return True, "The model supports the selected thinking mode."
    return True, "Ollama is available."


def _generation_scope(provider: str, model: str, mode: str) -> str:
    """Keep model presets and edits independent across models and thinking modes."""

    if not uses_model_specific_controls(provider, model):
        return provider
    return f"{provider}_{re.sub(r'[^a-z0-9]+', '_', model.lower())}_{mode}"


def _remembered_values(namespace: str, scope: str) -> dict[str, Any]:
    # Streamlit removes widget state while a model/mode is hidden. A separate
    # non-widget cache preserves deliberate edits when the user returns to it.
    cache = st.session_state.setdefault(_key("generation_values", namespace), {})
    return cache.setdefault(scope, {})


def _lock_provider(namespace: str, provider: str) -> None:
    keys = _state_keys(namespace)
    st.session_state[keys["provider_locked"]] = True
    st.session_state[keys["locked_provider"]] = provider


def _unlock_provider(namespace: str) -> None:
    keys = _state_keys(namespace)
    st.session_state[keys["provider_locked"]] = False
    st.session_state[keys["locked_provider"]] = None


def _lock_llm(namespace: str) -> None:
    keys = _state_keys(namespace)
    descriptor = validate_reflection_llm_descriptor(
        copy.deepcopy(st.session_state[keys["payload"]])
    )
    if descriptor["provider"] == "ollama" and is_qwen38_model("ollama", descriptor["model"]):
        config = _read_provider_config("ollama")
        ok, message = _test_ollama_connection(
            str(config.get("host") or "http://localhost:11434"),
            descriptor["model"], descriptor["request_kwargs"].get("reasoning_effort", "xhigh"),
        )
        st.session_state[keys["ollama_ok"]] = ok
        st.session_state[keys["ollama_message"]] = message
        if not ok:
            st.badge("Check the model and thinking mode", color="red")
            return
    st.session_state[keys["llm_locked"]] = True
    st.session_state[keys["locked"]] = descriptor


def _unlock_llm(namespace: str) -> None:
    keys = _state_keys(namespace)
    st.session_state[keys["llm_locked"]] = False
    st.session_state[keys["locked"]] = None


def reset_llm_config_panel_reflection(namespace: str) -> None:
    """Remove one role panel's state and widget keys; credentials are retained."""

    suffix = _suffix(namespace)
    for key in list(st.session_state.keys()):
        if str(key).endswith(f"_{suffix}"):
            del st.session_state[key]


def reset_reflection_llm_configuration_state() -> None:
    """Remove every Reflection role panel state; credential files are retained."""

    suffixes = [
        _suffix(REFLECTION_LLM_ROLE_NAMESPACES[role])
        for role in REFLECTION_LLM_ROLES
    ]
    for key in list(st.session_state.keys()):
        if any(str(key).endswith(f"_{suffix}") for suffix in suffixes):
            del st.session_state[key]


def _render_parameter(
    name: str,
    *,
    namespace: str,
    provider: str,
    disabled: bool,
    default: Any = None,
    scope: str | None = None,
    bounds: dict[str, tuple[Any, Any]] | None = None,
) -> tuple[str, Any] | None:
    key = _key(f"param_{scope or provider}_{name}", namespace)
    bounds = bounds or {}
    if name == "temperature":
        return name, float(
            st.slider(
                "Temperature",
                float(bounds.get(name, (0.0, 2.0))[0]),
                float(bounds.get(name, (0.0, 2.0))[1]),
                float(1.0 if default is None else default),
                0.05,
                key=key,
                disabled=disabled,
                help="Controls response variation. Lower values are more consistent.",
            )
        )
    if name == "max_tokens":
        return name, int(
            st.number_input(
                "Maximum output tokens",
                min_value=1,
                max_value=int(bounds.get(name, (1, 131072))[1]),
                value=int(4096 if default is None else default),
                step=256,
                key=key,
                disabled=disabled,
                help="Maximum tokens the model can return for one request.",
            )
        )
    if name == "top_p":
        return name, float(
            st.slider(
                "Top-p",
                0.0,
                1.0,
                float(1.0 if default is None else default),
                0.01,
                key=key,
                disabled=disabled,
                help="Limits token selection to the most likely cumulative probability mass.",
            )
        )
    if name in {"presence_penalty", "frequency_penalty"}:
        return name, float(
            st.slider(
                "Presence penalty" if name == "presence_penalty" else "Frequency penalty",
                float(bounds.get(name, (-2.0, 2.0))[0]),
                float(bounds.get(name, (-2.0, 2.0))[1]),
                float(0.0 if default is None else default),
                0.1,
                key=key,
                disabled=disabled,
                help=(
                    "Discourages repeating topics already introduced."
                    if name == "presence_penalty"
                    else "Discourages repeating the same tokens."
                ),
            )
        )
    if name in {"top_k", "min_p", "repetition_penalty"}:
        fallback = {"top_k": (0, 1000, 20), "min_p": (0.0, 1.0, 0.0),
                    "repetition_penalty": (0.0, 2.0, 1.0)}[name]
        low, high = bounds.get(name, fallback[:2])
        integer = name == "top_k"
        cast = int if integer else float
        return name, cast(st.number_input(
            {"top_k": "Top-k", "min_p": "Min-p", "repetition_penalty": "Repetition penalty"}[name],
            min_value=cast(low), max_value=cast(high),
            value=cast(fallback[2] if default is None else default),
            step=1 if integer else 0.05, key=key, disabled=disabled,
        ))
    if name == "seed":
        value = int(
            st.number_input(
                "Random seed",
                min_value=0,
                value=int(0 if default is None else default),
                step=1,
                key=key,
                disabled=disabled,
                help="Use 0 for the provider default; a fixed value may improve repeatability.",
            )
        )
        return (name, value) if value > 0 else None
    if name == "stop":
        default_text = (
            ", ".join(str(item) for item in default)
            if isinstance(default, list)
            else str(default or "")
        )
        value = st.text_input(
            "Stop sequences",
            value=default_text,
            key=key,
            disabled=disabled,
            help="Comma-separated text sequences that end generation.",
        )
        tokens = [item.strip() for item in value.split(",") if item.strip()]
        return (name, tokens) if tokens else None
    return None


def render_reflection_role_panel(
    title: str,
    *,
    namespace: str,
    description: str = "",
    show_concurrency: bool = True,
    concurrent_requests_default: int = DEFAULT_CONCURRENT_REQUESTS,
    concurrency_help: str = "",
    default_provider: str | None = None,
    default_model: str | None = None,
    default_request_kwargs: dict[str, Any] | None = None,
    default_reasoning_effort: str | None = None,
    fixed_concurrent_requests: int | None = None,
) -> dict[str, Any] | None:
    """Render one independent per-role provider/model lock state machine."""

    keys = _init_state(namespace, concurrent_requests_default)
    request_defaults = dict(default_request_kwargs or {})
    # The tab already shows the title, so only the description is rendered.
    del title
    if description:
        st.caption(description)

    fully_locked = bool(st.session_state[keys["llm_locked"]])
    # Stacked rather than side by side: a narrow provider column wrapped
    # its labels and clipped the key badge.
    provider_column, model_column = st.container(), st.container()
    with provider_column:
        select_column, key_column = st.columns(2)
        displays = list(PROVIDER_DISPLAY_MAP)
        default_index = next(
            (
                index
                for index, display in enumerate(displays)
                if PROVIDER_DISPLAY_MAP[display] == default_provider
            ),
            0,
        )
        display = select_column.selectbox(
            "Provider",
            displays,
            index=default_index,
            disabled=bool(st.session_state[keys["provider_locked"]])
            or fully_locked,
            key=_key("provider_selectbox", namespace),
            help="The service that runs the selected model.",
        )
        provider = PROVIDER_DISPLAY_MAP[display]
        provider_config = _read_provider_config(provider)
        existing_key = str(provider_config.get("apikey", "")).strip()
        supplied_key = key_column.text_input(
            f"{display} API key",
            value="",
            type="password",
            placeholder="Saved key in use" if existing_key else "Enter API key",
            disabled=bool(st.session_state[keys["provider_locked"]])
            or fully_locked,
            key=_key(f"api_key_{provider}", namespace),
            help=f"API key used to connect to {display}.",
        )
        if supplied_key.strip() and supplied_key.strip() != existing_key:
            provider_config["apikey"] = supplied_key.strip()
            _write_provider_config(provider, provider_config)
            existing_key = supplied_key.strip()
            st.badge(
                "API key saved",
                color="green",
                icon=":material/key:",
            )

        if provider == "ollama":
            host = st.text_input(
                "Ollama host",
                value=str(provider_config.get("host") or "http://localhost:11434"),
                disabled=bool(st.session_state[keys["provider_locked"]])
                or fully_locked,
                key=_key("ollama_host", namespace),
                help="Address of the Ollama service used to run this model.",
            )
            if host.strip() != str(provider_config.get("host") or "").strip():
                provider_config["host"] = host.strip()
                _write_provider_config(provider, provider_config)
                st.session_state[keys["ollama_ok"]] = None
            if st.button(
                "Test connection",
                disabled=bool(st.session_state[keys["provider_locked"]])
                or fully_locked,
                key=_key("test_ollama", namespace),
                help="Check that the Ollama service can be reached.",
            ):
                selected = st.session_state.get(_key("model_selectbox_ollama", namespace))
                payload = st.session_state.get(keys["payload"], {})
                selected_mode = payload.get("request_kwargs", {}).get("reasoning_effort", "xhigh")
                ok, message = _test_ollama_connection(host, selected, selected_mode)
                st.session_state[keys["ollama_ok"]] = ok
                st.session_state[keys["ollama_message"]] = message
            if st.session_state[keys["ollama_ok"]] is True:
                st.badge(
                    "Connected",
                    color="green",
                    icon=":material/check_circle:",
                )
            elif st.session_state[keys["ollama_ok"]] is False:
                st.badge(
                    "Connection failed",
                    color="red",
                    icon=":material/error:",
                )

        provider_ready = provider == "ollama" or bool(existing_key)
        if not st.session_state[keys["provider_locked"]]:
            st.button(
                "Confirm provider",
                disabled=not provider_ready or fully_locked,
                key=_key("lock_provider", namespace),
                on_click=_lock_provider,
                args=(namespace, provider),
                use_container_width=True,
                help="Confirm this provider before choosing its model.",
            )
        else:
            st.button(
                "Change provider",
                disabled=fully_locked,
                key=_key("unlock_provider", namespace),
                on_click=_unlock_provider,
                args=(namespace,),
                use_container_width=True,
                help="Change the service used to run this analysis stage.",
            )

    with model_column:
        locked_provider = st.session_state[keys["locked_provider"]]
        if st.session_state[keys["provider_locked"]] and locked_provider:
            models = PROVIDER_MODELS.get(locked_provider, [])
            model_memory = _remembered_values(namespace, f"model_{locked_provider}")
            preferred_model = model_memory.get("model", default_model)
            selected_model = st.selectbox(
                "Model",
                models,
                index=(
                    models.index(preferred_model)
                    if preferred_model in models
                    else 0
                ),
                disabled=fully_locked,
                key=_key(f"model_selectbox_{locked_provider}", namespace),
                help="The model used for this analysis stage.",
            )
            model_memory["model"] = selected_model
            request_kwargs: dict[str, Any] = {}
            reasoning_slot = st.container()
            advanced = st.expander("Advanced settings")
            capability = get_model_capability(locked_provider, selected_model)
            reasoning = capability.reasoning if capability is not None else None
            if reasoning is not None:
                requested = str(default_reasoning_effort or "").strip().lower()
                if selected_model == "google/gemini-3.8-flash" and selected_model != default_model:
                    requested = ""
                default_reasoning = (
                    requested
                    if requested in reasoning.choices
                    else reasoning.default
                )
                slug = re.sub(r"[^a-z0-9]+", "_", selected_model.lower())
                reasoning_cache = _remembered_values(namespace, f"reasoning_{locked_provider}_{slug}")
                default_reasoning = reasoning_cache.get("reasoning_effort", default_reasoning)
                if reasoning.mode == "toggle":
                    toggle_value = reasoning_slot.toggle(
                        "Reasoning",
                        value=(default_reasoning == "on"),
                        disabled=fully_locked,
                        key=_key(
                            f"reasoning_toggle_{locked_provider}_{slug}",
                            namespace,
                        ),
                        help="Enable the model's additional reasoning mode when supported.",
                    )
                    request_kwargs["reasoning_effort"] = (
                        "on" if toggle_value else "off"
                    )
                else:
                    request_kwargs["reasoning_effort"] = reasoning_slot.selectbox(
                        "Reasoning effort",
                        list(reasoning.choices),
                        index=list(reasoning.choices).index(default_reasoning),
                        disabled=fully_locked,
                        key=_key(
                            f"reasoning_{locked_provider}_{slug}",
                            namespace,
                        ),
                        help="Controls how much reasoning the model uses for this stage.",
                    )

            if reasoning is not None:
                reasoning_cache["reasoning_effort"] = request_kwargs["reasoning_effort"]

            mode = request_kwargs.get("reasoning_effort", "off")
            model_controls = uses_model_specific_controls(locked_provider, selected_model)
            scope = _generation_scope(locked_provider, selected_model, mode)
            remembered = _remembered_values(namespace, scope)
            defaults = dict(request_defaults)
            bounds = {}
            if capability and capability.max_output_tokens:
                bounds["max_tokens"] = (1, capability.max_output_tokens)
            if model_controls:
                defaults = {"max_tokens": request_defaults.get("max_tokens", 10000)}
                defaults.update(generation_defaults_for_model(locked_provider, selected_model, mode))
                parameters = generation_fields_for_model(locked_provider, selected_model)
                bounds = parameter_bounds_for_model(locked_provider, selected_model, mode)
                capability = get_model_capability(locked_provider, selected_model)
                if capability and capability.max_output_tokens:
                    bounds["max_tokens"] = (1, capability.max_output_tokens)
            else:
                parameters = request_fields_for_model(
                    locked_provider, selected_model,
                    OLLAMA_PARAMS if locked_provider == "ollama" else OPENAI_OPENROUTER_PARAMS,
                )
            if selected_model != default_model and capability and capability.max_output_tokens:
                inherited_limit = defaults.get("max_tokens")
                if inherited_limit is not None:
                    defaults["max_tokens"] = min(inherited_limit, capability.max_output_tokens)
            with advanced:
                for parameter in parameters:
                    optional = model_controls and (
                        (parameter not in defaults and parameter not in {"seed", "stop"})
                        or parameter in remembered.get("restored_omitted_fields", ())
                    )
                    enabled_key = f"enabled_{parameter}"
                    if optional:
                        enabled = st.checkbox(
                            f"Set {parameter.replace('_', ' ').capitalize()}",
                            value=bool(remembered.get(enabled_key, parameter in remembered)),
                            key=_key(f"optional_{scope}_{parameter}", namespace),
                            disabled=fully_locked,
                            help="Leave unchecked to use the provider's default.",
                        )
                        remembered[enabled_key] = enabled
                        if not enabled:
                            continue
                    rendered = _render_parameter(
                        parameter, namespace=namespace, provider=locked_provider,
                        disabled=fully_locked, default=remembered.get(parameter, defaults.get(parameter)),
                        scope=scope, bounds=bounds,
                    )
                    if rendered is not None:
                        name, value = rendered
                        request_kwargs[name] = value
                        remembered[name] = copy.deepcopy(value)
                if reasoning_budget_supported(locked_provider, selected_model) and mode != "off":
                    use_budget = st.checkbox(
                        "Set reasoning token budget",
                        value=bool(remembered.get("use_reasoning_budget", "reasoning_max_tokens" in remembered)),
                        disabled=fully_locked,
                        key=_key(f"budget_enabled_{scope}", namespace),
                    )
                    remembered["use_reasoning_budget"] = use_budget
                    if use_budget:
                        budget = int(st.number_input(
                            "Reasoning token budget", min_value=1,
                            max_value=int(bounds.get("reasoning_max_tokens", (1, 131072))[1]),
                            value=int(remembered.get("reasoning_max_tokens", 4096)),
                            disabled=fully_locked, key=_key(f"param_{scope}_reasoning_max_tokens", namespace),
                        ))
                        request_kwargs["reasoning_max_tokens"] = budget
                        remembered["reasoning_max_tokens"] = budget
                if locked_provider == "ollama" and is_qwen38_model(locked_provider, selected_model):
                    if st.button("Verify model thinking support", disabled=fully_locked,
                                 key=_key(f"verify_thinking_{scope}", namespace)):
                        ok, message = _test_ollama_connection(
                            str(provider_config.get("host") or "http://localhost:11434"),
                            selected_model, mode,
                        )
                        st.session_state[keys["ollama_ok"]] = ok
                        st.session_state[keys["ollama_message"]] = message
                        if ok:
                            st.badge("Model verified", color="green")
                        else:
                            st.badge("Check the model and thinking mode", color="red")

            if (
                locked_provider == "openrouter"
                and selected_model == BOUNDARY_MODEL
                and request_kwargs.get("reasoning_effort") == "on"
            ):
                request_kwargs["final_answer_boundary"] = (
                    FINAL_ANSWER_BOUNDARY_POLICY
                )

            timeout = int(
                advanced.number_input(
                    "Request timeout (seconds)",
                    min_value=10,
                    max_value=600,
                    value=120,
                    step=10,
                    disabled=fully_locked,
                    key=_key("timeout", namespace),
                    help="Maximum time to wait for each model request.",
                )
            )
            if fixed_concurrent_requests is not None:
                concurrent_requests = int(fixed_concurrent_requests)
                st.session_state[keys["concurrency"]] = concurrent_requests
                if show_concurrency:
                    advanced.number_input(
                        "Parallel requests",
                        min_value=concurrent_requests,
                        max_value=concurrent_requests,
                        value=concurrent_requests,
                        disabled=True,
                        key=_key("fixed_concurrency", namespace),
                        help="This stage runs one request at a time.",
                    )
            elif show_concurrency and locked_provider == "openrouter":
                concurrent_requests = int(
                    advanced.number_input(
                        "Parallel requests",
                        min_value=1,
                        max_value=MAX_OPENROUTER_CONCURRENT_REQUESTS,
                        value=int(st.session_state[keys["concurrency"]]),
                        step=1,
                        disabled=fully_locked,
                        key=keys["concurrency"],
                        help=(
                            concurrency_help
                            or (
                                "Maximum requests sent at the same time. Higher "
                                "values may be faster but can hit provider limits."
                            )
                        ),
                    )
                )
            else:
                concurrent_requests = 1
                st.session_state[keys["concurrency"]] = 1
                if show_concurrency:
                    advanced.number_input(
                        "Parallel requests",
                        min_value=1,
                        max_value=1,
                        value=1,
                        disabled=True,
                        key=_key("fixed_concurrency", namespace),
                        help=f"{locked_provider.title()} concurrency is fixed at 1.",
                    )
            stored_config = _read_provider_config(locked_provider)
            has_key = bool(str(stored_config.get("apikey", "")).strip())
            st.session_state[keys["payload"]] = {
                "provider": locked_provider,
                "model": selected_model,
                "timeout": timeout,
                "request_kwargs": request_kwargs,
                "concurrent_requests": concurrent_requests,
                "api_key_status": (
                    "available"
                    if has_key or locked_provider == "ollama"
                    else "missing"
                ),
            }
        else:
            st.caption("Confirm a provider to configure its model.")

    if not st.session_state[keys["llm_locked"]]:
        st.button(
            "Save model settings",
            disabled=not (
                st.session_state[keys["provider_locked"]]
                and isinstance(st.session_state[keys["payload"]], dict)
                and st.session_state[keys["payload"]].get("api_key_status")
                == "available"
            ),
            key=_key("lock_llm", namespace),
            on_click=_lock_llm,
            args=(namespace,),
            use_container_width=True,
            help="Save these settings so they cannot change during analysis.",
        )
    else:
        st.button(
            "Edit model settings",
            key=_key("unlock_llm", namespace),
            on_click=_unlock_llm,
            args=(namespace,),
            use_container_width=True,
            help="Allow changes to the saved model settings.",
        )
        st.badge(
            "Model settings saved",
            color="green",
            icon=":material/lock:",
        )

    locked = st.session_state[keys["locked"]]
    return copy.deepcopy(locked) if isinstance(locked, dict) else None


def render_reflection_llm_configuration() -> dict[str, Any]:
    """Render one independent panel per reflection role and bundle the locks."""

    tabs = st.tabs([label for _role, label in REFLECTION_LLM_ROLE_LABELS])
    descriptors: dict[str, dict[str, Any] | None] = {}
    for tab, (role, label) in zip(tabs, REFLECTION_LLM_ROLE_LABELS):
        with tab:
            descriptors[role] = render_reflection_role_panel(
                label,
                namespace=REFLECTION_LLM_ROLE_NAMESPACES[role],
                description=ROLE_DESCRIPTIONS.get(role, ""),
                concurrent_requests_default=DEFAULT_CONCURRENT_REQUESTS,
                show_concurrency=True,
                **ROLE_LLM_DEFAULTS[role],
            )
    bundle = {
        "schema": REFLECTION_LLM_SCHEMA_VERSION,
        **descriptors,
        "all_locked": all(
            descriptor is not None
            for descriptor in descriptors.values()
        ),
    }
    if bundle["all_locked"]:
        return validate_reflection_llm_configuration(bundle)
    return copy.deepcopy(bundle)


def get_locked_reflection_llm_configuration() -> dict[str, Any] | None:
    """Return the locked bundle from session state without rendering the panel."""

    descriptors: dict[str, dict[str, Any] | None] = {}
    for role in REFLECTION_LLM_ROLES:
        keys = _state_keys(REFLECTION_LLM_ROLE_NAMESPACES[role])
        descriptor = st.session_state.get(keys["locked"])
        descriptors[role] = (
            descriptor if isinstance(descriptor, dict) else None
        )
    if any(descriptor is None for descriptor in descriptors.values()):
        return None
    return validate_reflection_llm_configuration(
        {
            "schema": REFLECTION_LLM_SCHEMA_VERSION,
            **descriptors,
            "all_locked": True,
        }
    )


def _restore_locked_descriptor(
    namespace: str,
    descriptor: dict[str, Any],
) -> None:
    """Restore one validated descriptor and every widget value it owns."""

    reverse_provider = {
        provider: display for display, provider in PROVIDER_DISPLAY_MAP.items()
    }
    reset_llm_config_panel_reflection(namespace)
    keys = _init_state(namespace, int(descriptor.get("concurrent_requests") or 1))
    provider = descriptor["provider"]
    model = descriptor["model"]
    st.session_state[keys["provider_locked"]] = True
    st.session_state[keys["locked_provider"]] = provider
    st.session_state[keys["llm_locked"]] = True
    st.session_state[keys["payload"]] = copy.deepcopy(descriptor)
    st.session_state[keys["locked"]] = copy.deepcopy(descriptor)
    st.session_state[keys["concurrency"]] = int(
        descriptor["concurrent_requests"]
    )
    st.session_state[_key("provider_selectbox", namespace)] = (
        reverse_provider[provider]
    )
    st.session_state[_key(f"model_selectbox_{provider}", namespace)] = model
    st.session_state[_key("timeout", namespace)] = int(descriptor["timeout"])
    mode = descriptor["request_kwargs"].get("reasoning_effort", "off")
    scope = _generation_scope(provider, model, mode)
    remembered = _remembered_values(namespace, scope)
    remembered.update(copy.deepcopy(descriptor["request_kwargs"]))
    if uses_model_specific_controls(provider, model):
        # A saved omission also expresses a choice: do not apply fresh-model
        # presets after restoring and unlocking a sparse descriptor.
        remembered["restored_omitted_fields"] = list(
            set(generation_fields_for_model(provider, model)) - set(descriptor["request_kwargs"])
        )
    for name, value in descriptor["request_kwargs"].items():
        if name == "reasoning_effort":
            capability = get_model_capability(provider, model)
            slug = re.sub(r"[^a-z0-9]+", "_", model.lower())
            if (
                capability is not None
                and capability.reasoning is not None
                and capability.reasoning.mode == "toggle"
            ):
                reasoning_key = _key(
                    f"reasoning_toggle_{provider}_{slug}", namespace
                )
                st.session_state[reasoning_key] = (
                    str(value).strip().lower() == "on"
                )
            else:
                reasoning_key = _key(f"reasoning_{provider}_{slug}", namespace)
                st.session_state[reasoning_key] = value
        else:
            st.session_state[
                _key(f"param_{scope}_{name}", namespace)
            ] = ", ".join(value) if name == "stop" else copy.deepcopy(value)


def restore_reflection_llm_configuration_state(
    configuration: Any,
) -> dict[str, Any]:
    """Restore every role's namespaced lock state from a validated bundle."""

    normalized = validate_reflection_llm_configuration(configuration)
    reset_reflection_llm_configuration_state()
    for role in REFLECTION_LLM_ROLES:
        _restore_locked_descriptor(
            REFLECTION_LLM_ROLE_NAMESPACES[role],
            normalized[role],
        )
    return copy.deepcopy(normalized)


__all__ = [
    "CONFIG_DIR",
    "PROVIDER_DISPLAY_MAP",
    "PROVIDER_MODELS",
    "REFLECTION_LLM_ROLE_LABELS",
    "REFLECTION_LLM_ROLE_NAMESPACES",
    "get_locked_reflection_llm_configuration",
    "render_reflection_llm_configuration",
    "render_reflection_role_panel",
    "reset_llm_config_panel_reflection",
    "reset_reflection_llm_configuration_state",
    "restore_reflection_llm_configuration_state",
]
