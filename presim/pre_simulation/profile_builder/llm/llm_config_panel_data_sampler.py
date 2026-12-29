"""Data-sampler-specific Streamlit panel for LLM configuration.

Public entry point:
    render_llm_config_panel_data_sampler(
        title="Data Sampler Builder LLM Configuration",
        namespace="data_sampler",
    ) -> dict | None

This module intentionally mirrors ``llm_config_panel`` provider/model/request
behavior while keeping Streamlit state and widget keys isolated with the
``data_sampler`` suffix. Separate namespaces let Profile Builder lock provider
and model settings independently for rule review, viability checks and
profile generation.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import requests
import streamlit as st

from pre_simulation.profile_builder.llm.final_answer_boundary import (
    BOUNDARY_MODEL,
    POLICY as FINAL_ANSWER_BOUNDARY_POLICY,
)
from pre_simulation.profile_builder.llm.llm_model_capabilities_data_sampler import (
    ASYNC_PROVIDERS,
    BUILDER_REQUEST_PROFILE_CAPACITY,
    HOSTED_BUILDER_CONCURRENCY_DEFAULT,
    HOSTED_BUILDER_CONCURRENCY_MAX,
    get_model_capability,
    uses_model_specific_controls,
    validate_ollama_thinking_metadata,
    normalise_builder_concurrency,
    provider_model_map,
    request_fields_for_model,
)
from pre_simulation.profile_builder.llm.llm_router_data_sampler import (
    DataSamplerLLMRouter,
    DataSamplerOllamaProvider,
    DataSamplerOpenAIProvider,
)


from pre_simulation.profile_builder.llm.qwen38_controls import render_model_specific_controls

STATE_SUFFIX = "data_sampler"
CONFIG_DIR = Path(DataSamplerLLMRouter.DEFAULT_CONFIG_DIR)
PROVIDER_DISPLAY_MAP = {
    "Ollama": "ollama",
    "OpenAI": "openai",
    "OpenRouter": "openrouter",
}

PROVIDER_LOCKED_KEY = "provider_locked_data_sampler"
LOCKED_PROVIDER_KEY = "locked_provider_data_sampler"
LLM_LOCKED_KEY = "llm_locked_data_sampler"
LLM_PAYLOAD_DESCRIPTOR_KEY = "llm_payload_descriptor_data_sampler"
LLM_CONFIG_LOCKED_KEY = "llm_config_locked_data_sampler"
OLLAMA_CONNECTION_OK_KEY = "ollama_connection_ok_data_sampler"
OLLAMA_CONNECTION_MSG_KEY = "ollama_connection_msg_data_sampler"
OPENROUTER_CONCURRENT_REQUESTS_KEY = "openrouter_concurrent_requests_data_sampler"
LLM_CONCURRENT_REQUESTS_KEY = "llm_concurrent_requests_data_sampler"
PROVIDER_MODELS = provider_model_map()
_REQUEST_PARAM_ORDER = (
    "temperature",
    "max_tokens",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "stop",
)
OPENAI_OPENROUTER_PARAMS = [
    name for name in _REQUEST_PARAM_ORDER
    if name in DataSamplerOpenAIProvider.ALLOWED_REQUEST_KWARGS
]


def _get_ollama_params_for_model(model: str) -> list[str]:
    allowlist = DataSamplerOllamaProvider.MODEL_OPTION_ALLOWLIST.get(model, set())
    return [
        generic_name
        for generic_name, native_name in DataSamplerOllamaProvider.GENERIC_OPTION_MAP.items()
        if native_name in allowlist
    ]


def _read_provider_config(provider: str) -> dict:
    config_path = CONFIG_DIR / f"{provider}.json"
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def _write_provider_config(provider: str, config: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with (CONFIG_DIR / f"{provider}.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)


def _test_ollama_connection(host: str, model: str | None = None, reasoning_effort: str = "xhigh") -> tuple[bool, str]:
    try:
        url = host.rstrip("/").removesuffix("/api/generate")
        if not url.startswith(("http://", "https://")):
            url = "http://" + url
        response = requests.get(url, timeout=5)
        if response.status_code >= 400:
            return False, f"Host responded with HTTP {response.status_code}"
        if model == "qwen3.8:27b":
            config = _read_provider_config("ollama")
            headers = {"Content-Type": "application/json"}
            if str(config.get("apikey", "")).strip():
                headers["Authorization"] = "Bearer " + str(config["apikey"]).strip()
            shown = requests.post(url + "/api/show", json={"model": model}, headers=headers, timeout=10)
            shown.raise_for_status()
            validate_ollama_thinking_metadata(model, shown.json(), reasoning_effort)
            return True, "Connection successful; qwen3.8:27b supports off, low, medium, xhigh."
        return True, f"Connection successful (HTTP {response.status_code})"
    except (requests.RequestException, ValueError) as exc:
        return False, f"Connection/model verification failed: {exc}"


def _render_param_widget(param_name: str, widget_key_prefix: str, disabled: bool, max_tokens_limit: int = 131072):
    key = f"{widget_key_prefix}_{param_name}"
    if param_name == "temperature":
        return "temperature", st.slider(
            "Temperature", min_value=0.0, max_value=2.0, value=1.0,
            step=0.05, key=key, disabled=disabled,
            help="Controls randomness. Lower values are more deterministic.",
        )
    if param_name == "max_tokens":
        value = st.number_input(
            "Maximum response tokens", min_value=1, max_value=max_tokens_limit, value=4096,
            step=256, key=key, disabled=disabled,
            help="Maximum tokens generated per response.",
        )
        return "max_tokens", int(value)
    if param_name == "top_p":
        return "top_p", st.slider(
            "Top-p", min_value=0.0, max_value=1.0, value=1.0,
            step=0.01, key=key, disabled=disabled,
            help="Nucleus sampling threshold.",
        )
    if param_name == "presence_penalty":
        return "presence_penalty", st.slider(
            "Presence penalty", min_value=-2.0, max_value=2.0, value=0.0,
            step=0.1, key=key, disabled=disabled,
        )
    if param_name == "frequency_penalty":
        return "frequency_penalty", st.slider(
            "Frequency penalty", min_value=-2.0, max_value=2.0, value=0.0,
            step=0.1, key=key, disabled=disabled,
        )
    if param_name == "seed":
        value = int(st.number_input(
            "Random seed (0 uses the provider default)", min_value=0, value=0, step=1,
            key=key, disabled=disabled,
        ))
        return ("seed", value) if value > 0 else None
    if param_name == "stop":
        value = st.text_input(
            "Stop sequences (comma-separated)", value="", key=key,
            disabled=disabled,
        )
        tokens = [item.strip() for item in value.split(",") if item.strip()]
        return ("stop", tokens) if tokens else None
    return None


def _namespace_suffix(namespace: str | None = None) -> str:
    namespace = str(namespace or STATE_SUFFIX).strip()
    return namespace or STATE_SUFFIX


def _state_key(base_key: str, namespace: str | None = None) -> str:
    return f"{base_key}_{_namespace_suffix(namespace)}"


def _widget_key(base_key: str, namespace: str | None = None) -> str:
    return f"{base_key}_{_namespace_suffix(namespace)}"


def _model_widget_token(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(model or "").strip().lower()).strip("_")


def _state_keys(namespace: str | None = None) -> dict[str, str]:
    suffix = _namespace_suffix(namespace)
    return {
        "provider_locked": _state_key("provider_locked", suffix),
        "locked_provider": _state_key("locked_provider", suffix),
        "llm_locked": _state_key("llm_locked", suffix),
        "llm_payload_descriptor": _state_key("llm_payload_descriptor", suffix),
        "llm_config_locked": _state_key("llm_config_locked", suffix),
        "ollama_connection_ok": _state_key("ollama_connection_ok", suffix),
        "ollama_connection_msg": _state_key("ollama_connection_msg", suffix),
        "concurrent_requests": _state_key(
            "llm_concurrent_requests",
            suffix,
        ),
        "legacy_openrouter_concurrent_requests": _state_key(
            "openrouter_concurrent_requests",
            suffix,
        ),
    }


def _init_state(namespace: str | None = None) -> dict[str, str]:
    keys = _state_keys(namespace)
    if keys["concurrent_requests"] not in st.session_state:
        st.session_state[keys["concurrent_requests"]] = st.session_state.get(
            keys["legacy_openrouter_concurrent_requests"],
            HOSTED_BUILDER_CONCURRENCY_DEFAULT,
        )
    else:
        # Keep the hosted value durable while Ollama hides the concurrency widget.
        st.session_state[keys["concurrent_requests"]] = st.session_state[
            keys["concurrent_requests"]
        ]
    defaults = {
        keys["provider_locked"]: False,
        keys["locked_provider"]: None,
        keys["llm_locked"]: False,
        keys["llm_config_locked"]: None,
        keys["llm_payload_descriptor"]: {},
        keys["ollama_connection_ok"]: None,
        keys["ollama_connection_msg"]: "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    return keys


def _lock_provider(
    provider_norm: str,
    provider_locked_key: str = PROVIDER_LOCKED_KEY,
    locked_provider_key: str = LOCKED_PROVIDER_KEY,
) -> None:
    st.session_state[provider_locked_key] = True
    st.session_state[locked_provider_key] = provider_norm


def _unlock_provider(
    provider_locked_key: str = PROVIDER_LOCKED_KEY,
    locked_provider_key: str = LOCKED_PROVIDER_KEY,
) -> None:
    st.session_state[provider_locked_key] = False
    st.session_state[locked_provider_key] = None


def _lock_llm(
    llm_locked_key: str = LLM_LOCKED_KEY,
    llm_config_locked_key: str = LLM_CONFIG_LOCKED_KEY,
    llm_payload_descriptor_key: str = LLM_PAYLOAD_DESCRIPTOR_KEY,
) -> None:
    descriptor = st.session_state.get(llm_payload_descriptor_key) or {}
    if descriptor.get("provider") == "ollama" and descriptor.get("model") == "qwen3.8:27b":
        ok, message = _test_ollama_connection(
            str(_read_provider_config("ollama").get("host", "http://localhost:11434")),
            descriptor["model"], (descriptor.get("request_kwargs") or {}).get("reasoning_effort", "xhigh"),
        )
        if not ok:
            st.error(message)
            return
    st.session_state[llm_locked_key] = True
    st.session_state[llm_config_locked_key] = dict(
        st.session_state[llm_payload_descriptor_key]
    )


def _unlock_llm(
    llm_locked_key: str = LLM_LOCKED_KEY,
    llm_config_locked_key: str = LLM_CONFIG_LOCKED_KEY,
) -> None:
    st.session_state[llm_locked_key] = False
    st.session_state[llm_config_locked_key] = None


def reset_llm_config_panel_data_sampler(namespace: str = STATE_SUFFIX) -> None:
    """Clear one task namespace without touching credentials or sibling tasks."""
    keys = _state_keys(namespace)
    st.session_state[keys["provider_locked"]] = False
    st.session_state[keys["locked_provider"]] = None
    st.session_state[keys["llm_locked"]] = False
    st.session_state[keys["llm_config_locked"]] = None
    st.session_state[keys["llm_payload_descriptor"]] = {}
    st.session_state[keys["concurrent_requests"]] = HOSTED_BUILDER_CONCURRENCY_DEFAULT
    st.session_state[keys["ollama_connection_ok"]] = None
    st.session_state[keys["ollama_connection_msg"]] = ""


def render_llm_config_panel_data_sampler(
    title: str = "Data Sampler Builder LLM Configuration",
    *,
    namespace: str = STATE_SUFFIX,
    description: str = "",
    show_concurrency: bool | None = None,
    show_openrouter_concurrency: bool | None = None,
    disabled: bool = False,
) -> dict | None:
    """Render the data sampler LLM config section.

    Returns the locked descriptor when the user has locked the configuration,
    otherwise returns ``None``.
    """
    if show_concurrency is None:
        show_concurrency = (
            True
            if show_openrouter_concurrency is None
            else bool(show_openrouter_concurrency)
        )

    keys = _init_state(namespace)
    suffix = _namespace_suffix(namespace)

    st.subheader(title)
    if description:
        st.caption(description)

    llm_locked_globally = bool(st.session_state[keys["llm_locked"]])
    llm_col1, llm_col2 = st.columns([1, 3])

    with llm_col1:
        st.subheader("Select LLM provider")

        provider_display = st.selectbox(
            "Provider",
            list(PROVIDER_DISPLAY_MAP.keys()),
            disabled=(
                bool(st.session_state[keys["provider_locked"]])
                or llm_locked_globally
            ),
            key=_widget_key("provider_selectbox", suffix),
            help="The inference backend that will serve LLM calls.",
        )
        provider_norm = PROVIDER_DISPLAY_MAP[provider_display]

        config = _read_provider_config(provider_norm)
        existing_key = str(config.get("apikey", "")).strip()
        key_available = bool(existing_key)

        llm_sub1, llm_sub2 = st.columns(2)

        with llm_sub1:
            st.caption("API key")

            if provider_norm == "ollama":
                st.caption("API key is optional for Ollama (local inference).")

            placeholder = (
                "A key is already available" if key_available else "Enter API key"
            )
            new_key = st.text_input(
                f"{provider_display} API key",
                value="",
                type="password",
                placeholder=placeholder,
                disabled=(
                    bool(st.session_state[keys["provider_locked"]])
                    or llm_locked_globally
                ),
                key=_widget_key(f"api_key_{provider_norm}", suffix),
                help="Your API key for this provider. Stored locally in a config file.",
            )

            if new_key.strip() and new_key.strip() != existing_key:
                config["apikey"] = new_key.strip()
                _write_provider_config(provider_norm, config)
                existing_key = new_key.strip()
                key_available = True
                st.toast(
                    "API key saved",
                    icon=":material/key:",
                    duration=2,
                )

            if key_available:
                st.badge(
                    "Key stored",
                    color="green",
                    icon=":material/key:",
                )

        with llm_sub2:
            if provider_norm == "ollama":
                st.caption("Ollama server")
                current_host = str(
                    config.get("host", "http://localhost:11434")
                ).strip()
                new_host = st.text_input(
                    "Host address",
                    value=current_host,
                    disabled=(
                        bool(st.session_state[keys["provider_locked"]])
                        or llm_locked_globally
                    ),
                    key=_widget_key("ollama_host_input", suffix),
                    help=(
                        "URL of your local Ollama server. Default: "
                        "http://localhost:11434"
                    ),
                )

                if new_host.strip() and new_host.strip() != current_host:
                    config["host"] = new_host.strip()
                    _write_provider_config(provider_norm, config)
                    st.session_state[keys["ollama_connection_ok"]] = None
                    st.session_state[keys["ollama_connection_msg"]] = ""

                if st.button(
                    "Test Connection",
                    disabled=(
                        bool(st.session_state[keys["provider_locked"]])
                        or llm_locked_globally
                    ),
                    key=_widget_key("test_connection_btn", suffix),
                ):
                    ok, msg = _test_ollama_connection(
                        new_host.strip() or current_host,
                        st.session_state.get(_widget_key("model_selectbox", suffix)),
                    )
                    st.session_state[keys["ollama_connection_ok"]] = ok
                    st.session_state[keys["ollama_connection_msg"]] = msg

                if st.session_state[keys["ollama_connection_ok"]] is True:
                    st.badge(
                        "Connected",
                        color="green",
                        icon=":material/check_circle:",
                    )
                    st.caption(st.session_state[keys["ollama_connection_msg"]])
                elif st.session_state[keys["ollama_connection_ok"]] is False:
                    st.error(st.session_state[keys["ollama_connection_msg"]])
            else:
                st.caption("Provider status")
                if key_available:
                    st.caption(f"{provider_display} is ready.")
                else:
                    st.caption("Provide an API key to continue.")

        can_lock = key_available if provider_norm != "ollama" else True

        if not st.session_state[keys["provider_locked"]]:
            st.button(
                "Lock Provider",
                disabled=(not can_lock) or llm_locked_globally,
                key=_widget_key("lock_provider_btn", suffix),
                width="stretch",
                on_click=_lock_provider,
                args=(
                    provider_norm,
                    keys["provider_locked"],
                    keys["locked_provider"],
                ),
            )
        else:
            st.button(
                "Unlock Provider",
                disabled=llm_locked_globally,
                width="stretch",
                key=_widget_key("unlock_provider_btn", suffix),
                on_click=_unlock_provider,
                args=(keys["provider_locked"], keys["locked_provider"]),
            )

    with llm_col2:
        if (
            st.session_state[keys["provider_locked"]]
            and st.session_state[keys["locked_provider"]]
        ):
            provider = st.session_state[keys["locked_provider"]]
            models = PROVIDER_MODELS.get(provider, [])

            st.subheader("Select model")
            selected_model = st.selectbox(
                "Model",
                models,
                disabled=llm_locked_globally,
                key=_widget_key("model_selectbox", suffix),
                help=(
                    "Model used for this task. Availability depends on the "
                    "locked provider."
                ),
            )

            st.divider()
            st.caption("Generation settings")

            if uses_model_specific_controls(provider, selected_model):
                request_kwargs = render_model_specific_controls(
                    provider, selected_model, suffix, disabled=llm_locked_globally,
                    restored_descriptor=st.session_state.get(keys["llm_config_locked"]) or st.session_state.get(keys["llm_payload_descriptor"]),
                    verify_ollama=_test_ollama_connection,
                    host=str(_read_provider_config("ollama").get("host", "http://localhost:11434")),
                )
            else:
                if provider == "ollama":
                    param_names = _get_ollama_params_for_model(selected_model)
                else:
                    param_names = list(OPENAI_OPENROUTER_PARAMS)
                param_names = list(
                    request_fields_for_model(provider, selected_model, param_names)
                )

                request_kwargs: dict = {}
                for param_name in param_names:
                    result = _render_param_widget(
                        param_name,
                        widget_key_prefix=_widget_key(f"param_{provider}", suffix),
                        disabled=llm_locked_globally,
                        max_tokens_limit=min(131072, (get_model_capability(provider, selected_model).max_output_tokens or 131072)),
                    )
                    if result is not None:
                        result_name, result_value = result
                        if result_value is not None:
                            request_kwargs[result_name] = result_value

                model_capability = get_model_capability(provider, selected_model)
                reasoning_capability = (
                    model_capability.reasoning if model_capability is not None else None
                )
                if reasoning_capability is not None:
                    st.divider()
                    st.caption("Reasoning")
                    reasoning_choices = list(reasoning_capability.choices)
                    reasoning_effort = st.selectbox(
                        "Reasoning effort",
                        reasoning_choices,
                        index=reasoning_choices.index(reasoning_capability.default),
                        disabled=llm_locked_globally,
                        key=_widget_key(
                            (
                                f"reasoning_effort_{provider}_"
                                f"{_model_widget_token(selected_model)}"
                            ),
                            suffix,
                        ),
                        help=(
                            "Provider-neutral reasoning control. The router maps this "
                            "selection to the request field supported by the model."
                        ),
                    )
                    request_kwargs["reasoning_effort"] = reasoning_effort

            if (
                provider == "openrouter"
                and selected_model == BOUNDARY_MODEL
                and request_kwargs.get("reasoning_effort") == "on"
            ):
                request_kwargs["final_answer_boundary"] = (
                    FINAL_ANSWER_BOUNDARY_POLICY
                )

            st.divider()
            st.caption("Request timeout")
            timeout = int(
                st.number_input(
                    "Timeout (seconds)",
                    min_value=10,
                    max_value=600,
                    value=120,
                    step=10,
                    disabled=llm_locked_globally,
                    key=_widget_key("timeout_input", suffix),
                    help="Max time to wait for a single LLM response.",
                )
            )

            concurrent_requests = 1
            if show_concurrency and provider in ASYNC_PROVIDERS:
                st.session_state[keys["concurrent_requests"]] = normalise_builder_concurrency(
                    provider,
                    st.session_state.get(keys["concurrent_requests"]),
                )
                st.divider()
                st.caption("Concurrent LLM requests")
                concurrent_requests = int(
                    st.number_input(
                        "Concurrent requests",
                        min_value=1,
                        max_value=HOSTED_BUILDER_CONCURRENCY_MAX,
                        step=1,
                        disabled=llm_locked_globally,
                        key=keys["concurrent_requests"],
                        help=(
                            "Maximum packed requests to run at once. Each request "
                            f"contains up to {BUILDER_REQUEST_PROFILE_CAPACITY} profiles."
                        ),
                    )
                )
                concurrent_requests = normalise_builder_concurrency(
                    provider, concurrent_requests
                )
            else:
                if show_concurrency and provider not in ASYNC_PROVIDERS:
                    st.caption(
                        "This provider runs synchronously; concurrency is fixed at 1."
                    )

            provider_cfg = _read_provider_config(provider)
            has_key = bool(str(provider_cfg.get("apikey", "")).strip())

            descriptor = {
                "provider": provider,
                "model": selected_model,
                "timeout": timeout,
                "request_kwargs": request_kwargs,
                "concurrent_requests": concurrent_requests,
                "api_key_status": (
                    "available" if (has_key or provider == "ollama") else "missing"
                ),
            }
            st.session_state[keys["llm_payload_descriptor"]] = descriptor
        else:
            st.badge(
                "Unavailable",
                color="orange",
                icon=":material/lock:",
            )
            st.caption(
                "Lock a provider in the left panel to proceed with model selection."
            )

    st.divider()

    if not st.session_state[keys["llm_locked"]]:
        can_lock_llm = (
            bool(st.session_state[keys["provider_locked"]])
            and st.session_state[keys["locked_provider"]] is not None
            and bool(st.session_state[keys["llm_payload_descriptor"]])
        )
        st.button(
            "Lock LLM Configuration",
            disabled=(not can_lock_llm) or disabled,
            width="stretch",
            key=_widget_key("lock_llm_btn", suffix),
            on_click=_lock_llm,
            args=(
                keys["llm_locked"],
                keys["llm_config_locked"],
                keys["llm_payload_descriptor"],
            ),
        )
    else:
        st.button(
            "Unlock LLM Configuration",
            disabled=disabled,
            width="stretch",
            key=_widget_key("unlock_llm_btn", suffix),
            on_click=_unlock_llm,
            args=(keys["llm_locked"], keys["llm_config_locked"]),
        )
        st.badge("Locked", color="green", icon=":material/lock:")

    return st.session_state[keys["llm_config_locked"]]


__all__ = [
    "render_llm_config_panel_data_sampler",
    "reset_llm_config_panel_data_sampler",
    "PROVIDER_DISPLAY_MAP",
    "PROVIDER_MODELS",
    "CONFIG_DIR",
    "LLM_CONCURRENT_REQUESTS_KEY",
    "OPENROUTER_CONCURRENT_REQUESTS_KEY",
]
