"""Network-engine-specific Streamlit panel for LLM configuration."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

import requests
import streamlit as st

from pre_simulation.network_builder.llm.final_answer_boundary import (
    BOUNDARY_MODEL,
    POLICY as FINAL_ANSWER_BOUNDARY_POLICY,
)
from pre_simulation.network_builder.llm.llm_model_capabilities_network_engine import (
    get_model_capability,
    uses_model_specific_controls,
    validate_ollama_thinking_metadata,
    provider_model_map,
    request_fields_for_model,
)
from pre_simulation.network_builder.llm.llm_router_network_engine import (
    NetworkEngineLLMRouter,
    NetworkEngineOllamaProvider,
    NetworkEngineOpenAIProvider,
)


from pre_simulation.network_builder.llm.qwen38_controls import render_model_specific_controls

STATE_SUFFIX = "network_engine"
CONFIG_DIR = Path(NetworkEngineLLMRouter.DEFAULT_CONFIG_DIR)
PROVIDER_DISPLAY_MAP = {
    "Ollama": "ollama",
    "OpenAI": "openai",
    "OpenRouter": "openrouter",
}
PROVIDER_MODELS = provider_model_map()

PROVIDER_LOCKED_KEY = "provider_locked_network_engine"
LOCKED_PROVIDER_KEY = "locked_provider_network_engine"
LLM_LOCKED_KEY = "llm_locked_network_engine"
LLM_PAYLOAD_DESCRIPTOR_KEY = "llm_payload_descriptor_network_engine"
LLM_CONFIG_LOCKED_KEY = "llm_config_locked_network_engine"
OLLAMA_CONNECTION_OK_KEY = "ollama_connection_ok_network_engine"
OLLAMA_CONNECTION_MSG_KEY = "ollama_connection_msg_network_engine"
LLM_CONCURRENT_REQUESTS_KEY = "llm_concurrent_requests_network_engine"
OPENROUTER_CONCURRENT_REQUESTS_KEY = (
    "openrouter_concurrent_requests_network_engine"
)
LEGACY_MIGRATION_KEY = "llm_state_migrated_network_engine"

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
    name
    for name in _REQUEST_PARAM_ORDER
    if name in NetworkEngineOpenAIProvider.ALLOWED_REQUEST_KWARGS
]


def _get_ollama_params_for_model(model: str) -> list[str]:
    allowlist = NetworkEngineOllamaProvider.MODEL_OPTION_ALLOWLIST.get(
        model,
        set(),
    )
    return [
        generic_name
        for generic_name, native_name in (
            NetworkEngineOllamaProvider.GENERIC_OPTION_MAP.items()
        )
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


def _render_param_widget(
    param_name: str,
    widget_key_prefix: str,
    disabled: bool,
    default_value=None,
    max_tokens_limit: int = 131072,
):
    key = f"{widget_key_prefix}_{param_name}"
    if param_name == "temperature":
        return "temperature", st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=float(1.0 if default_value is None else default_value),
            step=0.05,
            key=key,
            disabled=disabled,
            help="Lower values produce more consistent decisions; higher values add variation.",
        )
    if param_name == "max_tokens":
        value = st.number_input(
            "Maximum response tokens",
            min_value=1,
            max_value=max_tokens_limit,
            value=int(4096 if default_value is None else default_value),
            step=256,
            key=key,
            disabled=disabled,
            help="Maximum size of one model response.",
        )
        return "max_tokens", int(value)
    if param_name == "top_p":
        return "top_p", st.slider(
            "Top-p",
            min_value=0.0,
            max_value=1.0,
            value=float(1.0 if default_value is None else default_value),
            step=0.01,
            key=key,
            disabled=disabled,
            help="Limits token choices by cumulative probability. Leave at the default unless custom sampling is needed.",
        )
    if param_name == "presence_penalty":
        return "presence_penalty", st.slider(
            "Presence penalty",
            min_value=-2.0,
            max_value=2.0,
            value=0.0,
            step=0.1,
            key=key,
            disabled=disabled,
            help="Discourages introducing concepts already present in the response.",
        )
    if param_name == "frequency_penalty":
        return "frequency_penalty", st.slider(
            "Frequency penalty",
            min_value=-2.0,
            max_value=2.0,
            value=0.0,
            step=0.1,
            key=key,
            disabled=disabled,
            help="Discourages repeating the same tokens.",
        )
    if param_name == "seed":
        value = int(
            st.number_input(
                "Random seed (0 uses the provider default)",
                min_value=0,
                value=0,
                step=1,
                key=key,
                disabled=disabled,
                help="Use a positive value for repeatable requests, or 0 for the provider default.",
            )
        )
        return ("seed", value) if value > 0 else None
    if param_name == "stop":
        value = st.text_input(
            "Stop sequences (comma-separated)",
            value="",
            key=key,
            disabled=disabled,
            help="Optional comma-separated sequences that stop generation.",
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
        "concurrent_requests": _state_key("llm_concurrent_requests", suffix),
        "legacy_openrouter_concurrent_requests": _state_key(
            "openrouter_concurrent_requests",
            suffix,
        ),
    }


def migrate_legacy_llm_state_network_engine(
    namespace: str = STATE_SUFFIX,
) -> None:
    """Copy legacy unsuffixed network state once without deleting it."""
    migration_key = (
        LEGACY_MIGRATION_KEY
        if _namespace_suffix(namespace) == STATE_SUFFIX
        else _state_key("llm_state_migrated", namespace)
    )
    if bool(st.session_state.get(migration_key, False)):
        return

    keys = _state_keys(namespace)
    legacy_mapping = {
        "provider_locked": keys["provider_locked"],
        "locked_provider": keys["locked_provider"],
        "llm_locked": keys["llm_locked"],
        "llm_payload_descriptor": keys["llm_payload_descriptor"],
        "llm_config_locked": keys["llm_config_locked"],
        "ollama_connection_ok": keys["ollama_connection_ok"],
        "ollama_connection_msg": keys["ollama_connection_msg"],
    }
    for legacy_key, target_key in legacy_mapping.items():
        if target_key not in st.session_state and legacy_key in st.session_state:
            legacy_value = st.session_state[legacy_key]
            if isinstance(legacy_value, dict):
                legacy_value = dict(legacy_value)
            st.session_state[target_key] = legacy_value
    st.session_state[migration_key] = True


def _init_state(
    namespace: str | None = None,
    *,
    concurrent_requests_default: int = 1,
) -> dict[str, str]:
    suffix = _namespace_suffix(namespace)
    migrate_legacy_llm_state_network_engine(suffix)
    keys = _state_keys(suffix)
    concurrent_requests_default = max(
        1,
        min(30, int(concurrent_requests_default or 1)),
    )
    if keys["concurrent_requests"] not in st.session_state:
        st.session_state[keys["concurrent_requests"]] = st.session_state.get(
            keys["legacy_openrouter_concurrent_requests"],
            concurrent_requests_default,
        )
    defaults = {
        keys["provider_locked"]: False,
        keys["locked_provider"]: None,
        keys["llm_locked"]: False,
        keys["llm_config_locked"]: None,
        keys["llm_payload_descriptor"]: {},
        keys["ollama_connection_ok"]: None,
        keys["ollama_connection_msg"]: "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    return keys


def ensure_llm_config_panel_state_network_engine(
    namespace: str = STATE_SUFFIX,
    *,
    concurrent_requests_default: int = 15,
) -> dict[str, str]:
    """Initialize one network LLM namespace and return its state-key map."""
    return _init_state(
        namespace,
        concurrent_requests_default=concurrent_requests_default,
    )


def _lock_provider(
    provider_norm: str,
    provider_locked_key: str = PROVIDER_LOCKED_KEY,
    locked_provider_key: str = LOCKED_PROVIDER_KEY,
    feedback_callback: Callable[[str, str], None] | None = None,
) -> None:
    st.session_state[provider_locked_key] = True
    st.session_state[locked_provider_key] = provider_norm
    if feedback_callback is not None:
        feedback_callback("Provider locked", ":material/lock:")


def _unlock_provider(
    provider_locked_key: str = PROVIDER_LOCKED_KEY,
    locked_provider_key: str = LOCKED_PROVIDER_KEY,
    on_unlock: Callable[[], None] | None = None,
) -> None:
    st.session_state[provider_locked_key] = False
    st.session_state[locked_provider_key] = None
    if on_unlock is not None:
        on_unlock()


def _lock_llm(
    llm_locked_key: str = LLM_LOCKED_KEY,
    llm_config_locked_key: str = LLM_CONFIG_LOCKED_KEY,
    llm_payload_descriptor_key: str = LLM_PAYLOAD_DESCRIPTOR_KEY,
    feedback_callback: Callable[[str, str], None] | None = None,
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
    if feedback_callback is not None:
        feedback_callback("LLM settings locked", ":material/lock:")


def _unlock_llm(
    llm_locked_key: str = LLM_LOCKED_KEY,
    llm_config_locked_key: str = LLM_CONFIG_LOCKED_KEY,
    on_unlock: Callable[[], None] | None = None,
) -> None:
    st.session_state[llm_locked_key] = False
    st.session_state[llm_config_locked_key] = None
    if on_unlock is not None:
        on_unlock()


def _locked_llm_summary_rows(locked: dict | None) -> list[tuple[str, object]]:
    payload = dict(locked or {})
    provider_id = str(payload.get("provider") or "")
    provider = next(
        (
            display_name
            for display_name, registered_id in PROVIDER_DISPLAY_MAP.items()
            if registered_id == provider_id
        ),
        provider_id.replace("_", " ").title() if provider_id else "—",
    )
    return [
        ("Provider", provider),
        ("Model", payload.get("model") or "—"),
        ("Concurrency", int(payload.get("concurrent_requests", 1) or 1)),
    ]


def render_llm_config_panel_network_engine(
    title: str = "Network Engine LLM Configuration",
    *,
    namespace: str = STATE_SUFFIX,
    description: str = "",
    show_concurrency: bool = False,
    concurrent_requests_default: int = 1,
    concurrency_help: str = "",
    default_provider: str | None = None,
    default_model: str | None = None,
    default_request_kwargs: dict | None = None,
    default_reasoning_effort: str | None = None,
    provider_unlock_callback: Callable[[], None] | None = None,
    llm_unlock_callback: Callable[[], None] | None = None,
    llm_unlock_disabled: bool = False,
    llm_unlock_disabled_reason: str = "",
    feedback_callback: Callable[[str, str], None] | None = None,
) -> dict | None:
    """Render and return the network engine's locked LLM descriptor."""
    keys = _init_state(
        namespace,
        concurrent_requests_default=concurrent_requests_default,
    )
    suffix = _namespace_suffix(namespace)
    task_request_defaults = dict(default_request_kwargs or {})

    llm_locked_globally = bool(st.session_state[keys["llm_locked"]])
    if llm_locked_globally:
        locked = dict(st.session_state.get(keys["llm_config_locked"]) or {})
        with st.container(horizontal=True, vertical_alignment="center"):
            st.header(title)
            st.badge("Locked", icon=":material/lock:", color="green")
        if description:
            st.caption(description)
        summary_rows = _locked_llm_summary_rows(locked)
        summary_columns = st.columns(len(summary_rows))
        for summary_column, (label, value) in zip(summary_columns, summary_rows):
            summary_column.caption(label)
            summary_column.markdown(f"**{value}**")
        st.button(
            "Edit LLM settings",
            disabled=bool(llm_unlock_disabled),
            width="stretch",
            key=_widget_key("unlock_llm_btn", suffix),
            on_click=_unlock_llm,
            args=(
                keys["llm_locked"],
                keys["llm_config_locked"],
                llm_unlock_callback,
            ),
            help=(
                str(llm_unlock_disabled_reason or "").strip()
                if llm_unlock_disabled
                else "Editing LLM settings clears the current Network Builder result."
            ),
        )
        return locked

    st.header(title)
    if description:
        st.caption(description)

    llm_col1, llm_col2 = st.columns([1, 3])

    with llm_col1:
        provider_options = list(PROVIDER_DISPLAY_MAP.keys())
        provider_default_index = next(
            (
                index
                for index, display_name in enumerate(provider_options)
                if PROVIDER_DISPLAY_MAP[display_name] == default_provider
            ),
            0,
        )
        provider_display = st.selectbox(
            "Provider",
            provider_options,
            index=provider_default_index,
            disabled=(
                bool(st.session_state[keys["provider_locked"]])
                or llm_locked_globally
            ),
            key=_widget_key("provider_selectbox", suffix),
            help="Service used to run connection decisions.",
        )
        provider_norm = PROVIDER_DISPLAY_MAP[provider_display]
        config = _read_provider_config(provider_norm)
        existing_key = str(config.get("apikey", "")).strip()
        key_available = bool(existing_key)

        llm_sub1, llm_sub2 = st.columns(2)
        with llm_sub1:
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
                help=(
                    "Saved on this device. Optional when using a local Ollama server."
                ),
            )
            if new_key.strip() and new_key.strip() != existing_key:
                config["apikey"] = new_key.strip()
                _write_provider_config(provider_norm, config)
                existing_key = new_key.strip()
                key_available = True
                if feedback_callback is not None:
                    feedback_callback("API key saved", ":material/key:")
                    st.rerun()
            if key_available:
                st.badge("Key saved", icon=":material/key:", color="green")

        with llm_sub2:
            if provider_norm == "ollama":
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
                        "Address of the Ollama server. Default: http://localhost:11434"
                    ),
                )
                if new_host.strip() and new_host.strip() != current_host:
                    config["host"] = new_host.strip()
                    _write_provider_config(provider_norm, config)
                    st.session_state[keys["ollama_connection_ok"]] = None
                    st.session_state[keys["ollama_connection_msg"]] = ""
                if st.button(
                    "Test connection",
                    disabled=(
                        bool(st.session_state[keys["provider_locked"]])
                        or llm_locked_globally
                    ),
                    key=_widget_key("test_connection_btn", suffix),
                ):
                    ok, message = _test_ollama_connection(
                        new_host.strip() or current_host,
                        st.session_state.get(_widget_key("model_selectbox", suffix)),
                    )
                    st.session_state[keys["ollama_connection_ok"]] = ok
                    st.session_state[keys["ollama_connection_msg"]] = message
                    if ok and feedback_callback is not None:
                        feedback_callback("Ollama connection verified", ":material/check_circle:")
                        st.rerun()
                if st.session_state[keys["ollama_connection_ok"]] is True:
                    st.badge("Connected", icon=":material/check_circle:", color="green")
                elif st.session_state[keys["ollama_connection_ok"]] is False:
                    st.error(st.session_state[keys["ollama_connection_msg"]])
            else:
                if key_available:
                    st.badge("Ready", icon=":material/check_circle:", color="green")
                else:
                    st.badge("API key required", icon=":material/key:", color="orange")

        can_lock = key_available if provider_norm != "ollama" else True
        if not st.session_state[keys["provider_locked"]]:
            st.button(
                "Lock provider",
                disabled=(not can_lock) or llm_locked_globally,
                key=_widget_key("lock_provider_btn", suffix),
                width="stretch",
                on_click=_lock_provider,
                args=(
                    provider_norm,
                    keys["provider_locked"],
                    keys["locked_provider"],
                    feedback_callback,
                ),
            )
        else:
            st.button(
                "Change provider",
                disabled=llm_locked_globally,
                width="stretch",
                key=_widget_key("unlock_provider_btn", suffix),
                on_click=_unlock_provider,
                args=(
                    keys["provider_locked"],
                    keys["locked_provider"],
                    provider_unlock_callback,
                ),
            )

    with llm_col2:
        if (
            st.session_state[keys["provider_locked"]]
            and st.session_state[keys["locked_provider"]]
        ):
            provider = st.session_state[keys["locked_provider"]]
            models = PROVIDER_MODELS.get(provider, [])
            model_default_index = (
                models.index(default_model) if default_model in models else 0
            )
            selected_model = st.selectbox(
                "Model",
                models,
                index=model_default_index,
                disabled=llm_locked_globally,
                key=_widget_key("model_selectbox", suffix),
                help=(
                    "Models available through the selected provider."
                ),
            )

            if uses_model_specific_controls(provider, selected_model):
                request_kwargs = render_model_specific_controls(
                    provider, selected_model, suffix, disabled=llm_locked_globally,
                    restored_descriptor=st.session_state.get(keys["llm_config_locked"]) or st.session_state.get(keys["llm_payload_descriptor"]),
                    default_request_kwargs=task_request_defaults,
                    verify_ollama=_test_ollama_connection,
                    host=str(_read_provider_config("ollama").get("host", "http://localhost:11434")),
                )
            else:
                param_names = (
                    _get_ollama_params_for_model(selected_model)
                    if provider == "ollama"
                    else list(OPENAI_OPENROUTER_PARAMS)
                )
                param_names = list(
                    request_fields_for_model(provider, selected_model, param_names)
                )
                request_kwargs: dict = {}
                for param_name in param_names:
                    result = _render_param_widget(
                        param_name,
                        widget_key_prefix=_widget_key(f"param_{provider}", suffix),
                        disabled=llm_locked_globally,
                        default_value=task_request_defaults.get(param_name),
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
                    reasoning_choices = list(reasoning_capability.choices)
                    requested_reasoning = str(
                        default_reasoning_effort or ""
                    ).strip().lower()
                    reasoning_default = (
                        requested_reasoning
                        if requested_reasoning in reasoning_choices
                        else reasoning_capability.default
                    )
                    reasoning_effort = st.selectbox(
                        "Reasoning effort",
                        reasoning_choices,
                        index=reasoning_choices.index(reasoning_default),
                        disabled=llm_locked_globally,
                        key=_widget_key(
                            (
                                f"reasoning_effort_{provider}_"
                                f"{_model_widget_token(selected_model)}"
                            ),
                            suffix,
                        ),
                        help=(
                            "Controls how much reasoning the model uses before answering."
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

            timeout = int(
                st.number_input(
                    "Timeout (seconds)",
                    min_value=10,
                    max_value=600,
                    value=120,
                    step=10,
                    disabled=llm_locked_globally,
                    key=_widget_key("timeout_input", suffix),
                    help="Maximum wait for one attempt. Timed-out attempts may be retried.",
                )
            )

            concurrent_requests = 1
            if show_concurrency and provider == "openrouter":
                concurrent_requests = int(
                    st.number_input(
                        "Concurrent requests",
                        min_value=1,
                        max_value=30,
                        step=1,
                        disabled=llm_locked_globally,
                        key=keys["concurrent_requests"],
                        help=(
                            str(concurrency_help or "").strip()
                            or "Maximum number of connection-decision requests sent at once."
                        ),
                    )
                )
                concurrent_requests = max(1, min(30, concurrent_requests))
            else:
                st.session_state[keys["concurrent_requests"]] = 1
                if show_concurrency:
                    st.number_input(
                        "Concurrent requests",
                        value=1,
                        disabled=True,
                        key=_widget_key("fixed_concurrency", suffix),
                        help="This provider processes one request at a time.",
                    )

            provider_config = _read_provider_config(provider)
            has_key = bool(str(provider_config.get("apikey", "")).strip())
            st.session_state[keys["llm_payload_descriptor"]] = {
                "provider": provider,
                "model": selected_model,
                "timeout": timeout,
                "request_kwargs": request_kwargs,
                "concurrent_requests": concurrent_requests,
                "api_key_status": (
                    "available" if (has_key or provider == "ollama") else "missing"
                ),
            }
        else:
            st.badge("Lock a provider to continue", icon=":material/lock_open:", color="gray")

    st.divider()
    if not st.session_state[keys["llm_locked"]]:
        can_lock_llm = (
            bool(st.session_state[keys["provider_locked"]])
            and st.session_state[keys["locked_provider"]] is not None
            and bool(st.session_state[keys["llm_payload_descriptor"]])
        )
        st.button(
            "Lock LLM settings",
            disabled=not can_lock_llm,
            width="stretch",
            key=_widget_key("lock_llm_btn", suffix),
            on_click=_lock_llm,
            args=(
                keys["llm_locked"],
                keys["llm_config_locked"],
                keys["llm_payload_descriptor"],
                feedback_callback,
            ),
        )

    return st.session_state[keys["llm_config_locked"]]


__all__ = [
    "CONFIG_DIR",
    "LEGACY_MIGRATION_KEY",
    "LLM_CONCURRENT_REQUESTS_KEY",
    "LLM_CONFIG_LOCKED_KEY",
    "LLM_LOCKED_KEY",
    "LLM_PAYLOAD_DESCRIPTOR_KEY",
    "LOCKED_PROVIDER_KEY",
    "OPENROUTER_CONCURRENT_REQUESTS_KEY",
    "PROVIDER_DISPLAY_MAP",
    "PROVIDER_LOCKED_KEY",
    "PROVIDER_MODELS",
    "migrate_legacy_llm_state_network_engine",
    "ensure_llm_config_panel_state_network_engine",
    "render_llm_config_panel_network_engine",
]
