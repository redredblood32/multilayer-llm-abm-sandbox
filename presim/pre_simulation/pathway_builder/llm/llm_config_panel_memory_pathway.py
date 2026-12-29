"""Memory-pathway-specific Streamlit panel for LLM configuration.

Public entry point:
    render_llm_config_panel_memory_pathway(
        title="Memory Pathway Builder LLM Configuration",
        namespace="memory_pathway",
    ) -> dict | None

This module intentionally mirrors ``llm_config_panel`` provider/model/request
behavior while keeping Streamlit state and widget keys isolated with the
``memory_pathway`` suffix. The panel also supports task-specific namespaces so
the memory-pathway app can lock separate provider/model settings for builder,
redundancy adjudication, and chat agents.
"""

from __future__ import annotations

import re

import streamlit as st

from pre_simulation.pathway_builder.llm.final_answer_boundary import (
    BOUNDARY_MODEL,
    POLICY as FINAL_ANSWER_BOUNDARY_POLICY,
)
from pre_simulation.pathway_builder.ui_feedback import (
    PathwayStatus,
    render_status_badge,
    show_success_toast,
)

from pre_simulation.pathway_builder.llm.llm_config_panel import (
    CONFIG_DIR,
    OPENAI_OPENROUTER_PARAMS,
    PROVIDER_DISPLAY_MAP,
    _get_ollama_params_for_model,
    _read_provider_config,
    _render_param_widget,
    _test_ollama_connection,
    _write_provider_config,
)
from pre_simulation.pathway_builder.llm.llm_model_capabilities_memory_pathway import (
    get_model_capability,
    uses_model_specific_controls,
    validate_ollama_thinking_metadata,
    provider_model_map,
    request_fields_for_model,
)


from pre_simulation.pathway_builder.llm.qwen38_controls import render_model_specific_controls

STATE_SUFFIX = "memory_pathway"

PROVIDER_LOCKED_KEY = "provider_locked_memory_pathway"
LOCKED_PROVIDER_KEY = "locked_provider_memory_pathway"
LLM_LOCKED_KEY = "llm_locked_memory_pathway"
LLM_PAYLOAD_DESCRIPTOR_KEY = "llm_payload_descriptor_memory_pathway"
LLM_CONFIG_LOCKED_KEY = "llm_config_locked_memory_pathway"
OLLAMA_CONNECTION_OK_KEY = "ollama_connection_ok_memory_pathway"
OLLAMA_CONNECTION_MSG_KEY = "ollama_connection_msg_memory_pathway"
OPENROUTER_CONCURRENT_REQUESTS_KEY = "openrouter_concurrent_requests_memory_pathway"
LLM_CONCURRENT_REQUESTS_KEY = "llm_concurrent_requests_memory_pathway"
PROVIDER_MODELS = provider_model_map()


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


def _init_state(
    namespace: str | None = None,
    *,
    concurrent_requests_default: int = 1,
) -> dict[str, str]:
    keys = _state_keys(namespace)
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


def render_llm_config_panel_memory_pathway(
    title: str = "Memory Pathway Builder LLM Configuration",
    *,
    namespace: str = STATE_SUFFIX,
    description: str = "",
    show_concurrency: bool | None = None,
    show_openrouter_concurrency: bool | None = None,
    concurrent_requests_default: int = 1,
    concurrency_help: str = "",
    default_provider: str | None = None,
    default_model: str | None = None,
    default_request_kwargs: dict | None = None,
    default_reasoning_effort: str | None = None,
    controls_disabled: bool = False,
) -> dict | None:
    """Render the memory pathway LLM config section.

    Returns the locked descriptor when the user has locked the configuration,
    otherwise returns ``None``.
    """
    if show_concurrency is None:
        show_concurrency = (
            True
            if show_openrouter_concurrency is None
            else bool(show_openrouter_concurrency)
        )

    keys = _init_state(
        namespace,
        concurrent_requests_default=concurrent_requests_default,
    )
    suffix = _namespace_suffix(namespace)
    task_request_defaults = dict(default_request_kwargs or {})

    st.header(title)
    if description:
        st.caption(description)

    llm_locked_globally = bool(st.session_state[keys["llm_locked"]])
    ui_disabled = bool(controls_disabled)
    llm_col1, llm_col2 = st.columns([1, 3])

    with llm_col1:
        st.subheader("Select LLM provider")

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
                or ui_disabled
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
                    or ui_disabled
                ),
                key=_widget_key(f"api_key_{provider_norm}", suffix),
                help="Your API key for this provider. Stored locally in a config file.",
            )

            if new_key.strip() and new_key.strip() != existing_key:
                config["apikey"] = new_key.strip()
                try:
                    _write_provider_config(provider_norm, config)
                except (OSError, TypeError, ValueError) as exc:
                    st.error(f"Could not save the API key: {exc}")
                else:
                    existing_key = new_key.strip()
                    key_available = True
                    show_success_toast("API key saved", icon=":material/key:")

            if key_available:
                render_status_badge(
                    PathwayStatus(
                        "Ready",
                        "green",
                        ":material/key:",
                        ready=True,
                    )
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
                        or ui_disabled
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
                        or ui_disabled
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
                    render_status_badge(
                        PathwayStatus(
                            "Connected",
                            "green",
                            ":material/link:",
                            str(st.session_state[keys["ollama_connection_msg"]]),
                            ready=True,
                        )
                    )
                elif st.session_state[keys["ollama_connection_ok"]] is False:
                    st.error(st.session_state[keys["ollama_connection_msg"]])
            elif not key_available:
                st.caption("Provider status")
                st.caption("Provide an API key to continue.")

        can_lock = key_available if provider_norm != "ollama" else True

        if not st.session_state[keys["provider_locked"]]:
            st.button(
                "Lock Provider",
                disabled=(not can_lock) or llm_locked_globally or ui_disabled,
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
                disabled=llm_locked_globally or ui_disabled,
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
            model_default_index = (
                models.index(default_model) if default_model in models else 0
            )
            selected_model = st.selectbox(
                "Model",
                models,
                index=model_default_index,
                disabled=llm_locked_globally or ui_disabled,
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
                    provider, selected_model, suffix, disabled=llm_locked_globally or ui_disabled,
                    restored_descriptor=st.session_state.get(keys["llm_config_locked"]) or st.session_state.get(keys["llm_payload_descriptor"]),
                    default_request_kwargs=task_request_defaults,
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
                        disabled=llm_locked_globally or ui_disabled,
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
                    st.divider()
                    st.caption("Reasoning")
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
                        disabled=llm_locked_globally or ui_disabled,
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
                    disabled=llm_locked_globally or ui_disabled,
                    key=_widget_key("timeout_input", suffix),
                    help="Max time to wait for a single LLM response.",
                )
            )

            concurrent_requests = 1
            if show_concurrency:
                st.divider()
                st.caption("Concurrent LLM requests")
                concurrent_requests = int(
                    st.number_input(
                        "Concurrent requests",
                        min_value=1,
                        max_value=30,
                        step=1,
                        disabled=llm_locked_globally or ui_disabled,
                        key=keys["concurrent_requests"],
                        help=(
                            str(concurrency_help or "").strip()
                            or "Maximum LLM requests to run at once."
                        ),
                    )
                )
                concurrent_requests = max(1, min(30, concurrent_requests))
            else:
                st.session_state[keys["concurrent_requests"]] = 1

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
            render_status_badge(
                PathwayStatus(
                    "Required",
                    "orange",
                    ":material/lock:",
                    "Lock a provider in the left panel to proceed with model selection.",
                )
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
            disabled=(not can_lock_llm) or ui_disabled,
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
            disabled=ui_disabled,
            width="stretch",
            key=_widget_key("unlock_llm_btn", suffix),
            on_click=_unlock_llm,
            args=(keys["llm_locked"], keys["llm_config_locked"]),
        )
        render_status_badge(
            PathwayStatus(
                "Locked",
                "green",
                ":material/lock:",
                ready=True,
            )
        )

    return st.session_state[keys["llm_config_locked"]]


__all__ = [
    "render_llm_config_panel_memory_pathway",
    "PROVIDER_DISPLAY_MAP",
    "PROVIDER_MODELS",
    "CONFIG_DIR",
    "LLM_CONCURRENT_REQUESTS_KEY",
    "OPENROUTER_CONCURRENT_REQUESTS_KEY",
]
