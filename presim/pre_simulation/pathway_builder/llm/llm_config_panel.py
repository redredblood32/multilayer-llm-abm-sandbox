"""Reusable Streamlit panel for LLM provider / model / request configuration.

Public entry point:
    render_llm_config_panel(title="LLM Configuration") -> dict | None

The panel writes provider credentials to the application-root ``llm API/``
(the same directory consumed by :class:`llm_router.LLMrouter`), so any app that
embeds this panel produces a locked descriptor directly usable with
``LLMrouter.route(**descriptor)``.

Returns the locked descriptor dict (keys: ``provider``, ``model``, ``timeout``,
``request_kwargs``, ``api_key_status``) when the user has locked the config,
otherwise ``None``.
"""

from __future__ import annotations

import json
from pathlib import Path

import requests
import streamlit as st

from pre_simulation.pathway_builder.llm.llm_model_capabilities_memory_pathway import (
    get_model_capability,
    uses_model_specific_controls,
    validate_ollama_thinking_metadata,
    provider_model_map,
    request_fields_for_model,
)


from pre_simulation.pathway_builder.llm.qwen38_controls import render_model_specific_controls

CONFIG_DIR = Path(__file__).resolve().parents[3] / "llm API"

PROVIDER_DISPLAY_MAP: dict[str, str] = {
    "Ollama": "ollama",
    "OpenAI": "openai",
    "OpenRouter": "openrouter",
}

PROVIDER_MODELS: dict[str, list[str]] = provider_model_map()

OPENAI_OPENROUTER_PARAMS: list[str] = [
    "temperature",
    "max_tokens",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "stop",
]

OLLAMA_OPTION_MAP: dict[str, str] = {
    "max_tokens": "num_predict",
    "temperature": "temperature",
    "top_p": "top_p",
    "seed": "seed",
}

OLLAMA_MODEL_ALLOWLIST: dict[str, set[str]] = {
    "hermes-4:405b": {"num_predict", "temperature", "top_p", "seed"},
    "hermes-4:70b": {"num_predict", "temperature", "top_p", "seed"},
    "gpt-oss:20b-cloud": {"num_predict", "temperature", "top_p", "seed"},
    "gpt-oss:120b-cloud": {"num_predict", "temperature", "top_p", "seed"},
    "deepseek-v4-pro:cloud": {"num_predict", "temperature", "top_p", "seed"},
    "gemma4:cloud": {"num_predict", "temperature", "top_p", "seed"},
    "gemma4:31b": {"num_predict", "temperature", "top_p", "seed"},
    "glm-5.3-flash:cloud": {"num_predict", "temperature", "top_p", "seed"},
}


def _read_provider_config(provider: str) -> dict:
    config_path = CONFIG_DIR / f"{provider}.json"
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_provider_config(provider: str, config: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_path = CONFIG_DIR / f"{provider}.json"
    with config_path.open("w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)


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


def _get_ollama_params_for_model(model: str) -> list[str]:
    allowlist = OLLAMA_MODEL_ALLOWLIST.get(model, set())
    return [
        user_key
        for user_key, native_key in OLLAMA_OPTION_MAP.items()
        if native_key in allowlist
    ]


def _render_param_widget(
    param_name: str,
    widget_key_prefix: str,
    disabled: bool,
    default_value=None,
    max_tokens_limit: int = 131072,
):
    key = f"{widget_key_prefix}_{param_name}"

    if param_name == "temperature":
        val = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=float(1.0 if default_value is None else default_value),
            step=0.05,
            key=key, disabled=disabled,
            help="Controls randomness. Lower = more deterministic.",
        )
        return ("temperature", val)

    if param_name == "max_tokens":
        val = st.number_input(
            "Maximum response tokens",
            min_value=1,
            max_value=max_tokens_limit,
            value=int(4096 if default_value is None else default_value),
            step=256,
            key=key, disabled=disabled,
            help="Max tokens generated per response.",
        )
        return ("max_tokens", int(val))

    if param_name == "top_p":
        val = st.slider(
            "Top-p",
            min_value=0.0,
            max_value=1.0,
            value=float(1.0 if default_value is None else default_value),
            step=0.01,
            key=key, disabled=disabled,
            help="Nucleus sampling threshold.",
        )
        return ("top_p", val)

    if param_name == "presence_penalty":
        val = st.slider(
            "Presence penalty",
            min_value=-2.0, max_value=2.0, value=0.0, step=0.1,
            key=key, disabled=disabled,
            help="Penalizes tokens already present in output.",
        )
        return ("presence_penalty", val)

    if param_name == "frequency_penalty":
        val = st.slider(
            "Frequency penalty",
            min_value=-2.0, max_value=2.0, value=0.0, step=0.1,
            key=key, disabled=disabled,
            help="Penalizes tokens proportional to frequency.",
        )
        return ("frequency_penalty", val)

    if param_name == "seed":
        val = st.number_input(
            "Random seed (0 uses the provider default)",
            min_value=0, value=0, step=1,
            key=key, disabled=disabled,
            help="Non-zero seed requests deterministic sampling.",
        )
        return ("seed", int(val)) if val > 0 else None

    if param_name == "stop":
        val = st.text_input(
            "Stop sequences (comma-separated)",
            value="",
            key=key, disabled=disabled,
        )
        tokens = [t.strip() for t in val.split(",") if t.strip()] if val.strip() else []
        return ("stop", tokens) if tokens else None

    return None


def _init_state():
    defaults = {
        "provider_locked": False,
        "locked_provider": None,
        "llm_locked": False,
        "llm_config_locked": None,
        "llm_payload_descriptor": {},
        "ollama_connection_ok": None,
        "ollama_connection_msg": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _lock_provider(provider_norm: str):
    st.session_state.provider_locked = True
    st.session_state.locked_provider = provider_norm


def _unlock_provider():
    st.session_state.provider_locked = False
    st.session_state.locked_provider = None


def _lock_llm():
    descriptor = st.session_state.get("llm_payload_descriptor") or {}
    if descriptor.get("provider") == "ollama" and descriptor.get("model") == "qwen3.8:27b":
        ok, message = _test_ollama_connection(
            str(_read_provider_config("ollama").get("host", "http://localhost:11434")),
            descriptor["model"], (descriptor.get("request_kwargs") or {}).get("reasoning_effort", "xhigh"),
        )
        if not ok:
            st.error(message)
            return
    st.session_state.llm_locked = True
    st.session_state.llm_config_locked = dict(st.session_state.llm_payload_descriptor)


def _unlock_llm():
    st.session_state.llm_locked = False
    st.session_state.llm_config_locked = None


def render_llm_config_panel(title: str = "LLM Configuration") -> dict | None:
    """Render the LLM configuration section and return the locked descriptor.

    Parameters
    ----------
    title : str
        Header text shown at the top of the panel.

    Returns
    -------
    dict | None
        The locked descriptor (``provider``, ``model``, ``timeout``,
        ``request_kwargs``, ``api_key_status``) when the user has pressed
        "Lock LLM Configuration", otherwise ``None``.
    """
    _init_state()

    st.header(title)

    _llm_locked_globally: bool = st.session_state.llm_locked

    llm_col1, llm_col2 = st.columns([1, 3])

    with llm_col1:
        st.subheader("Select Inference Provider")

        _provider_display: str = st.selectbox(
            "Available Providers",
            list(PROVIDER_DISPLAY_MAP.keys()),
            disabled=st.session_state.provider_locked or _llm_locked_globally,
            key="provider_selectbox",
            help="The inference backend that will serve LLM calls.",
        )
        _provider_norm: str = PROVIDER_DISPLAY_MAP[_provider_display]

        _config = _read_provider_config(_provider_norm)
        _existing_key = str(_config.get("apikey", "")).strip()
        _key_available = bool(_existing_key)

        llm_sub1, llm_sub2 = st.columns(2)

        with llm_sub1:
            st.caption("API Key")

            if _provider_norm == "ollama":
                st.caption("API key is optional for Ollama (local inference).")

            _placeholder = "A key is already available" if _key_available else "Enter API key"
            _new_key: str = st.text_input(
                f"{_provider_display} API key",
                value="",
                type="password",
                placeholder=_placeholder,
                disabled=st.session_state.provider_locked or _llm_locked_globally,
                key=f"api_key_{_provider_norm}",
                help="Your API key for this provider. Stored locally in a config file.",
            )

            if _new_key.strip() and _new_key.strip() != _existing_key:
                _config["apikey"] = _new_key.strip()
                _write_provider_config(_provider_norm, _config)
                _existing_key = _new_key.strip()
                _key_available = True
                st.success("Key saved.")

            if _key_available:
                st.info("A valid key is stored for this provider.")

        with llm_sub2:
            if _provider_norm == "ollama":
                st.caption("Ollama Host")
                _current_host = str(_config.get("host", "http://localhost:11434")).strip()
                _new_host: str = st.text_input(
                    "Host address",
                    value=_current_host,
                    disabled=st.session_state.provider_locked or _llm_locked_globally,
                    key="ollama_host_input",
                    help="URL of your local Ollama server. Default: http://localhost:11434",
                )

                if _new_host.strip() and _new_host.strip() != _current_host:
                    _config["host"] = _new_host.strip()
                    _write_provider_config(_provider_norm, _config)
                    st.session_state.ollama_connection_ok = None
                    st.session_state.ollama_connection_msg = ""

                if st.button(
                    "Test Connection",
                    disabled=st.session_state.provider_locked or _llm_locked_globally,
                    key="test_connection_btn",
                ):
                    _ok, _msg = _test_ollama_connection(_new_host.strip() or _current_host, st.session_state.get("model_selectbox"))
                    st.session_state.ollama_connection_ok = _ok
                    st.session_state.ollama_connection_msg = _msg

                if st.session_state.ollama_connection_ok is True:
                    st.success(st.session_state.ollama_connection_msg)
                elif st.session_state.ollama_connection_ok is False:
                    st.error(st.session_state.ollama_connection_msg)
            else:
                st.caption("Provider Status")
                if _key_available:
                    st.caption(f"{_provider_display} is ready.")
                else:
                    st.caption("Provide an API key to continue.")

        _can_lock = _key_available if _provider_norm != "ollama" else True

        if not st.session_state.provider_locked:
            st.button(
                "Lock Provider",
                disabled=(not _can_lock) or _llm_locked_globally,
                key="lock_provider_btn",
                width="stretch",
                on_click=_lock_provider,
                args=(_provider_norm,),
            )
        else:
            st.button(
                "Unlock Provider",
                disabled=_llm_locked_globally,
                width="stretch",
                key="unlock_provider_btn",
                on_click=_unlock_provider,
            )

    with llm_col2:
        if st.session_state.provider_locked and st.session_state.locked_provider:
            _provider = st.session_state.locked_provider
            _models = PROVIDER_MODELS.get(_provider, [])

            st.subheader("Select Model")
            _selected_model: str = st.selectbox(
                "Available Models",
                _models,
                disabled=_llm_locked_globally,
                key="model_selectbox",
                help="Model used for all LLM calls. Availability depends on the locked provider.",
            )

            st.divider()
            st.caption("Generation Parameters")

            if uses_model_specific_controls(_provider, _selected_model):
                _request_kwargs = render_model_specific_controls(
                    _provider, _selected_model, "pathway_shared", disabled=_llm_locked_globally,
                    restored_descriptor=st.session_state.get("llm_config_locked") or st.session_state.get("llm_payload_descriptor"),
                    verify_ollama=_test_ollama_connection,
                    host=str(_read_provider_config("ollama").get("host", "http://localhost:11434")),
                )
            else:
                if _provider == "ollama":
                    _param_names = _get_ollama_params_for_model(_selected_model)
                else:
                    _param_names = list(OPENAI_OPENROUTER_PARAMS)
                _param_names = list(
                    request_fields_for_model(_provider, _selected_model, _param_names)
                )

                _request_kwargs: dict = {}
                for _pname in _param_names:
                    _result = _render_param_widget(
                        _pname,
                        widget_key_prefix=f"param_{_provider}",
                        disabled=_llm_locked_globally,
                        max_tokens_limit=min(131072, (get_model_capability(_provider, _selected_model).max_output_tokens or 131072)),
                    )
                    if _result is not None:
                        _rname, _rvalue = _result
                        if _rvalue is not None:
                            _request_kwargs[_rname] = _rvalue

                _capability = get_model_capability(_provider, _selected_model)
                _reasoning = _capability.reasoning if _capability is not None else None
                if _reasoning is not None:
                    st.divider()
                    st.caption("Reasoning")
                    _choices = list(_reasoning.choices)
                    _effort = st.selectbox(
                        "Reasoning effort",
                        _choices,
                        index=_choices.index(_reasoning.default),
                        disabled=_llm_locked_globally,
                        key=f"reasoning_effort_{_provider}_{_selected_model}",
                    )
                    _request_kwargs["reasoning_effort"] = _effort

            st.divider()
            st.caption("Request Timeout")
            _timeout: int = int(st.number_input(
                "timeout (seconds)",
                min_value=10,
                max_value=600,
                value=120,
                step=10,
                disabled=_llm_locked_globally,
                key="timeout_input",
                help="Max time to wait for a single LLM response.",
            ))

            _provider_cfg = _read_provider_config(_provider)
            _has_key = bool(str(_provider_cfg.get("apikey", "")).strip())

            _descriptor: dict = {
                "provider": _provider,
                "model": _selected_model,
                "timeout": _timeout,
                "request_kwargs": _request_kwargs,
                "api_key_status": "available" if (_has_key or _provider == "ollama") else "missing",
            }
            st.session_state.llm_payload_descriptor = _descriptor
        else:
            st.info("Lock a provider in the left panel to proceed with model selection.")

    st.divider()

    if not st.session_state.llm_locked:
        _can_lock_llm = (
            st.session_state.provider_locked
            and st.session_state.locked_provider is not None
            and bool(st.session_state.llm_payload_descriptor)
        )
        st.button(
            "Lock LLM Configuration",
            disabled=not _can_lock_llm,
            width="stretch",
            key="lock_llm_btn",
            on_click=_lock_llm,
        )
    else:
        st.button(
            "Unlock LLM Configuration",
            width="stretch",
            key="unlock_llm_btn",
            on_click=_unlock_llm,
        )
        st.success("LLM configuration is locked.")
        st.json(st.session_state.llm_config_locked)

    return st.session_state.llm_config_locked


__all__ = [
    "render_llm_config_panel",
    "PROVIDER_DISPLAY_MAP",
    "PROVIDER_MODELS",
    "CONFIG_DIR",
]
