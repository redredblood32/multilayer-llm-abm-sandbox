"""Namespaced Streamlit LLM panels for the isolated simulation-engine stack."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from simulation_engine.interface_designs.configuration_fragment_routing import (
    configuration_action_triggered,
    request_configuration_refresh,
    route_configuration_event,
)

from simulation_engine.interface_designs.lock_flow import llm_unlock_is_blocked
from simulation_engine.mistral_openrouter import MISTRAL_OUTPUT_LIMITS
from simulation_engine.llm.final_answer_boundary import (
    BOUNDARY_MODEL,
    POLICY as FINAL_ANSWER_BOUNDARY_POLICY,
)
from simulation_engine.llm.llm_model_capabilities_sim_engine import (
    ASYNC_PROVIDERS,
    LEGACY_SIM_ENGINE_LLM_SCHEMA_VERSION,
    MAX_REQUEST_TOKENS,
    SIM_ENGINE_AGENT_LLM_ROLES,
    SIM_ENGINE_GENERATOR_LLM_ROLES,
    SIM_ENGINE_LLM_SCHEMA_VERSION,
    get_model_capability,
    generation_defaults_for_model, generation_fields_for_model, is_qwen38_model, uses_model_specific_controls,
    parameter_bounds_for_model, reasoning_budget_supported, validate_ollama_thinking_metadata,
    provider_model_map,
    request_fields_for_model,
    validate_sim_engine_llm_configuration,
    validate_sim_engine_llm_descriptor,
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
PARAMETER_ORDER = (
    "temperature", "max_tokens", "reasoning_max_tokens", "top_p", "top_k",
    "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty",
    "seed", "stop",
)
PARAMETER_LABELS = {
    "temperature": "Temperature", "max_tokens": "Max tokens",
    "reasoning_max_tokens": "Reasoning token budget", "top_p": "Top P",
    "top_k": "Top K", "min_p": "Min P", "presence_penalty": "Presence penalty",
    "frequency_penalty": "Frequency penalty", "repetition_penalty": "Repetition penalty",
    "seed": "Seed", "stop": "Stop sequences",
}
OLLAMA_OPTION_MAP = {
    "max_tokens": "num_predict",
    "temperature": "temperature",
    "top_p": "top_p",
    "seed": "seed",
}
OLLAMA_MODEL_ALLOWLIST = {
    model: {"num_predict", "temperature", "top_p", "seed"}
    for model in PROVIDER_MODELS.get("ollama", [])
}

GENERATOR_NAMESPACE = "sim_engine_generator"
# v2 splits the single Generator panel into one panel per internal pipeline
# stage: planner -> decision, responder -> tool_planning, tool -> tool_builder.
GENERATOR_ROLE_NAMESPACES = {
    "planner": "sim_engine_generator_planner",
    "responder": "sim_engine_generator_responder",
    "tool": "sim_engine_generator_tool",
}
AGENT_NAMESPACES = {
    "task_planner": "sim_engine_agent_task_planner",
    "decomposition": "sim_engine_agent_decomposition",
    "responder": "sim_engine_agent_responder",
    "summary": "sim_engine_agent_summary",
    "tool_planner": "sim_engine_agent_tool_planner",
    "tool_execution": "sim_engine_agent_tool_execution",
}
# One provider selection shared by every Generator/Agent role panel; the role
# panels render in model-only mode once this stage is locked.
SHARED_PROVIDER_NAMESPACE = "sim_engine_shared_provider"

DEFAULT_LLM_PROVIDER = "openrouter"
DEFAULT_TIMEOUT_SECONDS = 300
OPENROUTER_GLM_52 = "z-ai/glm-5.2"
OPENROUTER_HERMES_405B = "nousresearch/hermes-4-405b"
OPENROUTER_QWEN_38_27B = "qwen/qwen3.8-27b"
OPENROUTER_QWEN_9B = "qwen/qwen3.5-9b"

GENERATOR_LLM_DEFAULTS: dict[str, dict[str, Any]] = {
    "planner": {
        "default_model": OPENROUTER_QWEN_38_27B,
        "default_request_kwargs": {"max_tokens": 90000, "temperature": 0.1},
        "default_reasoning_effort": "medium",
    },
    "responder": {
        "default_model": OPENROUTER_QWEN_38_27B,
        "default_request_kwargs": {"max_tokens": 90000, "temperature": 0.6},
        "default_reasoning_effort": "xhigh",
    },
    "tool": {
        "default_model": OPENROUTER_QWEN_9B,
        "default_request_kwargs": {"max_tokens": 80000, "temperature": 0.1},
        "default_reasoning_effort": "on",
    },
}
AGENT_LLM_DEFAULTS: dict[str, dict[str, Any]] = {
    "task_planner": {
        "default_model": OPENROUTER_QWEN_38_27B,
        "default_request_kwargs": {"max_tokens": 90000, "temperature": 0.1},
        "default_reasoning_effort": "medium",
    },
    "decomposition": {
        "default_model": OPENROUTER_QWEN_38_27B,
        "default_request_kwargs": {"max_tokens": 90000, "temperature": 0.1},
        "default_reasoning_effort": "medium",
    },
    "responder": {
        "default_model": OPENROUTER_QWEN_38_27B,
        "default_request_kwargs": {"max_tokens": 90000, "temperature": 0.6},
        "default_reasoning_effort": "xhigh",
    },
    "summary": {
        "default_model": OPENROUTER_QWEN_38_27B,
        "default_request_kwargs": {"max_tokens": 90000, "temperature": 0.1},
        "default_reasoning_effort": "medium",
    },
    "tool_planner": {
        "default_model": OPENROUTER_QWEN_9B,
        "default_request_kwargs": {"max_tokens": 80000, "temperature": 0.1},
        "default_reasoning_effort": "on",
    },
    "tool_execution": {
        "default_model": OPENROUTER_QWEN_9B,
        "default_request_kwargs": {"max_tokens": 80000, "temperature": 0.1},
        "default_reasoning_effort": "on",
    },
}


def _suffix(namespace: str) -> str:
    normalized = str(namespace or "").strip()
    if not normalized:
        raise ValueError("LLM panel namespace must be non-empty")
    return re.sub(r"[^A-Za-z0-9_]+", "_", normalized).strip("_")


def _key(base: str, namespace: str) -> str:
    return f"{base}_{_suffix(namespace)}"


def _default_reasoning_choice(
    reasoning: Any,
    *,
    selected_model: str,
    default_model: str,
    requested: str | None,
) -> str:
    """Use a stage override only for that stage's configured default model."""
    normalized = str(requested or "").strip().lower()
    if selected_model == default_model and normalized in reasoning.choices:
        return normalized
    return reasoning.default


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


def _init_state(namespace: str, concurrency_default: int) -> dict[str, str]:
    keys = _state_keys(namespace)
    defaults = {
        keys["provider_locked"]: False,
        keys["locked_provider"]: None,
        keys["llm_locked"]: False,
        keys["payload"]: {},
        keys["locked"]: None,
        keys["ollama_ok"]: None,
        keys["ollama_message"]: "",
        keys["concurrency"]: max(1, min(30, int(concurrency_default or 1))),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    return keys


def _read_provider_config(provider: str) -> dict[str, Any]:
    path = CONFIG_DIR / f"{provider}.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid JSON object in {path}")
    return value


def _write_provider_config(provider: str, config: dict[str, Any]) -> None:
    path = CONFIG_DIR / f"{provider}.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)


def render_embedding_api_key_input() -> None:
    """Use the same credential store as OpenRouter completion roles."""
    supplied = st.text_input("OpenRouter API key", type="password", key="api_key_sim_embedding")
    if supplied.strip():
        config = _read_provider_config("openrouter")
        config["apikey"] = supplied.strip()
        _write_provider_config("openrouter", config)


def _test_ollama_connection(host: str, model: str | None = None, reasoning_effort: str = "xhigh") -> tuple[bool, str]:
    host = str(host or "http://localhost:11434").strip().rstrip("/").removesuffix("/api/generate")
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    try:
        response = requests.get(host, timeout=5)
    except requests.RequestException as exc:
        return False, f"Connection failed: {exc}"
    if response.status_code < 400:
        if model == "qwen3.8:27b":
            try:
                show = requests.post(str(host).rstrip("/") + "/api/show", json={"model": model}, timeout=10)
                show.raise_for_status()
                validate_ollama_thinking_metadata(model, show.json(), reasoning_effort)
            except (requests.RequestException, ValueError, TypeError) as exc:
                return False, f"Model verification failed: {exc}"
            return True, "Connection successful; Qwen3.8 thinking controls verified"
        return True, f"Connection successful (HTTP {response.status_code})"
    return False, f"Host responded with HTTP {response.status_code}"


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
    descriptor = st.session_state[keys["payload"]]
    if descriptor and descriptor.get("provider") == "ollama" and descriptor.get("model") == "qwen3.8:27b":
        host = _read_provider_config("ollama").get("host", "http://localhost:11434")
        ok, message = _test_ollama_connection(host, descriptor["model"], descriptor["request_kwargs"].get("reasoning_effort", "xhigh"))
        if not ok:
            st.error(message)
            return
    st.session_state[keys["llm_locked"]] = True
    st.session_state[keys["locked"]] = copy.deepcopy(
        st.session_state[keys["payload"]]
    )


def _unlock_llm(namespace: str) -> None:
    keys = _state_keys(namespace)
    st.session_state[keys["llm_locked"]] = False
    st.session_state[keys["locked"]] = None


def reset_llm_config_panel_sim_engine(namespace: str) -> None:
    suffix = _suffix(namespace)
    for key in list(st.session_state.keys()):
        if str(key).endswith((f"_{suffix}", f"_{suffix}_enabled", f"_{suffix}_mode")):
            del st.session_state[key]
    drafts = dict(st.session_state.get(EDITOR_DRAFTS_KEY, {}))
    drafts.pop(namespace, None)
    st.session_state[EDITOR_DRAFTS_KEY] = drafts


EDITOR_DRAFTS_KEY = "llm_role_editor_drafts"


def role_editor_keys(state: Any, namespace: str) -> list[str]:
    """Only editable model values, never credentials, hosts, or lock flags."""
    suffix = re.escape(_suffix(namespace))
    pattern = re.compile(
        rf"^(?:_saved_)?(?:provider_selectbox|model_selectbox|timeout|fixed_concurrency"
        rf"|param_[A-Za-z0-9_]+|reasoning_[A-Za-z0-9_]+)_{suffix}(?:_enabled|_mode)?$"
    )
    return [str(key) for key in state if pattern.fullmatch(str(key))]


def upgrade_role_editor_widgets(namespace: str, widgets: Any) -> dict[str, Any]:
    """Translate old UI choices before they overlay descriptor-seeded controls.

    Keep legacy keys readable for old checkpoints, but an explicitly saved
    current selector always wins over its legacy counterpart.
    """
    result = {key: copy.deepcopy(widgets[key]) for key in role_editor_keys(widgets, namespace)}
    for key, value in tuple(result.items()):
        if not isinstance(value, bool):
            continue
        if "reasoning_toggle_" in key:
            result.setdefault(key.replace("reasoning_toggle_", "reasoning_", 1), "on" if value else "off")
        elif key.endswith("_enabled"):
            result.setdefault(key[:-len("_enabled")] + "_mode", "Custom" if value else "Default")
    return result


def sanitize_role_editor_bank(namespace: str, bank: Any) -> dict[str, Any]:
    """Keep only this role's non-secret provider/model draft values."""
    if not isinstance(bank, dict):
        return {}
    result = {name: bank[name] for name in ("provider", "model", "selected_provider")
              if isinstance(bank.get(name), str)}
    selected = bank.get("selected_models", {})
    result["selected_models"] = {provider: model
        for provider, model in (selected.items() if isinstance(selected, dict) else ())
        if provider in PROVIDER_MODELS and isinstance(model, str)}
    drafts = result["drafts"] = {}
    request_fields = set(OPENAI_OPENROUTER_PARAMS) | {
        "top_k", "min_p", "repetition_penalty", "reasoning_effort",
        "reasoning_max_tokens", "final_answer_boundary"}
    raw_drafts = bank.get("drafts", {})
    for provider, models in (raw_drafts.items() if isinstance(raw_drafts, dict) else ()):
        if provider not in PROVIDER_MODELS or not isinstance(models, dict):
            continue
        drafts[provider] = {}
        for model, entry in models.items():
            if not isinstance(model, str) or not isinstance(entry, dict):
                continue
            raw = entry.get("payload") or {}
            if not isinstance(raw, dict):
                continue
            payload = {key: copy.deepcopy(raw[key]) for key in (
                "provider", "model", "timeout", "concurrent_requests") if key in raw}
            options = raw.get("request_kwargs") or {}
            payload["request_kwargs"] = {key: copy.deepcopy(value)
                for key, value in (options.items() if isinstance(options, dict) else ()) if key in request_fields}
            widgets = entry.get("widgets") or {}
            if not isinstance(widgets, dict):
                widgets = {}
            drafts[provider][model] = {"payload": payload, "edited": entry.get("edited") is True,
                                      "widgets": upgrade_role_editor_widgets(namespace, widgets)}
    return result


def remember_role_editor(namespace: str, *, from_callback: bool = False) -> None:
    """Detach a role's latest controls from Streamlit's widget lifetime.

    A callback can already contain a new provider/model selection. Save the
    outgoing context under its original identity before preparing the new one.
    """
    state = st.session_state
    banks = copy.deepcopy(state.get(EDITOR_DRAFTS_KEY, {}))
    bank = banks.setdefault(namespace, {})
    payload = copy.deepcopy(state.get(_state_keys(namespace)["payload"]) or {})
    provider = bank.get("provider") if from_callback else payload.get("provider")
    model = bank.get("model") if from_callback else payload.get("model")
    if not provider or not model:
        return
    widgets = {key: copy.deepcopy(state[key]) for key in role_editor_keys(state, namespace)}
    widgets[_key("model_selectbox", namespace)] = model
    widgets[_key("provider_selectbox", namespace)] = next(
        display for display, value in PROVIDER_DISPLAY_MAP.items() if value == provider
    )
    payload.pop("api_key_status", None)
    previous = bank.get("drafts", {}).get(provider, {}).get(model, {})
    entry = {"widgets": widgets, "payload": payload,
             "edited": bool(previous.get("edited") or (from_callback and widgets != previous.get("widgets", {})))}
    bank.setdefault("drafts", {}).setdefault(provider, {})[model] = entry
    bank.setdefault("selected_models", {})[provider] = model
    bank.update(provider=provider, model=model)
    bank['selected_provider'] = provider
    if from_callback:
        selected = PROVIDER_DISPLAY_MAP.get(state.get(_key('provider_selectbox', namespace)), provider)
        bank['selected_provider'] = selected
        if selected == provider:
            bank['selected_models'][provider] = state.get(_key('model_selectbox', namespace), model)
    state[EDITOR_DRAFTS_KEY] = banks


def seed_role_editor(namespace: str, descriptor: dict[str, Any]) -> None:
    """Hydrate missing controls without touching current edits or lock flags."""
    state = st.session_state
    provider, model = descriptor.get("provider"), descriptor.get("model")
    if not provider or not model:
        return
    values = {
        _key("model_selectbox", namespace): model,
        _key("timeout", namespace): descriptor.get("timeout", DEFAULT_TIMEOUT_SECONDS),
    }
    kwargs = descriptor.get("request_kwargs") or {}
    specific = uses_model_specific_controls(provider, model)
    effort = kwargs.get("reasoning_effort")
    if effort is not None:
        values[_reasoning_key(namespace, provider, model)] = _reasoning_from_widgets(
            state, namespace, provider, model, effort)
    fields = set(_ordered_parameters(provider, model, effort))
    values[_qwen_parameter_key(namespace, provider, model, effort, "restored_omitted_fields")] = sorted(fields - set(kwargs))
    for name in fields:
        key = _parameter_key(namespace, provider, model, effort, name)
        values[key + "_mode"] = _parameter_mode(state, key, custom=name in kwargs)
    for name, value in kwargs.items():
        if name in {"reasoning_effort", "final_answer_boundary"}:
            continue
        key = (_qwen_parameter_key(namespace, provider, model, effort, name)
               if specific else _key(f"param_{provider}_{name}", namespace))
        values[key] = ", ".join(value) if name == "stop" and isinstance(value, list) else value
    for key, value in values.items():
        if key not in state:
            state[key] = copy.deepcopy(value)


def role_draft_from_controls(state: Any, namespace: str, descriptor: dict[str, Any]) -> dict[str, Any]:
    """Fold inputs delivered with navigation/save into a detached descriptor."""
    draft = copy.deepcopy(descriptor)
    provider, model = draft.get("provider"), draft.get("model")
    if not provider or not model:
        return draft
    bank = state.get(EDITOR_DRAFTS_KEY, {}).get(namespace, {})
    entry = bank.get("drafts", {}).get(provider, {}).get(model, {})
    widgets = dict(entry.get("widgets", {}))
    widgets.update({key: state[key] for key in role_editor_keys(state, namespace)})
    desired_model = state.get(_key("model_selectbox", namespace), bank.get('selected_models', {}).get(provider, model))
    if desired_model != model:
        raise ValueError("Open this role to finish applying its selected model before locking.")
    kwargs = dict(draft.get("request_kwargs") or {})
    capability = get_model_capability(provider, model)
    reasoning = capability.reasoning if capability else None
    if reasoning:
        kwargs["reasoning_effort"] = _reasoning_from_widgets(
            widgets, namespace, provider, model, kwargs.get("reasoning_effort", reasoning.default))
    specific = uses_model_specific_controls(provider, model)
    mode = kwargs.get("reasoning_effort")
    fields = _ordered_parameters(provider, model, mode)
    if specific and mode != (draft.get("request_kwargs") or {}).get("reasoning_effort"):
        kwargs = {"reasoning_effort": mode, "max_tokens": kwargs.get("max_tokens", 4096),
                  **generation_defaults_for_model(provider, model, mode)}
    for name in fields:
        key = (_qwen_parameter_key(namespace, provider, model, mode, name)
               if specific else _key(f"param_{provider}_{name}", namespace))
        if _parameter_mode(widgets, key, custom=True) == "Default":
            kwargs.pop(name, None)
            continue
        if key not in widgets:
            continue
        value = widgets[key]
        if name == "stop":
            parts = value if isinstance(value, list) else str(value).split(",")
            value = [str(part).strip() for part in parts if str(part).strip()]
        if (name == "seed" and not value) or (name == "stop" and not value):
            kwargs.pop(name, None)
        else:
            kwargs[name] = value
    if mode == "off":
        kwargs.pop("reasoning_max_tokens", None)
    if provider == "openrouter" and model == BOUNDARY_MODEL and mode == "on":
        kwargs["final_answer_boundary"] = FINAL_ANSWER_BOUNDARY_POLICY
    else:
        kwargs.pop("final_answer_boundary", None)
    draft["request_kwargs"] = kwargs
    draft["timeout"] = widgets.get(_key("timeout", namespace), draft.get("timeout"))
    return draft


def prepare_role_editor(namespace: str, provider: str) -> None:
    """Restore a provider/model context before controls can apply defaults."""
    state = st.session_state
    keys = _state_keys(namespace)
    banks = copy.deepcopy(state.get(EDITOR_DRAFTS_KEY, {}))
    bank = banks.setdefault(namespace, {})
    descriptor = copy.deepcopy(state.get(keys["locked"]) if state.get(keys["llm_locked"])
                               else state.get(keys["payload"])) or {}
    old_provider = bank.get("provider", descriptor.get("provider"))
    old_model = bank.get("model", descriptor.get("model"))
    model_key = _key("model_selectbox", namespace)
    model = (bank.get("selected_models", {}).get(provider) if old_provider != provider
             else state.get(model_key, bank.get('selected_models', {}).get(provider, old_model)))
    changed = old_provider != provider or (old_model is not None and model != old_model)
    entry = bank.get("drafts", {}).get(provider, {}).get(model, {})
    if changed:
        for key in role_editor_keys(state, namespace):
            if key != _key("provider_selectbox", namespace):
                del state[key]
        for key, value in entry.get("widgets", {}).items():
            if key in role_editor_keys({key: value}, namespace) and key != _key("provider_selectbox", namespace):
                state[key] = copy.deepcopy(value)
        descriptor = copy.deepcopy(entry.get("payload", {}))
        state[keys["payload"]] = descriptor
        if model:
            state[model_key] = model
    elif entry:
        # Controls can disappear while their role is hidden; raw values (such
        # as an optional setting selector) are more recent than the rendered payload.
        for key, value in entry.get("widgets", {}).items():
            if key not in state and key in role_editor_keys({key: value}, namespace):
                state[key] = copy.deepcopy(value)
    if descriptor.get("provider") == provider:
        seed_role_editor(namespace, descriptor)
    bank.update(provider=provider, model=model)
    state[EDITOR_DRAFTS_KEY] = banks


def shared_provider_locked() -> bool:
    """Report whether the shared provider stage is currently locked."""
    keys = _state_keys(SHARED_PROVIDER_NAMESPACE)
    return bool(st.session_state.get(keys["provider_locked"])) and bool(
        st.session_state.get(keys["locked_provider"])
    )


def _role_namespaces() -> list[str]:
    return list(GENERATOR_ROLE_NAMESPACES.values()) + list(
        AGENT_NAMESPACES.values()
    )


def _locked_descriptor_from_state(
    state: Any,
    namespace: str,
) -> dict[str, Any] | None:
    """Read one committed descriptor without consulting rendered controls."""

    keys = _state_keys(namespace)
    if not bool(state.get(keys["llm_locked"], False)):
        return None
    descriptor = state.get(keys["locked"])
    return copy.deepcopy(descriptor) if isinstance(descriptor, dict) else None


def collect_sim_engine_llm_configuration(state: Any) -> dict[str, Any]:
    """Collect the canonical v2 bundle from namespaced committed state."""

    generator = {
        role: _locked_descriptor_from_state(state, namespace)
        for role, namespace in GENERATOR_ROLE_NAMESPACES.items()
    }
    agent = {
        role: _locked_descriptor_from_state(state, namespace)
        for role, namespace in AGENT_NAMESPACES.items()
    }
    bundle = {
        "schema_version": SIM_ENGINE_LLM_SCHEMA_VERSION,
        "generator": generator,
        "agent": agent,
        "all_locked": all(value is not None for value in generator.values())
        and all(value is not None for value in agent.values()),
    }
    # Embeddings are a run-wide setting stored alongside the role configuration.
    current = state.get("sim_engine_llm_configuration") or {}
    if "pathway_embeddings" in current:
        bundle["pathway_embeddings"] = copy.deepcopy(current["pathway_embeddings"])
    if bundle["all_locked"]:
        bundle = validate_sim_engine_llm_configuration(bundle)
    return copy.deepcopy(bundle)


def publish_sim_engine_llm_configuration(
    state: Any | None = None,
) -> dict[str, Any]:
    """Atomically publish aggregate and global lock mirrors to Session State."""

    target = st.session_state if state is None else state
    bundle = collect_sim_engine_llm_configuration(target)
    shared_keys = _state_keys(SHARED_PROVIDER_NAMESPACE)
    provider_locked = bool(
        target.get(shared_keys["provider_locked"], False)
    ) and bool(target.get(shared_keys["locked_provider"]))
    target["sim_engine_llm_configuration"] = copy.deepcopy(bundle)
    target["llm_locked"] = bool(bundle["all_locked"])
    target["provider_locked"] = provider_locked
    return copy.deepcopy(bundle)


def _any_role_llm_locked() -> bool:
    return any(
        bool(
            st.session_state.get(_key("llm_locked", namespace), False)
        )
        for namespace in _role_namespaces()
    )


def _role_lock_gate_signature() -> tuple[bool, bool]:
    bundle = collect_sim_engine_llm_configuration(st.session_state)
    return (
        _any_role_llm_locked(),
        bool(bundle["all_locked"]),
    )


def _route_role_configuration_event(fragment_key: str, namespace: str, action_key: str) -> None:
    """Keep middle role transitions local; refresh the owner at shared gates.

    Read the current lock flags in the callback because sibling role widgets can
    have been rendered before other roles changed. A role button only toggles
    its own flag; the first/last transitions change the any/all lock predicates.
    """
    roles = list(_role_namespaces())
    locked_count = sum(bool(st.session_state.get(_key("llm_locked", role))) for role in roles)
    unlocking = bool(st.session_state.get(_key("llm_locked", namespace)))
    crosses_gate = locked_count in ((1, len(roles)) if unlocking else (0, len(roles) - 1))
    if crosses_gate:
        route_configuration_event(fragment_key, action_key)


def _role_configuration_event_kwargs(fragment_key: str | None, namespace: str, action_key: str) -> dict:
    if fragment_key is None:
        return {}
    return {
        "on_click": _route_role_configuration_event,
        "args": (fragment_key, namespace, action_key),
    }


def _rerun_after_role_lock_change(
    *,
    before: tuple[bool, bool],
    after: tuple[bool, bool],
    shared_mode: bool,
    configuration_fragment_key: str | None = None,
) -> None:
    if configuration_fragment_key is not None and before != after:
        request_configuration_refresh(configuration_fragment_key)
        return
    # Streamlit permits fragment-scoped reruns only during an actual fragment
    # rerun, including when the function itself has a fragment decorator.
    # Full-script execution must retain an app-scoped fallback.
    context = get_script_run_ctx(suppress_warning=True)
    fragment_run = bool(
        context is not None
        and getattr(context, "fragment_ids_this_run", None)
    )

    use_fragment = (
        shared_mode
        and before == after
        and fragment_run
    )
    st.rerun(scope="fragment" if use_fragment else "app")


def _unlock_shared_provider() -> None:
    """Unlock the shared provider and drop every provider-specific role state."""
    for namespace in _role_namespaces():
        reset_llm_config_panel_sim_engine(namespace)
    _unlock_provider(SHARED_PROVIDER_NAMESPACE)


@st.fragment
def _render_shared_provider_stage(
    *,
    downstream_locked: bool = False,
    render_lock_control: bool = True,
    on_provider_change: Callable[[], None] | None = None,
) -> tuple[bool, str | None]:
    """Render the shared provider controls inside the caller-owned column.

    Returns ``(provider_locked, locked_provider)`` so the caller can gate the
    Generator/Agent role tabs on the locked provider value. ``render_lock_control``
    is presentation-only: when False the Lock/Unlock Provider buttons and the
    locked summary are not rendered, for callers that own a combined lock action.
    ``on_provider_change`` is an optional UI callback invoked when the staged
    provider selectbox changes; computation and persistence are unchanged.
    """
    keys = _init_state(SHARED_PROVIDER_NAMESPACE, 1)
    locked = shared_provider_locked()
    st.caption("Inference Provider")
    displays = list(PROVIDER_DISPLAY_MAP)
    default_index = next(
        (
            index
            for index, display in enumerate(displays)
            if PROVIDER_DISPLAY_MAP[display] == DEFAULT_LLM_PROVIDER
        ),
        0,
    )
    display = st.selectbox(
        "Available Providers",
        displays,
        index=default_index,
        disabled=locked,
        key=_key("provider_selectbox", SHARED_PROVIDER_NAMESPACE),
        on_change=on_provider_change,
    )
    provider = PROVIDER_DISPLAY_MAP[display]
    config = _read_provider_config(provider)
    existing_key = str(config.get("apikey", "")).strip()
    supplied_key = st.text_input(
        f"{display} API key",
        value="",
        type="password",
        placeholder="A key is already available" if existing_key else "Enter API key",
        disabled=locked,
        key=_key(f"api_key_{provider}", SHARED_PROVIDER_NAMESPACE),
        on_change=on_provider_change,
    )
    if supplied_key.strip() and supplied_key.strip() != existing_key:
        config["apikey"] = supplied_key.strip()
        _write_provider_config(provider, config)
        existing_key = supplied_key.strip()
        st.success("Key saved.")
    elif existing_key:
        st.caption(":material/key: Key saved")

    if provider == "ollama":
        host = st.text_input(
            "Ollama host",
            value=str(config.get("host") or "http://localhost:11434"),
            disabled=locked,
            key=_key("ollama_host", SHARED_PROVIDER_NAMESPACE),
            on_change=on_provider_change,
        )
        if host.strip() and host.strip() != str(config.get("host") or "").strip():
            config["host"] = host.strip()
            _write_provider_config(provider, config)
            st.session_state[keys["ollama_ok"]] = None
        if st.button(
            "Test Connection",
            disabled=locked,
            key=_key("test_ollama", SHARED_PROVIDER_NAMESPACE),
        ):
            ok, message = _test_ollama_connection(host)
            st.session_state[keys["ollama_ok"]] = ok
            st.session_state[keys["ollama_message"]] = message
        if st.session_state[keys["ollama_ok"]] is True:
            st.success(st.session_state[keys["ollama_message"]])
        elif st.session_state[keys["ollama_ok"]] is False:
            st.error(st.session_state[keys["ollama_message"]])

    provider_ready = provider == "ollama" or bool(existing_key)
    if not locked:
        if render_lock_control and st.button(
            "Lock Provider",
            disabled=not provider_ready,
            key=_key("lock_provider", SHARED_PROVIDER_NAMESPACE),
            use_container_width=True,
        ):
            _lock_provider(SHARED_PROVIDER_NAMESPACE, provider)
            publish_sim_engine_llm_configuration()
            st.rerun()
    else:
        locked_provider = str(
            st.session_state.get(keys["locked_provider"]) or provider
        )
        if render_lock_control:
            if st.button(
                "Unlock Provider",
                disabled=_any_role_llm_locked() or downstream_locked,
                key=_key("unlock_provider", SHARED_PROVIDER_NAMESPACE),
                use_container_width=True,
            ):
                _unlock_shared_provider()
                publish_sim_engine_llm_configuration()
                st.rerun()
            st.success(
                f"Provider locked: **{locked_provider.title()}**. "
                "Configure one model per Generator and Agent role on the right."
            )
        return True, locked_provider
    return False, None


def _qwen_parameter_key(namespace: str, provider: str, model: str, mode: str, name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", model.lower())
    return _key(f"param_{provider}_{slug}_{mode}_{name}", namespace)


def _ordered_parameters(provider: str, model: str, mode: str | None) -> tuple[str, ...]:
    """Presentation order is shared; capabilities still own request support."""
    if uses_model_specific_controls(provider, model):
        fields = set(generation_fields_for_model(provider, model))
    else:
        fallback = (list(OLLAMA_OPTION_MAP) if provider == "ollama"
                    else OPENAI_OPENROUTER_PARAMS)
        fields = set(request_fields_for_model(provider, model, fallback))
    if reasoning_budget_supported(provider, model) and mode != "off":
        fields.add("reasoning_max_tokens")
    return tuple(name for name in PARAMETER_ORDER if name in fields)


def _parameter_key(namespace: str, provider: str, model: str, mode: str | None, name: str) -> str:
    return (_qwen_parameter_key(namespace, provider, model, mode, name)
            if uses_model_specific_controls(provider, model)
            else _key(f"param_{provider}_{name}", namespace))


def _parameter_mode(widgets: Any, key: str, *, custom: bool) -> str:
    """Read current selectors or legacy checkbox state, including evicted widgets."""
    for candidate in (key + "_mode", "_saved_" + key + "_mode"):
        value = widgets.get(candidate)
        if value in ("Default", "Custom"):
            return value
    for candidate in (key + "_enabled", "_saved_" + key + "_enabled"):
        if isinstance(widgets.get(candidate), bool):
            return "Custom" if widgets[candidate] else "Default"
    return "Custom" if custom else "Default"


def _reasoning_key(namespace: str, provider: str, model: str, *, legacy: bool = False) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", model.lower())
    return _key(f"reasoning{'_toggle' if legacy else ''}_{provider}_{slug}", namespace)


def _reasoning_from_widgets(widgets: Any, namespace: str, provider: str, model: str, default: str) -> str:
    key = _reasoning_key(namespace, provider, model)
    for candidate in (key, "_saved_" + key):
        if isinstance(widgets.get(candidate), str):
            return widgets[candidate]
    legacy = _reasoning_key(namespace, provider, model, legacy=True)
    for candidate in (legacy, "_saved_" + legacy):
        if isinstance(widgets.get(candidate), bool):
            return "on" if widgets[candidate] else "off"
    return default


def _seed_cached_widget(key: str) -> None:
    cache = "_saved_" + key
    if key not in st.session_state and cache in st.session_state:
        st.session_state[key] = copy.deepcopy(st.session_state[cache])


def _save_cached_widget(key: str, value: Any) -> None:
    st.session_state["_saved_" + key] = copy.deepcopy(value)


def _render_parameter(
    name: str,
    *,
    namespace: str,
    provider: str,
    disabled: bool,
    default: Any = None,
    on_change: Callable[[], None] | None = None,
    widget_key: str | None = None,
    bounds: tuple[float, float] | None = None,
) -> tuple[str, Any] | None:
    key = widget_key or _key(f"param_{provider}_{name}", namespace)
    if name == "temperature":
        value = st.slider(
            PARAMETER_LABELS[name],
            float(bounds[0]) if bounds else 0.0,
            float(bounds[1]) if bounds else 2.0,
            float(1.0 if default is None else default),
            0.05,
            key=key,
            disabled=disabled,
            on_change=on_change,
        )
        return name, float(value)
    if name == "max_tokens":
        value = st.number_input(
            PARAMETER_LABELS[name],
            min_value=1,
            max_value=int(bounds[1]) if bounds else MAX_REQUEST_TOKENS,
            value=int(4096 if default is None else default),
            step=256,
            key=key,
            disabled=disabled,
            on_change=on_change,
        )
        return name, int(value)
    if name in {"top_k", "min_p", "repetition_penalty", "reasoning_max_tokens"}:
        lower, upper = bounds or ((0, 1000) if name == "top_k" else (1, MAX_REQUEST_TOKENS) if name == "reasoning_max_tokens" else (0.0, 2.0) if name == "repetition_penalty" else (0.0, 1.0))
        integer = name in {"top_k", "reasoning_max_tokens"}
        cast = int if integer else float
        value = st.number_input(PARAMETER_LABELS[name], min_value=cast(lower), max_value=cast(upper),
            value=cast(default if default is not None else 1024 if name == "reasoning_max_tokens" else 20 if name == "top_k" else 1.0 if name == "repetition_penalty" else 0.0),
            step=1 if integer else .01, key=key, disabled=disabled, on_change=on_change)
        return name, cast(value)
    if name == "top_p":
        value = st.slider(
            PARAMETER_LABELS[name],
            float(bounds[0]) if bounds else 0.0,
            float(bounds[1]) if bounds else 1.0,
            float(1.0 if default is None else default),
            0.01,
            key=key,
            disabled=disabled,
            on_change=on_change,
        )
        return name, float(value)
    if name in {"presence_penalty", "frequency_penalty"}:
        value = st.slider(
            PARAMETER_LABELS[name],
            float(bounds[0]) if bounds else -2.0,
            float(bounds[1]) if bounds else 2.0,
            float(0.0 if default is None else default),
            0.1,
            key=key,
            disabled=disabled,
            on_change=on_change,
        )
        return name, float(value)
    if name == "seed":
        value = st.number_input(
            "Seed (0 = unset)",
            min_value=0,
            value=int(0 if default is None else default),
            step=1,
            key=key,
            disabled=disabled,
            on_change=on_change,
        )
        return (name, int(value)) if int(value) > 0 else None
    if name == "stop":
        default_text = (
            ", ".join(str(item) for item in default)
            if isinstance(default, list)
            else str(default or "")
        )
        value = st.text_input(
            "Stop sequences (comma-separated)",
            value=default_text,
            key=key,
            disabled=disabled,
            on_change=on_change,
        )
        tokens = [item.strip() for item in value.split(",") if item.strip()]
        return (name, tokens) if tokens else None
    return None


def _render_role_provider_stage(
    namespace: str,
    keys: dict[str, str],
    *,
    default_provider: str | None,
    fully_locked: bool,
    render_lock_control: bool = True,
    on_interaction: Callable[[], None] | None = None,
) -> str:
    """Render the standalone per-panel provider selection column."""
    provider_is_locked = fully_locked or (
        render_lock_control and bool(st.session_state[keys["provider_locked"]])
    )
    st.caption("Inference Provider")
    displays = list(PROVIDER_DISPLAY_MAP)
    default_index = next(
        (
            index
            for index, display in enumerate(displays)
            if PROVIDER_DISPLAY_MAP[display] == default_provider
        ),
        0,
    )
    display = st.selectbox(
        "Available Providers",
        displays,
        index=default_index,
        disabled=provider_is_locked,
        key=_key("provider_selectbox", namespace),
        on_change=on_interaction,
    )
    provider = PROVIDER_DISPLAY_MAP[display]
    config = _read_provider_config(provider)
    existing_key = str(config.get("apikey", "")).strip()
    supplied_key = st.text_input(
        f"{display} API key",
        value="",
        type="password",
        placeholder="A key is already available" if existing_key else "Enter API key",
        disabled=provider_is_locked,
        key=_key(f"api_key_{provider}", namespace),
        on_change=on_interaction,
    )
    if supplied_key.strip() and supplied_key.strip() != existing_key:
        config["apikey"] = supplied_key.strip()
        _write_provider_config(provider, config)
        existing_key = supplied_key.strip()
        st.success("Key saved.")
    elif existing_key:
        st.caption(":material/key: Key saved")

    if provider == "ollama":
        host = st.text_input(
            "Ollama host",
            value=str(config.get("host") or "http://localhost:11434"),
            disabled=provider_is_locked,
            key=_key("ollama_host", namespace),
            on_change=on_interaction,
        )
        if host.strip() and host.strip() != str(config.get("host") or "").strip():
            config["host"] = host.strip()
            _write_provider_config(provider, config)
            st.session_state[keys["ollama_ok"]] = None
        if st.button(
            "Test Connection",
            disabled=provider_is_locked,
            key=_key("test_ollama", namespace),
        ):
            ok, message = _test_ollama_connection(host)
            st.session_state[keys["ollama_ok"]] = ok
            st.session_state[keys["ollama_message"]] = message
        if st.session_state[keys["ollama_ok"]] is True:
            st.success(st.session_state[keys["ollama_message"]])
        elif st.session_state[keys["ollama_ok"]] is False:
            st.error(st.session_state[keys["ollama_message"]])

    provider_ready = provider == "ollama" or bool(existing_key)
    if not render_lock_control:
        return provider
    if not st.session_state[keys["provider_locked"]]:
        if st.button(
            "Lock Provider",
            disabled=not provider_ready or fully_locked,
            key=_key("lock_provider", namespace),
            use_container_width=True,
        ):
            _lock_provider(namespace, provider)
            publish_sim_engine_llm_configuration()
            st.rerun()

    else:
        if st.button(
            "Unlock Provider",
            disabled=fully_locked,
            key=_key("unlock_provider", namespace),
            use_container_width=True,
        ):
            _unlock_provider(namespace)
            publish_sim_engine_llm_configuration()
            st.rerun()

    return provider


@st.fragment
def render_llm_config_panel_sim_engine(
    title: str,
    *,
    namespace: str,
    description: str = "",
    show_concurrency: bool = True,
    concurrent_requests_default: int = 1,
    concurrency_help: str = "",
    default_provider: str | None = None,
    default_model: str | None = None,
    default_request_kwargs: dict[str, Any] | None = None,
    default_reasoning_effort: str | None = None,
    fixed_concurrent_requests: int | None = None,
    fixed_provider: str | None = None,
    unlock_disabled: bool = False,
    configuration_fragment_key: str | None = None,
    render_lock_control: bool = True,
    on_interaction: Callable[[], None] | None = None,
) -> dict[str, Any] | None:
    """Render one provider/model lock state machine.

    ``fixed_provider`` switches the panel to model-only mode: the shared
    provider stage owns provider selection, and only the model column renders.
    ``render_lock_control`` is presentation-only: when False the per-role
    Lock/Unlock buttons are not rendered, for callers that combine all role
    locks into one action. Draft computation and committed state are unchanged.
    ``on_interaction`` lets the caller preserve draft controls and refresh the
    workspace before switching roles, providers, or models.
    """
    keys = _init_state(namespace, concurrent_requests_default)
    request_defaults = dict(default_request_kwargs or {})
    st.subheader(title)
    if description:
        st.caption(description)

    fully_locked = bool(st.session_state[keys["llm_locked"]])
    shared_mode = fixed_provider is not None
    locked_provider = (
        str(fixed_provider)
        if shared_mode
        else st.session_state[keys["locked_provider"]]
    )
    provider_ready = shared_mode or bool(st.session_state[keys["provider_locked"]])
    if provider_ready and locked_provider:
        prepare_role_editor(namespace, locked_provider)
    if shared_mode:
        model_column = st.container()
    else:
        provider_column, model_column = st.columns([1, 3])
        with provider_column:
            _render_role_provider_stage(
                namespace,
                keys,
                default_provider=default_provider,
                fully_locked=fully_locked,
            )

    with model_column:
        if provider_ready and locked_provider:
            models = PROVIDER_MODELS.get(locked_provider, [])
            selected_model = st.selectbox(
                "Model",
                models,
                index=models.index(default_model) if default_model in models else 0,
                disabled=fully_locked,
                key=_key("model_selectbox", namespace),
                on_change=on_interaction,
            )
            request_kwargs: dict[str, Any] = {}
            capability = get_model_capability(locked_provider, selected_model)
            reasoning = capability.reasoning if capability is not None else None
            if reasoning is not None:
                default_reasoning = _default_reasoning_choice(
                    reasoning,
                    selected_model=selected_model,
                    default_model=default_model,
                    requested=default_reasoning_effort,
                )
                reasoning_widget_key = _reasoning_key(namespace, locked_provider, selected_model)
                if reasoning_widget_key not in st.session_state:
                    st.session_state[reasoning_widget_key] = _reasoning_from_widgets(
                        st.session_state, namespace, locked_provider, selected_model, default_reasoning)
                request_kwargs["reasoning_effort"] = st.selectbox(
                    "Reasoning effort", list(reasoning.choices),
                    disabled=fully_locked, key=reasoning_widget_key,
                    format_func=lambda value: value.title(), on_change=on_interaction,
                )
                _save_cached_widget(reasoning_widget_key, request_kwargs["reasoning_effort"])

            mode = request_kwargs.get("reasoning_effort")
            specific = uses_model_specific_controls(locked_provider, selected_model)
            presets = generation_defaults_for_model(locked_provider, selected_model, mode) if specific else {}
            # Qwen role overrides seed only the configured default model/mode.
            # Existing controls retain priority; other modes keep their presets.
            if selected_model == default_model == OPENROUTER_QWEN_38_27B and (
                reasoning is None or mode == _default_reasoning_choice(
                    reasoning, selected_model=selected_model, default_model=default_model,
                    requested=default_reasoning_effort,
                )
            ):
                presets.update(request_defaults)
            bounds = parameter_bounds_for_model(locked_provider, selected_model, mode)
            if selected_model != default_model and int(request_defaults.get("max_tokens") or 0) > bounds["max_tokens"][1]:
                if selected_model == "google/gemini-3.8-flash":
                    request_defaults["max_tokens"] = int(bounds["max_tokens"][1])
                else:
                    request_defaults.pop("max_tokens")
            omitted_key = _qwen_parameter_key(namespace, locked_provider, selected_model, mode, "restored_omitted_fields")
            omitted_fields = set(st.session_state.get(omitted_key, ()))
            for parameter in _ordered_parameters(locked_provider, selected_model, mode):
                widget_key = _parameter_key(namespace, locked_provider, selected_model, mode, parameter)
                optional = parameter in omitted_fields or parameter in {"seed", "stop"} or (
                    (selected_model in {"qwen/qwen3.8-flash", "z-ai/glm-5.3"}
                     or selected_model in MISTRAL_OUTPUT_LIMITS)
                    and parameter not in presets and parameter != "max_tokens"
                )
                enabled = True
                if optional:
                    source_column, value_column = st.columns([2, 3], vertical_alignment="bottom")
                    with source_column:
                        mode_key = widget_key + "_mode"
                        if mode_key not in st.session_state:
                            st.session_state[mode_key] = _parameter_mode(
                                st.session_state, widget_key, custom=False)
                        source = st.selectbox(
                            f"{PARAMETER_LABELS[parameter]} setting", ("Default", "Custom"),
                            key=mode_key, disabled=fully_locked, on_change=on_interaction,
                            help="Default leaves this parameter to the provider. Custom sends the displayed value.",
                        )
                        _save_cached_widget(mode_key, source)
                        enabled = source == "Custom"
                else:
                    value_column = st.container()
                with value_column:
                    _seed_cached_widget(widget_key)
                    default_value = presets.get(parameter, request_defaults.get(parameter) if parameter == "max_tokens" or not specific else None)
                    rendered = _render_parameter(
                        parameter, namespace=namespace, provider=locked_provider,
                        disabled=fully_locked or not enabled, default=default_value,
                        on_change=on_interaction, widget_key=widget_key, bounds=bounds.get(parameter),
                    )
                    if rendered is not None:
                        name, value = rendered
                        if enabled:
                            request_kwargs[name] = value
                        _save_cached_widget(widget_key, st.session_state.get(widget_key, value))
            if specific and locked_provider == "ollama" and st.button(
                "Verify selected model", key=_key("verify_qwen38", namespace), disabled=fully_locked,
            ):
                host = _read_provider_config("ollama").get("host", "http://localhost:11434")
                ok, message = _test_ollama_connection(host, selected_model, mode)
                (st.success if ok else st.error)(message)

            if (
                locked_provider == "openrouter"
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
                    value=DEFAULT_TIMEOUT_SECONDS,
                    step=10,
                    disabled=fully_locked,
                    key=_key("timeout", namespace),
                    on_change=on_interaction,
                )
            )
            concurrent_requests = 1
            if fixed_concurrent_requests is not None:
                concurrent_requests = int(fixed_concurrent_requests)
                st.session_state[keys["concurrency"]] = concurrent_requests
                if show_concurrency:
                    st.number_input(
                        "Concurrent requests",
                        min_value=concurrent_requests,
                        max_value=concurrent_requests,
                        value=concurrent_requests,
                        disabled=True,
                        key=_key("fixed_concurrency", namespace),
                        help="Concurrency is fixed for this runtime release.",
                    )
            elif show_concurrency and locked_provider in ASYNC_PROVIDERS:
                concurrent_requests = int(
                    st.number_input(
                        "Concurrent requests",
                        min_value=1,
                        max_value=30,
                        step=1,
                        disabled=fully_locked,
                        key=keys["concurrency"],
                        help=concurrency_help or "Maximum LLM requests to run at once.",
                    )
                )
            else:
                st.session_state[keys["concurrency"]] = 1
                if show_concurrency and locked_provider not in ASYNC_PROVIDERS:
                    st.caption("Synchronous provider · concurrency fixed at 1")
            concurrent_requests = max(1, min(30, concurrent_requests))
            provider_config = _read_provider_config(locked_provider)
            has_key = bool(str(provider_config.get("apikey", "")).strip())
            descriptor = {
                "provider": locked_provider,
                "model": selected_model,
                "timeout": timeout,
                "request_kwargs": request_kwargs,
                "concurrent_requests": concurrent_requests,
                "api_key_status": (
                    "available" if has_key or locked_provider == "ollama" else "missing"
                ),
            }
            if not fully_locked:
                st.session_state[keys["payload"]] = descriptor
            remember_role_editor(namespace)
        else:
            st.info("Lock a provider to configure its model.")

    role_unlock_blocked = bool(
        unlock_disabled
        or (
            shared_mode
            and llm_unlock_is_blocked(st.session_state)
        )
    )
    if render_lock_control:
        if not st.session_state[keys["llm_locked"]]:
            if configuration_action_triggered(
                st.button(
                    'Lock LLM Configuration',
                    disabled=not (provider_ready and bool(st.session_state[keys['payload']])),
                    key=_key('lock_llm', namespace),
                    **_role_configuration_event_kwargs(
                        configuration_fragment_key, namespace, _key('lock_llm', namespace),
                    ),
                    use_container_width=True,
                ),
                _key('lock_llm', namespace),
                allowed=provider_ready and bool(st.session_state[keys['payload']]),
            ):
                before = _role_lock_gate_signature()
                _lock_llm(namespace)
                publish_sim_engine_llm_configuration()
                after = _role_lock_gate_signature()
                _rerun_after_role_lock_change(
                    before=before,
                    after=after,
                    shared_mode=shared_mode,
                    configuration_fragment_key=configuration_fragment_key,
                )
        else:
            if configuration_action_triggered(
                st.button(
                    'Unlock LLM Configuration',
                    disabled=role_unlock_blocked,
                    key=_key('unlock_llm', namespace),
                    **_role_configuration_event_kwargs(
                        configuration_fragment_key, namespace, _key('unlock_llm', namespace),
                    ),
                    use_container_width=True,
                ),
                _key('unlock_llm', namespace),
                allowed=not role_unlock_blocked,
            ):
                if not role_unlock_blocked:
                    before = _role_lock_gate_signature()
                    _unlock_llm(namespace)
                    publish_sim_engine_llm_configuration()
                    after = _role_lock_gate_signature()
                    _rerun_after_role_lock_change(
                        before=before,
                        after=after,
                        shared_mode=shared_mode,
                        configuration_fragment_key=configuration_fragment_key,
                    )
            st.success("LLM configuration is locked.")

    locked = st.session_state[keys["locked"]]
    return copy.deepcopy(locked) if isinstance(locked, dict) else None


@st.fragment
def render_sim_engine_llm_configuration(
    *,
    downstream_locked: bool = False,
    configuration_fragment_key: str | None = None,
) -> dict[str, Any]:
    """Use the same role providers and group locks in both dashboard layouts."""
    from simulation_engine.interface_designs.llm_workspace_view import render_llm_workspace

    st.session_state['_simulation_configuration_llm_parent'] = configuration_fragment_key
    render_llm_workspace(navigation=lambda: None, synchronize=lambda: None)
    return publish_sim_engine_llm_configuration()


def _restore_locked_descriptor(namespace: str, descriptor: dict[str, Any]) -> None:
    """Restore one validated descriptor and every widget value it owns."""

    reverse_provider = {
        provider: display for display, provider in PROVIDER_DISPLAY_MAP.items()
    }
    reset_llm_config_panel_sim_engine(namespace)
    keys = _init_state(namespace, 1)
    provider = descriptor["provider"]
    st.session_state[keys["provider_locked"]] = True
    st.session_state[keys["locked_provider"]] = provider
    st.session_state[keys["llm_locked"]] = True
    st.session_state[keys["payload"]] = copy.deepcopy(descriptor)
    st.session_state[keys["locked"]] = copy.deepcopy(descriptor)
    st.session_state[keys["concurrency"]] = 1
    st.session_state[_key("provider_selectbox", namespace)] = reverse_provider[provider]
    seed_role_editor(namespace, descriptor)


def validate_sim_engine_llm_artifact_state(configuration: Any) -> dict[str, Any]:
    """Validate a complete or partial artifact bundle without changing state."""

    if not isinstance(configuration, dict):
        raise TypeError("Artifact LLM configuration must be a dictionary")
    expected = {"schema_version", "generator", "agent", "all_locked"}
    if set(configuration) - {"pathway_embeddings"} != expected:
        raise ValueError(
            "Artifact LLM configuration fields are invalid; "
            f"missing={sorted(expected - set(configuration))}, "
            f"extra={sorted(set(configuration) - expected)}"
        )
    schema_version = configuration.get("schema_version")
    if schema_version not in (
        SIM_ENGINE_LLM_SCHEMA_VERSION,
        LEGACY_SIM_ENGINE_LLM_SCHEMA_VERSION,
    ):
        raise ValueError(
            "Unsupported LLM configuration schema; expected "
            f"{SIM_ENGINE_LLM_SCHEMA_VERSION}"
        )
    raw_agent = configuration.get("agent")
    if not isinstance(raw_agent, dict) or set(raw_agent) != set(
        SIM_ENGINE_AGENT_LLM_ROLES
    ):
        raise ValueError("Artifact LLM Agent roles are invalid")
    raw_generator = configuration.get("generator")
    if schema_version == LEGACY_SIM_ENGINE_LLM_SCHEMA_VERSION:
        # v1 stored one Generator descriptor; expand it across the v2
        # stage roles so old artifacts keep restoring.
        raw_generator = {
            role: copy.deepcopy(raw_generator)
            for role in SIM_ENGINE_GENERATOR_LLM_ROLES
        }
    if not isinstance(raw_generator, dict) or set(raw_generator) != set(
        SIM_ENGINE_GENERATOR_LLM_ROLES
    ):
        raise ValueError("Artifact LLM Generator roles are invalid")

    raw_descriptors = {
        GENERATOR_ROLE_NAMESPACES[role]: raw_generator[role]
        for role in SIM_ENGINE_GENERATOR_LLM_ROLES
    }
    raw_descriptors.update(
        {
            AGENT_NAMESPACES[role]: raw_agent[role]
            for role in SIM_ENGINE_AGENT_LLM_ROLES
        }
    )
    normalized_by_namespace: dict[str, dict[str, Any] | None] = {}
    for namespace, raw_descriptor in raw_descriptors.items():
        if raw_descriptor is None:
            normalized_by_namespace[namespace] = None
            continue
        normalized_descriptor = validate_sim_engine_llm_descriptor(
            raw_descriptor,
            label=f"Artifact {namespace} LLM descriptor",
        )
        normalized_by_namespace[namespace] = normalized_descriptor

    all_locked = all(value is not None for value in normalized_by_namespace.values())
    if bool(configuration.get("all_locked", False)) != all_locked:
        raise ValueError("Artifact LLM all_locked does not match its descriptors")
    normalized = {
        "schema_version": SIM_ENGINE_LLM_SCHEMA_VERSION,
        "generator": {
            role: normalized_by_namespace[GENERATOR_ROLE_NAMESPACES[role]]
            for role in SIM_ENGINE_GENERATOR_LLM_ROLES
        },
        "agent": {
            role: normalized_by_namespace[AGENT_NAMESPACES[role]]
            for role in SIM_ENGINE_AGENT_LLM_ROLES
        },
        "all_locked": all_locked,
    }
    if "pathway_embeddings" in configuration:
        from simulation_engine.sub_agents.pathway_retrieval import normalize_pathway_embeddings
        normalized["pathway_embeddings"] = normalize_pathway_embeddings(configuration["pathway_embeddings"])
    return copy.deepcopy(normalized)


def _restore_shared_provider(provider: str) -> None:
    """Lock the shared provider stage around a restored artifact bundle."""
    reverse_provider = {
        value: display for display, value in PROVIDER_DISPLAY_MAP.items()
    }
    reset_llm_config_panel_sim_engine(SHARED_PROVIDER_NAMESPACE)
    keys = _init_state(SHARED_PROVIDER_NAMESPACE, 1)
    st.session_state[keys["provider_locked"]] = True
    st.session_state[keys["locked_provider"]] = provider
    st.session_state[_key("provider_selectbox", SHARED_PROVIDER_NAMESPACE)] = (
        reverse_provider[provider]
    )


def restore_sim_engine_llm_artifact_state(configuration: Any) -> dict[str, Any]:
    """Restore a prevalidated complete or partially locked artifact bundle."""

    normalized = validate_sim_engine_llm_artifact_state(configuration)
    # Clear any stale v1 single-Generator panel state before restoring.
    reset_llm_config_panel_sim_engine(GENERATOR_NAMESPACE)
    descriptors = {
        GENERATOR_ROLE_NAMESPACES[role]: normalized["generator"][role]
        for role in SIM_ENGINE_GENERATOR_LLM_ROLES
    }
    descriptors.update(
        {
            AGENT_NAMESPACES[role]: normalized["agent"][role]
            for role in SIM_ENGINE_AGENT_LLM_ROLES
        }
    )
    # The shared flag is retained as a readiness mirror for older callers.
    # Every role restores its own provider; mixed-provider saves are lossless.
    shared_provider = next(
        (
            descriptor["provider"]
            for descriptor in descriptors.values()
            if descriptor is not None
        ),
        None,
    )
    if shared_provider is not None:
        _restore_shared_provider(shared_provider)
    for namespace, descriptor in descriptors.items():
        if descriptor is None:
            reset_llm_config_panel_sim_engine(namespace)
        else:
            _restore_locked_descriptor(namespace, descriptor)
    st.session_state["sim_engine_llm_configuration"] = copy.deepcopy(normalized)
    st.session_state.pop("preview_llm_embedding_model", None)
    return copy.deepcopy(normalized)


def restore_sim_engine_llm_configuration_state(configuration: Any) -> dict[str, Any]:
    """Restore all seven namespaced lock states from a complete v1 bundle."""

    normalized = validate_sim_engine_llm_configuration(configuration)
    restored = restore_sim_engine_llm_artifact_state(normalized)
    if not restored["all_locked"]:
        raise ValueError("Complete LLM configuration did not restore as locked")
    return restored


__all__ = [
    "AGENT_NAMESPACES",
    "CONFIG_DIR",
    "GENERATOR_NAMESPACE",
    "GENERATOR_ROLE_NAMESPACES",
    "PROVIDER_DISPLAY_MAP",
    "PROVIDER_MODELS",
    "SHARED_PROVIDER_NAMESPACE",
    "collect_sim_engine_llm_configuration",
    "publish_sim_engine_llm_configuration",
    "render_llm_config_panel_sim_engine",
    "render_sim_engine_llm_configuration",
    "reset_llm_config_panel_sim_engine",
    "restore_sim_engine_llm_artifact_state",
    "restore_sim_engine_llm_configuration_state",
    "shared_provider_locked",
    "validate_sim_engine_llm_artifact_state",
]
