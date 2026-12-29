"""Model-specific controls owned by this builder, with durable task/model/mode state.

The original Qwen module and public aliases retain all existing Qwen widget keys.
"""
from __future__ import annotations

import re
from typing import Any
import streamlit as st

from pre_simulation.pathway_builder.llm.llm_model_capabilities_memory_pathway import (
    generation_defaults_for_model, generation_fields_for_model,
    get_model_capability, parameter_bounds_for_model, reasoning_budget_supported,
    validate_model_request_kwargs, model_specific_controls_family,
)


def _scope(namespace: str, provider: str, model: str) -> str:
    token = re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
    family = model_specific_controls_family(provider, model)
    return f"{family}_{namespace}_{provider}_{token}"


def _durable_key(namespace: str, provider: str, model: str) -> str:
    family = model_specific_controls_family(provider, model)
    return f"{family}_durable_{namespace}"


def initialize_model_specific_state(state: Any, provider: str, model: str, namespace: str, restored_descriptor: dict | None = None, default_request_kwargs: dict | None = None) -> tuple[str, str, dict]:
    """Seed a new state once; explicit edits and per-mode settings remain durable."""
    scope = _scope(namespace, provider, model)
    capability = get_model_capability(provider, model)
    restored = restored_descriptor or {}
    matching_descriptor = restored.get("provider") == provider and restored.get("model") == model
    if matching_descriptor and model == "google/gemini-3.8-flash":
        validate_model_request_kwargs(provider, model, restored.get("request_kwargs"), require_reasoning=True)
    saved = dict(restored.get("request_kwargs") or {}) if matching_descriptor else {}
    # Non-widget storage survives Streamlit removing widgets for inactive models/modes.
    durable_key = _durable_key(namespace, provider, model)
    durable = state.setdefault(durable_key, {})
    for key, value in durable.items():
        if key.startswith(scope + "_"):
            state.setdefault(key, value)
    mode_key = f"{scope}_reasoning_effort"
    if mode_key not in state:
        state[mode_key] = saved.get("reasoning_effort", capability.reasoning.default)
    mode = state[mode_key]
    capability.reasoning.native_value(mode)
    prefix = f"{scope}_{mode}"
    defaults = generation_defaults_for_model(provider, model, mode)
    same_mode = saved.get("reasoning_effort", capability.reasoning.default) == mode
    task_max_tokens = (default_request_kwargs or {}).get("max_tokens", 4096)
    if capability.max_output_tokens and task_max_tokens is not None:
        task_max_tokens = min(task_max_tokens, capability.max_output_tokens)
    initial = saved if matching_descriptor and same_mode else {**defaults, "max_tokens": task_max_tokens}
    # A restored sparse descriptor deliberately omits generation fields.
    default_fields_key = f"{prefix}_default_fields"
    state.setdefault(default_fields_key, [name for name in defaults if name in initial])
    default_fields = state[default_fields_key]
    fields = list(generation_fields_for_model(provider, model))
    if reasoning_budget_supported(provider, model) and mode != "off":
        fields.append("reasoning_max_tokens")
    for name in fields:
        if name not in default_fields:
            state.setdefault(f"{prefix}_{name}_enabled", name in initial and initial[name] is not None)
        if name in initial and initial[name] is not None:
            state.setdefault(f"{prefix}_{name}", initial[name])
    return scope, prefix, initial


def render_model_specific_controls(provider: str, model: str, namespace: str, *, disabled: bool = False, restored_descriptor: dict | None = None, verify_ollama=None, host: str = "", default_request_kwargs: dict | None = None) -> dict:
    scope, _prefix, _initial = initialize_model_specific_state(st.session_state, provider, model, namespace, restored_descriptor, default_request_kwargs)
    capability = get_model_capability(provider, model)
    choices = list(capability.reasoning.choices)
    mode = st.selectbox("Thinking" if capability.reasoning.mode == "toggle" else "Reasoning effort", choices,
                        key=f"{scope}_reasoning_effort", disabled=disabled)
    # The selectbox can change the active mode on this rerun.
    _scope_value, prefix, initial = initialize_model_specific_state(st.session_state, provider, model, namespace, restored_descriptor, default_request_kwargs)
    guide_defaults = generation_defaults_for_model(provider, model, mode)
    defaults = {name: guide_defaults[name] for name in st.session_state[f"{prefix}_default_fields"] if name in guide_defaults}
    bounds = parameter_bounds_for_model(provider, model, mode)
    options: dict[str, Any] = {"reasoning_effort": mode}
    fields = list(generation_fields_for_model(provider, model))
    if reasoning_budget_supported(provider, model) and mode != "off":
        fields.append("reasoning_max_tokens")
    labels = {"temperature": "Temperature", "top_p": "Top-p", "top_k": "Top-k", "min_p": "Min-p",
              "presence_penalty": "Presence penalty", "frequency_penalty": "Frequency penalty",
              "repetition_penalty": "Repetition penalty", "max_tokens": "Maximum response tokens",
              "reasoning_max_tokens": "Reasoning token budget", "seed": "Random seed", "stop": "Stop sequences"}
    fallback = {"temperature": .6 if model.endswith("-flash") else 1.0, "top_p": 1.0, "top_k": 20,
                "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0,
                "max_tokens": 4096, "reasoning_max_tokens": 4096, "seed": 1, "stop": []}
    st.caption("Sampling settings follow the selected thinking mode. Optional settings use the provider default until enabled.")
    for name in fields:
        if name not in defaults and not st.checkbox(f"Set {labels[name].lower()}", key=f"{prefix}_{name}_enabled", disabled=disabled):
            continue
        key = f"{prefix}_{name}"
        if key not in st.session_state:
            st.session_state[key] = initial.get(name, defaults.get(name, fallback[name]))
        if name == "stop":
            text_key = key + "_text"
            st.session_state.setdefault(text_key, ", ".join(st.session_state[key]))
            text = st.text_input("Stop sequences (comma-separated)", key=text_key, disabled=disabled)
            value = [item.strip() for item in text.split(",") if item.strip()]
            if value:
                options[name] = value
            continue
        lower, upper = bounds.get(name, (1, 4294967295))
        integer = name in {"max_tokens", "reasoning_max_tokens", "top_k", "seed"}
        value = st.number_input(labels[name], min_value=int(lower) if integer else float(lower),
                                max_value=int(upper) if integer else float(upper),
                                step=1 if integer else .01, key=key, disabled=disabled)
        options[name] = int(value) if integer else float(value)
    validate_model_request_kwargs(provider, model, options)
    if provider == "ollama" and verify_ollama is not None:
        verification_key = f"{scope}_verification"
        if st.button("Verify installed model", key=f"{scope}_verify", disabled=disabled):
            st.session_state[verification_key] = verify_ollama(host, model, mode)
        result = st.session_state.get(verification_key)
        if result:
            (st.caption if result[0] else st.error)(result[1])
    durable = dict(st.session_state.get(_durable_key(namespace, provider, model), {}))
    durable.update({key: value for key, value in st.session_state.items() if key.startswith(scope + "_")})
    st.session_state[_durable_key(namespace, provider, model)] = durable
    return options


# Backward-compatible entry points preserve the original Qwen controls API.
initialize_qwen38_state = initialize_model_specific_state
render_qwen38_controls = render_model_specific_controls
