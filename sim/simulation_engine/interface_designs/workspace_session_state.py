"""Workspace bootstrap barriers for independently rerunnable UI owners.

These markers are disposable UI metadata. They never substitute for a saved
network lock or reconstruct a design from a checkpoint.
"""
from __future__ import annotations

from collections.abc import Callable, MutableMapping
from typing import Any

PREFIX = "_simulation_workspace_"
BOOTSTRAP_KEY = PREFIX + "initialized"
RECOVERY_ATTEMPT_KEY = PREFIX + "recovery_attempt"
RECOVERY_ERROR_KEY = PREFIX + "recovery_error"
PENDING_KEYS = ("pending_simulation_project_switch", "pending_simulation_artifact_load",
                "_simulation_project_popup_network_import")
REQUIRED_KEYS = (
    "agent_descriptors", "generator_descriptors", "element_import_context",
    "layer_", "flow_state", "active_layer_idx", "canvas_layout",
    "signaling_payload_batch", "is_network_locked", "network_lock_error",
    "grid_lock", "abm_design_locked", "locked_abm_payload",
    "lifecycle_locked", "exposure_locked", "llm_locked", "provider_locked",
    "sim_engine_llm_configuration",
)


def has_existing_design(state: MutableMapping[str, Any]) -> bool:
    return any(bool(state.get(key)) for key in (
        "layer_", "agent_descriptors", "generator_descriptors",
        "signaling_payload_batch", "grid_lock", "abm_design_locked",
        "locked_abm_payload", "lifecycle_locked", "exposure_locked", "llm_locked",
        "provider_locked",
    ))


def _incomplete_signature(state: MutableMapping[str, Any]) -> tuple:
    missing = tuple(key for key in REQUIRED_KEYS if key not in state)
    invalid_lock = "is_network_locked" in state and type(state["is_network_locked"]) is not bool
    pending = tuple(key for key in PENDING_KEYS if key in state)
    initialized = state.get(BOOTSTRAP_KEY) == 1
    return (missing, invalid_lock, pending, initialized)


def is_ready(state: MutableMapping[str, Any]) -> bool:
    missing, invalid_lock, pending, initialized = _incomplete_signature(state)
    return not missing and not invalid_lock and not pending and initialized


def finish_initialization(state: MutableMapping[str, Any]) -> None:
    """Called only after deferred project/artifact replacement has completed."""
    state[BOOTSTRAP_KEY] = 1
    if is_ready(state):
        state.pop(RECOVERY_ATTEMPT_KEY, None)
        state.pop(RECOVERY_ERROR_KEY, None)
    else:
        # A full bootstrap has already tried to repair this exact condition.
        state[RECOVERY_ATTEMPT_KEY] = _incomplete_signature(state)


def ensure_ready(state: MutableMapping[str, Any], request_app_rerun: Callable[[], None]) -> bool:
    if is_ready(state):
        return True
    signature = _incomplete_signature(state)
    if state.get(RECOVERY_ATTEMPT_KEY) != signature:
        state[RECOVERY_ATTEMPT_KEY] = signature
        request_app_rerun()
    return False


def recover_network_lock(
    state: MutableMapping[str, Any], *,
    require_idle: Callable[[], None], build_payload: Callable[[], list],
) -> int:
    """Validate first, then replace only the uncertain lock and its payload."""
    if any(key in state for key in PENDING_KEYS):
        raise ValueError("A workspace replacement is pending. Wait for it to finish.")
    require_idle()
    batch = build_payload()
    require_idle()
    absent = object()
    previous = {key: state.get(key, absent) for key in ("signaling_payload_batch", "is_network_locked")}
    try:
        state["signaling_payload_batch"] = batch
        state["is_network_locked"] = True
    except Exception:
        for key, value in previous.items():
            if value is absent:
                state.pop(key, None)
            else:
                state[key] = value
        raise
    return len(batch)
