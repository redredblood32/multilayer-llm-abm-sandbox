"""Pure lock-order predicates for the staged simulation interface."""

from __future__ import annotations

from typing import Any
from contextvars import ContextVar
from contextlib import contextmanager

_IDLE_CHECK = ContextVar("runtime_authoring_idle_check", default=None)


@contextmanager
def runtime_authoring_context(check_idle):
    token = _IDLE_CHECK.set(check_idle)
    try:
        yield
    finally:
        _IDLE_CHECK.reset(token)



def _locked(state: Any, key: str) -> bool:
    return bool(state.get(key, False))


def abm_progress_is_locked(state: Any) -> bool:
    """Return whether any stage downstream of LLM Configuration is locked."""

    return any(
        _locked(state, key)
        for key in (
            "grid_lock",
            "abm_spawn_design_locked",
            "abm_design_locked",
            "lifecycle_locked",
            "exposure_locked",
            "sim_loop_locked",
        )
    )


def network_unlock_is_blocked(state: Any) -> bool:
    """Keep topology locked until LLM and every later stage are unwound."""

    return (
        _locked(state, "provider_locked")
        or _locked(state, "llm_locked")
        or abm_progress_is_locked(state)
    )


def llm_unlock_is_blocked(state: Any) -> bool:
    """Keep LLM roles locked while any ABM-or-later lock remains active."""

    return abm_progress_is_locked(state)


def grid_unlock_is_blocked(state: Any) -> bool:
    """Require ABM-local and runtime locks to unwind before grid geometry."""

    return any(
        _locked(state, key)
        for key in (
            "abm_spawn_design_locked",
            "abm_design_locked",
            "lifecycle_locked",
            "exposure_locked",
            "sim_loop_locked",
        )
    )


def abm_design_unlock_is_blocked(state: Any) -> bool:
    """Require both runtime-policy locks and the loop to unwind before ABM."""

    return any(
        _locked(state, key)
        for key in (
            "lifecycle_locked",
            "exposure_locked",
            "sim_loop_locked",
        )
    )


def runtime_policy_unlock_is_blocked(state: Any) -> bool:
    """Sibling policies can be edited independently while the project is idle."""

    return _locked(state, "simulation_headless_project_active")


__all__ = [
    "abm_design_unlock_is_blocked",
    "abm_progress_is_locked",
    "grid_unlock_is_blocked",
    "llm_unlock_is_blocked",
    "network_unlock_is_blocked",
    "runtime_policy_unlock_is_blocked",
    "require_runtime_authoring",
    "runtime_authoring_context",
]


def require_runtime_authoring(state: Any, *, locking: bool = False, own_lock: str | None = None) -> None:
    """Check native operations as well as presentation gates."""
    check = _IDLE_CHECK.get()
    if check is not None:
        try:
            check()
        except Exception as exc:
            state["simulation_headless_project_active"] = True
            raise ValueError("A simulation is active or its status is unavailable.") from exc
    if runtime_policy_unlock_is_blocked(state):
        raise ValueError("A simulation is active or its status is unavailable.")
    if any(key in state for key in ("pending_simulation_project_switch", "pending_simulation_artifact_load")):
        raise ValueError("A workspace replacement is pending.")
    if locking:
        if own_lock and state.get(own_lock):
            raise ValueError("Unlock this configuration before editing it.")
        if not state.get("is_network_locked") or not state.get("abm_design_locked"):
            raise ValueError("Lock Network Design and ABM Design first.")
