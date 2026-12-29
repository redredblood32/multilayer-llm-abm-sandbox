"""Streamlit session boundary for the active pre-simulation project."""

from __future__ import annotations

from typing import Any

from .models import PreSimulationProjectStore, ProjectRecord


STORE_KEY = "pre_simulation:project_store"
ACTIVE_PROJECT_ID_KEY = "pre_simulation:active_project_id"
PROJECT_CHANGED_KEY = "pre_simulation:project_changed"
EXECUTION_TOKEN_KEY = "pre_simulation:execution_token"


def get_store(session_state: Any) -> PreSimulationProjectStore:
    store = session_state.get(STORE_KEY)
    if not isinstance(store, PreSimulationProjectStore):
        store = PreSimulationProjectStore()
        session_state[STORE_KEY] = store
    return store


def ensure_active_project(session_state: Any) -> ProjectRecord:
    store = get_store(session_state)
    active_id = str(session_state.get(ACTIVE_PROJECT_ID_KEY) or "").strip()
    if active_id:
        try:
            project = store.load_project(active_id)
        except (FileNotFoundError, ValueError, RuntimeError):
            project = store.ensure_default_project()
            session_state[ACTIVE_PROJECT_ID_KEY] = project.project_id
            session_state[PROJECT_CHANGED_KEY] = True
    else:
        project = store.ensure_default_project()
        session_state[ACTIVE_PROJECT_ID_KEY] = project.project_id
        session_state[PROJECT_CHANGED_KEY] = True
    live_token = str(session_state.get(EXECUTION_TOKEN_KEY) or "").strip() or None
    project = store.recover_abandoned_execution(
        project.project_id, live_token=live_token
    )
    return project


def set_active_project(session_state: Any, project_id: str) -> ProjectRecord:
    store = get_store(session_state)
    project = store.load_project(project_id)
    current = str(session_state.get(ACTIVE_PROJECT_ID_KEY) or "")
    if current != project.project_id:
        session_state[ACTIVE_PROJECT_ID_KEY] = project.project_id
        session_state[PROJECT_CHANGED_KEY] = True
        session_state.pop(EXECUTION_TOKEN_KEY, None)
    return project


__all__ = [
    "ACTIVE_PROJECT_ID_KEY",
    "EXECUTION_TOKEN_KEY",
    "PROJECT_CHANGED_KEY",
    "STORE_KEY",
    "ensure_active_project",
    "get_store",
    "set_active_project",
]
