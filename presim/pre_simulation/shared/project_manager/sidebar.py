"""Shared Streamlit sidebar for the pre-simulation multipage application."""

from __future__ import annotations

from typing import Any

import streamlit as st

from .models import (
    PreSimulationProjectError,
    PreSimulationProjectStore,
    ProjectRecord,
)
from .session import (
    ACTIVE_PROJECT_ID_KEY,
    PROJECT_CHANGED_KEY,
    ensure_active_project,
    get_store,
    set_active_project,
)


SELECTOR_KEY = "pre_simulation:project_selector"
NOTICE_KEY = "pre_simulation:notice"


def _dialog(*args: Any, **kwargs: Any):
    decorator = getattr(st, "dialog", None)
    if callable(decorator):
        return decorator(*args, **kwargs)
    return lambda function: function


@_dialog("Create pre-simulation project", width="small")
def _create_project(store: PreSimulationProjectStore) -> None:
    with st.form("pre_simulation:create_project", clear_on_submit=True):
        name = st.text_input("Project name", max_chars=100)
        submitted = st.form_submit_button("Create and open", width="stretch")
    if not submitted:
        return
    try:
        project = store.create_project(name or None)
        set_active_project(st.session_state, project.project_id)
        st.session_state[SELECTOR_KEY] = project.project_id
        st.session_state[NOTICE_KEY] = f"Created and opened {project.name}."
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(str(exc))
        return
    st.rerun()


@_dialog("Rename project", width="small")
def _rename_project(store: PreSimulationProjectStore, project_id: str) -> None:
    project = store.load_project(project_id)
    with st.form("pre_simulation:rename_project"):
        name = st.text_input("Project name", value=project.name, max_chars=100)
        submitted = st.form_submit_button("Save", width="stretch")
    if not submitted:
        return
    try:
        renamed = store.rename_project(project_id, name)
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(str(exc))
        return
    st.session_state[NOTICE_KEY] = f"Renamed project to {renamed.name}."
    st.rerun()


@_dialog("Permanently delete project", width="small")
def _purge_project(
    store: PreSimulationProjectStore, project: ProjectRecord
) -> None:
    st.error(
        f"Permanently delete **{project.name}** and all of its Profile, Pathway, "
        "and Network data? This cannot be undone."
    )
    confirmation = st.text_input(
        "Type DELETE to confirm",
        key=f"pre_simulation:purge_confirmation:{project.project_id}",
    )
    cancel_col, delete_col = st.columns(2)
    with cancel_col:
        if st.button(
            "Cancel",
            key=f"pre_simulation:purge_cancel:{project.project_id}",
            width="stretch",
        ):
            st.rerun()
    with delete_col:
        if st.button(
            "Delete forever",
            key=f"pre_simulation:purge_confirm:{project.project_id}",
            type="primary",
            width="stretch",
            disabled=confirmation != "DELETE",
        ):
            try:
                store.purge_project(project.project_id)
            except (OSError, ValueError, RuntimeError) as exc:
                st.error(str(exc))
                return
            st.session_state[NOTICE_KEY] = f"Permanently deleted {project.name}."
            st.rerun()


def _status_line(
    store: PreSimulationProjectStore,
    project_id: str,
    subsystem: str,
    label: str,
) -> None:
    publication = None
    error = None
    try:
        publication = store.load_publication(
            project_id, subsystem, required=False
        )
    except (OSError, ValueError, RuntimeError) as exc:
        error = str(exc)
    checkpoint = store.read_checkpoint(project_id, subsystem)
    if error:
        st.markdown(f"⚠️ **{label}**")
        st.caption("Invalid publication")
        return
    if publication is not None:
        count = publication.summary.get("agent_count")
        count_text = f" · {count} agents" if count is not None else ""
        st.markdown(f"✅ **{label}**")
        st.caption(f"Ready · revision {publication.revision}{count_text}")
        if subsystem == "pathway_builder" and checkpoint is not None:
            progress_label = str(checkpoint.phase).replace("_", " ").strip().title()
            st.caption(f"Saved progress: {progress_label}")
        return
    if checkpoint is not None and checkpoint.status != "pending":
        icon = "⏳" if checkpoint.status == "running" else "⚠️"
        st.markdown(f"{icon} **{label}**")
        st.caption(f"{checkpoint.status.title()} · {checkpoint.phase}")
        return
    st.markdown(f"○ **{label}**")
    st.caption("Not published")


def _handoff_status(store: PreSimulationProjectStore, project_id: str) -> None:
    try:
        profile = store.resolve_pathway_source(project_id)
    except (OSError, ValueError, RuntimeError):
        profile_text = "Unavailable"
    else:
        profile_text = (
            f"Available · r{profile.publication.revision}"
        )
    network = None
    try:
        network = store.resolve_network_source(project_id)
    except (OSError, ValueError, RuntimeError):
        network_text = "Unavailable"
    else:
        pathway_text = "with pathways" if network.pathways_included else "profile only"
        network_text = f"Available · {pathway_text}"
    st.caption(f"Profile data for Pathway Builder: {profile_text}")
    st.caption(f"Agent data for Network Builder: {network_text}")
    if network is not None and network.warning:
        st.warning(network.warning)


def _render_trash(
    store: PreSimulationProjectStore, *, execution_locked: bool
) -> None:
    trashed = [
        project
        for project in store.list_projects(include_trashed=True)
        if project.trashed
    ]
    with st.expander(f"Trash ({len(trashed)})"):
        if not trashed:
            st.caption("Trash is empty.")
            return
        for project in trashed:
            st.caption(f"{project.name} · project_{project.project_id}")
            restore_col, delete_col = st.columns(2)
            with restore_col:
                if st.button(
                    "Restore",
                    key=f"pre_simulation:restore:{project.project_id}",
                    width="stretch",
                    disabled=execution_locked,
                ):
                    try:
                        store.restore_project(project.project_id)
                    except (
                        OSError,
                        ValueError,
                        RuntimeError,
                        PreSimulationProjectError,
                    ) as exc:
                        st.error(str(exc))
                    else:
                        st.rerun()
            with delete_col:
                if st.button(
                    "Delete forever",
                    key=f"pre_simulation:purge:{project.project_id}",
                    width="stretch",
                    disabled=execution_locked,
                ):
                    _purge_project(store, project)


def render_project_sidebar() -> tuple[PreSimulationProjectStore, Any]:
    """Render project CRUD and return the current durable project."""
    store = get_store(st.session_state)
    active = ensure_active_project(st.session_state)
    execution_locked = bool(active.execution_lock)
    projects = store.list_projects()
    by_id = {project.project_id: project for project in projects}

    with st.sidebar:
        st.header("Pre-Simulation Project")
        if st.button(
            "New project",
            key="pre_simulation:new_project",
            type="primary",
            width="stretch",
            disabled=execution_locked,
        ):
            _create_project(store)

        notice = str(st.session_state.pop(NOTICE_KEY, "") or "")
        if notice:
            st.success(notice)

        ids = list(by_id)
        if active.project_id not in ids:
            active = store.ensure_default_project()
            st.session_state[ACTIVE_PROJECT_ID_KEY] = active.project_id
            by_id[active.project_id] = active
            ids = list(by_id)
        if st.session_state.get(SELECTOR_KEY) not in by_id:
            st.session_state[SELECTOR_KEY] = active.project_id
        selected = st.selectbox(
            "Project",
            ids,
            format_func=lambda item: by_id[item].name,
            key=SELECTOR_KEY,
            disabled=execution_locked,
        )
        if selected != active.project_id and not execution_locked:
            active = set_active_project(st.session_state, selected)
            st.rerun()

        rename_col, delete_col = st.columns(2)
        with rename_col:
            if st.button(
                "Rename",
                key="pre_simulation:rename",
                width="stretch",
                disabled=execution_locked,
            ):
                _rename_project(store, active.project_id)
        with delete_col:
            if st.button(
                "Delete",
                key="pre_simulation:delete",
                width="stretch",
                disabled=execution_locked or active.project_id == "1",
                help=(
                    "The default project cannot be deleted."
                    if active.project_id == "1"
                    else None
                ),
            ):
                try:
                    store.trash_project(active.project_id)
                    fallback = store.ensure_default_project()
                    st.session_state[ACTIVE_PROJECT_ID_KEY] = fallback.project_id
                    st.session_state[PROJECT_CHANGED_KEY] = True
                    st.session_state[NOTICE_KEY] = (
                        f"Moved {active.name} to trash."
                    )
                except (OSError, ValueError, RuntimeError) as exc:
                    st.error(str(exc))
                else:
                    st.rerun()

        st.divider()
        st.markdown(f"**Active: {active.name}**")
        st.caption(f"Updated: {active.updated_at}")
        st.markdown("#### Pipeline")
        _status_line(store, active.project_id, "profile_builder", "Profile Builder")
        _status_line(store, active.project_id, "pathway_builder", "Pathway Builder")
        _status_line(store, active.project_id, "network_builder", "Network Builder")

        st.markdown("#### Handoffs")
        _handoff_status(store, active.project_id)

        st.markdown("#### Execution")
        if active.execution_lock:
            running_subsystem = str(
                active.execution_lock.get("subsystem") or ""
            )
            running_label = {
                "profile_builder": "Profile Builder",
                "pathway_builder": "Pathway Builder",
                "network_builder": "Network Builder",
            }.get(running_subsystem, "A builder")
            st.warning(
                f"{running_label} is running. "
                "Project changes are temporarily locked."
            )
        else:
            st.caption("No subsystem is running")

        _render_trash(store, execution_locked=execution_locked)

    return store, active


__all__ = ["render_project_sidebar"]
