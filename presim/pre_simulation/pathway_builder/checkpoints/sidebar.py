"""Project-management sidebar specialized for memory-pathway runs."""

from __future__ import annotations

import streamlit as st

from pre_simulation.pathway_builder.checkpoints.models import (
    MemoryPathwayProjectStore,
    ProjectManagerState,
    ProjectRecord,
)


STATE_KEY = "memory_pathway_project:state"
PROJECT_SELECTOR_KEY = "memory_pathway_project:selector"
TRASH_SELECTOR_KEY = "memory_pathway_project:trash_selector"
NOTICE_KEY = "memory_pathway_project:notice"
PROJECT_CHANGED_KEY = "memory_pathway_project:changed"
RUNNER_RUN_ID_KEY = "memory_pathway_project:runner_run_id"


def _dialog(*args, **kwargs):
    """Use Streamlit dialogs when available and stay importable on older builds."""
    decorator = getattr(st, "dialog", None)
    if callable(decorator):
        return decorator(*args, **kwargs)
    return lambda function: function


def get_project_store() -> MemoryPathwayProjectStore:
    return MemoryPathwayProjectStore()


def _state() -> ProjectManagerState:
    value = st.session_state.get(STATE_KEY)
    if not isinstance(value, ProjectManagerState):
        value = ProjectManagerState()
        st.session_state[STATE_KEY] = value
    return value


@_dialog("Create memory-pathway project", width="small")
def _create_dialog(store: MemoryPathwayProjectStore, state: ProjectManagerState) -> None:
    with st.form("memory_pathway_project:create_form", clear_on_submit=True):
        name = st.text_input("Project name", max_chars=100, placeholder="My project")
        submitted = st.form_submit_button("Create and open", width="stretch")
    if not submitted:
        return
    try:
        project = store.create_project(name)
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        st.error(str(exc))
        return
    state.active_project_id = project.project_id
    state.selected_project_id = project.project_id
    st.session_state[PROJECT_SELECTOR_KEY] = project.project_id
    st.session_state[PROJECT_CHANGED_KEY] = True
    st.session_state[NOTICE_KEY] = f"Created and opened {project.name}."
    st.rerun()


@_dialog("Rename project", width="small")
def _rename_dialog(
    store: MemoryPathwayProjectStore,
    project: ProjectRecord,
) -> None:
    with st.form("memory_pathway_project:rename_form"):
        name = st.text_input("Project name", value=project.name, max_chars=100)
        submitted = st.form_submit_button("Save name", width="stretch")
    if not submitted:
        return
    try:
        renamed = store.rename_project(project.project_id, name)
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        st.error(str(exc))
        return
    st.session_state[NOTICE_KEY] = f"Renamed project to {renamed.name}."
    st.rerun()


@_dialog("Delete project", width="small")
def _trash_dialog(
    store: MemoryPathwayProjectStore,
    state: ProjectManagerState,
    project: ProjectRecord,
) -> None:
    st.warning(f"Move **{project.name}** and all of its runs to trash?")
    cancel_col, delete_col = st.columns(2)
    with cancel_col:
        if st.button("Cancel", key="memory_pathway_project:trash_cancel", width="stretch"):
            st.rerun()
    with delete_col:
        if st.button(
            "Move to trash",
            key="memory_pathway_project:trash_confirm",
            type="primary",
            width="stretch",
        ):
            try:
                store.trash_project(project.project_id)
            except (OSError, TypeError, ValueError, RuntimeError) as exc:
                st.error(str(exc))
                return
            if state.active_project_id == project.project_id:
                state.active_project_id = None
                st.session_state.pop(RUNNER_RUN_ID_KEY, None)
                st.session_state[PROJECT_CHANGED_KEY] = True
            state.selected_project_id = None
            st.session_state.pop(PROJECT_SELECTOR_KEY, None)
            st.session_state[NOTICE_KEY] = f"Moved {project.name} to trash."
            st.rerun()


@_dialog("Permanently delete project", width="small")
def _purge_dialog(
    store: MemoryPathwayProjectStore,
    project: ProjectRecord,
) -> None:
    st.error(
        f"Permanently delete **{project.name}**, including every run and "
        "checkpoint? This cannot be undone."
    )
    confirmation = st.text_input(
        "Type DELETE to confirm",
        key="memory_pathway_project:purge_confirmation",
    )
    if st.button(
        "Permanently delete",
        key="memory_pathway_project:purge_confirm",
        type="primary",
        width="stretch",
        disabled=confirmation.strip() != "DELETE",
    ):
        try:
            store.purge_project(project.project_id)
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            st.error(str(exc))
            return
        st.session_state.pop(TRASH_SELECTOR_KEY, None)
        st.session_state[NOTICE_KEY] = f"Permanently deleted {project.name}."
        st.rerun()


def _render_picker(
    store: MemoryPathwayProjectStore,
    state: ProjectManagerState,
    *,
    execution_locked: bool,
) -> None:
    projects = store.list_projects()
    if not projects:
        state.active_project_id = None
        state.selected_project_id = None
        st.info("Create a project before starting a pathway run.")
        return
    by_id = {project.project_id: project for project in projects}
    ids = list(by_id)
    if state.active_project_id not in by_id:
        state.active_project_id = None
    if state.selected_project_id not in by_id:
        state.selected_project_id = ids[0]
    if st.session_state.get(PROJECT_SELECTOR_KEY) not in by_id:
        st.session_state[PROJECT_SELECTOR_KEY] = state.selected_project_id

    selected_id = st.selectbox(
        "Projects",
        options=ids,
        format_func=lambda project_id: by_id[project_id].name,
        key=PROJECT_SELECTOR_KEY,
        disabled=execution_locked,
    )
    state.selected_project_id = selected_id
    project = by_id[selected_id]
    open_col, rename_col, delete_col = st.columns(3)
    with open_col:
        if st.button(
            "Open",
            key="memory_pathway_project:open",
            width="stretch",
            disabled=execution_locked or state.active_project_id == selected_id,
        ):
            state.active_project_id = selected_id
            st.session_state[PROJECT_CHANGED_KEY] = True
            st.session_state.pop(RUNNER_RUN_ID_KEY, None)
            st.session_state[NOTICE_KEY] = f"Opened {project.name}."
            st.rerun()
    with rename_col:
        if st.button(
            "Rename",
            key="memory_pathway_project:rename",
            width="stretch",
            disabled=execution_locked,
        ):
            _rename_dialog(store, project)
    with delete_col:
        if st.button(
            "Delete",
            key="memory_pathway_project:delete",
            width="stretch",
            disabled=execution_locked,
        ):
            _trash_dialog(store, state, project)


def _render_active_summary(
    store: MemoryPathwayProjectStore,
    state: ProjectManagerState,
) -> None:
    if not state.active_project_id:
        st.caption("No project is open.")
        return
    try:
        project = store.load_project(state.active_project_id)
    except (OSError, TypeError, ValueError, RuntimeError):
        state.active_project_id = None
        st.caption("No project is open.")
        return
    st.divider()
    st.markdown(f"**Active: {project.name}**")
    if not project.has_checkpoint:
        st.caption("Status: Draft")
        st.caption("No checkpoint yet")
        return
    try:
        checkpoint = store.load_latest_checkpoint(project.project_id)
    except (OSError, TypeError, ValueError, RuntimeError):
        st.caption(f"Status: {project.status.value.title()}")
        st.error("No valid checkpoint could be loaded.")
        return
    st.caption(f"Status: {checkpoint.status.title()}")
    st.caption(f"Checkpoint {checkpoint.sequence} · {checkpoint.phase}")
    st.caption(f"Saved {checkpoint.saved_at}")


def _render_trash(
    store: MemoryPathwayProjectStore,
    state: ProjectManagerState,
    *,
    execution_locked: bool,
) -> None:
    projects = store.list_projects(trashed=True)
    with st.expander(f"Trash ({len(projects)})", expanded=False):
        if not projects:
            st.caption("Trash is empty.")
            return
        by_id = {project.project_id: project for project in projects}
        ids = list(by_id)
        if st.session_state.get(TRASH_SELECTOR_KEY) not in by_id:
            st.session_state[TRASH_SELECTOR_KEY] = ids[0]
        selected_id = st.selectbox(
            "Trashed projects",
            options=ids,
            format_func=lambda project_id: by_id[project_id].name,
            key=TRASH_SELECTOR_KEY,
            label_visibility="collapsed",
            disabled=execution_locked,
        )
        restore_col, purge_col = st.columns(2)
        with restore_col:
            if st.button(
                "Restore",
                key="memory_pathway_project:restore",
                width="stretch",
                disabled=execution_locked,
            ):
                try:
                    project = store.restore_project(selected_id)
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    st.error(str(exc))
                else:
                    state.selected_project_id = project.project_id
                    st.session_state[PROJECT_SELECTOR_KEY] = project.project_id
                    st.session_state.pop(TRASH_SELECTOR_KEY, None)
                    st.session_state[NOTICE_KEY] = f"Restored {project.name}."
                    st.rerun()
        with purge_col:
            if st.button(
                "Delete forever",
                key="memory_pathway_project:purge",
                width="stretch",
                disabled=execution_locked,
            ):
                _purge_dialog(store, by_id[selected_id])


def render_project_sidebar(
    store: MemoryPathwayProjectStore,
    *,
    execution_locked: bool = False,
) -> ProjectRecord | None:
    """Render durable project CRUD without run controls."""
    state = _state()
    with st.sidebar:
        st.header("Project Manager")
        st.caption("Memory-pathway project storage")
        st.code(str(store.root_dir), language=None, wrap_lines=True)
        if st.button(
            "New project",
            key="memory_pathway_project:new",
            type="primary",
            width="stretch",
            disabled=execution_locked,
        ):
            _create_dialog(store, state)
        notice = str(st.session_state.pop(NOTICE_KEY, "") or "")
        if notice:
            st.success(notice)
        _render_picker(store, state, execution_locked=execution_locked)
        _render_active_summary(store, state)
        _render_trash(store, state, execution_locked=execution_locked)

    if not state.active_project_id:
        return None
    try:
        return store.load_project(state.active_project_id)
    except (OSError, TypeError, ValueError, RuntimeError):
        state.active_project_id = None
        return None


__all__ = [
    "PROJECT_CHANGED_KEY",
    "RUNNER_RUN_ID_KEY",
    "get_project_store",
    "render_project_sidebar",
]
