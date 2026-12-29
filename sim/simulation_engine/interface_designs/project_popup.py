"""Disposable sidebar/dialog presentation for existing project operations.

Rerun ownership: the native dialog is mounted only by the named popup host
fragment (``HOST_KEY``), registered on every Preview render even while closed.
Opening and dismissal rerun only that host; the manager and its internal
forms live in the named content fragment (``CONTENT_KEY``), so field edits,
form navigation and metadata operations rerun only the popup content. The
workspace and its chart stay mounted. Project switches, artifact loads and
network imports keep their existing full-app replacement flow.
"""
from functools import wraps
import streamlit as st
from streamlit.errors import StreamlitAPIException
from streamlit.runtime.scriptrunner import get_script_run_ctx

OPEN_KEY = '_simulation_project_popup_open'
VIEW_KEY = '_simulation_project_popup_view'
NETWORK_IMPORT_KEY = '_simulation_project_popup_network_import'
FIELDS_KEY = '_simulation_project_popup_fields'
ACTIVE_PROJECT_KEY = 'active_simulation_project_id'
HOST_KEY = 'simulation_project_popup_host'
CONTENT_KEY = 'simulation_project_popup_content'
FIELD_PREFIXES = (
    'simulation_artifact_name_', 'rename_simulation_project_name_',
    'rename_artifact_name_', 'delete_simulation_project_confirmation_',
    'project_popup_new_name',
    # Manager selections unmount while an internal form is shown.
    'artifact_catalog_selector', 'project_network_selector',
)
_actions = {}


def _field_keys():
    return tuple(k for k in st.session_state if str(k).startswith(FIELD_PREFIXES))


def retain_fields():
    """Snapshot unfinished popup form values (popup fields only).

    Streamlit drops an unmounted widget's value after fragment-scoped cleanup,
    so the popup keeps its own disposable copy, scoped to the active project
    and re-sent (``_remount_fields``) before its views mount again.
    """
    keys = _field_keys()
    project = st.session_state.get(ACTIVE_PROJECT_KEY)
    saved = st.session_state.get(FIELDS_KEY)
    if not isinstance(saved, dict) or saved.get('project') != project:
        if not keys:
            st.session_state.pop(FIELDS_KEY, None)
            return
        saved = {'project': project, 'values': {}}
    saved['values'].update({key: st.session_state[key] for key in keys})
    st.session_state[FIELDS_KEY] = saved


def forget_field(key):
    """A deliberate field reset must not be undone by the retained copy."""
    saved = st.session_state.get(FIELDS_KEY)
    if isinstance(saved, dict):
        saved['values'].pop(key, None)


def _remount_fields():
    """Callback-only: re-send retained values before popup views remount.

    The browser drops an unmounted widget's value, so a remounted widget shows
    its default unless its value arrives through the Session State API.
    """
    saved = st.session_state.get(FIELDS_KEY)
    if not isinstance(saved, dict) or saved.get('project') != st.session_state.get(ACTIVE_PROJECT_KEY):
        return
    for key, value in saved['values'].items():
        st.session_state[key] = st.session_state[key] if key in st.session_state else value


def _fragment_scoped_run():
    ctx = get_script_run_ctx()
    return bool(ctx and ctx.fragment_ids_this_run)


def _rerun_owner(key):
    """Callback-only: rerun the named popup fragment instead of the app.

    A fragment that never rendered (no Preview render yet) has no target, so
    the interaction keeps its default rerun, which mounts it.
    """
    try:
        st.rerun(key)
    except StreamlitAPIException:
        return


def rerun_content():
    _rerun_owner(CONTENT_KEY)


def rerun_here():
    """Body-only: redraw the running popup content, or the app in a full run."""
    st.rerun(scope='fragment' if _fragment_scoped_run() else 'app')


def discard():
    """Drop popup intent without retention (layout/page departure)."""
    for key in (OPEN_KEY, VIEW_KEY, NETWORK_IMPORT_KEY):
        st.session_state.pop(key, None)


def close():
    retain_fields()
    discard()


def back():
    retain_fields()
    st.session_state.pop(VIEW_KEY, None)


def show_manager():
    """Back to project: callback that redraws only the popup content."""
    back()
    _remount_fields()
    rerun_content()


def _dismiss():
    """× / Escape / backdrop: without the keyed rerun, dismissal reruns the app."""
    close()
    _rerun_owner(HOST_KEY)


def open_popup():
    from simulation_engine.interface_designs import dashboard_preview
    from simulation_engine.interface_designs import preview_element_workspace as pew
    st.session_state[OPEN_KEY] = True
    st.session_state.pop(VIEW_KEY, None)
    _remount_fields()
    if pew.window_requested(st.session_state):
        # The element dialog is a full-app owner: hand off through one app run,
        # retaining the drafts its editors leave behind.
        dashboard_preview.retain_editor_values(additional_keys=_field_keys())
        pew.close_element_window(st.session_state)
        return
    _rerun_owner(HOST_KEY)


def render_sidebar():
    if st.session_state.get('_simulation_dashboard_layout_override') == 'Original':
        return  # Maintenance layout retains its inline project panel.
    st.markdown('''<style>
    .st-key-simulation_project_sidebar_child {padding-left:24px;}
    .st-key-simulation_project_sidebar_child button {border-radius:2px;box-shadow:none;}
    </style>''', unsafe_allow_html=True)
    with st.sidebar:
        with st.container(key='simulation_project_sidebar_child'):
            st.button('Project & artefacts', key='open_simulation_project_popup',
                      on_click=open_popup, width='stretch')


def action_dialog(title, **kwargs):
    """Use the same form in an internal popup view or a legacy native dialog.

    ``show.trigger(*args)`` returns the button arguments that open the popup
    view from a callback (content rerun only); outside the popup it is empty
    and the button keeps opening the legacy dialog from the script body.
    """
    def decorate(body):
        _actions[body.__name__] = (title, body)
        legacy = st.dialog(title, **kwargs)(body)

        def open_view(*args, **kw):
            retain_fields()
            _remount_fields()
            st.session_state[VIEW_KEY] = (body.__name__, args, kw)
            rerun_content()

        @wraps(body)
        def show(*args, **kw):
            if st.session_state.get(OPEN_KEY):
                retain_fields()
                st.session_state[VIEW_KEY] = (body.__name__, args, kw)
                rerun_here()
            return legacy(*args, **kw)

        def trigger(*args, **kw):
            if not st.session_state.get(OPEN_KEY):
                return {}
            return {'on_click': open_view, 'args': args, 'kwargs': kw}

        show.trigger = trigger
        return show
    return decorate


def form(key, **kwargs):
    """Popup fields update on blur, so Back/dismissal can retain their values."""
    if st.session_state.get(OPEN_KEY):
        return st.container(border=True, key=key)
    return st.form(key, **kwargs)


def submit_button(label, **kwargs):
    if st.session_state.get(OPEN_KEY):
        return st.button(label, **kwargs)
    return st.form_submit_button(label, **kwargs)


@st.fragment(key=CONTENT_KEY)
def _render_content(render_manager, ensure_ready):
    if not st.session_state.get(OPEN_KEY):
        return
    if ensure_ready is not None:
        ensure_ready()
    view = st.session_state.get(VIEW_KEY)
    if view and view[0] in _actions:
        title, body = _actions[view[0]]
        st.button('Back to project', on_click=show_manager)
        st.subheader(title)
        body(*view[1], **view[2])
    else:
        render_manager()


@st.dialog('Simulation project & artefacts', width='large', on_dismiss=_dismiss)
def render_dialog(render_manager, *, ensure_ready=None):
    _render_content(render_manager, ensure_ready)


@st.fragment(key=HOST_KEY)
def render_host(render_manager, *, ensure_ready=None):
    """The single popup dialog owner; closed, it does no project work."""
    if st.session_state.get(OPEN_KEY):
        render_dialog(render_manager, ensure_ready=ensure_ready)
