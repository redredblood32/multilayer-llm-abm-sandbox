"""Run-local operations: buttons stay left; storage editing stays event-driven."""
from collections import Counter
from pathlib import Path
import logging
import os
import subprocess
import sys

import streamlit as st
from streamlit.errors import StreamlitAPIException

from simulation_engine.headless.monitoring import read_monitoring_run
from simulation_engine.headless.run_preferences import read_run_preferences, update_run_preferences
from simulation_engine.headless.storage_usage import read_storage_usage
from simulation_engine.interface_designs.ui_feedback import is_safe_primary_copy, render_json_details

logger = logging.getLogger(__name__)
OPERATIONS_FALLBACK_GUIDANCE = 'The last run-control action did not finish. Refresh the page and try again.'
OPERATIONS_FRAGMENT_KEY = 'simulation_run_operations'
STORAGE_FRAGMENT_KEY = 'simulation_run_storage'
OPERATIONS_METRICS = Counter()


def _rerun_panel(target):
    """Callback-only refresh; remount the page if a transition removed a target."""
    try:
        st.rerun(target)
    except StreamlitAPIException as exc:
        if exc.error_id != 'rerun-unknown-fragment-key':
            raise
        # A queued widget event can outlive the fragment registration, e.g.
        # across cancellation. The action already ran; rebuild the UI without
        # replaying it. Keep ordinary interactions scoped to their fragments.
        st.rerun(scope='app')


def _error_key(project_id):
    return f'run_operations_error:{project_id}'


def _set_error(project_id, error):
    detail = str(error)
    # Logged once per failure, so the real cause stays in the app terminal even
    # when the on-page warning has to use the generic copy below.
    logger.warning('Run controls issue (%s): %s', type(error).__name__, detail)
    st.session_state[_error_key(project_id)] = detail


def _render_operations_issue(issue_renderer, detail):
    """Show a stored run-control error without letting technical text crash the panel."""
    if is_safe_primary_copy(detail):
        issue_renderer('warning', 'Run controls need attention', detail)
        return
    issue_renderer('warning', 'Run controls need attention', OPERATIONS_FALLBACK_GUIDANCE)
    render_json_details('Technical detail', {'error': detail})


def _current(runtime_root, project_id):
    return read_monitoring_run(runtime_root, project_id)


def _open_folder(folder):
    path = Path(folder).resolve(strict=True)
    if not path.is_dir():
        raise ValueError('The saved run folder is unavailable.')
    if sys.platform == 'darwin':
        subprocess.Popen(['open', str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif os.name == 'nt':
        os.startfile(str(path))
    else:
        subprocess.Popen(['xdg-open', str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@st.fragment(key=OPERATIONS_FRAGMENT_KEY)
def render_run_operations(runtime_root, project_id, issue_renderer):
    """Never start a watcher during render; only an explicit checkbox callback."""
    OPERATIONS_METRICS['render'] += 1
    from simulation_engine.headless.watcher import read_watcher_control, set_watcher_enabled
    widget = f'run_watcher_enabled:{project_id}'
    try:
        current = _current(runtime_root, project_id)
        prefs = read_run_preferences(runtime_root, project_id)
        control = (read_watcher_control(runtime_root, project_id, current.attempt_id)
                   if current is not None and current.continuation else None)
        identity = (current.state.run_id, (current.continuation or {}).get('lineage_id'),
                    (control or {}).get('generation'), current.state.is_terminal) if current else None
        identity_key = widget + ':identity'
        if st.session_state.get(identity_key) != identity:
            st.session_state[widget] = (bool(control and control['enabled'])
                if current is not None and not current.state.is_terminal else prefs.watcher_enabled)
        elif widget not in st.session_state:
            st.session_state[widget] = prefs.watcher_enabled
        st.session_state[identity_key] = identity
    except Exception as exc:
        current = None
        control = None
        _set_error(project_id, exc)

    def toggle():
        try:
            enabled = bool(st.session_state[widget])
            # Run intent is authoritative; saving the next-run preference cannot
            # be allowed to leave the current watcher enabled after an off click.
            run = _current(runtime_root, project_id)
            if run is not None and run.continuation and not run.state.is_terminal:
                set_watcher_enabled(runtime_root, project_id, run.attempt_id, enabled)
            update_run_preferences(runtime_root, project_id, watcher_enabled=enabled)
            st.session_state.pop(_error_key(project_id), None)
        except Exception as exc:
            _set_error(project_id, exc)
        _rerun_panel(OPERATIONS_FRAGMENT_KEY)

    st.session_state.setdefault(widget, True)
    st.checkbox('Enable watcher', key=widget, on_change=toggle)
    folder = None
    if current is not None and current.continuation:
        folder = Path(current.continuation['store_path']).parent
    def open_folder():
        try:
            run = _current(runtime_root, project_id)
            if run is None or not run.continuation:
                raise ValueError('No saved run folder is available.')
            _open_folder(Path(run.continuation['store_path']).parent)
        except Exception as exc:
            _set_error(project_id, exc)
        _rerun_panel(OPERATIONS_FRAGMENT_KEY)
    st.button('Open run folder', key=f'open_run_folder:{project_id}',
              disabled=folder is None, on_click=open_folder, width='stretch')
    issue = st.session_state.get(_error_key(project_id))
    if issue:
        _render_operations_issue(issue_renderer, str(issue))


def format_storage_bytes(value):
    return '—' if value is None else f'{value / 1_000_000_000:.2f} GB'


def render_storage_sizes(runtime_root, project_id):
    OPERATIONS_METRICS['size_render'] += 1
    try:
        run = _current(runtime_root, project_id)
        usage = read_storage_usage(run.continuation if run else None)
        checkpoint, backup = usage.checkpoint_bytes, usage.backup_bytes
    except Exception:
        checkpoint = backup = None
    st.markdown(
        '<div style="font-size:.85rem;line-height:1.35">'
        f'Checkpoints&nbsp; {format_storage_bytes(checkpoint)}<br>'
        f'Backups&nbsp; {format_storage_bytes(backup)}</div>', unsafe_allow_html=True)


@st.fragment(key=STORAGE_FRAGMENT_KEY)
def render_run_storage(runtime_root, project_id):
    """Not polled: the path widget stays mounted while size counters refresh."""
    OPERATIONS_METRICS['storage_render'] += 1
    st.markdown('**Run storage**')
    widget = f'run_storage_root:{project_id}'
    locked = False
    unavailable = False
    try:
        run = _current(runtime_root, project_id)
        prefs = read_run_preferences(runtime_root, project_id)
        locked = run is not None and not run.state.is_terminal
        if locked and run.continuation:
            root = run.continuation.get('storage_root') or str(Path(run.continuation['store_path']).parents[2])
        else:
            root = prefs.storage_root
        if widget not in st.session_state or locked:
            st.session_state[widget] = str(root)
    except Exception as exc:
        unavailable = True
        _set_error(project_id, exc)
        st.session_state.setdefault(widget, '')

    def change_folder():
        try:
            prefs = update_run_preferences(runtime_root, project_id, storage_root=st.session_state[widget])
            st.session_state[widget] = prefs.storage_root
            st.session_state.pop(_error_key(project_id), None)
        except Exception as exc:
            _set_error(project_id, exc)
            # Keep the field consistent with the last accepted preference; Run
            # must not appear to use a rejected destination.
            try:
                st.session_state[widget] = read_run_preferences(runtime_root, project_id).storage_root
            except Exception:
                pass
        _rerun_panel([STORAGE_FRAGMENT_KEY, OPERATIONS_FRAGMENT_KEY])

    st.text_input('Save folder', key=widget, disabled=locked or unavailable,
                  on_change=change_folder, label_visibility='collapsed')
    st.fragment(run_every=10.0 if locked and not unavailable else None)(render_storage_sizes)(runtime_root, project_id)
