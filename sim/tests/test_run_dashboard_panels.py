"""Real fragment interactions: no providers, daemons or user-run data."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.fragment_app_test import FragmentAppTest
from simulation_engine.headless import api, watcher
from simulation_engine.headless.run_preferences import read_run_preferences
from simulation_engine.headless.storage_usage import STORAGE_USAGE_METRICS
from simulation_engine.interface_designs.run_operations_panel import OPERATIONS_METRICS
from simulation_engine.headless.usage import USAGE_METRICS
from simulation_engine.headless.failures import FAILURE_METRICS


def _unmount_fragment(app, key):
    """Reproduce a stale browser event after a dashboard layout transition."""
    storage = app.fragment_runner._fragment_storage
    for fragment_id in storage.resolve_target(key):
        storage.delete(fragment_id)


@pytest.fixture
def panel(tmp_path, monkeypatch):
    runtime = tmp_path/'artifacts'
    root = tmp_path/'local_store'
    monkeypatch.setenv('SIMULATION_CONTINUATION_STORE_ROOT', str(root))
    script = tmp_path/'dashboard.py'
    script.write_text('''import streamlit as st
from simulation_engine.interface_designs.run_operations_panel import render_run_operations
from simulation_engine.interface_designs.run_usage_panel import render_token_usage
st.session_state['full_app_runs'] = st.session_state.get('full_app_runs', 0) + 1
left, right = st.columns(2)
def issue(level, title, text):
    st.warning(text)
with left:
    render_run_operations(RUNTIME, 'project', issue)
with right:
    render_token_usage(None, attempt_id='', live=False, runtime_root=RUNTIME, project_id='project')
'''.replace('RUNTIME', repr(str(runtime))))
    app = FragmentAppTest.from_file(script).run()
    assert not app.exception
    return app, runtime, root


def test_compact_panel_keeps_actions_left_and_has_no_graph_or_notes(panel):
    app, _, root = panel
    assert [m.label for m in app.metric] == ['Agent', 'Generator', 'Failures']
    assert not app.get('plotly_chart')
    assert not app.expander and not app.caption
    assert [w.label for w in app.button] == ['Open run folder']
    assert app.checkbox[0].value is True
    assert app.text_input[0].value == str(root)
    # Inspect the actual mounted columns rather than asserting source ordering.
    columns = app.get('column')
    assert [w.label for w in columns[0].button] == ['Open run folder']
    assert not columns[1].button
    assert not root.exists()  # render must not prepare or probe a save folder


def test_folder_edit_and_watcher_toggle_never_rerun_whole_app(panel, tmp_path):
    app, runtime, _ = panel
    chosen = tmp_path/'chosen'
    app.text_input[0].set_value(str(chosen)).run()
    assert not app.exception
    assert app.session_state['full_app_runs'] == 1
    assert read_run_preferences(runtime, 'project').storage_root == str(chosen)
    assert not chosen.exists()
    app.checkbox[0].set_value(False).run()
    assert not app.exception
    assert app.session_state['full_app_runs'] == 1
    assert read_run_preferences(runtime, 'project').watcher_enabled is False
    assert app.text_input[0].value == str(chosen)


def test_invalid_folder_uses_left_warning_area(panel, tmp_path):
    app, runtime, root = panel
    app.text_input[0].set_value(str(tmp_path/'OneDrive'/'store')).run()
    assert not app.exception
    assert app.warning
    assert read_run_preferences(runtime, 'project').storage_root == str(root)
    assert app.text_input[0].value == str(root)
    assert app.session_state['full_app_runs'] == 1
    columns = app.get('column')
    assert columns[0].warning and not columns[1].warning


def test_paused_run_uses_frozen_folder_and_stops_only_watcher(panel, monkeypatch, tmp_path):
    app, runtime, root = panel
    monkeypatch.setattr(api, 'launch_simulation_worker', lambda **k: SimpleNamespace(pid=99999999))
    attempt = api.start_simulation_run(runtime, tmp_path, 'project', {
        'elements': [], 'abm': {}, 'network': {},
        'run_config': {'run_id':'run-panels', 'continuation_enabled':True}}, watcher_enabled=False)
    run = api.SimulationRunStore(api._run_dir(runtime, 'project', attempt))
    run.update_state(status='paused', phase='paused')
    # Mount a fresh session to inspect the frozen selected run.
    called = []
    monkeypatch.setattr(watcher, 'set_watcher_enabled', lambda *args: called.append(args[-1]))
    app.run()
    assert not app.exception
    assert app.text_input[0].disabled and app.text_input[0].value == str(root)
    assert app.checkbox[0].value is False
    app.checkbox[0].set_value(True).run()
    app.checkbox[0].set_value(False).run()
    assert not app.exception
    assert called == [True, False]
    assert run.read_state().status == 'paused'


def test_terminal_transition_restores_next_run_watcher_preference(panel, monkeypatch, tmp_path):
    app, runtime, _ = panel
    monkeypatch.setattr(api, 'launch_simulation_worker', lambda **k: SimpleNamespace(pid=99999999))
    attempt = api.start_simulation_run(runtime, tmp_path, 'project', {
        'elements': [], 'abm': {}, 'network': {},
        'run_config': {'run_id': 'watcher-transition', 'continuation_enabled': True}})
    run = api.SimulationRunStore(api._run_dir(runtime, 'project', attempt))
    run.update_state(status='paused', phase='paused')
    app.run()
    assert app.checkbox[0].value is False  # legacy run has no enabled daemon
    assert read_run_preferences(runtime, 'project').watcher_enabled is True
    run.update_state(status='cancelled', phase='cancelled')
    app.run()
    assert not app.exception
    assert app.checkbox[0].value is True
    assert not app.text_input[0].disabled


def test_stale_watcher_callback_after_cancel_recovers_layout(panel, monkeypatch, tmp_path):
    app, runtime, _ = panel
    monkeypatch.setattr(api, 'launch_simulation_worker', lambda **k: SimpleNamespace(pid=99999999))
    attempt = api.start_simulation_run(runtime, tmp_path, 'project', {
        'elements': [], 'abm': {}, 'network': {},
        'run_config': {'run_id': 'cancel-transition', 'continuation_enabled': True}})
    run = api.SimulationRunStore(api._run_dir(runtime, 'project', attempt))
    run.update_state(status='paused', phase='paused')
    app.run()
    assert app.checkbox[0].value is False
    # Cancel may invalidate the target before a queued checkbox event arrives.
    run.update_state(status='cancelled', phase='cancelled')
    _unmount_fragment(app, 'simulation_run_operations')
    monkeypatch.setattr(watcher, 'set_watcher_enabled', lambda *a: pytest.fail('cancelled run must stay stopped'))
    app.checkbox[0].set_value(True).run()
    assert not app.exception
    assert read_run_preferences(runtime, 'project').watcher_enabled is True
    assert app.checkbox[0].value is True
    assert not app.text_input[0].disabled
    assert run.read_state().status == 'cancelled'


@pytest.mark.parametrize('missing_key', ['simulation_run_storage', 'simulation_run_operations'])
def test_storage_callback_with_unmounted_target_recovers_layout(panel, tmp_path, missing_key):
    app, runtime, _ = panel
    before = app.session_state['full_app_runs']
    _unmount_fragment(app, missing_key)
    chosen = tmp_path/'chosen-after-transition'
    app.text_input[0].set_value(str(chosen)).run()
    assert not app.exception
    assert app.session_state['full_app_runs'] == before + 1
    assert read_run_preferences(runtime, 'project').storage_root == str(chosen)
    assert app.text_input[0].value == str(chosen)
    assert not chosen.exists()


def test_open_folder_callback_with_unmounted_target_runs_once(panel, monkeypatch, tmp_path):
    from simulation_engine.interface_designs import run_operations_panel as operations
    app, runtime, _ = panel
    monkeypatch.setattr(api, 'launch_simulation_worker', lambda **k: SimpleNamespace(pid=99999999))
    attempt = api.start_simulation_run(runtime, tmp_path, 'project', {
        'elements': [], 'abm': {}, 'network': {},
        'run_config': {'run_id': 'folder-transition', 'continuation_enabled': True}})
    run = api.SimulationRunStore(api._run_dir(runtime, 'project', attempt))
    run.update_state(status='paused', phase='paused')
    app.run()
    opened = []
    monkeypatch.setattr(operations, '_open_folder', opened.append)
    _unmount_fragment(app, 'simulation_run_operations')
    app.button[0].click().run()
    assert not app.exception
    assert len(opened) == 1
    assert run.read_state().status == 'paused'


def test_stale_live_watcher_callback_is_not_replayed(panel, monkeypatch, tmp_path):
    app, runtime, _ = panel
    monkeypatch.setattr(api, 'launch_simulation_worker', lambda **k: SimpleNamespace(pid=99999999))
    attempt = api.start_simulation_run(runtime, tmp_path, 'project', {
        'elements': [], 'abm': {}, 'network': {},
        'run_config': {'run_id': 'watcher-stale-event', 'continuation_enabled': True}})
    run = api.SimulationRunStore(api._run_dir(runtime, 'project', attempt))
    run.update_state(status='paused', phase='paused')
    calls = []
    # The fragment captures this imported command when it renders.
    monkeypatch.setattr(watcher, 'set_watcher_enabled', lambda *a: calls.append(a))
    app = FragmentAppTest.from_file(app._script_path).run()
    assert app.checkbox[0].value is False
    _unmount_fragment(app, 'simulation_run_operations')
    app.checkbox[0].set_value(True).run()
    assert not app.exception
    assert len(calls) == 1
    assert calls[0][-2:] == (attempt, True)
    assert read_run_preferences(runtime, 'project').watcher_enabled is True
    assert run.read_state().status == 'paused'


def test_panel_refresh_does_not_hide_unrelated_api_errors(monkeypatch):
    from streamlit.errors import StreamlitAPIException
    from simulation_engine.interface_designs import run_operations_panel as operations
    calls = []
    error = StreamlitAPIException('Invalid callback scope', error_id='rerun-keyed-outside-callback')
    def rerun(*args, **kwargs):
        calls.append((args, kwargs))
        raise error
    monkeypatch.setattr(operations.st, 'rerun', rerun)
    with pytest.raises(StreamlitAPIException) as raised:
        operations._rerun_panel('simulation_run_operations')
    assert raised.value is error
    assert len(calls) == 1


def test_monitoring_reads_input_once_and_follows_child_without_reconcile(tmp_path, monkeypatch):
    from simulation_engine.headless.monitoring import read_monitoring_run, MONITORING_METRICS
    monkeypatch.setenv('SIMULATION_CONTINUATION_STORE_ROOT', str(tmp_path/'store'))
    monkeypatch.setattr(api, 'launch_simulation_worker', lambda **k: SimpleNamespace(pid=99999999))
    runtime = tmp_path/'runtime'
    attempt = api.start_simulation_run(runtime, tmp_path, 'project', {'elements':[], 'abm':{}, 'network':{},
        'run_config':{'run_id':'monitoring', 'continuation_enabled':True}})
    run = api.SimulationRunStore(api._run_dir(runtime, 'project', attempt))
    run.update_state(status='paused', phase='paused')
    MONITORING_METRICS.clear()
    for _ in range(25):
        assert read_monitoring_run(runtime, 'project').attempt_id == attempt
    assert MONITORING_METRICS['input_reads'] == 1
    child = api.continue_simulation_run(runtime, tmp_path, 'project', attempt)
    monkeypatch.setattr(api, 'reconcile_simulation_run', lambda *a, **k: pytest.fail('monitoring must not reconcile'))
    assert read_monitoring_run(runtime, 'project').attempt_id == child
    assert MONITORING_METRICS['input_reads'] == 2


def test_polling_fragments_do_not_contain_path_editor_or_actions():
    root = Path(__file__).parents[1]/'simulation_engine/interface_designs'
    ops = ast.parse((root/'run_operations_panel.py').read_text())
    sizes = next(n for n in ops.body if isinstance(n, ast.FunctionDef) and n.name=='render_storage_sizes')
    assert not any(isinstance(n, ast.Attribute) and n.attr in {'text_input','button','checkbox'} for n in ast.walk(sizes))
    usage = ast.parse((root/'run_usage_panel.py').read_text())
    for n in usage.body:
        if isinstance(n, ast.FunctionDef) and n.name in {'_render_tokens','_render_failures'}:
            assert not any(isinstance(a, ast.Attribute) and a.attr in {'button','text_input','plotly_chart','rerun'} for a in ast.walk(n))


def test_operations_issue_with_technical_detail_renders_safe_copy(monkeypatch):
    from simulation_engine.interface_designs import run_operations_panel as operations
    from simulation_engine.interface_designs.ui_feedback import render_issue
    shown, details = [], []
    monkeypatch.setattr(operations.st, 'warning', lambda message: shown.append(message), raising=False)
    monkeypatch.setattr(operations, 'render_json_details', lambda label, payload: details.append((label, payload)))
    detail = "PermissionError: [Errno 1] Operation not permitted: '/Users/x/runtime/active_run.lock'"
    operations._render_operations_issue(render_issue, detail)
    assert len(shown) == 1 and operations.OPERATIONS_FALLBACK_GUIDANCE in shown[0]
    assert '/Users/' not in shown[0]
    assert details == [('Technical detail', {'error': detail})]
    shown.clear(); details.clear()
    operations._render_operations_issue(render_issue, 'No saved run folder is available.')
    assert 'No saved run folder is available.' in shown[0] and details == []
