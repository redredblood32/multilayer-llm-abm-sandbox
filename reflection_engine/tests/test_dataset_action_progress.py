from pathlib import Path
from types import SimpleNamespace

import pytest

from reflection_engine.Reflection_engine_UI import dataset_ui as ui
from shared_ui.run_progress_panel import run_progress_view_html


def setup_ui(monkeypatch):
    views=[]
    monkeypatch.setattr(ui,'st',SimpleNamespace(session_state={},empty=lambda:object()))
    monkeypatch.setattr(ui,'render_run_progress',lambda host,view:views.append(view))
    return views


def test_action_success_is_retained_after_rerun(monkeypatch):
    views=setup_ui(monkeypatch)
    with ui._action_progress(ui._action_host('export'),'export',label='Writing results',step='Save workbooks',success='Saved.',recovery='Try again.'):
        assert ui.st.session_state['export']['state']=='running'
    assert [view.state for view in views]==['running','success']
    assert views[-1].completed_minor_keys==('dataset.create',)
    ui._action_host('export')
    assert views[-1].state=='success' and views[-1].transition=='steady'


def test_action_failure_retains_recovery_without_exposing_exception(monkeypatch):
    views=setup_ui(monkeypatch)
    with pytest.raises(OSError):
        with ui._action_progress(ui._action_host('export'),'export',label='Writing results',step='Save workbooks',success='Saved.',recovery='Check disk space.'):
            raise OSError('private diagnostic path')
    assert views[-1].state=='error'
    html=run_progress_view_html(views[-1])
    assert 'Check disk space.' in html and 'private diagnostic path' not in html
    ui._action_host('export')
    assert views[-1].state=='error' and views[-1].transition=='steady'


def test_dataset_actions_use_shared_progress_and_badges():
    source=Path(ui.__file__).read_text()
    for legacy in ('st.info(', 'st.warning(', 'st.success(', 'st.error(', 'st.spinner(', 'st.progress('):
        assert legacy not in source
    assert 'render_run_progress' in source and 'st.badge(' in source
