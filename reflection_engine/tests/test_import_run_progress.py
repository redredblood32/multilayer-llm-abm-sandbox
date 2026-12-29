from reflection_engine.Reflection_engine_UI import import_run_progress as progress
from shared_ui.run_progress_panel import run_progress_view_html


def test_import_events_are_monotonic_and_terminal_persists():
    first = progress.initial_snapshot()
    assert progress.advance(first, {"phase": "unknown"}) == first
    copied = progress.advance(first, {"phase": "copying", "bytes": 1024})
    assert progress.advance(copied, {"phase": "copying", "bytes": 3}) == copied
    checked = progress.advance(copied, {"phase": "indexing", "records": 10})
    assert progress.advance(checked, {"phase": "copying", "bytes": 2000}) == checked
    assert progress.advance(checked, {"phase": "indexing", "records": 9}) == checked
    published = progress.advance(checked, {"phase": "publishing"})
    saved = progress.terminal(published, state="success", description="Ready")
    assert progress.advance(saved, {"phase": "copying"}) == saved
    view, previous = progress.build_view(saved)
    assert len(view.completed_minor_keys) == 2 and view.active_minor_key is None
    assert progress.build_view(saved, previous)[0].transition == "steady"


def test_import_failure_classification_and_escaping():
    for state in ("error", "cancelled"):
        stopped = progress.terminal(progress.initial_snapshot(), state=state, description="<bad>")
        view, _ = progress.build_view(stopped)
        assert "<bad>" not in run_progress_view_html(view)
        assert "&lt;bad&gt;" in run_progress_view_html(view)
    saved_error = progress.terminal(progress.advance(progress.initial_snapshot(), {"phase": "publishing"}), state="error", description="Free disk")
    assert "could not be saved" in progress.build_view(saved_error)[0].major_label


def test_detail_throttles_without_delaying_stage_changes(monkeypatch):
    calls = []
    monkeypatch.setattr(progress, "render_run_progress", lambda host,view: calls.append(view))
    clock = [0]
    presenter = progress.ImportProgressPresenter(None, clock=lambda: clock[0])
    presenter.render(progress.initial_snapshot())
    clock[0] = .1
    presenter.render(progress.advance(progress.initial_snapshot(), {"phase": "copying", "bytes": 1024}))
    assert len(calls) == 1
    presenter.render(progress.advance(progress.initial_snapshot(), {"phase": "indexing", "records": 500}))
    assert len(calls) == 2
    clock[0] = .4
    presenter.render(progress.advance(progress.initial_snapshot(), {"phase": "indexing", "records": 1000}))
    assert len(calls) == 3

