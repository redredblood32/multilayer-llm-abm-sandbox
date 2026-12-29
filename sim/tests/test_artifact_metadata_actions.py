"""Production action callbacks extracted without bootstrapping the full app."""
import ast
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from simulation_artifacts import ArtifactCleanupError
from simulation_artifacts.tests.test_repository import _project_repository, _snapshot, _save
from simulation_engine.interface_designs import project_popup as popup
from simulation_engine.interface_designs import project_workspace_view as view


INTERFACE = Path(__file__).resolve().parents[1] / "simulation_engine/interface_designs/interface_v0.0004_1.py"


class Rerun(Exception):
    pass


@pytest.fixture
def actions(tmp_path):
    names = {
        "_artifact_option_label", "_artifact_display_time", "_require_active_idle_simulation_project",
        "_require_idle_simulation_project", "_refresh_project_dialog_callback", "_cancel_project_dialog_callback",
        "_submit_artifact_rename", "_submit_artifact_delete", "_submit_project_rename",
        "_complete_committed_artifact_action", "_committed_cleanup_problem",
        "_project_relative_artifact_label", "_delete_simulation_project_dialog",
    }
    functions = []
    for node in ast.parse(INTERFACE.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            functions.append(node)
    repository, project = _project_repository(tmp_path / "runtime")
    state = {view.ACTIVE_PROJECT_KEY: project, "simulation_dashboard_layout": "Preview"}
    reruns, errors, notices = [], [], []
    def rerun(scope="app"):
        reruns.append(scope)
        raise Rerun
    namespace = {
        "Any": object, "Callable": object, "datetime": datetime,
        "Path": Path, "PACKAGE_ROOT": tmp_path / "package",
        "st": SimpleNamespace(session_state=state, rerun=rerun),
        "ACTIVE_SIMULATION_PROJECT_KEY": view.ACTIVE_PROJECT_KEY,
        "PENDING_PROJECT_SWITCH_KEY": "pending_project", "PENDING_ARTIFACT_LOAD_KEY": "pending_artifact",
        "ARTIFACT_REPOSITORY": repository, "project_workspace_view": view,
        "_read_project_simulation_view": lambda _project: None,
        "_simulation_run_is_nonterminal": bool,
        "_store_project_dialog_error": lambda operation, error: errors.append((operation, error)),
        "_set_simulation_project_notice": lambda message, **kwargs: notices.append((message, kwargs)),
        "_render_committed_artifact_bookkeeping_failure": Mock(), "logger": Mock(),
        "_queue_simulation_project_switch": lambda project_id: state.update(pending_project=project_id),
        "_render_artifact_operation_error": lambda operation, error: errors.append((operation, error)),
        "toast_success": Mock(), "render_issue": Mock(),
        # Popup routing contract: Back/refresh rerun only the popup content.
        "project_popup": SimpleNamespace(
            OPEN_KEY=popup.OPEN_KEY,
            show_manager=lambda: (state.pop(popup.VIEW_KEY, None), rerun(popup.CONTENT_KEY)),
        ),
    }
    # Preserve postponed annotations without importing the production page.
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *functions], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(INTERFACE), "exec"), namespace)
    return SimpleNamespace(ns=namespace, repository=repository, project=project, state=state, reruns=reruns, errors=errors, notices=notices)


@pytest.mark.parametrize("callback", ["_submit_artifact_rename", "_submit_artifact_delete", "_submit_project_rename"])
@pytest.mark.parametrize("stale", ["active_changed", "deleted", "running"])
def test_stale_dialog_callbacks_fail_before_writing(actions, callback, stale):
    a = actions
    record = _save(a.repository, a.project, _snapshot())
    if stale == "active_changed":
        a.state[view.ACTIVE_PROJECT_KEY] = "different-project"
    elif stale == "deleted":
        a.repository.delete_project(a.project)
    else:
        a.ns["_read_project_simulation_view"] = lambda _: "running"
    before = a.repository.catalog_path.read_bytes()
    if callback == "_submit_project_rename":
        a.ns[callback](a.project, "name")
    elif callback == "_submit_artifact_rename":
        a.ns[callback](record.artifact_id, a.project, "name")
    else:
        a.ns[callback](record.artifact_id, a.project, str(record.path))
    assert a.errors and not a.reruns
    assert a.repository.catalog_path.read_bytes() == before


def test_metadata_rename_callback_keeps_preview_refresh_local(actions, monkeypatch):
    a = actions
    record = _save(a.repository, a.project, _snapshot())
    a.state["name"] = "Renamed"
    a.state[popup.OPEN_KEY] = True
    monkeypatch.setattr(a.repository, "_read_payload", lambda *_: pytest.fail("metadata rename read snapshot"))
    with pytest.raises(Rerun):
        a.ns["_submit_artifact_rename"](record.artifact_id, a.project, "name")
    assert a.reruns == [popup.CONTENT_KEY]
    assert a.repository.list_metadata(a.project).records[0].name == "Renamed"


def test_committed_delete_warning_still_updates_bookkeeping_and_refreshes(actions, monkeypatch):
    a = actions
    record = _save(a.repository, a.project, _snapshot())
    a.state.update(artifact_catalog_selector=record.artifact_id, last_loaded_artifact_id=record.artifact_id, last_saved_artifact_path=str(record.path))
    a.state[popup.OPEN_KEY] = True
    original = a.repository.delete_artifact
    def committed(*args, **kwargs):
        original(*args, **kwargs)
        raise ArtifactCleanupError((record.path.with_suffix(".deleting"),))
    monkeypatch.setattr(a.repository, "delete_artifact", committed)
    with pytest.raises(Rerun):
        a.ns["_submit_artifact_delete"](record.artifact_id, a.project, str(record.path))
    assert a.state["artifact_catalog_selector"] is a.state["last_loaded_artifact_id"] is a.state["last_saved_artifact_path"] is None
    assert "deleted" in a.notices[0][0] and a.notices[0][1]["kind"] == "warning"
    assert a.reruns == [popup.CONTENT_KEY] and not a.errors


def test_unknown_display_metadata_is_explicit(actions):
    record = SimpleNamespace(name="Legacy", status=None, created_at=None, source_run_id=None)
    label = actions.ns["_artifact_option_label"](record)
    assert "Unknown status" in label and "unknown time" in label and "unknown source" in label
    assert "Draft" not in label and "None" not in label


def test_last_saved_path_label_never_resolves_a_snapshot(actions, monkeypatch):
    a = actions
    record = _save(a.repository, a.project, _snapshot())
    monkeypatch.setattr(Path, "resolve", lambda *_a, **_k: pytest.fail("display resolved snapshot path"))
    label = a.ns["_project_relative_artifact_label"](record.path)
    assert label == str(Path(a.repository.runtime_root.name) / record.path.relative_to(a.repository.runtime_root))


def test_committed_project_cleanup_failure_still_selects_fallback(actions, monkeypatch):
    a = actions
    current = a.repository.list_projects()[0]
    original = a.repository.delete_project
    def committed(project_id):
        original(project_id)
        raise ArtifactCleanupError((Path("staged.deleting"),))
    monkeypatch.setattr(a.repository, "delete_project", committed)
    st = a.ns["st"]
    st.warning = Mock()
    st.text_input = lambda *_a, **_k: current.name
    st.columns = lambda _n: (SimpleNamespace(button=lambda *_a, **_k: False), SimpleNamespace(button=lambda *_a, **_k: True))
    with pytest.raises(Rerun):
        a.ns["_delete_simulation_project_dialog"](current.project_id, current.name, 0)
    fallback = a.repository.list_projects()[0]
    assert fallback.project_id != current.project_id
    assert a.state["pending_project"] == fallback.project_id
    assert a.notices[0][1]["kind"] == "warning" and "deleted" in a.notices[0][0]
    assert a.reruns == ["app"] and not a.errors


@pytest.mark.parametrize("layout", ["Preview", "Original"])
def test_native_dialog_cancel_remounts_once_without_mutation(actions, monkeypatch, layout):
    a = actions
    record = _save(a.repository, a.project, _snapshot())
    a.state["simulation_dashboard_layout"] = layout  # Legacy native dialog: popup closed.
    before_catalog = a.repository.catalog_path.read_bytes()
    before_snapshot = record.path.read_bytes()
    monkeypatch.setattr(a.repository, "_read_payload", lambda *_: pytest.fail("Cancel read a snapshot"))
    with pytest.raises(Rerun):
        a.ns["_cancel_project_dialog_callback"]()
    assert a.reruns == ["app"] and not a.errors and not a.notices
    assert a.repository.catalog_path.read_bytes() == before_catalog
    assert record.path.read_bytes() == before_snapshot


def test_popup_cancel_returns_to_the_manager_through_popup_content(actions):
    a = actions
    a.state[popup.OPEN_KEY] = True
    a.state[popup.VIEW_KEY] = ("_delete_artifact_dialog", (), {})
    before = a.repository.catalog_path.read_bytes()
    with pytest.raises(Rerun):
        a.ns["_cancel_project_dialog_callback"]()
    assert a.reruns == [popup.CONTENT_KEY] and popup.VIEW_KEY not in a.state
    assert a.repository.catalog_path.read_bytes() == before
