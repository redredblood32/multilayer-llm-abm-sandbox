from __future__ import annotations

import base64
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

from openpyxl import load_workbook
import pytest
from streamlit.testing.v1 import AppTest

from reflection_engine.Reflection_engine_UI import export_run_progress as progress
from reflection_engine.Reflection_engine_UI.components import export_file_browser as browser
from reflection_engine.Reflection_engine_UI.components.chart_download import chart_download_config
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    REFLECTION_LLM_ROLES, default_reflection_llm_configuration, validate_reflection_llm_configuration,
)
from reflection_engine.Reflection_engine_main.reflection_run_store import ReflectionRunStore
from reflection_engine.Reflection_engine_main import result_export_grounding as grounding
from reflection_engine.tests.test_result_export import fixture
from shared_ui.run_progress_panel import run_progress_view_html

PAGE = Path(__file__).resolve().parents[1] / "Reflection_engine_UI/pages/3_report.py"


def test_old_report_configuration_readable_without_report_role():
    bundle = default_reflection_llm_configuration()
    assert REFLECTION_LLM_ROLES == ("signal_decomposition", "consolidation")
    assert "report" not in bundle
    legacy = {**bundle, "report": {"legacy_unused_model": True}}
    before = deepcopy(legacy)
    assert validate_reflection_llm_configuration(legacy)["report"] == legacy["report"]
    assert legacy == before


def test_progress_is_monotonic_and_terminal_survives_reruns():
    snapshot = None
    for position, (event, _, _) in enumerate(progress.STAGES):
        snapshot = progress.advance(snapshot, event)
        assert snapshot["position"] == position
        assert progress.advance(snapshot, event) == snapshot
        assert progress.advance(snapshot, "unknown") == snapshot
        assert progress.advance(snapshot, "Loading reflection") == snapshot
    done = progress.terminal(snapshot, state="success", description="Saved <results>")
    view, previous = progress.build_view(done)
    assert view.transition == "enter"
    assert "&lt;results&gt;" in run_progress_view_html(view)
    assert progress.build_view(done, previous)[0].transition == "steady"
    assert progress.advance(done, "Preparing tables") == done
    failed = progress.terminal(snapshot, state="error", description="Choose another folder.", publication_error=True)
    assert progress.build_view(failed)[0].major_label == "Results could not be saved"


def test_download_configuration_keeps_camera_and_resolution():
    config = chart_download_config("Citizen: theme chart", modeBarButtonsToRemove=["toImage", "lasso2d"])
    assert config["displayModeBar"] is True
    assert config["modeBarButtonsToRemove"] == ["lasso2d"]
    assert config["toImageButtonOptions"] == {"filename": "Citizen_theme_chart", "format": "png", "height": None, "width": None, "scale": 2}


@pytest.fixture
def export_page(tmp_path, monkeypatch):
    record, manifest = fixture()
    repo = tmp_path / "repo"
    source = repo / "presim/pre_simulation_projects/example/pathway_builder_one/output/agent_grounding_manifest.json"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(manifest))
    monkeypatch.setattr(ReflectionRunStore, "load_run", lambda self, run_id: SimpleNamespace(**{**vars(record), "run_id": run_id}))
    discover = grounding.grounding_candidates
    monkeypatch.setattr(grounding, "grounding_candidates", lambda repo_root, run_id: discover(repo, run_id))
    script = f'''
import sys
import streamlit as st
sys.path.insert(0, {str(PAGE.parents[1])!r})
import state
from unittest.mock import patch
st.session_state.setdefault("selected_run", "reflection-one")
st.session_state.setdefault("result_export_destination", {str(tmp_path)!r})
import runpy
with patch.object(st, "page_link", lambda *a, **kw: None):
    runpy.run_path({str(PAGE)!r}, run_name="__main__")
'''
    return AppTest.from_string(script, default_timeout=30)


def test_browse_selects_destination_and_exports_without_custom_dialog(export_page, tmp_path, monkeypatch):
    app = export_page.run()
    from components import export_file_browser as browser

    destination = tmp_path / 'Reflection Résultats "one"'
    destination.mkdir()
    opened_at = []

    def select_folder(location):
        opened_at.append(location)
        return destination

    monkeypatch.setattr(browser, "choose_folder", select_folder)
    app.button(key="result_export_browse").click().run()
    assert not list(app.exception)
    assert opened_at == [str(tmp_path)]
    assert app.text_input(key="result_export_destination").value == str(destination)
    assert [item.label for item in app.text_input] == ["Save location"]
    assert not list(app.selectbox)
    assert not list(app.get("dialog"))
    app.button(key="generate_reflection_result").click().run()
    assert not list(app.exception)
    exported = app.session_state["result_export_result"]
    assert exported.directory.parent == destination
    assert {path.name for path in exported.files} == {
        "tasks.xlsx", "labels.xlsx", "profiles_pathways.xlsx", "chart_data.xlsx", "interactions.xlsx",
    }
    for path in exported.files:
        workbook = load_workbook(path, read_only=True)
        assert "Guide" in workbook.sheetnames
        workbook.close()


@pytest.mark.parametrize("selection", ["cancel", "same", "different"])
def test_browse_preserves_or_clears_completed_export(export_page, tmp_path, monkeypatch, selection):
    app = export_page.run()
    from components import export_file_browser as browser

    app.button(key="generate_reflection_result").click().run()
    exported = app.session_state["result_export_result"]
    snapshot = deepcopy(app.session_state["result_export_snapshot"])
    destination = tmp_path / "another destination"
    destination.mkdir()
    chosen = {"cancel": None, "same": tmp_path, "different": destination}[selection]
    monkeypatch.setattr(browser, "choose_folder", lambda location: chosen)
    app.button(key="result_export_browse").click().run()
    assert not list(app.exception)
    if selection == "different":
        assert app.session_state["result_export_result"] is None
        assert app.session_state["result_export_snapshot"] is None
        assert app.session_state["result_export_ui_state"] == {}
        assert app.text_input(key="result_export_destination").value == str(destination)
    else:
        assert app.session_state["result_export_result"].directory == exported.directory
        assert app.session_state["result_export_snapshot"] == snapshot
        assert app.text_input(key="result_export_destination").value == str(tmp_path)


def test_browse_failure_preserves_result_and_allows_retry_or_manual_entry(export_page, tmp_path, monkeypatch):
    app = export_page.run()
    from components import export_file_browser as browser

    app.button(key="generate_reflection_result").click().run()
    exported = app.session_state["result_export_result"]

    def unavailable(location):
        raise browser.FolderChooserError("Unavailable")

    monkeypatch.setattr(browser, "choose_folder", unavailable)
    app.button(key="result_export_browse").click().run()
    assert not list(app.exception)
    assert any("Enter a folder in Save location" in item.value for item in app.caption)
    assert app.session_state["result_export_result"].directory == exported.directory
    app.text_input(key="result_export_destination").set_value(str(tmp_path / "manual")).run()
    assert not list(app.exception)
    assert not any("Enter a folder in Save location" in item.value for item in app.caption)
    assert app.session_state["result_export_result"] is None
    monkeypatch.setattr(browser, "choose_folder", lambda location: tmp_path)
    app.button(key="result_export_browse").click().run()
    assert not list(app.exception)
    assert not any("Enter a folder in Save location" in item.value for item in app.caption)
    assert app.text_input(key="result_export_destination").value == str(tmp_path)


def test_page_generates_without_llm_settings_and_preserves_result(export_page):
    app = export_page
    # Old session values must not override automatic source matching.
    app.session_state["result_export_grounding_reflection-one"] = "/missing/old-source.json"
    app.session_state["uploaded_file_name"] = "Example reflection"
    app.run()
    assert not list(app.exception)
    assert app.title[0].value == "Export"
    assert "Example reflection" not in [item.value for item in app.caption]
    assert not any("Each includes a Guide sheet" in item.value for item in app.caption)
    assert [item.label for item in app.text_input] == ["Save location"]
    assert not list(app.expander)
    assert not any("model" in str(item.value).lower() for item in app.info)
    app.button(key="generate_reflection_result").click().run()
    assert not list(app.exception)
    exported = app.session_state["result_export_result"]
    assert len(exported.files) == 5
    assert all(path.is_file() for path in exported.files)
    assert not any(issue.workbook == "profiles_pathways.xlsx" for issue in exported.issues)
    workbook = load_workbook(exported.directory / "profiles_pathways.xlsx", read_only=True)
    rows = list(workbook["Profiles"].values)
    assert rows[1][rows[0].index("profile__age")] == 42
    workbook.close()
    assert app.session_state["result_export_snapshot"]["state"] == "success"
    assert str(exported.directory) in app.session_state["result_export_snapshot"]["description"]
    assert exported.issues  # The fixture contains a semantic failure.
    assert "data notes — see chart_data.xlsx → Data issues." in app.session_state["result_export_snapshot"]["description"]
    assert not list(app.expander)
    assert not list(app.dataframe)
    app.run()
    assert app.session_state["result_export_result"].directory == exported.directory
    assert app.session_state["result_export_snapshot"]["state"] == "success"


@pytest.mark.parametrize("change", ["destination", "reflection"])
def test_context_changes_clear_completed_export(export_page, tmp_path, change):
    app = export_page.run()
    app.button(key="generate_reflection_result").click().run()
    assert app.session_state["result_export_result"] is not None
    if change == "destination":
        app.text_input(key="result_export_destination").set_value(str(tmp_path / "another")).run()
    else:
        app.query_params.clear()
        app.session_state["reflection_output_run"] = "reflection-two"
        app.session_state["selected_run"] = "reflection-two"
        app.run()
    assert not list(app.exception)
    assert app.session_state["result_export_result"] is None
    assert app.session_state["result_export_snapshot"] is None
    assert app.session_state["result_export_ui_state"] == {}


def test_blank_destination_and_unavailable_folder_can_retry(export_page, tmp_path):
    app = export_page.run()
    app.text_input(key="result_export_destination").set_value("   ").run()
    assert app.button(key="generate_reflection_result").disabled
    app.text_input(key="result_export_destination").set_value(str(tmp_path / "missing")).run()
    app.button(key="generate_reflection_result").click().run()
    assert not list(app.exception)
    assert app.session_state["result_export_snapshot"]["state"] == "error"
    assert "save folder exists and is writable" in app.session_state["result_export_snapshot"]["description"]
    assert app.session_state["result_export_result"] is None
    app.text_input(key="result_export_destination").set_value(str(tmp_path)).run()
    app.button(key="generate_reflection_result").click().run()
    assert app.session_state["result_export_snapshot"]["state"] == "success"
    assert "result_export_error" not in app.session_state


def test_missing_sources_export_notes_without_source_controls(export_page, monkeypatch):
    monkeypatch.setattr(grounding, "grounding_candidates", lambda repo_root, run_id: [])
    app = export_page.run()
    app.button(key="generate_reflection_result").click().run()
    assert not list(app.exception)
    assert app.session_state["result_export_snapshot"]["state"] == "success"
    exported = app.session_state["result_export_result"]
    assert any(issue.workbook == "profiles_pathways.xlsx" for issue in exported.issues)
    assert not list(app.expander)
    assert [item.label for item in app.text_input] == ["Save location"]


def test_no_selected_reflection_hides_export_action(export_page):
    app = export_page
    app.session_state["selected_run"] = None
    app.run()
    assert not list(app.exception)
    assert not list(app.button)
    assert "Open a saved result" in app.caption[0].value


def test_join_failure_can_retry_same_context(export_page, monkeypatch):
    app = export_page.run()
    with monkeypatch.context() as patch:
        def fail_load(self, run_id):
            raise ValueError("Invalid saved reflection")
        patch.setattr(ReflectionRunStore, "load_run", fail_load)
        app.button(key="generate_reflection_result").click().run()
    assert not list(app.exception)
    assert any("Could not reopen this reflection" in item.value for item in app.caption)
    assert not any(item.key == "generate_reflection_result" for item in app.button)
    app.run()
    app.button(key="generate_reflection_result").click().run()
    assert app.session_state["result_export_snapshot"]["state"] == "success"
    assert "result_export_error" not in app.session_state


@pytest.mark.parametrize("platform", ["darwin", "win32"])
@pytest.mark.parametrize("name", ["Folder", ' Résultats \'quoted\' "double" $value `literal` '])
def test_native_selection_passes_paths_as_data(tmp_path, monkeypatch, platform, name):
    selected = tmp_path / name
    selected.mkdir()
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        stdout = json.dumps(str(selected)) if platform == "win32" else str(selected) + "/\n"
        return SimpleNamespace(stdout=stdout)

    monkeypatch.setattr(browser.sys, "platform", platform)
    monkeypatch.setattr(browser.subprocess, "run", run)
    assert browser.choose_folder(selected) == selected.resolve()
    command, kwargs = calls[0]
    assert not kwargs.get("shell", False)
    assert kwargs["check"] is True
    assert kwargs["timeout"] == 300
    assert kwargs["encoding"] == "utf-8-sig"
    if platform == "darwin":
        assert command == ["/usr/bin/osascript", "-e", browser._MAC_SCRIPT, str(selected.resolve())]
        assert str(selected) not in browser._MAC_SCRIPT
    else:
        assert command[0] == "powershell.exe"
        assert "-STA" in command
        assert base64.b64decode(command[-1]).decode("utf-16-le") == browser._WINDOWS_SCRIPT
        assert kwargs["env"]["REFLECTION_EXPORT_INITIAL_FOLDER"] == str(selected.resolve())
        assert str(selected) not in browser._WINDOWS_SCRIPT


@pytest.mark.parametrize("platform,stdout", [("darwin", "\n"), ("win32", "null\r\n")])
def test_cancel_returns_none(tmp_path, monkeypatch, platform, stdout):
    monkeypatch.setattr(browser.sys, "platform", platform)
    monkeypatch.setattr(browser.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=stdout))
    assert browser.choose_folder(tmp_path) is None


@pytest.mark.parametrize("failure", [
    FileNotFoundError("osascript"),
    subprocess.CalledProcessError(1, "chooser"),
    subprocess.TimeoutExpired("chooser", 300),
    UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid"),
])
def test_native_failure_is_recoverable(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(browser.sys, "platform", "darwin")

    def run(*args, **kwargs):
        raise failure

    monkeypatch.setattr(browser.subprocess, "run", run)
    with pytest.raises(browser.FolderChooserError):
        browser.choose_folder(tmp_path)


@pytest.mark.parametrize("platform", ["darwin", "win32"])
@pytest.mark.parametrize("invalid", ["missing", "file", "relative", "invalid_json", "non_string"])
def test_invalid_selection_is_rejected(tmp_path, monkeypatch, platform, invalid):
    file = tmp_path / "file.txt"
    file.write_text("data")
    values = {"missing": str(tmp_path / "missing"), "file": str(file), "relative": "relative"}
    value = values.get(invalid, 42)
    stdout = json.dumps(value) if platform == "win32" else str(value) + "\n"
    if invalid == "invalid_json":
        stdout = "invalid output\n"
    monkeypatch.setattr(browser.sys, "platform", platform)
    monkeypatch.setattr(browser.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=stdout))
    with pytest.raises(browser.FolderChooserError):
        browser.choose_folder(tmp_path)


def test_initial_folder_finds_ancestor_and_home(tmp_path, monkeypatch):
    file = tmp_path / "file.txt"
    file.write_text("data")
    assert browser._initial_folder(tmp_path / "missing" / "child") == tmp_path.resolve()
    assert browser._initial_folder(file) == tmp_path.resolve()
    assert browser._initial_folder("~") == Path.home().resolve()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert browser._initial_folder("") == tmp_path.resolve()
    assert browser._initial_folder("\x00invalid") == tmp_path


def test_unsupported_platform_uses_manual_entry(monkeypatch):
    monkeypatch.setattr(browser.sys, "platform", "linux")
    with pytest.raises(browser.FolderChooserError, match="unavailable"):
        browser.choose_folder()


def test_switching_reflections_preserves_only_their_own_fitted_models(monkeypatch):
    from reflection_engine.Reflection_engine_UI import state

    session = {}
    monkeypatch.setattr(state.st, "session_state", session)
    state.init_state()
    session.update(selected_run="first", regression_results={"same-model": {"analysis_id": "first-fit"}})
    state.reset_reflection_state()
    session.update(selected_run="second", regression_results={"same-model": {"analysis_id": "second-fit"}})
    assert state.available_regressions("first")["same-model"]["analysis_id"] == "first-fit"
    assert state.available_regressions("second")["same-model"]["analysis_id"] == "second-fit"
    assert state.available_regressions("no-fits") == {}
