"""Exercise the real landing page with isolated, model-free worker views."""

import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from reflection_engine.Reflection_engine_UI.run_progress import (
    build_context, initial_snapshot, terminal_snapshot,
)
from reflection_engine.Reflection_engine_main.headless_worker.models import ReflectionAttemptHandle
from reflection_engine.Reflection_engine_main.reflection_execution_store import (
    ReflectionExecutionRecord, ReflectionUnavailableExecutionRecord,
)


PAGE = Path(__file__).resolve().parents[1] / "Reflection_engine_UI/reflection_landing.py"


@pytest.fixture
def landing(monkeypatch, tmp_path):
    context = build_context(
        file_name="fixture.json", answer_count=72, cohort_count=1,
        provider="fixture", model="fixture", run_id="fixture",
    )
    fixture = NS(
        handle=None, records=[], status="running", snapshot=initial_snapshot(context),
        context=context, upload=False, codebook=None, read_error=False,
    )
    fixture.api = NS(read_active=lambda: fixture.handle)

    def start(**kwargs):
        fixture.handle = ReflectionAttemptHandle("fixture", "attempt", "worker")
        return fixture.handle

    def read(*args, **kwargs):
        if fixture.read_error:
            raise OSError("fixture unavailable")
        terminal = fixture.status in {"failed", "cancelled", "completed"}
        if terminal:
            fixture.handle = None
        return NS(health="healthy", state=NS(
            status=fixture.status, revision=2, committed_sequence=2,
            progress_snapshot=fixture.snapshot, counts=getattr(fixture, "counts", {}), publication_closed=False,
            cancellation_requested=False, is_terminal=terminal,
        ))

    fixture.api.start = Mock(side_effect=start)
    fixture.api.read_attempt = Mock(side_effect=read)
    fixture.api.request_cancel = Mock(return_value=NS(accepted=True))
    fixture.api.continue_execution = Mock(side_effect=AssertionError("unexpected continuation"))
    fixture.store = NS(
        base_dir=tmp_path, list_saved_summaries=lambda: ([], []),
        create_run_id=lambda *_: "fixture",
    )
    fixture.executions = NS(
        load=lambda *_: NS(progress_context=context), list=lambda: fixture.records,
        find_compatible=lambda **_: None,
    )
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.reflection_run_store.ReflectionRunStore",
        lambda: fixture.store,
    )
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.reflection_execution_store.ReflectionExecutionStore",
        lambda *_: fixture.executions,
    )
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.headless_worker.api.ReflectionHeadlessAPI",
        lambda **_: fixture.api,
    )
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.llm.llm_config_panel_reflection.render_reflection_llm_configuration",
        lambda: {"all_locked": True, "signal_decomposition": {}},
    )
    def uploaded_file(*args, key=None, **kwargs):
        if key == "reflection_codebook":
            return fixture.codebook
        if fixture.upload:
            return NS(name="fixture.json", getvalue=lambda: b"fixture")
    monkeypatch.setattr(st, "file_uploader", uploaded_file)
    preview = NS(
        file_hash="fixture", file_name="fixture.json", answer_count=72,
        source_json_sha256="source", execution_json_sha256="execution",
        source_uploaded_json={}, uploaded_json={}, source_warnings=[],
        source_status_counts={"completed_task_count": 72, "failed_execution_count": 0,
                              "valid_no_work_route_count": 0, "unresolved_routing_count": 0},
    )
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_UI.saved_sessions.upload_preview",
        lambda *a, **kw: (preview, [{"Agent type": "Citizen", "Responses": 72, "Unique agents": 20}]),
    )
    return fixture


def cards(block):
    return [item.value for item in block.markdown if '<section class="mp-run-card' in item.value]


def assert_right_card(app, text):
    assert not app.exception
    assert cards(app.columns[0]) == []
    right = next(column for column in app.columns
                 if any(title.value == "Saved reflections" for title in column.subheader))
    assert len(cards(app)) == len(cards(right)) == 1
    assert text in cards(right)[0]


def has_button(app, key):
    return any(button.key == key for button in app.button)


def execution(status="running", recoverable=False):
    return ReflectionExecutionRecord("fixture", Path("/unused"), {
        "status": status, "checkpoint_sequence": 3, "phase": "decomposition", "uploaded_file_name": "fixture.json",
        "created_at_utc": "2026-10-19T05:00:00Z", "failure_recoverable": recoverable,
        "counts": {"decomposition_completed": 29, "decomposition_total": 72},
    })


def test_launch_and_updated_snapshots_render_only_on_right(landing):
    landing.upload = True
    app = AppTest.from_file(str(PAGE)).run()
    next(b for b in app.button if b.label == "Run selected analyses").click().run()
    assert_right_card(app, "Preparing analysis")
    landing.api.start.assert_called_once()

    landing.snapshot = {**landing.snapshot, "major_key": "profiles",
                        "active_minor_key": "profiles.decompose", "detail": "40 of 72 responses"}
    app.run()
    assert_right_card(app, "40 of 72 responses")
    landing.api.start.assert_called_once()
    app.button(key="cancel_reflection_attempt_attempt").click().run()
    landing.api.request_cancel.assert_called_once_with("fixture", "attempt")


def test_launch_passes_the_selected_codebook_to_the_worker(landing):
    codebook = PAGE.parents[1] / "tests/fixtures/labelling_codebook.json"
    landing.upload = True
    landing.codebook = NS(name=codebook.name, getvalue=codebook.read_bytes)
    app = AppTest.from_file(str(PAGE)).run()
    next(b for b in app.button if b.label == "Run selected analyses").click().run()
    assert not app.exception
    assert landing.api.start.call_args.kwargs["llm_configuration"]["labelling_codebook"] == json.loads(codebook.read_bytes())


@pytest.mark.parametrize("stale_session", [False, True])
def test_reconnect_ignores_old_snapshot_and_hides_active_record_counter(landing, stale_session):
    landing.handle = ReflectionAttemptHandle("fixture", "attempt", "worker")
    landing.records = [execution()]
    landing.snapshot = {**landing.snapshot, "major_key": "profiles",
                        "active_minor_key": "profiles.decompose", "detail": "40 of 72 responses"}
    app = AppTest.from_file(str(PAGE))
    if stale_session:
        app.session_state["reflection_run_progress_snapshot"] = initial_snapshot(landing.context)
        app.session_state["reflection_status"] = "running"
    app.run()
    assert_right_card(app, "40 of 72 responses")
    text = " ".join(item.value for item in [*app.caption, *app.markdown])
    assert "Response analysis running. Live progress is shown above." in text
    assert "29 of 72" not in text
    assert "integrity" not in text
    assert not has_button(app, "continue_execution_fixture")
    assert app.button(key="delete_execution_fixture").disabled
    landing.api.start.assert_not_called()


def test_launch_failure_renders_on_right_and_remains_on_rerun(landing):
    landing.upload = True
    landing.api.start.side_effect = RuntimeError("fixture launch failure")
    app = AppTest.from_file(str(PAGE)).run()
    next(b for b in app.button if b.label == "Run selected analyses").click().run()
    assert_right_card(app, "Analysis could not start")
    app.run()
    assert_right_card(app, "Analysis could not start")
    landing.api.start.assert_called_once()


@pytest.mark.parametrize("status,snapshot_state", [("failed", "error"), ("failed", "waiting"), ("cancelled", "cancelled")])
def test_terminal_feedback_remains_on_right_after_handle_cleared(landing, status, snapshot_state):
    landing.handle = ReflectionAttemptHandle("fixture", "attempt", "worker")
    landing.status = status
    landing.snapshot = terminal_snapshot(
        landing.snapshot, state=snapshot_state, label="Terminal feedback", description="Saved work retained.",
    )
    app = AppTest.from_file(str(PAGE)).run()
    assert_right_card(app, "Terminal feedback")
    assert app.session_state["active_reflection_execution_id"] is None
    assert not any(b.label == "Cancel analysis" for b in app.button)


def test_cached_running_snapshot_without_worker_does_not_render(landing):
    app = AppTest.from_file(str(PAGE))
    app.session_state["reflection_run_progress_snapshot"] = landing.snapshot
    app.run()
    assert not app.exception
    assert cards(app) == []


def test_temporary_read_failure_does_not_render_stale_card(landing):
    landing.handle = ReflectionAttemptHandle("fixture", "attempt", "worker")
    landing.read_error = True
    app = AppTest.from_file(str(PAGE))
    app.session_state["reflection_run_progress_snapshot"] = landing.snapshot
    app.run()
    assert not app.exception
    assert cards(app) == []
    assert any("temporarily unavailable" in item.value for item in app.columns[1].caption)
    landing.read_error = False
    app.run()
    assert_right_card(app, "Preparing analysis")


@pytest.mark.parametrize("kind,message,can_continue", [
    ("recoverable", "Response analysis paused.", True),
    ("nonrecoverable", "This analysis cannot be continued from its saved state. Start a new analysis.", False),
    ("unavailable", "This saved analysis could not be loaded or validated.", False),
])
def test_inactive_record_feedback_and_controls(landing, kind, message, can_continue):
    landing.records = [
        ReflectionUnavailableExecutionRecord("fixture", Path("/unused"), {})
        if kind == "unavailable" else execution("failed", recoverable=can_continue)
    ]
    app = AppTest.from_file(str(PAGE)).run()
    assert not app.exception
    text = " ".join(item.value for item in [*app.caption, *app.markdown])
    assert message in text
    assert "integrity check" not in text
    assert "Delete it" not in text
    if kind != "unavailable":
        assert "29 of 72 responses analysed" in text
    # Blocked analyses offer only Delete; the message explains why.
    assert has_button(app, "continue_execution_fixture") is can_continue
    if can_continue:
        assert not app.button(key="continue_execution_fixture").disabled
    assert not app.button(key="delete_execution_fixture").disabled


def test_credit_pause_continue_launches_once_and_polls(landing):
    record = execution(status="interrupted", recoverable=True)
    record.payload["failure_code"] = "provider_credit_limit"
    landing.records = [record]
    def continued(run_id, *, expected_sequence):
        landing.handle = ReflectionAttemptHandle("fixture", "retry", "worker")
        return landing.handle
    landing.api.continue_execution.side_effect = continued
    app = AppTest.from_file(str(PAGE)).run()
    assert not app.exception
    assert any("credit or spending limit" in item.value for item in app.caption)
    assert not app.button(key="continue_execution_fixture").disabled
    app.button(key="continue_execution_fixture").click().run()
    assert_right_card(app, "Preparing analysis")
    app.run()
    landing.api.continue_execution.assert_called_once_with("fixture", expected_sequence=3)

def test_live_card_advances_after_last_response_with_durable_counts(landing):
    landing.handle = ReflectionAttemptHandle("fixture", "attempt", "worker")
    landing.counts = {"decomposition_completed": 72, "decomposition_total": 72}
    landing.snapshot.update(major_key="profiles", active_minor_key="profiles.decompose",
                            detail="Response themes extracted")
    app = AppTest.from_file(str(PAGE)).run()
    assert_right_card(app, "0/1 agent types grouped")


def test_switching_to_upload_uses_only_the_uploaded_artifact(landing, monkeypatch):
    from reflection_engine.Reflection_engine_UI import dataset_ui
    local = dict(raw_sha256="A", source_filename="A.json", counts={"task": 1},
                 agent_types=[{"agent_type": "Citizen", "agent_count": 1}])
    monkeypatch.setattr(dataset_ui, "render_local_import", lambda _: local)
    landing.upload = True
    app = AppTest.from_file(str(PAGE)).run()
    picker = next(w for w in app.radio if w.label == "Input source")
    picker.set_value("Import local file").run()
    picker.set_value("Upload JSON").run()
    next(w for w in app.button if w.label == "Run selected analyses").click().run()
    assert not app.exception
    assert landing.api.start.call_args.kwargs["uploaded_file_name"] == "fixture.json"


def test_both_analyses_require_saved_settings_and_submit_the_same_source(landing, monkeypatch):
    from reflection_engine.Reflection_engine_main.analysis_launch import AnalysisLaunchAPI
    from reflection_engine.Reflection_engine_main.llm import llm_config_panel_reflection

    from reflection_engine.tests.test_reflection_execution_resume import _payload
    raw = json.dumps(_payload()).encode()
    upload = NS(name="fixture.json", getvalue=lambda: raw)
    monkeypatch.setattr(st, "file_uploader", lambda *a, key=None, **kw: None if key else upload)
    config = {"all_locked": False}
    monkeypatch.setattr(llm_config_panel_reflection, "render_reflection_llm_configuration", lambda: config)
    submit = Mock()
    monkeypatch.setattr(AnalysisLaunchAPI, "submit", submit)
    app = AppTest.from_file(str(PAGE)).run()
    app.checkbox(key="reflection_choose_rules").check().run()
    assert app.button(key="reflection_run_selected").disabled
    next(b for b in app.button if b.label == "Preview cohorts").click().run()
    assert app.button(key="reflection_run_selected").disabled
    next(b for b in app.button if b.label == "Save cohort design").click().run()
    assert app.button(key="reflection_run_selected").disabled
    config["all_locked"] = True
    app.run()
    app.button(key="reflection_run_selected").click().run()
    assert not app.exception
    args = submit.call_args.kwargs
    assert args["rules"] and args["thematic"]
    assert args["upload"] == raw and args["filename"] == "fixture.json"
    assert args["llm_configuration"] == config
    submit.assert_called_once()


def test_rules_card_tracks_selected_launch_and_resumed_attempt(landing, monkeypatch):
    from reflection_engine.Reflection_engine_main import analysis_launch
    from reflection_engine.rule_distillation_system import headless_worker

    launch_dir = landing.store.base_dir / "analysis_launch"
    launch_dir.mkdir()
    (launch_dir / "launches.sqlite3").touch()
    jobs = {
        "job_a": {"status": "running", "attempt_id": "first", "cancel_requested": False, "progress": {
            "phase": "analysing", "cohorts_completed": 12, "cohorts_total": 18,
        }},
        "job_b": {"status": "completed", "attempt_id": "other", "progress": {
            "phase": "publishing", "cohorts_completed": 2, "cohorts_total": 2,
        }},
    }

    class FakeLaunchAPI:
        def __init__(self, _):
            self.store = NS(rules_launches=lambda: [
                ("launch_a", "a.json", "run_a"), ("launch_b", "b.json", "run_b"),
            ])

        def recover_pending(self):
            pass

        def read(self, launch_id):
            return {"branches": {"rules": {"state": "accepted", "handle": {
                "job_id": "job_a" if launch_id == "launch_a" else "job_b",
            }}}}

    class FakeWorker:
        def __init__(self, _):
            pass

        def status(self, job_id):
            return jobs[job_id]

    monkeypatch.setattr(analysis_launch, "AnalysisLaunchAPI", FakeLaunchAPI)
    monkeypatch.setattr(headless_worker, "DistillationWorker", FakeWorker)
    app = AppTest.from_file(str(PAGE)).run()
    assert not app.exception
    assert len(cards(app.columns[1])) == 1
    assert "Decision group 13/18" in cards(app.columns[1])[0]
    assert "cohorts processed" not in " ".join(item.value for item in app.caption)
    assert has_button(app, "cancel_rules_job_a")

    app.selectbox(key="reflection_rules_launch_picker").set_value("launch_b").run()
    assert not app.exception
    assert "2 decision groups checked" in cards(app.columns[1])[0]
    assert "13/18" not in cards(app.columns[1])[0]
    assert has_button(app, "open_rules_launch_b")
    assert app.session_state["_reflection_rules_progress_ui"]["identity"] == (
        "launch_b", "job_b", "other",
    )

    jobs["job_a"] = {"status": "running", "attempt_id": "resumed", "cancel_requested": False, "progress": {
        "phase": "analysing", "cohorts_completed": 0, "cohorts_total": 18,
    }}
    app.selectbox(key="reflection_rules_launch_picker").set_value("launch_a").run()
    assert not app.exception
    assert "Decision group 1/18" in cards(app.columns[1])[0]
    assert "2 decision groups" not in cards(app.columns[1])[0]
    assert app.session_state["_reflection_rules_progress_ui"]["identity"] == (
        "launch_a", "job_a", "resumed",
    )

    jobs["job_a"] = {"status": "failed", "attempt_id": "resumed", "error": "private worker detail",
                     "progress": {"phase": "analysing", "cohorts_completed": 3, "cohorts_total": 18}}
    app.run()
    assert "Decision rules stopped" in cards(app.columns[1])[0]
    assert has_button(app, "resume_rules_job_a")
    assert "private worker detail" not in " ".join(item.value for item in app.caption)

    jobs["job_a"] = {"status": "cancelled", "attempt_id": "resumed", "progress": {
        "phase": "analysing", "cohorts_completed": 3, "cohorts_total": 18,
    }}
    app.run()
    assert "Decision rules cancelled" in cards(app.columns[1])[0]
    assert has_button(app, "resume_rules_job_a")


@pytest.mark.parametrize("local_import", [False, True])
def test_rules_only_launch_and_reopen_in_fresh_session(landing, monkeypatch, tmp_path, local_import):
    from reflection_engine.Reflection_engine_main.analysis_launch import AnalysisLaunchAPI
    from reflection_engine.tests.test_analysis_launch import wait_for_results
    from reflection_engine.tests.test_reflection_execution_resume import _payload

    raw = json.dumps(_payload()).encode()
    upload = NS(name="fixture.json", getvalue=lambda: raw)
    monkeypatch.setattr(st, "file_uploader", lambda *a, key=None, **kw: None if key or local_import else upload)
    app = AppTest.from_file(str(PAGE)).run()
    if local_import:
        path = tmp_path / upload.name
        path.write_bytes(raw)
        next(item for item in app.radio if item.label == "Input source").set_value("Import local file").run()
        app.text_input(key="reflection_local_source_path").set_value(str(path)).run()
        next(item for item in app.button if item.label == "Import local file").click().run()
    assert app.checkbox(key="reflection_choose_thematic").value
    assert not app.checkbox(key="reflection_choose_rules").value
    app.checkbox(key="reflection_choose_thematic").uncheck().run()
    assert app.button(key="reflection_run_selected").disabled
    assert any("Select at least one analysis" in item.value for item in app.caption)
    app.checkbox(key="reflection_choose_rules").check().run()
    assert all("LLM settings" not in item.value for item in app.subheader)
    assert app.button(key="reflection_run_selected").disabled
    next(b for b in app.button if b.label == "Preview cohorts").click().run()
    assert not app.exception and not app.error
    assert app.button(key="reflection_run_selected").disabled
    assert not (landing.store.base_dir / "rule_distillation").exists()
    next(b for b in app.button if b.label == "Save cohort design").click().run()
    assert not app.button(key="reflection_run_selected").disabled
    app.button(key="reflection_run_selected").click().run()
    assert not app.exception and not app.error
    api = AnalysisLaunchAPI(landing.store.base_dir)
    [(launch_id, filename, run_id)] = api.store.rules_launches()
    assert filename == "fixture.json" and run_id == _payload()["run_id"]
    assert set(api.read(launch_id)["branches"]) == {"rules"}
    wait_for_results(api, launch_id, ["rules"])
    monkeypatch.setattr(st, "file_uploader", lambda *a, **kw: None)
    fresh = AppTest.from_file(str(PAGE)).run()
    assert fresh.button(key=f"open_rules_{launch_id}").label == "Open decision rules"
    assert not fresh.error and not fresh.exception
    monkeypatch.setattr(st, "page_link", lambda *a, **kw: None)
    from reflection_engine.emergence_mock.dashboard.prepared import routing
    from reflection_engine.tests.test_reflection_navigation import wait_for_dashboard
    monkeypatch.setattr(routing, "BASE", landing.store.base_dir)
    wait_for_dashboard(landing.store.base_dir, "rules_launch", launch_id)
    dashboard = AppTest.from_file(str(PAGE.parent / "pages/reflection_dashboard.py"))
    dashboard.query_params["rules_launch"] = launch_id
    dashboard.run()
    assert not dashboard.exception and not dashboard.error
    assert any(run_id in item.proto.body for item in dashboard.get("html"))
    assert (any(item.label == "Decision rules" for item in dashboard.tabs)
            or any("Generation completed" in item.value for item in dashboard.caption))
    landing.api.start.assert_not_called()
    export = AppTest.from_file(str(PAGE.parent / "pages/3_report.py"))
    export.query_params["rules_launch"] = launch_id
    export.run()
    assert not export.exception and not export.error
    assert any(item.label == "Download decision rules JSON" for item in export.get("download_button"))
    assert not any(item.label == "Export workbooks" for item in export.button)


def test_confirmed_cohorts_invalidate_on_setting_and_source_change(landing, monkeypatch):
    from reflection_engine.tests.test_reflection_execution_resume import _payload

    raw = json.dumps(_payload()).encode()
    upload = NS(name="same.json", getvalue=lambda: raw)
    monkeypatch.setattr(st, "file_uploader", lambda *a, key=None, **kw: None if key else upload)
    app = AppTest.from_file(str(PAGE)).run()
    app.checkbox(key="reflection_choose_thematic").uncheck().run()
    app.checkbox(key="reflection_choose_rules").check().run()

    def click(label):
        next(b for b in app.button if b.label == label).click().run()
        assert not app.error and not app.exception

    click("Preview cohorts")
    click("Save cohort design")
    assert not app.button(key="reflection_run_selected").disabled
    next(b for b in app.checkbox if b.label == "Contact before the decision").check().run()
    assert app.button(key="reflection_run_selected").disabled
    assert not any(b.label == "Save cohort design" for b in app.button)
    assert not any(b.label == "Save setup draft" for b in app.button)
    click("Preview cohorts")
    click("Save cohort design")
    design = app.session_state["_rule_setup_work"]["design"]
    assert design["selected"] == sorted(design["preview"]["cohorts"])
    # Separate analysis stays the default study design and keeps the arm-free declaration.
    assert app.segmented_control[0].value == "separate"
    assert not design["preview"]["study"]["type_groups"] and design["preview"]["study"]["layout"] == "none"
    assert not any(w.label == "Inspect a cohort" for w in app.selectbox)
    assert not any(w.label == "Cohorts to train or report" for w in app.multiselect)
    assert not any(w.label == "Experimental design and repeat evidence" for w in app.expander)
    assert not any(w.label == "Edit families" for w in app.get("popover"))
    before = app.session_state["_rule_setup_work"]["design"]["design_sha256"]
    restored = AppTest.from_file(str(PAGE)).run()
    restored.checkbox(key="reflection_choose_thematic").uncheck().run()
    restored.checkbox(key="reflection_choose_rules").check().run()
    assert restored.button(key="reflection_run_selected").disabled
    next(b for b in restored.button if b.label == "Reopen saved cohort design").click().run()
    assert not restored.exception and not restored.error
    assert restored.session_state["_rule_setup_work"]["design"]["design_sha256"] == before
    assert not restored.button(key="reflection_run_selected").disabled
    raw += b" "
    app.run()
    assert app.button(key="reflection_run_selected").disabled
    assert not any(b.label == "Save cohort design" for b in app.button)
    assert not (landing.store.base_dir / "rule_distillation").exists()


@pytest.mark.parametrize("legacy", [False, True], ids=["mixed-menu-v2", "original-v1"])
def test_frozen_menu_design_reopens_on_start_reflection(landing, monkeypatch, legacy):
    from copy import deepcopy
    from reflection_engine.Reflection_engine_main.analysis_launch import AnalysisLaunchAPI
    from reflection_engine.rule_distillation_system.cohorts import CONTROLS
    from reflection_engine.rule_distillation_system.cohort_design import freeze
    from reflection_engine.rule_distillation_system.contracts import digest
    from reflection_engine.rule_distillation_system.tests.toy import fixture

    source, _ = fixture()
    t = source["agents"][0]["decisions"][0]["tasks"][0]
    t["outcome_contract"] = deepcopy(t["outcome_contract"])
    t["outcome_contract"]["options"].append(dict(key="W", label="Wait"))
    raw = json.dumps(source).encode()
    filename = "two-menus.json"
    upload = NS(name=filename, getvalue=lambda: raw)
    monkeypatch.setattr(st, "file_uploader", lambda *a, key=None, **kw: None if key else upload)

    def open_setup():
        app = AppTest.from_file(str(PAGE)).run()
        app.checkbox(key="reflection_choose_thematic").uncheck().run()
        app.checkbox(key="reflection_choose_rules").check().run()
        return app

    app = open_setup()
    if legacy:
        # Original releases signed this exact draft shape and did not store controls.
        api = AnalysisLaunchAPI(landing.store.base_dir)
        draft = dict(families={"Citizen": "Citizen"}, arms={}, overrides="", layout="none", contact=False,
                     colour="Pool colours as a pre-choice input", random="Unspecified", repeats="", expected="")
        catalog = api.preview_rules(upload=raw, study={"type_groups": {"Citizen": "Residents"}}, controls=CONTROLS, version=1)
        design = freeze(catalog, list(catalog["cohorts"])[:1])
        assert len(catalog["cohorts"]) > len(design["selected"])
        api.store.save_cohort_draft(app.session_state["_rule_setup_source"], dict(
            draft, revision=digest(draft), selected=design["selected"], design=design))
    else:
        next(c for c in app.checkbox if c.label == "Offered choices").uncheck().run()
        for label in ("Preview cohorts", "Save cohort design"):
            next(b for b in app.button if b.label == label).click().run()
        design = app.session_state["_rule_setup_work"]["design"]
        assert len(design["selected"]) == 1
        assert len(design["preview"]["cohorts"][design["selected"][0]]["menus"]) == 2
    fresh = open_setup()
    next(b for b in fresh.button if b.label == "Reopen saved cohort design").click().run()
    assert not fresh.error and not fresh.exception
    assert fresh.session_state["_rule_setup_work"]["design"]["design_sha256"] == design["design_sha256"]
    assert not fresh.button(key="reflection_run_selected").disabled


def _walk(node):
    yield node
    for child in getattr(node, "children", {}).values():
        yield from _walk(child)


def _worlds_setup(monkeypatch):
    from reflection_engine.rule_distillation_system.tests.test_cohort_design import copies

    source, _ = copies()
    raw = json.dumps(source).encode()
    upload = NS(name="worlds.json", getvalue=lambda: raw)
    monkeypatch.setattr(st, "file_uploader", lambda *a, key=None, **kw: None if key else upload)

    def open_setup():
        app = AppTest.from_file(str(PAGE)).run()
        app.checkbox(key="reflection_choose_thematic").uncheck().run()
        app.checkbox(key="reflection_choose_rules").check().run()
        return app
    return open_setup


def _click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.error and not app.exception


def test_study_design_sits_between_source_and_grouping_and_builds_worlds(landing, monkeypatch):
    app = _worlds_setup(monkeypatch)()
    order, order_nodes = [], []
    for node in _walk(app.main):
        value = str(getattr(node, "value", "") or "")
        kind = getattr(node, "type", None)
        found = ("source" if kind == "html" and "rule-source" in node.proto.body else
                 "design" if kind == "markdown" and value.startswith("#### Study design") else
                 "grouping" if kind == "markdown" and value.startswith("#### Group observations by") else None)
        if found:
            order.append(found)
            order_nodes.append((found, node))
    assert order == ["source", "design", "grouping"], [(o, str(getattr(n, "value", ""))[:60]) for o, n in order_nodes]
    design = app.segmented_control[0]
    assert design.value == "separate" and not any(w.label == "Control world" for w in app.selectbox)
    design.set_value("worlds").run()
    assert not app.exception and not app.error
    assert app.selectbox(key=next(w.key for w in app.selectbox if w.label == "Control world")).value == "Citizen"
    names = {w.key.rsplit("_world_name_", 1)[1]: w.value for w in app.text_input if "_world_name_" in w.key}
    # Copies default to “Copy N”; the source group name stays visible as the include label.
    assert names == {"Citizen": "Citizen", "Citizen__copy__1": "Copy 1"}
    assert any(w.label.startswith("Citizen__copy__1 · ") for w in app.checkbox)
    # Non-agent senders are a fixed coding rule, not an operator toggle.
    assert not any("non-agent" in w.label for w in app.checkbox)
    assert any("24 citizens in all 2 worlds" in h.proto.body for h in app.get("html"))
    # Toggling back and forth keeps the world names the operator typed.
    name = next(w for w in app.text_input if w.key.endswith("_world_name_Citizen__copy__1"))
    name.set_value("Treatment").run()
    app.segmented_control[0].set_value("separate").run()
    app.segmented_control[0].set_value("worlds").run()
    assert next(w for w in app.text_input if w.key.endswith("_world_name_Citizen__copy__1")).value == "Treatment"
    # Duplicate names block the preview with the reason on the disabled button.
    next(w for w in app.text_input if w.key.endswith("_world_name_Citizen__copy__1")).set_value("Citizen").run()
    preview = next(b for b in app.button if b.label == "Preview cohorts")
    assert preview.disabled and "distinct" in preview.help


def test_parallel_worlds_preview_invalidation_and_reopen(landing, monkeypatch):
    open_setup = _worlds_setup(monkeypatch)
    app = open_setup()
    app.segmented_control[0].set_value("worlds").run()
    for t, name in (("Citizen", "Control"), ("Citizen__copy__1", "Treatment 1")):
        next(w for w in app.text_input if w.key.endswith("_world_name_" + t)).set_value(name).run()
    _click(app, "Preview cohorts")
    catalog = app.session_state["_rule_setup_work"]["catalog"]
    study = catalog["study"]
    assert study["layout"] == "within_person" and study["type_groups"] == {"Citizen__copy__1": "Citizen"}
    assert [a["arm"] for a in study["assignments"]][:1] == ["Control"]
    assert {a["arm"] for a in study["assignments"]} == {"Control", "Treatment 1"}
    menu = next(m for g in catalog["cohorts"].values() for m in g["menus"].values())
    assert [w["world"] for w in menu["worlds"]["worlds"]] == ["Control", "Treatment 1"]
    html = " ".join(h.proto.body for h in app.get("html"))
    assert "24 distinct citizens · 2 worlds · 48 answers" in html
    assert "Control" in html and "Treatment 1" in html and "24/24 reached · 24 answered" in html
    run = app.button(key="reflection_run_selected")
    assert run.disabled and "Save cohort design" in run.help
    _click(app, "Save cohort design")
    assert not app.button(key="reflection_run_selected").disabled
    assert not app.button(key="reflection_run_selected").help
    design = app.session_state["_rule_setup_work"]["design"]
    confirmed = next(h.proto.body for h in app.get("html") if "rule-confirmed" in h.proto.body)
    assert "rule-badge" in confirmed and design["design_sha256"][:8] in confirmed and design["frozen_at"] not in confirmed
    assert not any("Confirmed" in c.value for c in app.caption)
    saved = app.session_state["_rule_setup_work"]["design"]["design_sha256"]
    # Renaming a world clears the preview and the saved selection for this setup.
    next(w for w in app.text_input if w.key.endswith("_world_name_Citizen__copy__1")).set_value("Treatment 2").run()
    assert app.button(key="reflection_run_selected").disabled
    assert not any(b.label == "Save cohort design" for b in app.button)
    assert not any(b.label == "Reopen saved cohort design" for b in app.button)
    # Changing the control also invalidates.
    next(w for w in app.text_input if w.key.endswith("_world_name_Citizen__copy__1")).set_value("Treatment 1").run()
    assert any(b.label == "Reopen saved cohort design" for b in app.button)
    control = next(w for w in app.selectbox if w.label == "Control world")
    control.set_value("Citizen__copy__1").run()
    assert not any(b.label == "Reopen saved cohort design" for b in app.button)
    # A fresh session restores the builder from the saved study and reopens the same design.
    fresh = open_setup()
    assert fresh.segmented_control[0].value == "worlds"
    names = {w.key.rsplit("_world_name_", 1)[1]: w.value for w in fresh.text_input if "_world_name_" in w.key}
    assert names == {"Citizen": "Control", "Citizen__copy__1": "Treatment 1"}
    assert fresh.button(key="reflection_run_selected").disabled
    _click(fresh, "Reopen saved cohort design")
    assert fresh.session_state["_rule_setup_work"]["design"]["design_sha256"] == saved
    assert not fresh.button(key="reflection_run_selected").disabled
    # Switching the reopened setup to separate analysis drops the saved worlds design.
    fresh.segmented_control[0].set_value("separate").run()
    assert fresh.button(key="reflection_run_selected").disabled
    assert not any(b.label == "Reopen saved cohort design" for b in fresh.button)


def test_rebuild_uses_one_existing_action_and_no_technical_details(landing, tmp_path, monkeypatch):
    from concurrent.futures import Future
    from reflection_engine.Reflection_engine_main import embedding_recovery
    from reflection_engine.Reflection_engine_main.reflection_execution_store import ReflectionExecutionIncompatible
    record = execution("failed")
    record.payload.update(phase="consolidation", progress_context={"provider":"openrouter"},
                          failure_code="provider_request_invalid", failure_detail="provider_status=400;secret-text")
    path = tmp_path / "dataset_measurement/hierarchy/group/_semantic_embedding/stage/hash"
    path.mkdir(parents=True)
    (path / "batch-000001.npy").touch()
    landing.records = [ReflectionExecutionRecord("fixture", tmp_path, record.payload)]
    job = Future()
    monkeypatch.setattr(embedding_recovery, "preview_job_for", Mock(return_value=job))
    app = AppTest.from_file(str(PAGE)).run()
    assert not app.exception and not has_button(app, "continue_execution_fixture")
    expanders = len(app.expander)
    job.set_result(("opaque-plan",6890))
    app.run()
    assert not app.exception
    assert len(app.expander) == expanders
    assert len([b for b in app.button if b.label=="Continue reflection"]) == 1
    assert sum("6,890" in cap.value and "OpenAI" in cap.value for cap in app.caption)==1
    landing.api.continue_execution.side_effect = ReflectionExecutionIncompatible("secret-text /private/worker")
    app.button(key="continue_execution_fixture").click().run()
    landing.api.continue_execution.assert_called_once_with("fixture",expected_sequence=3,recovery_token="opaque-plan")
    assert not app.exception
    rendered = " ".join(item.value for item in [*app.caption,*app.markdown])
    assert all(word not in rendered for word in ("secret-text","/private/worker","opaque-plan","provider_status"))
