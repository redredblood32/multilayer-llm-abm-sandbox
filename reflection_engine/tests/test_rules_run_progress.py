"""Decision-rule worker snapshots projected into the shared progress card."""

from pathlib import Path
import re

import pytest

from shared_ui.run_progress_panel import run_progress_view_html
from reflection_engine.Reflection_engine_UI.rules_run_progress import build_rules_progress_view
from reflection_engine.rule_distillation_system.headless_worker.runner import menu_label


def status(state="running", phase="analysing", done=12, menus=18, **extra):
    """A legacy fixed-control snapshot unless menu fields are given.

    `completed` and `total` in `extra` are the worker's within-menu operation counters."""
    return {"status": state, "progress": dict(phase=phase, cohorts_completed=done, cohorts_total=menus, **extra)}


def menu(state="running", phase="analysing", done=4, menus=18, **extra):
    """A v2 snapshot as the current worker writes it."""
    fields = dict(unit="menu card", menu_label="DP 3 · Early evacuation · Citizen__copy__5",
                  menu_status="eligible", fits_total=7, fits_completed=2, operation="load cohort")
    fields.update(extra)
    return status(state, phase, done, menus, **fields)


def html(snapshot):
    return run_progress_view_html(build_rules_progress_view(snapshot)[0])


@pytest.mark.parametrize("phase,expected", [
    ("preparing", "Preparing decision rules"),
    ("analysing", "Menu 5/18: DP 3 · Early evacuation · Citizen__copy__5"),
    ("finalizing", "Checking findings across menus"),
    ("publishing", "Saving decision rules"),
])
def test_running_menu_phases(phase, expected):
    view, signature = build_rules_progress_view(menu(phase=phase))
    assert view.state == "running"
    assert view.major_key == phase
    assert expected in run_progress_view_html(view)
    repeated, _ = build_rules_progress_view(menu(phase=phase), signature)
    assert repeated.transition == "steady"


@pytest.mark.parametrize("phase", ["finalizing", "publishing"])
def test_after_fitting_reports_fitted_and_too_few_per_choice(phase):
    assert "7 menus fitted · 11 too few per choice" in html(menu(phase=phase, done=18))


@pytest.mark.parametrize("operation,completed,total,expected", [
    ("fit P", 0, 1, "Fitting models"),
    ("P shuffles", 240, 1000, "Permutation test 240/1,000"),
    ("fixed-score bootstrap", 50, 200, "Bootstrap interval 50/200"),
    ("activation bootstrap", 0, 0, "Bootstrap interval"),
    ("something new", 3, 9, "Menu 5/18: DP 3 · Early evacuation · Citizen__copy__5"),
])
def test_operations_are_translated(operation, completed, total, expected):
    text = html(menu(operation=operation, completed=completed, total=total))
    assert expected in text
    assert operation not in text


def test_unknown_operation_shows_position_alone():
    text = html(menu(operation="something new", completed=3, total=9))
    assert "something new" not in text and "3/9" not in text


@pytest.mark.parametrize("fit_status,expected", [("counts only", "Too few per choice"), ("unavailable", "Not fitted")])
def test_unfitted_menus_say_so(fit_status, expected):
    text = html(menu(menu_status=fit_status, operation="P shuffles", completed=5, total=10))
    assert f"Menu 5/18: DP 3 · Early evacuation · Citizen__copy__5 · {expected}" in text
    assert "Permutation test" not in text


def test_missing_new_fields_fall_back_to_position():
    view, _ = build_rules_progress_view(status(done=3, unit="menu card"))
    assert view.detail == "Menu 4/18"
    done, _ = build_rules_progress_view(status(done=18, unit="menu card"))
    assert done.detail == "18 menus checked"
    assert done.active_minor_key == "analysing.finish"
    assert done.completed_minor_keys == ("analysing.groups",)


def test_legacy_jobs_keep_decision_group_wording():
    text = html(status(done=12))
    assert "Decision group 13/18" in text and "Fit decision groups" in text
    assert "menu" not in text.lower()
    assert "decision groups" in html(status(phase="finalizing", done=18)).lower()
    assert "menu" not in html(status(phase="finalizing", done=18)).lower()
    completed = html(status(state="completed", phase="publishing", done=18))
    assert "18 decision groups checked. Open decision rules to review them." in completed


def test_starting_and_missing_progress():
    starting, _ = build_rules_progress_view({"status": "starting", "progress": {}})
    assert starting.active_minor_key == "preparing.check"
    assert "Prepare cohorts" in [step.label for step in starting.minor_steps]
    missing, _ = build_rules_progress_view({"status": "running", "progress": {}})
    assert missing.detail == ""


@pytest.mark.parametrize("state,view_state,label,description", [
    ("completed", "success", "Decision rules ready",
     "7 menus fitted · 11 too few per choice. Open decision rules to review them."),
    ("failed", "error", "Decision rules stopped", "Saved progress is kept. Resume rule generation to continue."),
    ("interrupted", "error", "Decision rules paused", "Saved progress is kept. Resume rule generation to continue."),
    ("orphaned", "error", "Decision rules stopped", "This saved job is no longer available. Start a new analysis."),
    ("cancelled", "cancelled", "Decision rules cancelled", "Nothing was published. Resume rule generation to continue."),
])
def test_terminal_worker_states(state, view_state, label, description):
    view, _ = build_rules_progress_view(menu(state=state, phase="publishing", done=18))
    assert view.state == view_state
    assert view.major_label == label
    assert view.major_description == description


def test_cancelling_names_the_unit():
    view, _ = build_rules_progress_view(menu(state="cancelling"))
    assert view.state == "running"
    assert view.detail == "Stopping after the current menu."


def test_singular_counts():
    assert "1 menu fitted · 0 too few per choice" in html(menu(phase="publishing", done=1, menus=1, fits_total=1))


def test_progress_is_escaped_and_not_carried_across_attempts():
    first, _ = build_rules_progress_view(menu(done=12))
    resumed, _ = build_rules_progress_view(menu(done=0))
    assert "Menu 13/18" in run_progress_view_html(first)
    assert "Menu 1/18" in run_progress_view_html(resumed)
    hostile = html(menu(menu_label="<script>alert(1)</script>"))
    assert "<script>" not in hostile and "&lt;script&gt;" in hostile
    malformed = html(status(done="<script>", menus=18))
    assert "<script>" not in malformed


def test_card_source_uses_one_vocabulary():
    source = Path(__file__).parents[1].joinpath("Reflection_engine_UI", "rules_run_progress.py").read_text()
    strings = " ".join(re.findall(r'"([^"]*)"', source))
    for retired in ("menu cards", "analyzed", "Analyzing", "Finalizing", "Decision-rule analysis"):
        assert retired not in strings


def test_menu_label_from_decision_metadata():
    single = dict(decision_point=3, title="Early evacuation", agent_type="Citizen",
                  enabled_values=dict(agent_type="Citizen", abm_colour="red", contacted_before_decision=True))
    assert menu_label(single) == "DP 3 · Early evacuation · Citizen · red · Contacted"
    pooled = dict(decision_points=[1, 2], decision_point=None, tasks=["Choose a plan", "Daily plan"],
                  title="Choose a plan / Daily plan", agent_type="Citizen__copy__5")
    assert menu_label(pooled) == "DPs 1, 2 · Choose a plan · Citizen__copy__5"
    assert menu_label(dict(item_id="A1", agent_type="Citizen")) == "A1 · Citizen"


def test_cohort_preview_uses_the_same_vocabulary():
    """The preview label changes while the stored fit.status remains "counts only"."""
    from reflection_engine.Reflection_engine_UI import rule_cohort_setup as setup

    menu = {"fit": {"status": "counts only", "reason": "Fewer than two choices have 5 completed answers each"}}
    assert ">Too few per choice</span>" in setup._status(menu)
    assert "Counts only" not in setup._status(menu)
    assert setup._FILTERS["counts"] == "Too few per choice"
    assert ">Eligible</span>" in setup._status({"fit": {"status": "eligible", "reason": None}})
    assert menu["fit"]["status"] == "counts only"
