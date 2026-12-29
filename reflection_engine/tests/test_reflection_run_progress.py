from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from shared_ui.run_progress_panel import run_progress_view_html

from reflection_engine.Reflection_engine_UI import run_progress as progress
from reflection_engine.Reflection_engine_UI import state
from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import (
    build_fixture,
)
from reflection_engine.Reflection_engine_main.reflection_pipeline import (
    run_reflection_pipeline,
)
from reflection_engine.Reflection_engine_main.reflection_failure import (
    failure_ui_copy,
)
from reflection_engine.tests.test_reflection_async_pipeline import _atom, _highlevel


REPO_ROOT = Path(__file__).resolve().parents[2]
LANDING_PAGE = (
    REPO_ROOT
    / "reflection_engine"
    / "Reflection_engine_UI"
    / "reflection_landing.py"
)
LLM_PANEL = (
    REPO_ROOT
    / "reflection_engine"
    / "Reflection_engine_main"
    / "llm"
    / "llm_config_panel_reflection.py"
)
PROGRESS_ADAPTER = (
    REPO_ROOT
    / "reflection_engine"
    / "Reflection_engine_UI"
    / "run_progress.py"
)


def _context() -> dict:
    return progress.build_context(
        file_name="fixture.json",
        answer_count=12,
        cohort_count=4,
        agent_type_count=4,
        provider="openrouter",
        model="fixture-model",
    )


def test_reducer_accepts_zero_first_event_for_new_step() -> None:
    context = _context()
    snapshot = progress.initial_snapshot(context)
    snapshot = progress.reduce_pipeline_event(
        snapshot,
        context,
        {"phase": "profiles", "step": "decompose", "completed": 12, "total": 12},
    )
    snapshot = progress.reduce_pipeline_event(
        snapshot,
        context,
        {"phase": "profiles", "step": "consolidate", "completed": 0, "total": 3},
    )
    assert snapshot["active_minor_key"] == "profiles.consolidate"
    assert "profiles.decompose" in snapshot["completed_minor_keys"]
    assert snapshot["detail"] == "0/3 related themes grouped"
    assert snapshot["event_counts"]["profiles.consolidate"] == {
        "completed": 0,
        "total": 3,
    }


def test_durable_consolidation_phase_restores_waiting_snapshot_to_grouping() -> None:
    resumed = progress.resume_snapshot(
        {
            "major_key": "error",
            "active_minor_key": None,
            "completed_minor_keys": ["profiles.decompose"],
            "state": "error",
        },
        durable_phase="consolidation",
    )
    assert resumed["major_key"] == "profiles"
    assert resumed["active_minor_key"] == "profiles.consolidate"


def test_structured_consolidation_failure_uses_shared_waiting_copy() -> None:
    label, description = failure_ui_copy("consolidation_response_invalid")
    assert label == "Theme grouping paused"
    assert "Continue" in description


def test_progress_events_advance_monotonically() -> None:
    context = _context()
    snapshot = progress.initial_snapshot(context)
    assert snapshot["active_minor_key"] == "preparing.validate"

    snapshot = progress.reduce_pipeline_event(
        snapshot,
        context,
        {"phase": "preparing", "step": "observations", "completed": 6, "total": 12},
    )
    assert snapshot["detail"] == "6/12 responses prepared"

    stale = progress.reduce_pipeline_event(
        snapshot,
        context,
        {"phase": "preparing", "step": "observations", "completed": 5, "total": 12},
    )
    assert stale == snapshot
    with pytest.raises(progress.ReflectionRunProgressEventError, match="Unsupported"):
        progress.reduce_pipeline_event(
            snapshot,
            context,
            {"phase": "unknown", "step": "unknown", "completed": 9, "total": 9},
        )

    snapshot = progress.reduce_pipeline_event(
        snapshot,
        context,
        {"phase": "profiles", "step": "decompose", "completed": 12, "total": 12},
    )
    assert snapshot["active_minor_key"] == "profiles.decompose"
    snapshot = progress.reduce_pipeline_event(
        snapshot,
        context,
        {"phase": "profiles", "step": "consolidate", "completed": 4, "total": 4},
    )
    snapshot = progress.reduce_pipeline_event(
        snapshot,
        context,
        {"phase": "profiles", "step": "catalogues", "completed": 4, "total": 4},
    )
    assert snapshot["major_key"] == "profiles"
    assert snapshot["active_minor_key"] == "profiles.catalogues"
    assert progress.reduce_pipeline_event(
        snapshot, context, {"phase": "profiles", "step": "decompose", "completed": 12, "total": 12}
    ) == snapshot

    completed = progress.advance_snapshot(
        snapshot,
        major_key="profiles",
        active_minor_key=None,
        complete_major=True,
    )
    assert progress.reduce_pipeline_event(
        completed,
        context,
        {"phase": "profiles", "step": "catalogues", "completed": 4, "total": 4},
    ) == completed


def test_terminal_view_persists_without_replaying_transition() -> None:
    terminal = progress.terminal_snapshot(
        progress.initial_snapshot(_context()),
        state="success",
        label="Reflection run complete",
        description="Saved to run history.",
    )
    first, ui_state = progress.build_view(terminal, {})
    rerun, _ = progress.build_view(terminal, ui_state)
    assert first is not None and first.transition == "enter"
    assert rerun is not None and rerun.transition == "steady"

    cancelled = progress.terminal_snapshot(
        progress.initial_snapshot(_context()),
        state="cancelled",
        label="Reflection cancelled",
        description="No result was saved.",
    )
    cancelled_view, _ = progress.build_view(cancelled, {})
    assert cancelled_view is not None and cancelled_view.state == "cancelled"


def test_progress_state_resets_without_clearing_unrelated_state(monkeypatch) -> None:
    session_state = {
        "reflection_run_progress_context": {"file_name": "old.json"},
        "reflection_run_progress_snapshot": {"state": "success"},
        "reflection_run_progress_ui_state": {"state": "success"},
        "reflection_run_progress_input_signature": "old-signature",
        "selected_agent_id": "agent-7",
    }
    monkeypatch.setattr(state, "st", SimpleNamespace(session_state=session_state))

    state.clear_reflection_progress()

    assert session_state["reflection_run_progress_context"] == {}
    assert session_state["reflection_run_progress_snapshot"] == {}
    assert session_state["reflection_run_progress_ui_state"] == {}
    assert session_state["reflection_run_progress_input_signature"] is None
    assert session_state["selected_agent_id"] == "agent-7"


def test_dynamic_progress_detail_is_escaped_by_shared_renderer() -> None:
    snapshot = progress.initial_snapshot(_context())
    snapshot["detail"] = "<script>alert('unsafe')</script>"
    view, _ = progress.build_view(snapshot, {})
    assert view is not None
    html = run_progress_view_html(view)
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_detail_throttle_never_delays_semantic_change(monkeypatch) -> None:
    context = _context()
    session_state = {
        "reflection_run_progress_snapshot": progress.initial_snapshot(context),
        "reflection_run_progress_ui_state": {},
    }
    monkeypatch.setattr(progress, "st", SimpleNamespace(session_state=session_state))
    renderer = mock.Mock()
    monkeypatch.setattr(progress, "render_run_progress", renderer)
    ticks = iter((10.0, 10.1, 10.11, 10.12, 10.13))
    monkeypatch.setattr(progress.time, "monotonic", lambda: next(ticks))
    progress.set_host(object())
    progress.reset_render_tracking()

    progress.refresh(force=True)
    session_state["reflection_run_progress_snapshot"]["detail"] = "Changed detail"
    progress.refresh()
    assert renderer.call_count == 1

    session_state["reflection_run_progress_snapshot"] = progress.advance_snapshot(
        session_state["reflection_run_progress_snapshot"],
        major_key="preparing",
        active_minor_key="preparing.agent_types",
    )
    progress.refresh()
    assert renderer.call_count == 2

    session_state["reflection_run_progress_snapshot"] = progress.reduce_pipeline_event(
        session_state["reflection_run_progress_snapshot"],
        context,
        {
            "phase": "preparing",
            "step": "agent_types",
            "completed": 2,
            "total": 4,
        },
    )
    progress.refresh()
    assert renderer.call_count == 2

    session_state["reflection_run_progress_snapshot"] = progress.reduce_pipeline_event(
        session_state["reflection_run_progress_snapshot"],
        context,
        {
            "phase": "preparing",
            "step": "agent_types",
            "completed": 4,
            "total": 4,
        },
    )
    progress.refresh()
    assert renderer.call_count == 3


def test_progress_render_failure_does_not_escape_callback(monkeypatch) -> None:
    session_state = {
        "reflection_run_progress_snapshot": progress.initial_snapshot(_context()),
        "reflection_run_progress_context": _context(),
    }
    monkeypatch.setattr(progress, "st", SimpleNamespace(session_state=session_state))
    monkeypatch.setattr(
        progress,
        "reduce_pipeline_event",
        mock.Mock(side_effect=RuntimeError("renderer unavailable")),
    )
    errors: list[Exception] = []

    progress.apply_event_best_effort(
        {"phase": "profiles", "step": "decompose", "completed": 1, "total": 12},
        on_error=errors.append,
    )

    assert len(errors) == 1
    assert str(errors[0]) == "renderer unavailable"


def test_synchronous_pipeline_emits_the_shared_semantic_phases() -> None:
    events: list[dict] = []
    tables = run_reflection_pipeline(
        build_fixture("smoke"),
        llm_options={
            "atomic_labeler": _atom,
            "highlevel_consolidator": _highlevel,
            "run_clustering": False,
        },
        progress_callback=events.append,
    )
    assert tables["response_table"]
    assert [event["phase"] for event in events] == [
        "atomic",
        "high_level",
        "vectors",
        "clustering",
        "complete",
    ]


def test_reflection_ui_policy_uses_badges_and_no_threaded_progress() -> None:
    landing = LANDING_PAGE.read_text(encoding="utf-8")
    llm_panel = LLM_PANEL.read_text(encoding="utf-8")
    adapter = PROGRESS_ADAPTER.read_text(encoding="utf-8")

    for legacy_call in (
        "st.info(",
        "st.warning(",
        "st.success(",
        "st.error(",
        "st.exception(",
        "st.spinner(",
        "st.progress(",
    ):
        assert legacy_call not in landing
        assert legacy_call not in llm_panel
    assert "st.badge(" in landing
    assert "st.badge(" in llm_panel
    assert "st.json(st.session_state[STATE_KEYS[\"locked\"]])" not in llm_panel
    assert "render_comparability_configuration" not in landing
    assert 'label="Open dashboard"' in landing
    assert "Technical details" not in landing

    for forbidden in (
        "import threading",
        "ThreadPoolExecutor",
        "asyncio.to_thread",
        "time.sleep(",
    ):
        assert forbidden not in landing
        assert forbidden not in adapter


def test_live_worker_card_displays_committed_counts_for_older_worker():
    from reflection_engine.Reflection_engine_main.reflection_progress import live_worker_snapshot
    event = {"phase":"profiles","step":"decompose","completed":1,"total":487,"detail":"Response themes extracted"}
    context = {"agent_type_count":3}
    snapshot = progress.reduce_pipeline_event(None, context, event)
    updated = progress.reduce_pipeline_event(snapshot, context, {**event, "completed":2})
    assert updated["event_counts"]["profiles.decompose"]["completed"] == 2
    counts = {"decomposition_completed":130, "decomposition_total":487}
    assert live_worker_snapshot(snapshot, counts, context)["detail"] == "130/487 responses analysed"
    counts["decomposition_completed"] = 487
    display = live_worker_snapshot(snapshot, counts, context)
    assert display["active_minor_key"] == "profiles.consolidate"
    assert display["detail"] == "0/3 agent types grouped"
