from __future__ import annotations

from pathlib import Path

import pytest


from reflection_engine.Reflection_engine_UI import run_progress
from shared_ui.run_progress_panel import run_progress_view_html


REPO_ROOT = Path(__file__).resolve().parents[2]
LANDING = REPO_ROOT / "reflection_engine" / "Reflection_engine_UI" / "reflection_landing.py"
def _context() -> dict:
    return run_progress.build_context(
        file_name="capture.json",
        answer_count=100,
        cohort_count=1,
        agent_type_count=1,
        provider="openrouter",
        model="test",
    )


def test_measurement_progress_uses_v3_tasks_and_is_monotonic() -> None:
    context = _context()
    snapshot = run_progress.initial_snapshot(context)
    events = [
        {"phase": "preparing", "step": "agent_types", "completed": 1, "total": 1},
        {"phase": "preparing", "step": "observations", "completed": 100, "total": 100},
        {"phase": "profiles", "step": "decompose", "completed": 100, "total": 100},
        {"phase": "profiles", "step": "consolidate", "completed": 1, "total": 1},
        {"phase": "profiles", "step": "freeze", "completed": 100, "total": 100},
        {"phase": "profiles", "step": "catalogues", "completed": 1, "total": 1},
    ]
    for event in events:
        snapshot = run_progress.reduce_pipeline_event(snapshot, context, event)
    assert snapshot["major_key"] == "profiles"
    assert snapshot["active_minor_key"] == "profiles.catalogues"
    stale = run_progress.reduce_pipeline_event(
        snapshot,
        context,
        {"phase": "profiles", "step": "decompose", "completed": 20, "total": 100},
    )
    assert stale == snapshot
    view, state = run_progress.build_view(snapshot, {})
    assert view is not None
    assert view.major_label == "Analysing responses"
    assert "Build numerical vectors" not in run_progress_view_html(view)
    repeated, _ = run_progress.build_view(snapshot, state)
    assert repeated is not None and repeated.transition == "steady"


def test_active_pages_remove_premeasurement_and_topology_controls() -> None:
    landing = LANDING.read_text(encoding="utf-8")
    assert "render_comparability_configuration" not in landing
    assert "comparability_control_" not in landing
    assert "Open dashboard" in landing
    for removed in (
        "Generate deterministic SOM",
        "U-Matrix",
        "Component plane",
        "Ward hierarchy",
        "minimum group",
        "st.progress(",
    ):
        assert removed not in landing
