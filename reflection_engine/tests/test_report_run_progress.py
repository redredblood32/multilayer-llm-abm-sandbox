from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from shared_ui.run_progress_panel import run_progress_view_html

from reflection_engine.Reflection_engine_UI import state


REPO_ROOT = Path(__file__).resolve().parents[2]
UI_ROOT = REPO_ROOT / "reflection_engine" / "Reflection_engine_UI"
SURFACES = (
    UI_ROOT / "reflection_landing.py",
    UI_ROOT / "pages" / "reflection_dashboard.py",
    UI_ROOT / "pages" / "3_report.py",
    REPO_ROOT
    / "reflection_engine"
    / "Reflection_engine_main"
    / "llm"
    / "llm_config_panel_reflection.py",
)


def test_report_progress_state_resets_without_unrelated_state(monkeypatch) -> None:
    session_state = {
        "report_result": {"rendered_markdown": "old"},
        "report_status": "finished",
        "report_error": "old error",
        "report_run_progress_context": {"run_id": "old"},
        "report_run_progress_snapshot": {"state": "success"},
        "report_run_progress_ui_state": {"state": "success"},
        "report_run_progress_input_signature": "old-signature",
        "selected_agent_id": "agent-7",
    }
    monkeypatch.setattr(state, "st", SimpleNamespace(session_state=session_state))

    state.clear_report_progress(clear_result=True)

    assert session_state["report_result"] is None
    assert session_state["report_status"] == "not_started"
    assert session_state["report_error"] is None
    assert session_state["report_run_progress_context"] == {}
    assert session_state["report_run_progress_snapshot"] == {}
    assert session_state["report_run_progress_ui_state"] == {}
    assert session_state["report_run_progress_input_signature"] is None
    assert session_state["selected_agent_id"] == "agent-7"


def test_all_reflection_pages_use_badges_without_legacy_status_ui() -> None:
    legacy_calls = (
        "st.info(",
        "st.warning(",
        "st.success(",
        "st.error(",
        "st.exception(",
        "st.spinner(",
        "st.progress(",
    )
    for path in SURFACES:
        source = path.read_text(encoding="utf-8")
        for legacy_call in legacy_calls:
            assert legacy_call not in source, f"{legacy_call} remains in {path}"

    report = SURFACES[2].read_text(encoding="utf-8")
    assert "FinalReportAgent" not in report
    assert "render_run_progress" in report
    assert '"Export"' in report
    assert '"Export workbooks"' in report
    assert "export_reflection_results" in report
    assert "get_locked_reflection_llm_configuration" not in report
    assert "report_input_signature" not in report


def test_progress_adapters_have_no_threading_waits_or_io() -> None:
    adapters = (
        UI_ROOT / "run_progress.py",
        UI_ROOT / "export_run_progress.py",
    )
    forbidden = (
        "import threading",
        "ThreadPoolExecutor",
        "ProcessPoolExecutor",
        "asyncio.to_thread",
        "time.sleep(",
        ".read_text(",
        ".write_text(",
        "open(",
    )
    for path in adapters:
        source = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in source, f"{token} found in {path}"
