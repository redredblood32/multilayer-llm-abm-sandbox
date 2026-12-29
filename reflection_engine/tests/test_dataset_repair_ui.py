"""Exercise the saved-run card without running the rest of the Streamlit page."""
import ast
from pathlib import Path
from unittest.mock import MagicMock

from reflection_engine.Reflection_engine_main.reflection_continuation import assess_continuation, atomic_pause_counts
from reflection_engine.Reflection_engine_main.reflection_execution_store import (
    ReflectionExecutionRecord, ReflectionUnavailableExecutionRecord, ReflectionExecutionError)


def render_card(record, *, click=False):
    source = Path(__file__).resolve().parents[1] / "Reflection_engine_UI" / "reflection_landing.py"
    function = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "_execution_card")
    st = MagicMock()
    st.session_state = {}
    primary, delete = MagicMock(), MagicMock()
    st.columns.return_value = primary, delete
    primary.button.return_value = click
    delete.button.return_value = False
    api = MagicMock()
    env = {**globals(), "st": st, "headless_api": api, "_created_date_label": str,
           "_PHASE_LABELS": {}, "_remember_active_attempt": MagicMock()}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), env)
    env["_execution_card"](record, active_run_id=None)
    return st, primary, api


def test_card_uses_run_id_and_revision_with_evidence_counts():
    record = ReflectionExecutionRecord("original", Path("."), {
        "created_at_utc":"2026-11-07", "phase":"decomposition", "uploaded_file_name":"example",
        "status":"interrupted", "checkpoint_sequence":10, "failure_code":"atomic_response_invalid",
        "failure_detail":'{"counts":{"accepted_step_count":2543,"processed_step_count":2548}};provider_calls=0'})
    st, button, api = render_card(record, click=True)
    assert button.button.call_args.args == ("Continue reflection",)
    st.write.assert_called_once_with("2,543 of 2,548 evidence steps accepted · 5 need attention")
    api.continue_execution.assert_called_once_with("original", expected_sequence=10)
