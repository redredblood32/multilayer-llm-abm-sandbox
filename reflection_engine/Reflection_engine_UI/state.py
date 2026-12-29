import streamlit as st

from reflection_engine.Reflection_engine_UI.components.measurement_view import (
    ActiveReflectionView,
)


DEFAULT_STATE = {
    "run_created_at_utc": None,
    "run_dir": None,
    "reflection_uploaded": False,
    "reflection_status": "not_started",
    "reflection_error": None,
    "reflection_run_progress_context": {},
    "reflection_run_progress_snapshot": {},
    "reflection_run_progress_ui_state": {},
    "reflection_run_progress_input_signature": None,
    "reflection_run_progress_run_id": None,
    "active_reflection_view": None,
    "reflection_dataset_record": None,
    "reflection_dataset_report_record": None,
    "reflection_report_scope_identity": None,
    "reflection_report_selected_type_id": None,
    "reflection_indexed_statistical_results": {},
    "uploaded_file_name": None,
    "uploaded_file_hash": None,
    "reflection_output_launch": None,
    "reflection_output_run": None,
    "selected_run": None,
    "selected_draft_run_id": None,
    "measurement": None,
    "measurement_draft": None,
    "agent_type_states": {},
    "cohort_builder_edits": {},
    "reflection_agent_type_selection": None,
    "cohort_builder_last_type": None,
    "pending_cohort_reset_run_id": None,
    "pending_cohort_redesign_run_id": None,
    "clustering_review_progress_context": {},
    "clustering_review_progress_snapshot": {},
    "clustering_review_progress_ui_state": {},
    "pending_delete_run_id": None,
    "pending_delete_execution_run_id": None,
    "deleted_run_notice": None,
    "observed_active_reflection_run_id": None,
    "regression_measurement_key": None,
    "regression_pending_agent_type": None,
    "regression_pending_action_space": None,
    "regression_pending_models": [],
    "regression_workspace": {},
    "regression_results": {},
    "regression_errors": {},
    "regression_input_signatures": {},
    "regression_progress_contexts": {},
    "regression_progress_snapshots": {},
    "regression_progress_ui_states": {},
    "report_result": None,
    "report_status": "not_started",
    "report_error": None,
    "report_run_progress_context": {},
    "report_run_progress_snapshot": {},
    "report_run_progress_ui_state": {},
    "report_run_progress_input_signature": None,
}

RESET_KEYS = tuple(DEFAULT_STATE)


def _fresh(value):
    return value.copy() if isinstance(value, (dict, list)) else value


def init_state():
    for key, value in DEFAULT_STATE.items():
        st.session_state.setdefault(key, _fresh(value))


def available_regressions(run_id):
    fits = dict(st.session_state.get("_reflection_saved_fits", {}).get(run_id, {}))
    dataset = st.session_state.get("reflection_dataset_record")
    owner = st.session_state.get("selected_run") or st.session_state.get("selected_draft_run_id") or getattr(dataset, "run_id", None)
    if run_id and owner == run_id:
        fits.update(st.session_state.get("reflection_indexed_statistical_results") or {})
        fits.update(st.session_state.get("regression_results") or {})
    return fits


def reset_reflection_state():
    run_id = st.session_state.get("selected_run") or st.session_state.get("selected_draft_run_id")
    if run_id and (st.session_state.get("regression_results") or st.session_state.get("reflection_indexed_statistical_results")):
        st.session_state.setdefault("_reflection_saved_fits", {})[run_id] = available_regressions(run_id)
    st.session_state.pop("_reflection_active_saved_session", None)
    for key in RESET_KEYS:
        st.session_state[key] = _fresh(DEFAULT_STATE[key])


def clear_reflection_progress():
    for key in (
        "reflection_run_progress_context",
        "reflection_run_progress_snapshot",
        "reflection_run_progress_ui_state",
        "reflection_run_progress_input_signature",
        "reflection_run_progress_run_id",
    ):
        st.session_state[key] = _fresh(DEFAULT_STATE[key])


def clear_report_progress(*, clear_result=False):
    """Reset report progress, optionally discarding a result from stale inputs."""

    for key in (
        "report_run_progress_context",
        "report_run_progress_snapshot",
        "report_run_progress_ui_state",
        "report_run_progress_input_signature",
    ):
        st.session_state[key] = _fresh(DEFAULT_STATE[key])
    if clear_result:
        for key in ("report_result", "report_status", "report_error"):
            st.session_state[key] = _fresh(DEFAULT_STATE[key])


def clear_regression_state(*, clear_workspace: bool = True) -> None:
    """Discard session-only regression state without touching Reflection data."""

    keys = (
        "regression_results",
        "regression_errors",
        "regression_input_signatures",
        "regression_progress_contexts",
        "regression_progress_snapshots",
        "regression_progress_ui_states",
    )
    if clear_workspace:
        keys = (
            "regression_pending_agent_type",
            "regression_pending_action_space",
            "regression_pending_models",
            "regression_workspace",
            *keys,
        )
    for key in keys:
        st.session_state[key] = _fresh(DEFAULT_STATE[key])


def set_reflection_result(
    result,
    measurement,
    run_id,
    file_name,
    file_hash,
    *,
    created_at_utc=None,
    run_dir=None,
    prepared_view=None,
):
    active_view = prepared_view or ActiveReflectionView.build(result, measurement)
    st.session_state.update(
        reflection_uploaded=True,
        reflection_status="finished",
        reflection_error=None,
        active_reflection_view=active_view,
        selected_run=run_id,
        selected_draft_run_id=None,
        uploaded_file_name=file_name,
        uploaded_file_hash=file_hash,
        run_created_at_utc=created_at_utc,
        run_dir=str(run_dir) if run_dir else None,
    )


def _invalidate_saved_record(record):
    from types import SimpleNamespace
    from reflection_engine.Reflection_engine_UI.saved_sessions import invalidate_saved_session

    invalidate_saved_session(SimpleNamespace(base_dir=record.run_dir.parent), record.run_id)


def load_reflection_run(record, *, prepared_view=None, _from_saved_session=False):
    # Finish fallible preparation before clearing the current valid selection.
    active_view = prepared_view or ActiveReflectionView.build(record.result, record.measurement)
    if not _from_saved_session:
        _invalidate_saved_record(record)
    reset_reflection_state()
    set_reflection_result(
        record.result,
        record.measurement,
        record.run_id,
        record.uploaded_file_name,
        record.uploaded_file_hash,
        created_at_utc=record.created_at_utc,
        run_dir=record.run_dir,
        prepared_view=active_view,
    )
    st.session_state.update(
        agent_type_states=(
            {
                type_id: {
                    "status": "applied",
                    "configuration": result.get("configuration"),
                    "cohort_result": result,
                }
                for type_id, result in (
                    record.cohort_results
                ).items()
            }
        ),
    )


def set_reflection_draft(record, *, _from_saved_session=False):
    """Expose one resumable canonical measurement draft."""
    if not _from_saved_session:
        _invalidate_saved_record(record)
    st.session_state.update(
        reflection_uploaded=False,
        reflection_status=record.status,
        reflection_error=None,
        selected_run=None,
        selected_draft_run_id=record.run_id,
        measurement=record.measurement,
        measurement_draft=record,
        active_reflection_view=None,
        agent_type_states=record.agent_type_states,
        cohort_builder_edits={},
        uploaded_file_name=record.uploaded_file_name,
        uploaded_file_hash=record.uploaded_file_hash,
        run_created_at_utc=record.created_at_utc,
        run_dir=str(record.run_dir),
    )


def load_reflection_draft(record, *, _from_saved_session=False):
    reset_reflection_state()
    set_reflection_draft(record, _from_saved_session=_from_saved_session)

def set_reflection_failed(error):
    st.session_state.pop("_reflection_active_saved_session", None)
    st.session_state.update(
        reflection_uploaded=False,
        reflection_status="failed",
        reflection_error=str(error),
        active_reflection_view=None,
        selected_run=None,
        selected_draft_run_id=None,
        measurement=None,
        measurement_draft=None,
    )


def has_reflection_result() -> bool:
    return bool(
        st.session_state.get("reflection_uploaded")
        and isinstance(
            st.session_state.get("active_reflection_view"),
            ActiveReflectionView,
        )
    )
