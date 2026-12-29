"""Selected-survey deletion controls using the app's standard small dialog."""
import streamlit as st
from .api import delete_survey, survey_deletion_status, resume_survey_deletions


def clear_survey_session(session, sim_id):
    """Remove only this survey's state; composer and Completed run stay intact."""
    for key in list(session):
        if not isinstance(key, str) or not key.startswith("survey_"):
            continue
        scoped = sim_id in key.split(":") or key == f"survey_live_cards_{sim_id}"
        selected = key.startswith(("survey_selected_sim:", "survey_pending_sim:")) and session.get(key) == sim_id
        if scoped or selected:
            session.pop(key, None)


def render_deletion_feedback(project_store, project_id):
    try:
        errors = resume_survey_deletions(project_store, project_id)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        errors = [f"Survey deletion cleanup is unavailable: {exc}"]
    for error in errors:
        st.error(error)
    notice = st.session_state.pop(f"survey_deleted_notice:{project_id}", None)
    if notice:
        clear_survey_session(st.session_state, notice["sim_id"])
        st.toast(notice["message"], icon=":material/delete:")


@st.dialog("Delete survey?", width="small")
def _delete_dialog(project_store, project_id, sim_id, attempt_id, status, agents, questions):
    st.caption("Selected survey")
    st.code(sim_id, language=None)
    summary = f"{status.capitalize()} · {agents} {'agent' if agents == 1 else 'agents'}"
    if questions is not None:
        summary += f" · {questions} {'question' if questions == 1 else 'questions'}"
    st.caption(summary)
    st.warning("This permanently deletes this survey and all its attempts, answers, and logs. This cannot be undone.")
    cancel_col, delete_col = st.columns(2)
    if cancel_col.button("Cancel", key=f"survey_delete_cancel:{sim_id}", width="stretch"):
        st.rerun()
    if delete_col.button("Delete survey", key=f"survey_delete_confirm:{sim_id}", type="primary", width="stretch"):
        try:
            delete_survey(project_store, project_id, sim_id, attempt_id)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            st.error(f"Could not finish deleting this survey: {exc}")
            return
        # Process widget cleanup at the start of the next full render.
        st.session_state[f"survey_deleted_notice:{project_id}"] = {
            "sim_id": sim_id, "message": f"Deleted survey {sim_id}."}
        st.rerun()


def render_delete_survey(project_store, project_id, sim_id, view):
    eligibility = survey_deletion_status(project_store, project_id, sim_id)
    if st.button("Delete survey", icon=":material/delete:", type="secondary", width="content",
                 key=f"survey_delete:{sim_id}", disabled=not eligibility["allowed"],
                 help=eligibility["reason"] or "Permanently delete the selected survey and its saved data."):
        questions = (view.get("plan") or {}).get("questions")
        if questions is None:
            questions = view["request"]["survey"].get("questions")
        _delete_dialog(project_store, project_id, sim_id, view["state"]["attempt_id"],
                       view["state"]["status"], view["total"], len(questions) if questions is not None else None)
