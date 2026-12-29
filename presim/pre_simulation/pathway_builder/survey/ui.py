"""Streamlit reads committed survey state and submits immutable commands."""
from uuid import uuid4
import time
import json

import pandas as pd
import streamlit as st

from pre_simulation.shared.run_progress_panel import run_progress_view_html
from pre_simulation.shared.contracts.profile_variable_contract import project_profile_values
from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint
from shared_ui.survey_progress_grid import render_survey_progress_grid
from .live_view import merge_preview, progress_signature, retry_pending
from .api import (active_survey, list_surveys, read_survey_progress, read_survey_answer, read_survey_question_results, survey_reader, prepare_survey, approve_survey,
                  cancel_survey, retry_survey, retry_survey_agent, get_store, reconcile_survey, read_survey_response_previews)
from .questions import ingest_survey
from .harness.profile_only import PATHWAY, PROFILE_ONLY, TYPE_LABELS, base_id, variant_of
from .results import question_results
from .read_model import cursor, graph_interactions, graph_profile, table_rows
from .progress import compact_agent_view, planning_progress_view, accepts_progress
from .store import TERMINAL, IDLE
from .template import template_bytes
from .api import SurveyDeleted
from .deletion_ui import render_delete_survey, render_deletion_feedback, clear_survey_session
from pre_simulation.pathway_builder.reporting.ui import render_report_download


RESPONDENT_LABELS = {PATHWAY: "Pathway agents", "paired": "Paired: pathways and profile only",
                     PROFILE_ONLY: "Profile-only agents"}


def _respondent_labels(request):
    designed = request.get("respondent_design")
    return {source["agent_id"]: (f"{base_id(source)} · {TYPE_LABELS[variant_of(source)]}"
            if designed else str(source["agent_id"])) for source in request["agents"]}


def select_value(label, options, key, *, format_func=str, disabled=False):
    """Reset invalid selections before constructing a dependent widget."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]
    return st.selectbox(label, options, key=key, format_func=format_func, disabled=disabled, width="stretch")


def _render_full_pathways(repository, project_id, run_id, profiles, render_graph):
    """Browse completed-run profiles without creating or reading survey answers."""
    if not profiles:
        st.caption("The selected completed run has no agent profiles.")
        return
    by_agent = {profile.agent_id: profile for profile in profiles}
    scope = f"{project_id}:{run_id}:full"
    agent_id = select_value("Agent profile", list(by_agent), f"survey_pathway_agent:{scope}",
                            format_func=lambda value: by_agent[value].label)
    try:
        source = repository.load_completed_chat_profile(project_id, run_id, agent_id)
        profile = project_profile_values(source["profile"], source["variable_names"])
        signature = json_fingerprint([project_id, run_id, "full", agent_id,
                                      source["variable_names"], profile, source["pathways"]])
        cache = st.session_state.setdefault(f"survey_pathway_graph:{scope}", {})
        render_graph(profile, source["pathways"], graph_cache=cache,
                     graph_key=f"survey_pathway_frame:{scope}:{agent_id}", graph_signature=signature)
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        st.error(f"Could not load this agent's pathways: {exc}")


def render_results(view, question_id, *, result=None):
    result = result if result is not None else question_results(view, question_id)
    st.markdown(f"**{question_id} — {result['question']['question']}**")
    arms = result.get("arms", {})
    arm = next(iter(arms)) if len(arms) == 1 else None
    if len(arms) > 1:
        choice = st.segmented_control("Respondent type", ["Both", *TYPE_LABELS.values()],
                                      default="Both", key=f"survey_arm:{view['state']['sim_id']}:{question_id}")
        arm = next((key for key, label in TYPE_LABELS.items() if label == choice), None)
    summary = arms[arm] if arm else result
    rows = [r for r in result["rows"] if r["respondent_type"] == arm] if arm else result["rows"]
    valid = summary["valid_count"]
    statuses = summary["status_counts"]
    st.caption(f"{valid} valid answers · {len(rows) - valid} unanswered or unfinished")
    if any(key != "answered" for key in statuses):
        st.caption(" · ".join(f"{key.replace('_', ' ')}: {count}" for key, count in statuses.items() if key != "answered"))
    agreement = result.get("pair_agreement")
    if arm is None and agreement is not None:
        st.caption(f"Same answer in {agreement['same_answer']} of {agreement['pairs_both_answered']} pairs")
    st.dataframe(pd.DataFrame(table_rows(rows)), hide_index=True)
    failures = [{"agent_id": row["base_agent_id"] if arms else row["agent_id"],
                 **({"respondent_type": TYPE_LABELS[row["respondent_type"]]} if arms else {}),
                 "question_id": row["question_id"], "error": row["error"]} for row in rows if row.get("error")]
    if failures:
        with st.expander("Failure details"):
            st.dataframe(pd.DataFrame(failures), hide_index=True)
    if result["question"]["question_type"] != "free_text" and summary["distribution"]:
        if arms and arm is None:
            frame = pd.DataFrame([{**row, "Respondent type": TYPE_LABELS[key]} for key, stats in arms.items()
                                  for row in stats["distribution"]], columns=["Answer", "Respondent type", "Count", "Percent"])
            st.bar_chart(frame, x="Answer", y="Percent", color="Respondent type", horizontal=True, stack=False)
        else:
            frame = pd.DataFrame(summary["distribution"])
            st.bar_chart(frame, x="Answer", y="Count", horizontal=True)
        st.dataframe(frame, hide_index=True, column_config={"Percent": st.column_config.NumberColumn(format="%.1f%%")})
    elif result["question"]["question_type"] != "free_text":
        st.caption("No valid choice answers were saved for this question.")
    st.caption("Used evidence means evidence explicitly cited in the answer. Empty lists do not mean no evidence was retrieved.")
    st.markdown("**Used profile values**")
    if summary["profile_usage"]:
        st.dataframe(pd.DataFrame(summary["profile_usage"]), hide_index=True)
    else:
        st.caption("No profile values were used.")
    if arm == PROFILE_ONLY:
        st.caption("Profile-only respondents receive no pathways.")
        return
    st.markdown("**Used pathways**")
    if summary["pathway_usage"]:
        st.dataframe(pd.DataFrame(summary["pathway_usage"]), hide_index=True)
    else:
        st.caption("No pathways were used.")


def _selection_reader(project_store, project_id, sim_id):
    key = f"survey_reader:{project_id}:{sim_id}"
    for old in list(st.session_state):
        if old.startswith("survey_reader:") and old != key:
            st.session_state.pop(old, None)
            old_sim = old.rsplit(":", 1)[-1]
            for cache_key in list(st.session_state):
                if cache_key == f"survey_live:{old_sim}" or cache_key.startswith((f"survey_live:{old_sim}:", f"survey_progress:{old_sim}:", f"survey_graph:{old_sim}")):
                    st.session_state.pop(cache_key, None)
    if sim_id is None:
        return None
    if key not in st.session_state:
        st.session_state[key] = survey_reader(project_store, project_id, sim_id)
    return st.session_state[key]


def render_live(project_store, project_id, sim_id, initial_view, *, reader=None):
    active = initial_view["state"]["status"] not in IDLE

    settling = not st.session_state.get(f"survey_live:{sim_id}", {}).get("settled", False)

    @st.fragment(run_every=0.5 if active or settling else None)
    def live():
        try:
            cache_key = f"survey_live:{sim_id}"
            cache = st.session_state.setdefault(cache_key, {
                "view": initial_view, "progress_read_at": float("-inf"), "previews": {},
                "terminal_reads": {}, "retry_errors": {},
            })
            if active:
                cache["settled"] = False
            stamp = time.monotonic()
            if stamp - cache["progress_read_at"] >= 2.0:
                cache["view"] = read_survey_progress(project_store, project_id, sim_id, reader=reader)
                cache["progress_read_at"] = time.monotonic()
            view = cache["view"]
            state, counts = view["state"], view["counts"]
            labels = _respondent_labels(view["request"])
            noun = "respondents" if view["request"].get("respondent_design") else "agents"
            attempt_id = state["attempt_id"]
            if ((state["status"] not in IDLE) != active
                    or attempt_id != initial_view["state"]["attempt_id"]):
                st.rerun(scope="app")
            st.progress(view["processed"] / max(1, view["total"]),
                        text=f"{view['processed']}/{view['total']} {noun} processed")
            st.caption(" · ".join(f"{counts[key]} {label}" for key, label in
                (("completed", "completed"), ("failed", "failed"), ("cancelled", "cancelled"), ("running", "active"), ("queued", "queued"))))
            planning = state["phase"] == "planning"
            cancelled = get_store(project_store, project_id, sim_id).cancelled(attempt_id)
            slots = []
            if planning:
                from dataclasses import replace
                reads = read_survey_response_previews(project_store, project_id, sim_id, attempt_id, [], include_planner=True)
                preview = merge_preview(cache["previews"].get("planner"), reads["planner"], planner=True,
                    deterministic=not view["request"].get("require_review") and view["request"]["survey"].get("questions") is not None)
                cache["previews"]["planner"] = preview
                slots = [{"key": f"{sim_id}:planner", "progress_signature": "planning",
                          "progress_html": run_progress_view_html(replace(planning_progress_view(), compact_header=True)),
                          "preview": preview}]
            else:
                # Completed and failed previews belong to their last execution,
                # which may precede a targeted retry of a different agent.
                groups = {}
                for agent_id, record in view["agents"].items():
                    record = record or {}
                    stream = record.get("attempt_id") or attempt_id
                    signature = (stream, record.get("retry_generation", 0), record.get("revision"))
                    terminal = record.get("status") in TERMINAL
                    # Allow the asynchronous preview writer one final flush after
                    # the terminal checkpoint; subsequent polls reuse the cache.
                    settled = cache["terminal_reads"].get(agent_id)
                    if not terminal or settled is None or settled[0] != signature or stamp < settled[1]:
                        groups.setdefault(stream, []).append(agent_id)
                        if terminal and (settled is None or settled[0] != signature):
                            cache["terminal_reads"][agent_id] = (signature, stamp + 1.0)
                for stream, ids in groups.items():
                    reads = read_survey_response_previews(project_store, project_id, sim_id, stream, ids)
                    for agent_id in ids:
                        record = view["agents"].get(agent_id) or {}
                        cache["previews"][agent_id] = merge_preview(cache["previews"].get(agent_id),
                            reads["agents"].get(agent_id), live=record.get("status") == "running", label=labels[agent_id])
                total = len((view.get("plan") or {}).get("questions", []))
                for source in view["request"]["agents"]:
                    agent_id = str(source["agent_id"])
                    record = view["agents"].get(agent_id) or {}
                    pending = retry_pending(state, agent_id, record)
                    snapshot = record.get("last_progress") or {"question_index": cursor(record), "phase": "memory"}
                    if not record.get("last_progress"):
                        if variant_of(source) == PROFILE_ONLY:
                            snapshot = {"pipeline_stage": "answering", "phase": "memory", "question_index": 0}
                        elif view["request"].get("decomposition_batch_version"):
                            snapshot = {"pipeline_stage": "preparing", "phase": "decomposition", "question_index": 0,
                                        "batch_index": 0, "batch_count": (total + 4) // 5,
                                        "question_ids": [q["question_id"] for q in (view.get("plan") or {}).get("questions", [])[:5]]}
                    if record.get("status") == "running":
                        event = state.get("progress", {}).get(agent_id)
                        if event and event.get("retry_generation", 0) == record.get("retry_generation", 0):
                            if accepts_progress(snapshot, event):
                                snapshot = event
                    progress = compact_agent_view(agent_id, total, record, snapshot, retry_queued=pending, label=labels[agent_id])
                    retry = None
                    if record.get("status") == "failed" or pending:
                        retry = {"agent_id": agent_id, "attempt_id": attempt_id,
                                 "expected_revision": record["revision"], "disabled": pending or (cancelled and active),
                                 "pending": pending, "fallback": not record.get("has_saved_stages", False),
                                 "error": cache["retry_errors"].get(agent_id, "")}
                        if view["request"].get("decomposition_batch_version"):
                            retry["resume_label"] = {
                                "preparing": "Resumes unfinished question preparation.",
                                "retrieving": "Resumes unfinished evidence retrieval.",
                                "answering": "Resumes saving the validated answer." if snapshot.get("phase") == "saving" else "Resumes the unfinished answer.",
                            }.get(snapshot.get("pipeline_stage"), "Resumes saved progress.")
                    preview = {**cache["previews"].get(agent_id, {}), "live": record.get("status") == "running"}
                    slots.append({"key": f"{sim_id}:agent:{agent_id}",
                        "progress_signature": progress_signature(vars(progress)),
                        "progress_html": run_progress_view_html(progress), "preview": preview, "retry": retry})
            st.caption("Preview text has not necessarily passed answer validation.")
            with st.container(height=520, key=f"survey_live_cards_{sim_id}"):
                result = render_survey_progress_grid(key=f"survey_grid:{sim_id}", slots=slots)
                if result and result.retry:
                    command = result.retry
                    try:
                        retry_survey_agent(project_store, project_id, sim_id, command["attempt_id"],
                                           command["agent_id"], command["expected_revision"])
                        cache["retry_errors"].pop(command["agent_id"], None)
                    except (OSError, ValueError, RuntimeError) as exc:
                        cache["retry_errors"][command["agent_id"]] = str(exc)
                    cache["progress_read_at"] = float("-inf")
                    st.rerun(scope="app")
            if not active and settling and all(stamp >= value[1] for value in cache["terminal_reads"].values()):
                cache["settled"] = True
                st.rerun(scope="app")
            if active and st.button("Cancel survey", key=f"survey_cancel:{attempt_id}", disabled=cancelled):
                cancel_survey(project_store, project_id, sim_id, attempt_id)
                st.rerun(scope="fragment")
        except SurveyDeleted:
            st.rerun(scope="app")
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"Could not read the survey worker: {exc}")
    live()


def render_plan_review(project_store, project_id, sim_id, view, *, locked=False):
    """Render only the saved plan; approval is bound to its fingerprint."""
    questions = view["plan"]["questions"]
    st.markdown("**Review the survey plan**")
    preview_rows = [{"Question ID": q["question_id"], "Question": q["question"],
                     "Type": {"free_text": "Open", "single_choice": "Closed — select one", "multi_select": "Closed — select multiple"}[q["question_type"]],
                     "Allowed options": " · ".join(f"{o['id']}: {o['label']}" for o in q["options"]),
                     "Minimum": q.get("min_selections"), "Maximum": q.get("max_selections")}
                    for q in questions]
    st.dataframe(pd.DataFrame(preview_rows), hide_index=True)
    design = view.get("request", {}).get("respondent_design")
    if design:
        count = design["base_agent_count"]
        description = (f"{count} agents × 2 respondent types = {2 * count} respondents" if design["mode"] == "paired"
                       else f"{count} profile-only respondents")
        st.markdown(f"**Respondents:** {description}")
    if view["plan"].get("instructions"):
        st.text(view["plan"]["instructions"])
    for question_id, context in view["plan"].get("question_contexts", {}).items():
        if context:
            st.caption(f"{question_id} context: {context}")
    if st.button("Run survey", key=f"survey_approve:{sim_id}", disabled=locked):
        try:
            approve_survey(project_store, project_id, sim_id, view["state"]["plan_fingerprint"])
            st.rerun()
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"Could not approve survey: {exc}")
    if st.button("Discard prepared survey", key=f"survey_discard:{sim_id}"):
        cancel_survey(project_store, project_id, sim_id, view["state"]["attempt_id"])
        st.rerun()


def render_survey(*, project_store, project_id, repository, descriptors, embedding_settings,
                  models_ready, parse_batch_row, normalise_rows, run_label,
                  render_graph, route_dataframe, pathway_status, fact_status):
    st.subheader("Profile survey")
    render_deletion_feedback(project_store, project_id)
    completed = repository.list_completed_chat_runs(project_id)
    if not completed:
        st.caption("Complete a Pathway run to make agent profiles available for surveys.")
        return
    by_run = {item.run_id: item for item in completed}
    active_id = active_survey(project_store, project_id)
    try:
        active_state = reconcile_survey(project_store, project_id, active_id) if active_id else None
    except SurveyDeleted:
        st.rerun()
    except FileNotFoundError:
        if active_survey(project_store, project_id) != active_id:
            st.rerun()
        raise
    locked = bool(active_state and active_state["status"] not in IDLE)
    chat_col, graph_col = st.columns([0.6, 0.4], border=True)
    with chat_col:
        results_host = st.empty()
    with graph_col:
        run_key = f"survey_completed_run:{project_id}"
        if locked:
            st.session_state[run_key] = active_state["completed_run_id"]
        run_id = select_value("Completed run", list(by_run), run_key,
                              format_func=lambda value: run_label(by_run[value]), disabled=locked)
        render_report_download(project_store, project_id, run_id)
        context = (project_id, run_id)
        context_key = "survey_pathway_graph_context"
        graph_view_key = f"survey_pathway_view:{project_id}:{run_id}"
        if st.session_state.get(context_key) != context:
            previous = st.session_state.get(context_key)
            if previous:
                st.session_state.pop(f"survey_pathway_graph:{previous[0]}:{previous[1]}:full", None)
            st.session_state[context_key] = context
            st.session_state[graph_view_key] = "Full pathways"
        try:
            profiles = repository.list_completed_chat_profiles(project_id, run_id)
        except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
            profiles = []
            st.error(f"Could not load profiles for this completed run: {exc}")
        saved = list_surveys(project_store, project_id, run_id)
        graph_view = select_value("Graph view", ["Full pathways", "Survey evidence"] if saved else ["Full pathways"],
                                  graph_view_key)
        if graph_view == "Full pathways":
            _render_full_pathways(repository, project_id, run_id, profiles, render_graph)
        sim_key = f"survey_selected_sim:{project_id}:{run_id}"
        selected = st.session_state.get(sim_key)
        if selected and selected not in {item["sim_id"] for item in saved}:
            clear_survey_session(st.session_state, selected)
        pending = st.session_state.pop(f"survey_pending_sim:{project_id}", None)
        if pending or locked:
            st.session_state[sim_key] = pending or active_id
        suffixes = {"paired": " · Paired", PROFILE_ONLY: " · Profile only"}
        saved_labels = {item["sim_id"]: item["sim_id"] + suffixes.get(item.get("respondent_mode"), "") for item in saved}
        sim_id = select_value("sim_id", list(saved_labels), sim_key, disabled=locked, format_func=saved_labels.__getitem__) if saved else None
        try:
            reader = _selection_reader(project_store, project_id, sim_id)
            view = read_survey_progress(project_store, project_id, sim_id, reader=reader) if sim_id else None
        except SurveyDeleted:
            st.session_state[f"survey_deleted_notice:{project_id}"] = {
                "sim_id": sim_id, "message": "The selected survey is no longer available. Selection refreshed."}
            st.rerun()
        except FileNotFoundError:
            if sim_id not in {item["sim_id"] for item in list_surveys(project_store, project_id, run_id)}:
                st.rerun()
            # Missing input/checkpoint data is different from a deleted selection.
            # Keep the screen usable instead of repeatedly selecting the same run.
            view = None
            st.error("Some saved data for this survey is unavailable. Reload after restoring the missing files.")
        if view:
            if view["state"]["status"] in IDLE:
                for cache_key in list(st.session_state):
                    if cache_key.startswith((f"survey_live:{sim_id}:", f"survey_progress:{sim_id}:")):
                        st.session_state.pop(cache_key, None)
            render_delete_survey(project_store, project_id, sim_id, view)
        # Keep the active survey visible during execution.
        if locked and sim_id != active_id:
            st.session_state[f"survey_pending_sim:{project_id}"] = active_id
            st.rerun()
        @st.fragment(run_every=2.0 if locked else None)
        def evidence():
            try:
                current = read_survey_progress(project_store, project_id, sim_id, reader=reader) if sim_id else None
                questions = (current.get("plan") or {}).get("questions", []) if current else []
                qid = select_value("Question_id", [q["question_id"] for q in questions], f"survey_question:{sim_id}") if questions else None
                sources = {source["agent_id"]: source for source in current["request"]["agents"]} if current and graph_view == "Survey evidence" else {}
                aid = select_value("Agent profile", list(sources), f"survey_agent:{sim_id}",
                                   format_func=_respondent_labels(current["request"]).__getitem__) if sources else None
                if aid is not None:
                    source = sources[aid]
                    selected = read_survey_answer(project_store, project_id, sim_id, aid, qid, reader=reader, progress=current)
                    signature = json.dumps([project_id, run_id, "evidence", sim_id, current["state"]["attempt_id"], aid, qid, source["fingerprint"], selected["fingerprint"]])
                    graph_key = f"survey_graph:{sim_id}:{project_id}:{run_id}:evidence"
                    cache = st.session_state.setdefault(graph_key, {})
                    if cache.get("projection_signature") != signature:
                        interactions = graph_interactions(selected["record"], qid)
                        cache.update(projection_signature=signature, interactions=interactions,
                            pathways=pathway_status(interactions), facts=fact_status(interactions),
                            route=route_dataframe(source["pathways"], interactions))
                    retrieved, used = cache["pathways"]
                    selected_facts, used_facts = cache["facts"]
                    render_graph(graph_profile(source, selected["record"]), source["pathways"], interaction_nodes=cache["interactions"],
                        retrieved_pathway_ids=retrieved, used_pathway_ids=used,
                        selected_profile_fact_ids=selected_facts, used_profile_fact_ids=used_facts,
                        show_complete_used_edges=False, graph_cache=cache,
                        graph_key=f"survey_graph_frame:{sim_id}:{project_id}:{run_id}:evidence:{aid}", graph_signature=signature)
                    st.markdown("**Evidence used for this answer**")
                    if not cache["route"].empty:
                        st.dataframe(cache["route"], hide_index=True)
                    else:
                        st.caption("No saved route for this agent and question.")
                # Replace the external placeholder on each fragment run. A plain
                # external container would accumulate elements across reruns.
                if not current or current["state"]["status"] in IDLE:
                    with results_host.container():
                        with st.container(height=520, key="profile_chat_history"):
                            if current and qid:
                                noun = "respondents" if current["request"].get("respondent_design") else "agents"
                                st.caption(f"{current['counts']['completed']}/{current['total']} {noun} completed · {len(questions)} questions")
                                if current["state"]["status"] != "completed":
                                    st.caption("Partial survey results — unfinished responses are excluded from percentages.")
                                render_results(current, qid, result=read_survey_question_results(
                                    project_store, project_id, sim_id, qid, reader=reader))
                            if current and current["state"].get("error"):
                                st.error(current["state"]["error"])
            except SurveyDeleted:
                st.rerun(scope="app")
            except (OSError, ValueError, RuntimeError) as exc:
                st.error(f"Could not read survey evidence: {exc}")
        evidence()
    with chat_col:
        if view and view["state"]["status"] == "awaiting_review":
            render_plan_review(project_store, project_id, sim_id, view, locked=locked)
        elif view and view["state"]["status"] not in IDLE:
            render_live(project_store, project_id, sim_id, view, reader=reader)
        else:
            if view and (view.get("plan") or view["state"]["status"] in TERMINAL):
                render_live(project_store, project_id, sim_id, view, reader=reader)
            if view and view.get("plan"):
                st.download_button("Download Excel", lambda: survey_reader(project_store, project_id, sim_id).export_xlsx(), on_click="ignore", file_name=f"{sim_id}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                   key=f"survey_export:{sim_id}")
            if view and view["state"]["status"] in {"failed", "cancelled"}:
                if st.button("Retry failed agents" if view["state"]["status"] == "failed" else "Resume cancelled survey",
                             key=f"survey_retry:{sim_id}", disabled=locked):
                    retry_survey(project_store, project_id, sim_id, view["state"]["attempt_id"])
                    st.rerun()

        st.download_button("Download XLSX template", template_bytes(), file_name="survey_template.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"survey_template:{project_id}")
        with st.expander("Survey input format"):
            st.caption("Use question_id, question, type, options. Types: free, single, multi. Separate options with /; leave options empty for free.")
            st.code('Q1: What helps you trust someone?\ntype: free\n\nQ2: Most people keep their promises.\ntype: single\noptions: Disagree/Neutral/Agree\n\nQ3: Select up to two qualities you value.\ntype: multi\noptions: Honesty/Reliability/Creativity', language="text")
            st.caption(r"Write \/ for a slash inside a label and \\ for a backslash. For multi, state limits in the question (up to two, exactly two, at least two). Otherwise one through all options are allowed. Review the resolved limits before running.")
            st.caption("Shared attachment instructions apply to all multi questions. To limit their scope, write For Q1, Q2: select up to two. Existing question_type columns and JSON options remain supported as a separate format.")
        with st.form(f"survey_composer:{project_id}:{run_id}"):
            count_col, concurrency_col = st.columns(2)
            count = count_col.number_input("Number of agents", min_value=1, value=15, step=1, disabled=locked,
                                           help="Agents drawn from the completed run. Paired creates two respondents per agent.")
            concurrency = concurrency_col.number_input("Concurrent agents", min_value=1, value=15, step=1, disabled=locked)
            mode = st.radio("Respondent type", list(RESPONDENT_LABELS), format_func=RESPONDENT_LABELS.get,
                            horizontal=True, disabled=locked, key=f"survey_respondent_mode:{project_id}:{run_id}",
                            help="Paired runs each selected agent twice: once with pathways and once from the "
                                 "profile only, with the same questions, model and prompt.")
            text = st.text_area("Survey questions or instructions", height=150, disabled=locked,
                                placeholder="Q1: Your question here…\ntype: free\n\nWith an attachment, enter survey instructions here.")
            upload = st.file_uploader("Attach survey", type=["txt", "csv", "xlsx"], disabled=locked,
                help='Columns: question_id, question, type, options. Supply an ID and type (free/single/multi) on every row. Closed options: Yes/No. State multi selection limits in the question.')
            if not models_ready:
                st.caption("Lock the Planner, Decomposition, embedding, and Chat configurations to run a survey.")
            submitted = st.form_submit_button("Prepare survey", disabled=locked or not models_ready or not profiles, width="stretch")
        if submitted:
            command_key = f"survey_submission:{project_id}:{run_id}"
            submission_id = st.session_state.setdefault(command_key, uuid4().hex)
            try:
                survey = ingest_survey(text, filename=upload.name if upload else None, content=upload.getvalue() if upload else None)
                completed_run = repository.load_completed_run(project_id, run_id)
                fallback = None
                if not completed_run.manifest_backed:
                    fallback = {str(row["id"]): row for row in normalise_rows(
                        list((completed_run.bundle or {}).get("chat_rows", []) or []), source_label="completed project run")}

                def load_profile(agent_id):
                    if completed_run.manifest_backed:
                        return repository.load_completed_chat_profile(project_id, run_id, agent_id)
                    return parse_batch_row(fallback[agent_id])

                new_id = prepare_survey(project_store, project_id=project_id, completed_run_id=run_id,
                    survey=survey, agent_ids=[p.agent_id for p in profiles], load_profile=load_profile,
                    agent_count=int(count), concurrency=int(concurrency), submission_id=submission_id, respondent_design=mode,
                    planner_descriptor=descriptors["planner"], decomposition_descriptor=descriptors["decomposition"],
                    chat_descriptor=descriptors["chat"], embedding_settings=embedding_settings)
                st.session_state.pop(command_key, None)
                st.session_state[f"survey_pending_sim:{project_id}"] = new_id
                st.rerun()
            except SurveyDeleted:
                st.session_state.pop(command_key, None)
                st.error("This saved submission was deleted. Prepare the survey again to create a new run.")
            except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
                st.error(f"Could not start survey: {exc}")
