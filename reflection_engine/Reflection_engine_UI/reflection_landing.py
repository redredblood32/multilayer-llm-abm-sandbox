"""Reflection Engine v3 landing page and symbolic-measurement entry point."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from uuid import uuid4
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st


REPO_ROOT = Path(__file__).resolve().parents[2]
_BITA_LOGO_PATH = REPO_ROOT / "BITA-main-page.png"
UI_ROOT = Path(__file__).resolve().parent
for import_root in (REPO_ROOT, UI_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from run_progress import (  # noqa: E402
    ReflectionRunProgressPresenter,
    build_context,
    initial_snapshot,
    terminal_snapshot,
)
from rules_run_progress import build_rules_progress_view  # noqa: E402
from shared_ui.run_progress_panel import render_run_progress  # noqa: E402
from reflection_engine.Reflection_engine_UI.landing_theme import (  # noqa: E402
    render_landing_theme,
)
from state import (  # noqa: E402
    clear_reflection_progress,
    init_state,
    reset_reflection_state,
)
from reflection_engine.Reflection_engine_UI.saved_sessions import (  # noqa: E402
    activate_saved_session,
    clear_upload_preview,
    invalidate_saved_session,
    prepare_saved_session,
    upload_preview,
)
from reflection_engine.Reflection_engine_main.llm.llm_config_panel_reflection import (  # noqa: E402
    REFLECTION_LLM_ROLE_LABELS,
    render_reflection_llm_configuration,
)
from reflection_engine.Reflection_engine_main.headless_worker.api import (  # noqa: E402
    ReflectionHeadlessAPI,
)
from reflection_engine.Reflection_engine_main.headless_worker.models import (  # noqa: E402
    ReflectionAttemptHandle,
)
from reflection_engine.emergence_mock.dashboard.prepared.routing import binding
from reflection_engine.Reflection_engine_main.analysis_launch import AnalysisLaunchAPI
from reflection_engine.rule_distillation_system.handoff.reader import handoff_payload
from reflection_engine.rule_distillation_system.headless_worker import DistillationWorker
from reflection_engine.Reflection_engine_main.grouping_checkpoints import read_grouping_checkpoints
from reflection_engine.Reflection_engine_main.reflection_progress import live_worker_snapshot
from reflection_engine.Reflection_engine_main.reflection_continuation import assess_continuation, atomic_pause_counts
from reflection_engine.Reflection_engine_main.reflection_execution_store import (  # noqa: E402
    ReflectionExecutionError,
    ReflectionExecutionRecord,
    ReflectionExecutionStore,
    ReflectionUnavailableExecutionRecord,
)
from reflection_engine.Reflection_engine_main.reflection_run_store import (  # noqa: E402
    ReflectionRunStore,
)
from reflection_engine.Reflection_engine_main.reflection_upload import (  # noqa: E402
    ReflectionUploadError,
    make_file_hash,
    parse_reflection_upload,
)


st.set_page_config(page_title="Start Reflection", layout="wide")
init_state()
LOGGER = logging.getLogger(__name__)
run_store = ReflectionRunStore()
execution_store = ReflectionExecutionStore(run_store.base_dir)
headless_api = ReflectionHeadlessAPI(
    base_dir=run_store.base_dir,
    repo_root=REPO_ROOT,
)


def _run_input_signature(*, file_hash: str, llm_configuration: dict[str, Any]) -> str:
    payload = {
        "file_hash": str(file_hash or ""),
        "llm_configuration": dict(llm_configuration or {}),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _render_snapshot(
    presenter: ReflectionRunProgressPresenter,
    *,
    force: bool = False,
) -> None:
    try:
        st.session_state["reflection_run_progress_ui_state"] = presenter.render(
            st.session_state.get("reflection_run_progress_snapshot") or {},
            st.session_state.get("reflection_run_progress_ui_state") or {},
            force=force,
        )
    except Exception as error:
        LOGGER.warning(
            "Reflection progress rendering failed; analysis continues: %s", error
        )


def _execution_failure_description(error: Exception | str) -> str:
    del error
    return "The analysis could not finish. Review the uploaded results and try again."


def _remember_active_attempt(handle: ReflectionAttemptHandle) -> None:
    st.session_state.update(
        active_reflection_execution_id=handle.execution_id,
        active_reflection_attempt_id=handle.attempt_id,
        active_reflection_worker_instance_id=handle.worker_instance_id,
        reflection_status="running",
        reflection_error=None,
        reflection_run_progress_run_id=handle.execution_id,
    )


def _session_attempt_handle() -> ReflectionAttemptHandle | None:
    execution_id = str(
        st.session_state.get("active_reflection_execution_id") or ""
    )
    attempt_id = str(st.session_state.get("active_reflection_attempt_id") or "")
    worker_id = str(
        st.session_state.get("active_reflection_worker_instance_id") or ""
    )
    if not execution_id or not attempt_id or not worker_id:
        return None
    return ReflectionAttemptHandle(execution_id, attempt_id, worker_id)


def _clear_active_attempt() -> None:
    st.session_state.update(
        active_reflection_execution_id=None,
        active_reflection_attempt_id=None,
        active_reflection_worker_instance_id=None,
    )


def _select_dashboard(run_id: str) -> None:
    """Pass only saved identities to the dashboard. Export opens its own source."""
    _, source = binding(run_store.base_dir, "reflection", run_id)
    selection = st.session_state.get("reflection_agent_type_selection")
    progress = {}
    if st.session_state.get("reflection_run_progress_run_id") == run_id:
        progress = {k: st.session_state[k] for k in st.session_state
                    if k.startswith("reflection_run_progress_")}
    reset_reflection_state()
    st.session_state.update(
        reflection_output_run=run_id,
        reflection_output_launch=source["key"] if source["kind"] == "rules_launch" else None,
        reflection_agent_type_selection=selection,
        **progress,
    )


def _consume_completed_attempt() -> None:
    pending = st.session_state.pop("pending_completed_reflection_attempt", None)
    if not isinstance(pending, dict):
        return
    execution_id = str(pending.get("execution_id") or "")
    if not execution_id:
        return
    try:
        _select_dashboard(execution_id)
    except Exception:
        LOGGER.exception("Completed Reflection dashboard could not be opened")
        st.session_state["saved_session_load_error"] = "This dashboard could not be opened. Try the saved measurement again."
        return
    _clear_active_attempt()
    st.switch_page("pages/reflection_dashboard.py")


def _detected_types(parsed: Any) -> list[dict[str, Any]]:
    by_normalized: dict[str, dict[str, Any]] = {}
    for row in parsed.comparability_index.get("observations", []):
        display = " ".join(str(row.get("agent_type") or "").split()).strip()
        normalized = display.casefold()
        if display and normalized not in by_normalized:
            by_normalized[normalized] = {
                "Agent type": display,
                "Responses": 0,
                "Unique agents": set(),
            }
        if normalized in by_normalized:
            by_normalized[normalized]["Responses"] += 1
            by_normalized[normalized]["Unique agents"].add(
                json.dumps(row.get("agent_id"), sort_keys=True, default=str)
            )
    return [
        {**row, "Unique agents": len(row["Unique agents"])}
        for _key, row in sorted(by_normalized.items())
    ]


@st.cache_data(show_spinner=False, max_entries=2)
def _cached_parse_reflection_upload(
    file_hash: str,
    file_name: str,
    _file_bytes: bytes,
) -> Any:
    """Parse an unchanged upload once; the digest is the cache identity."""

    parsed = parse_reflection_upload(_file_bytes, file_name)
    if parsed.file_hash != file_hash:
        raise ReflectionUploadError(
            stage="content_hash",
            user_message="The uploaded file changed while it was being prepared.",
            technical_detail="cached_upload_hash_mismatch",
        )
    return parsed


@st.cache_data(show_spinner=False, max_entries=2)
def _rules_upload_run(file_hash: str, _data: bytes) -> str:
    header = handoff_payload(json.loads(_data.decode("utf-8")))
    if not isinstance(header.get("agents"), list):
        raise ValueError("Expected an array of simulation agents")
    return header["run_id"]


def _open_saved_session(run_id: str) -> None:
    try:
        _select_dashboard(run_id)
        st.session_state["reflection_navigate_dashboard"] = True
    except Exception:
        LOGGER.exception("Saved Reflection could not be opened")
        st.session_state["saved_session_load_error"] = (
            "This saved reflection could not be opened. Check the saved files and try again."
        )


def _refresh_selected_session() -> None:
    dataset_report = st.session_state.get("reflection_dataset_report_record")
    dataset_record = st.session_state.get("reflection_dataset_record")
    if (dataset_report is not None and dataset_record is not None
            and st.session_state.get("selected_run") == dataset_record.run_id):
        try:
            from reflection_engine.Reflection_engine_main.dataset_reporting import reopen_dataset_report
            current = run_store.load_measurement_draft(dataset_record.run_id)
            report = reopen_dataset_report(current)
            st.session_state["reflection_dataset_record"] = current
            st.session_state["reflection_dataset_report_record"] = report
        except Exception:
            LOGGER.exception("Indexed Reflection report is no longer available")
            st.session_state['active_reflection_view'] = None
            st.session_state['reflection_report_scope_identity'] = None
            st.session_state["reflection_dataset_report_record"] = None
            st.session_state["saved_session_load_error"] = "The saved report changed or is unavailable. Open the saved measurement in the dashboard."
        return
    draft_id = st.session_state.get("selected_draft_run_id")
    run_id = draft_id or st.session_state.get("selected_run")
    if not run_id:
        return
    try:
        bundle = prepare_saved_session(run_store, run_id, draft=bool(draft_id))
        activate_saved_session(bundle, reset=False)
    except Exception:
        LOGGER.exception("Selected Reflection is no longer available")
        reset_reflection_state()
        st.session_state["saved_session_load_error"] = (
            "The selected reflection has changed or is unavailable. Open it again to continue."
        )


def _delete_saved_run(run_id: str, *, selected: bool) -> None:
    try:
        run_store.delete_run(run_id)
    except Exception:
        LOGGER.exception("Saved Reflection work could not be deleted")
        st.badge("Delete failed", color="red", icon=":material/error:")
    else:
        invalidate_saved_session(run_store, run_id)
        if selected:
            reset_reflection_state()
        st.session_state["pending_delete_run_id"] = None
        st.session_state["deleted_run_notice"] = run_id
        st.rerun()


def _delete_execution(run_id: str) -> None:
    try:
        execution_store.delete(run_id)
    except Exception:
        LOGGER.exception("Saved Reflection execution could not be deleted")
        st.badge("Delete failed", color="red", icon=":material/error:")
    else:
        invalidate_saved_session(run_store, run_id)
        if st.session_state.get("reflection_run_progress_run_id") == run_id:
            clear_reflection_progress()
        st.session_state["pending_delete_execution_run_id"] = None
        st.session_state["deleted_run_notice"] = run_id
        st.rerun()


def _created_date_label(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "Unknown date"
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone()
    # Time of day tells apart repeated runs of the same file.
    return parsed.strftime("%d %b %Y, %H:%M").lstrip("0")


_PHASE_LABELS = {
    "preparing": "Preparing",
    "decomposition": "Response analysis",
    "consolidation": "Theme grouping",
    "finalizing": "Saving",
    "publishing": "Saving",
}


def _saved_card(
    record: Any,
    *,
    draft: bool,
    active_run_id: str | None = None,
) -> None:
    selected = record.run_id == st.session_state.get(
        "selected_draft_run_id" if draft else "selected_run"
    )
    dataset = st.session_state.get("reflection_dataset_record")
    indexed_draft = draft and getattr(dataset, "run_id", None) == record.run_id
    selected = selected or indexed_draft or record.run_id == st.session_state.get("reflection_output_run")
    with st.container(
        border=True,
        key=f"reflection_landing_saved_{'draft' if draft else 'run'}_{record.run_id}",
    ):
        st.markdown(f"**{record.uploaded_file_name or 'Uploaded JSON'}**")
        if draft:
            created_date = _created_date_label(record.created_at_utc)
            total = int(getattr(record, "agent_type_total", 0) or 0)
            st.caption(f"{total} agent types · Created {created_date}")

        pending = st.session_state.get("pending_delete_run_id") == record.run_id
        if not pending:
            open_column, delete_column = st.columns(2)
            open_column.button(
                "Open dashboard",
                key=f"open_{'draft' if draft else 'run'}_{record.run_id}",
                use_container_width=True,
                on_click=_open_saved_session,
                args=(record.run_id,),
                help="View this saved reflection.",
            )
            if delete_column.button(
                "Delete",
                key=f"delete_{'draft' if draft else 'run'}_{record.run_id}",
                disabled=active_run_id in {record.run_id, "unknown"},
                use_container_width=True,
            ):
                st.session_state["pending_delete_run_id"] = record.run_id
                st.rerun()
            return

        st.caption(
            ":material/warning: This permanently removes the saved reflection."
        )
        confirm_column, cancel_column = st.columns(2)
        if confirm_column.button(
            "Confirm delete",
            key=f"confirm_delete_{record.run_id}",
            type="primary",
            use_container_width=True,
        ):
            _delete_saved_run(record.run_id, selected=selected)
        if cancel_column.button(
            "Cancel",
            key=f"cancel_delete_{record.run_id}",
            use_container_width=True,
        ):
            st.session_state["pending_delete_run_id"] = None
            st.rerun()


def _execution_card(
    record: ReflectionExecutionRecord | ReflectionUnavailableExecutionRecord,
    *,
    active_run_id: str | None,
) -> None:
    eligibility = assess_continuation(record, active_run_id=active_run_id)
    recovery_token = None
    preview_job = None
    message = eligibility.message
    if eligibility.action == "rebuild":
        from reflection_engine.Reflection_engine_main.embedding_recovery import preview_job_for
        preview_job = preview_job_for(record.run_dir.parent, record.run_id, record.payload["checkpoint_sequence"])
        if preview_job.done():
            try:
                recovery_token, saved = preview_job.result()
                message = f"{saved:,} evidence steps saved. Rebuild themes with OpenAI via OpenRouter. Charges may apply."
            except Exception:
                from reflection_engine.Reflection_engine_main.embedding_recovery import invalidate_preview
                invalidate_preview()
                message = "Check the original file and saved evidence, then refresh."
            preview_job = None
    counts = record.counts
    completed = counts.get("decomposition_completed", 0)
    total = counts.get("decomposition_total", 0)
    is_active = active_run_id == record.run_id
    is_running = is_active or record.status == "running"
    unavailable = isinstance(record, ReflectionUnavailableExecutionRecord)
    evidence_counts = atomic_pause_counts(record)

    with st.container(
        border=True, key=f"reflection_landing_execution_{record.run_id}"
    ):
        st.markdown(f"**{record.uploaded_file_name or 'Uploaded JSON'}**")
        if is_running:
            st.caption("Response analysis running. Live progress is shown above.")
        elif unavailable:
            st.caption("This saved analysis could not be loaded or validated.")
        else:
            status_line = st.empty()
            status_line.caption("Checking saved evidence…" if preview_job is not None else message)

        if not is_running and not unavailable and eligibility.action != "rebuild":
            if evidence_counts:
                accepted, processed = evidence_counts
                st.write(f"{accepted:,} of {processed:,} evidence steps accepted · {processed-accepted:,} need attention")
            elif total:
                st.write(f"{completed} of {total} responses analysed")
            else:
                st.write("Preparation saved")

        phase = _PHASE_LABELS.get(record.phase, record.phase.capitalize())
        st.caption(
            f"{phase} · Created {_created_date_label(record.created_at_utc)}"
        )
        pending = (
            st.session_state.get("pending_delete_execution_run_id")
            == record.run_id
        )
        if not pending:
            # A button that can never be pressed only repeats the message above.
            if eligibility.allowed and (eligibility.action != "rebuild" or recovery_token):
                continue_column, delete_column = st.columns(2)
            else:
                continue_column, delete_column = None, st
            if continue_column is not None and continue_column.button(
                "Continue reflection",
                key=f"continue_execution_{record.run_id}",
                use_container_width=True,
            ):
                try:
                    handle = headless_api.continue_execution(
                        record.run_id, expected_sequence=record.payload["checkpoint_sequence"],
                        **({"recovery_token": recovery_token} if recovery_token else {})
                    )
                except ReflectionExecutionError:
                    if recovery_token:
                        from reflection_engine.Reflection_engine_main.embedding_recovery import invalidate_preview
                        invalidate_preview()
                    status_line.caption("Check provider access and refresh the saved analysis.")
                except Exception:
                    LOGGER.exception("Reflection continuation could not launch")
                    status_line.caption("Could not resume. Refresh the page to check saved progress.")
                else:
                    _remember_active_attempt(handle)
                    st.rerun()
            if delete_column.button(
                "Delete",
                key=f"delete_execution_{record.run_id}",
                disabled=is_running or active_run_id == "unknown",
                use_container_width=True,
            ):
                st.session_state["pending_delete_execution_run_id"] = record.run_id
                st.rerun()
            return

        st.caption(
            ":material/warning: This permanently removes the saved analysis "
            "and its checkpoints."
        )
        confirm_column, cancel_column = st.columns(2)
        if confirm_column.button(
            "Confirm delete",
            key=f"confirm_delete_execution_{record.run_id}",
            type="primary",
            disabled=is_running or active_run_id == "unknown",
            use_container_width=True,
        ):
            _delete_execution(record.run_id)
        if cancel_column.button(
            "Cancel",
            key=f"cancel_delete_execution_{record.run_id}",
            use_container_width=True,
        ):
            st.session_state["pending_delete_execution_run_id"] = None
            st.rerun()


def _render_live_attempt(execution_id: str, attempt_id: str) -> None:
    """Render one committed worker view without advancing its controller."""

    try:
        view = headless_api.read_attempt(execution_id, attempt_id, include_events=False)
    except Exception:
        LOGGER.exception("Reflection worker state could not be read")
        st.caption("The detached analysis state is temporarily unavailable.")
        return
    state = view.state
    key = (execution_id, attempt_id)
    previous_key, context, checkpoints = st.session_state.get("_reflection_live_read", (None, {}, None))
    if previous_key != key:
        context, checkpoints = {}, None
    try:
        execution = execution_store.load(execution_id)
        context = execution.progress_context
    except ReflectionExecutionError:
        execution = None

    counts = getattr(state, "counts", {})
    snapshot = live_worker_snapshot(state.progress_snapshot, counts, context)
    if snapshot.get("active_minor_key") == "profiles.consolidate" and not state.is_terminal:
        if getattr(execution, "run_dir", None):
            latest = read_grouping_checkpoints(execution, snapshot)
            if latest is not None:
                checkpoints = latest
        snapshot = live_worker_snapshot(snapshot, counts, context, checkpoint_progress=checkpoints)
    st.session_state["_reflection_live_read"] = key, context, checkpoints
    st.session_state["reflection_run_progress_run_id"] = execution_id
    st.session_state["reflection_run_progress_context"] = dict(context)
    st.session_state["reflection_run_progress_snapshot"] = snapshot
    if not st.session_state.get("reflection_run_progress_ui_state") and snapshot.get("major_key") != "preparing":
        st.session_state["reflection_run_progress_ui_state"] = {
            "major_key": snapshot.get("major_key"), "state": snapshot.get("state"),
        }
    with st.container(border=True, key=f"reflection_landing_live_{attempt_id}"):
        badge = {
            "completed": ("Analysis complete", "green", ":material/check_circle:"),
            "cancelled": ("Analysis cancelled", "orange", ":material/cancel:"),
            "failed": ("Analysis paused", "red", ":material/error:"),
        }.get(state.status, ("Analysis running", "blue", ":material/progress_activity:"))
        st.badge(badge[0], color=badge[1], icon=badge[2])
        presenter = ReflectionRunProgressPresenter(st.empty())
        _render_snapshot(presenter, force=True)
        if view.health in {"stale", "unknown"}:
            st.caption(
                "Can't reach the analysis process right now. Saved progress is safe."
            )
        elif view.health == "healthy" and not state.is_terminal:
            st.caption("You can leave this page; the analysis keeps running.")
        if state.cancellation_requested and not state.is_terminal:
            st.caption("Stopping after the current step…")
        if not state.is_terminal:
            if st.button(
                "Cancel analysis",
                key=f"cancel_reflection_attempt_{attempt_id}",
                disabled=state.publication_closed or state.cancellation_requested,
                use_container_width=True,
            ):
                result = headless_api.request_cancel(execution_id, attempt_id)
                if not result.accepted and result.reason == "publication_started":
                    st.caption("Too late to cancel: the results are already being saved.")

    if state.is_terminal:
        terminal_key = f"{attempt_id}:{state.revision}"
        if st.session_state.get("observed_reflection_terminal_revision") == terminal_key:
            return
        st.session_state["observed_reflection_terminal_revision"] = terminal_key
        if state.status == "completed":
            st.session_state["pending_completed_reflection_attempt"] = {
                "execution_id": execution_id,
                "attempt_id": attempt_id,
                "revision": state.revision,
            }
        else:
            _clear_active_attempt()
        st.rerun(scope="app")


def _render_submission(api, launch_id):
    record = api.read(launch_id)
    worker = DistillationWorker(run_store.base_dir)
    active_thematic = None
    for name, branch in record["branches"].items():
        label = "Thematic analysis" if name == "thematic" else "Decision rules"
        state = branch["state"]
        if state != "accepted":
            st.write(f"**{label}** · {dict(pending='Submitting', busy='Worker busy', failed='Launch failed')[state]}")
            if branch.get("error"):
                st.caption("Check your settings and retry.")
            if state in {"failed", "busy"} and st.button(f"Retry {label.lower()}", key=f"retry_{launch_id}_{name}"):
                api.dispatch(launch_id, retry=name)
                st.rerun()
            continue
        handle = branch["handle"]
        if name == "thematic":
            try:
                latest = headless_api.latest_attempt(handle["execution_id"]) or ReflectionAttemptHandle.from_dict(handle)
                view = headless_api.read_attempt(latest.execution_id, latest.attempt_id, include_events=False)
            except (OSError, ValueError, KeyError, RuntimeError):
                st.caption("The saved thematic attempt is unavailable.")
                continue
            st.write(f"**{label}** · {view.state.status.capitalize()}")
            if not view.state.is_terminal:
                active_thematic = latest
            continue
        job_id = handle["job_id"]
        status = worker.status(job_id)
        identity = (launch_id, job_id, status.get("attempt_id"))
        previous = st.session_state.get("_reflection_rules_progress_ui") or {}
        if previous.get("identity") != identity:
            previous = {}
        progress_view, signature = build_rules_progress_view(status, previous.get("signature"))
        st.session_state["_reflection_rules_progress_ui"] = {
            "identity": identity, "signature": signature,
        }
        render_run_progress(st.empty(), progress_view)
        if status["status"] == "completed":
            if st.button("Open decision rules", key=f"open_rules_{launch_id}"):
                st.session_state["reflection_output_run"] = None
                st.session_state["reflection_output_launch"] = launch_id
                st.switch_page("pages/reflection_dashboard.py")
        elif status["status"] in {"starting", "running", "cancelling"}:
            if st.button("Cancel rule generation", key=f"cancel_rules_{job_id}",
                         disabled=status["cancel_requested"]):
                worker.cancel(job_id, expected_attempt_id=status["attempt_id"])
                st.rerun()
        elif status["status"] in {"failed", "cancelled", "interrupted"}:
            if st.button("Resume rule generation", key=f"resume_rules_{job_id}"):
                resumed = worker.resume(job_id)
                if resumed.disposition == "busy":
                    st.caption("Another rules job is running. Retry when it finishes.")
                else:
                    st.rerun()
    return active_thematic


@st.fragment(run_every="2s")
def _analysis_progress(active_handle, launch_id, pending_checks=()):
    if any(job.done() for job in pending_checks):
        st.rerun()
    if launch_id:
        try:
            submitted_handle = _render_submission(AnalysisLaunchAPI(run_store.base_dir), launch_id)
            if submitted_handle is not None and active_handle is None:
                _remember_active_attempt(submitted_handle)
                st.rerun()
        except (OSError, ValueError, KeyError) as error:
            st.badge("Analysis unavailable", color="red")
            st.caption("Refresh the page to check the saved analysis.")
    if active_handle is not None:
        _render_live_attempt(active_handle.execution_id, active_handle.attempt_id)


def render_previous_runs() -> None:
    st.subheader("Saved reflections")
    notice = st.session_state.pop("deleted_run_notice", None)
    if notice:
        st.badge("Saved reflection deleted", color="green", icon=":material/delete:")
    session_handle = _session_attempt_handle()
    try:
        active_handle = session_handle or headless_api.read_active()
        active_run_id = (
            active_handle.execution_id if active_handle is not None else None
        )
    except Exception:
        LOGGER.warning("Active Reflection worker identity is unavailable")
        # The launch area explains why new analysis is disabled.
        active_handle = None
        active_run_id = "unknown"
    launch_id = None
    if (run_store.base_dir / "analysis_launch" / "launches.sqlite3").is_file():
        launch_api = AnalysisLaunchAPI(run_store.base_dir)
        if not st.session_state.get("_reflection_dispatch_recovered"):
            launch_api.recover_pending()
            st.session_state["_reflection_dispatch_recovered"] = True
        choices = {key: f"{filename} · {run_id} · {key[:8]}"
                   for key, filename, run_id in launch_api.store.rules_launches()}
        if len(choices) == 1:
            launch_id = next(iter(choices))
        elif choices:
            launch_id = st.selectbox("Decision-rule results", list(choices), format_func=choices.get,
                                     key="reflection_rules_launch_picker")
    if active_handle is None and active_run_id is None:
        snapshot = st.session_state.get("reflection_run_progress_snapshot") or {}
        if snapshot.get("state") in {"error", "cancelled", "waiting"}:
            _render_snapshot(ReflectionRunProgressPresenter(st.empty()), force=True)
    executions = execution_store.list()
    drafts, records = run_store.list_saved_summaries()
    # Show only the linked run once it has a card of its own.
    from reflection_engine.Reflection_engine_main.embedding_recovery import child_id
    visible_ids = {r.run_id for r in (*executions, *drafts, *records)}
    executions = [r for r in executions if not (
        getattr(r, "payload", {}).get("failure_code") == "provider_request_invalid"
        and child_id(r) in visible_ids)]
    from reflection_engine.Reflection_engine_main.embedding_recovery import preview_job_for
    pending_checks = []
    for record in executions:
        if assess_continuation(record, active_run_id=active_run_id).action == "rebuild":
            job = preview_job_for(record.run_dir.parent, record.run_id, record.payload["checkpoint_sequence"])
            if not job.done():
                pending_checks.append(job)
    if active_handle is not None or launch_id or pending_checks:
        _analysis_progress(active_handle, launch_id, pending_checks)
    if not launch_id and not executions and not drafts and not records:
        st.caption("No saved reflections yet. Analyses and cohort setups will appear here.")
        return
    if executions:
        st.markdown("#### Unfinished analyses")
        for record in executions:
            _execution_card(record, active_run_id=active_run_id)
    if drafts:
        st.markdown("#### Saved measurements")
        for record in drafts:
            _saved_card(record, draft=True, active_run_id=active_run_id)
    if records:
        st.markdown("#### Completed reflections")
        for record in records:
            _saved_card(record, draft=False, active_run_id=active_run_id)


render_landing_theme()
if st.session_state.pop("reflection_navigate_dashboard", False):
    st.switch_page("pages/reflection_dashboard.py")
_consume_completed_attempt()
_refresh_selected_session()

if _BITA_LOGO_PATH.is_file():
    st.image(str(_BITA_LOGO_PATH), width=170)
st.title("Start Reflection")
st.caption(
    "Choose a simulation artefact and the analyses to run."
)

load_error = st.session_state.pop("saved_session_load_error", None)
if load_error:
    st.badge("Saved reflection unavailable", color="red", icon=":material/error:")
    st.caption(load_error)

left, right = st.columns([1.2, 1.0])
parsed_preview = None
detected_types: list[dict[str, Any]] = []
file_hash = ""

with left, st.container(key="reflection_landing_setup"):
    st.subheader("1. Upload simulation results")
    from reflection_engine.Reflection_engine_UI.dataset_ui import render_local_import
    source_mode = st.radio("Input source", ["Upload JSON", "Import local file"], horizontal=True)
    local_ref = None
    uploaded_file = None
    if source_mode == "Import local file":
        local_ref = render_local_import(run_store.base_dir)
    else:
        uploaded_file = st.file_uploader(
            "Simulation results file",
            type=["json"],
            help="JSON files up to 200 MB. Use Import local file for inputs up to 40 GiB.",
        )
    analyses = st.container()
    with analyses:
        st.subheader("2. Analyses")
        thematic = st.checkbox("Run thematic analysis", value=True, key="reflection_choose_thematic")
        rules = st.checkbox("Generate decision rules", value=False, key="reflection_choose_rules")
    rules_source_ready = local_ref is not None
    if uploaded_file and not thematic:
        file_bytes = uploaded_file.getvalue()
        file_hash = make_file_hash(file_bytes)
        try:
            run_name = _rules_upload_run(file_hash, file_bytes)
        except (ValueError, TypeError, KeyError) as error:
            st.badge("Upload not ready", color="red")
            st.caption("Choose a valid simulation file.")
        else:
            rules_source_ready = True
            st.caption(f"{uploaded_file.name} · {run_name}")
    elif uploaded_file:
        file_bytes = uploaded_file.getvalue()
        file_hash = make_file_hash(file_bytes)
        try:
            parsed_preview, detected_types = upload_preview(
                file_hash,
                uploaded_file.name,
                file_bytes,
                parse=_cached_parse_reflection_upload,
                summarize=_detected_types,
            )
            source_counts = parsed_preview.source_status_counts
        except ReflectionUploadError as exc:
            LOGGER.warning(
                "Reflection upload stopped at %s: %s",
                exc.stage,
                exc.technical_detail,
            )
            st.badge("Upload not ready", color="red", icon=":material/error:")
            st.caption(exc.user_message)
        except Exception:
            LOGGER.exception("Reflection upload preview failed unexpectedly")
            st.badge("Upload not ready", color="red", icon=":material/error:")
            st.caption(
                "Reflection could not prepare this file because of an unexpected "
                "application error. The source file was not changed."
            )
        else:
            rules_source_ready = True
            if parsed_preview.source_warnings:
                st.badge(
                    "Using embedded Reflection data",
                    color="orange",
                    icon=":material/info:",
                )
                for source_warning in parsed_preview.source_warnings:
                    st.caption(source_warning)
            st.markdown("#### Agent types found")
            summary = (
                f"{source_counts['completed_task_count']} completed responses from "
                f"{len(detected_types)} agent types, each analysed separately"
            )
            if source_counts["valid_no_work_route_count"]:
                summary += (
                    f" · {source_counts['valid_no_work_route_count']} tasks "
                    "needed no response"
                )
            st.caption(summary)
            issues = [
                f"{count} {label}"
                for count, label in (
                    (source_counts["unresolved_routing_count"], "need review"),
                    (source_counts["failed_execution_count"], "failed"),
                )
                if count
            ]
            if issues:
                st.badge(
                    " · ".join(issues),
                    color="orange",
                    icon=":material/warning:",
                )
    else:
        clear_upload_preview()

    st.divider()
    if local_ref is not None:
        from types import SimpleNamespace
        from reflection_engine.Reflection_engine_main.reflection_execution_store import canonical_sha256
        digest = canonical_sha256(local_ref)
        file_hash = local_ref["raw_sha256"]
        parsed_preview = SimpleNamespace(
            file_hash=file_hash, file_name=local_ref["source_filename"],
            answer_count=local_ref["counts"].get("task", 0),
            source_json_sha256=digest, execution_json_sha256=digest,
            source_uploaded_json=local_ref, uploaded_json=local_ref,
        )
        detected_types = [
            {"Agent type": row["agent_type"], "Unique agents": row["agent_count"]}
            for row in local_ref["agent_types"]
        ]
    llm_configuration = {}
    if thematic:
        st.subheader("3. Reflection LLM settings")
        st.caption("Choose a model for each stage, then save the settings on both tabs.")
        llm_configuration = render_reflection_llm_configuration()
        selected_codebook = st.file_uploader("Labelling codebook (optional)", type=["json"], key="reflection_codebook")
        if selected_codebook is not None:
            from reflection_engine.Reflection_engine_main.labelling_codebook import LabellingCodebook
            try:
                book = LabellingCodebook(json.loads(selected_codebook.getvalue()))
            except (ValueError, TypeError, KeyError) as exc:
                st.badge("Codebook unavailable", color="red", icon=":material/error:")
                st.caption("Check the labelling codebook and upload it again.")
                llm_configuration = {}
            else:
                llm_configuration = {**llm_configuration, "labelling_codebook": book.document}
    configuration_locked = bool(llm_configuration.get("all_locked"))
    upload_ready = parsed_preview is not None and bool(detected_types)
    design = None
    if rules and rules_source_ready:
        from reflection_engine.Reflection_engine_UI.rule_cohort_setup import render_setup
        st.subheader("Decision-rule cohort setup")
        source_args = {"dataset_ref": local_ref} if local_ref is not None else {
            "upload": file_bytes, "filename": uploaded_file.name}
        with st.container(key="reflection_rule_setup"):
            design = render_setup(AnalysisLaunchAPI(run_store.base_dir), source_args, file_hash,
                                  local_ref["source_filename"] if local_ref else uploaded_file.name)
    else:
        st.session_state.pop("_rule_setup_source", None)
    compatible_execution = None
    if thematic and not rules and upload_ready and configuration_locked:
        try:
            compatible_execution = execution_store.find_compatible(
                uploaded_file_hash=file_hash,
                source_json_sha256=parsed_preview.source_json_sha256,
                execution_json_sha256=parsed_preview.execution_json_sha256,
                llm_configuration=llm_configuration,
            )
        except ReflectionExecutionError:
            LOGGER.warning("Saved Reflection compatibility check failed")
    try:
        active_attempt_for_launch = (
            _session_attempt_handle() or headless_api.read_active()
        )
        active_execution_run_id = (
            active_attempt_for_launch.execution_id
            if active_attempt_for_launch is not None
            else None
        )
    except Exception:
        LOGGER.warning("Active Reflection worker identity is unavailable")
        active_attempt_for_launch = None
        active_execution_run_id = "unknown"
    previous_rules_launch = st.session_state.get("_reflection_last_submitted_launch") if rules else None
    # The first lock that applies is the reason shown on the disabled button.
    run_locks = [
        (not thematic and not rules, "Select at least one analysis."),
        (thematic and not upload_ready, "Choose a supported simulation artefact first."),
        (thematic and not configuration_locked, "Save the model settings on both tabs first."),
        (rules and design is None, "Preview the cohorts and select Save cohort design first."),
        (thematic and not rules and active_execution_run_id == "unknown",
         "An active analysis could not be verified, so a new one is locked to protect saved work."),
        (thematic and not rules and active_execution_run_id is not None,
         "Another Reflection analysis is currently running."),
    ]
    run_lock = next((reason for locked, reason in run_locks if locked), None)
    reflect_clicked = st.button(
        "Run selected analyses",
        key=f"reflection_run_after_{previous_rules_launch}" if previous_rules_launch else "reflection_run_selected",
        type="primary",
        disabled=((not thematic and not rules)
                  or (thematic and not (upload_ready and configuration_locked))
                  or (rules and design is None)
                  or (thematic and not rules and active_execution_run_id is not None)),
        help=run_lock,
        use_container_width=True,
    )
    if not thematic and not rules:
        st.caption("Select at least one analysis.")
    elif rules and not rules_source_ready:
        st.caption("Choose a supported simulation artefact to continue.")
    elif thematic and upload_ready and not configuration_locked:
        saved_stages = sum(
            isinstance(llm_configuration.get(role), dict)
            for role, _label in REFLECTION_LLM_ROLE_LABELS
        )
        st.caption(
            f"Save the model settings on both tabs to continue "
            f"({saved_stages} of {len(REFLECTION_LLM_ROLE_LABELS)} saved)."
        )
    elif thematic and not rules and active_execution_run_id == "unknown":
        st.caption(
            "An active analysis could not be verified. New analysis is disabled "
            "to protect saved work."
        )
    elif thematic and not rules and active_execution_run_id is not None:
        st.caption("Another Reflection analysis is currently running.")
    elif compatible_execution is not None:
        st.caption("Resumes saved progress for this file and settings.")

    current_signature = _run_input_signature(
        file_hash=file_hash,
        llm_configuration=llm_configuration,
    )
    previous_signature = st.session_state.get("reflection_run_progress_input_signature")
    if (
        previous_signature
        and previous_signature != current_signature
        and st.session_state.get("reflection_status") != "running"
    ):
        clear_reflection_progress()

if reflect_clicked and rules:
    api = AnalysisLaunchAPI(run_store.base_dir)
    source_args = {"dataset_ref": local_ref} if local_ref is not None else {
        "upload": file_bytes, "filename": uploaded_file.name}
    signature = (source_mode, file_hash, thematic, current_signature, design["design_sha256"],
                 local_ref.get("import_id") if local_ref else uploaded_file.name)
    stored = st.session_state.get("_reflection_submission")
    launch_id = stored[1] if stored and stored[0] == signature else uuid4().hex
    st.session_state["_reflection_submission"] = (signature, launch_id)
    try:
        api.submit(**source_args, thematic=thematic, rules=True,
                   llm_configuration=llm_configuration, launch_id=launch_id, design=design)
    except Exception as error:
        LOGGER.exception("Selected analyses could not be submitted")
        left.badge("Check your settings and retry", color="red")
    else:
        st.session_state.pop("_reflection_submission", None)
        st.session_state["_reflection_last_submitted_launch"] = launch_id
        st.session_state["reflection_rules_launch_picker"] = launch_id
        st.session_state["reflection_output_launch"] = launch_id
        st.rerun()

if reflect_clicked and not rules:
    if parsed_preview is None:
        st.stop()
    if compatible_execution is None:
        reset_reflection_state()
        run_id = run_store.create_run_id(parsed_preview.file_hash)
    else:
        run_id = compatible_execution.run_id
    descriptor = dict(llm_configuration.get("signal_decomposition") or {})
    progress_context = build_context(
        file_name=parsed_preview.file_name,
        answer_count=int(parsed_preview.answer_count or 0),
        cohort_count=len(detected_types),
        agent_type_count=len(detected_types),
        provider=str(descriptor.get("provider") or ""),
        model=str(descriptor.get("model") or ""),
        run_id=run_id,
    )
    progress_snapshot = initial_snapshot(progress_context)
    st.session_state.update(
        reflection_run_progress_context=progress_context,
        reflection_run_progress_snapshot=progress_snapshot,
        reflection_run_progress_ui_state={},
        reflection_run_progress_run_id=run_id,
        reflection_run_progress_input_signature=current_signature,
    )
    try:
        if local_ref is not None:
            handle = headless_api.start_from_import(
                run_id=run_id, dataset_ref=local_ref,
                llm_configuration=llm_configuration,
                progress_context=progress_context, progress_snapshot=progress_snapshot,
            )
        else:
            handle = headless_api.start(
                run_id=run_id,
                uploaded_file_name=parsed_preview.file_name,
                uploaded_file_hash=parsed_preview.file_hash,
                source_uploaded_json=parsed_preview.source_uploaded_json,
                execution_json=parsed_preview.uploaded_json,
                llm_configuration=llm_configuration,
                progress_context=progress_context,
                progress_snapshot=progress_snapshot,
            )
    except Exception as error:
        LOGGER.exception("Detached Reflection execution could not be launched")
        st.session_state["reflection_run_progress_snapshot"] = terminal_snapshot(
            progress_snapshot,
            state="error",
            label="Analysis could not start",
            description=_execution_failure_description(error),
        )
        st.session_state["reflection_status"] = "error"
    else:
        _remember_active_attempt(handle)
        st.rerun()

if any(st.session_state.get(key) for key in ("selected_run", "selected_draft_run_id", "reflection_dataset_record", "reflection_output_launch", "reflection_output_run")):
    with left:
        st.page_link(
            "pages/reflection_dashboard.py",
            label="Open dashboard",
            icon=":material/groups:",
        )

with right, st.container(key="reflection_landing_history"):
    render_previous_runs()
