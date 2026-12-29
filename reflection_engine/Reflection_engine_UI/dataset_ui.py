"""Local imports and paginated results without loading the source JSON."""
from pathlib import Path
from contextlib import contextmanager
import logging
import streamlit as st
from shared_ui.run_progress_panel import MinorStep, RunProgressView, render_run_progress


def _action_host(key):
    """Keep the last operation outcome visible through Streamlit reruns."""
    host = st.empty()
    snapshot = st.session_state.get(key)
    if snapshot:
        _render_action(host, snapshot, transition="steady")
    return host


def _render_action(host, snapshot, *, transition="enter"):
    state = snapshot["state"]
    step = MinorStep("dataset.create", snapshot["step"])
    render_run_progress(host, RunProgressView(
        major_key="dataset.action", major_label=snapshot["label"],
        major_description=snapshot["description"], minor_steps=(step,),
        active_minor_key=step.key if state=="running" else None,
        completed_minor_keys=(step.key,) if state=="success" else (),
        detail="", state=state, transition=transition,
    ))


@contextmanager
def _action_progress(host, key, *, label, step, success, recovery):
    snapshot={"state":"running", "label":label,"step":step,
              "description":"Use the saved Reflection results to complete this step."}
    st.session_state[key]=snapshot
    _render_action(host,snapshot)
    try:
        yield
    except Exception as error:
        st.session_state[key]={**snapshot,"state":"error","label":"Reflection step stopped","description":recovery(error) if callable(recovery) else recovery}
        _render_action(host,st.session_state[key])
        logging.getLogger(__name__).exception("Dataset operation failed: %s",label)
        raise
    else:
        st.session_state[key]={**snapshot,"state":"success","label":"Reflection step complete","description":success}
        _render_action(host,st.session_state[key])

def render_local_import(base_dir):
    from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file
    from .import_run_progress import ImportProgressPresenter, advance, initial_snapshot, terminal
    import logging
    with st.expander("Import local file · up to 40 GiB", expanded=False):
        st.caption("40 GiB is the file import limit. Analysis limits each loaded agent-type working set to 64 MiB; report views load one agent type at a time with a 128 MiB limit.")
        path = st.text_input("JSON file path", key="reflection_local_source_path")
        host = st.empty()
        presenter = ImportProgressPresenter(host)
        signature = path.strip()
        if st.session_state.get("reflection_import_progress_source") != signature:
            st.session_state.pop("reflection_imported_dataset", None)
            st.session_state.pop("reflection_import_progress", None)
            st.session_state.pop("reflection_import_progress_ui", None)
        presenter.previous = st.session_state.get("reflection_import_progress_ui", {})
        def render(force=False):
            snapshot = st.session_state.get("reflection_import_progress")
            if snapshot:
                st.session_state["reflection_import_progress_ui"] = presenter.render(snapshot, force=force)
        render(force=True)
        if st.button("Import local file", disabled=not signature):
            st.session_state.pop("reflection_imported_dataset", None)
            st.session_state["reflection_import_progress_source"] = signature
            st.session_state["reflection_import_progress"] = initial_snapshot()
            st.session_state["reflection_import_progress_ui"] = {}
            presenter.previous = {}
            render(force=True)
            def on_progress(event):
                st.session_state["reflection_import_progress"] = advance(st.session_state["reflection_import_progress"], event)
                render()
            try:
                ref = import_local_file(path, Path(base_dir) / "imports", progress_callback=on_progress)
                st.session_state["reflection_imported_dataset"] = ref.to_dict()
                on_progress({"phase": "publishing"})
                snapshot = terminal(st.session_state["reflection_import_progress"], state="success",
                    description="Validated simulation results are saved and ready for analysis.")
            except Exception as error:
                logging.getLogger(__name__).exception("Local Reflection import failed")
                st.session_state["reflection_import_error"] = str(error)
                publishing = st.session_state["reflection_import_progress"]["phase"] == "publishing"
                snapshot = terminal(st.session_state["reflection_import_progress"], state="error",
                    description=("The checked input could not be saved. Free disk space and import it again." if publishing else
                                 "Check that the path names an available, valid simulation JSON file within the import limit, then try again."))
            st.session_state["reflection_import_progress"] = snapshot
            render(force=True)
        ref = st.session_state.get("reflection_imported_dataset")
        if ref:
            st.write(ref["source_filename"])
            st.caption(f'{ref["source_size"]:,} bytes · source run {ref["run_id"]}')
            if st.button("Clear local selection"):
                st.session_state.pop("reflection_imported_dataset", None)
                st.session_state.pop("reflection_import_progress", None)
                st.session_state.pop("reflection_import_progress_ui", None)
                st.rerun()
        return ref

def render_dataset_results(record):
    from reflection_engine.Reflection_engine_main.dataset_measurement import open_measurement
    st.subheader("Imported reflection results")
    with open_measurement(record.measurement) as reader:
        names = reader.table_names()
        if not names:
            st.badge("No result rows are available.", color="blue")
            return
        table = st.selectbox("Result table", names)
        total = reader.count_rows(table)
        page = st.number_input("Page", min_value=1, max_value=max(1, (total + 99) // 100), step=1)
        st.caption(f"{total:,} rows · 100 rows per page")
        st.dataframe(list(reader.iter_rows(table, offset=(page - 1) * 100, limit=100)), hide_index=True)
    with st.expander("Export results", expanded=False):
        destination = st.text_input("Export folder", key=f"dataset_export_{record.run_id}")
        progress_key=f"dataset_export_progress_{record.run_id}_{destination}"
        host=_action_host(progress_key)
        if st.button("Export workbooks", disabled=not destination.strip()):
            from reflection_engine.Reflection_engine_main.dataset_measurement import export_dataset
            try:
                with _action_progress(host,progress_key,label="Writing result workbooks",step="Create result files",
                    success="Result workbooks are saved in the selected export folder.",
                    recovery="Check the export folder and free disk space, then export again."):
                    result = export_dataset(record.measurement, Path(destination).expanduser())
            except Exception:
                pass  # The progress card retains the actionable failure.


def render_dataset_controls(record):
    from reflection_engine.Reflection_engine_main.dataset_measurement import build_dataset_cohorts
    from reflection_engine.Reflection_engine_main.reflection_measurement import DEFAULT_CONTEXT_CONTROLS
    st.title("Build Cohorts")
    types = record.measurement["agent_types"]
    if not types:
        return
    st.caption("Choose the criteria used to group responses for each agent type.")
    type_ids = [row["agent_type_id"] for row in types]
    selection = st.session_state.get("cohort_builder_last_type")
    revision = record.measurement["measurement_sha256"]
    preferred = selection[1] if selection and selection[0] == revision else None
    choice = st.selectbox("Agent type", types, format_func=lambda row: row["agent_type"],
                          key=f"dataset_builder_type_{record.run_id}",
                          index=type_ids.index(preferred) if preferred in type_ids else 0)
    scope_id = choice["agent_type_id"]
    st.session_state["cohort_builder_last_type"] = (revision, scope_id)
    st.session_state["reflection_agent_type_selection"] = (revision, scope_id)
    import json
    saved_path = record.run_dir / "dataset_cohorts" / f"{scope_id}-cohorts.json"
    previous = {}
    saved_counts = None
    if saved_path.is_file():
        try:
            if saved_path.stat().st_size > 64 * 1024 * 1024:
                raise ValueError("Saved cohort controls exceed the supported working-set budget")
            saved = json.loads(saved_path.read_text())
            previous = saved["configuration"]
            saved_counts = saved["counts"]
            if not isinstance(previous, dict):
                raise ValueError("Saved cohort configuration is invalid")
        except (OSError, ValueError, KeyError, TypeError) as error:
            logging.getLogger(__name__).exception("Saved cohort controls could not be opened")
            st.badge("Saved cohort controls could not be opened. Check their saved files.",color="red")
            return
    from reflection_engine.Reflection_engine_main.dataset_measurement import open_measurement
    with open_measurement(record.measurement) as reader:
        themes = [row for row in reader.iter_rows("high_level_category_table") if row["agent_type_id"] == scope_id]
    labels = {row["highlevel_id"]:row["highlevel_label"] for row in themes}
    if any(key not in labels for key in previous.get("controlled_highlevel_ids", [])):
        st.badge("Saved cohort controls refer to themes outside this Agent type",color="red")
        return
    # Streamlit discards unsent form values on page navigation. Keep a
    # session-only draft per measurement/type; only Apply writes cohort results.
    edits = st.session_state.setdefault("cohort_builder_edits", {})
    draft_key = (revision, scope_id)
    draft = edits.get(draft_key, {})
    initial = draft["configuration"] if draft and draft["applied"] == previous else previous
    widget_prefix = f"dataset_controls_{record.run_id}_{scope_id}"
    context = {
        name: st.checkbox(name.replace("_", " ").capitalize(),
                          value=initial.get("context_controls", {}).get(name, default),
                          key=f"{widget_prefix}_{name}")
        for name, default in DEFAULT_CONTEXT_CONTROLS.items()
    }
    selected_themes = st.multiselect("Themes held constant", list(labels),
        default=initial.get("controlled_highlevel_ids", []), format_func=labels.get, key=f"{widget_prefix}_themes")
    edits[draft_key] = dict(applied=previous,
                            configuration=dict(context_controls=context, controlled_highlevel_ids=selected_themes))
    applied = st.button("Apply cohort controls", key=f"{widget_prefix}_apply")
    progress_key=f"dataset_cohort_progress_{record.run_id}_{scope_id}"
    host=_action_host(progress_key)
    if applied:
        try:
            configuration = {
                "run_id": record.measurement["run_id"],
                "agent_type": choice["agent_type"],
                "context_controls": context, "controlled_highlevel_ids": selected_themes,
            }
            with _action_progress(host,progress_key,label="Building cohorts",step="Apply cohort controls",
                success="Cohorts are saved for the selected Agent type.",
                recovery="Check the selected controls and saved Reflection files, then apply the controls again."):
                result = build_dataset_cohorts(
                    record.measurement, agent_type=choice["agent_type"], configuration=configuration,
                    output_dir=record.run_dir / "dataset_cohorts",
                )
            saved_counts = result["counts"]
            st.session_state["reflection_dataset_report_record"] = None
            st.session_state["active_reflection_view"] = None
            st.session_state["selected_run"] = None
        except Exception:
            pass
    if saved_counts is not None:
        cohorts = saved_counts["cohort_count"]
        agents = saved_counts["distinct_agent_count"]
        assigned = saved_counts["assigned_observation_count"]
        total = saved_counts["observation_count"]
        st.caption(
            f"{cohorts:,} {'cohort' if cohorts == 1 else 'cohorts'} · "
            f"{agents:,} {'agent' if agents == 1 else 'agents'} · "
            f"{assigned:,} of {total:,} {'response' if total == 1 else 'responses'} assigned"
        )


def saved_cohort_count(record):
    directory = record.run_dir / "dataset_cohorts"
    return sum((directory / (scope["agent_type_id"] + "-cohorts.json")).is_file()
               for scope in record.measurement["agent_types"])

def render_dataset_reports(record):
    st.subheader("Reports and statistical testing")
    st.caption("Apply cohort controls for every Agent type, then open the existing report and statistical testing pages. Detailed harness records remain available in the result table viewer.")
    ready = bool(record.measurement['agent_types']) and saved_cohort_count(record) == len(record.measurement['agent_types'])
    progress_key=f"dataset_report_progress_{record.run_id}"
    host=_action_host(progress_key)
    if st.button("Open reports and statistics", disabled=not ready):
        try:
            from reflection_engine.Reflection_engine_main.dataset_reporting import prepare_dataset_report
            with _action_progress(host,progress_key,label="Preparing reports and statistics",step="Check saved cohort results",
                success="Reports and statistical testing are ready. Open their pages from the sidebar.",
                recovery=report_failure_message):
                completed_types = set()
                def on_type(type_id, status):
                    completed_types.add(type_id)
                    snapshot = st.session_state[progress_key]
                    snapshot['step'] = f"{len(completed_types)} of {len(record.measurement['agent_types'])} agent types verified"
                    _render_action(host, snapshot, transition='steady')
                report = prepare_dataset_report(record, progress=on_type)
            activate_indexed_report(report)
        except Exception:
            pass
    if st.session_state.get('reflection_dataset_report_record') is not None:
        from reflection_engine.Reflection_engine_main.dataset_reporting import IndexedReportRecord
        active = st.session_state['reflection_dataset_report_record']
        if isinstance(active, IndexedReportRecord):
            counts = active.counts
            st.caption(f"{counts['agent_type_count']:,} agent types ready · {counts['cohort_count']:,} cohorts · "
                       f"{counts['assigned_observation_count']:,} responses assigned")
        try:
            st.page_link('pages/1_simulation_engine_overview.py', label='Open Cohort Results')
        except (KeyError, __import__('streamlit').errors.StreamlitPageNotFoundError):
            st.caption('Open Cohort Results from the sidebar.')


def report_failure_message(error):
    from reflection_engine.Reflection_engine_main.dataset_reporting import MissingReportControls, ReportIntegrityError
    from reflection_engine.Reflection_engine_main.dataset_measurement import MeasurementCapacityError
    from reflection_engine.Reflection_engine_main.reflection_execution_store import ReflectionExecutionError
    if isinstance(error, MissingReportControls): return str(error)
    if isinstance(error, MeasurementCapacityError): return f"Report capacity exceeded. {error}. Saved controls are preserved."
    if isinstance(error, ReflectionExecutionError):
        return f"Saved execution metadata could not be verified: {error}. Your analysis and cohort choices are preserved."
    if isinstance(error, (ReportIntegrityError, ValueError, KeyError, TypeError)):
        return f"Saved report integrity check failed: {error}. Reopen the saved dataset and prepare reports again."
    if isinstance(error, (OSError, __import__('sqlite3').Error)):
        return 'Report storage is unavailable. Check disk space and file access, then retry; verified agent types will be reused.'
    return 'Report preparation stopped unexpectedly. Retry to resume saved report work; see the application log for details.'


def activate_indexed_report(report):
    from .state import reset_reflection_state
    reset_reflection_state()
    record = report.source_record
    st.session_state.update(reflection_dataset_record=record, reflection_dataset_report_record=report,
        reflection_uploaded=True, reflection_status='finished', selected_run=record.run_id,
        uploaded_file_name=record.uploaded_file_name, uploaded_file_hash=record.uploaded_file_hash,
        run_dir=str(record.run_dir), run_created_at_utc=record.created_at_utc)


def selected_report_view():
    """One active scope shared by report pages; legacy views remain untouched."""
    from reflection_engine.Reflection_engine_main.dataset_reporting import IndexedReportRecord, load_report_scope, report_scope_view, reopen_dataset_report
    report = st.session_state.get('reflection_dataset_report_record')
    if not isinstance(report, IndexedReportRecord): return st.session_state.get('active_reflection_view')
    try:
        report = reopen_dataset_report(report.source_record)
    except Exception as error:
        logging.getLogger(__name__).exception('Saved report could not be reopened')
        st.session_state['active_reflection_view'] = None
        st.session_state['reflection_report_scope_identity'] = None
        st.caption(report_failure_message(error))
        return None
    options = {s['agent_type_id']:s['agent_type'] for s in report.agent_types}
    key = f'report_scope_{report.run_id}'
    preferred = st.session_state.get('reflection_report_selected_type_id')
    selected = st.selectbox('Report agent type', list(options), format_func=options.get, key=key,
                            index=list(options).index(preferred) if preferred in options else 0)
    st.session_state['reflection_report_selected_type_id'] = selected
    st.session_state['reflection_agent_type_selection'] = (report.source_record.measurement['measurement_sha256'], selected)
    identity = (report.manifest['manifest_sha256'], selected)
    if st.session_state.get('reflection_report_scope_identity') != identity:
        archive = dict(st.session_state.get('reflection_indexed_statistical_results') or {})
        archive.update(st.session_state.get('regression_results') or {})
        st.session_state['reflection_indexed_statistical_results'] = archive
        # Release the previous materialization before constructing the next one.
        st.session_state['active_reflection_view'] = None
        st.session_state['reflection_report_scope_identity'] = None
        try:
            scoped = load_report_scope(report, selected)
            view = report_scope_view(report, scoped)
        except Exception as error:
            logging.getLogger(__name__).exception('Report scope could not be opened')
            st.badge('Report view unavailable', color='red')
            st.caption(report_failure_message(error))
            return None
        st.session_state['active_reflection_view'] = view
        st.session_state['reflection_report_scope_identity'] = identity
    return st.session_state['active_reflection_view']
