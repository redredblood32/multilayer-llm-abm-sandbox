"""Resolve the original saved publications for Export. The dashboard has its own reader."""
from dataclasses import dataclass, field
from pathlib import Path
from sqlite3 import DatabaseError

import streamlit as st

from reflection_engine.Reflection_engine_main.analysis_launch import AnalysisLaunchAPI
from reflection_engine.Reflection_engine_main.dataset_reporting import reopen_dataset_report
from reflection_engine.Reflection_engine_main import reflection_run_store


@dataclass
class CurrentOutputs:
    record: object = None
    report: object = None
    rules: dict | None = None
    launch_id: str | None = None
    notices: list[str] = field(default_factory=list)


def select_execution(store, run_id):
    launch_id = None
    if (store.base_dir / "analysis_launch" / "launches.sqlite3").is_file():
        launch_id = AnalysisLaunchAPI(store.base_dir).store.launch_for_execution(run_id)
    st.session_state["reflection_output_launch"] = launch_id
    st.session_state["reflection_output_run"] = run_id


def load_saved_record(store, run_id):
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("Invalid saved reflection ID")
    try:
        return store.load_measurement_draft(run_id)
    except FileNotFoundError:
        return store.load_run(run_id)


def current_outputs():
    state = st.session_state
    store = reflection_run_store.ReflectionRunStore()
    linked_run = st.query_params.get("reflection")
    launch_id = st.query_params.get("rules_launch") or (None if linked_run else state.get("reflection_output_launch"))
    if linked_run and not launch_id:
        select_execution(store, linked_run)
        launch_id = state.get("reflection_output_launch")
    outputs = CurrentOutputs(launch_id=launch_id)
    if launch_id:
        state["reflection_output_launch"] = launch_id
        if "reflection" in st.query_params:
            del st.query_params["reflection"]
        if st.query_params.get("rules_launch") != launch_id:
            st.query_params["rules_launch"] = launch_id
        api = AnalysisLaunchAPI(store.base_dir)
        try:
            entry = api.read(launch_id)
        except (KeyError, ValueError, OSError) as exc:
            outputs.notices.append(f"Could not open this launch: {exc}")
            return outputs
        for branch, submission in entry["branches"].items():
            name = "Decision rules" if branch == "rules" else "Thematic analysis"
            try:
                if branch == "rules":
                    outputs.rules = api.result(launch_id, branch)
                    ready = outputs.rules is not None
                else:
                    outputs.record = api.thematic_record(launch_id)
                    ready = outputs.record is not None
                if not ready:
                    status = submission["state"]
                    detail = "awaiting publication" if status == "accepted" else status
                    outputs.notices.append(f"{name} · {detail}")
            except (OSError, KeyError, ValueError, RuntimeError, DatabaseError) as exc:
                outputs.notices.append(f"{name} is unavailable: {exc}")
    else:
        dataset = state.get("reflection_dataset_record")
        draft = state.get("measurement_draft")
        run_id = (linked_run or state.get("reflection_output_run") or getattr(dataset, "run_id", None)
                  or state.get("selected_draft_run_id") or state.get("selected_run"))
        active = state.get("_reflection_active_saved_session")
        if run_id:
            try:
                if dataset is not None and dataset.run_id == run_id:
                    outputs.record = dataset
                elif draft is not None and draft.run_id == run_id:
                    outputs.record = draft
                elif active is not None and active.record.run_id == run_id:
                    outputs.record = active.record
                else:
                    outputs.record = load_saved_record(store, run_id)
                state["reflection_output_run"] = run_id
                if st.query_params.get("reflection") != run_id:
                    st.query_params["reflection"] = run_id
            except (OSError, ValueError, KeyError) as exc:
                outputs.notices.append(f"Could not reopen this reflection: {exc}")
        if outputs.record is not None:
            measurement = outputs.record.measurement
            embedded = measurement.get("rule_distillation_result")
            if measurement.get("schema") == "reflection_measurement_dataset.v1":
                from reflection_engine.Reflection_engine_main.dataset_measurement import open_measurement
                try:
                    with open_measurement(measurement) as reader:
                        embedded = reader.metadata["measurement"].get("rule_distillation_result")
                except (OSError, ValueError, KeyError, DatabaseError) as exc:
                    outputs.record = None
                    outputs.notices.append(f"Could not open the indexed measurement: {exc}")
                    return outputs
            if (isinstance(embedded, dict) and embedded.get("schema") == "reflection_rule_distillation_result.v1"
                    and embedded.get("run_id") == measurement["run_id"]):
                outputs.rules = embedded

    record = outputs.record
    if (record is not None and record.measurement.get("schema") == "reflection_measurement_dataset.v1"
            and (Path(record.run_dir) / "dataset_report.json").is_file()):
        try:
            outputs.report = reopen_dataset_report(record)
        except (OSError, KeyError, ValueError) as exc:
            outputs.notices.append(f"The prepared report is unavailable. Measurement tables are available. {exc}")
    return outputs
