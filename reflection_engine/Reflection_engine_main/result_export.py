"""Deterministic four-workbook Reflection export; no model or Streamlit calls."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

from reflection_engine.Reflection_engine_main.comparability_ingestion import (
    build_decision_colour_index, extract_reflection_payload,
)
from reflection_engine.Reflection_engine_main.regression_csv_export import (
    build_reflection_regression_table,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import _normalized_text
from reflection_engine.Reflection_engine_main.result_export_grounding import (
    build_grounding_sheets, identity,
)
from reflection_engine.Reflection_engine_main.result_export_workbook import (
    ERROR, KEYS, TASK_KEYS, ExportIssue, ExportTables, make_sheet, write_workbook,
)

CONTEXT_COLUMNS = (
    "used_docking_protocol", "docking_total", "docking_landed", "docking_rejected",
    "has_been_contacted", "incoming_agent_messages_before_decision",
    "received_broadcast_before_decision", "incoming_broadcast_messages_before_decision",
)
FLAG_COLUMNS = ("used_docking_protocol", "has_been_contacted", "received_broadcast_before_decision")
DECISION_COLUMNS = (
    "simulation_run_id", "agent_id", "agent_type", "decision_point", "tick", "abm_colour",
    "task_count", "completed_task_count", "failed_task_count", *CONTEXT_COLUMNS,
)
TASK_FIELDS = ("title", "kind", "content", "status", "available_outcomes", "answer_key", "answer_label", "answer_text", "pathways_supplied_count")
LABEL_COLUMNS = (
    "simulation_run_id", "agent_id", "agent_type", "decision_point", "tick", "task_number", "task_title",
    "answer_key", "answer_label", "available_outcomes", "reflection_profile_status", "abm_colour", *CONTEXT_COLUMNS,
)


@dataclass
class SourceIndex:
    payload: dict[str, Any]
    tasks: dict[str, Mapping[str, Any]]
    shared: dict[str, dict[str, Any]]
    decisions: dict[str, dict[str, Any]]
    observation_sources: dict[str, str]


@dataclass(frozen=True)
class ReflectionExportResult:
    directory: Path
    files: tuple[Path, ...]
    row_counts: dict[str, dict[str, int]]
    issues: tuple[ExportIssue, ...]


def _integer(value: Any, label: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or (positive and value < 1):
        raise ValueError(f"{label} must be {'a positive ' if positive else 'an '}integer.")
    return value


def _record(shared: Mapping[str, Any]) -> str:
    return " / ".join(f"{key}={shared[key]}" for key in TASK_KEYS if key in shared)


def _context_metrics(agent: Mapping[str, Any], decision: Mapping[str, Any], *, known_agents: set[str], dockings: list[Mapping[str, Any]] | None, generators: set[str], issues: list[ExportIssue], shared: Mapping[str, Any]) -> dict[str, Any]:
    owner = identity(agent["agent_id"])
    context_id = decision["decision_context_id"]
    counts: dict[str, Any] = {key: 0 for key in CONTEXT_COLUMNS}
    if dockings is None:
        for key in CONTEXT_COLUMNS[:4]:
            counts[key] = ERROR
        issues.append(ExportIssue("tasks.xlsx", "Decisions", _record(shared), "docking_total", "The saved source has no docking protocol table; absence cannot be treated as zero."))
    else:
        for row in dockings:
            if identity(row["payload"]["sender_id"]) != owner:
                continue
            row_context = row.get("decision_context_id")
            matched = row_context == context_id if row_context else (row.get("decision_point"), row.get("tick")) == (decision["decision_point"], decision["tick"])
            if not matched:
                continue
            status = row.get("delivery_status")
            if status not in {"landed", "rejected"}:
                raise ValueError("Docking record has an invalid delivery status.")
            counts[f"docking_{status}"] += 1
        counts["docking_total"] = counts["docking_landed"] + counts["docking_rejected"]
        counts["used_docking_protocol"] = int(counts["docking_total"] > 0)

    if not isinstance(decision.get("memory_view"), list):
        for key in CONTEXT_COLUMNS[4:]:
            counts[key] = ERROR
        issues.append(ExportIssue("tasks.xlsx", "Decisions", _record(shared), "has_been_contacted", "Frozen decision memory is unavailable; contact before the decision cannot be established."))
        return counts
    agent_messages: set[tuple[str, str]] = set()
    broadcasts: set[tuple[str, str]] = set()
    unknown_broadcast = False
    for memory in decision["memory_view"]:
        if memory.get("direction") != "inbound" or memory.get("status") != "landed":
            continue
        sender_id = memory.get("source_agent_id")
        if sender_id is None:
            continue
        sender = identity(sender_id)
        if sender == owner:
            continue
        dp, tick = memory.get("decision_point"), memory.get("tick")
        if not isinstance(dp, int) or isinstance(dp, bool) or not isinstance(tick, int) or isinstance(tick, bool):
            raise ValueError("Inbound memory has invalid decision coordinates.")
        if (dp, tick) > (decision["decision_point"], decision["tick"]):
            continue
        # memory_event_id is stable across expanded memory fragments.
        event = memory.get("memory_event_id")
        if event is None:
            event = f"sequence:{memory.get('sequence')}"
            if memory.get("sequence") is None:
                raise ValueError("Inbound memory lacks an event identity for deduplication.")
        key = (sender, str(event))
        if sender in known_agents:
            agent_messages.add(key)
        elif sender in generators or str(memory.get("source_element_type", "")).casefold() == "generator":
            broadcasts.add(key)
        else:
            unknown_broadcast = True
    counts["incoming_agent_messages_before_decision"] = len(agent_messages)
    counts["has_been_contacted"] = int(bool(agent_messages))
    counts["incoming_broadcast_messages_before_decision"] = ERROR if unknown_broadcast else len(broadcasts)
    counts["received_broadcast_before_decision"] = 1 if broadcasts else ERROR if unknown_broadcast else 0
    if unknown_broadcast:
        issues.append(ExportIssue("tasks.xlsx", "Decisions", _record(shared), "incoming_broadcast_messages_before_decision", "An inbound sender is not a known agent and its generator identity cannot be established from the recorded execution. Broadcast count is unavailable."))
    return counts


def _index_source(payload: dict[str, Any], measurement: Mapping[str, Any], issues: list[ExportIssue]) -> SourceIndex:
    run_id = payload.get("run_id")
    if not isinstance(run_id, str) or not run_id or measurement.get("run_id") != run_id:
        raise ValueError("Simulation and Reflection measurement run IDs do not match.")
    agents = payload.get("agents")
    if not isinstance(agents, list):
        raise ValueError("Simulation agents must be an array.")
    tokens = [identity(a["agent_id"]) for a in agents]
    # Excel IDs are text. Refuse numeric/string identities that would collapse
    # onto the same exported join key rather than silently combining agents.
    names = [str(a["agent_id"]) for a in agents]
    if len(set(tokens)) != len(tokens) or len(set(names)) != len(names):
        raise ValueError("Agent identities are duplicated or ambiguous as Excel join keys.")
    colours = build_decision_colour_index(payload)
    raw_dockings = (payload.get("simulation_context") or {}).get("docking_protocol_table")
    dockings = None
    generators: set[str] = set()
    if raw_dockings is not None:
        unique: dict[str, Mapping[str, Any]] = {}
        for row in raw_dockings:
            key = str(row["docking_id"])
            if key in unique and unique[key] != row:
                raise ValueError("Conflicting duplicate docking records.")
            unique[key] = row
            # Producer-authored execution step names identify generator sends;
            # arbitrary unknown sender IDs alone are not classified as broadcasts.
            if str(row.get("step_id", "")).startswith("generator_") or row.get("execution_scope") == "generator":
                generators.add(identity(row["payload"]["sender_id"]))
        dockings = list(unique.values())
    tasks: dict[str, Mapping[str, Any]] = {}
    shared: dict[str, dict[str, Any]] = {}
    decisions: dict[str, dict[str, Any]] = {}
    natural_keys: set[tuple[Any, ...]] = set()
    for agent in sorted(agents, key=lambda a: str(a["agent_id"])):
        for decision in sorted(agent.get("decisions", []), key=lambda d: (d["decision_point"], d["tick"])):
            dp = _integer(decision["decision_point"], "decision_point")
            tick = _integer(decision["tick"], "tick")
            context = str(decision["decision_context_id"])
            key = (str(agent["agent_id"]), dp, tick)
            if key in natural_keys or context in decisions:
                raise ValueError("Ambiguous decision join: agent/decision_point/tick must be unique.")
            natural_keys.add(key)
            row = {"simulation_run_id": run_id, "agent_id": str(agent["agent_id"]), "agent_type": agent["agent_type"], "decision_point": dp, "tick": tick, "abm_colour": colours.get(context)}
            known_agents = {identity(value) for value in payload.get('_report_known_agent_ids', [])} or set(tokens)
            row.update(_context_metrics(agent, decision, known_agents=known_agents, dockings=dockings, generators=generators, issues=issues, shared=row))
            raw_tasks = decision.get("tasks", [])
            row.update(task_count=len(raw_tasks), completed_task_count=sum(t.get("status") == "completed" for t in raw_tasks), failed_task_count=sum(t.get("status") == "failed" for t in raw_tasks))
            ordinals: set[int] = set()
            for task in raw_tasks:
                ordinal = _integer(task["task_ordinal"], "task_ordinal", positive=True)
                if ordinal in ordinals:
                    raise ValueError("Duplicate task ordinal within a decision.")
                ordinals.add(ordinal)
                task_id = str(task["task_id"])
                source_key = f"{context}::{task_id}"
                if source_key in tasks:
                    raise ValueError("Duplicate source task identity.")
                tasks[source_key] = task
                shared[source_key] = {k: row[k] for k in (*KEYS, "agent_type", *CONTEXT_COLUMNS, "abm_colour")}
                shared[source_key]["task_number"] = ordinal
                prefix = f"task_{ordinal}_"
                row.update({prefix + key: value for key, value in {"title": task.get("title"), "kind": task.get("kind"), "content": task.get("instruction"), "status": task.get("status"), "available_outcomes": task.get("outcome_contract"), "pathways_supplied_count": len(task["pathways"]) if "pathways" in task else ERROR}.items()})
                for field in ("title", "kind", "content", "available_outcomes"):
                    if row[prefix + field] is None:
                        row[prefix + field] = ERROR
                        issues.append(ExportIssue("tasks.xlsx", "Decisions", _record(shared[source_key]), prefix + field, "This recorded assignment is missing its expected task field."))
                for key in ("key", "label", "raw"):
                    output_key = "text" if key == "raw" else key
                    value = (task.get("answer") or {}).get(key)
                    if value is None:
                        value = ERROR
                        issues.append(ExportIssue("tasks.xlsx", "Decisions", _record(shared[source_key]), prefix + "answer_" + output_key, "Recorded task failed or its answer field is unavailable."))
                    row[prefix + "answer_" + output_key] = value
                domains = set()
                for fact in task.get("profile_facts", []):
                    domain = str(fact["domain"])
                    if domain in domains:
                        raise ValueError("Duplicate profile field within a task.")
                    domains.add(domain)
                    row[prefix + "profile__" + domain] = fact.get("value")
                    row[prefix + "profile_role__" + domain] = fact.get("role")
            decisions[context] = row
    observation_sources: dict[str, str] = {}
    completed_sources = {k for k, t in tasks.items() if t.get("status") == "completed"}
    for obs in measurement.get("observations", []):
        context = obs["context"]
        source_key = f"{context['decision_context_id']}::{context['task_id']}"
        if source_key not in completed_sources or source_key in observation_sources.values():
            raise ValueError("Reflection observation does not uniquely resolve to a completed source task.")
        expected = shared[source_key]
        if (
            identity(obs["agent_id"]) != identity(next(a["agent_id"] for a in agents if str(a["agent_id"]) == expected["agent_id"]))
            or _normalized_text(obs["agent_type"], field="agent_type") != _normalized_text(expected["agent_type"], field="agent_type")
            or context["decision_point"] != expected["decision_point"]
            or context["tick"] != expected["tick"]
        ):
            raise ValueError("Reflection observation and Simulation task disagree on their join identifiers.")
        answer = tasks[source_key].get("answer") or {}
        if any(answer.get(key) != obs["realised_action"].get(key) for key in ("key", "label")):
            raise ValueError("Reflection outcome and completed Simulation task answer disagree.")
        observation_id = str(obs["observation_id"])
        if observation_id in observation_sources:
            raise ValueError("Duplicate Reflection observation.")
        observation_sources[observation_id] = source_key
    if set(observation_sources.values()) != completed_sources:
        raise ValueError("Reflection measurement does not cover every completed source task.")
    return SourceIndex(payload, tasks, shared, decisions, observation_sources)


def build_export_tables(*, record: Any, grounding_source: Path | Mapping[str, Any] | None = None, statistical_results: Mapping[str, Any] | None = None, repo_root: Path | None = None, predictor_catalogue=None, reference_numbers=None) -> ExportTables:
    """Build all analytical tables before any destination writes."""
    repo_root = repo_root or Path(__file__).resolve().parents[2]
    # Detach from session/store objects so export never changes frozen sources.
    payload, _ = extract_reflection_payload(record.uploaded_json)
    measurement = record.measurement
    from .reflection_run_store import ReflectionMeasurementDraftRecord
    result = None if isinstance(record, ReflectionMeasurementDraftRecord) else record.result
    if result is not None and (result.get("run_id") != measurement.get("run_id") or (result.get("measurement_sha256") and result["measurement_sha256"] != measurement.get("measurement_sha256"))):
        raise ValueError("Saved cohort result and measurement identities do not match.")
    output = ExportTables()
    source = _index_source(payload, measurement, output.issues)
    rows = list(source.decisions.values())
    task_numbers = sorted({t["task_ordinal"] for t in source.tasks.values()})
    headers = list(DECISION_COLUMNS)
    for n in task_numbers:
        prefix = f"task_{n}_"
        headers.extend(prefix + f for f in TASK_FIELDS[:-1])
        domains = sorted({key[len(prefix + "profile__"):] for row in rows for key in row if key.startswith(prefix + "profile__")})
        for name in domains:
            headers.extend((prefix + "profile__" + name, prefix + "profile_role__" + name))
        headers.append(prefix + TASK_FIELDS[-1])
        for source_key, task in source.tasks.items():
            if task["task_ordinal"] == n and "profile_facts" not in task:
                context = source_key.rsplit("::", 1)[0]
                for name in domains:
                    source.decisions[context][prefix + "profile__" + name] = ERROR
                    source.decisions[context][prefix + "profile_role__" + name] = ERROR
                output.issues.append(ExportIssue("tasks.xlsx", "Decisions", _record(source.shared[source_key]), prefix + "profile__*", "The recorded task has no supplied profile-evidence package."))
            if task["task_ordinal"] == n and "pathways" not in task:
                output.issues.append(ExportIssue("tasks.xlsx", "Decisions", _record(source.shared[source_key]), prefix + "pathways_supplied_count", "The task's supplied pathways are unavailable."))
    task_rows = [{**row, **{key: ("Yes" if row[key] else "No") if row[key] != ERROR else ERROR for key in FLAG_COLUMNS}} for row in rows]
    output.workbooks["tasks.xlsx"] = [make_sheet("Decisions", task_rows, "One row per simulation run, agent, decision point and tick. Task_N fields describe the assignment at recorded ordinal N.", keys=KEYS, columns=headers)]

    table = build_reflection_regression_table(reflection_run_id=record.run_id, uploaded_json=payload, measurement=measurement, predictor_catalogue=predictor_catalogue)
    predictor_names = tuple(table.predictor_definitions)
    # The underlying builder's sorted column order is the existing CSV contract.
    predictor_names = tuple(name for name in table.columns if name in table.predictor_definitions)
    label_rows = []
    recorded_states = {
        str(decision["decision_context_id"]): {(str(item.get("source", "")).casefold(), str(item.get("path", ""))) for item in decision.get("surroundings") or []}
        for agent in payload["agents"] for decision in agent.get("decisions", [])
    }
    for raw in table.rows:
        source_key = source.observation_sources[raw["observation_id"]]
        task = source.tasks[source_key]
        row = {**source.shared[source_key], "task_title": raw["task_title"], "answer_key": raw["action_key"], "answer_label": raw["action_label"], "available_outcomes": task.get("outcome_contract"), "reflection_profile_status": raw["reflection_profile_status"]}
        for name in predictor_names:
            value = raw[name]
            if value is None and table.state_predictor_sources.get(name) in recorded_states.get(raw["decision_context_id"], set()):
                value = ERROR
                output.issues.append(ExportIssue("labels.xlsx", "Labels", _record(row), name, "The source records this state field but its scalar measurement is unavailable."))
            if name.startswith("theme__") and table.predictor_agent_types.get(name) == raw["agent_type_id"] and raw["reflection_profile_status"] != "frozen":
                value = ERROR
            row[name] = value
        if raw["reflection_profile_status"] != "frozen":
            output.issues.append(ExportIssue("labels.xlsx", "Labels", _record(row), "theme__*", "High-level themes were not frozen for this task. Unavailable indicators are ERROR, not zero."))
        label_rows.append(row)
    for warning in table.warnings:
        output.issues.append(ExportIssue("labels.xlsx", "Labels", str(payload["run_id"]), "state__*", warning))
    output.workbooks["labels.xlsx"] = [make_sheet("Labels", label_rows, "One row per completed task; flags/indicators are numeric 1/0. Join full profiles by simulation_run_id and agent_id.", keys=TASK_KEYS, columns=(*LABEL_COLUMNS, *predictor_names), definitions=table.predictor_definitions, numeric_flags=True)]
    output.workbooks["profiles_pathways.xlsx"] = build_grounding_sheets(payload, repo_root=repo_root, grounding_source=grounding_source, issues=output.issues)
    from reflection_engine.Reflection_engine_main.result_export_charts import build_chart_sheets
    output.workbooks["chart_data.xlsx"] = build_chart_sheets(measurement=measurement, result=result, source=source, statistical_results=statistical_results or {}, issues=output.issues, reference_numbers=reference_numbers)
    output.workbooks["chart_data.xlsx"].append(make_sheet("Data issues", [asdict(issue) for issue in output.issues], "One row per detected data availability or representation issue. These are not additional analytical observations.", columns=("workbook", "sheet", "record", "field", "explanation"), definitions={"explanation": "Reason an expected value or chart is unavailable, and the affected scope."}))
    return output


def export_reflection_results(*, record: Any, destination: Path | str, grounding_source: Path | Mapping[str, Any] | None = None, statistical_results: Mapping[str, Any] | None = None, repo_root: Path | None = None, progress: Callable[[str], None] | None = None, _prepared_tables=None, include_interactions: bool = False, interaction_companion: Path | str | Mapping[str, Any] | None = None, cancel_check: Callable[[], None] | None = None) -> ReflectionExportResult:
    """Write checked workbooks and atomically publish a unique folder."""
    parent = Path(destination).expanduser().resolve(strict=True)
    if not parent.is_dir():
        raise NotADirectoryError("Select an existing destination folder.")
    if cancel_check is not None:
        cancel_check()
    if progress:
        progress("Preparing tables")
    from .dataset_reporting import IndexedReportRecord, indexed_export_tables
    if isinstance(record, IndexedReportRecord) and _prepared_tables is None:
        with indexed_export_tables(record, grounding_source=grounding_source, statistical_results=statistical_results,
                                   repo_root=repo_root, progress=progress) as tables:
            if not include_interactions and cancel_check is None:
                return export_reflection_results(
                    record=record,
                    destination=destination,
                    progress=progress,
                    _prepared_tables=tables,
                )
            return export_reflection_results(
                record=record,
                destination=destination,
                progress=progress,
                _prepared_tables=tables,
                include_interactions=include_interactions,
                interaction_companion=interaction_companion,
                cancel_check=cancel_check,
            )
    if _prepared_tables is None and record.measurement.get("schema") == "reflection_measurement_dataset.v1":
        from .dataset_measurement import export_dataset
        from .export_diagnostics import _accepts_kwarg
        if progress:
            progress("Preparing tables")
        if not include_interactions and cancel_check is None:
            exported = export_dataset(record.measurement, parent, unique_folder=True, progress=progress)
            return ReflectionExportResult(
                Path(exported["directory"]),
                tuple(map(Path, exported["files"])),
                exported["workbook_counts"],
                tuple(exported.get("issues", ())),
            )
        extra_kwargs: dict[str, Any] = {}
        if include_interactions:
            if not _accepts_kwarg(export_dataset, "extra_stage"):
                raise TypeError("dataset_measurement.export_dataset() got an unexpected keyword argument 'extra_stage'")
            def _stage_interactions(staging_dir: Path):
                from .interaction_export import WORKBOOK_NAME, export_interactions_workbook
                _, counts, ix_issues = export_interactions_workbook(
                    record,
                    staging_dir,
                    companion=interaction_companion,
                    progress=progress,
                    cancel_check=cancel_check,
                )
                converted = tuple(
                    ExportIssue(
                        WORKBOOK_NAME,
                        "Issues",
                        issue.source_ref or "",
                        issue.code,
                        issue.detail or "",
                    )
                    for issue in ix_issues
                )
                return WORKBOOK_NAME, counts, converted
            extra_kwargs["extra_stage"] = _stage_interactions
        if cancel_check is not None:
            if not _accepts_kwarg(export_dataset, "cancel_check"):
                raise TypeError("dataset_measurement.export_dataset() got an unexpected keyword argument 'cancel_check'")
            extra_kwargs["cancel_check"] = cancel_check
        exported = export_dataset(
            record.measurement,
            parent,
            unique_folder=True,
            progress=progress,
            **extra_kwargs,
        )
        return ReflectionExportResult(
            Path(exported["directory"]),
            tuple(map(Path, exported["files"])),
            exported["workbook_counts"],
            tuple(exported.get("issues", ())),
        )
    tables = _prepared_tables if _prepared_tables is not None else build_export_tables(record=record, grounding_source=grounding_source, statistical_results=statistical_results, repo_root=repo_root)
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(record.run_id)).strip("._")[:160]
    if not name:
        raise ValueError("Reflection ID is unavailable.")
    base = f"charts_reflection_{name}"
    temporary = Path(tempfile.mkdtemp(prefix=".reflection_export_", dir=parent))
    reservation: Path | None = None
    try:
        expected_files: list[str] = list(tables.workbooks.keys())
        row_counts: dict[str, dict[str, int]] = {}
        all_issues: list[ExportIssue] = list(tables.issues)
        for filename, sheets in tables.workbooks.items():
            if cancel_check is not None:
                cancel_check()
            if progress:
                progress(f"Saving {filename}")
            write_workbook(temporary / filename, sheets)
            row_counts[filename] = {sheet.name: len(sheet.rows) for sheet in sheets}
        if include_interactions:
            from .interaction_export import WORKBOOK_NAME, export_interactions_workbook
            _, ix_counts, ix_issues = export_interactions_workbook(
                record,
                temporary,
                companion=interaction_companion,
                progress=progress,
                cancel_check=cancel_check,
            )
            expected_files.append(WORKBOOK_NAME)
            row_counts[WORKBOOK_NAME] = ix_counts
            all_issues.extend(
                ExportIssue(
                    WORKBOOK_NAME,
                    "Issues",
                    issue.source_ref or "",
                    issue.code,
                    issue.detail or "",
                )
                for issue in ix_issues
            )
        if progress:
            progress("Checking results")
        if set(path.name for path in temporary.iterdir()) != set(expected_files):
            raise ValueError("The export folder does not contain exactly the requested workbooks.")
        if progress:
            progress("Publishing results")
        # A reservation file serializes exporters choosing the same sibling.
        # The destination itself appears only when every file has passed checks.
        sequence = 1
        while True:
            target = parent / (base if sequence == 1 else f"{base}_{sequence}")
            lock = parent / f".{target.name}.lock"
            if target.exists():
                sequence += 1
                continue
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                sequence += 1
                continue
            os.close(fd)
            reservation = lock
            if target.exists():
                lock.unlink()
                reservation = None
                sequence += 1
                continue
            os.rename(temporary, target)
            break
        return ReflectionExportResult(
            target,
            tuple(target / filename for filename in expected_files),
            row_counts,
            tuple(all_issues),
        )
    finally:
        if reservation is not None:
            reservation.unlink(missing_ok=True)
        if temporary.exists():
            shutil.rmtree(temporary)
