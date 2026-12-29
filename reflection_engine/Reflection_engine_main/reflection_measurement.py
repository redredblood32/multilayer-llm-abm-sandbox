"""Reflection Engine v3 symbolic measurement and exact cohort construction.

The v3 boundary is deliberately independent from the retained v2 numerical
and topology pipeline.  It reuses the validated v2 upload normalizer and
atomic/high-level LLM agents, but scopes both LLM stages by the simulated
``agent_type`` and never constructs vectors, clusters, dominance measures, or
flags.
"""

from __future__ import annotations

from reflection_engine.Reflection_engine_main.llm.provider_recovery import (
    gather_settled, provider_attempt,
)

import asyncio
from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import inspect
import json
import re
import time
import unicodedata
from typing import Any, Callable

from reflection_engine.Reflection_engine_main.comparability_ingestion import (
    build_comparability_index,
    extract_reflection_payload,
)
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    PRIMARY_REFLECTION_LLM_ROLE,
    llm_options_for_role,
    llm_options_from_reflection_configuration,
)
from reflection_engine.Reflection_engine_main.processing.answer_signal_processing import (
    process_atomic_signals,
    process_atomic_signals_async,
)
from reflection_engine.Reflection_engine_main.processing.hierarchical_consolidator import (
    HierarchicalMapReduceConsolidator,
    policy_from_options,
)
from reflection_engine.Reflection_engine_main.reflection_failure import (
    ReflectionFailure,
    ReflectionFailureError,
)
from reflection_engine.Reflection_engine_main.reflection_execution_control import (
    ReflectionCancellationRequested,
)
from reflection_engine.Reflection_engine_main.reflection_source_status import (
    classify_reflection_source_statuses,
)
from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import (
    AsyncRequestLimiter,
    merged_limiter_snapshots,
    notify_progress,
    open_reflection_async_sessions,
    reflection_async_execution_enabled,
    reflection_role_concurrency,
)
from reflection_engine.Reflection_engine_main.v2_contract import (
    V2RunContext,
    answer_ledger_rows,
    chain_step_rows,
    direct_carryover_rows,
    evidence_catalog_rows,
    normalize_v2_payload,
)
from reflection_engine.Reflection_engine_main.terminal_logger import (
    ReflectionTerminalLogger,
    coerce_terminal_logger,
    error_fields,
)


MEASUREMENT_SCHEMA_VERSION = "reflection_measurement"
CONTROLLED_COHORT_SCHEMA_VERSION = "reflection_controlled_cohorts"
V3_TABLE_SCHEMA_VERSION = "reflection_symbolic_tables"
IDENTITY_DIGEST_LENGTH = 24

CONTEXT_CONTROL_FIELDS = (
    "decision_point",
    "abm_colour",
    "contacted_before_decision",
    "routed_task_id",
    "action_space_id",
)
DEFAULT_CONTEXT_CONTROLS: dict[str, bool] = {
    "decision_point": True,
    "abm_colour": True,
    "contacted_before_decision": False,
    "routed_task_id": True,
    "action_space_id": True,
}

_CONFIGURATION_FIELDS = {
    "run_id",
    "agent_type",
    "context_controls",
    "controlled_highlevel_ids",
    "configuration_id",
    "configuration_sha256",
}
_SEMANTIC_DIRECTIONS = {"positive", "negative", "mixed"}


class ReflectionMeasurementError(ValueError):
    """Raised when a v3 measurement or control request is invalid."""


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise ReflectionMeasurementError("value must be finite JSON") from exc


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ReflectionMeasurementError("identity input must be finite JSON") from exc


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _normalized_text(value: Any, *, field: str) -> str:
    if not isinstance(value, str):
        raise ReflectionMeasurementError(f"{field} must be non-empty text")
    text = unicodedata.normalize("NFKC", value)
    text = " ".join(text.split()).strip()
    if not text:
        raise ReflectionMeasurementError(f"{field} must be non-empty text")
    return text.casefold()


def _display_text(value: Any, *, field: str) -> str:
    if not isinstance(value, str):
        raise ReflectionMeasurementError(f"{field} must be non-empty text")
    text = " ".join(unicodedata.normalize("NFKC", value).split()).strip()
    if not text:
        raise ReflectionMeasurementError(f"{field} must be non-empty text")
    return text


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def _display_id(prefix: str, digest: str) -> str:
    return f"{prefix}_{digest[:IDENTITY_DIGEST_LENGTH]}"


def _register_truncated_id(
    registry: dict[str, str],
    displayed_id: str,
    digest: str,
) -> None:
    prior = registry.setdefault(displayed_id, digest)
    if prior != digest:
        raise ReflectionMeasurementError(
            f"Truncated identity collision detected for {displayed_id!r}"
        )


def _notify(
    callback: Callable[[dict[str, Any]], Any] | None,
    *,
    phase: str,
    step: str,
    completed: int = 0,
    total: int = 0,
    detail: str = "",
    **metadata: Any,
) -> None:
    if callback is None:
        return
    result = callback(
        {
            "phase": phase,
            "step": step,
            "completed": int(completed),
            "total": int(total),
            "detail": str(detail or ""),
            **metadata,
        }
    )
    if inspect.isawaitable(result):
        close = getattr(result, "close", None)
        if callable(close):
            close()
        raise TypeError(
            "run_reflection_measurement requires a synchronous progress callback"
        )


async def _notify_async(
    callback: Callable[[dict[str, Any]], Any] | None,
    *,
    phase: str,
    step: str,
    completed: int = 0,
    total: int = 0,
    detail: str = "",
    **metadata: Any,
) -> None:
    await notify_progress(
        callback,
        {
            "phase": phase,
            "step": step,
            "completed": int(completed),
            "total": int(total),
            "detail": str(detail or ""),
            **metadata,
        },
    )


def _llm_options(
    llm_configuration: dict[str, Any] | None,
    llm_options: dict[str, Any] | None,
    *,
    terminal_logger: ReflectionTerminalLogger | None = None,
) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if llm_configuration is not None:
        options.update(llm_options_from_reflection_configuration(llm_configuration))
    options.update(dict(llm_options or {}))
    from .labelling_codebook import codebook_from_options
    codebook = codebook_from_options(options)
    if codebook:
        options["_labelling_codebook"] = codebook
    options["_terminal_logger"] = coerce_terminal_logger(
        terminal_logger or options.get("_terminal_logger")
    )
    return options


def _agent_type_records(observations: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    labels: dict[str, set[str]] = defaultdict(set)
    for observation in observations:
        display = _display_text(
            observation.get("agent_type"), field="observation.agent_type"
        )
        normalized = _normalized_text(display, field="observation.agent_type")
        labels[normalized].add(display)

    id_registry: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    for normalized in sorted(labels):
        digest = _sha256(
            {
                "algorithm": "simulated_agent_type_identity.v3",
                "normalized_agent_type": normalized,
            }
        )
        agent_type_id = _display_id("AT", digest)
        _register_truncated_id(id_registry, agent_type_id, digest)
        records.append(
            {
                "agent_type_id": agent_type_id,
                "agent_type_sha256": digest,
                "agent_type": sorted(labels[normalized], key=str.casefold)[0],
                "normalized_agent_type": normalized,
            }
        )
    return records


def _scope_context(
    context: V2RunContext,
    type_records: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    by_normalized = {row["normalized_agent_type"]: row for row in type_records}
    scopes: dict[str, dict[str, Any]] = {}
    for unit in context.answer_units:
        normalized = _normalized_text(unit.agent_type, field="observation.agent_type")
        if normalized not in by_normalized:
            continue
        record = by_normalized[normalized]
        scope_id = f"scope::{record['agent_type_id']}"
        unit.cohort_id = scope_id
        unit.comparison_group_id = scope_id
        scopes.setdefault(normalized, {**record, "scope_id": scope_id})
    return scopes


def _v3_simulation_tool_rows(
    execution: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Freeze persisted Simulation docking/tool results for read-only views."""

    simulation_context = execution.get("simulation_context")
    if simulation_context is None:
        return []
    if not isinstance(simulation_context, Mapping):
        raise ReflectionMeasurementError("simulation_context must be an object")
    raw_rows = simulation_context.get("simulation_tool_call_table", [])
    if raw_rows is None:
        return []
    if not isinstance(raw_rows, list):
        raise ReflectionMeasurementError(
            "simulation_context.simulation_tool_call_table must be an array"
        )
    rows: list[dict[str, Any]] = []
    for index, raw_row in enumerate(raw_rows):
        if not isinstance(raw_row, Mapping):
            raise ReflectionMeasurementError(
                "simulation_context.simulation_tool_call_table"
                f"[{index}] must be an object"
            )
        rows.append(dict(raw_row))
    return _json_copy(rows)


def _v3_harness_trace_rows(
    execution: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Freeze persisted, sanitized Simulation sub-agent I/O projections."""

    simulation_context = execution.get("simulation_context")
    if simulation_context is None:
        return []
    if not isinstance(simulation_context, Mapping):
        raise ReflectionMeasurementError("simulation_context must be an object")
    raw_rows = simulation_context.get("harness_trace_table", [])
    if raw_rows is None:
        return []
    if not isinstance(raw_rows, list):
        raise ReflectionMeasurementError(
            "simulation_context.harness_trace_table must be an array"
        )
    rows: list[dict[str, Any]] = []
    for index, raw_row in enumerate(raw_rows):
        if not isinstance(raw_row, Mapping):
            raise ReflectionMeasurementError(
                f"simulation_context.harness_trace_table[{index}] must be an object"
            )
        rows.append(dict(raw_row))
    return _json_copy(rows)


def _v3_docking_protocol_rows(
    execution: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Freeze required raw docking provenance; an empty table means no events."""

    simulation_context = execution.get("simulation_context")
    if simulation_context is None:
        return []
    if not isinstance(simulation_context, Mapping):
        raise ReflectionMeasurementError("simulation_context must be an object")
    if "docking_protocol_table" not in simulation_context:
        return []
    raw_rows = simulation_context.get("docking_protocol_table")
    if not isinstance(raw_rows, list):
        raise ReflectionMeasurementError(
            "simulation_context.docking_protocol_table must be an array"
        )
    rows: list[dict[str, Any]] = []
    for index, raw_row in enumerate(raw_rows):
        if not isinstance(raw_row, Mapping):
            raise ReflectionMeasurementError(
                f"simulation_context.docking_protocol_table[{index}] must be an object"
            )
        rows.append(dict(raw_row))
    return _json_copy(rows)


def _v3_provenance(
    context: V2RunContext,
    execution: Mapping[str, Any],
    book=None,
) -> dict[str, list[dict[str, Any]]]:
    tables = {
        "evidence_catalog_table": evidence_catalog_rows(context),
        "chain_step_table": chain_step_rows(context),
        "answer_ledger_table": answer_ledger_rows(context),
        "direct_carryover_table": direct_carryover_rows(context),
        "simulation_tool_call_table": _v3_simulation_tool_rows(execution),
        "harness_trace_table": _v3_harness_trace_rows(execution),
    }
    if book:
        routing = {}
        for unit in context.answer_units:
            if unit.status != "ready":
                continue
            for step in unit.chain_steps:
                routing[step.chain_step_id] = book.routing_record(step)
        for row in tables["chain_step_table"]:
            row.update(routing.get(row["chain_step_id"], {}))
    tables["docking_protocol_table"] = _v3_docking_protocol_rows(execution)
    for rows in tables.values():
        for row in rows:
            row.pop("table_schema_version", None)
            row["table_schema"] = V3_TABLE_SCHEMA_VERSION
            row.pop("comparison_group_id", None)
            row.pop("cohort_id", None)
    return _json_copy(tables)


def _scope_signal_groups(
    signals: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for signal in signals:
        by_scope[str(signal.get("comparison_group_id") or "")].append(
            dict(signal)
        )
    return by_scope


def _source_span_identity(signal: Mapping[str, Any]) -> tuple[str, str]:
    identity = {
        "algorithm": "symbolic_source_span.v3",
        "signal_id": signal["signal_id"],
        "source_ref_id": signal["source_ref_id"],
        "source_start": signal["source_start"],
        "source_end": signal["source_end"],
    }
    if "evidence_occurrences" in signal:
        # Different citations can point to the same range of a shared source.
        identity["evidence_ref_id"] = signal["evidence_ref_id"]
    digest = _sha256(identity)
    return _display_id("SPAN", digest), digest


def _signal_span_sources(signal):
    return [{**signal, **part} for part in signal.get("evidence_occurrences", [{}])]


def _hierarchical_signal_rows(
    signals: Sequence[Mapping[str, Any]],
    scope: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for signal in signals:
        span_ids = [_source_span_identity(part)[0] for part in _signal_span_sources(signal)]
        row = _json_copy(signal)
        row.pop("evidence_occurrences", None)
        row.update(
            {
                "observation_id": signal["answer_unit_id"],
                "agent_type_id": scope["agent_type_id"],
                "label": signal["local_label"],
                "direction": signal["semantic_label"],
                "signal_type": signal["normalized_family"],
                "source_span_ids": span_ids,
            }
        )
        rows.append(row)
    return rows


def _hierarchical_attempts(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    attempts: list[dict[str, Any]] = []
    for event in result.get("attempt_events", []) or []:
        if not isinstance(event, Mapping):
            continue
        attempts.append(
            {
                "attempt_index": event.get("attempt_index"),
                "attempt_total": event.get("attempt_total"),
                "retry_cycle": event.get("retry_cycle"),
                "comparison_group_id": "",
                "hierarchy_stage": event.get("hierarchy_stage"),
                "hierarchy_level": event.get("hierarchy_level"),
                "bundle_id": event.get("bundle_id"),
                "ok": event.get("status") == "ok",
                "status": event.get("status"),
                "error": event.get("error", ""),
                "base_input_token_count": event.get("base_input_token_count"),
                "repair_input_token_count": event.get("repair_input_token_count"),
                "total_rendered_input_token_count": event.get(
                    "total_rendered_input_token_count"
                ),
            }
        )
    return attempts


def _consolidation_failure(
    consolidated: Mapping[str, Any],
    scope: Mapping[str, Any],
) -> ReflectionFailure:
    raw = consolidated.get("failure")
    if isinstance(raw, Mapping):
        failure = ReflectionFailure.from_mapping(raw)
        if failure.agent_type_id:
            return failure
        return ReflectionFailure(
            **{
                **failure.to_dict(),
                "agent_type_id": str(scope.get("agent_type_id") or ""),
            }
        )
    return ReflectionFailure(
        code="consolidation_nonconvergent",
        phase="consolidation",
        recoverable=False,
        user_message=(
            f"Theme grouping stopped for {scope.get('agent_type') or 'an Agent type'}."
        ),
        technical_detail="missing_structured_consolidation_failure",
        agent_type_id=str(scope.get("agent_type_id") or ""),
    )


def _scope_checkpoint_payload(
    consolidated: Mapping[str, Any],
    attempts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Keep semantic scope data and concise attempt facts, never bundle evidence."""

    semantic = _json_copy(consolidated)
    for field in ("raw_responses", "checkpoints", "attempt_events"):
        semantic.pop(field, None)
    concise_attempts = [
        {
            key: row.get(key)
            for key in (
                "attempt_index",
                "attempt_total",
                "retry_cycle",
                "hierarchy_stage",
                "hierarchy_level",
                "bundle_id",
                "ok",
                "status",
                "error",
                "base_input_token_count",
                "repair_input_token_count",
                "total_rendered_input_token_count",
            )
        }
        for row in attempts
        if isinstance(row, Mapping)
    ]
    return {
        "consolidated": semantic,
        "attempts": concise_attempts,
        "attempt_summary": {
            "provider_calls": len(concise_attempts),
            "invalid_calls": sum(not bool(row.get("ok")) for row in concise_attempts),
        },
        "error": "",
    }


def _hydrate_scope_bundle_evidence(
    consolidated: dict[str, Any],
    execution_checkpoint: Any,
    *,
    run_id: str,
    agent_type_id: str,
    policy_sha256: str,
) -> dict[str, Any]:
    """Reattach protected bundle evidence without duplicating it in the scope."""

    safe = lambda value: re.sub(  # noqa: E731 - mirrors checkpoint path policy
        r"[^A-Za-z0-9_.-]+", "_", str(value)
    ).strip("._")[:180] or "checkpoint"
    root = (
        execution_checkpoint.consolidation_dir
        / safe(run_id)
        / safe(agent_type_id)
        / safe(policy_sha256)
    )
    records: list[dict[str, Any]] = []
    if root.exists():
        for path in sorted(root.glob("*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if (
                isinstance(record, dict)
                and record.get("policy_sha256") == policy_sha256
            ):
                records.append(record)
    unique = {_sha256(record): record for record in records}
    checkpoints = sorted(
        unique.values(),
        key=lambda record: (
            str(record.get("kind", "")),
            str(record.get("stage", "")),
            int(
                record.get(
                    "hierarchy_level",
                    record.get("manifest", {}).get("level", 0),
                )
                or 0
            ),
            str(record.get("manifest", {}).get("bundle_id", "")),
        ),
    )
    hydrated = _json_copy(consolidated)
    hydrated["checkpoints"] = checkpoints
    hydrated["raw_responses"] = [
        {
            key: _json_copy(value)
            for key, value in record.items()
            if key
            not in {
                "kind",
                "stage",
                "input_sha256",
                "policy_sha256",
                "status",
            }
        }
        for record in checkpoints
        if record.get("kind") == "raw_response"
        and "raw_response" in record
    ]
    return hydrated


def _atomic_attempt_facts(events: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Count provider attempts once even when a batch attempt has item rows."""

    attempts: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    for row in events:
        if row.get("phase") != "atomic_labeling":
            continue
        work_id = str(
            row.get("atomic_batch_id")
            or row.get("chain_step_id")
            or row.get("observation_id")
            or row.get("answer_unit_id")
            or "atomic"
        )
        key = (str(row.get("source_execution_id") or ""),work_id,int(row.get("attempt_index") or 0))
        attempts[key].add(str(row.get("status") or ""))
    return {
        "submitted": len(attempts),
        "retries": sum("retry" in statuses for statuses in attempts.values()),
        "failed": sum("failed" in statuses for statuses in attempts.values()),
        "attempts_failed": sum(
            bool({"retry", "failed"}.intersection(statuses))
            for statuses in attempts.values()
        ),
        "succeeded": sum("ok" in statuses for statuses in attempts.values()),
    }


def _grouping_activity(scope, activity, level=0, completed=0, total=None):
    return {
        "agent_type_id": scope["agent_type_id"], "agent_type": scope["agent_type"],
        "activity": activity, "level": level, "completed": completed, "total": total,
    }


def _semantic_tables_sync(
    context: V2RunContext,
    scopes: dict[str, dict[str, Any]],
    options: dict[str, Any],
    progress_callback: Callable[[dict[str, Any]], Any] | None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    logger = coerce_terminal_logger(options.get("_terminal_logger"))
    execution_checkpoint = options.get("_execution_checkpoint")
    ready_units = [unit for unit in context.answer_units if unit.status == "ready"]
    segment_count = sum(len(unit.chain_steps) for unit in ready_units)
    atomic_started_at = time.perf_counter()
    logger.sync.info(
        "stage_started",
        stage="atomic_decomposition",
        observations=len(ready_units),
        segments=segment_count,
    )
    atomic = process_atomic_signals(
        context,
        llm_options=llm_options_for_role(options, "signal_decomposition"),
    )
    attempt_facts = _atomic_attempt_facts(atomic.event_rows)
    failed_units = sum(unit.status == "rejected" for unit in context.answer_units)
    logger.sync.info(
        "stage_completed",
        stage="atomic_decomposition",
        result="success",
        disposition="with_semantic_failures" if failed_units else "complete",
        work_total=segment_count,
        provider_attempts_submitted=attempt_facts["submitted"],
        retries=attempt_facts["retries"],
        request_attempts_failed=attempt_facts["attempts_failed"],
        signals=len(atomic.signal_rows),
        duration_ms=round((time.perf_counter() - atomic_started_at) * 1000.0, 3),
    )
    ready_units = [unit for unit in context.answer_units if unit.status == "ready"]
    _notify(
        progress_callback,
        phase="profiles",
        step="decompose",
        completed=len(ready_units),
        total=len(ready_units),
        detail=(options["_labelling_codebook"].progress_detail(ready_units) if options.get("_labelling_codebook")
                    else f"{len(ready_units)} realised responses decomposed"),
    )

    signals = [_json_copy(row) for row in atomic.signal_rows]
    by_scope = _scope_signal_groups(signals)
    outcomes: dict[
        str,
        tuple[dict[str, Any], list[dict[str, Any]], str],
    ] = {}
    scope_by_id = {scope["scope_id"]: scope for scope in scopes.values()}
    consolidation_options = llm_options_for_role(options, "consolidation")
    if execution_checkpoint is not None:
        consolidation_options["hierarchical_checkpoint_dir"] = str(
            execution_checkpoint.consolidation_dir
        )
    consolidation_compatibility_sha256 = policy_from_options(
        consolidation_options
    ).compatibility_sha256()
    consolidation_started_at = time.perf_counter()
    logger.sync.info(
        "stage_started",
        stage="high_level_consolidation",
        agent_types=len(by_scope),
        signals=len(signals),
    )
    consolidation_submitted = 0
    consolidation_retries = 0
    completed_scopes = 0
    _notify(progress_callback, phase="profiles", step="consolidate", completed=0, total=len(by_scope))
    for index, scope_id in enumerate(sorted(by_scope), start=1):
        scope = scope_by_id[scope_id]
        def report_grouping(activity, level=0, completed=0, total=None):
            _notify(progress_callback, phase="profiles", step="consolidate",
                    completed=completed_scopes, total=len(by_scope),
                    grouping=_grouping_activity(scope, activity, level, completed, total))

        report_grouping("preparing")
        scope_signals = sorted(
            by_scope[scope_id],
            key=lambda row: (
                str(row["answer_unit_id"]),
                int(row["emergence_rank"]),
                str(row["signal_id"]),
            ),
        )
        logger.sync.debug(
            "work_started",
            stage="high_level",
            group_id=scope_id,
            work_started=f"{index}/{len(by_scope)}",
            agent_type=scope["agent_type"],
            agent_type_id=scope["agent_type_id"],
            signals=len(scope_signals),
        )
        scope_input_sha256 = _sha256(
            {
                "algorithm": "reflection_consolidation_scope_checkpoint.v3",
                "scope": scope,
                "signals": scope_signals,
                "hierarchical": True,
                "consolidation_compatibility_sha256": (
                    consolidation_compatibility_sha256
                ),
            }
        )
        cached_scope = (
            execution_checkpoint.load_scope(scope_id, scope_input_sha256)
            if execution_checkpoint is not None
            else None
        )
        if isinstance(cached_scope, Mapping):
            consolidated = _json_copy(cached_scope.get("consolidated") or {})
            if execution_checkpoint is not None:
                consolidated = _hydrate_scope_bundle_evidence(
                    consolidated,
                    execution_checkpoint,
                    run_id=context.run_id,
                    agent_type_id=str(scope["agent_type_id"]),
                    policy_sha256=consolidation_compatibility_sha256,
                )
            attempts = _json_copy(cached_scope.get("attempts") or [])
            error = ""
        else:
            try:
                hierarchy_signals = _hierarchical_signal_rows(scope_signals, scope)
                consolidated = HierarchicalMapReduceConsolidator(
                    llm_options={**consolidation_options, "grouping_progress_callback": report_grouping}
                ).consolidate(
                    run_id=context.run_id,
                    agent_type=scope["agent_type"],
                    agent_type_id=scope["agent_type_id"],
                    normalized_agent_type=scope["normalized_agent_type"],
                    signals=hierarchy_signals,
                    known_observation_ids=[
                        str(row["observation_id"]) for row in hierarchy_signals
                    ],
                    source_span_owners={
                        str(span_id): str(row["observation_id"])
                        for row in hierarchy_signals
                        for span_id in row["source_span_ids"]
                    },
                )
                attempts = _hierarchical_attempts(consolidated)
                if consolidated.get("ok") is not True:
                    raise ReflectionFailureError(
                        _consolidation_failure(consolidated, scope)
                    )
                error = ""
            except (ReflectionFailureError, ReflectionCancellationRequested):
                logger.sync.info(
                    "work_failed",
                    stage="high_level",
                    group_id=scope_id,
                    result="failure",
                    agent_type=scope["agent_type"],
                    agent_type_id=scope["agent_type_id"],
                    error_type="structured_consolidation_failure",
                )
                raise
            except Exception as exc:
                raise ReflectionFailureError(
                    ReflectionFailure(
                        code="execution_error",
                        phase="consolidation",
                        recoverable=False,
                        user_message=(
                            f"Theme grouping stopped for {scope['agent_type']}."
                        ),
                        technical_detail=type(exc).__name__,
                        agent_type_id=str(scope["agent_type_id"]),
                    )
                ) from exc
            if execution_checkpoint is not None:
                execution_checkpoint.save_scope(
                    scope_id,
                    scope_input_sha256,
                    _scope_checkpoint_payload(consolidated, attempts),
                )
        consolidation_submitted += len(attempts)
        consolidation_retries += sum(not row.get("ok") for row in attempts[:-1])
        outcomes[scope_id] = (consolidated, attempts, error)
        completed_scopes += 1
        logger.sync.info(
            "work_completed" if not error else "work_failed",
            stage="high_level",
            group_id=scope_id,
            result="success" if not error else "failure",
            agent_type=scope["agent_type"],
            agent_type_id=scope["agent_type_id"],
            attempts=len(attempts),
            categories=len(consolidated["categories"]),
            mappings=len(consolidated["mappings"]),
            error_type="response_validation" if error else "",
        )
        _notify(
            progress_callback,
            phase="profiles",
            step="consolidate",
            completed=completed_scopes,
            total=len(by_scope),
            detail=f"{scope['agent_type']} labels consolidated",
        )

    if execution_checkpoint is not None:
        consolidation_stage_input = _sha256(
            {
                "algorithm": "reflection_consolidation_stage_checkpoint.v2",
                "signals": signals,
                "scopes": [scope_by_id[key] for key in sorted(by_scope)],
                "consolidation_compatibility_sha256": (
                    consolidation_compatibility_sha256
                ),
            }
        )
        execution_checkpoint.save_work(
            "consolidation_stage",
            "complete",
            consolidation_stage_input,
            {"scope_ids": sorted(by_scope)},
            status="complete",
        )

    tables, failures = _reduce_semantic_tables(context, scopes, atomic, outcomes)
    _require_usable_consolidation(by_scope, failures)
    logger.sync.info(
        "stage_completed",
        stage="high_level_consolidation",
        result="success",
        disposition="with_semantic_failures" if failures else "complete",
        logical_groups=len(by_scope),
        provider_attempts_submitted=consolidation_submitted,
        retries=consolidation_retries,
        work_succeeded=len(by_scope) - len(failures),
        work_failed=len(failures),
        categories=len(tables["high_level_category_table"]),
        mappings=len(tables["low_to_high_mapping_table"]),
        duration_ms=round(
            (time.perf_counter() - consolidation_started_at) * 1000.0,
            3,
        ),
    )
    return tables, failures


async def _semantic_tables_async(
    context: V2RunContext,
    scopes: dict[str, dict[str, Any]],
    options: dict[str, Any],
    progress_callback: Callable[[dict[str, Any]], Any] | None,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, str],
    dict[str, int],
]:
    logger = coerce_terminal_logger(options.get("_terminal_logger"))
    execution_checkpoint = options.get("_execution_checkpoint")
    atomic_concurrency = reflection_role_concurrency(
        options, "signal_decomposition"
    )
    consolidation_concurrency = reflection_role_concurrency(
        options, "consolidation"
    )
    # Independent per-stage ceilings: the hard barrier below guarantees the
    # two semaphores are never contended across stages at the same time.
    atomic_limiter = AsyncRequestLimiter(
        atomic_concurrency, terminal_logger=logger
    )
    consolidation_limiter = AsyncRequestLimiter(
        consolidation_concurrency, terminal_logger=logger
    )
    ready_units = [unit for unit in context.answer_units if unit.status == "ready"]
    segment_count = sum(len(unit.chain_steps) for unit in ready_units)
    atomic_started_at = time.perf_counter()
    logger.async_channel.info(
        "stage_started",
        stage="atomic_decomposition",
        observations=len(ready_units),
        segments=segment_count,
        concurrency=atomic_concurrency,
    )

    async def atomic_progress(event: dict[str, Any]) -> None:
        if event.get("phase") != "atomic":
            return
        completed = int(event.get("completed", 0) or 0)
        total = int(event.get("total", 0) or 0)
        await _notify_async(
            progress_callback,
            phase="profiles",
            step="decompose",
            completed=completed,
            total=total,
            detail=f"{completed} of {total} realised responses decomposed",
        )

    async with open_reflection_async_sessions(options) as sessions:
        # HARD STAGE BARRIER: decomposition fully completes before any
        # consolidation task is created, inside the pooled session context.
        atomic = await process_atomic_signals_async(
            context,
            llm_options=llm_options_for_role(options, "signal_decomposition"),
            limiter=atomic_limiter,
            async_session=sessions.get("signal_decomposition"),
            progress_callback=atomic_progress,
        )
        atomic_snapshot = atomic_limiter.snapshot()
        failed_units = sum(unit.status == "rejected" for unit in context.answer_units)
        logger.async_channel.info(
            "stage_completed",
            stage="atomic_decomposition",
            result="success",
            disposition="with_semantic_failures" if failed_units else "complete",
            work_scheduled=segment_count,
            work_succeeded=segment_count - sum(
                row.get("status") == "failed"
                for row in atomic.event_rows
                if row.get("phase") == "atomic_labeling"
            ),
            work_failed=sum(
                row.get("status") == "failed"
                for row in atomic.event_rows
                if row.get("phase") == "atomic_labeling"
            ),
            provider_attempts_submitted=atomic_snapshot["requests_submitted"],
            request_attempts_failed=atomic_snapshot["request_attempts_failed"],
            retries=atomic_snapshot["retries"],
            max_active=atomic_snapshot["max_active"],
            signals=len(atomic.signal_rows),
            duration_ms=round((time.perf_counter() - atomic_started_at) * 1000.0, 3),
        )
        await _notify_async(
            progress_callback,
            phase="profiles",
            step="decompose",
            completed=len(ready_units),
            total=len(ready_units),
            detail=(options["_labelling_codebook"].progress_detail(ready_units) if options.get("_labelling_codebook")
                    else f"{len(ready_units)} realised responses decomposed"),
        )

        signals = [_json_copy(row) for row in atomic.signal_rows]
        by_scope = _scope_signal_groups(signals)
        scope_by_id = {scope["scope_id"]: scope for scope in scopes.values()}
        consolidation_options = llm_options_for_role(options, "consolidation")
        if execution_checkpoint is not None:
            consolidation_options["hierarchical_checkpoint_dir"] = str(
                execution_checkpoint.consolidation_dir
            )
        consolidation_compatibility_sha256 = policy_from_options(
            consolidation_options
        ).compatibility_sha256()
        completed_scopes = 0
        consolidation_started_at = time.perf_counter()
        logger.async_channel.info(
            "stage_started",
            stage="high_level_consolidation",
            logical_groups=len(by_scope),
            agent_types=len(by_scope),
            signals=len(signals),
            concurrency=consolidation_concurrency,
        )
        submitted_before = consolidation_limiter.requests_submitted
        failed_before = consolidation_limiter.request_attempts_failed
        retries_before = consolidation_limiter.retries

        # Parallel types share one card. Keep the first active type visible
        # until it finishes, then display the next type at its latest milestone.
        active_groups = {}

        async def consolidate_scope(
            scope_id: str,
        ) -> tuple[
            str,
            tuple[dict[str, Any], list[dict[str, Any]], str],
        ]:
            nonlocal completed_scopes
            scope = scope_by_id[scope_id]
            async def report_grouping(activity, level=0, completed=0, total=None):
                active_groups[scope_id] = _grouping_activity(scope, activity, level, completed, total)
                if next(iter(active_groups)) == scope_id:
                    await _notify_async(progress_callback, phase="profiles", step="consolidate",
                                        completed=completed_scopes, total=len(by_scope),
                                        grouping=active_groups[scope_id])

            await report_grouping("preparing")
            scope_signals = sorted(
                by_scope[scope_id],
                key=lambda row: (
                    str(row["answer_unit_id"]),
                    int(row["emergence_rank"]),
                    str(row["signal_id"]),
                ),
            )
            scope_input_sha256 = _sha256(
                {
                    "algorithm": "reflection_consolidation_scope_checkpoint.v3",
                    "scope": scope,
                    "signals": scope_signals,
                    "hierarchical": True,
                    "consolidation_compatibility_sha256": (
                        consolidation_compatibility_sha256
                    ),
                }
            )
            logger.async_channel.debug(
                "work_scheduled",
                stage="high_level",
                group_id=scope_id,
                agent_type=scope["agent_type"],
                agent_type_id=scope["agent_type_id"],
                signals=len(scope_signals),
            )
            cached_scope = (
                execution_checkpoint.load_scope(scope_id, scope_input_sha256)
                if execution_checkpoint is not None
                else None
            )
            if isinstance(cached_scope, Mapping):
                consolidated = _json_copy(cached_scope.get("consolidated") or {})
                if execution_checkpoint is not None:
                    consolidated = _hydrate_scope_bundle_evidence(
                        consolidated,
                        execution_checkpoint,
                        run_id=context.run_id,
                        agent_type_id=str(scope["agent_type_id"]),
                        policy_sha256=consolidation_compatibility_sha256,
                    )
                attempts = _json_copy(cached_scope.get("attempts") or [])
                error = ""
            else:
                try:
                    hierarchy_signals = _hierarchical_signal_rows(scope_signals, scope)
                    consolidated = await HierarchicalMapReduceConsolidator(
                        llm_options={**consolidation_options, "grouping_progress_callback": report_grouping}
                    ).consolidate_async(
                        run_id=context.run_id,
                        agent_type=scope["agent_type"],
                        agent_type_id=scope["agent_type_id"],
                        normalized_agent_type=scope["normalized_agent_type"],
                        signals=hierarchy_signals,
                        known_observation_ids=[
                            str(row["observation_id"])
                            for row in hierarchy_signals
                        ],
                        source_span_owners={
                            str(span_id): str(row["observation_id"])
                            for row in hierarchy_signals
                            for span_id in row["source_span_ids"]
                        },
                        limiter=consolidation_limiter,
                        async_session=sessions.get("consolidation"),
                        embedding_session=sessions.get("semantic_embedding"),
                    )
                    attempts = _hierarchical_attempts(consolidated)
                    if consolidated.get("ok") is not True:
                        raise ReflectionFailureError(
                            _consolidation_failure(consolidated, scope)
                        )
                    error = ""
                except (ReflectionFailureError, ReflectionCancellationRequested):
                    logger.async_channel.info(
                        "work_failed",
                        stage="high_level",
                        group_id=scope_id,
                        result="failure",
                        agent_type=scope["agent_type"],
                        agent_type_id=scope["agent_type_id"],
                        error_type="structured_consolidation_failure",
                    )
                    raise
                except Exception as exc:
                    raise ReflectionFailureError(
                        ReflectionFailure(
                            code="execution_error",
                            phase="consolidation",
                            recoverable=False,
                            user_message=(
                                f"Theme grouping stopped for {scope['agent_type']}."
                            ),
                            technical_detail=type(exc).__name__,
                            agent_type_id=str(scope["agent_type_id"]),
                        )
                    ) from exc
                if execution_checkpoint is not None:
                    execution_checkpoint.save_scope(
                        scope_id,
                        scope_input_sha256,
                        _scope_checkpoint_payload(consolidated, attempts),
                    )

            del active_groups[scope_id]
            completed_scopes += 1
            logger.async_channel.info(
                "work_completed" if not error else "work_failed",
                stage="high_level",
                group_id=scope_id,
                result="success" if not error else "failure",
                agent_type=scope["agent_type"],
                agent_type_id=scope["agent_type_id"],
                attempts=len(attempts),
                categories=len(consolidated["categories"]),
                mappings=len(consolidated["mappings"]),
                error_type="response_validation" if error else "",
            )
            await _notify_async(
                progress_callback,
                phase="profiles",
                step="consolidate",
                completed=completed_scopes,
                total=len(by_scope),
                detail=f"{scope['agent_type']} labels consolidated",
                grouping=next(iter(active_groups.values()), None),
                max_active_requests=consolidation_limiter.max_active_requests,
            )
            return scope_id, (consolidated, attempts, error)

        await _notify_async(
            progress_callback,
            phase="profiles",
            step="consolidate",
            completed=0,
            total=len(by_scope),
        )
        pairs = await gather_settled(
            *(consolidate_scope(scope_id) for scope_id in sorted(by_scope))
        )

        if execution_checkpoint is not None:
            consolidation_stage_input = _sha256(
                {
                    "algorithm": "reflection_consolidation_stage_checkpoint.v2",
                    "signals": signals,
                    "scopes": [scope_by_id[key] for key in sorted(by_scope)],
                    "consolidation_compatibility_sha256": (
                        consolidation_compatibility_sha256
                    ),
                }
            )
            execution_checkpoint.save_work(
                "consolidation_stage",
                "complete",
                consolidation_stage_input,
                {
                    "scope_ids": sorted(by_scope),
                    "scope_input_sha256": {
                        scope_id: _sha256(
                            {
                                "algorithm": "reflection_consolidation_scope_checkpoint.v3",
                                "scope": scope_by_id[scope_id],
                                "signals": sorted(
                                    by_scope[scope_id],
                                    key=lambda row: (
                                        str(row["answer_unit_id"]),
                                        int(row["emergence_rank"]),
                                        str(row["signal_id"]),
                                    ),
                                ),
                                "hierarchical": True,
                                "consolidation_compatibility_sha256": (
                                    consolidation_compatibility_sha256
                                ),
                            }
                        )
                        for scope_id in sorted(by_scope)
                    },
                },
                status="complete",
            )

    outcomes = {scope_id: outcome for scope_id, outcome in pairs}
    tables, failures = _reduce_semantic_tables(context, scopes, atomic, outcomes)
    _require_usable_consolidation(by_scope, failures)
    consolidation_snapshot = consolidation_limiter.snapshot()
    snapshot = merged_limiter_snapshots(
        atomic_limiter.snapshot(),
        consolidation_snapshot,
    )
    consolidation_attempts = sum(len(outcome[1]) for outcome in outcomes.values())
    logger.async_channel.info(
        "stage_completed",
        stage="high_level_consolidation",
        result="success",
        disposition="with_semantic_failures" if failures else "complete",
        logical_groups=len(outcomes),
        provider_attempts_submitted=(
            consolidation_snapshot["requests_submitted"] - submitted_before
        ),
        request_attempts_failed=(
            consolidation_snapshot["request_attempts_failed"] - failed_before
        ),
        processing_attempts=consolidation_attempts,
        retries=consolidation_snapshot["retries"] - retries_before,
        work_succeeded=len(outcomes) - len(failures),
        work_failed=len(failures),
        categories=len(tables["high_level_category_table"]),
        mappings=len(tables["low_to_high_mapping_table"]),
        max_active=consolidation_snapshot["max_active"],
        duration_ms=round(
            (time.perf_counter() - consolidation_started_at) * 1000.0,
            3,
        ),
    )
    return tables, failures, snapshot


def _require_usable_consolidation(
    by_scope: Mapping[str, Any],
    failures: Mapping[str, str],
) -> None:
    """Reject an all-failed consolidation instead of freezing an empty result."""

    if not by_scope or len(failures) < len(by_scope):
        return
    reasons = sorted({str(reason) for reason in failures.values() if str(reason)})
    detail = "; ".join(reasons)[:512] or "no Agent type produced a frozen dictionary"
    raise ReflectionMeasurementError(
        "High-level consolidation failed for every Agent type: " + detail
    )


def _reduce_semantic_tables(
    context: V2RunContext,
    scopes: dict[str, dict[str, Any]],
    atomic: Any,
    outcomes: Mapping[
        str,
        tuple[dict[str, Any], list[dict[str, Any]], str],
    ],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    signals = [_json_copy(row) for row in atomic.signal_rows]
    occurrences = [_json_copy(row) for row in atomic.occurrence_rows]
    events = [_json_copy(row) for row in atomic.event_rows]
    by_scope = _scope_signal_groups(signals)
    scope_by_id = {scope["scope_id"]: scope for scope in scopes.values()}

    category_rows: list[dict[str, Any]] = []
    mapping_rows: list[dict[str, Any]] = []
    category_registry: dict[str, str] = {}
    mapping_registry: dict[str, str] = {}
    inventory_rows: list[dict[str, Any]] = []
    inventory_membership_rows: list[dict[str, Any]] = []
    signal_mapping_rows: list[dict[str, Any]] = []
    hierarchy_checkpoint_rows: list[dict[str, Any]] = []
    hierarchy_node_rows: list[dict[str, Any]] = []
    hierarchy_raw_response_rows: list[dict[str, Any]] = []
    semantic_terminal_failure_rows: list[dict[str, Any]] = []
    dictionary_version_rows: list[dict[str, Any]] = []
    hierarchy_node_ids: set[str] = set()
    scope_failures: dict[str, str] = {}
    for scope_id in sorted(by_scope):
        scope = scope_by_id[scope_id]
        scope_signals = sorted(
            by_scope[scope_id],
            key=lambda row: (
                str(row["answer_unit_id"]),
                int(row["emergence_rank"]),
                str(row["signal_id"]),
            ),
        )
        consolidated, attempts, error = outcomes[scope_id]
        if error:
            scope_failures[scope["normalized_agent_type"]] = error
        for attempt in attempts:
            status = str(attempt.get("status") or ("ok" if attempt.get("ok") else "retry"))
            if (
                error
                and not attempt.get("ok")
                and attempt.get("attempt_index") == attempt.get("attempt_total")
            ):
                status = "failed"
            events.append(
                {
                    "agent_type_id": scope["agent_type_id"],
                    "phase": "high_level_consolidation",
                    "status": status,
                    "attempt_index": attempt.get("attempt_index"),
                    "error": attempt.get("error", ""),
                    "hierarchy_stage": attempt.get("hierarchy_stage", ""),
                    "hierarchy_level": attempt.get("hierarchy_level"),
                    "bundle_id": attempt.get("bundle_id", ""),
                    "table_schema": V3_TABLE_SCHEMA_VERSION,
                }
            )

        signal_by_id = {str(row["signal_id"]): row for row in scope_signals}
        hierarchical = "inventory_membership" in consolidated
        category_by_key: dict[str, dict[str, Any]] = {}
        category_by_id: dict[str, dict[str, Any]] = {}
        if hierarchical:
            for inventory in consolidated.get("inventory", []) or []:
                inventory_rows.append(
                    {
                        **_json_copy(inventory),
                        "agent_type": scope["agent_type"],
                        "normalized_agent_type": scope["normalized_agent_type"],
                        "table_schema": V3_TABLE_SCHEMA_VERSION,
                    }
                )
            inventory_membership_rows.extend(
                {
                    **_json_copy(row),
                    "agent_type_id": scope["agent_type_id"],
                    "table_schema": V3_TABLE_SCHEMA_VERSION,
                }
                for row in consolidated.get("inventory_membership", []) or []
            )
            semantic_terminal_failure_rows.extend(
                {
                    **_json_copy(row),
                    "agent_type_id": scope["agent_type_id"],
                    "agent_type": scope["agent_type"],
                    "table_schema": V3_TABLE_SCHEMA_VERSION,
                }
                for row in consolidated.get("terminal_failures", []) or []
            )
            hierarchy_raw_response_rows.extend(
                {
                    **_json_copy(row),
                    "agent_type_id": scope["agent_type_id"],
                    "table_schema": V3_TABLE_SCHEMA_VERSION,
                }
                for row in consolidated.get("raw_responses", []) or []
            )
            for checkpoint in consolidated.get("checkpoints", []) or []:
                checkpoint_row = {
                    **_json_copy(checkpoint),
                    "agent_type_id": scope["agent_type_id"],
                    "table_schema": V3_TABLE_SCHEMA_VERSION,
                }
                hierarchy_checkpoint_rows.append(checkpoint_row)
                output = checkpoint.get("output", {}) if isinstance(checkpoint, Mapping) else {}
                for capsule in output.get("capsules", []) if isinstance(output, Mapping) else []:
                    node_id = str(capsule.get("node_id") or "")
                    if not node_id or node_id in hierarchy_node_ids:
                        continue
                    hierarchy_node_ids.add(node_id)
                    hierarchy_node_rows.append(
                        {
                            **_json_copy(capsule),
                            "agent_type_id": scope["agent_type_id"],
                            "table_schema": V3_TABLE_SCHEMA_VERSION,
                        }
                    )
            dictionary = consolidated.get("dictionary")
            if isinstance(dictionary, Mapping):
                dictionary_version_rows.append(
                    {
                        **_json_copy(dictionary),
                        "table_schema": V3_TABLE_SCHEMA_VERSION,
                    }
                )

            for category in consolidated.get("categories", []) or []:
                category_id = str(category["category_id"])
                digest = str(category["category_sha256"])
                _register_truncated_id(category_registry, category_id, digest)
                row = {
                    **_json_copy(category),
                    "highlevel_id": category_id,
                    "highlevel_sha256": digest,
                    "agent_type_id": scope["agent_type_id"],
                    "agent_type": scope["agent_type"],
                    "normalized_agent_type": scope["normalized_agent_type"],
                    "highlevel_key": str(category["category_key"]),
                    "highlevel_label": str(category["label"]),
                    "definition": str(category.get("definition") or ""),
                    "table_schema": V3_TABLE_SCHEMA_VERSION,
                }
                category_rows.append(row)
                category_by_key[row["highlevel_key"]] = row
                category_by_id[category_id] = row

            for signal_mapping in consolidated.get("signal_mappings", []) or []:
                signal = signal_by_id[str(signal_mapping["signal_id"])]
                signal_mapping_rows.append(
                    {
                        **_json_copy(signal_mapping),
                        "agent_type_id": scope["agent_type_id"],
                        "agent_type": scope["agent_type"],
                        "observation_id": signal["answer_unit_id"],
                        "agent_id": signal["agent_id"],
                        "direction": signal["semantic_label"],
                        "source_ref_id": signal["source_ref_id"],
                        "evidence_ref_id": signal["evidence_ref_id"],
                        "table_schema": V3_TABLE_SCHEMA_VERSION,
                    }
                )
        else:
            for category in consolidated["categories"]:
                normalized_key = _normalized_text(
                    str(category.get("highlevel_key") or category["highlevel_label"]),
                    field="high-level category key",
                )
                digest = _sha256(
                    {
                        "algorithm": "agent_type_highlevel_category.v3",
                        "run_id": context.run_id,
                        "normalized_agent_type": scope["normalized_agent_type"],
                        "normalized_category_key": normalized_key,
                    }
                )
                category_id = _display_id("HL", digest)
                _register_truncated_id(category_registry, category_id, digest)
                row = {
                    "highlevel_id": category_id,
                    "highlevel_sha256": digest,
                    "agent_type_id": scope["agent_type_id"],
                    "agent_type": scope["agent_type"],
                    "normalized_agent_type": scope["normalized_agent_type"],
                    "highlevel_key": str(category["highlevel_key"]),
                    "highlevel_label": str(category["highlevel_label"]),
                    "definition": str(category.get("definition") or ""),
                    "table_schema": V3_TABLE_SCHEMA_VERSION,
                }
                category_rows.append(row)
                category_by_key[str(category["highlevel_key"])] = row
                category_by_id[category_id] = row

        for mapping in consolidated.get("mappings", []) or []:
            signal = signal_by_id[str(mapping["signal_id"])]
            category = (
                category_by_id.get(str(mapping.get("category_id") or ""))
                or category_by_key[str(mapping["highlevel_key"])]
            )
            mapping_digest = _sha256(
                {
                    "algorithm": "symbolic_low_to_high_mapping.v3",
                    "signal_id": signal["signal_id"],
                    "highlevel_id": category["highlevel_id"],
                }
            )
            mapping_id = _display_id("MAP", mapping_digest)
            _register_truncated_id(mapping_registry, mapping_id, mapping_digest)
            mapping_rows.append(
                {
                    "mapping_id": mapping_id,
                    "mapping_sha256": mapping_digest,
                    "agent_type_id": scope["agent_type_id"],
                    "agent_type": scope["agent_type"],
                    "normalized_agent_type": scope["normalized_agent_type"],
                    "observation_id": signal["answer_unit_id"],
                    "agent_id": signal["agent_id"],
                    "signal_id": signal["signal_id"],
                    "inventory_id": str(mapping.get("inventory_id") or ""),
                    "highlevel_id": category["highlevel_id"],
                    "highlevel_label": category["highlevel_label"],
                    "low_level_label": signal["local_label"],
                    "direction": signal["semantic_label"],
                    "confidence": mapping["confidence"],
                    "rationale": mapping["rationale"],
                    "dictionary_version": mapping.get("dictionary_version"),
                    "source_ref_id": signal["source_ref_id"],
                    "evidence_ref_id": signal["evidence_ref_id"],
                    "table_schema": V3_TABLE_SCHEMA_VERSION,
                }
            )

    from .labelling_codebook import SIGNAL_FIELDS
    clean_signals: list[dict[str, Any]] = []
    source_spans: list[dict[str, Any]] = []
    source_span_registry: dict[str, str] = {}
    scope_by_normalized = scopes
    for signal in signals:
        normalized = _normalized_text(signal["agent_type"], field="signal.agent_type")
        scope = scope_by_normalized[normalized]
        span_ids = []
        for part in _signal_span_sources(signal):
            source_span_id, span_digest = _source_span_identity(part)
            _register_truncated_id(source_span_registry, source_span_id, span_digest)
            source_spans.append(
                {
                    "source_span_id": source_span_id,
                    "source_span_sha256": span_digest,
                    "observation_id": part["answer_unit_id"],
                    "signal_id": part["signal_id"],
                    "source_ref_id": part["source_ref_id"],
                    "evidence_ref_id": part["evidence_ref_id"],
                    "span_text": part["span_text"],
                    "source_start": part["source_start"],
                    "source_end": part["source_end"],
                    "surfaced_response_start": part["canonical_y_start"],
                    "surfaced_response_end": part["canonical_y_end"],
                    "source_family": part["normalized_family"],
                    "source_type": part["source_type"],
                    "source_authority": part["source_authority"],
                    "chain_stage": part["earliest_chain_stage"],
                    "direct_carryover_edge_id": part.get("direct_carryover_edge_id", ""),
                    "direct_carryover_type": part.get("direct_carryover_type", ""),
                    "table_schema": V3_TABLE_SCHEMA_VERSION,
                }
            )
            span_ids.append(source_span_id)
        clean_signals.append(
            {
                "signal_id": signal["signal_id"],
                "observation_id": signal["answer_unit_id"],
                "agent_type_id": scope["agent_type_id"],
                "agent_type": scope["agent_type"],
                "agent_id": signal["agent_id"],
                "low_level_label": signal["local_label"],
                "direction": signal["semantic_label"],
                "signal_type": signal["normalized_family"],
                "emergence_rank": signal["emergence_rank"],
                "atomic_note": signal["atomic_note"],
                "source_span_ids": span_ids,
                **{k: signal[k] for k in SIGNAL_FIELDS if k in signal},
                "table_schema": V3_TABLE_SCHEMA_VERSION,
            }
        )

    occurrence_rows = []
    for occurrence in occurrences:
        occurrence.pop("comparison_group_id", None)
        occurrence.pop("cohort_id", None)
        occurrence.pop("table_schema_version", None)
        occurrence.pop("dataset_schema_version", None)
        occurrence["observation_id"] = occurrence.pop("answer_unit_id")
        occurrence["table_schema"] = V3_TABLE_SCHEMA_VERSION
        occurrence_rows.append(occurrence)
    for event in events:
        event.pop("comparison_group_id", None)
        event.pop("cohort_id", None)
        event.pop("table_schema_version", None)
        event.pop("dataset_schema_version", None)
        if "answer_unit_id" in event:
            event["observation_id"] = event.pop("answer_unit_id")
        event["table_schema"] = V3_TABLE_SCHEMA_VERSION

    return (
        {
            "high_level_category_table": sorted(
                category_rows,
                key=lambda row: (str(row["agent_type_id"]), str(row["highlevel_id"])),
            ),
            "low_to_high_mapping_table": sorted(
                mapping_rows,
                key=lambda row: (str(row["signal_id"]), str(row["highlevel_id"])),
            ),
            "signal_category_mapping_table": sorted(
                signal_mapping_rows,
                key=lambda row: str(row["signal_id"]),
            ),
            "low_level_inventory_table": sorted(
                inventory_rows,
                key=lambda row: (str(row["agent_type_id"]), str(row["inventory_id"])),
            ),
            "inventory_membership_table": sorted(
                inventory_membership_rows,
                key=lambda row: (str(row["signal_id"]), str(row["inventory_id"])),
            ),
            "hierarchy_node_table": sorted(
                hierarchy_node_rows,
                key=lambda row: (str(row["agent_type_id"]), int(row["level"]), str(row["node_id"])),
            ),
            "hierarchy_checkpoint_table": hierarchy_checkpoint_rows,
            "hierarchy_raw_response_table": hierarchy_raw_response_rows,
            "semantic_terminal_failure_table": sorted(
                semantic_terminal_failure_rows,
                key=lambda row: (str(row.get("signal_id", "")), str(row.get("stage", ""))),
            ),
            "dictionary_version_table": sorted(
                dictionary_version_rows,
                key=lambda row: (str(row["agent_type_id"]), int(row["dictionary_version"])),
            ),
            "low_level_signal_table": sorted(
                clean_signals, key=lambda row: str(row["signal_id"])
            ),
            "signal_occurrence_table": occurrence_rows,
            "source_span_table": source_spans,
            "processing_event_table": events,
        },
        scope_failures,
    )


def _build_profiles(
    context: V2RunContext,
    observations: list[dict[str, Any]],
    scopes: dict[str, dict[str, Any]],
    semantic_tables: dict[str, list[dict[str, Any]]],
    scope_failures: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    units = {unit.answer_unit_id: unit for unit in context.answer_units}
    signals_by_observation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    mappings_by_observation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    spans_by_signal: dict[str, list[str]] = defaultdict(list)
    terminal_failure_by_signal = {
        str(row.get("signal_id") or ""): str(row.get("reason") or "terminal semantic failure")
        for row in semantic_tables.get("semantic_terminal_failure_table", [])
        if str(row.get("signal_id") or "")
    }
    categories = {
        (row["agent_type_id"], row["highlevel_id"]): row
        for row in semantic_tables["high_level_category_table"]
    }
    for row in semantic_tables["low_level_signal_table"]:
        signals_by_observation[str(row["observation_id"])].append(row)
    for row in semantic_tables["low_to_high_mapping_table"]:
        mappings_by_observation[str(row["observation_id"])].append(row)
    for row in semantic_tables["source_span_table"]:
        spans_by_signal[str(row["signal_id"])].append(str(row["source_span_id"]))

    profile_rows: list[dict[str, Any]] = []
    presence_rows: list[dict[str, Any]] = []
    for observation in observations:
        observation_id = str(observation["observation_id"])
        unit = units.get(observation_id)
        normalized = _normalized_text(observation["agent_type"], field="agent_type")
        scope = scopes[normalized]
        error = ""
        if unit is None:
            error = "realised observation did not resolve to a normalized answer"
        elif unit.status == "rejected":
            error = unit.exclusion_reason or "semantic normalization failed"
        elif normalized in scope_failures and signals_by_observation.get(observation_id):
            error = scope_failures[normalized]
        elif any(
            str(signal["signal_id"]) in terminal_failure_by_signal
            for signal in signals_by_observation.get(observation_id, [])
        ):
            error = next(
                terminal_failure_by_signal[str(signal["signal_id"])]
                for signal in signals_by_observation.get(observation_id, [])
                if str(signal["signal_id"]) in terminal_failure_by_signal
            )
        elif (
            signals_by_observation.get(observation_id)
            and not mappings_by_observation.get(observation_id)
        ):
            error = "no usable high-level mapping"

        category_profiles: list[dict[str, Any]] = []
        by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for mapping in mappings_by_observation.get(observation_id, []):
            by_category[str(mapping["highlevel_id"])].append(mapping)
        for category_id in sorted(by_category):
            mappings = by_category[category_id]
            category = categories[scope["agent_type_id"], category_id]
            signal_ids = sorted({str(row["signal_id"]) for row in mappings})
            category_profiles.append(
                {
                    "highlevel_id": category_id,
                    "highlevel_label": category["highlevel_label"],
                    "directions": sorted({str(row["direction"]) for row in mappings}),
                    "supporting_low_level_labels": sorted(
                        {str(row["low_level_label"]) for row in mappings},
                        key=str.casefold,
                    ),
                    "supporting_signal_ids": signal_ids,
                    "source_span_ids": sorted(
                        {
                            span_id
                            for signal_id in signal_ids
                            for span_id in spans_by_signal.get(signal_id, [])
                        }
                    ),
                }
            )
        profile = {
            "observation_id": observation_id,
            "agent_type_id": scope["agent_type_id"],
            "agent_type": scope["agent_type"],
            "agent_id": observation["agent_id"],
            "profile_status": "semantic_failure" if error else "frozen",
            "semantic_error": error,
            "highlevel_ids": [row["highlevel_id"] for row in category_profiles],
            "categories": category_profiles,
            "supporting_signal_ids": sorted(
                str(row["signal_id"])
                for row in signals_by_observation.get(observation_id, [])
            ),
            "table_schema": V3_TABLE_SCHEMA_VERSION,
        }
        profile_rows.append(profile)

        type_categories = sorted(
            row["highlevel_id"]
            for row in semantic_tables["high_level_category_table"]
            if row["agent_type_id"] == scope["agent_type_id"]
        )
        present = set(profile["highlevel_ids"])
        if not error:
            presence_rows.extend(
                {
                    "observation_id": observation_id,
                    "agent_type_id": scope["agent_type_id"],
                    "highlevel_id": category_id,
                    "category_present": category_id in present,
                    "table_schema": V3_TABLE_SCHEMA_VERSION,
                }
                for category_id in type_categories
            )
    return profile_rows, presence_rows


def _measurement_digest(measurement: Mapping[str, Any]) -> str:
    detached = _json_copy(measurement)
    detached.pop("measurement_sha256", None)
    return _sha256(detached)


def validate_reflection_measurement(measurement: Mapping[str, Any]) -> dict[str, Any]:
    """Return a detached, validated frozen v3 measurement."""

    value = _json_copy(measurement)
    if not isinstance(value, dict):
        raise ReflectionMeasurementError("measurement must be an object")
    if value.get("schema") != MEASUREMENT_SCHEMA_VERSION:
        raise ReflectionMeasurementError(
            f"measurement must use {MEASUREMENT_SCHEMA_VERSION!r}"
        )
    if value.get("table_schema") != V3_TABLE_SCHEMA_VERSION:
        raise ReflectionMeasurementError(
            f"measurement tables must use {V3_TABLE_SCHEMA_VERSION!r}"
        )
    if not str(value.get("run_id") or "").strip():
        raise ReflectionMeasurementError("measurement.run_id is required")
    expected_digest = _measurement_digest(value)
    if value.get("measurement_sha256") != expected_digest:
        raise ReflectionMeasurementError("measurement hash does not match frozen content")
    observations = value.get("observations")
    profiles = value.get("tables", {}).get("observation_profile_table")
    if not isinstance(observations, list) or not isinstance(profiles, list):
        raise ReflectionMeasurementError("measurement observations and profiles are required")
    observation_ids = [str(row.get("observation_id") or "") for row in observations]
    profile_ids = [str(row.get("observation_id") or "") for row in profiles]
    if not all(observation_ids) or len(observation_ids) != len(set(observation_ids)):
        raise ReflectionMeasurementError("measurement observation identities are invalid")
    if sorted(observation_ids) != sorted(profile_ids):
        raise ReflectionMeasurementError("every observation requires exactly one profile")
    forbidden = {
        "numerical_vector_table",
        "vector_trace_table",
        "classification_table",
        "som_node_table",
        "cluster_assignment_table",
        "flagged_agent_table",
    }
    if forbidden.intersection(value.get("tables", {})):
        raise ReflectionMeasurementError("measurement contains deprecated numerical results")
    provenance = value.get("provenance")
    required_provenance = {
        "evidence_catalog_table",
        "chain_step_table",
        "answer_ledger_table",
        "direct_carryover_table",
        "simulation_tool_call_table",
        "harness_trace_table",
        "docking_protocol_table",
    }
    if not isinstance(provenance, dict) or not required_provenance.issubset(provenance):
        raise ReflectionMeasurementError(
            "measurement provenance is missing required canonical tables"
        )
    for table_group_name in ("tables", "provenance"):
        table_group = value.get(table_group_name)
        if not isinstance(table_group, dict):
            raise ReflectionMeasurementError(
                f"measurement.{table_group_name} must be an object"
            )
        for table_name, rows in table_group.items():
            if not isinstance(rows, list):
                raise ReflectionMeasurementError(
                    f"measurement.{table_group_name}.{table_name} must be an array"
                )
            if any(
                not isinstance(row, dict)
                or row.get("table_schema") != V3_TABLE_SCHEMA_VERSION
                or "table_schema_version" in row
                for row in rows
            ):
                raise ReflectionMeasurementError(
                    f"measurement.{table_group_name}.{table_name} uses an unsupported table schema"
                )
    return value


@dataclass
class _MeasurementInputs:
    source: dict[str, Any]
    execution: dict[str, Any]
    source_schema: str
    context: V2RunContext
    comparability_index: dict[str, Any]
    source_counts: dict[str, int]
    type_records: list[dict[str, Any]]
    scopes: dict[str, dict[str, Any]]
    observations: list[dict[str, Any]]


@provider_attempt
def run_reflection_measurement(
    uploaded_json: Mapping[str, Any],
    *,
    llm_configuration: dict[str, Any] | None = None,
    llm_options: dict[str, Any] | None = None,
    progress_callback: Callable[[dict[str, Any]], Any] | None = None,
    terminal_logger: ReflectionTerminalLogger | None = None,
) -> dict[str, Any]:
    """Measure the complete unfiltered corpus independently by agent type."""

    options = _llm_options(
        llm_configuration,
        llm_options,
        terminal_logger=terminal_logger,
    )
    if reflection_async_execution_enabled(options):
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is not None:
            raise RuntimeError(
                "run_reflection_measurement cannot start its synchronous async "
                "boundary inside a running event loop; await "
                "run_reflection_measurement_async instead"
            )
        return asyncio.run(
            _run_reflection_measurement_async_with_options(
                uploaded_json,
                options=options,
                progress_callback=progress_callback,
            )
        )
    return _run_reflection_measurement_sync_with_options(
        uploaded_json,
        options=options,
        progress_callback=progress_callback,
    )


@provider_attempt
async def run_reflection_measurement_async(
    uploaded_json: Mapping[str, Any],
    *,
    llm_configuration: dict[str, Any] | None = None,
    llm_options: dict[str, Any] | None = None,
    progress_callback: Callable[[dict[str, Any]], Any] | None = None,
    terminal_logger: ReflectionTerminalLogger | None = None,
) -> dict[str, Any]:
    """Measure one corpus using bounded asynchronous LLM execution."""

    return await _run_reflection_measurement_async_with_options(
        uploaded_json,
        options=_llm_options(
            llm_configuration,
            llm_options,
            terminal_logger=terminal_logger,
        ),
        progress_callback=progress_callback,
    )


def _prepare_measurement_inputs(
    uploaded_json: Mapping[str, Any],
) -> _MeasurementInputs:
    source = _json_copy(uploaded_json)
    execution, source_schema = extract_reflection_payload(source)
    context = normalize_v2_payload(execution)
    comparability_index = build_comparability_index(source)
    source_counts = classify_reflection_source_statuses(source, execution)

    type_records = _agent_type_records(comparability_index["observations"])
    scopes = _scope_context(context, type_records)

    observations: list[dict[str, Any]] = []
    scopes_by_normalized = scopes
    units_by_id = context.units_by_id
    for row in comparability_index["observations"]:
        normalized = _normalized_text(row["agent_type"], field="observation.agent_type")
        scope = scopes_by_normalized[normalized]
        observations.append(
            {
                "observation_id": row["observation_id"],
                "agent_id": row["agent_id"],
                "agent_type_id": scope["agent_type_id"],
                "agent_type": scope["agent_type"],
                "normalized_agent_type": normalized,
                "context": {
                    "decision_point": row["decision_point"],
                    "tick": row["tick"],
                    "abm_colour": row["abm_colour"],
                    "contacted_before_decision": row["contacted_before_decision"],
                    "routed_task_id": row["routed_task_id"],
                    "action_space_id": row["action_space_id"],
                    "decision_context_id": row["decision_context_id"],
                    "task_id": row["task_id"],
                    "task_title": units_by_id[row["observation_id"]].title,
                    "task_instruction": units_by_id[row["observation_id"]].instruction,
                    "source_answer_slot_id": row["source_answer_slot_id"],
                },
                "realised_action": {
                    "action_space_id": row["action_space_id"],
                    "key": row["answer"]["key"],
                    "label": row["answer"]["label"],
                },
                "surfaced_response": units_by_id[row["observation_id"]].answer_raw,
            }
        )
    observations.sort(key=lambda row: str(row["observation_id"]))
    return _MeasurementInputs(
        source=source,
        execution=execution,
        source_schema=source_schema,
        context=context,
        comparability_index=comparability_index,
        source_counts=source_counts,
        type_records=type_records,
        scopes=scopes,
        observations=observations,
    )


def _notify_prepared_sync(
    inputs: _MeasurementInputs,
    progress_callback: Callable[[dict[str, Any]], Any] | None,
) -> None:
    _notify(
        progress_callback,
        phase="preparing",
        step="agent_types",
        completed=len(inputs.type_records),
        total=len(inputs.type_records),
        detail=f"{len(inputs.type_records)} simulated Agent types detected",
    )
    _notify(
        progress_callback,
        phase="preparing",
        step="observations",
        completed=len(inputs.observations),
        total=len(inputs.observations),
        detail=f"{len(inputs.observations)} realised observations prepared",
    )


async def _notify_prepared_async(
    inputs: _MeasurementInputs,
    progress_callback: Callable[[dict[str, Any]], Any] | None,
) -> None:
    await _notify_async(
        progress_callback,
        phase="preparing",
        step="agent_types",
        completed=len(inputs.type_records),
        total=len(inputs.type_records),
        detail=f"{len(inputs.type_records)} simulated Agent types detected",
    )
    await _notify_async(
        progress_callback,
        phase="preparing",
        step="observations",
        completed=len(inputs.observations),
        total=len(inputs.observations),
        detail=f"{len(inputs.observations)} realised observations prepared",
    )


def _finalize_measurement(
    inputs: _MeasurementInputs,
    semantic_tables: dict[str, list[dict[str, Any]]],
    scope_failures: dict[str, str],
    book=None,
) -> dict[str, Any]:
    context = inputs.context
    observations = inputs.observations
    scopes = inputs.scopes
    type_records = inputs.type_records
    profile_rows, presence_rows = _build_profiles(
        context,
        observations,
        scopes,
        semantic_tables,
        scope_failures,
    )
    semantic_tables["observation_profile_table"] = profile_rows
    semantic_tables["category_presence_table"] = presence_rows

    profile_by_id = {row["observation_id"]: row for row in profile_rows}
    for observation in observations:
        observation["frozen_profile"] = deepcopy(profile_by_id[observation["observation_id"]])
    for type_record in type_records:
        type_record["observation_count"] = sum(
            row["agent_type_id"] == type_record["agent_type_id"] for row in observations
        )
        type_record["category_count"] = sum(
            row["agent_type_id"] == type_record["agent_type_id"]
            for row in semantic_tables["high_level_category_table"]
        )
        type_record["semantic_failure_count"] = sum(
            row["agent_type_id"] == type_record["agent_type_id"]
            and row["profile_status"] == "semantic_failure"
            for row in profile_rows
        )
        type_record["table_schema"] = V3_TABLE_SCHEMA_VERSION

    tables = {
        "agent_type_scope_table": type_records,
        **semantic_tables,
    }
    measurement: dict[str, Any] = {
        "schema": MEASUREMENT_SCHEMA_VERSION,
        "table_schema": V3_TABLE_SCHEMA_VERSION,
        "run_id": context.run_id,
        "source_schema_version": inputs.source_schema,
        "source_json_sha256": _sha256(inputs.source),
        "execution_json_sha256": _sha256(inputs.execution),
        "status": "awaiting_controls",
        "counts": {
            "realised_observation_count": len(observations),
            "valid_no_work_route_count": inputs.source_counts["valid_no_work_route_count"],
            "unresolved_routing_count": inputs.source_counts["unresolved_routing_count"],
            "failed_execution_count": inputs.source_counts["failed_execution_count"],
            "detected_agent_type_count": len(type_records),
            "frozen_profile_count": sum(
                row["profile_status"] == "frozen" for row in profile_rows
            ),
            "semantic_failure_count": sum(
                row["profile_status"] == "semantic_failure" for row in profile_rows
            ),
        },
        "agent_types": type_records,
        "identity_catalogues": {
            "full_task_catalog": inputs.comparability_index["full_task_catalog"],
            "routed_task_catalog": inputs.comparability_index["routed_task_catalog"],
            "action_space_catalog": inputs.comparability_index["action_space_catalog"],
            "detected_colours": inputs.comparability_index["detected_colours"],
        },
        "observations": observations,
        "tables": tables,
        "provenance": _v3_provenance(context, inputs.execution, book),
        **(book.metadata if book else {"labelling_method": "legacy"}),
    }
    measurement["measurement_sha256"] = _measurement_digest(measurement)
    return validate_reflection_measurement(measurement)


def _run_reflection_measurement_sync_with_options(
    uploaded_json: Mapping[str, Any],
    *,
    options: dict[str, Any],
    progress_callback: Callable[[dict[str, Any]], Any] | None,
) -> dict[str, Any]:
    logger = coerce_terminal_logger(options.get("_terminal_logger"))
    started_at = time.perf_counter()
    logger.sync.info(
        "run_started",
        operation="measurement_v3",
        source_run_id=uploaded_json.get("run_id", ""),
        execution="sync",
        provider=_measurement_provider(options),
    )
    try:
        measurement = _run_reflection_measurement_sync_body(
            uploaded_json,
            options=options,
            progress_callback=progress_callback,
        )
    except Exception as exc:
        logger.sync.error(
            "run_failed",
            operation="measurement_v3",
            execution="sync",
            duration_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
            **error_fields(exc),
        )
        raise
    counts = measurement["counts"]
    events = measurement["tables"]["processing_event_table"]
    atomic_facts = _atomic_attempt_facts(events)
    highlevel_attempts = [
        row for row in events if row.get("phase") == "high_level_consolidation"
    ]
    logger.sync.info(
        "run_completed",
        operation="measurement_v3",
        result="success",
        disposition=(
            "with_semantic_failures"
            if counts["semantic_failure_count"]
            else "complete"
        ),
        realised=counts["realised_observation_count"],
        frozen=counts["frozen_profile_count"],
        submitted=atomic_facts["submitted"] + len(highlevel_attempts),
        request_attempts_failed=(
            atomic_facts["attempts_failed"]
            + sum(row.get("status") != "ok" for row in highlevel_attempts)
        ),
        retries=(
            atomic_facts["retries"]
            + sum(row.get("status") == "retry" for row in highlevel_attempts)
        ),
        duration_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
    )
    return measurement


def _run_reflection_measurement_sync_body(
    uploaded_json: Mapping[str, Any],
    *,
    options: dict[str, Any],
    progress_callback: Callable[[dict[str, Any]], Any] | None,
) -> dict[str, Any]:
    logger = coerce_terminal_logger(options.get("_terminal_logger"))
    _notify(
        progress_callback,
        phase="preparing",
        step="validate",
        detail="Validating uploaded run",
    )
    inputs = _prepare_measurement_inputs(uploaded_json)
    _log_prepared_measurement(inputs, logger=logger, asynchronous=False)
    _notify_prepared_sync(inputs, progress_callback)
    semantic_tables, scope_failures = _semantic_tables_sync(
        inputs.context,
        inputs.scopes,
        options,
        progress_callback,
    )
    measurement = _finalize_measurement(
        inputs,
        semantic_tables,
        scope_failures,
        options.get("_labelling_codebook"),
    )
    _log_frozen_measurement(measurement, logger=logger, asynchronous=False)
    profile_rows = semantic_tables["observation_profile_table"]
    _notify(
        progress_callback,
        phase="profiles",
        step="freeze",
        completed=len(profile_rows),
        total=len(inputs.observations),
        detail=f"{len(profile_rows)} observation profiles frozen",
    )
    _notify(
        progress_callback,
        phase="profiles",
        step="catalogues",
        completed=len(inputs.type_records),
        total=len(inputs.type_records),
        detail="Agent-type label catalogues built",
    )
    return measurement


async def _run_reflection_measurement_async_with_options(
    uploaded_json: Mapping[str, Any],
    *,
    options: dict[str, Any],
    progress_callback: Callable[[dict[str, Any]], Any] | None,
) -> dict[str, Any]:
    logger = coerce_terminal_logger(options.get("_terminal_logger"))
    started_at = time.perf_counter()
    logger.async_channel.info(
        "run_started",
        operation="measurement_v3",
        source_run_id=uploaded_json.get("run_id", ""),
        execution="async",
        provider=_measurement_provider(options),
        atomic_concurrency=reflection_role_concurrency(
            options, "signal_decomposition"
        ),
        consolidation_concurrency=reflection_role_concurrency(
            options, "consolidation"
        ),
    )
    try:
        measurement, request_snapshot = await _run_reflection_measurement_async_body(
            uploaded_json,
            options=options,
            progress_callback=progress_callback,
        )
    except Exception as exc:
        logger.async_channel.error(
            "run_failed",
            operation="measurement_v3",
            execution="async",
            duration_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
            **error_fields(exc),
        )
        raise
    counts = measurement["counts"]
    logger.async_channel.info(
        "run_completed",
        operation="measurement_v3",
        result="success",
        disposition=(
            "with_semantic_failures"
            if counts["semantic_failure_count"]
            else "complete"
        ),
        realised=counts["realised_observation_count"],
        frozen=counts["frozen_profile_count"],
        submitted=request_snapshot["requests_submitted"],
        request_attempts_failed=request_snapshot["request_attempts_failed"],
        retries=request_snapshot["retries"],
        max_active=request_snapshot["max_active"],
        duration_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
    )
    return measurement


async def _run_reflection_measurement_async_body(
    uploaded_json: Mapping[str, Any],
    *,
    options: dict[str, Any],
    progress_callback: Callable[[dict[str, Any]], Any] | None,
) -> tuple[dict[str, Any], dict[str, int]]:
    logger = coerce_terminal_logger(options.get("_terminal_logger"))
    await _notify_async(
        progress_callback,
        phase="preparing",
        step="validate",
        detail="Validating uploaded run",
    )
    inputs = _prepare_measurement_inputs(uploaded_json)
    _log_prepared_measurement(inputs, logger=logger, asynchronous=True)
    await _notify_prepared_async(inputs, progress_callback)
    semantic_tables, scope_failures, request_snapshot = await _semantic_tables_async(
        inputs.context,
        inputs.scopes,
        options,
        progress_callback,
    )
    measurement = _finalize_measurement(
        inputs,
        semantic_tables,
        scope_failures,
        options.get("_labelling_codebook"),
    )
    _log_frozen_measurement(measurement, logger=logger, asynchronous=True)
    profile_rows = semantic_tables["observation_profile_table"]
    await _notify_async(
        progress_callback,
        phase="profiles",
        step="freeze",
        completed=len(profile_rows),
        total=len(inputs.observations),
        detail=f"{len(profile_rows)} observation profiles frozen",
    )
    await _notify_async(
        progress_callback,
        phase="profiles",
        step="catalogues",
        completed=len(inputs.type_records),
        total=len(inputs.type_records),
        detail="Agent-type label catalogues built",
    )
    return measurement, request_snapshot


def _measurement_provider(options: Mapping[str, Any]) -> str:
    configuration = options.get("llm_configuration")
    reflection = (
        configuration.get(PRIMARY_REFLECTION_LLM_ROLE)
        if isinstance(configuration, Mapping)
        else None
    )
    if isinstance(reflection, Mapping):
        return str(reflection.get("provider") or "configured")
    if any(
        callable(options.get(name))
        for name in (
            "atomic_batch_labeler",
            "atomic_labeler",
            "hierarchical_llm",
        )
    ):
        return "injected"
    return "local"


def _log_prepared_measurement(
    inputs: _MeasurementInputs,
    *,
    logger: ReflectionTerminalLogger,
    asynchronous: bool,
) -> None:
    channel = logger.async_channel if asynchronous else logger.sync
    counts = inputs.source_counts
    channel.info(
        "upload_validated",
        result="success",
        schema=inputs.source_schema,
        realised=len(inputs.observations),
        no_work=counts["valid_no_work_route_count"],
        unresolved=counts["unresolved_routing_count"],
        failed=counts["failed_execution_count"],
    )
    channel.info(
        "source_dispositions",
        completed=counts["completed_task_count"],
        no_work=counts["valid_no_work_route_count"],
        unresolved=counts["unresolved_routing_count"],
        failed=counts["failed_execution_count"],
    )
    channel.info(
        "agent_types_detected",
        count=len(inputs.type_records),
        types=",".join(row["agent_type"] for row in inputs.type_records),
    )
    for row in inputs.type_records:
        channel.debug(
            "agent_type_scope_prepared",
            agent_type=row["agent_type"],
            agent_type_id=row["agent_type_id"],
            scope_id=inputs.scopes[row["normalized_agent_type"]]["scope_id"],
            observations=sum(
                observation["agent_type_id"] == row["agent_type_id"]
                for observation in inputs.observations
            ),
        )
    channel.info(
        "observations_prepared",
        result="success",
        observations=len(inputs.observations),
        agent_types=len(inputs.type_records),
    )


def _log_frozen_measurement(
    measurement: Mapping[str, Any],
    *,
    logger: ReflectionTerminalLogger,
    asynchronous: bool,
) -> None:
    channel = logger.async_channel if asynchronous else logger.sync
    counts = measurement["counts"]
    tables = measurement["tables"]
    channel.info(
        "profiles_frozen",
        result="success",
        total=counts["realised_observation_count"],
        frozen=counts["frozen_profile_count"],
        semantic_failures=counts["semantic_failure_count"],
        presence_rows=len(tables["category_presence_table"]),
    )
    channel.info(
        "category_presence_built",
        result="success",
        categories=len(tables["high_level_category_table"]),
        rows=len(tables["category_presence_table"]),
        agent_types=counts["detected_agent_type_count"],
    )
    channel.info(
        "agent_type_separation_verified",
        result="success",
        agent_types=counts["detected_agent_type_count"],
        type_local_categories=len(tables["high_level_category_table"]),
        type_local_mappings=len(tables["low_to_high_mapping_table"]),
    )
    channel.info(
        "measurement_hashed",
        sha256=measurement["measurement_sha256"],
        source_sha256=measurement["source_json_sha256"],
        execution_sha256=measurement["execution_json_sha256"],
    )


def _observed(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return bool(value)
    return True


def _resolve_agent_type(measurement: dict[str, Any], requested: Any) -> dict[str, Any]:
    requested_text = _display_text(requested, field="agent_type")
    requested_normalized = requested_text.casefold()
    matches = [
        row
        for row in measurement["agent_types"]
        if requested_text == row["agent_type_id"]
        or requested_normalized == row["normalized_agent_type"]
        or requested_normalized == str(row["agent_type"]).casefold()
    ]
    if len(matches) != 1:
        raise ReflectionMeasurementError(
            f"Agent type {requested_text!r} does not exist in the frozen measurement"
        )
    return matches[0]


def _normalize_configuration(
    measurement: dict[str, Any],
    scope: dict[str, Any],
    configuration: Mapping[str, Any],
) -> dict[str, Any]:
    value = _json_copy(configuration)
    if not isinstance(value, dict):
        raise ReflectionMeasurementError("configuration must be an object")
    unexpected = sorted(set(value) - _CONFIGURATION_FIELDS)
    if unexpected:
        raise ReflectionMeasurementError(
            "configuration contains unsupported fields: " + ", ".join(unexpected)
        )
    if value.get("run_id") != measurement["run_id"]:
        raise ReflectionMeasurementError("configuration.run_id does not match measurement")
    configured_scope = _resolve_agent_type(measurement, value.get("agent_type"))
    if configured_scope["agent_type_id"] != scope["agent_type_id"]:
        raise ReflectionMeasurementError("configuration.agent_type does not match requested type")

    controls = value.get("context_controls")
    if not isinstance(controls, dict) or set(controls) != set(CONTEXT_CONTROL_FIELDS):
        raise ReflectionMeasurementError(
            "context_controls must explicitly define exactly: "
            + ", ".join(CONTEXT_CONTROL_FIELDS)
        )
    for field in CONTEXT_CONTROL_FIELDS:
        if not isinstance(controls[field], bool):
            raise ReflectionMeasurementError(f"context_controls.{field} must be Boolean")

    selected = value.get("controlled_highlevel_ids")
    if not isinstance(selected, list) or any(not isinstance(item, str) for item in selected):
        raise ReflectionMeasurementError("controlled_highlevel_ids must be an array of IDs")
    if len(selected) != len(set(selected)):
        raise ReflectionMeasurementError("controlled_highlevel_ids must be unique")
    available = {
        row["highlevel_id"]
        for row in measurement["tables"]["high_level_category_table"]
        if row["agent_type_id"] == scope["agent_type_id"]
    }
    unknown = sorted(set(selected) - available)
    if unknown:
        raise ReflectionMeasurementError(
            "controlled high-level IDs do not belong to the selected Agent type: "
            + ", ".join(unknown)
        )

    signature = {
        "algorithm": "reflection_control_configuration.v3",
        "run_id": measurement["run_id"],
        "normalized_agent_type": scope["normalized_agent_type"],
        "context_controls": {field: controls[field] for field in CONTEXT_CONTROL_FIELDS},
        "controlled_highlevel_ids": sorted(selected),
    }
    digest = _sha256(signature)
    configuration_id = _display_id("CFG", digest)
    supplied_id = value.get("configuration_id")
    supplied_sha = value.get("configuration_sha256")
    if (supplied_id is None) != (supplied_sha is None):
        raise ReflectionMeasurementError(
            "configuration_id and configuration_sha256 must be supplied together"
        )
    if supplied_id is not None and (
        supplied_id != configuration_id or supplied_sha != digest
    ):
        raise ReflectionMeasurementError("configuration identity does not match its controls")
    return {
        "run_id": measurement["run_id"],
        "agent_type": scope["agent_type"],
        "agent_type_id": scope["agent_type_id"],
        "normalized_agent_type": scope["normalized_agent_type"],
        "context_controls": {field: controls[field] for field in CONTEXT_CONTROL_FIELDS},
        "controlled_highlevel_ids": sorted(selected),
        "configuration_id": configuration_id,
        "configuration_sha256": digest,
    }


def _action_distributions(
    cohorts: list[dict[str, Any]],
    observation_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cohort in cohorts:
        counts: dict[bytes, dict[str, Any]] = {}
        for observation_id in cohort["observation_ids"]:
            action = observation_by_id[observation_id]["realised_action"]
            identity = {
                "action_space_id": action["action_space_id"],
                "action_key": action["key"],
                "action_label": action["label"],
            }
            token = _canonical_json_bytes(identity)
            counts.setdefault(token, {**identity, "count": 0})["count"] += 1
        for token in sorted(counts):
            row = counts[token]
            rows.append(
                {
                    "cohort_id": cohort["cohort_id"],
                    **row,
                    "share": row["count"] / cohort["observation_count"],
                    "table_schema": V3_TABLE_SCHEMA_VERSION,
                }
            )
    return rows


def _lowlevel_composition(
    cohorts: list[dict[str, Any]],
    configuration: dict[str, Any],
    measurement: dict[str, Any],
) -> list[dict[str, Any]]:
    selected = set(configuration["controlled_highlevel_ids"])
    mappings = [
        row
        for row in measurement["tables"]["low_to_high_mapping_table"]
        if row["highlevel_id"] in selected
        and row["agent_type_id"] == configuration["agent_type_id"]
    ]
    category_by_id = {
        row["highlevel_id"]: row
        for row in measurement["tables"]["high_level_category_table"]
    }
    observation_by_id = {
        row["observation_id"]: row for row in measurement["observations"]
    }
    output: list[dict[str, Any]] = []
    for cohort in cohorts:
        members = set(cohort["observation_ids"])
        for category_id in configuration["controlled_highlevel_ids"]:
            category_mappings = [
                row
                for row in mappings
                if row["highlevel_id"] == category_id
                and row["observation_id"] in members
            ]
            by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in category_mappings:
                by_label[str(row["low_level_label"])].append(row)
            if not by_label:
                output.append(
                    {
                        "cohort_id": cohort["cohort_id"],
                        "highlevel_id": category_id,
                        "highlevel_label": category_by_id[category_id]["highlevel_label"],
                        "category_present": bool(cohort["category_states"][category_id]),
                        "low_level_label": None,
                        "mapped_signal_count": 0,
                        "distinct_observation_count": 0,
                        "distinct_agent_count": 0,
                        "direction_composition": {},
                        "supporting_source_ids": [],
                        "table_schema": V3_TABLE_SCHEMA_VERSION,
                    }
                )
                continue
            for label in sorted(by_label, key=str.casefold):
                rows = by_label[label]
                observation_ids = {str(row["observation_id"]) for row in rows}
                directions = {
                    direction: sum(row["direction"] == direction for row in rows)
                    for direction in sorted(_SEMANTIC_DIRECTIONS)
                    if any(row["direction"] == direction for row in rows)
                }
                output.append(
                    {
                        "cohort_id": cohort["cohort_id"],
                        "highlevel_id": category_id,
                        "highlevel_label": category_by_id[category_id]["highlevel_label"],
                        "category_present": True,
                        "low_level_label": label,
                        "mapped_signal_count": len({str(row["signal_id"]) for row in rows}),
                        "distinct_observation_count": len(observation_ids),
                        "distinct_agent_count": len(
                            {
                                _canonical_json_bytes(observation_by_id[item]["agent_id"])
                                for item in observation_ids
                            }
                        ),
                        "direction_composition": directions,
                        "supporting_source_ids": sorted(
                            {str(row["source_ref_id"]) for row in rows}
                        ),
                        "table_schema": V3_TABLE_SCHEMA_VERSION,
                    }
                )
    return output


def _controlled_contrasts(
    cohorts: list[dict[str, Any]],
    action_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    actions_by_cohort: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
    for row in action_rows:
        actions_by_cohort[row["cohort_id"]][
            (str(row["action_space_id"]), str(row["action_key"]))
        ] = row
    contrasts: list[dict[str, Any]] = []
    registry: dict[str, str] = {}
    for left_index, left in enumerate(cohorts):
        for right in cohorts[left_index + 1 :]:
            fields = sorted(set(left["defining_key"]) | set(right["defining_key"]))
            differing = [
                field
                for field in fields
                if _canonical_json_bytes(left["defining_key"].get(field))
                != _canonical_json_bytes(right["defining_key"].get(field))
            ]
            if len(differing) != 1:
                continue
            field = differing[0]
            digest = _sha256(
                {
                    "algorithm": "one_control_contrast.v3",
                    "cohort_ids": sorted([left["cohort_id"], right["cohort_id"]]),
                    "differing_field": field,
                }
            )
            contrast_id = _display_id("CON", digest)
            _register_truncated_id(registry, contrast_id, digest)
            action_keys = sorted(
                set(actions_by_cohort[left["cohort_id"]])
                | set(actions_by_cohort[right["cohort_id"]])
            )
            differences = []
            for action_space_id, action_key in action_keys:
                left_row = actions_by_cohort[left["cohort_id"]].get(
                    (action_space_id, action_key)
                )
                right_row = actions_by_cohort[right["cohort_id"]].get(
                    (action_space_id, action_key)
                )
                left_share = float(left_row["share"]) if left_row else 0.0
                right_share = float(right_row["share"]) if right_row else 0.0
                differences.append(
                    {
                        "action_space_id": action_space_id,
                        "action_key": action_key,
                        "action_label": (
                            left_row or right_row or {}
                        ).get("action_label", ""),
                        "left_share": left_share,
                        "right_share": right_share,
                        "share_difference": right_share - left_share,
                    }
                )
            contrasts.append(
                {
                    "contrast_id": contrast_id,
                    "contrast_sha256": digest,
                    "differing_field": field,
                    "left_cohort_id": left["cohort_id"],
                    "right_cohort_id": right["cohort_id"],
                    "left_value": left["defining_key"].get(field),
                    "right_value": right["defining_key"].get(field),
                    "left_observation_count": left["observation_count"],
                    "right_observation_count": right["observation_count"],
                    "action_share_differences": differences,
                    "table_schema": V3_TABLE_SCHEMA_VERSION,
                }
            )
    return contrasts


def build_controlled_cohorts(
    measurement: Mapping[str, Any],
    *,
    agent_type: str,
    configuration: Mapping[str, Any],
    terminal_logger: ReflectionTerminalLogger | None = None,
) -> dict[str, Any]:
    """Build exact deterministic equivalence classes from frozen profiles."""

    logger = coerce_terminal_logger(terminal_logger)
    started_at = time.perf_counter()
    logger.sync.info(
        "controls_started",
        operation="apply_controls",
        run_id=measurement.get("run_id", ""),
        agent_type=agent_type,
        execution="local",
        llm_calls=0,
    )
    try:
        result = _build_controlled_cohorts_body(
            measurement,
            agent_type=agent_type,
            configuration=configuration,
        )
    except Exception as exc:
        logger.sync.error(
            "controls_failed",
            operation="apply_controls",
            run_id=measurement.get("run_id", ""),
            agent_type=agent_type,
            llm_calls=0,
            duration_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
            **error_fields(exc),
        )
        raise
    counts = result["counts"]
    logger.sync.info(
        "controls_applied",
        result="success",
        agent_type=result["agent_type"],
        agent_type_id=result["agent_type_id"],
        configuration_id=result["configuration"]["configuration_id"],
        cohorts=counts["cohort_count"],
        assigned=counts["assigned_observation_count"],
        unresolved=counts["unresolved_observation_count"],
        llm_calls=0,
        duration_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
    )
    return result


def _build_controlled_cohorts_body(
    measurement: Mapping[str, Any],
    *,
    agent_type: str,
    configuration: Mapping[str, Any],
) -> dict[str, Any]:
    frozen = validate_reflection_measurement(measurement)
    scope = _resolve_agent_type(frozen, agent_type)
    selected = _normalize_configuration(frozen, scope, configuration)
    observations = [
        row
        for row in frozen["observations"]
        if row["agent_type_id"] == scope["agent_type_id"]
    ]
    profiles = {
        row["observation_id"]: row
        for row in frozen["tables"]["observation_profile_table"]
        if row["agent_type_id"] == scope["agent_type_id"]
    }
    frozen_profiles = [
        profile for profile in profiles.values() if profile.get("profile_status") == "frozen"
    ]
    if observations and not frozen_profiles:
        reasons = sorted(
            {
                str(profile.get("semantic_error") or "semantic profile unavailable")
                for profile in profiles.values()
            }
        )
        detail = "; ".join(reasons)[:512]
        raise ReflectionMeasurementError(
            f"Cannot build cohorts for Agent type {scope['agent_type']!r}: "
            f"high-level consolidation failed for every observation. {detail}"
        )
    presence = {
        (row["observation_id"], row["highlevel_id"]): bool(row["category_present"])
        for row in frozen["tables"]["category_presence_table"]
        if row["agent_type_id"] == scope["agent_type_id"]
    }

    grouped: dict[bytes, list[dict[str, Any]]] = defaultdict(list)
    signatures: dict[bytes, dict[str, Any]] = {}
    unresolved: list[dict[str, Any]] = []
    for observation in observations:
        observation_id = str(observation["observation_id"])
        profile = profiles[observation_id]
        if profile["profile_status"] != "frozen":
            unresolved.append(
                {
                    "observation_id": observation_id,
                    "disposition": "semantic_failure",
                    "reason": profile.get("semantic_error") or "profile is not available",
                    "missing_fields": [],
                }
            )
            continue
        context_values: dict[str, Any] = {}
        missing_fields: list[str] = []
        for field in CONTEXT_CONTROL_FIELDS:
            if not selected["context_controls"][field]:
                continue
            value = observation["context"].get(field)
            if not _observed(value):
                missing_fields.append(field)
            else:
                context_values[field] = _json_copy(value)
        if missing_fields:
            unresolved.append(
                {
                    "observation_id": observation_id,
                    "disposition": "missing_enabled_context",
                    "reason": "Enabled context values are missing",
                    "missing_fields": sorted(missing_fields),
                }
            )
            continue
        category_states = {
            category_id: presence.get((observation_id, category_id), False)
            for category_id in selected["controlled_highlevel_ids"]
        }
        defining_key = {
            **context_values,
            **{
                f"category_present::{category_id}": category_states[category_id]
                for category_id in selected["controlled_highlevel_ids"]
            },
        }
        token = _canonical_json_bytes(defining_key)
        signatures[token] = {
            "context_values": context_values,
            "category_states": category_states,
            "defining_key": defining_key,
        }
        grouped[token].append(observation)

    cohort_registry: dict[str, str] = {}
    cohorts: list[dict[str, Any]] = []
    memberships: list[dict[str, Any]] = []
    for token in sorted(grouped):
        signature = signatures[token]
        digest = _sha256(
            {
                "algorithm": "exact_controlled_cohort.v3",
                "run_id": frozen["run_id"],
                "normalized_agent_type": scope["normalized_agent_type"],
                "context_controls": selected["context_controls"],
                "controlled_highlevel_ids": selected["controlled_highlevel_ids"],
                "cohort_key_values": signature["defining_key"],
            }
        )
        cohort_id = _display_id("COH", digest)
        _register_truncated_id(cohort_registry, cohort_id, digest)
        rows = sorted(grouped[token], key=lambda row: str(row["observation_id"]))
        agent_tokens = {_canonical_json_bytes(row["agent_id"]) for row in rows}
        cohort = {
            "cohort_id": cohort_id,
            "cohort_sha256": digest,
            "configuration_id": selected["configuration_id"],
            "agent_type_id": scope["agent_type_id"],
            "agent_type": scope["agent_type"],
            "defining_key": signature["defining_key"],
            "context_values": signature["context_values"],
            "category_states": signature["category_states"],
            "observation_count": len(rows),
            "distinct_agent_count": len(agent_tokens),
            "observation_ids": [str(row["observation_id"]) for row in rows],
            "source_references": sorted(
                {
                    source_span_id
                    for row in rows
                    for category_profile in profiles[str(row["observation_id"])].get(
                        "categories", []
                    )
                    for source_span_id in category_profile.get("source_span_ids", [])
                }
            ),
            "table_schema": V3_TABLE_SCHEMA_VERSION,
        }
        cohorts.append(cohort)
        memberships.extend(
            {
                "observation_id": row["observation_id"],
                "cohort_id": cohort_id,
                "agent_type_id": scope["agent_type_id"],
                "configuration_id": selected["configuration_id"],
                "table_schema": V3_TABLE_SCHEMA_VERSION,
            }
            for row in rows
        )

    observation_by_id = {row["observation_id"]: row for row in observations}
    action_rows = _action_distributions(cohorts, observation_by_id)
    lowlevel_rows = _lowlevel_composition(cohorts, selected, frozen)
    contrast_rows = _controlled_contrasts(cohorts, action_rows)
    result = {
        "schema": CONTROLLED_COHORT_SCHEMA_VERSION,
        "table_schema": V3_TABLE_SCHEMA_VERSION,
        "run_id": frozen["run_id"],
        "measurement_sha256": frozen["measurement_sha256"],
        "agent_type": scope["agent_type"],
        "agent_type_id": scope["agent_type_id"],
        "normalized_agent_type": scope["normalized_agent_type"],
        "configuration": {
            field: selected[field]
            for field in (
                "run_id",
                "agent_type",
                "context_controls",
                "controlled_highlevel_ids",
                "configuration_id",
                "configuration_sha256",
            )
        },
        "counts": {
            "observation_count": len(observations),
            "assigned_observation_count": len(memberships),
            "unresolved_observation_count": len(unresolved),
            "cohort_count": len(cohorts),
            "distinct_agent_count": len(
                {_canonical_json_bytes(row["agent_id"]) for row in observations}
            ),
        },
        "cohort_catalog": {row["cohort_id"]: row for row in cohorts},
        "observation_memberships": sorted(
            memberships, key=lambda row: str(row["observation_id"])
        ),
        "unresolved_observations": sorted(
            unresolved, key=lambda row: str(row["observation_id"])
        ),
        "action_distributions": action_rows,
        "lowlevel_composition": lowlevel_rows,
        "controlled_contrasts": contrast_rows,
    }
    if len(memberships) + len(unresolved) != len(observations):
        raise ReflectionMeasurementError(
            "Every realised observation must receive one cohort or unresolved disposition"
        )
    return _json_copy(result)


__all__ = [
    "CONTEXT_CONTROL_FIELDS",
    "CONTROLLED_COHORT_SCHEMA_VERSION",
    "DEFAULT_CONTEXT_CONTROLS",
    "MEASUREMENT_SCHEMA_VERSION",
    "ReflectionMeasurementError",
    "V3_TABLE_SCHEMA_VERSION",
    "build_controlled_cohorts",
    "run_reflection_measurement",
    "run_reflection_measurement_async",
    "validate_reflection_measurement",
]
