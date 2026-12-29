"""Executable Reflection Signal Pipeline v2.

The runtime accepts only ``reflection_signals.v2``. Historical v1 artifacts
remain loadable through the run store, but v1 uploads never enter this path.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import time
from typing import Any, Callable

from reflection_engine.Reflection_engine_main.comparability_cohorts import (
    COHORT_SCHEMA_VERSION,
    CONTROL_FIELDS,
    build_comparison_cohorts,
)
from reflection_engine.Reflection_engine_main.comparability_ingestion import (
    build_comparability_index,
)
from reflection_engine.Reflection_engine_main.processing.answer_signal_processing import (
    process_atomic_signals,
    process_atomic_signals_async,
    process_highlevel_and_vectors,
    process_highlevel_and_vectors_async,
)
from reflection_engine.Reflection_engine_main.processing.clustering_system_v2 import (
    run_answer_level_clustering,
    run_answer_level_topology_clustering,
)
from reflection_engine.Reflection_engine_main.processing.som_kmeans import (
    SOMKMeansConfig,
)
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    PRIMARY_REFLECTION_LLM_ROLE,
    llm_options_for_role,
    llm_options_from_reflection_configuration,
)
from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import (
    AsyncRequestLimiter,
    merged_limiter_snapshots,
    notify_progress,
    open_reflection_async_sessions,
    reflection_async_execution_enabled,
    reflection_role_concurrency,
)
from reflection_engine.Reflection_engine_main.table_registry import (
    INPUT_SCHEMA_VERSION,
    OUTPUT_TABLES,
    TABLE_SCHEMA_VERSION,
    empty_output_tables,
)
from reflection_engine.Reflection_engine_main.v2_contract import (
    AnswerUnit,
    V2RunContext,
    answer_ledger_rows,
    chain_step_rows,
    direct_carryover_rows,
    evidence_catalog_rows,
    normalize_v2_payload,
)
from reflection_engine.Reflection_engine_main.clustering_review import (
    decomposition_digest,
    validate_clustering_review,
    validate_review_against_numerical_rows,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import (
    build_controlled_cohorts,
    run_reflection_measurement,
    run_reflection_measurement_async,
)
from reflection_engine.Reflection_engine_main.terminal_logger import (
    ReflectionTerminalLogger,
    coerce_terminal_logger,
    error_fields,
)


# Compatibility name for callers that imported the old type. Its cardinality is
# now explicitly one object per answer.
ReflectionTask = AnswerUnit


def run_reflection_pipeline(
    uploaded_json: dict[str, Any],
    *,
    cohort_plan: dict[str, Any] | None = None,
    llm_configuration: dict[str, Any] | None = None,
    llm_options: dict[str, Any] | None = None,
    progress_callback: Callable[[dict[str, Any]], Any] | None = None,
    terminal_logger: ReflectionTerminalLogger | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Run the retained one-shot compatibility pipeline.

    The active UI calls :func:`run_reflection_decomposition`, then the staged
    SOM/Ward APIs and :func:`finalize_reflection_clustering`. This function is
    retained for non-UI regression callers that still exercise the former
    automatic clustering path; its clustering rows are not accepted as a v5
    completed topology artifact.

    ``llm_configuration`` is the validated credential-free descriptor.
    ``llm_options`` remains available for deterministic and legacy callers.
    """

    options = _pipeline_options(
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
                "run_reflection_pipeline cannot start its synchronous async boundary "
                "inside a running event loop; await run_reflection_pipeline_async instead"
            )
        return asyncio.run(
            _run_reflection_pipeline_async_with_options(
                uploaded_json,
                cohort_plan=cohort_plan,
                options=options,
                progress_callback=progress_callback,
            )
        )
    return _run_reflection_pipeline_sync(
        uploaded_json,
        options,
        cohort_plan,
        progress_callback,
    )


def run_reflection_decomposition(
    uploaded_json: dict[str, Any],
    *,
    cohort_plan: dict[str, Any] | None = None,
    llm_configuration: dict[str, Any] | None = None,
    llm_options: dict[str, Any] | None = None,
    progress_callback: Callable[[dict[str, Any]], Any] | None = None,
    terminal_logger: ReflectionTerminalLogger | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Run through semantic vectors and stop before any clustering model."""

    options = _pipeline_options(
        llm_configuration,
        llm_options,
        terminal_logger=terminal_logger,
    )
    options["_decomposition_only"] = True
    if reflection_async_execution_enabled(options):
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is not None:
            raise RuntimeError(
                "run_reflection_decomposition cannot start its synchronous async "
                "boundary inside a running event loop"
            )
        return asyncio.run(
            _run_reflection_pipeline_async_with_options(
                uploaded_json,
                cohort_plan=cohort_plan,
                options=options,
                progress_callback=progress_callback,
            )
        )
    return _run_reflection_pipeline_sync(
        uploaded_json,
        options,
        cohort_plan,
        progress_callback,
    )


async def run_reflection_pipeline_async(
    uploaded_json: dict[str, Any],
    *,
    cohort_plan: dict[str, Any] | None = None,
    llm_configuration: dict[str, Any] | None = None,
    llm_options: dict[str, Any] | None = None,
    progress_callback: Callable[[dict[str, Any]], Any] | None = None,
    terminal_logger: ReflectionTerminalLogger | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Run bounded asynchronous LLM stages and deterministic local reduction."""

    options = _pipeline_options(
        llm_configuration,
        llm_options,
        terminal_logger=terminal_logger,
    )
    return await _run_reflection_pipeline_async_with_options(
        uploaded_json,
        cohort_plan=cohort_plan,
        options=options,
        progress_callback=progress_callback,
    )


def _pipeline_options(
    llm_configuration: dict[str, Any] | None,
    llm_options: dict[str, Any] | None,
    *,
    terminal_logger: ReflectionTerminalLogger | None = None,
) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if llm_configuration is not None:
        options.update(
            llm_options_from_reflection_configuration(llm_configuration)
        )
    options.update(dict(llm_options or {}))
    options["_terminal_logger"] = coerce_terminal_logger(
        terminal_logger or options.get("_terminal_logger")
    )
    return options


def _run_reflection_pipeline_sync(
    uploaded_json: dict[str, Any],
    options: dict[str, Any],
    cohort_plan: dict[str, Any] | None,
    progress_callback: Callable[[dict[str, Any]], Any] | None,
) -> dict[str, list[dict[str, Any]]]:
    logger = coerce_terminal_logger(options.get("_terminal_logger"))
    started_at = time.perf_counter()
    logger.sync.info(
        "run_started",
        operation=(
            "decomposition_v2" if options.get("_decomposition_only") else "pipeline_v2"
        ),
        source_run_id=uploaded_json.get("run_id", ""),
        execution="sync",
        provider=_pipeline_provider(options),
    )
    try:
        result = _run_reflection_pipeline_sync_body(
            uploaded_json,
            options,
            cohort_plan,
            progress_callback,
        )
    except Exception as exc:
        logger.sync.error(
            "run_failed",
            operation="pipeline_v2",
            execution="sync",
            duration_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
            **error_fields(exc),
        )
        raise
    request_facts = _provider_attempt_facts(result.get("event_log_table", []))
    logger.sync.info(
        "run_completed",
        operation="pipeline_v2",
        result="success",
        execution="sync",
        submitted=request_facts["submitted"],
        request_attempts_failed=request_facts["failed"],
        retries=request_facts["retries"],
        duration_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
    )
    return result


def _run_reflection_pipeline_sync_body(
    uploaded_json: dict[str, Any],
    options: dict[str, Any],
    cohort_plan: dict[str, Any] | None,
    progress_callback: Callable[[dict[str, Any]], Any] | None,
) -> dict[str, list[dict[str, Any]]]:
    logger = coerce_terminal_logger(options.get("_terminal_logger"))
    context, tables = _prepare_pipeline(uploaded_json, cohort_plan)
    ready_units = [unit for unit in context.answer_units if unit.status == "ready"]
    logger.sync.info(
        "upload_validated",
        result="success",
        schema=uploaded_json.get("schema_version", ""),
        observations=len(context.answer_units),
        ready=len(ready_units),
        rejected=sum(unit.status == "rejected" for unit in context.answer_units),
    )
    atomic_started_at = time.perf_counter()
    logger.sync.info(
        "stage_started",
        stage="atomic",
        work_total=sum(len(unit.chain_steps) for unit in ready_units),
    )
    atomic = process_atomic_signals(
        context,
        llm_options=llm_options_for_role(options, "signal_decomposition"),
    )
    _add_atomic_tables(tables, atomic)
    atomic_attempts = [
        row for row in atomic.event_rows if row.get("phase") == "atomic_labeling"
    ]
    atomic_facts = _provider_attempt_facts(atomic_attempts)
    logger.sync.info(
        "stage_completed",
        stage="atomic",
        result="success",
        disposition=(
            "with_failures"
            if any(row.get("status") == "failed" for row in atomic_attempts)
            else "complete"
        ),
        provider_attempts_submitted=atomic_facts["submitted"],
        retries=atomic_facts["retries"],
        work_succeeded=sum(unit.status == "ready" for unit in context.answer_units),
        work_failed=sum(unit.status == "rejected" for unit in context.answer_units),
        signals=len(atomic.signal_rows),
        duration_ms=round((time.perf_counter() - atomic_started_at) * 1000.0, 3),
    )
    _notify_progress_sync(
        progress_callback,
        {
            "phase": "atomic",
            "completed": len(ready_units),
            "total": len(ready_units),
            "answer_unit_id": (
                ready_units[-1].answer_unit_id if ready_units else ""
            ),
        },
    )
    semantic_started_at = time.perf_counter()
    logger.sync.info(
        "stage_started",
        stage="high_level",
        logical_groups=len({row["comparison_group_id"] for row in atomic.signal_rows}),
        signals=len(atomic.signal_rows),
    )
    semantic = process_highlevel_and_vectors(
        context,
        tables["low_level_signal_table"],
        llm_options=llm_options_for_role(options, "consolidation"),
    )
    _add_semantic_tables(tables, semantic)
    semantic_attempts = [
        row
        for row in semantic.event_rows
        if row.get("phase") == "high_level_consolidation"
    ]
    logger.sync.info(
        "stage_completed",
        stage="high_level",
        result="success",
        submitted=len(semantic_attempts),
        succeeded=sum(row.get("status") == "ok" for row in semantic_attempts),
        failed=sum(row.get("status") == "failed" for row in semantic_attempts),
        retries=sum(row.get("status") == "retry" for row in semantic_attempts),
        duration_ms=round((time.perf_counter() - semantic_started_at) * 1000.0, 3),
    )
    group_ids = sorted(
        {
            str(row["comparison_group_id"])
            for row in tables["low_level_signal_table"]
        }
    )
    _notify_progress_sync(
        progress_callback,
        {
            "phase": "high_level",
            "completed": len(group_ids),
            "total": len(group_ids),
            "comparison_group_id": group_ids[-1] if group_ids else "",
        },
    )
    _notify_progress_sync(
        progress_callback,
        {
            "phase": "vectors",
            "completed": len(group_ids),
            "total": len(group_ids),
        },
    )
    if options.get("_decomposition_only"):
        result = _finish_decomposition(context, tables)
    else:
        _notify_progress_sync(
            progress_callback,
            {"phase": "clustering", "completed": 0, "total": 1},
        )
        result = _finish_pipeline(context, tables, semantic, options)
    _notify_progress_sync(
        progress_callback,
        {"phase": "complete", "completed": 1, "total": 1},
    )
    return result


def _notify_progress_sync(
    callback: Callable[[dict[str, Any]], Any] | None,
    event: dict[str, Any],
) -> None:
    """Notify a synchronous caller inline without threads or an event loop."""

    if callback is None:
        return
    result = callback(dict(event))
    if inspect.isawaitable(result):
        close = getattr(result, "close", None)
        if callable(close):
            close()
        raise TypeError(
            "The synchronous reflection pipeline requires a synchronous "
            "progress callback."
        )


async def _run_reflection_pipeline_async_with_options(
    uploaded_json: dict[str, Any],
    *,
    cohort_plan: dict[str, Any] | None,
    options: dict[str, Any],
    progress_callback: Callable[[dict[str, Any]], Any] | None,
) -> dict[str, list[dict[str, Any]]]:
    logger = coerce_terminal_logger(options.get("_terminal_logger"))
    started_at = time.perf_counter()
    atomic_concurrency = reflection_role_concurrency(
        options, "signal_decomposition"
    )
    consolidation_concurrency = reflection_role_concurrency(
        options, "consolidation"
    )
    logger.async_channel.info(
        "run_started",
        operation=(
            "decomposition_v2" if options.get("_decomposition_only") else "pipeline_v2"
        ),
        source_run_id=uploaded_json.get("run_id", ""),
        execution="async",
        provider=_pipeline_provider(options),
        atomic_concurrency=atomic_concurrency,
        consolidation_concurrency=consolidation_concurrency,
    )
    try:
        result, request_snapshot, retries = await _run_reflection_pipeline_async_body(
            uploaded_json,
            cohort_plan=cohort_plan,
            options=options,
            progress_callback=progress_callback,
        )
    except Exception as exc:
        logger.async_channel.error(
            "run_failed",
            operation="pipeline_v2",
            execution="async",
            duration_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
            **error_fields(exc),
        )
        raise
    logger.async_channel.info(
        "run_completed",
        operation="pipeline_v2",
        result="success",
        execution="async",
        submitted=request_snapshot["requests_submitted"],
        requests_succeeded=request_snapshot["requests_succeeded"],
        request_attempts_failed=request_snapshot["request_attempts_failed"],
        retries=retries,
        max_active=request_snapshot["max_active"],
        duration_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
    )
    return result


async def _run_reflection_pipeline_async_body(
    uploaded_json: dict[str, Any],
    *,
    cohort_plan: dict[str, Any] | None,
    options: dict[str, Any],
    progress_callback: Callable[[dict[str, Any]], Any] | None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int], int]:
    logger = coerce_terminal_logger(options.get("_terminal_logger"))
    context, tables = _prepare_pipeline(uploaded_json, cohort_plan)
    ready_units = [unit for unit in context.answer_units if unit.status == "ready"]
    logger.async_channel.info(
        "upload_validated",
        result="success",
        schema=uploaded_json.get("schema_version", ""),
        observations=len(context.answer_units),
        ready=len(ready_units),
        rejected=sum(unit.status == "rejected" for unit in context.answer_units),
    )
    # Independent per-stage ceilings; the decomposition stage is fully awaited
    # below before the high-level stage starts, so the two semaphores never
    # contend across stages.
    atomic_limiter = AsyncRequestLimiter(
        reflection_role_concurrency(options, "signal_decomposition"),
        terminal_logger=logger,
    )
    consolidation_limiter = AsyncRequestLimiter(
        reflection_role_concurrency(options, "consolidation"),
        terminal_logger=logger,
    )
    atomic_started_at = time.perf_counter()
    logger.async_channel.info(
        "stage_started",
        stage="atomic",
        work_total=sum(len(unit.chain_steps) for unit in ready_units),
        concurrency=atomic_limiter.limit,
    )
    async with open_reflection_async_sessions(options) as sessions:
        atomic = await process_atomic_signals_async(
            context,
            llm_options=llm_options_for_role(options, "signal_decomposition"),
            limiter=atomic_limiter,
            async_session=sessions.get("signal_decomposition"),
            progress_callback=progress_callback,
        )
        _add_atomic_tables(tables, atomic)
        atomic_attempts = [
            row for row in atomic.event_rows if row.get("phase") == "atomic_labeling"
        ]
        logger.async_channel.info(
            "stage_completed",
            stage="atomic",
            result="success",
            disposition=(
                "with_failures"
                if any(row.get("status") == "failed" for row in atomic_attempts)
                else "complete"
            ),
            work_scheduled=sum(len(unit.chain_steps) for unit in ready_units),
            work_succeeded=sum(unit.status == "ready" for unit in context.answer_units),
            work_failed=sum(unit.status == "rejected" for unit in context.answer_units),
            provider_attempts_submitted=atomic_limiter.requests_submitted,
            request_attempts_failed=atomic_limiter.request_attempts_failed,
            retries=atomic_limiter.retries,
            max_active=atomic_limiter.max_active_requests,
            signals=len(atomic.signal_rows),
            duration_ms=round((time.perf_counter() - atomic_started_at) * 1000.0, 3),
        )
        semantic_started_at = time.perf_counter()
        logger.async_channel.info(
            "stage_started",
            stage="high_level",
            logical_groups=len({row["comparison_group_id"] for row in atomic.signal_rows}),
            concurrency=consolidation_limiter.limit,
            signals=len(atomic.signal_rows),
        )
        semantic = await process_highlevel_and_vectors_async(
            context,
            tables["low_level_signal_table"],
            llm_options=llm_options_for_role(options, "consolidation"),
            limiter=consolidation_limiter,
            async_session=sessions.get("consolidation"),
            progress_callback=progress_callback,
        )
        _add_semantic_tables(tables, semantic)
        semantic_attempts = [
            row
            for row in semantic.event_rows
            if row.get("phase") == "high_level_consolidation"
        ]
        logger.async_channel.info(
            "stage_completed",
            stage="high_level",
            result="success",
            provider_attempts_submitted=consolidation_limiter.requests_submitted,
            request_attempts_failed=consolidation_limiter.request_attempts_failed,
            retries=consolidation_limiter.retries,
            succeeded=sum(row.get("status") == "ok" for row in semantic_attempts),
            failed=sum(row.get("status") == "failed" for row in semantic_attempts),
            max_active=consolidation_limiter.max_active_requests,
            duration_ms=round((time.perf_counter() - semantic_started_at) * 1000.0, 3),
        )

    vector_group_count = len(
        {
            str(row["comparison_group_id"])
            for row in tables["low_level_signal_table"]
        }
    )
    await notify_progress(
        progress_callback,
        {
            "phase": "vectors",
            "completed": vector_group_count,
            "total": vector_group_count,
        },
    )

    if options.get("_decomposition_only"):
        result = _finish_decomposition(context, tables)
    else:
        await notify_progress(
            progress_callback,
            {"phase": "clustering", "completed": 0, "total": 1},
        )
        result = _finish_pipeline(context, tables, semantic, options)
    await notify_progress(
        progress_callback,
        {
            "phase": "complete",
            "completed": 1,
            "total": 1,
            "max_active_requests": max(
                atomic_limiter.max_active_requests,
                consolidation_limiter.max_active_requests,
            ),
        },
    )
    retry_count = atomic_limiter.retries + consolidation_limiter.retries
    snapshot = merged_limiter_snapshots(
        atomic_limiter.snapshot(),
        consolidation_limiter.snapshot(),
    )
    return result, snapshot, retry_count


def _pipeline_provider(options: dict[str, Any]) -> str:
    configuration = options.get("llm_configuration")
    reflection = (
        configuration.get(PRIMARY_REFLECTION_LLM_ROLE)
        if isinstance(configuration, dict)
        else None
    )
    if isinstance(reflection, dict):
        return str(reflection.get("provider") or "configured")
    if any(callable(options.get(name)) for name in (
        "atomic_batch_labeler",
        "atomic_labeler",
        "highlevel_consolidator",
    )):
        return "injected"
    return "local"


def _provider_attempt_facts(rows: Any) -> dict[str, int]:
    attempts: dict[tuple[str, str, int], set[str]] = {}
    for row in rows:
        if row.get("phase") not in {"atomic_labeling", "high_level_consolidation"}:
            continue
        phase = str(row.get("phase") or "")
        work_id = str(
            row.get("atomic_batch_id")
            or row.get("comparison_group_id")
            or row.get("chain_step_id")
            or row.get("answer_unit_id")
            or "request"
        )
        key = (phase, work_id, int(row.get("attempt_index") or 0))
        attempts.setdefault(key, set()).add(str(row.get("status") or ""))
    return {
        "submitted": len(attempts),
        "failed": sum(
            bool({"retry", "failed"}.intersection(statuses))
            for statuses in attempts.values()
        ),
        "retries": sum("retry" in statuses for statuses in attempts.values()),
    }


def _prepare_pipeline(
    uploaded_json: dict[str, Any],
    cohort_plan: dict[str, Any] | None = None,
) -> tuple[V2RunContext, dict[str, list[dict[str, Any]]]]:
    context = normalize_v2_payload(uploaded_json)
    tables = empty_output_tables()

    if cohort_plan is not None:
        _apply_comparison_cohorts(context, cohort_plan, tables)
    else:
        for unit in context.answer_units:
            unit.cohort_id = unit.comparison_group_id
        _add_legacy_group_metadata(context, tables)

    tables["evidence_catalog_table"].extend(evidence_catalog_rows(context))
    tables["answer_ledger_table"].extend(answer_ledger_rows(context))
    tables["chain_step_table"].extend(chain_step_rows(context))
    tables["direct_carryover_table"].extend(direct_carryover_rows(context))
    _add_contextual_tables(tables, context)

    for unit in context.answer_units:
        if unit.status == "rejected":
            tables["event_log_table"].append(
                {
                    "answer_unit_id": unit.answer_unit_id,
                    "decision_context_id": unit.decision_context_id,
                    "agent_id": unit.agent_id,
                    "tick": unit.tick,
                    "phase": "v2_contract_validation",
                    "status": "failed",
                    "error": unit.exclusion_reason,
                    "table_schema_version": TABLE_SCHEMA_VERSION,
                }
            )
        elif unit.status == "outcome_only":
            tables["event_log_table"].append(
                {
                    "answer_unit_id": unit.answer_unit_id,
                    "decision_context_id": unit.decision_context_id,
                    "agent_id": unit.agent_id,
                    "tick": unit.tick,
                    "phase": "v2_contract_validation",
                    "status": "outcome_only",
                    "error": "",
                    "table_schema_version": TABLE_SCHEMA_VERSION,
                }
            )

    return context, tables


def _add_legacy_group_metadata(
    context: V2RunContext,
    tables: dict[str, list[dict[str, Any]]],
) -> None:
    """Represent direct API grouping without claiming inferred route controls."""

    for field in CONTROL_FIELDS:
        tables["comparability_control_table"].append(
            {
                "run_id": context.run_id,
                "control_name": field,
                "enabled": False,
                "detected_values": [],
                "compatibility_mode": "legacy_answer_slot_grouping",
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
        )
    by_group: dict[str, list[AnswerUnit]] = {}
    for unit in context.answer_units:
        by_group.setdefault(unit.comparison_group_id, []).append(unit)
        if unit.task_status == "completed":
            tables["comparability_observation_table"].append(
                {
                    "observation_id": unit.answer_unit_id,
                    "decision_context_id": unit.decision_context_id,
                    "task_id": unit.task_id,
                    "agent_id": unit.agent_id,
                    "agent_type": unit.agent_type,
                    "decision_point": unit.decision_point,
                    "tick": unit.tick,
                    "source_answer_slot_id": unit.answer_slot_id,
                    "cohort_id": unit.comparison_group_id,
                    "enabled_values": {
                        "legacy_comparison_group_id": unit.comparison_group_id
                    },
                    "eligible": True,
                    "exclusion_reason": "",
                    "missing_enabled_fields": [],
                    "compatibility_mode": "legacy_answer_slot_grouping",
                    "table_schema_version": TABLE_SCHEMA_VERSION,
                }
            )
    for group_id, units in sorted(by_group.items()):
        completed = [unit for unit in units if unit.task_status == "completed"]
        tables["comparison_cohort_table"].append(
            {
                "cohort_id": group_id,
                "signature_sha256": "",
                "algorithm": "legacy_answer_slot_grouping",
                "enabled_values": {"legacy_comparison_group_id": group_id},
                "observation_count": len(completed),
                "distinct_agent_count": len(
                    {str(unit.agent_id) for unit in completed}
                ),
                "decision_context_count": len(
                    {unit.decision_context_id for unit in completed}
                ),
                "operational_size_status": (
                    "eligible" if len(completed) >= 4 else "insufficient_observations"
                ),
                "observation_ids": sorted(
                    unit.answer_unit_id for unit in completed
                ),
                "agent_ids": sorted(
                    {str(unit.agent_id) for unit in completed}
                ),
                "decision_context_ids": sorted(
                    {unit.decision_context_id for unit in completed}
                ),
                "agent_types": sorted({unit.agent_type for unit in completed}),
                "decision_points": sorted(
                    {unit.decision_point for unit in completed}
                ),
                "ticks": sorted({unit.tick for unit in completed}),
                "abm_colours": [],
                "contacted_before_decision_values": [],
                "full_task_ids": [],
                "routed_task_ids": [],
                "action_space_ids": [],
                "source_answer_slot_ids": sorted(
                    {unit.answer_slot_id for unit in completed}
                ),
                "run_id": context.run_id,
                "controls": {},
                "compatibility_mode": "legacy_answer_slot_grouping",
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
        )


def _json_token(value: Any) -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("cohort plan values must be finite JSON") from exc


def _apply_comparison_cohorts(
    context: V2RunContext,
    cohort_plan: dict[str, Any],
    tables: dict[str, list[dict[str, Any]]],
) -> None:
    """Validate a frozen plan and attach its groups before any LLM work."""

    context.cohort_plan_applied = True
    if not isinstance(cohort_plan, dict):
        raise TypeError("cohort_plan must be an object")
    if cohort_plan.get("schema_version") != COHORT_SCHEMA_VERSION:
        raise ValueError(f"cohort_plan must use {COHORT_SCHEMA_VERSION!r}")
    if cohort_plan.get("run_id") != context.run_id:
        raise ValueError("cohort plan and reflection payload run IDs do not match")
    controls = cohort_plan.get("controls")
    if not isinstance(controls, dict) or set(controls) != set(CONTROL_FIELDS):
        raise ValueError("cohort plan controls are incomplete")
    if any(not isinstance(controls[field], bool) for field in CONTROL_FIELDS):
        raise ValueError("cohort plan controls must be Boolean")

    # The plan is a frozen execution boundary, not a caller-supplied hint. Rebuild
    # it from the normalized canonical payload so altered identities, values,
    # memberships, or catalogues fail before any LLM request can be issued.
    expected_plan = build_comparison_cohorts(
        build_comparability_index(context.payload),
        controls,
    )
    if _json_token(cohort_plan) != _json_token(expected_plan):
        raise ValueError(
            "cohort plan does not match the canonical execution payload and "
            "frozen controls"
        )
    catalog = cohort_plan.get("cohort_catalog")
    memberships = cohort_plan.get("observation_memberships")
    ineligible = cohort_plan.get("ineligible_observations")
    if not isinstance(catalog, dict):
        raise TypeError("cohort_plan.cohort_catalog must be an object")
    if not isinstance(memberships, list) or not isinstance(ineligible, list):
        raise TypeError("cohort plan memberships must be arrays")

    units_by_id = context.units_by_id
    completed_ids = {
        unit.answer_unit_id
        for unit in context.answer_units
        if unit.task_status == "completed"
    }
    eligible_by_id: dict[str, dict[str, Any]] = {}
    ineligible_by_id: dict[str, dict[str, Any]] = {}
    for row_index, row in enumerate(memberships):
        if not isinstance(row, dict):
            raise TypeError(
                f"cohort_plan.observation_memberships[{row_index}] must be an object"
            )
        observation_id = str(row.get("observation_id") or "").strip()
        cohort_id = str(row.get("cohort_id") or "").strip()
        if not observation_id or not cohort_id:
            raise ValueError("eligible cohort membership identities must be non-empty")
        if observation_id in eligible_by_id:
            raise ValueError(f"duplicate cohort membership for {observation_id!r}")
        if cohort_id not in catalog:
            raise ValueError(f"membership references unknown cohort {cohort_id!r}")
        eligible_by_id[observation_id] = row
    for row_index, row in enumerate(ineligible):
        if not isinstance(row, dict):
            raise TypeError(
                f"cohort_plan.ineligible_observations[{row_index}] must be an object"
            )
        observation_id = str(row.get("observation_id") or "").strip()
        if not observation_id:
            raise ValueError("ineligible observation identity must be non-empty")
        if observation_id in ineligible_by_id or observation_id in eligible_by_id:
            raise ValueError(f"duplicate cohort disposition for {observation_id!r}")
        ineligible_by_id[observation_id] = row
    planned_ids = set(eligible_by_id) | set(ineligible_by_id)
    if planned_ids != completed_ids:
        missing = sorted(completed_ids - planned_ids)
        unexpected = sorted(planned_ids - completed_ids)
        raise ValueError(
            "cohort plan must disposition every completed answer unit; "
            f"missing={missing}, unexpected={unexpected}"
        )

    members_by_cohort: dict[str, set[str]] = {}
    for observation_id, row in eligible_by_id.items():
        unit = units_by_id.get(observation_id)
        if unit is None:
            raise ValueError(f"unknown cohort observation {observation_id!r}")
        expected_id = f"{unit.decision_context_id}::{unit.task_id}"
        checks = {
            "observation_id": expected_id,
            "decision_context_id": unit.decision_context_id,
            "task_id": unit.task_id,
            "agent_id": unit.agent_id,
            "agent_type": unit.agent_type,
            "decision_point": unit.decision_point,
            "tick": unit.tick,
            "source_answer_slot_id": unit.answer_slot_id,
        }
        for field, expected in checks.items():
            if _json_token(row.get(field)) != _json_token(expected):
                raise ValueError(
                    f"cohort membership {observation_id!r} has mismatched {field}"
                )
        cohort_id = str(row["cohort_id"])
        unit.cohort_id = cohort_id
        unit.comparison_group_id = cohort_id
        members_by_cohort.setdefault(cohort_id, set()).add(observation_id)

    for observation_id, row in ineligible_by_id.items():
        unit = units_by_id.get(observation_id)
        if unit is None:
            raise ValueError(f"unknown ineligible observation {observation_id!r}")
        unit.cohort_id = None
        unit.comparison_group_id = None
        missing = row.get("missing_enabled_fields") or []
        unit.reject(
            "unresolved comparability: missing enabled fields "
            + ", ".join(str(field) for field in missing)
        )

    if set(members_by_cohort) != set(catalog):
        raise ValueError("cohort catalogue and membership cohorts do not match")
    for cohort_id, record in catalog.items():
        if not isinstance(record, dict):
            raise TypeError(f"cohort catalogue record {cohort_id!r} must be an object")
        expected_ids = {str(value) for value in record.get("observation_ids", [])}
        if expected_ids != members_by_cohort[cohort_id]:
            raise ValueError(f"cohort {cohort_id!r} observation catalogue is stale")
        if int(record.get("observation_count", -1)) != len(expected_ids):
            raise ValueError(f"cohort {cohort_id!r} observation count is stale")

    all_rows = [*memberships, *ineligible]
    detected_by_control: dict[str, list[Any]] = {}
    for field in CONTROL_FIELDS:
        values: dict[str, Any] = {}
        for row in all_rows:
            value = row.get(field)
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            values.setdefault(_json_token(value), value)
        detected_by_control[field] = [values[key] for key in sorted(values)]
        tables["comparability_control_table"].append(
            {
                "run_id": context.run_id,
                "control_name": field,
                "enabled": controls[field],
                "detected_values": detected_by_control[field],
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
        )
    for cohort_id in sorted(catalog):
        tables["comparison_cohort_table"].append(
            {
                **dict(catalog[cohort_id]),
                "run_id": context.run_id,
                "controls": dict(controls),
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
        )
    for row in sorted(memberships, key=lambda item: str(item["observation_id"])):
        tables["comparability_observation_table"].append(
            {
                **dict(row),
                "eligible": True,
                "exclusion_reason": "",
                "missing_enabled_fields": [],
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
        )
    for row in sorted(ineligible, key=lambda item: str(item["observation_id"])):
        tables["comparability_observation_table"].append(
            {
                **dict(row),
                "cohort_id": None,
                "eligible": False,
                "exclusion_reason": str(row.get("reason") or ""),
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
        )


def _add_atomic_tables(
    tables: dict[str, list[dict[str, Any]]],
    atomic: Any,
) -> None:
    tables["low_level_signal_table"].extend(atomic.signal_rows)
    tables["signal_occurrence_table"].extend(atomic.occurrence_rows)
    tables["event_log_table"].extend(atomic.event_rows)


def _add_semantic_tables(
    tables: dict[str, list[dict[str, Any]]],
    semantic: Any,
) -> None:
    tables["translation_layer_table"].extend(semantic.translation_rows)
    tables["numerical_vector_table"].extend(semantic.numerical_rows)
    tables["vector_trace_table"].extend(semantic.vector_trace_rows)
    tables["classification_table"].extend(semantic.classification_rows)
    tables["event_log_table"].extend(semantic.event_rows)


def _finish_decomposition(
    context: V2RunContext,
    tables: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Assemble a complete, cluster-empty table bundle for draft storage."""

    tables["decision_context_table"].extend(
        decision.table_row() for decision in context.decisions
    )
    tables["response_table"].extend(
        unit.response_row() for unit in context.answer_units
    )
    tables["tick_summary_table"].extend(_tick_summary_rows(tables, context))
    _validate_referential_integrity(tables)
    return {name: list(tables[name]) for name in OUTPUT_TABLES}


def finalize_reflection_clustering(
    uploaded_json: dict[str, Any],
    decomposition_tables: dict[str, list[dict[str, Any]]],
    clustering_review: dict[str, Any],
    *,
    partial_dominance_threshold: float = 0.70,
    progress_callback: Callable[[str], Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Validate a frozen review and build the completed result tables."""

    if progress_callback is not None:
        progress_callback("validate")
    review = validate_clustering_review(clustering_review)
    if review["status"] not in {"ready_to_finalize", "complete"}:
        raise ValueError("clustering review is not ready to finalize")
    if decomposition_digest(decomposition_tables) != review["decomposition_hash"]:
        raise ValueError("decomposition tables changed after clustering review began")
    if not isinstance(decomposition_tables, dict) or set(
        decomposition_tables
    ) != set(OUTPUT_TABLES):
        raise ValueError("decomposition table bundle is incomplete")

    tables = json.loads(
        json.dumps(
            decomposition_tables,
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    cluster_table_names = {
        "cluster_assignment_table",
        "cluster_plot_table",
        "cluster_model_summary_table",
        "cluster_calibration_table",
        "som_node_table",
        "som_component_plane_table",
        "cluster_boundary_table",
        "cluster_prototype_summary_table",
        "cluster_decision_summary_table",
        "flagged_agent_table",
    }
    if any(tables[name] for name in cluster_table_names):
        raise ValueError("decomposition draft already contains clustering rows")
    context = normalize_v2_payload(uploaded_json)
    _revalidate_decomposition_cohorts(context, tables)
    review = validate_review_against_numerical_rows(
        review,
        tables["numerical_vector_table"],
    )

    response_rows = tables["response_table"]
    response_by_id = {
        str(row.get("answer_unit_id") or ""): row for row in response_rows
    }
    if set(response_by_id) != set(context.units_by_id):
        raise ValueError("decomposition response coverage does not match upload")
    for unit in context.answer_units:
        row = response_by_id[unit.answer_unit_id]
        checks = {
            "decision_context_id": unit.decision_context_id,
            "agent_id": unit.agent_id,
            "decision_point": unit.decision_point,
            "tick": unit.tick,
            "task_id": unit.task_id,
            "answer_slot_id": unit.answer_slot_id,
        }
        for field, expected in checks.items():
            if _json_token(row.get(field)) != _json_token(expected):
                raise ValueError(
                    f"decomposition response {unit.answer_unit_id!r} changed {field}"
                )
        cohort_id = row.get("cohort_id")
        unit.cohort_id = str(cohort_id) if cohort_id else None
        unit.comparison_group_id = unit.cohort_id
        unit.vector_status = str(row.get("vector_status") or unit.vector_status)

    if progress_callback is not None:
        progress_callback("assign")
    result = run_answer_level_topology_clustering(
        context,
        tables["numerical_vector_table"],
        review,
        partial_dominance_threshold=float(partial_dominance_threshold),
    )
    tables["cluster_assignment_table"].extend(result.assignment_rows)
    tables["cluster_plot_table"].extend(result.plot_rows)
    tables["cluster_model_summary_table"].extend(result.model_summary_rows)
    tables["som_node_table"].extend(result.som_node_rows)
    tables["som_component_plane_table"].extend(
        result.som_component_plane_rows
    )
    tables["cluster_boundary_table"].extend(result.boundary_rows)
    tables["cluster_prototype_summary_table"].extend(
        result.prototype_summary_rows
    )
    tables["cluster_decision_summary_table"].extend(
        result.decision_summary_rows
    )
    tables["flagged_agent_table"].extend(result.flagged_answer_rows)
    tables["event_log_table"].extend(result.event_rows)
    if progress_callback is not None:
        progress_callback("audit")
    _add_nonoperational_group_rows(tables, context, run_clustering=True)
    tables["tick_summary_table"] = _tick_summary_rows(tables, context)
    _validate_referential_integrity(tables)
    return {name: list(tables[name]) for name in OUTPUT_TABLES}


def _revalidate_decomposition_cohorts(
    context: V2RunContext,
    tables: dict[str, list[dict[str, Any]]],
) -> None:
    """Rebuild frozen controls/memberships from canonical input at finalisation."""

    control_rows = tables["comparability_control_table"]
    controls: dict[str, bool] = {}
    for row in control_rows:
        name = str(row.get("control_name") or "")
        if name not in CONTROL_FIELDS or name in controls:
            raise ValueError("decomposition comparability controls are invalid")
        enabled = row.get("enabled")
        if not isinstance(enabled, bool):
            raise ValueError("decomposition comparability controls must be Boolean")
        controls[name] = enabled
    if set(controls) != set(CONTROL_FIELDS):
        raise ValueError("decomposition comparability controls are incomplete")

    expected_plan = build_comparison_cohorts(
        build_comparability_index(context.payload),
        controls,
    )
    expected_tables = empty_output_tables()
    _apply_comparison_cohorts(context, expected_plan, expected_tables)
    for table_name in (
        "comparability_control_table",
        "comparison_cohort_table",
        "comparability_observation_table",
    ):
        if _json_token(tables[table_name]) != _json_token(
            expected_tables[table_name]
        ):
            raise ValueError(
                f"decomposition {table_name} does not match canonical input"
            )


def _finish_pipeline(
    context: V2RunContext,
    tables: dict[str, list[dict[str, Any]]],
    semantic: Any,
    options: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Retained pre-review automatic-clustering compatibility reducer."""
    run_clustering = options.get("run_clustering", True) is not False
    if run_clustering and semantic.numerical_rows:
        cluster_result = run_answer_level_clustering(
            context,
            semantic.numerical_rows,
            clustering_config=_clustering_config(options.get("clustering_config")),
            partial_dominance_threshold=float(
                options.get("partial_dominance_threshold", 0.70)
            ),
        )
        tables["cluster_assignment_table"].extend(
            cluster_result.assignment_rows
        )
        tables["cluster_plot_table"].extend(cluster_result.plot_rows)
        tables["cluster_model_summary_table"].extend(
            cluster_result.model_summary_rows
        )
        tables["cluster_calibration_table"].extend(
            cluster_result.calibration_rows
        )
        tables["som_node_table"].extend(cluster_result.som_node_rows)
        tables["cluster_decision_summary_table"].extend(
            cluster_result.decision_summary_rows
        )
        tables["flagged_agent_table"].extend(
            cluster_result.flagged_answer_rows
        )
        tables["event_log_table"].extend(cluster_result.event_rows)

    _add_nonoperational_group_rows(
        tables,
        context,
        run_clustering=run_clustering,
    )
    tables["decision_context_table"].extend(
        decision.table_row() for decision in context.decisions
    )
    tables["response_table"].extend(
        unit.response_row() for unit in context.answer_units
    )
    tables["tick_summary_table"].extend(_tick_summary_rows(tables, context))
    _validate_referential_integrity(tables)
    return {name: list(tables[name]) for name in OUTPUT_TABLES}


def normalize_uploaded_reflection_json(
    payload: dict[str, Any],
) -> list[AnswerUnit]:
    """Validate v2 input and return one normalized object per planned answer."""

    return normalize_v2_payload(payload).answer_units


def normalize_reflection_signals_v2(payload: dict[str, Any]) -> V2RunContext:
    """Return the complete deterministic v2 normalization context."""

    return normalize_v2_payload(payload)


def _clustering_config(value: Any) -> SOMKMeansConfig | None:
    if value is None or isinstance(value, SOMKMeansConfig):
        return value
    if isinstance(value, dict):
        return SOMKMeansConfig(**value)
    raise TypeError("clustering_config must be a dictionary, SOMKMeansConfig, or None")


def _add_contextual_tables(
    tables: dict[str, list[dict[str, Any]]],
    context: V2RunContext,
) -> None:
    payload = context.payload
    for table_name in (
        "grid_state_table",
        "agent_placement_table",
        "simulation_tool_call_table",
        "group_action_table",
    ):
        rows = _context_rows(payload, table_name)
        tables[table_name].extend(
            {
                **dict(row),
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
            for row in rows
            if isinstance(row, dict)
        )

    seen_memory: set[tuple[str, str]] = set()
    for raw_agent in payload.get("agents", []):
        if not isinstance(raw_agent, dict):
            continue
        agent_id = raw_agent.get("agent_id")
        for decision in raw_agent.get("decisions", []):
            if not isinstance(decision, dict):
                continue
            for memory in _list_catalogue(decision.get("memory_events")):
                event_id = str(
                    memory.get("memory_event_id")
                    or memory.get("summary_id")
                    or ""
                )
                key = (str(agent_id), event_id)
                if event_id and key in seen_memory:
                    continue
                if event_id:
                    seen_memory.add(key)
                tables["agent_memory_table"].append(
                    {
                        "agent_id": agent_id,
                        "decision_context_id": decision.get(
                            "decision_context_id"
                        ),
                        "decision_point": decision.get("decision_point"),
                        "tick": decision.get("tick"),
                        **dict(memory),
                        "table_schema_version": TABLE_SCHEMA_VERSION,
                    }
                )


def _context_rows(payload: dict[str, Any], table_name: str) -> list[dict[str, Any]]:
    containers = (
        payload,
        payload.get("simulation_context"),
        payload.get("context_tables"),
        payload.get("extras"),
    )
    for container in containers:
        if not isinstance(container, dict):
            continue
        value = container.get(table_name)
        if isinstance(value, list):
            return [dict(row) for row in value if isinstance(row, dict)]
    return []


def _list_catalogue(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [dict(row) for row in value if isinstance(row, dict)]
    if isinstance(value, dict):
        for key in ("items", "records", "events"):
            rows = value.get(key)
            if isinstance(rows, list):
                return [dict(row) for row in rows if isinstance(row, dict)]
    return []


def _add_nonoperational_group_rows(
    tables: dict[str, list[dict[str, Any]]],
    context: V2RunContext,
    *,
    run_clustering: bool,
) -> None:
    existing = {
        str(row.get("comparison_group_id"))
        for row in tables["cluster_model_summary_table"]
    }
    by_group: dict[str, list[AnswerUnit]] = {}
    for unit in context.answer_units:
        if unit.cohort_id:
            by_group.setdefault(unit.cohort_id, []).append(unit)

    for group_id, units in sorted(by_group.items()):
        if group_id in existing:
            continue
        vectorized = sum(unit.vector_status == "vectorized" for unit in units)
        if not run_clustering and vectorized:
            status = "clustering_disabled"
            reason = "Clustering was explicitly disabled for this run."
        elif not vectorized:
            status = "not_vectorized"
            reason = (
                "No answer in this comparison group produced an eligible "
                "high-level numerical vector."
            )
        else:
            status = "non_operational"
            reason = "The comparison group did not produce an operational model."
        answer_slot_ids = sorted({unit.answer_slot_id for unit in units})
        decision_points = sorted({unit.decision_point for unit in units})
        ticks = sorted({unit.tick for unit in units})
        tables["cluster_model_summary_table"].append(
            {
                "answer_slot_id": (
                    answer_slot_ids[0] if len(answer_slot_ids) == 1 else None
                ),
                "answer_slot_ids": answer_slot_ids,
                "comparison_group_id": group_id,
                "cohort_id": group_id,
                "decision_point": (
                    decision_points[0] if len(decision_points) == 1 else None
                ),
                "decision_points": decision_points,
                "tick": ticks[0] if len(ticks) == 1 else None,
                "ticks": ticks,
                "distinct_agent_count": len(
                    {str(unit.agent_id) for unit in units}
                ),
                "answer_unit_count": len(units),
                "vectorized_answer_count": vectorized,
                "missing_rejected_answer_count": sum(
                    unit.status in {"rejected", "outcome_only"}
                    or unit.vector_status != "vectorized"
                    for unit in units
                ),
                "rejected_answer_count": sum(
                    unit.status == "rejected" for unit in units
                ),
                "status": status,
                "reason": reason,
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
        )


def _tick_summary_rows(
    tables: dict[str, list[dict[str, Any]]],
    context: V2RunContext,
) -> list[dict[str, Any]]:
    temporal_groups = sorted(
        {
            (unit.decision_point, unit.tick)
            for unit in context.answer_units
        }
    )
    clustered_ids = {
        str(row.get("answer_unit_id"))
        for row in tables["cluster_assignment_table"]
        if row.get("cluster_id") is not None
    }
    tool_rows = tables["simulation_tool_call_table"]
    output: list[dict[str, Any]] = []
    for decision_point, tick in temporal_groups:
        units = [
            unit
            for unit in context.answer_units
            if unit.decision_point == decision_point and unit.tick == tick
        ]
        contexts = {
            unit.decision_context_id for unit in units
        }
        output.append(
            {
                "decision_point": decision_point,
                "tick": tick,
                "active_agent_count": len(
                    {str(unit.agent_id) for unit in units}
                ),
                "decision_context_count": len(contexts),
                "total_answer_unit_count": len(units),
                "completed_answer_count": sum(
                    unit.task_status == "completed" for unit in units
                ),
                "outcome_only_answer_count": sum(
                    unit.status == "outcome_only" for unit in units
                ),
                "rejected_answer_count": sum(
                    unit.status == "rejected" for unit in units
                ),
                "distinct_answer_slot_count": len(
                    {unit.answer_slot_id for unit in units}
                ),
                "vectorized_answer_count": sum(
                    unit.vector_status == "vectorized" for unit in units
                ),
                "clustered_answer_count": sum(
                    unit.answer_unit_id in clustered_ids for unit in units
                ),
                "tag_resolution_failure_count": sum(
                    any(
                        marker in unit.exclusion_reason
                        for marker in (
                            "unresolved evidence alias",
                            "ambiguous",
                            "canonical content",
                            "canonical source identity",
                            "answer-ledger source",
                            "carryover provenance",
                        )
                    )
                    for unit in units
                ),
                "atomic_labeling_failure_count": sum(
                    "atomic labeling failed" in unit.exclusion_reason
                    for unit in units
                ),
                "simulation_tool_call_total": sum(
                    _row_decision_point(row) == decision_point
                    and _row_tick(row) == tick
                    for row in tool_rows
                ),
                "pipeline_schema_version": INPUT_SCHEMA_VERSION,
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
        )
    return output


def _row_tick(row: dict[str, Any]) -> int | None:
    value = row.get("tick", row.get("active_step"))
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _row_decision_point(row: dict[str, Any]) -> int | None:
    value = row.get("decision_point")
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _validate_referential_integrity(
    tables: dict[str, list[dict[str, Any]]],
) -> None:
    response_rows = tables["response_table"]
    responses_by_answer = {
        str(row["answer_unit_id"]): row for row in response_rows
    }
    answer_ids = {
        str(row["answer_unit_id"]) for row in response_rows
    }
    response_ids = {
        str(row["response_id"]) for row in response_rows
    }
    group_ids = {
        str(row["comparison_group_id"]) for row in response_rows
    }
    evidence_owner = {
        str(row["evidence_ref_id"]): str(row["answer_unit_id"])
        for row in tables["evidence_catalog_table"]
    }
    evidence_ids = set(evidence_owner)
    chain_owner = {
        str(row["chain_step_id"]): str(row["answer_unit_id"])
        for row in tables["chain_step_table"]
    }
    chain_ids = set(chain_owner)
    signal_owner = {
        str(row["signal_id"]): str(row["answer_unit_id"])
        for row in tables["low_level_signal_table"]
    }
    signal_ids = set(signal_owner)
    errors: list[str] = []

    for field, values, row_count, table_name in (
        ("answer_unit_id", answer_ids, len(response_rows), "response_table"),
        ("response_id", response_ids, len(response_rows), "response_table"),
        (
            "evidence_ref_id",
            evidence_ids,
            len(tables["evidence_catalog_table"]),
            "evidence_catalog_table",
        ),
        (
            "chain_step_id",
            chain_ids,
            len(tables["chain_step_table"]),
            "chain_step_table",
        ),
        (
            "signal_id",
            signal_ids,
            len(tables["low_level_signal_table"]),
            "low_level_signal_table",
        ),
    ):
        if len(values) != row_count:
            errors.append(f"{table_name}.{field} is not unique")

    def require(
        rows: list[dict[str, Any]],
        field: str,
        valid: set[str],
        table_name: str,
        *,
        allow_empty: bool = False,
    ) -> None:
        for index, row in enumerate(rows):
            value = row.get(field)
            if allow_empty and value in (None, ""):
                continue
            if str(value) not in valid:
                errors.append(
                    f"{table_name}[{index}].{field}={value!r} has no parent"
                )

    for table_name in (
        "evidence_catalog_table",
        "chain_step_table",
        "low_level_signal_table",
        "signal_occurrence_table",
        "translation_layer_table",
        "numerical_vector_table",
        "vector_trace_table",
        "classification_table",
        "cluster_assignment_table",
        "cluster_plot_table",
        "flagged_agent_table",
    ):
        require(
            tables[table_name],
            "answer_unit_id",
            answer_ids,
            table_name,
        )
        for index, row in enumerate(tables[table_name]):
            parent = responses_by_answer.get(str(row.get("answer_unit_id")))
            if parent is None:
                continue
            for field in (
                "response_id",
                "decision_context_id",
                "answer_slot_id",
                "comparison_group_id",
                "cohort_id",
            ):
                if field in row and str(row.get(field)) != str(parent.get(field)):
                    errors.append(
                        f"{table_name}[{index}].{field} does not match its "
                        "answer-unit parent"
                    )
    for table_name in (
        "low_level_signal_table",
        "translation_layer_table",
        "numerical_vector_table",
        "vector_trace_table",
        "classification_table",
        "cluster_assignment_table",
        "cluster_plot_table",
        "flagged_agent_table",
    ):
        require(
            tables[table_name],
            "response_id",
            response_ids,
            table_name,
        )
    require(
        tables["chain_step_table"],
        "evidence_ref_id",
        evidence_ids,
        "chain_step_table",
    )
    require(
        tables["low_level_signal_table"],
        "evidence_ref_id",
        evidence_ids,
        "low_level_signal_table",
    )
    require(
        tables["signal_occurrence_table"],
        "signal_id",
        signal_ids,
        "signal_occurrence_table",
    )
    require(
        tables["signal_occurrence_table"],
        "chain_step_id",
        chain_ids,
        "signal_occurrence_table",
    )
    require(
        tables["translation_layer_table"],
        "signal_id",
        signal_ids,
        "translation_layer_table",
    )
    require(
        tables["vector_trace_table"],
        "signal_id",
        signal_ids,
        "vector_trace_table",
    )
    require(
        tables["vector_trace_table"],
        "evidence_ref_id",
        evidence_ids,
        "vector_trace_table",
    )
    for table_name, parent_field, owner in (
        ("chain_step_table", "evidence_ref_id", evidence_owner),
        ("low_level_signal_table", "evidence_ref_id", evidence_owner),
        ("signal_occurrence_table", "signal_id", signal_owner),
        ("signal_occurrence_table", "chain_step_id", chain_owner),
        ("translation_layer_table", "signal_id", signal_owner),
        ("vector_trace_table", "signal_id", signal_owner),
        ("vector_trace_table", "evidence_ref_id", evidence_owner),
    ):
        for index, row in enumerate(tables[table_name]):
            parent_id = str(row.get(parent_field))
            expected_answer = owner.get(parent_id)
            if (
                expected_answer is not None
                and expected_answer != str(row.get("answer_unit_id"))
            ):
                errors.append(
                    f"{table_name}[{index}].{parent_field} belongs to a "
                    "different answer unit"
                )
    for table_name in (
        "low_level_signal_table",
        "translation_layer_table",
        "numerical_vector_table",
        "vector_trace_table",
        "classification_table",
        "cluster_assignment_table",
        "cluster_plot_table",
        "cluster_model_summary_table",
        "cluster_calibration_table",
        "som_node_table",
        "som_component_plane_table",
        "cluster_boundary_table",
        "cluster_prototype_summary_table",
        "cluster_decision_summary_table",
        "flagged_agent_table",
    ):
        require(
            tables[table_name],
            "comparison_group_id",
            group_ids,
            table_name,
        )
    require(
        tables["answer_ledger_table"],
        "target_answer_unit_id",
        answer_ids,
        "answer_ledger_table",
    )
    for index, row in enumerate(tables["answer_ledger_table"]):
        source = row.get("source_answer_unit_id")
        references = row.get("referencing_chain_step_ids") or []
        if not isinstance(references, list):
            errors.append(
                f"answer_ledger_table[{index}].referencing_chain_step_ids "
                "must be a list"
            )
            references = []
        for chain_id in references:
            if str(chain_id) not in chain_ids:
                errors.append(
                    f"answer_ledger_table[{index}] references unknown "
                    f"chain_step_id {chain_id!r}"
                )
            elif chain_owner[str(chain_id)] != str(
                row["target_answer_unit_id"]
            ):
                errors.append(
                    f"answer_ledger_table[{index}] references a chain step "
                    "owned by another answer unit"
                )
        if bool(row.get("explicit_use")) != bool(references):
            errors.append(
                f"answer_ledger_table[{index}] explicit-use flag does not "
                "match its chain-step references"
            )
        if (
            row.get("availability_status") == "available"
            and str(source) not in answer_ids
        ):
            errors.append(
                "answer_ledger_table"
                f"[{index}].source_answer_unit_id={source!r} has no parent"
            )
        if (
            row.get("availability_status") == "available"
            and str(source) in answer_ids
        ):
            source_parent = responses_by_answer[str(source)]
            target_parent = responses_by_answer[
                str(row["target_answer_unit_id"])
            ]
            if (
                source_parent.get("decision_context_id")
                != target_parent.get("decision_context_id")
            ):
                errors.append(
                    f"answer_ledger_table[{index}] crosses decision contexts"
                )
            if int(source_parent.get("task_ordinal", 0)) >= int(
                target_parent.get("task_ordinal", 0)
            ):
                errors.append(
                    f"answer_ledger_table[{index}] source is not an earlier task"
                )
    require(
        tables["direct_carryover_table"],
        "target_answer_unit_id",
        answer_ids,
        "direct_carryover_table",
    )
    for index, row in enumerate(tables["direct_carryover_table"]):
        source = row.get("source_answer_unit_id")
        if (
            row.get("carryover_type") == "direct_same_decision"
            and str(source) not in answer_ids
        ):
            errors.append(
                "direct_carryover_table"
                f"[{index}].source_answer_unit_id={source!r} has no parent"
            )
        elif row.get("carryover_type") == "direct_same_decision":
            source_parent = responses_by_answer[str(source)]
            target_parent = responses_by_answer[
                str(row["target_answer_unit_id"])
            ]
            if (
                source_parent.get("decision_context_id")
                != target_parent.get("decision_context_id")
            ):
                errors.append(
                    f"direct_carryover_table[{index}] same-decision edge "
                    "crosses decision contexts"
                )
    if errors:
        raise RuntimeError(
            "Reflection v2 flattened-table referential integrity failed: "
            + "; ".join(errors)
        )


__all__ = [
    "OUTPUT_TABLES",
    "ReflectionTask",
    "normalize_reflection_signals_v2",
    "normalize_uploaded_reflection_json",
    "finalize_reflection_clustering",
    "build_controlled_cohorts",
    "run_reflection_measurement",
    "run_reflection_measurement_async",
    "run_reflection_decomposition",
    "run_reflection_pipeline",
]
