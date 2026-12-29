"""Answer-local v2 atomic signals, consolidation, and numerical weighting."""
from __future__ import annotations

from ..labelling_codebook import SIGNAL_FIELDS, codebook_from_options

from reflection_engine.Reflection_engine_main.llm.provider_recovery import (
    gather_settled,
)

import asyncio
import hashlib
import inspect
import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable

from reflection_engine.Reflection_engine_main.llm_agents.agent_atomic_labeler import (
    ATOMIC_BATCH_SIZE,
    AtomicBatchOutcome,
    AtomicLabelingError,
    AtomicSignalLabeler,
)
from reflection_engine.Reflection_engine_main.llm_agents.json_response_parser import (
    extract_first_json_object,
)
from reflection_engine.Reflection_engine_main.llm_client import ReflectionLLMClient
from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import (
    AsyncInvocationError,
    AsyncRequestLimiter,
    async_retry_delays,
    invocation_metrics,
    notify_progress,
    provider_retry_after_seconds,
)
from reflection_engine.Reflection_engine_main.table_registry import (
    TABLE_SCHEMA_VERSION,
    VECTOR_POLICY_VERSION,
)
from reflection_engine.Reflection_engine_main.v2_contract import (
    AnswerUnit,
    ChainStep,
    V2RunContext,
)
from reflection_engine.Reflection_engine_main.terminal_logger import (
    classify_error,
    coerce_terminal_logger,
    error_fields,
)


HIGHLEVEL_MAX_ATTEMPTS = 3


@dataclass
class HighlevelConsolidationError(RuntimeError):
    message: str
    attempts: list[dict[str, Any]]

    def __str__(self) -> str:
        return self.message


@dataclass
class AtomicProcessingResult:
    signal_rows: list[dict[str, Any]]
    occurrence_rows: list[dict[str, Any]]
    event_rows: list[dict[str, Any]]


@dataclass
class SemanticProcessingResult:
    translation_rows: list[dict[str, Any]]
    numerical_rows: list[dict[str, Any]]
    vector_trace_rows: list[dict[str, Any]]
    classification_rows: list[dict[str, Any]]
    event_rows: list[dict[str, Any]]
    basis_by_group: dict[str, list[dict[str, Any]]]


@dataclass
class _AtomicUnitOutcome:
    unit: AnswerUnit
    candidates: list[dict[str, Any]]
    event_rows: list[dict[str, Any]]
    error: str = ""


@dataclass(frozen=True)
class _AtomicWorkBatch:
    batch_id: str
    items: tuple[tuple[AnswerUnit, ChainStep], ...]


@dataclass
class _ConsolidationOutcome:
    result: dict[str, Any] | None
    attempts: list[dict[str, Any]]
    error: str = ""


def process_atomic_signals(
    context: V2RunContext,
    *,
    llm_options: dict[str, Any] | None = None,
) -> AtomicProcessingResult:
    """Batch providers while preserving legacy single-item callback behavior."""

    if _uses_legacy_atomic_callback(llm_options):
        return _process_atomic_signals_legacy(
            context,
            llm_options=llm_options,
        )
    return _process_atomic_signals_batched(
        context,
        llm_options=llm_options,
    )


def _process_atomic_signals_legacy(
    context: V2RunContext,
    *,
    llm_options: dict[str, Any] | None = None,
) -> AtomicProcessingResult:
    """Run the compatibility path for an injected one-segment callback."""

    checkpoint = _execution_checkpoint(llm_options)
    batches = _atomic_work_batches(context, codebook_from_options(llm_options or {}))
    cached_stage = _load_atomic_stage_checkpoint(checkpoint, context, batches)
    if cached_stage is not None:
        return cached_stage
    labeler_options = dict(llm_options or {})
    labeler_options["_atomic_attempt_history"] = _atomic_attempt_history(checkpoint)
    labeler_options["_atomic_attempt_checkpoint"] = _atomic_attempt_checkpoint_callback(checkpoint, labeler_options.get("_cancellation_check"))
    labeler = AtomicSignalLabeler(llm_options=labeler_options)
    all_signals: list[dict[str, Any]] = []
    all_occurrences: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    ready_units = [unit for unit in context.answer_units if unit.status == "ready"]
    for completed, unit in enumerate(ready_units, start=1):
        _check_cancellation(llm_options)
        candidates: list[dict[str, Any]] = []
        failed = False
        for step in unit.chain_steps:
            cached, pending = _cached_atomic_outcome(
                checkpoint,
                [(unit, step)],
            )
            if not pending:
                atoms = cached.atoms_by_item[step.chain_step_id]
                attempts = cached.attempts_by_item[step.chain_step_id]
            else:
                try:
                    atoms, attempts = labeler.label_segment(unit, step)
                    _save_atomic_items(
                        checkpoint,
                        [(unit, step)],
                        AtomicBatchOutcome(
                            atoms_by_item={step.chain_step_id: atoms},
                            attempts_by_item={step.chain_step_id: attempts},
                            errors_by_item={},
                        ),
                    )
                    _check_cancellation(llm_options)
                except AtomicLabelingError as exc:
                    _save_atomic_attempt_audit(
                        checkpoint,
                        unit,
                        step,
                        exc.attempts,
                    )
                    events.extend(
                        {
                            "answer_unit_id": unit.answer_unit_id,
                            "decision_context_id": unit.decision_context_id,
                            "agent_id": unit.agent_id,
                            "tick": unit.tick,
                            "phase": "atomic_labeling",
                            "chain_step_id": step.chain_step_id,
                            "status": "failed",
                            "attempt_index": attempt.get("attempt_index"),
                            "error": attempt.get("error") or str(exc),
                            "table_schema_version": TABLE_SCHEMA_VERSION,
                        }
                        for attempt in exc.attempts
                    )
                    unit.reject(str(exc))
                    failed = True
                    break
            events.extend(
                {
                    "answer_unit_id": unit.answer_unit_id,
                    "decision_context_id": unit.decision_context_id,
                    "agent_id": unit.agent_id,
                    "tick": unit.tick,
                    "phase": "atomic_labeling",
                    "chain_step_id": step.chain_step_id,
                    "status": "ok" if attempt["ok"] else "retry",
                    "attempt_index": attempt["attempt_index"],
                    "error": attempt.get("error", ""),
                    "table_schema_version": TABLE_SCHEMA_VERSION,
                }
                for attempt in attempts
            )

            edge = next(
                (
                    row
                    for row in unit.direct_carryover_rows
                    if row.get("target_chain_position") == step.chain_position
                ),
                None,
            )
            for atom in atoms:
                candidates.append(
                    {
                        **atom,
                        "step": step,
                        "canonical_y_start": (
                            step.canonical_y_start + atom["source_start"]
                        ),
                        "canonical_y_end": (
                            step.canonical_y_start + atom["source_end"]
                        ),
                        "direct_carryover_edge_id": (
                            edge.get("carryover_edge_id") if edge else ""
                        ),
                        "direct_carryover_type": (
                            edge.get("carryover_type") if edge else ""
                        ),
                    }
                )
        if failed:
            continue
        signal_rows, occurrence_rows = _deduplicate_answer(unit, candidates)
        unit.unique_atom_count = len(signal_rows)
        unit.vector_status = (
            "pending_highlevel_mapping" if signal_rows else "no_atomic_signals"
        )
        all_signals.extend(signal_rows)
        all_occurrences.extend(occurrence_rows)

    result = AtomicProcessingResult(
        signal_rows=all_signals,
        occurrence_rows=all_occurrences,
        event_rows=events,
    )
    _save_atomic_stage_checkpoint(checkpoint, context, batches, result)
    return result


async def process_atomic_signals_async(
    context: V2RunContext,
    *,
    llm_options: dict[str, Any] | None = None,
    limiter: AsyncRequestLimiter,
    async_session: Any = None,
    progress_callback: Callable[[dict[str, Any]], Any] | None = None,
) -> AtomicProcessingResult:
    """Batch async providers while preserving legacy callback behavior."""

    if _uses_legacy_atomic_callback(llm_options):
        return await _process_atomic_signals_async_legacy(
            context,
            llm_options=llm_options,
            limiter=limiter,
            async_session=async_session,
            progress_callback=progress_callback,
        )
    return await _process_atomic_signals_async_batched(
        context,
        llm_options=llm_options,
        limiter=limiter,
        async_session=async_session,
        progress_callback=progress_callback,
    )


async def _process_atomic_signals_async_legacy(
    context: V2RunContext,
    *,
    llm_options: dict[str, Any] | None = None,
    limiter: AsyncRequestLimiter,
    async_session: Any = None,
    progress_callback: Callable[[dict[str, Any]], Any] | None = None,
) -> AtomicProcessingResult:
    """Run the existing answer-concurrent one-segment callback path."""

    ready_units = [unit for unit in context.answer_units if unit.status == "ready"]
    checkpoint = _execution_checkpoint(llm_options)
    batches = _atomic_work_batches(context, codebook_from_options(llm_options or {}))
    cached_stage = _load_atomic_stage_checkpoint(checkpoint, context, batches)
    if cached_stage is not None:
        for completed, unit in enumerate(ready_units, start=1):
            await notify_progress(
                progress_callback,
                {
                    "phase": "atomic",
                    "completed": completed,
                    "total": len(ready_units),
                    "answer_unit_id": unit.answer_unit_id,
                    "resumed": True,
                },
            )
        return cached_stage
    labeler_options = dict(llm_options or {})
    labeler_options["_atomic_attempt_history"] = _atomic_attempt_history(checkpoint)
    labeler_options["_atomic_attempt_checkpoint"] = _atomic_attempt_checkpoint_callback(checkpoint, labeler_options.get("_cancellation_check"))
    labeler = AtomicSignalLabeler(llm_options=labeler_options)
    logger = coerce_terminal_logger((llm_options or {}).get("_terminal_logger"))
    completed = 0

    async def process_unit(unit: AnswerUnit) -> _AtomicUnitOutcome:
        nonlocal completed
        _check_cancellation(llm_options)
        candidates: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        error = ""
        for step in unit.chain_steps:
            cached, pending = _cached_atomic_outcome(
                checkpoint,
                [(unit, step)],
            )
            if not pending:
                atoms = cached.atoms_by_item[step.chain_step_id]
                attempts = cached.attempts_by_item[step.chain_step_id]
            else:
                try:
                    atoms, attempts = await labeler.label_segment_async(
                        unit,
                        step,
                        limiter=limiter,
                        async_session=async_session,
                    )
                    _save_atomic_items(
                        checkpoint,
                        [(unit, step)],
                        AtomicBatchOutcome(
                            atoms_by_item={step.chain_step_id: atoms},
                            attempts_by_item={step.chain_step_id: attempts},
                            errors_by_item={},
                        ),
                    )
                    _check_cancellation(llm_options)
                except AtomicLabelingError as exc:
                    _save_atomic_attempt_audit(
                        checkpoint,
                        unit,
                        step,
                        exc.attempts,
                    )
                    events.extend(
                        _atomic_attempt_event(
                            unit,
                            step.chain_step_id,
                            attempt,
                            terminal_failure=True,
                        )
                        for attempt in exc.attempts
                    )
                    error = str(exc)
                    break
            events.extend(
                _atomic_attempt_event(
                    unit,
                    step.chain_step_id,
                    attempt,
                    terminal_failure=False,
                )
                for attempt in attempts
            )
            candidates.extend(_atomic_candidates(unit, step, atoms))

        completed += 1
        await notify_progress(
            progress_callback,
            {
                "phase": "atomic",
                "completed": completed,
                "total": len(ready_units),
                "answer_unit_id": unit.answer_unit_id,
            },
        )
        return _AtomicUnitOutcome(
            unit=unit,
            candidates=candidates,
            event_rows=events,
            error=error,
        )

    tasks = []
    for index, unit in enumerate(ready_units, start=1):
        logger.async_channel.debug(
            "work_scheduled",
            stage="atomic",
            observation_id=unit.answer_unit_id,
            scheduled=f"{index}/{len(ready_units)}",
            segments=len(unit.chain_steps),
        )
        tasks.append(process_unit(unit))
    outcomes = await gather_settled(*tasks)
    all_signals: list[dict[str, Any]] = []
    all_occurrences: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    # asyncio.gather returns results in submission order, independent of
    # provider completion order.
    for outcome in outcomes:
        unit = outcome.unit
        events.extend(outcome.event_rows)
        if outcome.error:
            unit.reject(outcome.error)
            continue
        signal_rows, occurrence_rows = _deduplicate_answer(
            unit,
            outcome.candidates,
        )
        unit.unique_atom_count = len(signal_rows)
        unit.vector_status = (
            "pending_highlevel_mapping" if signal_rows else "no_atomic_signals"
        )
        all_signals.extend(signal_rows)
        all_occurrences.extend(occurrence_rows)

    result = AtomicProcessingResult(
        signal_rows=all_signals,
        occurrence_rows=all_occurrences,
        event_rows=events,
    )
    _save_atomic_stage_checkpoint(checkpoint, context, batches, result)
    return result


def _uses_legacy_atomic_callback(
    llm_options: dict[str, Any] | None,
) -> bool:
    options = dict(llm_options or {})
    return (
        callable(options.get("atomic_labeler"))
        and not callable(options.get("atomic_batch_labeler"))
    )


def _routed_batches(items, book):
    """Pack resolved steps and provider work independently in traversal order."""
    buffers = {True: [], False: []}
    ordinals = {True: 0, False: 0}

    def take(local):
        ordinals[local] += 1
        prefix = "structured" if local else "atomic"
        batch = _AtomicWorkBatch(f"{prefix}-batch-{ordinals[local]:06d}", tuple(buffers[local]))
        buffers[local].clear()
        return batch

    for unit, step in items:
        local = book.route(step)[0] is not None
        buffers[local].append((unit, step))
        if len(buffers[local]) == ATOMIC_BATCH_SIZE:
            yield take(local)
    for local in buffers:
        if buffers[local]:
            yield take(local)


def _atomic_work_batches(context: V2RunContext, book=None) -> list[_AtomicWorkBatch]:
    """Pack by cohort and Agent without ever crossing a cohort boundary."""

    if not context.cohort_plan_applied:
        grouped_by_agent: dict[
            tuple[str, str], list[tuple[AnswerUnit, ChainStep]]
        ] = {}
        for unit in context.answer_units:
            if unit.status != "ready":
                continue
            agent_key = (type(unit.agent_id).__name__, str(unit.agent_id))
            grouped_by_agent.setdefault(agent_key, []).extend(
                (unit, step) for step in unit.chain_steps
            )
        ordered_items = [
            item
            for agent_items in grouped_by_agent.values()
            for item in agent_items
        ]
        if book:
            return list(_routed_batches(ordered_items, book))
        return [
            _AtomicWorkBatch(
                batch_id=f"atomic-batch-{index // ATOMIC_BATCH_SIZE + 1:06d}",
                items=tuple(
                    ordered_items[index:index + ATOMIC_BATCH_SIZE]
                ),
            )
            for index in range(0, len(ordered_items), ATOMIC_BATCH_SIZE)
        ]

    grouped: dict[
        str,
        dict[tuple[str, str], list[tuple[AnswerUnit, ChainStep]]],
    ] = {}
    for unit in context.answer_units:
        if unit.status != "ready":
            continue
        if not unit.cohort_id:
            continue
        agent_key = (type(unit.agent_id).__name__, str(unit.agent_id))
        grouped.setdefault(unit.cohort_id, {}).setdefault(agent_key, []).extend(
            (unit, step) for step in unit.chain_steps
        )

    batches: list[_AtomicWorkBatch] = []
    batch_ordinal = 0
    for cohort_id in sorted(grouped):
        ordered_items = [
            item
            for agent_items in grouped[cohort_id].values()
            for item in agent_items
        ]
        if book:
            for batch in _routed_batches(ordered_items, book):
                batches.append(_AtomicWorkBatch(f"{cohort_id}::{batch.batch_id}", batch.items))
            continue
        for index in range(0, len(ordered_items), ATOMIC_BATCH_SIZE):
            batch_ordinal += 1
            batches.append(
                _AtomicWorkBatch(
                    batch_id=f"atomic-batch-{batch_ordinal:06d}",
                    items=tuple(
                        ordered_items[index:index + ATOMIC_BATCH_SIZE]
                    ),
                )
            )
    return batches


def _execution_checkpoint(llm_options: dict[str, Any] | None) -> Any:
    checkpoint = dict(llm_options or {}).get("_execution_checkpoint")
    if checkpoint is None:
        return None
    required = ("load_work", "save_work")
    if not all(callable(getattr(checkpoint, name, None)) for name in required):
        raise TypeError("_execution_checkpoint does not implement the checkpoint contract")
    return checkpoint


def _check_cancellation(llm_options: dict[str, Any] | None) -> None:
    callback = dict(llm_options or {}).get("_cancellation_check")
    if callable(callback):
        callback()


def _atomic_item_input_sha256(unit: AnswerUnit, step: ChainStep) -> str:
    payload = {
        "algorithm": "reflection_atomic_item_checkpoint.v1",
        "item_id": step.chain_step_id,
        "context": AtomicSignalLabeler._context(unit, step),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_stage_input_sha256(batches: list[_AtomicWorkBatch]) -> str:
    payload = [
        {
            "batch_id": batch.batch_id,
            "items": [
                {
                    "item_id": step.chain_step_id,
                    "input_sha256": _atomic_item_input_sha256(unit, step),
                }
                for unit, step in batch.items
            ],
        }
        for batch in batches
    ]
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_atomic_stage_checkpoint(
    checkpoint: Any,
    context: V2RunContext,
    batches: list[_AtomicWorkBatch],
) -> AtomicProcessingResult | None:
    if checkpoint is None:
        return None
    cached = checkpoint.load_work(
        "atomic_stage",
        "complete",
        _atomic_stage_input_sha256(batches),
    )
    if not isinstance(cached, dict):
        return None
    fields = ("signal_rows", "occurrence_rows", "event_rows", "rejected_units")
    if any(not isinstance(cached.get(field), list) for field in fields):
        return None
    units = {unit.answer_unit_id: unit for unit in context.answer_units}
    for row in cached["rejected_units"]:
        if not isinstance(row, dict):
            return None
        unit = units.get(str(row.get("answer_unit_id") or ""))
        reason = str(row.get("reason") or "")
        if unit is None or not reason:
            return None
        unit.reject(reason)
    return AtomicProcessingResult(
        signal_rows=json.loads(json.dumps(cached["signal_rows"])),
        occurrence_rows=json.loads(json.dumps(cached["occurrence_rows"])),
        event_rows=json.loads(json.dumps(cached["event_rows"])),
    )


def _save_atomic_stage_checkpoint(
    checkpoint: Any,
    context: V2RunContext,
    batches: list[_AtomicWorkBatch],
    result: AtomicProcessingResult,
) -> None:
    if checkpoint is None:
        return
    checkpoint.save_work(
        "atomic_stage",
        "complete",
        _atomic_stage_input_sha256(batches),
        {
            "signal_rows": result.signal_rows,
            "occurrence_rows": result.occurrence_rows,
            "event_rows": result.event_rows,
            "rejected_units": [
                {
                    "answer_unit_id": unit.answer_unit_id,
                    "reason": unit.exclusion_reason,
                }
                for unit in context.answer_units
                if unit.status == "rejected"
            ],
        },
        status="complete",
    )


def _cached_atomic_outcome(
    checkpoint: Any,
    items: list[tuple[AnswerUnit, ChainStep]],
) -> tuple[AtomicBatchOutcome, list[tuple[AnswerUnit, ChainStep]]]:
    atoms_by_item: dict[str, list[dict[str, Any]]] = {}
    attempts_by_item: dict[str, list[dict[str, Any]]] = {}
    pending: list[tuple[AnswerUnit, ChainStep]] = []
    for unit, step in items:
        cached = (
            checkpoint.load_work(
                "atomic_items",
                step.chain_step_id,
                _atomic_item_input_sha256(unit, step),
            )
            if checkpoint is not None
            else None
        )
        if cached is None and checkpoint is not None and hasattr(checkpoint, "_work_path"):
            path = checkpoint._work_path("atomic_items", step.chain_step_id, _atomic_item_input_sha256(unit, step))
            if path.exists():
                from ..reflection_execution_store import ReflectionExecutionCorrupt
                raise ReflectionExecutionCorrupt(f"Invalid atomic checkpoint for {step.chain_step_id}.")
        if (
            not isinstance(cached, dict)
            or not isinstance(cached.get("atoms"), list)
            or not isinstance(cached.get("attempts"), list)
        ):
            pending.append((unit, step))
            continue
        atoms_by_item[step.chain_step_id] = json.loads(
            json.dumps(cached["atoms"])
        )
        attempts_by_item[step.chain_step_id] = json.loads(
            json.dumps(cached["attempts"])
        )
    return (
        AtomicBatchOutcome(
            atoms_by_item=atoms_by_item,
            attempts_by_item=attempts_by_item,
            errors_by_item={},
        ),
        pending,
    )


def _merge_atomic_outcomes(
    cached: AtomicBatchOutcome,
    live: AtomicBatchOutcome | None,
) -> AtomicBatchOutcome:
    if live is None:
        return cached
    return AtomicBatchOutcome(
        atoms_by_item={**cached.atoms_by_item, **live.atoms_by_item},
        attempts_by_item={**cached.attempts_by_item, **live.attempts_by_item},
        errors_by_item=dict(live.errors_by_item),
    )


def _save_atomic_items(
    checkpoint: Any,
    items: list[tuple[AnswerUnit, ChainStep]],
    outcome: AtomicBatchOutcome,
) -> None:
    if checkpoint is None:
        return
    for unit, step in items:
        atoms = outcome.atoms_by_item.get(step.chain_step_id)
        if atoms is None:
            _save_atomic_attempt_audit(
                checkpoint,
                unit,
                step,
                outcome.attempts_by_item.get(step.chain_step_id, []),
            )
            continue
        checkpoint.save_work(
            "atomic_items",
            step.chain_step_id,
            _atomic_item_input_sha256(unit, step),
            {
                "atoms": atoms,
                "attempts": outcome.attempts_by_item.get(step.chain_step_id, []),
            },
        )


def _save_atomic_attempt_audit(
    checkpoint: Any,
    unit: AnswerUnit,
    step: ChainStep,
    attempts: list[dict[str, Any]],
) -> None:
    if checkpoint is None or not attempts:
        return
    attempt_digest = hashlib.sha256(
        json.dumps(
            attempts,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    checkpoint.save_work(
        "atomic_attempts",
        f"{step.chain_step_id}-{attempt_digest[:16]}",
        _atomic_item_input_sha256(unit, step),
        {
            "answer_unit_id": unit.answer_unit_id,
            "chain_step_id": step.chain_step_id,
            "unresolved": True,
            "attempts": attempts,
        },
    )


def _atomic_attempt_history(checkpoint):
    """Retain semantic repair attempts across pauses; transport failures add none."""
    def rank(rows):
        return (int(rows[-1].get("retry_cycle", 0)), len(rows)) if rows else (-1, 0)

    histories = {}
    if checkpoint is not None and hasattr(checkpoint, "work_dir"):
        for path in (checkpoint.work_dir / "atomic_attempts").glob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                saved = checkpoint.load_work("atomic_attempts", record["key"], record["input_sha256"])
            except (ValueError, KeyError) as exc:
                from ..reflection_execution_store import ReflectionExecutionCorrupt
                raise ReflectionExecutionCorrupt(f"Invalid atomic attempt history in {path.name}.") from exc
            if not isinstance(saved, dict):
                from ..reflection_execution_store import ReflectionExecutionCorrupt
                raise ReflectionExecutionCorrupt(f"Atomic attempt checksum differs in {path.name}.")
            attempts = saved.get("attempts") or []
            key = (saved.get("chain_step_id"), record["input_sha256"])
            prior = histories.get(key, [])
            if rank(attempts) > rank(prior):
                histories[key] = attempts
    def load(unit, step):
        return list(histories.get((step.chain_step_id, _atomic_item_input_sha256(unit, step)), []))
    return load


def _atomic_attempt_checkpoint_callback(
    checkpoint: Any,
    cancellation_check: Callable[[], Any] | None = None,
) -> Callable[..., None] | None:
    if checkpoint is None:
        return None

    def commit(
        unit: AnswerUnit,
        step: ChainStep,
        atoms: list[dict[str, Any]] | None,
        attempts: list[dict[str, Any]],
    ) -> None:
        if atoms is None:
            _save_atomic_attempt_audit(checkpoint, unit, step, attempts)
            if cancellation_check is not None:
                cancellation_check()
            return
        checkpoint.save_work(
            "atomic_items",
            step.chain_step_id,
            _atomic_item_input_sha256(unit, step),
            {"atoms": atoms, "attempts": attempts},
        )
        if cancellation_check is not None:
            cancellation_check()

    return commit


def _process_atomic_signals_batched(
    context: V2RunContext,
    *,
    llm_options: dict[str, Any] | None = None,
) -> AtomicProcessingResult:
    batches = _atomic_work_batches(context, codebook_from_options(llm_options or {}))
    checkpoint = _execution_checkpoint(llm_options)
    labeler_options = dict(llm_options or {})
    labeler_options["_atomic_attempt_checkpoint"] = (
        _atomic_attempt_checkpoint_callback(
            checkpoint,
            labeler_options.get("_cancellation_check"),
        )
    )
    labeler_options["_atomic_attempt_history"] = _atomic_attempt_history(checkpoint)
    labeler = AtomicSignalLabeler(llm_options=labeler_options)
    cached_stage = _load_atomic_stage_checkpoint(checkpoint, context, batches)
    if cached_stage is not None:
        return cached_stage
    logger = coerce_terminal_logger((llm_options or {}).get("_terminal_logger"))
    outcomes = {}
    for index, batch in enumerate(batches, start=1):
        _check_cancellation(llm_options)
        logger.sync.debug(
            "work_started",
            stage="atomic",
            batch_id=batch.batch_id,
            work_started=f"{index}/{len(batches)}",
            items=len(batch.items),
        )
        cached, pending = _cached_atomic_outcome(
            checkpoint,
            list(batch.items),
        )
        live = (
            labeler.label_batch(pending, batch_id=batch.batch_id)
            if pending
            else None
        )
        outcome = _merge_atomic_outcomes(cached, live)
        _save_atomic_items(checkpoint, pending, outcome)
        _check_cancellation(llm_options)
        outcomes[batch.batch_id] = outcome
    result = _reduce_atomic_batch_outcomes(context, batches, outcomes)
    _save_atomic_stage_checkpoint(checkpoint, context, batches, result)
    return result


async def _process_atomic_signals_async_batched(
    context: V2RunContext,
    *,
    llm_options: dict[str, Any] | None = None,
    limiter: AsyncRequestLimiter,
    async_session: Any = None,
    progress_callback: Callable[[dict[str, Any]], Any] | None = None,
) -> AtomicProcessingResult:
    batches = _atomic_work_batches(context, codebook_from_options(llm_options or {}))
    ready_units = [unit for unit in context.answer_units if unit.status == "ready"]
    checkpoint = _execution_checkpoint(llm_options)
    labeler_options = dict(llm_options or {})
    labeler_options["_atomic_attempt_checkpoint"] = (
        _atomic_attempt_checkpoint_callback(
            checkpoint,
            labeler_options.get("_cancellation_check"),
        )
    )
    labeler_options["_atomic_attempt_history"] = _atomic_attempt_history(checkpoint)
    labeler = AtomicSignalLabeler(llm_options=labeler_options)
    cached_stage = _load_atomic_stage_checkpoint(checkpoint, context, batches)
    if cached_stage is not None:
        for completed, unit in enumerate(ready_units, start=1):
            await notify_progress(
                progress_callback,
                {
                    "phase": "atomic",
                    "completed": completed,
                    "total": len(ready_units),
                    "answer_unit_id": unit.answer_unit_id,
                    "resumed": True,
                },
            )
        return cached_stage
    logger = coerce_terminal_logger((llm_options or {}).get("_terminal_logger"))
    remaining_by_answer = {
        unit.answer_unit_id: len(unit.chain_steps) for unit in ready_units
    }
    completed_answers = 0

    for unit in ready_units:
        if remaining_by_answer[unit.answer_unit_id] != 0:
            continue
        completed_answers += 1
        await notify_progress(
            progress_callback,
            {
                "phase": "atomic",
                "completed": completed_answers,
                "total": len(ready_units),
                "answer_unit_id": unit.answer_unit_id,
            },
        )

    async def execute_batch(
        batch: _AtomicWorkBatch,
    ) -> tuple[str, AtomicBatchOutcome]:
        _check_cancellation(llm_options)
        cached, pending = _cached_atomic_outcome(
            checkpoint,
            list(batch.items),
        )
        live = (
            await labeler.label_batch_async(
                pending,
                batch_id=batch.batch_id,
                limiter=limiter,
                async_session=async_session,
            )
            if pending
            else None
        )
        outcome = _merge_atomic_outcomes(cached, live)
        # Checkpoint before returning to the orchestration loop. A Streamlit
        # rerun may interrupt the subsequent progress render, but cannot erase
        # already validated provider work.
        _save_atomic_items(checkpoint, pending, outcome)
        _check_cancellation(llm_options)
        return batch.batch_id, outcome

    tasks = []
    for index, batch in enumerate(batches, start=1):
        logger.async_channel.debug(
            "work_scheduled",
            stage="atomic",
            batch_id=batch.batch_id,
            scheduled=f"{index}/{len(batches)}",
            items=len(batch.items),
        )
        tasks.append(asyncio.create_task(execute_batch(batch)))
    outcomes: dict[str, AtomicBatchOutcome] = {}
    batch_by_id = {batch.batch_id: batch for batch in batches}
    failures = []
    for completed_task in asyncio.as_completed(tasks):
        try:
            batch_id, outcome = await completed_task
        except Exception as error:
            failures.append(error)
            continue
        outcomes[batch_id] = outcome
        completed_unit_ids: list[str] = []
        for unit, _step in batch_by_id[batch_id].items:
            unit_id = unit.answer_unit_id
            remaining_by_answer[unit_id] -= 1
            if remaining_by_answer[unit_id] == 0:
                completed_unit_ids.append(unit_id)
        for unit_id in dict.fromkeys(completed_unit_ids):
            completed_answers += 1
            await notify_progress(
                progress_callback,
                {
                    "phase": "atomic",
                    "completed": completed_answers,
                    "total": len(ready_units),
                    "answer_unit_id": unit_id,
                },
            )

    if failures:
        raise failures[0]
    result = _reduce_atomic_batch_outcomes(context, batches, outcomes)
    _save_atomic_stage_checkpoint(checkpoint, context, batches, result)
    return result


def _reduce_atomic_batch_outcomes(
    context: V2RunContext,
    batches: list[_AtomicWorkBatch],
    outcomes: dict[str, AtomicBatchOutcome],
) -> AtomicProcessingResult:
    atoms_by_step: dict[str, list[dict[str, Any]]] = {}
    attempts_by_step: dict[str, list[dict[str, Any]]] = {}
    errors_by_step: dict[str, str] = {}
    for batch in batches:
        outcome = outcomes[batch.batch_id]
        atoms_by_step.update(outcome.atoms_by_item)
        attempts_by_step.update(outcome.attempts_by_item)
        errors_by_step.update(outcome.errors_by_item)

    all_signals: list[dict[str, Any]] = []
    all_occurrences: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    for unit in context.answer_units:
        if unit.status != "ready":
            continue
        for step in unit.chain_steps:
            terminal_failure = step.chain_step_id in errors_by_step
            events.extend(
                _atomic_attempt_event(
                    unit,
                    step.chain_step_id,
                    attempt,
                    terminal_failure=terminal_failure,
                )
                for attempt in attempts_by_step.get(step.chain_step_id, [])
            )

        failed_step = next(
            (
                step
                for step in unit.chain_steps
                if step.chain_step_id in errors_by_step
            ),
            None,
        )
        if failed_step is not None:
            unit.reject(errors_by_step[failed_step.chain_step_id])
            continue

        candidates: list[dict[str, Any]] = []
        for step in unit.chain_steps:
            candidates.extend(
                _atomic_candidates(
                    unit,
                    step,
                    atoms_by_step.get(step.chain_step_id, []),
                )
            )
        signal_rows, occurrence_rows = _deduplicate_answer(unit, candidates)
        unit.unique_atom_count = len(signal_rows)
        unit.vector_status = (
            "pending_highlevel_mapping" if signal_rows else "no_atomic_signals"
        )
        all_signals.extend(signal_rows)
        all_occurrences.extend(occurrence_rows)

    return AtomicProcessingResult(
        signal_rows=all_signals,
        occurrence_rows=all_occurrences,
        event_rows=events,
    )


def _atomic_candidates(
    unit: AnswerUnit,
    step: Any,
    atoms: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    edge = next(
        (
            row
            for row in unit.direct_carryover_rows
            if row.get("target_chain_position") == step.chain_position
        ),
        None,
    )
    return [
        {
            **atom,
            "step": step,
            "canonical_y_start": step.canonical_y_start
            + atom["source_start"],
            "canonical_y_end": step.canonical_y_start + atom["source_end"],
            "direct_carryover_edge_id": (
                edge.get("carryover_edge_id") if edge else ""
            ),
            "direct_carryover_type": (
                edge.get("carryover_type") if edge else ""
            ),
        }
        for atom in atoms
    ]


def _atomic_attempt_event(
    unit: AnswerUnit,
    chain_step_id: str,
    attempt: dict[str, Any],
    *,
    terminal_failure: bool,
) -> dict[str, Any]:
    status = "ok" if attempt.get("ok") else "retry"
    if terminal_failure and attempt.get("attempt_index") == attempt.get(
        "attempt_total"
    ):
        status = "failed"
    row = {
        "answer_unit_id": unit.answer_unit_id,
        "decision_context_id": unit.decision_context_id,
        "agent_id": unit.agent_id,
        "tick": unit.tick,
        "phase": "atomic_labeling",
        "chain_step_id": chain_step_id,
        "status": status,
        "attempt_index": attempt.get("attempt_index"),
        "retry_delay_seconds": attempt.get("retry_delay_seconds", 0),
        "queue_wait_ms": attempt.get("queue_wait_ms", 0.0),
        "request_duration_ms": attempt.get("request_duration_ms", 0.0),
        "active_requests": attempt.get("active_requests", 0),
        "error": attempt.get("error", ""),
        "table_schema_version": TABLE_SCHEMA_VERSION,
    }
    for field_name in (
        "atomic_batch_id",
        "atomic_batch_size",
        "atomic_batch_item_index",
        "protocol_anomalies",
        "source_execution_id",
        "reused_from_execution_id",
    ):
        if field_name in attempt:
            row[field_name] = attempt[field_name]
    return row


def _deduplicate_answer(
    unit: AnswerUnit,
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    profiles = {}
    for candidate in candidates:
        key = candidate.get("codebook_key")
        if (key and candidate["step"].evidence.normalized_family == "profile"
                and candidate.get("signal_kind") == "variable_mention"):
            if key not in profiles or candidate.get("label_origin") == "deterministic":
                profiles[key] = candidate
    for candidate in candidates:
        step = candidate["step"]
        key = candidate.get("codebook_key")
        if (key in profiles and candidate.get("signal_kind") == "variable_mention"
                and step.evidence.normalized_family in {"profile", "pathway"}):
            grouped[(unit.answer_unit_id, "codebook", key)].append(candidate)
            continue
        grouped[
            (
                unit.answer_unit_id,
                step.evidence.source_ref_id,
                candidate["source_start"],
                candidate["source_end"],
                _normalize_atom_text(candidate["text"]),
            )
        ].append(candidate)

    canonical_groups = sorted(
        grouped.items(),
        key=lambda item: (
            min(candidate["canonical_y_start"] for candidate in item[1]),
            min(candidate["canonical_y_end"] for candidate in item[1]),
            item[0][1:],
        ),
    )
    signals: list[dict[str, Any]] = []
    occurrences: list[dict[str, Any]] = []
    for rank, (dedupe_key, group) in enumerate(canonical_groups, start=1):
        ordered = sorted(
            group,
            key=lambda item: (
                item["canonical_y_start"],
                item["canonical_y_end"],
                item["step"].chain_position,
            ),
        )
        canonical = ordered[0]
        step = canonical["step"]
        evidence = step.evidence
        signal_id = _stable_id("signal", *dedupe_key)
        row = {
            "signal_id": signal_id,
            "answer_unit_id": unit.answer_unit_id,
            "decision_context_id": unit.decision_context_id,
            "response_id": unit.response_id,
            "agent_id": unit.agent_id,
            "agent_type": unit.agent_type,
            "decision_point": unit.decision_point,
            "tick": unit.tick,
            "task_id": unit.task_id,
            "answer_slot_id": unit.answer_slot_id,
            "comparison_group_id": unit.comparison_group_id,
            "cohort_id": unit.cohort_id,
            "evidence_ref_id": evidence.evidence_ref_id,
            "source_ref_id": evidence.source_ref_id,
            "atom_text": canonical["text"],
            "span_text": canonical["text"],
            "source_start": canonical["source_start"],
            "source_end": canonical["source_end"],
            "canonical_y_start": canonical["canonical_y_start"],
            "canonical_y_end": canonical["canonical_y_end"],
            "start_char": canonical["canonical_y_start"],
            "end_char": canonical["canonical_y_end"],
            "normalized_family": evidence.normalized_family,
            "signal_source": evidence.normalized_family,
            "source_type": evidence.source_type,
            "source_authority": evidence.authority,
            "temporal_relation": evidence.temporal_relation,
            "earliest_chain_stage": step.stage,
            "earliest_chain_position": step.chain_position,
            "direct_carryover_edge_id": canonical["direct_carryover_edge_id"],
            "direct_carryover_type": canonical["direct_carryover_type"],
            "local_label": canonical["local_label"],
            "low_level_label": canonical["local_label"],
            "semantic_label": canonical["semantic_label"],
            "atomic_note": canonical["atomic_note"],
            "classification_note": canonical["atomic_note"],
            "confidence": canonical["confidence"],
            "emergence_rank": rank,
            "rank_method": "canonical_chain_offset",
            "rank_score": 1.0,
            "quality": 1.0,
            "quality_source": "canonical_chain_exact_span",
            "high_level_mapping_status": "pending",
            "table_schema_version": TABLE_SCHEMA_VERSION,
        }
        label_source = profiles[dedupe_key[2]] if len(dedupe_key) == 3 else canonical
        row.update({k: label_source[k] for k in SIGNAL_FIELDS if k in label_source})
        if label_source is not canonical:
            row.update(local_label=label_source["local_label"], low_level_label=label_source["local_label"],
                       semantic_label=label_source["semantic_label"], atomic_note=label_source["atomic_note"],
                       classification_note=label_source["atomic_note"], confidence=label_source["confidence"])
        if len(dedupe_key) == 3:
            row["evidence_occurrences"] = []
            seen = set()
            for item in ordered:
                source = item["step"].evidence
                identity = (source.evidence_ref_id, item["source_start"], item["source_end"])
                if identity in seen:
                    continue
                seen.add(identity)
                row["evidence_occurrences"].append(dict(
                    source_ref_id=source.source_ref_id, evidence_ref_id=source.evidence_ref_id,
                    source_start=item["source_start"], source_end=item["source_end"], span_text=item["text"],
                    canonical_y_start=item["canonical_y_start"], canonical_y_end=item["canonical_y_end"],
                    normalized_family=source.normalized_family, source_type=source.source_type,
                    source_authority=source.authority, earliest_chain_stage=item["step"].stage,
                    direct_carryover_edge_id=item["direct_carryover_edge_id"],
                    direct_carryover_type=item["direct_carryover_type"]))
        signals.append(row)
        for occurrence_ordinal, occurrence in enumerate(ordered, start=1):
            occurrence_step = occurrence["step"]
            occurrences.append(
                {
                    "signal_occurrence_id": _stable_id(
                        "occurrence",
                        signal_id,
                        occurrence_step.chain_step_id,
                        occurrence["source_start"],
                        occurrence["source_end"],
                    ),
                    "signal_id": signal_id,
                    "answer_unit_id": unit.answer_unit_id,
                    "response_id": unit.response_id,
                    "chain_step_id": occurrence_step.chain_step_id,
                    "source_start": occurrence["source_start"],
                    "source_end": occurrence["source_end"],
                    "canonical_y_start": occurrence["canonical_y_start"],
                    "canonical_y_end": occurrence["canonical_y_end"],
                    "start_char": occurrence["canonical_y_start"],
                    "end_char": occurrence["canonical_y_end"],
                    **({k: occurrence[k] for k in SIGNAL_FIELDS if k in occurrence}),
                    "occurrence_ordinal": occurrence_ordinal,
                    "supplied_canonical_earliest_rank": occurrence_ordinal == 1,
                    "table_schema_version": TABLE_SCHEMA_VERSION,
                }
            )
    return signals, occurrences


class ComparisonGroupConsolidator:
    """Build one high-level basis independently for one comparison group."""

    def __init__(self, llm_options: dict[str, Any] | None = None) -> None:
        self.llm_options = dict(llm_options or {})
        configured = self.llm_options.get("highlevel_consolidator")
        self.consolidator: Callable[[dict[str, Any]], Any] | None = (
            configured if callable(configured) else None
        )
        self._client: Any = None
        self.terminal_logger = coerce_terminal_logger(
            self.llm_options.get("_terminal_logger")
        )
        self._sync_submitted = 0
        self._sync_succeeded = 0
        self._sync_failed_attempts = 0
        self._sync_retries = 0

    def consolidate(
        self,
        group_id: str,
        signals: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        context = self._context(group_id, signals)
        attempts: list[dict[str, Any]] = []
        last_error = "high-level consolidator did not return a valid response"
        request_id = self.terminal_logger.next_request_id()
        for attempt_index in range(1, HIGHLEVEL_MAX_ATTEMPTS + 1):
            record = {
                "attempt_index": attempt_index,
                "attempt_total": HIGHLEVEL_MAX_ATTEMPTS,
                "comparison_group_id": group_id,
                "ok": False,
            }
            self._sync_submitted += 1
            started_at = time.perf_counter()
            self.terminal_logger.sync.debug(
                "request_submitted",
                stage="high_level",
                request_id=request_id,
                comparison_group_id=group_id,
                attempt=f"{attempt_index}/{HIGHLEVEL_MAX_ATTEMPTS}",
                submitted=self._sync_submitted,
                active="1/1",
                signals=len(signals),
            )
            try:
                raw = self._call(context)
                validated = validate_highlevel_response(raw, signals)
                record.update({"ok": True, "error": ""})
                attempts.append(record)
                self._sync_succeeded += 1
                self.terminal_logger.sync.info(
                    "request_completed",
                    stage="high_level",
                    request_id=request_id,
                    comparison_group_id=group_id,
                    attempt=f"{attempt_index}/{HIGHLEVEL_MAX_ATTEMPTS}",
                    result="success",
                    categories=len(validated["categories"]),
                    mappings=len(validated["mappings"]),
                    duration_ms=round(
                        max(0.0, (time.perf_counter() - started_at) * 1000.0), 3
                    ),
                    submitted=self._sync_submitted,
                    succeeded=self._sync_succeeded,
                )
                return validated, attempts
            except Exception as exc:
                self._sync_failed_attempts += 1
                last_error = str(exc)
                record["error"] = last_error
                attempts.append(record)
                self.terminal_logger.sync.info(
                    "request_completed",
                    stage="high_level",
                    request_id=request_id,
                    comparison_group_id=group_id,
                    attempt=f"{attempt_index}/{HIGHLEVEL_MAX_ATTEMPTS}",
                    result="failure",
                    duration_ms=round(
                        max(0.0, (time.perf_counter() - started_at) * 1000.0), 3
                    ),
                    submitted=self._sync_submitted,
                    failed_attempts=self._sync_failed_attempts,
                    **error_fields(exc),
                )
                if attempt_index < HIGHLEVEL_MAX_ATTEMPTS:
                    self._sync_retries += 1
                    self.terminal_logger.sync.warn(
                        "request_retry",
                        stage="high_level",
                        request_id=request_id,
                        comparison_group_id=group_id,
                        attempt=f"{attempt_index}/{HIGHLEVEL_MAX_ATTEMPTS}",
                        retries=self._sync_retries,
                        error_type=classify_error(exc),
                    )
        self.terminal_logger.sync.error(
            "work_failed",
            stage="high_level",
            comparison_group_id=group_id,
            attempts=HIGHLEVEL_MAX_ATTEMPTS,
            terminal=True,
            **error_fields(ValueError(last_error)),
        )
        raise ValueError(
            f"high-level consolidation failed after {HIGHLEVEL_MAX_ATTEMPTS} "
            f"attempts for {group_id}: {last_error}"
        )

    async def consolidate_async(
        self,
        group_id: str,
        signals: list[dict[str, Any]],
        *,
        limiter: AsyncRequestLimiter,
        async_session: Any = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        context = self._context(group_id, signals)
        attempts: list[dict[str, Any]] = []
        last_error = "high-level consolidator did not return a valid response"
        delays = async_retry_delays(self.llm_options)
        retry_after_override: float | None = None
        request_id = self.terminal_logger.next_request_id()
        for attempt_index in range(1, HIGHLEVEL_MAX_ATTEMPTS + 1):
            delay_seconds = (
                retry_after_override
                if retry_after_override is not None
                else delays[attempt_index - 1]
            )
            retry_after_override = None
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)
            record: dict[str, Any] = {
                "attempt_index": attempt_index,
                "attempt_total": HIGHLEVEL_MAX_ATTEMPTS,
                "comparison_group_id": group_id,
                "retry_delay_seconds": delay_seconds,
                "ok": False,
            }
            metrics = None
            try:
                raw, metrics = await limiter.invoke(
                    lambda: self._call_async(context, async_session),
                    request_context={
                        "request_id": request_id,
                        "stage": "high_level",
                        "comparison_group_id": group_id,
                        "attempt": f"{attempt_index}/{HIGHLEVEL_MAX_ATTEMPTS}",
                        "signals": len(signals),
                    },
                )
                validated = validate_highlevel_response(raw, signals)
                limiter.record_result(success=True)
                record.update(
                    {
                        "ok": True,
                        "error": "",
                        "queue_wait_ms": metrics.queue_wait_ms,
                        "request_duration_ms": metrics.request_duration_ms,
                        "active_requests": metrics.active_requests,
                    }
                )
                attempts.append(record)
                snapshot = limiter.snapshot()
                self.terminal_logger.async_channel.info(
                    "request_completed",
                    stage="high_level",
                    request_id=metrics.request_id or request_id,
                    comparison_group_id=group_id,
                    attempt=f"{attempt_index}/{HIGHLEVEL_MAX_ATTEMPTS}",
                    result="success",
                    categories=len(validated["categories"]),
                    mappings=len(validated["mappings"]),
                    submitted=snapshot["requests_submitted"],
                    active=snapshot["active"],
                    max_active=snapshot["max_active"],
                    queue_wait_ms=round(metrics.queue_wait_ms, 3),
                    duration_ms=round(metrics.request_duration_ms, 3),
                )
                return validated, attempts
            except Exception as exc:
                if not isinstance(exc, AsyncInvocationError):
                    limiter.record_result(success=False)
                metrics = metrics or invocation_metrics(exc)
                last_error = " ".join(str(exc).split())[:512]
                record.update(
                    {
                        "error": last_error,
                        "queue_wait_ms": metrics.queue_wait_ms,
                        "request_duration_ms": metrics.request_duration_ms,
                        "active_requests": metrics.active_requests,
                    }
                )
                attempts.append(record)
                retry_after_override = provider_retry_after_seconds(exc)
                snapshot = limiter.snapshot()
                self.terminal_logger.async_channel.info(
                    "request_completed",
                    stage="high_level",
                    request_id=metrics.request_id or request_id,
                    comparison_group_id=group_id,
                    attempt=f"{attempt_index}/{HIGHLEVEL_MAX_ATTEMPTS}",
                    result="failure",
                    submitted=snapshot["requests_submitted"],
                    active=snapshot["active"],
                    max_active=snapshot["max_active"],
                    queue_wait_ms=round(metrics.queue_wait_ms, 3),
                    duration_ms=round(metrics.request_duration_ms, 3),
                    **error_fields(exc),
                )
                if attempt_index < HIGHLEVEL_MAX_ATTEMPTS:
                    limiter.record_retry()
                    self.terminal_logger.async_channel.warn(
                        "request_retry",
                        stage="high_level",
                        request_id=metrics.request_id or request_id,
                        comparison_group_id=group_id,
                        attempt=f"{attempt_index}/{HIGHLEVEL_MAX_ATTEMPTS}",
                        retry_in_s=(
                            retry_after_override
                            if retry_after_override is not None
                            else delays[attempt_index]
                        ),
                        submitted=snapshot["requests_submitted"],
                        retries=limiter.retries,
                        error_type=classify_error(exc),
                    )
        self.terminal_logger.async_channel.error(
            "work_failed",
            stage="high_level",
            comparison_group_id=group_id,
            attempts=HIGHLEVEL_MAX_ATTEMPTS,
            terminal=True,
            **error_fields(ValueError(last_error)),
        )
        raise HighlevelConsolidationError(
            message=(
                "high-level consolidation failed after "
                f"{HIGHLEVEL_MAX_ATTEMPTS} attempts for {group_id}: "
                f"{last_error}"
            ),
            attempts=attempts,
        )

    @staticmethod
    def _context(
        group_id: str,
        signals: list[dict[str, Any]],
    ) -> dict[str, Any]:
        answer_slot_ids = sorted(
            {str(row["answer_slot_id"]) for row in signals}
        )
        decision_points = sorted(
            {int(row["decision_point"]) for row in signals}
        )
        ticks = sorted({int(row["tick"]) for row in signals})
        return {
            "comparison_group_id": group_id,
            "cohort_id": group_id,
            "answer_slot_id": (
                answer_slot_ids[0] if len(answer_slot_ids) == 1 else None
            ),
            "answer_slot_ids": answer_slot_ids,
            "decision_points": decision_points,
            "ticks": ticks,
            "signals": [
                {
                    "signal_id": row["signal_id"],
                    "answer_unit_id": row["answer_unit_id"],
                    "local_label": row["local_label"],
                    "semantic_label": row["semantic_label"],
                    "atomic_note": row["atomic_note"],
                    "source_family": row["normalized_family"],
                    "source_type": row["source_type"],
                }
                for row in signals
            ],
        }

    def _call(self, context: dict[str, Any]) -> Any:
        if self.consolidator is not None:
            return self.consolidator(context)
        if self._client is None:
            self._client = ReflectionLLMClient.from_config(
                config_path=self.llm_options.get("config_path"),
                timeout=self.llm_options.get("timeout"),
                max_tokens=self.llm_options.get("max_tokens"),
                response_format={"type": "json_object"},
                llm_configuration=self.llm_options.get("llm_configuration"),
            )
        return self._client.generate(
            _highlevel_prompt(context),
            system_message=_highlevel_system_message(),
            request_kwargs=dict(self.llm_options.get("request_kwargs") or {}),
        )

    async def _call_async(
        self,
        context: dict[str, Any],
        async_session: Any,
    ) -> Any:
        if self.consolidator is not None:
            value = self.consolidator(context)
            return await value if inspect.isawaitable(value) else value
        if async_session is not None:
            return await async_session.generate(
                _highlevel_prompt(context),
                system_message=_highlevel_system_message(),
                request_kwargs=dict(
                    self.llm_options.get("request_kwargs") or {}
                ),
            )
        return await asyncio.to_thread(self._call, context)


def process_highlevel_and_vectors(
    context: V2RunContext,
    signal_rows: list[dict[str, Any]],
    *,
    llm_options: dict[str, Any] | None = None,
    _precomputed_consolidations: dict[
        str, _ConsolidationOutcome
    ] | None = None,
) -> SemanticProcessingResult:
    """Consolidate and vectorize independently per comparison group."""

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in signal_rows:
        by_group[str(row["comparison_group_id"])].append(row)
    consolidator = ComparisonGroupConsolidator(llm_options)
    translations: list[dict[str, Any]] = []
    numerical: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    classifications: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    basis_by_group: dict[str, list[dict[str, Any]]] = {}
    units = context.units_by_id

    for group_id in sorted(by_group):
        group_signals = sorted(
            by_group[group_id],
            key=lambda row: (
                str(row["answer_unit_id"]),
                int(row["emergence_rank"]),
                str(row["signal_id"]),
            ),
        )
        outcome = (
            _precomputed_consolidations.get(group_id)
            if _precomputed_consolidations is not None
            else None
        )
        if outcome is None:
            try:
                result, attempts = consolidator.consolidate(
                    group_id,
                    group_signals,
                )
                outcome = _ConsolidationOutcome(result, attempts)
            except Exception as exc:
                outcome = _ConsolidationOutcome(
                    None,
                    [],
                    " ".join(str(exc).split())[:512],
                )
        events.extend(
            _consolidation_attempt_event(
                group_id,
                attempt,
                terminal_failure=bool(outcome.error),
            )
            for attempt in outcome.attempts
        )
        if outcome.error:
            if not outcome.attempts:
                events.append(
                    {
                        "comparison_group_id": group_id,
                        "phase": "high_level_consolidation",
                        "status": "failed",
                        "error": outcome.error,
                        "table_schema_version": TABLE_SCHEMA_VERSION,
                    }
                )
            for unit_id in {row["answer_unit_id"] for row in group_signals}:
                unit = units[unit_id]
                unit.vector_status = "no_highlevel_mapping"
                unit.exclusion_reason = "no usable high-level mapping"
            for signal in group_signals:
                signal["high_level_mapping_status"] = "no_highlevel_mapping"
            continue
        result = outcome.result
        if result is None:
            raise RuntimeError(
                f"Missing consolidation result for {group_id}"
            )

        categories = result["categories"]
        category_by_key = {
            category["highlevel_key"]: category for category in categories
        }
        basis = _basis_from_mappings(categories, result["mappings"], group_signals)
        basis_by_group[group_id] = basis
        coordinate_map = {
            entry["variant_key"]: entry["index"] for entry in basis
        }
        signal_by_id = {row["signal_id"]: row for row in group_signals}
        mappings_by_signal: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for mapping in result["mappings"]:
            signal = signal_by_id[mapping["signal_id"]]
            category = category_by_key[mapping["highlevel_key"]]
            variant_key = _variant_key(
                mapping["highlevel_key"], signal["semantic_label"]
            )
            row = {
                "answer_unit_id": signal["answer_unit_id"],
                "decision_context_id": signal["decision_context_id"],
                "answer_slot_id": signal["answer_slot_id"],
                "comparison_group_id": group_id,
                "cohort_id": group_id,
                "response_id": signal["response_id"],
                "agent_id": signal["agent_id"],
                "agent_type": signal["agent_type"],
                "decision_point": signal["decision_point"],
                "tick": signal["tick"],
                "task_id": signal["task_id"],
                "signal_id": signal["signal_id"],
                "signal_ids": [signal["signal_id"]],
                "local_label": signal["local_label"],
                "semantic_label": signal["semantic_label"],
                "highlevel_key": mapping["highlevel_key"],
                "highlevel_id": mapping["highlevel_key"],
                "highlevel_label": category["highlevel_label"],
                "highlevel_definition": category["definition"],
                "variant_key": variant_key,
                "variant_id": variant_key,
                "confidence": mapping["confidence"],
                "rationale": mapping["rationale"],
                "translation_version": "answer_level_comparison_group.v2",
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
            translations.append(row)
            mappings_by_signal[signal["signal_id"]].append(row)
            signal["high_level_mapping_status"] = "mapped"

        signals_by_unit: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for signal in group_signals:
            signals_by_unit[signal["answer_unit_id"]].append(signal)
            if not mappings_by_signal.get(signal["signal_id"]):
                signal["high_level_mapping_status"] = "no_highlevel_mapping"
        for unit_id in sorted(signals_by_unit):
            unit = units[unit_id]
            answer_signals = sorted(
                signals_by_unit[unit_id],
                key=lambda row: int(row["emergence_rank"]),
            )
            mapped = [
                signal
                for signal in answer_signals
                if mappings_by_signal.get(signal["signal_id"])
            ]
            if not mapped:
                unit.vector_status = "no_highlevel_mapping"
                unit.exclusion_reason = "no usable high-level mapping"
                continue
            n_signals = len(answer_signals)
            weights: dict[str, float] = {
                entry["variant_key"]: 0.0 for entry in basis
            }
            for signal in mapped:
                candidates = mappings_by_signal[signal["signal_id"]]
                rho = (
                    n_signals - int(signal["emergence_rank"]) + 1
                ) / n_signals
                allocation = 1.0 / len(candidates)
                for mapping in candidates:
                    weight = rho * allocation * 1.0
                    weights[mapping["variant_key"]] += weight
                    traces.append(
                        {
                            "answer_unit_id": unit.answer_unit_id,
                            "decision_context_id": unit.decision_context_id,
                            "answer_slot_id": unit.answer_slot_id,
                            "comparison_group_id": group_id,
                            "cohort_id": group_id,
                            "response_id": unit.response_id,
                            "agent_id": unit.agent_id,
                            "agent_type": unit.agent_type,
                            "decision_point": unit.decision_point,
                            "tick": unit.tick,
                            "task_id": unit.task_id,
                            "signal_id": signal["signal_id"],
                            "evidence_ref_id": signal["evidence_ref_id"],
                            "source_ref_id": signal["source_ref_id"],
                            "normalized_family": signal["normalized_family"],
                            "source_type": signal["source_type"],
                            "chain_stage": signal["earliest_chain_stage"],
                            "emergence_rank": signal["emergence_rank"],
                            "position_policy": VECTOR_POLICY_VERSION,
                            "variant_key": mapping["variant_key"],
                            "highlevel_key": mapping["highlevel_key"],
                            "n_signals": n_signals,
                            "rho": rho,
                            "allocation": allocation,
                            "allocation_source": "uniform_candidate_allocation",
                            "quality": 1.0,
                            "quality_source": "canonical_chain_exact_span",
                            "weight": weight,
                            "canonical_signal_text": signal["atom_text"],
                            "canonical_evidence_text": next(
                                step.rendered_segment_text
                                for step in unit.chain_steps
                                if step.evidence.evidence_ref_id
                                == signal["evidence_ref_id"]
                            ),
                            "table_schema_version": TABLE_SCHEMA_VERSION,
                        }
                    )
            dense = [weights[entry["variant_key"]] for entry in basis]
            sparse = {
                key: value for key, value in weights.items() if value != 0.0
            }
            numerical_row = {
                "answer_unit_id": unit.answer_unit_id,
                "decision_context_id": unit.decision_context_id,
                "answer_slot_id": unit.answer_slot_id,
                "comparison_group_id": group_id,
                "cohort_id": group_id,
                "response_id": unit.response_id,
                "agent_id": unit.agent_id,
                "agent_type": unit.agent_type,
                "decision_point": unit.decision_point,
                "tick": unit.tick,
                "task_id": unit.task_id,
                "surface_message": unit.canonical_y,
                "answer_key": unit.answer_key,
                "vector_type": "importance",
                "vector_status": "vectorized",
                "vector_policy": VECTOR_POLICY_VERSION,
                "basis": basis,
                "coordinate_map": coordinate_map,
                "vector": dense,
                "sparse_vector": sparse,
                "table_schema_version": TABLE_SCHEMA_VERSION,
                **sparse,
            }
            numerical.append(numerical_row)
            dominant_key = ""
            dominant_weight = 0.0
            for key, value in sparse.items():
                if value > dominant_weight or (
                    value == dominant_weight and key < dominant_key
                ):
                    dominant_key = key
                    dominant_weight = value
            classifications.append(
                {
                    "answer_unit_id": unit.answer_unit_id,
                    "decision_context_id": unit.decision_context_id,
                    "answer_slot_id": unit.answer_slot_id,
                    "comparison_group_id": group_id,
                    "cohort_id": group_id,
                    "response_id": unit.response_id,
                    "agent_id": unit.agent_id,
                    "agent_type": unit.agent_type,
                    "decision_point": unit.decision_point,
                    "tick": unit.tick,
                    "task_id": unit.task_id,
                    "answer_key": unit.answer_key,
                    "dominant_variant_key": dominant_key,
                    "classification_label": (
                        "mapped" if dominant_key else "unmapped"
                    ),
                    "dominant_weight": dominant_weight,
                    "explanation": (
                        "Dominant variant selected from the largest numerical "
                        "vector coordinate; dominant_weight is not a probability."
                    ),
                    "table_schema_version": TABLE_SCHEMA_VERSION,
                }
            )
            unit.vector_status = "vectorized"
            unit.exclusion_reason = ""

    return SemanticProcessingResult(
        translation_rows=translations,
        numerical_rows=numerical,
        vector_trace_rows=traces,
        classification_rows=classifications,
        event_rows=events,
        basis_by_group=basis_by_group,
    )


async def process_highlevel_and_vectors_async(
    context: V2RunContext,
    signal_rows: list[dict[str, Any]],
    *,
    llm_options: dict[str, Any] | None = None,
    limiter: AsyncRequestLimiter,
    async_session: Any = None,
    progress_callback: Callable[[dict[str, Any]], Any] | None = None,
) -> SemanticProcessingResult:
    """Consolidate groups concurrently, then reduce them deterministically."""

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in signal_rows:
        by_group[str(row["comparison_group_id"])].append(row)
    group_ids = sorted(by_group)
    consolidator = ComparisonGroupConsolidator(llm_options)
    logger = coerce_terminal_logger((llm_options or {}).get("_terminal_logger"))
    completed = 0

    async def process_group(group_id: str) -> tuple[str, _ConsolidationOutcome]:
        nonlocal completed
        group_signals = sorted(
            by_group[group_id],
            key=lambda row: (
                str(row["answer_unit_id"]),
                int(row["emergence_rank"]),
                str(row["signal_id"]),
            ),
        )
        try:
            result, attempts = await consolidator.consolidate_async(
                group_id,
                group_signals,
                limiter=limiter,
                async_session=async_session,
            )
            outcome = _ConsolidationOutcome(result, attempts)
        except HighlevelConsolidationError as exc:
            outcome = _ConsolidationOutcome(
                None,
                exc.attempts,
                str(exc),
            )
        except Exception as exc:
            outcome = _ConsolidationOutcome(
                None,
                [],
                " ".join(str(exc).split())[:512],
            )
        completed += 1
        await notify_progress(
            progress_callback,
            {
                "phase": "high_level",
                "completed": completed,
                "total": len(group_ids),
                "comparison_group_id": group_id,
            },
        )
        return group_id, outcome

    tasks = []
    for index, group_id in enumerate(group_ids, start=1):
        logger.async_channel.debug(
            "work_scheduled",
            stage="high_level",
            comparison_group_id=group_id,
            scheduled=f"{index}/{len(group_ids)}",
            signals=len(by_group[group_id]),
        )
        tasks.append(process_group(group_id))
    pairs = await gather_settled(*tasks)
    precomputed = {group_id: outcome for group_id, outcome in pairs}
    return process_highlevel_and_vectors(
        context,
        signal_rows,
        llm_options=llm_options,
        _precomputed_consolidations=precomputed,
    )


def _consolidation_attempt_event(
    group_id: str,
    attempt: dict[str, Any],
    *,
    terminal_failure: bool,
) -> dict[str, Any]:
    status = "ok" if attempt.get("ok") else "retry"
    if terminal_failure and attempt.get("attempt_index") == attempt.get(
        "attempt_total"
    ):
        status = "failed"
    return {
        "comparison_group_id": group_id,
        "phase": "high_level_consolidation",
        "status": status,
        "attempt_index": attempt.get("attempt_index"),
        "retry_delay_seconds": attempt.get("retry_delay_seconds", 0),
        "queue_wait_ms": attempt.get("queue_wait_ms", 0.0),
        "request_duration_ms": attempt.get("request_duration_ms", 0.0),
        "active_requests": attempt.get("active_requests", 0),
        "error": attempt.get("error", ""),
        "table_schema_version": TABLE_SCHEMA_VERSION,
    }


def validate_highlevel_response(
    raw: Any,
    signals: list[dict[str, Any]],
) -> dict[str, Any]:
    payload = extract_first_json_object(raw)
    categories = payload.get("categories")
    mappings = payload.get("mappings")
    if not isinstance(categories, list) or not categories:
        raise ValueError("high-level response requires non-empty categories")
    if not isinstance(mappings, list):
        raise ValueError("high-level response requires mappings")

    clean_categories: list[dict[str, str]] = []
    seen_keys: set[str] = set()
    for index, category in enumerate(categories, start=1):
        if not isinstance(category, dict):
            raise ValueError(f"high-level category {index} must be an object")
        label = str(category.get("highlevel_label") or "").strip()
        key = str(category.get("highlevel_key") or "").strip()
        if not label:
            raise ValueError(f"high-level category {index} requires a label")
        if not key:
            key = _slug(label)
        if not key or key in seen_keys:
            raise ValueError("high-level category keys must be unique")
        seen_keys.add(key)
        clean_categories.append(
            {
                "highlevel_key": key,
                "highlevel_label": label,
                "definition": str(category.get("definition") or "").strip(),
            }
        )

    signal_ids = {row["signal_id"] for row in signals}
    clean_mappings: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for index, mapping in enumerate(mappings, start=1):
        if not isinstance(mapping, dict):
            raise ValueError(f"high-level mapping {index} must be an object")
        signal_id = str(mapping.get("signal_id") or "").strip()
        highlevel_key = str(mapping.get("highlevel_key") or "").strip()
        if signal_id not in signal_ids:
            raise ValueError(f"mapping {index} references an unknown signal_id")
        if highlevel_key not in seen_keys:
            raise ValueError(f"mapping {index} references an unknown category")
        pair = (signal_id, highlevel_key)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        confidence = str(mapping.get("confidence") or "").strip().lower()
        if confidence not in {"high", "medium", "low"}:
            raise ValueError(f"mapping {index} has invalid confidence")
        clean_mappings.append(
            {
                "signal_id": signal_id,
                "highlevel_key": highlevel_key,
                "confidence": confidence,
                "rationale": str(mapping.get("rationale") or "").strip(),
            }
        )
    return {"categories": clean_categories, "mappings": clean_mappings}


def _basis_from_mappings(
    categories: list[dict[str, str]],
    mappings: list[dict[str, str]],
    signals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    signal_by_id = {row["signal_id"]: row for row in signals}
    category_by_key = {
        category["highlevel_key"]: category for category in categories
    }
    variants = {
        (
            mapping["highlevel_key"],
            signal_by_id[mapping["signal_id"]]["semantic_label"],
        )
        for mapping in mappings
    }
    semantic_order = {"positive": 0, "negative": 1, "mixed": 2}
    ordered = sorted(
        variants,
        key=lambda pair: (pair[0], semantic_order.get(pair[1], 99)),
    )
    return [
        {
            "index": index,
            "variant_key": _variant_key(highlevel_key, semantic),
            "variant_id": _variant_key(highlevel_key, semantic),
            "highlevel_key": highlevel_key,
            "highlevel_id": highlevel_key,
            "highlevel_label": category_by_key[highlevel_key][
                "highlevel_label"
            ],
            "semantic_label": semantic,
            "dimension_label": (
                f"{category_by_key[highlevel_key]['highlevel_label']} ({semantic})"
            ),
        }
        for index, (highlevel_key, semantic) in enumerate(ordered)
    ]


def _highlevel_system_message() -> str:
    return (
        "You consolidate low-level semantic labels for one authored answer slot "
        "only. Build a compact comparison-group-specific category basis and map "
        "signals to it. Do not compare or use answer outcomes. Return JSON only."
    )


def _highlevel_prompt(context: dict[str, Any]) -> str:
    return f"""COMPARISON GROUP
{json.dumps(context, ensure_ascii=False, indent=2)}

Create a compact high-level semantic dictionary for these low-level signals,
then map every usable signal to one or more categories.

Return:
{{
  "categories": [
    {{
      "highlevel_key": "stable_snake_case_key",
      "highlevel_label": "Display label",
      "definition": "Concise category definition"
    }}
  ],
  "mappings": [
    {{
      "signal_id": "copy exactly",
      "highlevel_key": "one returned category key",
      "confidence": "high | medium | low",
      "rationale": "brief mapping rationale"
    }}
  ]
}}

Rules:
- Work only inside this comparison_group_id.
- Do not use answer keys or raw answers; they are intentionally absent.
- Preserve the supplied low-level semantic polarity. Do not return polarity.
- Do not invent signal IDs.
"""


def _normalize_atom_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def _variant_key(highlevel_key: str, semantic_label: str) -> str:
    return f"{highlevel_key}::{semantic_label}"


def _stable_id(prefix: str, *parts: Any) -> str:
    digest = hashlib.sha256(
        "\x1f".join(str(part) for part in parts).encode("utf-8")
    ).hexdigest()[:24]
    return f"{prefix}::{digest}"


__all__ = [
    "AtomicProcessingResult",
    "ComparisonGroupConsolidator",
    "SemanticProcessingResult",
    "process_atomic_signals",
    "process_highlevel_and_vectors",
    "validate_highlevel_response",
]
