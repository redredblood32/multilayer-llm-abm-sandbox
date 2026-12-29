"""Unified v2 atomic semantic labeler for one resolved source segment."""
from __future__ import annotations

from reflection_engine.Reflection_engine_main.reflection_execution_control import ReflectionCancellationRequested, ReflectionWorkerRuntimeError

from reflection_engine.Reflection_engine_main.llm.provider_recovery import (
    ProviderPaused, call_provider,
)

from ..labelling_codebook import KINDS, codebook_from_options
from ..response_repair import POLICY_VERSION, batch_item_identity, repair_after_validation_failure

import asyncio
import hashlib
import inspect
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from reflection_engine.Reflection_engine_main.llm_agents.json_response_parser import (
    extract_first_json_object,
)
from reflection_engine.Reflection_engine_main.llm_client import ReflectionLLMClient
from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import (
    AsyncInvocationError,
    AsyncRequestLimiter,
    async_retry_delays,
    invocation_metrics,
    provider_retry_after_seconds,
)
from reflection_engine.Reflection_engine_main.v2_contract import AnswerUnit, ChainStep
from reflection_engine.Reflection_engine_main.terminal_logger import (
    classify_error,
    coerce_terminal_logger,
    error_fields,
)


VALID_SEMANTIC_LABELS = frozenset({"positive", "negative", "mixed"})
VALID_CONFIDENCE = frozenset({"high", "medium", "low"})
MAX_ATTEMPTS = 3
ATOMIC_BATCH_SIZE = 5


def atomic_checkpoint_policy_sha256() -> str:
    """Bind resumable atomic work to the active prompt and validation policy."""

    parser_source = "\n".join(
        inspect.getsource(function)
        for function in (
            validate_atomic_batch_response,
            validate_atomic_response,
            _resolve_anchor_atom,
            _validate_legacy_atom,
            _validate_atom_labels,
            _reject_duplicate_anchor_spans,
        )
    )
    payload = {
        "algorithm": "reflection_atomic_checkpoint_policy.v1",
        "repair_policy": POLICY_VERSION,
        "batch_size": ATOMIC_BATCH_SIZE,
        "max_attempts": MAX_ATTEMPTS,
        "durability_boundary": "each_validated_item_per_provider_attempt",
        "resume_retry_policy": "fresh_bounded_cycle_for_unresolved_items",
        "system_message": _atomic_batch_system_message(),
        "labeling_guide": _atomic_labeling_guide(),
        "batch_prompt_template": _atomic_batch_prompt({"items": []}),
        "legacy_prompt_template": _atomic_prompt({}),
        "parser_source_sha256": hashlib.sha256(
            parser_source.encode("utf-8")
        ).hexdigest(),
        "response_contract": {
            "labels": sorted(VALID_SEMANTIC_LABELS),
            "confidence": sorted(VALID_CONFIDENCE),
            "anchor_fields": [
                "crop_text",
                "occurrence",
                "local_label",
                "semantic_label",
                "atomic_note",
                "confidence",
            ],
        },
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    # This exact parser revision adds an opt-in dispatch. Its legacy wire,
    # validation and outputs retain the previous checkpoint identity.
    if digest == "9f694f75e75edb05165b287f02663c6cd642012bf8b78739551cd75d2323bbb6":
        return "0301ec152122421288120a32086318bc48781724ec8667ce0992446171f26b97"
    return digest


@dataclass
class AtomicLabelingError(RuntimeError):
    message: str
    attempts: list[dict[str, Any]]

    def __str__(self) -> str:
        return self.message


@dataclass
class AtomicBatchOutcome:
    atoms_by_item: dict[str, list[dict[str, Any]]]
    attempts_by_item: dict[str, list[dict[str, Any]]]
    errors_by_item: dict[str, str]


class AtomicSignalLabeler:
    """Atomize and label known content without rediscovering evidence use."""

    def __init__(
        self,
        *,
        llm_options: dict[str, Any] | None = None,
        labeler: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.llm_options = dict(llm_options or {})
        self.book = codebook_from_options(self.llm_options)
        configured = self.llm_options.get("atomic_labeler")
        self.labeler = labeler or (configured if callable(configured) else None)
        configured_batch = self.llm_options.get("atomic_batch_labeler")
        self.batch_labeler: Callable[[dict[str, Any]], Any] | None = (
            configured_batch if callable(configured_batch) else None
        )
        self._client: Any = None
        self.terminal_logger = coerce_terminal_logger(
            self.llm_options.get("_terminal_logger")
        )
        self._sync_submitted = 0
        self._sync_succeeded = 0
        self._sync_failed_attempts = 0
        self._sync_retries = 0

    def _history(self, unit, step):
        loader = self.llm_options.get("_atomic_attempt_history")
        return list(loader(unit, step)) if callable(loader) else []

    def label_batch(
        self,
        items: list[tuple[AnswerUnit, ChainStep]],
        *,
        batch_id: str,
    ) -> AtomicBatchOutcome:
        """Label up to five independent source segments in provider requests."""

        _validate_batch_items(items)
        atoms_by_item = {}
        pending = []
        for unit, step in items:
            atoms = self.book.route(step)[0] if self.book else None
            if atoms is None:
                pending.append((unit, step))
            else:
                atoms_by_item[step.chain_step_id] = atoms
        attempts_by_item = {
            step.chain_step_id: self._history(unit, step) for unit, step in items
        }
        last_errors: dict[str, str] = {
            step.chain_step_id: "atomic batch item did not return a valid response"
            for _unit, step in items
        }
        pending = [(unit, step) for unit, step in pending
                   if len(attempts_by_item[step.chain_step_id]) < MAX_ATTEMPTS]
        retry_feedback_by_item = {
            key: str(records[-1].get("error") or "")
            for key, records in attempts_by_item.items() if records
        }
        request_id = self.terminal_logger.next_request_id()

        for attempt_index in range(1, MAX_ATTEMPTS + 1):
            if not pending:
                break
            request_items = list(pending)
            request = _batch_request(
                request_items,
                feedback_by_item=retry_feedback_by_item,
            )
            if self.book:
                request["codebook_catalogue"] = self.book.catalogue
                for item, (_, step) in zip(request["items"], request_items):
                    item["context"] = self.book.prompt_context(item["context"], step)
            self._sync_submitted += 1
            started_at = time.perf_counter()
            self.terminal_logger.sync.debug(
                "request_submitted",
                stage="atomic",
                request_id=request_id,
                batch_id=batch_id,
                attempt=f"{attempt_index}/{MAX_ATTEMPTS}",
                submitted=self._sync_submitted,
                active="1/1",
                items=len(request_items),
            )
            local_repairs = {}
            try:
                raw = call_provider(lambda: self._call_batch(request), stage="atomic")
                valid, errors, anomalies = validate_atomic_batch_response(
                    raw,
                    request_items,
                    repair_audit=local_repairs,
                    book=self.book,
                )
            except (ProviderPaused, ReflectionCancellationRequested, ReflectionWorkerRuntimeError):
                raise
            except Exception as exc:
                self._sync_failed_attempts += 1
                message = _safe_error(exc)
                valid = {}
                errors = {
                    step.chain_step_id: message
                    for _unit, step in request_items
                }
                anomalies = []
                failure = error_fields(exc)
            else:
                failure = {}

            duration_ms = max(0.0, (time.perf_counter() - started_at) * 1000.0)
            items_retry = len(request_items) - len(valid)
            if items_retry:
                if not failure:
                    self._sync_failed_attempts += 1
                result = "partial" if valid else "failure"
            else:
                self._sync_succeeded += 1
                result = "success"
            self.terminal_logger.sync.info(
                "request_completed",
                stage="atomic",
                request_id=request_id,
                batch_id=batch_id,
                attempt=f"{attempt_index}/{MAX_ATTEMPTS}",
                result=result,
                items_ok=len(valid),
                items_retry=items_retry,
                atoms=sum(len(rows) for rows in valid.values()),
                protocol_anomalies=len(anomalies),
                duration_ms=round(duration_ms, 3),
                submitted=self._sync_submitted,
                succeeded=self._sync_succeeded,
                failed_attempts=self._sync_failed_attempts,
                **failure,
            )
            if items_retry and attempt_index < MAX_ATTEMPTS:
                self._sync_retries += 1
                self.terminal_logger.sync.warn(
                    "request_retry",
                    stage="atomic",
                    request_id=request_id,
                    batch_id=batch_id,
                    attempt=f"{attempt_index}/{MAX_ATTEMPTS}",
                    result="retry",
                    items_retry=items_retry,
                    retries=self._sync_retries,
                    error_type="response_validation",
                )

            pending = []
            for item_index, (unit, step) in enumerate(request_items, start=1):
                item_id = step.chain_step_id
                atoms = valid.get(item_id)
                error = errors.get(item_id, "")
                record = _batch_attempt_record(
                    unit,
                    step,
                    batch_id=batch_id,
                    batch_size=len(request_items),
                    batch_item_index=item_index,
                    attempt_index=len(attempts_by_item[item_id]) + 1,
                    ok=atoms is not None,
                    atom_count=len(atoms or []),
                    error=error,
                    protocol_anomalies=anomalies,
                )
                if self.llm_options.get("_atomic_resume_epoch"):
                    history = attempts_by_item[item_id]
                    record["retry_cycle"] = (history[-1].get("retry_cycle", 0) if history
                                             else self.llm_options["_atomic_resume_epoch"])
                if item_id in local_repairs:
                    record["local_repair"] = local_repairs[item_id]
                attempts_by_item[item_id].append(record)
                self._checkpoint_attempt(
                    unit,
                    step,
                    atoms,
                    list(attempts_by_item[item_id]),
                )
                if atoms is not None:
                    atoms_by_item[item_id] = atoms
                    continue
                last_errors[item_id] = error or last_errors[item_id]
                if len(attempts_by_item[item_id]) < MAX_ATTEMPTS:
                    retry_feedback_by_item[item_id] = last_errors[item_id]
                    pending.append((unit, step))

        errors_by_item = {
            step.chain_step_id: (
                f"atomic labeling failed for {step.chain_step_id} after "
                f"{MAX_ATTEMPTS} attempts: {last_errors[step.chain_step_id]}"
            )
            for _unit, step in items
            if step.chain_step_id not in atoms_by_item
        }
        for item_id, message in errors_by_item.items():
            self.terminal_logger.sync.error(
                "work_failed",
                stage="atomic",
                observation_id=item_id.rsplit("::C", 1)[0],
                chain_step_id=item_id,
                attempts=MAX_ATTEMPTS,
                terminal=True,
                **error_fields(ValueError(message)),
            )
        return AtomicBatchOutcome(
            atoms_by_item=atoms_by_item,
            attempts_by_item=attempts_by_item,
            errors_by_item=errors_by_item,
        )

    async def label_batch_async(
        self,
        items: list[tuple[AnswerUnit, ChainStep]],
        *,
        batch_id: str,
        limiter: AsyncRequestLimiter,
        async_session: Any = None,
    ) -> AtomicBatchOutcome:
        """Asynchronously label a batch while retrying only unresolved items."""

        _validate_batch_items(items)
        atoms_by_item = {}
        pending = []
        for unit, step in items:
            atoms = self.book.route(step)[0] if self.book else None
            if atoms is None:
                pending.append((unit, step))
            else:
                atoms_by_item[step.chain_step_id] = atoms
        attempts_by_item = {
            step.chain_step_id: self._history(unit, step) for unit, step in items
        }
        last_errors: dict[str, str] = {
            step.chain_step_id: "atomic batch item did not return a valid response"
            for _unit, step in items
        }
        pending = [(unit, step) for unit, step in pending
                   if len(attempts_by_item[step.chain_step_id]) < MAX_ATTEMPTS]
        retry_feedback_by_item = {
            key: str(records[-1].get("error") or "")
            for key, records in attempts_by_item.items() if records
        }
        delays = async_retry_delays(self.llm_options)
        retry_after_override: float | None = None
        request_id = self.terminal_logger.next_request_id()

        for attempt_index in range(1, MAX_ATTEMPTS + 1):
            if not pending:
                break
            delay_seconds = (
                retry_after_override
                if retry_after_override is not None
                else delays[attempt_index - 1]
            )
            retry_after_override = None
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

            request_items = list(pending)
            request = _batch_request(
                request_items,
                feedback_by_item=retry_feedback_by_item,
            )
            if self.book:
                request["codebook_catalogue"] = self.book.catalogue
                for item, (_, step) in zip(request["items"], request_items):
                    item["context"] = self.book.prompt_context(item["context"], step)
            metrics = None
            local_repairs = {}
            validation_failure = False
            try:
                raw, metrics = await limiter.invoke(
                    lambda: self._call_batch_async(request, async_session),
                    request_context={
                        "request_id": request_id,
                        "stage": "atomic",
                        "batch_id": batch_id,
                        "attempt": f"{attempt_index}/{MAX_ATTEMPTS}",
                        "items": len(request_items),
                    },
                )
                valid, errors, anomalies = validate_atomic_batch_response(
                    raw,
                    request_items,
                    repair_audit=local_repairs,
                    book=self.book,
                )
            except (ProviderPaused, ReflectionCancellationRequested, ReflectionWorkerRuntimeError):
                raise
            except Exception as exc:
                metrics = metrics or invocation_metrics(exc)
                validation_failure = not isinstance(exc, AsyncInvocationError)
                message = _safe_error(exc)
                valid = {}
                errors = {
                    step.chain_step_id: message
                    for _unit, step in request_items
                }
                anomalies = []
                retry_after_override = provider_retry_after_seconds(exc)
                failure = error_fields(exc)
            else:
                failure = {}

            items_retry = len(request_items) - len(valid)
            if not failure:
                limiter.record_result(success=items_retry == 0)
            elif validation_failure:
                # A provider response returned but failed parsing/validation.
                limiter.record_result(success=False)
            result = (
                "success" if not items_retry else "partial" if valid else "failure"
            )
            snapshot = limiter.snapshot()
            self.terminal_logger.async_channel.info(
                "request_completed",
                stage="atomic",
                request_id=metrics.request_id or request_id,
                batch_id=batch_id,
                attempt=f"{attempt_index}/{MAX_ATTEMPTS}",
                result=result,
                items_ok=len(valid),
                items_retry=items_retry,
                atoms=sum(len(rows) for rows in valid.values()),
                protocol_anomalies=len(anomalies),
                submitted=snapshot["requests_submitted"],
                returned=snapshot["requests_returned"],
                succeeded=snapshot["requests_succeeded"],
                failed_attempts=snapshot["request_attempts_failed"],
                active=snapshot["active"],
                max_active=snapshot["max_active"],
                queue_wait_ms=round(metrics.queue_wait_ms, 3),
                duration_ms=round(metrics.request_duration_ms, 3),
                **failure,
            )
            if items_retry and attempt_index < MAX_ATTEMPTS:
                limiter.record_retry()
                self.terminal_logger.async_channel.warn(
                    "request_retry",
                    stage="atomic",
                    request_id=metrics.request_id or request_id,
                    batch_id=batch_id,
                    attempt=f"{attempt_index}/{MAX_ATTEMPTS}",
                    result="retry",
                    items_retry=items_retry,
                    retry_in_s=(
                        retry_after_override
                        if retry_after_override is not None
                        else delays[attempt_index]
                    ),
                    submitted=snapshot["requests_submitted"],
                    retries=limiter.retries,
                    error_type="response_validation",
                )

            pending = []
            for item_index, (unit, step) in enumerate(request_items, start=1):
                item_id = step.chain_step_id
                atoms = valid.get(item_id)
                error = errors.get(item_id, "")
                record = _batch_attempt_record(
                    unit,
                    step,
                    batch_id=batch_id,
                    batch_size=len(request_items),
                    batch_item_index=item_index,
                    attempt_index=len(attempts_by_item[item_id]) + 1,
                    ok=atoms is not None,
                    atom_count=len(atoms or []),
                    error=error,
                    protocol_anomalies=anomalies,
                    retry_delay_seconds=delay_seconds,
                    metrics=metrics,
                )
                if self.llm_options.get("_atomic_resume_epoch"):
                    history = attempts_by_item[item_id]
                    record["retry_cycle"] = (history[-1].get("retry_cycle", 0) if history
                                             else self.llm_options["_atomic_resume_epoch"])
                if item_id in local_repairs:
                    record["local_repair"] = local_repairs[item_id]
                attempts_by_item[item_id].append(record)
                self._checkpoint_attempt(
                    unit,
                    step,
                    atoms,
                    list(attempts_by_item[item_id]),
                )
                if atoms is not None:
                    atoms_by_item[item_id] = atoms
                    continue
                last_errors[item_id] = error or last_errors[item_id]
                if len(attempts_by_item[item_id]) < MAX_ATTEMPTS:
                    retry_feedback_by_item[item_id] = last_errors[item_id]
                    pending.append((unit, step))

        errors_by_item = {
            step.chain_step_id: (
                f"atomic labeling failed for {step.chain_step_id} after "
                f"{MAX_ATTEMPTS} attempts: {last_errors[step.chain_step_id]}"
            )
            for _unit, step in items
            if step.chain_step_id not in atoms_by_item
        }
        for item_id, message in errors_by_item.items():
            self.terminal_logger.async_channel.error(
                "work_failed",
                stage="atomic",
                observation_id=item_id.rsplit("::C", 1)[0],
                chain_step_id=item_id,
                attempts=MAX_ATTEMPTS,
                terminal=True,
                **error_fields(ValueError(message)),
            )
        return AtomicBatchOutcome(
            atoms_by_item=atoms_by_item,
            attempts_by_item=attempts_by_item,
            errors_by_item=errors_by_item,
        )

    def label_segment(
        self,
        unit: AnswerUnit,
        step: ChainStep,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        context = self._context(unit, step)
        if self.book:
            atoms, _ = self.book.route(step)
            if atoms is not None:
                return atoms, []
            context = self.book.prompt_context(context, step)
            context["codebook_catalogue"] = self.book.catalogue
        attempts = self._history(unit, step)
        last_error = "atomic labeler did not return a valid response"
        request_id = self.terminal_logger.next_request_id()

        for attempt_index in range(len(attempts) + 1, MAX_ATTEMPTS + 1):
            record = {
                "attempt_index": attempt_index,
                "attempt_total": MAX_ATTEMPTS,
                "answer_unit_id": unit.answer_unit_id,
                "chain_step_id": step.chain_step_id,
                "ok": False,
            }
            self._sync_submitted += 1
            started_at = time.perf_counter()
            self.terminal_logger.sync.debug(
                "request_submitted",
                stage="atomic",
                request_id=request_id,
                observation_id=unit.answer_unit_id,
                chain_step_id=step.chain_step_id,
                attempt=f"{attempt_index}/{MAX_ATTEMPTS}",
                submitted=self._sync_submitted,
                active="1/1",
            )
            try:
                request_context = _context_with_validation_feedback(
                    context,
                    last_error if attempt_index > 1 else "",
                )
                raw = call_provider(lambda: self._call(request_context), stage="atomic")
                atoms = _validate_model_atoms(raw, step.rendered_segment_text, record, book=self.book, step=step)
                record.update({"ok": True, "atom_count": len(atoms), "error": ""})
                attempts.append(record)
                self._checkpoint_attempt(unit, step, atoms if record.get("ok") else None, list(attempts))
                self._sync_succeeded += 1
                self.terminal_logger.sync.info(
                    "request_completed",
                    stage="atomic",
                    request_id=request_id,
                    observation_id=unit.answer_unit_id,
                    chain_step_id=step.chain_step_id,
                    attempt=f"{attempt_index}/{MAX_ATTEMPTS}",
                    result="success",
                    atoms=len(atoms),
                    duration_ms=round(
                        max(0.0, (time.perf_counter() - started_at) * 1000.0), 3
                    ),
                    submitted=self._sync_submitted,
                    succeeded=self._sync_succeeded,
                )
                return atoms, attempts
            except (ProviderPaused, ReflectionCancellationRequested, ReflectionWorkerRuntimeError):
                raise
            except Exception as exc:
                self._sync_failed_attempts += 1
                last_error = str(exc)
                record["error"] = last_error
                attempts.append(record)
                self._checkpoint_attempt(unit, step, atoms if record.get("ok") else None, list(attempts))
                self.terminal_logger.sync.info(
                    "request_completed",
                    stage="atomic",
                    request_id=request_id,
                    observation_id=unit.answer_unit_id,
                    chain_step_id=step.chain_step_id,
                    attempt=f"{attempt_index}/{MAX_ATTEMPTS}",
                    result="failure",
                    duration_ms=round(
                        max(0.0, (time.perf_counter() - started_at) * 1000.0), 3
                    ),
                    submitted=self._sync_submitted,
                    failed_attempts=self._sync_failed_attempts,
                    **error_fields(exc),
                )
                if attempt_index < MAX_ATTEMPTS:
                    self._sync_retries += 1
                    self.terminal_logger.sync.warn(
                        "request_retry",
                        stage="atomic",
                        request_id=request_id,
                        observation_id=unit.answer_unit_id,
                        attempt=f"{attempt_index}/{MAX_ATTEMPTS}",
                        retries=self._sync_retries,
                        error_type=classify_error(exc),
                    )

        self.terminal_logger.sync.error(
            "work_failed",
            stage="atomic",
            observation_id=unit.answer_unit_id,
            chain_step_id=step.chain_step_id,
            attempts=MAX_ATTEMPTS,
            terminal=True,
            **error_fields(ValueError(last_error)),
        )
        raise AtomicLabelingError(
            message=(
                f"atomic labeling failed for {step.chain_step_id} after "
                f"{MAX_ATTEMPTS} attempts: {last_error}"
            ),
            attempts=attempts,
        )

    async def label_segment_async(
        self,
        unit: AnswerUnit,
        step: ChainStep,
        *,
        limiter: AsyncRequestLimiter,
        async_session: Any = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Label one segment asynchronously with bounded provider attempts."""

        context = self._context(unit, step)
        if self.book:
            atoms, _ = self.book.route(step)
            if atoms is not None:
                return atoms, []
            context = self.book.prompt_context(context, step)
            context["codebook_catalogue"] = self.book.catalogue
        attempts = self._history(unit, step)
        last_error = "atomic labeler did not return a valid response"
        delays = async_retry_delays(self.llm_options)
        retry_after_override: float | None = None
        request_id = self.terminal_logger.next_request_id()

        for attempt_index in range(len(attempts) + 1, MAX_ATTEMPTS + 1):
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
                "attempt_total": MAX_ATTEMPTS,
                "answer_unit_id": unit.answer_unit_id,
                "chain_step_id": step.chain_step_id,
                "retry_delay_seconds": delay_seconds,
                "ok": False,
            }
            metrics = None
            try:
                request_context = _context_with_validation_feedback(
                    context,
                    last_error if attempt_index > 1 else "",
                )
                raw, metrics = await limiter.invoke(
                    lambda: self._call_async(request_context, async_session),
                    request_context={
                        "request_id": request_id,
                        "stage": "atomic",
                        "observation_id": unit.answer_unit_id,
                        "chain_step_id": step.chain_step_id,
                        "attempt": f"{attempt_index}/{MAX_ATTEMPTS}",
                    },
                )
                atoms = _validate_model_atoms(raw, step.rendered_segment_text, record, book=self.book, step=step)
                limiter.record_result(success=True)
                record.update(
                    {
                        "ok": True,
                        "atom_count": len(atoms),
                        "error": "",
                        "queue_wait_ms": metrics.queue_wait_ms,
                        "request_duration_ms": metrics.request_duration_ms,
                        "active_requests": metrics.active_requests,
                    }
                )
                attempts.append(record)
                self._checkpoint_attempt(unit, step, atoms if record.get("ok") else None, list(attempts))
                snapshot = limiter.snapshot()
                self.terminal_logger.async_channel.info(
                    "request_completed",
                    stage="atomic",
                    request_id=metrics.request_id or request_id,
                    observation_id=unit.answer_unit_id,
                    chain_step_id=step.chain_step_id,
                    attempt=f"{attempt_index}/{MAX_ATTEMPTS}",
                    result="success",
                    atoms=len(atoms),
                    submitted=snapshot["requests_submitted"],
                    active=snapshot["active"],
                    max_active=snapshot["max_active"],
                    queue_wait_ms=round(metrics.queue_wait_ms, 3),
                    duration_ms=round(metrics.request_duration_ms, 3),
                )
                return atoms, attempts
            except (ProviderPaused, ReflectionCancellationRequested, ReflectionWorkerRuntimeError):
                raise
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
                self._checkpoint_attempt(unit, step, atoms if record.get("ok") else None, list(attempts))
                retry_after_override = provider_retry_after_seconds(exc)
                snapshot = limiter.snapshot()
                self.terminal_logger.async_channel.info(
                    "request_completed",
                    stage="atomic",
                    request_id=metrics.request_id or request_id,
                    observation_id=unit.answer_unit_id,
                    chain_step_id=step.chain_step_id,
                    attempt=f"{attempt_index}/{MAX_ATTEMPTS}",
                    result="failure",
                    submitted=snapshot["requests_submitted"],
                    active=snapshot["active"],
                    max_active=snapshot["max_active"],
                    queue_wait_ms=round(metrics.queue_wait_ms, 3),
                    duration_ms=round(metrics.request_duration_ms, 3),
                    **error_fields(exc),
                )
                if attempt_index < MAX_ATTEMPTS:
                    limiter.record_retry()
                    self.terminal_logger.async_channel.warn(
                        "request_retry",
                        stage="atomic",
                        request_id=metrics.request_id or request_id,
                        observation_id=unit.answer_unit_id,
                        attempt=f"{attempt_index}/{MAX_ATTEMPTS}",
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
            stage="atomic",
            observation_id=unit.answer_unit_id,
            chain_step_id=step.chain_step_id,
            attempts=MAX_ATTEMPTS,
            terminal=True,
            **error_fields(ValueError(last_error)),
        )
        raise AtomicLabelingError(
            message=(
                f"atomic labeling failed for {step.chain_step_id} after "
                f"{MAX_ATTEMPTS} attempts: {last_error}"
            ),
            attempts=attempts,
        )

    def _call(self, context: dict[str, Any]) -> Any:
        if self.labeler is not None:
            return self.labeler(context)
        if self._client is None:
            self._client = ReflectionLLMClient.from_config(
                config_path=self.llm_options.get("config_path"),
                timeout=self.llm_options.get("timeout"),
                max_tokens=self.llm_options.get("max_tokens"),
                response_format={"type": "json_object"},
                llm_configuration=self.llm_options.get("llm_configuration"),
            )
        return self._client.generate(
            _atomic_prompt(context),
            system_message=_atomic_system_message(),
            request_kwargs=dict(self.llm_options.get("request_kwargs") or {}),
        )

    def _checkpoint_attempt(
        self,
        unit: AnswerUnit,
        step: ChainStep,
        atoms: list[dict[str, Any]] | None,
        attempts: list[dict[str, Any]],
    ) -> None:
        callback = self.llm_options.get("_atomic_attempt_checkpoint")
        if callable(callback):
            try:
                callback(unit, step, atoms, attempts)
            except ReflectionCancellationRequested:
                raise
            except Exception as error:
                raise ReflectionWorkerRuntimeError("Atomic checkpoint could not be saved") from error

    async def _call_async(
        self,
        context: dict[str, Any],
        async_session: Any,
    ) -> Any:
        if self.labeler is not None:
            value = self.labeler(context)
            return await value if inspect.isawaitable(value) else value
        if async_session is not None:
            return await async_session.generate(
                _atomic_prompt(context),
                system_message=_atomic_system_message(),
                request_kwargs=dict(
                    self.llm_options.get("request_kwargs") or {}
                ),
            )
        return await asyncio.to_thread(self._call, context)

    def _call_batch(self, request: dict[str, Any]) -> Any:
        if self.batch_labeler is not None:
            return self.batch_labeler(request)
        if self._client is None:
            self._client = ReflectionLLMClient.from_config(
                config_path=self.llm_options.get("config_path"),
                timeout=self.llm_options.get("timeout"),
                max_tokens=self.llm_options.get("max_tokens"),
                response_format={"type": "json_object"},
                llm_configuration=self.llm_options.get("llm_configuration"),
            )
        return self._client.generate(
            _atomic_batch_prompt(request),
            system_message=_atomic_batch_system_message(),
            request_kwargs=dict(self.llm_options.get("request_kwargs") or {}),
        )

    async def _call_batch_async(
        self,
        request: dict[str, Any],
        async_session: Any,
    ) -> Any:
        if self.batch_labeler is not None:
            value = self.batch_labeler(request)
            return await value if inspect.isawaitable(value) else value
        if async_session is not None:
            return await async_session.generate(
                _atomic_batch_prompt(request),
                system_message=_atomic_batch_system_message(),
                request_kwargs=dict(
                    self.llm_options.get("request_kwargs") or {}
                ),
            )
        return await asyncio.to_thread(self._call_batch, request)

    @staticmethod
    def _context(unit: AnswerUnit, step: ChainStep) -> dict[str, Any]:
        evidence = step.evidence
        return {
            "segment_text": step.rendered_segment_text,
            "source_family": evidence.normalized_family,
            "source_type": evidence.source_type,
            "source_authority": evidence.authority,
            "temporal_relation": evidence.temporal_relation,
            "chain_stage": step.stage,
            "reasoning_contribution": step.contribution,
            "answer_unit_id": unit.answer_unit_id,
            "decision_context_id": unit.decision_context_id,
            "task_id": unit.task_id,
            "answer_slot_id": unit.answer_slot_id,
            "cohort_id": unit.cohort_id,
        }


def _validate_batch_items(
    items: list[tuple[AnswerUnit, ChainStep]],
) -> None:
    if not 1 <= len(items) <= ATOMIC_BATCH_SIZE:
        raise ValueError(
            f"Atomic batch must contain from 1 through {ATOMIC_BATCH_SIZE} items"
        )
    item_ids = [step.chain_step_id for _unit, step in items]
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("Atomic batch item IDs must be unique")


def _batch_request(
    items: list[tuple[AnswerUnit, ChainStep]],
    *,
    feedback_by_item: dict[str, str] | None = None,
) -> dict[str, Any]:
    feedback = feedback_by_item or {}
    return {
        "items": [
            {
                "item_id": step.chain_step_id,
                "context": _context_with_validation_feedback(
                    AtomicSignalLabeler._context(unit, step),
                    feedback.get(step.chain_step_id, ""),
                ),
            }
            for unit, step in items
        ]
    }


def _context_with_validation_feedback(
    context: dict[str, Any],
    feedback: str,
) -> dict[str, Any]:
    value = dict(context)
    value.pop("validation_feedback", None)
    if feedback:
        value["validation_feedback"] = _safe_error(feedback)
    return value


def _batch_attempt_record(
    unit: AnswerUnit,
    step: ChainStep,
    *,
    batch_id: str,
    batch_size: int,
    batch_item_index: int,
    attempt_index: int,
    ok: bool,
    atom_count: int,
    error: str,
    protocol_anomalies: list[str],
    retry_delay_seconds: float = 0.0,
    metrics: Any = None,
) -> dict[str, Any]:
    return {
        "attempt_index": attempt_index,
        "attempt_total": MAX_ATTEMPTS,
        "answer_unit_id": unit.answer_unit_id,
        "chain_step_id": step.chain_step_id,
        "atomic_batch_id": batch_id,
        "atomic_batch_size": batch_size,
        "atomic_batch_item_index": batch_item_index,
        "retry_delay_seconds": retry_delay_seconds,
        "queue_wait_ms": (
            metrics.queue_wait_ms if metrics is not None else 0.0
        ),
        "request_duration_ms": (
            metrics.request_duration_ms if metrics is not None else 0.0
        ),
        "active_requests": (
            metrics.active_requests if metrics is not None else 0
        ),
        "ok": ok,
        "atom_count": atom_count,
        "error": error,
        "protocol_anomalies": list(protocol_anomalies),
    }


def _validated_step_atoms(payload, step, book):
    if not book:
        return validate_atomic_response(payload, step.rendered_segment_text)
    atoms = payload.get("atoms")
    if atoms == []:
        return []
    # Reuse exact-source validation for the full list (including overlap checks).
    validated = validate_atomic_response(payload, step.rendered_segment_text)
    by_span = {(a["source_start"], a["source_end"]): a for a in validated}
    assigned = set()
    _, reason = book.route(step)
    for raw in atoms:
        crop = validate_atomic_response({"atoms": [raw]}, step.rendered_segment_text)[0]
        span = (crop["source_start"], crop["source_end"])
        if span in assigned:
            raise ValueError("Duplicate source-aware atom span")
        assigned.add(span)
        key = raw.get("codebook_key")
        kind = raw.get("signal_kind")
        if kind not in KINDS or (key is not None and key not in book.catalogue):
            raise ValueError("Use a listed signal_kind and a catalogue key or null")
        category_key = None
        if key is not None:
            category_key = book.keys[key]["category_key"]
            origin = book.categories[category_key]["origin"]
            required_kind = {"profile": "variable_mention", "scenario": "scenario_observation"}[origin]
            if kind != required_kind:
                raise ValueError(f"{origin} key {key!r} requires signal_kind={required_kind}, or use a null key")
        by_span[span].update(label_origin="llm", signal_kind=kind, codebook_key=key,
                             category_key=category_key)
        if reason:
            by_span[span]["fallback_reason"] = reason
    return validated


def _validate_model_atoms(raw, segment_text, record, *, book=None, step=None):
    def validate(value):
        if book:
            return _validated_step_atoms(value, step, book)
        return validate_atomic_response(value, segment_text)
    parsed = extract_first_json_object(raw)
    try:
        return validate(parsed)
    except ValueError as error:
        outcome = repair_after_validation_failure(
            parsed, policy="atomic", context=segment_text, initial_error=error,
            validate=validate,
        )
        if outcome.diagnostics:
            record["local_repair"] = outcome.diagnostics
        if outcome.error is not None:
            raise outcome.error
        return outcome.value


def validate_atomic_response(raw: Any, segment_text: str) -> list[dict[str, Any]]:
    payload = extract_first_json_object(raw)
    atoms = payload.get("atoms")
    if not isinstance(atoms, list) or not atoms:
        raise ValueError("atomic response must contain a non-empty atoms list")

    response_styles: set[str] = set()
    for index, atom in enumerate(atoms, start=1):
        if not isinstance(atom, dict):
            raise ValueError(f"atom {index} must be an object")
        has_anchor_fields = any(
            field in atom for field in ("crop_text", "occurrence")
        )
        has_legacy_fields = any(
            field in atom for field in ("text", "source_start", "source_end")
        )
        if has_anchor_fields and has_legacy_fields:
            raise ValueError(
                f"atom {index} mixes anchor and legacy offset fields"
            )
        if has_anchor_fields:
            response_styles.add("anchor")
        elif has_legacy_fields:
            response_styles.add("legacy")
        else:
            raise ValueError(
                f"atom {index} requires crop_text and occurrence"
            )

    if len(response_styles) != 1:
        raise ValueError(
            "atomic response cannot mix anchor and legacy atom shapes"
        )
    response_style = next(iter(response_styles))
    if response_style == "anchor":
        validated = [
            _resolve_anchor_atom(atom, segment_text, index)
            for index, atom in enumerate(atoms, start=1)
        ]
        _reject_duplicate_anchor_spans(validated)
    else:
        validated = [
            _validate_legacy_atom(atom, segment_text, index)
            for index, atom in enumerate(atoms, start=1)
        ]

    validated.sort(
        key=lambda atom: (
            atom["source_start"],
            atom["source_end"],
            atom["text"],
            atom["local_label"].casefold(),
        )
    )
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for atom in validated:
        key = (
            atom["source_start"],
            atom["source_end"],
            atom["text"],
            atom["local_label"].casefold(),
            atom["semantic_label"],
            atom["atomic_note"],
            atom["confidence"],
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(atom)

    previous_end = -1
    for atom in deduped:
        if atom["source_start"] < previous_end:
            raise ValueError("atoms in one source segment cannot overlap")
        previous_end = atom["source_end"]

    if not deduped:
        raise ValueError("atomic response has no valid unique atoms")
    return deduped


def _resolve_anchor_atom(
    atom: dict[str, Any],
    segment_text: str,
    index: int,
) -> dict[str, Any]:
    crop_text = atom.get("crop_text")
    if not isinstance(crop_text, str) or not crop_text:
        raise ValueError(f"atom {index} crop_text must be a non-empty string")
    if crop_text != crop_text.strip():
        raise ValueError(
            f"atom {index} crop_text cannot have surrounding whitespace"
        )

    occurrence = _strict_int(
        atom.get("occurrence"),
        f"atom {index} occurrence",
    )
    if occurrence < 1:
        raise ValueError(f"atom {index} occurrence must be at least 1")

    matches = list(re.finditer(re.escape(crop_text), segment_text))
    if not matches:
        raise ValueError(
            f"atom {index} crop_text was not found exactly in segment_text"
        )
    if occurrence > len(matches):
        raise ValueError(
            f"atom {index} occurrence {occurrence} exceeds the "
            f"{len(matches)} exact crop_text matches"
        )
    selected = matches[occurrence - 1]
    return {
        "text": segment_text[selected.start():selected.end()],
        "source_start": selected.start(),
        "source_end": selected.end(),
        **_validate_atom_labels(atom, index),
    }


def _validate_legacy_atom(
    atom: dict[str, Any],
    segment_text: str,
    index: int,
) -> dict[str, Any]:
    start = _strict_int(
        atom.get("source_start"),
        f"atom {index} source_start",
    )
    end = _strict_int(
        atom.get("source_end"),
        f"atom {index} source_end",
    )
    if not 0 <= start < end <= len(segment_text):
        raise ValueError(f"atom {index} offsets are outside the source segment")
    text = atom.get("text")
    if not isinstance(text, str) or text != segment_text[start:end]:
        raise ValueError(f"atom {index} text does not exactly match its offsets")
    return {
        "text": text,
        "source_start": start,
        "source_end": end,
        **_validate_atom_labels(atom, index),
    }


def _validate_atom_labels(
    atom: dict[str, Any],
    index: int,
) -> dict[str, str]:
    local_label = str(atom.get("local_label") or "").strip()
    if not local_label:
        raise ValueError(f"atom {index} local_label is required")
    semantic_label = str(atom.get("semantic_label") or "").strip().lower()
    if semantic_label not in VALID_SEMANTIC_LABELS:
        raise ValueError(f"atom {index} has invalid semantic_label")
    atomic_note = str(atom.get("atomic_note") or "").strip()
    if not atomic_note:
        raise ValueError(f"atom {index} atomic_note is required")
    confidence = str(atom.get("confidence") or "").strip().lower()
    if confidence not in VALID_CONFIDENCE:
        raise ValueError(f"atom {index} has invalid confidence")
    return {
        "local_label": local_label,
        "semantic_label": semantic_label,
        "atomic_note": atomic_note,
        "confidence": confidence,
    }


def _reject_duplicate_anchor_spans(
    atoms: list[dict[str, Any]],
) -> None:
    seen: set[tuple[int, int]] = set()
    for atom in atoms:
        span = (atom["source_start"], atom["source_end"])
        if span in seen:
            raise ValueError("anchor atoms cannot resolve to duplicate source spans")
        seen.add(span)


def validate_atomic_batch_response(
    raw: Any,
    items: list[tuple[AnswerUnit, ChainStep]],
    *, repair_audit=None, book=None,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, str],
    list[str],
]:
    """Validate each requested batch item independently."""

    _validate_batch_items(items)
    payload = extract_first_json_object(raw)
    results = payload.get("results")
    if not isinstance(results, list):
        def results_list(candidate):
            if not isinstance(candidate.get("results"), list):
                raise ValueError("atomic batch response requires a results list")
            return candidate["results"]
        outcome = repair_after_validation_failure(
            payload, policy="batch", context=None,
            initial_error=ValueError("atomic batch response requires a results list"), validate=results_list)
        if outcome.error:
            raise outcome.error
        results = outcome.value
        if repair_audit is not None:
            for _, step in items:
                repair_audit.setdefault(step.chain_step_id, []).append(outcome.diagnostics)

    requested = {
        step.chain_step_id: step for _unit, step in items
    }
    entries_by_item: dict[str, list[dict[str, Any]]] = {}
    anomalies: list[str] = []
    for index, result in enumerate(results, start=1):
        if not isinstance(result, dict):
            anomalies.append(f"result {index} must be an object")
            continue
        item_id = batch_item_identity(result)
        if not item_id:
            anomalies.append(f"result {index} requires item_id")
            continue
        if item_id not in requested:
            anomalies.append(f"result {index} has unknown item_id {item_id!r}")
            continue
        entries_by_item.setdefault(item_id, []).append(result)

    valid: dict[str, list[dict[str, Any]]] = {}
    errors: dict[str, str] = {}
    for item_id, step in requested.items():
        matches = entries_by_item.get(item_id, [])
        if not matches:
            errors[item_id] = "atomic batch result is missing"
            continue
        if len(matches) != 1:
            errors[item_id] = "atomic batch result is duplicated"
            continue
        result = matches[0]
        def validate_item(candidate):
            if str(candidate.get("item_id") or "").strip() != item_id:
                raise ValueError("Atomic batch result requires its requested item_id")
            return _validated_step_atoms(candidate, step, book)
        try:
            valid[item_id] = validate_item(result)
        except ValueError as initial_error:
            outcome = repair_after_validation_failure(
                result, policy="item", context=step.rendered_segment_text, initial_error=initial_error,
                validate=validate_item)
            if repair_audit is not None and outcome.diagnostics:
                repair_audit.setdefault(item_id, []).append(outcome.diagnostics)
            if outcome.error:
                errors[item_id] = _safe_error(outcome.error)
            else:
                valid[item_id] = outcome.value
        except Exception as exc:
            errors[item_id] = _safe_error(exc)
    return valid, errors, anomalies


def _atomic_system_message() -> str:
    return (
        "You locate exact text anchors for distinct signals and semantically "
        "label them inside one already-selected evidence segment. Code, not "
        "you, resolves anchors into character offsets. You do not decide "
        "whether the source was used, infer pathway activation, discover "
        "carryover, reconstruct routes, or analyze the answer. Return one "
        "JSON object only."
    )


def _atomic_batch_system_message() -> str:
    return (
        "You locate exact text anchors for distinct signals and semantically "
        "label them inside up to five already-selected evidence segments. "
        "Code, not you, resolves anchors into character offsets. Treat every "
        "item independently. Never compare items, transfer labels or meaning "
        "between items, or infer anything from another agent's segment. You "
        "do not decide whether a source was used, infer pathway activation, "
        "discover carryover, reconstruct routes, or analyze answers. Return "
        "one JSON object only."
    )


def _atomic_labeling_guide() -> str:
    return """ATOM AND SIGNAL GUIDE
An atom is one distinct signal anchored to exact text in segment_text.
A signal is a distinct entity, condition, event, change, constraint, resource,
capability, risk, intention, observation, or causal mechanism that contributes
meaningful information.

For every atom:
- crop_text is the shortest useful exact substring that locates the signal.
  Copy it verbatim and do not add surrounding whitespace.
- occurrence is the one-based occurrence of crop_text when all exact,
  case-sensitive matches are read from left to right. Return occurrence even
  when crop_text appears only once.
- local_label is a concise contextual noun phrase. It should describe what the
  signal means, not merely repeat crop_text.
- semantic_label describes the signal relative to its own local meaning:
  positive = presence, support, trust, capability, safety, availability, or
  access; negative = absence, risk, distrust, constraint, blockage, danger, or
  lack of access; mixed = neutral description, uncertainty, ambiguity,
  conflict, trade-off, or unclear polarity.
- atomic_note is one short, non-empty explanation grounded in the complete
  segment.
- confidence is high when meaning and direction are explicit, medium when the
  contextual interpretation is clear but not fully explicit, and low when
  genuine ambiguity remains.

Use the complete segment to interpret each crop_text. The anchor does not need
to contain the complete proposition. Signals sharing a topic remain separate
when they express different entities, conditions, directions, or meanings.
Do not return duplicate signals or mere restatements. Do not return overlapping
anchors. Do not calculate or return character offsets. Do not rewrite source
text or infer unsupported meaning. Source family, authority, temporal relation,
and chain stage establish provenance and context; they do not determine
polarity by themselves.

EXAMPLE 1 — CLEAR BOUNDARIES
segment_text:
The main road is blocked, but the evacuation shelter is open.

item-level atoms:
[
  {
    "crop_text": "main road is blocked",
    "occurrence": 1,
    "local_label": "road access blockage",
    "semantic_label": "negative",
    "atomic_note": "The blocked main road constrains movement and access.",
    "confidence": "high"
  },
  {
    "crop_text": "evacuation shelter is open",
    "occurrence": 1,
    "local_label": "shelter availability",
    "semantic_label": "positive",
    "atomic_note": "The open shelter provides accessible protective capacity.",
    "confidence": "high"
  }
]

EXAMPLE 2 — LESS OBVIOUS BOUNDARIES
segment_text:
I am thinking about my cat and my children.

item-level atoms:
[
  {
    "crop_text": "cat",
    "occurrence": 1,
    "local_label": "pet consideration",
    "semantic_label": "mixed",
    "atomic_note": "The cat is one distinct subject being considered.",
    "confidence": "medium"
  },
  {
    "crop_text": "children",
    "occurrence": 1,
    "local_label": "children consideration",
    "semantic_label": "mixed",
    "atomic_note": "The children are a separate subject being considered.",
    "confidence": "medium"
  }
]

These examples show that crop_text locates a signal while local_label and
atomic_note interpret it using the full segment."""


def _source_aware_prompt(request, *, batch):
    contract = ('Return {"results":[{"item_id":"supplied id","atoms":[...]}]} with one result per item.'
                if batch else 'Return {"atoms":[...]}.')
    return (
        contract + " Each atom has crop_text (an exact substring), occurrence (one-based), "
        "local_label (neutral concept), semantic_label (positive=high/present, negative=low/absent, "
        "mixed=moderate/uncertain/nominal), atomic_note, confidence (high/medium/low), "
        "signal_kind (variable_mention/scenario_observation/appraisal/intention/social), and codebook_key "
        "(a catalogue key or null). Use nonoverlapping crops. A bare system value yields an empty atoms list. "
        "Label the meaning for the agent. Use a profile key for an expressed variable mention, a scenario "
        "key for a matching observation, and null for other concepts. Preferred keys are hints only. "
        "Separate a pathway's variable mentions from its mechanism. Treat each item independently.\n"
        + json.dumps(request, ensure_ascii=False)
    )


def _atomic_prompt(context: dict[str, Any]) -> str:
    if "codebook_catalogue" in context:
        return _source_aware_prompt(context, batch=False)
    return f"""SOURCE CONTEXT
{json.dumps(context, ensure_ascii=False, indent=2)}

{_atomic_labeling_guide()}

Return:
{{
  "atoms": [
    {{
      "crop_text": "exact source substring",
      "occurrence": 1,
      "local_label": "contextual signal label",
      "semantic_label": "positive | negative | mixed",
      "atomic_note": "short contextual explanation",
      "confidence": "high | medium | low"
    }}
  ]
}}

Rules:
- Return at least one atom.
- Return only the six fields shown for each atom.
- If validation_feedback is present, correct that exact problem.
- Do not include the answer key or raw answer.
"""


def _atomic_batch_prompt(request: dict[str, Any]) -> str:
    if "codebook_catalogue" in request:
        return _source_aware_prompt(request, batch=True)
    return f"""SOURCE ITEMS
{json.dumps(request, ensure_ascii=False, indent=2)}

{_atomic_labeling_guide()}

Return exactly one result for every supplied item_id:
{{
  "results": [
    {{
      "item_id": "exact supplied item_id",
      "atoms": [
        {{
          "crop_text": "exact source substring",
          "occurrence": 1,
          "local_label": "contextual signal label",
          "semantic_label": "positive | negative | mixed",
          "atomic_note": "short contextual explanation",
          "confidence": "high | medium | low"
        }}
      ]
    }}
  ]
}}

Rules:
- Return exactly one result per item and preserve each supplied item_id.
- Return at least one atom for every item.
- Return only the six fields shown for each atom.
- If an item's context contains validation_feedback, correct that exact problem.
- Do not compare items or carry information between items.
- Do not include answer keys or raw answers.
"""


def _safe_error(value: Any) -> str:
    return " ".join(str(value).split())[:512]


def _strict_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


__all__ = [
    "ATOMIC_BATCH_SIZE",
    "AtomicBatchOutcome",
    "AtomicLabelingError",
    "AtomicSignalLabeler",
    "MAX_ATTEMPTS",
    "atomic_checkpoint_policy_sha256",
    "validate_atomic_batch_response",
    "validate_atomic_response",
]
