"""Single-path start and continuation runner for durable Reflection work."""

from __future__ import annotations

import errno
import sqlite3

from typing import Any, Callable, Mapping

from reflection_engine.Reflection_engine_main.reflection_execution_store import (
    EXECUTION_PHASE_ORDER,
    ReflectionExecutionProgressError,
    ReflectionExecutionCheckpointSession,
    ReflectionExecutionCorrupt,
    ReflectionExecutionError,
    ReflectionExecutionIncompatible,
    ReflectionExecutionRecord,
    ReflectionExecutionStore,
)
from reflection_engine.Reflection_engine_main.reflection_failure import (
    ReflectionFailure,
    ReflectionFailureError,
    failure_ui_copy,
)
from reflection_engine.Reflection_engine_main.reflection_execution_control import (
    ReflectionCancellationRequested,
    ReflectionWorkerRuntimeError,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import (
    run_reflection_measurement,
    validate_reflection_measurement,
)
from reflection_engine.Reflection_engine_main.reflection_run_store import (
    ReflectionMeasurementDraftRecord,
    ReflectionRunStore,
)
from reflection_engine.Reflection_engine_main.reflection_progress import (
    initial_snapshot,
    reduce_pipeline_event,
    resume_snapshot,
    terminal_snapshot,
    waiting_snapshot,
)


class ReflectionProgressEventError(ReflectionExecutionProgressError):
    """Raised when the measurement pipeline emits an unknown progress event."""


def _execution_progress_update(
    event: Mapping[str, Any],
) -> tuple[str, dict[str, int]]:
    """Translate one structured pipeline event into durable execution state."""

    phase = str(event.get("phase") or "")
    step = str(event.get("step") or "")
    durable_phase_by_event = {
        ("preparing", "validate"): "preparing",
        ("preparing", "agent_types"): "preparing",
        ("preparing", "observations"): "preparing",
        ("profiles", "decompose"): "decomposition",
        ("profiles", "consolidate"): "consolidation",
        ("profiles", "freeze"): "finalizing",
        ("profiles", "catalogues"): "finalizing",
        ("saving", "validate"): "finalizing",
        ("saving", "persist"): "publishing",
        ("terminal", "completed"): "publishing",
        ("terminal", "cancelled"): str(
            event.get("durable_phase") or "preparing"
        ),
        ("terminal", "interrupted"): str(
            event.get("durable_phase") or "preparing"
        ),
        ("terminal", "failed"): str(event.get("durable_phase") or "preparing"),
    }
    event_key = (phase, step)
    if event_key not in durable_phase_by_event:
        raise ReflectionProgressEventError(
            f"Unsupported Reflection progress event: {phase!r}/{step!r}."
        )
    durable_phase = durable_phase_by_event[event_key]
    if durable_phase not in {
        "preparing",
        "decomposition",
        "consolidation",
        "finalizing",
        "publishing",
    }:
        raise ReflectionProgressEventError(
            f"Unsupported durable Reflection phase: {durable_phase!r}."
        )

    count_prefix = {
        ("profiles", "decompose"): "decomposition",
        ("profiles", "consolidate"): "consolidation",
    }.get(event_key)
    if count_prefix is None:
        return durable_phase, {}
    try:
        completed = int(event.get("completed", 0) or 0)
        total = int(event.get("total", 0) or 0)
    except (TypeError, ValueError) as exc:
        raise ReflectionProgressEventError(
            "Reflection progress counts must be integers."
        ) from exc
    if completed < 0 or total < 0 or completed > total:
        raise ReflectionProgressEventError(
            "Reflection progress counts are outside their valid range."
        )
    return durable_phase, {
        f"{count_prefix}_completed": completed,
        f"{count_prefix}_total": total,
    }


def _failure_record_detail(failure: ReflectionFailure) -> str:
    fields = [failure.technical_detail]
    if failure.agent_type_id:
        fields.append(f"agent_type_id={failure.agent_type_id}")
    if failure.bundle_id:
        fields.append(f"bundle_id={failure.bundle_id}")
    fields.append(f"provider_calls={failure.actual_provider_calls}")
    return ";".join(field for field in fields if field)


class ReflectionExecutionRunner:
    """Execute new and resumed measurements through one durable boundary."""

    def __init__(
        self,
        *,
        execution_store: ReflectionExecutionStore | None = None,
        run_store: ReflectionRunStore | None = None,
    ) -> None:
        self.execution_store = execution_store or ReflectionExecutionStore()
        self.run_store = run_store or ReflectionRunStore(
            self.execution_store.base_dir
        )

    def create(
        self,
        *,
        run_id: str,
        uploaded_file_name: str,
        uploaded_file_hash: str,
        source_uploaded_json: Mapping[str, Any],
        execution_json: Mapping[str, Any],
        llm_configuration: Mapping[str, Any],
        progress_context: Mapping[str, Any],
        progress_snapshot: Mapping[str, Any],
        reuse_compatible: bool = True,
    ) -> ReflectionExecutionRecord:
        return self.execution_store.start_or_get(
            run_id=run_id,
            uploaded_file_name=uploaded_file_name,
            uploaded_file_hash=uploaded_file_hash,
            source_uploaded_json=source_uploaded_json,
            execution_json=execution_json,
            llm_configuration=llm_configuration,
            progress_context=progress_context,
            progress_snapshot=progress_snapshot,
            reuse_compatible=reuse_compatible,
        )

    def execute(
        self,
        run_id: str,
        *,
        progress_callback: Callable[[dict[str, Any]], Any] | None = None,
        event_observer: Callable[
            [dict[str, Any], dict[str, Any], str, dict[str, int]], Any
        ]
        | None = None,
        cancellation_check: Callable[[], None] | None = None,
        begin_publication: Callable[[], Any] | None = None,
    ) -> ReflectionMeasurementDraftRecord:
        """Continue one execution, reusing every compatible checkpoint."""

        initial_record = self.execution_store.load(run_id)
        active_phase = initial_record.phase
        durable_counts = dict(initial_record.counts)
        progress_context = dict(initial_record.progress_context or {})
        progress_snapshot: dict[str, Any] = dict(
            initial_record.progress_snapshot or initial_snapshot(progress_context)
        )
        if progress_snapshot.get("state") in {
            "waiting",
            "error",
            "cancelled",
            "success",
        }:
            progress_snapshot = resume_snapshot(
                progress_snapshot,
                durable_phase=initial_record.phase,
            )

        def check_cancel() -> None:
            if cancellation_check is not None:
                cancellation_check()

        def emit_progress(
            event: Mapping[str, Any],
            *,
            persist: bool = True,
            check_cancellation: bool = True,
        ) -> Mapping[str, Any] | None:
            nonlocal active_phase, progress_snapshot, durable_counts
            event_phase, event_counts = _execution_progress_update(event)
            counts = dict(durable_counts)
            for key, value in event_counts.items():
                previous = counts.get(key, 0)
                if key.endswith("_total") and previous and value and previous != value:
                    raise ReflectionProgressEventError("Established Reflection totals cannot change.")
                counts[key] = max(previous, value)
            active_phase = max((active_phase, event_phase), key=EXECUTION_PHASE_ORDER.index)
            durable_counts = counts
            event_value = dict(event)
            snapshot: dict[str, Any]
            if event_value.get("phase") == "terminal":
                step = str(event_value.get("step") or "")
                failure_code = str(event_value.get("failure_code") or "")
                if step == "completed":
                    realised = int(
                        event_value.get("realised_observation_count", 0) or 0
                    )
                    agent_types = int(
                        event_value.get("detected_agent_type_count", 0) or 0
                    )
                    snapshot = terminal_snapshot(
                        progress_snapshot,
                        state="success",
                        label="Analysis complete",
                        description=(
                            f"{realised} responses across {agent_types} agent types "
                            "were analysed and saved."
                        ),
                    )
                elif step == "cancelled":
                    snapshot = terminal_snapshot(
                        progress_snapshot,
                        state="cancelled",
                        label="Analysis cancelled",
                        description=(
                            "Committed analysis work was retained and can be continued."
                        ),
                    )
                elif bool(event_value.get("recoverable")):
                    label, description = failure_ui_copy(failure_code)
                    snapshot = waiting_snapshot(
                        resume_snapshot(
                            progress_snapshot,
                            durable_phase=str(
                                event_value.get("durable_phase") or active_phase
                            ),
                        ),
                        label=label,
                        description=description,
                    )
                else:
                    label, description = failure_ui_copy(failure_code)
                    snapshot = terminal_snapshot(
                        progress_snapshot,
                        state="error",
                        label=label,
                        description=description,
                    )
            else:
                snapshot = reduce_pipeline_event(
                    progress_snapshot,
                    progress_context,
                    event_value,
                )
            progress_snapshot = snapshot
            if progress_callback is not None:
                progress_callback(event_value)
            if persist:
                self.execution_store.update_progress(
                    run_id,
                    phase=active_phase,
                    progress_snapshot=snapshot,
                    counts=counts,
                )
            if event_observer is not None:
                try:
                    event_observer(
                        event_value,
                        dict(snapshot),
                        active_phase,
                        dict(counts),
                    )
                except ReflectionCancellationRequested:
                    raise
                except Exception as exc:
                    if not persist:
                        return snapshot
                    raise ReflectionWorkerRuntimeError(
                        "Reflection worker progress could not be persisted"
                    ) from exc
            if check_cancellation:
                check_cancel()
            return snapshot

        def terminal_progress(
            *,
            step: str,
            failure_code: str = "",
            recoverable: bool = False,
            measurement: Mapping[str, Any] | None = None,
        ) -> Mapping[str, Any] | None:
            counts = dict((measurement or {}).get("counts") or {})
            return emit_progress(
                {
                    "phase": "terminal",
                    "step": step,
                    "durable_phase": active_phase,
                    "failure_code": failure_code,
                    "recoverable": bool(recoverable),
                    "realised_observation_count": int(
                        counts.get("realised_observation_count", 0) or 0
                    ),
                    "detected_agent_type_count": int(
                        counts.get("detected_agent_type_count", 0) or 0
                    ),
                },
                persist=False,
                check_cancellation=False,
            )

        with self.execution_store.lease(run_id):
            try:
                check_cancel()
                loaded = self.execution_store.load_frozen_input(run_id)
                # The lease is authoritative: UI/attempt activity may have changed
                # since this runner was constructed. Replay does not reset progress.
                current = loaded["record"]
                active_phase = current.phase
                durable_counts = dict(current.counts)
                progress_snapshot = resume_snapshot(
                    current.progress_snapshot or initial_snapshot(current.progress_context),
                    durable_phase=active_phase,
                )
                frozen = loaded["frozen"]
                uploaded = loaded["uploaded"]
                checkpoint = ReflectionExecutionCheckpointSession(
                    self.execution_store,
                    run_id,
                    str(frozen["policy_sha256"]),
                )
                if loaded["upgrade_policy"]:
                    from .atomic_upgrade import upgraded_session
                    checkpoint = upgraded_session(checkpoint, loaded)
                measurement = checkpoint.load_final_measurement()
                if measurement is None:
                    if uploaded["execution_json"].get("schema_version") == "reflection_import.v1":
                        from reflection_engine.Reflection_engine_main.dataset_measurement import run_dataset_measurement
                        measure = lambda _source, **kwargs: run_dataset_measurement(
                            uploaded["execution_json"],
                            output_dir=current.run_dir / "dataset_measurement", **kwargs,
                        )
                    else:
                        measure = run_reflection_measurement
                    measurement = measure(
                        uploaded["source_uploaded_json"],
                        llm_configuration=frozen["llm_configuration"],
                        llm_options={
                            "_execution_checkpoint": checkpoint,
                            "_embedding_binding": frozen.get("embedding"),
                            "_approve_uncertain": initial_record.payload["failure_code"] == "embedding_uncertain",
                            "_embedding_renewal": current.payload["resume_count"] if initial_record.payload["failure_code"] == "embedding_budget" else 0,
                            "_embedding_ledger": checkpoint.work_dir / "embedding_requests.sqlite3",
                            "_require_full_reuse": bool(frozen.get("accepted_atomic_source", {}).get("complete_decision_count")),
                            "_atomic_resume_epoch": current.payload["resume_count"],
                            "_cancellation_check": check_cancel,
                            "hierarchical_checkpoint_callback": (
                                lambda _record: check_cancel()
                            ),
                        },
                        progress_callback=emit_progress,
                    )
                    check_cancel()
                    measurement = (
                        measurement if measurement.get("schema") == "reflection_measurement_dataset.v1"
                        else validate_reflection_measurement(measurement)
                    )
                    checkpoint.save_final_measurement(measurement)
                    emit_progress(
                        {
                            "phase": "saving",
                            "step": "validate",
                            "completed": 1,
                            "total": 1,
                            "detail": "Analysed responses checked",
                        }
                    )
                else:
                    check_cancel()
                    measurement = (
                        measurement if measurement.get("schema") == "reflection_measurement_dataset.v1"
                        else validate_reflection_measurement(measurement)
                    )
                    emit_progress(
                        {
                            "phase": "saving",
                            "step": "validate",
                            "completed": 1,
                            "total": 1,
                            "detail": "Analysed responses checked",
                        }
                    )

                check_cancel()
                if begin_publication is not None:
                    begin_publication()
                active_phase = "publishing"
                emit_progress({"phase": "saving", "step": "persist", "completed": 0,
                               "total": 1, "detail": "Saving the cohort setup"})
                draft = self.run_store.promote_measurement_execution(
                    run_id,
                    measurement=measurement,
                )
                emit_progress(
                    {
                        "phase": "saving",
                        "step": "persist",
                        "completed": 1,
                        "total": 1,
                        "detail": "Saving the cohort setup",
                    }
                )
                completed_snapshot = terminal_progress(
                    step="completed",
                    measurement=measurement,
                )
                self.execution_store.mark_completed(
                    run_id,
                    progress_snapshot=completed_snapshot,
                )
                return draft
            except ReflectionCancellationRequested:
                outcome_snapshot = terminal_progress(
                    step="cancelled",
                    failure_code="cancelled_by_user",
                    recoverable=True,
                )
                self.execution_store.mark_interrupted(
                    run_id,
                    error_code="cancelled_by_user",
                    detail="The user requested cancellation at a durable boundary.",
                    progress_snapshot=outcome_snapshot,
                )
                raise
            except ReflectionWorkerRuntimeError as error:
                outcome_snapshot = terminal_progress(
                    step="interrupted",
                    failure_code="worker_runtime_io_failed",
                    recoverable=True,
                )
                self.execution_store.mark_interrupted(
                    run_id,
                    error_code="worker_runtime_io_failed",
                    detail=type(error).__name__,
                    progress_snapshot=outcome_snapshot,
                )
                raise
            except ReflectionFailureError as error:
                failure = error.failure
                outcome_snapshot = terminal_progress(
                    step="interrupted" if failure.recoverable else "failed",
                    failure_code=failure.code,
                    recoverable=failure.recoverable,
                )
                if failure.recoverable:
                    self.execution_store.mark_interrupted(
                        run_id,
                        error_code=failure.code,
                        detail=_failure_record_detail(failure),
                        progress_snapshot=outcome_snapshot,
                    )
                else:
                    self.execution_store.mark_failed(
                        run_id,
                        error_code=failure.code,
                        detail=_failure_record_detail(failure),
                        recoverable=False,
                        progress_snapshot=outcome_snapshot,
                    )
                raise
            except ReflectionExecutionProgressError as error:
                outcome_snapshot = terminal_progress(
                    step="failed",
                    failure_code="progress_event_invalid",
                    recoverable=False,
                )
                self.execution_store.mark_failed(
                    run_id,
                    error_code="progress_event_invalid",
                    detail=type(error).__name__,
                    recoverable=False,
                    progress_snapshot=outcome_snapshot,
                )
                raise
            except ReflectionExecutionIncompatible as error:
                outcome_snapshot = terminal_progress(
                    step="failed",
                    failure_code="checkpoint_incompatible",
                    recoverable=False,
                )
                self.execution_store.mark_failed(
                    run_id,
                    error_code="checkpoint_incompatible",
                    detail=str(error),
                    recoverable=False,
                    progress_snapshot=outcome_snapshot,
                )
                raise
            except ReflectionExecutionCorrupt as error:
                outcome_snapshot = terminal_progress(
                    step="failed",
                    failure_code="checkpoint_corrupt",
                    recoverable=False,
                )
                self.execution_store.mark_failed(
                    run_id,
                    error_code="checkpoint_corrupt",
                    detail=str(error),
                    recoverable=False,
                    progress_snapshot=outcome_snapshot,
                )
                raise
            except Exception as error:
                storage_error = (
                    isinstance(error, OSError) and error.errno in {errno.ENOSPC, errno.EIO, errno.EROFS, getattr(errno, "EDQUOT", None)}
                ) or (
                    isinstance(error, sqlite3.OperationalError) and
                    (getattr(error, "sqlite_errorcode", 0) & 255) in {
                        sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_FULL,
                        sqlite3.SQLITE_READONLY, sqlite3.SQLITE_IOERR}
                )
                failure = ReflectionFailure(
                    code=(
                        "publication_failed"
                        if active_phase == "publishing"
                        else "worker_runtime_io_failed" if storage_error else "execution_error"
                    ),
                    phase=active_phase,
                    recoverable=active_phase == "publishing" or storage_error,
                    user_message=(
                        "Saving the completed Reflection analysis paused."
                        if active_phase == "publishing"
                        else "An internal execution error stopped analysis. Saved work has been retained."
                    ),
                    technical_detail=type(error).__name__,
                )
                outcome_snapshot = terminal_progress(
                    step="interrupted" if failure.recoverable else "failed",
                    failure_code=failure.code,
                    recoverable=failure.recoverable,
                )
                if failure.recoverable:
                    self.execution_store.mark_interrupted(
                        run_id,
                        error_code=failure.code,
                        detail=failure.technical_detail,
                        progress_snapshot=outcome_snapshot,
                    )
                else:
                    self.execution_store.mark_failed(
                        run_id,
                        error_code=failure.code,
                        detail=failure.technical_detail,
                        recoverable=False,
                        progress_snapshot=outcome_snapshot,
                    )
                raise ReflectionFailureError(failure) from error


__all__ = [
    "ReflectionProgressEventError",
    "ReflectionExecutionRunner",
]
