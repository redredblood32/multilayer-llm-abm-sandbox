"""Execute one Reflection measurement attempt behind durable worker controls."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

from reflection_engine.Reflection_engine_main.reflection_execution_control import (
    ReflectionCancellationRequested,
)
from reflection_engine.Reflection_engine_main.reflection_execution_runner import (
    ReflectionExecutionRunner,
)
from reflection_engine.Reflection_engine_main.reflection_execution_store import (
    ReflectionExecutionIncompatible,
    ReflectionExecutionStore,
    canonical_sha256,
)
from reflection_engine.Reflection_engine_main.reflection_failure import (
    ReflectionFailureError,
)
from reflection_engine.Reflection_engine_main.reflection_run_store import (
    ReflectionRunStore,
)

from .models import RESULT_SCHEMA
from .run_store import ReflectionAttemptStore, utc_now_iso


_SECRET = re.compile(
    r"(?i)(?:bearer\s+)[A-Za-z0-9._~+/=-]{8,}|\bsk-[A-Za-z0-9._-]{8,}\b"
)


def safe_error(error: BaseException) -> str:
    value = _SECRET.sub("[redacted]", str(error)).strip()
    return (value or type(error).__name__)[:500]


class ReflectionAttemptController:
    """Bind execution events and safe-boundary cancellation to an attempt store."""

    def __init__(self, store: ReflectionAttemptStore) -> None:
        self.store = store

    def check_cancel(self) -> None:
        state = self.store.read_state()
        if state.publication_closed:
            return
        if self.store.cancellation_requested() or state.cancellation_requested:
            raise ReflectionCancellationRequested("Reflection cancellation requested")

    def begin_publication(self) -> None:
        self.store.begin_publication()

    def observe(
        self,
        event: dict[str, Any],
        snapshot: dict[str, Any],
        phase: str,
        counts: dict[str, int],
    ) -> None:
        self.store.append_progress(
            event,
            progress_snapshot=snapshot,
            phase=phase,
            counts=counts,
        )


def run_reflection_attempt(store: ReflectionAttemptStore) -> None:
    """Run, publish, and terminally record one attempt."""

    state = store.read_state()
    payload = store.read_input(expected_fingerprint=state.input_fingerprint)
    execution_id = state.execution_id
    base_dir = Path(str(payload["base_dir"])).resolve()
    execution_store = ReflectionExecutionStore(base_dir)
    run_store = ReflectionRunStore(base_dir)
    runner = ReflectionExecutionRunner(
        execution_store=execution_store,
        run_store=run_store,
    )
    controller = ReflectionAttemptController(store)
    try:
        loaded = execution_store.load_frozen_input(execution_id)
        frozen = loaded["frozen"]
        frozen_checks = {
            "source_json_sha256": str(frozen["source_json_sha256"]),
            "execution_json_sha256": str(frozen["execution_json_sha256"]),
            "llm_configuration_sha256": str(frozen["llm_configuration_sha256"]),
            "policy_sha256": str(frozen["policy_sha256"]),
            "frozen_input_sha256": canonical_sha256(frozen),
        }
        if "effective_policy_sha256" in payload or loaded["upgrade_policy"]:
            frozen_checks["effective_policy_sha256"] = loaded["upgrade_policy"] or frozen["policy_sha256"]
        run_dir_matches = Path(str(payload.get("execution_run_dir") or "")).resolve() == (
            execution_store.run_dir(execution_id).resolve()
        )
        if not run_dir_matches or any(
            str(payload.get(key) or "") != value
            for key, value in frozen_checks.items()
        ):
            raise ReflectionExecutionIncompatible(
                "Detached Reflection input no longer matches its frozen execution."
            )
        draft = runner.execute(
            execution_id,
            event_observer=controller.observe,
            cancellation_check=controller.check_cancel,
            begin_publication=controller.begin_publication,
        )
        draft_path = base_dir / f"run_{execution_id}" / f"run_{execution_id}_draft.json"
        result_reference = {
            "draft_path": str(draft_path),
            "measurement_sha256": str(
                draft.measurement.get("measurement_sha256") or ""
            ),
            "draft_revision": int(draft.revision),
        }
        store.write_result(
            {
                "schema_version": RESULT_SCHEMA,
                **state.handle.to_dict(),
                "status": "completed",
                "result_reference": result_reference,
                "error": None,
                "finished_at": utc_now_iso(),
            }
        )
        store.finish(
            status="completed",
            phase="published",
            result_reference=result_reference,
            progress_snapshot=execution_store.load(execution_id).progress_snapshot,
        )
        # Derived dashboard work must never change the completed analysis state.
        try:
            from reflection_engine.emergence_mock.dashboard.prepared.backfill import published
            published(base_dir, execution=execution_id)
        except Exception:
            import logging
            logging.getLogger(__name__).warning("Dashboard preparation deferred until the next visit.")

    except ReflectionCancellationRequested as error:
        error_value = {
            "code": "cancelled_by_user",
            "message": safe_error(error),
            "recoverable": True,
        }
        store.write_result(
            {
                "schema_version": RESULT_SCHEMA,
                **state.handle.to_dict(),
                "status": "cancelled",
                "result_reference": None,
                "error": error_value,
                "finished_at": utc_now_iso(),
            }
        )
        execution = execution_store.load(execution_id)
        store.finish(
            status="cancelled",
            phase="cancelled",
            error=error_value,
            progress_snapshot=execution.progress_snapshot,
        )
    except BaseException as error:
        try:
            execution = execution_store.load(execution_id)
            recoverable = bool(execution.recoverable)
            code = str(execution.payload.get("failure_code") or "worker_failed")
            snapshot = execution.progress_snapshot
        except Exception:
            recoverable = True
            code = "worker_failed"
            snapshot = store.read_state().progress_snapshot
        if isinstance(error, ReflectionFailureError):
            recoverable = bool(error.failure.recoverable)
            code = str(error.failure.code)
        elif isinstance(error, ReflectionExecutionIncompatible):
            recoverable = False
            code = "checkpoint_incompatible"
            try:
                execution_store.mark_failed(
                    execution_id,
                    error_code=code,
                    detail=str(error),
                    recoverable=False,
                    progress_snapshot=snapshot,
                )
            except Exception:
                pass
        error_value = {
            "code": code,
            "message": safe_error(error),
            "recoverable": recoverable,
        }
        store.write_result(
            {
                "schema_version": RESULT_SCHEMA,
                **state.handle.to_dict(),
                "status": "failed",
                "result_reference": None,
                "error": error_value,
                "finished_at": utc_now_iso(),
            }
        )
        store.finish(
            status="failed",
            phase="failed",
            error=error_value,
            progress_snapshot=snapshot,
        )


__all__ = [
    "ReflectionAttemptController",
    "run_reflection_attempt",
    "safe_error",
]
