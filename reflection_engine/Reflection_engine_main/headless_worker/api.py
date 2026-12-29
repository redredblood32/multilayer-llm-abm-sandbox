"""Launch, inspect, cancel, continue, and reconcile Reflection attempts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

import psutil

from reflection_engine.Reflection_engine_main.reflection_execution_runner import (
    ReflectionExecutionRunner,
)
from reflection_engine.Reflection_engine_main.reflection_execution_store import (
    ReflectionExecutionBusy,
    ReflectionExecutionError,
    ReflectionExecutionIncompatible,
    ReflectionExecutionStore,
    canonical_sha256,
)
from reflection_engine.Reflection_engine_main.reflection_run_store import (
    ReflectionRunStore,
)

from shared_json_io import platform_io

from .models import (
    INPUT_SCHEMA,
    RESULT_SCHEMA,
    CancelResult,
    ReflectionAttemptHandle,
    ReflectionAttemptView,
    ReflectionWorkerIdentity,
    ReflectionWorkerState,
)
from .process_manager import (
    current_host_boot_time,
    launch_reflection_worker,
    reflection_worker_liveness,
)
from .run_store import (
    ReflectionAttemptStore,
    ReflectionWorkerRegistry,
    ReflectionWorkerStoreError,
    utc_now_iso,
)
from .runner import safe_error
from ..reflection_continuation import assess_continuation


STARTUP_GRACE_SECONDS = 30.0
HEARTBEAT_STALE_SECONDS = 10.0


def _age_seconds(timestamp: str | None) -> float | None:
    if not timestamp:
        return None
    try:
        value = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - value).total_seconds())
    except (TypeError, ValueError):
        return None


class ReflectionHeadlessAPI:
    """The only detached Reflection execution interface exposed to the UI."""

    def __init__(
        self,
        *,
        base_dir: str | Path | None = None,
        repo_root: str | Path | None = None,
    ) -> None:
        self.run_store = ReflectionRunStore(base_dir)
        self.base_dir = self.run_store.base_dir.resolve()
        self.execution_store = ReflectionExecutionStore(self.base_dir)
        self.execution_runner = ReflectionExecutionRunner(
            execution_store=self.execution_store,
            run_store=self.run_store,
        )
        self.registry = ReflectionWorkerRegistry(self.base_dir)
        self.repo_root = Path(repo_root or Path(__file__).resolve().parents[3]).resolve()

    def start(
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
        accepted_atomic_source_execution_id: str | None = None,
        reuse_compatible: bool = True,
    ) -> ReflectionAttemptHandle:
        with self.registry.control_lock():
            active = self._reconcile_active_unlocked()
            if active is not None:
                if active.execution_id == run_id:
                    if accepted_atomic_source_execution_id is not None:
                        loaded=self._verify_requested_reuse(run_id,accepted_atomic_source_execution_id)
                        self._verify_reuse_inputs(loaded,source_uploaded_json,execution_json,llm_configuration)
                    return active
                raise ReflectionExecutionBusy(
                    "Another Reflection analysis is already running."
                )
            if self.execution_store.active_run_id() is not None:
                raise ReflectionExecutionBusy(
                    "Another Reflection analysis is already running."
                )
            if accepted_atomic_source_execution_id is not None:
                from ..accepted_atomic_reuse import lineage_guard
                with lineage_guard(self.base_dir):
                    return self._start_derived_unlocked(
                        run_id=run_id, donor_id=accepted_atomic_source_execution_id,
                        uploaded_file_name=uploaded_file_name,uploaded_file_hash=uploaded_file_hash,
                        source_uploaded_json=source_uploaded_json,execution_json=execution_json,
                        llm_configuration=llm_configuration,progress_context=progress_context,
                        progress_snapshot=progress_snapshot)
            record = self.execution_runner.create(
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
            assessment = assess_continuation(record)
            if (not assessment.allowed or assessment.action == "rebuild") and record.status != "running":
                raise ReflectionExecutionIncompatible(assessment.message)
            latest = self.registry.latest_attempt(record.run_id)
            if latest is not None:
                latest_state = self.registry.attempt_store(
                    latest.execution_id, latest.attempt_id
                ).read_state()
                if not latest_state.is_terminal:
                    self.registry.write_active_unlocked(latest)
                    return latest
            return self._create_and_launch_unlocked(
                record.run_id,
                resumes_attempt_id=latest.attempt_id if latest else None,
            )

    def start_from_import(
        self, *, run_id: str, dataset_ref: Mapping[str, Any],
        llm_configuration: Mapping[str, Any],
        progress_context: Mapping[str, Any], progress_snapshot: Mapping[str, Any],
        accepted_atomic_source_execution_id: str | None = None,
        reuse_compatible: bool = True,
    ) -> ReflectionAttemptHandle:
        from reflection_engine.Reflection_engine_main.imported_dataset import ImportedDatasetRef, open_dataset
        ref = ImportedDatasetRef.from_dict(dict(dataset_ref))
        with open_dataset(ref):
            pass
        frozen_ref = ref.to_dict()
        return self.start(
            run_id=run_id, uploaded_file_name=ref.source_filename,
            uploaded_file_hash=ref.raw_sha256,
            source_uploaded_json=frozen_ref, execution_json=frozen_ref,
            llm_configuration=llm_configuration,
            progress_context=progress_context, progress_snapshot=progress_snapshot,
            accepted_atomic_source_execution_id=accepted_atomic_source_execution_id,
            reuse_compatible=reuse_compatible,
        )

    def _verify_requested_reuse(self,run_id,donor_id):
        loaded=self.execution_store.load_frozen_input(run_id)
        marker=loaded["frozen"].get("accepted_atomic_source") or {}
        if marker.get("donor_execution_id")!=donor_id:
            raise ReflectionExecutionIncompatible("This execution has a different accepted atomic source")
        return loaded

    def _verify_reuse_inputs(self,loaded,source,execution,configuration):
        from ..llm.llm_model_capabilities_reflection import validate_reflection_llm_configuration
        expected={"source_json_sha256":canonical_sha256(dict(source)),
                  "execution_json_sha256":canonical_sha256(dict(execution)),
                  "llm_configuration_sha256":canonical_sha256(validate_reflection_llm_configuration(dict(configuration)))}
        if any(loaded['frozen'].get(k)!=v for k,v in expected.items()):
            raise ReflectionExecutionIncompatible("Derived execution inputs differ")

    def _start_derived_unlocked(self,*,run_id,donor_id,uploaded_file_name,uploaded_file_hash,
                                source_uploaded_json,execution_json,llm_configuration,
                                progress_context,progress_snapshot, recovery_token=None):
        from ..accepted_atomic_reuse import prepare_reuse,MARKER
        if run_id==donor_id:
            raise ReflectionExecutionIncompatible("A derived execution must have a new execution identity")
        if self.execution_store.run_dir(run_id).exists():
            loaded=self._verify_requested_reuse(run_id,donor_id)
            self._verify_reuse_inputs(loaded,source_uploaded_json,execution_json,llm_configuration)
            assessment=assess_continuation(loaded['record'])
            if not assessment.allowed:raise ReflectionExecutionIncompatible(assessment.message)
        else:
            # The registry serializes launchers; the execution lock also excludes
            # legacy page workers while the terminal donor is inspected/copied.
            self.base_dir.mkdir(parents=True,exist_ok=True)
            with self.execution_store.lock_path.open('a+') as ownership:
                try:platform_io.lock(ownership, wait=False)
                except BlockingIOError as error:
                    raise ReflectionExecutionBusy("A Reflection worker still owns execution work") from error
                try:
                    attempt_root=self.registry.attempt_dir(donor_id,"placeholder").parent
                    if attempt_root.exists():
                        for path in attempt_root.iterdir():
                            if not path.is_dir():continue
                            try:state=ReflectionAttemptStore(path).read_state()
                            except (OSError,ValueError,ReflectionWorkerStoreError) as error:
                                raise ReflectionExecutionIncompatible("Accepted atomic donor ownership cannot be verified") from error
                            if not state.is_terminal:
                                raise ReflectionExecutionBusy("Accepted atomic donor attempt is not terminal")
                    with prepare_reuse(self.execution_store,donor_id,source_uploaded_json,execution_json,llm_configuration,
                                       complete=recovery_token is not None) as (marker,manifest):
                        if recovery_token is not None:
                            from ..embedding_recovery import approval, check_access
                            current = self.execution_store.load(donor_id)
                            if approval(current, marker) != recovery_token:
                                raise ReflectionExecutionIncompatible("Saved evidence changed. Refresh the analysis.")
                            check_access()
                            marker["recovery_approval"] = recovery_token
                        context={**dict(progress_context),MARKER:marker}
                        self.execution_store.start(run_id=run_id,uploaded_file_name=uploaded_file_name,
                            uploaded_file_hash=uploaded_file_hash,source_uploaded_json=source_uploaded_json,
                            execution_json=execution_json,llm_configuration=llm_configuration,
                            progress_context=context,progress_snapshot=progress_snapshot,
                            accepted_atomic_manifest=manifest)
                        self.execution_store.load_frozen_input(run_id)
                finally:platform_io.unlock(ownership)
        previous=self.registry.latest_attempt(run_id)
        return self._create_and_launch_unlocked(run_id,resumes_attempt_id=previous.attempt_id if previous else None)

    def continue_execution(self, execution_id: str, *, expected_sequence: int | None = None, recovery_token: str | None = None) -> ReflectionAttemptHandle:
        with self.registry.control_lock():
            active = self._reconcile_active_unlocked()
            if recovery_token is not None:
                from ..embedding_recovery import child_id
                target = child_id(self.execution_store.load(execution_id))
                if self.execution_store.run_dir(target).exists():
                    linked = self._verify_requested_reuse(target, execution_id)
                    if linked["frozen"]["accepted_atomic_source"].get("recovery_approval") != recovery_token:
                        raise ReflectionExecutionIncompatible("Recovery approval changed.")
                    previous = self.registry.latest_attempt(target)
                    if previous is not None:
                        return previous
                    raise ReflectionExecutionIncompatible("Continue from the saved recovery.")
            if active is not None:
                if active.execution_id == execution_id:
                    return active
                raise ReflectionExecutionBusy(
                    "Another Reflection analysis is already running."
                )
            if self.execution_store.active_run_id() is not None:
                raise ReflectionExecutionBusy(
                    "Another Reflection analysis is already running."
                )
            loaded = self.execution_store.load_frozen_input(execution_id)
            record = loaded["record"]
            if expected_sequence is not None and record.payload["checkpoint_sequence"] != expected_sequence:
                raise ReflectionExecutionIncompatible("Saved progress has changed. Refresh the analysis card.")
            assessment = assess_continuation(record)
            if not assessment.allowed:
                raise ReflectionExecutionIncompatible(assessment.message)
            if assessment.action == "rebuild":
                from ..embedding_recovery import child_id, check_access
                from ..accepted_atomic_reuse import lineage_guard
                from ..reflection_progress import initial_snapshot
                if not recovery_token or expected_sequence is None:
                    raise ReflectionExecutionIncompatible("Review the recovery before continuing.")
                check_access()
                target = child_id(record)
                context = {**record.progress_context, "run_id": target}
                with lineage_guard(self.base_dir):
                    return self._start_derived_unlocked(
                        run_id=target, donor_id=execution_id, recovery_token=recovery_token,
                        uploaded_file_name=record.uploaded_file_name, uploaded_file_hash=record.uploaded_file_hash,
                        source_uploaded_json=loaded["uploaded"]["source_uploaded_json"],
                        execution_json=loaded["uploaded"]["execution_json"],
                        llm_configuration=loaded["frozen"]["llm_configuration"],
                        progress_context=context, progress_snapshot=initial_snapshot(context))
            if recovery_token is not None:
                raise ReflectionExecutionIncompatible("Refresh the saved analysis.")
            previous = self.registry.latest_attempt(execution_id)
            return self._create_and_launch_unlocked(
                execution_id,
                resumes_attempt_id=previous.attempt_id if previous else None,
            )

    def latest_attempt(self, execution_id: str) -> ReflectionAttemptHandle | None:
        return self.registry.latest_attempt(execution_id)

    def read_active(self) -> ReflectionAttemptHandle | None:
        with self.registry.control_lock():
            return self._reconcile_active_unlocked()

    def read_attempt(
        self,
        execution_id: str,
        attempt_id: str,
        *,
        after_sequence: int = 0,
        include_events: bool = True,
    ) -> ReflectionAttemptView:
        store = self.registry.attempt_store(execution_id, attempt_id)
        self._reconcile_store(store)
        state = store.read_state()
        if state.is_terminal:
            with self.registry.control_lock():
                self.registry.clear_active_unlocked(state.handle)
        heartbeat_at: str | None = None
        try:
            heartbeat = store.read_heartbeat()
            if heartbeat is not None:
                heartbeat_at = str(heartbeat.get("heartbeat_at") or "") or None
        except (OSError, ValueError, ReflectionWorkerStoreError):
            heartbeat_at = None

        if state.is_terminal:
            health = "terminal"
            reason = state.status
        elif state.worker_identity is None:
            health = "starting"
            reason = "worker_identity_pending"
        else:
            liveness = reflection_worker_liveness(
                state.worker_identity,
                run_dir=store.run_dir,
            )
            if liveness.status == "alive":
                heartbeat_age = _age_seconds(
                    heartbeat_at or state.started_at or state.created_at
                )
                stale = (
                    heartbeat_age is not None
                    and heartbeat_age > HEARTBEAT_STALE_SECONDS
                )
                health = "stale" if stale else "healthy"
                reason = "heartbeat_stale" if stale else "verified"
            elif liveness.status == "unknown":
                health = "unknown"
                reason = liveness.reason
            else:
                health = "dead"
                reason = liveness.reason
        return ReflectionAttemptView(
            handle=state.handle,
            state=state,
            progress_events=tuple(
                store.read_progress(after_sequence=max(0, int(after_sequence)))
            ) if include_events else (),
            heartbeat_at=heartbeat_at,
            health=health,
            health_reason=reason,
        )

    def request_cancel(self, execution_id: str, attempt_id: str) -> CancelResult:
        store = self.registry.attempt_store(execution_id, attempt_id)
        accepted, reason, _state = store.request_cancel()
        return CancelResult(accepted=accepted, reason=reason)

    def _create_and_launch_unlocked(
        self,
        execution_id: str,
        *,
        resumes_attempt_id: str | None,
    ) -> ReflectionAttemptHandle:
        from ..accepted_atomic_reuse import assert_unreferenced
        loaded = self.execution_store.load_frozen_input(execution_id)
        if not loaded["upgrade_policy"]:
            assert_unreferenced(self.base_dir, execution_id)
        frozen = loaded["frozen"]
        record = loaded["record"]
        attempt_id = f"reflection_attempt_{uuid4().hex}"
        worker_instance_id = str(uuid4())
        handle = ReflectionAttemptHandle(
            execution_id=execution_id,
            attempt_id=attempt_id,
            worker_instance_id=worker_instance_id,
        )
        store = self.registry.attempt_store(execution_id, attempt_id)
        created_at = utc_now_iso()
        input_payload = {
            "schema_version": INPUT_SCHEMA,
            **handle.to_dict(),
            "base_dir": str(self.base_dir),
            "repo_root": str(self.repo_root),
            "execution_run_dir": str(self.execution_store.run_dir(execution_id)),
            "source_json_sha256": str(frozen["source_json_sha256"]),
            "execution_json_sha256": str(frozen["execution_json_sha256"]),
            "llm_configuration_sha256": str(frozen["llm_configuration_sha256"]),
            "policy_sha256": str(frozen["policy_sha256"]),
            "frozen_input_sha256": canonical_sha256(frozen),
            "effective_policy_sha256": loaded["upgrade_policy"] or frozen["policy_sha256"],
            "resumes_attempt_id": resumes_attempt_id,
            "created_at": created_at,
        }
        input_fingerprint = store.create_input(input_payload)
        store.create_state(
            ReflectionWorkerState(
                execution_id=execution_id,
                attempt_id=attempt_id,
                worker_instance_id=worker_instance_id,
                input_fingerprint=input_fingerprint,
                revision=0,
                committed_sequence=0,
                status="queued",
                phase="launching",
                created_at=created_at,
                updated_at=created_at,
                progress_snapshot=dict(record.progress_snapshot),
                counts=dict(record.counts),
                resumes_attempt_id=resumes_attempt_id,
            )
        )
        self.registry.write_active_unlocked(handle)
        try:
            process = launch_reflection_worker(
                run_dir=store.run_dir,
                repo_root=self.repo_root,
                log_path=store.worker_log_path,
            )
        except Exception as error:
            error_value = {
                "code": "launch_failed",
                "message": safe_error(error),
                "recoverable": True,
            }
            store.write_result(
                {
                    "schema_version": RESULT_SCHEMA,
                    **handle.to_dict(),
                    "status": "failed",
                    "result_reference": None,
                    "error": error_value,
                    "finished_at": utc_now_iso(),
                }
            )
            store.finish(status="failed", phase="launch_failed", error=error_value)
            self.execution_store.mark_interrupted(
                execution_id,
                error_code="launch_failed",
                detail=type(error).__name__,
            )
            self.registry.clear_active_unlocked(handle)
            return handle
        try:
            process_info = psutil.Process(process.pid)
            identity = ReflectionWorkerIdentity(
                execution_id=execution_id,
                attempt_id=attempt_id,
                worker_instance_id=worker_instance_id,
                pid=process.pid,
                process_create_time=float(process_info.create_time()),
                host_boot_time=current_host_boot_time(),
            )
            store.attach_worker_identity(identity)
        except Exception:
            # The worker self-registers the same identity. A parent-side psutil
            # race is not evidence that the detached launch failed.
            pass
        return handle

    def _reconcile_active_unlocked(self) -> ReflectionAttemptHandle | None:
        active = self.registry.read_active_unlocked()
        if active is None:
            if self.registry.active_path.exists():
                raise ReflectionExecutionBusy(
                    "The active Reflection worker state is unavailable; refusing a parallel launch."
                )
            return None
        store = self.registry.attempt_store(active.execution_id, active.attempt_id)
        try:
            self._reconcile_store(store)
            state = store.read_state()
        except (OSError, ValueError, ReflectionWorkerStoreError):
            return active
        if state.is_terminal:
            self.registry.clear_active_unlocked(active)
            return None
        return active

    def _reconcile_store(self, store: ReflectionAttemptStore) -> None:
        state = store.read_state()
        if state.is_terminal:
            return
        if state.worker_identity is None:
            if (_age_seconds(state.created_at) or 0.0) <= STARTUP_GRACE_SECONDS:
                return
            reason = "worker_identity_missing"
        else:
            first = reflection_worker_liveness(
                state.worker_identity,
                run_dir=store.run_dir,
            )
            if first.status != "dead":
                return
            reason = first.reason

        with store.finalize_lock():
            state = store.read_state()
            if state.is_terminal:
                return
            if state.worker_identity is not None:
                second = reflection_worker_liveness(
                    state.worker_identity,
                    run_dir=store.run_dir,
                )
                if second.status != "dead":
                    return
                reason = second.reason
            self._adopt_or_fail_dead_attempt(store, state, reason=reason)

    def _adopt_or_fail_dead_attempt(
        self,
        store: ReflectionAttemptStore,
        state: ReflectionWorkerState,
        *,
        reason: str,
    ) -> None:
        execution_id = state.execution_id
        try:
            draft = self.run_store.load_measurement_draft(execution_id)
        except Exception:
            draft = None
        if draft is not None:
            repaired = self.run_store.promote_measurement_execution(
                execution_id,
                measurement=draft.measurement,
            )
            result_reference = {
                "draft_path": str(
                    self.base_dir
                    / f"run_{execution_id}"
                    / f"run_{execution_id}_draft.json"
                ),
                "measurement_sha256": str(
                    repaired.measurement.get("measurement_sha256") or ""
                ),
                "draft_revision": int(repaired.revision),
            }
            execution = self.execution_store.load(execution_id)
            if execution.status != "completed":
                self.execution_store.mark_completed(
                    execution_id,
                    progress_snapshot=execution.progress_snapshot,
                )
            store.write_result(
                {
                    "schema_version": RESULT_SCHEMA,
                    **state.handle.to_dict(),
                    "status": "completed",
                    "result_reference": result_reference,
                    "error": None,
                    "finished_at": utc_now_iso(),
                    "adopted_after_worker_exit": True,
                }
            )
            store.finish(
                status="completed",
                phase="published",
                result_reference=result_reference,
                progress_snapshot=self.execution_store.load(
                    execution_id
                ).progress_snapshot,
            )
            return

        final_measurement = self.execution_store.checkpoint_session(
            execution_id
        ).load_final_measurement()
        code = "publication_failed" if final_measurement is not None else "worker_process_exited"
        error_value = {
            "code": code,
            "message": reason,
            "recoverable": True,
        }
        try:
            execution = self.execution_store.load(execution_id)
            self.execution_store.mark_interrupted(
                execution_id,
                error_code=code,
                detail=reason,
                progress_snapshot=execution.progress_snapshot,
            )
        except ReflectionExecutionError:
            pass
        store.write_result(
            {
                "schema_version": RESULT_SCHEMA,
                **state.handle.to_dict(),
                "status": "failed",
                "result_reference": None,
                "error": error_value,
                "finished_at": utc_now_iso(),
                "reconciled_after_worker_exit": True,
            }
        )
        store.finish(
            status="failed",
            phase="failed",
            error=error_value,
        )


__all__ = [
    "HEARTBEAT_STALE_SECONDS",
    "STARTUP_GRACE_SECONDS",
    "ReflectionHeadlessAPI",
]
