"""Pathway-only worker loop over the established durable phase machine."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from pre_simulation.pathway_builder.checkpoints.models import ProjectStatus
from pre_simulation.pathway_builder.checkpoints.runtime import (
    MemoryPathwayRunRepository,
)
from pre_simulation.pathway_builder.orchestration.execution_runtime import (
    PathwayExecutionContext,
    advance_pathway_order_controller,
    apply_pathway_order_resume_llm_overrides,
    confirm_pathway_order_classifier_workload,
    interrupt_pathway_order_controller,
    pathway_order_execution_contract,
    publish_pathway_order_batch,
    restore_pathway_order_controller,
    start_pathway_order_controller,
)
from pre_simulation.pathway_builder.orchestration.pathway_order_scheduler import (
    PathwayOrderBatchStore,
    PathwayOrderError,
    aggregate_pathway_order_batch,
    batch_canonical_ready,
    batch_is_terminal,
    cancel_pathway_order_batch,
    complete_current_order,
    current_order_runtime,
    fail_current_order,
    mark_current_order_running,
    pause_current_order,
)
from pre_simulation.shared.project_manager import PreSimulationProjectStore
from pre_simulation.shared.project_manager.pathway_adapter import (
    UnifiedPathwayProjectStore,
)

from .run_store import PathwayRunStore


_SECRET_VALUE = re.compile(
    r"(?i)\bbearer\s+\S+|\bsk-[A-Za-z0-9_-]{8,}\b|"
    r"(?:api[_ -]?key|authorization|secret|password)\s*[:=]\s*\S+"
)


class ControlledPathwayWorkerShutdown(RuntimeError):
    """Raised when the detached process receives a shutdown signal."""


@dataclass(frozen=True, slots=True)
class PathwayRunnerOutcome:
    status: str
    phase: str
    publication_fingerprint: str | None = None
    resumable: bool = False


def safe_error(error: Any) -> str:
    text = " ".join(str(error or "Unknown Pathway worker failure").split())
    return _SECRET_VALUE.sub("[credential redacted]", text)[:2000]


def _order_summaries(batch: Mapping[str, Any]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    current_index = int(batch.get("current_order_index", 0) or 0)
    for index, runtime in enumerate(batch.get("orders") or []):
        order = dict(runtime.get("order") or {})
        summaries.append(
            {
                "order_index": index,
                "order_id": order.get("order_id"),
                "agent_type": order.get("agent_type"),
                "requested_count": int(order.get("agent_count", 0) or 0),
                "produced_count": int(runtime.get("produced_count", 0) or 0),
                "child_run_id": runtime.get("child_run_id"),
                "status": runtime.get("status"),
                "active": index == current_index and not batch_is_terminal(batch),
                "error": copy.deepcopy(runtime.get("error")),
            }
        )
    return summaries


def _active_order_id(batch: Mapping[str, Any]) -> str | None:
    runtime = current_order_runtime(batch)
    if runtime is None:
        return None
    value = (runtime.get("order") or {}).get("order_id")
    return str(value) if value else None


def _confirmation_id(
    *, attempt_id: str, child_run_id: str, workload: Mapping[str, Any]
) -> str:
    body = json.dumps(
        {
            "attempt_id": attempt_id,
            "child_run_id": child_run_id,
            "workload": dict(workload),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return f"classifier-{hashlib.sha256(body.encode('utf-8')).hexdigest()[:24]}"


def _activation_confirmation_id(
    *, attempt_id: str, batch_id: str, manifest_fingerprint: str
) -> str:
    body = json.dumps(
        {
            "attempt_id": attempt_id,
            "batch_id": batch_id,
            "manifest_fingerprint": manifest_fingerprint,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return f"activation-{hashlib.sha256(body.encode('utf-8')).hexdigest()[:24]}"


def _child_rows(
    repository: MemoryPathwayRunRepository,
    *,
    project_id: str,
    child_run_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    paths = repository.store.run_paths(project_id, child_run_id)
    rows = pd.read_csv(paths.pathways_csv).where(pd.notna, None).to_dict(
        orient="records"
    )
    normalized = pd.read_csv(paths.simulation_ready_csv).where(
        pd.notna, None
    ).to_dict(orient="records")
    return (rows, normalized)


def _domain_checkpoint_resumable(
    repository: MemoryPathwayRunRepository,
    project_id: str,
    *,
    batch_id: str | None = None,
    order_id: str | None = None,
    child_run_id: str | None = None,
) -> bool:
    try:
        restored = repository.restore(project_id)
    except (OSError, TypeError, ValueError, RuntimeError):
        return False
    if restored.checkpoint.status not in {
        ProjectStatus.RUNNING.value,
        ProjectStatus.INTERRUPTED.value,
        ProjectStatus.FAILED.value,
    } or restored.checkpoint.phase == "complete":
        return False
    controller = dict(restored.state.get("controller") or {})
    return (
        (batch_id is None or controller.get("pathway_batch_run_id") == batch_id)
        and (order_id is None or controller.get("pathway_order_id") == order_id)
        and (child_run_id is None or restored.checkpoint.run_id == child_run_id)
    )


def _terminal_result(
    *,
    run_store: PathwayRunStore,
    batch: dict[str, Any],
    status: str,
    paths: Mapping[str, Any] | None = None,
    publication: Mapping[str, Any] | None = None,
) -> None:
    state = run_store.read_state()
    run_store.write_result(
        {
            "attempt_id": state.attempt_id,
            "pathway_batch_id": state.pathway_batch_id,
            "status": status,
            "batch": copy.deepcopy(batch),
            "paths": dict(paths or {}),
            "publication": copy.deepcopy(publication),
        }
    )


def run_pathway_batch(
    *,
    run_store: PathwayRunStore,
    input_payload: Mapping[str, Any],
    project_store: PreSimulationProjectStore,
    shutdown_requested: Callable[[], bool],
    request_observer: Any | None = None,
) -> PathwayRunnerOutcome:
    """Advance orders sequentially while UI processes remain read-only."""
    project_id = str(input_payload["project_id"])
    pathway_batch_id = str(input_payload["pathway_batch_id"])
    attempt_id = str(input_payload["attempt_id"])
    legacy_store = UnifiedPathwayProjectStore(project_store, project_id)
    repository = MemoryPathwayRunRepository(legacy_store)
    order_store = PathwayOrderBatchStore(legacy_store)
    batch = order_store.load(project_id, pathway_batch_id)

    def progress_callback(
        controller: dict[str, Any], snapshot: dict[str, Any]
    ) -> None:
        phase = str(snapshot.get("phase") or controller.get("run_phase") or "running")
        run_store.append_progress(
            phase=phase,
            active_order_id=_active_order_id(batch),
            snapshot=snapshot,
            order_summaries=_order_summaries(batch),
        )

    context = PathwayExecutionContext(
        project_store=project_store,
        repository=repository,
        order_store=order_store,
        presim_root=Path(__file__).resolve().parents[3],
        progress_callback=progress_callback,
        request_observer=request_observer,
    )
    state = run_store.update_state(
        status="running",
        phase="initializing",
        order_summaries=_order_summaries(batch),
    )
    del state
    controller: dict[str, Any] | None = None

    while True:
        if shutdown_requested():
            raise ControlledPathwayWorkerShutdown(
                "Pathway worker shutdown requested at a safe boundary"
            )
        if run_store.cancellation_requested():
            if controller is not None:
                controller = interrupt_pathway_order_controller(
                    context,
                    controller,
                    message=(
                        "Stopped by the user after the last committed provider batch."
                    ),
                )
            cancel_pathway_order_batch(batch)
            order_store.save(project_id, batch)
            run_store.update_state(
                status="cancelled",
                phase="cancelled",
                active_order_id=None,
                order_summaries=_order_summaries(batch),
                pending_confirmation=None,
                resumable=False,
            )
            _terminal_result(
                run_store=run_store, batch=batch, status="cancelled"
            )
            return PathwayRunnerOutcome("cancelled", "cancelled")

        if batch_is_terminal(batch):
            if batch_canonical_ready(batch):
                request_payload = dict(input_payload.get("request") or {})
                if bool(request_payload.get("require_activation_confirmation")):
                    source_manifest = (batch.get("shared_runtime") or {}).get(
                        "source_manifest"
                    )
                    if not isinstance(source_manifest, Mapping):
                        raise RuntimeError(
                            "Staged publication requires the source manifest"
                        )
                    staged = aggregate_pathway_order_batch(
                        batch=batch, source_manifest=source_manifest
                    )
                    staged_manifest_fingerprint = str(
                        staged["manifest"]["manifest_fingerprint"]
                    )
                    confirmation_id = _activation_confirmation_id(
                        attempt_id=attempt_id,
                        batch_id=pathway_batch_id,
                        manifest_fingerprint=staged_manifest_fingerprint,
                    )
                    prior = run_store.read_state()
                    pending = dict(prior.pending_confirmation or {})
                    if (
                        pending.get("kind") != "publication_activation"
                        or pending.get("confirmation_id") != confirmation_id
                    ):
                        pending = {
                            "kind": "publication_activation",
                            "confirmation_id": confirmation_id,
                            "expected_revision": prior.revision + 1,
                            "batch_id": pathway_batch_id,
                            "manifest_fingerprint": staged_manifest_fingerprint,
                        }
                        run_store.update_state(
                            status="waiting",
                            phase="publication_activation_confirmation",
                            active_order_id=None,
                            order_summaries=_order_summaries(batch),
                            pending_confirmation=pending,
                        )
                    while True:
                        if shutdown_requested():
                            raise ControlledPathwayWorkerShutdown(
                                "Pathway worker shutdown requested before activation"
                            )
                        if run_store.cancellation_requested():
                            break
                        if run_store.read_activation_confirmation(confirmation_id):
                            run_store.update_state(
                                status="running",
                                phase="publication",
                                pending_confirmation=None,
                            )
                            break
                        time.sleep(0.5)
                    if run_store.cancellation_requested():
                        continue
                run_store.update_state(
                    status="running",
                    phase="publication",
                    active_order_id=None,
                    order_summaries=_order_summaries(batch),
                    pending_confirmation=None,
                )
                try:
                    published = publish_pathway_order_batch(
                        context, project_id=project_id, batch=batch
                    )
                except Exception as exc:
                    error_text = safe_error(exc)
                    order_store.save(project_id, batch)
                    run_store.update_state(
                        status="failed",
                        phase="publication",
                        active_order_id=None,
                        order_summaries=_order_summaries(batch),
                        pending_confirmation=None,
                        error={
                            "type": "publication_failure",
                            "message": error_text,
                        },
                        resumable=True,
                    )
                    _terminal_result(
                        run_store=run_store, batch=batch, status="failed"
                    )
                    return PathwayRunnerOutcome(
                        "failed", "publication", resumable=True
                    )
                order_store.save(project_id, batch)
                run_store.update_state(
                    status="completed",
                    phase="published",
                    active_order_id=None,
                    order_summaries=_order_summaries(batch),
                    pending_confirmation=None,
                    resumable=False,
                )
                _terminal_result(
                    run_store=run_store,
                    batch=batch,
                    status="completed",
                    paths=published["paths"],
                    publication=published["publication"],
                )
                return PathwayRunnerOutcome(
                    "completed",
                    "published",
                    publication_fingerprint=str(
                        published["publication"]["fingerprint"]
                    ),
                )
            run_store.update_state(
                status="failed",
                phase="orders_failed",
                active_order_id=None,
                order_summaries=_order_summaries(batch),
                pending_confirmation=None,
                error={
                    "type": "order_failure",
                    "message": (
                        "One or more Pathway orders failed; publication was blocked."
                    ),
                },
                resumable=False,
            )
            _terminal_result(run_store=run_store, batch=batch, status="failed")
            return PathwayRunnerOutcome("failed", "orders_failed")

        runtime = current_order_runtime(batch)
        if runtime is None:
            raise PathwayOrderError("Pathway batch has no active order")
        order = dict(runtime["order"])
        requirements = dict(order["requirements"])
        shared = dict(batch.get("shared_runtime") or {})

        if runtime.get("status") == "pending":
            source_profiles = list(shared.get("source_profiles") or [])
            profiles = [
                copy.deepcopy(profile)
                for profile in source_profiles
                if str(profile.get("agent_type")) == order["agent_type"]
            ]
            if len(profiles) != int(order["agent_count"]):
                fail_current_order(
                    batch,
                    stage="initialization",
                    error=(
                        f"Order {order['order_id']} expected {order['agent_count']} "
                        f"Agents but resolved {len(profiles)}"
                    ),
                )
                order_store.save(project_id, batch)
                controller = None
                continue
            child_algo2_settings = copy.deepcopy(
                shared.get("shared_algo2_settings") or {}
            )
            child_algo2_settings.update(
                copy.deepcopy(requirements["algo2_settings"])
            )
            catalog_entries = {
                str(entry.get("agent_type")): dict(entry)
                for entry in list((shared.get("catalog") or {}).get("types") or [])
            }
            catalog_entry = catalog_entries.get(str(order["agent_type"]))
            if catalog_entry is None:
                fail_current_order(
                    batch,
                    stage="initialization",
                    error=(
                        f"Order {order['order_id']} has no canonical type catalog"
                    ),
                )
                order_store.save(project_id, batch)
                controller = None
                continue
            if str(catalog_entry.get("type_schema_fingerprint")) != str(
                order.get("type_schema_fingerprint")
            ):
                fail_current_order(
                    batch,
                    stage="initialization",
                    error=f"Order {order['order_id']} schema fingerprint drifted",
                )
                order_store.save(project_id, batch)
                controller = None
                continue
            try:
                controller = start_pathway_order_controller(
                    context,
                    project_id=project_id,
                    profiles=profiles,
                    task=str(requirements["focus_lens"]),
                    var_depth=int(requirements["max_depth_ceiling"]),
                    pathway_builder_llm_descriptor=dict(
                        shared["pathway_builder_llm_descriptor"]
                    ),
                    sample_budget=int(requirements["sample_budget"]),
                    pathway_combination_batch_size=int(
                        requirements["pathway_combination_batch_size"]
                    ),
                    algo2_settings=child_algo2_settings,
                    algo2_llm_descriptor=dict(shared["algo2_llm_descriptor"]),
                    llm_task_descriptors=dict(shared["llm_task_descriptors"]),
                    calibration_fraction=float(
                        requirements["calibration_fraction"]
                    ),
                    source_run_id=(
                        str(batch.get("source_run_id"))
                        if batch.get("source_run_id")
                        else None
                    ),
                    source_grounding_manifest=copy.deepcopy(
                        shared.get("source_manifest")
                    ),
                    pathway_batch_id=pathway_batch_id,
                    pathway_order_id=str(order["order_id"]),
                    pathway_order_agent_type=str(order["agent_type"]),
                    sampler_variable_names=list(
                        catalog_entry.get("variable_names") or []
                    ),
                    sampler_schema_fingerprint=str(
                        catalog_entry["type_schema_fingerprint"]
                    ),
                )
                mark_current_order_running(
                    batch, child_run_id=str(controller["durable_run_id"])
                )
                order_store.save(project_id, batch)
            except Exception as exc:
                fail_current_order(
                    batch, stage="initialization", error=safe_error(exc)
                )
                order_store.save(project_id, batch)
                controller = None
                continue
            run_store.update_state(
                status="running",
                phase=str(controller.get("run_phase") or "running"),
                active_order_id=str(order["order_id"]),
                order_summaries=_order_summaries(batch),
            )

        elif runtime.get("status") == "running" and controller is None:
            checkpoint = repository.restore(project_id).checkpoint
            # Confirmation itself performs the interrupted -> running transition.
            resume = checkpoint.phase != "flat_full_audit_confirmation" and checkpoint.status in {
                ProjectStatus.INTERRUPTED.value,
                ProjectStatus.FAILED.value,
            }
            controller = restore_pathway_order_controller(
                context, project_id=project_id, resume=resume
            )
            if (
                controller.get("pathway_batch_run_id") != pathway_batch_id
                or controller.get("pathway_order_id") != order["order_id"]
            ):
                raise RuntimeError(
                    "The active Pathway domain checkpoint does not match the order batch"
                )
            resume_overrides = input_payload.get("resume_overrides")
            if resume_overrides is not None:
                if not isinstance(resume_overrides, Mapping):
                    raise ValueError("Invalid Pathway resume overrides")
                apply_pathway_order_resume_llm_overrides(
                    controller, resume_overrides
                )

        if controller is None:
            continue
        outcome = advance_pathway_order_controller(controller)
        if outcome.kind == "continue":
            continue
        if outcome.kind == "waiting":
            workload = dict(
                (outcome.pending_confirmation or {}).get("workload") or {}
            )
            confirmation_id = _confirmation_id(
                attempt_id=attempt_id,
                child_run_id=str(controller["durable_run_id"]),
                workload=workload,
            )
            prior = run_store.read_state()
            pending = {
                "kind": "classifier_workload",
                "confirmation_id": confirmation_id,
                "expected_revision": prior.revision + 1,
                "child_run_id": str(controller["durable_run_id"]),
                "order_id": str(order["order_id"]),
                "workload": workload,
            }
            run_store.update_state(
                status="waiting",
                phase="flat_full_audit_confirmation",
                active_order_id=str(order["order_id"]),
                order_summaries=_order_summaries(batch),
                pending_confirmation=pending,
            )
            while True:
                if shutdown_requested():
                    raise ControlledPathwayWorkerShutdown(
                        "Pathway worker shutdown requested while waiting"
                    )
                # Cancellation is deliberately checked before confirmation.
                if run_store.cancellation_requested():
                    break
                if run_store.read_pending_confirmation(confirmation_id):
                    controller = confirm_pathway_order_classifier_workload(
                        context, project_id=project_id
                    )
                    run_store.update_state(
                        status="running",
                        phase="flat_full_audit_classifier",
                        active_order_id=str(order["order_id"]),
                        pending_confirmation=None,
                    )
                    break
                time.sleep(0.5)
            continue
        if outcome.kind == "published":
            rows = list((outcome.result or {}).get("rows") or [])
            normalized_rows = list(
                (outcome.result or {}).get("normalized_rows") or []
            )
            execution_contract = (outcome.result or {}).get(
                "execution_contract"
            )
            if not rows:
                rows, normalized_rows = _child_rows(
                    repository,
                    project_id=project_id,
                    child_run_id=str(runtime["child_run_id"]),
                )
            if not isinstance(execution_contract, Mapping):
                child = repository.load_completed_run(
                    project_id, str(runtime["child_run_id"])
                )
                execution_contract = pathway_order_execution_contract(
                    dict(child.restored.state.get("controller") or {})
                )
            complete_current_order(
                batch,
                rows=rows,
                normalized_rows=normalized_rows,
                execution_contract=execution_contract,
            )
            order_store.save(project_id, batch)
            controller = None
            run_store.update_state(
                status="running",
                phase="order_completed",
                active_order_id=_active_order_id(batch),
                order_summaries=_order_summaries(batch),
            )
            continue
        if outcome.kind == "child_failed":
            pause_current_order(
                batch,
                stage=outcome.phase,
                error=outcome.error or "The type-scoped Pathway run did not complete",
            )
            order_store.save(project_id, batch)
            controller = None
            run_store.update_state(
                status="failed",
                phase=outcome.phase,
                active_order_id=str(order["order_id"]),
                order_summaries=_order_summaries(batch),
                error={
                    "type": "child_failure",
                    "message": safe_error(outcome.error),
                },
                resumable=True,
            )
            _terminal_result(run_store=run_store, batch=batch, status="failed")
            return PathwayRunnerOutcome(
                "failed", outcome.phase, resumable=True
            )
        raise RuntimeError(f"Unsupported Pathway execution outcome: {outcome.kind}")


def attempt_is_resumable(
    *, project_store: PreSimulationProjectStore, project_id: str, batch_id: str
) -> bool:
    """Return whether a new attempt can safely continue committed domain work."""
    legacy_store = UnifiedPathwayProjectStore(project_store, project_id)
    order_store = PathwayOrderBatchStore(legacy_store)
    try:
        batch = order_store.load(project_id, batch_id)
    except (OSError, TypeError, ValueError, RuntimeError):
        return False
    if batch_canonical_ready(batch):
        return True
    if batch_is_terminal(batch):
        if batch.get("status") != "failed":
            return False
        failed = [
            runtime
            for runtime in batch.get("orders") or []
            if runtime.get("status") == "failed" and runtime.get("child_run_id")
        ]
        if len(failed) != 1:
            return False
        runtime = failed[0]
        return _domain_checkpoint_resumable(
            MemoryPathwayRunRepository(legacy_store),
            project_id,
            batch_id=batch_id,
            order_id=str((runtime.get("order") or {}).get("order_id") or ""),
            child_run_id=str(runtime["child_run_id"]),
        )
    runtime = current_order_runtime(batch)
    if runtime is None or runtime.get("status") != "running":
        return False
    return _domain_checkpoint_resumable(
        MemoryPathwayRunRepository(legacy_store),
        project_id,
        batch_id=batch_id,
        order_id=str((runtime.get("order") or {}).get("order_id") or ""),
        child_run_id=str(runtime.get("child_run_id") or ""),
    )


__all__ = [
    "ControlledPathwayWorkerShutdown",
    "PathwayRunnerOutcome",
    "attempt_is_resumable",
    "run_pathway_batch",
    "safe_error",
]
