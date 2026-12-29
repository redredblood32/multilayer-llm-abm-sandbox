"""One-shot Network worker computation, packaging, and publication."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from shared_json_io import atomic_write_json_gzip

from pre_simulation.network_builder.runtime.execution_runtime import (
    ControlledNetworkShutdown,
    build_run_report,
    build_unified_payload,
    run_network_request,
)
from pre_simulation.network_builder.runtime.progress_projection import (
    advance,
    after_movement_event,
    after_phase,
    after_sequence_event,
    initial_snapshot,
    progress_context,
    terminal_snapshot,
)
from pre_simulation.shared.project_manager import ArtifactInput, PreSimulationProjectStore
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json

from .result_codec import write_review_result
from .run_store import NetworkRunStore, NetworkRunStoreError, utc_now_iso


@dataclass(frozen=True, slots=True)
class NetworkRunnerOutcome:
    status: str
    phase: str
    publication_fingerprint: str | None = None


def _failure_description(error: Any, *, publication: bool = False) -> str:
    if publication:
        return "The network was built, but it could not be saved to the active project."
    message = str(error or "").lower()
    if "agent" in message or "population" in message or "manifest" in message:
        return "The locked agent population is no longer available. Reopen the population step and try again."
    if "movement" in message:
        return "The locked movement settings could not be applied. Review them and try again."
    if "llm" in message or "model" in message or "provider" in message:
        return "The selected model could not complete the connection checks. Review the LLM settings and try again."
    if "connection contract" in message or "connection rule" in message:
        return "One or more connection rules could not be applied. Review the locked rules and try again."
    return "The build could not finish. Review the locked settings and try again."


def _phase_key(label: str, *, has_inter_layer: bool) -> str:
    return {
        "Load agent population": "loading_population",
        "Apply network settings": "applying_settings",
        "Isolated layer execution": "isolated_execution",
        "Isolated and between-type execution": "isolated_execution",
        "Build result package": "packaging",
    }.get(str(label), "running")


def _terminal_result(
    run_store: NetworkRunStore,
    *,
    status: str,
    publication: Mapping[str, Any] | None = None,
    error: Mapping[str, Any] | None = None,
) -> None:
    state = run_store.read_state()
    run_store.write_result(
        {
            "attempt_id": state.attempt_id,
            "project_id": state.project_id,
            "status": status,
            "publication": copy.deepcopy(publication),
            "error": copy.deepcopy(error),
            "paths": {
                "package_manifest": str(run_store.package_manifest_path),
                "review_result": str(run_store.review_result_path),
                "unified_network": str(run_store.unified_network_path),
                "run_report": str(run_store.run_report_path),
            },
        }
    )


def run_network_build(
    *,
    run_store: NetworkRunStore,
    input_payload: Mapping[str, Any],
    project_store: PreSimulationProjectStore,
    shutdown_requested: Callable[[], bool],
) -> NetworkRunnerOutcome:
    request = dict(input_payload["request"])
    context = progress_context(request)
    snapshot = initial_snapshot(context)
    has_inter_layer = bool(
        list(
            dict(dict(request.get("design") or {}).get("inter_layer_orders") or {}).get(
                "orders"
            )
            or []
        )
    )
    current_phase = "loading_population"
    last_movement_commit = 0.0

    def update_project_phase(phase: str) -> None:
        project_store.update_execution_phase(
            str(input_payload["project_id"]),
            token=str(input_payload["execution_token"]),
            run_id=str(input_payload["attempt_id"]),
            worker_instance_id=str(input_payload["worker_instance_id"]),
            phase=str(phase),
        )

    def cancellation_boundary() -> None:
        if shutdown_requested():
            raise ControlledNetworkShutdown(
                "Network worker shutdown requested at a safe boundary"
            )
        if run_store.cancellation_requested():
            raise ControlledNetworkShutdown(
                "Network build stopped by the user after the last committed batch"
            )

    def commit(event: Mapping[str, Any]) -> None:
        run_store.append_progress(
            phase=current_phase,
            event=event,
            snapshot=snapshot,
            state_changes={"status": "running"},
        )

    def phase_callback(index: int, total: int, label: str) -> None:
        nonlocal snapshot, current_phase
        current_phase = _phase_key(label, has_inter_layer=has_inter_layer)
        update_project_phase(current_phase)
        snapshot = after_phase(snapshot, context, label)
        commit(
            {
                "kind": "phase_started",
                "phase_index": int(index),
                "phase_total": int(total),
                "label": str(label),
            }
        )

    def movement_callback(event: dict[str, Any]) -> None:
        nonlocal snapshot, last_movement_commit
        snapshot = after_movement_event(snapshot, context, event)
        now = time.monotonic()
        if now - last_movement_commit >= 0.20:
            commit(event)
            last_movement_commit = now

    def sequence_callback(event: dict[str, Any]) -> None:
        nonlocal snapshot, current_phase
        kind = str(event.get("kind") or "")
        if kind == "inter_layer_started":
            current_phase = "inter_layer_execution"
            update_project_phase(current_phase)
        snapshot = after_sequence_event(snapshot, context, event)
        commit(event)

    run_store.update_state(
        status="running",
        phase="loading_population",
        latest_snapshot=snapshot,
    )
    computed = run_network_request(
        request,
        phase_callback=phase_callback,
        movement_progress_callback=movement_callback,
        sequence_progress_callback=sequence_callback,
        cancellation_check=cancellation_boundary,
    )
    cancellation_boundary()
    result = computed["result"]
    metadata = dict(computed["metadata"])
    manifest = dict(computed["manifest"])

    # Package all worker-owned artifacts before committing the package manifest.
    current_phase = "packaging"
    update_project_phase(current_phase)
    unified = build_unified_payload(result, metadata, manifest)
    report = build_run_report(metadata, manifest)
    review_reference = write_review_result(
        run_store.review_result_path, result, metadata
    )
    unified_stored = atomic_write_json_gzip(run_store.unified_network_path, unified)
    report_stored = atomic_write_json_gzip(run_store.run_report_path, report)
    package_manifest = {
        "schema_version": "network_worker_package.v1",
        "attempt_id": str(input_payload["attempt_id"]),
        "worker_instance_id": str(input_payload["worker_instance_id"]),
        "input_fingerprint": run_store.read_state().input_fingerprint,
        "created_at": utc_now_iso(),
        "artifacts": {
            "review_result": review_reference,
            "unified_network": {
                "path": unified_stored.path.name,
                "sha256": unified_stored.sha256,
                "size": unified_stored.size,
            },
            "run_report": {
                "path": report_stored.path.name,
                "sha256": report_stored.sha256,
                "size": report_stored.size,
            },
        },
    }
    # Commit marker is deliberately written last.
    atomic_write_json(run_store.package_manifest_path, package_manifest)
    snapshot = advance(
        snapshot,
        context,
        major_key="saving",
        active_minor_key="saving.publish",
        detail="Saving the network to the active project",
    )
    run_store.append_progress(
        phase="packaging",
        event={"kind": "package_committed", "package_manifest": package_manifest},
        snapshot=snapshot,
        state_changes={"status": "running", "package_manifest": package_manifest},
    )

    cancellation_boundary()
    try:
        run_store.begin_publishing(snapshot=snapshot)
    except NetworkRunStoreError as exc:
        raise ControlledNetworkShutdown(str(exc)) from exc
    update_project_phase("publishing")

    source = copy.deepcopy(dict(request.get("source") or {}))
    source["execution"] = {
        "attempt_id": str(input_payload["attempt_id"]),
        "worker_instance_id": str(input_payload["worker_instance_id"]),
        "input_fingerprint": run_store.read_state().input_fingerprint,
    }
    pathways_included = any(bool(agent.get("pathways")) for agent in manifest["agents"])
    publication = project_store.publish(
        str(input_payload["project_id"]),
        "network_builder",
        {
            "unified_network": ArtifactInput.file(
                "output/unified_network.json.gz",
                run_store.unified_network_path,
                artifact_type="simulation_network_handoff",
            ),
            "run_report": ArtifactInput.file(
                "output/run_report.json.gz",
                run_store.run_report_path,
                artifact_type="network_run_report",
            ),
        },
        source=source,
        summary={
            "agent_count": report["agent_count"],
            "agent_type_count": len(report["type_summary"]),
            "pathways_included": pathways_included,
        },
    )
    publication_payload = {
        "revision": publication.revision,
        "publication_fingerprint": publication.publication_fingerprint,
        "unified_network_json": str(
            project_store.publication_artifact_path(
                str(input_payload["project_id"]),
                "network_builder",
                "unified_network",
            )
        ),
    }
    edge_count = int(metadata.get("connection_edge_count", 0) or 0)
    snapshot = terminal_snapshot(
        snapshot,
        state="success",
        label="Network build complete",
        description=(
            f"{edge_count} {'connection' if edge_count == 1 else 'connections'} "
            "created and saved to the active project."
        ),
    )
    # result.json precedes terminal state so reconciliation never sees a
    # completed state without a result pointer.
    _terminal_result(
        run_store,
        status="completed",
        publication=publication_payload,
    )
    run_store.update_state(
        status="completed",
        phase="published",
        latest_snapshot=snapshot,
        publication=publication_payload,
        package_manifest=package_manifest,
    )
    return NetworkRunnerOutcome(
        "completed",
        "published",
        publication_fingerprint=publication.publication_fingerprint,
    )


def finalize_cancelled(
    run_store: NetworkRunStore,
    *,
    message: str,
) -> NetworkRunnerOutcome:
    state = run_store.read_state()
    snapshot = terminal_snapshot(
        state.latest_snapshot,
        state="cancelled",
        label="Network build cancelled",
        description="The build stopped after the last safe computation boundary.",
    )
    error = {"type": "cancelled", "message": str(message)}
    _terminal_result(run_store, status="cancelled", error=error)
    run_store.update_state(
        status="cancelled",
        phase="cancelled",
        latest_snapshot=snapshot,
        error=error,
    )
    return NetworkRunnerOutcome("cancelled", "cancelled")


def failure_snapshot(error: Any, *, publication: bool = False) -> dict[str, str]:
    return {
        "label": "Network built but could not be saved" if publication else "Network build stopped",
        "description": _failure_description(error, publication=publication),
    }


__all__ = [
    "NetworkRunnerOutcome",
    "failure_snapshot",
    "finalize_cancelled",
    "run_network_build",
]
