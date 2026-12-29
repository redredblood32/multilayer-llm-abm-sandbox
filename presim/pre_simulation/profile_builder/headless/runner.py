"""Streamlit-free Profile controller construction and unchanged batch loop."""

from __future__ import annotations

import copy
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from pre_simulation.profile_builder.agents.agent import BuilderAgent, ViabilityAgent
from pre_simulation.profile_builder.domain.pruning_rule_validation import (
    parse_predefined_pruning_rules,
    simulate_predefined_pruning_rules,
)
from pre_simulation.profile_builder.orchestration.backened_orchesrtator import (
    STAGE1_EXTENSION_STEPS,
    advance_run,
    create_run_controller,
    resolve_stage1_budget_extension,
)
from pre_simulation.profile_builder.orchestration.order_scheduler import (
    ProfileOrderBatchController,
    advance_profile_order_batch,
    create_profile_order_batch,
    normalize_agent_type,
)
from pre_simulation.profile_builder.storage.digestor import process
from pre_simulation.profile_builder.storage.store import FileStore
from pre_simulation.shared.project_manager import ArtifactInput, PreSimulationProjectStore
from pre_simulation.shared.worker_runtime.run_store import RunStore


RESULT_SCHEMA = "profile_headless_result.v1"
_SECRET = re.compile(
    r"(?i)(authorization\s*[:=]\s*bearer\s+|api[_ -]?key\s*[:=]\s*)\S+|"
    r"\bsk-[A-Za-z0-9_-]{8,}\b"
)


class ControlledWorkerShutdown(RuntimeError):
    pass


def safe_error(exc: BaseException | str) -> str:
    text = " ".join(str(exc).split()) or type(exc).__name__
    return _SECRET.sub("[credential redacted]", text)[:2000]


@dataclass(frozen=True, slots=True)
class RunnerOutcome:
    status: str
    phase: str
    result: dict[str, Any]
    publication_fingerprint: str | None = None


def build_order_run_controller(
    order: dict[str, Any],
    batch_run_id: str,
    child_run_id: str,
    *,
    llm_descriptors: dict[str, dict[str, Any]],
    file_store_root: str | Path,
) -> Any:
    """Construct one child with the exact pre-headless engine arguments."""
    requirements = copy.deepcopy(order["requirements"])
    config = process(requirements["optimizer_input"])
    agent_type = normalize_agent_type(order["agent_type"])
    viability_descriptor = copy.deepcopy(llm_descriptors["viability"])
    viability_contract_payload = copy.deepcopy(requirements["viability_contract"])
    builder_contract_payload = copy.deepcopy(requirements["builder_contract"])

    viability_agent = ViabilityAgent(
        viability_descriptor["provider"],
        viability_descriptor["model"],
        request_timeout=int(viability_descriptor.get("timeout", 120)),
        request_kwargs=dict(viability_descriptor.get("request_kwargs", {}) or {}),
        viability_contract=str(
            viability_contract_payload.get("compiled_markdown", "") or ""
        ),
        agent_type=agent_type,
        max_parse_retries=1,
    )
    builder_descriptor = copy.deepcopy(llm_descriptors["builder"])
    builder_agent = BuilderAgent(
        builder_descriptor["provider"],
        builder_descriptor["model"],
        request_timeout=int(builder_descriptor.get("timeout", 120)),
        request_kwargs=dict(builder_descriptor.get("request_kwargs", {}) or {}),
        builder_contract=str(builder_contract_payload.get("compiled_markdown", "") or ""),
        agent_type=agent_type,
        max_parse_retries=1,
    )
    initial_pruning_rules = parse_predefined_pruning_rules(
        list(requirements["confirmed_pruning_rules"]), config
    )
    simulate_predefined_pruning_rules(initial_pruning_rules, config)
    store = FileStore(root_dir=Path(file_store_root).resolve())
    controller = create_run_controller(
        config,
        viability_agent,
        store,
        builder_agent=builder_agent,
        builder_llm_descriptor=builder_descriptor,
        load_existing_cache=False,
        initial_pruning_rules=initial_pruning_rules,
    )
    controller.state.run_id = str(child_run_id)
    controller.state.batch_run_id = str(batch_run_id)
    controller.state.order_id = str(order["order_id"])
    controller.state.agent_type = agent_type
    return controller


def _phase_for_snapshot(snapshot: Mapping[str, Any] | None, controller_phase: str) -> str:
    snapshot_phase = str((snapshot or {}).get("phase") or "")
    if snapshot_phase == "stage1":
        return "stage1"
    if snapshot_phase == "stage2_mmr" or controller_phase == "stage2":
        return "stage2"
    if snapshot_phase == "builder_progress" or controller_phase == "builder":
        return "builder"
    return "stage1"


def _order_summaries(batch: ProfileOrderBatchController) -> list[dict[str, Any]]:
    return [
        {
            "order_id": runtime.order["order_id"],
            "agent_type": runtime.order["agent_type"],
            "requested_count": runtime.requested_count,
            "produced_count": runtime.produced_count,
            "status": runtime.status,
            "child_run_id": runtime.child_run_id,
            "error": copy.deepcopy(runtime.error),
        }
        for runtime in batch.orders
    ]


def _batch_summary(batch: ProfileOrderBatchController) -> dict[str, Any]:
    return {
        "schema_version": "profile_sampler_batch_result.v1",
        "batch_run_id": batch.batch_run_id,
        "status": batch.status,
        "canonical_ready": batch.canonical_ready,
        "orders": _order_summaries(batch),
    }


def _pending_extension(
    *,
    run_store: RunStore,
    batch: ProfileOrderBatchController,
    order_id: str,
    snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    controller = batch.active_order_controller
    population = controller.config.population
    termination = controller.config.termination
    fit = dict(snapshot.get("fit_metrics", {}) or {})
    current_t_max = int(termination.T_max)
    state = run_store.read_state()
    decision_id = f"{order_id}-stage1-{int(snapshot.get('step', 0) or 0)}-{current_t_max}"
    return {
        "decision_id": decision_id,
        "expected_revision": state.revision + 1,
        "order_id": order_id,
        "agent_type": str(controller.state.agent_type or ""),
        "accepted_count": int(snapshot.get("accepted_count", 0) or 0),
        "target_size": int(population.N),
        "e_inf": float(fit.get("e_inf", 0.0)),
        "e_1": float(fit.get("e_1", 0.0)),
        "epsilon_inf": float(termination.epsilon_inf),
        "epsilon_1": float(termination.epsilon_1),
        "current_t_max": current_t_max,
        "proposed_t_max": current_t_max + STAGE1_EXTENSION_STEPS,
        "allowed_responses": ["accept", "reject"],
    }


def publish_profile_batch(
    *,
    project_store: PreSimulationProjectStore,
    project_id: str,
    paths: dict[str, str],
    batch: ProfileOrderBatchController,
    source: Mapping[str, Any],
) -> dict[str, Any]:
    publication_artifacts = {
        "agent_grounding_manifest": ArtifactInput.file(
            "output/agent_grounding_manifest.json",
            Path(paths["agent_grounding_manifest_json"]),
            artifact_type="agent_grounding_manifest",
        ),
        "ready_for_infusion_csv": ArtifactInput.file(
            "output/ready_for_infusion.csv",
            Path(paths["ready_for_infusion_csv"]),
            artifact_type="csv",
        ),
        "batch_result": ArtifactInput.file(
            "output/batch_result.json",
            Path(paths["batch_result_json"]),
            artifact_type="profile_batch_result",
        ),
        "profile_builder_report": ArtifactInput.file(
            "output/profile_builder_report.docx",
            Path(paths["profile_builder_report_docx"]),
            artifact_type="docx",
        ),
        "profiles_csv": ArtifactInput.file(
            "output/profiles.csv", Path(paths["profiles_csv"]), artifact_type="csv"
        ),
        "parameter_history_csv": ArtifactInput.file(
            "output/parameter_history.csv",
            Path(paths["parameter_history_csv"]),
            artifact_type="csv",
        ),
        "stage1_target_fit_csv": ArtifactInput.file(
            "output/stage1_target_fit.csv",
            Path(paths["stage1_target_fit_csv"]),
            artifact_type="csv",
        ),
        "profiles_profile_builder_memory_pathway_csv": ArtifactInput.file(
            "output/" + Path(paths["profiles_profile_builder_memory_pathway_csv"]).name,
            Path(paths["profiles_profile_builder_memory_pathway_csv"]),
            artifact_type="csv",
        ),
        "agents_profile_builder_network_builder_csv": ArtifactInput.file(
            "output/" + Path(paths["agents_profile_builder_network_builder_csv"]).name,
            Path(paths["agents_profile_builder_network_builder_csv"]),
            artifact_type="csv",
        ),
    }
    if paths.get("stage1_mmr_comparison_csv"):
        publication_artifacts["stage1_mmr_comparison_csv"] = ArtifactInput.file(
            "output/stage1_mmr_comparison.csv",
            Path(paths["stage1_mmr_comparison_csv"]),
            artifact_type="csv",
        )
    pool_keys = {"stage1_profiles_csv", "stage1_profiles_json"}
    present = pool_keys.intersection(paths)
    if present and present != pool_keys:
        raise ValueError("Stage 1 candidate artifacts are incomplete")
    if present:
        publication_artifacts["stage1_profiles_csv"] = ArtifactInput.file(
            "output/stage1_profiles.csv", Path(paths["stage1_profiles_csv"]), artifact_type="csv",
        )
        publication_artifacts["stage1_profiles_json"] = ArtifactInput.file(
            "output/stage1_profiles.json.gz", Path(paths["stage1_profiles_json"]), artifact_type="profile_stage1_pool",
        )
    produced = sum(int(runtime.produced_count or 0) for runtime in batch.orders)
    types = [str(runtime.order.get("agent_type")) for runtime in batch.orders]
    publication = project_store.publish(
        project_id,
        "profile_builder",
        publication_artifacts,
        source=source,
        summary={
            "agent_count": produced,
            "agent_type_count": len(set(types)),
            "agent_types": list(dict.fromkeys(types)),
            "stage1_pool_available": bool(present),
        },
    )
    result = dict(paths)
    result.update(
        {
            "project_id": project_id,
            "project_publication": str(
                project_store.builder_paths(project_id, "profile_builder").publication_file
            ),
            "publication_fingerprint": publication.publication_fingerprint,
            "publication_revision": publication.revision,
        }
    )
    return result


def run_profile_batch(
    *,
    run_store: RunStore,
    input_payload: Mapping[str, Any],
    project_store: PreSimulationProjectStore,
    shutdown_requested: Callable[[], bool] = lambda: False,
    controller_factory: Callable[[dict[str, Any], str, str], Any] | None = None,
    advance_child: Callable[..., Any] = advance_run,
    file_store_factory: Callable[..., FileStore] = FileStore,
    publisher: Callable[..., dict[str, Any]] = publish_profile_batch,
    decision_resolver: Callable[..., None] = resolve_stage1_budget_extension,
) -> RunnerOutcome:
    run_id = str(input_payload["run_id"])
    worker_instance_id = str(input_payload["worker_instance_id"])
    descriptors = copy.deepcopy(dict(input_payload["llm_descriptors"]))
    file_store_root = Path(str(input_payload["file_store_root"])).resolve()
    factory = controller_factory or (
        lambda order, batch_id, child_id: build_order_run_controller(
            order,
            batch_id,
            child_id,
            llm_descriptors=descriptors,
            file_store_root=file_store_root,
        )
    )
    batch = create_profile_order_batch(
        copy.deepcopy(list(input_payload["orders"])),
        descriptors,
        factory,
        batch_run_id=run_id,
    )
    run_store.update_state(
        status="running",
        phase="stage1",
        order_summaries=_order_summaries(batch),
    )

    while not batch.completed:
        if shutdown_requested():
            raise ControlledWorkerShutdown("Worker received a termination signal")
        cancel_requested = run_store.cancellation_requested()
        result = advance_profile_order_batch(
            batch,
            advance_child=advance_child,
            cancel_requested=cancel_requested,
        )
        active_controller = batch.active_order_controller
        controller_phase = str(getattr(active_controller, "phase", "") or "")
        child = result.child_result
        snapshot = getattr(child, "snapshot", None) if child is not None else None

        if snapshot is not None:
            phase = _phase_for_snapshot(snapshot, controller_phase)
            state_changes: dict[str, Any] = {
                "status": "running",
                "phase": phase,
                "order_summaries": _order_summaries(batch),
            }
            run_store.append_progress(
                phase,
                order_id=result.order_id,
                scheduler_event=result.event_kind,
                controller_phase=controller_phase,
                snapshot=dict(snapshot),
                state_changes=state_changes,
            )
        elif result.event_kind != "idle":
            current = run_store.read_state()
            run_store.update_state(
                status=current.status,
                phase=current.phase,
                active_order_id=result.order_id,
                order_summaries=_order_summaries(batch),
            )

        if (
            child is not None
            and getattr(child, "event_kind", None) == "stage1_extension_required"
            and batch.active_order_controller is not None
        ):
            current_snapshot = dict(snapshot or batch.active_order_controller.state.snapshot())
            pending = _pending_extension(
                run_store=run_store,
                batch=batch,
                order_id=str(result.order_id),
                snapshot=current_snapshot,
            )
            waiting_state = run_store.update_state(
                status="waiting",
                phase="stage1",
                pending_decision=pending,
            )
            if waiting_state.revision != pending["expected_revision"]:
                raise RuntimeError("Decision revision commit mismatch")
            while True:
                if shutdown_requested():
                    raise ControlledWorkerShutdown("Worker received a termination signal")
                command = run_store.read_pending_command(pending["decision_id"])
                if command is None:
                    time.sleep(0.5)
                    continue
                if command[0] == "cancel":
                    break
                decision_resolver(
                    batch.active_order_controller,
                    accepted=bool(command[1]),
                )
                run_store.update_state(
                    status="running",
                    phase="stage1",
                    pending_decision=None,
                )
                break

        if result.batch_complete:
            break

    batch_summary = _batch_summary(batch)
    if batch.status == "cancelled":
        result_payload = {
            "schema_version": RESULT_SCHEMA,
            "run_id": run_id,
            "status": "cancelled",
            "batch": batch_summary,
            "publication": None,
            "paths": {},
        }
        run_store.write_result(result_payload)
        run_store.update_state(
            status="cancelled",
            phase="finalizing",
            pending_decision=None,
            order_summaries=_order_summaries(batch),
        )
        return RunnerOutcome("cancelled", "finalizing", result_payload)

    if not batch.canonical_ready:
        result_payload = {
            "schema_version": RESULT_SCHEMA,
            "run_id": run_id,
            "status": "failed",
            "batch": batch_summary,
            "publication": None,
            "paths": {},
        }
        run_store.write_result(result_payload)
        run_store.update_state(
            status="failed",
            phase="finalizing",
            pending_decision=None,
            order_summaries=_order_summaries(batch),
            error={"type": "batch_failed", "message": "One or more orders failed."},
        )
        return RunnerOutcome("failed", "finalizing", result_payload)

    with run_store.finalize_lock():
        try:
            run_store.update_state(status="running", phase="packaging")
            saved_paths = file_store_factory(root_dir=file_store_root).save_profile_order_batch(
                batch_run_id=batch.batch_run_id,
                order_runtimes=batch.orders,
            )
            run_store.update_state(status="running", phase="publishing")
            source = {
                "run_id": run_id,
                "worker_instance_id": worker_instance_id,
                "input_fingerprint": run_store.read_state().input_fingerprint,
            }
            published_paths = publisher(
                project_store=project_store,
                project_id=str(input_payload["project_id"]),
                paths=saved_paths,
                batch=batch,
                source=source,
            )
            publication = {
                "revision": published_paths["publication_revision"],
                "fingerprint": published_paths["publication_fingerprint"],
            }
            result_payload = {
                "schema_version": RESULT_SCHEMA,
                "run_id": run_id,
                "status": "completed",
                "batch": batch_summary,
                "publication": publication,
                "paths": published_paths,
            }
            run_store.write_result(result_payload)
            run_store.update_state(
                status="completed",
                phase="finalizing",
                pending_decision=None,
                order_summaries=_order_summaries(batch),
            )
            return RunnerOutcome(
                "completed",
                "finalizing",
                result_payload,
                publication_fingerprint=str(published_paths["publication_fingerprint"]),
            )
        except BaseException as exc:
            failure_result = {
                "schema_version": RESULT_SCHEMA,
                "run_id": run_id,
                "status": "failed",
                "batch": batch_summary,
                "publication": None,
                "paths": {},
                "error": {
                    "phase": run_store.read_state().phase,
                    "message": safe_error(exc),
                },
            }
            try:
                run_store.write_result(failure_result)
            except Exception:
                pass
            raise
