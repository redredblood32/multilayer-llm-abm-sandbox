"""Launch, command, view, continuation, and reconciliation for Pathway runs."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

import psutil
from filelock import FileLock, Timeout as FileLockTimeout
from shared_json_io import load_json

from pre_simulation.pathway_builder.checkpoints.runtime import (
    MemoryPathwayRunRepository,
)
from pre_simulation.pathway_builder.llm.llm_model_capabilities_memory_pathway import validate_resume_max_tokens
from pre_simulation.pathway_builder.orchestration.pathway_order_scheduler import (
    PathwayOrderBatchStore,
    aggregate_pathway_order_batch,
    create_pathway_order_batch,
    detect_agent_type_catalog,
    reopen_failed_order,
    validate_complete_order_coverage,
)
from pre_simulation.shared.contracts.agent_grounding_contract import (
    normalize_agent_grounding_manifest,
)
from pre_simulation.shared.project_manager import (
    PreSimulationProjectError,
    PreSimulationProjectStore,
)
from pre_simulation.shared.project_manager.pathway_adapter import (
    UnifiedPathwayProjectStore,
)
from pre_simulation.shared.worker_runtime.atomic_io import (
    atomic_write_json,
    read_json_object,
)

from .models import (
    PathwayRunRequest,
    PathwayRunState,
    PathwayRunView,
    PathwayWorkerIdentity,
)
from .process_manager import (
    current_host_boot_time,
    launch_pathway_worker,
    pathway_worker_liveness,
)
from .run_store import PathwayRunStore, utc_now_iso
from .pause import PauseWorkerExited, pause_status, submit_pause
from .request_previews import read_request_previews
from .runner import attempt_is_resumable, safe_error


_SECRET_KEY = re.compile(
    r"(?i)^(?:api[_-]?key|apikey|authorization|access[_-]?token|secret|password|bearer)$"
)
_SECRET_VALUE = re.compile(r"(?i)\bbearer\s+\S+|\bsk-[A-Za-z0-9_-]{8,}\b")


def _builder_dir(
    project_store: PreSimulationProjectStore, project_id: str
) -> Path:
    return project_store.builder_paths(project_id, "pathway_builder").builder_dir


def _runtime_dir(
    project_store: PreSimulationProjectStore, project_id: str
) -> Path:
    return _builder_dir(project_store, project_id) / "runtime"


def _run_dir(
    project_store: PreSimulationProjectStore,
    project_id: str,
    attempt_id: str,
) -> Path:
    return _runtime_dir(project_store, project_id) / "runs" / str(attempt_id)


def _active_run_path(
    project_store: PreSimulationProjectStore, project_id: str
) -> Path:
    return _runtime_dir(project_store, project_id) / "active_run.json"


def _assert_credential_free(value: Any, *, path: str = "request") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if _SECRET_KEY.search(str(key)):
                raise ValueError(f"Credential field is not allowed in {child_path}")
            _assert_credential_free(child, path=child_path)
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_credential_free(child, path=f"{path}[{index}]")
        return
    if isinstance(value, str) and _SECRET_VALUE.search(value):
        raise ValueError(f"Credential material is not allowed in {path}")


def _request_payload(
    request: PathwayRunRequest | Mapping[str, Any]
) -> dict[str, Any]:
    normalized = (
        request
        if isinstance(request, PathwayRunRequest)
        else PathwayRunRequest.from_dict(request)
    )
    payload = normalized.to_dict()

    def clean_descriptor(value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise ValueError("LLM descriptor must be an object")
        provider = str(value.get("provider") or "").strip()
        model = str(value.get("model") or "").strip()
        if not provider or not model:
            raise ValueError("LLM descriptor requires provider and model")
        request_kwargs = copy.deepcopy(dict(value.get("request_kwargs") or {}))
        return {
            "provider": provider,
            "model": model,
            "timeout": int(value.get("timeout", 120) or 120),
            "request_kwargs": request_kwargs,
            "concurrent_requests": int(
                value.get("concurrent_requests", 1) or 1
            ),
        }

    payload["pathway_builder_llm_descriptor"] = clean_descriptor(
        payload["pathway_builder_llm_descriptor"]
    )
    payload["algo2_llm_descriptor"] = clean_descriptor(
        payload["algo2_llm_descriptor"]
    )
    payload["llm_task_descriptors"] = {
        str(role): clean_descriptor(descriptor)
        for role, descriptor in payload["llm_task_descriptors"].items()
    }
    manifest = normalize_agent_grounding_manifest(payload["source_manifest"])
    if manifest["producer_stage"] != "profile_builder":
        raise ValueError("Pathway runs require a Profile Builder manifest")
    if payload.get("source_run_id") != manifest["run_id"]:
        raise ValueError("source_run_id does not match the Profile Builder manifest")
    authoritative_catalog = detect_agent_type_catalog(
        payload["source_profiles"], source_manifest=manifest
    )
    # Compare variable universes independently of JSON object key ordering.
    # Keep every other catalog field, including type and population order, strict.
    saved_catalog_comparison = copy.deepcopy(payload["catalog"])
    authoritative_catalog_comparison = copy.deepcopy(authoritative_catalog)
    for catalog in (saved_catalog_comparison, authoritative_catalog_comparison):
        for entry in catalog.get("types", []):
            if "variable_names" in entry:
                entry["variable_names"] = sorted(entry["variable_names"])
    if saved_catalog_comparison != authoritative_catalog_comparison:
        raise ValueError(
            "Pathway catalog differs from the canonical Profile Builder manifest"
        )
    payload["catalog"] = authoritative_catalog
    payload["orders"] = validate_complete_order_coverage(
        payload["orders"], authoritative_catalog
    )
    payload["source_manifest"] = manifest
    _assert_credential_free(payload)
    if "bi_encoder_effective_dimensions" in payload["shared_algo2_settings"]:
        from pre_simulation.pathway_builder.orchestration.execution_runtime import _normalise_algo2_settings
        _normalise_algo2_settings(payload["shared_algo2_settings"])
    return payload


def _new_attempt_id() -> str:
    return f"pathway_attempt_{uuid4().hex}"


def read_active_pathway_run_id(
    project_store: PreSimulationProjectStore, project_id: str
) -> str | None:
    path = _active_run_path(project_store, project_id)
    if not path.is_file():
        return None
    try:
        payload = read_json_object(path)
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if payload.get("project_id") != str(project_id):
        return None
    attempt_id = str(payload.get("attempt_id") or "").strip()
    return attempt_id or None


def _launch_lock(project_store, project_id):
    runtime = _runtime_dir(project_store, project_id)
    runtime.mkdir(parents=True, exist_ok=True)
    return FileLock(str(runtime / "launch.lock"), timeout=30)


def _create_attempt(
    project_store: PreSimulationProjectStore,
    project_id: str,
    *,
    pathway_batch_id: str,
    request_payload: dict[str, Any],
    resumes_attempt_id: str | None,
    batch_payload: Mapping[str, Any] | None = None,
    resume_overrides: Mapping[str, Any] | None = None,
) -> str:
    attempt_id = _new_attempt_id()
    worker_instance_id = str(uuid4())
    execution_token = str(uuid4())
    created_at = utc_now_iso()
    run_store = PathwayRunStore(
        _run_dir(project_store, project_id, attempt_id)
    )
    input_payload = {
        "attempt_id": attempt_id,
        "pathway_batch_id": str(pathway_batch_id),
        "project_id": str(project_id),
        "project_store_root": str(project_store.root_dir.resolve()),
        "worker_instance_id": worker_instance_id,
        "execution_token": execution_token,
        "request": copy.deepcopy(request_payload),
        "resumes_attempt_id": resumes_attempt_id,
        "created_at": created_at,
    }
    if resume_overrides is not None:
        input_payload["resume_overrides"] = copy.deepcopy(dict(resume_overrides))
    input_fingerprint = run_store.create_input(input_payload)
    run_store.create_state(
        PathwayRunState(
            attempt_id=attempt_id,
            pathway_batch_id=str(pathway_batch_id),
            project_id=str(project_id),
            worker_instance_id=worker_instance_id,
            input_fingerprint=input_fingerprint,
            revision=0,
            status="queued",
            phase="launching",
            created_at=created_at,
            updated_at=created_at,
            resumes_attempt_id=resumes_attempt_id,
        )
    )
    acquired = False
    try:
        project_store.acquire_execution(
            project_id,
            "pathway_builder",
            owner="headless",
            run_id=attempt_id,
            worker_instance_id=worker_instance_id,
            token=execution_token,
            input_fingerprint=input_fingerprint,
        )
        acquired = True
        if batch_payload is not None:
            legacy_store = UnifiedPathwayProjectStore(project_store, project_id)
            PathwayOrderBatchStore(legacy_store).save(
                project_id, batch_payload
            )
        atomic_write_json(
            _active_run_path(project_store, project_id),
            {
                "project_id": str(project_id),
                "attempt_id": attempt_id,
                "pathway_batch_id": str(pathway_batch_id),
                "worker_instance_id": worker_instance_id,
                "updated_at": utc_now_iso(),
            },
        )
        process = launch_pathway_worker(
            run_dir=run_store.run_dir,
            cwd=Path(__file__).resolve().parents[3],
            log_path=run_store.worker_log_path,
        )
        process_info = psutil.Process(process.pid)
        identity = PathwayWorkerIdentity(
            attempt_id=attempt_id,
            worker_instance_id=worker_instance_id,
            pid=process.pid,
            process_create_time=float(process_info.create_time()),
            host_boot_time=current_host_boot_time(),
        )
        run_store.update_state(
            status="starting",
            phase="starting",
            worker_identity=identity,
        )
        project_store.attach_worker(
            project_id,
            token=execution_token,
            run_id=attempt_id,
            worker_instance_id=worker_instance_id,
            pid=identity.pid,
            process_create_time=identity.process_create_time,
            host_boot_time=identity.host_boot_time,
        )
        return attempt_id
    except Exception as exc:
        error_text = safe_error(exc)
        try:
            state = run_store.read_state()
            if not state.is_terminal:
                run_store.update_state(
                    status="failed",
                    phase="launching",
                    error={"type": "launch_failure", "message": error_text},
                    resumable=False,
                )
        except Exception:
            pass
        if acquired:
            try:
                project_store.release_execution(
                    project_id,
                    execution_token,
                    run_id=attempt_id,
                    worker_instance_id=worker_instance_id,
                    status="failed",
                    phase="launching",
                    last_error=error_text,
                    resumable=False,
                )
            except Exception:
                pass
        raise RuntimeError(
            f"Could not start Pathway worker: {error_text}"
        ) from exc


def start_pathway_run(
    project_store: PreSimulationProjectStore,
    project_id: str,
    request: PathwayRunRequest | Mapping[str, Any],
) -> str:
    payload = _request_payload(request)
    from pre_simulation.pathway_builder.algorithms.depth_stopping import fresh_stopping_settings
    for order in payload["orders"]:
        order["requirements"]["algo2_settings"].setdefault("population_qwen_only", True)
        order["requirements"]["algo2_settings"] = fresh_stopping_settings(order["requirements"]["algo2_settings"])
        order["requirements"]["algo2_settings"]["use_sts"] = False
    # Stamp only fresh inputs before freezing; resumed requests stay immutable.
    shared_settings = payload["shared_algo2_settings"]
    if shared_settings.get("encoder_backend") != "lexical_fallback":
        shared_settings["encoder_backend"] = "bi_encoder"
    from pre_simulation.pathway_builder.retrieval.openrouter_embeddings import (
        OPENROUTER_EMBEDDING_PROVIDER, normalise_embedding_provider,
    )
    if normalise_embedding_provider(shared_settings.get("bi_encoder_provider")) == OPENROUTER_EMBEDDING_PROVIDER:
        from pre_simulation.pathway_builder.orchestration.execution_runtime import _normalise_algo2_settings
        hosted = _normalise_algo2_settings(shared_settings)
        shared_settings.update(
            bi_encoder_provider=hosted.bi_encoder_provider,
            bi_encoder_model_name=hosted.bi_encoder_model_name,
            bi_encoder_batch_size=hosted.bi_encoder_batch_size,
            bi_encoder_parallel_requests=hosted.bi_encoder_parallel_requests,
            bi_encoder_truncate_dim=hosted.bi_encoder_truncate_dim,
            bi_encoder_effective_dimensions=hosted.bi_encoder_effective_dimensions,
            bi_encoder_prompt_name=hosted.bi_encoder_prompt_name,
            bi_encoder_prompt=hosted.bi_encoder_prompt,
            bi_encoder_attention=hosted.bi_encoder_attention,
            device=hosted.device,
        )
    else:
        shared_settings.pop("bi_encoder_effective_dimensions", None)
    if "use_sts" in shared_settings:
        shared_settings["use_sts"] = False
    batch = create_pathway_order_batch(
        orders=payload["orders"],
        catalog=payload["catalog"],
        source_run_id=payload.get("source_run_id"),
        shared_runtime={
            "source_profiles": payload["source_profiles"],
            "source_manifest": payload["source_manifest"],
            "catalog": payload["catalog"],
            "pathway_builder_llm_descriptor": payload[
                "pathway_builder_llm_descriptor"
            ],
            "algo2_llm_descriptor": payload["algo2_llm_descriptor"],
            "llm_task_descriptors": payload["llm_task_descriptors"],
            "shared_algo2_settings": payload["shared_algo2_settings"],
        },
    )
    with _launch_lock(project_store, project_id):
        return _create_attempt(
            project_store,
            project_id,
            pathway_batch_id=str(batch["batch_run_id"]),
            request_payload=payload,
            resumes_attempt_id=None,
            batch_payload=batch,
        )


def _descriptor_with_max_tokens(
    descriptor: Mapping[str, Any] | None,
    max_tokens: int,
) -> dict[str, Any]:
    if not isinstance(descriptor, Mapping):
        raise ValueError("The similarity-review LLM descriptor is missing")
    updated = copy.deepcopy(dict(descriptor))
    request_kwargs = dict(updated.get("request_kwargs") or {})
    request_kwargs["max_tokens"] = validate_resume_max_tokens(max_tokens, updated)
    updated["request_kwargs"] = request_kwargs
    return updated


def _apply_similarity_max_tokens_to_request(
    request_payload: dict[str, Any], max_tokens: int
) -> None:
    request_payload["algo2_llm_descriptor"] = _descriptor_with_max_tokens(
        request_payload.get("algo2_llm_descriptor"), max_tokens
    )
    task_descriptors = copy.deepcopy(
        dict(request_payload.get("llm_task_descriptors") or {})
    )
    task_descriptors["redundancy_adjudicator"] = _descriptor_with_max_tokens(
        task_descriptors.get("redundancy_adjudicator"), max_tokens
    )
    request_payload["llm_task_descriptors"] = task_descriptors


def _apply_similarity_max_tokens_to_batch(
    batch_payload: dict[str, Any], max_tokens: int
) -> None:
    shared = copy.deepcopy(dict(batch_payload.get("shared_runtime") or {}))
    shared["algo2_llm_descriptor"] = _descriptor_with_max_tokens(
        shared.get("algo2_llm_descriptor"), max_tokens
    )
    task_descriptors = copy.deepcopy(dict(shared.get("llm_task_descriptors") or {}))
    task_descriptors["redundancy_adjudicator"] = _descriptor_with_max_tokens(
        task_descriptors.get("redundancy_adjudicator"), max_tokens
    )
    shared["llm_task_descriptors"] = task_descriptors
    batch_payload["shared_runtime"] = shared


def set_pathway_resume_max_tokens(
    project_store: PreSimulationProjectStore,
    project_id: str,
    attempt_id: str,
    *,
    max_tokens: int,
) -> dict[str, Any]:
    """Save a similarity-review token override without starting a worker."""
    if type(max_tokens) is not int or max_tokens < 1:
        validate_resume_max_tokens(max_tokens, {})
    if read_active_pathway_run_id(project_store, project_id) != str(attempt_id):
        raise RuntimeError("Only the current Pathway attempt can be overridden")
    state = reconcile_pathway_run(project_store, project_id, attempt_id)
    if state.status != "failed" or not state.resumable:
        raise RuntimeError(
            "Resume overrides require the current failed, resumable Pathway attempt"
        )
    run_store = PathwayRunStore(_run_dir(project_store, project_id, attempt_id))
    payload = run_store.write_resume_override(
        attempt_id=attempt_id,
        task="redundancy_adjudicator",
        request_kwargs={"max_tokens": max_tokens},
    )
    _assert_credential_free(payload, path="resume_override")
    return payload


def read_pathway_resume_override(
    project_store: PreSimulationProjectStore,
    project_id: str,
    attempt_id: str,
) -> dict[str, Any] | None:
    run_store = PathwayRunStore(_run_dir(project_store, project_id, attempt_id))
    state = run_store.read_state()
    if state.project_id != str(project_id) or state.attempt_id != str(attempt_id):
        raise ValueError("Pathway attempt identity mismatch")
    payload = run_store.read_resume_override()
    if payload is not None:
        _assert_credential_free(payload, path="resume_override")
    return payload


def continue_pathway_run(
    project_store: PreSimulationProjectStore,
    project_id: str,
    prior_attempt_id: str,
) -> str:
    prior_store = PathwayRunStore(
        _run_dir(project_store, project_id, prior_attempt_id)
    )
    with _launch_lock(project_store, project_id):
        active_id = read_active_pathway_run_id(project_store, project_id)
        if active_id and active_id != prior_attempt_id:
            active_store = PathwayRunStore(_run_dir(project_store, project_id, active_id))
            if active_store.read_state().resumes_attempt_id == prior_attempt_id:
                return active_id
            raise RuntimeError("A newer Pathway attempt already owns this project")
        if active_id is None and (prior_store.pause_path.exists()
                                  or _active_run_path(project_store, project_id).exists()):
            raise RuntimeError("Cannot verify the current Pathway attempt")
        return _continue_current_attempt(project_store, project_id, prior_attempt_id, prior_store)


def _continue_current_attempt(project_store, project_id, prior_attempt_id, prior_store):
    persisted_state = prior_store.read_state()
    prior_state = reconcile_pathway_run(
        project_store, project_id, prior_attempt_id
    )
    pause = pause_status(project_store, prior_store, prior_state)
    if pause is not None and pause != "paused":
        raise RuntimeError("The pause and saved checkpoint must be verified before resuming")
    if prior_state.worker_identity is not None and pathway_worker_liveness(
        prior_state.worker_identity, run_dir=prior_store.run_dir
    ).status != "dead":
        raise RuntimeError("The previous Pathway worker has not verifiably exited")
    if project_store.load_project(project_id).execution_lock:
        raise RuntimeError("The project execution lock is still held")
    legacy_store = None
    saved_batch = None
    if not persisted_state.resumable and pause != "paused":
        legacy_store = UnifiedPathwayProjectStore(project_store, project_id)
        saved_batch = PathwayOrderBatchStore(legacy_store).load(
            project_id, prior_state.pathway_batch_id
        )
    legacy_resumable = (
        prior_state.status == "failed"
        and saved_batch is not None
        and saved_batch.get("status") == "failed"
        and attempt_is_resumable(
            project_store=project_store,
            project_id=project_id,
            batch_id=prior_state.pathway_batch_id,
        )
    )
    if prior_state.status != "failed" or not (
        prior_state.resumable or legacy_resumable or pause == "paused"
    ):
        raise RuntimeError("This Pathway attempt cannot be continued")
    prior_input = prior_store.read_input(
        expected_fingerprint=prior_state.input_fingerprint
    )
    request_payload = _request_payload(prior_input["request"])
    if pause == "paused":
        # Validation recomputes the catalog from sorted JSON object keys. Preserve
        # the original variable order and its frozen sampling contract on Resume.
        request_payload = copy.deepcopy(prior_input["request"])
    resume_override = prior_store.read_resume_override()
    batch_payload = None
    if legacy_resumable:
        assert legacy_store is not None and saved_batch is not None
        repository = MemoryPathwayRunRepository(legacy_store)
        restored = repository.restore(project_id)
        batch_payload = copy.deepcopy(saved_batch)
        reopen_failed_order(
            batch_payload, child_run_id=restored.checkpoint.run_id
        )
    if resume_override is not None:
        _assert_credential_free(resume_override, path="resume_override")
        max_tokens = int(
            resume_override["llm_task_request_kwargs"]
            ["redundancy_adjudicator"]["max_tokens"]
        )
        _apply_similarity_max_tokens_to_request(request_payload, max_tokens)
        if batch_payload is None:
            legacy_store = UnifiedPathwayProjectStore(project_store, project_id)
            batch_payload = PathwayOrderBatchStore(legacy_store).load(
                project_id, prior_state.pathway_batch_id
            )
        _apply_similarity_max_tokens_to_batch(batch_payload, max_tokens)
    return _create_attempt(
        project_store,
        project_id,
        pathway_batch_id=prior_state.pathway_batch_id,
        request_payload=request_payload,
        resumes_attempt_id=prior_state.attempt_id,
        batch_payload=batch_payload,
        resume_overrides=resume_override,
    )


def _release_matching_lock(
    project_store: PreSimulationProjectStore,
    project_id: str,
    state: PathwayRunState,
    *,
    status: str,
    phase: str,
    error: str | None,
    resumable: bool,
    publication_fingerprint: str | None = None,
) -> None:
    try:
        payload = PathwayRunStore(
            _run_dir(project_store, project_id, state.attempt_id)
        ).read_input(expected_fingerprint=state.input_fingerprint)
        project_store.release_execution(
            project_id,
            str(payload["execution_token"]),
            run_id=state.attempt_id,
            worker_instance_id=state.worker_instance_id,
            status=status,
            phase=phase,
            last_error=error,
            resumable=resumable,
            publication_fingerprint=publication_fingerprint,
        )
    except (OSError, TypeError, ValueError, PreSimulationProjectError):
        pass


def _published_batch_result(
    project_store: PreSimulationProjectStore,
    project_id: str,
    state: PathwayRunState,
) -> dict[str, Any] | None:
    legacy_store = UnifiedPathwayProjectStore(project_store, project_id)
    try:
        batch = PathwayOrderBatchStore(legacy_store).load(
            project_id, state.pathway_batch_id
        )
        expected = str(batch.get("project_publication_fingerprint") or "")
        publication = project_store.load_publication(
            project_id,
            "pathway_builder",
            required=False,
            validate_artifacts=True,
        )
    except (OSError, TypeError, ValueError, RuntimeError):
        return None
    if publication is None or not expected:
        if publication is None:
            return None
        source_manifest = (batch.get("shared_runtime") or {}).get(
            "source_manifest"
        )
        if not isinstance(source_manifest, Mapping):
            return None
        try:
            aggregate = aggregate_pathway_order_batch(
                batch=batch, source_manifest=source_manifest
            )
            published_manifest = normalize_agent_grounding_manifest(
                load_json(
                    project_store.publication_artifact_path(
                        project_id,
                        "pathway_builder",
                        "agent_grounding_manifest",
                    ),
                    expected_type=dict,
                )
            )
            expected_manifest = normalize_agent_grounding_manifest(
                aggregate["manifest"]
            )
        except (OSError, TypeError, ValueError, RuntimeError):
            return None
        if published_manifest != expected_manifest:
            return None
        batch["project_publication_fingerprint"] = (
            publication.publication_fingerprint
        )
        PathwayOrderBatchStore(legacy_store).save(project_id, batch)
        expected = publication.publication_fingerprint
    if publication.publication_fingerprint != expected:
        return None
    paths = {
        key: str(
            project_store.builder_paths(
                project_id, "pathway_builder"
            ).builder_dir
            / reference["path"]
        )
        for key, reference in publication.artifacts.items()
    }
    return {
        "attempt_id": state.attempt_id,
        "pathway_batch_id": state.pathway_batch_id,
        "status": "completed",
        "batch": batch,
        "paths": paths,
        "publication": {
            "revision": publication.revision,
            "fingerprint": publication.publication_fingerprint,
        },
        "reconciled_from_publication": True,
    }


def _interrupt_current_domain_run(
    project_store: PreSimulationProjectStore,
    project_id: str,
    message: str,
) -> None:
    try:
        repository = MemoryPathwayRunRepository(
            UnifiedPathwayProjectStore(project_store, project_id)
        )
        repository.interrupt(project_id, message)
    except (OSError, TypeError, ValueError, RuntimeError):
        pass


def reconcile_pathway_run(
    project_store: PreSimulationProjectStore,
    project_id: str,
    attempt_id: str,
) -> PathwayRunState:
    run_store = PathwayRunStore(
        _run_dir(project_store, project_id, attempt_id)
    )
    state = run_store.read_state()
    if state.project_id != str(project_id) or state.attempt_id != str(attempt_id):
        raise ValueError("Pathway attempt identity mismatch")
    if state.is_terminal:
        if (
            state.status == "failed"
            and not state.resumable
            and attempt_is_resumable(
                project_store=project_store,
                project_id=project_id,
                batch_id=state.pathway_batch_id,
            )
        ):
            return replace(state, resumable=True)
        return state
    identity = state.worker_identity
    if identity is None:
        created = datetime.fromisoformat(state.created_at)
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - created).total_seconds()
        if age < 15.0:
            return state
        liveness_status = "dead"
        liveness_reason = "worker_identity_missing"
    else:
        liveness = pathway_worker_liveness(identity, run_dir=run_store.run_dir)
        liveness_status = liveness.status
        liveness_reason = liveness.reason
        if liveness_status in {"alive", "unknown"}:
            return state
    try:
        with run_store.finalize_lock(timeout=1.0):
            state = run_store.read_state()
            if state.is_terminal:
                return state
            if state.worker_identity is not None:
                second = pathway_worker_liveness(
                    state.worker_identity, run_dir=run_store.run_dir
                )
                if second.status in {"alive", "unknown"}:
                    return state
                liveness_reason = second.reason
            published = _published_batch_result(
                project_store, project_id, state
            )
            if published is not None:
                run_store.write_result(published)
                publication = published["publication"]
                completed = run_store.update_state(
                    status="completed",
                    phase="published",
                    pending_confirmation=None,
                    error=None,
                    resumable=False,
                )
                _release_matching_lock(
                    project_store,
                    project_id,
                    completed,
                    status="completed",
                    phase="published",
                    error=None,
                    resumable=False,
                    publication_fingerprint=str(publication["fingerprint"]),
                )
                return completed
            error_text = f"Verified Pathway worker death: {liveness_reason}"
            _interrupt_current_domain_run(project_store, project_id, error_text)
            resumable = attempt_is_resumable(
                project_store=project_store,
                project_id=project_id,
                batch_id=state.pathway_batch_id,
            )
            failed = run_store.update_state(
                status="failed",
                phase=state.phase,
                pending_confirmation=None,
                error={
                    "type": "worker_death",
                    "message": error_text,
                    "reason": liveness_reason,
                },
                resumable=resumable,
            )
            try:
                legacy_store = UnifiedPathwayProjectStore(
                    project_store, project_id
                )
                batch = PathwayOrderBatchStore(legacy_store).load(
                    project_id, failed.pathway_batch_id
                )
                run_store.write_result(
                    {
                        "attempt_id": failed.attempt_id,
                        "pathway_batch_id": failed.pathway_batch_id,
                        "status": "failed",
                        "batch": batch,
                        "paths": {},
                    }
                )
            except (OSError, TypeError, ValueError, RuntimeError):
                pass
            _release_matching_lock(
                project_store,
                project_id,
                failed,
                status="failed",
                phase=failed.phase,
                error=error_text,
                resumable=resumable,
            )
            return failed
    except FileLockTimeout:
        return run_store.read_state()


def read_pathway_run_view(
    project_store: PreSimulationProjectStore,
    project_id: str,
    attempt_id: str,
    after_sequence: int = 0,
) -> PathwayRunView:
    state = reconcile_pathway_run(
        project_store, project_id, attempt_id
    )
    run_store = PathwayRunStore(
        _run_dir(project_store, project_id, attempt_id)
    )
    input_payload = run_store.read_input(
        expected_fingerprint=state.input_fingerprint
    )
    result = (
        read_json_object(run_store.result_path)
        if run_store.result_path.is_file()
        else None
    )
    heartbeat = (
        read_json_object(run_store.heartbeat_path)
        if run_store.heartbeat_path.is_file()
        else None
    )
    if state.is_terminal:
        health = state.status
        health_reason = state.phase
    elif state.worker_identity is None:
        health = "starting"
        health_reason = "worker_identity_pending"
    else:
        liveness = pathway_worker_liveness(
            state.worker_identity, run_dir=run_store.run_dir
        )
        health = liveness.status
        health_reason = liveness.reason
        if heartbeat is not None and liveness.status == "alive":
            try:
                heartbeat_at = datetime.fromisoformat(
                    str(heartbeat["heartbeat_at"])
                )
                if heartbeat_at.tzinfo is None:
                    heartbeat_at = heartbeat_at.replace(tzinfo=timezone.utc)
                if (
                    datetime.now(timezone.utc) - heartbeat_at
                ).total_seconds() > 8.0:
                    health_reason = "heartbeat_stale_process_verified"
            except (KeyError, TypeError, ValueError):
                health_reason = "heartbeat_invalid_process_verified"
    pending = state.pending_confirmation or {}
    confirmation_id = str(pending.get("confirmation_id") or "")
    return PathwayRunView(
        state=state,
        input_payload=input_payload,
        progress=run_store.read_progress(after_sequence=after_sequence),
        result=result,
        heartbeat=heartbeat,
        health=health,
        health_reason=health_reason,
        pause_status=pause_status(project_store, run_store, state),
        cancel_submitted=run_store.cancel_path.is_file(),
        confirmation_submitted=(
            bool(confirmation_id)
            and run_store.confirmation_submitted(confirmation_id)
        ),
    )


def read_pathway_request_previews(
    project_store: PreSimulationProjectStore,
    project_id: str,
    attempt_id: str,
    known_revisions: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Read the disposable reusable-card projection for one attempt."""
    return read_request_previews(
        _run_dir(project_store, project_id, attempt_id),
        attempt_id=attempt_id,
        known_revisions=known_revisions,
    )


def read_pathway_pause_status(project_store, state: PathwayRunState) -> str | None:
    store = PathwayRunStore(_run_dir(project_store, state.project_id, state.attempt_id))
    return pause_status(project_store, store, state)


def request_pathway_pause(project_store: PreSimulationProjectStore,
                          project_id: str, attempt_id: str) -> None:
    if read_active_pathway_run_id(project_store, project_id) != attempt_id:
        raise RuntimeError("Only the current Pathway attempt can be paused")
    store = PathwayRunStore(_run_dir(project_store, project_id, attempt_id))
    try:
        submit_pause(project_store, store, project_id, attempt_id)
    except PauseWorkerExited:
        # The worker may have finished before the signal could be delivered.
        # Release the control lock before normal reconciliation writes state.
        if read_active_pathway_run_id(project_store, project_id) == attempt_id:
            reconcile_pathway_run(project_store, project_id, attempt_id)
        raise


def request_pathway_cancel(
    project_store: PreSimulationProjectStore,
    project_id: str,
    attempt_id: str,
) -> None:
    PathwayRunStore(
        _run_dir(project_store, project_id, attempt_id)
    ).request_cancel(attempt_id=attempt_id)


def confirm_pathway_classifier_workload(
    project_store: PreSimulationProjectStore,
    project_id: str,
    attempt_id: str,
    confirmation_id: str,
    expected_revision: int,
) -> None:
    accepted = PathwayRunStore(
        _run_dir(project_store, project_id, attempt_id)
    ).submit_classifier_confirmation(
        attempt_id=attempt_id,
        confirmation_id=confirmation_id,
        expected_revision=expected_revision,
    )
    if not accepted:
        raise RuntimeError(
            "Classifier confirmation is stale, cancelled, or already submitted"
        )


def confirm_pathway_publication_activation(
    project_store: PreSimulationProjectStore,
    project_id: str,
    attempt_id: str,
    confirmation_id: str,
    expected_revision: int,
) -> None:
    """Activate a staged batch only after its caller validates downstream use."""
    accepted = PathwayRunStore(
        _run_dir(project_store, project_id, attempt_id)
    ).submit_activation_confirmation(
        attempt_id=attempt_id,
        confirmation_id=confirmation_id,
        expected_revision=expected_revision,
    )
    if not accepted:
        raise RuntimeError(
            "Publication activation is stale, cancelled, or already submitted"
        )


__all__ = [
    "confirm_pathway_classifier_workload",
    "confirm_pathway_publication_activation",
    "continue_pathway_run",
    "read_active_pathway_run_id",
    "read_pathway_request_previews",
    "read_pathway_run_view",
    "reconcile_pathway_run",
    "request_pathway_pause",
    "read_pathway_pause_status",
    "request_pathway_cancel",
    "start_pathway_run",
]
