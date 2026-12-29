"""UI-free Network Builder execution and handoff assembly.

This module is the single production computation boundary used by both the
detached worker and parity tests.  It deliberately contains no Streamlit or
session-state access.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from pre_simulation.network_builder import handoff_export
from pre_simulation.network_builder.llm import llm_router_network_engine as llm_router
from pre_simulation.network_builder.runtime import network_sandbox_v0_0001 as sandbox_runtime
from pre_simulation.shared.contracts.agent_grounding_contract import (
    normalize_agent_grounding_manifest,
)


PhaseCallback = Callable[[int, int, str], None]
EventCallback = Callable[[dict[str, Any]], None]
CancellationCheck = Callable[[], None]

_SECRET_VALUE = re.compile(
    r"(?i)\bbearer\s+\S+|\bsk-[A-Za-z0-9_-]{8,}\b|"
    r"(?:api[_ -]?key|authorization|secret|password)\s*[:=]\s*\S+"
)
_CONTRACT_NAMES = frozenset({"homophily", "heterophily", "custom", "no_llm", "no_network"})
_NO_PROMPT_CONTRACT_NAMES = frozenset({"no_llm", "no_network"})


class ControlledNetworkShutdown(RuntimeError):
    """Raised when cancellation reaches a safe computation boundary."""


def safe_error(error: Any) -> str:
    text = " ".join(str(error or "Unknown Network worker failure").split())
    return _SECRET_VALUE.sub("[credential redacted]", text)[:2000]


def sanitize_llm_descriptor(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return the complete credential-free descriptor required by the router."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("LLM descriptor must be an object")
    provider = str(value.get("provider") or "").strip()
    model = str(value.get("model") or "").strip()
    if not provider or not model:
        raise ValueError("LLM descriptor requires provider and model")
    payload = {
        "provider": provider,
        "model": model,
        "timeout": int(value.get("timeout", 120) or 120),
        "request_kwargs": copy.deepcopy(dict(value.get("request_kwargs") or {})),
        "concurrent_requests": int(value.get("concurrent_requests", 1) or 1),
    }
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    if _SECRET_VALUE.search(serialized):
        raise ValueError("Credential material is not allowed in the frozen request")
    return payload


def normalize_connection_contract(
    payload: Mapping[str, Any] | None,
    *,
    default_name: str = "homophily",
) -> dict[str, Any]:
    raw = dict(payload or {})
    nested = raw.get("connection_contract")
    if isinstance(nested, Mapping):
        raw = {**raw, **dict(nested)}
    if "name" in raw:
        raw_name = raw.get("name")
    elif "contract_name" in raw:
        raw_name = raw.get("contract_name")
    elif "prompt_mode" in raw:
        raw_name = raw.get("prompt_mode") if raw.get("prompt_mode") is not None else "None"
    else:
        raw_name = default_name
    name = {"None": "no_llm", "none": "no_llm", "manual": "custom"}.get(
        str(raw_name or default_name).strip(),
        str(raw_name or default_name).strip().lower(),
    )
    if name not in _CONTRACT_NAMES:
        name = default_name
    editable = str(
        raw.get("editable_content", raw.get("additional_criteria", "")) or ""
    ).strip()
    if name == "custom" and not editable:
        editable = "\n\n".join(
            part
            for part in (
                str(raw.get("prompt_profile", "") or "").strip(),
                str(raw.get("prompt_task", "") or "").strip(),
            )
            if part
        )
    return {
        "name": name,
        "include_profiles": (
            bool(raw.get("include_profiles", True))
            if name not in _NO_PROMPT_CONTRACT_NAMES
            else False
        ),
        "editable_content": editable,
    }


def active_network_scopes(
    design: Mapping[str, Any], participating_types: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Return work requested by saved rules, never by unsaved editor controls."""
    assignments = dict(design.get("contract_assignments") or {})
    types = list(assignments) if participating_types is None else participating_types
    within = [name for name in types
              if normalize_connection_contract(assignments.get(name))["name"] != "no_network"]
    cross = [str(order.get("order_id", ""))
             for order in dict(design.get("inter_layer_orders") or {}).get("orders", [])
             if normalize_connection_contract(order)["name"] != "no_network"]
    return within, cross


def default_movement_config() -> dict[str, Any]:
    """Existing UI defaults, also used for display-only standalone export."""
    return {
        "grid_size": 20, "subgrid_size": 20, "max_steps": 10_000, "seed": None,
        "movement_assignments": {}, "logic_assignments": {},
    }


def manifest_dataframe(manifest_payload: Mapping[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    manifest = normalize_agent_grounding_manifest(manifest_payload)
    rows = [
        {
            "agent_id": int(agent["source_profile_id"]),
            "agent_type": str(agent["agent_type"]),
            "type": str(agent["agent_type"]),
            "profile": json.dumps(agent["profile"], ensure_ascii=False, allow_nan=False),
        }
        for agent in manifest["agents"]
    ]
    return manifest, pd.DataFrame(rows)


def _ordered_participating_types(dataframe: pd.DataFrame) -> list[str]:
    return [
        str(value).strip()
        for value in dataframe["agent_type"].drop_duplicates().tolist()
        if str(value).strip()
    ]


def _normalize_movement_assignment(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = dict(payload or {})
    default_id = str(sandbox_runtime.MOVEMENT_REGISTRY.DEFAULT_MOVEMENT_MODULE_ID)
    module_id = str(raw.get("module_id", default_id) or default_id)
    return {
        "module_id": module_id,
        "params": sandbox_runtime.MOVEMENT_REGISTRY.normalize_module_params(
            module_id, dict(raw.get("params") or {})
        ),
    }


def _default_movement_assignment(
    movement: Mapping[str, Any], layer_id: str
) -> dict[str, Any]:
    configured = dict(movement.get("movement_assignments") or {}).get(str(layer_id))
    if isinstance(configured, Mapping):
        return _normalize_movement_assignment(configured)
    default_id = str(sandbox_runtime.MOVEMENT_REGISTRY.DEFAULT_MOVEMENT_MODULE_ID)
    return _normalize_movement_assignment(
        {
            "module_id": default_id,
            "params": sandbox_runtime.MOVEMENT_REGISTRY.default_params_for_module(default_id),
        }
    )


def _normalize_logic(payload: Mapping[str, Any] | None, *, topology: str) -> dict[str, Any]:
    return sandbox_runtime.LOGIC_HANDLER.normalize_logic_config(
        dict(payload) if isinstance(payload, Mapping) else None,
        topology=topology,
    )


def _isolated_logic_assignments(movement: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    assignments = {
        str(layer_id): _normalize_logic(value, topology="isolated")
        for layer_id, value in dict(movement.get("logic_assignments") or {}).items()
    }
    for layer_id in dict(movement.get("movement_assignments") or {}):
        assignments.setdefault(
            str(layer_id), sandbox_runtime.LOGIC_HANDLER.build_default_logic_config()
        )
    return assignments


def _inter_layer_spec(
    raw_payload: Mapping[str, Any], movement: Mapping[str, Any]
) -> sandbox_runtime.InterLayerOrderSpec:
    raw = dict(raw_payload)
    bottom = str(raw.get("bottom_layer_id") or "")
    top = str(raw.get("top_layer_id") or "")
    if not bottom or not top or bottom == top:
        raise ValueError("Each between-type order requires distinct source and target types")
    bottom_movement = _normalize_movement_assignment(
        raw.get("bottom_movement")
        if isinstance(raw.get("bottom_movement"), Mapping)
        else _default_movement_assignment(movement, bottom)
    )
    top_movement = _normalize_movement_assignment(
        raw.get("top_movement")
        if isinstance(raw.get("top_movement"), Mapping)
        else _default_movement_assignment(movement, top)
    )
    return sandbox_runtime.InterLayerOrderSpec(
        order_id=str(raw.get("order_id") or ""),
        bottom_layer_id=bottom,
        top_layer_id=top,
        bottom_movement=sandbox_runtime.MovementAssignmentSpec(**bottom_movement),
        top_movement=sandbox_runtime.MovementAssignmentSpec(**top_movement),
        logic_config=_normalize_logic(
            raw.get("logic_config") if isinstance(raw.get("logic_config"), Mapping) else None,
            topology="bipartite",
        ),
        connection_contract=sandbox_runtime.ConnectionContractSpec(
            **normalize_connection_contract(raw)
        ),
    )


def _effective_concurrency(descriptor: Mapping[str, Any] | None) -> int:
    raw = dict(descriptor or {})
    if str(raw.get("provider") or "").strip().lower() != "openrouter":
        return 1
    try:
        configured = int(raw.get("concurrent_requests", 1))
    except (TypeError, ValueError):
        configured = 1
    return max(1, min(30, configured))


class NetworkSandboxLLMCallable:
    """Bound Network provider with identical sync/async engine entry points."""

    def __init__(
        self,
        *,
        provider_client: Any,
        provider_name: str,
        model_name: str,
        request_kwargs: Mapping[str, Any],
        concurrent_requests: int,
    ) -> None:
        self._provider_client = provider_client
        self.provider = str(provider_name)
        self.model = str(model_name)
        self.provider_name = self.provider
        self.model_name = self.model
        self.concurrent_requests = int(concurrent_requests)
        self._request_kwargs = dict(request_kwargs)

    def _contextual(self, exc: Exception) -> RuntimeError:
        return RuntimeError(
            f"LLM call failed for provider '{self.provider}' model '{self.model}': {exc}"
        )

    @staticmethod
    def _is_boundary_failure(exc: Exception) -> bool:
        # Final-answer boundary failures are content failures; the wrapper must
        # not reclassify them as contextual provider errors.
        return getattr(exc, "category", None) == "final_answer_boundary"

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        try:
            return self._provider_client.generate(
                str(user_prompt),
                system_message=str(system_prompt or ""),
                request_kwargs=dict(self._request_kwargs),
            )
        except Exception as exc:
            if self._is_boundary_failure(exc):
                raise
            raise self._contextual(exc) from exc

    async def async_call(self, system_prompt: str, user_prompt: str) -> str:
        try:
            async_generate = getattr(self._provider_client, "async_generate", None)
            if callable(async_generate):
                return await async_generate(
                    str(user_prompt),
                    system_message=str(system_prompt or ""),
                    request_kwargs=dict(self._request_kwargs),
                )
            return await asyncio.to_thread(self, system_prompt, user_prompt)
        except Exception as exc:
            if self._is_boundary_failure(exc):
                raise
            if isinstance(exc, RuntimeError) and str(exc).startswith("LLM call failed"):
                raise
            raise self._contextual(exc) from exc


def build_network_sandbox_llm_callable(
    descriptor: Mapping[str, Any],
) -> NetworkSandboxLLMCallable:
    clean = sanitize_llm_descriptor(descriptor)
    if clean is None:
        raise ValueError("No locked LLM configuration is available")
    router = llm_router.LLMrouter(
        config_dir=llm_router.NetworkEngineLLMRouter.DEFAULT_CONFIG_DIR,
        request_timeout=int(clean["timeout"]),
    )
    provider_client = router.bind_provider(str(clean["provider"]), str(clean["model"]))
    return NetworkSandboxLLMCallable(
        provider_client=provider_client,
        provider_name=str(clean["provider"]),
        model_name=str(clean["model"]),
        request_kwargs=dict(clean["request_kwargs"]),
        concurrent_requests=_effective_concurrency(clean),
    )


def run_network_request(
    request: Mapping[str, Any],
    *,
    phase_callback: PhaseCallback | None = None,
    movement_progress_callback: EventCallback | None = None,
    sequence_progress_callback: EventCallback | None = None,
    cancellation_check: CancellationCheck | None = None,
) -> dict[str, Any]:
    """Execute one frozen manifest/design request from start to package input."""
    manifest, dataframe = manifest_dataframe(request.get("source_manifest") or {})
    design = dict(request.get("design") or {})
    if design.get("schema_version") != "pre_simulation_network_design.v2":
        raise ValueError("Unsupported Network design schema")
    movement = dict(design.get("movement") or {})
    if not movement:
        if any(active_network_scopes(design, _ordered_participating_types(dataframe))):
            raise ValueError("Locked movement configuration is required")
        movement = default_movement_config()
    inter_layer = dict(design.get("inter_layer_orders") or {})
    phase_index = 0

    def boundary() -> None:
        if cancellation_check is not None:
            cancellation_check()

    def start_phase(label: str) -> None:
        nonlocal phase_index
        boundary()
        phase_index += 1
        if phase_callback is not None:
            phase_callback(phase_index, 4, label)

    def movement_event(event: dict[str, Any]) -> None:
        if movement_progress_callback is not None:
            movement_progress_callback(dict(event))
        boundary()

    def sequence_event(event: dict[str, Any]) -> None:
        if sequence_progress_callback is not None:
            sequence_progress_callback(dict(event))
        boundary()

    sandbox = sandbox_runtime.NetworkSandbox(verbose=False)
    start_phase("Load agent population")
    summary = sandbox.load_agents_dataframe(dataframe)
    participating_types = _ordered_participating_types(dataframe)

    start_phase("Apply network settings")
    contract_assignments = {
        str(agent_type): normalize_connection_contract(payload)
        for agent_type, payload in dict(design.get("contract_assignments") or {}).items()
    }
    missing = [name for name in participating_types if name not in contract_assignments]
    if missing:
        raise ValueError(
            "Missing locked connection contract assignments for: " + ", ".join(missing)
        )
    for agent_type, payload in contract_assignments.items():
        sandbox.register_connection_contract(
            agent_type, sandbox_runtime.ConnectionContractSpec(**payload)
        )
    logic_assignments = _isolated_logic_assignments(movement)
    inter_layer_specs = [
        _inter_layer_spec(payload, movement)
        for payload in list(inter_layer.get("orders") or [])
    ]
    llm_required = any(
        payload["name"] not in _NO_PROMPT_CONTRACT_NAMES
        for payload in contract_assignments.values()
    ) or any(
        spec.connection_contract is not None
        and spec.connection_contract.name not in _NO_PROMPT_CONTRACT_NAMES
        for spec in inter_layer_specs
    )
    descriptor = sanitize_llm_descriptor(request.get("llm_descriptor"))
    if llm_required and descriptor is None:
        raise ValueError(
            "A locked LLM configuration is required by one or more connection contracts"
        )
    llm_callable = (
        build_network_sandbox_llm_callable(descriptor)
        if llm_required and descriptor is not None
        else None
    )

    start_phase(
        "Isolated and between-type execution"
        if inter_layer_specs
        else "Isolated layer execution"
    )
    common = {
        "participating_types": participating_types,
        "grid_size": int(movement["grid_size"]),
        "llm_callable": llm_callable,
        "batch_size": 20,
        "max_steps": int(movement["max_steps"]),
        "seed": movement.get("seed"),
        "subgrid_size": int(movement["subgrid_size"]),
        "movement_assignments": dict(movement["movement_assignments"]),
        "logic_assignments": logic_assignments,
        "movement_progress_callback": movement_event,
        "sequence_progress_callback": sequence_event,
    }
    if inter_layer_specs:
        result = sandbox.run_execution_plan(
            inter_layer_specs=inter_layer_specs, **common
        )
    else:
        result = sandbox.run_layer_sequence(**common)

    start_phase("Build result package")
    metadata = dict(result.metadata)
    names = [contract_assignments[name]["name"] for name in participating_types]
    distinct_names = list(dict.fromkeys(names))
    metadata["prompt_mode"] = (
        "None"
        if distinct_names and all(
            name in _NO_PROMPT_CONTRACT_NAMES for name in distinct_names
        )
        else distinct_names[0]
        if len(distinct_names) == 1
        else "mixed"
    )
    metadata["contract_assignments"] = copy.deepcopy(contract_assignments)
    metadata["inter_layer_contract_assignments"] = {
        str(spec.order_id): {
            "name": str(spec.connection_contract.name),
            "include_profiles": bool(spec.connection_contract.include_profiles),
            "editable_content": str(spec.connection_contract.editable_content or ""),
        }
        for spec in inter_layer_specs
        if spec.connection_contract is not None
    }
    metadata["inter_layer_order_prompt_modes"] = {
        str(spec.order_id): (
            "None"
            if spec.connection_contract is None
            or spec.connection_contract.name in _NO_PROMPT_CONTRACT_NAMES
            else str(spec.connection_contract.name)
        )
        for spec in inter_layer_specs
    }
    metadata["inter_layer_prompt_modes"] = list(
        metadata["inter_layer_order_prompt_modes"].values()
    )
    metadata["agent_type_summary"] = summary
    boundary()
    return {"result": result, "metadata": metadata, "manifest": manifest}


def build_unified_payload(
    result: sandbox_runtime.SequentialNetworkResult,
    metadata: Mapping[str, Any],
    manifest_payload: Mapping[str, Any],
) -> dict[str, Any]:
    manifest = normalize_agent_grounding_manifest(manifest_payload)
    grounding = {
        int(agent["source_profile_id"]): dict(agent) for agent in manifest["agents"]
    }
    payload = handoff_export.export_sequential_network_result(
        result,
        grid_size=int(metadata.get("grid_size", 0) or 0),
        canvas_width=1400,
        canvas_height=800,
        profile_override_by_agent_id=None,
        grounding_by_agent_id=grounding,
    )
    payload["meta"].update(
        {
            "schema_version": "simulation_network_handoff.v2",
            "run_id": manifest["run_id"],
            "grounding_producer_stage": manifest["producer_stage"],
            "population_fingerprint": manifest["population_fingerprint"],
            "grounding_manifest_fingerprint": manifest["manifest_fingerprint"],
        }
    )
    return payload


def build_run_report(
    metadata: Mapping[str, Any], manifest_payload: Mapping[str, Any]
) -> dict[str, Any]:
    manifest = normalize_agent_grounding_manifest(manifest_payload)
    type_summary: dict[str, int] = {}
    for agent in manifest["agents"]:
        name = str(agent["agent_type"])
        type_summary[name] = type_summary.get(name, 0) + 1
    return {
        "schema_version": "pre_simulation_network_run_report.v1",
        "status": "completed",
        "agent_count": len(manifest["agents"]),
        "type_summary": type_summary,
        "steps_taken": int(metadata.get("steps_taken", 0) or 0),
        "met_pair_count": int(metadata.get("met_pair_count", 0) or 0),
        "connection_edge_count": int(metadata.get("connection_edge_count", 0) or 0),
        "connection_mode": str(metadata.get("connection_mode", "not_applicable") or "not_applicable"),
        "total_decisions": int(metadata.get("total_decisions", 0) or 0),
        "total_accepted": int(metadata.get("total_accepted", 0) or 0),
        "acceptance_rate": metadata.get("acceptance_rate"),
        "llm_request_count": int(metadata.get("llm_request_count", 0) or 0),
        "llm_attempt_count": int(metadata.get("llm_attempt_count", 0) or 0),
        "llm_retry_count": int(metadata.get("llm_retry_count", 0) or 0),
        "llm_repaired_response_count": int(metadata.get("llm_repaired_response_count", 0) or 0),
        "llm_failed_request_count": int(metadata.get("llm_failed_request_count", 0) or 0),
    }


__all__ = [
    "ControlledNetworkShutdown",
    "NetworkSandboxLLMCallable",
    "build_network_sandbox_llm_callable",
    "build_run_report",
    "build_unified_payload",
    "manifest_dataframe",
    "normalize_connection_contract",
    "run_network_request",
    "safe_error",
    "sanitize_llm_descriptor",
]
