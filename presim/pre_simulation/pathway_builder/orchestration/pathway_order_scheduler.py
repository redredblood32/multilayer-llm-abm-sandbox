"""Sequential, type-scoped orders for the Memory/Pathway Builder.

The existing infusion controller remains the authority for one homogeneous
population.  This module owns the boundary around those controllers: immutable
order descriptors, complete type coverage, sequential runtime state, durable
parent-batch state, and all-or-none canonical aggregation.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from pre_simulation.pathway_builder.checkpoints.models import (
    AtomicJsonFile,
    MemoryPathwayProjectStore,
)
from pre_simulation.shared.contracts.agent_grounding_contract import (
    build_agent_grounding_manifest,
    normalize_agent_grounding_manifest,
)
from pre_simulation.shared.contracts.profile_variable_contract import (
    canonical_profile_variables,
    flattened_profile_variable_names,
    profile_schema_fingerprint,
    project_profile_values,
    validate_canonical_pathways,
    validate_selected_groups,
)
from pre_simulation.pathway_builder.algorithms.algo_1_optimise_sample import (
    MAX_SAMPLE_BUDGET,
    SAMPLER_CONTRACT_VERSION,
    maximum_supported_depth,
)


from pre_simulation.pathway_builder.retrieval.openrouter_embeddings import (
    hosted_effective_dimensions, validate_saved_dimensions,
)


ORDER_SCHEMA_VERSION = "memory_pathway_order.v1"
BATCH_SCHEMA_VERSION = "memory_pathway_order_batch.v1"
BATCH_RESULT_SCHEMA_VERSION = "memory_pathway_order_batch_result.v1"
PATHWAY_ORDER_EXECUTION_CONTRACT_VERSION = "pathway_order_execution.v1"
ORDER_ID_PATTERN = re.compile(r"^O([1-9][0-9]*)$")
SHARED_ALGO2_CONFIGURATION_KEYS = {
    "bi_encoder_provider",
    "bi_encoder_model_name",
    "bi_encoder_batch_size",
    "bi_encoder_parallel_requests",
    "bi_encoder_normalize_embeddings",
    "bi_encoder_truncate_dim",
    "bi_encoder_effective_dimensions",
    "bi_encoder_prompt_name",
    "bi_encoder_prompt",
    "bi_encoder_attention",
    "sts_model_name",
    "device",
    "encoder_backend",
}
TERMINAL_BATCH_STATUSES = {"completed", "failed", "cancelled"}
SECRET_PATTERN = re.compile(
    r"(?i)(authorization\s*[:=]\s*bearer\s+|api[_ -]?key\s*[:=]\s*)\S+"
    r"|\bsk-[A-Za-z0-9_-]{8,}\b"
)
SECRET_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "access_token",
    "secret",
    "password",
    "headers",
    "raw_response",
    "raw_responses",
}


class PathwayOrderError(ValueError):
    """Raised when a Pathway Builder order or batch is invalid."""


def _json_copy(value: Any, *, label: str) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise PathwayOrderError(
            f"{label} must be JSON-compatible and must not contain NaN"
        ) from exc


def _required_text(value: Any, *, label: str, max_length: int = 20_000) -> str:
    if not isinstance(value, str):
        raise PathwayOrderError(f"{label} must be a string")
    text = value.strip()
    if not text:
        raise PathwayOrderError(f"{label} must be non-empty")
    if len(text) > max_length:
        raise PathwayOrderError(
            f"{label} must contain at most {max_length} characters"
        )
    return text


def _canonical_hash(value: Any) -> str:
    text = json.dumps(
        _json_copy(value, label="Fingerprint input"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe_error(error: Any) -> str:
    text = " ".join(str(error or "Unknown pathway-order failure").split())
    return SECRET_PATTERN.sub("[credential redacted]", text)[:1000]


def _reject_sensitive_runtime(value: Any, *, path: str = "shared_runtime") -> None:
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key)
            if key.casefold() in SECRET_KEYS:
                raise PathwayOrderError(
                    f"{path}.{key} is not permitted in durable batch state"
                )
            _reject_sensitive_runtime(item, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_sensitive_runtime(item, path=f"{path}[{index}]")


def _normalized_agent_type(value: Any) -> str:
    text = _required_text(value, label="agent_type", max_length=100)
    return " ".join(text.split())


def _profile_variables(profile: Mapping[str, Any]) -> list[str]:
    # Manual CSV/XLSX inspection may still present a flattened row, but a real
    # run is independently checked against its canonical source manifest.
    try:
        return flattened_profile_variable_names(profile)
    except ValueError as exc:
        raise PathwayOrderError(str(exc)) from exc


def source_population_fingerprint(
    profiles: list[Mapping[str, Any]],
    *,
    manifest_fingerprint: str | None = None,
) -> str:
    """Return the canonical source identity used to invalidate stale orders."""
    if isinstance(manifest_fingerprint, str) and manifest_fingerprint.strip():
        return manifest_fingerprint.strip().lower()
    return _canonical_hash([dict(profile) for profile in profiles])


def detect_agent_type_catalog(
    profiles: list[Mapping[str, Any]],
    *,
    manifest_fingerprint: str | None = None,
    source_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Detect first-seen Agent types and validate homogeneous type schemas."""
    if not isinstance(profiles, list) or not profiles:
        raise PathwayOrderError("At least one uploaded Agent profile is required")

    manifest = None
    if source_manifest is not None:
        manifest = normalize_agent_grounding_manifest(dict(source_manifest))
        if manifest["producer_stage"] != "profile_builder":
            raise PathwayOrderError(
                "Pathway variable catalog requires a Profile Builder manifest"
            )
        manifest_fingerprint = manifest["manifest_fingerprint"]
        if len(profiles) != len(manifest["agents"]):
            raise PathwayOrderError(
                "Flattened runtime population does not match the source manifest"
            )
    source_fingerprint = source_population_fingerprint(
        profiles, manifest_fingerprint=manifest_fingerprint
    )
    ordered_keys: list[str] = []
    entries: dict[str, dict[str, Any]] = {}
    canonical_spelling: dict[str, str] = {}

    for position, raw_profile in enumerate(profiles):
        if not isinstance(raw_profile, Mapping):
            raise PathwayOrderError(
                f"Uploaded profile {position + 1} must be an object"
            )
        profile = _json_copy(dict(raw_profile), label="Uploaded profile")
        manifest_agent = manifest["agents"][position] if manifest else None
        if manifest_agent is not None:
            if profile.get("id") != manifest_agent["source_profile_id"]:
                raise PathwayOrderError(
                    f"Runtime profile {position + 1} source_profile_id changed"
                )
            if str(profile.get("element_id")) != manifest_agent["element_id"]:
                raise PathwayOrderError(
                    f"Runtime profile {position + 1} element_id changed"
                )
            if str(profile.get("agent_type")) != manifest_agent["agent_type"]:
                raise PathwayOrderError(
                    f"Runtime profile {position + 1} agent_type changed"
                )
            variables = canonical_profile_variables(
                manifest_agent["profile"], minimum=2
            )
            try:
                projected = project_profile_values(profile, variables)
            except ValueError as exc:
                raise PathwayOrderError(str(exc)) from exc
            if projected != manifest_agent["profile"]:
                raise PathwayOrderError(
                    f"Runtime profile {position + 1} values changed from the manifest"
                )
        else:
            variables = _profile_variables(profile)
        agent_type = _normalized_agent_type(profile.get("agent_type"))
        type_key = agent_type.casefold()
        previous_spelling = canonical_spelling.get(type_key)
        if previous_spelling is not None and previous_spelling != agent_type:
            raise PathwayOrderError(
                "Agent types differing only by case are ambiguous: "
                f"{previous_spelling!r} and {agent_type!r}"
            )
        canonical_spelling[type_key] = agent_type
        if len(variables) < 2:
            raise PathwayOrderError(
                f"Agent type {agent_type!r} requires at least two profile variables"
            )
        variable_key_set = {variable.casefold() for variable in variables}

        entry = entries.get(type_key)
        if entry is None:
            ordered_keys.append(type_key)
            entry = {
                "agent_type": agent_type,
                "agent_count": 0,
                "variable_names": variables,
                "_variable_key_set": variable_key_set,
                "profile_positions": [],
                "source_profile_ids": [],
            }
            entries[type_key] = entry
        elif entry["_variable_key_set"] != variable_key_set:
            expected = entry["variable_names"]
            raise PathwayOrderError(
                f"Agents of type {agent_type!r} do not share one profile schema; "
                f"expected {expected!r}, received {variables!r}"
            )

        entry["agent_count"] += 1
        entry["profile_positions"].append(position)
        entry["source_profile_ids"].append(profile.get("id"))

    types: list[dict[str, Any]] = []
    for type_key in ordered_keys:
        entry = entries[type_key]
        variable_names = list(entry["variable_names"])
        type_schema_fingerprint = profile_schema_fingerprint(
            entry["agent_type"], variable_names
        )
        types.append(
            {
                "agent_type": entry["agent_type"],
                "agent_count": int(entry["agent_count"]),
                "variable_names": variable_names,
                "variable_count": len(variable_names),
                "maximum_depth": maximum_supported_depth(len(variable_names)),
                "type_schema_fingerprint": type_schema_fingerprint,
                "profile_positions": list(entry["profile_positions"]),
                "source_profile_ids": list(entry["source_profile_ids"]),
            }
        )

    return _json_copy(
        {
            "source_manifest_fingerprint": source_fingerprint,
            "agent_count": len(profiles),
            "type_count": len(types),
            "types": types,
        },
        label="Detected Agent type catalogue",
    )


def _normalized_requirements(value: Any, *, variable_count: int | None = None) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PathwayOrderError("requirements must be an object")
    payload = _json_copy(dict(value), label="Pathway order requirements")
    required_keys = {
        "focus_lens",
        "sample_budget",
        "max_depth_ceiling",
        "calibration_fraction",
        "pathway_combination_batch_size",
        "algo2_settings",
    }
    if set(payload) != required_keys:
        raise PathwayOrderError(
            "requirements must contain exactly "
            + ", ".join(sorted(required_keys))
        )
    focus_lens = _required_text(payload["focus_lens"], label="focus_lens")
    try:
        sample_budget = int(payload["sample_budget"])
        max_depth = int(payload["max_depth_ceiling"])
        calibration_fraction = float(payload["calibration_fraction"])
        combination_batch = int(payload["pathway_combination_batch_size"])
    except (TypeError, ValueError) as exc:
        raise PathwayOrderError("Pathway order numeric settings are invalid") from exc
    if sample_budget < 1 or sample_budget > MAX_SAMPLE_BUDGET:
        raise PathwayOrderError(
            f"sample_budget must be between 1 and {MAX_SAMPLE_BUDGET}"
        )
    if max_depth < 2:
        raise PathwayOrderError("max_depth_ceiling must be at least 2")
    if variable_count is not None:
        supported_depth = maximum_supported_depth(variable_count)
        if max_depth > supported_depth:
            raise PathwayOrderError(
                f"max_depth_ceiling must not exceed the profile variable count "
                f"({variable_count})"
            )
    if not 0.01 <= calibration_fraction <= 1.0:
        raise PathwayOrderError(
            "calibration_fraction must be between 0.01 and 1.0"
        )
    if combination_batch < 1 or combination_batch > 100:
        raise PathwayOrderError(
            "pathway_combination_batch_size must be between 1 and 100"
        )
    algo2_settings = payload["algo2_settings"]
    if not isinstance(algo2_settings, Mapping):
        raise PathwayOrderError("algo2_settings must be an object")
    algo2 = _json_copy(dict(algo2_settings), label="algo2_settings")
    if type(algo2.get("population_qwen_only", False)) is not bool:
        raise PathwayOrderError("population_qwen_only must be a boolean")
    from pre_simulation.pathway_builder.algorithms.depth_stopping import validate_stopping_settings, LEGACY_DEPTH_STOP_RULE
    validate_stopping_settings(algo2.get("depth_stop_rule", LEGACY_DEPTH_STOP_RULE),
                               algo2.get("novelty_yield_threshold", 0.30),
                               algo2.get("depth_patience", 1))
    forbidden = sorted(set(algo2) & SHARED_ALGO2_CONFIGURATION_KEYS)
    if forbidden:
        raise PathwayOrderError(
            "Embedding/runtime configuration belongs to the shared batch, "
            f"not an order: {forbidden}"
        )
    lower = float(algo2.get("theta_mu", 0.0))
    upper = float(algo2.get("theta_mu_upper", 1.0))
    if not 0.0 <= lower <= upper <= 1.0:
        raise PathwayOrderError(
            "algo2 similarity thresholds must satisfy 0 <= theta_mu "
            "<= theta_mu_upper <= 1"
        )
    if int(algo2.get("max_reasonings_per_group", 1) or 1) < 1:
        raise PathwayOrderError(
            "algo2 max_reasonings_per_group must be at least 1"
        )
    return {
        "focus_lens": focus_lens,
        "sample_budget": sample_budget,
        "max_depth_ceiling": max_depth,
        "calibration_fraction": calibration_fraction,
        "pathway_combination_batch_size": combination_batch,
        "algo2_settings": algo2,
    }


def normalize_pathway_order(
    value: Any,
    *,
    catalog_entry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PathwayOrderError("Pathway order must be an object")
    payload = _json_copy(dict(value), label="Pathway order")
    if payload.get("schema_version") != ORDER_SCHEMA_VERSION:
        raise PathwayOrderError(
            f"schema_version must be {ORDER_SCHEMA_VERSION!r}"
        )
    order_id = payload.get("order_id")
    if not isinstance(order_id, str) or ORDER_ID_PATTERN.fullmatch(order_id) is None:
        raise PathwayOrderError("order_id must be O1, O2, ...")
    agent_type = _normalized_agent_type(payload.get("agent_type"))
    source_fingerprint = _required_text(
        payload.get("source_manifest_fingerprint"),
        label="source_manifest_fingerprint",
        max_length=128,
    ).lower()
    schema_fingerprint = _required_text(
        payload.get("type_schema_fingerprint"),
        label="type_schema_fingerprint",
        max_length=128,
    ).lower()
    try:
        agent_count = int(payload.get("agent_count"))
    except (TypeError, ValueError) as exc:
        raise PathwayOrderError("agent_count must be an integer") from exc
    if agent_count < 1:
        raise PathwayOrderError("agent_count must be at least 1")

    variable_count = None
    if catalog_entry is not None:
        expected_type = _normalized_agent_type(catalog_entry.get("agent_type"))
        if agent_type != expected_type:
            raise PathwayOrderError(
                f"Order agent_type {agent_type!r} does not match {expected_type!r}"
            )
        if agent_count != int(catalog_entry.get("agent_count", 0)):
            raise PathwayOrderError(
                f"Order agent_count is stale for type {agent_type!r}"
            )
        if schema_fingerprint != str(
            catalog_entry.get("type_schema_fingerprint") or ""
        ).lower():
            raise PathwayOrderError(
                f"Order profile schema is stale for type {agent_type!r}"
            )
        variable_count = int(catalog_entry.get("variable_count", 0) or 0)

    requirements = _normalized_requirements(
        payload.get("requirements"),
        variable_count=variable_count,
    )
    return _json_copy(
        {
            "schema_version": ORDER_SCHEMA_VERSION,
            "order_id": order_id,
            "agent_type": agent_type,
            "source_manifest_fingerprint": source_fingerprint,
            "type_schema_fingerprint": schema_fingerprint,
            "agent_count": agent_count,
            "requirements": requirements,
        },
        label="Pathway order",
    )


def build_pathway_order(
    *,
    order_id: str,
    agent_type: str,
    source_manifest_fingerprint: str,
    type_schema_fingerprint: str,
    agent_count: int,
    requirements: Mapping[str, Any],
    catalog_entry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return normalize_pathway_order(
        {
            "schema_version": ORDER_SCHEMA_VERSION,
            "order_id": order_id,
            "agent_type": agent_type,
            "source_manifest_fingerprint": source_manifest_fingerprint,
            "type_schema_fingerprint": type_schema_fingerprint,
            "agent_count": agent_count,
            "requirements": dict(requirements),
        },
        catalog_entry=catalog_entry,
    )


def validate_complete_order_coverage(
    orders: Any,
    catalog: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not isinstance(orders, list) or not orders:
        raise PathwayOrderError("At least one saved Pathway order is required")
    catalog_payload = _json_copy(dict(catalog), label="Agent type catalogue")
    catalog_entries = list(catalog_payload.get("types") or [])
    source_fingerprint = str(
        catalog_payload.get("source_manifest_fingerprint") or ""
    ).lower()
    by_type = {
        _normalized_agent_type(entry.get("agent_type")).casefold(): entry
        for entry in catalog_entries
    }
    normalized: list[dict[str, Any]] = []
    seen_types: set[str] = set()
    id_numbers: list[int] = []
    for raw_order in orders:
        raw_type = (
            raw_order.get("agent_type")
            if isinstance(raw_order, Mapping)
            else None
        )
        type_key = _normalized_agent_type(raw_type).casefold()
        if type_key not in by_type:
            raise PathwayOrderError(
                f"Order references unknown Agent type: {raw_type!r}"
            )
        order = normalize_pathway_order(
            raw_order,
            catalog_entry=by_type[type_key],
        )
        if order["source_manifest_fingerprint"] != source_fingerprint:
            raise PathwayOrderError(
                f"Order {order['order_id']} belongs to a different upload"
            )
        if type_key in seen_types:
            raise PathwayOrderError(
                f"Duplicate Pathway order for Agent type {order['agent_type']!r}"
            )
        seen_types.add(type_key)
        id_numbers.append(int(ORDER_ID_PATTERN.fullmatch(order["order_id"]).group(1)))
        normalized.append(order)
    expected_types = set(by_type)
    if seen_types != expected_types:
        missing = [
            entry["agent_type"]
            for entry in catalog_entries
            if entry["agent_type"].casefold() not in seen_types
        ]
        raise PathwayOrderError(
            f"Every detected Agent type requires one order; missing={missing}"
        )
    if sorted(id_numbers) != list(range(1, len(normalized) + 1)):
        raise PathwayOrderError(
            "Pathway order identities must form O1 through On without gaps"
        )
    return _json_copy(normalized, label="Pathway orders")


def new_pathway_batch_run_id() -> str:
    now = datetime.now(timezone.utc)
    return f"mp_batch_{now:%d%m%Y}_{uuid4().hex[:8]}"


def create_pathway_order_batch(
    *,
    orders: list[Mapping[str, Any]],
    catalog: Mapping[str, Any],
    source_run_id: str | None,
    shared_runtime: Mapping[str, Any],
    batch_run_id: str | None = None,
) -> dict[str, Any]:
    normalized_orders = validate_complete_order_coverage(orders, catalog)
    runtime = _json_copy(dict(shared_runtime), label="Shared Pathway runtime")
    _reject_sensitive_runtime(runtime)
    return {
        "schema_version": BATCH_SCHEMA_VERSION,
        "batch_run_id": str(batch_run_id or new_pathway_batch_run_id()),
        "source_run_id": str(source_run_id or ""),
        "source_manifest_fingerprint": str(
            catalog.get("source_manifest_fingerprint") or ""
        ),
        "status": "planned",
        "current_order_index": 0,
        "orders": [
            {
                "order": order,
                "status": "pending",
                "child_run_id": None,
                "produced_count": 0,
                "error": None,
                "rows": [],
                "normalized_rows": [],
                "execution_contract": None,
            }
            for order in normalized_orders
        ],
        "shared_runtime": runtime,
        "created_at": datetime.now(timezone.utc).replace(
            microsecond=0
        ).isoformat(),
    }


def current_order_runtime(batch: Mapping[str, Any]) -> dict[str, Any] | None:
    runtimes = list(batch.get("orders") or [])
    index = int(batch.get("current_order_index", 0) or 0)
    if index < 0 or index >= len(runtimes):
        return None
    return runtimes[index]


def mark_current_order_running(
    batch: dict[str, Any],
    *,
    child_run_id: str,
) -> dict[str, Any]:
    runtime = current_order_runtime(batch)
    if runtime is None or runtime.get("status") != "pending":
        raise PathwayOrderError("No pending Pathway order is available")
    runtime["status"] = "running"
    runtime["child_run_id"] = _required_text(
        child_run_id, label="child_run_id", max_length=128
    )
    batch["status"] = "running"
    return batch


def _advance_batch_cursor(batch: dict[str, Any]) -> None:
    batch["current_order_index"] = int(
        batch.get("current_order_index", 0) or 0
    ) + 1
    if batch["current_order_index"] >= len(batch.get("orders") or []):
        batch["status"] = (
            "completed"
            if all(
                runtime.get("status") == "completed"
                for runtime in batch.get("orders") or []
            )
            else "failed"
        )


def complete_current_order(
    batch: dict[str, Any],
    *,
    rows: list[Mapping[str, Any]],
    normalized_rows: list[Mapping[str, Any]] | None = None,
    execution_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    runtime = current_order_runtime(batch)
    if runtime is None or runtime.get("status") != "running":
        raise PathwayOrderError("No running Pathway order can be completed")
    clean_rows = _json_copy(rows, label="Completed Pathway rows")
    expected = int(runtime["order"]["agent_count"])
    if len(clean_rows) != expected:
        raise PathwayOrderError(
            f"Order {runtime['order']['order_id']} produced {len(clean_rows)} "
            f"of {expected} required Agents"
        )
    runtime["rows"] = clean_rows
    runtime["normalized_rows"] = _json_copy(
        normalized_rows or [], label="Completed normalized rows"
    )
    if not isinstance(execution_contract, Mapping):
        raise PathwayOrderError(
            "Completed Pathway orders require an execution contract"
        )
    runtime["execution_contract"] = _json_copy(
        dict(execution_contract), label="Pathway execution contract"
    )
    runtime["produced_count"] = len(clean_rows)
    runtime["status"] = "completed"
    runtime["error"] = None
    _advance_batch_cursor(batch)
    return batch


def _validate_order_execution_contract(
    runtime: Mapping[str, Any],
    source: Mapping[str, Any],
) -> None:
    """Prove the internal sampler/generation audit before aggregation.

    The proof stays in parent-batch state and is deliberately not copied into
    the manifest, detailed CSV, simulation-ready CSV, or downstream bundle.
    """
    order = dict(runtime.get("order") or {})
    agent_type = str(order.get("agent_type") or "")
    source_agents = [
        agent
        for agent in list(source.get("agents") or [])
        if str(agent.get("agent_type") or "") == agent_type
    ]
    if len(source_agents) != int(order.get("agent_count", 0) or 0):
        raise PathwayOrderError(
            f"Order {order.get('order_id')} source population changed"
        )
    variable_names = canonical_profile_variables(
        source_agents[0]["profile"], minimum=2
    )
    expected_keys = {name.casefold() for name in variable_names}
    for source_agent in source_agents[1:]:
        actual = canonical_profile_variables(source_agent["profile"], minimum=2)
        if {name.casefold() for name in actual} != expected_keys:
            raise PathwayOrderError(
                f"Order {order.get('order_id')} source profile schemas drifted"
            )
    expected_schema_fingerprint = profile_schema_fingerprint(
        agent_type, variable_names
    )
    if expected_schema_fingerprint != str(
        order.get("type_schema_fingerprint") or ""
    ):
        raise PathwayOrderError(
            f"Order {order.get('order_id')} schema fingerprint changed"
        )

    contract = runtime.get("execution_contract")
    if not isinstance(contract, Mapping):
        raise PathwayOrderError(
            f"Order {order.get('order_id')} is missing its execution contract"
        )
    if contract.get("schema_version") != PATHWAY_ORDER_EXECUTION_CONTRACT_VERSION:
        raise PathwayOrderError(
            f"Order {order.get('order_id')} execution contract is unsupported"
        )
    if str(contract.get("schema_fingerprint") or "") != expected_schema_fingerprint:
        raise PathwayOrderError(
            f"Order {order.get('order_id')} sampler schema fingerprint drifted"
        )
    # JSON storage can reorder profile keys without changing the sampler schema.
    if sorted(contract.get("variable_names") or []) != sorted(variable_names):
        raise PathwayOrderError(
            f"Order {order.get('order_id')} sampler variables drifted"
        )

    try:
        calibrated_depth = int(contract.get("calibrated_depth"))
    except (TypeError, ValueError) as exc:
        raise PathwayOrderError(
            f"Order {order.get('order_id')} calibrated depth is missing"
        ) from exc
    maximum_depth = int(order["requirements"]["max_depth_ceiling"])
    if calibrated_depth < 2 or calibrated_depth > maximum_depth:
        raise PathwayOrderError(
            f"Order {order.get('order_id')} calibrated depth is invalid"
        )
    selected_by_depth = dict(contract.get("selected_groups_by_depth") or {})
    sampler_by_depth = dict(contract.get("sampler_results_by_depth") or {})
    coverage_by_depth = dict(contract.get("generation_coverage_by_depth") or {})
    expected_depth_keys = {str(depth) for depth in range(2, calibrated_depth + 1)}
    if (
        set(map(str, selected_by_depth)) != expected_depth_keys
        or set(map(str, sampler_by_depth)) != expected_depth_keys
        or set(map(str, coverage_by_depth)) != expected_depth_keys
    ):
        raise PathwayOrderError(
            f"Order {order.get('order_id')} execution depths are incomplete"
        )

    expected_agent_ids = {
        str(agent["source_profile_id"]) for agent in source_agents
    }
    for depth in range(2, calibrated_depth + 1):
        key = str(depth)
        selected = validate_selected_groups(
            selected_by_depth[key],
            variable_names,
            depth=depth,
            require_nonempty=True,
        )
        sampler = dict(sampler_by_depth[key] or {})
        if sampler.get("contract_version") != SAMPLER_CONTRACT_VERSION:
            raise PathwayOrderError(
                f"Order {order.get('order_id')} depth {depth} sampler contract changed"
            )
        if str(sampler.get("schema_fingerprint") or "") != expected_schema_fingerprint:
            raise PathwayOrderError(
                f"Order {order.get('order_id')} depth {depth} sampler schema drifted"
            )
        sampler_groups = validate_selected_groups(
            sampler.get("selected_groups") or [],
            variable_names,
            depth=depth,
            require_nonempty=True,
        )
        if sampler_groups != selected:
            raise PathwayOrderError(
                f"Order {order.get('order_id')} depth {depth} sampler groups disagree"
            )
        selected_count = len(selected)
        if (
            int(sampler.get("depth", 0) or 0) != depth
            or int(sampler.get("selected_count", 0) or 0) != selected_count
            or len(list(sampler.get("selected_ranks") or [])) != selected_count
            or int(sampler.get("overlap_units", -1))
            < int(sampler.get("lower_bound_units", 0) or 0)
            or int(sampler.get("optimality_gap_units", -1))
            != int(sampler.get("overlap_units", 0) or 0)
            - int(sampler.get("lower_bound_units", 0) or 0)
        ):
            raise PathwayOrderError(
                f"Order {order.get('order_id')} depth {depth} sampler diagnostics are invalid"
            )
        coverage = dict(coverage_by_depth[key] or {})
        if set(map(str, coverage)) != expected_agent_ids:
            raise PathwayOrderError(
                f"Order {order.get('order_id')} depth {depth} generation coverage is incomplete"
            )
        for agent_id, diagnostic in coverage.items():
            item = dict(diagnostic or {})
            if (
                item.get("status") != "parsed"
                or int(item.get("expected_count", -1)) != selected_count
                or int(item.get("accepted_count", -1)) != selected_count
                or int(item.get("missing_count", -1)) != 0
                or list(item.get("missing_groups") or [])
            ):
                raise PathwayOrderError(
                    f"Order {order.get('order_id')} depth {depth} Agent {agent_id} "
                    "has incomplete generation coverage"
                )


def fail_current_order(
    batch: dict[str, Any],
    *,
    stage: str,
    error: Any,
) -> dict[str, Any]:
    runtime = current_order_runtime(batch)
    if runtime is None or runtime.get("status") not in {"pending", "running"}:
        raise PathwayOrderError("No active Pathway order can be failed")
    runtime["status"] = "failed"
    runtime["produced_count"] = 0
    runtime["rows"] = []
    runtime["normalized_rows"] = []
    runtime["execution_contract"] = None
    runtime["error"] = {
        "stage": _required_text(stage, label="failure stage", max_length=100),
        "message": _safe_error(error),
    }
    _advance_batch_cursor(batch)
    return batch


def pause_current_order(
    batch: dict[str, Any],
    *,
    stage: str,
    error: Any,
) -> dict[str, Any]:
    """Record a recoverable child failure without advancing the batch cursor."""
    runtime = current_order_runtime(batch)
    if runtime is None or runtime.get("status") != "running":
        raise PathwayOrderError("No running Pathway order can be paused")
    runtime["error"] = {
        "stage": _required_text(stage, label="failure stage", max_length=100),
        "message": _safe_error(error),
    }
    batch["status"] = "running"
    return batch


def reopen_failed_order(batch: dict[str, Any], *, child_run_id: str) -> dict[str, Any]:
    """Reopen one legacy terminal failure after checkpoint lineage is verified."""
    if batch.get("status") != "failed":
        raise PathwayOrderError("Only a failed Pathway batch can be reopened")
    matches = [
        (index, runtime)
        for index, runtime in enumerate(batch.get("orders") or [])
        if runtime.get("status") == "failed"
        and str(runtime.get("child_run_id") or "") == str(child_run_id)
    ]
    if len(matches) != 1:
        raise PathwayOrderError("Failed Pathway order does not match the checkpoint")
    index, runtime = matches[0]
    batch["current_order_index"] = index
    batch["status"] = "running"
    runtime["status"] = "running"
    runtime["error"] = None
    return batch


def cancel_pathway_order_batch(
    batch: dict[str, Any],
    *,
    reason: str = "Cancelled by the user",
) -> dict[str, Any]:
    message = _safe_error(reason)
    for runtime in batch.get("orders") or []:
        if runtime.get("status") in {"pending", "running"}:
            runtime["status"] = "cancelled"
            runtime["error"] = {"stage": "cancelled", "message": message}
    batch["status"] = "cancelled"
    batch["current_order_index"] = len(batch.get("orders") or [])
    return batch


def batch_is_terminal(batch: Mapping[str, Any]) -> bool:
    return str(batch.get("status") or "") in TERMINAL_BATCH_STATUSES


def batch_canonical_ready(batch: Mapping[str, Any]) -> bool:
    runtimes = list(batch.get("orders") or [])
    return (
        bool(runtimes)
        and batch.get("status") == "completed"
        and all(runtime.get("status") == "completed" for runtime in runtimes)
    )


def aggregate_pathway_order_batch(
    *,
    batch: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Build one source-ordered canonical population from completed children."""
    if not batch_canonical_ready(batch):
        raise PathwayOrderError(
            "Canonical aggregation requires every Pathway order to complete"
        )
    source = normalize_agent_grounding_manifest(dict(source_manifest))
    if source["producer_stage"] != "profile_builder":
        raise PathwayOrderError(
            "Pathway order aggregation requires a Profile Builder manifest"
        )
    if (
        str(batch.get("source_manifest_fingerprint") or "")
        != source["manifest_fingerprint"]
    ):
        raise PathwayOrderError(
            "Pathway batch source manifest fingerprint does not match"
        )

    rows_by_id: dict[int, dict[str, Any]] = {}
    shared_settings = (batch.get("shared_runtime") or {}).get("shared_algo2_settings") or {}
    effective_width = hosted_effective_dimensions(
        shared_settings.get("bi_encoder_provider"),
        shared_settings.get("bi_encoder_model_name"),
        shared_settings.get("bi_encoder_truncate_dim", 0),
    )
    validate_saved_dimensions(shared_settings, "bi_encoder_effective_dimensions", effective_width)
    order_summaries: list[dict[str, Any]] = []
    for runtime in batch.get("orders") or []:
        order = runtime["order"]
        if runtime.get("status") != "completed":
            raise PathwayOrderError(
                f"Order {order['order_id']} is not completed"
            )
        _validate_order_execution_contract(runtime, source)
        validate_saved_dimensions(runtime["execution_contract"], "bi_encoder_effective_dimensions", effective_width)
        for raw_row in runtime.get("rows") or []:
            row = _json_copy(raw_row, label="Pathway output row")
            try:
                profile_id = int(row.get("id"))
            except (TypeError, ValueError) as exc:
                raise PathwayOrderError(
                    f"Order {order['order_id']} produced an invalid profile id"
                ) from exc
            if profile_id in rows_by_id:
                raise PathwayOrderError(
                    f"Duplicate Pathway result for source_profile_id {profile_id}"
                )
            if str(row.get("agent_type")) != order["agent_type"]:
                raise PathwayOrderError(
                    f"Order {order['order_id']} produced cross-type output"
                )
            rows_by_id[profile_id] = row
        order_summaries.append(
            {
                "order_id": order["order_id"],
                "agent_type": order["agent_type"],
                "child_run_id": runtime.get("child_run_id"),
                "requested_count": int(order["agent_count"]),
                "produced_count": int(runtime.get("produced_count", 0) or 0),
                "status": runtime["status"],
            }
        )
        if effective_width is not None and "bi_encoder_effective_dimensions" in runtime["execution_contract"]:
            order_summaries[-1]["bi_encoder_effective_dimensions"] = effective_width

    source_ids = {
        int(agent["source_profile_id"]) for agent in source["agents"]
    }
    if set(rows_by_id) != source_ids:
        raise PathwayOrderError(
            "Pathway batch population mismatch; "
            f"missing={sorted(source_ids - set(rows_by_id))}, "
            f"extra={sorted(set(rows_by_id) - source_ids)}"
        )

    agents: list[dict[str, Any]] = []
    ordered_rows: list[dict[str, Any]] = []
    for source_agent in source["agents"]:
        profile_id = int(source_agent["source_profile_id"])
        row = rows_by_id[profile_id]
        try:
            profile = json.loads(str(row.get("vars_and_values") or ""))
            pathways = json.loads(str(row.get("pathways") or "[]"))
        except json.JSONDecodeError as exc:
            raise PathwayOrderError(
                f"Invalid structured Pathway result for {source_agent['element_id']}"
            ) from exc
        if profile != source_agent["profile"]:
            raise PathwayOrderError(
                f"Profile changed during enrichment for {source_agent['element_id']}"
            )
        if str(row.get("element_id")) != source_agent["element_id"]:
            raise PathwayOrderError(
                f"element_id changed during enrichment for {source_agent['element_id']}"
            )
        if str(row.get("agent_type")) != source_agent["agent_type"]:
            raise PathwayOrderError(
                f"agent_type changed during enrichment for {source_agent['element_id']}"
            )
        try:
            normalized_pathways = validate_canonical_pathways(
                pathways,
                canonical_profile_variables(source_agent["profile"]),
                max_reasonings_per_group=None,
            )
        except ValueError as exc:
            raise PathwayOrderError(
                f"Invalid canonical pathways for {source_agent['element_id']}: {exc}"
            ) from exc
        agents.append(
            {
                **source_agent,
                "pathways": normalized_pathways,
            }
        )
        ordered_rows.append(row)

    manifest = build_agent_grounding_manifest(
        run_id=source["run_id"],
        producer_stage="memory_pathway",
        source_manifest_fingerprint=source["manifest_fingerprint"],
        agents=agents,
    )
    result = {
        "schema_version": BATCH_RESULT_SCHEMA_VERSION,
        "batch_run_id": str(batch.get("batch_run_id") or ""),
        "status": "completed",
        "source_manifest_fingerprint": source["manifest_fingerprint"],
        "agent_count": len(agents),
        "orders": order_summaries,
    }
    return _json_copy(
        {
            "manifest": manifest,
            "rows": ordered_rows,
            "batch_result": result,
        },
        label="Aggregated Pathway order batch",
    )


class PathwayOrderBatchStore:
    """Atomically persist parent batch state beside existing child runs."""

    def __init__(self, project_store: MemoryPathwayProjectStore):
        if not isinstance(project_store, MemoryPathwayProjectStore):
            raise TypeError("project_store must be MemoryPathwayProjectStore")
        self.project_store = project_store

    def batch_dir(self, project_id: str, batch_run_id: str) -> Path:
        clean = _required_text(
            batch_run_id, label="batch_run_id", max_length=128
        )
        if "/" in clean or "\\" in clean or clean in {".", ".."}:
            raise PathwayOrderError("Unsafe batch_run_id")
        directory_name = str(
            getattr(self.project_store, "order_batch_dirname", "pathway_order_batches")
        )
        return self.project_store.project_dir(project_id) / directory_name / clean

    def save(self, project_id: str, batch: Mapping[str, Any]) -> Path:
        payload = _json_copy(dict(batch), label="Pathway order batch")
        batch_run_id = _required_text(
            payload.get("batch_run_id"),
            label="batch_run_id",
            max_length=128,
        )
        directory = self.batch_dir(project_id, batch_run_id)
        directory.mkdir(parents=True, exist_ok=True)
        batch_path = directory / "batch.json"
        AtomicJsonFile(batch_path).write(payload)
        directory_name = str(
            getattr(self.project_store, "order_batch_dirname", "pathway_order_batches")
        )
        AtomicJsonFile(
            self.project_store.project_dir(project_id)
            / directory_name
            / "active.json"
        ).write(
            {
                "schema_version": BATCH_SCHEMA_VERSION,
                "batch_run_id": batch_run_id,
                "status": payload.get("status"),
            }
        )
        return batch_path

    def load(self, project_id: str, batch_run_id: str) -> dict[str, Any]:
        payload = AtomicJsonFile(
            self.batch_dir(project_id, batch_run_id) / "batch.json"
        ).read()
        if payload.get("schema_version") != BATCH_SCHEMA_VERSION:
            raise RuntimeError("Unsupported Pathway order batch schema")
        return _json_copy(payload, label="Stored Pathway order batch")

    def load_active(self, project_id: str) -> dict[str, Any] | None:
        directory_name = str(
            getattr(self.project_store, "order_batch_dirname", "pathway_order_batches")
        )
        pointer_path = (
            self.project_store.project_dir(project_id)
            / directory_name
            / "active.json"
        )
        if not pointer_path.is_file():
            return None
        pointer = AtomicJsonFile(pointer_path).read()
        return self.load(project_id, pointer.get("batch_run_id"))


__all__ = [
    "BATCH_RESULT_SCHEMA_VERSION",
    "BATCH_SCHEMA_VERSION",
    "ORDER_SCHEMA_VERSION",
    "PATHWAY_ORDER_EXECUTION_CONTRACT_VERSION",
    "PathwayOrderBatchStore",
    "PathwayOrderError",
    "aggregate_pathway_order_batch",
    "batch_canonical_ready",
    "batch_is_terminal",
    "build_pathway_order",
    "cancel_pathway_order_batch",
    "complete_current_order",
    "create_pathway_order_batch",
    "current_order_runtime",
    "detect_agent_type_catalog",
    "fail_current_order",
    "mark_current_order_running",
    "pause_current_order",
    "reopen_failed_order",
    "normalize_pathway_order",
    "source_population_fingerprint",
    "validate_complete_order_coverage",
]
