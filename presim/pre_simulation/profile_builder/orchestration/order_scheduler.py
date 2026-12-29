"""Ordered, sequential scheduling for Profile Builder population orders.

The existing :mod:`backened_orchesrtator` remains responsible for one
optimizer/builder run.  This module owns only the batch boundary: immutable
order descriptors, one active child controller, failure continuation, and
all-or-none aggregate readiness.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable
from uuid import uuid4


ORDER_SCHEMA_VERSION = "profile_sampler_order.v1"
BATCH_SCHEMA_VERSION = "profile_sampler_batch.v1"
_ORDER_ID_RE = re.compile(r"^O[1-9][0-9]*$")
_SECRET_RE = re.compile(
    r"(?i)(authorization\s*[:=]\s*bearer\s+|api[_ -]?key\s*[:=]\s*)\S+|\bsk-[A-Za-z0-9_-]{8,}\b"
)


class ProfileOrderError(ValueError):
    """Raised when an authored population order is invalid."""


def _safe_error(exc: BaseException) -> str:
    text = " ".join(str(exc).split()) or type(exc).__name__
    return _SECRET_RE.sub("[credential redacted]", text)[:1000]


def _json_copy(value: Any, *, label: str) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ProfileOrderError(
            f"{label} must be JSON-compatible and must not contain NaN"
        ) from exc


def normalize_agent_type(value: Any) -> str:
    if not isinstance(value, str):
        raise ProfileOrderError("agent_type must be a string")
    normalized = " ".join(value.split())
    if not normalized:
        raise ProfileOrderError("agent_type is required")
    if len(normalized) > 100:
        raise ProfileOrderError("agent_type must contain at most 100 characters")
    if any(ord(character) < 32 for character in normalized):
        raise ProfileOrderError("agent_type must not contain control characters")
    return normalized


def _require_mapping(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProfileOrderError(f"{label} must be a JSON object")
    return _json_copy(value, label=label)


def _require_contract(value: Any, *, label: str) -> dict[str, Any]:
    contract = _require_mapping(value, label=label)
    compiled = contract.get("compiled_markdown")
    if not isinstance(compiled, str) or not compiled.strip():
        raise ProfileOrderError(f"{label}.compiled_markdown must be non-empty")
    return contract


def normalize_profile_order(value: Any) -> dict[str, Any]:
    order = _require_mapping(value, label="Profile order")
    if order.get("schema_version") != ORDER_SCHEMA_VERSION:
        raise ProfileOrderError(
            f"Profile order schema_version must be {ORDER_SCHEMA_VERSION!r}"
        )
    order_id = order.get("order_id")
    if not isinstance(order_id, str) or not _ORDER_ID_RE.fullmatch(order_id):
        raise ProfileOrderError("order_id must be O1, O2, ...")
    agent_type = normalize_agent_type(order.get("agent_type"))
    requirements = _require_mapping(order.get("requirements"), label="requirements")
    optimizer_input = _require_mapping(
        requirements.get("optimizer_input"), label="requirements.optimizer_input"
    )
    viability_contract = _require_contract(
        requirements.get("viability_contract"),
        label="requirements.viability_contract",
    )
    rule_review_contract = _require_contract(
        requirements.get("rule_review_contract"),
        label="requirements.rule_review_contract",
    )
    builder_contract = _require_contract(
        requirements.get("builder_contract"),
        label="requirements.builder_contract",
    )
    rules = requirements.get("confirmed_pruning_rules")
    if not isinstance(rules, list):
        raise ProfileOrderError(
            "requirements.confirmed_pruning_rules must be a JSON array"
        )

    return _json_copy(
        {
            "schema_version": ORDER_SCHEMA_VERSION,
            "order_id": order_id,
            "agent_type": agent_type,
            "requirements": {
                "optimizer_input": optimizer_input,
                "viability_contract": viability_contract,
                "rule_review_contract": rule_review_contract,
                "builder_contract": builder_contract,
                "confirmed_pruning_rules": rules,
            },
        },
        label="Profile order",
    )


def build_profile_order(
    *,
    order_id: str,
    agent_type: str,
    optimizer_input: dict[str, Any],
    viability_contract: dict[str, Any],
    rule_review_contract: dict[str, Any],
    builder_contract: dict[str, Any],
    confirmed_pruning_rules: list[dict[str, Any]],
) -> dict[str, Any]:
    return normalize_profile_order(
        {
            "schema_version": ORDER_SCHEMA_VERSION,
            "order_id": order_id,
            "agent_type": agent_type,
            "requirements": {
                "optimizer_input": optimizer_input,
                "viability_contract": viability_contract,
                "rule_review_contract": rule_review_contract,
                "builder_contract": builder_contract,
                "confirmed_pruning_rules": confirmed_pruning_rules,
            },
        }
    )


def normalize_profile_orders(values: Any) -> list[dict[str, Any]]:
    if not isinstance(values, list) or not values:
        raise ProfileOrderError("At least one saved Profile order is required")
    normalized = [normalize_profile_order(value) for value in values]
    order_ids: set[str] = set()
    agent_types: set[str] = set()
    for order in normalized:
        order_id = order["order_id"]
        type_key = order["agent_type"].casefold()
        if order_id in order_ids:
            raise ProfileOrderError(f"Duplicate order_id: {order_id}")
        if type_key in agent_types:
            raise ProfileOrderError(
                f"Duplicate agent_type: {order['agent_type']}"
            )
        order_ids.add(order_id)
        agent_types.add(type_key)
    return _json_copy(normalized, label="Profile orders")


def new_batch_run_id() -> str:
    now = datetime.now(timezone.utc)
    return f"run_{now:%d%m%Y}_{uuid4().hex[:8]}"


@dataclass(slots=True)
class OrderRuntime:
    order: dict[str, Any]
    status: str = "pending"
    child_run_id: str | None = None
    produced_count: int = 0
    error: dict[str, str] | None = None
    result_state: Any | None = None
    stage1_progress_history: list[dict[str, Any]] = field(default_factory=list)
    stage2_progress_history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def requested_count(self) -> int:
        population = self.order["requirements"]["optimizer_input"].get(
            "population", {}
        )
        try:
            return int(population.get("N", 0))
        except (TypeError, ValueError):
            return 0


@dataclass(slots=True)
class ProfileOrderBatchController:
    batch_run_id: str
    orders: list[OrderRuntime]
    llm_descriptors: dict[str, dict[str, Any]]
    controller_factory: Callable[[dict[str, Any], str, str], Any]
    current_order_index: int = 0
    active_order_controller: Any | None = None
    status: str = "planned"
    completed: bool = False

    @property
    def active_runtime(self) -> OrderRuntime | None:
        if self.current_order_index >= len(self.orders):
            return None
        return self.orders[self.current_order_index]

    @property
    def canonical_ready(self) -> bool:
        return bool(self.completed and self.orders) and all(
            runtime.status == "completed" for runtime in self.orders
        )

    def definition_payload(self) -> dict[str, Any]:
        return {
            "schema_version": BATCH_SCHEMA_VERSION,
            "batch_run_id": self.batch_run_id,
            "status": self.status,
            "current_order_index": self.current_order_index,
            "orders": [copy.deepcopy(runtime.order) for runtime in self.orders],
        }


@dataclass(frozen=True, slots=True)
class BatchAdvanceResult:
    event_kind: str
    order_id: str | None
    child_result: Any | None
    batch_complete: bool
    batch_status: str


def create_profile_order_batch(
    orders: list[dict[str, Any]],
    llm_descriptors: dict[str, dict[str, Any]],
    controller_factory: Callable[[dict[str, Any], str, str], Any],
    *,
    batch_run_id: str | None = None,
) -> ProfileOrderBatchController:
    normalized_orders = normalize_profile_orders(orders)
    descriptors = _require_mapping(llm_descriptors, label="LLM descriptors")
    required_roles = {"rule_designer", "viability", "builder"}
    if set(descriptors) != required_roles:
        raise ProfileOrderError(
            "LLM descriptors must contain exactly rule_designer, viability, and builder"
        )
    for role, descriptor in descriptors.items():
        if not isinstance(descriptor, dict) or not descriptor:
            raise ProfileOrderError(f"LLM descriptor {role!r} must be configured")
    if not callable(controller_factory):
        raise ProfileOrderError("controller_factory must be callable")
    return ProfileOrderBatchController(
        batch_run_id=str(batch_run_id or new_batch_run_id()),
        orders=[OrderRuntime(order=order) for order in normalized_orders],
        llm_descriptors=descriptors,
        controller_factory=controller_factory,
    )


def _complete_batch(controller: ProfileOrderBatchController) -> None:
    controller.active_order_controller = None
    controller.completed = True
    controller.status = (
        "completed"
        if all(runtime.status == "completed" for runtime in controller.orders)
        else "failed"
    )


def _mark_remaining_cancelled(controller: ProfileOrderBatchController) -> None:
    for runtime in controller.orders[controller.current_order_index + 1 :]:
        if runtime.status == "pending":
            runtime.status = "cancelled"
            runtime.error = {
                "stage": "scheduler",
                "message": "Batch cancelled before this order started.",
            }


def _record_child_progress(runtime: OrderRuntime, child_result: Any) -> None:
    snapshot = getattr(child_result, "snapshot", None)
    if not isinstance(snapshot, dict):
        return
    snapshot_copy = copy.deepcopy(snapshot)
    phase = str(snapshot_copy.get("phase") or "")
    if phase == "builder_progress":
        return
    history = (
        runtime.stage2_progress_history
        if phase == "stage2_mmr"
        else runtime.stage1_progress_history
    )
    if not history or history[-1] != snapshot_copy:
        history.append(snapshot_copy)


def advance_profile_order_batch(
    controller: ProfileOrderBatchController,
    *,
    advance_child: Callable[..., Any],
    cancel_requested: bool = False,
) -> BatchAdvanceResult:
    if controller.completed:
        return BatchAdvanceResult(
            "idle", None, None, True, controller.status
        )
    runtime = controller.active_runtime
    if runtime is None:
        _complete_batch(controller)
        return BatchAdvanceResult(
            "batch_completed", None, None, True, controller.status
        )

    controller.status = "running"
    order_id = runtime.order["order_id"]
    if cancel_requested and controller.active_order_controller is None:
        runtime.status = "cancelled"
        runtime.error = {
            "stage": "scheduler",
            "message": "Batch cancelled before this order started.",
        }
        _mark_remaining_cancelled(controller)
        controller.current_order_index = len(controller.orders)
        _complete_batch(controller)
        controller.status = "cancelled"
        return BatchAdvanceResult(
            "batch_cancelled", order_id, None, True, controller.status
        )
    if controller.active_order_controller is None:
        child_run_id = f"{controller.batch_run_id}__{order_id.lower()}"
        try:
            child = controller.controller_factory(
                copy.deepcopy(runtime.order),
                controller.batch_run_id,
                child_run_id,
            )
        except Exception as exc:
            runtime.status = "failed"
            runtime.error = {
                "stage": "initialization",
                "message": _safe_error(exc),
            }
            controller.current_order_index += 1
            if controller.current_order_index >= len(controller.orders):
                _complete_batch(controller)
            return BatchAdvanceResult(
                "order_failed", order_id, None, controller.completed, controller.status
            )
        controller.active_order_controller = child
        runtime.child_run_id = child_run_id
        runtime.status = "running"
        return BatchAdvanceResult(
            "order_started", order_id, None, False, controller.status
        )

    try:
        child_result = advance_child(
            controller.active_order_controller,
            cancel_requested=bool(cancel_requested),
        )
    except Exception as exc:
        runtime.status = "failed"
        runtime.error = {
            "stage": str(
                getattr(controller.active_order_controller, "phase", "runtime")
            ),
            "message": _safe_error(exc),
        }
        controller.active_order_controller = None
        controller.current_order_index += 1
        if controller.current_order_index >= len(controller.orders):
            _complete_batch(controller)
        return BatchAdvanceResult(
            "order_failed", order_id, None, controller.completed, controller.status
        )

    _record_child_progress(runtime, child_result)

    if getattr(child_result, "event_kind", None) == "cancelled":
        runtime.status = "cancelled"
        runtime.error = {
            "stage": "scheduler",
            "message": "Order cancelled by the user.",
        }
        _mark_remaining_cancelled(controller)
        controller.active_order_controller = None
        controller.current_order_index = len(controller.orders)
        _complete_batch(controller)
        controller.status = "cancelled"
        return BatchAdvanceResult(
            "batch_cancelled", order_id, child_result, True, controller.status
        )

    if not bool(getattr(child_result, "run_complete", False)):
        return BatchAdvanceResult(
            "order_progress", order_id, child_result, False, controller.status
        )

    child = controller.active_order_controller
    state = getattr(child, "state", None)
    output = getattr(state, "stage1_output", None)
    profiles = list(getattr(output, "profiles", ()) or ())
    runtime.produced_count = len(profiles)
    runtime.result_state = state
    source = str(getattr(output, "source", "") or "")
    valid_count = runtime.produced_count == runtime.requested_count
    builder_errors = list(getattr(state, "builder_errors", []) or [])
    if output is None or source == "stage1_failure" or not valid_count or builder_errors:
        runtime.status = "failed"
        runtime.error = {
            "stage": "completion_validation",
            "message": (
                f"Order produced {runtime.produced_count} of "
                f"{runtime.requested_count} required profiles (source={source or 'none'})."
                + (
                    f" Builder reported {len(builder_errors)} error(s)."
                    if builder_errors
                    else ""
                )
            ),
        }
        event_kind = "order_failed"
    else:
        runtime.status = "completed"
        runtime.error = None
        event_kind = "order_completed"

    controller.active_order_controller = None
    controller.current_order_index += 1
    if controller.current_order_index >= len(controller.orders):
        _complete_batch(controller)
    return BatchAdvanceResult(
        event_kind, order_id, child_result, controller.completed, controller.status
    )


__all__ = [
    "BATCH_SCHEMA_VERSION",
    "ORDER_SCHEMA_VERSION",
    "BatchAdvanceResult",
    "OrderRuntime",
    "ProfileOrderBatchController",
    "ProfileOrderError",
    "advance_profile_order_batch",
    "build_profile_order",
    "create_profile_order_batch",
    "new_batch_run_id",
    "normalize_agent_type",
    "normalize_profile_order",
    "normalize_profile_orders",
]
