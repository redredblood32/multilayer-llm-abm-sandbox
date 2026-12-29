from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable


ElementIdentityKey = tuple[str, Any]
VisitKey = tuple[str, int, ElementIdentityKey]


def _element_identity_key(value: Any) -> ElementIdentityKey:
    value_type = type(value)
    return (
        f"{value_type.__module__}.{value_type.__qualname__}",
        value,
    )


def _same_element_id(left: Any, right: Any) -> bool:
    return type(left) is type(right) and bool(left == right)


def _clean_string(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    return text or None


def _clean_color(value: Any) -> str | None:
    text = _clean_string(value)
    return text.lower() if text is not None else None


def _clean_layer_id(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _clean_element_id(value: Any) -> Any | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    normalized = value.strip() if isinstance(value, str) else value
    if isinstance(normalized, str) and not normalized:
        return None
    try:
        hash(normalized)
    except TypeError:
        return None
    return normalized


def _natural_element_id_key(value: Any) -> tuple[tuple[tuple[int, Any], ...], str]:
    natural_parts = tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", str(value))
    )
    value_type = type(value)
    type_tag = f"{value_type.__module__}.{value_type.__qualname__}"
    return natural_parts, type_tag


def _clean_agent_ids(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    raw_values = (
        list(value)
        if isinstance(value, (list, tuple, set))
        else [value]
    )
    deduplicated: dict[ElementIdentityKey, Any] = {}
    for raw_agent_id in raw_values:
        agent_id = _clean_element_id(raw_agent_id)
        if agent_id is None:
            continue
        deduplicated.setdefault(_element_identity_key(agent_id), agent_id)
    return tuple(sorted(deduplicated.values(), key=_natural_element_id_key))


@dataclass(frozen=True)
class ConditionalStage:
    stage_index: int
    action: str
    layer_id: int | None = None
    trigger_color: str | None = None
    agent_type: str | None = None
    agent_ids: tuple[Any, ...] = ()
    generator_id: Any | None = None

    @property
    def is_generator_stage(self) -> bool:
        return self.generator_id is not None


@dataclass(frozen=True)
class ConditionalFlow:
    flow_id: str
    stages: tuple[ConditionalStage, ...]


@dataclass(frozen=True)
class ConditionalMatchAccessors:
    get_element: Callable[[Any], Any]
    is_active: Callable[[Any], bool]
    is_terminal: Callable[[Any], bool]
    get_agent_color: Callable[[Any], str | None]
    element_in_layer: Callable[[Any, int], bool]


class ConditionalExecutionScheduler:
    """Decision-only scheduler for contact-driven conditional execution."""

    def __init__(self, config: Any = None) -> None:
        self.raw_config = config if isinstance(config, dict) else {}
        self.flows = self._normalize_flows(self.raw_config.get("flows", []))
        self._flows_by_id: dict[str, ConditionalFlow] = {}
        for position, flow in enumerate(self.flows, start=1):
            if flow.flow_id in self._flows_by_id:
                raise ValueError(
                    "Duplicate conditional flow_id after normalization "
                    f"at position {position}: {flow.flow_id!r}"
                )
            self._flows_by_id[flow.flow_id] = flow

    @property
    def enabled(self) -> bool:
        return any(len(flow.stages) >= 2 for flow in self.flows)

    def make_visit_key(
        self,
        flow_id: str,
        stage_index: int,
        element_id: Any,
    ) -> VisitKey:
        return (
            str(flow_id),
            int(stage_index),
            _element_identity_key(element_id),
        )

    def root_requests_after_execution(
        self,
        *,
        element_id: Any,
        action: str,
        action_result: Any,
        accessors: ConditionalMatchAccessors,
    ) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "requests": [], "matches": [], "skips": []}

        requests: list[dict[str, Any]] = []
        matches: list[dict[str, Any]] = []
        skips: list[dict[str, Any]] = []
        for flow in self.flows:
            if len(flow.stages) < 2:
                continue
            stage = flow.stages[0]
            match = self._matches_stage(
                element_id=element_id,
                action=action,
                stage=stage,
                accessors=accessors,
                require_available=False,
            )
            if not match["matched"]:
                skips.append({
                    "flow_id": flow.flow_id,
                    "stage_index": 0,
                    "element_id": element_id,
                    "reason": match["reason"],
                })
                continue

            visited = {self.make_visit_key(flow.flow_id, 0, element_id)}
            expansion = self.next_requests_after_execution(
                flow_id=flow.flow_id,
                stage_index=0,
                element_id=element_id,
                action_result=action_result,
                visited=visited,
                accessors=accessors,
            )
            requests.extend(expansion["requests"])
            matches.append({
                "flow_id": flow.flow_id,
                "stage_index": 0,
                "element_id": element_id,
                "next_stage_index": expansion.get("next_stage_index"),
                "request_count": len(expansion["requests"]),
            })
            skips.extend(expansion["skips"])

        return {
            "enabled": True,
            "requests": requests,
            "matches": matches,
            "skips": skips,
        }

    def next_requests_after_execution(
        self,
        *,
        flow_id: str,
        stage_index: int,
        element_id: Any,
        action_result: Any,
        visited: set[VisitKey] | None,
        accessors: ConditionalMatchAccessors,
    ) -> dict[str, Any]:
        flow = self._flow_by_id(flow_id)
        if flow is None:
            return {
                "enabled": self.enabled,
                "flow_id": flow_id,
                "stage_index": stage_index,
                "next_stage_index": None,
                "requests": [],
                "skips": [{"element_id": element_id, "reason": "flow_not_found"}],
            }

        next_stage_index = int(stage_index) + 1
        if next_stage_index >= len(flow.stages):
            return {
                "enabled": self.enabled,
                "flow_id": flow.flow_id,
                "stage_index": stage_index,
                "next_stage_index": None,
                "requests": [],
                "skips": [{"element_id": element_id, "reason": "flow_complete"}],
            }

        next_stage = flow.stages[next_stage_index]
        contacts = self.allowed_contact_receiver_ids(action_result)
        requests: list[dict[str, Any]] = []
        skips: list[dict[str, Any]] = []
        active_visited = set(visited or set())

        for receiver_id in contacts:
            visit_key = self.make_visit_key(flow.flow_id, next_stage_index, receiver_id)
            if visit_key in active_visited:
                skips.append({
                    "flow_id": flow.flow_id,
                    "stage_index": next_stage_index,
                    "element_id": receiver_id,
                    "reason": "branch_cycle_detected",
                })
                continue

            match = self._matches_stage(
                element_id=receiver_id,
                action=next_stage.action,
                stage=next_stage,
                accessors=accessors,
                require_available=True,
            )
            if not match["matched"]:
                skips.append({
                    "flow_id": flow.flow_id,
                    "stage_index": next_stage_index,
                    "element_id": receiver_id,
                    "reason": match["reason"],
                })
                continue

            requests.append({
                "flow_id": flow.flow_id,
                "stage_index": next_stage_index,
                "element_id": receiver_id,
                "action": next_stage.action,
                "parent_element_id": element_id,
                "visit_key": visit_key,
                "visited": tuple(active_visited | {visit_key}),
            })

        return {
            "enabled": self.enabled,
            "flow_id": flow.flow_id,
            "stage_index": stage_index,
            "next_stage_index": next_stage_index,
            "contacts": contacts,
            "requests": requests,
            "skips": skips,
        }

    @staticmethod
    def allowed_contact_receiver_ids(action_result: Any) -> list[Any]:
        if not isinstance(action_result, dict):
            return []
        rows = action_result.get("results", [])
        if not isinstance(rows, list):
            return []
        receiver_ids: list[Any] = []
        seen: set[ElementIdentityKey] = set()
        for row in rows:
            if not isinstance(row, dict) or row.get("allowed") is not True:
                continue
            payload = row.get("payload")
            if not isinstance(payload, dict):
                continue
            receiver_id = payload.get("receiver_id")
            if receiver_id is None:
                continue
            try:
                receiver_key = _element_identity_key(receiver_id)
                hash(receiver_key)
            except TypeError:
                continue
            if receiver_key in seen:
                continue
            seen.add(receiver_key)
            receiver_ids.append(receiver_id)
        return receiver_ids

    def _flow_by_id(self, flow_id: str) -> ConditionalFlow | None:
        normalized = _clean_string(flow_id)
        return self._flows_by_id.get(normalized) if normalized is not None else None

    def _matches_stage(
        self,
        *,
        element_id: Any,
        action: str,
        stage: ConditionalStage,
        accessors: ConditionalMatchAccessors,
        require_available: bool = True,
    ) -> dict[str, Any]:
        element_obj = accessors.get_element(element_id)
        if element_obj is None:
            return {"matched": False, "reason": "element_not_found"}
        if require_available:
            if not accessors.is_active(element_id):
                return {"matched": False, "reason": "element_inactive"}
            if accessors.is_terminal(element_id):
                return {"matched": False, "reason": "element_terminal"}
        if str(action or "").strip() != stage.action:
            return {"matched": False, "reason": "action_mismatch"}
        action_fn = getattr(element_obj, stage.action, None)
        if not callable(action_fn):
            return {"matched": False, "reason": f"missing_action:{stage.action}"}

        element_type = str(getattr(element_obj, "element_type", "") or "").strip().lower()
        if stage.is_generator_stage:
            if element_type != "generator":
                return {"matched": False, "reason": "not_generator"}
            if not _same_element_id(element_id, stage.generator_id):
                return {"matched": False, "reason": "generator_id_mismatch"}
            return {"matched": True, "reason": "matched"}

        if element_type != "agent":
            return {"matched": False, "reason": "not_agent"}
        if stage.agent_ids and not any(
            _same_element_id(element_id, configured_id)
            for configured_id in stage.agent_ids
        ):
            return {"matched": False, "reason": "agent_id_mismatch"}
        if stage.agent_type is not None and _clean_string(getattr(element_obj, "agent_type", None)) != stage.agent_type:
            return {"matched": False, "reason": "agent_type_mismatch"}
        if stage.layer_id is not None and not accessors.element_in_layer(element_id, stage.layer_id):
            return {"matched": False, "reason": "layer_mismatch"}
        if stage.trigger_color is not None and _clean_color(accessors.get_agent_color(element_id)) != stage.trigger_color:
            return {"matched": False, "reason": "color_mismatch"}
        return {"matched": True, "reason": "matched"}

    def _normalize_flows(self, raw_flows: Any) -> tuple[ConditionalFlow, ...]:
        if not isinstance(raw_flows, list):
            return ()

        flows: list[ConditionalFlow] = []
        for flow_index, raw_flow in enumerate(raw_flows):
            if not isinstance(raw_flow, dict):
                continue
            flow_id = _clean_string(raw_flow.get("flow_id")) or f"flow_{flow_index}"
            raw_stages = raw_flow.get("stages", [])
            if not isinstance(raw_stages, list):
                continue
            stages: list[ConditionalStage] = []
            for stage_index, raw_stage in enumerate(raw_stages):
                if not isinstance(raw_stage, dict):
                    continue
                stage = self._normalize_stage(raw_stage, stage_index=stage_index)
                if stage is not None:
                    stages.append(stage)
            if stages:
                flows.append(ConditionalFlow(flow_id=flow_id, stages=tuple(stages)))
        return tuple(flows)

    def _normalize_stage(self, raw_stage: dict[str, Any], *, stage_index: int) -> ConditionalStage | None:
        action = _clean_string(raw_stage.get("action")) or "dock_and_send"
        generator_id = _clean_element_id(raw_stage.get("generator_id"))
        if generator_id is not None:
            return ConditionalStage(
                stage_index=stage_index,
                action=action,
                generator_id=generator_id,
            )

        layer_id = _clean_layer_id(raw_stage.get("layer_id"))
        trigger_color = _clean_color(raw_stage.get("trigger_color"))
        agent_type = _clean_string(raw_stage.get("agent_type"))
        agent_ids = _clean_agent_ids(raw_stage.get("agent_ids"))
        if (
            layer_id is None
            and trigger_color is None
            and agent_type is None
            and not agent_ids
        ):
            return None
        return ConditionalStage(
            stage_index=stage_index,
            action=action,
            layer_id=layer_id,
            trigger_color=trigger_color,
            agent_type=agent_type,
            agent_ids=agent_ids,
        )
