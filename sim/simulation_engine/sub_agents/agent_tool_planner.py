"""Global Tool Planning and leaf-loop orchestration for simulation Agents."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from typing import Any

from simulation_engine.shared.json_repair import _unique_pairs, repair_json_object
from simulation_engine.shared.response_repair import RepairPolicy, Shape, names
from simulation_engine.runtime.prompt_snapshot_projection import (
    connected_element_ids,
)
from simulation_engine.sub_agents import agent_tool_planner_contract as atpc
from simulation_engine.sub_agents.agent_memory import (
    project_memory_context_for_prompt,
    reasoning_memory_entries,
    validate_reasoning_memory_context,
)


DEFAULT_RETRY_COUNT = 3
DEFAULT_MAX_TOOL_TASKS = 50
HARD_MAX_MASTER_TASKS = 50
HARD_MAX_TOOL_TASKS = 50
TOOL_PLAN_SCHEMA_VERSION = "simulation_agent_tool_plan.v3"
TOOL_PLAN_SCHEMA_VERSION_V4 = "simulation_agent_tool_plan.v4"
RESERVED_TERMINATION_RECEIVER = "terminate"
RESERVED_TEMPORARY_EXIT_RECEIVER = "temporary_exit"
TERMINATE_SELF_INSTRUCTION = (
    'Build exactly {"receiver_id":"terminate","content":["TRUE"]}.'
)


def temporary_exit_instruction(rule_id: str) -> str:
    """Canonical Tool Execution instruction for one temporary-exit row."""
    return (
        'Build exactly {"receiver_id":"temporary_exit","content":'
        f'[{{"rule_id":"{rule_id}"}}]}}.'
    )


_EXIT_INSTRUCTION_WRAPPER = re.compile(
    r"Build\s+exactly[\s:]*[`'\"]?(\{.*\})[`'\"]?[\s.]*", re.DOTALL
)
_RESPONSE_BUNDLE_KEYS = {"plan_title", "tasks"}
_RESPONSE_TASK_KEYS = {
    "task_id",
    "kind",
    "title",
    "instruction",
    "status",
    "grounding_summary",
    "responder",
    "error",
}
_RESPONSE_ERROR_KEYS = {"stage", "message"}
_PLAN_KEYS = {
    "plan_title",
    "dispositions",
    "groups",
    "tasks",
    "no_action_reason",
    "termination_decision",
}
_PLAN_KEYS_V4 = _PLAN_KEYS | {"temporary_exit_decision"}
_DISPOSITION_KEYS = {"source_task_id", "decision", "reason", "group_id"}
_GROUP_KEYS = {
    "group_id",
    "source_task_id",
    "title",
    "objective",
    "tool_task_ids",
}
_TASK_KEYS = {
    "kind",
    "tool_task_id",
    "group_id",
    "source_task_id",
    "receiver_id",
    "instruction",
}
_TASK_KEYS_V4 = _TASK_KEYS | {"rule_id"}
_TERMINATION_DECISION_KEYS = {"decision", "reason", "tool_task_id"}
_TEMPORARY_EXIT_DECISION_KEYS = {
    "decision",
    "reason",
    "tool_task_id",
    "rule_id",
}
_LEAF_KINDS_V3 = {"dock", "terminate_self"}
_LEAF_KINDS_V4 = _LEAF_KINDS_V3 | {"temporary_exit"}
_TOOL_KEYS = {
    "receiver_id",
    "content",
    "action_key",
    "element_type",
    "narrative",
}

_PRIVATE_CONTEXT_KEYS = {
    "api_key",
    "authorization",
    "bearer",
    "candidate_pathways",
    "client_secret",
    "credentials",
    "embedding",
    "embeddings",
    "hits",
    "index_key",
    "llm_input",
    "mechanism",
    "password",
    "pathway",
    "pathway_package",
    "pathways",
    "private_key",
    "raw_response",
    "retrieval",
    "retrieved_pathways",
    "secret",
    "token",
}


class AgentToolPlannerError(RuntimeError):
    """Raised when a complete global Tool Plan cannot be produced."""


class AgentToolPlannerContractError(ValueError):
    """Raised when the external Tool Planner contract is unusable."""


class AgentToolPlannerValidationError(ValueError):
    """Raised when a Tool Planner input or response violates its contract."""


class AgentToolPlannerExecutionError(RuntimeError):
    """Raised when the Tool Planner cannot start or operate its leaf loop."""


def _json_copy(value: Any, *, label: str) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be JSON-compatible") from exc


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _is_private_context_key(key: str) -> bool:
    normalized = key.casefold().replace("-", "_").strip()
    if normalized in _PRIVATE_CONTEXT_KEYS or "raw_response" in normalized:
        return True
    sensitive = (
        "api_key",
        "authorization",
        "bearer",
        "credential",
        "password",
        "private_key",
        "secret",
    )
    if any(marker in normalized for marker in sensitive):
        return True
    return normalized.endswith("_token") or normalized.endswith("token")


def _sanitize_context(value: Any) -> Any:
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            if _is_private_context_key(key):
                continue
            sanitized[key] = _sanitize_context(item)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [_sanitize_context(item) for item in value]
    if isinstance(value, str):
        redacted = re.sub(
            r"(?i)\b(authorization)\s*[:=]\s*(?:bearer\s+)?[^\s,;]+",
            r"\1=[REDACTED]",
            value,
        )
        return re.sub(
            r"(?i)\b(api[_-]?key|client[_-]?secret|password|private[_-]?key|"
            r"access[_-]?token|refresh[_-]?token)\b\s*[:=]\s*"
            r"[\"']?[^\"'\s,;}]+",
            r"\1=[REDACTED]",
            redacted,
        )
    return value


def _drop_null_disposition_rule_ids(
    candidate: dict[str, Any], record: Callable[..., None]
) -> None:
    """Dispositions never carry rule_id; only an exact null is redundant."""
    plan = candidate.get("tool_plan")
    dispositions = plan.get("dispositions") if isinstance(plan, dict) else None
    for index, row in enumerate(dispositions if isinstance(dispositions, list) else ()):
        if isinstance(row, dict) and "rule_id" in row and row["rule_id"] is None:
            del row["rule_id"]
            record(f"/tool_plan/dispositions/{index}/rule_id", "drop_null_field", None, None)


def _receiver_key(receiver_id: Any) -> tuple[str, str]:
    return (
        type(receiver_id).__name__,
        json.dumps(receiver_id, ensure_ascii=False, allow_nan=False),
    )


def _normalize_receiver_id(receiver_id: Any, *, label: str) -> str | int | float:
    if receiver_id is None or isinstance(receiver_id, bool):
        raise AgentToolPlannerValidationError(
            f"{label} must be a non-empty string or finite number"
        )
    if isinstance(receiver_id, str):
        normalized = receiver_id.strip()
        if not normalized:
            raise AgentToolPlannerValidationError(
                f"{label} must be a non-empty string or finite number"
            )
        return normalized
    if isinstance(receiver_id, int):
        return receiver_id
    if isinstance(receiver_id, float) and math.isfinite(receiver_id):
        return receiver_id
    raise AgentToolPlannerValidationError(
        f"{label} must be a non-empty string or finite number"
    )


class Agent_tool_planner:
    """Plan globally from completed narrations, then execute one leaf at a time."""

    def __init__(
        self,
        variables: Mapping[str, Any],
        llm: Callable[[Any], Any] | None = None,
        executor: Callable[[Any], Any] | None = None,
        retry_count: int = DEFAULT_RETRY_COUNT,
        max_tool_tasks: int = DEFAULT_MAX_TOOL_TASKS,
    ):
        if not isinstance(variables, Mapping):
            raise TypeError("variables must be a global Tool Planner context dictionary")
        if (
            isinstance(retry_count, bool)
            or not isinstance(retry_count, int)
            or retry_count <= 0
        ):
            raise ValueError("retry_count must be a positive integer")
        if (
            isinstance(max_tool_tasks, bool)
            or not isinstance(max_tool_tasks, int)
            or max_tool_tasks <= 0
            or max_tool_tasks > HARD_MAX_TOOL_TASKS
        ):
            raise ValueError(
                f"max_tool_tasks must be an integer between 1 and "
                f"{HARD_MAX_TOOL_TASKS}"
            )

        self.variables = _json_copy(dict(variables), label="variables")
        # Prompt guidance only; no decision validation or execution gate.
        self.allow_sharing = bool(self.variables.get("allow_sharing", True))
        self.tool_planner_instructions = self.variables.get(
            "tool_planner_instructions", ""
        )
        if not isinstance(self.tool_planner_instructions, str):
            raise AgentToolPlannerValidationError(
                "tool_planner_instructions must be a string"
            )
        self.agent_id = self._required_identity("agent_id")
        self.response_bundle = self._validate_response_bundle(
            self.variables.get("response_bundle")
        )
        self.sharing_context = self.variables.get("sharing_context")
        if self.sharing_context is not None:
            rows = self.sharing_context.get("tasks") if isinstance(self.sharing_context, Mapping) else None
            if not isinstance(rows, list) or [row.get("task_id") for row in rows if isinstance(row, Mapping)] != [
                task["task_id"] for task in self.response_bundle["tasks"]
            ] or len(rows) != len(self.response_bundle["tasks"]):
                raise AgentToolPlannerValidationError(
                    "sharing_context must match the current response bundle tasks"
                )
        self.parent_task_ids = [
            task["task_id"] for task in self.response_bundle["tasks"]
        ]
        self.completed_task_ids = [
            task["task_id"]
            for task in self.response_bundle["tasks"]
            if task["status"] == "completed"
        ]
        self._completed_task_id_set = set(self.completed_task_ids)
        self.self_termination = self._validate_self_termination(
            self.variables.get("self_termination")
        )
        self.temporary_exit = self._validate_temporary_exit(
            self.variables.get("temporary_exit")
        )

        raw_memory_context = self.variables.get("memory_context")
        self.memory_context = validate_reasoning_memory_context(raw_memory_context)
        active_memory = self.memory_context["current_active_decision_point"]
        self.current_decision_point = active_memory["decision_point"]
        self.current_tick = active_memory["tick"]
        if (
            isinstance(self.current_tick, bool)
            or not isinstance(self.current_tick, int)
            or self.current_tick < 0
        ):
            raise AgentToolPlannerValidationError(
                "current_active_decision_point.tick must be a non-negative integer"
            )
        if active_memory["task_progress"]["active_task_id"] is not None:
            raise AgentToolPlannerValidationError(
                "Tool Planner requires a null active_task_id after narration"
            )
        self.memory = self._validate_memory_view(
            reasoning_memory_entries(self.memory_context)
        )
        self.ABM_snapshot = _json_copy(
            active_memory.get("ABM_snapshot"), label="ABM_snapshot"
        )
        self.network_snapshot = _json_copy(
            active_memory.get("network_snapshot"), label="network_snapshot"
        )

        self.llm = llm
        self.executor = executor
        self.retry_count = retry_count
        self.max_tool_tasks = max_tool_tasks
        self.visible_receiver_ids = self._extract_visible_receivers(
            self.network_snapshot
        )
        self._visible_receiver_keys = {
            _receiver_key(receiver_id) for receiver_id in self.visible_receiver_ids
        }

        self.tool_plan: dict[str, Any] = {}
        self.built_tools: list[dict[str, Any]] = []
        self.attempts: list[dict[str, Any]] = []
        self.last_error: str | None = None
        self.raw_response: Any = None

    @staticmethod
    def _validate_self_termination(value: Any) -> dict[str, Any]:
        if value is None:
            return {"enabled": False, "condition": None}
        if not isinstance(value, Mapping) or set(value) != {"enabled", "condition"}:
            raise AgentToolPlannerValidationError(
                "variables.self_termination must contain exactly enabled/condition"
            )
        enabled = value.get("enabled")
        if not isinstance(enabled, bool):
            raise AgentToolPlannerValidationError(
                "variables.self_termination.enabled must be a boolean"
            )
        condition = value.get("condition")
        if enabled:
            if not isinstance(condition, str) or not condition.strip():
                raise AgentToolPlannerValidationError(
                    "variables.self_termination.condition must be non-empty when enabled"
                )
            return {"enabled": True, "condition": condition.strip()}
        if condition is not None:
            raise AgentToolPlannerValidationError(
                "variables.self_termination.condition must be null when disabled"
            )
        return {"enabled": False, "condition": None}

    @staticmethod
    def _validate_temporary_exit(value: Any) -> dict[str, Any]:
        """Validate the trusted temporary-exit planning context."""
        if value is None:
            return {"enabled": False, "current_color": None, "rules": []}
        if not isinstance(value, Mapping) or set(value) != {
            "enabled",
            "current_color",
            "rules",
        }:
            raise AgentToolPlannerValidationError(
                "variables.temporary_exit must contain exactly "
                "enabled/current_color/rules"
            )
        enabled = value.get("enabled")
        if not isinstance(enabled, bool):
            raise AgentToolPlannerValidationError(
                "variables.temporary_exit.enabled must be a boolean"
            )
        raw_color = value.get("current_color")
        if raw_color is None:
            current_color = None
        elif isinstance(raw_color, str) and raw_color.strip():
            current_color = raw_color.strip().lower()
        else:
            raise AgentToolPlannerValidationError(
                "variables.temporary_exit.current_color must be null or a "
                "non-empty string"
            )
        raw_rules = value.get("rules")
        if not isinstance(raw_rules, list):
            raise AgentToolPlannerValidationError(
                "variables.temporary_exit.rules must be a list"
            )
        rules: list[dict[str, Any]] = []
        seen_rule_ids: set[str] = set()
        for index, raw_rule in enumerate(raw_rules, start=1):
            if not isinstance(raw_rule, Mapping) or set(raw_rule) != {
                "rule_id",
                "exit_colors",
                "condition",
                "return_colors",
            }:
                raise AgentToolPlannerValidationError(
                    f"temporary_exit.rules row {index} must contain exactly "
                    "rule_id/exit_colors/condition/return_colors"
                )
            rule_id = str(raw_rule.get("rule_id") or "").strip()
            if not rule_id:
                raise AgentToolPlannerValidationError(
                    f"temporary_exit.rules row {index}.rule_id must be non-empty"
                )
            if rule_id in seen_rule_ids:
                raise AgentToolPlannerValidationError(
                    f"duplicate temporary_exit.rules rule_id {rule_id!r}"
                )
            seen_rule_ids.add(rule_id)
            colors: dict[str, list[str]] = {}
            for field_name in ("exit_colors", "return_colors"):
                raw_colors = raw_rule.get(field_name)
                if not isinstance(raw_colors, list) or not raw_colors:
                    raise AgentToolPlannerValidationError(
                        f"{rule_id}.{field_name} must be a non-empty list"
                    )
                cleaned: list[str] = []
                for raw_color_item in raw_colors:
                    if (
                        isinstance(raw_color_item, bool)
                        or not isinstance(raw_color_item, str)
                        or not raw_color_item.strip()
                    ):
                        raise AgentToolPlannerValidationError(
                            f"{rule_id}.{field_name} colours must be non-empty "
                            "strings"
                        )
                    cleaned.append(raw_color_item.strip().lower())
                colors[field_name] = cleaned
            condition = raw_rule.get("condition")
            if not isinstance(condition, str) or not condition.strip():
                raise AgentToolPlannerValidationError(
                    f"{rule_id}.condition must be a non-empty string"
                )
            rules.append(
                {
                    "rule_id": rule_id,
                    "exit_colors": colors["exit_colors"],
                    "condition": condition.strip(),
                    "return_colors": colors["return_colors"],
                }
            )
        if not enabled and (raw_rules or current_color is not None):
            raise AgentToolPlannerValidationError(
                "variables.temporary_exit.rules and current_color must be "
                "empty/null when disabled"
            )
        if enabled and not rules:
            raise AgentToolPlannerValidationError(
                "variables.temporary_exit.rules must be non-empty when enabled"
            )
        return {
            "enabled": enabled,
            "current_color": current_color,
            "rules": rules,
        }

    def _required_identity(self, key: str) -> Any:
        value = self.variables.get(key)
        if value is None or isinstance(value, bool) or not str(value).strip():
            raise ValueError(f"variables.{key} must be non-empty")
        return _json_copy(value, label=key)

    @staticmethod
    def _require_list(label: str, value: Any) -> list[Any]:
        if not isinstance(value, list):
            raise TypeError(f"variables.{label} must be a list")
        return _json_copy(value, label=label)

    @staticmethod
    def _validate_memory_view(value: Any) -> list[dict[str, Any]]:
        if not isinstance(value, list):
            raise TypeError("reasoning Memory entries must be a list")
        detached = _json_copy(value, label="memory")
        allowed = {"memory_id", "event_type", "authority", "prompt_text"}
        normalized: list[dict[str, Any]] = []
        for index, item in enumerate(detached, start=1):
            if not isinstance(item, Mapping):
                raise AgentToolPlannerValidationError(
                    f"Memory item {index} must be a dictionary"
                )
            memory_id = f"M{index}"
            if item.get("memory_id") != memory_id:
                raise AgentToolPlannerValidationError(
                    "Memory IDs must be sequential M1..MN"
                )
            if set(item) != allowed or not all(
                isinstance(item.get(key), str) and item.get(key).strip()
                for key in allowed
            ):
                raise AgentToolPlannerValidationError(
                    "reasoning Memory entries must contain exactly four non-empty fields"
                )
            prompt_text = item.get("prompt_text")
            if not isinstance(prompt_text, str) or not prompt_text.startswith(
                f"[{memory_id}] "
            ):
                raise AgentToolPlannerValidationError(
                    f"{memory_id}.prompt_text is invalid"
                )
            normalized.append({key: item[key] for key in allowed})
        return normalized

    @staticmethod
    def _require_exact_keys(
        value: Mapping[str, Any],
        expected: set[str],
        *,
        label: str,
    ) -> None:
        actual = set(value)
        missing = expected - actual
        extras = actual - expected
        if missing:
            raise AgentToolPlannerValidationError(
                f"{label} is missing required fields: "
                + ", ".join(sorted(str(item) for item in missing))
            )
        if extras:
            raise AgentToolPlannerValidationError(
                f"{label} contains unsupported fields: "
                + ", ".join(sorted(str(item) for item in extras))
            )

    @staticmethod
    def _validate_responder(raw_responder: Any, *, task_id: str) -> dict[str, Any]:
        if not isinstance(raw_responder, Mapping):
            raise AgentToolPlannerValidationError(
                f"{task_id}.responder must be a dictionary"
            )
        if set(raw_responder) != {"story", "evidence_chain", "reasoning_steps"}:
            raise AgentToolPlannerValidationError(
                f"{task_id}.responder must contain only story, evidence_chain, "
                "and reasoning_steps"
            )
        story = raw_responder.get("story")
        chain = raw_responder.get("evidence_chain")
        steps = raw_responder.get("reasoning_steps")
        if not isinstance(story, str) or not story.strip():
            raise AgentToolPlannerValidationError(
                f"{task_id}.responder.story must be non-empty"
            )
        if not isinstance(chain, list) or not all(
            isinstance(item, str) and item.strip() for item in chain
        ):
            raise AgentToolPlannerValidationError(
                f"{task_id}.responder.evidence_chain must contain non-empty IDs"
            )
        if len(chain) != len(set(item.strip() for item in chain)):
            raise AgentToolPlannerValidationError(
                f"{task_id}.responder.evidence_chain must contain unique IDs"
            )
        if not isinstance(steps, list) or len(steps) != len(chain):
            raise AgentToolPlannerValidationError(
                f"{task_id}.responder.reasoning_steps must match evidence_chain"
            )
        normalized_steps: list[dict[str, str]] = []
        for index, (step, expected_id) in enumerate(zip(steps, chain), start=1):
            if not isinstance(step, Mapping):
                raise AgentToolPlannerValidationError(
                    f"{task_id}.reasoning_steps item {index} must be a dictionary"
                )
            if set(step) != {"evidence_id", "stage", "contribution"}:
                raise AgentToolPlannerValidationError(
                    f"{task_id}.reasoning_steps item {index} has invalid fields"
                )
            evidence_id = str(step.get("evidence_id", "")).strip()
            stage = _clean_text(step.get("stage"))
            contribution = _clean_text(step.get("contribution"))
            if evidence_id != expected_id.strip():
                raise AgentToolPlannerValidationError(
                    f"{task_id}.reasoning_steps IDs must match evidence_chain order"
                )
            if not stage or not contribution:
                raise AgentToolPlannerValidationError(
                    f"{task_id}.reasoning_steps require stage and contribution"
                )
            normalized_steps.append(
                {
                    "evidence_id": evidence_id,
                    "stage": stage,
                    "contribution": contribution,
                }
            )
        return {
            "story": story.strip(),
            "evidence_chain": [item.strip() for item in chain],
            "reasoning_steps": normalized_steps,
        }

    def _validate_response_bundle(self, raw_bundle: Any) -> dict[str, Any]:
        if not isinstance(raw_bundle, Mapping):
            raise AgentToolPlannerValidationError(
                "variables.response_bundle must be a dictionary"
            )
        self._require_exact_keys(
            raw_bundle, _RESPONSE_BUNDLE_KEYS, label="response_bundle"
        )
        plan_title = _clean_text(raw_bundle.get("plan_title"))
        if not plan_title:
            raise AgentToolPlannerValidationError(
                "response_bundle.plan_title must be non-empty"
            )
        raw_tasks = raw_bundle.get("tasks")
        if not isinstance(raw_tasks, list) or not 1 <= len(raw_tasks) <= HARD_MAX_MASTER_TASKS:
            raise AgentToolPlannerValidationError(
                f"response_bundle.tasks must contain between 1 and "
                f"{HARD_MAX_MASTER_TASKS} tasks"
            )

        tasks: list[dict[str, Any]] = []
        for index, raw_task in enumerate(raw_tasks, start=1):
            task_id = f"T{index}"
            if not isinstance(raw_task, Mapping):
                raise AgentToolPlannerValidationError(
                    f"{task_id} response record must be a dictionary"
                )
            self._require_exact_keys(
                raw_task, _RESPONSE_TASK_KEYS, label=f"response_bundle.{task_id}"
            )
            if raw_task.get("task_id") != task_id:
                raise AgentToolPlannerValidationError(
                    f"Response task {index} must use task_id '{task_id}'"
                )
            kind = str(raw_task.get("kind", "")).strip().lower()
            title = _clean_text(raw_task.get("title"))
            instruction = _clean_text(raw_task.get("instruction"))
            status = str(raw_task.get("status", "")).strip().lower()
            if kind not in {"question", "task"}:
                raise AgentToolPlannerValidationError(
                    f"{task_id}.kind must be 'question' or 'task'"
                )
            if not title or not instruction:
                raise AgentToolPlannerValidationError(
                    f"{task_id}.title and instruction must be non-empty"
                )
            if status not in {"completed", "failed"}:
                raise AgentToolPlannerValidationError(
                    f"{task_id}.status must be completed or failed"
                )
            grounding_summary = raw_task.get("grounding_summary")
            if grounding_summary is not None and not isinstance(
                grounding_summary, Mapping
            ):
                raise AgentToolPlannerValidationError(
                    f"{task_id}.grounding_summary must be a dictionary or null"
                )
            normalized_grounding = (
                _json_copy(dict(grounding_summary), label=f"{task_id}.grounding_summary")
                if isinstance(grounding_summary, Mapping)
                else None
            )
            if status == "completed":
                if raw_task.get("error") is not None:
                    raise AgentToolPlannerValidationError(
                        f"{task_id}.error must be null when completed"
                    )
                responder = self._validate_responder(
                    raw_task.get("responder"), task_id=task_id
                )
                error = None
            else:
                if raw_task.get("responder") is not None:
                    raise AgentToolPlannerValidationError(
                        f"{task_id}.responder must be null when failed"
                    )
                raw_error = raw_task.get("error")
                if not isinstance(raw_error, Mapping):
                    raise AgentToolPlannerValidationError(
                        f"{task_id}.error must be a dictionary when failed"
                    )
                self._require_exact_keys(
                    raw_error, _RESPONSE_ERROR_KEYS, label=f"{task_id}.error"
                )
                stage = _clean_text(raw_error.get("stage"))
                message = _clean_text(raw_error.get("message"))
                if not stage or not message:
                    raise AgentToolPlannerValidationError(
                        f"{task_id}.error stage and message must be non-empty"
                    )
                responder = None
                error = {"stage": stage, "message": message}
            tasks.append(
                {
                    "task_id": task_id,
                    "kind": kind,
                    "title": title,
                    "instruction": instruction,
                    "status": status,
                    "grounding_summary": normalized_grounding,
                    "responder": responder,
                    "error": error,
                }
            )
        return {"plan_title": plan_title, "tasks": tasks}

    def _extract_visible_receivers(self, snapshot: Any) -> list[str | int | float]:
        if not isinstance(snapshot, Mapping):
            return []
        try:
            candidates = connected_element_ids(snapshot)
        except Exception:
            return []
        visible: list[str | int | float] = []
        seen: set[tuple[str, str]] = set()
        for raw_receiver in candidates:
            try:
                receiver_id = _normalize_receiver_id(
                    raw_receiver, label="network receiver ID"
                )
            except AgentToolPlannerValidationError:
                continue
            if _receiver_key(receiver_id) == _receiver_key(self.agent_id):
                continue
            key = _receiver_key(receiver_id)
            if key not in seen:
                seen.add(key)
                visible.append(receiver_id)
        return visible

    def _prompt_context(self) -> dict[str, Any]:
        bundle = _sanitize_context(self.response_bundle)
        if self.sharing_context is not None:
            sharing_rows = {
                row["task_id"]: row for row in self.sharing_context["tasks"]
            }
            for task in bundle["tasks"]:
                # Add study authority only to the detached model projection.
                task["sharing_context"] = _json_copy(
                    sharing_rows[task["task_id"]], label="task sharing context"
                )
        stories_by_task: dict[str, str] = {}
        for task in bundle.get("tasks", []):
            responder = task.get("responder")
            if isinstance(responder, Mapping):
                # The planner drafts messages from decisions, not audits:
                # keep the story, drop evidence IDs and reasoning steps.
                task["responder"] = {"story": responder.get("story")}
                if task["status"] == "completed":
                    stories_by_task[task["task_id"]] = responder["story"]
        memory_context = _sanitize_context(
            project_memory_context_for_prompt(self.memory_context)
        )
        completed = memory_context["current_active_decision_point"][
            "task_progress"
        ].get("completed_tasks", [])
        for row in completed:
            source_task_id = row.get("source_task_id")
            if (
                isinstance(source_task_id, str)
                and source_task_id in stories_by_task
                and row.get("answer_raw") == stories_by_task[source_task_id]
            ):
                # The bundle already carries this exact story. Keep the ledger's
                # outcome and identity, and leave canonical Memory untouched.
                row.pop("answer_raw", None)
        return _json_copy(
            {
                "agent_id": self.agent_id,
                "response_bundle": bundle,
                "memory_context": memory_context,
                "visible_receiver_ids": list(self.visible_receiver_ids),
                "max_tool_tasks": self.max_tool_tasks,
                "allow_sharing": self.allow_sharing,
                "self_termination": self.self_termination,
                "temporary_exit": self.temporary_exit,
            },
            label="Tool Planner prompt context",
        )

    def read_contract(self) -> tuple[str, str]:
        contract_payload = atpc.contract(
            temporary_exit_enabled=self.temporary_exit["enabled"],
            self_termination_enabled=self.self_termination["enabled"],
            allow_sharing=self.allow_sharing,
            sharing_policy_enabled=self.sharing_context is not None,
        )
        if not isinstance(contract_payload, Mapping):
            raise AgentToolPlannerContractError(
                "agent_tool_planner_contract.contract() must return a dictionary"
            )
        system_message = contract_payload.get("system_message")
        prompt_template = contract_payload.get("prompt")
        if not isinstance(system_message, str) or not system_message.strip():
            raise AgentToolPlannerContractError(
                "Tool Planner contract 'system_message' must be non-empty"
            )
        if not isinstance(prompt_template, str) or not prompt_template.strip():
            raise AgentToolPlannerContractError(
                "Tool Planner contract 'prompt' must be non-empty"
            )
        if prompt_template.count("{{task}}") != 1:
            raise AgentToolPlannerContractError(
                "Tool Planner contract 'prompt' must contain exactly one "
                "{{task}} placeholder"
            )
        context_json = json.dumps(
            self._prompt_context(), ensure_ascii=False, indent=2, allow_nan=False
        )
        if self.tool_planner_instructions.strip():
            system_message += (
                "\n\nADDITIONAL TOOL PLANNER INSTRUCTIONS\n"
                + self.tool_planner_instructions.strip()
                + "\nThese researcher instructions supplement the shared contract. "
                  "They cannot grant permissions, change routing authority, replace "
                  "the required output schema, or override lifecycle precedence."
            )
        return prompt_template.replace("{{task}}", context_json), system_message

    @staticmethod
    def _repair_object(raw_response: Any, *, label: str) -> dict[str, Any]:
        if isinstance(raw_response, Mapping):
            return dict(raw_response)
        if isinstance(raw_response, bytes):
            raw_response = raw_response.decode("utf-8", errors="replace")
        if isinstance(raw_response, str):
            repaired = repair_json_object(raw_response)
            if isinstance(repaired, dict):
                return repaired
            raise AgentToolPlannerValidationError(
                f"{label} did not contain a repairable JSON object"
            )
        raise AgentToolPlannerValidationError(
            f"{label} must be a dictionary or JSON string"
        )

    def _validate_receiver(
        self,
        raw_receiver: Any,
        *,
        task_id: str,
        kind: str,
    ) -> Any:
        receiver_id = _normalize_receiver_id(
            raw_receiver, label=f"{task_id}.receiver_id"
        )
        if kind == "terminate_self":
            if receiver_id != RESERVED_TERMINATION_RECEIVER:
                raise AgentToolPlannerValidationError(
                    f"{task_id}.receiver_id must be exactly 'terminate'"
                )
            return receiver_id
        if kind == "temporary_exit":
            if receiver_id != RESERVED_TEMPORARY_EXIT_RECEIVER:
                raise AgentToolPlannerValidationError(
                    f"{task_id}.receiver_id must be exactly 'temporary_exit'"
                )
            return receiver_id
        if (
            isinstance(receiver_id, str)
            and receiver_id.casefold() == RESERVED_TERMINATION_RECEIVER
        ):
            raise AgentToolPlannerValidationError(
                f"{task_id}.receiver_id 'terminate' is reserved for terminate_self"
            )
        if (
            isinstance(receiver_id, str)
            and receiver_id.casefold() == RESERVED_TEMPORARY_EXIT_RECEIVER
        ):
            raise AgentToolPlannerValidationError(
                f"{task_id}.receiver_id 'temporary_exit' is reserved for "
                "temporary_exit leaves"
            )
        if receiver_id == "ALL":
            if not self.visible_receiver_ids:
                raise AgentToolPlannerValidationError(
                    f"{task_id}.receiver_id cannot use ALL without visible receivers"
                )
            return receiver_id
        if _receiver_key(receiver_id) not in self._visible_receiver_keys:
            raise AgentToolPlannerValidationError(
                f"{task_id}.receiver_id is not visible in the network snapshot: "
                f"{receiver_id}"
            )
        return receiver_id

    def parse_response(self, raw_response: Any) -> dict[str, Any]:
        return self._validate_response(self._parse_object(raw_response))

    def _parse_object(self, raw_response: Any) -> dict[str, Any]:
        return self._repair_object(raw_response, label="Tool Planner response")

    def _repair_policy(self) -> RepairPolicy:
        exits = self.temporary_exit["enabled"]
        objects = {"termination_decision": Shape(names(_TERMINATION_DECISION_KEYS))}
        if exits:
            objects["temporary_exit_decision"] = Shape(names(_TEMPORARY_EXIT_DECISION_KEYS))
        plan = Shape(
            names(_PLAN_KEYS_V4 if exits else _PLAN_KEYS),
            objects=objects,
            lists={
                "dispositions": Shape(names(_DISPOSITION_KEYS)),
                "groups": Shape(names(_GROUP_KEYS)),
                "tasks": Shape(names(_TASK_KEYS_V4 if exits else _TASK_KEYS)),
            },
        )
        return RepairPolicy(
            "agent_tool_planner",
            Shape(names({"tool_plan"}), objects={"tool_plan": plan}),
            rules=(_drop_null_disposition_rule_ids, self._canonicalize_exit_instructions),
        )

    def _canonicalize_exit_instructions(
        self, candidate: dict[str, Any], record: Callable[..., None]
    ) -> None:
        """Restore a reserved instruction only when its JSON proves the same tool."""
        configured = {rule["rule_id"] for rule in self.temporary_exit["rules"]}
        plan = candidate.get("tool_plan")
        tasks = plan.get("tasks") if isinstance(plan, dict) else None
        for index, task in enumerate(tasks if isinstance(tasks, list) else ()):
            if (
                not isinstance(task, dict)
                or str(task.get("kind", "")).strip().lower() != "temporary_exit"
                or not isinstance(task.get("rule_id"), str)
                or task["rule_id"] not in configured
                or not isinstance(task.get("instruction"), str)
            ):
                continue
            rule_id, instruction = task["rule_id"], task["instruction"]
            canonical = temporary_exit_instruction(rule_id)
            wrapped = _EXIT_INSTRUCTION_WRAPPER.fullmatch(instruction.strip())
            if _clean_text(instruction) == canonical or wrapped is None:
                continue
            try:
                payload = json.loads(wrapped.group(1), object_pairs_hook=_unique_pairs)
            except ValueError:
                continue
            if payload == {
                "receiver_id": RESERVED_TEMPORARY_EXIT_RECEIVER,
                "content": [{"rule_id": rule_id}],
            }:
                task["instruction"] = canonical
                record(
                    f"/tool_plan/tasks/{index}/instruction",
                    "canonical_exit_instruction",
                    instruction,
                    canonical,
                )

    def _validate_response(self, response: Mapping[str, Any]) -> dict[str, Any]:
        self._require_exact_keys(response, {"tool_plan"}, label="Response")
        raw_plan = response.get("tool_plan")
        if not isinstance(raw_plan, Mapping):
            raise AgentToolPlannerValidationError(
                "Response.tool_plan must be a dictionary"
            )
        temporary_exit_enabled = self.temporary_exit["enabled"]
        self._require_exact_keys(
            raw_plan,
            _PLAN_KEYS_V4 if temporary_exit_enabled else _PLAN_KEYS,
            label="tool_plan",
        )
        plan_title = _clean_text(raw_plan.get("plan_title"))
        if not plan_title:
            raise AgentToolPlannerValidationError(
                "tool_plan.plan_title must be non-empty"
            )

        raw_dispositions = raw_plan.get("dispositions")
        raw_groups = raw_plan.get("groups")
        raw_tasks = raw_plan.get("tasks")
        if not isinstance(raw_dispositions, list):
            raise AgentToolPlannerValidationError(
                "tool_plan.dispositions must be a list"
            )
        if not isinstance(raw_groups, list):
            raise AgentToolPlannerValidationError("tool_plan.groups must be a list")
        if not isinstance(raw_tasks, list):
            raise AgentToolPlannerValidationError("tool_plan.tasks must be a list")
        if len(raw_tasks) > self.max_tool_tasks:
            if len(raw_tasks) > self.max_tool_tasks + 1:
                raise AgentToolPlannerValidationError(
                    f"tool_plan.tasks may contain at most {self.max_tool_tasks} "
                    "dock leaves plus one termination control"
                )
        if len(raw_dispositions) != len(self.completed_task_ids):
            raise AgentToolPlannerValidationError(
                "tool_plan.dispositions must contain exactly one entry for every "
                "completed narrated task"
            )

        dispositions: list[dict[str, Any]] = []
        action_by_group: dict[str, str] = {}
        action_group_counter = 0
        for index, (raw_disposition, expected_source_id) in enumerate(
            zip(raw_dispositions, self.completed_task_ids), start=1
        ):
            if not isinstance(raw_disposition, Mapping):
                raise AgentToolPlannerValidationError(
                    f"Disposition {index} must be a dictionary"
                )
            self._require_exact_keys(
                raw_disposition,
                _DISPOSITION_KEYS,
                label=f"Disposition {index}",
            )
            source_task_id = raw_disposition.get("source_task_id")
            if source_task_id != expected_source_id:
                raise AgentToolPlannerValidationError(
                    "Dispositions must follow completed response order and use "
                    f"source_task_id '{expected_source_id}' at position {index}"
                )
            decision = str(raw_disposition.get("decision", "")).strip().lower()
            reason = _clean_text(raw_disposition.get("reason"))
            if decision not in {"action", "no_action"}:
                raise AgentToolPlannerValidationError(
                    f"{source_task_id}.decision must be action or no_action"
                )
            if not reason:
                raise AgentToolPlannerValidationError(
                    f"{source_task_id}.disposition reason must be non-empty"
                )
            raw_group_id = raw_disposition.get("group_id")
            if decision == "no_action":
                if raw_group_id is not None:
                    raise AgentToolPlannerValidationError(
                        f"{source_task_id} no_action disposition requires null group_id"
                    )
                group_id = None
            else:
                action_group_counter += 1
                expected_group_id = f"G{action_group_counter}"
                if raw_group_id != expected_group_id:
                    raise AgentToolPlannerValidationError(
                        f"{source_task_id} action disposition must use group_id "
                        f"'{expected_group_id}'"
                    )
                group_id = expected_group_id
                action_by_group[group_id] = source_task_id
            dispositions.append(
                {
                    "source_task_id": source_task_id,
                    "decision": decision,
                    "reason": reason,
                    "group_id": group_id,
                }
            )

        if len(raw_groups) != action_group_counter:
            raise AgentToolPlannerValidationError(
                "tool_plan.groups must contain exactly one group for every action "
                "disposition"
            )
        groups: list[dict[str, Any]] = []
        for index, raw_group in enumerate(raw_groups, start=1):
            group_id = f"G{index}"
            if not isinstance(raw_group, Mapping):
                raise AgentToolPlannerValidationError(
                    f"{group_id} must be a dictionary"
                )
            self._require_exact_keys(raw_group, _GROUP_KEYS, label=group_id)
            if raw_group.get("group_id") != group_id:
                raise AgentToolPlannerValidationError(
                    f"Group {index} must use group_id '{group_id}'"
                )
            expected_source_id = action_by_group.get(group_id)
            if raw_group.get("source_task_id") != expected_source_id:
                raise AgentToolPlannerValidationError(
                    f"{group_id}.source_task_id must match its action disposition"
                )
            title = _clean_text(raw_group.get("title"))
            objective = _clean_text(raw_group.get("objective"))
            raw_tool_task_ids = raw_group.get("tool_task_ids")
            if not title or not objective:
                raise AgentToolPlannerValidationError(
                    f"{group_id}.title and objective must be non-empty"
                )
            if not isinstance(raw_tool_task_ids, list) or not raw_tool_task_ids:
                raise AgentToolPlannerValidationError(
                    f"{group_id}.tool_task_ids must be a non-empty list"
                )
            valid_tool_task_ids = all(
                isinstance(task_id, str)
                and re.fullmatch(r"TP[1-9][0-9]*", task_id)
                for task_id in raw_tool_task_ids
            )
            if (
                not valid_tool_task_ids
                or len(raw_tool_task_ids) != len(set(raw_tool_task_ids))
            ):
                raise AgentToolPlannerValidationError(
                    f"{group_id}.tool_task_ids must contain unique TP1..TPn IDs"
                )
            groups.append(
                {
                    "group_id": group_id,
                    "source_task_id": expected_source_id,
                    "title": title,
                    "objective": objective,
                    "tool_task_ids": list(raw_tool_task_ids),
                }
            )

        group_by_id = {group["group_id"]: group for group in groups}
        raw_termination_decision = raw_plan.get("termination_decision")
        if not isinstance(raw_termination_decision, Mapping):
            raise AgentToolPlannerValidationError(
                "tool_plan.termination_decision must be a dictionary"
            )
        self._require_exact_keys(
            raw_termination_decision,
            _TERMINATION_DECISION_KEYS,
            label="termination_decision",
        )
        termination_choice = str(
            raw_termination_decision.get("decision", "")
        ).strip().lower()
        termination_reason = _clean_text(raw_termination_decision.get("reason"))
        termination_task_reference = raw_termination_decision.get("tool_task_id")
        if termination_choice not in {"continue", "terminate"}:
            raise AgentToolPlannerValidationError(
                "termination_decision.decision must be continue or terminate"
            )
        if not termination_reason:
            raise AgentToolPlannerValidationError(
                "termination_decision.reason must be non-empty"
            )
        if termination_choice == "terminate" and not self.self_termination["enabled"]:
            raise AgentToolPlannerValidationError(
                "termination is prohibited when self_termination access is disabled"
            )
        if termination_choice == "continue" and termination_task_reference is not None:
            raise AgentToolPlannerValidationError(
                "continue requires termination_decision.tool_task_id to be null"
            )
        if not temporary_exit_enabled:
            temporary_exit_choice = "continue"
            temporary_exit_reason = (
                "Temporary-exit access is disabled."
            )
            temporary_exit_rule_id = None
            temporary_exit_task_reference = None
        else:
            raw_temporary_exit_decision = raw_plan.get("temporary_exit_decision")
            if not isinstance(raw_temporary_exit_decision, Mapping):
                raise AgentToolPlannerValidationError(
                    "tool_plan.temporary_exit_decision must be a dictionary"
                )
            self._require_exact_keys(
                raw_temporary_exit_decision,
                _TEMPORARY_EXIT_DECISION_KEYS,
                label="temporary_exit_decision",
            )
            temporary_exit_choice = str(
                raw_temporary_exit_decision.get("decision", "")
            ).strip().lower()
            temporary_exit_reason = _clean_text(
                raw_temporary_exit_decision.get("reason")
            )
            temporary_exit_task_reference = raw_temporary_exit_decision.get(
                "tool_task_id"
            )
            temporary_exit_rule_id = raw_temporary_exit_decision.get("rule_id")
            if temporary_exit_choice not in {"continue", "temporary_exit"}:
                raise AgentToolPlannerValidationError(
                    "temporary_exit_decision.decision must be continue or "
                    "temporary_exit"
                )
            if not temporary_exit_reason:
                raise AgentToolPlannerValidationError(
                    "temporary_exit_decision.reason must be non-empty"
                )
            configured_rule_ids = {
                rule["rule_id"] for rule in self.temporary_exit["rules"]
            }
            if temporary_exit_choice == "continue":
                if (
                    temporary_exit_task_reference is not None
                    or temporary_exit_rule_id is not None
                ):
                    raise AgentToolPlannerValidationError(
                        "temporary_exit continue requires null tool_task_id and "
                        "rule_id"
                    )
            else:
                if termination_choice == "terminate":
                    raise AgentToolPlannerValidationError(
                        "permanent termination outranks temporary exit; a plan "
                        "cannot carry both controls"
                    )
                if not isinstance(temporary_exit_rule_id, str) or not (
                    temporary_exit_rule_id in configured_rule_ids
                ):
                    raise AgentToolPlannerValidationError(
                        "temporary_exit_decision.rule_id must reference a "
                        "configured temporary-exit rule"
                    )
                selected_rule = next(
                    rule for rule in self.temporary_exit["rules"]
                    if rule["rule_id"] == temporary_exit_rule_id
                )
                if self.temporary_exit["current_color"] not in selected_rule["exit_colors"]:
                    raise AgentToolPlannerValidationError(
                        "temporary_exit_decision.rule_id is not eligible for "
                        "the trusted current colour"
                    )

        tasks: list[dict[str, Any]] = []
        seen_leaf_definitions: set[tuple[tuple[str, str], str]] = set()
        termination_tasks: list[dict[str, Any]] = []
        temporary_exit_tasks: list[dict[str, Any]] = []
        ordinary_task_count = 0
        allowed_leaf_kinds = _LEAF_KINDS_V4 if temporary_exit_enabled else _LEAF_KINDS_V3
        allowed_task_keys = _TASK_KEYS_V4 if temporary_exit_enabled else _TASK_KEYS
        for index, raw_task in enumerate(raw_tasks, start=1):
            tool_task_id = f"TP{index}"
            if not isinstance(raw_task, Mapping):
                raise AgentToolPlannerValidationError(
                    f"{tool_task_id} must be a dictionary"
                )
            self._require_exact_keys(raw_task, allowed_task_keys, label=tool_task_id)
            if raw_task.get("tool_task_id") != tool_task_id:
                raise AgentToolPlannerValidationError(
                    f"Tool task {index} must use tool_task_id '{tool_task_id}'"
                )
            kind = str(raw_task.get("kind", "")).strip().lower()
            if kind not in allowed_leaf_kinds:
                raise AgentToolPlannerValidationError(
                    f"{tool_task_id}.kind must be one of "
                    f"{sorted(allowed_leaf_kinds)}"
                )
            leaf_rule_id = raw_task.get("rule_id")
            if kind == "temporary_exit":
                if not isinstance(leaf_rule_id, str) or not leaf_rule_id.strip():
                    raise AgentToolPlannerValidationError(
                        f"{tool_task_id} temporary_exit requires a non-empty "
                        "rule_id"
                    )
                leaf_rule_id = leaf_rule_id.strip()
            elif leaf_rule_id is not None:
                raise AgentToolPlannerValidationError(
                    f"{tool_task_id}.rule_id is only allowed for temporary_exit "
                    "leaves"
                )
            group_id = raw_task.get("group_id")
            source_task_id = raw_task.get("source_task_id")
            if kind in {"terminate_self", "temporary_exit"}:
                if group_id is not None or source_task_id is not None:
                    raise AgentToolPlannerValidationError(
                        f"{tool_task_id} {kind} requires null group_id and "
                        "source_task_id"
                    )
            else:
                ordinary_task_count += 1
                if ordinary_task_count > self.max_tool_tasks:
                    raise AgentToolPlannerValidationError(
                        f"tool_plan may contain at most {self.max_tool_tasks} dock leaves"
                    )
                if group_id not in group_by_id:
                    raise AgentToolPlannerValidationError(
                        f"{tool_task_id}.group_id must name an action group"
                    )
                if source_task_id != group_by_id[group_id]["source_task_id"]:
                    raise AgentToolPlannerValidationError(
                        f"{tool_task_id}.source_task_id must match its group"
                    )
                if source_task_id not in self._completed_task_id_set:
                    raise AgentToolPlannerValidationError(
                        f"{tool_task_id} cannot use a failed or unknown source task"
                    )
            receiver_id = self._validate_receiver(
                raw_task.get("receiver_id"), task_id=tool_task_id, kind=kind
            )
            instruction = _clean_text(raw_task.get("instruction"))
            if not instruction:
                raise AgentToolPlannerValidationError(
                    f"{tool_task_id}.instruction must be non-empty"
                )
            if kind == "terminate_self" and instruction != TERMINATE_SELF_INSTRUCTION:
                raise AgentToolPlannerValidationError(
                    f"{tool_task_id}.instruction must use the canonical termination instruction"
                )
            if kind == "temporary_exit":
                if instruction != temporary_exit_instruction(leaf_rule_id):
                    raise AgentToolPlannerValidationError(
                        f"{tool_task_id}.instruction must use the canonical "
                        "temporary-exit instruction for its rule_id"
                    )
                if leaf_rule_id not in {
                    rule["rule_id"] for rule in self.temporary_exit["rules"]
                }:
                    raise AgentToolPlannerValidationError(
                        f"{tool_task_id} references unconfigured temporary-exit "
                        f"rule {leaf_rule_id!r}"
                    )
            definition = (_receiver_key(receiver_id), instruction.casefold())
            if definition in seen_leaf_definitions:
                raise AgentToolPlannerValidationError(
                    f"Duplicate Tool Plan leaf: {tool_task_id}"
                )
            seen_leaf_definitions.add(definition)
            entry: dict[str, Any] = {
                "kind": kind,
                "tool_task_id": tool_task_id,
                "group_id": group_id,
                "source_task_id": source_task_id,
                "receiver_id": receiver_id,
                "instruction": instruction,
            }
            if temporary_exit_enabled:
                entry["rule_id"] = leaf_rule_id
            tasks.append(entry)
            if kind == "terminate_self":
                termination_tasks.append(tasks[-1])
            elif kind == "temporary_exit":
                temporary_exit_tasks.append(tasks[-1])

        if termination_choice == "terminate":
            if len(termination_tasks) != 1:
                raise AgentToolPlannerValidationError(
                    "terminate requires exactly one terminate_self task"
                )
            termination_task = termination_tasks[0]
            if termination_task is not tasks[-1]:
                raise AgentToolPlannerValidationError(
                    "terminate_self must be the final Tool Plan task"
                )
            if termination_task_reference != termination_task["tool_task_id"]:
                raise AgentToolPlannerValidationError(
                    "termination_decision.tool_task_id must reference the final terminate_self task"
                )
        elif termination_tasks:
            raise AgentToolPlannerValidationError(
                "continue prohibits terminate_self tasks"
            )

        if temporary_exit_choice == "temporary_exit":
            if len(temporary_exit_tasks) != 1:
                raise AgentToolPlannerValidationError(
                    "temporary_exit requires exactly one temporary_exit task"
                )
            temporary_exit_task = temporary_exit_tasks[0]
            if temporary_exit_task is not tasks[-1]:
                raise AgentToolPlannerValidationError(
                    "temporary_exit must be the final Tool Plan task"
                )
            if temporary_exit_task["rule_id"] != temporary_exit_rule_id:
                raise AgentToolPlannerValidationError(
                    "temporary_exit_decision.rule_id must match the final "
                    "temporary_exit leaf rule_id"
                )
            if temporary_exit_task_reference != temporary_exit_task["tool_task_id"]:
                raise AgentToolPlannerValidationError(
                    "temporary_exit_decision.tool_task_id must reference the "
                    "final temporary_exit task"
                )
        elif temporary_exit_tasks:
            raise AgentToolPlannerValidationError(
                "temporary_exit continue prohibits temporary_exit tasks"
            )

        for group in groups:
            expected_ids = [
                task["tool_task_id"]
                for task in tasks
                if task["group_id"] == group["group_id"]
            ]
            if group["tool_task_ids"] != expected_ids:
                raise AgentToolPlannerValidationError(
                    f"{group['group_id']}.tool_task_ids must exactly match its "
                    "flat leaves in execution order"
                )

        no_action_reason = raw_plan.get("no_action_reason")
        if ordinary_task_count:
            if no_action_reason is not None:
                raise AgentToolPlannerValidationError(
                    "A global action plan requires no_action_reason to be null"
                )
        else:
            no_action_reason = _clean_text(no_action_reason)
            if not no_action_reason:
                raise AgentToolPlannerValidationError(
                    "A zero-leaf global plan requires a non-empty no_action_reason"
                )

        parsed_plan: dict[str, Any] = {
            "plan_title": plan_title,
            "dispositions": dispositions,
            "groups": groups,
            "tasks": tasks,
            "no_action_reason": no_action_reason,
            "termination_decision": {
                "decision": termination_choice,
                "reason": termination_reason,
                "tool_task_id": termination_task_reference,
            },
        }
        if temporary_exit_enabled:
            parsed_plan["temporary_exit_decision"] = {
                "decision": temporary_exit_choice,
                "reason": temporary_exit_reason,
                "tool_task_id": temporary_exit_task_reference,
                "rule_id": temporary_exit_rule_id,
            }
        return parsed_plan

    @staticmethod
    def _correction_prompt(base_prompt: str, error: str) -> str:
        return (
            f"{base_prompt}\n\n"
            "## Correction required\n"
            "The previous output violated the global Tool Planner contract:\n"
            f"{error}\n\n"
            "Return a completely corrected JSON object using only the required "
            "tool_plan envelope. Return JSON only."
        )

    def _runtime_plan(self, semantic_plan: Mapping[str, Any]) -> dict[str, Any]:
        tasks = [
            {
                **dict(task),
                "status": "pending",
                "tool": None,
                "error": None,
                "attempts": [],
            }
            for task in semantic_plan["tasks"]
        ]
        runtime_plan: dict[str, Any] = {
            "schema_version": (
                TOOL_PLAN_SCHEMA_VERSION_V4
                if self.temporary_exit["enabled"]
                else TOOL_PLAN_SCHEMA_VERSION
            ),
            "parent_task_ids": list(self.parent_task_ids),
            "plan_title": semantic_plan["plan_title"],
            "dispositions": _json_copy(
                semantic_plan["dispositions"], label="plan dispositions"
            ),
            "groups": _json_copy(semantic_plan["groups"], label="plan groups"),
            "tasks": tasks,
            "current_tool_task_index": 0,
            "status": "planned" if tasks else "completed",
            "no_action_reason": semantic_plan["no_action_reason"],
            "termination_decision": _json_copy(
                semantic_plan["termination_decision"],
                label="termination decision",
            ),
        }
        if self.temporary_exit["enabled"]:
            runtime_plan["temporary_exit_decision"] = _json_copy(
                semantic_plan["temporary_exit_decision"],
                label="temporary exit decision",
            )
        return runtime_plan

    def generate_plan(self) -> dict[str, Any]:
        self.tool_plan = {}
        self.built_tools = []
        self.attempts = []
        self.last_error = None
        self.raw_response = None
        try:
            base_prompt, system_message = self.read_contract()
        except Exception as exc:
            self.last_error = str(exc)
            raise
        if not callable(self.llm):
            self.last_error = "llm must be callable"
            raise AgentToolPlannerError(self.last_error)

        from simulation_engine.continuation.content_recovery import ContentStage
        recovery = ContentStage(self.llm, 'agent_tool_planner', 'global_tools',
                                {"prompt": base_prompt, "system_message": system_message})
        self.local_repairs = recovery.local_repairs
        previous_error = recovery.previous_error
        last_exception: Exception | None = None
        for attempt_number in range(1, recovery.attempt_limit(self.retry_count) + 1):
            prompt = (
                base_prompt
                if not previous_error
                else self._correction_prompt(base_prompt, previous_error)
            )
            try:
                raw_response = recovery.call(
                    {"system_message": system_message, "prompt": prompt}
                )
                self.raw_response = raw_response
                try:
                    semantic_plan = self.parse_response(raw_response)
                except AgentToolPlannerValidationError as exc:
                    semantic_plan = recovery.repair(
                        raw_response, exc, parse=self._parse_object,
                        validate=self._validate_response, policy=self._repair_policy())
            except Exception as exc:
                recovery.reject(exc)
                last_exception = exc
                previous_error = str(exc)
                self.last_error = previous_error
                self.attempts.append(
                    {
                        "attempt": attempt_number,
                        "status": "error",
                        "error": previous_error,
                    }
                )
                continue
            recovery.accept(semantic_plan)
            self.tool_plan = _json_copy(
                self._runtime_plan(semantic_plan), label="runtime Tool Plan"
            )
            self.last_error = None
            self.attempts.append({"attempt": attempt_number, "status": "ok"})
            return _json_copy(self.tool_plan, label="runtime Tool Plan")

        recovery.exhaust(self.last_error or "Content repairs exhausted")
        from simulation_engine.continuation.provider import halt_content_exhausted
        halt_content_exhausted(self.llm, "agent_tool_planner", self.last_error or "Content repairs exhausted")
        raise AgentToolPlannerError(
            f"Global Tool Planning failed after {self.retry_count} attempts: "
            f"{self.last_error or 'unknown error'}"
        ) from last_exception

    def _validate_executor_response(
        self, raw_response: Any, *, current_task: Mapping[str, Any]
    ) -> dict[str, Any]:
        response = self._repair_object(raw_response, label="Tool Execution response")
        self._require_exact_keys(response, {"tool"}, label="Tool Execution response")
        raw_tool = response.get("tool")
        if not isinstance(raw_tool, Mapping):
            raise AgentToolPlannerValidationError(
                "Tool Execution response.tool must be a dictionary"
            )
        kind = current_task.get("kind")
        if kind == "terminate_self":
            if dict(raw_tool) != {
                "receiver_id": RESERVED_TERMINATION_RECEIVER,
                "content": ["TRUE"],
            }:
                raise AgentToolPlannerValidationError(
                    "terminate_self must build exactly the reserved termination tool"
                )
            return {
                "receiver_id": RESERVED_TERMINATION_RECEIVER,
                "content": ["TRUE"],
            }
        if kind == "temporary_exit":
            rule_id = current_task.get("rule_id")
            expected_tool = {
                "receiver_id": RESERVED_TEMPORARY_EXIT_RECEIVER,
                "content": [{"rule_id": rule_id}],
            }
            if dict(raw_tool) != expected_tool:
                raise AgentToolPlannerValidationError(
                    "temporary_exit must build exactly the reserved "
                    "temporary-exit tool for its rule_id"
                )
            return {
                "receiver_id": RESERVED_TEMPORARY_EXIT_RECEIVER,
                "content": [{"rule_id": rule_id}],
            }
        unsupported = set(raw_tool) - _TOOL_KEYS
        missing = {"receiver_id", "content"} - set(raw_tool)
        if missing or unsupported:
            detail = missing if missing else unsupported
            prefix = "missing" if missing else "unsupported"
            raise AgentToolPlannerValidationError(
                f"Tool contains {prefix} fields: "
                + ", ".join(sorted(str(item) for item in detail))
            )
        receiver_id = _normalize_receiver_id(
            raw_tool.get("receiver_id"), label="Tool receiver_id"
        )
        if (
            isinstance(receiver_id, str)
            and receiver_id.casefold() == RESERVED_TERMINATION_RECEIVER
        ):
            raise AgentToolPlannerValidationError(
                "terminate is forbidden for ordinary dock leaves"
            )
        if (
            isinstance(receiver_id, str)
            and receiver_id.casefold() == RESERVED_TEMPORARY_EXIT_RECEIVER
        ):
            raise AgentToolPlannerValidationError(
                "temporary_exit is forbidden for ordinary dock leaves"
            )
        if _receiver_key(receiver_id) != _receiver_key(current_task["receiver_id"]):
            raise AgentToolPlannerValidationError(
                "Tool receiver_id must exactly match the current leaf receiver_id"
            )
        content = raw_tool.get("content")
        if not isinstance(content, list) or not content:
            raise AgentToolPlannerValidationError(
                "Tool content must be a non-empty list"
            )
        tool: dict[str, Any] = {
            "receiver_id": receiver_id,
            "content": _json_copy(content, label="Tool content"),
        }
        for field in ("action_key", "element_type", "narrative"):
            if field in raw_tool:
                value = raw_tool[field]
                if not isinstance(value, str) or not value.strip():
                    raise AgentToolPlannerValidationError(
                        f"Tool {field} must be a non-empty string when supplied"
                    )
                tool[field] = value.strip()
        return tool

    def _executor_payload(
        self, *, task_index: int, task: Mapping[str, Any]
    ) -> dict[str, Any]:
        return {
            "current_decision_point": self.current_decision_point,
            "current_tick": self.current_tick,
            "tool_plan": _json_copy(self.tool_plan, label="evolving Tool Plan"),
            "current_tool_task_index": task_index,
            "current_tool_task": _json_copy(task, label="current Tool task"),
            "ABM_snapshot": _json_copy(self.ABM_snapshot, label="ABM_snapshot"),
            "network_snapshot": _json_copy(
                self.network_snapshot, label="network_snapshot"
            ),
        }

    def execute_plan(self) -> dict[str, Any]:
        if not self.tool_plan:
            raise AgentToolPlannerExecutionError(
                "A validated global Tool Plan is required before execution"
            )
        tasks = self.tool_plan.get("tasks")
        if not isinstance(tasks, list):
            raise AgentToolPlannerExecutionError(
                "Runtime Tool Plan tasks must be a list"
            )
        if not tasks:
            self.tool_plan["current_tool_task_index"] = 0
            self.tool_plan["status"] = "completed"
            return _json_copy(self.tool_plan, label="completed no-action Tool Plan")
        if self.tool_plan.get("status") == "completed":
            return _json_copy(self.tool_plan, label="completed Tool Plan")
        if self.tool_plan.get("status") != "planned":
            raise AgentToolPlannerExecutionError(
                "Tool Plan must be in planned state before execution"
            )
        if not callable(self.executor):
            raise AgentToolPlannerExecutionError("executor must be callable")

        self.tool_plan["status"] = "running"
        self.built_tools = []
        for task_index, task in enumerate(tasks):
            self.tool_plan["current_tool_task_index"] = task_index
            task["status"] = "running"
            task["tool"] = None
            task["error"] = None
            task["attempts"] = []
            payload = self._executor_payload(task_index=task_index, task=task)
            try:
                raw_response = self.executor(payload)
                tool = self._validate_executor_response(
                    raw_response, current_task=task
                )
            except Exception as exc:
                error = str(exc) or type(exc).__name__
                task["status"] = "failed"
                task["error"] = error
                task["attempts"].append(
                    {"attempt": 1, "status": "error", "error": error}
                )
                continue
            task["tool"] = tool
            task["status"] = "completed"
            task["attempts"].append({"attempt": 1, "status": "ok"})
            self.built_tools.append(
                _json_copy(tool, label=f"{task['tool_task_id']} tool")
            )

        self.tool_plan["current_tool_task_index"] = len(tasks)
        self.tool_plan["status"] = "completed"
        return _json_copy(self.tool_plan, label="completed Tool Plan")

    def plan_and_execute(self) -> dict[str, Any]:
        self.generate_plan()
        return self.execute_plan()


__all__ = [
    "AgentToolPlannerContractError",
    "AgentToolPlannerError",
    "AgentToolPlannerExecutionError",
    "AgentToolPlannerValidationError",
    "Agent_tool_planner",
    "DEFAULT_MAX_TOOL_TASKS",
    "DEFAULT_RETRY_COUNT",
    "HARD_MAX_MASTER_TASKS",
    "HARD_MAX_TOOL_TASKS",
    "TOOL_PLAN_SCHEMA_VERSION",
    "TOOL_PLAN_SCHEMA_VERSION_V4",
    "RESERVED_TEMPORARY_EXIT_RECEIVER",
    "RESERVED_TERMINATION_RECEIVER",
    "TERMINATE_SELF_INSTRUCTION",
    "temporary_exit_instruction",
]
