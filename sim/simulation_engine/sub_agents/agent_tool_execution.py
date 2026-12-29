"""One-leaf docking-tool construction for the simulation Agent runtime."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from typing import Any

from simulation_engine.shared.json_repair import repair_json_object
from simulation_engine.shared.response_repair import RepairPolicy, Shape, names
from simulation_engine.sub_agents import agent_tool_execution_contract as atec


DEFAULT_RETRY_COUNT = 3
HARD_MAX_TOOL_TASKS = 50
HARD_MAX_PARENT_TASKS = 50
RECENT_TOOL_HISTORY_LIMIT = 6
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


_EXECUTION_PAYLOAD_KEYS = {
    "current_decision_point",
    "current_tick",
    "tool_plan",
    "current_tool_task_index",
    "current_tool_task",
    "ABM_snapshot",
    "network_snapshot",
}
_RUNTIME_PLAN_KEYS = {
    "schema_version",
    "parent_task_ids",
    "plan_title",
    "dispositions",
    "groups",
    "tasks",
    "current_tool_task_index",
    "status",
    "no_action_reason",
    "termination_decision",
}
_RUNTIME_PLAN_KEYS_V4 = _RUNTIME_PLAN_KEYS | {"temporary_exit_decision"}
_RUNTIME_TASK_KEYS = {
    "kind",
    "tool_task_id",
    "group_id",
    "source_task_id",
    "receiver_id",
    "instruction",
    "status",
    "tool",
    "error",
    "attempts",
}
_RUNTIME_TASK_KEYS_V4 = _RUNTIME_TASK_KEYS | {"rule_id"}
_TERMINATION_DECISION_KEYS = {"decision", "reason", "tool_task_id"}
_TEMPORARY_EXIT_DECISION_KEYS = {
    "decision",
    "reason",
    "tool_task_id",
    "rule_id",
}
_RUNTIME_DISPOSITION_KEYS = {
    "source_task_id",
    "decision",
    "reason",
    "group_id",
}
_RUNTIME_GROUP_KEYS = {
    "group_id",
    "source_task_id",
    "title",
    "objective",
    "tool_task_ids",
}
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
    "client_secret",
    "credentials",
    "password",
    "private_key",
    "raw_response",
    "secret",
    "token",
}


class AgentToolExecutionError(RuntimeError):
    """Raised when one Tool Execution leaf exhausts its generation attempts."""


class AgentToolExecutionContractError(ValueError):
    """Raised when the external Tool Execution contract is unusable."""


class AgentToolExecutionInputError(ValueError):
    """Raised before generation when the Planner payload is inconsistent."""


class AgentToolExecutionValidationError(ValueError):
    """Raised when generated output is not exactly one valid locked tool."""


def _json_copy(value: Any, *, label: str) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be JSON-compatible") from exc


def _canonical_json(value: Any, *, label: str) -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise AgentToolExecutionInputError(
            f"{label} must be JSON-compatible"
        ) from exc


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _is_private_context_key(key: str) -> bool:
    normalized = key.casefold().replace("-", "_").strip()
    if normalized in _PRIVATE_CONTEXT_KEYS:
        return True
    if "raw_response" in normalized:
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
        return _safe_error(value)
    return value


def _safe_error(error: Any) -> str:
    text = str(error).strip() or type(error).__name__
    pattern = re.compile(
        r"(?i)(api[_ -]?key|credential|password|secret|[a-z_]*token)"
        r"(\s*[:=]\s*)([^\s,;]+)"
    )
    return pattern.sub(r"\1\2[REDACTED]", text)


def _receiver_key(receiver_id: Any) -> tuple[str, str]:
    return (
        type(receiver_id).__name__,
        json.dumps(receiver_id, ensure_ascii=False, allow_nan=False),
    )


def _normalize_receiver_id(
    receiver_id: Any,
    *,
    error_type: type[ValueError],
    label: str,
) -> str | int | float:
    if receiver_id is None or isinstance(receiver_id, bool):
        raise error_type(f"{label} must be a non-empty string or finite number")
    if isinstance(receiver_id, str):
        if not receiver_id.strip():
            raise error_type(
                f"{label} must be a non-empty string or finite number"
            )
        return receiver_id.strip()
    if isinstance(receiver_id, int):
        return receiver_id
    if isinstance(receiver_id, float) and math.isfinite(receiver_id):
        return receiver_id
    raise error_type(f"{label} must be a non-empty string or finite number")


class Agent_tool_execution:
    """Reusable callable that constructs one locked Tool Plan leaf per call."""

    def __init__(
        self,
        llm: Callable[[Any], Any] | None = None,
        retry_count: int = DEFAULT_RETRY_COUNT,
    ):
        if (
            isinstance(retry_count, bool)
            or not isinstance(retry_count, int)
            or retry_count <= 0
        ):
            raise ValueError("retry_count must be a positive integer")
        self.llm = llm
        self.retry_count = retry_count

        self.tool: dict[str, Any] = {}
        self.attempts: list[dict[str, Any]] = []
        self.last_error: str | None = None
        self.raw_response: Any = None
        self.execution_history: list[dict[str, Any]] = []

    @staticmethod
    def _require_exact_keys(
        value: Mapping[str, Any],
        expected: set[str],
        *,
        label: str,
        error_type: type[ValueError],
    ) -> None:
        actual = set(value)
        missing = expected - actual
        extras = actual - expected
        if missing:
            raise error_type(
                f"{label} is missing required fields: "
                + ", ".join(sorted(str(item) for item in missing))
            )
        if extras:
            raise error_type(
                f"{label} contains unsupported fields: "
                + ", ".join(sorted(str(item) for item in extras))
            )

    @staticmethod
    def _candidate_task_id(payload: Any) -> str | None:
        if not isinstance(payload, Mapping):
            return None
        current = payload.get("current_tool_task")
        if not isinstance(current, Mapping):
            return None
        task_id = current.get("tool_task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            return None
        return task_id.strip()

    @staticmethod
    def _candidate_source_task_id(payload: Any) -> str | None:
        if not isinstance(payload, Mapping):
            return None
        current = payload.get("current_tool_task")
        if not isinstance(current, Mapping):
            return None
        source_task_id = current.get("source_task_id")
        if not isinstance(source_task_id, str) or not source_task_id.strip():
            return None
        return source_task_id.strip()

    @staticmethod
    def _validate_runtime_task(
        raw_task: Any,
        *,
        task_index: int,
        expected_status: set[str],
        temporary_exit_enabled: bool,
    ) -> dict[str, Any]:
        expected_task_id = f"TP{task_index + 1}"
        if not isinstance(raw_task, Mapping):
            raise AgentToolExecutionInputError(
                f"{expected_task_id} must be a dictionary"
            )
        Agent_tool_execution._require_exact_keys(
            raw_task,
            _RUNTIME_TASK_KEYS_V4 if temporary_exit_enabled else _RUNTIME_TASK_KEYS,
            label=expected_task_id,
            error_type=AgentToolExecutionInputError,
        )
        if raw_task.get("tool_task_id") != expected_task_id:
            raise AgentToolExecutionInputError(
                f"Tool task {task_index + 1} must use tool_task_id "
                f"'{expected_task_id}'"
            )
        kind = str(raw_task.get("kind", "")).strip().lower()
        allowed_kinds = (
            {"dock", "terminate_self", "temporary_exit"}
            if temporary_exit_enabled
            else {"dock", "terminate_self"}
        )
        if kind not in allowed_kinds:
            raise AgentToolExecutionInputError(
                f"{expected_task_id}.kind must be one of {sorted(allowed_kinds)}"
            )
        leaf_rule_id = raw_task.get("rule_id") if temporary_exit_enabled else None
        if temporary_exit_enabled:
            if kind == "temporary_exit":
                if not isinstance(leaf_rule_id, str) or not leaf_rule_id.strip():
                    raise AgentToolExecutionInputError(
                        f"{expected_task_id} temporary_exit requires a non-empty "
                        "rule_id"
                    )
                leaf_rule_id = leaf_rule_id.strip()
            elif leaf_rule_id is not None:
                raise AgentToolExecutionInputError(
                    f"{expected_task_id}.rule_id is only allowed for "
                    "temporary_exit leaves"
                )
        group_id = raw_task.get("group_id")
        source_task_id = raw_task.get("source_task_id")
        if kind in {"terminate_self", "temporary_exit"}:
            if group_id is not None or source_task_id is not None:
                raise AgentToolExecutionInputError(
                    f"{expected_task_id} {kind} requires null group/source"
                )
        else:
            if not isinstance(group_id, str) or not re.fullmatch(
                r"G[1-9][0-9]*", group_id
            ):
                raise AgentToolExecutionInputError(
                    f"{expected_task_id}.group_id must use the G1..Gn format"
                )
            if not isinstance(source_task_id, str) or not re.fullmatch(
                r"T[1-9][0-9]*", source_task_id
            ):
                raise AgentToolExecutionInputError(
                    f"{expected_task_id}.source_task_id must use the T1..TN format"
                )
        receiver_id = _normalize_receiver_id(
            raw_task.get("receiver_id"),
            error_type=AgentToolExecutionInputError,
            label=f"{expected_task_id}.receiver_id",
        )
        instruction = _clean_text(raw_task.get("instruction"))
        if not instruction:
            raise AgentToolExecutionInputError(
                f"{expected_task_id}.instruction must be non-empty"
            )
        if kind == "terminate_self" and instruction != TERMINATE_SELF_INSTRUCTION:
            raise AgentToolExecutionInputError(
                f"{expected_task_id}.instruction is not the canonical termination instruction"
            )
        if kind == "terminate_self" and receiver_id != RESERVED_TERMINATION_RECEIVER:
            raise AgentToolExecutionInputError(
                f"{expected_task_id}.receiver_id must be exactly 'terminate'"
            )
        if kind == "temporary_exit":
            if receiver_id != RESERVED_TEMPORARY_EXIT_RECEIVER:
                raise AgentToolExecutionInputError(
                    f"{expected_task_id}.receiver_id must be exactly 'temporary_exit'"
                )
            if instruction != temporary_exit_instruction(leaf_rule_id):
                raise AgentToolExecutionInputError(
                    f"{expected_task_id}.instruction is not the canonical "
                    "temporary-exit instruction for its rule_id"
                )
        if kind == "dock" and isinstance(receiver_id, str) and (
            receiver_id.casefold() == RESERVED_TERMINATION_RECEIVER
            or receiver_id.casefold() == RESERVED_TEMPORARY_EXIT_RECEIVER
        ):
            raise AgentToolExecutionInputError(
                f"{expected_task_id} dock leaf cannot use a reserved lifecycle receiver"
            )
        status = raw_task.get("status")
        if status not in expected_status:
            expected_text = ", ".join(sorted(expected_status))
            raise AgentToolExecutionInputError(
                f"{expected_task_id}.status must be one of: {expected_text}"
            )
        attempts = raw_task.get("attempts")
        if not isinstance(attempts, list):
            raise AgentToolExecutionInputError(
                f"{expected_task_id}.attempts must be a list"
            )
        normalized: dict[str, Any] = {
            "kind": kind,
            "tool_task_id": expected_task_id,
            "group_id": group_id,
            "source_task_id": source_task_id,
            "receiver_id": receiver_id,
            "instruction": instruction,
            "status": status,
            "tool": _json_copy(raw_task.get("tool"), label=f"{expected_task_id}.tool"),
            "error": _json_copy(
                raw_task.get("error"),
                label=f"{expected_task_id}.error",
            ),
            "attempts": _json_copy(
                attempts,
                label=f"{expected_task_id}.attempts",
            ),
        }
        if temporary_exit_enabled:
            normalized["rule_id"] = leaf_rule_id
        return normalized

    def validate_context(self, payload: Any) -> dict[str, Any]:
        """Validate one immutable Planner-to-Execution payload."""
        if not isinstance(payload, Mapping):
            raise AgentToolExecutionInputError(
                "Tool Execution payload must be a dictionary"
            )
        self._require_exact_keys(
            payload,
            _EXECUTION_PAYLOAD_KEYS,
            label="Tool Execution payload",
            error_type=AgentToolExecutionInputError,
        )
        detached = _json_copy(dict(payload), label="Tool Execution payload")
        for field, minimum in (("current_decision_point", 1), ("current_tick", 0)):
            value = detached[field]
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise AgentToolExecutionInputError(
                    f"{field} must be an integer >= {minimum}"
                )

        raw_plan = detached.get("tool_plan")
        if not isinstance(raw_plan, Mapping):
            raise AgentToolExecutionInputError("tool_plan must be a dictionary")
        plan_schema_version = raw_plan.get("schema_version")
        if plan_schema_version == TOOL_PLAN_SCHEMA_VERSION_V4:
            temporary_exit_enabled = True
            expected_plan_keys = _RUNTIME_PLAN_KEYS_V4
        elif plan_schema_version == TOOL_PLAN_SCHEMA_VERSION:
            temporary_exit_enabled = False
            expected_plan_keys = _RUNTIME_PLAN_KEYS
        else:
            raise AgentToolExecutionInputError(
                f"tool_plan.schema_version must be "
                f"{TOOL_PLAN_SCHEMA_VERSION} or {TOOL_PLAN_SCHEMA_VERSION_V4}"
            )
        self._require_exact_keys(
            raw_plan,
            expected_plan_keys,
            label="tool_plan",
            error_type=AgentToolExecutionInputError,
        )
        parent_task_ids = raw_plan.get("parent_task_ids")
        if (
            not isinstance(parent_task_ids, list)
            or not 1 <= len(parent_task_ids) <= HARD_MAX_PARENT_TASKS
        ):
            raise AgentToolExecutionInputError(
                f"tool_plan.parent_task_ids must contain between 1 and "
                f"{HARD_MAX_PARENT_TASKS} IDs"
            )
        for index, parent_task_id in enumerate(parent_task_ids, start=1):
            if parent_task_id != f"T{index}":
                raise AgentToolExecutionInputError(
                    "tool_plan.parent_task_ids must be sequential T1..TN"
                )
        parent_task_id_set = set(parent_task_ids)
        if not _clean_text(raw_plan.get("plan_title")):
            raise AgentToolExecutionInputError(
                "tool_plan.plan_title must be non-empty"
            )

        raw_dispositions = raw_plan.get("dispositions")
        if not isinstance(raw_dispositions, list):
            raise AgentToolExecutionInputError(
                "tool_plan.dispositions must be a list"
            )
        action_by_group: dict[str, str] = {}
        seen_sources: set[str] = set()
        action_index = 0
        previous_parent_position = 0
        for position, disposition in enumerate(raw_dispositions, start=1):
            if not isinstance(disposition, Mapping):
                raise AgentToolExecutionInputError(
                    f"Disposition {position} must be a dictionary"
                )
            self._require_exact_keys(
                disposition,
                _RUNTIME_DISPOSITION_KEYS,
                label=f"Disposition {position}",
                error_type=AgentToolExecutionInputError,
            )
            source_task_id = disposition.get("source_task_id")
            if (
                source_task_id not in parent_task_id_set
                or source_task_id in seen_sources
            ):
                raise AgentToolExecutionInputError(
                    "Disposition source_task_ids must be unique parent task IDs"
                )
            parent_position = parent_task_ids.index(source_task_id) + 1
            if parent_position <= previous_parent_position:
                raise AgentToolExecutionInputError(
                    "Dispositions must follow parent task order"
                )
            previous_parent_position = parent_position
            seen_sources.add(source_task_id)
            decision = disposition.get("decision")
            reason = _clean_text(disposition.get("reason"))
            group_id = disposition.get("group_id")
            if decision not in {"action", "no_action"} or not reason:
                raise AgentToolExecutionInputError(
                    "Each disposition requires action|no_action and a non-empty reason"
                )
            if decision == "no_action":
                if group_id is not None:
                    raise AgentToolExecutionInputError(
                        "A no_action disposition requires null group_id"
                    )
                continue
            action_index += 1
            expected_group_id = f"G{action_index}"
            if group_id != expected_group_id:
                raise AgentToolExecutionInputError(
                    "Action disposition group IDs must be sequential G1..Gn"
                )
            action_by_group[group_id] = source_task_id

        raw_groups = raw_plan.get("groups")
        if not isinstance(raw_groups, list):
            raise AgentToolExecutionInputError("tool_plan.groups must be a list")
        if len(raw_groups) != len(action_by_group):
            raise AgentToolExecutionInputError(
                "tool_plan.groups must match the action dispositions"
            )
        group_sources: dict[str, str] = {}
        for position, group in enumerate(raw_groups, start=1):
            group_id = f"G{position}"
            if not isinstance(group, Mapping):
                raise AgentToolExecutionInputError(
                    f"{group_id} must be a dictionary"
                )
            self._require_exact_keys(
                group,
                _RUNTIME_GROUP_KEYS,
                label=group_id,
                error_type=AgentToolExecutionInputError,
            )
            if group.get("group_id") != group_id:
                raise AgentToolExecutionInputError(
                    f"Group {position} must use group_id '{group_id}'"
                )
            source_task_id = group.get("source_task_id")
            if source_task_id != action_by_group.get(group_id):
                raise AgentToolExecutionInputError(
                    f"{group_id}.source_task_id must match its action disposition"
                )
            if not _clean_text(group.get("title")) or not _clean_text(
                group.get("objective")
            ):
                raise AgentToolExecutionInputError(
                    f"{group_id}.title and objective must be non-empty"
                )
            tool_task_ids = group.get("tool_task_ids")
            if not isinstance(tool_task_ids, list) or not tool_task_ids:
                raise AgentToolExecutionInputError(
                    f"{group_id}.tool_task_ids must be a non-empty list"
                )
            group_sources[group_id] = source_task_id
        if raw_plan.get("status") != "running":
            raise AgentToolExecutionInputError(
                "tool_plan.status must be 'running' during Tool Execution"
            )
        raw_termination = raw_plan.get("termination_decision")
        if not isinstance(raw_termination, Mapping):
            raise AgentToolExecutionInputError(
                "tool_plan.termination_decision must be a dictionary"
            )
        self._require_exact_keys(
            raw_termination,
            _TERMINATION_DECISION_KEYS,
            label="termination_decision",
            error_type=AgentToolExecutionInputError,
        )
        termination_choice = raw_termination.get("decision")
        termination_reason = _clean_text(raw_termination.get("reason"))
        termination_reference = raw_termination.get("tool_task_id")
        if termination_choice not in {"continue", "terminate"} or not termination_reason:
            raise AgentToolExecutionInputError(
                "termination_decision requires continue|terminate and a non-empty reason"
            )
        if termination_choice == "continue" and termination_reference is not None:
            raise AgentToolExecutionInputError(
                "continue requires a null termination tool_task_id"
            )
        if not temporary_exit_enabled:
            temporary_exit_choice = "continue"
            temporary_exit_reference = None
            temporary_exit_rule_id = None
        else:
            raw_temporary = raw_plan.get("temporary_exit_decision")
            if not isinstance(raw_temporary, Mapping):
                raise AgentToolExecutionInputError(
                    "tool_plan.temporary_exit_decision must be a dictionary"
                )
            self._require_exact_keys(
                raw_temporary,
                _TEMPORARY_EXIT_DECISION_KEYS,
                label="temporary_exit_decision",
                error_type=AgentToolExecutionInputError,
            )
            temporary_exit_choice = raw_temporary.get("decision")
            temporary_exit_reason = _clean_text(raw_temporary.get("reason"))
            temporary_exit_reference = raw_temporary.get("tool_task_id")
            temporary_exit_rule_id = raw_temporary.get("rule_id")
            if temporary_exit_choice not in {"continue", "temporary_exit"}:
                raise AgentToolExecutionInputError(
                    "temporary_exit_decision requires continue|temporary_exit"
                )
            if not temporary_exit_reason:
                raise AgentToolExecutionInputError(
                    "temporary_exit_decision requires a non-empty reason"
                )
            if temporary_exit_choice == "continue":
                if (
                    temporary_exit_reference is not None
                    or temporary_exit_rule_id is not None
                ):
                    raise AgentToolExecutionInputError(
                        "temporary_exit continue requires null tool_task_id and "
                        "rule_id"
                    )
            elif termination_choice == "terminate":
                raise AgentToolExecutionInputError(
                    "permanent termination outranks temporary exit; the plan "
                    "cannot carry both controls"
                )

        tasks = raw_plan.get("tasks")
        if not isinstance(tasks, list) or not 1 <= len(tasks) <= HARD_MAX_TOOL_TASKS + 1:
            raise AgentToolExecutionInputError(
                f"tool_plan.tasks must contain between 1 and "
                f"{HARD_MAX_TOOL_TASKS + 1} leaves"
            )
        cursor = detached.get("current_tool_task_index")
        if isinstance(cursor, bool) or not isinstance(cursor, int):
            raise AgentToolExecutionInputError(
                "current_tool_task_index must be a zero-based integer"
            )
        if not 0 <= cursor < len(tasks):
            raise AgentToolExecutionInputError(
                "current_tool_task_index is outside the Tool Plan task range"
            )
        if raw_plan.get("current_tool_task_index") != cursor:
            raise AgentToolExecutionInputError(
                "Outer and tool_plan current_tool_task_index values must match"
            )

        normalized_tasks: list[dict[str, Any]] = []
        termination_tasks: list[dict[str, Any]] = []
        temporary_exit_tasks: list[dict[str, Any]] = []
        ordinary_task_count = 0
        for task_index, raw_task in enumerate(tasks):
            if task_index < cursor:
                expected_status = {"completed", "failed"}
            elif task_index == cursor:
                expected_status = {"running"}
            else:
                expected_status = {"pending"}
            normalized_task = self._validate_runtime_task(
                raw_task,
                task_index=task_index,
                expected_status=expected_status,
                temporary_exit_enabled=temporary_exit_enabled,
            )
            if normalized_task["kind"] == "terminate_self":
                termination_tasks.append(normalized_task)
            elif normalized_task["kind"] == "temporary_exit":
                temporary_exit_tasks.append(normalized_task)
            else:
                ordinary_task_count += 1
                group_id = normalized_task["group_id"]
                if group_id not in group_sources:
                    raise AgentToolExecutionInputError(
                        f"{normalized_task['tool_task_id']}.group_id is not an action group"
                    )
                if normalized_task["source_task_id"] != group_sources[group_id]:
                    raise AgentToolExecutionInputError(
                        f"{normalized_task['tool_task_id']}.source_task_id must match "
                        "its action group"
                    )
            normalized_tasks.append(normalized_task)

        if ordinary_task_count > HARD_MAX_TOOL_TASKS:
            raise AgentToolExecutionInputError(
                f"tool_plan may contain at most {HARD_MAX_TOOL_TASKS} dock leaves"
            )
        if ordinary_task_count and raw_plan.get("no_action_reason") is not None:
            raise AgentToolExecutionInputError(
                "A running plan with dock leaves requires no_action_reason to be null"
            )
        if not ordinary_task_count and not _clean_text(raw_plan.get("no_action_reason")):
            raise AgentToolExecutionInputError(
                "A plan without dock leaves requires a non-empty no_action_reason"
            )
        if termination_choice == "terminate":
            if len(termination_tasks) != 1 or termination_tasks[0] is not normalized_tasks[-1]:
                raise AgentToolExecutionInputError(
                    "terminate requires exactly one final terminate_self task"
                )
            if termination_reference != termination_tasks[0]["tool_task_id"]:
                raise AgentToolExecutionInputError(
                    "termination_decision must reference the final terminate_self task"
                )
        elif termination_tasks:
            raise AgentToolExecutionInputError(
                "continue prohibits terminate_self tasks"
            )
        if temporary_exit_choice == "temporary_exit":
            if (
                len(temporary_exit_tasks) != 1
                or temporary_exit_tasks[0] is not normalized_tasks[-1]
            ):
                raise AgentToolExecutionInputError(
                    "temporary_exit requires exactly one final temporary_exit task"
                )
            if temporary_exit_rule_id != temporary_exit_tasks[0]["rule_id"]:
                raise AgentToolExecutionInputError(
                    "temporary_exit_decision.rule_id must match the final "
                    "temporary_exit leaf rule_id"
                )
            if temporary_exit_reference != temporary_exit_tasks[0]["tool_task_id"]:
                raise AgentToolExecutionInputError(
                    "temporary_exit_decision must reference the final "
                    "temporary_exit task"
                )
        elif temporary_exit_tasks:
            raise AgentToolExecutionInputError(
                "temporary_exit continue prohibits temporary_exit tasks"
            )

        for group in raw_groups:
            group_id = group["group_id"]
            expected_ids = [
                task["tool_task_id"]
                for task in normalized_tasks
                if task["group_id"] == group_id
            ]
            if group["tool_task_ids"] != expected_ids:
                raise AgentToolExecutionInputError(
                    f"{group_id}.tool_task_ids must exactly match its runtime leaves"
                )

        current_task = detached.get("current_tool_task")
        if not isinstance(current_task, Mapping):
            raise AgentToolExecutionInputError(
                "current_tool_task must be a dictionary"
            )
        if _canonical_json(
            current_task,
            label="current_tool_task",
        ) != _canonical_json(
            tasks[cursor],
            label="tool_plan current task",
        ):
            raise AgentToolExecutionInputError(
                "current_tool_task must exactly match tool_plan.tasks[cursor]"
            )

        current = normalized_tasks[cursor]
        if current["tool"] is not None or current["error"] is not None:
            raise AgentToolExecutionInputError(
                "The running current_tool_task must not already contain a tool or error"
            )
        plan = _json_copy(dict(raw_plan), label="tool_plan")
        plan["tasks"] = normalized_tasks
        return {
            "current_decision_point": detached["current_decision_point"],
            "current_tick": detached["current_tick"],
            "tool_plan": plan,
            "current_tool_task_index": cursor,
            "current_tool_task": _json_copy(
                current,
                label="current_tool_task",
            ),
            "ABM_snapshot": _json_copy(
                detached.get("ABM_snapshot"),
                label="ABM_snapshot",
            ),
            "network_snapshot": _json_copy(
                detached.get("network_snapshot"),
                label="network_snapshot",
            ),
        }

    def read_contract(self, context: Mapping[str, Any]) -> tuple[str, str]:
        """Validate and populate the Tool Execution prompt contract."""
        if not isinstance(context, Mapping):
            raise TypeError("context must be a validated Tool Execution dictionary")
        contract_payload = atec.contract()
        if not isinstance(contract_payload, Mapping):
            raise AgentToolExecutionContractError(
                "agent_tool_execution_contract.contract() must return a dictionary"
            )
        system_message = contract_payload.get("system_message")
        prompt_template = contract_payload.get("prompt")
        if not isinstance(system_message, str) or not system_message.strip():
            raise AgentToolExecutionContractError(
                "Tool Execution contract 'system_message' must be non-empty"
            )
        if not isinstance(prompt_template, str) or not prompt_template.strip():
            raise AgentToolExecutionContractError(
                "Tool Execution contract 'prompt' must be non-empty"
            )
        if prompt_template.count("{{task}}") != 1:
            raise AgentToolExecutionContractError(
                "Tool Execution contract 'prompt' must contain exactly one "
                "{{task}} placeholder"
            )
        safe_context = _json_copy(
            _sanitize_context(self._model_prompt_context(context)),
            label="Tool Execution prompt context",
        )
        context_json = json.dumps(
            safe_context,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        return prompt_template.replace("{{task}}", context_json), system_message

    @staticmethod
    def _model_prompt_context(context: Mapping[str, Any]) -> dict[str, Any]:
        """Project the full validated plan plus a bounded successful-tool history."""
        projected = _json_copy(
            dict(context),
            label="Tool Execution model context",
        )
        plan = projected.get("tool_plan")
        cursor = projected.get("current_tool_task_index")
        if not isinstance(plan, dict) or not isinstance(cursor, int):
            raise AgentToolExecutionInputError(
                "Validated Tool Execution context is missing its plan cursor"
            )
        tasks = plan.get("tasks")
        if not isinstance(tasks, list):
            raise AgentToolExecutionInputError(
                "Validated Tool Execution context is missing plan tasks"
            )

        recent_tools: list[dict[str, Any]] = []
        for task in tasks[:cursor]:
            if not isinstance(task, dict):
                continue
            tool = task.get("tool")
            if task.get("status") != "completed" or not isinstance(tool, dict):
                continue
            recent_tools.append(
                {
                    "tool_task_id": task.get("tool_task_id"),
                    "group_id": task.get("group_id"),
                    "source_task_id": task.get("source_task_id"),
                    "kind": task.get("kind"),
                    "tool": _json_copy(
                        tool,
                        label=f"{task.get('tool_task_id')} recent tool",
                    ),
                }
            )

        for task in tasks:
            if not isinstance(task, dict):
                continue
            task["tool"] = None
            task["error"] = None
            task["attempts"] = []

        projected["recent_tools"] = recent_tools[-RECENT_TOOL_HISTORY_LIMIT:]
        return projected

    @staticmethod
    def _repair_object(raw_response: Any) -> dict[str, Any]:
        if isinstance(raw_response, Mapping):
            return dict(raw_response)
        if isinstance(raw_response, bytes):
            raw_response = raw_response.decode("utf-8", errors="replace")
        if isinstance(raw_response, str):
            repaired = repair_json_object(raw_response)
            if isinstance(repaired, dict):
                return repaired
            raise AgentToolExecutionValidationError(
                "LLM response did not contain a repairable JSON object"
            )
        raise AgentToolExecutionValidationError(
            "LLM response must be a dictionary or JSON string"
        )

    def parse_response(
        self,
        raw_response: Any,
        expected_receiver: Any,
        expected_kind: str = "dock",
        expected_rule_id: str | None = None,
    ) -> dict[str, Any]:
        """Repair and validate exactly one tool for the locked receiver."""
        return self._validate_response(
            self._repair_object(raw_response),
            expected_receiver,
            expected_kind,
            expected_rule_id,
        )

    @staticmethod
    def _repair_policy(expected_kind: str) -> RepairPolicy:
        # Reserved control tools keep their exact validators.
        objects = {"tool": Shape(names(_TOOL_KEYS))} if expected_kind == "dock" else {}
        return RepairPolicy("agent_tool_execution", Shape(names({"tool"}), objects=objects))

    def _validate_response(
        self,
        response: Mapping[str, Any],
        expected_receiver: Any,
        expected_kind: str = "dock",
        expected_rule_id: str | None = None,
    ) -> dict[str, Any]:
        self._require_exact_keys(
            response,
            {"tool"},
            label="Tool Execution response",
            error_type=AgentToolExecutionValidationError,
        )
        raw_tool = response.get("tool")
        if not isinstance(raw_tool, Mapping):
            raise AgentToolExecutionValidationError(
                "Tool Execution response.tool must be a dictionary"
            )
        if expected_kind == "terminate_self":
            if dict(raw_tool) != {
                "receiver_id": RESERVED_TERMINATION_RECEIVER,
                "content": ["TRUE"],
            }:
                raise AgentToolExecutionValidationError(
                    "terminate_self must return exactly the reserved termination tool"
                )
            return {
                "tool": {
                    "receiver_id": RESERVED_TERMINATION_RECEIVER,
                    "content": ["TRUE"],
                }
            }
        if expected_kind == "temporary_exit":
            expected_tool = {
                "receiver_id": RESERVED_TEMPORARY_EXIT_RECEIVER,
                "content": [{"rule_id": expected_rule_id}],
            }
            if dict(raw_tool) != expected_tool:
                raise AgentToolExecutionValidationError(
                    "temporary_exit must return exactly the reserved "
                    "temporary-exit tool for its rule_id"
                )
            return {"tool": expected_tool}
        if expected_kind != "dock":
            raise AgentToolExecutionValidationError(
                "expected_kind must be dock, terminate_self, or temporary_exit"
            )
        actual_keys = set(raw_tool)
        missing = {"receiver_id", "content"} - actual_keys
        extras = actual_keys - _TOOL_KEYS
        if missing:
            raise AgentToolExecutionValidationError(
                "Tool is missing required fields: "
                + ", ".join(sorted(str(item) for item in missing))
            )
        if extras:
            raise AgentToolExecutionValidationError(
                "Tool contains unsupported fields: "
                + ", ".join(sorted(str(item) for item in extras))
            )

        locked_receiver = _normalize_receiver_id(
            expected_receiver,
            error_type=AgentToolExecutionValidationError,
            label="expected_receiver",
        )
        output_receiver = _normalize_receiver_id(
            raw_tool.get("receiver_id"),
            error_type=AgentToolExecutionValidationError,
            label="Tool receiver_id",
        )
        if (
            isinstance(output_receiver, str)
            and output_receiver.casefold() == RESERVED_TERMINATION_RECEIVER
        ):
            raise AgentToolExecutionValidationError(
                "terminate is forbidden for ordinary dock leaves"
            )
        if (
            isinstance(output_receiver, str)
            and output_receiver.casefold() == RESERVED_TEMPORARY_EXIT_RECEIVER
        ):
            raise AgentToolExecutionValidationError(
                "temporary_exit is forbidden for ordinary dock leaves"
            )
        if _receiver_key(output_receiver) != _receiver_key(locked_receiver):
            raise AgentToolExecutionValidationError(
                "Tool receiver_id must exactly match the locked leaf receiver_id"
            )
        content = raw_tool.get("content")
        if not isinstance(content, list) or not content:
            raise AgentToolExecutionValidationError(
                "Tool content must be a non-empty list"
            )
        try:
            normalized_content = _json_copy(content, label="Tool content")
        except TypeError as exc:
            raise AgentToolExecutionValidationError(str(exc)) from exc
        tool: dict[str, Any] = {
            "receiver_id": output_receiver,
            "content": normalized_content,
        }
        for field in ("action_key", "element_type", "narrative"):
            if field not in raw_tool:
                continue
            value = raw_tool[field]
            if not isinstance(value, str) or not value.strip():
                raise AgentToolExecutionValidationError(
                    f"Tool {field} must be a non-empty string when supplied"
                )
            tool[field] = value.strip()
        return {"tool": tool}

    @staticmethod
    def _correction_prompt(base_prompt: str, error: str) -> str:
        return (
            f"{base_prompt}\n\n"
            "## Correction required\n"
            "The previous output violated the Tool Execution contract:\n"
            f"{error}\n\n"
            "Return a completely corrected JSON object containing exactly one "
            "tool for the locked receiver. Return JSON only."
        )

    def _record_history(
        self,
        *,
        tool_task_id: str | None,
        source_task_id: str | None,
        status: str,
        error: str | None,
    ) -> None:
        self.execution_history.append(
            {
                "tool_task_id": tool_task_id,
                "source_task_id": source_task_id,
                "status": status,
                "attempts": len(self.attempts),
                "final_error": _safe_error(error) if error else None,
            }
        )

    def execute(self, payload: Any) -> dict[str, Any]:
        """Build exactly one validated tool from one Planner leaf payload."""
        self.tool = {}
        self.attempts = []
        self.last_error = None
        self.raw_response = None
        candidate_task_id = self._candidate_task_id(payload)
        candidate_source_task_id = self._candidate_source_task_id(payload)

        try:
            context = self.validate_context(payload)
        except Exception as exc:
            error = _safe_error(exc)
            self.last_error = error
            self._record_history(
                tool_task_id=candidate_task_id,
                source_task_id=candidate_source_task_id,
                status="input_error",
                error=error,
            )
            if isinstance(exc, AgentToolExecutionInputError):
                raise
            raise AgentToolExecutionInputError(error) from exc

        tool_task_id = context["current_tool_task"]["tool_task_id"]
        source_task_id = context["current_tool_task"]["source_task_id"]
        expected_receiver = context["current_tool_task"]["receiver_id"]
        expected_kind = context["current_tool_task"]["kind"]
        expected_rule_id = context["current_tool_task"].get("rule_id")
        try:
            base_prompt, system_message = self.read_contract(context)
        except Exception as exc:
            error = _safe_error(exc)
            self.last_error = error
            self._record_history(
                tool_task_id=tool_task_id,
                source_task_id=source_task_id,
                status="contract_error",
                error=error,
            )
            raise
        if not callable(self.llm):
            self.last_error = "llm must be callable"
            self._record_history(
                tool_task_id=tool_task_id,
                source_task_id=source_task_id,
                status="error",
                error=self.last_error,
            )
            raise AgentToolExecutionError(self.last_error)

        from simulation_engine.continuation.content_recovery import ContentStage
        recovery = ContentStage(self.llm, 'agent_tool_execution', tool_task_id,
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
                    normalized = self.parse_response(
                        raw_response,
                        expected_receiver,
                        expected_kind,
                        expected_rule_id,
                    )
                except AgentToolExecutionValidationError as exc:
                    normalized = recovery.repair(
                        raw_response,
                        exc,
                        parse=self._repair_object,
                        validate=lambda parsed: self._validate_response(
                            parsed, expected_receiver, expected_kind, expected_rule_id
                        ),
                        policy=self._repair_policy(expected_kind),
                    )
            except Exception as exc:
                recovery.reject(exc)
                last_exception = exc
                previous_error = _safe_error(exc)
                self.last_error = previous_error
                self.attempts.append(
                    {
                        "attempt": attempt_number,
                        "status": "error",
                        "error": previous_error,
                    }
                )
                continue
            recovery.accept(normalized)

            self.tool = _json_copy(normalized, label="Tool Execution result")
            self.last_error = None
            self.attempts.append({"attempt": attempt_number, "status": "ok"})
            self._record_history(
                tool_task_id=tool_task_id,
                source_task_id=source_task_id,
                status="completed",
                error=None,
            )
            return _json_copy(self.tool, label="Tool Execution result")

        self._record_history(
            tool_task_id=tool_task_id,
            source_task_id=source_task_id,
            status="failed",
            error=self.last_error,
        )
        recovery.exhaust(self.last_error or "Content repairs exhausted")
        from simulation_engine.continuation.provider import halt_content_exhausted
        halt_content_exhausted(self.llm, "agent_tool_execution", self.last_error or "Content repairs exhausted")
        raise AgentToolExecutionError(
            f"Tool Execution for {tool_task_id} failed after "
            f"{self.retry_count} attempts: {self.last_error or 'unknown error'}"
        ) from last_exception

    def __call__(self, payload: Any) -> dict[str, Any]:
        """Execute one Tool Plan leaf through the reusable callable boundary."""
        return self.execute(payload)


__all__ = [
    "AgentToolExecutionContractError",
    "AgentToolExecutionError",
    "AgentToolExecutionInputError",
    "AgentToolExecutionValidationError",
    "Agent_tool_execution",
    "DEFAULT_RETRY_COUNT",
    "HARD_MAX_PARENT_TASKS",
    "HARD_MAX_TOOL_TASKS",
    "RECENT_TOOL_HISTORY_LIMIT",
    "TOOL_PLAN_SCHEMA_VERSION",
    "TOOL_PLAN_SCHEMA_VERSION_V4",
    "RESERVED_TEMPORARY_EXIT_RECEIVER",
    "RESERVED_TERMINATION_RECEIVER",
    "TERMINATE_SELF_INSTRUCTION",
    "temporary_exit_instruction",
]
