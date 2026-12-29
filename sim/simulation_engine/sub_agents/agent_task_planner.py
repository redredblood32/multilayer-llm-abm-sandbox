"""High-level task planning for the simulation Agent runtime."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from simulation_engine.shared.json_repair import repair_json_object
from simulation_engine.shared.response_repair import RepairPolicy, Shape, names
from simulation_engine.sub_agents import task_planner_contract as tpc
from simulation_engine.sub_agents.agent_prompt_design import validate_authored_items
from simulation_engine.contracts.reflection_v2_contract import (
    build_answer_slot_basis,
    canonical_json_sha256,
    normalize_answer_slot_text,
)


DEFAULT_RETRY_COUNT = 3
MAX_PLANNER_TASKS = 50
TASK_PLANNER_HISTORY_DP_LIMIT = 5
PLANNER_TASK_KINDS = {"question", "task"}
PLANNER_TASK_FIELDS = {
    "task_id",
    "authored_item_id",
    "kind",
    "title",
    "instruction",
    "outcome_contract",
}
PLANNER_CONTEXT_FIELDS = (
    "task_planner_instructions",
    "decision_point",
    "tick",
    "ABM_snapshot",
    "network_snapshot",
    "recent_decision_points",
    "task",
    "authored_items",
    "element_type",
    "agent_type",
)

_PLANNER_FORBIDDEN_CONTEXT_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "bearer_token",
    "credentials",
    "credential",
    "embedding",
    "embeddings",
    "generation_pipeline",
    "headers",
    "lifecycle",
    "lifecycle_disabled",
    "lifecycle_state",
    "memory",
    "memory_meta",
    "memory_view",
    "password",
    "pathway_package",
    "pathways",
    "pipeline_rejections",
    "raw_response",
    "raw_responses",
    "refresh_token",
    "response_bundle",
    "responder_instructions",
    "retrieval",
    "retrieval_payload",
    "secret",
    "token",
    "tool_plan",
    "tools",
}
_PLANNER_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(api[_-]?key|password|secret|access[_-]?token|refresh[_-]?token|"
    r"authorization)\b\s*[:=]\s*(?:bearer\s+)?[^\s,;]+"
)


class AgentTaskPlannerError(RuntimeError):
    """Raised when the task-planning operation cannot produce a valid plan."""


class AgentTaskPlannerContractError(ValueError):
    """Raised when the external task-planner prompt contract is unusable."""


class AgentTaskPlannerValidationError(ValueError):
    """Raised when an LLM response violates the high-level plan contract."""


def validate_public_planner_task(
    value: Any,
    *,
    label: str = "Planner task",
    error_type: type[Exception] = ValueError,
) -> dict[str, Any]:
    """Validate and detach one executable Planner task without enriching it."""
    if not isinstance(value, Mapping) or set(value) != PLANNER_TASK_FIELDS:
        raise error_type(
            f"{label} must contain exactly task_id, authored_item_id, kind, "
            "title, instruction, and outcome_contract"
        )
    task_id = value.get("task_id")
    authored_item_id = value.get("authored_item_id")
    kind = value.get("kind")
    title = value.get("title")
    instruction = value.get("instruction")
    if not isinstance(task_id, str) or not re.fullmatch(r"T[1-9][0-9]*", task_id):
        raise error_type(f"{label}.task_id must use T1..TN format")
    if not isinstance(authored_item_id, str) or not re.fullmatch(
        r"A[1-9][0-9]*", authored_item_id
    ):
        raise error_type(f"{label}.authored_item_id must use A1..AN format")
    if kind not in PLANNER_TASK_KINDS:
        raise error_type(f"{label}.kind must be question or task")
    if not isinstance(title, str) or not title.strip():
        raise error_type(f"{label}.title must be non-empty")
    if not isinstance(instruction, str) or not instruction.strip():
        raise error_type(f"{label}.instruction must be non-empty")

    contract = value.get("outcome_contract")
    if not isinstance(contract, Mapping) or set(contract) != {"mode", "options"}:
        raise error_type(
            f"{label}.outcome_contract must contain exactly mode/options"
        )
    mode = contract.get("mode")
    options = contract.get("options")
    if mode not in {"catalogue", "open_response"}:
        raise error_type(f"{label}.outcome_contract.mode is invalid")
    if not isinstance(options, list) or not options:
        raise error_type(
            f"{label}.outcome_contract.options must be a non-empty list"
        )
    keys: set[str] = set()
    labels: set[str] = set()
    for index, option in enumerate(options, start=1):
        if not isinstance(option, Mapping) or set(option) != {"key", "label"}:
            raise error_type(f"{label} outcome option {index} must contain key/label")
        key = option.get("key")
        option_label = option.get("label")
        if not isinstance(key, str) or not re.fullmatch(
            r"[A-Z][A-Z0-9_]{0,63}", key
        ):
            raise error_type(f"{label} outcome option {index} has an invalid key")
        if not isinstance(option_label, str) or not option_label.strip():
            raise error_type(f"{label} outcome option {index} has an invalid label")
        if key in keys or option_label in labels:
            raise error_type(f"{label} outcome option keys and labels must be unique")
        keys.add(key)
        labels.add(option_label)
    if mode == "open_response" and options != [
        {"key": "OPEN_RESPONSE", "label": "Open response"}
    ]:
        raise error_type(f"{label} open_response contract is invalid")
    try:
        return json.loads(
            json.dumps(dict(value), ensure_ascii=False, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise error_type(f"{label} must be JSON-compatible") from exc


class Agent_task_planner:
    """Convert authored Agent context into ordered question/task instructions."""

    def __init__(
        self,
        Fulltask: Mapping[str, Any],
        retry_count: int | None = None,
        llm: Callable[[Any], Any] | None = None,
    ):
        if not isinstance(Fulltask, Mapping):
            raise TypeError("Fulltask must be an Agent-context dictionary")

        if retry_count is None:
            retry_count = DEFAULT_RETRY_COUNT
        if (
            isinstance(retry_count, bool)
            or not isinstance(retry_count, int)
            or retry_count <= 0
        ):
            raise ValueError("retry_count must be a positive integer")

        self.Fulltask = dict(Fulltask)
        authored_items = validate_authored_items(
            self.Fulltask.get("authored_items")
        )
        occurrence_count: dict[tuple[str, str, int], int] = {}
        prepared: list[dict[str, Any]] = []
        for item in authored_items:
            occurrence_key = (
                normalize_answer_slot_text(item["text"]),
                item["kind"],
                item["authored_subitem_ordinal"],
            )
            occurrence = occurrence_count.get(occurrence_key, 0) + 1
            occurrence_count[occurrence_key] = occurrence
            slot_basis = build_answer_slot_basis(
                authored_item_id=item["item_id"],
                text=item["text"],
                source_occurrence=occurrence,
                authored_subitem_ordinal=item["authored_subitem_ordinal"],
                kind=item["kind"],
                include_text=True,
            )
            prepared.append(
                {
                    **item,
                    "source_occurrence": occurrence,
                    "answer_slot_id": "slot_" + slot_basis["basis_sha256"][:24],
                    "answer_slot_basis": slot_basis,
                    "outcome_contract_sha256": canonical_json_sha256(
                        item["outcome_contract"]
                    ),
                }
            )
        slot_ids: dict[str, str] = {}
        for item in prepared:
            slot = item["answer_slot_id"]
            digest = item["answer_slot_basis"]["basis_sha256"]
            previous = slot_ids.setdefault(slot, digest)
            if previous != digest:
                raise AgentTaskPlannerValidationError(
                    "authored-item answer-slot hash collision"
                )
        self.authored_items = prepared
        self.authored_items_by_id = {
            item["item_id"]: item for item in prepared
        }
        self.highlevel_plan: dict[str, Any] = {}
        self.task_runtime_metadata: dict[str, dict[str, Any]] = {}
        self.retry_count = retry_count
        self.llm = llm

        # Per-call diagnostics. They are reset whenever plan_task() starts.
        self.attempts: list[dict[str, Any]] = []
        self.last_error: str | None = None
        self.raw_response: Any = None

    @classmethod
    def _sanitize_selection_context(cls, value: Any) -> Any:
        """Detach current-state selection context and remove unsafe payloads."""
        if isinstance(value, Mapping):
            sanitized: dict[str, Any] = {}
            for raw_key, item in value.items():
                key = str(raw_key)
                normalized_key = key.strip().casefold().replace("-", "_")
                credential_shaped = (
                    normalized_key.endswith(
                        (
                            "_api_key",
                            "_credential",
                            "_credentials",
                            "_password",
                            "_secret",
                            "_token",
                        )
                    )
                    or "authorization" in normalized_key
                )
                internal_payload = normalized_key.startswith(
                    ("embedding_", "retrieval_", "raw_response")
                )
                if (
                    normalized_key in _PLANNER_FORBIDDEN_CONTEXT_KEYS
                    or credential_shaped
                    or internal_payload
                ):
                    continue
                sanitized[key] = cls._sanitize_selection_context(item)
            return sanitized
        if isinstance(value, (list, tuple)):
            return [cls._sanitize_selection_context(item) for item in value]
        if isinstance(value, str):
            return _PLANNER_SECRET_ASSIGNMENT.sub(
                lambda match: f"{match.group(1)}=[REDACTED]",
                value,
            )
        return value

    def _planner_context(self) -> dict[str, Any]:
        """Return authored work plus the permitted frozen selection context."""
        if "previous_decision_point" in self.Fulltask:
            raise ValueError(
                "previous_decision_point is unsupported; use recent_decision_points"
            )
        context = {
            field_name: self.Fulltask[field_name]
            for field_name in PLANNER_CONTEXT_FIELDS
            if field_name in self.Fulltask
        }

        task = context.get("task")
        if not isinstance(task, str) or not task.strip():
            raise ValueError("Fulltask must contain a non-empty string 'task' field")
        context["task"] = self._sanitize_selection_context(task.strip())
        context["authored_items"] = [
            {
                "item_id": item["item_id"],
                "kind": item["kind"],
                "text": self._sanitize_selection_context(item["text"]),
                "outcome_contract": item["outcome_contract"],
            }
            for item in self.authored_items
        ]

        instructions = context.get("task_planner_instructions")
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError(
                "Fulltask must contain non-empty task_planner_instructions"
            )
        context["task_planner_instructions"] = instructions.strip()

        recent = context.get("recent_decision_points")
        if not isinstance(recent, list):
            raise ValueError("recent_decision_points must be a list")
        if len(recent) > TASK_PLANNER_HISTORY_DP_LIMIT:
            raise ValueError(
                "recent_decision_points cannot contain more than "
                f"{TASK_PLANNER_HISTORY_DP_LIMIT} decision points"
            )
        current_dp = self.Fulltask.get("decision_point")
        if (
            isinstance(current_dp, bool)
            or not isinstance(current_dp, int)
            or current_dp < 1
        ):
            raise ValueError(
                "Fulltask must contain a positive integer decision_point"
            )
        current_tick = context.get("tick")
        if (
            isinstance(current_tick, bool)
            or not isinstance(current_tick, int)
            or current_tick < 0
        ):
            raise ValueError("Fulltask must contain a non-negative integer tick")
        context["current_decision_point"] = context.pop("decision_point")
        context["current_tick"] = context.pop("tick")
        earliest_dp = max(1, current_dp - TASK_PLANNER_HISTORY_DP_LIMIT)
        previous_dp = 0
        answer_keys = {"task_id", "kind", "title", "assignment", "answer"}
        for decision_block in recent:
            if not isinstance(decision_block, Mapping) or set(decision_block) != {
                "decision_point",
                "records",
            }:
                raise ValueError(
                    "recent_decision_points entries must use decision_point/records"
                )
            block_dp = decision_block.get("decision_point")
            records = decision_block.get("records")
            if (
                isinstance(block_dp, bool)
                or not isinstance(block_dp, int)
                or not earliest_dp <= block_dp < current_dp
                or not isinstance(records, list)
                or not records
            ):
                raise ValueError("recent decision point entry is malformed")
            if block_dp <= previous_dp:
                raise ValueError(
                    "recent_decision_points must be unique and strictly ascending"
                )
            previous_dp = block_dp
            for record in records:
                if not isinstance(record, Mapping) or set(record) != {
                    "tick",
                    "answers",
                }:
                    raise ValueError("recent decision point record is malformed")
                tick = record.get("tick")
                if isinstance(tick, bool) or not isinstance(tick, int):
                    raise ValueError(
                        "recent decision point record tick must be an integer"
                    )
                answers = record.get("answers")
                if not isinstance(answers, list) or not answers:
                    raise ValueError("recent decision record answers must be non-empty")
                for answer in answers:
                    if not isinstance(answer, Mapping) or set(answer) != answer_keys:
                        raise ValueError("recent decision answer is malformed")
                    if not all(
                        isinstance(answer[key], str) and answer[key].strip()
                        for key in answer_keys
                    ):
                        raise ValueError(
                            "recent decision answer fields must be non-empty"
                        )

        for safe_field in (
            "task_planner_instructions",
            "ABM_snapshot",
            "network_snapshot",
            "recent_decision_points",
        ):
            if safe_field in context:
                context[safe_field] = self._sanitize_selection_context(
                    context[safe_field]
                )

        try:
            # Round-trip to detach the prompt input and fail clearly when a caller
            # supplies a value that cannot be represented in the LLM payload.
            return json.loads(json.dumps(context, ensure_ascii=False))
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "The selected Fulltask fields must be JSON-compatible"
            ) from exc

    def read_contract(self) -> tuple[str, str]:
        """Load, validate, and populate the external planner prompt contract."""
        contract_payload = tpc.contract()
        if not isinstance(contract_payload, Mapping):
            raise AgentTaskPlannerContractError(
                "task_planner_contract.contract() must return a dictionary"
            )

        raw_prompt = contract_payload.get("prompt")
        raw_system_message = contract_payload.get("system_message")
        if not isinstance(raw_prompt, str) or not raw_prompt.strip():
            raise AgentTaskPlannerContractError(
                "Task-planner contract 'prompt' must be a non-empty string"
            )
        if not isinstance(raw_system_message, str) or not raw_system_message.strip():
            raise AgentTaskPlannerContractError(
                "Task-planner contract 'system_message' must be a non-empty string"
            )
        if "{{task}}" not in raw_prompt:
            raise AgentTaskPlannerContractError(
                "Task-planner contract 'prompt' must contain the {{task}} placeholder"
            )

        task_json = json.dumps(
            self._planner_context(),
            ensure_ascii=False,
            indent=2,
        )
        prompt = raw_prompt.replace("{{task}}", task_json)
        return prompt, raw_system_message

    @staticmethod
    def _parse_response(raw_response: Any) -> dict[str, Any]:
        """Return a repaired JSON object from a supported LLM response."""
        if isinstance(raw_response, Mapping):
            return dict(raw_response)
        if isinstance(raw_response, bytes):
            raw_response = raw_response.decode("utf-8", errors="replace")
        if isinstance(raw_response, str):
            repaired = repair_json_object(raw_response)
            if repaired is not None:
                return repaired
            raise AgentTaskPlannerValidationError(
                "LLM response did not contain a repairable JSON object"
            )
        raise AgentTaskPlannerValidationError(
            f"LLM response must be a dictionary or JSON string, got "
            f"{type(raw_response).__name__}"
        )

    @staticmethod
    def _repair_policy() -> RepairPolicy:
        contract = Shape(names({"mode", "options"}),
                         lists={"options": Shape(names({"key", "label"}))})
        task = Shape(names(PLANNER_TASK_FIELDS), objects={"outcome_contract": contract})
        plan = Shape(names({"plan_title", "tasks"}), lists={"tasks": task})
        return RepairPolicy("agent_task_planner", Shape(
            names({"highlevel_plan"}), objects={"highlevel_plan": plan}))

    def _validate_highlevel_plan(self, response: Mapping[str, Any]) -> dict[str, Any]:
        """Validate the Planner's executable tasks without enriching them."""
        raw_plan = response.get("highlevel_plan")
        if not isinstance(raw_plan, Mapping):
            raise AgentTaskPlannerValidationError(
                "Response must contain a 'highlevel_plan' dictionary"
            )

        plan_title = raw_plan.get("plan_title")
        if not isinstance(plan_title, str) or not plan_title.strip():
            raise AgentTaskPlannerValidationError(
                "highlevel_plan.plan_title must be a non-empty string"
            )

        raw_tasks = raw_plan.get("tasks")
        if not isinstance(raw_tasks, list):
            raise AgentTaskPlannerValidationError(
                "highlevel_plan.tasks must be a list"
            )
        if not 1 <= len(raw_tasks) <= MAX_PLANNER_TASKS:
            raise AgentTaskPlannerValidationError(
                f"highlevel_plan.tasks must contain between 1 and "
                f"{MAX_PLANNER_TASKS} tasks"
            )

        routed_tasks: list[dict[str, Any]] = []
        runtime_metadata: dict[str, dict[str, Any]] = {}
        seen_instructions: set[str] = set()
        seen_authored_items: set[str] = set()
        for index, raw_task in enumerate(raw_tasks, start=1):
            expected_task_id = f"T{index}"
            routed_task = validate_public_planner_task(
                raw_task,
                label=expected_task_id,
                error_type=AgentTaskPlannerValidationError,
            )
            task_id = routed_task["task_id"]
            if task_id != expected_task_id:
                raise AgentTaskPlannerValidationError(
                    f"Task {index} must use task_id '{expected_task_id}'"
                )

            authored_item_id = routed_task["authored_item_id"]
            if authored_item_id not in self.authored_items_by_id:
                raise AgentTaskPlannerValidationError(
                    f"{expected_task_id}.authored_item_id is unknown"
                )
            if authored_item_id in seen_authored_items:
                raise AgentTaskPlannerValidationError(
                    f"authored item {authored_item_id} may appear only once"
                )
            seen_authored_items.add(authored_item_id)
            authored_item = self.authored_items_by_id[authored_item_id]

            kind = routed_task["kind"]
            if kind != authored_item["kind"]:
                raise AgentTaskPlannerValidationError(
                    f"{expected_task_id}.kind must match its authored item"
                )

            instruction = routed_task["instruction"]
            instruction_key = " ".join(instruction.split()).casefold()
            if instruction_key in seen_instructions:
                raise AgentTaskPlannerValidationError(
                    "Task instructions must be unique"
                )
            seen_instructions.add(instruction_key)

            # Structural validation is deliberately non-enriching. The detached
            # public task remains the Planner's exact executable JSON.
            routed_tasks.append(routed_task)
            runtime_metadata[expected_task_id] = {
                "task_ordinal": index,
                "answer_slot_id": authored_item["answer_slot_id"],
                "answer_slot_basis": self._json_slot_basis(
                    authored_item["answer_slot_basis"]
                ),
                "outcome_contract_sha256": canonical_json_sha256(
                    routed_task["outcome_contract"]
                ),
            }

        self.task_runtime_metadata = runtime_metadata
        return {
            "plan_title": plan_title,
            "tasks": routed_tasks,
        }

    @staticmethod
    def _json_slot_basis(value: Mapping[str, Any]) -> dict[str, Any]:
        return json.loads(json.dumps(dict(value), ensure_ascii=False))

    @staticmethod
    def _correction_prompt(base_prompt: str, error: str) -> str:
        """Append validation feedback for a correction attempt."""
        return (
            f"{base_prompt}\n\n"
            "## Correction required\n"
            "The previous response failed validation:\n"
            f"{error}\n\n"
            "Correct the response and return only the required JSON object. "
            "Do not omit, merge, or answer any unconditional assignment or any "
            "assignment in the uniquely selected active branch. Do not include "
            "assignments from inactive conditional branches."
        )

    def plan_task(self) -> dict[str, Any]:
        """Call the configured LLM until a valid high-level plan is produced."""
        self.highlevel_plan = {}
        self.task_runtime_metadata = {}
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
            raise AgentTaskPlannerError(self.last_error)

        from simulation_engine.continuation.content_recovery import ContentStage
        recovery = ContentStage(self.llm, 'agent_task_planner', 'plan',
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
            payload = {
                "system_message": system_message,
                "prompt": prompt,
            }

            try:
                raw_response = recovery.call(payload)
                self.raw_response = raw_response
                parsed_response = self._parse_response(raw_response)
                try:
                    plan = self._validate_highlevel_plan(parsed_response)
                except AgentTaskPlannerValidationError as exc:
                    plan = recovery.repair(
                        raw_response, exc, parse=self._parse_response,
                        validate=self._validate_highlevel_plan,
                        policy=self._repair_policy())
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
            recovery.accept(plan)

            self.highlevel_plan = plan
            self.last_error = None
            self.attempts.append(
                {
                    "attempt": attempt_number,
                    "status": "ok",
                }
            )
            return self.highlevel_plan

        error_message = (
            f"Task planning failed after {self.retry_count} attempts: "
            f"{self.last_error or 'unknown planner error'}"
        )
        recovery.exhaust(self.last_error or "Content repairs exhausted")
        from simulation_engine.continuation.provider import halt_content_exhausted
        halt_content_exhausted(self.llm, "agent_task_planner", self.last_error or "Content repairs exhausted")
        raise AgentTaskPlannerError(error_message) from last_exception
