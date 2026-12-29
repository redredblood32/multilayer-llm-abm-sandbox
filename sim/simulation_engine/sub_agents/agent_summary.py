"""Validated LLM summarization for typed simulation Agent Memory."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from simulation_engine.shared.json_repair import repair_json_object
from simulation_engine.shared.response_repair import RepairPolicy, Shape, names
from simulation_engine.sub_agents import agent_summary_contract as asc


DEFAULT_RETRY_COUNT = 3
SUMMARY_INPUT_SCHEMA_VERSION = "simulation_memory_summary_input.v2"
SUMMARY_SCHEMA_VERSION = "simulation_memory_summary.v2"
SUMMARY_CATEGORIES = (
    "messages_received",
    "tasks_and_decisions",
    "delivery_outcomes",
    "unresolved_items",
)


class AgentSummaryError(RuntimeError):
    """Raised when a valid Memory summary cannot be produced."""


class AgentSummaryContractError(ValueError):
    """Raised when the Summary Agent contract is unusable."""


class AgentSummaryValidationError(ValueError):
    """Raised when Summary Agent input or output is invalid."""


_PRIVATE_KEYS = {
    "api_key",
    "authorization",
    "bearer",
    "credentials",
    "embedding",
    "embeddings",
    "evidence_chain",
    "llm_input",
    "password",
    "pathway",
    "pathway_package",
    "pathways",
    "private_key",
    "raw_prompt",
    "raw_response",
    "reasoning_steps",
    "secret",
    "token",
}


def _json_copy(value: Any, *, label: str) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be JSON-compatible") from exc


def _is_private_key(key: str) -> bool:
    normalized = key.casefold().replace("-", "_").strip()
    if normalized in _PRIVATE_KEYS:
        return True
    sensitive = (
        "api_key",
        "authorization",
        "credential",
        "password",
        "private_key",
        "secret",
    )
    return any(marker in normalized for marker in sensitive) or normalized.endswith(
        "_token"
    )


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _sanitize(item)
            for key, item in value.items()
            if not _is_private_key(str(key))
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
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


class Agent_summary:
    """Produce one validated semantic summary for runtime-selected Memory units."""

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
        self.summary: dict[str, Any] = {}
        self.attempts: list[dict[str, Any]] = []
        self.last_error: str | None = None
        self.raw_response: Any = None

    @staticmethod
    def _validate_input(payload: Any) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise TypeError("Summary payload must be a dictionary")
        if set(payload) != {"schema_version", "range", "decision_points"}:
            raise AgentSummaryValidationError(
                "Summary payload must contain exactly schema_version, range, and decision_points"
            )
        if payload.get("schema_version") != SUMMARY_INPUT_SCHEMA_VERSION:
            raise AgentSummaryValidationError(
                f"Summary payload must use {SUMMARY_INPUT_SCHEMA_VERSION}"
            )
        raw_range = payload.get("range")
        if not isinstance(raw_range, Mapping) or set(raw_range) != {
            "from_decision_point",
            "to_decision_point",
        }:
            raise AgentSummaryValidationError("Summary payload.range is invalid")
        start = raw_range.get("from_decision_point")
        end = raw_range.get("to_decision_point")
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
            or start < 1
            or end < start
        ):
            raise AgentSummaryValidationError(
                "Summary payload.range must be an ascending positive integer range"
            )
        raw_points = payload.get("decision_points")
        expected_points = list(range(start, end + 1))
        if not isinstance(raw_points, list) or len(raw_points) != len(expected_points):
            raise AgentSummaryValidationError(
                "Summary payload must contain every decision point in the selected range"
            )
        normalized_points: list[dict[str, Any]] = []
        for expected_dp, raw_point in zip(expected_points, raw_points):
            if not isinstance(raw_point, Mapping) or set(raw_point) != {
                "decision_point",
                "final_ABM_snapshot",
                "memory_units",
            }:
                raise AgentSummaryValidationError(
                    f"Summary payload DP{expected_dp} has invalid fields"
                )
            if raw_point.get("decision_point") != expected_dp:
                raise AgentSummaryValidationError(
                    "Summary payload decision points must be unique and ascending"
                )
            raw_units = raw_point.get("memory_units")
            if not isinstance(raw_units, list):
                raise AgentSummaryValidationError(
                    f"Summary payload DP{expected_dp}.memory_units must be a list"
                )
            units: list[dict[str, str]] = []
            for unit_index, raw_unit in enumerate(raw_units, start=1):
                if not isinstance(raw_unit, Mapping) or set(raw_unit) != {
                    "event_type",
                    "authority",
                    "text",
                }:
                    raise AgentSummaryValidationError(
                        f"Summary payload DP{expected_dp} unit {unit_index} is invalid"
                    )
                unit = {
                    key: " ".join(str(raw_unit.get(key) or "").split())
                    for key in ("event_type", "authority", "text")
                }
                if not all(unit.values()):
                    raise AgentSummaryValidationError(
                        f"Summary payload DP{expected_dp} unit {unit_index} is incomplete"
                    )
                units.append(unit)
            normalized_points.append(
                {
                    "decision_point": expected_dp,
                    "final_ABM_snapshot": _json_copy(
                        raw_point.get("final_ABM_snapshot"),
                        label=f"DP{expected_dp} final ABM snapshot",
                    ),
                    "memory_units": units,
                }
            )
        sanitized = _sanitize(
            {
                "schema_version": SUMMARY_INPUT_SCHEMA_VERSION,
                "range": {
                    "from_decision_point": start,
                    "to_decision_point": end,
                },
                "decision_points": normalized_points,
            }
        )
        return _json_copy(sanitized, label="Summary payload")

    def read_contract(self, payload: Mapping[str, Any]) -> tuple[str, str]:
        contract_payload = asc.contract()
        if not isinstance(contract_payload, Mapping):
            raise AgentSummaryContractError(
                "agent_summary_contract.contract() must return a dictionary"
            )
        system_message = contract_payload.get("system_message")
        prompt_template = contract_payload.get("prompt")
        if not isinstance(system_message, str) or not system_message.strip():
            raise AgentSummaryContractError(
                "Summary contract system_message must be non-empty"
            )
        if not isinstance(prompt_template, str) or not prompt_template.strip():
            raise AgentSummaryContractError("Summary contract prompt must be non-empty")
        if prompt_template.count("{{task}}") != 1:
            raise AgentSummaryContractError(
                "Summary contract prompt must contain exactly one {{task}} placeholder"
            )
        context_json = json.dumps(
            payload, ensure_ascii=False, indent=2, allow_nan=False
        )
        return (
            prompt_template.replace("{{task}}", context_json),
            system_message.strip(),
        )

    @staticmethod
    def _repair(raw_response: Any) -> dict[str, Any]:
        if isinstance(raw_response, Mapping):
            return dict(raw_response)
        if isinstance(raw_response, bytes):
            raw_response = raw_response.decode("utf-8", errors="replace")
        if isinstance(raw_response, str):
            repaired = repair_json_object(raw_response)
            if isinstance(repaired, dict):
                return repaired
            raise AgentSummaryValidationError(
                "Summary response did not contain a repairable JSON object"
            )
        raise AgentSummaryValidationError(
            "Summary response must be a dictionary or JSON string"
        )

    @staticmethod
    def _validate_semantic_grounding(
        *,
        decision_point: int,
        category: str,
        items: list[str],
        eligible_units: list[Mapping[str, str]],
    ) -> None:
        if category != "unresolved_items" and eligible_units and not items:
            raise AgentSummaryValidationError(
                f"memory_summary DP{decision_point}.{category} omitted supported content"
            )
        if not items:
            return
        source_text = " ".join(unit["text"] for unit in eligible_units)
        source_words = {
            word.casefold()
            for word in re.findall(r"[A-Za-z0-9_-]+", source_text)
            if len(word) >= 4
        } - {
            "agent",
            "task",
            "decision",
            "message",
            "reported",
            "delivered",
            "failed",
            "historical",
        }
        for item in items:
            item_words = {
                word.casefold()
                for word in re.findall(r"[A-Za-z0-9_-]+", item)
                if len(word) >= 4
            } - {
                "agent",
                "task",
                "decision",
                "message",
                "reported",
                "delivered",
                "failed",
                "historical",
                "your",
                "this",
                "that",
                "with",
                "from",
            }
            if source_words and not (source_words & item_words):
                raise AgentSummaryValidationError(
                    f"memory_summary DP{decision_point}.{category} contains ungrounded content"
                )
        if category == "messages_received":
            sources = set(re.findall(r"Agent\s+([^\s,:;.]+)\s+reported", source_text))
            rendered = " ".join(items)
            if sources and not all(f"Agent {source}" in rendered for source in sources):
                raise AgentSummaryValidationError(
                    f"memory_summary DP{decision_point}.messages_received lost source attribution"
                )
        if category == "tasks_and_decisions" and not any(
            re.search(r"\bYou\b", item) for item in items
        ):
            raise AgentSummaryValidationError(
                f"memory_summary DP{decision_point}.tasks_and_decisions must use second person"
            )
        if category == "delivery_outcomes" and re.search(
            r"\bAgent\s+[^\s,:;.]+\s+(?:acted|evacuated|moved|obeyed|responded|replied)\b",
            " ".join(items),
            flags=re.IGNORECASE,
        ):
            raise AgentSummaryValidationError(
                f"memory_summary DP{decision_point}.delivery_outcomes inferred receiver action"
            )

    @staticmethod
    def _normalize(
        raw_response: Any,
        context: Mapping[str, Any],
    ) -> dict[str, Any]:
        return Agent_summary._validate_response(Agent_summary._repair(raw_response), context)

    @staticmethod
    def _repair_policy() -> RepairPolicy:
        point = Shape(
            names({"decision_point", "final_ABM_snapshot", "summary_content"}),
            objects={"summary_content": Shape(names(SUMMARY_CATEGORIES))},
        )
        summary = Shape(names({"range", "decision_points"}), lists={"decision_points": point})
        return RepairPolicy("agent_summary", Shape(
            names({"schema_version", "memory_summary"}),
            objects={"memory_summary": summary},
        ))

    @staticmethod
    def _validate_response(
        parsed: Mapping[str, Any],
        context: Mapping[str, Any],
    ) -> dict[str, Any]:
        if set(parsed) != {"schema_version", "memory_summary"}:
            raise AgentSummaryValidationError(
                "Summary response must contain only schema_version and memory_summary"
            )
        if parsed.get("schema_version") != SUMMARY_SCHEMA_VERSION:
            raise AgentSummaryValidationError(
                f"Summary response must use {SUMMARY_SCHEMA_VERSION}; legacy flat output is invalid"
            )
        raw_summary = parsed.get("memory_summary")
        if not isinstance(raw_summary, Mapping):
            raise AgentSummaryValidationError("memory_summary must be a dictionary")
        if set(raw_summary) != {"range", "decision_points"}:
            raise AgentSummaryValidationError(
                "memory_summary must contain only range and decision_points"
            )
        if raw_summary.get("range") != context.get("range"):
            raise AgentSummaryValidationError(
                "memory_summary.range must exactly equal the selected input range"
            )
        input_points = context["decision_points"]
        raw_points = raw_summary.get("decision_points")
        if not isinstance(raw_points, list) or len(raw_points) != len(input_points):
            raise AgentSummaryValidationError(
                "memory_summary must contain every selected decision point exactly once"
            )
        normalized_points: list[dict[str, Any]] = []
        category_types = {
            "messages_received": {"inbound_message", "historical_messages_received"},
            "tasks_and_decisions": {"self_decision", "historical_tasks_and_decisions"},
            "delivery_outcomes": {"outbound_delivery", "historical_delivery_outcomes"},
            "unresolved_items": {
                "inbound_message",
                "self_decision",
                "outbound_delivery",
                "historical_unresolved_items",
            },
        }
        for expected, raw_point in zip(input_points, raw_points):
            expected_dp = expected["decision_point"]
            if not isinstance(raw_point, Mapping) or set(raw_point) != {
                "decision_point",
                "final_ABM_snapshot",
                "summary_content",
            }:
                raise AgentSummaryValidationError(
                    f"memory_summary DP{expected_dp} has invalid fields"
                )
            if raw_point.get("decision_point") != expected_dp:
                raise AgentSummaryValidationError(
                    "memory_summary decision points must be unique and ascending"
                )
            if raw_point.get("final_ABM_snapshot") != expected["final_ABM_snapshot"]:
                raise AgentSummaryValidationError(
                    f"memory_summary DP{expected_dp} final_ABM_snapshot must exactly echo the input"
                )
            raw_content = raw_point.get("summary_content")
            if not isinstance(raw_content, Mapping) or set(raw_content) != set(
                SUMMARY_CATEGORIES
            ):
                raise AgentSummaryValidationError(
                    f"memory_summary DP{expected_dp} must contain exactly the four summary arrays"
                )
            normalized_content: dict[str, list[str]] = {}
            for category in SUMMARY_CATEGORIES:
                raw_items = raw_content.get(category)
                if not isinstance(raw_items, list):
                    raise AgentSummaryValidationError(
                        f"memory_summary DP{expected_dp}.{category} must be a list"
                    )
                items: list[str] = []
                seen: set[str] = set()
                for index, item in enumerate(raw_items, start=1):
                    cleaned = " ".join(item.split()) if isinstance(item, str) else ""
                    folded = cleaned.casefold()
                    if not cleaned:
                        raise AgentSummaryValidationError(
                            f"memory_summary DP{expected_dp}.{category} item {index} must be a non-empty string"
                        )
                    if folded in seen:
                        raise AgentSummaryValidationError(
                            f"memory_summary DP{expected_dp}.{category} items must be unique"
                        )
                    seen.add(folded)
                    items.append(cleaned)
                eligible_units = [
                    unit
                    for unit in expected["memory_units"]
                    if unit["event_type"] in category_types[category]
                ]
                if items and not eligible_units:
                    raise AgentSummaryValidationError(
                        f"memory_summary DP{expected_dp}.{category} has no supporting input units"
                    )
                Agent_summary._validate_semantic_grounding(
                    decision_point=expected_dp,
                    category=category,
                    items=items,
                    eligible_units=eligible_units,
                )
                normalized_content[category] = items
            if not expected["memory_units"] and any(normalized_content.values()):
                raise AgentSummaryValidationError(
                    f"memory_summary DP{expected_dp} has content despite empty input"
                )
            normalized_points.append(
                {
                    "decision_point": expected_dp,
                    "final_ABM_snapshot": _json_copy(
                        expected["final_ABM_snapshot"],
                        label=f"DP{expected_dp} final ABM snapshot",
                    ),
                    "summary_content": normalized_content,
                }
            )
        return {
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "memory_summary": {
                "range": _json_copy(context["range"], label="summary range"),
                "decision_points": normalized_points,
            }
        }

    def summarize(
        self,
        payload: Mapping[str, Any],
        acceptance_check: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        context = self._validate_input(payload)
        prompt, system_message = self.read_contract(context)
        if not callable(self.llm):
            raise AgentSummaryError("Summary Agent llm must be callable")

        self.summary = {}
        self.attempts = []
        self.last_error = None
        self.raw_response = None
        from simulation_engine.continuation.content_recovery import ContentStage
        recovery = ContentStage(self.llm, 'agent_summary', context['range'],
                                {"prompt": prompt, "system_message": system_message})
        self.local_repairs = recovery.local_repairs
        correction = ("\n\nThe previous response was invalid: " + recovery.previous_error
                      + "\nReturn corrected JSON using the required schema.") if recovery.previous_error else ""
        for attempt_number in range(1, recovery.attempt_limit(self.retry_count) + 1):
            attempt_prompt = prompt + correction
            try:
                raw = recovery.call(
                    {
                        "system_message": system_message,
                        "prompt": attempt_prompt,
                    }
                )
                self.raw_response = raw
                try:
                    normalized = self._normalize(raw, context)
                except AgentSummaryValidationError as exc:
                    normalized = recovery.repair(
                        raw, exc, parse=self._repair,
                        validate=lambda parsed: self._validate_response(parsed, context),
                        policy=self._repair_policy(), acceptance_check=acceptance_check)
                else:
                    if acceptance_check is not None:
                        acceptance_check(normalized)
                recovery.accept(normalized)
                self.summary = _json_copy(normalized, label="Memory summary")
                self.attempts.append(
                    {"attempt": attempt_number, "status": "completed", "error": None}
                )
                self.last_error = None
                return _json_copy(self.summary, label="Memory summary")
            except Exception as exc:
                recovery.reject(exc)
                error_text = " ".join(str(exc).split()) or type(exc).__name__
                self.last_error = error_text[:2000]
                self.attempts.append(
                    {
                        "attempt": attempt_number,
                        "status": "failed",
                        "error": self.last_error,
                    }
                )
                correction = (
                    "\n\nThe previous response was invalid: "
                    + self.last_error
                    + "\nReturn a corrected JSON-only response using exactly the required schema."
                )
        recovery.exhaust(self.last_error or "Content repairs exhausted")
        from simulation_engine.continuation.provider import halt_content_exhausted
        halt_content_exhausted(self.llm, "agent_summary", self.last_error or "Content repairs exhausted")
        raise AgentSummaryError(
            f"Memory summarization failed after {self.retry_count} attempts: "
            f"{self.last_error or 'unknown error'}"
        )

    def __call__(
        self,
        payload: Mapping[str, Any],
        acceptance_check: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        return self.summarize(payload, acceptance_check)


__all__ = [
    "Agent_summary",
    "AgentSummaryError",
    "AgentSummaryContractError",
    "AgentSummaryValidationError",
    "SUMMARY_INPUT_SCHEMA_VERSION",
    "SUMMARY_SCHEMA_VERSION",
    "SUMMARY_CATEGORIES",
]
