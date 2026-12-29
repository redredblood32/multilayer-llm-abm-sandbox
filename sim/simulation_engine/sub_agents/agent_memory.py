"""Typed, append-only Memory journal for the simulation Agent runtime."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import Any

from simulation_engine.sub_agents.agent_summary import (
    Agent_summary,
    SUMMARY_CATEGORIES,
    SUMMARY_INPUT_SCHEMA_VERSION,
    SUMMARY_SCHEMA_VERSION,
)
from simulation_engine.runtime.prompt_snapshot_projection import (
    validate_abm_prompt_snapshot,
)


MEMORY_EVENT_SCHEMA_VERSION = "simulation_memory_event.v2"
MEMORY_VIEW_SCHEMA_VERSION = "simulation_memory_view.v2"
EVENT_TYPES = {
    "inbound_message",
    "self_decision",
    "outbound_delivery",
}
EVENT_RULES = {
    "inbound_message": {
        "direction": "inbound",
        "authority": "reported",
        "statuses": {"landed"},
    },
    "self_decision": {
        "direction": "internal",
        "authority": "self",
        "statuses": {"completed"},
    },
    "outbound_delivery": {
        "direction": "outbound",
        "authority": "runtime_delivery",
        "statuses": {"delivered", "failed"},
    },
}
CORRELATION_KEYS = {
    "decision_context_id",
    "source_task_id",
    "tool_task_id",
    "message_id",
}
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
    "retrieval",
    "secret",
    "token",
    "tool_plan",
}


class AgentMemoryError(RuntimeError):
    """Raised when Memory cannot complete an operation."""


class AgentMemoryValidationError(ValueError):
    """Raised when a Memory event violates the canonical schema."""


from simulation_engine.continuation.provider import NeedsAttentionError


class AgentMemoryStrictFinalizationError(NeedsAttentionError):
    """Strict-policy summary finalization stopped deterministically.

    Derived from BaseException so the run's broad catches never convert a
    finalization policy stop into a simulated event or a consumed action.
    Raised only when ``strict_finalization_policy`` is enabled (resumable
    runs); causes are explicit and require operator attention.
    """

    def __init__(self, reason: str, detail: dict[str, Any] | None = None) -> None:
        self.reason = str(reason)
        self.detail = dict(detail or {})
        super().__init__("summary_policy", f"strict summary finalization failed: {self.reason}", self.detail)


def _json_copy(value: Any, *, label: str) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be JSON-compatible") from exc


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


@lru_cache(maxsize=1)
def _token_encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def _count_tokens(value: Any) -> int:
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if not text:
        return 0
    encoder = _token_encoder()
    if encoder is not None:
        return len(encoder.encode(text))
    return max(1, len(text) // 4)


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


def _redact_text(value: str) -> str:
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
        return _redact_text(value)
    return value


def _identity_key(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _compact_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _source_prompt_label(source: Mapping[str, Any]) -> tuple[str, str]:
    """Return the display label and identity kind for one stored source."""
    element_type = _clean_text(source.get("element_type")) or "unknown"
    kind_key = element_type.casefold()
    if kind_key == "agent":
        return _clean_text(source.get("agent_type")) or "Agent", "agent"
    if kind_key == "generator":
        return "Generator", "generator"
    return element_type, "element"


def _render_message_content(items: list[Any]) -> str:
    """Render sanitized stored content as compact JSON."""
    value = items[0] if len(items) == 1 else items
    return _compact_json(value)


def validate_reasoning_memory_context(value: Any) -> dict[str, Any]:
    """Validate the only Memory shape exposed to reasoning workers."""
    if not isinstance(value, Mapping) or set(value) != {
        "previous_decision_points",
        "additional_context",
        "current_active_decision_point",
    }:
        raise AgentMemoryValidationError(
            "reasoning Memory must contain previous_decision_points, additional_context, and current_active_decision_point"
        )
    context = _json_copy(value, label="reasoning Memory")
    previous = context["previous_decision_points"]
    additional = context["additional_context"]
    active = context["current_active_decision_point"]
    if not isinstance(previous, list) or not isinstance(additional, list):
        raise AgentMemoryValidationError(
            "reasoning Memory history and additional_context must be lists"
        )
    if not isinstance(active, Mapping) or set(active) != {
        "decision_point",
        "tick",
        "ABM_snapshot",
        "network_snapshot",
        "surroundings",
        "prior_memory_entries",
        "task_progress",
    }:
        raise AgentMemoryValidationError(
            "current_active_decision_point has invalid fields"
        )
    active_dp = active.get("decision_point")
    if isinstance(active_dp, bool) or not isinstance(active_dp, int) or active_dp < 1:
        raise AgentMemoryValidationError("active decision point must be positive")
    prior_dp = 0
    entry_lists: list[list[Any]] = []
    for record in previous:
        if not isinstance(record, Mapping) or set(record) != {
            "decision_point",
            "final_ABM_snapshot",
            "memory_entries",
        }:
            raise AgentMemoryValidationError(
                "previous decision-point records have invalid fields"
            )
        dp = record.get("decision_point")
        if (
            isinstance(dp, bool)
            or not isinstance(dp, int)
            or dp <= prior_dp
            or dp >= active_dp
        ):
            raise AgentMemoryValidationError(
                "previous decision points must be ascending and earlier than the active DP"
            )
        prior_dp = dp
        entries = record.get("memory_entries")
        if not isinstance(entries, list):
            raise AgentMemoryValidationError("memory_entries must be a list")
        entry_lists.append(entries)
    entry_lists.append(additional)
    prior_entries = active.get("prior_memory_entries")
    if not isinstance(prior_entries, list):
        raise AgentMemoryValidationError("prior_memory_entries must be a list")
    entry_lists.append(prior_entries)
    entry_index = 0
    for entries in entry_lists:
        for entry in entries:
            entry_index += 1
            expected_id = f"M{entry_index}"
            if not isinstance(entry, Mapping) or set(entry) != {
                "memory_id",
                "event_type",
                "authority",
                "prompt_text",
            }:
                raise AgentMemoryValidationError(
                    "reasoning-facing Memory entries must contain exactly four fields"
                )
            if entry.get("memory_id") != expected_id:
                raise AgentMemoryValidationError(
                    "reasoning-facing Memory IDs must be sequential in rendering order"
                )
            if not all(
                isinstance(entry.get(key), str) and entry.get(key).strip()
                for key in ("event_type", "authority", "prompt_text")
            ) or not entry["prompt_text"].startswith(f"[{expected_id}] "):
                raise AgentMemoryValidationError(
                    f"reasoning-facing Memory entry {expected_id} is invalid"
                )
    if not isinstance(active.get("surroundings"), list):
        raise AgentMemoryValidationError("active surroundings must be a list")
    progress = active.get("task_progress")
    if not isinstance(progress, Mapping) or set(progress) != {
        "completed_tasks",
        "active_task_id",
    }:
        raise AgentMemoryValidationError("task_progress has invalid fields")
    if not isinstance(progress.get("completed_tasks"), list):
        raise AgentMemoryValidationError("completed_tasks must be a list")
    active_task_id = progress.get("active_task_id")
    if active_task_id is not None and (
        not isinstance(active_task_id, str)
        or not re.fullmatch(r"T[1-9][0-9]*", active_task_id)
    ):
        raise AgentMemoryValidationError(
            "active_task_id must use T1..TN format or be null"
        )
    return context


def reasoning_memory_entries(context: Mapping[str, Any]) -> list[dict[str, Any]]:
    normalized = validate_reasoning_memory_context(context)
    entries = [
        entry
        for record in normalized["previous_decision_points"]
        for entry in record["memory_entries"]
    ]
    entries.extend(normalized["additional_context"])
    entries.extend(
        normalized["current_active_decision_point"]["prior_memory_entries"]
    )
    return entries


ANSWER_LEDGER_PROMPT_FIELDS = (
    "ledger_id",
    "source_task_id",
    "answer_key",
    "answer_raw",
)


def project_answer_ledger_for_prompt(records: Any) -> list[dict[str, Any]]:
    """Keep only the prompt-facing fields of answer-ledger (L) records.

    The composite answer-unit id, the slot digest, and the constant authority
    tag are Python-side join keys verified by the reflection envelope; they
    stay in the original objects and never reach a reasoning prompt.
    """
    if not isinstance(records, list):
        return []
    projected: list[dict[str, Any]] = []
    for item in records:
        if isinstance(item, Mapping):
            projected.append(
                {
                    key: item[key]
                    for key in ANSWER_LEDGER_PROMPT_FIELDS
                    if key in item
                }
            )
    return projected


def project_memory_context_for_prompt(
    memory_context: Mapping[str, Any],
) -> dict[str, Any]:
    """Project a validated reasoning memory context to its prompt-only form.

    Surroundings keep only their citable ID and rendered prompt_text
    (dropping path/value/source and provenance-only fingerprints), completed
    task rows keep only their answer-ledger prompt fields, and empty history
    sections are omitted. Populated history renders unchanged. The input
    context is never mutated; downstream fingerprint verification and
    reflection envelopes keep reading the original objects.
    """
    detached = _json_copy(memory_context, label="reasoning Memory")
    projected: dict[str, Any] = {}
    for section in ("previous_decision_points", "additional_context"):
        if detached.get(section):
            projected[section] = detached[section]
    active = dict(detached.get("current_active_decision_point") or {})
    if active.get("surroundings"):
        active["surroundings"] = [
            {
                "surrounding_id": item["surrounding_id"],
                "prompt_text": item["prompt_text"],
            }
            for item in active["surroundings"]
            if isinstance(item, Mapping)
        ]
    task_progress = active.get("task_progress") or {}
    progress_view: dict[str, Any] = {
        "active_task_id": task_progress.get("active_task_id")
    }
    if task_progress.get("completed_tasks"):
        progress_view["completed_tasks"] = project_answer_ledger_for_prompt(
            task_progress["completed_tasks"]
        )
    active["task_progress"] = progress_view
    projected["current_active_decision_point"] = active
    return projected


class Memory:
    """Agent-owned typed journal with immutable decision-point read views."""

    def __init__(
        self,
        element_id: int | str,
        profile: Any = "",
        tokens_limit: int = 65000,
        summarize: bool = True,
        summarizer: Callable[[Any], Any] | None = None,
    ):
        if element_id is None or isinstance(element_id, bool) or not str(element_id).strip():
            raise ValueError("element_id must be non-empty")
        if isinstance(tokens_limit, bool) or not isinstance(tokens_limit, int) or tokens_limit <= 0:
            raise ValueError("tokens_limit must be a positive integer")
        if not isinstance(summarize, bool):
            raise TypeError("summarize must be bool")
        if summarizer is not None and not callable(summarizer):
            raise TypeError("summarizer must be callable when supplied")

        self.element_id = _json_copy(element_id, label="element_id")
        self.element_type = "Memory"
        self.profile = _json_copy(profile, label="profile")
        self.token_limit = tokens_limit
        self.summarize = summarize
        self.summarizer = summarizer

        self._events: list[dict[str, Any]] = []
        self._summaries: dict[str, dict[str, Any]] = {}
        self._idempotency: dict[str, str] = {}
        self._idempotency_fingerprints: dict[str, str] = {}
        self._final_abm_snapshots: dict[int, Any] = {}
        self._finalization_results: dict[int, dict[str, Any]] = {}
        self._finalized_decision_point = 0
        self._sequence = 0
        self._summary_sequence = 0
        self._summary_batches_triggered = 0
        self._lock = threading.RLock()
        self.last_summary_error: str | None = None
        # Strict finalization policy: required for resumable (continuation)
        # runs. The completed-DP watermark never advances before compaction
        # succeeds, degraded outcomes are deterministic Needs-attention stops
        # (never silently cached), and provider suspensions propagate as
        # control outcomes instead of degrading the DP.
        self.strict_finalization_policy: bool = False

    def export_continuation_state(self, *, streaming: bool = False) -> dict[str, Any]:
        """Typed continuation export of complete Memory state."""
        from simulation_engine.continuation.chunks import json_copy_view
        copy_value = (lambda value, **kwargs: json_copy_view(value, generator=False)) if streaming else _json_copy
        with self._lock:
            return {
                "schema_version": "simulation_memory_continuation.v1",
                "element_id": self.element_id,
                "token_limit": self.token_limit,
                "summarize": self.summarize,
                "events": copy_value(self._events, label="continuation events"),
                "summaries": copy_value(self._summaries, label="continuation summaries"),
                "idempotency": dict(self._idempotency),
                "idempotency_fingerprints": dict(self._idempotency_fingerprints),
                "final_abm_snapshots": [
                    {"decision_point": int(dp), "snapshot": copy_value(snapshot, label="continuation abm snapshot")}
                    for dp, snapshot in sorted(self._final_abm_snapshots.items())
                ],
                "finalization_results": [
                    {"decision_point": int(dp), "result": copy_value(result, label="continuation finalization result")}
                    for dp, result in sorted(self._finalization_results.items())
                ],
                "finalized_decision_point": int(self._finalized_decision_point),
                "sequence": int(self._sequence),
                "summary_sequence": int(self._summary_sequence),
                "summary_batches_triggered": int(self._summary_batches_triggered),
                "last_summary_error": self.last_summary_error,
                "strict_finalization_policy": bool(self.strict_finalization_policy),
            }

    def import_continuation_state(self, state: dict[str, Any]) -> None:
        """Install committed Memory state; callables are never checkpointed."""
        if not isinstance(state, dict) or state.get("schema_version") != "simulation_memory_continuation.v1":
            raise AgentMemoryValidationError("Unsupported Memory continuation state schema")
        if state.get("element_id") != self.element_id:
            raise AgentMemoryValidationError("Memory continuation identity mismatch")
        if state.get("token_limit") != self.token_limit:
            raise AgentMemoryValidationError("Memory continuation token limit differs")
        with self._lock:
            self._events = _json_copy(list(state["events"]), label="restore events")
            self._summaries = _json_copy(dict(state["summaries"]), label="restore summaries")
            self._idempotency = dict(state["idempotency"])
            self._idempotency_fingerprints = dict(state["idempotency_fingerprints"])
            self._final_abm_snapshots = {
                int(entry["decision_point"]): _json_copy(entry["snapshot"], label="restore abm snapshot")
                for entry in state.get("final_abm_snapshots", [])
            }
            self._finalization_results = {
                int(entry["decision_point"]): _json_copy(entry["result"], label="restore finalization result")
                for entry in state.get("finalization_results", [])
            }
            self._finalized_decision_point = int(state["finalized_decision_point"])
            self._sequence = int(state["sequence"])
            self._summary_sequence = int(state["summary_sequence"])
            self._summary_batches_triggered = int(state["summary_batches_triggered"])
            self.last_summary_error = state.get("last_summary_error")
            self.strict_finalization_policy = bool(
                state.get("strict_finalization_policy", False)
            )
        # The summarizer callable is rebuilt by the live pipeline; only data
        # crosses the checkpoint boundary.

    @property
    def memory_count(self) -> int:
        with self._lock:
            return len(self._events)

    @property
    def summaries(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return _json_copy(self._summaries, label="summaries")

    @property
    def events(self) -> list[dict[str, Any]]:
        with self._lock:
            return _json_copy(self._events, label="events")

    @property
    def finalized_decision_point(self) -> int:
        with self._lock:
            return self._finalized_decision_point

    @property
    def final_abm_snapshots(self) -> dict[int, Any]:
        with self._lock:
            return _json_copy(
                self._final_abm_snapshots,
                label="final ABM snapshots",
            )

    def set_summarizer(self, summarizer: Callable[[Any], Any] | None) -> None:
        if summarizer is not None and not callable(summarizer):
            raise TypeError("summarizer must be callable when supplied")
        self.summarizer = summarizer

    @staticmethod
    def _normalize_time(value: Any) -> dict[str, Any]:
        if value is None:
            value = {}
        if not isinstance(value, Mapping):
            raise AgentMemoryValidationError("time must be a dictionary")
        if set(value) - {"decision_point", "tick"}:
            raise AgentMemoryValidationError(
                "time supports only decision_point and tick"
            )
        normalized: dict[str, Any] = {}
        for key in ("decision_point", "tick"):
            item = value.get(key)
            if isinstance(item, (Mapping, list, tuple, bool)):
                raise AgentMemoryValidationError(
                    f"time.{key} must be a JSON scalar or null"
                )
            normalized[key] = _json_copy(item, label=key)
        return normalized

    @staticmethod
    def _normalize_source(value: Any) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise AgentMemoryValidationError("source must be a dictionary")
        if set(value) - {"element_id", "element_type", "agent_type"}:
            raise AgentMemoryValidationError(
                "source supports only element_id, element_type, and agent_type"
            )
        element_id = value.get("element_id")
        if element_id is None or isinstance(element_id, bool) or not str(element_id).strip():
            raise AgentMemoryValidationError("source.element_id must be non-empty")
        element_type = _clean_text(value.get("element_type")) or "unknown"
        normalized = {
            "element_id": _json_copy(element_id, label="source.element_id"),
            "element_type": element_type,
        }
        agent_type_raw = value.get("agent_type")
        if agent_type_raw is not None:
            if not isinstance(agent_type_raw, str) or not _clean_text(agent_type_raw):
                raise AgentMemoryValidationError(
                    "source.agent_type must be a non-empty string when supplied"
                )
            if element_type.casefold() != "agent":
                raise AgentMemoryValidationError(
                    "source.agent_type is only valid for Agent sources"
                )
            normalized["agent_type"] = _clean_text(agent_type_raw)
        return normalized

    @staticmethod
    def _normalize_targets(value: Any) -> list[Any]:
        if not isinstance(value, list) or not value:
            raise AgentMemoryValidationError("targets must be a non-empty list")
        targets: list[Any] = []
        seen: set[str] = set()
        for target in value:
            if target is None or isinstance(target, bool) or not str(target).strip():
                raise AgentMemoryValidationError("targets must contain non-empty IDs")
            normalized = _json_copy(target, label="target")
            key = _identity_key(normalized)
            if key in seen:
                raise AgentMemoryValidationError("targets must be unique")
            seen.add(key)
            targets.append(normalized)
        return targets

    @staticmethod
    def _normalize_content(value: Any) -> dict[str, Any]:
        if isinstance(value, Mapping):
            extras = set(value) - {"narrative", "items"}
            if extras:
                raise AgentMemoryValidationError(
                    "content supports only narrative and items"
                )
            narrative = _clean_text(value.get("narrative"))
            items = value.get("items", [])
        else:
            narrative = ""
            items = value
        if items is None:
            items = []
        if not isinstance(items, list):
            items = [items]
        sanitized = _sanitize(items)
        return {
            "narrative": narrative,
            "items": _json_copy(sanitized, label="content.items"),
        }

    @staticmethod
    def _normalize_status(value: Any) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise AgentMemoryValidationError("status must be a dictionary")
        if set(value) - {"state", "reason"}:
            raise AgentMemoryValidationError("status supports only state and reason")
        state = _clean_text(value.get("state")).lower()
        reason_raw = value.get("reason")
        reason = None if reason_raw is None else _clean_text(reason_raw)
        if reason_raw is not None and not reason:
            reason = None
        return {"state": state, "reason": reason}

    @staticmethod
    def _normalize_correlation(value: Any) -> dict[str, Any]:
        if value is None:
            value = {}
        if not isinstance(value, Mapping):
            raise AgentMemoryValidationError("correlation must be a dictionary")
        extras = set(value) - CORRELATION_KEYS
        if extras:
            raise AgentMemoryValidationError(
                "correlation contains unsupported fields: "
                + ", ".join(sorted(str(item) for item in extras))
            )
        return {
            key: _json_copy(value.get(key), label=f"correlation.{key}")
            for key in sorted(CORRELATION_KEYS)
        }

    def append_event(
        self,
        *,
        event_type: str,
        direction: str,
        source: Mapping[str, Any],
        targets: list[Any],
        content: Any,
        status: Mapping[str, Any],
        authority: str,
        time: Mapping[str, Any] | None = None,
        correlation: Mapping[str, Any] | None = None,
        basis: Mapping[str, Any] | None = None,
        supersedes: list[str] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        event_type = _clean_text(event_type).lower()
        if event_type not in EVENT_TYPES:
            raise AgentMemoryValidationError(
                "event_type must be one of: " + ", ".join(sorted(EVENT_TYPES))
            )
        direction = _clean_text(direction).lower()
        authority = _clean_text(authority).lower()
        rule = EVENT_RULES[event_type]
        if direction != rule["direction"]:
            raise AgentMemoryValidationError(
                f"{event_type} requires direction {rule['direction']}"
            )
        if authority != rule["authority"]:
            raise AgentMemoryValidationError(
                f"{event_type} requires authority {rule['authority']}"
            )

        normalized_status = self._normalize_status(status)
        if normalized_status["state"] not in rule["statuses"]:
            raise AgentMemoryValidationError(
                f"{event_type} status must be one of: "
                + ", ".join(sorted(rule["statuses"]))
            )
        if normalized_status["state"] == "failed" and not normalized_status["reason"]:
            raise AgentMemoryValidationError("failed status requires a reason")
        normalized_source = self._normalize_source(source)
        normalized_targets = self._normalize_targets(targets)
        normalized_content = self._normalize_content(content)
        normalized_time = self._normalize_time(time)
        normalized_correlation = self._normalize_correlation(correlation)
        if basis is not None and not isinstance(basis, Mapping):
            raise AgentMemoryValidationError("basis must be a dictionary or null")
        normalized_basis = (
            None
            if basis is None
            else _json_copy(_sanitize(dict(basis)), label="basis")
        )
        owner_key = _identity_key(self.element_id)
        if event_type in {"inbound_message", "self_decision"}:
            if [_identity_key(target) for target in normalized_targets] != [owner_key]:
                raise AgentMemoryValidationError(
                    f"{event_type} must target the owning Agent"
                )
        if event_type in {"self_decision", "outbound_delivery"}:
            if _identity_key(normalized_source["element_id"]) != owner_key:
                raise AgentMemoryValidationError(
                    f"{event_type} source must be the owning Agent"
                )
        if event_type == "self_decision":
            if not normalized_correlation.get("decision_context_id"):
                raise AgentMemoryValidationError(
                    "self_decision requires correlation.decision_context_id"
                )
            if normalized_basis is None:
                raise AgentMemoryValidationError("self_decision requires basis")
        if event_type == "outbound_delivery":
            required = ("decision_context_id", "source_task_id", "tool_task_id", "message_id")
            if any(not normalized_correlation.get(key) for key in required):
                raise AgentMemoryValidationError(
                    "outbound_delivery requires complete decision/tool correlation"
                )
            if not re.fullmatch(r"T[1-9][0-9]*", str(normalized_correlation["source_task_id"])):
                raise AgentMemoryValidationError("source_task_id must use T1..TN")
            if not re.fullmatch(r"TP[1-9][0-9]*", str(normalized_correlation["tool_task_id"])):
                raise AgentMemoryValidationError("tool_task_id must use TP1..TPN")
        raw_supersedes = supersedes or []
        if not isinstance(raw_supersedes, list) or not all(
            isinstance(item, str) and re.fullmatch(r"ME[1-9][0-9]*", item)
            for item in raw_supersedes
        ):
            raise AgentMemoryValidationError(
                "supersedes must contain canonical ME IDs"
            )
        if len(raw_supersedes) != len(set(raw_supersedes)):
            raise AgentMemoryValidationError("supersedes must be unique")

        normalized_key = _clean_text(idempotency_key) if idempotency_key else ""
        replay_payload = {
            "event_type": event_type,
            "direction": direction,
            "source": normalized_source,
            "targets": normalized_targets,
            "content": normalized_content,
            "status": normalized_status,
            "authority": authority,
            "time": normalized_time,
            "correlation": normalized_correlation,
            "basis": normalized_basis,
            "supersedes": list(raw_supersedes),
        }
        replay_fingerprint = _identity_key(replay_payload)
        with self._lock:
            if normalized_key and normalized_key in self._idempotency:
                event_id = self._idempotency[normalized_key]
                existing = next(
                    event for event in self._events if event["memory_event_id"] == event_id
                )
                stored_fingerprint = self._idempotency_fingerprints.get(normalized_key)
                if stored_fingerprint is None:
                    stored_fingerprint = _identity_key(
                        {
                            key: existing[key]
                            for key in replay_payload
                        }
                    )
                if stored_fingerprint != replay_fingerprint:
                    raise AgentMemoryValidationError(
                        "idempotency_key replay does not exactly match the canonical event"
                    )
                return {
                    "appended": False,
                    "event": _json_copy(existing, label="Memory event"),
                    "memory_count": len(self._events),
                }

            attributed_dp = normalized_time.get("decision_point")
            if (
                isinstance(attributed_dp, int)
                and not isinstance(attributed_dp, bool)
                and attributed_dp >= 1
                and attributed_dp <= self._finalized_decision_point
            ):
                raise AgentMemoryValidationError(
                    f"decision point {attributed_dp} is closed for new attributed Memory writes"
                )

            known_ids = {event["memory_event_id"] for event in self._events}
            unknown_supersedes = set(raw_supersedes) - known_ids
            if unknown_supersedes:
                raise AgentMemoryValidationError(
                    "supersedes contains unknown event IDs: "
                    + ", ".join(sorted(unknown_supersedes))
                )
            self._sequence += 1
            event_id = f"ME{self._sequence}"
            event = {
                "schema_version": MEMORY_EVENT_SCHEMA_VERSION,
                "memory_event_id": event_id,
                "sequence": self._sequence,
                "owner_agent_id": _json_copy(self.element_id, label="owner_agent_id"),
                "time": normalized_time,
                "event_type": event_type,
                "direction": direction,
                "source": normalized_source,
                "targets": normalized_targets,
                "content": normalized_content,
                "status": normalized_status,
                "authority": authority,
                "correlation": normalized_correlation,
                "basis": normalized_basis,
                "supersedes": list(raw_supersedes),
            }
            self._events.append(event)
            if normalized_key:
                self._idempotency[normalized_key] = event_id
                self._idempotency_fingerprints[normalized_key] = replay_fingerprint
            return {
                "appended": True,
                "event": _json_copy(event, label="Memory event"),
                "memory_count": len(self._events),
            }

    def append_inbound(
        self,
        *,
        source_id: Any,
        source_type: str = "unknown",
        source_agent_type: str | None = None,
        content: Any,
        narrative: str = "",
        decision_point: Any = None,
        tick: Any = None,
        message_id: Any = None,
    ) -> dict[str, Any]:
        source: dict[str, Any] = {
            "element_id": source_id,
            "element_type": source_type,
        }
        if source_agent_type is not None:
            source["agent_type"] = source_agent_type
        correlation = {"message_id": message_id}
        key = f"inbound::{_identity_key(message_id)}" if message_id is not None else None
        return self.append_event(
            event_type="inbound_message",
            direction="inbound",
            source=source,
            targets=[self.element_id],
            content={"narrative": narrative, "items": content},
            status={"state": "landed", "reason": None},
            authority="reported",
            time={"decision_point": decision_point, "tick": tick},
            correlation=correlation,
            idempotency_key=key,
        )

    def append_self_decision(
        self,
        *,
        answers: list[Mapping[str, Any]],
        basis: Mapping[str, Any],
        decision_context_id: str,
        decision_point: Any = None,
        tick: Any = None,
    ) -> dict[str, Any]:
        if not isinstance(answers, list) or not answers:
            raise AgentMemoryValidationError("answers must be a non-empty list")
        if not all(isinstance(answer, Mapping) for answer in answers):
            raise AgentMemoryValidationError("every self-decision answer must be a dictionary")
        required_answer_keys = {
            "task_id",
            "task_ordinal",
            "answer_slot_id",
            "kind",
            "title",
            "assignment",
            "answer",
        }
        for index, answer in enumerate(answers, start=1):
            if set(answer) != required_answer_keys:
                raise AgentMemoryValidationError(
                    f"self-decision answer {index} must use the rich v2 answer schema"
                )
            task_id = _clean_text(answer.get("task_id"))
            ordinal = answer.get("task_ordinal")
            outcome = answer.get("answer")
            if (
                task_id != f"T{index}"
                or isinstance(ordinal, bool)
                or ordinal != index
                or not _clean_text(answer.get("answer_slot_id"))
                or _clean_text(answer.get("kind")).casefold()
                not in {"question", "task"}
                or not _clean_text(answer.get("title"))
                or not _clean_text(answer.get("assignment"))
                or not isinstance(outcome, Mapping)
                or set(outcome) != {"key", "label", "raw"}
                or not all(_clean_text(outcome.get(key)) for key in outcome)
            ):
                raise AgentMemoryValidationError(
                    f"self-decision answer {index} contains an empty field"
                )
        normalized_answers = _json_copy(
            [_sanitize(dict(answer)) for answer in answers], label="answers"
        )
        return self.append_event(
            event_type="self_decision",
            direction="internal",
            source={"element_id": self.element_id, "element_type": "Agent"},
            targets=[self.element_id],
            content={"narrative": "self_decision", "items": normalized_answers},
            status={"state": "completed", "reason": None},
            authority="self",
            time={"decision_point": decision_point, "tick": tick},
            correlation={"decision_context_id": decision_context_id},
            basis=basis,
            idempotency_key=f"self_decision::{decision_context_id}",
        )

    def append_outbound_delivery(
        self,
        *,
        target_id: Any,
        content: Any,
        delivered: bool,
        reason: str | None,
        decision_context_id: str,
        source_task_id: str,
        tool_task_id: str,
        decision_point: Any = None,
        tick: Any = None,
        narrative: str = "",
    ) -> dict[str, Any]:
        if not isinstance(delivered, bool):
            raise TypeError("delivered must be bool")
        message_id = (
            f"{decision_context_id}::{tool_task_id}::"
            f"{_identity_key(target_id)}"
        )
        return self.append_event(
            event_type="outbound_delivery",
            direction="outbound",
            source={"element_id": self.element_id, "element_type": "Agent"},
            targets=[target_id],
            content={"narrative": narrative, "items": content},
            status={
                "state": "delivered" if delivered else "failed",
                "reason": None if delivered else (_clean_text(reason) or "delivery_failed"),
            },
            authority="runtime_delivery",
            time={"decision_point": decision_point, "tick": tick},
            correlation={
                "decision_context_id": decision_context_id,
                "source_task_id": source_task_id,
                "tool_task_id": tool_task_id,
                "message_id": message_id,
            },
            idempotency_key=f"outbound::{message_id}",
        )

    def append_memory(self, memory_entry: dict[str, Any]) -> dict[str, Any]:
        """Compatibility adapter for legacy inbound docking rows."""
        if not isinstance(memory_entry, Mapping):
            raise TypeError("memory_entry must be a dictionary")
        element_type = _clean_text(memory_entry.get("element_type"))
        narrative = _clean_text(memory_entry.get("narrative"))
        # Forward only explicitly recorded sender metadata; never invent a role
        # for an older record that did not carry one.
        sender_agent_type = memory_entry.get("sender_agent_type")
        source_agent_type = (
            _clean_text(sender_agent_type)
            if isinstance(sender_agent_type, str) and _clean_text(sender_agent_type)
            else None
        )
        return self.append_inbound(
            source_id=memory_entry.get("sender_id", "unknown"),
            source_type=element_type or "unknown",
            source_agent_type=source_agent_type,
            content=memory_entry.get("content", []),
            narrative=narrative,
            decision_point=memory_entry.get("decision_point"),
            tick=memory_entry.get("tick"),
            message_id=memory_entry.get("message_id"),
        )

    @staticmethod
    def _time_label(time: Mapping[str, Any]) -> str:
        decision_point = time.get("decision_point")
        tick = time.get("tick")
        if decision_point is None and tick is None:
            return "at an earlier simulation time"
        if decision_point is None:
            return f"at T{tick}"
        if tick is None:
            return f"at DP{decision_point}"
        return f"at DP{decision_point}/T{tick}"

    @staticmethod
    def _render_items(items: list[Any]) -> str:
        if not items:
            return "No content was recorded."
        if len(items) == 1:
            item = items[0]
            if isinstance(item, str):
                return _clean_text(item)
            if isinstance(item, Mapping):
                for key in ("message", "summary", "story", "answer"):
                    value = item.get(key)
                    if isinstance(value, str) and _clean_text(value):
                        extras = {k: v for k, v in item.items() if k != key}
                        text = _clean_text(value)
                        if extras:
                            return text + " " + json.dumps(
                                extras, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                            )
                        return text
            return json.dumps(
                item, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
        return json.dumps(items, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def _event_prompt_text(self, event: Mapping[str, Any]) -> str:
        """Render one inbound or outbound event without an M citation prefix."""
        event_type = event["event_type"]
        if event_type == "inbound_message":
            label, kind = _source_prompt_label(event["source"])
            sender_id = _compact_json(event["source"]["element_id"])
            parts = [
                f"Received from {_compact_json(label)} "
                f"({kind} id: {sender_id}) {self._time_label(event['time'])}."
            ]
            narrative = event["content"].get("narrative", "")
            if narrative:
                parts.append(f"Narrative: {_compact_json(narrative)}.")
            parts.append(
                "Content: "
                + _render_message_content(event["content"].get("items", []))
            )
            return "\n".join(parts)
        if event_type == "outbound_delivery":
            # Recipient kinds are not recorded on outbound events, so the
            # recipient is always addressed with the neutral element id.
            target_text = ", ".join(
                _compact_json(item) for item in event.get("targets", [])
            )
            parts = [
                "Your outbound message to "
                + (f"element id: {target_text}" if target_text else "an unknown element")
                + f" {self._time_label(event['time'])}."
            ]
            narrative = event["content"].get("narrative", "")
            if narrative:
                parts.append(f"Narrative: {_compact_json(narrative)}.")
            state = event["status"]["state"]
            if state == "failed":
                reason = _clean_text(event["status"].get("reason"))
                if reason:
                    parts.append(
                        f"Delivery: failed. Reason: {_compact_json(reason)}."
                    )
                else:
                    parts.append("Delivery: failed.")
            else:
                parts.append("Delivery: delivered.")
            parts.append(
                "Content: "
                + _render_message_content(event["content"].get("items", []))
            )
            return "\n".join(parts)
        raise AgentMemoryValidationError(
            f"Unsupported Memory event type: {event_type}"
        )

    def _self_answer_prompt_text(
        self, event: Mapping[str, Any], answer: Mapping[str, Any]
    ) -> str:
        """Render one completed answer without an M citation prefix."""
        parts = [f"Your previous decision {self._time_label(event['time'])}."]
        assignment = _clean_text(answer.get("assignment"))
        outcome = answer.get("answer")
        raw = _clean_text(outcome.get("raw")) if isinstance(outcome, Mapping) else ""
        if assignment:
            parts.append(f"Task: {_compact_json(assignment)}")
        if raw:
            parts.append(f"Decision: {_compact_json(raw)}")
        return "\n".join(parts)

    def _event_description(self, event: Mapping[str, Any]) -> tuple[str, str]:
        event_type = event["event_type"]
        time_label = self._time_label(event["time"])
        source = event["source"]
        source_id = source.get("element_id")
        source_type = source.get("element_type") or "element"
        targets = event.get("targets", [])
        content_text = self._render_items(event["content"].get("items", []))
        if event_type == "inbound_message":
            description = f"Incoming report from {source_type} {source_id} {time_label}"
        elif event_type == "self_decision":
            cut = (event.get("basis") or {}).get("memory_cut_sequence")
            suffix = f", based on Memory through ME{cut}" if isinstance(cut, int) and cut > 0 else ""
            description = f"Prior self-decision {time_label}{suffix}"
            answers = event["content"].get("items", [])
            rendered_answers: list[str] = []
            for answer in answers:
                if isinstance(answer, Mapping):
                    assignment = _clean_text(answer.get("assignment"))
                    raw_answer = answer.get("answer")
                    response = (
                        _clean_text(raw_answer.get("raw"))
                        if isinstance(raw_answer, Mapping)
                        else ""
                    )
                    if assignment and response:
                        rendered_answers.append(f"{assignment} Answer: {response}")
                    elif response:
                        rendered_answers.append(response)
            if rendered_answers:
                content_text = " ".join(rendered_answers)
        elif event_type == "outbound_delivery":
            target_text = ", ".join(str(item) for item in targets)
            state = event["status"]["state"]
            if state == "delivered":
                description = f"Delivered outbound message to Agent {target_text} {time_label}"
            else:
                description = f"Failed outbound delivery to Agent {target_text} {time_label}"
                reason = _clean_text(event["status"].get("reason"))
                if reason:
                    content_text = f"{content_text} Delivery failed: {reason}."
        else:
            raise AgentMemoryValidationError(
                f"Unsupported Memory event type: {event_type}"
            )
        return description, content_text

    def _summary_description(self, summary: Mapping[str, Any]) -> tuple[str, str]:
        time_range = summary.get("range", summary.get("time_range", {}))
        start = time_range.get("from_decision_point")
        end = time_range.get("to_decision_point")
        if start is not None and end is not None:
            range_text = f" covering DP{start} through DP{end}"
        else:
            range_text = ""
        if summary.get("schema_version") == SUMMARY_SCHEMA_VERSION:
            rendered: list[str] = []
            labels = {
                "messages_received": "Messages received",
                "tasks_and_decisions": "Tasks and decisions",
                "delivery_outcomes": "Delivery outcomes",
                "unresolved_items": "Unresolved items",
            }
            for point in summary.get("decision_points", []):
                content = point.get("summary_content", {})
                sections = [
                    f"{labels[category]}: " + "; ".join(content.get(category, []))
                    for category in SUMMARY_CATEGORIES
                    if content.get(category)
                ]
                if sections:
                    rendered.append(
                        f"DP{point.get('decision_point')}: " + " ".join(sections)
                    )
            content = " ".join(rendered)
        else:
            content = _clean_text(summary.get("summary"))
            unresolved = summary.get("unresolved_items", [])
            if unresolved:
                content += " Unresolved: " + "; ".join(str(item) for item in unresolved)
        return f"Historical summary{range_text}", content

    def _covered_unit_ids(self) -> set[str]:
        covered: set[str] = set()
        for summary in self._summaries.values():
            covered.update(
                summary.get(
                    "covered_unit_ids",
                    summary.get("covered_event_ids", []),
                )
            )
        return covered

    @staticmethod
    def _event_units(event: Mapping[str, Any]) -> list[dict[str, Any]]:
        event_id = str(event["memory_event_id"])
        if event.get("event_type") != "self_decision":
            return [
                {
                    "kind": "event",
                    "anchor": int(event["sequence"]),
                    "internal_unit_id": event_id,
                    "memory_expansion_ordinal": 1,
                    "covered_unit_ids": [event_id],
                    "backing_event_ids": [event_id],
                    "covered_sequences": [event["sequence"]],
                    "payload": event,
                }
            ]
        units: list[dict[str, Any]] = []
        answers = event.get("content", {}).get("items", [])
        for ordinal, answer in enumerate(answers, start=1):
            task_id = _clean_text(
                answer.get("task_id") if isinstance(answer, Mapping) else ""
            ) or f"T{ordinal}"
            internal_id = f"{event_id}::answer::{task_id}"
            units.append(
                {
                    "kind": "self_answer",
                    "anchor": int(event["sequence"]),
                    "internal_unit_id": internal_id,
                    "memory_expansion_ordinal": ordinal,
                    "covered_unit_ids": [internal_id],
                    "backing_event_ids": [event_id],
                    "covered_sequences": [event["sequence"]],
                    "payload": event,
                    "answer": answer,
                }
            )
        return units

    def _units_for_cut(self, cut_sequence: int) -> list[dict[str, Any]]:
        units: list[dict[str, Any]] = []
        eligible_summaries: list[dict[str, Any]] = []
        for summary in self._summaries.values():
            covered_sequences = summary.get("covered_sequences", [])
            if covered_sequences and max(covered_sequences) <= cut_sequence:
                eligible_summaries.append(summary)
                units.append(
                    {
                        "kind": "summary",
                        "anchor": int(summary["anchor_sequence"]),
                        "internal_unit_id": summary["summary_id"],
                        "memory_expansion_ordinal": 1,
                        "covered_unit_ids": list(
                            summary.get(
                                "covered_unit_ids",
                                summary.get("covered_event_ids", []),
                            )
                        ),
                        "backing_event_ids": list(
                            summary.get("covered_event_ids", [])
                        ),
                        "covered_event_ids": list(summary["covered_event_ids"]),
                        "covered_sequences": list(covered_sequences),
                        "payload": summary,
                    }
                )
        covered = {
            unit_id
            for summary in eligible_summaries
            for unit_id in summary.get(
                "covered_unit_ids",
                summary.get("covered_event_ids", []),
            )
        }
        for event in self._events:
            if event["sequence"] > cut_sequence:
                continue
            for unit in self._event_units(event):
                if unit["internal_unit_id"] not in covered:
                    units.append(unit)
        return sorted(
            units,
            key=lambda item: (
                item["anchor"],
                item.get("memory_expansion_ordinal", 1),
                0 if item["kind"] == "summary" else 1,
            ),
        )

    def _unit_text(self, unit: Mapping[str, Any]) -> str:
        if unit["kind"] == "summary":
            description, content = self._summary_description(unit["payload"])
            return f"{description} - {content}"
        if unit["kind"] == "self_answer":
            return self._self_answer_prompt_text(
                unit["payload"], unit.get("answer", {})
            )
        return self._event_prompt_text(unit["payload"])

    def _units_tokens(self, units: list[dict[str, Any]]) -> int:
        return sum(_count_tokens(self._unit_text(unit)) for unit in units)

    def _summary_payload(self, units: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "owner_agent_id": _json_copy(self.element_id, label="owner_agent_id"),
            "events": [
                {
                    "covered_unit_ids": list(unit["covered_unit_ids"]),
                    "covered_event_ids": list(unit["backing_event_ids"]),
                    "anchor_sequence": unit["anchor"],
                    "text": self._unit_text(unit),
                }
                for unit in units
            ],
        }

    def _register_summary(
        self,
        units: list[dict[str, Any]],
        semantic: Mapping[str, Any],
    ) -> bool:
        covered_unit_ids = [
            unit_id for unit in units for unit_id in unit["covered_unit_ids"]
        ]
        covered_ids = list(
            dict.fromkeys(
                event_id
                for unit in units
                for event_id in unit["backing_event_ids"]
            )
        )
        covered_sequences = [
            sequence for unit in units for sequence in unit["covered_sequences"]
        ]
        with self._lock:
            already_covered = self._covered_unit_ids()
            replaced_coverage = {
                unit_id
                for unit in units
                if unit["kind"] == "summary"
                for unit_id in unit["covered_unit_ids"]
            }
            conflicting_coverage = already_covered - replaced_coverage
            if any(
                unit_id in conflicting_coverage for unit_id in covered_unit_ids
            ):
                return False
            event_by_id = {
                event["memory_event_id"]: event for event in self._events
            }
            sources: list[Any] = []
            source_keys: set[str] = set()
            decision_points: list[Any] = []
            for event_id in covered_ids:
                event = event_by_id.get(event_id)
                if event is None:
                    return False
                source_id = event["source"].get("element_id")
                key = _identity_key(source_id)
                if key not in source_keys:
                    source_keys.add(key)
                    sources.append(source_id)
                decision_point = event["time"].get("decision_point")
                if decision_point is not None:
                    decision_points.append(decision_point)
            self._summary_sequence += 1
            summary_id = f"MS{self._summary_sequence}"
            self._summaries[summary_id] = {
                "summary_id": summary_id,
                "covered_unit_ids": covered_unit_ids,
                "covered_event_ids": covered_ids,
                "covered_sequences": sorted(covered_sequences),
                "anchor_sequence": min(covered_sequences),
                "time_range": {
                    "from_decision_point": decision_points[0] if decision_points else None,
                    "to_decision_point": decision_points[-1] if decision_points else None,
                },
                "sources": sources,
                "unresolved_items": list(semantic.get("unresolved_items", [])),
                "summary": _clean_text(semantic.get("summary")),
            }
            for unit in units:
                if unit["kind"] == "summary":
                    self._summaries.pop(unit["payload"]["summary_id"], None)
            return True

    @staticmethod
    def _empty_summary_content() -> dict[str, list[str]]:
        return {category: [] for category in SUMMARY_CATEGORIES}

    def _semantic_memory_unit(self, unit: Mapping[str, Any]) -> dict[str, str]:
        event = unit["payload"]
        if unit["kind"] == "self_answer":
            text = self._self_answer_prompt_text(event, unit.get("answer", {}))
        elif event["event_type"] in {"inbound_message", "outbound_delivery"}:
            # The same attributed presentation used for direct retrieval feeds
            # the summary worker, so compaction starts from speaker-attributed
            # content instead of a lossy "Agent N reported" paraphrase.
            text = self._event_prompt_text(event)
        else:
            _description, text = self._event_description(event)
        return {
            "event_type": str(event["event_type"]),
            "authority": str(event["authority"]),
            "text": _clean_text(text),
        }

    @staticmethod
    def _summary_point_units(point: Mapping[str, Any]) -> list[dict[str, str]]:
        event_types = {
            "messages_received": "historical_messages_received",
            "tasks_and_decisions": "historical_tasks_and_decisions",
            "delivery_outcomes": "historical_delivery_outcomes",
            "unresolved_items": "historical_unresolved_items",
        }
        units: list[dict[str, str]] = []
        content = point.get("summary_content", {})
        for category in SUMMARY_CATEGORIES:
            for text in content.get(category, []):
                units.append(
                    {
                        "event_type": event_types[category],
                        "authority": "memory_summary",
                        "text": _clean_text(text),
                    }
                )
        return units

    def _v2_summary_blocks(self) -> list[dict[str, Any]]:
        blocks = [
            summary
            for summary in self._summaries.values()
            if summary.get("schema_version") == SUMMARY_SCHEMA_VERSION
        ]
        return sorted(
            blocks,
            key=lambda item: (
                item.get("range", {}).get("from_decision_point", 0),
                item.get("range", {}).get("to_decision_point", 0),
            ),
        )

    def _has_legacy_summary_blocks(self) -> bool:
        return any(
            summary.get("schema_version") != SUMMARY_SCHEMA_VERSION
            for summary in self._summaries.values()
        )

    def legacy_summary_migration_status(self) -> dict[str, Any]:
        """Describe the explicit fail-closed policy for persisted flat blocks."""
        with self._lock:
            legacy_ids = sorted(
                summary_id
                for summary_id, summary in self._summaries.items()
                if summary.get("schema_version") != SUMMARY_SCHEMA_VERSION
            )
        return {
            "legacy_summary_ids": legacy_ids,
            "v2_compaction_enabled": not legacy_ids,
            "policy": "reject_and_require_explicit_replay_or_migration",
        }

    def _summary_payload_v2(self, start: int, end: int) -> dict[str, Any]:
        selected_blocks = [
            block
            for block in self._v2_summary_blocks()
            if start <= block["range"]["from_decision_point"]
            and block["range"]["to_decision_point"] <= end
        ]
        covered_unit_ids = {
            unit_id
            for block in selected_blocks
            for unit_id in block.get("covered_unit_ids", [])
        }
        block_points = {
            point["decision_point"]: point
            for block in selected_blocks
            for point in block.get("decision_points", [])
        }
        units_by_dp: dict[int, list[dict[str, str]]] = {
            dp: self._summary_point_units(block_points[dp]) if dp in block_points else []
            for dp in range(start, end + 1)
        }
        for event in self._events:
            dp = event.get("time", {}).get("decision_point")
            if not isinstance(dp, int) or isinstance(dp, bool) or not start <= dp <= end:
                continue
            for unit in self._event_units(event):
                if unit["internal_unit_id"] not in covered_unit_ids:
                    units_by_dp[dp].append(self._semantic_memory_unit(unit))
        return {
            "schema_version": SUMMARY_INPUT_SCHEMA_VERSION,
            "range": {
                "from_decision_point": start,
                "to_decision_point": end,
            },
            "decision_points": [
                {
                    "decision_point": dp,
                    "final_ABM_snapshot": _json_copy(
                        self._final_abm_snapshots.get(dp),
                        label=f"DP{dp} final ABM snapshot",
                    ),
                    "memory_units": units_by_dp[dp],
                }
                for dp in range(start, end + 1)
            ],
        }

    @staticmethod
    def _summary_semantic_tokens(payload: Mapping[str, Any]) -> int:
        return sum(
            _count_tokens(unit.get("text", ""))
            for point in payload.get("decision_points", [])
            for unit in point.get("memory_units", [])
        )

    @staticmethod
    def _summary_output_tokens(semantic: Mapping[str, Any]) -> int:
        return sum(
            _count_tokens(text)
            for point in semantic.get("decision_points", [])
            for category in SUMMARY_CATEGORIES
            for text in point.get("summary_content", {}).get(category, [])
        )

    def _semantic_tokens_at_cut(self, cut_sequence: int) -> int:
        return self._units_tokens(self._units_for_cut(cut_sequence))

    def _select_summary_range(self, finalized_dp: int) -> tuple[int, int] | None:
        blocks = self._v2_summary_blocks()
        covered_dps = {
            dp
            for block in blocks
            for dp in range(
                block["range"]["from_decision_point"],
                block["range"]["to_decision_point"] + 1,
            )
        }
        uncovered = [dp for dp in range(1, finalized_dp + 1) if dp not in covered_dps]
        if uncovered:
            start = uncovered[0]
            end = start
            target = max(1, self.token_limit // 2)
            while end < finalized_dp:
                payload = self._summary_payload_v2(start, end)
                if self._summary_semantic_tokens(payload) >= target:
                    break
                if end + 1 in covered_dps:
                    break
                end += 1
            return start, end
        if len(blocks) >= 2:
            first, second = blocks[0], blocks[1]
            if first["range"]["to_decision_point"] + 1 == second["range"]["from_decision_point"]:
                return (
                    first["range"]["from_decision_point"],
                    second["range"]["to_decision_point"],
                )
        return None

    def _register_summary_v2(
        self,
        payload: Mapping[str, Any],
        semantic: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        selected_range = payload["range"]
        start = selected_range["from_decision_point"]
        end = selected_range["to_decision_point"]
        replacement_blocks = [
            block
            for block in self._v2_summary_blocks()
            if start <= block["range"]["from_decision_point"]
            and block["range"]["to_decision_point"] <= end
        ]
        overlapping = [
            block
            for block in self._v2_summary_blocks()
            if not (
                block["range"]["to_decision_point"] < start
                or block["range"]["from_decision_point"] > end
            )
        ]
        if {block["summary_id"] for block in overlapping} != {
            block["summary_id"] for block in replacement_blocks
        }:
            return None
        covered_unit_ids: list[str] = []
        covered_event_ids: list[str] = []
        covered_sequences: list[int] = []
        for block in replacement_blocks:
            covered_unit_ids.extend(block.get("covered_unit_ids", []))
            covered_event_ids.extend(block.get("covered_event_ids", []))
            covered_sequences.extend(block.get("covered_sequences", []))
        already_covered = {
            unit_id
            for block in self._v2_summary_blocks()
            if block not in replacement_blocks
            for unit_id in block.get("covered_unit_ids", [])
        }
        for event in self._events:
            dp = event.get("time", {}).get("decision_point")
            if not isinstance(dp, int) or isinstance(dp, bool) or not start <= dp <= end:
                continue
            for unit in self._event_units(event):
                if unit["internal_unit_id"] in already_covered:
                    return None
                covered_unit_ids.extend(unit["covered_unit_ids"])
                covered_event_ids.extend(unit["backing_event_ids"])
                covered_sequences.extend(unit["covered_sequences"])
        covered_unit_ids = list(dict.fromkeys(covered_unit_ids))
        covered_event_ids = list(dict.fromkeys(covered_event_ids))
        covered_sequences = sorted(set(covered_sequences))
        if not covered_sequences:
            anchor_sequence = self._sequence + 1
        else:
            anchor_sequence = min(covered_sequences)
        candidate = {
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "range": _json_copy(selected_range, label="summary range"),
            "covered_unit_ids": covered_unit_ids,
            "covered_event_ids": covered_event_ids,
            "covered_sequences": covered_sequences,
            "anchor_sequence": anchor_sequence,
            "decision_points": _json_copy(
                semantic["decision_points"],
                label="summary decision points",
            ),
        }
        with self._lock:
            self._summary_sequence += 1
            summary_id = f"MS{self._summary_sequence}"
            candidate["summary_id"] = summary_id
            next_summaries = dict(self._summaries)
            for block in replacement_blocks:
                next_summaries.pop(block["summary_id"], None)
            next_summaries[summary_id] = candidate
            ordered = sorted(
                (
                    item["range"]["from_decision_point"],
                    item["range"]["to_decision_point"],
                )
                for item in next_summaries.values()
                if item.get("schema_version") == SUMMARY_SCHEMA_VERSION
            )
            if any(previous[1] >= current[0] for previous, current in zip(ordered, ordered[1:])):
                self._summary_sequence -= 1
                return None
            self._summaries = next_summaries
        return _json_copy(candidate, label="registered summary block")

    def _compact_completed_decision_points(self, finalized_dp: int) -> dict[str, Any]:
        with self._lock:
            cut = self._sequence
            required = self._semantic_tokens_at_cut(cut) > self.token_limit
        report = {
            "summary_required": required,
            "summary_attempted": False,
            "summary_registered": False,
            "summary_ranges": [],
            "degraded": False,
            "degraded_reason": None,
        }
        if not required:
            return report
        if self._has_legacy_summary_blocks():
            report.update(
                degraded=True,
                degraded_reason="legacy_summary_blocks_require_explicit_migration",
            )
            return report
        if not self.summarize:
            report.update(degraded=True, degraded_reason="summarization_disabled")
            return report
        if not callable(self.summarizer):
            report.update(degraded=True, degraded_reason="summary_agent_unavailable")
            return report
        for _ in range(64):
            if self._semantic_tokens_at_cut(cut) <= self.token_limit:
                break
            selected = self._select_summary_range(finalized_dp)
            if selected is None:
                report.update(
                    degraded=True,
                    degraded_reason="summary_cannot_reduce_further",
                )
                break
            start, end = selected
            payload = self._summary_payload_v2(start, end)
            before = self._summary_semantic_tokens(payload)
            report["summary_attempted"] = True
            self._summary_batches_triggered += 1
            def check_reduction(candidate: Mapping[str, Any]) -> None:
                semantic = candidate.get("memory_summary")
                if not isinstance(semantic, Mapping):
                    raise AgentMemoryError("Summary Agent omitted memory_summary")
                if self._summary_output_tokens(semantic) >= before:
                    raise AgentMemoryError("summary_did_not_reduce_context")

            try:
                # Inside the Summary Agent's stage, a non-reducing response is
                # retried; accepted there, it would replay unchanged on Continue.
                if isinstance(self.summarizer, Agent_summary):
                    raw = self.summarizer(payload, check_reduction)
                else:
                    raw = self.summarizer(payload)
                normalized = Agent_summary._normalize(raw, payload)
                check_reduction(normalized)
                semantic = normalized["memory_summary"]
                registered = self._register_summary_v2(payload, semantic)
                if registered is None:
                    raise AgentMemoryError("summary_registration_conflict")
                report["summary_registered"] = True
                report["summary_ranges"].append(dict(payload["range"]))
                self.last_summary_error = None
            except Exception as exc:
                self.last_summary_error = (
                    " ".join(str(exc).split()) or type(exc).__name__
                )[:2000]
                report.update(
                    degraded=True,
                    degraded_reason="summary_failed",
                )
                break
        return report

    def finalize_decision_point(
        self,
        *,
        decision_point: int,
        final_abm_snapshot: Any,
    ) -> dict[str, Any]:
        if (
            isinstance(decision_point, bool)
            or not isinstance(decision_point, int)
            or decision_point < 1
        ):
            raise ValueError("decision_point must be a positive integer")
        snapshot = validate_abm_prompt_snapshot(final_abm_snapshot)
        with self._lock:
            prior = self._finalization_results.get(decision_point)
            if prior is not None:
                replay = _json_copy(prior, label="finalization result")
                replay["already_finalized"] = True
                return replay
            if decision_point <= self._finalized_decision_point:
                raise AgentMemoryValidationError(
                    "decision-point finalization must be monotonic"
                )
            if not self.strict_finalization_policy:
                # Legacy policy: the watermark advances before compaction and
                # a degraded outcome is cached. Preserved for non-resumable
                # runs and the existing regression baseline.
                self._final_abm_snapshots[decision_point] = snapshot
                self._finalized_decision_point = decision_point
        if not self.strict_finalization_policy:
            compaction = self._compact_completed_decision_points(decision_point)
            result = {
                "decision_point": decision_point,
                "already_finalized": False,
                "final_ABM_snapshot_available": snapshot is not None,
                **compaction,
            }
            with self._lock:
                self._finalization_results[decision_point] = _json_copy(
                    result,
                    label="finalization result",
                )
            return _json_copy(result, label="finalization result")

        # Strict policy (resumable runs): compaction must succeed before the
        # completed-DP watermark moves. A provider suspension inside the
        # summarizer propagates (BaseException) and nothing is cached, so
        # Continue re-runs exactly this finalization.
        with self._lock:
            # The summary input includes the actual final snapshot even while
            # the completed-DP watermark is still pending.
            self._final_abm_snapshots[decision_point] = snapshot
        compaction = self._compact_completed_decision_points(decision_point)
        if compaction.get("degraded"):
            reason = str(compaction.get("degraded_reason") or "summary_failed")
            self.last_summary_error = (
                self.last_summary_error
                or f"strict_summary_degraded: {reason}"
            )
            raise AgentMemoryStrictFinalizationError(
                reason,
                {
                    "decision_point": decision_point,
                    "last_summary_error": self.last_summary_error,
                },
            )
        with self._lock:
            self._final_abm_snapshots[decision_point] = snapshot
            self._finalized_decision_point = decision_point
        result = {
            "decision_point": decision_point,
            "already_finalized": False,
            "final_ABM_snapshot_available": snapshot is not None,
            **compaction,
        }
        with self._lock:
            self._finalization_results[decision_point] = _json_copy(
                result,
                label="finalization result",
            )
        return _json_copy(result, label="finalization result")

    def _compact_for_cut(
        self,
        cut_sequence: int,
        *,
        protected_decision_point: int | None = None,
    ) -> str | None:
        with self._lock:
            initial_units = self._units_for_cut(cut_sequence)
        if self._units_tokens(initial_units) <= self.token_limit or len(initial_units) <= 1:
            return None
        if not self.summarize:
            return "summarization_disabled"
        if not callable(self.summarizer):
            return "summary_agent_unavailable"
        for _ in range(64):
            with self._lock:
                units = self._units_for_cut(cut_sequence)
            if self._units_tokens(units) <= self.token_limit or len(units) <= 1:
                return None
            candidates = [
                unit
                for unit in units[:-1]
                if not (
                    unit["kind"] == "self_answer"
                    and protected_decision_point is not None
                    and unit["payload"].get("time", {}).get("decision_point")
                    == protected_decision_point
                )
            ]
            if not candidates:
                return None
            target = max(1, self.token_limit // 2)
            batch: list[dict[str, Any]] = []
            token_count = 0
            for unit in candidates:
                batch.append(unit)
                token_count += _count_tokens(self._unit_text(unit))
                if token_count >= target and len(batch) >= 2:
                    break
            if not batch:
                return "no_summary_candidates"
            if len(batch) == 1 and batch[0]["kind"] == "summary":
                return "summary_cannot_reduce_further"
            try:
                with self._lock:
                    self._summary_batches_triggered += 1
                raw = self.summarizer(self._summary_payload(batch))
                if not isinstance(raw, Mapping):
                    raise AgentMemoryError("Summary Agent returned a non-dictionary")
                semantic = raw.get("memory_summary")
                if not isinstance(semantic, Mapping):
                    raise AgentMemoryError("Summary Agent omitted memory_summary")
                summary_text = _clean_text(semantic.get("summary"))
                unresolved = semantic.get("unresolved_items")
                if not summary_text or not isinstance(unresolved, list):
                    raise AgentMemoryError("Summary Agent returned invalid summary fields")
                normalized_unresolved: list[str] = []
                unresolved_seen: set[str] = set()
                for item in unresolved:
                    cleaned_item = _clean_text(item) if isinstance(item, str) else ""
                    key = cleaned_item.casefold()
                    if not cleaned_item or key in unresolved_seen:
                        raise AgentMemoryError(
                            "Summary Agent returned invalid unresolved items"
                        )
                    unresolved_seen.add(key)
                    normalized_unresolved.append(cleaned_item)
                unresolved = normalized_unresolved
                before = self._units_tokens(batch)
                provisional = {
                    "summary": summary_text,
                    "unresolved_items": unresolved,
                }
                provisional_content = summary_text
                if unresolved:
                    provisional_content += " Unresolved: " + "; ".join(
                        str(item) for item in unresolved
                    )
                after = _count_tokens(
                    "Historical summary - " + provisional_content
                )
                if after >= before:
                    return "summary_did_not_reduce_context"
                if not self._register_summary(batch, provisional):
                    continue
                self.last_summary_error = None
            except Exception as exc:
                self.last_summary_error = (" ".join(str(exc).split()) or type(exc).__name__)[:2000]
                return "summary_failed"
        return "summary_iteration_limit"

    def _bounded_units(
        self, units: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[str], bool]:
        if self._units_tokens(units) <= self.token_limit:
            return units, [], True
        selected_reversed: list[dict[str, Any]] = []
        tokens = 0
        for unit in reversed(units):
            unit_tokens = _count_tokens(self._unit_text(unit))
            if unit_tokens > self.token_limit:
                continue
            if not selected_reversed:
                selected_reversed.append(unit)
                tokens += unit_tokens
                continue
            if tokens + unit_tokens <= self.token_limit:
                selected_reversed.append(unit)
                tokens += unit_tokens
            else:
                break
        selected = list(reversed(selected_reversed))
        selected_ids = {
            unit_id for unit in selected for unit_id in unit["covered_unit_ids"]
        }
        omitted = [
            unit_id
            for unit in units
            for unit_id in unit["covered_unit_ids"]
            if unit_id not in selected_ids
        ]
        return selected, omitted, True

    def _reasoning_projection(
        self,
        *,
        active_decision_point: Any,
        entries: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if (
            isinstance(active_decision_point, bool)
            or not isinstance(active_decision_point, int)
        ):
            return {
                "previous_decision_points": [],
                "additional_context": [],
                "current_prior_memory_entries": [],
            }

        selected_summary_ids = {
            entry.get("summary_id")
            for entry in entries
            if entry.get("event_type") == "historical_summary"
        }
        detailed = [
            entry
            for entry in entries
            if entry.get("event_type") != "historical_summary"
        ]
        previous_by_dp: dict[int, list[tuple[tuple[int, int], dict[str, Any]]]] = {}
        additional: list[tuple[tuple[int, int], dict[str, Any]]] = []
        current_prior: list[tuple[tuple[int, int], dict[str, Any]]] = []

        def four_fields(entry: Mapping[str, Any]) -> dict[str, Any]:
            prompt_text = re.sub(
                r"^\[M[1-9][0-9]*\]\s*",
                "",
                str(entry.get("prompt_text", "")),
            )
            return {
                "memory_id": "",
                "event_type": entry.get("event_type"),
                "authority": entry.get("authority"),
                "prompt_text": prompt_text,
            }

        for entry in detailed:
            order = (
                int(entry.get("sequence", 0)),
                int(entry.get("memory_expansion_ordinal", 1)),
            )
            projected = four_fields(entry)
            dp = entry.get("decision_point")
            if dp is None or (
                isinstance(dp, int) and not isinstance(dp, bool) and dp < 1
            ):
                additional.append((order, projected))
            elif dp == active_decision_point:
                current_prior.append((order, projected))
            elif isinstance(dp, int) and not isinstance(dp, bool) and dp < active_decision_point:
                previous_by_dp.setdefault(dp, []).append((order, projected))

        summary_points: dict[int, tuple[int, dict[str, Any], Any]] = {}
        for block in self._v2_summary_blocks():
            if block["summary_id"] not in selected_summary_ids and block.get(
                "covered_sequences"
            ):
                continue
            for point in block.get("decision_points", []):
                dp = point.get("decision_point")
                if not isinstance(dp, int) or dp >= active_decision_point:
                    continue
                content = point.get("summary_content", {})
                labels = {
                    "messages_received": "Messages received",
                    "tasks_and_decisions": "Tasks and decisions",
                    "delivery_outcomes": "Delivery outcomes",
                    "unresolved_items": "Unresolved items",
                }
                sections = [
                    f"{labels[category]}: " + "; ".join(content.get(category, []))
                    for category in SUMMARY_CATEGORIES
                    if content.get(category)
                ]
                summary_entry = None
                if sections:
                    summary_entry = {
                        "memory_id": "",
                        "event_type": "historical_summary",
                        "authority": "memory_summary",
                        "prompt_text": f"DP{dp} summary - " + " ".join(sections),
                    }
                summary_points[dp] = (
                    int(block.get("anchor_sequence", 0)),
                    summary_entry,
                    point.get("final_ABM_snapshot"),
                )

        known_previous_dps = {
            dp
            for dp in self._final_abm_snapshots
            if dp < active_decision_point
        } | set(previous_by_dp) | set(summary_points)
        previous_records: list[dict[str, Any]] = []
        ordered_reasoning_entries: list[dict[str, Any]] = []
        for dp in sorted(known_previous_dps):
            if dp in summary_points:
                _anchor, summary_entry, archived_snapshot = summary_points[dp]
                group_entries = [] if summary_entry is None else [summary_entry]
                snapshot = archived_snapshot
            else:
                group_entries = [
                    item
                    for _order, item in sorted(previous_by_dp.get(dp, []))
                ]
                snapshot = self._final_abm_snapshots.get(dp)
            previous_records.append(
                {
                    "decision_point": dp,
                    "final_ABM_snapshot": _json_copy(
                        snapshot,
                        label=f"DP{dp} final ABM snapshot",
                    ),
                    "memory_entries": group_entries,
                }
            )
            ordered_reasoning_entries.extend(group_entries)

        additional_entries = [item for _order, item in sorted(additional)]
        current_entries = [item for _order, item in sorted(current_prior)]
        ordered_reasoning_entries.extend(additional_entries)
        ordered_reasoning_entries.extend(current_entries)
        for index, entry in enumerate(ordered_reasoning_entries, start=1):
            memory_id = f"M{index}"
            entry["memory_id"] = memory_id
            entry["prompt_text"] = f"[{memory_id}] {entry['prompt_text']}"
        return {
            "previous_decision_points": previous_records,
            "additional_context": additional_entries,
            "current_prior_memory_entries": current_entries,
        }

    def freeze_view(
        self,
        decision_point: Any = None,
        tick: Any = None,
        *,
        through_sequence: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if through_sequence is None:
                cut_sequence = self._sequence
            else:
                if (
                    isinstance(through_sequence, bool)
                    or not isinstance(through_sequence, int)
                    or through_sequence < 0
                    or through_sequence > self._sequence
                ):
                    raise ValueError("through_sequence is outside the Memory journal")
                cut_sequence = through_sequence
            cut_event_id = f"ME{cut_sequence}" if cut_sequence > 0 else None
        # Read projections are deliberately side-effect free. Summary calls and
        # block registration occur only in finalize_decision_point().
        degraded_reason = None
        with self._lock:
            summary_batches = 0
            units = self._units_for_cut(cut_sequence)
            summaries_count = len(
                [unit for unit in units if unit["kind"] == "summary"]
            )
            memory_count = len(
                [event for event in self._events if event["sequence"] <= cut_sequence]
            )
        selected, omitted_ids, limit_respected = self._bounded_units(units)
        legacy_migration = self.legacy_summary_migration_status()
        if legacy_migration["legacy_summary_ids"]:
            degraded_reason = "legacy_summary_blocks_require_explicit_migration"
        degraded = bool(omitted_ids or degraded_reason or not limit_respected)
        entries: list[dict[str, Any]] = []
        backing_records: dict[str, dict[str, Any]] = {}
        for index, unit in enumerate(selected, start=1):
            memory_id = f"M{index}"
            if unit["kind"] == "summary":
                description, content_text = self._summary_description(unit["payload"])
                summary = unit["payload"]
                entry: dict[str, Any] = {
                    "memory_id": memory_id,
                    "summary_id": summary["summary_id"],
                    "sequence": unit["anchor"],
                    "memory_expansion_ordinal": 1,
                    "event_type": "historical_summary",
                    "direction": "internal",
                    "authority": "memory_summary",
                    "source_agent_id": self.element_id,
                    "reflection_text": content_text,
                }
                backing_records[f"summary::{summary['summary_id']}"] = {
                    "summary_id": summary["summary_id"],
                    "sequence": unit["anchor"],
                    "event_type": "historical_summary",
                    "direction": "internal",
                    "authority": "memory_summary",
                    "source_agent_id": self.element_id,
                    "decision_point": summary.get(
                        "range", summary.get("time_range", {})
                    ).get(
                        "to_decision_point"
                    ),
                    "tick": None,
                    "status": "summarized",
                }
                event_by_id = {
                    event["memory_event_id"]: event for event in self._events
                }
                for event_id in unit.get("backing_event_ids", []):
                    event = event_by_id.get(event_id)
                    if event is None:
                        continue
                    backing_records[event_id] = {
                        "memory_event_id": event_id,
                        "sequence": event["sequence"],
                        "event_type": event["event_type"],
                        "direction": event["direction"],
                        "authority": event["authority"],
                        "source_agent_id": event["source"]["element_id"],
                        "decision_context_id": event.get("correlation", {}).get(
                            "decision_context_id"
                        )
                        or "",
                        "decision_point": event["time"].get("decision_point"),
                        "tick": event["time"].get("tick"),
                        "status": event["status"]["state"],
                        "covered_by_summary_id": summary["summary_id"],
                    }
            elif unit["kind"] == "self_answer":
                event = unit["payload"]
                answer = unit["answer"]
                outcome = answer["answer"]
                description = (
                    "Prior self-decision "
                    + self._time_label(event["time"])
                )
                content_text = (
                    f"Task: {_clean_text(answer.get('assignment'))} "
                    f"Decision: {_clean_text(outcome['raw'])}"
                )
                source_context = _clean_text(
                    event.get("correlation", {}).get("decision_context_id")
                )
                task_id = _clean_text(answer.get("task_id"))
                entry = {
                    "memory_id": memory_id,
                    "memory_event_id": event["memory_event_id"],
                    "sequence": event["sequence"],
                    "memory_expansion_ordinal": unit[
                        "memory_expansion_ordinal"
                    ],
                    "event_type": "self_decision",
                    "direction": event["direction"],
                    "authority": event["authority"],
                    "source_agent_id": event["source"]["element_id"],
                    "source_decision_context_id": source_context,
                    "source_answer_unit_id": f"{source_context}::{task_id}",
                    "source_task_id": task_id,
                    "source_answer_slot_id": answer["answer_slot_id"],
                    "source_answer_key": outcome["key"],
                    "decision_point": event["time"].get("decision_point"),
                    "tick": event["time"].get("tick"),
                    "status": event["status"]["state"],
                    "reflection_text": content_text,
                }
            else:
                event = unit["payload"]
                description, content_text = self._event_description(event)
                entry = {
                    "memory_id": memory_id,
                    "memory_event_id": event["memory_event_id"],
                    "sequence": event["sequence"],
                    "memory_expansion_ordinal": 1,
                    "event_type": event["event_type"],
                    "direction": event["direction"],
                    "authority": event["authority"],
                    "source_agent_id": event["source"]["element_id"],
                    "decision_point": event["time"].get("decision_point"),
                    "tick": event["time"].get("tick"),
                    "status": event["status"]["state"],
                    "reflection_text": content_text,
                }
            # Prompt and Reflection renderings are deliberately separate: the
            # attributed prompt body feeds model-facing Memory, while
            # description/content_text keep the existing Reflection projection.
            if unit["kind"] == "summary":
                prompt_body = f"{description} - {content_text}"
            elif unit["kind"] == "self_answer":
                prompt_body = self._self_answer_prompt_text(event, answer)
            else:
                prompt_body = self._event_prompt_text(event)
            entry["prompt_text"] = f"[{memory_id}] {prompt_body}"
            entries.append(entry)
            if unit["kind"] != "summary":
                event = unit["payload"]
                event_id = event["memory_event_id"]
                backing_records[event_id] = {
                    "memory_event_id": event_id,
                    "sequence": event["sequence"],
                    "event_type": event["event_type"],
                    "direction": event["direction"],
                    "authority": event["authority"],
                    "source_agent_id": event["source"]["element_id"],
                    "decision_context_id": event.get("correlation", {}).get(
                        "decision_context_id"
                    )
                    or "",
                    "decision_point": event["time"].get("decision_point"),
                    "tick": event["time"].get("tick"),
                    "status": event["status"]["state"],
                }
        memory_events = list(backing_records.values())
        reasoning_projection = self._reasoning_projection(
            active_decision_point=decision_point,
            entries=entries,
        )
        return _json_copy(
            {
                "schema_version": MEMORY_VIEW_SCHEMA_VERSION,
                "owner_agent_id": self.element_id,
                "decision_point": decision_point,
                "tick": tick,
                "cut": {
                    "through_event_id": cut_event_id,
                    "through_sequence": cut_sequence,
                },
                "entries": entries,
                "memory_events": memory_events,
                "memory_count": memory_count,
                "summaries_count": summaries_count,
                "summary_batches": summary_batches,
                "omitted_unit_ids": omitted_ids,
                "omitted_event_ids": list(
                    dict.fromkeys(
                        unit_id.split("::answer::", 1)[0]
                        for unit_id in omitted_ids
                        if unit_id.startswith("ME")
                    )
                ),
                "degraded": degraded,
                "degraded_reason": (
                    degraded_reason
                    or ("token_budget_omission" if omitted_ids else None)
                    or ("newest_event_exceeds_token_budget" if not limit_respected else None)
                ),
                "limit_respected": limit_respected,
                "summary_migration": legacy_migration,
                **reasoning_projection,
            },
            label="Memory view",
        )

    def freeze_recent_decision_points(
        self,
        *,
        decision_point: int,
        through_sequence: int,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Project completed self-decisions from recent numeric DPs.

        The projection reads the canonical journal at the same cut used by the
        decision context. It is routing context for the Task Planner, not an
        evidence catalogue and not a replacement for typed Memory.
        """
        if (
            isinstance(decision_point, bool)
            or not isinstance(decision_point, int)
            or decision_point < 1
        ):
            raise TypeError("decision_point must be a positive integer")
        if (
            isinstance(through_sequence, bool)
            or not isinstance(through_sequence, int)
            or through_sequence < 0
        ):
            raise TypeError("through_sequence must be a non-negative integer")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise TypeError("limit must be a positive integer")
        earliest_dp = max(1, decision_point - limit)

        with self._lock:
            if through_sequence > self._sequence:
                raise ValueError("through_sequence is outside the Memory journal")
            matching = [
                _json_copy(event, label="recent self-decision")
                for event in self._events
                if event["sequence"] <= through_sequence
                and event["event_type"] == "self_decision"
                and event.get("status", {}).get("state") == "completed"
                and isinstance(
                    event.get("time", {}).get("decision_point"), int
                )
                and not isinstance(
                    event.get("time", {}).get("decision_point"), bool
                )
                and earliest_dp
                <= event.get("time", {}).get("decision_point")
                < decision_point
            ]

        records_by_dp: dict[int, list[dict[str, Any]]] = {}
        for event in sorted(matching, key=lambda item: item["sequence"]):
            event_dp = event["time"]["decision_point"]
            answers = event.get("content", {}).get("items", [])
            planner_answers = [
                {
                    "task_id": answer["task_id"],
                    "kind": answer["kind"],
                    "title": answer["title"],
                    "assignment": answer["assignment"],
                    "answer": answer["answer"]["raw"],
                }
                for answer in answers
            ]
            records_by_dp.setdefault(event_dp, []).append(
                {
                    "tick": event.get("time", {}).get("tick"),
                    "answers": planner_answers,
                }
            )
        return _json_copy(
            [
                {
                    "decision_point": projected_dp,
                    "records": records_by_dp[projected_dp],
                }
                for projected_dp in sorted(records_by_dp)
            ],
            label="recent decision points",
        )

    def retrieve_memory(self, through_sequence: int | None = None) -> dict[str, Any]:
        view = self.freeze_view(through_sequence=through_sequence)
        return {
            "profile": _json_copy(self.profile, label="profile"),
            "memory_count": view["memory_count"],
            "summaries_count": view["summaries_count"],
            "retrieved": _json_copy(view["entries"], label="retrieved Memory"),
            "memory_cut": _json_copy(view["cut"], label="Memory cut"),
            "memory_meta": {
                "omitted_unit_ids": list(view["omitted_unit_ids"]),
                "omitted_event_ids": list(view["omitted_event_ids"]),
                "degraded": bool(view["degraded"]),
                "degraded_reason": view["degraded_reason"],
                "limit_respected": bool(view["limit_respected"]),
                "summary_batches": int(view["summary_batches"]),
                "summary_migration": _json_copy(
                    view["summary_migration"], label="summary migration"
                ),
            },
        }

    def memory_summarization(self) -> dict[str, Any]:
        """Compatibility diagnostic; compaction requires DP finalization."""
        with self._lock:
            total = len(self._summaries)
        return {
            "summaries_created": 0,
            "summaries_total": total,
            "degraded_reason": "decision_point_finalization_required",
            "last_error": self.last_summary_error,
        }


__all__ = [
    "Memory",
    "AgentMemoryError",
    "AgentMemoryValidationError",
    "MEMORY_EVENT_SCHEMA_VERSION",
    "MEMORY_VIEW_SCHEMA_VERSION",
    "validate_reasoning_memory_context",
    "reasoning_memory_entries",
]
