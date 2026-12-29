"""Task-level evidence-grounded responses for the simulation Agent runtime."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from simulation_engine.shared.json_repair import repair_json_object
from simulation_engine.shared.response_repair import RepairPolicy, Shape, names
from simulation_engine.runtime.prompt_snapshot_projection import (
    validate_abm_prompt_snapshot,
    validate_network_prompt_snapshot,
)
from simulation_engine.sub_agents import agent_responder_contract as arc
from simulation_engine.sub_agents.agent_memory import (
    project_answer_ledger_for_prompt,
    project_memory_context_for_prompt,
    reasoning_memory_entries,
    validate_reasoning_memory_context,
)
from simulation_engine.contracts.reflection_v2_contract import (
    evidence_alias_pattern,
)
from simulation_engine.sub_agents.agent_task_planner import (
    validate_public_planner_task,
)


DEFAULT_RETRY_COUNT = 3
EVIDENCE_ID_PATTERN = evidence_alias_pattern()
PROFILE_FIELD_ROLES = {"direct_candidate", "context"}
REASONING_STAGES = {"framing", "narrowing", "decision"}

_PRIVATE_CONTEXT_KEYS = {
    "api_key",
    "candidate_pathways",
    "credentials",
    "embedding",
    "embeddings",
    "evidence",
    "evidence_chain",
    "hits",
    "index_key",
    "llm_input",
    "mechanism",
    "password",
    "pathway",
    "pathway_package",
    "pathways",
    "raw_response",
    "reasoning",
    "reasoning_steps",
    "retrieval",
    "retrieved_pathways",
    "secret",
    "token",
}

class AgentResponderError(RuntimeError):
    """Raised when the Responder cannot produce a complete valid response."""


class AgentResponderContractError(ValueError):
    """Raised when the external Responder prompt contract is unusable."""


class AgentResponderValidationError(ValueError):
    """Raised when Responder input or output violates its contract."""


def _json_copy(value: Any, *, label: str) -> Any:
    """Return a detached canonical JSON-compatible copy."""
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be JSON-compatible") from exc


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _redact_sensitive_text(value: str) -> str:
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


def _is_private_context_key(key: str) -> bool:
    normalized = key.casefold().replace("-", "_").strip()
    if normalized in _PRIVATE_CONTEXT_KEYS:
        return True
    sensitive_markers = ("api_key", "credential", "password", "secret")
    if any(marker in normalized for marker in sensitive_markers):
        return True
    return normalized.endswith("_token") or normalized.endswith("token")


def normalize_surroundings(
    abm_snapshot: Any,
    network_snapshot: Any,
) -> list[dict[str, Any]]:
    """Build semantic SURR records from clean prompt-facing snapshots."""
    normalized: list[dict[str, Any]] = []

    def append_record(
        *,
        source: str,
        path: str,
        value: Mapping[str, Any],
        description: str,
    ) -> None:
        surrounding_id = f"SURR{len(normalized) + 1}"
        detached = _json_copy(value, label=f"{source} snapshot value at {path}")
        normalized.append(
            {
                "surrounding_id": surrounding_id,
                "source": source,
                "path": path,
                "value": detached,
                "prompt_text": f"[{surrounding_id}] {description}",
            }
        )

    def describe_attributes(attributes: Mapping[str, Any]) -> str:
        parts: list[str] = []
        for key, value in attributes.items():
            if key == "narrative":
                if str(value).strip():
                    parts.append(str(value).strip())
                continue
            rendered = json.dumps(value, ensure_ascii=False, sort_keys=True)
            if isinstance(value, str):
                rendered = value
            parts.append(f"{key} is {rendered}")
        return "; ".join(parts)

    clean_abm = validate_abm_prompt_snapshot(
        _json_copy(abm_snapshot, label="ABM_snapshot")
    )
    if clean_abm is not None:
        scope = clean_abm["access_scope"]
        if scope in {"personal", "personal_adjacent"}:
            current = clean_abm["current_subgrid"]
            append_record(
                source="ABM",
                path=f"ABM.current_subgrid[{current['subgrid_id']}]",
                value=current,
                description=(
                    f"Current subgrid {current['subgrid_id']}: "
                    f"{describe_attributes(current['attributes'])}."
                ),
            )
        if scope == "personal_adjacent":
            abm_records = clean_abm["adjacent_subgrids"]
            path_label = "adjacent_subgrid"
        elif scope == "full":
            abm_records = clean_abm["subgrids"]
            path_label = "subgrid"
        else:
            abm_records = []
            path_label = "subgrid"
        for record in abm_records:
            append_record(
                source="ABM",
                path=f"ABM.{path_label}[{record['subgrid_id']}]",
                value=record,
                description=(
                    f"{'Adjacent ' if path_label == 'adjacent_subgrid' else ''}"
                    f"subgrid {record['subgrid_id']}: "
                    f"{describe_attributes(record['attributes'])}."
                ),
            )

    if network_snapshot is not None:
        clean_network = validate_network_prompt_snapshot(
            _json_copy(network_snapshot, label="network_snapshot")
        )
        for record in clean_network["connected_elements"]:
            encoded_id = str(record["id"])
            append_record(
                source="network",
                path=f"network.connected_element[{encoded_id}]",
                value=record,
                description=(
                    f"Outgoing connected element {record['id']}: "
                    f"{describe_attributes(record['attributes'])}."
                ),
            )
    return normalized


def _normalize_answer_ledger(value: Any, current_task_id: str) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise TypeError("variables.answer_ledger must be a list")
    current_number = int(current_task_id[1:])
    normalized: list[dict[str, Any]] = []
    prior_number = 0
    for index, raw in enumerate(value, start=1):
        if not isinstance(raw, Mapping):
            raise AgentResponderValidationError(
                f"answer_ledger item {index} must be a dictionary"
            )
        if set(raw) != {
            "ledger_id",
            "source_answer_unit_id",
            "source_task_id",
            "source_answer_slot_id",
            "answer_key",
            "answer_raw",
            "authority",
        }:
            raise AgentResponderValidationError(
                f"answer_ledger item {index} must use the v2 L schema"
            )
        ledger_id = _clean_text(raw.get("ledger_id"))
        if ledger_id != f"L{index}":
            raise AgentResponderValidationError(
                "answer_ledger ledger_id values must be sequential L1..LN"
            )
        task_id = _clean_text(raw.get("source_task_id"))
        if not re.fullmatch(r"T[1-9][0-9]*", task_id):
            raise AgentResponderValidationError(
                f"answer_ledger item {index} has an invalid task_id"
            )
        task_number = int(task_id[1:])
        if task_number <= prior_number or task_number >= current_number:
            raise AgentResponderValidationError(
                "answer_ledger must contain ordered tasks earlier than current_task"
            )
        item = {
            "ledger_id": ledger_id,
            "source_answer_unit_id": _clean_text(
                raw.get("source_answer_unit_id")
            ),
            "source_task_id": task_id,
            "source_answer_slot_id": _clean_text(
                raw.get("source_answer_slot_id")
            ),
            "answer_key": _clean_text(raw.get("answer_key")),
            "answer_raw": _clean_text(raw.get("answer_raw")),
            "authority": _clean_text(raw.get("authority")),
        }
        if not all(item.values()) or item["authority"] != "answer_ledger":
            raise AgentResponderValidationError(
                f"answer_ledger item {index} is incomplete"
            )
        normalized.append(item)
        prior_number = task_number
    return normalized


def _normalize_indexed_catalogue(
    value: Any,
    *,
    prefix: str,
    id_key: str,
    label: str,
) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise TypeError(f"variables.{label} must be a list")
    detached = _json_copy(value, label=label)
    allowed = (
        {"memory_id", "event_type", "authority", "prompt_text"}
        if prefix == "M"
        else {"surrounding_id", "source", "path", "value", "prompt_text"}
    )
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(detached, start=1):
        if not isinstance(item, Mapping):
            raise AgentResponderValidationError(
                f"{label} item {index} must be a dictionary"
            )
        expected_id = f"{prefix}{index}"
        if item.get(id_key) != expected_id:
            raise AgentResponderValidationError(
                f"{label} IDs must be sequential {prefix}1..{prefix}N"
            )
        prompt_text = item.get("prompt_text")
        if not isinstance(prompt_text, str) or not prompt_text.startswith(
            f"[{expected_id}] "
        ):
            raise AgentResponderValidationError(
                f"{label} item {expected_id} has invalid prompt_text"
            )
        if prefix == "M":
            if set(item) != allowed or not all(
                isinstance(item.get(key), str) and item.get(key).strip()
                for key in allowed
            ):
                raise AgentResponderValidationError(
                    "reasoning Memory entries must contain exactly four non-empty fields"
                )
        elif item.get("source") not in {"ABM", "network"}:
            raise AgentResponderValidationError(
                f"{label} item {expected_id} has an unknown source"
            )
        normalized.append({key: item[key] for key in allowed if key in item})
    return normalized


class Agent_responder:
    """Answer one master task using an auditable M/L/V/P/SURR evidence chain."""

    def __init__(
        self,
        variables: Mapping[str, Any],
        llm: Callable[[Any], Any] | None = None,
        retry_count: int = DEFAULT_RETRY_COUNT,
    ):
        if not isinstance(variables, Mapping):
            raise TypeError("variables must be a responder-context dictionary")
        if (
            isinstance(retry_count, bool)
            or not isinstance(retry_count, int)
            or retry_count <= 0
        ):
            raise ValueError("retry_count must be a positive integer")

        self.variables = _json_copy(dict(variables), label="variables")
        self.agent_id = self._required_identity("agent_id")
        self.current_task = self._validate_current_task(
            self.variables.get("current_task")
        )

        self.decision_context_id = _clean_text(
            self.variables.get("decision_context_id")
        ) or f"{self.agent_id}::{self.current_task['task_id']}"
        self.answer_ledger = _normalize_answer_ledger(
            self.variables.get("answer_ledger", []),
            self.current_task["task_id"],
        )

        responder_instructions = self.variables.get("responder_instructions")
        if not isinstance(responder_instructions, str) or not responder_instructions.strip():
            raise TypeError(
                "variables.responder_instructions must be a non-empty string"
            )
        self.responder_instructions = _redact_sensitive_text(
            responder_instructions
        ).strip()

        self.llm = llm
        self.retry_count = retry_count
        self.profile_facts, self.pathways = self._normalize_grounding(
            self.variables.get("grounding_package")
        )
        raw_memory_context = self.variables.get("memory_context")
        if raw_memory_context is None and self.variables.get("memory_view", []) == []:
            raw_memory_context = {
                "previous_decision_points": [],
                "additional_context": [],
                "current_active_decision_point": {
                    "decision_point": 1,
                    "tick": 0,
                    "ABM_snapshot": None,
                    "network_snapshot": None,
                    "surroundings": self.variables.get("surroundings", []),
                    "prior_memory_entries": [],
                    "task_progress": {
                        "completed_tasks": self.answer_ledger,
                        "active_task_id": self.current_task["task_id"],
                    },
                },
            }
        self.memory_context = validate_reasoning_memory_context(raw_memory_context)
        active = self.memory_context["current_active_decision_point"]
        if (
            active["task_progress"]["active_task_id"]
            != self.current_task["task_id"]
        ):
            raise ValueError(
                "memory_context.active_task_id must equal current_task.task_id"
            )
        self.memory_evidence = self._normalize_memory(
            reasoning_memory_entries(self.memory_context)
        )
        self.surroundings_evidence = self._normalize_surroundings(
            active.get("surroundings", [])
        )
        self.evidence_catalog = self._build_evidence_catalog()

        self.response: dict[str, Any] = {}
        self.outcome: dict[str, str] = {}
        self.story = ""
        self.evidence_chain: list[str] = []
        self.reasoning_steps: list[dict[str, str]] = []
        self.attempts: list[dict[str, Any]] = []
        self.last_error: str | None = None
        self.raw_response: Any = None

    def _required_identity(self, key: str) -> Any:
        value = self.variables.get(key)
        if value is None or isinstance(value, bool) or not str(value).strip():
            raise ValueError(f"variables.{key} must be non-empty")
        return _json_copy(value, label=key)

    @staticmethod
    def _validate_current_task(raw_task: Any) -> dict[str, Any]:
        return validate_public_planner_task(
            raw_task,
            label="variables.current_task",
        )

    @staticmethod
    def _normalize_grounding(
        grounding_package: Any,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if not isinstance(grounding_package, Mapping):
            raise TypeError("variables.grounding_package must be a dictionary")
        evidence = grounding_package.get("evidence")
        if not isinstance(evidence, Mapping):
            raise TypeError("grounding_package.evidence must be a dictionary")
        raw_facts = evidence.get("profile_facts", [])
        raw_pathways = evidence.get("pathways", [])
        if not isinstance(raw_facts, list):
            raise TypeError("grounding_package.evidence.profile_facts must be a list")
        if not isinstance(raw_pathways, list):
            raise TypeError("grounding_package.evidence.pathways must be a list")

        facts: list[dict[str, Any]] = []
        fact_ids: set[str] = set()
        for index, raw_fact in enumerate(raw_facts, start=1):
            if not isinstance(raw_fact, Mapping):
                raise AgentResponderValidationError(
                    f"Profile fact {index} must be a dictionary"
                )
            fact_id = str(raw_fact.get("fact_id", "")).strip()
            domain = _clean_text(raw_fact.get("domain"))
            role = str(raw_fact.get("role", "")).strip().lower()
            if not re.fullmatch(r"V[1-9][0-9]*", fact_id):
                raise AgentResponderValidationError(
                    f"Profile fact {index} must have a V1..Vn fact_id"
                )
            if fact_id in fact_ids:
                raise AgentResponderValidationError(
                    f"Duplicate profile fact ID: {fact_id}"
                )
            if not domain:
                raise AgentResponderValidationError(
                    f"{fact_id}.domain must be non-empty"
                )
            if role not in PROFILE_FIELD_ROLES:
                raise AgentResponderValidationError(
                    f"{fact_id}.role must be direct_candidate or context"
                )
            if "value" not in raw_fact:
                raise AgentResponderValidationError(
                    f"{fact_id}.value is required"
                )
            value = _json_copy(raw_fact["value"], label=f"{fact_id}.value")
            value_text = json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
            facts.append(
                {
                    "fact_id": fact_id,
                    "domain": domain,
                    "value": value,
                    "role": role,
                    "llm_input": (
                        f"[{fact_id}] Current-Agent characteristic - "
                        f"{domain}: {value_text} ({role})"
                    ),
                }
            )
            fact_ids.add(fact_id)

        pathways: list[dict[str, Any]] = []
        pathway_ids: set[str] = set()
        for index, raw_pathway in enumerate(raw_pathways, start=1):
            if not isinstance(raw_pathway, Mapping):
                raise AgentResponderValidationError(
                    f"Pathway {index} must be a dictionary"
                )
            raw_pid = raw_pathway.get("pid")
            if (
                isinstance(raw_pid, bool)
                or not isinstance(raw_pid, int)
                or raw_pid <= 0
            ):
                raise AgentResponderValidationError(
                    f"Pathway {index}.pid must be a positive integer"
                )
            pathway_id = f"P{raw_pid}"
            if pathway_id in pathway_ids:
                raise AgentResponderValidationError(
                    f"Duplicate pathway ID: {pathway_id}"
                )
            kind = _clean_text(raw_pathway.get("kind", "pathway")) or "pathway"
            label = _clean_text(raw_pathway.get("label"))
            mechanism = _clean_text(
                raw_pathway.get("mechanism", raw_pathway.get("reasoning"))
            )
            if not mechanism:
                raise AgentResponderValidationError(
                    f"{pathway_id}.mechanism must be non-empty"
                )
            raw_variables = raw_pathway.get("variables", [])
            if not isinstance(raw_variables, list):
                raise AgentResponderValidationError(
                    f"{pathway_id}.variables must be a list"
                )
            variables = [_clean_text(value) for value in raw_variables]
            variables = [value for value in variables if value]
            raw_depth = raw_pathway.get("depth", 0)
            if isinstance(raw_depth, bool) or not isinstance(raw_depth, int):
                raise AgentResponderValidationError(
                    f"{pathway_id}.depth must be an integer"
                )
            pathways.append(
                {
                    "pid": raw_pid,
                    "kind": kind,
                    "depth": raw_depth,
                    "label": label,
                    "variables": variables,
                    "mechanism": mechanism,
                    "llm_input": (
                        f"[{pathway_id}] Relevant behavioral mechanism - "
                        f"({kind}, depth={raw_depth}) {label}: {mechanism}"
                    ),
                }
            )
            pathway_ids.add(pathway_id)
        return facts, pathways

    @staticmethod
    def _normalize_memory(raw_memory: Any) -> list[dict[str, Any]]:
        return _normalize_indexed_catalogue(
            raw_memory,
            prefix="M",
            id_key="memory_id",
            label="memory_view",
        )

    @staticmethod
    def _normalize_surroundings(
        surroundings: Any,
    ) -> list[dict[str, Any]]:
        return _normalize_indexed_catalogue(
            surroundings,
            prefix="SURR",
            id_key="surrounding_id",
            label="surroundings",
        )

    def _build_evidence_catalog(self) -> dict[str, dict[str, Any]]:
        catalog: dict[str, dict[str, Any]] = {}
        for memory in self.memory_evidence:
            catalog[memory["memory_id"]] = memory
        for ledger in self.answer_ledger:
            catalog[ledger["ledger_id"]] = ledger
        for fact in self.profile_facts:
            catalog[fact["fact_id"]] = fact
        for pathway in self.pathways:
            pathway_id = f"P{pathway['pid']}"
            catalog[pathway_id] = pathway
        for surrounding in self.surroundings_evidence:
            catalog[surrounding["surrounding_id"]] = surrounding
        return catalog

    def _prompt_context(self) -> dict[str, Any]:
        memory_context = project_memory_context_for_prompt(self.memory_context)
        # The citable answer_ledger below is the single ledger view, so the
        # duplicated completed_tasks progress rows are dropped from the prompt.
        active = memory_context.get("current_active_decision_point") or {}
        (active.get("task_progress") or {}).pop("completed_tasks", None)
        context: dict[str, Any] = {
            "agent_id": self.agent_id,
            "responder_instructions": self.responder_instructions,
            "memory_context": memory_context,
        }
        if self.answer_ledger:
            context["answer_ledger"] = project_answer_ledger_for_prompt(
                self.answer_ledger
            )
        context["profile_facts"] = [
            {"fact_id": fact["fact_id"], "llm_input": fact["llm_input"]}
            for fact in self.profile_facts
        ]
        context["pathways"] = [
            {"pid": pathway["pid"], "llm_input": pathway["llm_input"]}
            for pathway in self.pathways
        ]
        context["current_task"] = dict(self.current_task)
        try:
            return json.loads(
                json.dumps(context, ensure_ascii=False, allow_nan=False)
            )
        except (TypeError, ValueError) as exc:
            raise TypeError("responder prompt context must be JSON-compatible") from exc

    def read_contract(self) -> tuple[str, str]:
        """Validate and populate the external Responder contract."""
        contract_payload = arc.contract()
        if not isinstance(contract_payload, Mapping):
            raise AgentResponderContractError(
                "agent_responder_contract.contract() must return a dictionary"
            )
        system_message = contract_payload.get("system_message")
        prompt_template = contract_payload.get("prompt")
        if not isinstance(system_message, str) or not system_message.strip():
            raise AgentResponderContractError(
                "Responder contract 'system_message' must be non-empty"
            )
        if not isinstance(prompt_template, str) or not prompt_template.strip():
            raise AgentResponderContractError(
                "Responder contract 'prompt' must be non-empty"
            )
        if prompt_template.count("{{task}}") != 1:
            raise AgentResponderContractError(
                "Responder contract 'prompt' must contain exactly one "
                "{{task}} placeholder"
            )
        context_json = json.dumps(
            self._prompt_context(),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        return prompt_template.replace("{{task}}", context_json), system_message

    @staticmethod
    def _repair_response(raw_response: Any) -> dict[str, Any]:
        if isinstance(raw_response, Mapping):
            return dict(raw_response)
        if isinstance(raw_response, bytes):
            raw_response = raw_response.decode("utf-8", errors="replace")
        if isinstance(raw_response, str):
            repaired = repair_json_object(raw_response)
            if isinstance(repaired, dict):
                return repaired
            raise AgentResponderValidationError(
                "LLM response did not contain a repairable JSON object"
            )
        raise AgentResponderValidationError(
            "LLM response must be a dictionary or JSON string"
        )

    @staticmethod
    def _normalize_story(raw_story: Any) -> str:
        if not isinstance(raw_story, str) or not raw_story.strip():
            raise AgentResponderValidationError("story must be a non-empty string")
        paragraphs = [
            " ".join(paragraph.split())
            for paragraph in re.split(r"\n\s*\n", raw_story.strip())
            if paragraph.strip()
        ]
        if not 1 <= len(paragraphs) <= 2:
            raise AgentResponderValidationError(
                "story must contain exactly one or two non-empty paragraphs"
            )
        story = "\n\n".join(paragraphs)
        leaked_id = re.search(
            r"(?<![A-Za-z0-9_])(?:SURR[1-9][0-9]*|[LMVP][1-9][0-9]*)(?![A-Za-z0-9_])",
            story,
        )
        if leaked_id:
            raise AgentResponderValidationError(
                f"story must not expose evidence ID {leaked_id.group(0)}"
            )
        forbidden_markers = (
            "direct_candidate",
            "evidence id",
            "evidence_chain",
            "fact_id",
            "reasoning_steps",
            "llm_input",
            "pathway",
            "profile_facts",
            "retrieval",
            "surrounding_id",
            "\"outcome\"",
            "outcome.key",
            "outcome.label",
            "api key",
            "password",
            "credential",
        )
        lower_story = story.casefold()
        for marker in forbidden_markers:
            if marker in lower_story:
                raise AgentResponderValidationError(
                    f"story must not expose internal marker '{marker}'"
                )
        if re.search(
            r"\b(?:domain|role|pid|mechanism)\s*(?::|=)",
            story,
            flags=re.IGNORECASE,
        ):
            raise AgentResponderValidationError(
                "story must not expose an internal field assignment"
            )
        return story

    def _normalize_outcome(self, raw_outcome: Any) -> dict[str, str]:
        if not isinstance(raw_outcome, Mapping) or set(raw_outcome) != {
            "key",
            "label",
        }:
            raise AgentResponderValidationError(
                "outcome must contain exactly key and label"
            )
        key = str(raw_outcome.get("key") or "").strip()
        label = _clean_text(raw_outcome.get("label"))
        if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", key):
            raise AgentResponderValidationError(
                "outcome.key must use the authored upper-snake vocabulary"
            )
        if not label or len(label) > 120:
            raise AgentResponderValidationError(
                "outcome.label must be a non-empty label of at most 120 characters"
            )
        allowed = {
            option["key"]: option["label"]
            for option in self.current_task["outcome_contract"]["options"]
        }
        if allowed.get(key) != label:
            raise AgentResponderValidationError(
                "outcome key and label must exactly match one authored option"
            )
        return {"key": key, "label": label}

    def parse_response(self, raw_response: Any) -> dict[str, Any]:
        """Repair, validate, and normalize one Responder result."""
        return self._validate_response(self._repair_response(raw_response))

    @staticmethod
    def _repair_policy() -> RepairPolicy:
        return RepairPolicy("agent_responder", Shape(
            names({"outcome", "story", "evidence_chain", "reasoning_steps"}),
            objects={"outcome": Shape(names({"key", "label"}))},
            lists={"reasoning_steps": Shape(names({"evidence_id", "stage", "contribution"}))},
        ))

    def _validate_response(self, response: Mapping[str, Any]) -> dict[str, Any]:
        if set(response) != {
            "outcome",
            "story",
            "evidence_chain",
            "reasoning_steps",
        }:
            raise AgentResponderValidationError(
                "Responder output must contain only outcome, story, "
                "evidence_chain, and reasoning_steps"
            )
        outcome = self._normalize_outcome(response.get("outcome"))
        story = self._normalize_story(response.get("story"))

        raw_chain = response.get("evidence_chain")
        raw_steps = response.get("reasoning_steps")
        if not isinstance(raw_chain, list):
            raise AgentResponderValidationError("evidence_chain must be a list")
        if not isinstance(raw_steps, list):
            raise AgentResponderValidationError("reasoning_steps must be a list")

        chain: list[str] = []
        seen_ids: set[str] = set()
        for index, raw_id in enumerate(raw_chain, start=1):
            if not isinstance(raw_id, str):
                raise AgentResponderValidationError(
                    f"evidence_chain item {index} must be a string"
                )
            evidence_id = raw_id.strip()
            if not EVIDENCE_ID_PATTERN.fullmatch(evidence_id):
                raise AgentResponderValidationError(
                    f"Invalid evidence ID: {evidence_id or '<empty>'}"
                )
            if evidence_id not in self.evidence_catalog:
                raise AgentResponderValidationError(
                    f"Unknown evidence ID: {evidence_id}"
                )
            if evidence_id in seen_ids:
                raise AgentResponderValidationError(
                    f"Duplicate evidence ID: {evidence_id}"
                )
            seen_ids.add(evidence_id)
            chain.append(evidence_id)

        if len(raw_steps) != len(chain):
            raise AgentResponderValidationError(
                "reasoning_steps must exactly match evidence_chain length"
            )

        if not chain:
            expected_stages: list[str] = []
        elif len(chain) == 1:
            expected_stages = ["decision"]
        else:
            expected_stages = [
                "framing",
                *(["narrowing"] * (len(chain) - 2)),
                "decision",
            ]

        steps: list[dict[str, str]] = []
        for index, (raw_step, expected_id, expected_stage) in enumerate(
            zip(raw_steps, chain, expected_stages),
            start=1,
        ):
            if not isinstance(raw_step, Mapping):
                raise AgentResponderValidationError(
                    f"reasoning_steps item {index} must be a dictionary"
                )
            evidence_id = raw_step.get("evidence_id")
            if evidence_id != expected_id:
                raise AgentResponderValidationError(
                    "reasoning_steps must use the same evidence IDs and order "
                    "as evidence_chain"
                )
            stage = raw_step.get("stage")
            if (
                not isinstance(stage, str)
                or stage.strip().lower() not in REASONING_STAGES
            ):
                raise AgentResponderValidationError(
                    f"{expected_id}.stage must be framing, narrowing, or decision"
                )
            stage = stage.strip().lower()
            if stage != expected_stage:
                raise AgentResponderValidationError(
                    f"{expected_id}.stage must be '{expected_stage}'"
                )
            contribution = raw_step.get("contribution")
            if not isinstance(contribution, str) or not contribution.strip():
                raise AgentResponderValidationError(
                    f"{expected_id}.contribution must be a non-empty string"
                )
            steps.append(
                {
                    "evidence_id": expected_id,
                    "stage": expected_stage,
                    "contribution": _clean_text(contribution),
                }
            )

        return {
            "outcome": outcome,
            "story": story,
            "evidence_chain": chain,
            "reasoning_steps": steps,
        }

    @staticmethod
    def _correction_prompt(base_prompt: str, error: str) -> str:
        return (
            f"{base_prompt}\n\n"
            "## Correction required\n"
            "The previous output violated the Responder contract:\n"
            f"{error}\n\n"
            "Return a completely corrected JSON object containing only outcome, "
            "story, evidence_chain, and reasoning_steps. Return JSON only."
        )

    def generate_response(self) -> dict[str, Any]:
        """Call the parent LLM until a complete valid task response is produced."""
        self.response = {}
        self.outcome = {}
        self.story = ""
        self.evidence_chain = []
        self.reasoning_steps = []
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
            raise AgentResponderError(self.last_error)

        from simulation_engine.continuation.content_recovery import ContentStage
        recovery = ContentStage(self.llm, 'agent_responder', self.current_task['task_id'],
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
                    normalized = self.parse_response(raw_response)
                except AgentResponderValidationError as exc:
                    normalized = recovery.repair(
                        raw_response, exc, parse=self._repair_response,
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
            recovery.accept(normalized)

            self.response = _json_copy(normalized, label="responder response")
            self.outcome = dict(self.response["outcome"])
            self.story = self.response["story"]
            self.evidence_chain = list(self.response["evidence_chain"])
            self.reasoning_steps = _json_copy(
                self.response["reasoning_steps"],
                label="reasoning_steps",
            )
            self.last_error = None
            self.attempts.append({"attempt": attempt_number, "status": "ok"})
            return _json_copy(self.response, label="responder response")

        recovery.exhaust(self.last_error or "Content repairs exhausted")
        from simulation_engine.continuation.provider import halt_content_exhausted
        halt_content_exhausted(self.llm, "agent_responder", self.last_error or "Content repairs exhausted")
        raise AgentResponderError(
            f"Responder failed after {self.retry_count} attempts: "
            f"{self.last_error or 'unknown error'}"
        ) from last_exception

    def respond(self) -> dict[str, Any]:
        """Compatibility-friendly alias for generate_response()."""
        return self.generate_response()


__all__ = [
    "AgentResponderContractError",
    "AgentResponderError",
    "AgentResponderValidationError",
    "Agent_responder",
    "DEFAULT_RETRY_COUNT",
    "EVIDENCE_ID_PATTERN",
    "PROFILE_FIELD_ROLES",
    "REASONING_STAGES",
    "normalize_surroundings",
]
