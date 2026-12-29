"""Per-task profile decomposition and pathway-grounding orchestration."""

from __future__ import annotations

import json
import hashlib
import re
from collections.abc import Callable, Mapping
from typing import Any

from simulation_engine.sub_agents.agent_memory import (
    project_memory_context_for_prompt,
    reasoning_memory_entries,
    validate_reasoning_memory_context,
)

from simulation_engine.shared.json_repair import repair_json_object, repair_json_object_strict
from simulation_engine.shared.response_repair import RepairPolicy, Shape, names
from simulation_engine.sub_agents.decomposition_settings import normalize_decomposition_settings
from simulation_engine.sub_agents import decomposition_v2
from simulation_engine.sub_agents import agent_decomposition_contract as adc
from simulation_engine.sub_agents import pathway_retrieval
from simulation_engine.sub_agents.agent_grounding_schema import (
    normalize_agent_pathways,
    validate_agent_profile,
)
from simulation_engine.sub_agents.agent_task_planner import (
    validate_public_planner_task,
)


DEFAULT_RETRY_COUNT = 3
MAX_DECOMPOSITION_QUERIES = 10
PROFILE_FIELD_ROLES = {"direct_candidate", "context"}
GROUNDING_SOURCE = "supplied"

class AgentDecompositionError(RuntimeError):
    """Raised when decomposition cannot produce a complete grounding package."""


class AgentDecompositionContractError(ValueError):
    """Raised when the external decomposition prompt contract is unusable."""


class AgentDecompositionValidationError(ValueError):
    """Raised when decomposition JSON violates the required schema."""


class AgentDecompositionRetrievalError(RuntimeError):
    """Raised when pathway retrieval fails after valid decomposition."""


def _json_copy(value: Any, *, label: str) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be JSON-compatible") from exc


def _redact_sensitive_text(value: str) -> str:
    text = value
    text = re.sub(
        r"(?i)\b(authorization)\s*[:=]\s*(?:bearer\s+)?[^\s,;]+",
        r"\1=[REDACTED]",
        text,
    )
    return re.sub(
        r"(?i)\b(api[_-]?key|client[_-]?secret|password|private[_-]?key|"
        r"access[_-]?token|refresh[_-]?token)\b\s*[:=]\s*"
        r"[\"']?[^\"'\s,;}]+",
        r"\1=[REDACTED]",
        text,
    )


def _normalize_visible_text(value: Any) -> str:
    return " ".join(_redact_sensitive_text(str(value or "")).split())


def _sensitive_profile_key(key: str) -> bool:
    normalized = key.casefold().replace("-", "_").strip()
    markers = (
        "api_key",
        "authorization",
        "credential",
        "embedding",
        "llm_input",
        "password",
        "private_key",
        "raw_prompt",
        "raw_response",
        "retrieval",
        "secret",
    )
    return any(marker in normalized for marker in markers) or normalized.endswith("_token")


def _sanitize_public_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _sanitize_public_value(item)
            for key, item in value.items()
            if not _sensitive_profile_key(str(key))
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_public_value(item) for item in value]
    if isinstance(value, str):
        return _redact_sensitive_text(value)
    return value


def normalize_profile(profile: Any) -> dict[str, Any]:
    """Normalize the frozen Agent profile without inventing placeholder fields."""
    if not isinstance(profile, Mapping):
        raise TypeError("profile must be a dictionary")
    raw_profile: Mapping[str, Any] = profile
    visible: dict[str, Any] = {}
    for raw_domain, value in raw_profile.items():
        domain = str(raw_domain).strip()
        if (
            not domain
            or domain.casefold() in {"id", "type"}
            or domain.startswith("_")
            or _sensitive_profile_key(domain)
        ):
            continue
        if domain in visible:
            raise AgentDecompositionValidationError(
                f"Duplicate public profile domain: {domain}"
            )
        visible[domain] = _json_copy(
            _sanitize_public_value(value), label=f"Profile value '{domain}'"
        )
    return visible


def normalize_pathway_package(pathways: Any) -> list[dict[str, Any]]:
    """Compatibility wrapper returning the runtime's list-shaped representation."""
    normalized = normalize_agent_pathways(pathways) or []
    # Keep retrieval enumeration as a downstream compatibility assertion.
    pathway_retrieval.enumerate_pathways(normalized)
    return normalized


def pathway_package_fingerprint(pathways: Any) -> str:
    normalized = normalize_pathway_package(pathways)
    canonical = json.dumps(
        normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_answer_ledger(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise TypeError("variables.answer_ledger must be a list")
    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(value, start=1):
        if not isinstance(raw, Mapping):
            raise TypeError(f"answer_ledger item {index} must be a dictionary")
        item = {
            "task_id": _normalize_visible_text(raw.get("task_id")),
            "kind": _normalize_visible_text(raw.get("kind")).lower(),
            "title": _normalize_visible_text(raw.get("title")),
            "assignment": _normalize_visible_text(raw.get("assignment")),
            "answer_key": _normalize_visible_text(raw.get("answer_key")),
            "answer": _normalize_visible_text(raw.get("answer")),
        }
        if not re.fullmatch(r"T[1-9][0-9]*", item["task_id"]):
            raise ValueError(f"answer_ledger item {index} has an invalid task_id")
        if item["kind"] not in {"question", "task"}:
            raise ValueError(f"answer_ledger item {index} has an invalid kind")
        if not all(
            item[key] for key in ("title", "assignment", "answer_key", "answer")
        ):
            raise ValueError(f"answer_ledger item {index} is incomplete")
        normalized.append(item)
    return _json_copy(normalized, label="answer_ledger")


def _validate_catalogue(value: Any, prefix: str, label: str) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise TypeError(f"variables.{label} must be a list")
    detached = _json_copy(value, label=label)
    normalized: list[dict[str, Any]] = []
    id_key = "memory_id" if prefix == "M" else "surrounding_id"
    allowed = (
        {"memory_id", "event_type", "authority", "prompt_text"}
        if prefix == "M"
        else {"surrounding_id", "source", "path", "value", "prompt_text"}
    )
    for index, item in enumerate(detached, start=1):
        if not isinstance(item, Mapping):
            raise TypeError(f"{label} item {index} must be a dictionary")
        expected = f"{prefix}{index}"
        if item.get(id_key) != expected:
            raise ValueError(f"{label} IDs must be sequential {prefix}1..{prefix}N")
        prompt_text = item.get("prompt_text")
        if not isinstance(prompt_text, str) or not prompt_text.startswith(f"[{expected}] "):
            raise ValueError(f"{label} item {expected} has invalid prompt_text")
        if prefix == "M":
            if set(item) != allowed or not all(
                isinstance(item.get(key), str) and item.get(key).strip()
                for key in allowed
            ):
                raise ValueError(
                    "reasoning Memory entries must contain exactly four non-empty fields"
                )
        elif item.get("source") not in {"ABM", "network"}:
            raise ValueError(f"{label} item {expected} has an unknown source")
        normalized.append({key: item[key] for key in allowed if key in item})
    return normalized


class Agent_decomposition:
    """Produce one validated decomposition and its unified grounding evidence."""

    def __init__(
        self,
        variables: Mapping[str, Any],
        llm: Callable[[Any], Any] | None = None,
        retriever: pathway_retrieval.PathwayRetriever | None = None,
        retry_count: int = DEFAULT_RETRY_COUNT,
        decomposition_contract_version: str | None = None,
    ):
        if not isinstance(variables, Mapping):
            raise TypeError("variables must be a master-task context dictionary")
        if (
            isinstance(retry_count, bool)
            or not isinstance(retry_count, int)
            or retry_count <= 0
        ):
            raise ValueError("retry_count must be a positive integer")

        self.modern = decomposition_v2.check_version(decomposition_contract_version)
        self.decomposition_contract_version = decomposition_contract_version
        self.variables = dict(variables)
        settings = normalize_decomposition_settings(variables)
        self.pathway_retention_limit = settings["pathway_retention_limit"]
        self.decomposition_query_limit = settings["decomposition_query_limit"]
        self.decomposition_instructions = variables.get("decomposition_instructions", "")
        if not isinstance(self.decomposition_instructions, str):
            raise ValueError("decomposition_instructions must be a string")
        self.agent_id = self._required_identity("agent_id")
        self.run_identity = self._required_identity("run_identity")
        self.current_task = self._validate_current_task(
            self.variables.get("current_task")
        )
        self.answer_ledger = _validate_answer_ledger(
            self.variables.get("answer_ledger", [])
        )
        current_task_number = int(self.current_task["task_id"][1:])
        ledger_numbers = [int(item["task_id"][1:]) for item in self.answer_ledger]
        if ledger_numbers != sorted(set(ledger_numbers)) or any(
            number >= current_task_number for number in ledger_numbers
        ):
            raise ValueError(
                "answer_ledger must contain unique ordered tasks earlier than current_task"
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
                        "completed_tasks": [],
                        "active_task_id": self.current_task["task_id"],
                    },
                },
            }
        self.memory_context = validate_reasoning_memory_context(raw_memory_context)
        active = self.memory_context["current_active_decision_point"]
        active_task_id = active["task_progress"]["active_task_id"]
        if active_task_id != self.current_task["task_id"]:
            raise ValueError(
                "memory_context.active_task_id must equal current_task.task_id"
            )
        self.memory_view = _validate_catalogue(
            reasoning_memory_entries(self.memory_context), "M", "memory_view"
        )
        self.surroundings = _validate_catalogue(
            active.get("surroundings", []), "SURR", "surroundings"
        )
        self.llm = llm
        self.retry_count = retry_count
        self.retriever = retriever or pathway_retrieval.PathwayRetriever()
        if not callable(getattr(self.retriever, "retrieve", None)):
            raise TypeError("retriever must provide a callable retrieve() method")

        self.grounding_source = GROUNDING_SOURCE
        raw_profile = self.variables.get("profile")
        self.profile = normalize_profile(
            {} if self.modern and raw_profile == {} else validate_agent_profile(raw_profile)
        )
        if not self.profile and not self.modern:
            raise AgentDecompositionValidationError(
                "profile must contain at least one public grounding variable"
            )
        self.pathway_package = normalize_pathway_package(
            self.variables.get("pathway_package", [])
        )
        self.pathway_fingerprint = pathway_package_fingerprint(self.pathway_package)

        self.decomposition: dict[str, Any] = {}
        self.retrieval: dict[str, Any] = {}
        self.evidence: dict[str, Any] = {}
        self.grounding_package: dict[str, Any] = {}
        self.attempts: list[dict[str, Any]] = []
        self.local_repairs: list[dict[str, Any]] = []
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

    def _prompt_context(self) -> dict[str, Any]:
        memory_context = project_memory_context_for_prompt(self.memory_context)
        # The answer_ledger below is the single ledger view, so the duplicated
        # completed_tasks progress rows are dropped from the prompt.
        active = memory_context.get("current_active_decision_point") or {}
        (active.get("task_progress") or {}).pop("completed_tasks", None)
        context: dict[str, Any] = {
            "current_task": dict(self.current_task),
            "public_profile": _json_copy(self.profile, label="public profile"),
            "memory_context": memory_context,
        }
        if self.answer_ledger:
            context["answer_ledger"] = _json_copy(
                self.answer_ledger, label="answer ledger"
            )
        return context

    def read_contract(self) -> tuple[str, str]:
        """Validate and populate the external Decomposition contract."""
        contract_payload = (adc.contract(self.decomposition_contract_version, self.profile)
                            if self.modern else adc.contract())
        if not isinstance(contract_payload, Mapping):
            raise AgentDecompositionContractError(
                "agent_decomposition_contract.contract() must return a dictionary"
            )
        system_message = contract_payload.get("system_message")
        prompt_template = contract_payload.get("prompt")
        if not isinstance(system_message, str) or not system_message.strip():
            raise AgentDecompositionContractError(
                "Decomposition contract 'system_message' must be non-empty"
            )
        if not isinstance(prompt_template, str) or not prompt_template.strip():
            raise AgentDecompositionContractError(
                "Decomposition contract 'prompt' must be non-empty"
            )
        if prompt_template.count("{{task}}") != 1:
            raise AgentDecompositionContractError(
                "Decomposition contract 'prompt' must contain exactly one "
                "{{task}} placeholder"
            )
        context_json = json.dumps(
            self._prompt_context(),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        if self.decomposition_query_limit is not None:
            system_message = system_message.replace(
                "There is no total Tier 1 query limit.",
                "Tier 1 queries share the task-wide query allowance below.",
            )
            prompt_template = prompt_template.replace(
                "Use the fewest distinct queries needed, normally 1–3 and never more than 10.",
                "Use the fewest distinct queries needed within the task-wide query allowance below.",
            )
            system_message += (
                "\n\nTASK-WIDE QUERY GUIDANCE\n"
                f"Use no more than {self.decomposition_query_limit} distinct retrieval queries "
                "for this task across all tiers combined. Use fewer when sufficient; "
                "do not add queries merely to fill the allowance. Prioritize the most relevant "
                "queries while retaining relevant profile fields even when they have no query. "
                "This task-wide allowance takes precedence over other numerical query guidance."
            )
        if self.decomposition_instructions.strip():
            system_message += (
                "\n\nADDITIONAL DECOMPOSITION INSTRUCTIONS\n"
                + self.decomposition_instructions.strip()
                + "\nApply these instructions while preserving the required output schema, "
                  "source ownership, and decomposition-only role."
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
            raise AgentDecompositionValidationError(
                "LLM response did not contain a repairable JSON object"
            )
        raise AgentDecompositionValidationError(
            "LLM response must be a dictionary or JSON string"
        )

    def _parse_object(self, raw_response: Any) -> dict[str, Any]:
        if not self.modern:
            return self._repair_response(raw_response)
        try:
            if isinstance(raw_response, bytes):
                raw_response = raw_response.decode("utf-8")
            return repair_json_object_strict(raw_response)
        except (ValueError, TypeError) as exc:
            raise AgentDecompositionValidationError(str(exc)) from exc

    def parse_response(self, raw_response: Any) -> dict[str, Any]:
        """Repair, validate, and normalize the Decomposition LLM response."""
        return self._validate_response(self._parse_object(raw_response))

    def _repair_policy(self) -> RepairPolicy:
        domains = names(self.profile)
        if self.modern:
            body = Shape(names({"tier_1", "tier_2"}), lists={
                "tier_1": Shape(names({"domain", "role", "queries"}), references={"domain": domains}),
                "tier_2": Shape(names({"domain", "queries"}), references={"domain": domains}),
            })
        else:
            body = Shape(names({"profile_fields", "queries"}), lists={
                "profile_fields": Shape(names({"domain", "role"}), references={"domain": domains}),
                "queries": Shape(names({"domains", "question"}), references={"domains": domains}),
            })
        return RepairPolicy("agent_decomposition", Shape(
            names({"decomposition"}), objects={"decomposition": body}))

    def _validate_response(self, response: Mapping[str, Any]) -> dict[str, Any]:
        if self.modern:
            try:
                normalized = decomposition_v2.normalize(response, self.profile,
                    active_question=self.current_task["instruction"], envelope=True)
            except (ValueError, TypeError) as exc:
                raise AgentDecompositionValidationError(str(exc)) from exc
            normalized["queries"] = [{"query_id": f"Q{i}", **query}
                                     for i, query in enumerate(normalized["queries"], 1)]
            return normalized
        raw_decomposition = response.get("decomposition")
        if not isinstance(raw_decomposition, Mapping):
            raise AgentDecompositionValidationError(
                "Response must contain a 'decomposition' dictionary"
            )
        raw_fields = raw_decomposition.get("profile_fields")
        raw_queries = raw_decomposition.get("queries")
        if not isinstance(raw_fields, list):
            raise AgentDecompositionValidationError(
                "decomposition.profile_fields must be a list"
            )
        if not isinstance(raw_queries, list):
            raise AgentDecompositionValidationError(
                "decomposition.queries must be a list"
            )

        allowed_domains = set(self.profile)
        normalized_fields: list[dict[str, str]] = []
        selected_domains: set[str] = set()
        for index, raw_field in enumerate(raw_fields, start=1):
            if not isinstance(raw_field, Mapping):
                raise AgentDecompositionValidationError(
                    f"Profile field selection {index} must be a dictionary"
                )
            domain = raw_field.get("domain")
            role = raw_field.get("role")
            if not isinstance(domain, str) or domain.strip() not in allowed_domains:
                raise AgentDecompositionValidationError(
                    f"Unknown profile domain: {str(domain or '<empty>').strip()}"
                )
            domain = domain.strip()
            if domain in selected_domains:
                raise AgentDecompositionValidationError(
                    f"Duplicate selected profile field: {domain}"
                )
            if not isinstance(role, str) or role.strip().lower() not in PROFILE_FIELD_ROLES:
                raise AgentDecompositionValidationError(
                    f"Invalid profile field role for {domain}"
                )
            role = role.strip().lower()
            selected_domains.add(domain)
            normalized_fields.append({"domain": domain, "role": role})

        normalized_queries: list[dict[str, Any]] = []
        seen_questions: set[str] = set()
        for index, raw_query in enumerate(raw_queries, start=1):
            if not isinstance(raw_query, Mapping):
                raise AgentDecompositionValidationError(
                    f"Retrieval query {index} must be a dictionary"
                )
            raw_domains = raw_query.get("domains")
            if not isinstance(raw_domains, list) or not raw_domains:
                raise AgentDecompositionValidationError(
                    f"Q{index}.domains must be a non-empty list"
                )
            query_domains: list[str] = []
            seen_query_domains: set[str] = set()
            for raw_domain in raw_domains:
                if not isinstance(raw_domain, str):
                    raise AgentDecompositionValidationError(
                        f"Q{index} domain values must be strings"
                    )
                domain = raw_domain.strip()
                if domain not in allowed_domains:
                    raise AgentDecompositionValidationError(
                        f"Unknown profile domain: {domain or '<empty>'}"
                    )
                if domain not in selected_domains:
                    raise AgentDecompositionValidationError(
                        "Every query domain must also appear in profile_fields: "
                        f"{domain}"
                    )
                if domain in seen_query_domains:
                    raise AgentDecompositionValidationError(
                        f"Duplicate domain in Q{index}: {domain}"
                    )
                seen_query_domains.add(domain)
                query_domains.append(domain)
            question = raw_query.get("question")
            if not isinstance(question, str):
                raise AgentDecompositionValidationError(
                    f"Q{index}.question must be a string"
                )
            question = _normalize_visible_text(question)
            if not question:
                raise AgentDecompositionValidationError(
                    f"Q{index}.question must be non-empty"
                )
            question_key = question.casefold()
            if question_key in seen_questions:
                raise AgentDecompositionValidationError(
                    "Retrieval questions must be unique"
                )
            seen_questions.add(question_key)
            normalized_queries.append(
                {
                    "query_id": f"Q{index}",
                    "domains": query_domains,
                    "question": question,
                }
            )
        return {
            "profile_fields": normalized_fields,
            "queries": normalized_queries,
        }

    @staticmethod
    def _correction_prompt(base_prompt: str, error: str) -> str:
        return (
            f"{base_prompt}\n\n"
            "## Correction required\n"
            "The previous output violated the Decomposition contract:\n"
            f"{error}\n\n"
            "Return a completely corrected JSON object using only the required "
            "decomposition envelope. Return JSON only."
        )

    def generate_decomposition(self) -> dict[str, Any]:
        """Generate a validated field selection and neutral retrieval questions."""
        self.decomposition = {}
        self.retrieval = {}
        self.evidence = {}
        self.grounding_package = {}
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
            raise AgentDecompositionError(self.last_error)

        from simulation_engine.continuation.content_recovery import ContentStage
        recovery = ContentStage(self.llm, 'agent_decomposition', self.current_task['task_id'],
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
                except AgentDecompositionValidationError as exc:
                    normalized = recovery.repair(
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
            recovery.accept(normalized)
            self.decomposition = {
                **normalized,
                "attempts": attempt_number,
            }
            self.last_error = None
            self.attempts.append({"attempt": attempt_number, "status": "ok"})
            return _json_copy(self.decomposition, label="decomposition result")

        recovery.exhaust(self.last_error or "Content repairs exhausted")
        from simulation_engine.continuation.provider import halt_content_exhausted
        halt_content_exhausted(self.llm, "agent_decomposition", self.last_error or "Content repairs exhausted")
        raise AgentDecompositionError(
            f"Decomposition failed after {self.retry_count} attempts: "
            f"{self.last_error or 'unknown error'}"
        ) from last_exception

    def _resolve_profile_facts(
        self,
        selected_fields: list[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        selection = {
            str(item["domain"]): str(item["role"])
            for item in selected_fields
        }
        facts: list[dict[str, Any]] = []
        public_position = 0
        for domain, value in self.profile.items():
            public_position += 1
            role = selection.get(domain)
            if role is None:
                continue
            clean_value = _json_copy(value, label=f"Profile value '{domain}'")
            value_text = json.dumps(
                clean_value,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
            fact = {
                "fact_id": f"V{public_position}",
                "domain": domain,
                "value": clean_value,
                "role": role,
            }
            fact["llm_input"] = (
                f"[{fact['fact_id']}] Current-Agent characteristic - "
                f"{domain}: {value_text} ({role})"
            )
            facts.append(fact)
        return facts

    def retrieve_pathways(
        self,
        decomposition: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve V facts and retrieve P evidence for valid decomposition."""
        source = decomposition if decomposition is not None else self.decomposition
        if not isinstance(source, Mapping) or not source:
            raise AgentDecompositionRetrievalError(
                "A validated decomposition is required before retrieval"
            )
        raw_fields = source.get("profile_fields")
        raw_queries = source.get("queries")
        if not isinstance(raw_fields, list) or not isinstance(raw_queries, list):
            raise AgentDecompositionRetrievalError(
                "Decomposition must contain profile_fields and queries lists"
            )
        facts = self._resolve_profile_facts(
            [field for field in raw_fields if field["role"] == "direct_candidate"]
        )
        queries = [
            pathway_retrieval.RetrievalQuery(
                query_id=str(query["query_id"]),
                domains=tuple(str(domain) for domain in query["domains"]),
                question=str(query["question"]),
            )
            for query in raw_queries
        ]
        try:
            limits = dict(per_query_limit=self.pathway_retention_limit,
                          total_pathway_limit=self.pathway_retention_limit)
            result = self.retriever.retrieve(
                run_identity=self.run_identity,
                agent_id=self.agent_id,
                pathways=self.pathway_package,
                queries=queries,
                allow_full_pathspace_fallback=not self.modern and not raw_fields,
                **limits,
            )
            if (self.modern and isinstance(result, pathway_retrieval.PathwayRetrievalResult)
                    and not result.enumerated_pathways and result.pathspace_count
                    and not (len(queries) == 1 and not queries[0].domains
                             and queries[0].question == self.current_task["instruction"])):
                result = self.retriever.retrieve(run_identity=self.run_identity, agent_id=self.agent_id,
                    pathways=self.pathway_package,
                    queries=[pathway_retrieval.RetrievalQuery("Q1", (), self.current_task["instruction"])],
                    allow_full_pathspace_fallback=False, **limits)
        except Exception as exc:
            self.last_error = str(exc)
            raise AgentDecompositionRetrievalError(
                f"Pathway retrieval failed: {exc}"
            ) from exc
        if not isinstance(result, pathway_retrieval.PathwayRetrievalResult):
            raise AgentDecompositionRetrievalError(
                "Retriever returned an unsupported result type"
            )
        if result.used_full_pathspace:
            result.enumerated_pathways = result.enumerated_pathways[:self.pathway_retention_limit]
        if self.modern and not result.enumerated_pathways and result.pathspace_count:
            raise AgentDecompositionRetrievalError(
                "Mechanism retrieval returned no pathways from a nonempty pool after active-question fallback"
            )
        self.retrieval = result.diagnostics()
        self.evidence = {
            "profile_facts": facts,
            "pathways": result.evidence_pathways(),
        }
        return {
            "retrieval": _json_copy(self.retrieval, label="retrieval result"),
            "evidence": _json_copy(self.evidence, label="retrieval evidence"),
        }

    def decompose_and_retrieve(self) -> dict[str, Any]:
        """Return one complete decomposition/retrieval/evidence package."""
        decomposition = self.generate_decomposition()
        retrieval_package = self.retrieve_pathways(decomposition)
        completed = {
            "grounding_source": self.grounding_source,
            "decomposition": decomposition,
            **retrieval_package,
        }
        self.grounding_package = _json_copy(
            completed,
            label="grounding package",
        )
        return _json_copy(self.grounding_package, label="grounding package")


__all__ = [
    "AgentDecompositionContractError",
    "AgentDecompositionError",
    "AgentDecompositionRetrievalError",
    "AgentDecompositionValidationError",
    "Agent_decomposition",
    "GROUNDING_SOURCE",
    "MAX_DECOMPOSITION_QUERIES",
    "PROFILE_FIELD_ROLES",
    "normalize_pathway_package",
    "normalize_profile",
    "pathway_package_fingerprint",
]
