"""Task decomposition and retrieval orchestration for pathway-grounded chat."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Iterable

from pre_simulation.shared.json_repair import repair_json_object
from pre_simulation.shared.contracts.profile_variable_contract import (
    ProfileVariableContractError,
    normalize_variable_names,
)
from pre_simulation.pathway_builder.agents.chat_agent import (
    format_operational_memory_summary,
    resolve_selected_profile_facts,
)
from pre_simulation.pathway_builder.retrieval.chat_rag import (
    ChatRAG,
    ChatRetrievalResult,
    RetrievalQuery,
)


MAX_DECOMPOSITION_QUERIES = 10
PROFILE_FIELD_ROLES = {"direct_candidate", "context"}


DECOMPOSITION_SYSTEM_MESSAGE = """You are a decomposition agent for a simulated behavioural profile.
You receive:
1. the user's task or question;
2. the available profile domains supplied internally by the system.
Your job is to select profile fields whose actual values the final chat agent
may need and generate neutral questions used to retrieve relevant behavioural pathways.
Do not answer the user's task.
Rules:
- Use only profile domains supplied by the system.
- Select only domains that could materially affect the task.
- Do not select every domain automatically.
- Do not assume the person's value for any domain.
- Mark a field direct_candidate only when that field could semantically contain
  the requested answer itself. Mark related background fields context.
- A direct_candidate field may be selected without a pathway query.
- Every domain used by a pathway query must also be selected as a profile field.
- Do not predict the person's final answer.
- Make each retrieval question specific to the current task.
- Avoid duplicate questions.
- Combine domains only when their interaction is relevant.
- Do not generate every possible domain combination.
- Return an empty list when no profile domain is relevant.
User input:
{
  "task": "User question or task"
}
System-provided profile domains:
[
  "warning trust",
  "transport access",
  "family responsibility",
  "income",
  "education"
]
Output:
{
  "profile_fields": [
    {"domain": "profile domain", "role": "direct_candidate | context"}
  ],
  "queries": [
    {
      "domains": ["profile domain"],
      "question": "Retrieval question"
    }
  ]
}
Example user input:
{
  "task": "An official evacuation warning has been issued. Would you leave immediately?"
}
Example output:
{
  "profile_fields": [
    {"domain": "warning trust", "role": "context"},
    {"domain": "transport access", "role": "context"},
    {"domain": "family responsibility", "role": "context"},
    {"domain": "income", "role": "context"}
  ],
  "queries": [
    {
      "domains": ["warning trust"],
      "question": "How does the person respond to official warnings when deciding whether to evacuate?"
    },
    {
      "domains": ["transport access"],
      "question": "Do the person's transport conditions enable or delay immediate evacuation?"
    },
    {
      "domains": ["family responsibility"],
      "question": "Does responsibility for other household members affect whether the person can leave immediately?"
    },
    {
      "domains": ["income", "transport access"],
      "question": "Could financial limitations affect the person's ability to arrange evacuation transport?"
    }
  ]
}"""


class DecompositionError(RuntimeError):
    """Raised when the decomposition call cannot complete."""


class DecompositionValidationError(ValueError):
    """Raised when decomposition JSON violates the retrieval-query contract."""


@dataclass(frozen=True)
class ProfileFieldSelection:
    """One profile field selected for grounded response and mechanism retrieval."""

    domain: str
    role: str

    def as_dict(self) -> dict:
        return {"domain": self.domain, "role": self.role}


@dataclass
class DecompositionResult:
    """Validated neutral questions produced for one chat task."""

    queries: list[RetrievalQuery] = field(default_factory=list)
    profile_fields: list[ProfileFieldSelection] = field(default_factory=list)
    raw_response: str = ""
    attempts: int = 1

    def as_dict(self) -> dict:
        return {
            "profile_fields": [item.as_dict() for item in self.profile_fields],
            "queries": [query.as_dict() for query in self.queries],
            "attempts": int(self.attempts),
        }


@dataclass
class DecompositionRetrievalResult:
    """One decomposition result joined to its vector-retrieval result."""

    decomposition: DecompositionResult
    retrieval: ChatRetrievalResult
    profile_facts: list[dict] = field(default_factory=list)

    @property
    def enumerated_pathways(self) -> list[dict]:
        return self.retrieval.enumerated_pathways

    def diagnostics(self) -> dict:
        diagnostics = self.retrieval.diagnostics()
        diagnostics["decomposition_attempts"] = self.decomposition.attempts
        diagnostics["profile_fields"] = [
            item.as_dict() for item in self.decomposition.profile_fields
        ]
        diagnostics["selected_profile_facts"] = [
            dict(fact) for fact in self.profile_facts
        ]
        return diagnostics


def _normalise_visible_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def _normalise_system_text(value: Any) -> str:
    return str(value or "").replace("\u2028", "\n").replace("\u2029", "\n")


def build_decomposition_conversation_context(
    history: Iterable[dict] | None,
    prior_interactions: Iterable[dict] | None,
    operational_summary: dict | None = None,
) -> str:
    """Render bounded chat memory without pathway IDs or profile values."""
    sections = []
    summary_text = format_operational_memory_summary(operational_summary)
    if summary_text and summary_text != "(none)":
        sections.append("Operational summary:\n" + summary_text)

    conversation_lines = []
    for turn in history or []:
        if not isinstance(turn, dict) or bool(turn.get("ui_only", False)):
            continue
        role = str(turn.get("role", "")).strip().lower()
        if role not in {"user", "assistant"}:
            continue
        content = str(turn.get("content", "")).strip()
        if content:
            conversation_lines.append(f"{role.title()}: {content}")
    if conversation_lines:
        sections.append("Recent conversation:\n" + "\n".join(conversation_lines))

    interaction_lines = []
    for interaction in prior_interactions or []:
        if not isinstance(interaction, dict):
            continue
        question = str(interaction.get("question_text", "")).strip()
        response = str(interaction.get("response_text", "")).strip()
        points = [
            str(point).strip()
            for point in interaction.get("interaction_points", []) or []
            if str(point).strip()
        ]
        if question:
            interaction_lines.append(f"Question: {question}")
        if response:
            interaction_lines.append(f"Response: {response}")
        if points:
            interaction_lines.append("Reusable points: " + " | ".join(points))
    if interaction_lines:
        sections.append("Reusable prior interactions:\n" + "\n".join(interaction_lines))

    return "\n\n".join(sections).strip() or "(none)"


def build_decomposition_prompt(
    task: str,
    profile_domains: Iterable[str],
    conversation_context: str = "",
) -> str:
    """Build the authoritative runtime decomposition prompt."""
    clean_task = str(task or "").strip()
    domains = [str(domain).strip() for domain in profile_domains or []]
    context = str(conversation_context or "").strip() or "(none)"
    return _normalise_system_text(
        "Analyse the following task using the available profile domains.\n"
        "Conversation context:\n"
        f"{context}\n"
        "Task:\n"
        f"{clean_task}\n"
        "Available profile domains:\n"
        f"{json.dumps(domains, ensure_ascii=False, indent=2)}\n"
        "Select profile fields and generate retrieval questions for only the "
        "domains that could materially affect the task.\n"
        f"Return no more than {MAX_DECOMPOSITION_QUERIES} queries.\n"
        "Return only valid JSON in this format:\n"
        "{\n"
        '  "profile_fields": [\n'
        "    {\n"
        '      "domain": "domain_name",\n'
        '      "role": "direct_candidate | context"\n'
        "    }\n"
        "  ],\n"
        '  "queries": [\n'
        "    {\n"
        '      "domains": ["domain_name"],\n'
        '      "question": "Neutral task-specific retrieval question"\n'
        "    }\n"
        "  ]\n"
        "}"
    )


def _build_decomposition_correction_prompt(
    base_prompt: str,
    error: Exception | str,
) -> str:
    return (
        f"{base_prompt}\n\n"
        "Required correction:\n"
        f"The previous result violated the output contract: {error}\n"
        "Return a completely new JSON object that fixes this error. Return only JSON."
    )


def _extract_query_payload(raw_response: Any) -> tuple[dict, str]:
    if isinstance(raw_response, (dict, list)):
        data = raw_response
        raw_text = json.dumps(raw_response, ensure_ascii=False)
    else:
        raw_text = str(raw_response or "")
        data = repair_json_object(raw_text)
    if not isinstance(data, dict):
        raise DecompositionValidationError("Response must be a JSON object.")
    parameters = data.get("parameters")
    if isinstance(parameters, dict) and "queries" not in data:
        data = parameters
    return data, raw_text


def _json_object_request_kwargs(client: Any, request_kwargs: dict | None) -> dict:
    """Enable native JSON-object output when the bound model supports it."""
    options = dict(request_kwargs or {})
    mode = str(
        getattr(client, "structured_output_mode", "prompt_json") or ""
    ).strip()
    if mode == "json_object":
        options.pop("tools", None)
        options.pop("tool_choice", None)
        options.pop("parallel_tool_calls", None)
        if options.get("final_answer_boundary"):
            # Boundary mode keeps the task schema in the prompt and validates
            # the extracted final answer locally.
            return options
        options["response_format"] = {"type": "json_object"}
    return options


def parse_decomposition_result(
    raw_response: Any,
    profile_domains: Iterable[str],
    *,
    max_queries: int = MAX_DECOMPOSITION_QUERIES,
) -> DecompositionResult:
    """Return strictly validated retrieval questions."""
    max_queries = min(
        MAX_DECOMPOSITION_QUERIES,
        max(0, int(max_queries)),
    )
    data, raw_text = _extract_query_payload(raw_response)
    has_profile_fields = "profile_fields" in data
    raw_profile_fields = data.get("profile_fields", [])
    if not isinstance(raw_profile_fields, list):
        raise DecompositionValidationError("profile_fields must be a list.")
    if "queries" not in data or not isinstance(data.get("queries"), list):
        raise DecompositionValidationError("queries must be a list.")
    raw_queries = data["queries"]
    if len(raw_queries) > max_queries:
        raise DecompositionValidationError(
            f"queries may contain at most {max_queries} items."
        )

    domain_order = [
        str(domain).strip()
        for domain in profile_domains or []
        if str(domain).strip()
    ]
    allowed_domains = set(domain_order)
    profile_fields = []
    selected_domains = set()
    for raw_selection in raw_profile_fields:
        if not isinstance(raw_selection, dict):
            raise DecompositionValidationError(
                "Each profile field selection must be an object."
            )
        domain = str(raw_selection.get("domain", "")).strip()
        role = str(raw_selection.get("role", "")).strip().casefold()
        if not domain or domain not in allowed_domains:
            raise DecompositionValidationError(
                f"Unknown profile domain: {domain or '<empty>'}."
            )
        if domain in selected_domains:
            raise DecompositionValidationError(
                f"Duplicate selected profile field: {domain}."
            )
        if role not in PROFILE_FIELD_ROLES:
            raise DecompositionValidationError(
                f"Invalid profile field role for {domain}: {role or '<empty>'}."
            )
        profile_fields.append(ProfileFieldSelection(domain=domain, role=role))
        selected_domains.add(domain)

    queries = []
    seen_questions = set()
    for position, raw_query in enumerate(raw_queries, start=1):
        if not isinstance(raw_query, dict):
            raise DecompositionValidationError("Each query must be an object.")
        domains = raw_query.get("domains")
        if not isinstance(domains, list) or not domains:
            raise DecompositionValidationError(
                "Each query must contain at least one domain."
            )
        clean_domains = []
        seen_domains = set()
        for raw_domain in domains:
            if not isinstance(raw_domain, str):
                raise DecompositionValidationError(
                    "Every query domain must be a string."
                )
            domain = raw_domain.strip()
            if not domain or domain not in allowed_domains:
                raise DecompositionValidationError(
                    f"Unknown profile domain: {domain or '<empty>'}."
                )
            if domain in seen_domains:
                raise DecompositionValidationError(
                    f"Duplicate domain in one query: {domain}."
                )
            seen_domains.add(domain)
            clean_domains.append(domain)

        raw_question = raw_query.get("question", "")
        if not isinstance(raw_question, str):
            raise DecompositionValidationError(
                "Every retrieval question must be a string."
            )
        question = _normalise_visible_text(raw_question)
        if not question:
            raise DecompositionValidationError(
                "Each query must contain a non-empty question."
            )
        question_key = question.casefold()
        if question_key in seen_questions:
            raise DecompositionValidationError("Duplicate retrieval question.")
        seen_questions.add(question_key)
        queries.append(RetrievalQuery(
            query_id=f"Q{position}",
            domains=tuple(clean_domains),
            question=question,
        ))

    queried_domains = {
        domain
        for query in queries
        for domain in query.domains
    }
    if has_profile_fields:
        missing_selected_domains = queried_domains.difference(selected_domains)
        if missing_selected_domains:
            missing_domain = sorted(missing_selected_domains)[0]
            raise DecompositionValidationError(
                "Every query domain must also be selected as a profile field: "
                f"{missing_domain}."
            )
    else:
        # Older decomposition responses did not have profile_fields. Preserve
        # them by treating every query domain as contextual evidence.
        profile_fields = [
            ProfileFieldSelection(domain=domain, role="context")
            for domain in domain_order
            if domain in queried_domains
        ]
    return DecompositionResult(
        queries=queries,
        profile_fields=profile_fields,
        raw_response=raw_text,
    )


class DecompositionAgent:
    """Generate neutral retrieval questions and invoke ``ChatRAG``."""

    def __init__(
        self,
        client: Any,
        rag: ChatRAG,
        *,
        request_kwargs: dict | None = None,
        max_queries: int = MAX_DECOMPOSITION_QUERIES,
    ):
        self.client = client
        self.rag = rag
        self.request_kwargs = dict(request_kwargs or {})
        self.max_queries = min(
            MAX_DECOMPOSITION_QUERIES,
            max(1, int(max_queries or MAX_DECOMPOSITION_QUERIES)),
        )

    def decompose(
        self,
        *,
        task: str,
        profile_domains: Iterable[str],
        conversation_context: str = "",
        profile_values=None,
        survey_context=None,
        survey_question=None,
        survey_memory=None,
    ) -> DecompositionResult:
        clean_task = str(task or "").strip()
        if not clean_task:
            raise DecompositionValidationError("Task cannot be empty.")
        try:
            domains = normalize_variable_names(profile_domains or [])
        except ProfileVariableContractError as exc:
            raise DecompositionValidationError(
                f"Available profile domains are invalid: {exc}"
            ) from exc
        system_message = DECOMPOSITION_SYSTEM_MESSAGE
        if survey_context is None:
            base_prompt = build_decomposition_prompt(clean_task, domains, conversation_context)
        else:
            from pre_simulation.pathway_builder.survey.prompts import DECOMPOSITION_SYSTEM, decomposition_prompt
            if survey_question is None:
                raise DecompositionValidationError("Survey prompt context requires a current question")
            system_message = DECOMPOSITION_SYSTEM
            base_prompt = decomposition_prompt(survey_question, domains, profile_values or {},
                                               survey_context, survey_memory or {}, self.max_queries)
        from pre_simulation.pathway_builder.survey.prompts import is_current
        if is_current(survey_context):
            from pre_simulation.pathway_builder.survey.json_io import call_json
            from pre_simulation.pathway_builder.survey.contracts import decomposition_schema, validate_schema
            def validate(data):
                validate_schema(data, decomposition_schema(domains, self.max_queries), "decomposition")
                return parse_decomposition_result(data, domains, max_queries=self.max_queries)
            return call_json(self.client, base_prompt, system_message=_normalise_system_text(system_message),
                             request_kwargs=self.request_kwargs, validate=validate, stage="decomposition")
        last_error: Exception | None = None
        for attempt_index in range(2):
            prompt = (
                base_prompt
                if attempt_index == 0
                else _build_decomposition_correction_prompt(base_prompt, last_error or "invalid JSON")
            )
            try:
                raw_response = self.client.generate(
                    prompt,
                    system_message=_normalise_system_text(
                        system_message
                    ),
                    request_kwargs=_json_object_request_kwargs(
                        self.client,
                        self.request_kwargs,
                    ),
                )
            except Exception as exc:
                raise DecompositionError(f"Decomposition LLM request failed: {exc}") from exc
            try:
                result = parse_decomposition_result(
                    raw_response,
                    domains,
                    max_queries=self.max_queries,
                )
                result.attempts = attempt_index + 1
                return result
            except DecompositionValidationError as exc:
                last_error = exc
        raise DecompositionValidationError(
            f"Decomposition output remained invalid after one correction retry: {last_error}"
        )

    def decompose_and_retrieve(
        self,
        *,
        task: str,
        profile_domains: Iterable[str],
        conversation_context: str,
        run_identity: Any,
        agent_id: Any,
        pathways: list[dict],
        profile_values: dict | None = None,
        survey_context=None,
        survey_question=None,
        survey_memory=None,
    ) -> DecompositionRetrievalResult:
        decomposition = self.decompose(
            task=task,
            profile_domains=profile_domains,
            conversation_context=conversation_context,
            **({"profile_values": profile_values, "survey_context": survey_context,
                "survey_question": survey_question, "survey_memory": survey_memory}
               if survey_context is not None else {}),
        )
        profile_facts = (
            resolve_selected_profile_facts(
                profile_values,
                [item.as_dict() for item in decomposition.profile_fields],
            )
            if profile_values is not None
            else []
        )
        retrieval = self.rag.retrieve(
            run_identity=run_identity,
            agent_id=agent_id,
            pathways=pathways,
            queries=decomposition.queries,
            allow_full_pathspace_fallback=not bool(profile_facts),
        )
        return DecompositionRetrievalResult(
            decomposition=decomposition,
            retrieval=retrieval,
            profile_facts=profile_facts,
        )


__all__ = [
    "DECOMPOSITION_SYSTEM_MESSAGE",
    "DecompositionAgent",
    "DecompositionError",
    "DecompositionResult",
    "DecompositionRetrievalResult",
    "DecompositionValidationError",
    "MAX_DECOMPOSITION_QUERIES",
    "PROFILE_FIELD_ROLES",
    "ProfileFieldSelection",
    "build_decomposition_conversation_context",
    "build_decomposition_prompt",
    "parse_decomposition_result",
]
