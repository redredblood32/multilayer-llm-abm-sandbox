"""Pre-Step-1 LLM agent for proposing reusable viability pruning rules."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pre_simulation.profile_builder.agents.agent import (
    _build_parse_feedback_prompt,
    _extract_json_payload,
    _normalise_contract,
)
from pre_simulation.profile_builder.llm.llm_router_data_sampler import (
    DataSamplerLLMRouter,
)

LLMrouter = DataSamplerLLMRouter

RULE_DESIGNER_SYSTEM_MESSAGE = """You are a deterministic pre-run pruning-rule
designer for a synthetic population generator.

The supplied CSV defines the available variable/value domains and their target
proportions. It is not a table of observed joint records.

Return only combinations of values that are logically impossible together: no
real person could hold them at the same time. Rare, unusual or atypical
combinations are possible and must not become rules, and neither may
combinations of beliefs, attitudes or personality traits that merely look
inconsistent.
Each item in `rules` is one independent rule. Assignments INSIDE one rule use
AND semantics: a candidate is removed only when it matches EVERY variable=value
assignment in that rule. Separate rules are alternatives (Rule 1 OR Rule 2).

Never prohibit a variable itself. Never prohibit one value by itself. Every
rule must contain at least two exact variable=value assignments copied verbatim
from the CSV. Keep only values needed for that exact conflict and never flatten
assignments from different conflicts into one rule.

Example: a rule containing Age group [person]=Children AND Education=PhD
removes only candidates containing both values. It must not remove other
Children or other PhD holders.

## Worked example

Available values include:

variable,value,proportion
Age group [person],Children,0.20
Age group [person],Adults,0.80
Education,PhD,0.10
Education,School student,0.20
Education,No qualification,0.30

Suppose the only impossible combination is:

Age group [person]=Children AND Education=PhD

Correct rule:

{
  "rules": [
    {
      "assignments": [
        {
          "variable": "Age group [person]",
          "value": "Children"
        },
        {
          "variable": "Education",
          "value": "PhD"
        }
      ],
      "reason": "A child cannot already hold a PhD."
    }
  ]
}

This rule removes only candidates matching BOTH assignments.

It preserves:
- Age group [person]=Children AND Education=School student
- Age group [person]=Children AND Education=No qualification
- Age group [person]=Adults AND Education=PhD

Wrong — prohibits one value by itself:

{
  "assignments": [
    {
      "variable": "Age group [person]",
      "value": "Children"
    }
  ]
}

This would remove every child and is forbidden.

Wrong — prohibits the other value by itself:

{
  "assignments": [
    {
      "variable": "Education",
      "value": "PhD"
    }
  ]
}

This would remove every PhD holder and is forbidden.

Wrong — splits one conjunction into separate rules:

{
  "rules": [
    {
      "assignments": [
        {
          "variable": "Age group [person]",
          "value": "Children"
        }
      ]
    },
    {
      "assignments": [
        {
          "variable": "Education",
          "value": "PhD"
        }
      ]
    }
  ]
}

Separate rules combine as OR, so this would remove all children OR all PhD
holders. The two assignments must remain together inside one AND rule.

## Checklist for every rule

- Does the rule contain at least two assignments?
- Are all variable names and values copied exactly from the CSV?
- Is every assignment necessary for the same conflict?
- Would removing any assignment make the rule too broad?
- Are assignments for one conflict kept together in one rule?
- Is the reason about the complete value combination?
- Can you describe one real person who holds every value in the rule? If yes,
  drop the rule: it is rare-but-possible, not impossible.
- If no impossible combinations exist, return {"rules":[]}.
- Do not infer joint relationships from marginal proportions alone.
- Do not invent restrictions based on stereotypes or variable names.

Avoid speculative stereotypes. Avoid duplicate rules. Give one concise reason
for each exact conjunction.

Return exactly one JSON object and no markdown or commentary:
{"rules":[{"assignments":[{"variable":"...","value":"..."},{"variable":"...","value":"..."}],"reason":"..."}]}"""

RULE_DESIGNER_SCHEMA_REMINDER = (
    '{"rules":[{"assignments":['
    '{"variable":"...","value":"..."},{"variable":"...","value":"..."}],'
    '"reason":"..."}]}'
)

DEFAULT_RULE_DESIGNER_TASK = (
    "Review the supplied marginals CSV in two steps. "
    "Step 1 - Protect rare-but-possible edge cases: note any uncommon yet "
    "genuinely possible combinations and never write a rule against them, since "
    "they must stay available in the population. "
    "Step 2 - Detect logically impossible combinations: emit a rule only for "
    "value combinations that cannot logically co-exist in a single real person. "
    "Return every such impossible conjunction as an independent AND rule. Each "
    "rule must contain at least two exact variable=value assignments copied "
    "verbatim from the CSV. Return an empty rules array if no logically "
    "impossible combination exists; never infer joint structure from marginal "
    "proportions alone, and never prune merely because a combination is rare."
)

RULE_REVIEW_CONTRACT_HEADING = "Rule Review Task"


@dataclass(frozen=True, slots=True)
class RuleDesignerResult:
    rules: list[dict[str, Any]]
    raw_response: str


class PreStepRuleDesignerAgent:
    """State-free gateway; the Streamlit layer owns conversation state."""

    def __init__(
        self,
        provider: str,
        model: str,
        *,
        config_dir: str | Path | None = None,
        request_timeout: int = 120,
        request_kwargs: dict[str, Any] | None = None,
        agent_type: str | None = None,
        max_retries: int = 3,
        backoff_seconds: tuple[float, ...] = (0.5, 1.0, 2.0),
        max_parse_retries: int = 1,
    ) -> None:
        self.request_kwargs = dict(request_kwargs or {})
        normalized_agent_type = (
            " ".join(agent_type.split()) if isinstance(agent_type, str) else ""
        )
        self.agent_type = normalized_agent_type or None
        self.max_retries = max(1, int(max_retries))
        self.backoff_seconds = tuple(float(v) for v in backoff_seconds) or (0.0,)
        self.max_parse_retries = max(0, int(max_parse_retries))
        router = LLMrouter(config_dir=config_dir, request_timeout=int(request_timeout))
        self._provider_client = router.bind_provider(str(provider), str(model))

    def analyze_rules(
        self,
        *,
        marginals_csv: str,
        rule_review_contract: str | None = None,
    ) -> RuleDesignerResult:
        prompt = self._build_analysis_prompt(
            marginals_csv=marginals_csv,
            agent_type=self.agent_type,
            rule_review_contract=rule_review_contract,
        )
        raw = self._call_llm(prompt, RULE_DESIGNER_SYSTEM_MESSAGE)
        last_raw = raw
        for attempt in range(1 + self.max_parse_retries):
            try:
                payload = _extract_json_payload(last_raw)
                rules = payload.get("rules")
                if not isinstance(rules, list):
                    raise ValueError("rules must be a JSON array")
                return RuleDesignerResult(rules, last_raw)
            except Exception as exc:
                if attempt >= self.max_parse_retries:
                    raise ValueError(f"Rule designer response was invalid: {exc}") from exc
                feedback = _build_parse_feedback_prompt(
                    prompt, last_raw, exc, RULE_DESIGNER_SCHEMA_REMINDER
                )
                last_raw = self._call_llm(feedback, RULE_DESIGNER_SYSTEM_MESSAGE)
        raise AssertionError("unreachable")

    @staticmethod
    def _build_analysis_prompt(
        *,
        marginals_csv: str,
        agent_type: str | None = None,
        rule_review_contract: str | None = None,
    ) -> str:
        sections = []
        if rule_review_contract:
            sections.append(
                _normalise_contract(
                    rule_review_contract,
                    RULE_REVIEW_CONTRACT_HEADING,
                    DEFAULT_RULE_DESIGNER_TASK,
                )
            )
        if agent_type:
            sections.append(
                "# Profile Order\n"
                f"Agent type: {agent_type}\n"
                "Treat Agent type as immutable metadata, not as a sampled variable."
            )
        sections.append(
            "# Marginals CSV\n```csv\n" + str(marginals_csv).strip() + "\n```"
        )
        if not rule_review_contract:
            sections.append(
                "# Task\nPerform one complete review and return every logically "
                "impossible value conjunction using the required schema."
            )
        return "\n\n".join(sections)

    def _call_llm(self, prompt: str, system_message: str) -> str:
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return str(self._provider_client.generate(
                    str(prompt), system_message=system_message,
                    request_kwargs=dict(self.request_kwargs),
                ))
            except Exception as exc:
                last_error = exc
                if attempt + 1 >= self.max_retries:
                    break
                delay = self.backoff_seconds[min(attempt, len(self.backoff_seconds) - 1)]
                if delay > 0:
                    time.sleep(delay)
        raise RuntimeError(
            f"Rule designer LLM call failed after {self.max_retries} attempts: {last_error}"
        )


__all__ = [
    "DEFAULT_RULE_DESIGNER_TASK",
    "PreStepRuleDesignerAgent",
    "RULE_DESIGNER_SYSTEM_MESSAGE",
    "RULE_REVIEW_CONTRACT_HEADING",
    "RuleDesignerResult",
]
