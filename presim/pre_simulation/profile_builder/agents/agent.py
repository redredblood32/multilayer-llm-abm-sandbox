"""
agent.py — LLM Gateway with Viability Checking and Inline Profile Building
=============================================================================

Purpose:
    The agents format prompts, call the configured provider, parse responses
    and retry failed requests.

Evaluation and profile generation:
    Stage 1 calls ViabilityAgent.evaluate to check each candidate path.
    The agent reuses cached evaluations. A rejection supplies a pruning
    rule. On acceptance, Stage 1 records the path with an empty narrative.
    After selection, the orchestrator calls BuilderAgent to generate
    structured profiles in batches.

    ProfileAgent combines viability checking and narrative generation in
    one request and caches the resulting profile or pruning rule.

ProfileAgent:
    - evaluate(path, config) → EvalResult
        Possible outcomes:
            EvalResult.accepted = True  → EvalResult.profile = Profile (path + narrative)
            EvalResult.accepted = False → EvalResult.rule = Rule (infeasible combo)

Internal Functions:
    - _format_prompt(path, config) → str
        Builds the combined viability + narrative prompt. One template
        that handles both outcomes.
    - _parse_response(raw_response, path) → EvalResult
        Detects whether the LLM accepted or rejected. Extracts either
        a Rule (partial assignment for pruning) or a Profile (structured
        narrative fields).
    - _call_llm(prompt) → raw_response
        Sends the prompt to the provider client bound by DataSamplerLLMRouter.

Cache (EvalCache):
    - Stored as a dict keyed by frozen path tuples.
    - Stores the full EvalResult — including the Profile if accepted.
    - Checked before every LLM call. Same path always returns same result.
    - Enforces Assumption 1 from the paper (deterministic evaluation).
    - Also avoids redundant narrative generation: if the same path appears
      in a future run, the cached profile is returned instantly.
    - Persisted to disk via store.py at run boundaries. Survives across runs.

    Methods:
        - EvalCache.get(path) → EvalResult | None
        - EvalCache.set(path, eval_result)
        - EvalCache.save_to_disk(filepath)
        - EvalCache.load_from_disk(filepath)

Error Handling:
    - Transient LLM failures (timeout, rate limit): retry up to 3 times.
    - Unparseable response after retries: treat as rejection with rule = full
      path. Only that exact combination is pruned — no broad rule is applied
      from a garbled response. Conservative: you lose one path but don't
      corrupt the alive set with a bad rule.

Design Rules:
    - This is the ONLY file that talks to the LLM. No other module imports
      or calls the LLM script.
    - The cache lives here, not in state.py, because its lifecycle is different:
      state resets every run, the cache accumulates across runs.
    - Keep prompt templates and parsing logic cleanly separated — when the
      LLM response format changes, only _parse_response needs updating.
    - The orchestrator manages cache load/save timing via agent.load_cache()
      and agent.save_cache(). Agent never decides when to persist.

Dependencies:
    - DataSamplerLLMRouter (provider and model selection)
    - config.py (reads variable definitions for prompt formatting)
    - store.py (cache persistence — load/save to disk)

Called By:
    - The Stage 1 optimiser evaluates candidate paths.
    - The run orchestrator requests profiles for selected paths.
"""

from __future__ import annotations

import copy
import asyncio
import json
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Sequence

from pre_simulation.profile_builder.agents.builder_payload import (
    decode_builder_profiles_array,
    validate_builder_profile_payload,
)
from pre_simulation.profile_builder.domain.category_labels import resolve_category_label
from pre_simulation.profile_builder.domain.config import Config, VariableConfig
from pre_simulation.profile_builder.domain.pruning_rule_validation import (
    validate_live_pruning_rule_assignments,
    validate_persisted_rule_shape,
)
from pre_simulation.profile_builder.domain.state import Profile, PruningRule
from pre_simulation.profile_builder.llm.llm_router_data_sampler import DataSamplerLLMRouter
from pre_simulation.profile_builder.llm.llm_model_capabilities_data_sampler import (
    BUILDER_REQUEST_PROFILE_CAPACITY,
)
from pre_simulation.shared.json_repair import repair_json_object

LLMrouter = DataSamplerLLMRouter


_COMMON_RULE_OUTPUT_GUIDANCE = """\
## Required Output Structure

Return exactly one JSON object and nothing else.
- Do not wrap the JSON in markdown fences.
- Do not include commentary before or after the JSON.
- Use exactly the keys shown below.

Accepted response shape:
{"verdict":"accepted","profile":{...}}

Rejected response shape:
{"verdict":"rejected","rule":{"assignments":[{"variable":"...","value":"..."}],"reason":"..."}}

If you return a rejection rule:
- "assignments" must be a JSON array of objects.
- Each object must contain exactly two keys: "variable" and "value".
- Copy every variable name and value verbatim from the candidate path.
- Keep assignments in the same left-to-right order as the candidate path.
- Include only the attributes that are necessary for the conflict.
- The rule must contain at least 2 assignments.
- "reason" must be one short sentence explaining the conflict.

## How to construct the rejection rule — READ CAREFULLY

The rule you return is used as an AND-filter: the system will eliminate every
candidate whose attributes match ALL of the rule's assignments simultaneously.

This means:
  - Every variable you list in the rule MUST be necessary to explain the conflict.
  - Every variable you omit acts as a wildcard — all its values are affected.
  - If you include too few variables, the rule becomes too broad and kills
    possible candidates that happen to share some attributes.
  - If you include too many variables, the rule becomes too narrow and only
    kills the single candidate you were shown.

The rule must be the EXACT SET of attributes that, taken together, form the
impossible combination. No fewer (would over-prune), no more (would under-prune).

## Complete worked rejection example

Candidate path:
{"household":"lone_person","sex":"female","dependants":"young_children"}

Step 1: Identify the actual conflict.
- The impossible combination is household=lone_person AND dependants=young_children.
- Sex is not part of the conflict.

Step 2: Keep only the attributes required for that conflict.
- Keep "household":"lone_person"
- Keep "dependants":"young_children"
- Omit "sex":"female"

Step 3: Build the final rule by copying variable names and values exactly.

Correct rejected response:
{"verdict":"rejected","rule":{"assignments":[{"variable":"household","value":"lone_person"},{"variable":"dependants","value":"young_children"}],"reason":"A lone-person household has no other residents, so young children cannot live there as dependants."}}

Why this is correct:
- It removes every path where household=lone_person AND dependants=young_children.
- It does not remove possible paths like {"household":"lone_person","sex":"female","dependants":"none"}.
- It also removes equally impossible variants like {"household":"lone_person","sex":"male","dependants":"young_children"}.

Wrong rule (too broad — only one attribute):
{"verdict":"rejected","rule":{"assignments":[{"variable":"household","value":"lone_person"}],"reason":"..."}}
This would kill EVERY lone-person candidate, including all the possible ones.

Wrong rule (too narrow — includes irrelevant attribute):
{"verdict":"rejected","rule":{"assignments":[{"variable":"household","value":"lone_person"},{"variable":"sex","value":"female"},{"variable":"dependants","value":"young_children"}],"reason":"..."}}
This would kill only the single female path and miss the equally impossible male path.

Not a rejection (rare but possible):
{"household":"couple_with_children","marital_status":"widowed"} is uncommon but
possible (a widowed person living with a new de facto partner), so it is accepted.
Rarity, atypicality, and attitudes or traits that look inconsistent are never
reasons to reject.

## Decision checklist for each attribute in the candidate

For every attribute, ask: "If I changed ONLY this attribute to a different
value, would the combination STILL be impossible?"
  - YES → this attribute is NOT part of the conflict; OMIT it from the rule.
  - NO  → this attribute IS part of the conflict; INCLUDE it in the rule.

Apply this test to each attribute independently. The rule is exactly the set
of attributes that all answer NO.

## Key constraints

- The rule must contain at least 2 assignments (a single attribute alone is
  never impossible — only combinations of attributes can conflict).
- Every variable and value in the rule must come from the proposed candidate
  exactly as given. Do not invent new values.
- Do not rename keys, add extra fields, or output a partial schema.
- The "reason" field must be a brief sentence explaining why this particular
  combination of attributes conflicts."""


DEFAULT_SYSTEM_MESSAGE = """\
You are a deterministic viability checker and profile generator.

## Decision: Accept or Reject

Evaluate whether at least one real person could hold every proposed attribute
value at the same time. Rare or unusual combinations are possible: accept them.
Reject only a logical, definitional, legal or physical contradiction.

- If the combination IS possible, return:
  {"verdict":"accepted","profile":{...}}
  The profile must be a JSON object describing a realistic individual fully
  consistent with every proposed attribute.

- If the combination is impossible, return:
  {"verdict":"rejected","rule":{"assignments":[{"variable":"...","value":"..."}],"reason":"..."}}

""" + _COMMON_RULE_OUTPUT_GUIDANCE

DEFAULT_PROFILE_TASK = (
    "Assess whether this candidate is possible for at least one real person. Rare "
    "or unusual combinations are possible: accept them. If it is possible, generate "
    "a realistic structured profile fully consistent with the candidate path. If it "
    "is impossible, reject it and identify the exact set of conflicting attributes "
    "— the specific combination that cannot hold for any real person. Include only "
    "the attributes that participate in the conflict."
)

VIABILITY_LOGIC_GUIDANCE = """Decide whether at least one real person could hold
every attribute value in the candidate at the same time. Reject only a logical,
definitional, legal or physical contradiction. Before rejecting, try to describe
one concrete real-life circumstance in which a single person holds all the
conflicting values; if you can, accept. Never reject because a value or
combination is rare, unusual or atypical, or because beliefs, attitudes or
personality traits look inconsistent. When a combination is impossible, identify
the exact minimal set of conflicting variable/value assignments. Every listed
assignment must be necessary; omitted attributes act as wildcards."""


VIABILITY_SYSTEM_MESSAGE = f"""\
You are a deterministic viability checker.

## Decision: Accept or Reject

{VIABILITY_LOGIC_GUIDANCE}

- If the combination IS possible (including rare or unusual), return:
  {{"verdict":"accepted"}}

- If the combination is impossible, return:
  {{"verdict":"rejected","rule":{{"assignments":[{{"variable":"...","value":"..."}}],"reason":"..."}}}}

""" + _COMMON_RULE_OUTPUT_GUIDANCE

DEFAULT_VIABILITY_TASK = (
    "Assess this candidate attribute combination in two steps. "
    "Step 1 - Rare-but-possible: decide whether it is uncommon yet genuinely "
    "possible for a real person; if so, accept it and do not reject merely "
    "because it is unusual. "
    "Step 2 - Logically impossible: if, and only if, the combination is a "
    "genuine contradiction that cannot hold for any real person, reject it and "
    "identify the exact set of conflicting attributes - the specific "
    "combination that makes this person unrealistic. Include only the "
    "attributes that participate in the conflict."
)

BUILDER_SYSTEM_MESSAGE = """You are a deterministic structured profile builder.
Return exactly one JSON object and nothing else.

Required top-level shape:
{"profiles":[{...}]}

Rules:
- "profiles" must be a JSON array containing exactly the requested number of objects.
- Each profile object must contain exactly the same keys as the Approved Path. No more, no less.
- Keep key names unchanged.
- Do not add fields such as name, backstory, behavioural_details, story, notes, ids, scores, explanations, nested objects, or markdown fences.
- Treat every Approved Path value as a category constraint and return one concrete scalar sample for it.
- For a clear machine-readable numeric range or band, return a number inside that range.
- Never return an object or array as a profile value.
- Every returned profile must remain consistent with the Approved Path.
- If no field can vary, identical duplicates are allowed.

Correct example:
Approved Path:
{"age_group":"25_34","employment_status":"student","education_level":"certificate_iii_iv","household_income_band":"50k_69k","region_type":"rural_district"}
Count: 1

Correct response:
{"profiles":[{"age_group":28,"employment_status":"student","education_level":"certificate_iii_iv","household_income_band":63000,"region_type":"rural_district"}]}

Wrong response (extra keys):
{"profiles":[{"age_group":28,"employment_status":"student","education_level":"certificate_iii_iv","household_income_band":63000,"region_type":"rural_district","name":"Liam","backstory":"..."}]}

Wrong response (renamed key):
{"profiles":[{"age":28,"employment_status":"student","education_level":"certificate_iii_iv","household_income_band":63000,"region_type":"rural_district"}]}"""

DEFAULT_BUILDER_TASK = (
    "Generate exactly the requested number of machine-readable profile objects for the "
    "approved path. Only populate the approved fields. Treat each approved value as a "
    "category constraint and return one concrete scalar sample for it. Values sampled "
    "for machine-readable numeric ranges must remain inside their ranges. Do not narrate, "
    "enrich, or return nested values."
)

_PARSE_RETRY_SNIPPET_LIMIT = 500

_PROFILE_AGENT_SCHEMA_REMINDER = (
    'Accepted: {"verdict":"accepted","profile":{...}}\n'
    'Rejected: {"verdict":"rejected","rule":{"assignments":'
    '[{"variable":"...","value":"..."}],"reason":"..."}}'
)

_VIABILITY_AGENT_SCHEMA_REMINDER = (
    'Accepted: {"verdict":"accepted"}\n'
    'Rejected: {"verdict":"rejected","rule":{"assignments":'
    '[{"variable":"...","value":"..."}],"reason":"..."}}'
)

_BUILDER_AGENT_SCHEMA_REMINDER = (
    '{"profiles":[{...}]}\n'
    "Each profile object must use exactly the Approved Path keys.\n"
    "No extra keys. No markdown fences."
)

_MULTI_PATH_BUILDER_SCHEMA_REMINDER = (
    '{"profiles":[{...}]}' + "\n"
    "Return profiles in the exact Approved Path Groups order, repeating each "
    "group by its requested count.\n"
    "Each profile object must use exactly its approved-path keys.\n"
    "No extra keys. No markdown fences."
)


@dataclass(slots=True)
class EvalResult:
    accepted: bool
    profile: Profile | None
    rule: PruningRule | None
    raw_response: str | None
    from_cache: bool


@dataclass(slots=True)
class BatchBuildResult:
    """Result from a batch builder call — one LLM call producing N profiles."""
    narratives: list[dict[str, Any]]   # length = count requested (padded on short)
    raw_response: str
    errors: list[str]                  # per-slot; empty string = success


@dataclass(frozen=True, slots=True)
class BuilderPathRequest:
    """One approved path and the number of profile slots requested for it."""

    path: tuple[str, ...]
    count: int


class EvalCache:
    """
    Thread-safe wrapper around the deterministic path evaluation cache.
    """

    def __init__(self, initial: dict[tuple[str, ...], EvalResult] | None = None) -> None:
        self._data: dict[tuple[str, ...], EvalResult] = {}
        self._lock = threading.Lock()
        if initial:
            self.load_dict(initial)

    def get(self, path: tuple[str, ...]) -> EvalResult | None:
        cached = self._data.get(tuple(path))
        if cached is None:
            return None
        return replace(_clone_eval_result(cached), from_cache=True)

    def set(self, path: tuple[str, ...], eval_result: EvalResult) -> None:
        with self._lock:
            self._data[tuple(path)] = replace(_clone_eval_result(eval_result), from_cache=False)

    def clear(self) -> None:
        self._data.clear()

    def load_dict(self, payload: dict[Any, Any]) -> None:
        self._data.clear()
        for raw_key, raw_value in payload.items():
            try:
                path = _coerce_path_key(raw_key)
                eval_result = _coerce_eval_result(raw_value)
            except (TypeError, ValueError, KeyError):
                continue
            self._data[path] = replace(eval_result, from_cache=False)

    def dump_dict(self) -> dict[tuple[str, ...], EvalResult]:
        return {
            path: replace(_clone_eval_result(result), from_cache=False)
            for path, result in self._data.items()
        }

    def dump_viability_dict(self) -> dict[tuple[str, ...], dict[str, Any]]:
        payload: dict[tuple[str, ...], dict[str, Any]] = {}
        for path, result in self._data.items():
            entry: dict[str, Any] = {"accepted": bool(result.accepted)}
            if result.rule is not None:
                entry["rule"] = {
                    "assignments": [
                        [str(variable), str(value)]
                        for variable, value in result.rule.assignments
                    ],
                    "source_path": (
                        [str(value) for value in result.rule.source_path]
                        if result.rule.source_path is not None
                        else None
                    ),
                    "reason": result.rule.reason,
                    "step_found": result.rule.step_found,
                }
            payload[path] = entry
        return payload


class ProfileAgent:
    """
    Deterministic runtime gateway between stage one and the project's LLM router.
    """

    def __init__(
        self,
        provider: str,
        model: str,
        *,
        config_dir: str | Path | None = None,
        request_timeout: int = 120,
        request_kwargs: dict[str, Any] | None = None,
        system_message: str | None = None,
        profile_contract: str | None = None,
        max_retries: int = 3,
        backoff_seconds: tuple[float, ...] = (0.5, 1.0, 2.0),
        cache: EvalCache | None = None,
        max_parse_retries: int = 1,
    ) -> None:
        self.provider = str(provider)
        self.model = str(model)
        self.request_timeout = int(request_timeout)
        self.request_kwargs = dict(request_kwargs or {})
        self.system_message = str(system_message or DEFAULT_SYSTEM_MESSAGE)
        self.profile_contract = _normalise_profile_contract(profile_contract)
        self.max_retries = max(1, int(max_retries))
        self.backoff_seconds = tuple(float(value) for value in backoff_seconds) or (0.0,)
        self.cache = cache if cache is not None else EvalCache()
        self.max_parse_retries = max(0, int(max_parse_retries))

        self._router = LLMrouter(config_dir=config_dir, request_timeout=self.request_timeout)
        self._provider_client = self._router.bind_provider(self.provider, self.model)

    def evaluate(self, path: tuple[str, ...], config: Config) -> EvalResult:
        candidate_path = tuple(str(value) for value in path)
        self._validate_path(candidate_path, config)

        cached = self.cache.get(candidate_path)
        if cached is not None:
            return cached

        prompt = self._format_prompt(candidate_path, config)
        raw_response: str | None = None
        try:
            raw_response = self._call_llm(prompt)
        except Exception as exc:
            result = self._fallback_rejection(
                candidate_path,
                config,
                raw_response=str(exc),
                reason=f"llm_call_failure: {str(exc)[:200]}",
            )
        else:
            result = self._try_parse_with_retry(
                prompt, raw_response, candidate_path, config,
            )
        self.cache.set(candidate_path, result)
        return replace(_clone_eval_result(result), from_cache=False)

    def load_cache(self, store: Any, filepath: str | Path | None = None) -> None:
        try:
            payload = store.load_cache(filepath)
        except Exception:
            self.cache.clear()
            return

        if not isinstance(payload, dict):
            self.cache.clear()
            return

        self.cache.load_dict(payload)

    def save_cache(self, store: Any, filepath: str | Path | None = None) -> Any:
        return store.save_cache(self.dump_cache_dict(), filepath)

    def dump_cache_dict(self) -> dict[tuple[str, ...], EvalResult]:
        return self.cache.dump_dict()

    def set_profile_contract(self, profile_contract: str | None) -> None:
        self.profile_contract = _normalise_profile_contract(profile_contract)

    def _validate_path(self, path: tuple[str, ...], config: Config) -> None:
        variables = config.population.variables
        if len(path) != len(variables):
            raise ValueError(
                f"Path length {len(path)} does not match variable count {len(variables)}."
            )

    def _format_prompt(self, path: tuple[str, ...], config: Config) -> str:
        ordered_assignment = self._path_assignment_map(path, config)
        return "\n".join(
            [
                self.profile_contract,
                "",
                "# Candidate Path",
                json.dumps(ordered_assignment, ensure_ascii=True, indent=2, sort_keys=False),
            ]
        )

    def _parse_response(
        self,
        raw_response: str,
        path: tuple[str, ...],
        config: Config,
    ) -> EvalResult:
        payload = _extract_json_payload(raw_response)
        verdict = payload.get("verdict")

        if verdict == "accepted":
            profile_payload = payload.get("profile")
            if not isinstance(profile_payload, dict):
                raise ValueError("Accepted response must include a JSON object in 'profile'.")
            return EvalResult(
                accepted=True,
                profile=Profile(
                    path=path,
                    narrative=copy.deepcopy(profile_payload),
                    raw_response=raw_response,
                    step_accepted=-1,
                ),
                rule=None,
                raw_response=raw_response,
                from_cache=False,
            )

        if verdict == "rejected":
            rule_payload = payload.get("rule")
            if not isinstance(rule_payload, dict):
                raise ValueError("Rejected response must include a 'rule' object.")
            rule = _parse_rule(rule_payload, path, config)
            return EvalResult(
                accepted=False,
                profile=None,
                rule=rule,
                raw_response=raw_response,
                from_cache=False,
            )

        raise ValueError("Response must contain verdict='accepted' or verdict='rejected'.")

    def _parse_rule(
        self,
        rule_payload: dict[str, Any],
        path: tuple[str, ...],
        config: Config,
    ) -> PruningRule:
        return _parse_rule(rule_payload, path, config)

    def _extract_json_payload(self, raw_response: str) -> dict[str, Any]:
        return _extract_json_payload(raw_response)

    def _try_parse_with_retry(
        self,
        original_prompt: str,
        raw_response: str,
        path: tuple[str, ...],
        config: Config,
    ) -> EvalResult:
        """Attempt to parse; on failure, retry the LLM call with feedback."""
        last_raw = raw_response
        for attempt in range(1 + self.max_parse_retries):
            try:
                return self._parse_response(last_raw, path, config)
            except Exception as parse_exc:
                if attempt < self.max_parse_retries:
                    feedback_prompt = _build_parse_feedback_prompt(
                        original_prompt,
                        last_raw,
                        parse_exc,
                        _PROFILE_AGENT_SCHEMA_REMINDER,
                    )
                    try:
                        last_raw = self._call_llm(feedback_prompt)
                    except Exception:
                        break
        return self._fallback_rejection(
            path, config, raw_response=last_raw,
            reason=f"parse_failure: {str(last_raw)[:200]}",
        )

    def _call_llm(self, prompt: str) -> str:
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = self._provider_client.generate(
                    str(prompt),
                    system_message=self.system_message,
                    request_kwargs=dict(self.request_kwargs),
                )
                return str(response)
            except Exception as exc:
                last_error = exc
                if attempt + 1 >= self.max_retries:
                    break
                delay = self.backoff_seconds[min(attempt, len(self.backoff_seconds) - 1)]
                if delay > 0:
                    time.sleep(delay)

        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {last_error}")

    def _fallback_rejection(
        self,
        path: tuple[str, ...],
        config: Config,
        *,
        raw_response: str | None,
        reason: str,
    ) -> EvalResult:
        return EvalResult(
            accepted=False,
            profile=None,
            rule=self._exact_path_rule(path, config, reason=reason),
            raw_response=raw_response,
            from_cache=False,
        )

    def _exact_path_rule(
        self,
        path: tuple[str, ...],
        config: Config,
        *,
        reason: str,
    ) -> PruningRule:
        assignments = tuple(self._path_assignment_map(path, config).items())
        return PruningRule(
            assignments=assignments,
            source_path=path,
            reason=reason,
            step_found=None,
        )

    def _path_assignment_map(
        self,
        path: tuple[str, ...],
        config: Config,
    ) -> dict[str, str]:
        return {
            variable_cfg.variable: value
            for variable_cfg, value in zip(config.population.variables, path)
        }


class ViabilityAgent:
    """
    Phase-1 agent: viability checking only (no narrative generation).

    Satisfies the same AgentProtocol as ProfileAgent so stage_one can use
    either interchangeably. Accepted results have profile=None.
    """

    def __init__(
        self,
        provider: str,
        model: str,
        *,
        config_dir: str | Path | None = None,
        request_timeout: int = 120,
        request_kwargs: dict[str, Any] | None = None,
        system_message: str | None = None,
        viability_contract: str | None = None,
        agent_type: str | None = None,
        max_retries: int = 3,
        backoff_seconds: tuple[float, ...] = (0.5, 1.0, 2.0),
        cache: EvalCache | None = None,
        max_parse_retries: int = 1,
    ) -> None:
        self.provider = str(provider)
        self.model = str(model)
        self.request_timeout = int(request_timeout)
        self.request_kwargs = dict(request_kwargs or {})
        self.system_message = str(system_message or VIABILITY_SYSTEM_MESSAGE)
        self.viability_contract = _normalise_contract(
            viability_contract, "Viability Task", DEFAULT_VIABILITY_TASK
        )
        self.agent_type = _normalise_agent_type_context(agent_type)
        self.max_retries = max(1, int(max_retries))
        self.backoff_seconds = tuple(float(v) for v in backoff_seconds) or (0.0,)
        self.cache = cache if cache is not None else EvalCache()
        self.max_parse_retries = max(0, int(max_parse_retries))

        self._router = LLMrouter(config_dir=config_dir, request_timeout=self.request_timeout)
        self._provider_client = self._router.bind_provider(self.provider, self.model)

    def evaluate(self, path: tuple[str, ...], config: Config) -> EvalResult:
        candidate_path = tuple(str(value) for value in path)
        self._validate_path(candidate_path, config)

        cached = self.cache.get(candidate_path)
        if cached is not None:
            return cached

        prompt = self._format_prompt(candidate_path, config)
        raw_response: str | None = None
        try:
            raw_response = self._call_llm(prompt)
        except Exception as exc:
            result = self._fallback_rejection(
                candidate_path, config,
                raw_response=str(exc),
                reason=f"llm_call_failure: {str(exc)[:200]}",
            )
        else:
            result = self._try_parse_with_retry(
                prompt, raw_response, candidate_path, config,
            )
        self.cache.set(candidate_path, result)
        return replace(_clone_eval_result(result), from_cache=False)

    def load_cache(self, store: Any, filepath: str | Path | None = None) -> None:
        try:
            payload = store.load_cache(filepath)
        except Exception:
            self.cache.clear()
            return
        if not isinstance(payload, dict):
            self.cache.clear()
            return
        self.cache.load_dict(payload)

    def save_cache(self, store: Any, filepath: str | Path | None = None) -> Any:
        return store.save_cache(self.dump_cache_dict(), filepath)

    def dump_cache_dict(self) -> dict[tuple[str, ...], dict[str, Any]]:
        return self.cache.dump_viability_dict()

    def set_viability_contract(self, viability_contract: str | None) -> None:
        self.viability_contract = _normalise_contract(
            viability_contract, "Viability Task", DEFAULT_VIABILITY_TASK
        )

    def _validate_path(self, path: tuple[str, ...], config: Config) -> None:
        variables = config.population.variables
        if len(path) != len(variables):
            raise ValueError(
                f"Path length {len(path)} does not match variable count {len(variables)}."
            )

    def _format_prompt(self, path: tuple[str, ...], config: Config) -> str:
        ordered_assignment = self._path_assignment_map(path, config)
        return "\n".join(
            _profile_order_prompt_lines(self.agent_type) + [
                self.viability_contract,
                "",
                "# Candidate Path",
                json.dumps(ordered_assignment, ensure_ascii=True, indent=2, sort_keys=False),
            ]
        )

    def _parse_response(
        self,
        raw_response: str,
        path: tuple[str, ...],
        config: Config,
    ) -> EvalResult:
        payload = _extract_json_payload(raw_response)
        verdict = payload.get("verdict")

        if verdict == "accepted":
            return EvalResult(
                accepted=True,
                profile=None,
                rule=None,
                raw_response=raw_response,
                from_cache=False,
            )

        if verdict == "rejected":
            rule_payload = payload.get("rule")
            if not isinstance(rule_payload, dict):
                raise ValueError("Rejected response must include a 'rule' object.")
            rule = _parse_rule(rule_payload, path, config)
            return EvalResult(
                accepted=False,
                profile=None,
                rule=rule,
                raw_response=raw_response,
                from_cache=False,
            )

        raise ValueError("Response must contain verdict='accepted' or verdict='rejected'.")

    def _try_parse_with_retry(
        self,
        original_prompt: str,
        raw_response: str,
        path: tuple[str, ...],
        config: Config,
    ) -> EvalResult:
        """Attempt to parse; on failure, retry the LLM call with feedback."""
        last_raw = raw_response
        for attempt in range(1 + self.max_parse_retries):
            try:
                return self._parse_response(last_raw, path, config)
            except Exception as parse_exc:
                if attempt < self.max_parse_retries:
                    feedback_prompt = _build_parse_feedback_prompt(
                        original_prompt,
                        last_raw,
                        parse_exc,
                        _VIABILITY_AGENT_SCHEMA_REMINDER,
                    )
                    try:
                        last_raw = self._call_llm(feedback_prompt)
                    except Exception:
                        break
        return self._fallback_rejection(
            path, config, raw_response=last_raw,
            reason=f"parse_failure: {str(last_raw)[:200]}",
        )

    def _call_llm(self, prompt: str) -> str:
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self._provider_client.generate(
                    str(prompt),
                    system_message=self.system_message,
                    request_kwargs=dict(self.request_kwargs),
                )
                return str(response)
            except Exception as exc:
                last_error = exc
                if attempt + 1 >= self.max_retries:
                    break
                delay = self.backoff_seconds[min(attempt, len(self.backoff_seconds) - 1)]
                if delay > 0:
                    time.sleep(delay)
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {last_error}")

    def _fallback_rejection(
        self,
        path: tuple[str, ...],
        config: Config,
        *,
        raw_response: str | None,
        reason: str,
    ) -> EvalResult:
        assignments = tuple(self._path_assignment_map(path, config).items())
        rule = PruningRule(
            assignments=assignments, source_path=path, reason=reason, step_found=None,
        )
        return EvalResult(
            accepted=False, profile=None, rule=rule,
            raw_response=raw_response, from_cache=False,
        )

    def _path_assignment_map(
        self, path: tuple[str, ...], config: Config,
    ) -> dict[str, str]:
        return {
            variable_cfg.variable: value
            for variable_cfg, value in zip(config.population.variables, path)
        }


class BuilderAgent:
    """
    Phase-2 agent: generates structured profile payloads for approved paths.

    Called after the optimisation loop completes. Each call produces a batch
    of machine-readable profile objects — no caching.
    """

    def __init__(
        self,
        provider: str,
        model: str,
        *,
        config_dir: str | Path | None = None,
        request_timeout: int = 120,
        request_kwargs: dict[str, Any] | None = None,
        system_message: str | None = None,
        builder_contract: str | None = None,
        agent_type: str | None = None,
        max_retries: int = 3,
        backoff_seconds: tuple[float, ...] = (0.5, 1.0, 2.0),
        max_parse_retries: int = 1,
    ) -> None:
        self.provider = str(provider)
        self.model = str(model)
        self.request_timeout = int(request_timeout)
        self.request_kwargs = dict(request_kwargs or {})
        self.system_message = str(system_message or BUILDER_SYSTEM_MESSAGE)
        self.builder_contract = _normalise_contract(
            builder_contract, "Builder Task", DEFAULT_BUILDER_TASK
        )
        self.agent_type = _normalise_agent_type_context(agent_type)
        self.max_retries = max(1, int(max_retries))
        self.backoff_seconds = tuple(float(v) for v in backoff_seconds) or (0.0,)
        self.max_parse_retries = max(0, int(max_parse_retries))

        self._router = LLMrouter(config_dir=config_dir, request_timeout=self.request_timeout)
        self._provider_client = self._router.bind_provider(self.provider, self.model)

    def build_profiles(
        self,
        path: tuple[str, ...],
        config: Config,
        *,
        count: int = 1,
    ) -> BatchBuildResult:
        """Build *count* structured profiles for *path* in a single LLM call."""
        candidate_path = tuple(str(value) for value in path)
        prompt = self._format_prompt(candidate_path, config, count)

        raw_response: str | None = None
        try:
            raw_response = self._call_llm(prompt)
        except Exception as exc:
            return BatchBuildResult(
                narratives=[{} for _ in range(count)],
                raw_response=str(exc),
                errors=[str(exc)] * count,
            )

        return self._try_parse_batch_with_retry(
            prompt, raw_response, candidate_path, config, count,
        )

    async def build_profiles_async(
        self,
        path: tuple[str, ...],
        config: Config,
        *,
        count: int = 1,
    ) -> BatchBuildResult:
        """Asynchronously build one approved path group without changing its semantics."""
        candidate_path = tuple(str(value) for value in path)
        prompt = self._format_prompt(candidate_path, config, count)
        try:
            raw_response = await self._call_llm_async(prompt)
        except Exception as exc:
            return BatchBuildResult(
                narratives=[{} for _ in range(count)],
                raw_response=str(exc),
                errors=[str(exc)] * count,
            )
        return await self._try_parse_batch_with_retry_async(
            prompt, raw_response, candidate_path, config, count,
        )

    async def build_profile_batch_async(
        self,
        requests: Sequence[BuilderPathRequest | tuple[tuple[str, ...], int]],
        config: Config,
    ) -> BatchBuildResult:
        """Build an ordered, mixed-path profile batch in one hosted LLM call."""
        normalized_requests = self._normalise_path_requests(requests)
        expected_paths = [
            request.path
            for request in normalized_requests
            for _ in range(request.count)
        ]
        if len(expected_paths) > BUILDER_REQUEST_PROFILE_CAPACITY:
            raise ValueError(
                "Packed Builder requests cannot exceed "
                f"{BUILDER_REQUEST_PROFILE_CAPACITY} profile slots."
            )
        prompt = self._format_multi_path_prompt(normalized_requests, config)
        try:
            raw_response = await self._call_llm_async(prompt)
        except Exception as exc:
            return BatchBuildResult(
                narratives=[{} for _ in expected_paths],
                raw_response=str(exc),
                errors=[str(exc)] * len(expected_paths),
            )
        return await self._try_parse_multi_path_batch_with_retry_async(
            prompt,
            raw_response,
            expected_paths,
            config,
        )

    def set_builder_contract(self, builder_contract: str | None) -> None:
        self.builder_contract = _normalise_contract(
            builder_contract, "Builder Task", DEFAULT_BUILDER_TASK
        )

    def _format_prompt(
        self,
        path: tuple[str, ...],
        config: Config,
        count: int,
    ) -> str:
        ordered_assignment = self._path_assignment_map(path, config)
        parts = _profile_order_prompt_lines(self.agent_type) + [
            self.builder_contract,
            "",
            "# Approved Path",
            json.dumps(ordered_assignment, ensure_ascii=True, indent=2, sort_keys=False),
            "",
            "# Count",
            f"Generate exactly {count} profile objects for this approved path.",
            "",
            "# Output Rules",
            '- Return exactly one JSON object with a single top-level key: "profiles".',
            "- Each profile object must use exactly the Approved Path keys.",
            "- Do not add names, backstories, ids, notes, explanations, nested objects, or markdown.",
            "- Treat every Approved Path value as its field's category constraint.",
            "- Return one concrete scalar sample for each category; never an object or array.",
            "- Values for machine-readable numeric ranges or bands must remain in range.",
        ]
        return "\n".join(parts)

    def _normalise_path_requests(
        self,
        requests: Sequence[BuilderPathRequest | tuple[tuple[str, ...], int]],
    ) -> tuple[BuilderPathRequest, ...]:
        normalized: list[BuilderPathRequest] = []
        for request in requests:
            if isinstance(request, BuilderPathRequest):
                path = request.path
                count = request.count
            else:
                path, count = request
            candidate_path = tuple(str(value) for value in path)
            normalized_count = int(count)
            if not candidate_path:
                raise ValueError("Builder path requests must contain a path.")
            if normalized_count <= 0:
                raise ValueError("Builder path request counts must be positive.")
            normalized.append(
                BuilderPathRequest(path=candidate_path, count=normalized_count)
            )
        if not normalized:
            raise ValueError("At least one Builder path request is required.")
        return tuple(normalized)

    def _format_multi_path_prompt(
        self,
        requests: Sequence[BuilderPathRequest],
        config: Config,
    ) -> str:
        request_payload = [
            {
                "group": index,
                "count": request.count,
                "approved_path": self._path_assignment_map(request.path, config),
            }
            for index, request in enumerate(requests, start=1)
        ]
        total_count = sum(request.count for request in requests)
        parts = _profile_order_prompt_lines(self.agent_type) + [
            self.builder_contract,
            "",
            "# Approved Path Groups",
            json.dumps(request_payload, ensure_ascii=True, indent=2, sort_keys=False),
            "",
            "# Count",
            f"Generate exactly {total_count} profile objects across these approved path groups.",
            "",
            "# Output Rules",
            '- Return exactly one JSON object with a single top-level key: "profiles".',
            "- Flatten profiles in group order, repeating each group by its requested count.",
            "- Each profile object must use exactly its approved path's keys.",
            "- Do not add names, backstories, ids, notes, explanations, nested objects, or markdown.",
            "- Treat every Approved Path value as its field's category constraint.",
            "- Return one concrete scalar sample for each category; never an object or array.",
            "- Values for machine-readable numeric ranges or bands must remain in range.",
        ]
        return "\n".join(parts)

    def _parse_batch_response(
        self,
        raw_response: str,
        path: tuple[str, ...],
        config: Config,
        count: int,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Parse a batch builder response into (narratives, errors) lists of length *count*."""
        return self._parse_profiles_for_paths(
            raw_response,
            [path for _ in range(count)],
            config,
        )

    def _parse_profiles_for_paths(
        self,
        raw_response: str,
        expected_paths: Sequence[tuple[str, ...]],
        config: Config,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Parse one flattened response against the expected path for each slot."""
        count = len(expected_paths)
        profiles_raw = decode_builder_profiles_array(raw_response)
        if len(profiles_raw) > count:
            raise ValueError("Builder response returned more profiles than requested.")

        narratives: list[dict[str, Any]] = []
        errors: list[str] = []
        for slot, item in enumerate(profiles_raw[:count]):
            if not isinstance(item, dict):
                narratives.append({})
                errors.append(f"Non-dict element in profiles array: {type(item).__name__}")
                continue
            try:
                expected_assignment = self._path_assignment_map(
                    expected_paths[slot], config
                )
                validated = validate_builder_profile_payload(item, expected_assignment)
            except ValueError as exc:
                narratives.append({})
                errors.append(str(exc))
            else:
                narratives.append(validated)
                errors.append("")

        # Pad if LLM returned fewer than requested
        while len(narratives) < count:
            narratives.append({})
            errors.append("LLM returned fewer profiles than requested")

        return narratives, errors

    def _try_parse_batch_with_retry(
        self,
        original_prompt: str,
        raw_response: str,
        path: tuple[str, ...],
        config: Config,
        count: int,
    ) -> BatchBuildResult:
        """Attempt to parse the builder response; on failure, retry with feedback."""
        last_raw = raw_response
        last_parse_error: Exception | None = None
        for attempt in range(1 + self.max_parse_retries):
            try:
                narratives, errors = self._parse_batch_response(
                    last_raw, path, config, count,
                )
                return BatchBuildResult(
                    narratives=narratives,
                    raw_response=last_raw,
                    errors=errors,
                )
            except Exception as parse_exc:
                last_parse_error = parse_exc
                if attempt < self.max_parse_retries:
                    feedback_prompt = _build_parse_feedback_prompt(
                        original_prompt,
                        last_raw,
                        parse_exc,
                        _BUILDER_AGENT_SCHEMA_REMINDER,
                    )
                    try:
                        last_raw = self._call_llm(feedback_prompt)
                    except Exception as transport_exc:
                        return BatchBuildResult(
                            narratives=[{} for _ in range(count)],
                            raw_response=str(transport_exc),
                            errors=[str(transport_exc)] * count,
                        )
        return BatchBuildResult(
            narratives=[{} for _ in range(count)],
            raw_response=last_raw or "",
            errors=[str(last_parse_error)] * count,
        )

    def _call_llm(self, prompt: str) -> str:
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self._provider_client.generate(
                    str(prompt),
                    system_message=self.system_message,
                    request_kwargs=dict(self.request_kwargs),
                )
                return str(response)
            except Exception as exc:
                last_error = exc
                if attempt + 1 >= self.max_retries:
                    break
                delay = self.backoff_seconds[min(attempt, len(self.backoff_seconds) - 1)]
                if delay > 0:
                    time.sleep(delay)
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {last_error}")

    async def _try_parse_batch_with_retry_async(
        self,
        original_prompt: str,
        raw_response: str,
        path: tuple[str, ...],
        config: Config,
        count: int,
    ) -> BatchBuildResult:
        last_raw = raw_response
        last_parse_error: Exception | None = None
        for attempt in range(1 + self.max_parse_retries):
            try:
                narratives, errors = self._parse_batch_response(
                    last_raw, path, config, count,
                )
                return BatchBuildResult(narratives, last_raw, errors)
            except Exception as parse_exc:
                last_parse_error = parse_exc
                if attempt < self.max_parse_retries:
                    feedback_prompt = _build_parse_feedback_prompt(
                        original_prompt,
                        last_raw,
                        parse_exc,
                        _BUILDER_AGENT_SCHEMA_REMINDER,
                    )
                    try:
                        last_raw = await self._call_llm_async(feedback_prompt)
                    except Exception as transport_exc:
                        return BatchBuildResult(
                            [{} for _ in range(count)],
                            str(transport_exc),
                            [str(transport_exc)] * count,
                        )
        return BatchBuildResult(
            [{} for _ in range(count)],
            last_raw or "",
            [str(last_parse_error)] * count,
        )

    async def _try_parse_multi_path_batch_with_retry_async(
        self,
        original_prompt: str,
        raw_response: str,
        expected_paths: Sequence[tuple[str, ...]],
        config: Config,
    ) -> BatchBuildResult:
        last_raw = raw_response
        last_parse_error: Exception | None = None
        count = len(expected_paths)
        for attempt in range(1 + self.max_parse_retries):
            try:
                narratives, errors = self._parse_profiles_for_paths(
                    last_raw,
                    expected_paths,
                    config,
                )
                return BatchBuildResult(narratives, last_raw, errors)
            except Exception as parse_exc:
                last_parse_error = parse_exc
                if attempt < self.max_parse_retries:
                    feedback_prompt = _build_parse_feedback_prompt(
                        original_prompt,
                        last_raw,
                        parse_exc,
                        _MULTI_PATH_BUILDER_SCHEMA_REMINDER,
                    )
                    try:
                        last_raw = await self._call_llm_async(feedback_prompt)
                    except Exception as transport_exc:
                        return BatchBuildResult(
                            [{} for _ in range(count)],
                            str(transport_exc),
                            [str(transport_exc)] * count,
                        )
        return BatchBuildResult(
            [{} for _ in range(count)],
            last_raw or "",
            [str(last_parse_error)] * count,
        )

    async def _call_llm_async(self, prompt: str) -> str:
        last_error: Exception | None = None
        request_payload = {
            "system_message": self.system_message,
            "request_kwargs": dict(self.request_kwargs),
        }
        for attempt in range(self.max_retries):
            try:
                async_generate = getattr(self._provider_client, "async_generate", None)
                if callable(async_generate):
                    response = await async_generate(str(prompt), **request_payload)
                else:
                    response = await asyncio.to_thread(
                        self._provider_client.generate,
                        str(prompt),
                        **request_payload,
                    )
                return str(response)
            except Exception as exc:
                last_error = exc
                if attempt + 1 >= self.max_retries:
                    break
                delay = self.backoff_seconds[min(attempt, len(self.backoff_seconds) - 1)]
                if delay > 0:
                    await asyncio.sleep(delay)
        raise RuntimeError(
            f"LLM call failed after {self.max_retries} attempts: {last_error}"
        )

    def _path_assignment_map(
        self,
        path: tuple[str, ...],
        config: Config,
    ) -> dict[str, str]:
        return {
            variable_cfg.variable: value
            for variable_cfg, value in zip(config.population.variables, path)
        }


def _clone_eval_result(eval_result: EvalResult) -> EvalResult:
    return copy.deepcopy(eval_result)


def _extract_json_payload(raw_response: str) -> dict[str, Any]:
    """Recover a top-level JSON object from an LLM response.

    Transport-level repair is deliberately separate from each agent's schema
    validation.  Recovering an object does not make its contents valid for a
    Profile, Viability, or Rule Designer response.
    """
    payload = repair_json_object(raw_response)
    if payload is None:
        raise ValueError("LLM response did not contain a recoverable JSON object.")
    return payload


def _build_parse_feedback_prompt(
    original_prompt: str,
    raw_response: str,
    error: Exception,
    schema_reminder: str,
) -> str:
    """Build a corrective prompt that includes the original task, the error,
    a snippet of the bad response, and a reminder of the expected JSON shape."""
    snippet = str(raw_response or "")[:_PARSE_RETRY_SNIPPET_LIMIT]
    return (
        f"{original_prompt}\n\n"
        f"---\n\n"
        f"# CORRECTION REQUIRED — Your previous response was invalid\n\n"
        f"## Error\n"
        f"{error}\n\n"
        f"## Your previous response (first {_PARSE_RETRY_SNIPPET_LIMIT} characters)\n"
        f"{snippet}\n\n"
        f"## Required JSON format\n"
        f"{schema_reminder}\n\n"
        f"Return exactly one JSON object. "
        f"Do not wrap in markdown fences or include any commentary."
    )


def _normalise_agent_type_context(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("agent_type must be a string")
    normalized = " ".join(value.split())
    if not normalized:
        raise ValueError("agent_type must be non-empty")
    return normalized


def _profile_order_prompt_lines(agent_type: str | None) -> list[str]:
    if agent_type is None:
        return []
    return [
        "# Profile Order",
        f"Agent type: {agent_type}",
        "Treat Agent type as immutable metadata. Do not return it as a profile field.",
        "",
    ]


def _parse_rule(
    rule_payload: dict[str, Any],
    path: tuple[str, ...],
    config: Config,
) -> PruningRule:
    """Parse a rejection rule payload into a PruningRule."""
    assignments = rule_payload.get("assignments")
    if not isinstance(assignments, list) or not assignments:
        raise ValueError("Rejected rule must contain a non-empty 'assignments' list.")

    path_assignment = {
        variable_cfg.variable: value
        for variable_cfg, value in zip(config.population.variables, path)
    }
    parsed_assignments: dict[str, str] = {}

    for item in assignments:
        if not isinstance(item, dict):
            raise ValueError("Every rule assignment must be an object.")
        variable = item.get("variable")
        value = item.get("value")
        if not isinstance(variable, str) or not isinstance(value, str):
            raise ValueError("Rule assignment entries require string variable/value fields.")
        if variable not in path_assignment:
            raise ValueError(f"Unknown rule variable: {variable}")
        resolved_value = resolve_category_label(value, (path_assignment[variable],))
        if resolved_value is None:
            raise ValueError(
                f"Rule value {value!r} does not match sampled path value {path_assignment[variable]!r} "
                f"for variable {variable!r}."
            )
        if variable in parsed_assignments:
            raise ValueError(f"Duplicate rule variable: {variable}")
        parsed_assignments[variable] = resolved_value

    ordered_assignments: list[tuple[str, str]] = []
    for variable_cfg in config.population.variables:
        variable_name = variable_cfg.variable
        if variable_name in parsed_assignments:
            ordered_assignments.append((variable_name, parsed_assignments[variable_name]))

    if not ordered_assignments:
        raise ValueError("Rejected rule did not contain any valid ordered assignments.")
    validate_live_pruning_rule_assignments(
        tuple(ordered_assignments),
        context="Rejected rule",
    )

    reason = rule_payload.get("reason")
    if reason is not None and not isinstance(reason, str):
        raise ValueError("Rule reason must be a string when provided.")

    return PruningRule(
        assignments=tuple(ordered_assignments),
        source_path=path,
        reason=reason,
        step_found=None,
    )


def _normalise_contract(
    contract: str | None, heading: str, default_task: str,
) -> str:
    """Normalise a contract string into '# {heading}\\n{task_text}' form."""
    text = str(contract or "").strip()
    if not text:
        return f"# {heading}\n{default_task}"

    sections = _extract_top_level_sections(text)
    if heading in sections:
        task_text = sections[heading].strip()
        if task_text:
            return f"# {heading}\n{task_text}"

    if "Task" in sections:
        task_text = sections["Task"].strip()
        if task_text:
            return f"# {heading}\n{task_text}"

    if text.startswith(f"# {heading}") or text.startswith("# Task"):
        return text

    return f"# {heading}\n{text}"


def _normalise_profile_contract(profile_contract: str | None) -> str:
    text = str(profile_contract or "").strip()
    if not text:
        return f"# Task\n{DEFAULT_PROFILE_TASK}"

    sections = _extract_top_level_sections(text)
    if list(sections.keys()) == ["Task"]:
        task_text = sections["Task"].strip()
        if task_text:
            return f"# Task\n{task_text}"

    if "Task" in sections:
        task_text = sections["Task"].strip()
        if task_text:
            return f"# Task\n{task_text}"

    if text.startswith("# Task"):
        return text

    return f"# Task\n{text}"


def _extract_top_level_sections(text: str) -> dict[str, str]:
    lines = str(text or "").splitlines()
    sections: dict[str, list[str]] = {}
    current_section: str | None = None

    for line in lines:
        if line.startswith("# ") and not line.startswith("## "):
            current_section = line[2:].strip()
            sections.setdefault(current_section, [])
            continue
        if current_section is not None:
            sections[current_section].append(line)

    return {
        section_name: "\n".join(section_lines).strip()
        for section_name, section_lines in sections.items()
    }


def _coerce_path_key(raw_key: Any) -> tuple[str, ...]:
    if isinstance(raw_key, tuple):
        return tuple(str(item) for item in raw_key)
    if isinstance(raw_key, list):
        return tuple(str(item) for item in raw_key)
    raise TypeError("Cache key must be a tuple or list.")


def _coerce_eval_result(raw_value: Any) -> EvalResult:
    if isinstance(raw_value, EvalResult):
        eval_result = _clone_eval_result(raw_value)
        _validate_cached_eval_result_rule(eval_result)
        return eval_result

    if not isinstance(raw_value, dict):
        raise TypeError("Cache value must be EvalResult or dict.")

    accepted = bool(raw_value["accepted"])
    raw_response = raw_value.get("raw_response")
    from_cache = bool(raw_value.get("from_cache", False))

    profile = raw_value.get("profile")
    if profile is not None and not isinstance(profile, Profile):
        if not isinstance(profile, dict):
            raise TypeError("Profile cache payload must be Profile or dict.")
        narrative = profile.get("narrative", {})
        if not isinstance(narrative, dict):
            raise TypeError("Cached profile narrative must be a dict.")
        profile = Profile(
            path=tuple(str(item) for item in profile["path"]),
            narrative=copy.deepcopy(narrative),
            raw_response=str(profile.get("raw_response", raw_response or "")),
            step_accepted=int(profile.get("step_accepted", -1)),
        )

    rule = raw_value.get("rule")
    if rule is not None and not isinstance(rule, PruningRule):
        if not isinstance(rule, dict):
            raise TypeError("Rule cache payload must be PruningRule or dict.")
        assignments = rule.get("assignments")
        if not isinstance(assignments, (list, tuple)):
            raise TypeError("Cached rule assignments must be a sequence.")
        parsed_assignments = tuple(
            (str(variable), str(value))
            for variable, value in assignments
        )
        source_path = rule.get("source_path")
        if source_path is not None:
            source_path = tuple(str(item) for item in source_path)
        step_found = rule.get("step_found")
        if step_found is not None:
            step_found = int(step_found)
        reason = rule.get("reason")
        if reason is not None:
            reason = str(reason)
        rule = PruningRule(
            assignments=parsed_assignments,
            source_path=source_path,
            reason=reason,
            step_found=step_found,
        )

    eval_result = EvalResult(
        accepted=accepted,
        profile=profile,
        rule=rule,
        raw_response=str(raw_response) if raw_response is not None else None,
        from_cache=from_cache,
    )
    _validate_cached_eval_result_rule(eval_result)
    return eval_result


def _validate_cached_eval_result_rule(eval_result: EvalResult) -> None:
    if eval_result.rule is None:
        return
    validate_persisted_rule_shape(
        eval_result.rule.assignments,
        eval_result.rule.source_path,
        context="Cached pruning rule",
    )


__all__ = [
    "BatchBuildResult",
    "BuilderAgent",
    "BuilderPathRequest",
    "DEFAULT_SYSTEM_MESSAGE",
    "EvalCache",
    "EvalResult",
    "ProfileAgent",
    "ViabilityAgent",
]
