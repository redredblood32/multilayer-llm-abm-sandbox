"""
Network Sandbox v0.0001
=======================
Grid-based network builder supporting multiple agent types with
contract-driven LLM homophily evaluation.

Workflow
-------
    sandbox = NetworkSandbox()
    sandbox.load_agents("agents.csv")
    sandbox.register_contract(my_contract)
    result = sandbox.run_layer_sequence(
        ["citizen_type_1", "citizen_type_2"],
        grid_size=10,
        logic_assignments={},
        llm_callable=llm_callable,
    )
"""

from __future__ import annotations

import asyncio
import copy
import csv
import importlib.util
import json
import itertools
import math
import random
import re
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import networkx as nx
import numpy as np

from pre_simulation.network_builder.contracts import registry as CONTRACT_REGISTRY
from pre_simulation.shared.json_repair import (
    repair_json_value,
    try_load_json_value,
)

# No LLM creates reciprocal within-type links and ordered cross-type links.
# No network retains participants without creating edges.
_NO_PROMPT_CONTRACT_NAMES = frozenset({"no_llm", "no_network"})


MOVEMENT_REGISTRY_MODULE_PATH = (
    Path(__file__).resolve().parent.parent
    / "movement"
    / "movement_registry.py"
)
LOGIC_HANDLER_MODULE_PATH = (
    Path(__file__).resolve().parent.parent
    / "logic"
    / "logic_handler_system.py"
)


def _load_movement_registry_module():
    module_spec = importlib.util.spec_from_file_location(
        "simulation_engine_reimagined_network_movement_registry",
        MOVEMENT_REGISTRY_MODULE_PATH,
    )
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(
            f"Unable to load movement registry module from {MOVEMENT_REGISTRY_MODULE_PATH}"
        )
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    return module


MOVEMENT_REGISTRY = _load_movement_registry_module()


def _load_logic_handler_module():
    module_spec = importlib.util.spec_from_file_location(
        "simulation_engine_reimagined_network_logic_handler",
        LOGIC_HANDLER_MODULE_PATH,
    )
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(
            f"Unable to load logic handler module from {LOGIC_HANDLER_MODULE_PATH}"
        )
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    return module


LOGIC_HANDLER = _load_logic_handler_module()


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConnectionContractSpec:
    """Structured, UI-safe connection policy for one network scope."""

    name: str = "homophily"
    include_profiles: bool = True
    editable_content: str = ""


@dataclass
class HomophilyContract:
    """Defines how the LLM evaluates connections for one agent type.

    Template placeholders
    ---------------------
    ``user_prompt_template`` must contain:
        {agent_profile}  -- the evaluating agent's profile text
        {neighbor_list}  -- numbered list of neighbor profiles
        {neighbor_count} -- number of neighbors in this batch
    """

    agent_type: str
    system_prompt_template: str
    user_prompt_template: str
    response_schema: dict[str, Any] = field(default_factory=dict)
    llm_overrides: dict[str, Any] = field(default_factory=dict)
    contract_name: str = "legacy"
    include_profiles: bool = True
    editable_content: str = ""
    fixed_template: bool = False


@dataclass
class AgentRecord:
    """One row from the input CSV."""

    agent_id: int
    agent_type: str
    profile: str


@dataclass
class MeetingRecord:
    """A single encounter detected during the movement phase."""

    agent_a: int
    agent_b: int
    step: int


@dataclass
class HomophilyDecision:
    """One LLM decision about a potential connection."""

    source_agent_id: int
    target_agent_id: int
    accepted: bool
    reasoning: str


@dataclass
class LLMInteractionLog:
    """Minimal record of one LLM call."""

    agent_id: int
    input_prompt: str
    output_prompt: str
    normalized_output_prompt: str = ""
    attempt_count: int = 1
    retry_count: int = 0
    json_repaired: bool = False
    failed: bool = False
    exhausted: bool = False
    error: str = ""


@dataclass(frozen=True)
class _LLMPromptJob:
    """Immutable request description used by ordered homophily batches."""

    job_index: int
    batch_index: int
    agent_id: int
    batch_ids: tuple[int, ...]
    system_prompt: str
    user_prompt: str
    scope_kind: str = "direct"
    scope_id: str = ""
    scope_index: int = 0


@dataclass(frozen=True)
class _LLMJobOutcome:
    """Final, ordered outcome for one logical prompt job."""

    normalized_response: str
    raw_response: str
    attempt_count: int
    json_repaired: bool
    failed: bool
    error: str = ""

    @property
    def retry_count(self) -> int:
        return max(0, int(self.attempt_count) - 1)


LLM_JOB_MAX_ATTEMPTS = 3
LLM_JOB_RETRY_DELAYS_SECONDS = (0.5, 1.0)


class _RetryableModelOutputError(ValueError):
    """Model content was unusable, but a corrected response may succeed."""

    retryable = True


def _effective_llm_concurrency(llm_callable: Any) -> int:
    provider = str(
        getattr(
            llm_callable,
            "provider",
            getattr(llm_callable, "provider_name", ""),
        )
        or ""
    ).strip().lower()
    if provider != "openrouter" or not callable(
        getattr(llm_callable, "async_call", None)
    ):
        return 1
    try:
        configured = int(getattr(llm_callable, "concurrent_requests", 1))
    except (TypeError, ValueError):
        configured = 1
    return max(1, min(30, configured))


def _sanitize_llm_error(error: Any) -> str:
    message = re.sub(
        r"\s+", " ", str(error or "LLM request failed")
    ).strip()
    message = re.sub(
        r"(?i)(bearer\s+)[a-z0-9._~+/=-]+",
        r"\1[REDACTED]",
        message,
    )
    message = re.sub(
        r"(?i)((?:api[_ -]?key|authorization)\s*[:=]\s*)[^\s,;]+",
        r"\1[REDACTED]",
        message,
    )
    return message[:500]


def _job_context(job: _LLMPromptJob) -> str:
    scope = (
        f", {job.scope_kind} {job.scope_id!r}"
        if job.scope_id
        else ""
    )
    return f"agent {job.agent_id}, batch {job.batch_index}{scope}"


def _exception_is_retryable(error: BaseException) -> bool:
    """Honor typed provider policy while treating unknown call errors as transient."""
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        retryable = getattr(current, "retryable", None)
        if retryable is not None:
            return bool(retryable)
        if isinstance(current, (ValueError, FileNotFoundError, PermissionError)):
            return False
        current = current.__cause__ or current.__context__
    return True


def _normalize_decision_response(
    raw_response: Any,
    expected_ids: tuple[int, ...],
) -> tuple[str, bool]:
    """Repair JSON syntax, validate the batch schema, and return canonical JSON."""
    direct_value = try_load_json_value(raw_response)
    repaired_value = (
        direct_value
        if direct_value is not None
        else repair_json_value(raw_response)
    )
    if repaired_value is None:
        raise ValueError("response was not repairable JSON")
    if not isinstance(repaired_value, list):
        raise ValueError("response must be a JSON array")

    expected = tuple(int(agent_id) for agent_id in expected_ids)
    expected_set = set(expected)
    normalized_by_id: dict[int, dict[str, Any]] = {}
    for item in repaired_value:
        if not isinstance(item, dict):
            raise ValueError("every response item must be a JSON object")
        raw_agent_id = item.get("agent_id")
        if isinstance(raw_agent_id, bool):
            raise ValueError("agent_id must be an integer")
        if isinstance(raw_agent_id, int):
            agent_id = raw_agent_id
        elif isinstance(raw_agent_id, str) and re.fullmatch(
            r"-?\d+", raw_agent_id.strip()
        ):
            agent_id = int(raw_agent_id.strip())
        else:
            raise ValueError("agent_id must be an integer")
        response = str(item.get("response", "")).strip().lower()
        if agent_id not in expected_set:
            raise ValueError(f"unexpected agent_id {agent_id}")
        if agent_id in normalized_by_id:
            raise ValueError(f"duplicate agent_id {agent_id}")
        if response not in {"yes", "no"}:
            raise ValueError(f"agent_id {agent_id} must use response yes or no")
        normalized_by_id[agent_id] = {
            "agent_id": agent_id,
            "response": response,
            "reasoning": str(item.get("reasoning", "") or ""),
        }

    missing_ids = [agent_id for agent_id in expected if agent_id not in normalized_by_id]
    if missing_ids:
        raise ValueError(f"response omitted agent_id values {missing_ids}")
    if len(normalized_by_id) != len(expected):
        raise ValueError("response item count did not match the candidate count")

    canonical_items = [normalized_by_id[agent_id] for agent_id in expected]
    return (
        json.dumps(canonical_items, ensure_ascii=False, allow_nan=False),
        direct_value is None,
    )


def _retry_user_prompt(job: _LLMPromptJob, error: str) -> str:
    return (
        f"{job.user_prompt.rstrip()}\n\n"
        "<retry_instruction>\n"
        "The previous attempt did not satisfy the required JSON response contract "
        f"({error}). Return a completely new, syntactically valid JSON array only. "
        f"Include exactly one object for each agent_id in {json.dumps(list(job.batch_ids))}, "
        "in that order. Every object must contain agent_id, response, and reasoning; "
        "response must be exactly yes or no. Do not include Markdown, code fences, "
        "commentary, or additional objects.\n"
        "</retry_instruction>"
    )


def _permanent_job_error(job: _LLMPromptJob, error: BaseException) -> RuntimeError:
    return RuntimeError(
        f"Permanent LLM request failure for {_job_context(job)}: "
        f"{_sanitize_llm_error(error)}"
    )


def _execute_llm_job_sync(
    job: _LLMPromptJob,
    llm_callable: Callable[[str, str], str],
) -> _LLMJobOutcome:
    last_raw_response = ""
    last_error = "LLM request failed"
    for attempt_index in range(LLM_JOB_MAX_ATTEMPTS):
        user_prompt = (
            job.user_prompt
            if attempt_index == 0
            else _retry_user_prompt(job, last_error)
        )
        try:
            raw_response = str(llm_callable(job.system_prompt, user_prompt) or "")
            last_raw_response = raw_response
            try:
                normalized_response, json_repaired = _normalize_decision_response(
                    raw_response,
                    job.batch_ids,
                )
            except ValueError as exc:
                raise _RetryableModelOutputError(str(exc)) from exc
            return _LLMJobOutcome(
                normalized_response=normalized_response,
                raw_response=raw_response,
                attempt_count=attempt_index + 1,
                json_repaired=json_repaired,
                failed=False,
            )
        except Exception as exc:
            last_error = _sanitize_llm_error(exc)
            if not _exception_is_retryable(exc):
                raise _permanent_job_error(job, exc) from exc
        if attempt_index + 1 < LLM_JOB_MAX_ATTEMPTS:
            delay = LLM_JOB_RETRY_DELAYS_SECONDS[attempt_index]
            if delay > 0:
                time.sleep(delay)
    return _LLMJobOutcome(
        normalized_response="",
        raw_response=last_raw_response,
        attempt_count=LLM_JOB_MAX_ATTEMPTS,
        json_repaired=False,
        failed=True,
        error=last_error,
    )


async def _execute_llm_prompt_jobs_async(
    jobs: tuple[_LLMPromptJob, ...],
    async_call: Callable[[str, str], Any],
    concurrent_requests: int,
) -> list[_LLMJobOutcome]:
    semaphore = asyncio.Semaphore(concurrent_requests)

    async def _execute(job: _LLMPromptJob) -> _LLMJobOutcome:
        last_raw_response = ""
        last_error = "LLM request failed"
        for attempt_index in range(LLM_JOB_MAX_ATTEMPTS):
            user_prompt = (
                job.user_prompt
                if attempt_index == 0
                else _retry_user_prompt(job, last_error)
            )
            try:
                async with semaphore:
                    raw_response = str(
                        await async_call(job.system_prompt, user_prompt) or ""
                    )
                last_raw_response = raw_response
                try:
                    normalized_response, json_repaired = _normalize_decision_response(
                        raw_response,
                        job.batch_ids,
                    )
                except ValueError as exc:
                    raise _RetryableModelOutputError(str(exc)) from exc
                return _LLMJobOutcome(
                    normalized_response=normalized_response,
                    raw_response=raw_response,
                    attempt_count=attempt_index + 1,
                    json_repaired=json_repaired,
                    failed=False,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_error = _sanitize_llm_error(exc)
                if not _exception_is_retryable(exc):
                    raise _permanent_job_error(job, exc) from exc
            if attempt_index + 1 < LLM_JOB_MAX_ATTEMPTS:
                delay = LLM_JOB_RETRY_DELAYS_SECONDS[attempt_index]
                if delay > 0:
                    await asyncio.sleep(delay)
        return _LLMJobOutcome(
            normalized_response="",
            raw_response=last_raw_response,
            attempt_count=LLM_JOB_MAX_ATTEMPTS,
            json_repaired=False,
            failed=True,
            error=last_error,
        )

    tasks = [asyncio.create_task(_execute(job)) for job in jobs]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _run_coroutine_sync(coroutine: Any) -> Any:
    """Run a coroutine from ordinary code, including inside an active event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)

    outcome: dict[str, Any] = {}

    def _runner() -> None:
        try:
            outcome["value"] = asyncio.run(coroutine)
        except BaseException as exc:
            outcome["error"] = exc

    worker = threading.Thread(target=_runner, daemon=True)
    worker.start()
    worker.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def _execute_llm_prompt_jobs(
    jobs: list[_LLMPromptJob],
    llm_callable: Callable[[str, str], str],
) -> tuple[list[_LLMJobOutcome], int]:
    """Execute all jobs before their callers parse or commit any response."""
    ordered_jobs = tuple(jobs)
    concurrent_requests = _effective_llm_concurrency(llm_callable)
    async_call = getattr(llm_callable, "async_call", None)
    if concurrent_requests > 1 and callable(async_call):
        outcomes = _run_coroutine_sync(
            _execute_llm_prompt_jobs_async(
                ordered_jobs,
                async_call,
                concurrent_requests,
            )
        )
        return list(outcomes), concurrent_requests

    outcomes = [
        _execute_llm_job_sync(job, llm_callable)
        for job in ordered_jobs
    ]
    return outcomes, 1


def _llm_outcome_metrics(
    outcomes: tuple[_LLMJobOutcome, ...] | list[_LLMJobOutcome],
) -> dict[str, int]:
    return {
        "llm_attempt_count": sum(
            int(outcome.attempt_count) for outcome in outcomes
        ),
        "llm_retry_count": sum(int(outcome.retry_count) for outcome in outcomes),
        "llm_repaired_response_count": sum(
            1 for outcome in outcomes if outcome.json_repaired and not outcome.failed
        ),
        "llm_failed_request_count": sum(
            1 for outcome in outcomes if outcome.failed
        ),
    }


@dataclass
class LayerRunResult:
    """Immutable output for one fully processed layer."""

    layer_id: str
    agent_type: str
    module_id: str
    meeting_graph: nx.Graph
    directed_graph: nx.DiGraph
    meetings: list[MeetingRecord]
    decisions: dict[int, list[HomophilyDecision]]
    movement_history: list[dict[int, tuple[int, int]]]
    movement_status_history: list[dict[str, Any]]
    agent_metadata: dict[int, dict[str, str]]
    final_positions: dict[int, tuple[int, int]]
    steps_taken: int
    metadata: dict[str, Any]
    interaction_logs: list[LLMInteractionLog] = field(default_factory=list)


@dataclass(frozen=True)
class _IsolatedLayerWorkItem:
    """Frozen movement output plus deferred LLM work for one layer."""

    layer_id: str
    layer_index: int
    layer_total: int
    module_id: str
    agent_count: int
    base_result: LayerRunResult
    jobs: tuple[_LLMPromptJob, ...]
    evaluated_agent_ids: tuple[int, ...]
    connection_contract: ConnectionContractSpec


@dataclass(frozen=True)
class _InterLayerOrderWorkItem:
    """Deferred LLM work retained by one independent order executor."""

    executor: Any
    order_index: int
    order_total: int
    jobs: tuple[_LLMPromptJob, ...]
    evaluated_agent_ids: tuple[int, ...]


@dataclass
class SequentialNetworkResult:
    """Aggregate output for ordered end-to-end layer execution."""

    isolated_layer_results: list[LayerRunResult]
    inter_layer_results: list[InterLayerOrderResult]
    metadata: dict[str, Any]


@dataclass
class MovementAssignmentSpec:
    module_id: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class InterLayerOrderSpec:
    order_id: str
    bottom_layer_id: str
    top_layer_id: str
    bottom_movement: MovementAssignmentSpec
    top_movement: MovementAssignmentSpec
    logic_config: dict[str, Any]
    connection_contract: ConnectionContractSpec | None = None
    # Compatibility fields for callers/configurations created before design v2.
    prompt_mode: str = "None"
    prompt_profile: str = ""
    prompt_task: str = ""


@dataclass
class InterLayerEncounterRecord:
    source_agent_id: int
    target_agent_id: int
    step: int


@dataclass
class InterLayerOrderResult:
    order_id: str
    bottom_layer_id: str
    top_layer_id: str
    movement_history: list[dict[int, tuple[int, int]]]
    movement_status_history: list[dict[str, dict[str, Any]]]
    encounters: list[InterLayerEncounterRecord]
    decisions: dict[int, list[HomophilyDecision]]
    directed_graph: nx.DiGraph
    agent_metadata: dict[int, dict[str, str]]
    final_positions: dict[int, tuple[int, int]]
    steps_taken: int
    metadata: dict[str, Any]
    interaction_logs: list[LLMInteractionLog] = field(default_factory=list)


@dataclass(slots=True)
class MovementLayer:
    layer_id: str
    agent_type: str
    module_id: str
    grid_size: int
    subgrid_size: int
    allows_cell_overlap: bool
    agent_ids: list[int]
    grid: np.ndarray
    cell_occupants: dict[tuple[int, int], set[int]]
    positions: dict[int, tuple[int, int]]
    initial_positions: dict[int, tuple[int, int]]


@dataclass
class MovementStepContext:
    grid_size: int
    subgrid_size: int
    step_index: int
    layer_id: str
    layer: MovementLayer
    positions: dict[int, tuple[int, int]]
    initial_positions: dict[int, tuple[int, int]]
    occupancy: np.ndarray
    agent_ids_by_type: dict[str, list[int]]
    agent_types_by_id: dict[int, str]
    rng: random.Random


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class NetworkSandbox:
    """Grid-based network builder supporting ordered per-layer execution."""

    def __init__(self, verbose: bool = True) -> None:
        self._agents: dict[int, AgentRecord] = {}
        self._agents_by_type: dict[str, list[int]] = {}
        self._contracts: dict[str, HomophilyContract] = {}
        self._connection_contracts: dict[str, ConnectionContractSpec] = {}

        self._grid_size: int = 0
        self._layers: dict[str, MovementLayer] = {}
        self._layer_id_by_agent: dict[int, str] = {}
        self._active_layer_order: list[str] = []

        self._met_pairs: set[tuple[int, int]] = set()
        self._meeting_log: list[MeetingRecord] = []
        self._decisions: dict[int, list[HomophilyDecision]] = {}
        self._interaction_logs: list[LLMInteractionLog] = []
        self._llm_concurrent_requests: int = 1
        self._llm_request_count: int = 0
        self._llm_attempt_count: int = 0
        self._llm_retry_count: int = 0
        self._llm_repaired_response_count: int = 0
        self._llm_failed_request_count: int = 0

        self._subgrid_size: int = 0
        self._participating_ids: list[int] = []
        self._movement_assignments: dict[str, dict[str, Any]] = {}
        self._logic_assignments: dict[str, dict[str, Any]] = {}
        self._movement_runtimes: dict[str, Any] = {}
        self._logic_handlers: dict[str, Any] = {}
        self._movement_history: list[dict[int, tuple[int, int]]] = []
        self._movement_status_history: list[dict[str, dict[str, Any]]] = []
        self._movement_complete: bool = False
        self._homophily_complete: bool = False
        self._steps_taken: int = 0
        self._rng: random.Random = random.Random()
        self._verbose: bool = verbose

    def _normalize_logic_assignments(
        self,
        assignment_ids: list[str],
        logic_assignments: dict[str, dict[str, Any]] | None,
        *,
        topology: str,
    ) -> dict[str, dict[str, Any]]:
        raw_assignments = dict(logic_assignments or {})
        normalized: dict[str, dict[str, Any]] = {}
        for assignment_id in assignment_ids:
            normalized[str(assignment_id)] = LOGIC_HANDLER.normalize_logic_config(
                raw_assignments.get(str(assignment_id)),
                topology=topology,
            )
        return normalized

    def _initialize_logic_handlers(self, *, topology: str) -> None:
        self._logic_handlers = {}
        for layer_id in self._layer_ids_in_order():
            self._logic_handlers[layer_id] = LOGIC_HANDLER.LogicHandler(
                self._logic_assignments.get(layer_id),
                topology=topology,
            )

    @staticmethod
    def _meeting_graph_from_pairs(
        agent_ids: list[int],
        met_pairs: set[tuple[int, int]],
    ) -> nx.Graph:
        graph = nx.Graph()
        graph.add_nodes_from(agent_ids)
        graph.add_edges_from(met_pairs)
        return graph

    def _build_layer_logic_snapshot(self, layer_id: str, step_index: int):
        layer = self._layers[layer_id]
        agent_ids = list(layer.agent_ids)
        graph = self._meeting_graph_from_pairs(agent_ids, self._met_pairs)
        return self._logic_handlers[layer_id].build_snapshot(
            topology="isolated",
            layer_agent_counts={layer.layer_id: len(agent_ids)},
            met_pair_count=len(self._met_pairs),
            reachable_pair_capacity=self._reachable_pair_capacity(),
            step_index=step_index,
            graph=graph,
        )

    @staticmethod
    def _logic_stop_reason(logic_handler: Any) -> str:
        enabled_modules = list(
            dict(getattr(logic_handler, "logic_config", {}) or {}).get(
                "enabled_modules",
                [],
            )
            or []
        )
        module_id = str(dict(enabled_modules[0]).get("module_id", "") or "") if enabled_modules else ""
        if module_id == "density":
            return "target_density_reached"
        return "logic_criteria_reached"

    @staticmethod
    def _normalize_connection_contract(
        spec: ConnectionContractSpec | dict[str, Any] | None,
        *,
        default_name: str = "homophily",
    ) -> ConnectionContractSpec:
        if isinstance(spec, ConnectionContractSpec):
            raw_name = spec.name
            include_profiles = spec.include_profiles
            editable_content = spec.editable_content
        else:
            payload = dict(spec or {})
            raw_name = payload.get("name", payload.get("contract_name", default_name))
            include_profiles = payload.get("include_profiles", True)
            editable_content = payload.get(
                "editable_content",
                payload.get("additional_criteria", ""),
            )
        normalized_name = CONTRACT_REGISTRY.validate_contract_spec(
            str(raw_name or default_name),
            str(editable_content or ""),
        )
        return ConnectionContractSpec(
            name=normalized_name,
            include_profiles=(
                bool(include_profiles)
                if normalized_name not in _NO_PROMPT_CONTRACT_NAMES
                else False
            ),
            editable_content=str(editable_content or "").strip(),
        )

    @staticmethod
    def _legacy_connection_contract(
        *,
        prompt_mode: str,
        prompt_profile: str,
        prompt_task: str,
    ) -> ConnectionContractSpec:
        raw_mode = str(prompt_mode or "None").strip()
        normalized_mode = {
            "None": "no_llm",
            "none": "no_llm",
            "manual": "custom",
        }.get(raw_mode, raw_mode.lower())
        editable_content = ""
        if normalized_mode == "custom":
            legacy_parts = [
                part.strip()
                for part in (str(prompt_profile or ""), str(prompt_task or ""))
                if part.strip()
            ]
            editable_content = "\n\n".join(legacy_parts)
        return NetworkSandbox._normalize_connection_contract(
            ConnectionContractSpec(
                name=normalized_mode,
                include_profiles=True,
                editable_content=editable_content,
            ),
            default_name="no_llm",
        )

    @staticmethod
    def _materialize_contract(
        agent_type: str,
        spec: ConnectionContractSpec,
        *,
        topology: str,
    ) -> HomophilyContract:
        normalized = NetworkSandbox._normalize_connection_contract(spec)
        if normalized.name in _NO_PROMPT_CONTRACT_NAMES:
            raise ValueError(
                "No-LLM and no-network connection policies do not materialize prompts."
            )
        payload = CONTRACT_REGISTRY.get_contract(topology, normalized.name)
        return HomophilyContract(
            agent_type=str(agent_type),
            system_prompt_template=str(payload["system"]),
            user_prompt_template=str(payload["prompt"]),
            contract_name=normalized.name,
            include_profiles=normalized.include_profiles,
            editable_content=normalized.editable_content,
            fixed_template=True,
        )

    @staticmethod
    def _normalize_inter_layer_spec(spec: InterLayerOrderSpec) -> InterLayerOrderSpec:
        connection_contract = (
            NetworkSandbox._normalize_connection_contract(
                spec.connection_contract,
                default_name="homophily",
            )
            if getattr(spec, "connection_contract", None) is not None
            else NetworkSandbox._legacy_connection_contract(
                prompt_mode=str(getattr(spec, "prompt_mode", "None") or "None"),
                prompt_profile=str(getattr(spec, "prompt_profile", "") or ""),
                prompt_task=str(getattr(spec, "prompt_task", "") or ""),
            )
        )
        return InterLayerOrderSpec(
            order_id=str(spec.order_id),
            bottom_layer_id=str(spec.bottom_layer_id),
            top_layer_id=str(spec.top_layer_id),
            bottom_movement=MovementAssignmentSpec(
                module_id=str(spec.bottom_movement.module_id),
                params=dict(spec.bottom_movement.params or {}),
            ),
            top_movement=MovementAssignmentSpec(
                module_id=str(spec.top_movement.module_id),
                params=dict(spec.top_movement.params or {}),
            ),
            logic_config=copy.deepcopy(dict(getattr(spec, "logic_config", {}) or {})),
            connection_contract=connection_contract,
            prompt_mode=str(getattr(spec, "prompt_mode", "None") or "None"),
            prompt_profile=str(getattr(spec, "prompt_profile", "") or ""),
            prompt_task=str(getattr(spec, "prompt_task", "") or ""),
        )

    # ------------------------------------------------------------------
    # CSV loading
    # ------------------------------------------------------------------

    def _reset_loaded_agents(self) -> None:
        self._agents.clear()
        self._agents_by_type.clear()

    def _load_agent_rows(self, rows: list[dict[str, Any]]) -> dict[str, int]:
        self._reset_loaded_agents()
        for row_num, row in enumerate(rows, start=2):
            try:
                aid = int(row["agent_id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid agent_id at row {row_num}: {row!r}") from exc

            if aid in self._agents:
                raise ValueError(f"Duplicate agent_id {aid} at row {row_num}")

            atype = str(row.get("type", "")).strip()
            if not atype or atype.lower() == "nan":
                raise ValueError(f"Empty type for agent {aid} at row {row_num}")

            profile = str(row.get("profile", "")).strip()
            if not profile or profile.lower() == "nan":
                raise ValueError(f"Empty profile for agent {aid} at row {row_num}")

            rec = AgentRecord(agent_id=aid, agent_type=atype, profile=profile)
            self._agents[aid] = rec
            self._agents_by_type.setdefault(atype, []).append(aid)

        summary = {t: len(ids) for t, ids in self._agents_by_type.items()}
        if self._verbose:
            print(f"[sandbox] Loaded {len(self._agents)} agents: {summary}")
        return summary

    def load_agents(self, csv_path: str | Path) -> dict[str, int]:
        """Parse a CSV with columns ``agent_id``, ``type``, ``profile``.

        Returns a summary ``{type_name: count}``.
        """
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV not found: {path}")

        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            required = {"agent_id", "profile"}
            fields = set(reader.fieldnames or [])
            if not required.issubset(fields) or not ({"agent_type", "type"} & fields):
                raise ValueError(
                    "CSV must contain agent_id, agent_type, and profile; "
                    f"got {reader.fieldnames}"
                )
            rows = list(reader)
            for row in rows:
                row["type"] = row.get("agent_type", row.get("type"))
            return self._load_agent_rows(rows)

    def load_agents_dataframe(self, dataframe: Any) -> dict[str, int]:
        """Load agents from an in-memory dataframe-like object.

        The dataframe must expose ``columns`` and ``to_dict(orient="records")``.
        """
        if dataframe is None:
            raise ValueError("Dataframe is required")

        required = {"agent_id", "profile"}
        columns = set(getattr(dataframe, "columns", []))
        if not required.issubset(columns) or not ({"agent_type", "type"} & columns):
            raise ValueError(
                "Dataframe must contain agent_id, agent_type, and profile; "
                f"got {sorted(columns)}"
            )

        try:
            type_column = "agent_type" if "agent_type" in columns else "type"
            rows = dataframe.loc[:, ["agent_id", type_column, "profile"]].to_dict(orient="records")
            for row in rows:
                row["type"] = row.get(type_column)
        except Exception as exc:
            raise ValueError("Unable to convert dataframe rows into agent records") from exc

        return self._load_agent_rows(rows)

    # ------------------------------------------------------------------
    # Contract registration
    # ------------------------------------------------------------------

    def register_contract(self, contract: HomophilyContract) -> None:
        """Register a :class:`HomophilyContract` for an agent type."""
        tpl = contract.user_prompt_template
        for placeholder in ("{agent_profile}", "{neighbor_list}"):
            if placeholder not in tpl:
                raise ValueError(
                    f"user_prompt_template for '{contract.agent_type}' "
                    f"is missing required placeholder {placeholder}"
                )
        if contract.agent_type not in self._agents_by_type:
            raise ValueError(
                f"No loaded agents of type '{contract.agent_type}'. "
                "Call load_agents() first."
            )
        self._contracts[contract.agent_type] = contract
        if contract.contract_name != "legacy":
            self._connection_contracts[contract.agent_type] = (
                self._normalize_connection_contract(
                    ConnectionContractSpec(
                        name=contract.contract_name,
                        include_profiles=contract.include_profiles,
                        editable_content=contract.editable_content,
                    )
                )
            )
        if self._verbose:
            print(f"[sandbox] Contract registered for '{contract.agent_type}'")

    def register_connection_contract(
        self,
        agent_type: str,
        spec: ConnectionContractSpec | dict[str, Any],
    ) -> None:
        """Register a structured fixed-template contract for one agent type."""
        normalized_agent_type = str(agent_type)
        if normalized_agent_type not in self._agents_by_type:
            raise ValueError(
                f"No loaded agents of type '{normalized_agent_type}'. "
                "Call load_agents() first."
            )
        normalized = self._normalize_connection_contract(spec)
        self._connection_contracts[normalized_agent_type] = normalized
        if normalized.name in _NO_PROMPT_CONTRACT_NAMES:
            self._contracts.pop(normalized_agent_type, None)
        else:
            self._contracts[normalized_agent_type] = self._materialize_contract(
                normalized_agent_type,
                normalized,
                topology="isolated",
            )
        if self._verbose:
            print(
                f"[sandbox] Connection contract registered for "
                f"'{normalized_agent_type}': {normalized.name}"
            )

    # ------------------------------------------------------------------
    # Movement system
    # ------------------------------------------------------------------

    def _layer_ids_in_order(self) -> list[str]:
        return [
            str(layer_id)
            for layer_id in self._active_layer_order
            if str(layer_id) in self._layers
        ]

    def _emit_sequence_progress_event(
        self,
        callback: Callable[[dict[str, Any]], None] | None,
        *,
        kind: str,
        layer_id: str | None = None,
        layer_index: int | None = None,
        layer_total: int | None = None,
        module_id: str | None = None,
        agent_count: int | None = None,
        step_index: int | None = None,
        steps_taken: int | None = None,
        met_pair_count: int | None = None,
        meeting_density: float | None = None,
        total_decisions: int | None = None,
        total_accepted: int | None = None,
        connection_edge_count: int | None = None,
        connection_mode: str | None = None,
        llm_request_count: int | None = None,
        llm_attempt_count: int | None = None,
        llm_retry_count: int | None = None,
        llm_repaired_response_count: int | None = None,
        llm_failed_request_count: int | None = None,
        llm_concurrent_requests: int | None = None,
        ordered_layers: list[dict[str, Any]] | None = None,
        order_id: str | None = None,
        order_index: int | None = None,
        order_total: int | None = None,
        bottom_layer_id: str | None = None,
        top_layer_id: str | None = None,
        bottom_module_id: str | None = None,
        top_module_id: str | None = None,
    ) -> None:
        if callback is None:
            return

        payload: dict[str, Any] = {
            "kind": str(kind),
            "layer_id": str(layer_id) if layer_id is not None else None,
            "layer_index": int(layer_index) if layer_index is not None else None,
            "layer_total": int(layer_total) if layer_total is not None else None,
            "module_id": str(module_id) if module_id is not None else None,
            "agent_count": int(agent_count) if agent_count is not None else None,
            "step_index": int(step_index) if step_index is not None else None,
            "steps_taken": int(steps_taken) if steps_taken is not None else None,
            "met_pair_count": int(met_pair_count) if met_pair_count is not None else None,
            "meeting_density": (
                float(meeting_density) if meeting_density is not None else None
            ),
            "total_decisions": (
                int(total_decisions) if total_decisions is not None else None
            ),
            "total_accepted": (
                int(total_accepted) if total_accepted is not None else None
            ),
            "connection_edge_count": (
                int(connection_edge_count)
                if connection_edge_count is not None
                else None
            ),
            "connection_mode": (
                str(connection_mode) if connection_mode is not None else None
            ),
            "llm_request_count": (
                int(llm_request_count) if llm_request_count is not None else None
            ),
            "llm_attempt_count": (
                int(llm_attempt_count) if llm_attempt_count is not None else None
            ),
            "llm_retry_count": (
                int(llm_retry_count) if llm_retry_count is not None else None
            ),
            "llm_repaired_response_count": (
                int(llm_repaired_response_count)
                if llm_repaired_response_count is not None
                else None
            ),
            "llm_failed_request_count": (
                int(llm_failed_request_count)
                if llm_failed_request_count is not None
                else None
            ),
            "llm_concurrent_requests": (
                int(llm_concurrent_requests)
                if llm_concurrent_requests is not None
                else None
            ),
            "order_id": str(order_id) if order_id is not None else None,
            "order_index": int(order_index) if order_index is not None else None,
            "order_total": int(order_total) if order_total is not None else None,
            "bottom_layer_id": (
                str(bottom_layer_id) if bottom_layer_id is not None else None
            ),
            "top_layer_id": str(top_layer_id) if top_layer_id is not None else None,
            "bottom_module_id": (
                str(bottom_module_id) if bottom_module_id is not None else None
            ),
            "top_module_id": str(top_module_id) if top_module_id is not None else None,
        }
        if ordered_layers is not None:
            payload["ordered_layers"] = list(ordered_layers)
        callback(payload)

    def run_movement(
        self,
        participating_types: list[str],
        grid_size: int,
        max_steps: int = 10_000,
        seed: int | None = None,
        subgrid_size: int | None = None,
        movement_assignments: dict[str, dict[str, Any]] | None = None,
        logic_assignments: dict[str, dict[str, Any]] | None = None,
        movement_progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> int:
        """Run one isolated layer until its logic module is satisfied.

        Parameters
        ----------
        participating_types:
            Exactly one agent type to execute on its own isolated grid.
        grid_size:
            Side length of the square grid.
        max_steps:
            Safety cap to prevent infinite loops.
        seed:
            Optional RNG seed for reproducibility.
        subgrid_size:
            Side length of subgrid zones. Defaults to *grid_size*.
        movement_assignments:
            Mapping of ``agent_type -> {module_id, params}`` describing which
            movement module each type should use.
        logic_assignments:
            Mapping of ``layer_id -> {enabled_modules, operators}`` describing
            the active logic module for this isolated run. When omitted, the
            sandbox uses the default density target.
        movement_progress_callback:
            Optional callback receiving structured progress events during the
            movement phase.

        Returns
        -------
        int
            Number of movement steps taken for the layer.
        """
        normalized_types = [str(agent_type) for agent_type in participating_types]
        if len(normalized_types) != 1:
            raise ValueError(
                "run_movement() only supports exactly one agent type. "
                "Use run_layer_sequence() for ordered multi-layer execution."
            )

        self._subgrid_size = subgrid_size if subgrid_size else grid_size
        self._movement_complete = False
        self._homophily_complete = False
        self._steps_taken = 0
        self._movement_history = []
        self._movement_status_history = []
        self._movement_runtimes = {}
        self._logic_handlers = {}
        self._decisions.clear()
        self._interaction_logs = []
        self._llm_concurrent_requests = 1
        self._llm_request_count = 0
        self._llm_attempt_count = 0
        self._llm_retry_count = 0
        self._llm_repaired_response_count = 0
        self._llm_failed_request_count = 0
        self._rng = random.Random(seed)
        self._layers = {}
        self._layer_id_by_agent = {}
        self._active_layer_order = []

        for t in normalized_types:
            if t not in self._agents_by_type:
                raise ValueError(f"Unknown agent type '{t}'")

        self._movement_assignments = MOVEMENT_REGISTRY.normalize_movement_assignments(
            normalized_types,
            movement_assignments,
        )
        self._logic_assignments = self._normalize_logic_assignments(
            normalized_types,
            logic_assignments,
            topology="isolated",
        )

        self._grid_size = grid_size
        self._met_pairs.clear()
        self._meeting_log.clear()
        self._initialize_layers(normalized_types)
        layer_id = normalized_types[0]
        self._participating_ids = list(self._layers[layer_id].agent_ids)

        self._place_agents(self._layers[layer_id])
        self._initialize_movement_runtimes()
        self._initialize_logic_handlers(topology="isolated")
        self._record_movement_snapshot()
        self._record_movement_status_snapshot(step_index=0)

        self._detect_meetings(step=0)
        density = self._calculate_density()
        reachable_pairs = self._reachable_pair_capacity()
        layer_ids = self._layer_ids_in_order()
        logic_handler = self._logic_handlers[layer_id]
        logic_snapshot = self._build_layer_logic_snapshot(layer_id, 0)
        logic_handler.compute(logic_snapshot)
        terminated = logic_handler.should_terminate(logic_snapshot)
        self._emit_movement_progress_event(
            movement_progress_callback,
            kind="movement_started",
            step_index=0,
            max_steps=max_steps,
            met_pair_count=len(self._met_pairs),
            density=density,
            layer_total=len(layer_ids),
            ordered_layers=[
                {
                    "layer_id": layer.layer_id,
                    "module_id": layer.module_id,
                    "agent_count": len(layer.agent_ids),
                }
                for layer in (self._layers[layer_id] for layer_id in layer_ids)
            ],
        )

        step = 0
        while reachable_pairs > 0 and not terminated and step < max_steps:
            step += 1
            self._emit_movement_progress_event(
                movement_progress_callback,
                kind="step_started",
                step_index=step,
                max_steps=max_steps,
                met_pair_count=len(self._met_pairs),
                density=density,
                layer_total=len(layer_ids),
            )
            self._move_all_agents(
                step_index=step,
                movement_progress_callback=movement_progress_callback,
                max_steps=max_steps,
            )
            new_meetings = self._detect_meetings(step)
            self._record_movement_snapshot()
            self._record_movement_status_snapshot(step_index=step)
            density = self._calculate_density()
            logic_snapshot = self._build_layer_logic_snapshot(layer_id, step)
            logic_handler.compute(logic_snapshot)
            terminated = logic_handler.should_terminate(logic_snapshot)
            self._emit_movement_progress_event(
                movement_progress_callback,
                kind="step_completed",
                step_index=step,
                max_steps=max_steps,
                new_meetings=new_meetings,
                met_pair_count=len(self._met_pairs),
                density=density,
                layer_total=len(layer_ids),
            )
            if self._verbose and step % 50 == 0:
                print(
                    f"[sandbox] step {step}: density={density:.4f} "
                    f"logic_stop={terminated} meetings={len(self._met_pairs)} "
                    f"new={new_meetings}"
                )

        if step >= max_steps and not terminated:
            print(
                f"[sandbox][WARN] max_steps ({max_steps}) reached. "
                f"density={density:.4f} and logic criteria remain unsatisfied"
            )

        self._steps_taken = step
        self._movement_complete = True
        stop_reason = self._logic_stop_reason(logic_handler)
        if reachable_pairs <= 0:
            stop_reason = "no_reachable_pairs"
        elif step >= max_steps and not terminated:
            stop_reason = "max_steps_reached"
        self._emit_movement_progress_event(
            movement_progress_callback,
            kind="movement_completed",
            step_index=step,
            max_steps=max_steps,
            met_pair_count=len(self._met_pairs),
            density=density,
            layer_total=len(layer_ids),
            stop_reason=stop_reason,
        )

        if self._verbose:
            print(
                f"[sandbox] Movement complete in {step} steps. "
                f"density={density:.4f} met_pairs={len(self._met_pairs)} "
                f"stop={stop_reason}"
            )
        return step

    def _initialize_layers(self, participating_types: list[str]) -> None:
        capacity = self._grid_size * self._grid_size
        self._layers = {}
        self._layer_id_by_agent = {}
        self._active_layer_order = []

        for agent_type in participating_types:
            layer_id = str(agent_type)
            agent_ids = list(self._agents_by_type.get(agent_type, []))
            if len(agent_ids) > capacity * 0.5:
                raise ValueError(
                    f"Too many agents ({len(agent_ids)}) for layer '{layer_id}' on grid "
                    f"{self._grid_size}x{self._grid_size} (max 50% = {int(capacity * 0.5)})"
                )

            assignment = self._movement_assignments[layer_id]
            module_id = str(assignment["module_id"])
            layer = MovementLayer(
                layer_id=layer_id,
                agent_type=str(agent_type),
                module_id=module_id,
                grid_size=self._grid_size,
                subgrid_size=self._subgrid_size,
                allows_cell_overlap=self._module_allows_overlap(module_id),
                agent_ids=agent_ids,
                grid=np.zeros((self._grid_size, self._grid_size), dtype=int),
                cell_occupants={},
                positions={},
                initial_positions={},
            )
            self._layers[layer_id] = layer
            self._active_layer_order.append(layer_id)
            for agent_id in agent_ids:
                self._layer_id_by_agent[agent_id] = layer_id

    # --- placement ---
    def _place_agents(self, layer: MovementLayer) -> None:
        """Place agents on random empty cells inside one isolated layer grid."""
        layer.positions.clear()
        layer.initial_positions.clear()
        layer.cell_occupants.clear()
        layer.grid.fill(0)
        grid_size = int(layer.grid_size)

        for aid in layer.agent_ids:
            while True:
                r = self._rng.randint(0, grid_size - 1)
                c = self._rng.randint(0, grid_size - 1)
                if layer.grid[r, c] == 0:
                    break
            layer.cell_occupants[(r, c)] = {aid}
            layer.grid[r, c] = aid
            layer.positions[aid] = (r, c)
            layer.initial_positions[aid] = (r, c)

    # --- movement ---

    def _record_movement_snapshot(self) -> None:
        """Store a full copy of current agent positions for replay."""
        self._movement_history.append(self._flatten_positions())

    def _emit_movement_progress_event(
        self,
        callback: Callable[[dict[str, Any]], None] | None,
        *,
        kind: str,
        step_index: int,
        max_steps: int,
        layer_id: str | None = None,
        layer_index: int | None = None,
        layer_total: int | None = None,
        module_id: str | None = None,
        agent_count: int | None = None,
        met_pair_count: int | None = None,
        new_meetings: int | None = None,
        density: float | None = None,
        ordered_layers: list[dict[str, Any]] | None = None,
        stop_reason: str | None = None,
    ) -> None:
        if callback is None:
            return

        payload: dict[str, Any] = {
            "kind": str(kind),
            "step_index": int(step_index),
            "max_steps": int(max_steps),
            "layer_id": str(layer_id) if layer_id is not None else None,
            "layer_index": int(layer_index) if layer_index is not None else None,
            "layer_total": int(layer_total) if layer_total is not None else None,
            "module_id": str(module_id) if module_id is not None else None,
            "agent_count": int(agent_count) if agent_count is not None else None,
            "met_pair_count": int(met_pair_count) if met_pair_count is not None else None,
            "new_meetings": int(new_meetings) if new_meetings is not None else None,
            "density": float(density) if density is not None else None,
        }
        if ordered_layers is not None:
            payload["ordered_layers"] = list(ordered_layers)
        if stop_reason is not None:
            payload["stop_reason"] = str(stop_reason)
        callback(payload)

    def _flatten_positions(self) -> dict[int, tuple[int, int]]:
        positions: dict[int, tuple[int, int]] = {}
        for layer_id in self._layer_ids_in_order():
            layer = self._layers[layer_id]
            for agent_id, position in layer.positions.items():
                positions[int(agent_id)] = tuple(position)
        return positions

    def _is_layer_cell_occupied(self, layer: MovementLayer, row_idx: int, col_idx: int) -> bool:
        return bool(layer.cell_occupants.get((row_idx, col_idx)))

    def _set_layer_grid_cell_from_occupants(
        self,
        layer: MovementLayer,
        row_idx: int,
        col_idx: int,
    ) -> None:
        occupants = layer.cell_occupants.get((row_idx, col_idx))
        if not occupants:
            layer.grid[row_idx, col_idx] = 0
        else:
            # Keep grid compatibility for modules expecting a single occupant id.
            layer.grid[row_idx, col_idx] = min(occupants)

    def _remove_agent_from_layer_cell(
        self,
        layer: MovementLayer,
        agent_id: int,
        row_idx: int,
        col_idx: int,
    ) -> None:
        cell_key = (row_idx, col_idx)
        occupants = layer.cell_occupants.get(cell_key)
        if not occupants:
            return
        occupants.discard(agent_id)
        if occupants:
            layer.cell_occupants[cell_key] = occupants
        else:
            layer.cell_occupants.pop(cell_key, None)
        self._set_layer_grid_cell_from_occupants(layer, row_idx, col_idx)

    def _add_agent_to_layer_cell(
        self,
        layer: MovementLayer,
        agent_id: int,
        row_idx: int,
        col_idx: int,
    ) -> None:
        cell_key = (row_idx, col_idx)
        occupants = layer.cell_occupants.get(cell_key)
        if occupants is None:
            layer.cell_occupants[cell_key] = {agent_id}
        else:
            occupants.add(agent_id)
            layer.cell_occupants[cell_key] = occupants
        self._set_layer_grid_cell_from_occupants(layer, row_idx, col_idx)

    def _module_allows_overlap(self, module_id: str) -> bool:
        if hasattr(MOVEMENT_REGISTRY, "module_allows_cell_overlap"):
            return bool(MOVEMENT_REGISTRY.module_allows_cell_overlap(module_id))
        module_spec = MOVEMENT_REGISTRY.get_movement_module_spec(module_id)
        return bool(getattr(module_spec, "allows_cell_overlap", False))

    def _register_meeting_pair(self, agent_a: int, agent_b: int, step: int) -> bool:
        if agent_a == agent_b:
            return False
        pair = (min(agent_a, agent_b), max(agent_a, agent_b))
        if pair in self._met_pairs:
            return False
        self._met_pairs.add(pair)
        self._meeting_log.append(MeetingRecord(agent_a=pair[0], agent_b=pair[1], step=step))
        return True

    def _initialize_movement_runtimes(self) -> None:
        self._movement_runtimes = {}
        for layer_id in self._layer_ids_in_order():
            layer = self._layers[layer_id]
            assignment = self._movement_assignments[layer.agent_type]
            self._movement_runtimes[layer_id] = MOVEMENT_REGISTRY.build_movement_runtime(
                assignment["module_id"],
                layer.agent_type,
                assignment["params"],
                list(layer.agent_ids),
                dict(layer.initial_positions),
            )

    def _build_movement_context(self, step_index: int, layer_id: str) -> MovementStepContext:
        layer = self._layers[layer_id]
        return MovementStepContext(
            grid_size=layer.grid_size,
            subgrid_size=layer.subgrid_size,
            step_index=int(step_index),
            layer_id=layer.layer_id,
            layer=layer,
            positions=layer.positions,
            initial_positions=layer.initial_positions,
            occupancy=layer.grid,
            agent_ids_by_type={layer.agent_type: list(layer.agent_ids)},
            agent_types_by_id={agent_id: layer.agent_type for agent_id in layer.agent_ids},
            rng=self._rng,
        )

    @staticmethod
    def _coerce_move_delta(move_delta: Any) -> tuple[int, int]:
        if move_delta is None:
            return (0, 0)
        if not isinstance(move_delta, (tuple, list)) or len(move_delta) != 2:
            raise ValueError(f"Invalid move delta returned by movement module: {move_delta!r}")
        return (int(move_delta[0]), int(move_delta[1]))

    def _record_movement_status_snapshot(self, step_index: int) -> None:
        status_snapshot: dict[str, dict[str, Any]] = {}
        for layer_id in self._layer_ids_in_order():
            layer = self._layers[layer_id]
            context = self._build_movement_context(step_index, layer_id)
            runtime = self._movement_runtimes[layer_id]
            status_payload = dict(runtime.export_status(context) or {})
            status_payload.setdefault("module_id", layer.module_id)
            status_payload.setdefault("layer_id", layer.layer_id)
            status_payload.setdefault("agent_type", layer.agent_type)
            status_snapshot[layer_id] = status_payload
        self._movement_status_history.append(status_snapshot)

    def _move_all_agents(
        self,
        step_index: int,
        movement_progress_callback: Callable[[dict[str, Any]], None] | None = None,
        max_steps: int | None = None,
    ) -> None:
        """Move every participating agent one step through its own layer runtime."""
        layer_ids = self._layer_ids_in_order()
        layer_total = len(layer_ids)
        progress_max_steps = int(max_steps if max_steps is not None else step_index)

        for layer_index, layer_id in enumerate(layer_ids, start=1):
            layer = self._layers[layer_id]
            self._emit_movement_progress_event(
                movement_progress_callback,
                kind="layer_started",
                step_index=step_index,
                max_steps=progress_max_steps,
                layer_id=layer_id,
                layer_index=layer_index,
                layer_total=layer_total,
                module_id=layer.module_id,
                agent_count=len(layer.agent_ids),
                met_pair_count=len(self._met_pairs),
                density=self._calculate_density(),
            )
            context = self._build_movement_context(step_index, layer_id)
            runtime = self._movement_runtimes[layer_id]
            runtime.begin_step(context)

            order = list(layer.agent_ids)
            self._rng.shuffle(order)

            for aid in order:
                dr, dc = self._coerce_move_delta(runtime.propose_move(aid, context))
                if dr == 0 and dc == 0:
                    continue

                r, c = layer.positions[aid]
                nr, nc = r + dr, c + dc

                if not (0 <= nr < layer.grid_size and 0 <= nc < layer.grid_size):
                    continue
                if not layer.allows_cell_overlap and self._is_layer_cell_occupied(layer, nr, nc):
                    continue

                self._remove_agent_from_layer_cell(layer, aid, r, c)
                self._add_agent_to_layer_cell(layer, aid, nr, nc)
                layer.positions[aid] = (nr, nc)

            self._emit_movement_progress_event(
                movement_progress_callback,
                kind="layer_completed",
                step_index=step_index,
                max_steps=progress_max_steps,
                layer_id=layer_id,
                layer_index=layer_index,
                layer_total=layer_total,
                module_id=layer.module_id,
                agent_count=len(layer.agent_ids),
                met_pair_count=len(self._met_pairs),
                density=self._calculate_density(),
            )

    # --- neighbour detection ---

    def _detect_meetings(self, step: int) -> int:
        """Scan Moore neighbourhood for new mutual meetings.

        Returns the number of *new* pairs detected this step.
        """
        new_count = 0

        for layer_id in self._layer_ids_in_order():
            layer = self._layers[layer_id]

            # Same-cell meetings: any pair co-located in one cell.
            for occupants in layer.cell_occupants.values():
                if len(occupants) < 2:
                    continue
                for agent_a, agent_b in itertools.combinations(sorted(occupants), 2):
                    if self._register_meeting_pair(agent_a, agent_b, step):
                        new_count += 1

            for aid in layer.agent_ids:
                r, c = layer.positions[aid]
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < layer.grid_size and 0 <= nc < layer.grid_size:
                            for neighbour in layer.cell_occupants.get((nr, nc), set()):
                                if neighbour == aid:
                                    continue
                                if self._register_meeting_pair(aid, neighbour, step):
                                    new_count += 1
        return new_count

    # --- density ---

    def _reachable_pair_capacity(self) -> int:
        return sum(math.comb(len(layer.agent_ids), 2) for layer in self._layers.values())

    def _calculate_density(self) -> float:
        if not self._participating_ids:
            return 0.0
        reachable_pairs = self._reachable_pair_capacity()
        if reachable_pairs <= 0:
            return 0.0
        return len(self._met_pairs) / reachable_pairs

    # ------------------------------------------------------------------
    # Homophily evaluation
    # ------------------------------------------------------------------

    def _planned_homophily_request_count(self, batch_size: int) -> int:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        meeting_graph = nx.Graph()
        meeting_graph.add_nodes_from(self._participating_ids)
        meeting_graph.add_edges_from(self._met_pairs)
        return sum(
            math.ceil(meeting_graph.degree(agent_id) / batch_size)
            for agent_id in self._participating_ids
            if meeting_graph.degree(agent_id) > 0
            and self._contracts.get(self._agents[agent_id].agent_type) is not None
        )

    def _prepare_homophily_jobs(
        self,
        batch_size: int,
        *,
        scope_kind: str = "direct",
        scope_id: str = "",
        scope_index: int = 0,
    ) -> tuple[list[_LLMPromptJob], list[int]]:
        """Build deterministic isolated-layer prompt jobs without executing them."""
        if not self._movement_complete:
            raise RuntimeError("run_movement() must complete before homophily preparation")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        meeting_graph = nx.Graph()
        meeting_graph.add_nodes_from(self._participating_ids)
        meeting_graph.add_edges_from(self._met_pairs)

        jobs: list[_LLMPromptJob] = []
        evaluated_agent_ids: list[int] = []
        for aid in self._participating_ids:
            agent = self._agents[aid]
            contract = self._contracts.get(agent.agent_type)
            if contract is None:
                if self._verbose:
                    print(
                        f"[sandbox][WARN] No contract for type "
                        f"'{agent.agent_type}', skipping agent {aid}"
                    )
                continue

            neighbours = list(meeting_graph.neighbors(aid))
            if not neighbours:
                continue
            evaluated_agent_ids.append(int(aid))

            for batch_start in range(0, len(neighbours), batch_size):
                batch_ids = neighbours[batch_start : batch_start + batch_size]
                batch_agents = [self._agents[nid] for nid in batch_ids]
                system_prompt, user_prompt = self._format_batch_prompt(
                    agent,
                    batch_agents,
                    contract,
                )
                jobs.append(
                    _LLMPromptJob(
                        job_index=len(jobs),
                        batch_index=(batch_start // batch_size) + 1,
                        agent_id=int(aid),
                        batch_ids=tuple(int(batch_id) for batch_id in batch_ids),
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        scope_kind=str(scope_kind),
                        scope_id=str(scope_id),
                        scope_index=int(scope_index),
                    )
                )
        return jobs, evaluated_agent_ids

    def _parse_homophily_responses(
        self,
        jobs: tuple[_LLMPromptJob, ...] | list[_LLMPromptJob],
        outcomes: tuple[_LLMJobOutcome, ...] | list[_LLMJobOutcome],
        evaluated_agent_ids: tuple[int, ...] | list[int],
    ) -> tuple[dict[int, list[HomophilyDecision]], list[LLMInteractionLog]]:
        """Parse a complete response set without mutating live layer state."""
        if len(jobs) != len(outcomes):
            raise RuntimeError(
                f"LLM response count mismatch: jobs={len(jobs)} "
                f"responses={len(outcomes)}"
            )

        pending_decisions = {
            int(agent_id): [] for agent_id in evaluated_agent_ids
        }
        pending_logs: list[LLMInteractionLog] = []
        for job, outcome in zip(jobs, outcomes):
            pending_logs.append(
                LLMInteractionLog(
                    agent_id=job.agent_id,
                    input_prompt=self._combine_input_prompt(
                        job.system_prompt,
                        job.user_prompt,
                    ),
                    output_prompt=str(outcome.raw_response or ""),
                    normalized_output_prompt=str(
                        outcome.normalized_response or ""
                    ),
                    attempt_count=int(outcome.attempt_count),
                    retry_count=int(outcome.retry_count),
                    json_repaired=bool(outcome.json_repaired),
                    failed=bool(outcome.failed),
                    exhausted=bool(outcome.failed),
                    error=str(outcome.error or ""),
                )
            )
            pending_decisions.setdefault(job.agent_id, []).extend(
                self._parse_llm_response(
                    outcome.normalized_response,
                    list(job.batch_ids),
                    source_id=job.agent_id,
                )
            )
        return pending_decisions, pending_logs

    def run_homophily(
        self,
        llm_callable: Callable[[str, str], str],
        batch_size: int = 20,
    ) -> None:
        """Evaluate met pairs through LLM-based homophily using contracts.

        Parameters
        ----------
        llm_callable:
            ``(system_prompt, user_prompt) -> response_text``
        batch_size:
            Number of neighbours evaluated per LLM call.
        """
        if not self._movement_complete:
            raise RuntimeError("run_movement() must complete before run_homophily()")

        self._decisions.clear()
        self._interaction_logs = []
        self._homophily_complete = False
        self._llm_concurrent_requests = _effective_llm_concurrency(llm_callable)
        self._llm_request_count = 0
        self._llm_attempt_count = 0
        self._llm_retry_count = 0
        self._llm_repaired_response_count = 0
        self._llm_failed_request_count = 0
        jobs, evaluated_agent_ids = self._prepare_homophily_jobs(batch_size)

        self._llm_request_count = len(jobs)
        outcomes, self._llm_concurrent_requests = _execute_llm_prompt_jobs(
            jobs,
            llm_callable,
        )
        outcome_metrics = _llm_outcome_metrics(outcomes)
        self._llm_attempt_count = outcome_metrics["llm_attempt_count"]
        self._llm_retry_count = outcome_metrics["llm_retry_count"]
        self._llm_repaired_response_count = outcome_metrics[
            "llm_repaired_response_count"
        ]
        self._llm_failed_request_count = outcome_metrics[
            "llm_failed_request_count"
        ]
        pending_decisions, pending_logs = self._parse_homophily_responses(
            jobs,
            outcomes,
            evaluated_agent_ids,
        )
        self._decisions = pending_decisions
        self._interaction_logs = pending_logs

        self._homophily_complete = True
        if self._verbose:
            total = sum(len(d) for d in self._decisions.values())
            accepted = sum(
                1 for dlist in self._decisions.values() for d in dlist if d.accepted
            )
            print(
                f"[sandbox] Homophily complete. "
                f"decisions={total} accepted={accepted}"
            )

    # --- prompt formatting ---

    def _format_batch_prompt(
        self,
        agent: AgentRecord,
        neighbours: list[AgentRecord],
        contract: HomophilyContract,
    ) -> tuple[str, str]:
        """Fill contract templates. Returns ``(system_prompt, user_prompt)``."""
        include_profiles = bool(getattr(contract, "include_profiles", True))

        def _prompt_json(value: Any) -> str:
            # Keep XML-like delimiters inert even when profiles or researcher
            # criteria contain text such as ``</profile>``. JSON escape
            # sequences remain literal data for the model and are not parsed as
            # fixed prompt markup.
            return (
                json.dumps(
                    value,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                .replace("<", "\\u003c")
                .replace(">", "\\u003e")
                .replace("&", "\\u0026")
            )

        neighbour_lines = "\n".join(
            _prompt_json(
                {
                    "position": i,
                    "agent_id": int(neighbour.agent_id),
                    **(
                        {"profile": str(neighbour.profile)}
                        if include_profiles
                        else {}
                    ),
                },
            )
            for i, neighbour in enumerate(neighbours, 1)
        )
        mapping = {
            "agent_id": str(agent.agent_id),
            "agent_profile": (
                _prompt_json(str(agent.profile))
                if include_profiles
                else "null"
            ),
            "include_profiles": "true" if include_profiles else "false",
            "neighbor_list": neighbour_lines,
            "neighbor_count": str(len(neighbours)),
            "editable_content": _prompt_json(
                str(getattr(contract, "editable_content", "") or "")
            ),
        }
        if bool(getattr(contract, "fixed_template", False)):
            sys_prompt = str(contract.system_prompt_template)
            usr_prompt = CONTRACT_REGISTRY.render_contract_text(
                contract.user_prompt_template,
                mapping,
            )
        else:
            # Backward-compatible path for existing programmatic callers.
            legacy_mapping = {
                "agent_profile": str(agent.profile) if include_profiles else "",
                "neighbor_list": neighbour_lines,
                "neighbor_count": str(len(neighbours)),
            }
            sys_prompt = contract.system_prompt_template.format_map(legacy_mapping)
            usr_prompt = contract.user_prompt_template.format_map(legacy_mapping)
        return sys_prompt, usr_prompt

    @staticmethod
    def _combine_input_prompt(system_prompt: str, user_prompt: str) -> str:
        return (
            f"System Prompt:\n{str(system_prompt or '').strip()}\n\n"
            f"User Prompt:\n{str(user_prompt or '').strip()}"
        )

    # --- response parsing ---

    @staticmethod
    def _parse_llm_response(
        raw: str,
        expected_ids: list[int],
        source_id: int,
    ) -> list[HomophilyDecision]:
        """Extract homophily decisions from an LLM JSON response.

        Only expected IDs with an exact yes/no value are honored. Agents
        missing from the response, malformed entries, and duplicate entries
        default to ``accepted=False``.
        """
        decisions_map: dict[int, HomophilyDecision] = {}
        duplicate_ids: set[int] = set()

        # Try to extract a JSON array from the response
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            try:
                items = json.loads(match.group())
                if isinstance(items, list):
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        tid = item.get("agent_id")
                        resp = str(item.get("response", "no")).strip().lower()
                        reasoning = str(item.get("reasoning", ""))
                        if tid is None:
                            continue
                        if isinstance(tid, bool):
                            continue
                        if isinstance(tid, int):
                            normalized_id = tid
                        elif isinstance(tid, str) and re.fullmatch(
                            r"-?\d+", tid.strip()
                        ):
                            normalized_id = int(tid.strip())
                        else:
                            continue
                        if normalized_id not in expected_ids or resp not in {"yes", "no"}:
                            continue
                        if normalized_id in decisions_map:
                            duplicate_ids.add(normalized_id)
                            continue
                        decisions_map[normalized_id] = HomophilyDecision(
                                source_agent_id=source_id,
                                target_agent_id=normalized_id,
                                accepted=(resp == "yes"),
                                reasoning=reasoning,
                            )
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

        # Fill in missing with default rejected
        for tid in expected_ids:
            if tid in duplicate_ids:
                decisions_map[tid] = HomophilyDecision(
                    source_agent_id=source_id,
                    target_agent_id=tid,
                    accepted=False,
                    reasoning="(duplicate response rejected)",
                )
            elif tid not in decisions_map:
                decisions_map[tid] = HomophilyDecision(
                    source_agent_id=source_id,
                    target_agent_id=tid,
                    accepted=False,
                    reasoning="(no response parsed)",
                )

        return [decisions_map[tid] for tid in expected_ids]

    # ------------------------------------------------------------------
    # Result packaging
    # ------------------------------------------------------------------

    def build_layer_result(self) -> LayerRunResult:
        """Package the current layer state into an immutable layer result."""
        if not self._movement_complete:
            raise RuntimeError("run_movement() must complete before build_layer_result()")
        layer_ids = self._layer_ids_in_order()
        if len(layer_ids) != 1:
            raise RuntimeError(
                "build_layer_result() requires exactly one active layer. "
                "Use run_layer_sequence() to execute multiple layers."
            )

        layer_id = layer_ids[0]
        layer = self._layers[layer_id]

        meeting_graph = nx.Graph()
        meeting_graph.add_nodes_from(self._participating_ids)
        meeting_graph.add_edges_from(self._met_pairs)

        directed_graph = nx.DiGraph()
        directed_graph.add_nodes_from(self._participating_ids)
        for dlist in self._decisions.values():
            for d in dlist:
                if d.accepted:
                    directed_graph.add_edge(
                        d.source_agent_id,
                        d.target_agent_id,
                        reasoning=str(d.reasoning or ""),
                    )

        final_positions = dict(layer.positions)
        reachable_pair_capacity = math.comb(len(layer.agent_ids), 2)

        agent_metadata = {
            aid: {
                "type": self._agents[aid].agent_type,
                "profile": self._agents[aid].profile,
                "movement_module": str(layer.module_id),
                "movement_layer": str(layer_id),
            }
            for aid in self._participating_ids
        }

        total_decisions = sum(len(d) for d in self._decisions.values())
        total_accepted = sum(
            1 for dlist in self._decisions.values() for d in dlist if d.accepted
        )
        meeting_density = (
            len(self._met_pairs) / reachable_pair_capacity
            if reachable_pair_capacity > 0
            else 0.0
        )
        logic_handler = self._logic_handlers.get(layer_id)
        logic_status = (
            logic_handler.export_status()
            if logic_handler is not None
            else {}
        )

        metadata = {
            "layer_id": layer_id,
            "agent_type": layer.agent_type,
            "module_id": layer.module_id,
            "grid_size": self._grid_size,
            "subgrid_size": self._subgrid_size,
            "agent_count": len(self._participating_ids),
            "meeting_density": meeting_density,
            "met_pair_count": len(self._met_pairs),
            "steps_taken": self._steps_taken,
            "total_decisions": total_decisions,
            "total_accepted": total_accepted,
            "llm_request_count": self._llm_request_count,
            "llm_attempt_count": self._llm_attempt_count,
            "llm_retry_count": self._llm_retry_count,
            "llm_repaired_response_count": self._llm_repaired_response_count,
            "llm_failed_request_count": self._llm_failed_request_count,
            "llm_concurrent_requests": self._llm_concurrent_requests,
            "movement_assignments": dict(self._movement_assignments),
            "logic_config": copy.deepcopy(self._logic_assignments.get(layer_id, {})),
            "logic_status": logic_status,
            "density_basis": "reachable_intra_layer_pairs",
            "reachable_pair_capacity": reachable_pair_capacity,
            "acceptance_rate": (
                total_accepted / total_decisions if total_decisions else 0.0
            ),
        }

        return LayerRunResult(
            layer_id=layer_id,
            agent_type=layer.agent_type,
            module_id=layer.module_id,
            meeting_graph=meeting_graph,
            directed_graph=directed_graph,
            meetings=list(self._meeting_log),
            decisions=dict(self._decisions),
            movement_history=[dict(snapshot) for snapshot in self._movement_history],
            movement_status_history=[
                dict(snapshot.get(layer_id, {}) or {})
                for snapshot in self._movement_status_history
            ],
            agent_metadata=agent_metadata,
            final_positions=final_positions,
            steps_taken=self._steps_taken,
            metadata=metadata,
            interaction_logs=list(self._interaction_logs),
        )

    @staticmethod
    def _finalize_deferred_layer_result(
        base_result: LayerRunResult,
        decisions: dict[int, list[HomophilyDecision]],
        interaction_logs: list[LLMInteractionLog],
        *,
        connection_contract: ConnectionContractSpec,
        llm_request_count: int,
        llm_concurrent_requests: int,
        llm_metrics: dict[str, int],
    ) -> LayerRunResult:
        """Attach an atomically parsed LLM result to frozen movement output."""
        directed_graph = nx.DiGraph()
        directed_graph.add_nodes_from(base_result.directed_graph.nodes())
        for decision_list in decisions.values():
            for decision in decision_list:
                if decision.accepted:
                    directed_graph.add_edge(
                        decision.source_agent_id,
                        decision.target_agent_id,
                        reasoning=str(decision.reasoning or ""),
                    )

        total_decisions = sum(
            len(decision_list) for decision_list in decisions.values()
        )
        total_accepted = sum(
            1
            for decision_list in decisions.values()
            for decision in decision_list
            if decision.accepted
        )
        metadata = dict(base_result.metadata)
        metadata.update(
            {
                "total_decisions": total_decisions,
                "total_accepted": total_accepted,
                "llm_request_count": int(llm_request_count),
                "llm_attempt_count": int(
                    llm_metrics.get("llm_attempt_count", 0) or 0
                ),
                "llm_retry_count": int(
                    llm_metrics.get("llm_retry_count", 0) or 0
                ),
                "llm_repaired_response_count": int(
                    llm_metrics.get("llm_repaired_response_count", 0) or 0
                ),
                "llm_failed_request_count": int(
                    llm_metrics.get("llm_failed_request_count", 0) or 0
                ),
                "llm_concurrent_requests": int(llm_concurrent_requests),
                "llm_scheduling_mode": "global_phase_pool",
                "contract_name": connection_contract.name,
                "connection_mode": "llm",
                "include_profiles": connection_contract.include_profiles,
                "connection_edge_count": directed_graph.number_of_edges(),
                "acceptance_rate": (
                    total_accepted / total_decisions
                    if total_decisions
                    else 0.0
                ),
            }
        )
        return replace(
            base_result,
            directed_graph=directed_graph,
            decisions={
                int(agent_id): list(decision_list)
                for agent_id, decision_list in decisions.items()
            },
            metadata=metadata,
            interaction_logs=list(interaction_logs),
        )

    @staticmethod
    def _finalize_no_llm_layer_result(
        base_result: LayerRunResult,
        connection_contract: ConnectionContractSpec,
    ) -> LayerRunResult:
        """Turn every isolated encounter into two directed edges without decisions."""
        directed_graph = nx.DiGraph()
        directed_graph.add_nodes_from(base_result.meeting_graph.nodes())
        for agent_a, agent_b in base_result.meeting_graph.edges():
            attrs = {
                "connection_basis": "spatial_encounter",
                "llm_evaluated": False,
            }
            directed_graph.add_edge(agent_a, agent_b, **attrs)
            directed_graph.add_edge(agent_b, agent_a, **attrs)
        metadata = dict(base_result.metadata)
        metadata.update(
            {
                "contract_name": connection_contract.name,
                "connection_mode": "encounter_bidirectional",
                "include_profiles": False,
                "connection_edge_count": directed_graph.number_of_edges(),
                "total_decisions": 0,
                "total_accepted": 0,
                "llm_request_count": 0,
                "llm_attempt_count": 0,
                "llm_retry_count": 0,
                "llm_repaired_response_count": 0,
                "llm_failed_request_count": 0,
                "llm_concurrent_requests": 0,
                "llm_scheduling_mode": "not_applicable",
                "acceptance_rate": None,
            }
        )
        return replace(
            base_result,
            directed_graph=directed_graph,
            decisions={},
            metadata=metadata,
            interaction_logs=[],
        )

    @staticmethod
    def _standalone_positions(agent_ids: list[int], grid_size: int) -> dict[int, tuple[int, int]]:
        """Display-only layout; disconnected populations have no grid capacity limit."""
        side = max(1, math.ceil(math.sqrt(len(agent_ids))))
        scale = max(int(grid_size) - 1, 0) / max(side - 1, 1)
        return {
            agent_id: (round((index // side) * scale), round((index % side) * scale))
            for index, agent_id in enumerate(agent_ids)
        }

    def build_standalone_layer_result(self, layer_id: str, grid_size: int) -> LayerRunResult:
        agent_ids = list(self._agents_by_type[layer_id])
        graph = nx.Graph()
        graph.add_nodes_from(agent_ids)
        positions = self._standalone_positions(agent_ids, grid_size)
        base = LayerRunResult(
            layer_id=layer_id, agent_type=layer_id, module_id="none",
            meeting_graph=graph, directed_graph=nx.DiGraph(graph),
            meetings=[], decisions={}, movement_history=[dict(positions)],
            movement_status_history=[],
            agent_metadata={
                agent_id: {
                    "type": str(self._agents[agent_id].agent_type),
                    "profile": str(self._agents[agent_id].profile),
                    "movement_layer": layer_id, "movement_module": "none",
                }
                for agent_id in agent_ids
            },
            final_positions=positions, steps_taken=0,
            metadata={
                "layer_id": layer_id, "agent_type": layer_id,
                "agent_count": len(agent_ids), "grid_size": grid_size,
                "steps_taken": 0, "met_pair_count": 0, "meeting_density": 0.0,
                "reachable_pair_capacity": 0, "movement_skipped": True,
            },
        )
        return self._finalize_no_network_layer_result(
            base, ConnectionContractSpec(name="no_network", include_profiles=False)
        )

    @staticmethod
    def _finalize_no_network_layer_result(
        base_result: LayerRunResult,
        connection_contract: ConnectionContractSpec,
    ) -> LayerRunResult:
        """Export every agent as a standalone node with no edges at all."""
        directed_graph = nx.DiGraph()
        directed_graph.add_nodes_from(base_result.meeting_graph.nodes())
        metadata = dict(base_result.metadata)
        metadata.update(
            {
                "contract_name": connection_contract.name,
                "connection_mode": "none",
                "include_profiles": False,
                "connection_edge_count": 0,
                "total_decisions": 0,
                "total_accepted": 0,
                "llm_request_count": 0,
                "llm_attempt_count": 0,
                "llm_retry_count": 0,
                "llm_repaired_response_count": 0,
                "llm_failed_request_count": 0,
                "llm_concurrent_requests": 0,
                "llm_scheduling_mode": "not_applicable",
                "acceptance_rate": None,
            }
        )
        return replace(
            base_result,
            directed_graph=directed_graph,
            decisions={},
            metadata=metadata,
            interaction_logs=[],
        )

    def _build_sequential_result(
        self,
        *,
        layer_results: list[LayerRunResult],
        layer_order: list[str],
        movement_assignments: dict[str, dict[str, Any]],
        logic_assignments: dict[str, dict[str, Any]] | None,
        grid_size: int,
        subgrid_size: int,
        inter_layer_results: list[InterLayerOrderResult] | None = None,
    ) -> SequentialNetworkResult:
        inter_layer_results = list(inter_layer_results or [])
        total_met_pairs = 0
        total_steps = 0
        total_decisions = 0
        total_accepted = 0
        total_reachable_pairs = 0
        layer_summary: dict[str, dict[str, Any]] = {}
        inter_layer_summary: dict[str, dict[str, Any]] = {}
        inter_layer_prompt_modes: dict[str, str] = {}
        isolated_met_pair_count = 0
        isolated_total_decisions = 0
        isolated_total_accepted = 0
        isolated_reachable_pair_capacity = 0
        inter_layer_met_pair_count = 0
        inter_layer_total_decisions = 0
        inter_layer_total_accepted = 0
        inter_layer_reachable_pair_capacity = 0
        isolated_connection_edge_count = 0
        inter_layer_connection_edge_count = 0
        isolated_contracts: dict[str, dict[str, Any]] = {}
        llm_request_count = 0
        llm_attempt_count = 0
        llm_retry_count = 0
        llm_repaired_response_count = 0
        llm_failed_request_count = 0
        llm_concurrent_requests = 0
        llm_scope_count = 0
        no_llm_scope_count = 0

        for layer_result in layer_results:
            layer_metadata = dict(layer_result.metadata)
            layer_id = str(layer_result.layer_id)
            layer_summary[layer_id] = layer_metadata
            layer_met_pairs = int(layer_metadata.get("met_pair_count", 0) or 0)
            layer_decisions = int(layer_metadata.get("total_decisions", 0) or 0)
            layer_accepted = int(layer_metadata.get("total_accepted", 0) or 0)
            layer_reachable_pairs = int(
                layer_metadata.get("reachable_pair_capacity", 0) or 0
            )

            isolated_met_pair_count += layer_met_pairs
            total_steps += int(layer_result.steps_taken)
            isolated_total_decisions += layer_decisions
            isolated_total_accepted += layer_accepted
            isolated_reachable_pair_capacity += layer_reachable_pairs
            isolated_connection_edge_count += int(
                layer_metadata.get(
                    "connection_edge_count",
                    layer_result.directed_graph.number_of_edges(),
                )
                or 0
            )
            isolated_contracts[layer_id] = {
                "contract_name": str(
                    layer_metadata.get("contract_name", "legacy") or "legacy"
                ),
                "connection_mode": str(
                    layer_metadata.get("connection_mode", "llm") or "llm"
                ),
                "include_profiles": bool(
                    layer_metadata.get("include_profiles", True)
                ),
            }
            if str(layer_metadata.get("connection_mode", "llm") or "llm") == "llm":
                llm_scope_count += 1
            else:
                no_llm_scope_count += 1
            llm_request_count += int(layer_metadata.get("llm_request_count", 0) or 0)
            llm_attempt_count += int(layer_metadata.get("llm_attempt_count", 0) or 0)
            llm_retry_count += int(layer_metadata.get("llm_retry_count", 0) or 0)
            llm_repaired_response_count += int(
                layer_metadata.get("llm_repaired_response_count", 0) or 0
            )
            llm_failed_request_count += int(
                layer_metadata.get("llm_failed_request_count", 0) or 0
            )
            llm_concurrent_requests = max(
                llm_concurrent_requests,
                int(layer_metadata.get("llm_concurrent_requests", 0) or 0),
            )

        for order_result in inter_layer_results:
            order_metadata = dict(order_result.metadata)
            order_id = str(order_result.order_id)
            inter_layer_summary[order_id] = order_metadata
            inter_layer_prompt_modes[order_id] = str(order_metadata.get("prompt_mode", "None") or "None")
            inter_layer_met_pair_count += int(order_metadata.get("met_pair_count", 0) or 0)
            total_steps += int(order_result.steps_taken)
            inter_layer_total_decisions += int(
                order_metadata.get("total_decisions", 0) or 0
            )
            inter_layer_total_accepted += int(
                order_metadata.get("total_accepted", 0) or 0
            )
            inter_layer_reachable_pair_capacity += int(
                order_metadata.get("reachable_pair_capacity", 0) or 0
            )
            inter_layer_connection_edge_count += int(
                order_metadata.get(
                    "connection_edge_count",
                    order_result.directed_graph.number_of_edges(),
                )
                or 0
            )
            if str(order_metadata.get("connection_mode", "llm") or "llm") == "llm":
                llm_scope_count += 1
            else:
                no_llm_scope_count += 1
            llm_request_count += int(order_metadata.get("llm_request_count", 0) or 0)
            llm_attempt_count += int(order_metadata.get("llm_attempt_count", 0) or 0)
            llm_retry_count += int(order_metadata.get("llm_retry_count", 0) or 0)
            llm_repaired_response_count += int(
                order_metadata.get("llm_repaired_response_count", 0) or 0
            )
            llm_failed_request_count += int(
                order_metadata.get("llm_failed_request_count", 0) or 0
            )
            llm_concurrent_requests = max(
                llm_concurrent_requests,
                int(order_metadata.get("llm_concurrent_requests", 0) or 0),
            )

        total_met_pairs = isolated_met_pair_count + inter_layer_met_pair_count
        total_decisions = isolated_total_decisions + inter_layer_total_decisions
        total_accepted = isolated_total_accepted + inter_layer_total_accepted
        total_reachable_pairs = (
            isolated_reachable_pair_capacity + inter_layer_reachable_pair_capacity
        )

        # Standalone layers contribute no links to a cross-only build.
        active_modes = {
            item.metadata.get("connection_mode", "llm")
            for item in [*layer_results, *inter_layer_results]
        } - {"none"}
        if len(active_modes) > 1 or (llm_scope_count and no_llm_scope_count):
            connection_mode = "mixed"
        else:
            connection_mode = next(iter(active_modes), "none")

        metadata = {
            "grid_size": int(grid_size),
            "subgrid_size": int(subgrid_size),
            "agent_count": len(self._agents),
            "layer_count": len(layer_results),
            "inter_layer_order_count": len(inter_layer_results),
            "layer_order": [str(layer_id) for layer_id in layer_order],
            "participating_types": [str(layer_id) for layer_id in layer_order],
            "meeting_density": (
                total_met_pairs / total_reachable_pairs if total_reachable_pairs > 0 else 0.0
            ),
            "met_pair_count": total_met_pairs,
            "steps_taken": total_steps,
            "total_decisions": total_decisions,
            "total_accepted": total_accepted,
            "llm_request_count": llm_request_count,
            "llm_attempt_count": llm_attempt_count,
            "llm_retry_count": llm_retry_count,
            "llm_repaired_response_count": llm_repaired_response_count,
            "llm_failed_request_count": llm_failed_request_count,
            "llm_concurrent_requests": llm_concurrent_requests,
            "llm_scheduling_mode": (
                "global_phase_pool" if llm_scope_count else "not_applicable"
            ),
            "llm_scope_count": llm_scope_count,
            "no_llm_scope_count": no_llm_scope_count,
            "connection_mode": connection_mode,
            "connection_edge_count": (
                isolated_connection_edge_count + inter_layer_connection_edge_count
            ),
            "isolated_connection_edge_count": isolated_connection_edge_count,
            "inter_layer_connection_edge_count": inter_layer_connection_edge_count,
            "isolated_contracts": isolated_contracts,
            "isolated_llm_request_count": llm_request_count
            - sum(
                int(order_result.metadata.get("llm_request_count", 0) or 0)
                for order_result in inter_layer_results
            ),
            "inter_layer_llm_request_count": sum(
                int(order_result.metadata.get("llm_request_count", 0) or 0)
                for order_result in inter_layer_results
            ),
            "movement_assignments": {
                str(agent_type): {
                    "module_id": str(assignment.get("module_id", "")),
                    "params": dict(assignment.get("params", {}) or {}),
                }
                for agent_type, assignment in movement_assignments.items()
            },
            "logic_assignments": copy.deepcopy(dict(logic_assignments or {})),
            "density_basis": (
                "reachable_intra_and_inter_layer_pairs"
                if inter_layer_results
                else "reachable_intra_layer_pairs"
            ),
            "layer_summary": layer_summary,
            "inter_layer_summary": inter_layer_summary,
            "inter_layer_prompt_modes": inter_layer_prompt_modes,
            "acceptance_rate": (
                total_accepted / total_decisions
                if total_decisions
                else 0.0
                if llm_scope_count
                else None
            ),
            "reachable_pair_capacity": total_reachable_pairs,
            "isolated_met_pair_count": isolated_met_pair_count,
            "isolated_total_decisions": isolated_total_decisions,
            "isolated_total_accepted": isolated_total_accepted,
            "isolated_reachable_pair_capacity": isolated_reachable_pair_capacity,
            "inter_layer_met_pair_count": inter_layer_met_pair_count,
            "inter_layer_total_decisions": inter_layer_total_decisions,
            "inter_layer_total_accepted": inter_layer_total_accepted,
            "inter_layer_reachable_pair_capacity": inter_layer_reachable_pair_capacity,
        }
        return SequentialNetworkResult(
            isolated_layer_results=list(layer_results),
            inter_layer_results=inter_layer_results,
            metadata=metadata,
        )

    def run_layer_sequence(
        self,
        participating_types: list[str],
        grid_size: int,
        llm_callable: Callable[[str, str], str] | None = None,
        batch_size: int = 20,
        max_steps: int = 10_000,
        seed: int | None = None,
        subgrid_size: int | None = None,
        movement_assignments: dict[str, dict[str, Any]] | None = None,
        logic_assignments: dict[str, dict[str, Any]] | None = None,
        movement_progress_callback: Callable[[dict[str, Any]], None] | None = None,
        sequence_progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> SequentialNetworkResult:
        """Run deterministic movement, then one global isolated-layer LLM pool."""
        ordered_types = [str(agent_type) for agent_type in participating_types]
        if not ordered_types:
            raise ValueError("At least one participating type is required.")
        for agent_type in ordered_types:
            if agent_type not in self._agents_by_type:
                raise ValueError(f"Unknown agent type '{agent_type}'")
            configured = self._connection_contracts.get(agent_type)
            if (
                llm_callable is None
                and (
                    (
                        configured is not None
                        and CONTRACT_REGISTRY.contract_requires_llm(configured.name)
                    )
                    or (configured is None and agent_type in self._contracts)
                )
            ):
                raise ValueError(
                    f"Agent type '{agent_type}' uses an LLM connection contract, "
                    "but no LLM callable was supplied."
                )

        inactive_types = {
            name for name in ordered_types
            if getattr(self._connection_contracts.get(name), "name", None) == "no_network"
        }
        normalized_assignments = MOVEMENT_REGISTRY.normalize_movement_assignments(
            ordered_types,
            {name: value for name, value in dict(movement_assignments or {}).items()
             if name not in inactive_types},
        )
        normalized_logic_assignments = self._normalize_logic_assignments(
            ordered_types,
            logic_assignments,
            topology="isolated",
        )
        ordered_layers = [
            {
                "layer_id": layer_id,
                "module_id": str(normalized_assignments[layer_id]["module_id"]),
                "agent_count": len(self._agents_by_type.get(layer_id, [])),
            }
            for layer_id in ordered_types
        ]
        self._emit_sequence_progress_event(
            sequence_progress_callback,
            kind="sequence_started",
            layer_total=len(ordered_types),
            ordered_layers=ordered_layers,
        )

        master_rng = random.Random(seed)
        work_items: list[_IsolatedLayerWorkItem] = []

        for layer_index, layer_id in enumerate(ordered_types, start=1):
            if layer_id in inactive_types:
                # Consume the same seed slot so other types retain their seeded layout.
                master_rng.randint(0, 2_147_483_647)
                work_items.append(_IsolatedLayerWorkItem(
                    layer_id=layer_id, layer_index=layer_index,
                    layer_total=len(ordered_types), module_id="none",
                    agent_count=len(self._agents_by_type[layer_id]),
                    base_result=self.build_standalone_layer_result(layer_id, grid_size),
                    jobs=(), evaluated_agent_ids=(),
                    connection_contract=self._connection_contracts[layer_id],
                ))
                continue
            layer_assignment = {
                layer_id: {
                    "module_id": str(normalized_assignments[layer_id]["module_id"]),
                    "params": dict(normalized_assignments[layer_id].get("params", {}) or {}),
                }
            }
            layer_logic_assignment = {
                layer_id: copy.deepcopy(normalized_logic_assignments[layer_id])
            }
            layer_seed = master_rng.randint(0, 2_147_483_647)
            layer_agent_count = len(self._agents_by_type.get(layer_id, []))
            module_id = str(layer_assignment[layer_id]["module_id"])

            self._emit_sequence_progress_event(
                sequence_progress_callback,
                kind="layer_run_started",
                layer_id=layer_id,
                layer_index=layer_index,
                layer_total=len(ordered_types),
                module_id=module_id,
                agent_count=layer_agent_count,
            )

            def _layer_movement_progress(event: dict[str, Any]) -> None:
                if movement_progress_callback is None:
                    return
                payload = dict(event)
                payload["active_layer_id"] = layer_id
                payload["active_layer_index"] = layer_index
                payload["active_layer_total"] = len(ordered_types)
                movement_progress_callback(payload)

            self.run_movement(
                participating_types=[layer_id],
                grid_size=grid_size,
                max_steps=max_steps,
                seed=layer_seed,
                subgrid_size=subgrid_size,
                movement_assignments=layer_assignment,
                logic_assignments=layer_logic_assignment,
                movement_progress_callback=_layer_movement_progress,
            )
            base_result = self.build_layer_result()
            connection_contract = self._connection_contracts.get(layer_id)
            if connection_contract is None:
                legacy_contract = self._contracts.get(layer_id)
                connection_contract = (
                    ConnectionContractSpec(
                        name="custom",
                        include_profiles=bool(
                            getattr(legacy_contract, "include_profiles", True)
                        ),
                        editable_content="Legacy raw prompt template",
                    )
                    if legacy_contract is not None
                    else ConnectionContractSpec(
                        name="no_llm",
                        include_profiles=False,
                    )
                )
            jobs: list[_LLMPromptJob] = []
            evaluated_agent_ids: list[int] = []
            if CONTRACT_REGISTRY.contract_requires_llm(connection_contract.name):
                jobs, evaluated_agent_ids = self._prepare_homophily_jobs(
                    batch_size,
                    scope_kind="isolated_layer",
                    scope_id=layer_id,
                    scope_index=layer_index,
                )
            work_items.append(
                _IsolatedLayerWorkItem(
                    layer_id=layer_id,
                    layer_index=layer_index,
                    layer_total=len(ordered_types),
                    module_id=module_id,
                    agent_count=layer_agent_count,
                    base_result=base_result,
                    jobs=tuple(jobs),
                    evaluated_agent_ids=tuple(evaluated_agent_ids),
                    connection_contract=connection_contract,
                )
            )
            self._emit_sequence_progress_event(
                sequence_progress_callback,
                kind="layer_movement_prepared",
                layer_id=layer_id,
                layer_index=layer_index,
                layer_total=len(ordered_types),
                module_id=module_id,
                agent_count=layer_agent_count,
                steps_taken=base_result.steps_taken,
                met_pair_count=int(base_result.metadata.get("met_pair_count", 0) or 0),
                meeting_density=float(
                    base_result.metadata.get("meeting_density", 0.0) or 0.0
                ),
                llm_request_count=len(jobs),
            )

        global_jobs: list[_LLMPromptJob] = []
        for work_item in work_items:
            global_jobs.extend(
                replace(job, job_index=len(global_jobs))
                for job in work_item.jobs
            )
        llm_work_items = [
            work_item
            for work_item in work_items
            if work_item.connection_contract.name not in _NO_PROMPT_CONTRACT_NAMES
        ]
        global_concurrency = (
            _effective_llm_concurrency(llm_callable)
            if llm_work_items and llm_callable is not None
            else 0
        )

        global_outcomes: list[_LLMJobOutcome] = []
        global_metrics = _llm_outcome_metrics(global_outcomes)
        if llm_work_items:
            for work_item in llm_work_items:
                self._emit_sequence_progress_event(
                    sequence_progress_callback,
                    kind="homophily_started",
                    layer_id=work_item.layer_id,
                    layer_index=work_item.layer_index,
                    layer_total=work_item.layer_total,
                    module_id=work_item.module_id,
                    agent_count=work_item.agent_count,
                    step_index=work_item.base_result.steps_taken,
                    met_pair_count=int(
                        work_item.base_result.metadata.get("met_pair_count", 0) or 0
                    ),
                    meeting_density=float(
                        work_item.base_result.metadata.get("meeting_density", 0.0)
                        or 0.0
                    ),
                    llm_request_count=len(work_item.jobs),
                    llm_concurrent_requests=global_concurrency,
                )
            self._emit_sequence_progress_event(
                sequence_progress_callback,
                kind="isolated_llm_pool_started",
                layer_total=len(work_items),
                llm_request_count=len(global_jobs),
                llm_concurrent_requests=global_concurrency,
            )
            if global_jobs:
                global_outcomes, global_concurrency = _execute_llm_prompt_jobs(
                    global_jobs,
                    llm_callable,
                )
                global_metrics = _llm_outcome_metrics(global_outcomes)
            self._emit_sequence_progress_event(
                sequence_progress_callback,
                kind="isolated_llm_pool_completed",
                layer_total=len(work_items),
                llm_request_count=len(global_jobs),
                **global_metrics,
                llm_concurrent_requests=global_concurrency,
            )

        pending_results: list[
            tuple[
                _IsolatedLayerWorkItem,
                dict[int, list[HomophilyDecision]],
                list[LLMInteractionLog],
                dict[str, int],
            ]
        ] = []
        response_cursor = 0
        for work_item in work_items:
            response_count = len(work_item.jobs)
            scoped_outcomes = global_outcomes[
                response_cursor : response_cursor + response_count
            ]
            response_cursor += response_count
            decisions, logs = self._parse_homophily_responses(
                work_item.jobs,
                scoped_outcomes,
                work_item.evaluated_agent_ids,
            )
            pending_results.append(
                (work_item, decisions, logs, _llm_outcome_metrics(scoped_outcomes))
            )
        if response_cursor != len(global_outcomes):
            raise RuntimeError(
                "Isolated-layer LLM response partition did not consume all responses."
            )

        self._emit_sequence_progress_event(
            sequence_progress_callback,
            kind="result_assembly_started",
            layer_total=len(work_items),
            llm_request_count=len(global_jobs),
            **global_metrics,
            llm_concurrent_requests=global_concurrency,
        )
        layer_results: list[LayerRunResult] = []
        for work_item, decisions, logs, scoped_metrics in pending_results:
            if work_item.connection_contract.name == "no_llm":
                layer_result = self._finalize_no_llm_layer_result(
                    work_item.base_result,
                    work_item.connection_contract,
                )
            elif work_item.connection_contract.name == "no_network":
                layer_result = self._finalize_no_network_layer_result(
                    work_item.base_result,
                    work_item.connection_contract,
                )
            else:
                layer_result = self._finalize_deferred_layer_result(
                    work_item.base_result,
                    decisions,
                    logs,
                    connection_contract=work_item.connection_contract,
                    llm_request_count=len(work_item.jobs),
                    llm_concurrent_requests=global_concurrency,
                    llm_metrics=scoped_metrics,
                )
            layer_results.append(layer_result)
            total_decisions = int(
                layer_result.metadata.get("total_decisions", 0) or 0
            )
            total_accepted = int(
                layer_result.metadata.get("total_accepted", 0) or 0
            )
            if work_item.connection_contract.name not in _NO_PROMPT_CONTRACT_NAMES:
                self._emit_sequence_progress_event(
                    sequence_progress_callback,
                    kind="homophily_completed",
                    layer_id=work_item.layer_id,
                    layer_index=work_item.layer_index,
                    layer_total=work_item.layer_total,
                    module_id=work_item.module_id,
                    agent_count=work_item.agent_count,
                    step_index=layer_result.steps_taken,
                    met_pair_count=int(
                        layer_result.metadata.get("met_pair_count", 0) or 0
                    ),
                    meeting_density=float(
                        layer_result.metadata.get("meeting_density", 0.0) or 0.0
                    ),
                    total_decisions=total_decisions,
                    total_accepted=total_accepted,
                    llm_request_count=len(work_item.jobs),
                    **scoped_metrics,
                    llm_concurrent_requests=global_concurrency,
                )
            self._emit_sequence_progress_event(
                sequence_progress_callback,
                kind="layer_run_completed",
                layer_id=work_item.layer_id,
                layer_index=work_item.layer_index,
                layer_total=work_item.layer_total,
                module_id=work_item.module_id,
                agent_count=work_item.agent_count,
                steps_taken=layer_result.steps_taken,
                met_pair_count=int(layer_result.metadata.get("met_pair_count", 0) or 0),
                meeting_density=float(
                    layer_result.metadata.get("meeting_density", 0.0) or 0.0
                ),
                total_decisions=total_decisions,
                total_accepted=total_accepted,
                connection_edge_count=int(
                    layer_result.metadata.get("connection_edge_count", 0) or 0
                ),
                connection_mode=str(
                    layer_result.metadata.get("connection_mode", "") or ""
                ),
                llm_request_count=len(work_item.jobs),
                **scoped_metrics,
                llm_concurrent_requests=global_concurrency,
            )
        self._emit_sequence_progress_event(
            sequence_progress_callback,
            kind="result_assembly_completed",
            layer_total=len(work_items),
            llm_request_count=len(global_jobs),
            **global_metrics,
            llm_concurrent_requests=global_concurrency,
        )

        if pending_results:
            _last_work, last_decisions, last_logs, last_metrics = pending_results[-1]
            self._decisions = {
                int(agent_id): list(decision_list)
                for agent_id, decision_list in last_decisions.items()
            }
            self._interaction_logs = list(last_logs)
            self._llm_request_count = len(_last_work.jobs)
            self._llm_attempt_count = last_metrics["llm_attempt_count"]
            self._llm_retry_count = last_metrics["llm_retry_count"]
            self._llm_repaired_response_count = last_metrics[
                "llm_repaired_response_count"
            ]
            self._llm_failed_request_count = last_metrics[
                "llm_failed_request_count"
            ]
            self._llm_concurrent_requests = global_concurrency
            self._homophily_complete = llm_callable is not None

        result = self._build_sequential_result(
            layer_results=layer_results,
            layer_order=ordered_types,
            movement_assignments=normalized_assignments,
            logic_assignments=normalized_logic_assignments,
            grid_size=grid_size,
            subgrid_size=subgrid_size if subgrid_size else grid_size,
            inter_layer_results=[],
        )
        self._emit_sequence_progress_event(
            sequence_progress_callback,
            kind="sequence_completed",
            layer_total=len(ordered_types),
            steps_taken=int(result.metadata.get("steps_taken", 0) or 0),
            met_pair_count=int(result.metadata.get("met_pair_count", 0) or 0),
            total_decisions=int(result.metadata.get("total_decisions", 0) or 0),
            total_accepted=int(result.metadata.get("total_accepted", 0) or 0),
            connection_edge_count=int(
                result.metadata.get("connection_edge_count", 0) or 0
            ),
            connection_mode=str(result.metadata.get("connection_mode", "") or ""),
            llm_request_count=int(result.metadata.get("llm_request_count", 0) or 0),
            llm_attempt_count=int(result.metadata.get("llm_attempt_count", 0) or 0),
            llm_retry_count=int(result.metadata.get("llm_retry_count", 0) or 0),
            llm_repaired_response_count=int(
                result.metadata.get("llm_repaired_response_count", 0) or 0
            ),
            llm_failed_request_count=int(
                result.metadata.get("llm_failed_request_count", 0) or 0
            ),
            llm_concurrent_requests=int(
                result.metadata.get("llm_concurrent_requests", 0) or 0
            ),
            meeting_density=float(result.metadata.get("meeting_density", 0.0) or 0.0),
        )
        return result

    def _create_inter_layer_executor(
        self,
        spec: InterLayerOrderSpec,
        grid_size: int,
        max_steps: int = 10_000,
        seed: int | None = None,
        subgrid_size: int | None = None,
    ) -> "InterLayerOrderExecutor":
        normalized_spec = self._normalize_inter_layer_spec(spec)
        if normalized_spec.bottom_layer_id == normalized_spec.top_layer_id:
            raise ValueError("Inter-layer orders require distinct bottom and top layers.")
        for layer_id in (normalized_spec.bottom_layer_id, normalized_spec.top_layer_id):
            if layer_id not in self._agents_by_type:
                raise ValueError(f"Unknown agent type '{layer_id}'")

        normalized_assignments = MOVEMENT_REGISTRY.normalize_movement_assignments(
            [normalized_spec.bottom_layer_id, normalized_spec.top_layer_id],
            {
                normalized_spec.bottom_layer_id: {
                    "module_id": normalized_spec.bottom_movement.module_id,
                    "params": dict(normalized_spec.bottom_movement.params or {}),
                },
                normalized_spec.top_layer_id: {
                    "module_id": normalized_spec.top_movement.module_id,
                    "params": dict(normalized_spec.top_movement.params or {}),
                },
            },
        )
        return InterLayerOrderExecutor(
            sandbox=self,
            spec=normalized_spec,
            grid_size=grid_size,
            subgrid_size=subgrid_size if subgrid_size else grid_size,
            max_steps=max_steps,
            seed=seed,
            movement_assignments=normalized_assignments,
            verbose=self._verbose,
        )

    def run_inter_layer_order(
        self,
        spec: InterLayerOrderSpec,
        grid_size: int,
        max_steps: int = 10_000,
        seed: int | None = None,
        subgrid_size: int | None = None,
        llm_callable: Callable[[str, str], str] | None = None,
        batch_size: int = 20,
        movement_progress_callback: Callable[[dict[str, Any]], None] | None = None,
        sequence_progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> InterLayerOrderResult:
        executor = self._create_inter_layer_executor(
            spec,
            grid_size,
            max_steps=max_steps,
            seed=seed,
            subgrid_size=subgrid_size,
        )
        return executor.run(
            llm_callable=llm_callable,
            batch_size=batch_size,
            movement_progress_callback=movement_progress_callback,
            sequence_progress_callback=sequence_progress_callback,
        )

    def run_inter_layer_sequence(
        self,
        specs: list[InterLayerOrderSpec],
        grid_size: int,
        llm_callable: Callable[[str, str], str] | None = None,
        batch_size: int = 20,
        max_steps: int = 10_000,
        seed: int | None = None,
        subgrid_size: int | None = None,
        movement_progress_callback: Callable[[dict[str, Any]], None] | None = None,
        sequence_progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[InterLayerOrderResult]:
        normalized_specs = [self._normalize_inter_layer_spec(spec) for spec in specs]
        if not normalized_specs:
            return []
        llm_scope_ids = [
            spec.order_id
            for spec in normalized_specs
            if spec.connection_contract is not None
            and CONTRACT_REGISTRY.contract_requires_llm(spec.connection_contract.name)
        ]
        if llm_scope_ids and llm_callable is None:
            raise ValueError(
                "Inter-layer order(s) require an LLM callable: "
                + ", ".join(llm_scope_ids)
            )

        ordered_layers = [
            {
                "order_id": spec.order_id,
                "bottom_layer_id": spec.bottom_layer_id,
                "top_layer_id": spec.top_layer_id,
                "bottom_module_id": spec.bottom_movement.module_id,
                "top_module_id": spec.top_movement.module_id,
                "agent_count": (
                    len(self._agents_by_type.get(spec.bottom_layer_id, []))
                    + len(self._agents_by_type.get(spec.top_layer_id, []))
                ),
            }
            for spec in normalized_specs
        ]
        self._emit_sequence_progress_event(
            sequence_progress_callback,
            kind="inter_layer_started",
            order_total=len(normalized_specs),
            ordered_layers=ordered_layers,
        )

        master_rng = random.Random(seed)
        work_items: list[_InterLayerOrderWorkItem] = []
        for order_index, spec in enumerate(normalized_specs, start=1):
            self._emit_sequence_progress_event(
                sequence_progress_callback,
                kind="inter_layer_order_started",
                order_id=spec.order_id,
                order_index=order_index,
                order_total=len(normalized_specs),
                bottom_layer_id=spec.bottom_layer_id,
                top_layer_id=spec.top_layer_id,
                bottom_module_id=spec.bottom_movement.module_id,
                top_module_id=spec.top_movement.module_id,
                agent_count=(
                    len(self._agents_by_type.get(spec.bottom_layer_id, []))
                    + len(self._agents_by_type.get(spec.top_layer_id, []))
                ),
            )

            order_seed = master_rng.randint(0, 2_147_483_647)

            def _order_movement_progress(event: dict[str, Any]) -> None:
                if movement_progress_callback is None:
                    return
                payload = dict(event)
                payload["order_id"] = spec.order_id
                payload["bottom_layer_id"] = spec.bottom_layer_id
                payload["top_layer_id"] = spec.top_layer_id
                movement_progress_callback(payload)

            executor = self._create_inter_layer_executor(
                spec,
                grid_size,
                max_steps=max_steps,
                seed=order_seed,
                subgrid_size=subgrid_size,
            )
            executor.run(
                llm_callable=None,
                batch_size=batch_size,
                movement_progress_callback=_order_movement_progress,
                sequence_progress_callback=sequence_progress_callback,
                _defer_llm=True,
            )
            jobs: list[_LLMPromptJob] = []
            evaluated_agent_ids: list[int] = []
            if (
                spec.connection_contract is not None
                and CONTRACT_REGISTRY.contract_requires_llm(
                    spec.connection_contract.name
                )
            ):
                jobs, evaluated_agent_ids = (
                    executor._prepare_bottom_layer_homophily_jobs(
                        batch_size,
                        scope_index=order_index,
                    )
                )
            work_items.append(
                _InterLayerOrderWorkItem(
                    executor=executor,
                    order_index=order_index,
                    order_total=len(normalized_specs),
                    jobs=tuple(jobs),
                    evaluated_agent_ids=tuple(evaluated_agent_ids),
                )
            )
            self._emit_sequence_progress_event(
                sequence_progress_callback,
                kind="inter_layer_order_movement_prepared",
                order_id=spec.order_id,
                order_index=order_index,
                order_total=len(normalized_specs),
                bottom_layer_id=spec.bottom_layer_id,
                top_layer_id=spec.top_layer_id,
                bottom_module_id=spec.bottom_movement.module_id,
                top_module_id=spec.top_movement.module_id,
                steps_taken=executor._steps_taken,
                met_pair_count=len(executor._met_cross_pairs),
                meeting_density=executor._calculate_density(),
                llm_request_count=len(jobs),
            )

        global_jobs: list[_LLMPromptJob] = []
        for work_item in work_items:
            global_jobs.extend(
                replace(job, job_index=len(global_jobs))
                for job in work_item.jobs
            )
        llm_work_items = [
            work_item
            for work_item in work_items
            if work_item.executor._connection_contract.name not in _NO_PROMPT_CONTRACT_NAMES
        ]
        global_concurrency = (
            _effective_llm_concurrency(llm_callable)
            if llm_work_items and llm_callable is not None
            else 0
        )

        global_outcomes: list[_LLMJobOutcome] = []
        global_metrics = _llm_outcome_metrics(global_outcomes)
        if llm_work_items:
            for work_item in llm_work_items:
                executor = work_item.executor
                spec = executor._spec
                self._emit_sequence_progress_event(
                    sequence_progress_callback,
                    kind="homophily_started",
                    order_id=spec.order_id,
                    order_index=work_item.order_index,
                    order_total=work_item.order_total,
                    bottom_layer_id=spec.bottom_layer_id,
                    top_layer_id=spec.top_layer_id,
                    step_index=executor._steps_taken,
                    met_pair_count=len(executor._met_cross_pairs),
                    meeting_density=executor._calculate_density(),
                    llm_request_count=len(work_item.jobs),
                    llm_concurrent_requests=global_concurrency,
                )
            self._emit_sequence_progress_event(
                sequence_progress_callback,
                kind="inter_layer_llm_pool_started",
                order_total=len(work_items),
                llm_request_count=len(global_jobs),
                llm_concurrent_requests=global_concurrency,
            )
            if global_jobs:
                global_outcomes, global_concurrency = _execute_llm_prompt_jobs(
                    global_jobs,
                    llm_callable,
                )
                global_metrics = _llm_outcome_metrics(global_outcomes)
            self._emit_sequence_progress_event(
                sequence_progress_callback,
                kind="inter_layer_llm_pool_completed",
                order_total=len(work_items),
                llm_request_count=len(global_jobs),
                **global_metrics,
                llm_concurrent_requests=global_concurrency,
            )

        pending_results: list[
            tuple[
                _InterLayerOrderWorkItem,
                dict[int, list[HomophilyDecision]],
                list[LLMInteractionLog],
                dict[str, int],
            ]
        ] = []
        response_cursor = 0
        for work_item in work_items:
            response_count = len(work_item.jobs)
            scoped_outcomes = global_outcomes[
                response_cursor : response_cursor + response_count
            ]
            response_cursor += response_count
            decisions, logs = self._parse_homophily_responses(
                work_item.jobs,
                scoped_outcomes,
                work_item.evaluated_agent_ids,
            )
            pending_results.append(
                (work_item, decisions, logs, _llm_outcome_metrics(scoped_outcomes))
            )
        if response_cursor != len(global_outcomes):
            raise RuntimeError(
                "Inter-layer LLM response partition did not consume all responses."
            )

        self._emit_sequence_progress_event(
            sequence_progress_callback,
            kind="result_assembly_started",
            order_total=len(work_items),
            llm_request_count=len(global_jobs),
            **global_metrics,
            llm_concurrent_requests=global_concurrency,
        )
        results: list[InterLayerOrderResult] = []
        for work_item, decisions, logs, scoped_metrics in pending_results:
            executor = work_item.executor
            spec = executor._spec
            executor._commit_bottom_layer_homophily(
                decisions,
                logs,
                llm_request_count=len(work_item.jobs),
                llm_concurrent_requests=global_concurrency,
                llm_metrics=scoped_metrics,
            )
            order_result = executor._build_result()
            results.append(order_result)
            order_metadata = dict(order_result.metadata)
            if (
                spec.connection_contract is not None
                and spec.connection_contract.name not in _NO_PROMPT_CONTRACT_NAMES
            ):
                self._emit_sequence_progress_event(
                    sequence_progress_callback,
                    kind="homophily_completed",
                    order_id=spec.order_id,
                    order_index=work_item.order_index,
                    order_total=work_item.order_total,
                    bottom_layer_id=spec.bottom_layer_id,
                    top_layer_id=spec.top_layer_id,
                    step_index=executor._steps_taken,
                    met_pair_count=len(executor._met_cross_pairs),
                    meeting_density=executor._calculate_density(),
                    total_decisions=int(
                        order_metadata.get("total_decisions", 0) or 0
                    ),
                    total_accepted=int(
                        order_metadata.get("total_accepted", 0) or 0
                    ),
                    llm_request_count=len(work_item.jobs),
                    **scoped_metrics,
                    llm_concurrent_requests=global_concurrency,
                )
            self._emit_sequence_progress_event(
                sequence_progress_callback,
                kind="inter_layer_order_completed",
                order_id=spec.order_id,
                order_index=work_item.order_index,
                order_total=work_item.order_total,
                bottom_layer_id=spec.bottom_layer_id,
                top_layer_id=spec.top_layer_id,
                bottom_module_id=spec.bottom_movement.module_id,
                top_module_id=spec.top_movement.module_id,
                steps_taken=order_result.steps_taken,
                met_pair_count=int(order_metadata.get("met_pair_count", 0) or 0),
                meeting_density=float(
                    order_metadata.get("meeting_density", 0.0) or 0.0
                ),
                total_decisions=int(
                    order_metadata.get("total_decisions", 0) or 0
                ),
                total_accepted=int(
                    order_metadata.get("total_accepted", 0) or 0
                ),
                connection_edge_count=int(
                    order_metadata.get("connection_edge_count", 0) or 0
                ),
                connection_mode=str(
                    order_metadata.get("connection_mode", "") or ""
                ),
                llm_request_count=len(work_item.jobs),
                **scoped_metrics,
                llm_concurrent_requests=global_concurrency,
            )
        self._emit_sequence_progress_event(
            sequence_progress_callback,
            kind="result_assembly_completed",
            order_total=len(work_items),
            llm_request_count=len(global_jobs),
            **global_metrics,
            llm_concurrent_requests=global_concurrency,
        )

        aggregate_encounters = sum(
            int(order_result.metadata.get("met_pair_count", 0) or 0)
            for order_result in results
        )
        aggregate_decisions = sum(
            int(order_result.metadata.get("total_decisions", 0) or 0)
            for order_result in results
        )
        aggregate_accepted = sum(
            int(order_result.metadata.get("total_accepted", 0) or 0)
            for order_result in results
        )
        aggregate_edges = sum(
            int(order_result.metadata.get("connection_edge_count", 0) or 0)
            for order_result in results
        )
        aggregate_modes = {
            str(order_result.metadata.get("connection_mode", "") or "")
            for order_result in results
        }
        aggregate_reachable_pairs = sum(
            int(order_result.metadata.get("reachable_pair_capacity", 0) or 0)
            for order_result in results
        )
        aggregate_llm_requests = sum(
            int(order_result.metadata.get("llm_request_count", 0) or 0)
            for order_result in results
        )
        aggregate_llm_attempts = sum(
            int(order_result.metadata.get("llm_attempt_count", 0) or 0)
            for order_result in results
        )
        aggregate_llm_retries = sum(
            int(order_result.metadata.get("llm_retry_count", 0) or 0)
            for order_result in results
        )
        aggregate_llm_repairs = sum(
            int(order_result.metadata.get("llm_repaired_response_count", 0) or 0)
            for order_result in results
        )
        aggregate_llm_failures = sum(
            int(order_result.metadata.get("llm_failed_request_count", 0) or 0)
            for order_result in results
        )
        aggregate_llm_concurrency = max(
            (
                int(order_result.metadata.get("llm_concurrent_requests", 0) or 0)
                for order_result in results
            ),
            default=0,
        )
        self._emit_sequence_progress_event(
            sequence_progress_callback,
            kind="inter_layer_completed",
            order_total=len(normalized_specs),
            met_pair_count=aggregate_encounters,
            total_decisions=aggregate_decisions,
            total_accepted=aggregate_accepted,
            connection_edge_count=aggregate_edges,
            connection_mode=(
                next(iter(aggregate_modes))
                if len(aggregate_modes) == 1
                else "mixed"
            ),
            llm_request_count=aggregate_llm_requests,
            llm_attempt_count=aggregate_llm_attempts,
            llm_retry_count=aggregate_llm_retries,
            llm_repaired_response_count=aggregate_llm_repairs,
            llm_failed_request_count=aggregate_llm_failures,
            llm_concurrent_requests=aggregate_llm_concurrency,
            meeting_density=(
                aggregate_encounters / aggregate_reachable_pairs
                if aggregate_reachable_pairs > 0
                else 0.0
            ),
        )
        return results

    def run_execution_plan(
        self,
        participating_types: list[str],
        inter_layer_specs: list[InterLayerOrderSpec],
        grid_size: int,
        llm_callable: Callable[[str, str], str] | None = None,
        batch_size: int = 20,
        max_steps: int = 10_000,
        seed: int | None = None,
        subgrid_size: int | None = None,
        movement_assignments: dict[str, dict[str, Any]] | None = None,
        logic_assignments: dict[str, dict[str, Any]] | None = None,
        movement_progress_callback: Callable[[dict[str, Any]], None] | None = None,
        sequence_progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> SequentialNetworkResult:
        ordered_types = [str(agent_type) for agent_type in participating_types]
        normalized_specs = [self._normalize_inter_layer_spec(spec) for spec in inter_layer_specs]

        spec_types = list(
            dict.fromkeys(
                itertools.chain.from_iterable(
                    (
                        spec.bottom_layer_id,
                        spec.top_layer_id,
                    )
                    for spec in normalized_specs
                )
            )
        )
        normalization_types = list(dict.fromkeys(ordered_types + spec_types))
        normalized_assignments = MOVEMENT_REGISTRY.normalize_movement_assignments(
            normalization_types,
            movement_assignments,
        )
        normalized_logic_assignments = self._normalize_logic_assignments(
            ordered_types,
            logic_assignments,
            topology="isolated",
        )

        isolated_result = self.run_layer_sequence(
            participating_types=ordered_types,
            grid_size=grid_size,
            llm_callable=llm_callable,
            batch_size=batch_size,
            max_steps=max_steps,
            seed=seed,
            subgrid_size=subgrid_size,
            movement_assignments=normalized_assignments,
            logic_assignments=normalized_logic_assignments,
            movement_progress_callback=movement_progress_callback,
            sequence_progress_callback=sequence_progress_callback,
        )

        inter_layer_results = self.run_inter_layer_sequence(
            specs=normalized_specs,
            grid_size=grid_size,
            llm_callable=llm_callable,
            batch_size=batch_size,
            max_steps=max_steps,
            seed=None if seed is None else int(seed) + 1,
            subgrid_size=subgrid_size,
            movement_progress_callback=movement_progress_callback,
            sequence_progress_callback=sequence_progress_callback,
        )

        return self._build_sequential_result(
            layer_results=list(isolated_result.isolated_layer_results),
            inter_layer_results=inter_layer_results,
            layer_order=ordered_types,
            movement_assignments=normalized_assignments,
            logic_assignments=normalized_logic_assignments,
            grid_size=grid_size,
            subgrid_size=subgrid_size if subgrid_size else grid_size,
        )


class InterLayerOrderExecutor:
    def __init__(
        self,
        sandbox: NetworkSandbox,
        spec: InterLayerOrderSpec,
        grid_size: int,
        subgrid_size: int,
        max_steps: int,
        seed: int | None,
        movement_assignments: dict[str, dict[str, Any]],
        verbose: bool,
    ) -> None:
        self._sandbox = sandbox
        self._spec = sandbox._normalize_inter_layer_spec(spec)
        self._connection_contract = sandbox._normalize_connection_contract(
            self._spec.connection_contract,
            default_name="no_llm",
        )
        self._grid_size = int(grid_size)
        self._subgrid_size = int(subgrid_size)
        self._max_steps = int(max_steps)
        self._movement_assignments = {
            str(agent_type): {
                "module_id": str(assignment.get("module_id", "")),
                "params": dict(assignment.get("params", {}) or {}),
            }
            for agent_type, assignment in movement_assignments.items()
        }
        self._logic_config = LOGIC_HANDLER.normalize_logic_config(
            dict(self._spec.logic_config or {}),
            topology="bipartite",
        )
        self._logic_handler = LOGIC_HANDLER.LogicHandler(
            self._logic_config,
            topology="bipartite",
        )
        self._verbose = bool(verbose)

        self._bottom_layer: MovementLayer | None = None
        self._top_layer: MovementLayer | None = None
        self._movement_runtimes: dict[str, Any] = {}
        self._met_cross_pairs: set[tuple[int, int]] = set()
        self._encounter_log: list[InterLayerEncounterRecord] = []
        self._decisions: dict[int, list[HomophilyDecision]] = {}
        self._interaction_logs: list[LLMInteractionLog] = []
        self._llm_concurrent_requests: int = 1
        self._llm_request_count: int = 0
        self._llm_attempt_count: int = 0
        self._llm_retry_count: int = 0
        self._llm_repaired_response_count: int = 0
        self._llm_failed_request_count: int = 0
        self._movement_history: list[dict[int, tuple[int, int]]] = []
        self._movement_status_history: list[dict[str, dict[str, Any]]] = []
        self._rng = random.Random(seed)
        self._steps_taken = 0

    def _reachable_pair_capacity(self) -> int:
        if self._connection_contract.name == "no_network":
            return 0
        return (
            len(self._bottom_layer.agent_ids if self._bottom_layer else [])
            * len(self._top_layer.agent_ids if self._top_layer else [])
        )

    def _calculate_density(self) -> float:
        reachable_pairs = self._reachable_pair_capacity()
        if reachable_pairs <= 0:
            return 0.0
        return len(self._met_cross_pairs) / reachable_pairs

    def _build_logic_snapshot(self, step_index: int):
        if self._bottom_layer is None or self._top_layer is None:
            raise RuntimeError("Shared layers are not initialized.")
        graph = NetworkSandbox._meeting_graph_from_pairs(
            list(self._bottom_layer.agent_ids) + list(self._top_layer.agent_ids),
            self._met_cross_pairs,
        )
        return self._logic_handler.build_snapshot(
            topology="bipartite",
            layer_agent_counts={
                self._bottom_layer.layer_id: len(self._bottom_layer.agent_ids),
                self._top_layer.layer_id: len(self._top_layer.agent_ids),
            },
            met_pair_count=len(self._met_cross_pairs),
            reachable_pair_capacity=self._reachable_pair_capacity(),
            step_index=step_index,
            graph=graph,
        )

    def _combined_positions(self) -> dict[int, tuple[int, int]]:
        positions: dict[int, tuple[int, int]] = {}
        for layer in (self._bottom_layer, self._top_layer):
            if layer is None:
                continue
            positions.update({int(agent_id): tuple(position) for agent_id, position in layer.positions.items()})
        return positions

    def _combined_initial_positions(self) -> dict[int, tuple[int, int]]:
        positions: dict[int, tuple[int, int]] = {}
        for layer in (self._bottom_layer, self._top_layer):
            if layer is None:
                continue
            positions.update(
                {
                    int(agent_id): tuple(position)
                    for agent_id, position in layer.initial_positions.items()
                }
            )
        return positions

    def _ordered_layers(self) -> list[MovementLayer]:
        if self._bottom_layer is None or self._top_layer is None:
            return []
        return [self._bottom_layer, self._top_layer]

    def _initialize_layers(self) -> None:
        capacity = self._grid_size * self._grid_size
        layers: dict[str, MovementLayer] = {}
        for layer_id in (self._spec.bottom_layer_id, self._spec.top_layer_id):
            agent_ids = list(self._sandbox._agents_by_type.get(layer_id, []))
            if (self._connection_contract.name != "no_network"
                    and len(agent_ids) > capacity * 0.5):
                raise ValueError(
                    f"Too many agents ({len(agent_ids)}) for layer '{layer_id}' on grid "
                    f"{self._grid_size}x{self._grid_size} (max 50% = {int(capacity * 0.5)})"
                )
            assignment = self._movement_assignments[layer_id]
            module_id = str(assignment["module_id"])
            layers[layer_id] = MovementLayer(
                layer_id=layer_id,
                agent_type=layer_id,
                module_id=module_id,
                grid_size=self._grid_size,
                subgrid_size=self._subgrid_size,
                allows_cell_overlap=bool(
                    MOVEMENT_REGISTRY.module_allows_cell_overlap(module_id)
                ),
                agent_ids=agent_ids,
                grid=np.zeros((self._grid_size, self._grid_size), dtype=int),
                cell_occupants={},
                positions={},
                initial_positions={},
            )
        self._bottom_layer = layers[self._spec.bottom_layer_id]
        self._top_layer = layers[self._spec.top_layer_id]

    def _place_shared_layers(self) -> None:
        for layer in self._ordered_layers():
            self._sandbox._place_agents(layer)

    def _build_shared_context(self, layer_id: str, step_index: int) -> MovementStepContext:
        if self._bottom_layer is None or self._top_layer is None:
            raise RuntimeError("Shared layers are not initialized.")
        layer = (
            self._bottom_layer
            if str(layer_id) == self._bottom_layer.layer_id
            else self._top_layer
        )
        combined_positions = self._combined_positions()
        combined_initial_positions = self._combined_initial_positions()
        return MovementStepContext(
            grid_size=layer.grid_size,
            subgrid_size=layer.subgrid_size,
            step_index=int(step_index),
            layer_id=layer.layer_id,
            layer=layer,
            positions=combined_positions,
            initial_positions=combined_initial_positions,
            occupancy=layer.grid,
            agent_ids_by_type={
                self._bottom_layer.agent_type: list(self._bottom_layer.agent_ids),
                self._top_layer.agent_type: list(self._top_layer.agent_ids),
            },
            agent_types_by_id={
                agent_id: self._bottom_layer.agent_type
                for agent_id in self._bottom_layer.agent_ids
            }
            | {
                agent_id: self._top_layer.agent_type
                for agent_id in self._top_layer.agent_ids
            },
            rng=self._rng,
        )

    def _record_movement_snapshot(self) -> None:
        self._movement_history.append(self._combined_positions())

    def _record_movement_status_snapshot(self, step_index: int) -> None:
        status_snapshot: dict[str, dict[str, Any]] = {}
        for layer in self._ordered_layers():
            context = self._build_shared_context(layer.layer_id, step_index)
            runtime = self._movement_runtimes[layer.layer_id]
            status_payload = dict(runtime.export_status(context) or {})
            status_payload.setdefault("module_id", layer.module_id)
            status_payload.setdefault("layer_id", layer.layer_id)
            status_payload.setdefault("agent_type", layer.agent_type)
            status_snapshot[layer.layer_id] = status_payload
        self._movement_status_history.append(status_snapshot)

    def _initialize_movement_runtimes(self) -> None:
        self._movement_runtimes = {}
        for layer in self._ordered_layers():
            assignment = self._movement_assignments[layer.agent_type]
            self._movement_runtimes[layer.layer_id] = MOVEMENT_REGISTRY.build_movement_runtime(
                assignment["module_id"],
                layer.agent_type,
                assignment["params"],
                list(layer.agent_ids),
                dict(layer.initial_positions),
            )

    def _move_layer(
        self,
        layer_id: str,
        step_index: int,
        movement_progress_callback: Callable[[dict[str, Any]], None] | None,
        max_steps: int,
        layer_index: int,
        layer_total: int,
    ) -> None:
        if self._bottom_layer is None or self._top_layer is None:
            raise RuntimeError("Shared layers are not initialized.")
        layer = (
            self._bottom_layer
            if str(layer_id) == self._bottom_layer.layer_id
            else self._top_layer
        )
        self._sandbox._emit_movement_progress_event(
            movement_progress_callback,
            kind="layer_started",
            step_index=step_index,
            max_steps=max_steps,
            layer_id=layer.layer_id,
            layer_index=layer_index,
            layer_total=layer_total,
            module_id=layer.module_id,
            agent_count=len(layer.agent_ids),
            met_pair_count=len(self._met_cross_pairs),
            density=self._calculate_density(),
        )
        context = self._build_shared_context(layer.layer_id, step_index)
        runtime = self._movement_runtimes[layer.layer_id]
        runtime.begin_step(context)

        order = list(layer.agent_ids)
        self._rng.shuffle(order)
        for agent_id in order:
            dr, dc = self._sandbox._coerce_move_delta(runtime.propose_move(agent_id, context))
            if dr == 0 and dc == 0:
                continue

            row_idx, col_idx = layer.positions[agent_id]
            next_row, next_col = row_idx + dr, col_idx + dc
            if not (0 <= next_row < layer.grid_size and 0 <= next_col < layer.grid_size):
                continue
            if (
                not layer.allows_cell_overlap
                and self._sandbox._is_layer_cell_occupied(layer, next_row, next_col)
            ):
                continue

            self._sandbox._remove_agent_from_layer_cell(layer, agent_id, row_idx, col_idx)
            self._sandbox._add_agent_to_layer_cell(layer, agent_id, next_row, next_col)
            layer.positions[agent_id] = (next_row, next_col)

        self._sandbox._emit_movement_progress_event(
            movement_progress_callback,
            kind="layer_completed",
            step_index=step_index,
            max_steps=max_steps,
            layer_id=layer.layer_id,
            layer_index=layer_index,
            layer_total=layer_total,
            module_id=layer.module_id,
            agent_count=len(layer.agent_ids),
            met_pair_count=len(self._met_cross_pairs),
            density=self._calculate_density(),
        )

    def _detect_bottom_to_top_encounters(self, step: int) -> int:
        if self._bottom_layer is None or self._top_layer is None:
            raise RuntimeError("Shared layers are not initialized.")
        new_count = 0
        for bottom_agent_id in self._bottom_layer.agent_ids:
            row_idx, col_idx = self._bottom_layer.positions[bottom_agent_id]
            for row_delta in (-1, 0, 1):
                for col_delta in (-1, 0, 1):
                    target_row = row_idx + row_delta
                    target_col = col_idx + col_delta
                    if not (
                        0 <= target_row < self._grid_size
                        and 0 <= target_col < self._grid_size
                    ):
                        continue
                    for top_agent_id in self._top_layer.cell_occupants.get(
                        (target_row, target_col),
                        set(),
                    ):
                        pair = (int(bottom_agent_id), int(top_agent_id))
                        if pair in self._met_cross_pairs:
                            continue
                        self._met_cross_pairs.add(pair)
                        self._encounter_log.append(
                            InterLayerEncounterRecord(
                                source_agent_id=int(bottom_agent_id),
                                target_agent_id=int(top_agent_id),
                                step=int(step),
                            )
                        )
                        new_count += 1
        return new_count

    def _prepare_bottom_layer_homophily_jobs(
        self,
        batch_size: int,
        *,
        scope_index: int = 0,
    ) -> tuple[list[_LLMPromptJob], list[int]]:
        """Prepare deterministic jobs for this order without LLM execution."""
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        if self._bottom_layer is None or self._top_layer is None:
            return [], []

        if self._connection_contract.name in _NO_PROMPT_CONTRACT_NAMES:
            return [], []
        contract = self._sandbox._materialize_contract(
            self._spec.bottom_layer_id,
            self._connection_contract,
            topology="cross",
        )

        encounter_graph = nx.Graph()
        encounter_graph.add_nodes_from(self._bottom_layer.agent_ids)
        encounter_graph.add_nodes_from(self._top_layer.agent_ids)
        encounter_graph.add_edges_from(self._met_cross_pairs)

        jobs: list[_LLMPromptJob] = []
        evaluated_agent_ids: list[int] = []
        for bottom_agent_id in self._bottom_layer.agent_ids:
            neighbours = sorted(encounter_graph.neighbors(bottom_agent_id))
            if not neighbours:
                continue
            evaluated_agent_ids.append(int(bottom_agent_id))
            evaluating_agent = self._sandbox._agents[bottom_agent_id]
            for batch_start in range(0, len(neighbours), batch_size):
                batch_ids = neighbours[batch_start : batch_start + batch_size]
                batch_agents = [self._sandbox._agents[target_id] for target_id in batch_ids]
                system_prompt, user_prompt = self._sandbox._format_batch_prompt(
                    evaluating_agent,
                    batch_agents,
                    contract,
                )
                jobs.append(
                    _LLMPromptJob(
                        job_index=len(jobs),
                        batch_index=(batch_start // batch_size) + 1,
                        agent_id=int(bottom_agent_id),
                        batch_ids=tuple(int(batch_id) for batch_id in batch_ids),
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        scope_kind="inter_layer_order",
                        scope_id=self._spec.order_id,
                        scope_index=int(scope_index),
                    )
                )
        return jobs, evaluated_agent_ids

    def _commit_bottom_layer_homophily(
        self,
        decisions: dict[int, list[HomophilyDecision]],
        logs: list[LLMInteractionLog],
        *,
        llm_request_count: int,
        llm_concurrent_requests: int,
        llm_metrics: dict[str, int],
    ) -> None:
        self._decisions = {
            int(agent_id): list(decision_list)
            for agent_id, decision_list in decisions.items()
        }
        self._interaction_logs = list(logs)
        self._llm_request_count = int(llm_request_count)
        self._llm_attempt_count = int(llm_metrics.get("llm_attempt_count", 0) or 0)
        self._llm_retry_count = int(llm_metrics.get("llm_retry_count", 0) or 0)
        self._llm_repaired_response_count = int(
            llm_metrics.get("llm_repaired_response_count", 0) or 0
        )
        self._llm_failed_request_count = int(
            llm_metrics.get("llm_failed_request_count", 0) or 0
        )
        self._llm_concurrent_requests = int(llm_concurrent_requests)

    def _run_bottom_layer_homophily(
        self,
        llm_callable: Callable[[str, str], str] | None,
        batch_size: int,
    ) -> None:
        self._commit_bottom_layer_homophily(
            {},
            [],
            llm_request_count=0,
            llm_concurrent_requests=(
                _effective_llm_concurrency(llm_callable)
                if llm_callable is not None
                else 1
            ),
            llm_metrics=_llm_outcome_metrics([]),
        )
        if llm_callable is None:
            return
        jobs, evaluated_agent_ids = self._prepare_bottom_layer_homophily_jobs(
            batch_size
        )
        outcomes, concurrency = _execute_llm_prompt_jobs(
            jobs,
            llm_callable,
        )
        decisions, logs = self._sandbox._parse_homophily_responses(
            jobs,
            outcomes,
            evaluated_agent_ids,
        )
        self._commit_bottom_layer_homophily(
            decisions,
            logs,
            llm_request_count=len(jobs),
            llm_concurrent_requests=concurrency,
            llm_metrics=_llm_outcome_metrics(outcomes),
        )

    def _planned_homophily_request_count(self, batch_size: int) -> int:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        if (
            self._bottom_layer is None
            or self._connection_contract.name in _NO_PROMPT_CONTRACT_NAMES
        ):
            return 0
        target_counts = {int(agent_id): 0 for agent_id in self._bottom_layer.agent_ids}
        for bottom_agent_id, _top_agent_id in self._met_cross_pairs:
            if int(bottom_agent_id) in target_counts:
                target_counts[int(bottom_agent_id)] += 1
        return sum(
            math.ceil(target_count / batch_size)
            for target_count in target_counts.values()
            if target_count > 0
        )

    def _build_result(self) -> InterLayerOrderResult:
        if self._bottom_layer is None or self._top_layer is None:
            raise RuntimeError("Shared layers are not initialized.")

        directed_graph = nx.DiGraph()
        ordered_agent_ids = list(self._bottom_layer.agent_ids) + list(self._top_layer.agent_ids)
        directed_graph.add_nodes_from(ordered_agent_ids)
        if self._connection_contract.name == "no_network":
            # Nodes only: the no-network policy creates no edges between the
            # two layers, but keeps every participant in the graph.
            pass
        elif self._connection_contract.name == "no_llm":
            # Pairs are already unique and ordered bottom → top.
            directed_graph.add_edges_from(
                sorted(self._met_cross_pairs),
                connection_basis="spatial_encounter",
                llm_evaluated=False,
            )
        else:
            for decision_list in self._decisions.values():
                for decision in decision_list:
                    if decision.accepted:
                        directed_graph.add_edge(
                            decision.source_agent_id,
                            decision.target_agent_id,
                            reasoning=str(decision.reasoning or ""),
                            connection_basis="llm_decision",
                            llm_evaluated=True,
                        )

        final_positions = self._combined_positions()
        total_decisions = sum(len(decision_list) for decision_list in self._decisions.values())
        total_accepted = sum(
            1
            for decision_list in self._decisions.values()
            for decision in decision_list
            if decision.accepted
        )
        reachable_pair_capacity = self._reachable_pair_capacity()
        meeting_density = self._calculate_density()
        logic_status = self._logic_handler.export_status()

        agent_metadata: dict[int, dict[str, str]] = {}
        for layer, role in (
            (self._bottom_layer, "bottom"),
            (self._top_layer, "top"),
        ):
            for agent_id in layer.agent_ids:
                agent_record = self._sandbox._agents[agent_id]
                agent_metadata[int(agent_id)] = {
                    "type": str(agent_record.agent_type),
                    "profile": str(agent_record.profile),
                    "movement_module": str(layer.module_id),
                    "movement_layer": str(layer.layer_id),
                    "inter_layer_role": role,
                }

        metadata = {
            "order_id": self._spec.order_id,
            "bottom_layer_id": self._bottom_layer.layer_id,
            "top_layer_id": self._top_layer.layer_id,
            "bottom_module_id": self._bottom_layer.module_id,
            "top_module_id": self._top_layer.module_id,
            "grid_size": self._grid_size,
            "subgrid_size": self._subgrid_size,
            "bottom_agent_count": len(self._bottom_layer.agent_ids),
            "top_agent_count": len(self._top_layer.agent_ids),
            "agent_count": len(ordered_agent_ids),
            "meeting_density": meeting_density,
            "met_pair_count": len(self._met_cross_pairs),
            "steps_taken": self._steps_taken,
            "movement_assignments": {
                self._bottom_layer.layer_id: dict(
                    self._movement_assignments.get(self._bottom_layer.layer_id, {})
                ),
                self._top_layer.layer_id: dict(
                    self._movement_assignments.get(self._top_layer.layer_id, {})
                ),
            },
            "logic_config": copy.deepcopy(self._logic_config),
            "logic_status": logic_status,
            "density_basis": "reachable_inter_layer_pairs",
            "reachable_pair_capacity": reachable_pair_capacity,
            "prompt_mode": (
                "None"
                if self._connection_contract.name in _NO_PROMPT_CONTRACT_NAMES
                else self._connection_contract.name
            ),
            "contract_name": self._connection_contract.name,
            "connection_mode": (
                "none"
                if self._connection_contract.name == "no_network"
                else "encounter_directed"
                if self._connection_contract.name == "no_llm"
                else "llm"
            ),
            "include_profiles": self._connection_contract.include_profiles,
            "connection_edge_count": directed_graph.number_of_edges(),
            "total_decisions": total_decisions,
            "total_accepted": total_accepted,
            "llm_request_count": (
                0 if self._connection_contract.name in _NO_PROMPT_CONTRACT_NAMES else self._llm_request_count
            ),
            "llm_attempt_count": (
                0 if self._connection_contract.name in _NO_PROMPT_CONTRACT_NAMES else self._llm_attempt_count
            ),
            "llm_retry_count": (
                0 if self._connection_contract.name in _NO_PROMPT_CONTRACT_NAMES else self._llm_retry_count
            ),
            "llm_repaired_response_count": (
                0
                if self._connection_contract.name in _NO_PROMPT_CONTRACT_NAMES
                else self._llm_repaired_response_count
            ),
            "llm_failed_request_count": (
                0
                if self._connection_contract.name in _NO_PROMPT_CONTRACT_NAMES
                else self._llm_failed_request_count
            ),
            "llm_concurrent_requests": (
                0
                if self._connection_contract.name in _NO_PROMPT_CONTRACT_NAMES
                else self._llm_concurrent_requests
            ),
            "llm_scheduling_mode": (
                "not_applicable"
                if self._connection_contract.name in _NO_PROMPT_CONTRACT_NAMES
                else "global_phase_pool"
            ),
            "acceptance_rate": (
                total_accepted / total_decisions
                if total_decisions
                else None
                if self._connection_contract.name in _NO_PROMPT_CONTRACT_NAMES
                else 0.0
            ),
        }

        return InterLayerOrderResult(
            order_id=self._spec.order_id,
            bottom_layer_id=self._bottom_layer.layer_id,
            top_layer_id=self._top_layer.layer_id,
            movement_history=[dict(snapshot) for snapshot in self._movement_history],
            movement_status_history=[
                {
                    str(layer_id): dict(layer_status or {})
                    for layer_id, layer_status in dict(snapshot).items()
                }
                for snapshot in self._movement_status_history
            ],
            encounters=list(self._encounter_log),
            decisions={int(agent_id): list(decision_list) for agent_id, decision_list in self._decisions.items()},
            directed_graph=directed_graph,
            agent_metadata=agent_metadata,
            final_positions=final_positions,
            steps_taken=self._steps_taken,
            metadata=metadata,
            interaction_logs=list(self._interaction_logs),
        )

    def run(
        self,
        llm_callable: Callable[[str, str], str] | None,
        batch_size: int,
        movement_progress_callback: Callable[[dict[str, Any]], None] | None,
        sequence_progress_callback: Callable[[dict[str, Any]], None] | None,
        *,
        _defer_llm: bool = False,
    ) -> InterLayerOrderResult | None:
        self._interaction_logs = []
        self._llm_request_count = 0
        self._llm_attempt_count = 0
        self._llm_retry_count = 0
        self._llm_repaired_response_count = 0
        self._llm_failed_request_count = 0
        self._llm_concurrent_requests = 1
        self._initialize_layers()
        if self._connection_contract.name == "no_network":
            for layer in self._ordered_layers():
                layer.positions = self._sandbox._standalone_positions(
                    list(layer.agent_ids), self._grid_size
                )
                layer.initial_positions = dict(layer.positions)
            self._record_movement_snapshot()
            self._llm_concurrent_requests = 0
            return None if _defer_llm else self._build_result()
        self._place_shared_layers()
        self._initialize_movement_runtimes()
        self._record_movement_snapshot()
        self._record_movement_status_snapshot(step_index=0)

        self._detect_bottom_to_top_encounters(step=0)
        density = self._calculate_density()
        logic_snapshot = self._build_logic_snapshot(0)
        self._logic_handler.compute(logic_snapshot)
        terminated = self._logic_handler.should_terminate(logic_snapshot)
        ordered_layers = [
            {
                "layer_id": layer.layer_id,
                "module_id": layer.module_id,
                "agent_count": len(layer.agent_ids),
            }
            for layer in self._ordered_layers()
        ]
        self._sandbox._emit_movement_progress_event(
            movement_progress_callback,
            kind="movement_started",
            step_index=0,
            max_steps=self._max_steps,
            met_pair_count=len(self._met_cross_pairs),
            density=density,
            layer_total=len(ordered_layers),
            ordered_layers=ordered_layers,
        )

        step_index = 0
        reachable_pairs = self._reachable_pair_capacity()
        while (
            reachable_pairs > 0
            and not terminated
            and step_index < self._max_steps
        ):
            step_index += 1
            self._sandbox._emit_movement_progress_event(
                movement_progress_callback,
                kind="step_started",
                step_index=step_index,
                max_steps=self._max_steps,
                met_pair_count=len(self._met_cross_pairs),
                density=density,
                layer_total=2,
            )
            self._move_layer(
                self._spec.top_layer_id,
                step_index,
                movement_progress_callback,
                self._max_steps,
                1,
                2,
            )
            self._move_layer(
                self._spec.bottom_layer_id,
                step_index,
                movement_progress_callback,
                self._max_steps,
                2,
                2,
            )
            new_encounters = self._detect_bottom_to_top_encounters(step=step_index)
            self._record_movement_snapshot()
            self._record_movement_status_snapshot(step_index=step_index)
            density = self._calculate_density()
            logic_snapshot = self._build_logic_snapshot(step_index)
            self._logic_handler.compute(logic_snapshot)
            terminated = self._logic_handler.should_terminate(logic_snapshot)
            self._sandbox._emit_movement_progress_event(
                movement_progress_callback,
                kind="step_completed",
                step_index=step_index,
                max_steps=self._max_steps,
                new_meetings=new_encounters,
                met_pair_count=len(self._met_cross_pairs),
                density=density,
                layer_total=2,
            )
            if self._verbose and step_index % 50 == 0:
                print(
                    f"[sandbox] inter-layer order {self._spec.order_id} step {step_index}: "
                    f"density={density:.4f} logic_stop={terminated} encounters={len(self._met_cross_pairs)} "
                    f"new={new_encounters}"
                )

        self._steps_taken = step_index
        stop_reason = self._sandbox._logic_stop_reason(self._logic_handler)
        if reachable_pairs <= 0:
            stop_reason = "no_reachable_pairs"
        elif step_index >= self._max_steps and not terminated:
            stop_reason = "max_steps_reached"
        self._sandbox._emit_movement_progress_event(
            movement_progress_callback,
            kind="movement_completed",
            step_index=step_index,
            max_steps=self._max_steps,
            met_pair_count=len(self._met_cross_pairs),
            density=density,
            layer_total=2,
            stop_reason=stop_reason,
        )

        if _defer_llm:
            return None

        if (
            self._connection_contract.name not in _NO_PROMPT_CONTRACT_NAMES
            and llm_callable is None
        ):
            raise ValueError(
                f"Inter-layer order '{self._spec.order_id}' uses an LLM "
                "connection contract, but no LLM callable was supplied."
            )

        if self._connection_contract.name not in _NO_PROMPT_CONTRACT_NAMES:
            self._sandbox._emit_sequence_progress_event(
                sequence_progress_callback,
                kind="homophily_started",
                order_id=self._spec.order_id,
                bottom_layer_id=self._spec.bottom_layer_id,
                top_layer_id=self._spec.top_layer_id,
                step_index=self._steps_taken,
                met_pair_count=len(self._met_cross_pairs),
                meeting_density=density,
                llm_request_count=self._planned_homophily_request_count(batch_size),
                llm_concurrent_requests=_effective_llm_concurrency(llm_callable),
            )
            self._run_bottom_layer_homophily(llm_callable, batch_size)
            total_decisions = sum(
                len(decision_list) for decision_list in self._decisions.values()
            )
            total_accepted = sum(
                1
                for decision_list in self._decisions.values()
                for decision in decision_list
                if decision.accepted
            )
            self._sandbox._emit_sequence_progress_event(
                sequence_progress_callback,
                kind="homophily_completed",
                order_id=self._spec.order_id,
                bottom_layer_id=self._spec.bottom_layer_id,
                top_layer_id=self._spec.top_layer_id,
                step_index=self._steps_taken,
                met_pair_count=len(self._met_cross_pairs),
                meeting_density=density,
                total_decisions=total_decisions,
                total_accepted=total_accepted,
                llm_request_count=self._llm_request_count,
                llm_attempt_count=self._llm_attempt_count,
                llm_retry_count=self._llm_retry_count,
                llm_repaired_response_count=self._llm_repaired_response_count,
                llm_failed_request_count=self._llm_failed_request_count,
                llm_concurrent_requests=self._llm_concurrent_requests,
            )

        return self._build_result()


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def load_and_run(
    csv_path: str | Path,
    contracts: list[HomophilyContract],
    participating_types: list[str],
    grid_size: int,
    llm_callable: Callable[[str, str], str] | None = None,
    batch_size: int = 20,
    max_steps: int = 10_000,
    seed: int | None = None,
    subgrid_size: int | None = None,
    movement_assignments: dict[str, dict[str, Any]] | None = None,
    logic_assignments: dict[str, dict[str, Any]] | None = None,
    movement_progress_callback: Callable[[dict[str, Any]], None] | None = None,
    sequence_progress_callback: Callable[[dict[str, Any]], None] | None = None,
    verbose: bool = True,
) -> SequentialNetworkResult:
    """One-shot API: load CSV, register contracts, run ordered layer execution.
    """
    sandbox = NetworkSandbox(verbose=verbose)
    sandbox.load_agents(csv_path)

    for contract in contracts:
        sandbox.register_contract(contract)

    return sandbox.run_layer_sequence(
        participating_types=participating_types,
        grid_size=grid_size,
        llm_callable=llm_callable,
        batch_size=batch_size,
        max_steps=max_steps,
        seed=seed,
        subgrid_size=subgrid_size,
        movement_assignments=movement_assignments,
        logic_assignments=logic_assignments,
        movement_progress_callback=movement_progress_callback,
        sequence_progress_callback=sequence_progress_callback,
    )
