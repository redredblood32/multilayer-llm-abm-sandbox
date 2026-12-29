from __future__ import annotations
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict

from typing import Any
from simulation_engine.sub_agents.agent_task_planner import (
    TASK_PLANNER_HISTORY_DP_LIMIT,
    Agent_task_planner,
)
from simulation_engine.sub_agents.agent_decomposition import (
    AgentDecompositionRetrievalError,
    Agent_decomposition,
    normalize_pathway_package,
    normalize_profile,
    pathway_package_fingerprint,
)
from simulation_engine.sub_agents.agent_memory import Memory
from simulation_engine.sub_agents.agent_grounding_schema import normalize_agent_pathways
from simulation_engine.sub_agents.agent_prompt_design import (
    AgentPromptDesignError,
    validate_agent_profile,
    validate_agent_prompt_design,
)
from simulation_engine.sub_agents.agent_responder import Agent_responder, normalize_surroundings
from simulation_engine.sub_agents.agent_summary import Agent_summary
from simulation_engine.sub_agents.agent_tool_execution import Agent_tool_execution
from simulation_engine.sub_agents.agent_tool_planner import Agent_tool_planner
from simulation_engine.sub_agents.pathway_retrieval import (
    PathwayRetrievalRegistry,
    PathwayRetrievalSettings,
    PathwayRetriever,
    enumerate_pathways,
)
from simulation_engine.runtime.exposure_backend import normalize_agent_exposures
from simulation_engine.runtime.prompt_snapshot_projection import (
    connected_element_ids,
    validate_abm_prompt_snapshot,
    validate_network_prompt_snapshot,
)
from simulation_engine.contracts.reflection_v2_contract import (
    REFLECTION_ENVELOPE_SCHEMA_VERSION,
    build_answer_slot_basis,
    canonical_json_sha256,
    load_vendored_contract_manifest,
    validate_reflection_decision_envelope,
)






class Agent:
    LLM_ROLES = (
        "task_planner",
        "decomposition",
        "responder",
        "summary",
        "tool_planner",
        "tool_execution",
    )

    def __init__(
        self,
        id: int | str,
        narrative: str = "",
        element_active: bool = True,
        network: Any = None,
        llm: Any = None,
        memory_summarize: bool = True,
        memory_token_limit: int = 65000,
        ABM_snapshot: Any = None,
        contract: Any = None,
        profile: Any = "",
        agent_prompt_design: Mapping[str, Any] | None = None,
        agent_type: Any = None,
        pathways: list[dict[str, Any]] | None = None,
        llm_roles: Mapping[str, Any] | None = None,
        exposures: Mapping[str, Any] | None = None,
        self_termination_access: bool = False,
        temporary_exit_access: bool = False,
        allow_sharing: bool = True,
        pathway_retention_limit: int = 60,
        decomposition_query_limit: int | None = None,
        pathway_embeddings: Mapping[str, Any] | None = None,
    ):
        # STEP 1 - VAR SECTION: core identity and runtime control flags.
        self.id = id
        self.element_type = "Agent"
        self.agent_type = _normalize_agent_type(agent_type)
        self.narrative = narrative
        if contract is not None:
            raise AgentPromptDesignError(
                "Legacy Agent contract input is unsupported; use "
                "agent_prompt_design and profile"
            )
        self.profile = validate_agent_profile(profile)
        self.exposures = normalize_agent_exposures(
            exposures,
            expected_owner_id=id,
        )
        self.pathways = self._normalize_owned_pathways(pathways)
        self.element_active = element_active
        self.network = network
        self.routing_network_snapshot = network if isinstance(network, dict) else {}
        self.llm = llm
        self.llm_roles: dict[str, Any] = {}
        if llm_roles is not None:
            self._set_llm_roles(llm_roles)
        if not isinstance(memory_summarize, bool):
            raise TypeError("memory_summarize must be bool")
        if isinstance(memory_token_limit, bool) or not isinstance(memory_token_limit, int) or memory_token_limit <= 0:
            raise ValueError("memory_token_limit must be a positive integer")
        self.memory_summarize = memory_summarize
        self.memory_token_limit = memory_token_limit
        from simulation_engine.sub_agents.decomposition_settings import normalize_decomposition_settings
        retrieval_settings = normalize_decomposition_settings({
            "pathway_retention_limit": pathway_retention_limit,
            "decomposition_query_limit": decomposition_query_limit,
        })
        self.pathway_retention_limit = retrieval_settings["pathway_retention_limit"]
        self.decomposition_query_limit = retrieval_settings["decomposition_query_limit"]
        self.ABM_snapshot = ABM_snapshot
        self.ABM_snapshot_temporal: dict[str, Any] = {}
        self.ABM_snapshot_spatial: dict[str, Any] = {}
        if not isinstance(self_termination_access, bool):
            raise TypeError("self_termination_access must be a boolean")
        # Presentation permission: only changes Tool Planner instructions.
        self.allow_sharing = bool(allow_sharing)
        self.self_termination_access = self_termination_access
        if not isinstance(temporary_exit_access, bool):
            raise TypeError("temporary_exit_access must be a boolean")
        self.temporary_exit_access = temporary_exit_access
        self.termination_condition: str | None = None
        self.temporary_exit_rules: list[dict[str, Any]] = []
        self.agent_prompt_design: dict[str, Any] | None = None
        self.task_planner_instructions = ""
        self.responder_instructions = ""
        self.authored_task = ""
        self.authored_items: list[dict[str, Any]] = []
        if agent_prompt_design is not None:
            self.configure_prompt_design(agent_prompt_design)


        # STEP 2 - VAR SECTION: runtime-owned prompt context.
        self.pdf_uploads: list[dict[str, Any]] = []

        # STEP 3 - VAR SECTION: tool decomposition runtime state.
        self.tool_id: int = 0
        self.tools_detected: list[dict[str, Any]] = []
        self.decomposed_tools: dict[int, dict[str, Any]] = {}
        self._pending_lifecycle_requests: list[dict[str, Any]] = []

        # STEP 4 - VAR SECTION: agent task payload to feed downstream decision logic.
        self.json_task: dict[str, Any] = {
            "agent_id": self.id,
            "element_type": self.element_type,
            "agent_type": self.agent_type,
            "task_planner_instructions": self.task_planner_instructions,
            "responder_instructions": self.responder_instructions,
            "profile": self.profile,
            "memory": [],
            "memory_meta": {},
            "ABM_snapshot": self.ABM_snapshot,
            "network_snapshot": self.network,
            "pathway_package": self._agentic_copy(
                self.pathways, label="Agent pathways"
            ),
            "task": self.authored_task,
            "authored_items": [],
            "pdf_uploads": [],
            "element_active": self.element_active,
            "allow_sharing": self.allow_sharing,
            "self_termination_access": self.self_termination_access,
            "temporary_exit_access": self.temporary_exit_access,
        }



        # Agent-owned grounding infrastructure. These objects survive decision
        # points so embedding models and pathway indexes can be reused.


        self.agentic_run_id = "agent-local"
        self.decomposition_contract_version = None
        # Retained as an internal retrieval compatibility mirror. Its value is
        # now the standalone run ID, never a run/Agent delimiter composite.
        self.agentic_run_identity = self.agentic_run_id
        self.pathway_retrieval_registry = PathwayRetrievalRegistry()
        self.pathway_retriever = PathwayRetriever(
            registry=self.pathway_retrieval_registry,
            settings=PathwayRetrievalSettings.from_run_config(pathway_embeddings),
        )
        # Latest sanitized diagnostic result. It is never fed back into the
        # Agent and is replaced at the next decision point.
        self.generation_pipeline: dict[str, Any] | None = None
        self.pipeline_rejections: list[dict[str, Any]] = []


        # Decision-point workers. These exist only while one decision point is
        # being processed and are cleared after its trace has been copied.

        self.agent_task_planner: Agent_task_planner | None = None
        self.agent_decomposition: Agent_decomposition | None = None
        self.agent_responder: Agent_responder | None = None
        self.agent_tool_planner: Agent_tool_planner | None = None
        self.agent_tool_execution: Agent_tool_execution | None = None
        self.agentic_answer_ledger: list[dict[str, Any]] = []
        self.agentic_response_records: list[dict[str, Any]] = []
        self._agentic_invocation_counter = 0
        self._tool_provenance_queue: list[dict[str, str]] = []
        self._active_decision_context_id: str | None = None
        self.agent_summary = Agent_summary(llm=self._llm_for("summary"))
        # STEP 5 - build memory system and prime json_task profile/memory fields.
        self.build_memory_system()
        self.update_profile_to_json_task()
        self.update_memory_to_json_task()


    @staticmethod
    def _agentic_copy(value: Any, *, label: str) -> Any:
        """Create a detached JSON-safe copy for an invocation boundary."""
        try:
            jsonable = _to_jsonable(value)
            return json.loads(
                json.dumps(
                    jsonable,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{label} must be JSON-compatible") from exc

    @staticmethod
    def _pathway_text(value: Any, *, label: str) -> str:
        if not isinstance(value, str):
            raise TypeError(f"{label} must be a string")
        text = " ".join(value.split())
        if not text:
            raise ValueError(f"{label} must be non-empty")
        return text

    @classmethod
    def _normalize_owned_pathways(
        cls, pathways: Any
    ) -> list[dict[str, Any]]:
        """Validate and detach the Agent-owned canonical pathway package."""
        del cls
        normalized = normalize_agent_pathways(pathways) or []
        # Enumeration remains a final compatibility assertion for retrieval.
        normalize_pathway_package(normalized)
        return normalized

    def _owned_pathway_copy(self) -> list[dict[str, Any]]:
        normalized = self._normalize_owned_pathways(self.pathways)
        return self._agentic_copy(normalized, label="Agent pathways")

    @staticmethod
    def _redact_agentic_text(value: str) -> str:
        """Redact common credential forms from diagnostic text."""
        redacted = re.sub(
            r"(?i)\b(authorization)\s*[:=]\s*(?:bearer\s+)?[^\s,;]+",
            r"\1=[REDACTED]",
            value,
        )
        redacted = re.sub(
            r"(?i)\b(api[_-]?key|client[_-]?secret|password|private[_-]?key|"
            r"access[_-]?token|refresh[_-]?token|token)\b\s*[:=]\s*"
            r"[\"']?[^\"'\s,;}]+",
            r"\1=[REDACTED]",
            redacted,
        )
        redacted = re.sub(
            r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+",
            "Bearer [REDACTED]",
            redacted,
        )
        return redacted

    @staticmethod
    def _agentic_error(error: Any) -> str:
        """Return a compact diagnostic without retaining exception objects."""
        message = " ".join(str(error or type(error).__name__).split())
        if not message:
            message = type(error).__name__
        return Agent._redact_agentic_text(message)[:2000]

    def configure_agentic_runtime(
        self,
        *,
        run_id: Any | None = None,
        run_identity: Any | None = None,
        retriever: Any | None = None,
        memory_summarizer: Any | None = None,
        llm_roles: Mapping[str, Any] | None = None,
        decomposition_contract_version: str | None = None,
    ) -> dict[str, Any]:
        """
        Later processor integration seam.

        The Agent remains functional with its local defaults. A processor may
        replace the run identity and/or supply a run-shared retriever.
        """
        if run_id is not None and run_identity is not None:
            raise ValueError("supply run_id, not both run_id and run_identity")
        from simulation_engine.sub_agents.decomposition_v2 import check_version
        check_version(decomposition_contract_version)
        self.decomposition_contract_version = decomposition_contract_version
        configured_run_id = run_id if run_id is not None else run_identity
        if configured_run_id is not None:
            if (
                isinstance(configured_run_id, bool)
                or not isinstance(configured_run_id, str)
                or not configured_run_id.strip()
            ):
                raise ValueError("run_id must be a non-empty string")
            self.agentic_run_id = self._agentic_copy(
                configured_run_id.strip(),
                label="run_id",
            )
            self.agentic_run_identity = self.agentic_run_id

        if retriever is not None:
            if not callable(getattr(retriever, "retrieve", None)):
                raise TypeError(
                    "retriever must provide a callable retrieve() method"
                )
            self.pathway_retriever = retriever

        if memory_summarizer is not None:
            if not callable(memory_summarizer):
                raise TypeError("memory_summarizer must be callable")
            self.agent_summary = memory_summarizer
            self.build_memory_system().set_summarizer(memory_summarizer)

        if llm_roles is not None:
            self._set_llm_roles(llm_roles)
            if isinstance(self.agent_summary, Agent_summary):
                self.agent_summary.llm = self._llm_for("summary")
            self.build_memory_system().set_summarizer(self.agent_summary)

        return {
            "run_id": self._agentic_copy(
                self.agentic_run_id,
                label="run_id",
            ),
            "retriever_type": type(self.pathway_retriever).__name__,
            "memory_summarizer_type": type(self.agent_summary).__name__,
            "llm_roles": sorted(self.llm_roles),
        }

    def _set_llm_roles(self, llm_roles: Mapping[str, Any]) -> None:
        if not isinstance(llm_roles, Mapping):
            raise TypeError("llm_roles must be a dictionary")
        if set(llm_roles) != set(self.LLM_ROLES):
            raise ValueError(
                "llm_roles must contain exactly: " + ", ".join(self.LLM_ROLES)
            )
        normalized = dict(llm_roles)
        invalid = [role for role in self.LLM_ROLES if not callable(normalized[role])]
        if invalid:
            raise TypeError(f"llm_roles contains non-callable roles: {invalid}")
        self.llm_roles = normalized

    def _llm_for(self, role: str) -> Any:
        if self.llm_roles:
            if set(self.llm_roles) != set(self.LLM_ROLES):
                raise ValueError("Agent LLM role registry is incomplete")
            return self.llm_roles[role]
        return self.llm

    def _reset_agentic_workers(self) -> None:
        """
        Remove decision-point reasoning state.

        Memory and the reusable pathway retriever are deliberately preserved.
        """
        self.agent_task_planner = None
        self.agent_decomposition = None
        self.agent_responder = None
        self.agent_tool_planner = None
        self.agent_tool_execution = None
        self.agentic_answer_ledger = []
        self.agentic_response_records = []








    def read_contract(self, contract: Any | None = None) -> dict[str, Any]:
        del contract
        raise AgentPromptDesignError(
            "Legacy Agent contracts are unsupported; use configure_prompt_design()"
        )

    def configure_prompt_design(
        self,
        prompt_design: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Atomically install the strict researcher-authored prompt design."""
        normalized = validate_agent_prompt_design(
            prompt_design,
            self_termination_access=self.self_termination_access,
            temporary_exit_access=self.temporary_exit_access,
        )
        detached = self._agentic_copy(normalized, label="Agent prompt design")
        self.agent_prompt_design = detached
        self.termination_condition = detached.get("termination_condition")
        self.temporary_exit_rules = self._agentic_copy(
            detached.get("temporary_exit_rules", []),
            label="temporary exit rules",
        )
        self.task_planner_instructions = detached["task_planner_instructions"]
        self.responder_instructions = detached["responder_instructions"]
        self.authored_task = detached["authored_task"]
        self.authored_items = self._agentic_copy(
            detached["authored_items"],
            label="authored items",
        )
        json_task = getattr(self, "json_task", None)
        if isinstance(json_task, dict):
            json_task["task_planner_instructions"] = self.task_planner_instructions
            json_task["responder_instructions"] = self.responder_instructions
            json_task["task"] = self.authored_task
            json_task["authored_items"] = self._agentic_copy(
                self.authored_items,
                label="authored items mirror",
            )
        return self._agentic_copy(detached, label="Agent prompt design")

    def _temporary_exit_planner_context(self) -> dict[str, Any] | None:
        """Build the trusted temporary-exit Tool Planner context, or None.

        The current colour comes from the processor-owned lifecycle state
        mirror, never from Agent narration or Memory.
        """
        if not self.temporary_exit_access or not self.temporary_exit_rules:
            return None
        json_task = getattr(self, "json_task", None)
        lifecycle_state = (
            json_task.get("lifecycle_state", {})
            if isinstance(json_task, Mapping)
            else {}
        )
        raw_color = (
            lifecycle_state.get("lastTriggerColor")
            if isinstance(lifecycle_state, Mapping)
            else None
        )
        current_color = (
            str(raw_color).strip().lower()
            if isinstance(raw_color, str) and str(raw_color).strip()
            else None
        )
        return {
            "enabled": True,
            "current_color": current_color,
            "rules": self._agentic_copy(
                [
                    {
                        "rule_id": rule["rule_id"],
                        "exit_colors": list(rule["exit_colors"]),
                        "condition": rule["condition"],
                        "return_colors": list(rule["return_colors"]),
                    }
                    for rule in self.temporary_exit_rules
                    if isinstance(rule, Mapping)
                    and isinstance(rule.get("rule_id"), str)
                ],
                label="temporary exit planning rules",
            ),
        }

    def _reflection_context_rows(
        self,
        *,
        abm_snapshot: Any,
        decision_context_id: str,
        decision_point: int,
        tick: int,
    ) -> dict[str, list[dict[str, Any]]]:
        """Project only frozen placement/grid fields needed by Reflection."""
        snapshot = abm_snapshot if isinstance(abm_snapshot, Mapping) else {}
        current_subgrid = snapshot.get("current_subgrid")
        if not isinstance(current_subgrid, Mapping):
            current_subgrid = self.ABM_snapshot_spatial
        subgrid = current_subgrid.get("subgrid_id")
        attributes = current_subgrid.get("attributes")
        if not isinstance(attributes, Mapping):
            attributes = {}
        cell_state = attributes.get("subgrid_colour", "")
        base = {
            "agent_id": self.id,
            "decision_context_id": decision_context_id,
            "decision_point": decision_point,
            "tick": tick,
            "active_step": tick,
        }
        spatial: dict[str, Any] = {}
        if subgrid is not None:
            spatial["subgrid"] = self._agentic_copy(
                subgrid,
                label="ABM subgrid",
            )
        if cell_state not in (None, ""):
            spatial["cell_state"] = self._agentic_copy(
                cell_state,
                label="ABM cell state",
            )
        placement = [{**base, **spatial}]
        grid = (
            [{**base, **spatial}]
            if "subgrid" in spatial or "cell_state" in spatial
            else []
        )
        return self._agentic_copy(
            {
                "grid_state_table": grid,
                "agent_placement_table": placement,
            },
            label="Reflection context rows",
        )

    def build_task_from_json_task(self) -> dict[str, Any]:
        """
        Freeze the current Agent context for one agentic invocation.

        Individual sub-agents construct their own prompts from their dedicated
        contracts. This method therefore returns context, not an LLM prompt.
        """
        prompt_design = validate_agent_prompt_design(
            self.agent_prompt_design,
            self_termination_access=self.self_termination_access,
            temporary_exit_access=self.temporary_exit_access,
        )
        pathways = self._owned_pathway_copy()
        self.json_task["pathway_package"] = self._agentic_copy(
            pathways, label="pathway package mirror"
        )
        self.update_profile_to_json_task()
        decision_point, tick = self._abm_temporal()
        if isinstance(decision_point, bool) or not isinstance(decision_point, int):
            raise ValueError(
                "Agent decision context requires an integer decision_point"
            )
        if isinstance(tick, bool) or not isinstance(tick, int):
            raise ValueError("Agent decision context requires an integer tick")
        memory_obj = self.build_memory_system()
        memory_snapshot = memory_obj.freeze_view(
            decision_point=decision_point,
            tick=tick,
        )
        recent_decision_points = memory_obj.freeze_recent_decision_points(
            decision_point=decision_point,
            through_sequence=memory_snapshot["cut"]["through_sequence"],
            limit=TASK_PLANNER_HISTORY_DP_LIMIT,
        )
        abm_snapshot = self._agentic_copy(
            self._sanitize_agentic_trace(self.json_task.get("ABM_snapshot")),
            label="ABM snapshot",
        )
        network_snapshot = self._agentic_copy(
            self._sanitize_agentic_trace(self.json_task.get("network_snapshot")),
            label="network snapshot",
        )
        public_profile = normalize_profile(self.profile)
        profile_fingerprint = canonical_json_sha256(public_profile)
        pathway_fingerprint = pathway_package_fingerprint(pathways)
        snapshot_identity = {
            "ABM": canonical_json_sha256(abm_snapshot),
            "network": canonical_json_sha256(network_snapshot),
        }
        snapshot_fingerprint = canonical_json_sha256(snapshot_identity)
        surroundings = [
            {
                **item,
                "snapshot_fingerprint": snapshot_fingerprint,
            }
            for item in normalize_surroundings(abm_snapshot, network_snapshot)
        ]
        reasoning_memory = {
            "previous_decision_points": memory_snapshot[
                "previous_decision_points"
            ],
            "additional_context": memory_snapshot["additional_context"],
            "current_active_decision_point": {
                "decision_point": decision_point,
                "tick": tick,
                "ABM_snapshot": abm_snapshot,
                "network_snapshot": network_snapshot,
                "surroundings": surroundings,
                "prior_memory_entries": memory_snapshot[
                    "current_prior_memory_entries"
                ],
                "task_progress": {
                    "completed_tasks": [],
                    "active_task_id": None,
                },
            },
        }
        self._agentic_invocation_counter += 1
        decision_context_basis = [
            "simulation_decision_context.sha256_typeaware.v1",
            self.agentic_run_id,
            self._agentic_copy(self.id, label="Agent ID"),
            decision_point,
            tick,
            self._agentic_invocation_counter,
        ]
        decision_context_basis_sha256 = canonical_json_sha256(
            decision_context_basis
        )
        decision_context_id = (
            f"ctx_dp{decision_point}_tick{tick}_"
            f"{decision_context_basis_sha256[:32]}"
        )
        self._active_decision_context_id = decision_context_id
        self.json_task["memory"] = self._agentic_copy(
            memory_snapshot["entries"], label="Memory view"
        )
        self.json_task["memory_meta"] = {
            "memory_count": memory_snapshot["memory_count"],
            "summaries_count": memory_snapshot["summaries_count"],
            "summary_batches": memory_snapshot["summary_batches"],
            "omitted_unit_ids": list(memory_snapshot["omitted_unit_ids"]),
            "omitted_event_ids": list(memory_snapshot["omitted_event_ids"]),
            "degraded": bool(memory_snapshot["degraded"]),
            "degraded_reason": memory_snapshot["degraded_reason"],
            "summary_migration": memory_snapshot["summary_migration"],
        }

        context = {
            "schema_version": "simulation_agent_decision_context.v2",
            "contract_revision": load_vendored_contract_manifest()[
                "current_simulation_producer_revision"
            ],
            "run_id": self.agentic_run_id,
            "decision_context_id": decision_context_id,
            "decision_context_basis": decision_context_basis,
            "decision_context_basis_sha256": decision_context_basis_sha256,
            "agent_id": self.id,
            "element_type": self.element_type,
            "agent_type": self.agent_type,
            "decision_point": decision_point,
            "tick": tick,
            "task_planner_instructions": self._redact_agentic_text(
                prompt_design["task_planner_instructions"]
            ),
            "responder_instructions": self._redact_agentic_text(
                prompt_design["responder_instructions"]
            ),
            "decomposition_instructions": self._redact_agentic_text(
                prompt_design.get("decomposition_instructions", "")
            ),
            **(
                {
                    "tool_planner_instructions": self._redact_agentic_text(
                        prompt_design["tool_planner_instructions"]
                    )
                }
                if str(prompt_design.get("tool_planner_instructions") or "").strip()
                else {}
            ),
            "pathway_retention_limit": self.pathway_retention_limit,
            "decomposition_query_limit": self.decomposition_query_limit,
            "profile": public_profile,
            "profile_fingerprint": profile_fingerprint,
            "task": self._redact_agentic_text(prompt_design["authored_task"]),
            "authored_items": self._agentic_copy(
                prompt_design["authored_items"],
                label="authored items",
            ),
            **(
                {"sharing_policy": self._agentic_copy(
                    prompt_design["sharing_policy"], label="sharing policy"
                )}
                if "sharing_policy" in prompt_design else {}
            ),
            "recent_decision_points": recent_decision_points,
            "memory_cut": memory_snapshot["cut"],
            "memory_view": memory_snapshot["entries"],
            "reasoning_memory": reasoning_memory,
            "memory_events": memory_snapshot["memory_events"],
            "memory_meta": self.json_task["memory_meta"],
            "surroundings": surroundings,
            "ABM_snapshot": abm_snapshot,
            "network_snapshot": network_snapshot,
            "pathway_package": pathways,
            "pathway_space": {
                "index_reference": canonical_json_sha256(
                    [self.agentic_run_id, self.id]
                ),
                "fingerprint": pathway_fingerprint,
            },
            "snapshot_identity": snapshot_identity,
            "snapshot_fingerprint": snapshot_fingerprint,
            "context_rows": self._reflection_context_rows(
                abm_snapshot=abm_snapshot,
                decision_context_id=decision_context_id,
                decision_point=decision_point,
                tick=tick,
            ),
        }
        return self._agentic_copy(
            context,
            label="Agent invocation context",
        )

    def finalize_decision_point(
        self,
        *,
        decision_point: int,
        final_abm_snapshot: Any,
    ) -> dict[str, Any]:
        """Close one completed DP and optionally compact its Memory history."""
        if any(
            worker is not None
            for worker in (
                self.agent_task_planner,
                self.agent_decomposition,
                self.agent_responder,
                self.agent_tool_planner,
                self.agent_tool_execution,
            )
        ):
            raise RuntimeError(
                "Agent decision point cannot finalize while an invocation is active"
            )
        snapshot = validate_abm_prompt_snapshot(final_abm_snapshot)
        return self.build_memory_system().finalize_decision_point(
            decision_point=decision_point,
            final_abm_snapshot=snapshot,
        )

    @staticmethod
    def _agentic_fingerprint(value: Any) -> str:
        canonical = json.dumps(
            _to_jsonable(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


    def describe_llm_budget(
        self,
        request_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Describe the dynamic multi-stage budget without claiming an exact total.

        For N narration tasks and M executable leaves, the maximum number of
        completion attempts is:

            3 * (Task Planner + N Decompositions + N Responders
                 + Tool Planner + M Tool Executions)
            = 3 * (2 + 2N + M + S)
        """
        context = self.build_task_from_json_task()

        max_tokens_per_call = None
        if isinstance(request_kwargs, dict):
            candidate = request_kwargs.get("max_tokens")
            if (
                isinstance(candidate, int)
                and not isinstance(candidate, bool)
                and candidate > 0
            ):
                max_tokens_per_call = candidate

        context_tokens = {
            key: _count_tokens(value)
            for key, value in context.items()
        }

        maximum_master_tasks = 50
        maximum_tool_leaves = 50
        retry_count_per_generation_stage = 3
        summary_batches = int(context.get("memory_meta", {}).get("summary_batches", 0))
        maximum_completion_attempts = (
            retry_count_per_generation_stage
            * (
                2
                + (2 * maximum_master_tasks)
                + maximum_tool_leaves
                + summary_batches
            )
        )

        return {
            "element_id": self.id,
            "element_type": self.element_type,
            "generation_mode": "narration_first_global_tool_planning_v2",
            "exact_total_available": False,
            "reason": (
                "The number and size of sub-agent prompts depend on the "
                "validated task count, grounding queries, and tool leaves."
            ),
            "max_tokens_per_call": max_tokens_per_call,
            "memory_mode": "typed_event_journal_with_frozen_prompt_view",
            "memory_token_limit": int(self.memory_token_limit),
            "frozen_context_tokens": context_tokens,
            "total_frozen_context_tokens": sum(context_tokens.values()),
            "limits": {
                "master_tasks": maximum_master_tasks,
                "tool_leaves": maximum_tool_leaves,
                "retry_count_per_generation_stage": (
                    retry_count_per_generation_stage
                ),
            },
            "summary_batches_for_this_freeze": summary_batches,
            "maximum_completion_attempts_formula": "3 * (2 + 2N + M + S)",
            "maximum_completion_attempts": maximum_completion_attempts,
            "embedding_retrieval_note": (
                "Embedding requests are separate from completion attempts."
            ),
        }

    def update_network_snapshot_to_json_task(
        self,
        network_snapshot: Any,
        *,
        routing_receiver_ids: Any = None,
        lifecycle_state: Any = None,
        lifecycle_disabled: bool = False,
    ) -> dict[str, Any]:
        prompt_snapshot = validate_network_prompt_snapshot(network_snapshot)
        prompt_ids = connected_element_ids(prompt_snapshot)
        if routing_receiver_ids is None:
            routing_ids = list(prompt_ids)
        else:
            routing_ids = list(routing_receiver_ids)
            prompt_keys = {(type(value).__name__, str(value)) for value in prompt_ids}
            routing_keys = {(type(value).__name__, str(value)) for value in routing_ids}
            if not lifecycle_disabled and routing_keys != prompt_keys:
                raise ValueError(
                    "Network prompt visibility must match outgoing routing authorization"
                )
        self.routing_network_snapshot = {
            "connected_elements": (
                []
                if lifecycle_disabled
                else [
                    {"id": receiver_id, "attributes": {"narrative": ""}}
                    for receiver_id in routing_ids
                ]
            )
        }
        self.network = self._agentic_copy(
            prompt_snapshot,
            label="Agent network prompt snapshot",
        )
        self.json_task["network_snapshot"] = self._agentic_copy(
            prompt_snapshot,
            label="Agent network prompt snapshot mirror",
        )
        if isinstance(lifecycle_state, Mapping):
            self.json_task["lifecycle_state"] = dict(lifecycle_state)
        return {
            "network_snapshot": self._agentic_copy(
                prompt_snapshot,
                label="Agent network snapshot result",
            ),
            "lifecycle_disabled": bool(lifecycle_disabled),
        }



    def update_ABM_snapshot_to_json_task(self, ABM_snapshot: Any) -> dict[str, Any]:
        # STEP 1 - VAR SECTION: receive and store latest ABM snapshot on agent state.
        self.ABM_snapshot = ABM_snapshot

        # STEP 2 - mirror latest ABM snapshot into json_task.
        self.json_task["ABM_snapshot"] = ABM_snapshot

        # STEP 3 - return updated field for explicit caller confirmation.
        return {"ABM_snapshot": self.json_task["ABM_snapshot"]}

    def update_pathway_package_to_json_task(self, pathway_package: Any) -> dict[str, Any]:
        normalized = self._normalize_owned_pathways(pathway_package)

        owned_replacement = self._agentic_copy(
            normalized,
            label="Agent pathway replacement",
        )
        mirror_replacement = self._agentic_copy(
            normalized,
            label="pathway package mirror",
        )

        self.pathways = owned_replacement
        self.json_task["pathway_package"] = mirror_replacement

        return {
            "pathway_package": self._agentic_copy(
                mirror_replacement,
                label="pathway package result",
            )
        }

    def update_element_active_to_json_task(self, element_active: bool) -> dict[str, Any]:
        # STEP 1 - validate requested active flag.
        if not isinstance(element_active, bool):
            raise TypeError("element_active must be bool")

        # STEP 2 - sync runtime flag and json_task mirror.
        self.element_active = element_active
        self.json_task["element_active"] = element_active
        return {"element_active": self.json_task["element_active"]}

    def _abm_temporal(self) -> tuple[Any, Any]:
        # STEP 1 - VAR SECTION: read temporal info from ABM snapshot object/dict only.
        snapshot = self.ABM_snapshot
        decision_point = None
        tick = None

        # STEP 2 - resolve explicit top-level keys when ABM snapshot is dict-like.
        if isinstance(snapshot, dict):
            decision_point = snapshot.get("decision_point")
            tick = snapshot.get("tick")
            temporal = snapshot.get("temporal")
            if isinstance(temporal, dict):
                if decision_point is None:
                    decision_point = temporal.get("decision_point")
                if tick is None:
                    tick = temporal.get("tick")

        # STEP 3 - resolve temporal attributes when ABM snapshot is object-like.
        else:
            decision_point = getattr(snapshot, "decision_point", None)
            tick = getattr(snapshot, "tick", None)
            temporal = getattr(snapshot, "temporal", None)
            if isinstance(temporal, dict):
                if decision_point is None:
                    decision_point = temporal.get("decision_point")
                if tick is None:
                    tick = temporal.get("tick")

        private_temporal = getattr(self, "ABM_snapshot_temporal", {})
        if isinstance(private_temporal, Mapping):
            if decision_point is None:
                decision_point = private_temporal.get("decision_point")
            if tick is None:
                tick = private_temporal.get("tick")

        # STEP 4 - return resolved ABM temporal tuple (no global fallback).
        return decision_point, tick

    def update_profile_to_json_task(self) -> dict[str, Any]:
        # Agent.profile is authoritative; Memory retains a compatibility mirror.
        memory_obj = self.build_memory_system()
        profile_value = self._agentic_copy(self.profile, label="Agent profile")
        memory_obj.profile = self._agentic_copy(profile_value, label="Memory profile mirror")
        self.json_task["profile"] = profile_value
        return {"profile": self.json_task["profile"]}


    def update_memory_to_json_task(self) -> dict[str, Any]:
        # STEP 1 - ensure memory object exists and retrieve latest structured memory.
        memory_obj = self.build_memory_system()
        memory_snapshot = memory_obj.retrieve_memory()

        # Agent profile remains authoritative; Memory never pushes profile changes back.
        self.json_task["profile"] = self._agentic_copy(self.profile, label="Agent profile")

        # STEP 3 - VAR SECTION: sync primary memory rows and derived metadata.
        self.json_task["memory"] = memory_snapshot.get("retrieved", [])
        self.json_task["memory_meta"] = {
            "memory_count": memory_snapshot.get("memory_count", 0),
            "summaries_count": memory_snapshot.get("summaries_count", 0),
            **memory_snapshot.get("memory_meta", {}),
        }

        # STEP 4 - return the memory-related fields that were updated.
        return {
            "profile": self.json_task["profile"],
            "memory": self.json_task["memory"],
            "memory_meta": self.json_task["memory_meta"],
        }

    def export_reflection_context(self) -> dict[str, Any]:
        # STEP 1 - refresh memory-facing fields without owning persistence.
        try:
            self.update_memory_to_json_task()
        except Exception:
            pass

        # STEP 2 - return JSON-safe context for the processor-owned collector.
        return _to_jsonable({
            "original_agent_id": self.id,
            "agent_type": self.agent_type,
            "profile": self.profile,
            "narrative": self.narrative,
            "element_active": self.element_active,
            "memory": self.json_task.get("memory", []),
            "memory_meta": self.json_task.get("memory_meta", {}),
            "pathway_package": self._owned_pathway_copy(),
            "ABM_snapshot": self.json_task.get("ABM_snapshot"),
            "network_snapshot": self.json_task.get("network_snapshot"),
            "lifecycle_state": self.json_task.get("lifecycle_state", {}),
        })



    def build_memory_system(self) -> Memory:
        # STEP 1 - reuse existing memory object when already initialized.
        memory_obj = getattr(self, "memory_obj", None)
        if isinstance(memory_obj, Memory):
            if isinstance(self.agent_summary, Agent_summary):
                self.agent_summary.llm = self._llm_for("summary")
            memory_obj.set_summarizer(self.agent_summary)
            return memory_obj

        # STEP 2 - create dedicated memory object for this agent and persist it.
        self.memory_obj = Memory(
            element_id=self.id,
            profile=self.profile,
            tokens_limit=int(self.memory_token_limit),
            summarize=bool(self.memory_summarize),
            summarizer=self.agent_summary,
        )
        return self.memory_obj


    @staticmethod
    def _find_typed_source(registry: Any, sender_id: Any) -> Any:
        """Resolve one sender by exact typed identity in the element registry.

        A numeric 12 and a string "12" are distinct element identities, so the
        lookup never coerces between them and never falls back to str(sender_id).
        """
        if not isinstance(registry, Mapping):
            return None
        if sender_id is None or isinstance(sender_id, bool):
            return None

        for registered_id, source_obj in registry.items():
            if type(registered_id) is type(sender_id) and registered_id == sender_id:
                return source_obj
        return None

    def content_landing(self, docking_payload: DockingProtocol | dict[str, Any]) -> dict[str, Any]:
        # STEP 1 - normalize inbound docking payload to a dict shape.
        if isinstance(docking_payload, dict):
            payload = docking_payload
        elif hasattr(docking_payload, "__dataclass_fields__"):
            payload = asdict(docking_payload)
        else:
            payload = {
                "sender_id": getattr(docking_payload, "sender_id", None),
                "receiver_id": getattr(docking_payload, "receiver_id", self.id),
                "element_type": getattr(docking_payload, "element_type", ""),
                "narrative": getattr(docking_payload, "narrative", ""),
                "content": getattr(docking_payload, "content", []),
            }

        # STEP 2 - VAR SECTION: normalize landed content into list form.
        landed_content = payload.get("content", [])
        if landed_content is None:
            landed_content = []
        if not isinstance(landed_content, list):
            landed_content = [landed_content]

        # STEP 3 - resolve sender provenance once, at arrival time.
        # A matching registry object is authoritative; on a registry miss only
        # explicit sender metadata identifies the sender. The payload's own
        # element_type describes the tool or payload, never the sender's
        # identity, and retrieval never consults the live registry again.
        decision_point, tick = self._abm_temporal()
        source_id = payload.get("sender_id")
        registry = getattr(self, "latest_elements_from_ABM", {})
        source_obj = self._find_typed_source(registry, source_id)
        if source_obj is not None:
            source_type = str(getattr(source_obj, "element_type", "") or "").strip()
            source_agent_type = None
            if source_type.casefold() == "agent":
                source_agent_type = (
                    str(getattr(source_obj, "agent_type", "") or "").strip() or None
                )
        else:
            source_type = str(payload.get("sender_element_type") or "").strip()
            source_agent_type = (
                str(payload.get("sender_agent_type") or "").strip() or None
            )
            if not source_type and source_agent_type:
                source_type = "Agent"
        if not source_type:
            source_type = "unknown"
        narrative_value = str(payload.get("narrative", "") or "")
        memory = self.build_memory_system()
        append_result = memory.append_inbound(
            source_id=source_id if source_id is not None else "unknown",
            source_type=source_type,
            source_agent_type=source_agent_type,
            content=landed_content,
            narrative=narrative_value,
            decision_point=decision_point,
            tick=tick,
            message_id=payload.get("message_id"),
        )

        return {
            "memory_event": append_result.get("event"),
            "append_result": append_result,
            "memory_count": append_result.get("memory_count", memory.memory_count),
            "summaries_count": len(memory.summaries),
        }

    @staticmethod
    def _sanitize_agentic_trace(value: Any) -> Any:
        """Remove raw generation, credential, and mechanism material."""
        private_keys = {
            "api_key",
            "authorization",
            "bearer",
            "client_secret",
            "credentials",
            "embedding",
            "embeddings",
            "llm_input",
            "mechanism",
            "password",
            "private_key",
            "raw_prompt",
            "raw_response",
            "secret",
        }

        if isinstance(value, Mapping):
            sanitized: dict[str, Any] = {}
            for raw_key, item in value.items():
                key = str(raw_key)
                normalized = key.casefold().replace("-", "_").strip()
                if (
                    normalized in private_keys
                    or "raw_response" in normalized
                    or "authorization" in normalized
                    or "credential" in normalized
                    or normalized.endswith("_token")
                ):
                    continue
                sanitized[key] = Agent._sanitize_agentic_trace(item)
            return sanitized
        if isinstance(value, (list, tuple)):
            return [Agent._sanitize_agentic_trace(item) for item in value]
        if isinstance(value, str):
            return Agent._redact_agentic_text(value)
        return value

    def _worker_diagnostics(self, worker: Any) -> dict[str, Any]:
        """Copy compact validation diagnostics without retaining raw output."""
        attempts = getattr(worker, "attempts", [])
        if not isinstance(attempts, list):
            attempts = []
        last_error = getattr(worker, "last_error", None)
        return self._agentic_copy(
            {
                "attempts": self._sanitize_agentic_trace(attempts),
                "last_error": self._agentic_error(last_error)
                if last_error
                else None,
            },
            label="worker diagnostics",
        )

    def _record_pipeline_rejection(
        self,
        master: dict[str, Any],
        *,
        stage: str,
        error: Any,
        task_id: str | None = None,
        tool_task_id: str | None = None,
        source_task_id: str | None = None,
    ) -> dict[str, Any]:
        """Record exactly one terminal generation failure."""
        message = self._agentic_error(error)
        rejection: dict[str, Any] = {
            "reason": f"pipeline_stage_failed:{stage}",
            "stage": stage,
            "error": {"stage": stage, "message": message},
        }
        if task_id is not None:
            rejection["task_id"] = task_id
        if tool_task_id is not None:
            rejection["tool_task_id"] = tool_task_id
        if source_task_id is not None:
            rejection["source_task_id"] = source_task_id
        rejection = self._agentic_copy(
            rejection,
            label="pipeline rejection",
        )
        self.pipeline_rejections.append(rejection)
        master["pipeline_rejections"] = self._agentic_copy(
            self.pipeline_rejections,
            label="pipeline rejections",
        )
        return rejection

    @staticmethod
    def _current_task_payload(task: Mapping[str, Any]) -> dict[str, Any]:
        public_task = task.get("public_task")
        if not isinstance(public_task, Mapping):
            raise TypeError("master task is missing its Planner public_task")
        return Agent._agentic_copy(
            dict(public_task),
            label=f"{public_task.get('task_id', 'task')} Planner public task",
        )

    def _new_master_runtime(self) -> dict[str, Any]:
        return {
            "schema_version": "simulation_agent_master_plan.v1",
            "plan_title": "Unplanned Agent invocation",
            "status": "running",
            "phase": "task_planning",
            "current_task_index": 0,
            "tasks": [],
            "response_bundle": None,
            "tool_plan": None,
            "generated_tools": [],
            "harness_trace": [],
            "pipeline_rejections": [],
            "diagnostics": {
                "task_planner": None,
                "tool_planner": None,
                "tool_execution": [],
            },
        }

    def _append_harness_trace(
        self,
        master: dict[str, Any],
        *,
        llm: Any,
        role: str,
        subagent_name: str,
        task_ids: Sequence[str],
        input_payload: Mapping[str, Any],
        output_payload: Mapping[str, Any],
        status: str = "completed",
    ) -> None:
        """Persist sanitized structured stage I/O without raw model material."""

        if status not in {"completed", "failed"}:
            raise ValueError("Harness status must be completed or failed")
        context = master.get("context")
        context = context if isinstance(context, Mapping) else {}
        context_id = str(context.get("decision_context_id") or "").strip()
        if not context_id:
            raise ValueError("Harness trace requires a decision_context_id")
        normalized_task_ids = [
            str(task_id).strip()
            for task_id in task_ids
            if str(task_id).strip()
        ]
        if not normalized_task_ids:
            return
        trace = master.setdefault("harness_trace", [])
        if not isinstance(trace, list):
            raise TypeError("master Harness trace must be a list")
        sequence = len(trace) + 1
        provider = getattr(llm, "provider_name", None)
        model = getattr(llm, "model_name", None)
        row = {
            "trace_id": f"{context_id}::harness::{sequence}",
            "sequence": sequence,
            "subagent_name": str(subagent_name).strip(),
            "role": str(role).strip(),
            "provider": (
                str(provider).strip()
                if provider is not None and str(provider).strip()
                else None
            ),
            "model": (
                str(model).strip()
                if model is not None and str(model).strip()
                else None
            ),
            "status": status,
            "task_ids": list(dict.fromkeys(normalized_task_ids)),
            "input": self._sanitize_agentic_trace(dict(input_payload)),
            "output": self._sanitize_agentic_trace(dict(output_payload)),
        }
        trace.append(self._agentic_copy(row, label="Harness trace row"))

    def _master_task_slot(
        self,
        task: Mapping[str, Any],
        *,
        runtime_metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        current = self._agentic_copy(
            dict(task),
            label=f"{task.get('task_id', 'task')} Planner public task",
        )
        return {
            **current,
            "public_task": self._agentic_copy(
                current,
                label=f"{task.get('task_id', 'task')} frozen public task",
            ),
            "task_ordinal": runtime_metadata["task_ordinal"],
            "answer_slot_id": runtime_metadata["answer_slot_id"],
            "answer_slot_basis": self._agentic_copy(
                runtime_metadata["answer_slot_basis"],
                label="answer slot basis",
            ),
            "outcome_contract_sha256": runtime_metadata[
                "outcome_contract_sha256"
            ],
            "status": "pending",
            "grounding_source": None,
            "decomposition": None,
            "retrieval": None,
            "evidence": None,
            "grounding_summary": None,
            "responder": None,
            "error": None,
            "diagnostics": {
                "decomposition": None,
                "responder": None,
            },
        }

    @staticmethod
    def _decomposition_ledger_projection(
        completed_answers: list[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        return [
            {
                "task_id": answer["task_id"],
                "kind": answer["kind"],
                "title": answer["title"],
                "assignment": answer["instruction"],
                "answer_key": answer["answer"]["key"],
                "answer": answer["answer"]["raw"],
            }
            for answer in completed_answers
        ]

    @staticmethod
    def _responder_ledger_projection(
        completed_answers: list[Mapping[str, Any]],
        *,
        decision_context_id: str,
    ) -> list[dict[str, Any]]:
        return [
            {
                "ledger_id": f"L{index}",
                "source_answer_unit_id": (
                    f"{decision_context_id}::{answer['task_id']}"
                ),
                "source_task_id": answer["task_id"],
                "source_answer_slot_id": answer["answer_slot_id"],
                "answer_key": answer["answer"]["key"],
                "answer_raw": answer["answer"]["raw"],
                "authority": "answer_ledger",
            }
            for index, answer in enumerate(completed_answers, start=1)
        ]

    @staticmethod
    def _tool_planner_sharing_context(
        frozen: Mapping[str, Any],
        tasks: list[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Join frozen authored rules to validated answers at this decision point."""
        policy = frozen["sharing_policy"]
        authored = {item["item_id"]: item for item in frozen["authored_items"]}
        rules = {row["authored_item_id"]: row for row in policy["items"]}
        current = {
            task["answer_slot_basis"]["authored_item_id"]: task
            for task in tasks
        }
        rows = []
        for task in tasks:
            item_id = task["answer_slot_basis"]["authored_item_id"]
            item = authored[item_id]
            rule = rules[item_id]
            answer = task.get("answer") if task.get("status") == "completed" else None
            key = answer["key"] if answer else None
            related_id = rule["related_authored_item_id"]
            related_task = current.get(related_id) if related_id else None
            related_ready = bool(related_task and related_task.get("status") == "completed")
            rows.append({
                "task_id": task["task_id"],
                "authored_item_id": item_id,
                "authored_question": item["text"],
                "selected_answer": (
                    {"key": key, "label": answer["label"]} if answer else None
                ),
                "sharing_permitted_by_answer": bool(
                    answer and key in rule["permitted_answer_keys"]
                ),
                "related_decision": (
                    {
                        "authored_item_id": related_id,
                        "authored_question": authored[related_id]["text"],
                        "task_id": related_task["task_id"] if related_ready else None,
                        "content_available": related_ready,
                    } if related_id else None
                ),
            })
        return {"schema_version": policy["schema_version"], "tasks": rows}

    @staticmethod
    def _memory_ledger_projection(
        completed_answers: list[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        return [
            {
                "task_id": answer["task_id"],
                "task_ordinal": answer["task_ordinal"],
                "answer_slot_id": answer["answer_slot_id"],
                "kind": answer["kind"],
                "title": answer["title"],
                "assignment": answer["instruction"],
                "answer": Agent._agentic_copy(
                    answer["answer"],
                    label="Memory answer",
                ),
            }
            for answer in completed_answers
        ]

    def _reflection_safe_grounding(
        self,
        grounding: Mapping[str, Any],
        *,
        public_profile: Mapping[str, Any],
        profile_fingerprint: str,
        pathway_package: list[dict[str, Any]],
        pathway_fingerprint: str,
    ) -> dict[str, list[dict[str, Any]]]:
        """Resolve selected V/P rows from complete, frozen public sources."""
        if canonical_json_sha256(public_profile) != profile_fingerprint:
            raise ValueError("Frozen public profile fingerprint is invalid")
        if pathway_package_fingerprint(pathway_package) != pathway_fingerprint:
            raise ValueError("Frozen pathway package fingerprint is invalid")
        evidence = grounding.get("evidence")
        if not isinstance(evidence, Mapping):
            raise ValueError("Grounding package evidence is missing")

        profile_facts: list[dict[str, Any]] = []
        for raw in evidence.get("profile_facts", []):
            if not isinstance(raw, Mapping):
                raise ValueError("Profile evidence must contain objects")
            fact_id = str(raw.get("fact_id", "")).strip()
            domain = str(raw.get("domain", "")).strip()
            role = str(raw.get("role", "")).strip()
            if (
                not re.fullmatch(r"V[1-9][0-9]*", fact_id)
                or domain not in public_profile
                or role not in {"direct_candidate", "context"}
                or "value" not in raw
                or raw["value"] != public_profile[domain]
            ):
                raise ValueError("Selected profile fact does not match the frozen profile")
            profile_facts.append(
                {
                    "fact_id": fact_id,
                    "domain": domain,
                    "value": self._agentic_copy(
                        public_profile[domain],
                        label=f"{fact_id} profile value",
                    ),
                    "role": role,
                    "profile_fingerprint": profile_fingerprint,
                }
            )

        package_by_pid = {
            int(item["pid"]): item
            for item in enumerate_pathways(pathway_package)
        }
        pathways: list[dict[str, Any]] = []
        seen_pids: set[int] = set()
        for raw in evidence.get("pathways", []):
            if not isinstance(raw, Mapping):
                raise ValueError("Pathway evidence must contain objects")
            pid = raw.get("pid")
            if (
                isinstance(pid, bool)
                or not isinstance(pid, int)
                or pid in seen_pids
                or pid not in package_by_pid
            ):
                raise ValueError("Selected pathway PID is not unique in the frozen package")
            source = package_by_pid[pid]
            seen_pids.add(pid)
            pathways.append(
                {
                    "evidence_id": f"P{pid}",
                    "pid": pid,
                    "kind": str(source["kind"]),
                    "depth": int(source.get("group_size", 0) or 0),
                    "label": str(source["label"]),
                    "variables": [
                        str(value) for value in source.get("variables", [])
                    ],
                    "mechanism": str(source["reasoning"]),
                    "pathway_package_fingerprint": pathway_fingerprint,
                }
            )
        return self._agentic_copy(
            {
                "profile_facts": profile_facts,
                "pathways": pathways,
            },
            label="Reflection-safe grounding",
        )

    def _build_reflection_decision_envelope(
        self,
        *,
        frozen: Mapping[str, Any],
        reflection_task_records: list[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Build and locally validate the immutable per-invocation envelope."""
        basis = frozen.get("decision_context_basis")
        if not isinstance(basis, list) or len(basis) != 6:
            raise ValueError("Decision context basis is invalid")
        expected_basis = [
            "simulation_decision_context.sha256_typeaware.v1",
            frozen.get("run_id"),
            frozen.get("agent_id"),
            frozen.get("decision_point"),
            frozen.get("tick"),
            basis[5],
        ]
        if (
            basis != expected_basis
            or isinstance(basis[5], bool)
            or not isinstance(basis[5], int)
            or basis[5] < 1
            or canonical_json_sha256(basis)
            != frozen.get("decision_context_basis_sha256")
        ):
            raise ValueError("Decision context basis digest is invalid")

        memory_view = self._agentic_copy(
            frozen.get("memory_view", []),
            label="Frozen reflection Memory",
        )
        memory_events = self._agentic_copy(
            frozen["memory_events"],
            label="Frozen reflection Memory events",
        )
        for event in memory_events:
            # Runtime backing links remain in frozen memory. Reflection's
            # strict event contract describes the original event, not this
            # internal coverage relationship; summary_id would change its
            # meaning to a historical summary in downstream consumers.
            event.pop("covered_by_summary_id", None)
        surroundings = self._agentic_copy(
            frozen.get("surroundings", []),
            label="Frozen reflection surroundings",
        )
        envelope = {
            "schema_version": REFLECTION_ENVELOPE_SCHEMA_VERSION,
            "contract_revision": frozen["contract_revision"],
            "run_id": frozen["run_id"],
            "agent": {
                "agent_id": frozen["agent_id"],
                "agent_type": frozen["agent_type"],
                "profile_fingerprint": frozen["profile_fingerprint"],
                "pathway_package_fingerprint": frozen["pathway_space"][
                    "fingerprint"
                ],
            },
            "decision": {
                "decision_context_id": frozen["decision_context_id"],
                "decision_context_basis_sha256": frozen[
                    "decision_context_basis_sha256"
                ],
                "decision_point": frozen["decision_point"],
                "tick": frozen["tick"],
                "snapshot_fingerprint": frozen["snapshot_fingerprint"],
                "snapshot_identity": frozen["snapshot_identity"],
                "memory_view": memory_view,
                "memory_events": memory_events,
                "surroundings": surroundings,
                "tasks": list(reflection_task_records),
            },
            "context_rows": frozen["context_rows"],
        }
        return validate_reflection_decision_envelope(envelope)

    def _trace_grounding(self, grounding: Mapping[str, Any]) -> dict[str, Any]:
        """Project grounding into the lossless, prompt-safe master trace."""
        evidence = grounding.get("evidence")
        evidence = evidence if isinstance(evidence, Mapping) else {}
        profile_facts: list[dict[str, Any]] = []
        for fact in evidence.get("profile_facts", []):
            if not isinstance(fact, Mapping):
                continue
            profile_facts.append(
                {
                    key: self._agentic_copy(value, label=f"profile fact {key}")
                    for key, value in fact.items()
                    if key != "llm_input"
                }
            )

        pathways: list[dict[str, Any]] = []
        pathway_fields = ("pid", "kind", "depth", "label", "variables")
        for pathway in evidence.get("pathways", []):
            if not isinstance(pathway, Mapping):
                continue
            pathways.append(
                {
                    key: self._agentic_copy(
                        pathway[key],
                        label=f"pathway {key}",
                    )
                    for key in pathway_fields
                    if key in pathway
                }
            )

        return self._agentic_copy(
            {
                "grounding_source": grounding.get("grounding_source"),
                "decomposition": grounding.get("decomposition"),
                "retrieval": grounding.get("retrieval"),
                "evidence": {
                    "profile_facts": profile_facts,
                    "pathways": pathways,
                },
            },
            label="trace grounding",
        )

    def _grounding_summary(self, grounding: Mapping[str, Any]) -> dict[str, Any]:
        decomposition = grounding.get("decomposition")
        decomposition = (
            decomposition if isinstance(decomposition, Mapping) else {}
        )
        retrieval = grounding.get("retrieval")
        retrieval = retrieval if isinstance(retrieval, Mapping) else {}
        evidence = grounding.get("evidence")
        evidence = evidence if isinstance(evidence, Mapping) else {}

        profile_fields: list[dict[str, str]] = []
        for field in decomposition.get("profile_fields", []):
            if isinstance(field, Mapping):
                profile_fields.append(
                    {
                        "domain": str(field.get("domain", "")),
                        "role": str(field.get("role", "")),
                    }
                )

        queries: list[dict[str, Any]] = []
        for query in decomposition.get("queries", []):
            if not isinstance(query, Mapping):
                continue
            domains = query.get("domains", [])
            queries.append(
                {
                    "query_id": str(query.get("query_id", "")),
                    "domains": list(domains) if isinstance(domains, list) else [],
                }
            )

        profile_fact_ids = [
            str(fact.get("fact_id"))
            for fact in evidence.get("profile_facts", [])
            if isinstance(fact, Mapping) and fact.get("fact_id") is not None
        ]
        pathway_ids = [
            f"P{pathway.get('pid')}"
            for pathway in evidence.get("pathways", [])
            if isinstance(pathway, Mapping) and pathway.get("pid") is not None
        ]
        return self._agentic_copy(
            {
                "grounding_source": grounding.get("grounding_source"),
                "profile_fields": profile_fields,
                "queries": queries,
                "profile_fact_ids": profile_fact_ids,
                "pathway_ids": pathway_ids,
                "retrieval_status": retrieval.get("status"),
            },
            label="grounding summary",
        )

    def _response_record(self, task: Mapping[str, Any]) -> dict[str, Any]:
        completed = task.get("status") == "completed"
        return self._agentic_copy(
            {
                "task_id": task.get("task_id"),
                "kind": task.get("kind"),
                "title": task.get("title"),
                "instruction": task.get("instruction"),
                "status": task.get("status"),
                "grounding_summary": task.get("grounding_summary")
                if completed
                else None,
                "responder": task.get("responder") if completed else None,
                "error": None if completed else task.get("error"),
            },
            label=f"{task.get('task_id', 'task')} response record",
        )

    def run_agentic_generation(
        self,
        context: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Run one complete narration-first Agent decision point."""
        master = self._new_master_runtime()
        generated_tools: list[dict[str, Any]] = []
        completed_answers: list[dict[str, Any]] = []
        reflection_task_records: list[dict[str, Any]] = []
        reflection_decision: dict[str, Any] | None = None
        reflection_decision_error: dict[str, str] | None = None
        frozen: dict[str, Any] | None = None
        self._reset_agentic_workers()
        self.pipeline_rejections = []
        self.generation_pipeline = None
        self._tool_provenance_queue = []

        def result(tools: list[dict[str, Any]]) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "tools": self._agentic_copy(tools, label="result tools")
            }
            if reflection_decision is not None:
                payload["reflection_decision"] = self._agentic_copy(
                    reflection_decision,
                    label="reflection decision",
                )
            elif reflection_decision_error is not None:
                payload["reflection_decision_error"] = dict(
                    reflection_decision_error
                )
            return payload

        def reflection_identity(task: Mapping[str, Any]) -> dict[str, Any]:
            internal_basis = task["answer_slot_basis"]
            expected_basis = build_answer_slot_basis(
                authored_item_id=internal_basis["authored_item_id"],
                text=internal_basis["text"],
                source_occurrence=internal_basis["source_occurrence"],
                authored_subitem_ordinal=internal_basis[
                    "authored_subitem_ordinal"
                ],
                kind=internal_basis["kind"],
                include_text=True,
            )
            if (
                internal_basis != expected_basis
                or task["answer_slot_id"]
                != "slot_" + expected_basis["basis_sha256"][:24]
            ):
                raise ValueError("Planner answer-slot source basis is invalid")
            exported_basis = {
                key: self._agentic_copy(value, label=f"slot basis {key}")
                for key, value in internal_basis.items()
                if key != "text"
            }
            return {
                "task_id": task["task_id"],
                "task_ordinal": task["task_ordinal"],
                "answer_slot_id": task["answer_slot_id"],
                "answer_slot_basis": exported_basis,
                "outcome_contract": self._agentic_copy(
                    task["outcome_contract"],
                    label="reflection outcome contract",
                ),
                "outcome_contract_sha256": task[
                    "outcome_contract_sha256"
                ],
                "kind": task["kind"],
                "title": task["title"],
                "instruction": task["instruction"],
            }

        def failed_reflection_task(
            task: Mapping[str, Any],
            *,
            stage: str,
            error: Any,
        ) -> dict[str, Any]:
            return {
                **reflection_identity(task),
                "status": "failed",
                "error": {
                    "code": f"{stage}_failed"[:120],
                    "stage": stage[:120],
                    "message": self._agentic_error(error)[:512],
                },
            }

        try:
            if not isinstance(context, Mapping):
                raise TypeError("Agent invocation context must be a dictionary")
            frozen = self._agentic_copy(
                dict(context),
                label="Agent invocation context",
            )
            if frozen.get("schema_version") != "simulation_agent_decision_context.v2":
                raise ValueError(
                    "Agent invocation context must use simulation_agent_decision_context.v2"
                )
            if frozen.get("run_id") != self.agentic_run_id:
                raise ValueError("Agent invocation run_id is invalid")
            if frozen.get("contract_revision") != load_vendored_contract_manifest()[
                "current_simulation_producer_revision"
            ]:
                raise ValueError("Agent invocation contract revision is stale")
            decision_context_id = frozen.get("decision_context_id")
            if not isinstance(decision_context_id, str) or not decision_context_id.strip():
                raise ValueError("Agent invocation decision_context_id must be non-empty")
            self._active_decision_context_id = decision_context_id
            master["context"] = {
                "decision_context_id": decision_context_id,
                "memory_cut": frozen.get("memory_cut"),
                "memory_meta": frozen.get("memory_meta"),
                "pathway_space": frozen.get("pathway_space"),
                "snapshot_identity": frozen.get("snapshot_identity"),
                "surroundings_count": len(frozen.get("surroundings", [])),
            }
            stage_llms = {role: self._llm_for(role) for role in self.LLM_ROLES}
            invalid_llms = [role for role, value in stage_llms.items() if not callable(value)]
            if invalid_llms:
                raise ValueError(f"Agent LLM roles are not callable: {invalid_llms}")
            agent_id = frozen.get("agent_id")
            if (
                agent_id is None
                or isinstance(agent_id, bool)
                or not str(agent_id).strip()
            ):
                raise ValueError("Agent invocation agent_id must be non-empty")
            if type(agent_id) is not type(self.id) or agent_id != self.id:
                raise ValueError("Agent invocation agent_id does not match this Agent")
            snapshot_identity = frozen.get("snapshot_identity")
            if not isinstance(snapshot_identity, Mapping) or snapshot_identity != {
                "ABM": canonical_json_sha256(frozen.get("ABM_snapshot")),
                "network": canonical_json_sha256(frozen.get("network_snapshot")),
            }:
                raise ValueError("Agent invocation snapshot identity is invalid")
            if frozen.get("snapshot_fingerprint") != canonical_json_sha256(
                snapshot_identity
            ):
                raise ValueError("Agent invocation snapshot fingerprint is invalid")
            public_profile = normalize_profile(frozen.get("profile"))
            profile_fingerprint = canonical_json_sha256(public_profile)
            if (
                public_profile != frozen.get("profile")
                or profile_fingerprint != frozen.get("profile_fingerprint")
            ):
                raise ValueError("Agent invocation profile fingerprint is invalid")
            pathway_space = frozen.get("pathway_space")
            frozen_pathways = normalize_pathway_package(
                frozen.get("pathway_package", [])
            )
            owned_pathways = self._owned_pathway_copy()
            owned_pathway_fingerprint = pathway_package_fingerprint(owned_pathways)
            if (
                frozen_pathways != owned_pathways
                or not isinstance(pathway_space, Mapping)
                or pathway_space.get("fingerprint")
                != pathway_package_fingerprint(frozen_pathways)
                or pathway_space.get("fingerprint") != owned_pathway_fingerprint
            ):
                raise ValueError("Agent invocation pathway identity is invalid")
            if not callable(getattr(self.pathway_retriever, "retrieve", None)):
                raise TypeError(
                    "Agent pathway retriever must provide retrieve()"
                )
            memory = frozen.get("reasoning_memory")
            if not isinstance(memory, Mapping) or set(memory) != {
                "previous_decision_points",
                "additional_context",
                "current_active_decision_point",
            }:
                raise TypeError("Agent invocation reasoning_memory is invalid")
            memory = self._agentic_copy(memory, label="reasoning Memory")
            if not isinstance(frozen.get("memory_events"), list):
                raise TypeError("Agent invocation memory_events must be a list")
            surroundings = frozen.get("surroundings", [])
            if not isinstance(surroundings, list):
                raise TypeError("Agent invocation surroundings must be a list")
            expected_surroundings = [
                {
                    **item,
                    "snapshot_fingerprint": frozen["snapshot_fingerprint"],
                }
                for item in normalize_surroundings(
                    frozen.get("ABM_snapshot"),
                    frozen.get("network_snapshot"),
                )
            ]
            if surroundings != expected_surroundings:
                raise ValueError("Agent invocation surroundings do not match snapshots")
            task_planner_instructions = frozen.get(
                "task_planner_instructions", ""
            )
            responder_instructions = frozen.get("responder_instructions", "")
            if not isinstance(task_planner_instructions, str) or not task_planner_instructions.strip():
                raise TypeError(
                    "Agent task_planner_instructions must be a non-empty string"
                )
            if not isinstance(responder_instructions, str) or not responder_instructions.strip():
                raise TypeError(
                    "Agent responder_instructions must be a non-empty string"
                )

            try:
                self.agent_task_planner = Agent_task_planner(
                    frozen,
                    llm=stage_llms["task_planner"],
                )
                highlevel_plan = self.agent_task_planner.plan_task()
                master["diagnostics"]["task_planner"] = (
                    self._worker_diagnostics(self.agent_task_planner)
                )
            except Exception as exc:
                if self.agent_task_planner is not None:
                    master["diagnostics"]["task_planner"] = (
                        self._worker_diagnostics(self.agent_task_planner)
                    )
                master["status"] = "failed"
                master["phase"] = "task_planning"
                self._record_pipeline_rejection(
                    master,
                    stage="task_planner",
                    error=exc,
                )
                reflection_decision_error = {
                    "stage": "task_planner",
                    "message": self._agentic_error(exc)[:512],
                }
                return result([])

            master["plan_title"] = highlevel_plan["plan_title"]
            self._append_harness_trace(
                master,
                llm=stage_llms["task_planner"],
                role="task_planner",
                subagent_name="Task planner",
                task_ids=[
                    str(task.get("task_id"))
                    for task in highlevel_plan.get("tasks", [])
                    if isinstance(task, Mapping) and task.get("task_id") is not None
                ],
                input_payload=frozen,
                output_payload=highlevel_plan,
            )
            runtime_metadata = self.agent_task_planner.task_runtime_metadata
            master["tasks"] = [
                self._master_task_slot(
                    task,
                    runtime_metadata=runtime_metadata[task["task_id"]],
                )
                for task in highlevel_plan["tasks"]
            ]
            master["phase"] = "narration"

            for task_index, task in enumerate(master["tasks"]):
                master["current_task_index"] = task_index
                task["status"] = "running"
                current_task = self._current_task_payload(task)
                grounding_package: dict[str, Any] | None = None
                responder_ledger = self._responder_ledger_projection(
                    completed_answers,
                    decision_context_id=decision_context_id,
                )
                decomposition_ledger = self._decomposition_ledger_projection(
                    completed_answers
                )
                task_memory = self._agentic_copy(
                    memory,
                    label=f"{task['task_id']} reasoning Memory",
                )
                task_memory["current_active_decision_point"]["task_progress"] = {
                    "completed_tasks": self._agentic_copy(
                        responder_ledger,
                        label=f"{task['task_id']} completed tasks",
                    ),
                    "active_task_id": task["task_id"],
                }
                # Keep the already access-scoped prompt snapshots alongside
                # the SURR records derived from those exact frozen values.
                # These are prompt projections, not the internal ABM/network
                # state used by the processor.
                task_memory["current_active_decision_point"]["ABM_snapshot"] = (
                    self._agentic_copy(
                        frozen.get("ABM_snapshot"),
                        label=f"{task['task_id']} ABM prompt snapshot",
                    )
                )
                task_memory["current_active_decision_point"]["network_snapshot"] = (
                    self._agentic_copy(
                        frozen.get("network_snapshot"),
                        label=f"{task['task_id']} network prompt snapshot",
                    )
                )
                self.agent_decomposition = None
                self.agent_responder = None
                decomposition_input = {
                    "agent_id": frozen.get("agent_id"),
                    "run_identity": self.agentic_run_id,
                    "current_task": current_task,
                    "answer_ledger": decomposition_ledger,
                    "memory_context": task_memory,
                    "profile": frozen.get("profile"),
                    "pathway_package": frozen.get("pathway_package", []),
                    "pathway_retention_limit": frozen.get("pathway_retention_limit", self.pathway_retention_limit),
                    "decomposition_query_limit": frozen.get("decomposition_query_limit", self.decomposition_query_limit),
                    "decomposition_instructions": frozen.get("decomposition_instructions", ""),
                }

                try:
                    self.agent_decomposition = Agent_decomposition(
                        decomposition_input,
                        llm=stage_llms["decomposition"],
                        retriever=self.pathway_retriever,
                        **({"decomposition_contract_version": self.decomposition_contract_version}
                           if self.decomposition_contract_version is not None else {}),
                    )
                    grounding_package = (
                        self.agent_decomposition.decompose_and_retrieve()
                    )
                    task["diagnostics"]["decomposition"] = (
                        self._worker_diagnostics(self.agent_decomposition)
                    )
                    self._append_harness_trace(
                        master,
                        llm=stage_llms["decomposition"],
                        role="decomposition",
                        subagent_name="Decomposition",
                        task_ids=[str(task["task_id"])],
                        input_payload=decomposition_input,
                        output_payload=grounding_package,
                    )
                except AgentDecompositionRetrievalError as exc:
                    self._append_harness_trace(
                        master,
                        llm=stage_llms["decomposition"],
                        role="decomposition",
                        subagent_name="Decomposition",
                        task_ids=[str(task["task_id"])],
                        input_payload=decomposition_input,
                        output_payload={"error": self._agentic_error(exc)},
                        status="failed",
                    )
                    if self.agent_decomposition is not None:
                        task["diagnostics"]["decomposition"] = (
                            self._worker_diagnostics(self.agent_decomposition)
                        )
                    task["status"] = "failed"
                    task["error"] = {
                        "stage": "retrieval",
                        "message": self._agentic_error(exc),
                    }
                    self._record_pipeline_rejection(
                        master,
                        stage="retrieval",
                        error=exc,
                        task_id=task["task_id"],
                    )
                except Exception as exc:
                    self._append_harness_trace(
                        master,
                        llm=stage_llms["decomposition"],
                        role="decomposition",
                        subagent_name="Decomposition",
                        task_ids=[str(task["task_id"])],
                        input_payload=decomposition_input,
                        output_payload={"error": self._agentic_error(exc)},
                        status="failed",
                    )
                    if self.agent_decomposition is not None:
                        task["diagnostics"]["decomposition"] = (
                            self._worker_diagnostics(self.agent_decomposition)
                        )
                    task["status"] = "failed"
                    task["error"] = {
                        "stage": "decomposition",
                        "message": self._agentic_error(exc),
                    }
                    self._record_pipeline_rejection(
                        master,
                        stage="decomposition",
                        error=exc,
                        task_id=task["task_id"],
                    )

                if grounding_package is not None and task["status"] == "running":
                    responder_input = {
                        "agent_id": frozen.get("agent_id"),
                        "decision_context_id": decision_context_id,
                        "current_task": current_task,
                        "answer_ledger": responder_ledger,
                        "grounding_package": grounding_package,
                        "memory_context": task_memory,
                        "responder_instructions": responder_instructions,
                    }
                    try:
                        self.agent_responder = Agent_responder(
                            responder_input,
                            llm=stage_llms["responder"],
                        )
                        responder = self.agent_responder.generate_response()
                        responder_output = self._agentic_copy(
                            responder,
                            label=f"{task['task_id']} Harness responder output",
                        )
                        outcome = responder.pop("outcome")
                        answer = {
                            "key": outcome["key"],
                            "label": outcome["label"],
                            "raw": responder["story"],
                        }
                        reflection_grounding = self._reflection_safe_grounding(
                            grounding_package,
                            public_profile=public_profile,
                            profile_fingerprint=profile_fingerprint,
                            pathway_package=frozen_pathways,
                            pathway_fingerprint=owned_pathway_fingerprint,
                        )
                        trace_grounding = self._trace_grounding(
                            grounding_package
                        )
                        task["grounding_source"] = trace_grounding[
                            "grounding_source"
                        ]
                        task["decomposition"] = trace_grounding[
                            "decomposition"
                        ]
                        task["retrieval"] = trace_grounding["retrieval"]
                        task["evidence"] = trace_grounding["evidence"]
                        task["grounding_summary"] = self._grounding_summary(
                            grounding_package
                        )
                        task["responder"] = self._agentic_copy(
                            responder,
                            label=f"{task['task_id']} responder",
                        )
                        task["answer"] = self._agentic_copy(
                            answer,
                            label=f"{task['task_id']} answer",
                        )
                        task["error"] = None
                        task["status"] = "completed"
                        task["diagnostics"]["responder"] = (
                            self._worker_diagnostics(self.agent_responder)
                        )
                        self._append_harness_trace(
                            master,
                            llm=stage_llms["responder"],
                            role="responder",
                            subagent_name="Responder",
                            task_ids=[str(task["task_id"])],
                            input_payload=responder_input,
                            output_payload=responder_output,
                        )
                    except Exception as exc:
                        self._append_harness_trace(
                            master,
                            llm=stage_llms["responder"],
                            role="responder",
                            subagent_name="Responder",
                            task_ids=[str(task["task_id"])],
                            input_payload=responder_input,
                            output_payload={"error": self._agentic_error(exc)},
                            status="failed",
                        )
                        if self.agent_responder is not None:
                            task["diagnostics"]["responder"] = (
                                self._worker_diagnostics(self.agent_responder)
                            )
                        task["grounding_source"] = None
                        task["decomposition"] = None
                        task["retrieval"] = None
                        task["evidence"] = None
                        task["grounding_summary"] = None
                        task["responder"] = None
                        task.pop("answer", None)
                        task["status"] = "failed"
                        task["error"] = {
                            "stage": "responder",
                            "message": self._agentic_error(exc),
                        }
                        self._record_pipeline_rejection(
                            master,
                            stage="responder",
                            error=exc,
                            task_id=task["task_id"],
                        )

                response_record = self._response_record(task)
                self.agentic_response_records.append(response_record)
                if task.get("status") == "completed":
                    completed = {
                        **reflection_identity(task),
                        "answer": self._agentic_copy(
                            task["answer"],
                            label=f"{task['task_id']} canonical answer",
                        ),
                    }
                    completed_answers.append(completed)
                    self.agentic_answer_ledger = (
                        self._decomposition_ledger_projection(
                            completed_answers
                        )
                    )
                    reflection_task_records.append(
                        {
                            **reflection_identity(task),
                            "status": "completed",
                            "answer": self._agentic_copy(
                                task["answer"],
                                label="reflection answer",
                            ),
                            "answer_ledger": responder_ledger,
                            "profile_fingerprint": profile_fingerprint,
                            "profile_facts": reflection_grounding[
                                "profile_facts"
                            ],
                            "pathway_package_fingerprint": (
                                owned_pathway_fingerprint
                            ),
                            "pathways": reflection_grounding["pathways"],
                            "responder": self._agentic_copy(
                                task["responder"],
                                label="reflection responder",
                            ),
                        }
                    )
                else:
                    task_error = task.get("error") or {
                        "stage": "narration",
                        "message": "Task did not complete",
                    }
                    reflection_task_records.append(
                        failed_reflection_task(
                            task,
                            stage=str(task_error.get("stage") or "narration"),
                            error=task_error.get("message") or "Task failed",
                        )
                    )

            master["current_task_index"] = len(master["tasks"])
            response_bundle = {
                "plan_title": master["plan_title"],
                "tasks": self._agentic_copy(
                    self.agentic_response_records,
                    label="response bundle tasks",
                ),
            }
            master["response_bundle"] = self._agentic_copy(
                response_bundle,
                label="response bundle",
            )

            # Freeze and validate the complete semantic envelope before any
            # Memory commit, Tool Planner, Tool Execution, or dispatch effect.
            try:
                reflection_decision = (
                    self._build_reflection_decision_envelope(
                        frozen=frozen,
                        reflection_task_records=reflection_task_records,
                    )
                )
            except Exception as exc:
                reflection_decision = None
                reflection_decision_error = {
                    "stage": "reflection_envelope",
                    "message": self._agentic_error(exc)[:512],
                }
                self._record_pipeline_rejection(
                    master,
                    stage="reflection_envelope",
                    error=exc,
                )

            # Persist one consolidated self-decision before any outbound plan is
            # generated. The frozen Memory view used above remains unchanged.
            master["phase"] = "self_decision_commit"
            if completed_answers:
                try:
                    decision_point = frozen.get("decision_point")
                    tick = frozen.get("tick")
                    self_decision_result = self.build_memory_system().append_self_decision(
                        answers=self._memory_ledger_projection(
                            completed_answers
                        ),
                        basis={
                            "memory_cut_event_id": frozen.get("memory_cut", {}).get(
                                "through_event_id"
                            ),
                            "memory_cut_sequence": frozen.get("memory_cut", {}).get(
                                "through_sequence"
                            ),
                            "decision_context_id": decision_context_id,
                            "snapshot_identity": frozen.get("snapshot_identity", {}),
                        },
                        decision_context_id=decision_context_id,
                        decision_point=decision_point,
                        tick=tick,
                    )
                    committed_event = self_decision_result.get("event", {})
                    master["self_decision"] = {
                        "memory_event_id": committed_event.get("memory_event_id"),
                        "sequence": committed_event.get("sequence"),
                        "appended": bool(self_decision_result.get("appended")),
                    }
                except Exception as exc:
                    master["status"] = "failed"
                    self._record_pipeline_rejection(
                        master,
                        stage="memory_self_decision",
                        error=exc,
                    )
                    return result([])
            else:
                master["self_decision"] = None
            master["phase"] = "tool_planning"

            tool_memory = self._agentic_copy(
                memory,
                label="Tool Planner reasoning Memory",
            )
            tool_memory["current_active_decision_point"]["task_progress"] = {
                "completed_tasks": self._responder_ledger_projection(
                    completed_answers,
                    decision_context_id=decision_context_id,
                ),
                "active_task_id": None,
            }

            self.agent_tool_execution = Agent_tool_execution(
                llm=stage_llms["tool_execution"]
            )
            tool_planner_input = {
                "agent_id": frozen.get("agent_id"),
                "response_bundle": response_bundle,
                "memory_context": tool_memory,
                "allow_sharing": getattr(self, "allow_sharing", True),
                "self_termination": {
                    "enabled": self.self_termination_access,
                    "condition": self.termination_condition,
                },
            }
            if "sharing_policy" in frozen:
                tool_planner_input["sharing_context"] = (
                    self._tool_planner_sharing_context(frozen, master["tasks"])
                )
            temporary_exit_context = self._temporary_exit_planner_context()
            if temporary_exit_context is not None:
                tool_planner_input["temporary_exit"] = temporary_exit_context
            tool_planner_instructions = frozen.get("tool_planner_instructions", "")
            if isinstance(tool_planner_instructions, str) and tool_planner_instructions.strip():
                tool_planner_input["tool_planner_instructions"] = tool_planner_instructions
            completed_task_ids = [
                str(task["task_id"])
                for task in master["tasks"]
                if task.get("status") == "completed"
            ]
            try:
                self.agent_tool_planner = Agent_tool_planner(
                    tool_planner_input,
                    llm=stage_llms["tool_planner"],
                    executor=self.agent_tool_execution,
                )
                planned_tool_plan = self.agent_tool_planner.generate_plan()
                master["tool_plan"] = self._agentic_copy(
                    planned_tool_plan,
                    label="planned global Tool Plan",
                )
                master["diagnostics"]["tool_planner"] = (
                    self._worker_diagnostics(self.agent_tool_planner)
                )
                self._append_harness_trace(
                    master,
                    llm=stage_llms["tool_planner"],
                    role="tool_planner",
                    subagent_name="Tool planner",
                    task_ids=completed_task_ids,
                    input_payload=tool_planner_input,
                    output_payload=planned_tool_plan,
                )
            except Exception as exc:
                self._append_harness_trace(
                    master,
                    llm=stage_llms["tool_planner"],
                    role="tool_planner",
                    subagent_name="Tool planner",
                    task_ids=completed_task_ids,
                    input_payload=tool_planner_input,
                    output_payload={"error": self._agentic_error(exc)},
                    status="failed",
                )
                if self.agent_tool_planner is not None:
                    master["diagnostics"]["tool_planner"] = (
                        self._worker_diagnostics(self.agent_tool_planner)
                    )
                master["status"] = "failed"
                master["phase"] = "tool_planning"
                self._record_pipeline_rejection(
                    master,
                    stage="tool_planner",
                    error=exc,
                )
                return result([])

            master["phase"] = "tool_execution"
            try:
                completed_tool_plan = self.agent_tool_planner.execute_plan()
                master["tool_plan"] = self._agentic_copy(
                    completed_tool_plan,
                    label="completed global Tool Plan",
                )
                generated_tools = self._agentic_copy(
                    self.agent_tool_planner.built_tools,
                    label="generated tools",
                )
                self._tool_provenance_queue = [
                    {
                        "tool_task_id": str(leaf.get("tool_task_id")),
                        "source_task_id": leaf.get("source_task_id"),
                        "kind": str(leaf.get("kind")),
                        "decision_context_id": decision_context_id,
                    }
                    for leaf in completed_tool_plan.get("tasks", [])
                    if isinstance(leaf, Mapping)
                    and leaf.get("status") == "completed"
                    and isinstance(leaf.get("tool"), Mapping)
                ]
                if len(self._tool_provenance_queue) != len(generated_tools):
                    raise RuntimeError(
                        "Completed Tool Plan leaves do not match built tool count"
                    )
                master["diagnostics"]["tool_execution"] = (
                    self._agentic_copy(
                        self.agent_tool_execution.execution_history,
                        label="Tool Execution history",
                    )
                )
                self._append_harness_trace(
                    master,
                    llm=stage_llms["tool_execution"],
                    role="tool_execution",
                    subagent_name="Tool execution",
                    task_ids=completed_task_ids,
                    input_payload={"tool_plan": planned_tool_plan},
                    output_payload={
                        "tool_plan": completed_tool_plan,
                        "generated_tools": generated_tools,
                        "execution_history": self.agent_tool_execution.execution_history,
                    },
                )
            except Exception as exc:
                self._append_harness_trace(
                    master,
                    llm=stage_llms["tool_execution"],
                    role="tool_execution",
                    subagent_name="Tool execution",
                    task_ids=completed_task_ids,
                    input_payload={"tool_plan": planned_tool_plan},
                    output_payload={"error": self._agentic_error(exc)},
                    status="failed",
                )
                master["status"] = "failed"
                master["phase"] = "tool_execution"
                generated_tools = []
                self._tool_provenance_queue = []
                self._record_pipeline_rejection(
                    master,
                    stage="tool_execution",
                    error=exc,
                )
                return result([])

            for leaf in master["tool_plan"].get("tasks", []):
                if not isinstance(leaf, Mapping) or leaf.get("status") != "failed":
                    continue
                self._record_pipeline_rejection(
                    master,
                    stage="tool_execution",
                    error=leaf.get("error") or "Tool Execution failed",
                    tool_task_id=str(leaf.get("tool_task_id")),
                    source_task_id=str(leaf.get("source_task_id")),
                )

            master["status"] = "completed"
            master["phase"] = "completed"
            return result(generated_tools)

        except Exception as exc:
            master["status"] = "failed"
            master["phase"] = "orchestration"
            generated_tools = []
            self._record_pipeline_rejection(
                master,
                stage="orchestration",
                error=exc,
            )
            if (
                reflection_decision is None
                and frozen is not None
                and master.get("tasks")
                and len(reflection_task_records) < len(master["tasks"])
            ):
                for task in master["tasks"][len(reflection_task_records) :]:
                    task["status"] = "failed"
                    task["error"] = {
                        "stage": "orchestration",
                        "message": self._agentic_error(exc),
                    }
                    task.pop("answer", None)
                    task["responder"] = None
                    reflection_task_records.append(
                        failed_reflection_task(
                            task,
                            stage="orchestration",
                            error=exc,
                        )
                    )
                try:
                    reflection_decision = (
                        self._build_reflection_decision_envelope(
                            frozen=frozen,
                            reflection_task_records=reflection_task_records,
                        )
                    )
                except Exception as envelope_exc:
                    reflection_decision_error = {
                        "stage": "reflection_envelope",
                        "message": self._agentic_error(envelope_exc)[:512],
                    }
            if reflection_decision is None and reflection_decision_error is None:
                reflection_decision_error = {
                    "stage": "orchestration",
                    "message": self._agentic_error(exc)[:512],
                }
            return result([])
        finally:
            try:
                master["generated_tools"] = self._agentic_copy(
                    generated_tools,
                    label="generated tools",
                )
                master["pipeline_rejections"] = self._agentic_copy(
                    self.pipeline_rejections,
                    label="pipeline rejections",
                )
                sanitized_master = self._sanitize_agentic_trace(master)
                self.generation_pipeline = self._agentic_copy(
                    sanitized_master,
                    label="generation pipeline",
                )
            finally:
                self._reset_agentic_workers()

    def tool_generator(
        self,
        prompt_input: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compatibility entry point for narration-first generation."""
        if prompt_input is None:
            try:
                context = self.build_task_from_json_task()
            except Exception as exc:
                master = self._new_master_runtime()
                master["status"] = "failed"
                master["phase"] = "context_freeze"
                self.pipeline_rejections = []
                self._record_pipeline_rejection(
                    master, stage="context_freeze", error=exc
                )
                self.generation_pipeline = self._agentic_copy(
                    self._sanitize_agentic_trace(master),
                    label="failed generation pipeline",
                )
                return {
                    "tools": [],
                    "reflection_decision_error": {
                        "stage": "context_freeze",
                        "message": self._agentic_error(exc)[:512],
                    },
                }
        else:
            context = prompt_input
        return self.run_agentic_generation(context)






    def decompose_tool(self, tool_generator_output: Any) -> dict[str, Any]:
        _tag = f"[ELEM {getattr(self, 'element_type', 'agent')} {getattr(self, 'id', '?')}]"
        print(
            f"{_tag} decompose_tool: entry input_type={type(tool_generator_output).__name__}",
            flush=True,
        )
        # STEP 1 - VAR SECTION: reset decomposition state for fresh execution.
        self.tool_id = 0
        self.tools_detected = []
        self.decomposed_tools = {}

        # STEP 2 - normalize tool output into a list of tool dict-like units.
        malformed_output = False
        if isinstance(tool_generator_output, dict):
            if "tools" in tool_generator_output:
                raw_tools = tool_generator_output.get("tools")
                if isinstance(raw_tools, list):
                    tools = raw_tools
                else:
                    tools = []
                    malformed_output = True
            else:
                tools = [tool_generator_output]
        elif isinstance(tool_generator_output, list):
            tools = tool_generator_output
        elif tool_generator_output is None:
            tools = []
        else:
            tools = []
            malformed_output = True

        # STEP 3 - build decomposed tool map keyed by local tool_id.
        provenance_queue = self._agentic_copy(
            self._tool_provenance_queue, label="tool provenance queue"
        )
        for tool_position, tool in enumerate(tools):
            normalized_tool = tool if isinstance(tool, dict) else {"content": [tool]}
            self.tools_detected.append(normalized_tool)
            self.tool_id += 1

            content = normalized_tool.get("content", [])
            if content is None:
                content = []
            if not isinstance(content, list):
                content = [content]
            action_key = normalized_tool.get("action_key")
            if action_key is None and content and isinstance(content[0], dict):
                action_key = content[0].get("action_key")

            decomposed_tool = {
                "sender_id": self.id,
                "sender_element_type": self.element_type,
                "receiver_id": normalized_tool.get("receiver_id", self.id),
                "element_type": normalized_tool.get("element_type", "tool"),
                "narrative": normalized_tool.get("narrative", self.narrative),
                "content": content,
            }
            if action_key is not None:
                decomposed_tool["action_key"] = action_key
            if tool_position < len(provenance_queue):
                provenance = provenance_queue[tool_position]
                decomposed_tool["_tool_task_id"] = provenance["tool_task_id"]
                decomposed_tool["_source_task_id"] = provenance["source_task_id"]
                decomposed_tool["_tool_kind"] = provenance["kind"]
                decomposed_tool["_decision_context_id"] = provenance[
                    "decision_context_id"
                ]
            self.decomposed_tools[self.tool_id] = decomposed_tool

        # STEP 4 - compatibility key only; send orchestration now lives in dock_and_send.
        sent_payloads: list[dict[str, Any]] = []

        # STEP 5 - package decomposition artifacts for caller.
        result = {
            "tools_detected_count": len(self.tools_detected),
            "decomposed_tools": dict(self.decomposed_tools),
            "sent_payloads": sent_payloads,
            "malformed_output": malformed_output,
            "raw_output_type": type(tool_generator_output).__name__,
        }
        print(
            f"{_tag} decompose_tool: exit tools_detected_count={result['tools_detected_count']}"
            f" malformed_output={malformed_output} raw_output_type={result['raw_output_type']}",
            flush=True,
        )

        # STEP 6 - clear transient decomposition buffers after returning result.
        self.tool_id = 0
        self.tools_detected = []
        self.decomposed_tools = {}

        return result



    def _dock_and_send_impl(
        self,
        receiver_id: int | str | None = None,
        content: list[Any] | Any | None = None,
        narrative: str = "",
        element_type: str | None = None,
        *,
        _reflection_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        _tag = f"[ELEM {getattr(self, 'element_type', 'agent')} {getattr(self, 'id', '?')}]"
        print(f"{_tag} dock_and_send: entry", flush=True)
        # STEP 1 - orchestrate from json_task -> tool generation -> decomposition.
        try:
            invocation_context = self.build_task_from_json_task()
            tool_output = self.tool_generator(invocation_context)
        except Exception as exc:
            failed_master = self._new_master_runtime()
            failed_master["status"] = "failed"
            failed_master["phase"] = "context_freeze"
            self.pipeline_rejections = []
            self._record_pipeline_rejection(
                failed_master,
                stage="context_freeze",
                error=exc,
            )
            self.generation_pipeline = self._agentic_copy(
                self._sanitize_agentic_trace(failed_master),
                label="failed generation pipeline",
            )
            tool_output = {
                "tools": [],
                "reflection_decision_error": {
                    "stage": "context_freeze",
                    "message": self._agentic_error(exc)[:512],
                },
            }
        if _reflection_result is not None:
            for key in ("reflection_decision", "reflection_decision_error"):
                if key in tool_output:
                    _reflection_result[key] = self._agentic_copy(
                        tool_output[key],
                        label=key,
                    )
        generation_pipeline = self._agentic_copy(
            self.generation_pipeline,
            label="generation pipeline",
        )
        pipeline_rejections = self._agentic_copy(
            self.pipeline_rejections,
            label="pipeline rejections",
        )
        decomposed = self.decompose_tool(tool_output)
        decomposed_tools = decomposed.get("decomposed_tools", {})
        if not isinstance(decomposed_tools, dict):
            decomposed_tools = {}
        malformed_output = bool(decomposed.get("malformed_output", False))
        raw_output_type = decomposed.get("raw_output_type", type(tool_output).__name__)

        # Lifecycle controls are retained separately and never enter network
        # authorization, DockingProtocol, landing, delivery memory, or contacts.
        lifecycle_requests: list[dict[str, Any]] = []
        lifecycle_control_rejections: list[dict[str, Any]] = []
        control_candidate_count = 0
        tool_plan = (
            generation_pipeline.get("tool_plan", {})
            if isinstance(generation_pipeline, Mapping)
            else {}
        )
        plan_tasks = tool_plan.get("tasks", []) if isinstance(tool_plan, Mapping) else []
        termination_decision = (
            tool_plan.get("termination_decision", {})
            if isinstance(tool_plan, Mapping)
            else {}
        )
        temporary_exit_decision = (
            tool_plan.get("temporary_exit_decision", {})
            if isinstance(tool_plan, Mapping)
            else {}
        )
        final_plan_task = plan_tasks[-1] if isinstance(plan_tasks, list) and plan_tasks else None
        control_tool_ids: set[Any] = {
            task.get("tool_task_id")
            for task in plan_tasks
            if isinstance(task, Mapping)
            and task.get("kind") in {"terminate_self", "temporary_exit"}
        }
        configured_exit_rule_ids = {
            rule.get("rule_id")
            for rule in self.temporary_exit_rules
            if isinstance(rule, Mapping)
        }
        ordinary_decomposed_tools: dict[Any, Any] = {}
        for tool_id in sorted(decomposed_tools.keys()):
            tool = decomposed_tools[tool_id]
            if not isinstance(tool, dict):
                ordinary_decomposed_tools[tool_id] = tool
                continue
            raw_kind = str(tool.get("_tool_kind", "dock")).strip().lower()
            raw_receiver = tool.get("receiver_id")
            raw_receiver_name = (
                raw_receiver.strip().casefold()
                if isinstance(raw_receiver, str)
                else None
            )
            is_termination_control = (
                raw_kind == "terminate_self" or raw_receiver_name == "terminate"
            )
            is_temporary_exit_control = (
                raw_kind == "temporary_exit"
                or raw_receiver_name == "temporary_exit"
            )
            if not is_termination_control and not is_temporary_exit_control:
                ordinary_decomposed_tools[tool_id] = tool
                continue
            control_candidate_count += 1
            control_tool_ids.add(tool.get("_tool_task_id"))
            common_provenance_valid = (
                set(tool).issuperset(
                    {
                        "_tool_task_id",
                        "_source_task_id",
                        "_decision_context_id",
                        "_tool_kind",
                    }
                )
                and tool.get("_source_task_id") is None
                and isinstance(final_plan_task, Mapping)
                and final_plan_task.get("tool_task_id") == tool.get("_tool_task_id")
            )
            if is_temporary_exit_control:
                content = tool.get("content")
                exit_rule_id = None
                if (
                    isinstance(content, list)
                    and len(content) == 1
                    and isinstance(content[0], Mapping)
                    and set(content[0]) == {"rule_id"}
                    and isinstance(content[0].get("rule_id"), str)
                    and content[0].get("rule_id").strip()
                ):
                    exit_rule_id = content[0]["rule_id"].strip()
                valid_control = (
                    raw_kind == "temporary_exit"
                    and bool(self.temporary_exit_access)
                    and raw_receiver == "temporary_exit"
                    and exit_rule_id is not None
                    and exit_rule_id in configured_exit_rule_ids
                    and common_provenance_valid
                    and final_plan_task.get("kind") == "temporary_exit"
                    and isinstance(temporary_exit_decision, Mapping)
                    and temporary_exit_decision.get("decision") == "temporary_exit"
                    and temporary_exit_decision.get("tool_task_id")
                    == tool.get("_tool_task_id")
                    and temporary_exit_decision.get("rule_id") == exit_rule_id
                )
                if valid_control and not lifecycle_requests:
                    lifecycle_requests.append(
                        {
                            "type": "temporary_exit",
                            "requester_id": self.id,
                            "target_element_id": self.id,
                            "receiver_id": "temporary_exit",
                            "content": [{"rule_id": exit_rule_id}],
                            "tool_task_id": tool.get("_tool_task_id"),
                            "source_task_id": None,
                            "decision_context_id": tool.get("_decision_context_id"),
                            "plan_schema_version": tool_plan.get("schema_version"),
                            "temporary_exit_decision": self._agentic_copy(
                                temporary_exit_decision,
                                label="temporary exit decision provenance",
                            ),
                            "final_leaf": True,
                        }
                    )
                else:
                    lifecycle_control_rejections.append(
                        {
                            "tool_id": tool_id,
                            "tool_task_id": tool.get("_tool_task_id"),
                            "reason": "invalid_or_duplicate_temporary_exit_control",
                        }
                    )
                continue
            valid_control = (
                raw_kind == "terminate_self"
                and bool(self.self_termination_access)
                and raw_receiver == "terminate"
                and tool.get("content") == ["TRUE"]
                and common_provenance_valid
                and final_plan_task.get("kind") == "terminate_self"
                and termination_decision.get("decision") == "terminate"
                and termination_decision.get("tool_task_id") == tool.get("_tool_task_id")
            )
            if valid_control and not lifecycle_requests:
                lifecycle_requests.append(
                    {
                        "type": "terminate_self",
                        "requester_id": self.id,
                        "target_element_id": self.id,
                        "receiver_id": "terminate",
                        "content": ["TRUE"],
                        "tool_task_id": tool.get("_tool_task_id"),
                        "source_task_id": None,
                        "decision_context_id": tool.get("_decision_context_id"),
                        "plan_schema_version": tool_plan.get("schema_version"),
                        "termination_decision": self._agentic_copy(
                            termination_decision,
                            label="termination decision provenance",
                        ),
                        "final_leaf": True,
                    }
                )
            else:
                lifecycle_control_rejections.append(
                    {
                        "tool_id": tool_id,
                        "tool_task_id": tool.get("_tool_task_id"),
                        "reason": "invalid_or_duplicate_termination_control",
                    }
                )
        if control_candidate_count > 1:
            lifecycle_requests = []
            lifecycle_control_rejections.append(
                {"reason": "duplicate_termination_controls"}
            )
        decomposed_tools = ordinary_decomposed_tools
        self._pending_lifecycle_requests = self._agentic_copy(
            lifecycle_requests,
            label="pending lifecycle requests",
        )

        # STEP 2 - validate each payload against signaling/network snapshot.
        def check_if_allowed(payload_obj: DockingProtocol) -> tuple[bool, str]:
            snapshot = (
                self.routing_network_snapshot
                if isinstance(getattr(self, "routing_network_snapshot", None), dict)
                else (self.network if isinstance(self.network, dict) else {})
            )
            try:
                receiver_ids = connected_element_ids(snapshot)
            except Exception:
                return False, "invalid_network_snapshot"
            if any(
                type(receiver_id) is type(payload_obj.receiver_id)
                and receiver_id == payload_obj.receiver_id
                for receiver_id in receiver_ids
            ):
                return True, "allowed"
            return False, "receiver_not_allowed_by_snapshot"

        # STEP 3 - process all decomposed payloads and aggregate outcomes.
        if not hasattr(self, "docking_procedure") or not isinstance(self.docking_procedure, list):
            self.docking_procedure = []

        # STEP 4 - helper: collect all connected receiver IDs from routing snapshot.
        def _get_all_connected_ids() -> list:
            snapshot = (
                self.routing_network_snapshot
                if isinstance(getattr(self, "routing_network_snapshot", None), dict)
                else (self.network if isinstance(self.network, dict) else {})
            )
            try:
                connected = connected_element_ids(snapshot)
            except Exception:
                return []
            return [
                receiver_id
                for receiver_id in connected
                if not (
                    type(receiver_id) is type(self.id)
                    and receiver_id == self.id
                )
            ]

        def _record_outbound_delivery(
            tool: Mapping[str, Any],
            *,
            target_id: Any,
            payload_content: list[Any],
            payload_narrative: str,
            delivered: bool,
            reason: str,
        ) -> dict[str, Any] | None:
            source_task_id = tool.get("_source_task_id")
            tool_task_id = tool.get("_tool_task_id")
            decision_context_id = tool.get("_decision_context_id")
            if not all(
                isinstance(value, str) and value.strip()
                for value in (source_task_id, tool_task_id, decision_context_id)
            ):
                return None
            decision_point, tick = self._abm_temporal()
            try:
                result = self.build_memory_system().append_outbound_delivery(
                    target_id=target_id,
                    content=payload_content,
                    delivered=delivered,
                    reason=None if delivered else reason,
                    decision_context_id=decision_context_id,
                    source_task_id=source_task_id,
                    tool_task_id=tool_task_id,
                    decision_point=decision_point,
                    tick=tick,
                    narrative=payload_narrative,
                )
                event = result.get("event", {})
                return {
                    "recorded": True,
                    "memory_event_id": event.get("memory_event_id"),
                    "appended": bool(result.get("appended")),
                }
            except Exception as exc:
                return {
                    "recorded": False,
                    "error": self._agentic_error(exc),
                }

        # STEP 5 - process all decomposed payloads and aggregate outcomes.
        results: list[dict[str, Any]] = []
        tools_allowed = 0
        tools_rejected = 0

        # Surface malformed LLM output as a single rejected entry so the
        # dashboard's tool counters reflect the bad turn instead of silently
        # reporting zero activity.
        if malformed_output:
            tools_rejected += 1
            results.append(
                {
                    "tool_id": None,
                    "allowed": False,
                    "reason": f"malformed_llm_output:{raw_output_type}",
                    "payload": None,
                    "docking_result": None,
                }
            )

        for rejection in pipeline_rejections:
            if rejection.get("tool_task_id") in control_tool_ids:
                lifecycle_control_rejections.append(
                    {
                        "tool_task_id": rejection.get("tool_task_id"),
                        "reason": str(rejection.get("reason", "termination_tool_build_failed")),
                        "pipeline_error": rejection,
                    }
                )
                continue
            tools_rejected += 1
            results.append(
                {
                    "tool_id": None,
                    "allowed": False,
                    "reason": str(rejection.get("reason", "pipeline_stage_failed")),
                    "payload": None,
                    "docking_result": None,
                    "pipeline_error": rejection,
                }
            )

        latest_elements_from_ABM = getattr(self, "latest_elements_from_ABM", {})
        for tool_id in sorted(decomposed_tools.keys()):
            tool = decomposed_tools[tool_id]
            if not isinstance(tool, dict):
                continue

            payload_content = tool.get("content", content if content is not None else [])
            if payload_content is None:
                payload_content = []
            if not isinstance(payload_content, list):
                payload_content = [payload_content]

            raw_receiver = tool.get("receiver_id", receiver_id if receiver_id is not None else self.id)

            # Broadcast: expand "ALL" into individual payloads for every connected element.
            if str(raw_receiver).strip().upper() == "ALL":
                broadcast_ids = _get_all_connected_ids()
                print(
                    f"{_tag} dock_and_send: tool {tool_id} BROADCAST receivers={len(broadcast_ids)} content_size={len(payload_content)}",
                    flush=True,
                )
                for bid in broadcast_ids:
                    b_payload = DockingProtocol(
                        sender_id=self.id,
                        receiver_id=bid,
                        element_type=tool.get("element_type", element_type or self.element_type),
                        content=list(payload_content),
                        narrative=tool.get("narrative", narrative or self.narrative),
                    )
                    self.docking_procedure.append(b_payload)
                    docking_result = Docking_procedure(
                        payload=b_payload,
                        latest_elements_from_ABM=latest_elements_from_ABM,
                    )
                    docking_success = bool(
                        isinstance(docking_result, dict) and docking_result.get("success")
                    )
                    if docking_success:
                        tools_allowed += 1
                        print(
                            f"{_tag} dock_and_send: tool {tool_id} -> {bid} OK (broadcast_all)",
                            flush=True,
                        )
                        row = {
                            "tool_id": tool_id,
                            "action_key": tool.get("action_key"),
                            "allowed": True,
                            "reason": "broadcast_all",
                            "payload": asdict(b_payload),
                            "docking_result": docking_result,
                        }
                        row["memory_delivery"] = _record_outbound_delivery(
                            tool,
                            target_id=bid,
                            payload_content=list(payload_content),
                            payload_narrative=b_payload.narrative,
                            delivered=True,
                            reason="broadcast_all",
                        )
                        results.append(row)
                    else:
                        tools_rejected += 1
                        dock_reason = (
                            docking_result.get("reason")
                            if isinstance(docking_result, dict)
                            else "docking_failed"
                        ) or "docking_failed"
                        print(
                            f"{_tag} dock_and_send: tool {tool_id} -> {bid} REJECT reason={dock_reason}",
                            flush=True,
                        )
                        row = {
                            "tool_id": tool_id,
                            "action_key": tool.get("action_key"),
                            "allowed": False,
                            "reason": dock_reason,
                            "payload": asdict(b_payload),
                            "docking_result": docking_result,
                        }
                        row["memory_delivery"] = _record_outbound_delivery(
                            tool,
                            target_id=bid,
                            payload_content=list(payload_content),
                            payload_narrative=b_payload.narrative,
                            delivered=False,
                            reason=dock_reason,
                        )
                        results.append(row)
                continue

            # Normal single-receiver path.
            payload = DockingProtocol(
                sender_id=self.id,
                receiver_id=raw_receiver,
                element_type=tool.get("element_type", element_type or self.element_type),
                content=payload_content,
                narrative=tool.get("narrative", narrative or self.narrative),
            )

            allowed, reason = check_if_allowed(payload)
            if not allowed:
                tools_rejected += 1
                print(
                    f"{_tag} dock_and_send: tool {tool_id} -> {raw_receiver} REJECT snapshot reason={reason}",
                    flush=True,
                )
                row = {
                        "tool_id": tool_id,
                        "action_key": tool.get("action_key"),
                        "allowed": False,
                        "reason": reason,
                        "payload": asdict(payload),
                        "docking_result": None,
                    }
                row["memory_delivery"] = _record_outbound_delivery(
                    tool,
                    target_id=raw_receiver,
                    payload_content=list(payload_content),
                    payload_narrative=payload.narrative,
                    delivered=False,
                    reason=reason,
                )
                results.append(row)
                continue

            self.docking_procedure.append(payload)
            print(
                f"{_tag} dock_and_send: tool {tool_id} -> {raw_receiver} docking (content_size={len(payload_content)})",
                flush=True,
            )
            docking_result = Docking_procedure(
                payload=payload,
                latest_elements_from_ABM=latest_elements_from_ABM,
            )
            docking_success = bool(
                isinstance(docking_result, dict) and docking_result.get("success")
            )
            if docking_success:
                tools_allowed += 1
                print(
                    f"{_tag} dock_and_send: tool {tool_id} -> {raw_receiver} OK",
                    flush=True,
                )
                row = {
                        "tool_id": tool_id,
                        "action_key": tool.get("action_key"),
                        "allowed": True,
                        "reason": "allowed",
                        "payload": asdict(payload),
                        "docking_result": docking_result,
                    }
                row["memory_delivery"] = _record_outbound_delivery(
                    tool,
                    target_id=raw_receiver,
                    payload_content=list(payload_content),
                    payload_narrative=payload.narrative,
                    delivered=True,
                    reason="allowed",
                )
                results.append(row)
            else:
                tools_rejected += 1
                dock_reason = (
                    docking_result.get("reason")
                    if isinstance(docking_result, dict)
                    else "docking_failed"
                ) or "docking_failed"
                print(
                    f"{_tag} dock_and_send: tool {tool_id} -> {raw_receiver} REJECT reason={dock_reason}",
                    flush=True,
                )
                row = {
                        "tool_id": tool_id,
                        "action_key": tool.get("action_key"),
                        "allowed": False,
                        "reason": dock_reason,
                        "payload": asdict(payload),
                        "docking_result": docking_result,
                    }
                row["memory_delivery"] = _record_outbound_delivery(
                    tool,
                    target_id=raw_receiver,
                    payload_content=list(payload_content),
                    payload_narrative=payload.narrative,
                    delivered=False,
                    reason=dock_reason,
                )
                results.append(row)

        print(
            f"{_tag} dock_and_send: summary tools_total={len(results)}"
            f" allowed={tools_allowed} rejected={tools_rejected} malformed_output={malformed_output}",
            flush=True,
        )
        for row in results:
            if isinstance(row, dict) and row.get("action_key") is None:
                row.pop("action_key", None)
        result_payload = {
            "tools_total": len(results),
            "tools_allowed": tools_allowed,
            "tools_rejected": tools_rejected,
            "malformed_output": malformed_output,
            "results": results,
            "lifecycle_requests": lifecycle_requests,
            "lifecycle_control": {
                "requested": len(lifecycle_requests),
                "applied": 0,
                "rejected": len(lifecycle_control_rejections),
                "rejections": lifecycle_control_rejections,
            },
        }
        if generation_pipeline is not None:
            result_payload["generation_pipeline"] = generation_pipeline
        if _reflection_result:
            result_payload.update(
                self._agentic_copy(
                    _reflection_result,
                    label="reflection result",
                )
            )
        return result_payload

    def dock_and_send(
        self,
        receiver_id: int | str | None = None,
        content: list[Any] | Any | None = None,
        narrative: str = "",
        element_type: str | None = None,
    ) -> dict[str, Any]:
        """Run generation and live docking, then clear transient provenance."""
        reflection_result: dict[str, Any] = {}
        try:
            try:
                return self._dock_and_send_impl(
                    receiver_id=receiver_id,
                    content=content,
                    narrative=narrative,
                    element_type=element_type,
                    _reflection_result=reflection_result,
                )
            except Exception as exc:
                failure = {
                    "tools_total": 1,
                    "tools_allowed": 0,
                    "tools_rejected": 1,
                    "malformed_output": False,
                    "results": [
                        {
                            "tool_id": None,
                            "allowed": False,
                            "reason": "post_narration_dispatch_failed",
                            "payload": None,
                            "docking_result": None,
                            "pipeline_error": {
                                "stage": "dispatch",
                                "message": self._agentic_error(exc),
                            },
                        }
                    ],
                    "lifecycle_requests": self._agentic_copy(
                        self._pending_lifecycle_requests,
                        label="pending lifecycle requests",
                    ),
                    "lifecycle_control": {
                        "requested": len(self._pending_lifecycle_requests),
                        "applied": 0,
                        "rejected": 0,
                        "rejections": [],
                    },
                }
                if self.generation_pipeline is not None:
                    failure["generation_pipeline"] = self._agentic_copy(
                        self.generation_pipeline,
                        label="generation pipeline",
                    )
                failure.update(
                    self._agentic_copy(
                        reflection_result,
                        label="reflection result",
                    )
                )
                return failure
        finally:
            self._tool_provenance_queue = []
            self._active_decision_context_id = None
            self._pending_lifecycle_requests = []



docking_result: list[tuple[Any, bool]] = []
