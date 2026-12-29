"""Canonical decision-plan-build runtime for simulation Generators."""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any, Callable

from simulation_engine.shared.json_repair import repair_json_object
from simulation_engine.shared.response_repair import RepairPolicy, Shape, names
from simulation_engine.runtime import generator_behaviour_trace
from simulation_engine.runtime.prompt_snapshot_projection import (
    connected_element_ids,
    validate_network_prompt_snapshot,
)
from simulation_engine.sub_agents import generator_main_contract as gmc
from simulation_engine.sub_agents.generator_settings import (
    DEFAULT_GENERATOR_MAX_TOOL_TASKS,
    validate_generator_task_limit,
)
from simulation_engine.sub_agents.generator_tools import Generator_tool_box


GENERATOR_CONTEXT_SCHEMA_VERSION = "simulation_generator_activation_context.v3"
GENERATOR_MEMORY_SCHEMA_VERSION = "simulation_generator_activation_memory.v1"
GENERATOR_ABM_ACCESS_VALUES = ("all", "local", "none")
DEFAULT_RETRY_COUNT = 3
DEFAULT_RETRY_INITIAL_DELAY = 1.0
DEFAULT_RETRY_BACKOFF = 2.0
RECENT_TOOL_HISTORY_LIMIT = 6
_TOOL_KEYS = {
    "receiver_id",
    "content",
    "action_key",
    "element_type",
    "narrative",
}
_DECISION_REPAIR_POLICY = RepairPolicy("generator_decision", Shape(
    names({"decision"}),
    objects={"decision": Shape(names({"status", "objective", "reason"}))},
))
_TOOL_REPAIR_POLICY = RepairPolicy("generator_tool_builder", Shape(
    names({"tool"}),
    objects={"tool": Shape(names(_TOOL_KEYS))},
))


def _tool_plan_repair_policy(tracking_channels: tuple[str, ...]) -> RepairPolicy:
    tracking_fields = {
        field_name
        for channel, field_name in (("trend", "trend_values"), ("snapshot", "snapshot"))
        if channel in tracking_channels
    }
    plan = Shape(
        names({"tasks", "tracking_update"} if tracking_channels else {"tasks"}),
        objects={"tracking_update": Shape(names(tracking_fields))},
        lists={"tasks": Shape(names({"tool_task_id", "receiver_id", "instruction"}))},
    )
    return RepairPolicy("generator_tool_planning", Shape(
        names({"tool_plan"}), objects={"tool_plan": plan}
    ))


class GeneratorStageError(RuntimeError):
    """Raised when one locked Generator stage exhausts its retries."""


class GeneratorValidationError(ValueError):
    """Raised when a Generator stage response violates its contract."""


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _to_jsonable(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, set):
        return [_to_jsonable(item) for item in sorted(value, key=str)]
    if hasattr(value, "__dataclass_fields__"):
        return _to_jsonable(asdict(value))
    return value


def _json_copy(value: Any, *, label: str) -> Any:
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


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _safe_error(error: Any) -> str:
    text = _clean_text(error) or type(error).__name__
    text = re.sub(
        r"(?i)\b(api[_-]?key|authorization|bearer|credential|password|"
        r"private[_-]?key|secret|[a-z_]*token)\b\s*[:=]?\s*"
        r"[\"']?[^\"'\s,;}]+",
        r"\1=[REDACTED]",
        text,
    )
    return text[:2000]


def _normalize_receiver_id(
    value: Any,
    *,
    label: str,
) -> str | int | float:
    if value is None or isinstance(value, bool):
        raise GeneratorValidationError(
            f"{label} must be a non-empty string or finite number"
        )
    if isinstance(value, str):
        normalized = value.strip()
        if not normalized:
            raise GeneratorValidationError(
                f"{label} must be a non-empty string or finite number"
            )
        return normalized
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise GeneratorValidationError(
        f"{label} must be a non-empty string or finite number"
    )


def _receiver_key(value: Any) -> tuple[str, str]:
    return (
        type(value).__name__,
        json.dumps(value, ensure_ascii=False, allow_nan=False),
    )


def normalize_generator_abm_access(value: Any) -> str:
    """Normalize current and legacy Generator ABM access values."""
    if isinstance(value, Mapping):
        value = value.get("scope")
    normalized = str(value or "").strip().lower()
    return {
        "all": "all",
        "full": "all",
        "abm": "all",
        "local": "local",
        "personal": "local",
        "dynamic_subgrid": "local",
        "sender_local": "local",
        "none": "none",
    }.get(normalized, "none")


class Generator:
    """A persistent Generator whose working stream lasts for one activation."""

    # Pipeline stages map to configurable LLM roles: the decision stage uses
    # the planner model, tool_planning uses the responder model, and every
    # tool_builder:{n} call uses the tool model. Stage names carry a
    # ":{plan_index}" suffix for tool_builder, stripped during lookup.
    STAGE_LLM_ROLES = {
        "decision": "planner",
        "tool_planning": "responder",
        "tool_builder": "tool",
    }

    def __init__(
        self,
        id: int | str,
        narrative: str = "",
        element_active: bool = True,
        network: Any = None,
        llm: Any = None,
        ABM_snapshot: Any = None,
        contract: Any = None,
        abm_snapshot_access: str = "none",
        max_tool_tasks: int = DEFAULT_GENERATOR_MAX_TOOL_TASKS,
    ):
        self.id = id
        self.element_type = "Generator"
        self.narrative = narrative
        self.element_active = element_active
        self.network = network
        self.llm = llm
        self.stage_llms: dict[str, Any] = {}
        self.ABM_snapshot = ABM_snapshot
        self.ABM_snapshot_temporal: dict[str, int | None] = {
            "decision_point": None,
            "tick": None,
        }
        self.contract = contract
        self.abm_snapshot_access = normalize_generator_abm_access(
            abm_snapshot_access
        )
        self.max_tool_tasks = validate_generator_task_limit(
            max_tool_tasks, generator_id=id
        )
        self._abm_snapshot_resolver: Callable[[Any, str, Any], Any] | None = None

        self.prompt_static = ""
        self.system_message = gmc.decision_contract()["system_message"].strip()
        self.pdf_uploads: list[dict[str, Any]] = []

        self.tool_id = 0
        self.tools_detected: list[dict[str, Any]] = []
        self.decomposed_tools: dict[int, dict[str, Any]] = {}

        self.internal_memory_stream: dict[str, Any] = {}
        self._activation_running = False
        self._activation_counter = 0
        self._activation_rejections: list[dict[str, Any]] = []
        self.local_repairs: list[dict[str, Any]] = []
        self._inbox_lock = threading.RLock()
        self._pending_inbound: list[dict[str, Any]] = []
        # Detached compatibility view; never used as an authoritative input.
        self._pending_memory_mirror: list[dict[str, Any]] = []
        self._active_inbound: list[dict[str, Any]] = []
        self._inbound_sequence = 0
        self.tracking_directives: dict[str, str] = {}
        self.tracking_tool_box: Generator_tool_box | None = None

        self.json_task: dict[str, Any] = {
            "generator_id": self.id,
            "element_type": self.element_type,
            "narrative": self.narrative,
            "system_message": self.system_message,
            "prompt_static": self.prompt_static,
            "task": "",
            "ABM_snapshot": self.ABM_snapshot,
            "abm_snapshot_access": self.abm_snapshot_access,
            "network_snapshot": self.network,
            "pdf_uploads": [],
            "contract": self.contract,
            "element_active": self.element_active,
            "memory": self._pending_memory_mirror,
        }

        if self.contract is not None:
            self.read_contract()

    def configure_abm_snapshot_access(
        self,
        mode: Any,
        resolver: Callable[[Any, str, Any], Any] | None = None,
    ) -> dict[str, Any]:
        """Configure Generator ABM access and its activation-time resolver."""
        if resolver is not None and not callable(resolver):
            raise TypeError("Generator ABM snapshot resolver must be callable")
        self.abm_snapshot_access = normalize_generator_abm_access(mode)
        self._abm_snapshot_resolver = resolver
        self.json_task["abm_snapshot_access"] = self.abm_snapshot_access
        return {"abm_snapshot_access": self.abm_snapshot_access}

    def configure_generator_runtime(
        self,
        *,
        stage_llms: dict[str, Any],
    ) -> dict[str, Any]:
        """Assign one LLM callable to each internal Generator stage role."""
        for role, llm_callable in dict(stage_llms or {}).items():
            if not callable(llm_callable):
                raise TypeError(
                    f"Generator stage LLM for {role!r} must be callable"
                )
        self.stage_llms = dict(stage_llms or {})
        # Backward compatibility: subsystems that still inspect self.llm see
        # the planner/decision-stage callable.
        if "planner" in self.stage_llms:
            self.llm = self.stage_llms["planner"]
        return {"stage_llms": sorted(self.stage_llms)}

    def _stage_llm(self, stage: str) -> Any:
        """Resolve the LLM callable for one pipeline stage.

        Falls back to ``self.llm`` when no per-stage registry is configured,
        preserving the single-callable injection path.
        """
        role = self.STAGE_LLM_ROLES.get(str(stage).split(":", 1)[0])
        if role is not None and role in self.stage_llms:
            return self.stage_llms[role]
        return self.llm

    def _resolve_inbound_source(self, payload: Mapping[str, Any]) -> dict[str, str]:
        """Resolve one docking payload's sender kind and source label."""
        sender_id = payload.get("sender_id")
        sender_obj = None
        registry = getattr(self, "latest_elements_from_ABM", None)
        if isinstance(registry, Mapping) and sender_id is not None:
            try:
                sender_obj = registry.get(sender_id)
            except TypeError:
                sender_obj = None

        element_type = ""
        agent_type = ""
        if sender_obj is not None:
            element_type = str(
                getattr(sender_obj, "element_type", "") or ""
            ).strip()
            agent_type = str(getattr(sender_obj, "agent_type", "") or "").strip()
        else:
            # Registry miss: accept the explicit sender metadata carried by
            # the docking payload. The payload's own element_type describes
            # the tool or payload, never the sender's identity.
            element_type = str(payload.get("sender_element_type") or "").strip()
            agent_type = str(payload.get("sender_agent_type") or "").strip()

        kind = element_type.lower()
        if kind == "agent":
            return {"sender_kind": "agent", "source_label": agent_type or "unknown"}
        if kind == "generator":
            return {"sender_kind": "generator", "source_label": element_type}
        if agent_type:
            return {"sender_kind": "agent", "source_label": agent_type}
        if element_type:
            return {"sender_kind": "element", "source_label": element_type}
        return {"sender_kind": "element", "source_label": "unknown"}

    def _normalize_inbound_record(
        self,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Validate and detach the entire record before any inbox mutation."""
        landed_content = payload.get("content", [])
        if landed_content is None:
            landed_content = []
        if not isinstance(landed_content, list):
            landed_content = [landed_content]
        source = self._resolve_inbound_source(payload)
        return _json_copy(
            {
                "sequence": None,
                "sender_id": payload.get("sender_id"),
                "sender_kind": source["sender_kind"],
                "source_label": source["source_label"],
                "docking_narrative": str(payload.get("narrative", "") or ""),
                "content": landed_content,
            },
            label="Generator inbound record",
        )

    def pending_inbound_snapshot(self) -> list[dict[str, Any]]:
        """Copy authoritative pending messages, excluding any claimed batch."""
        with self._inbox_lock:
            return _json_copy(
                self._pending_inbound,
                label="Generator pending inbound inbox",
            )

    def _pending_or_active_inbound_snapshot(self) -> list[dict[str, Any]]:
        """Return the claimed batch during an activation, else the pending batch."""
        with self._inbox_lock:
            records = (
                self._active_inbound
                if self._activation_running
                else self._pending_inbound
            )
            return _json_copy(records, label="Generator inbound records")

    @staticmethod
    def _project_inbound_memory(records: Any) -> list[str]:
        """Render each internal inbound record as one compact attributed sentence."""
        sentences: list[str] = []
        if not isinstance(records, list):
            return sentences
        for record in records:
            if not isinstance(record, Mapping):
                continue
            source_label = str(record.get("source_label") or "unknown")
            sender_kind = str(record.get("sender_kind") or "element")
            sender_id = record.get("sender_id")
            sentence = (
                f'You received a message from "{source_label}" '
                f"({sender_kind} id: {sender_id})."
            )
            narrative = str(record.get("docking_narrative") or "")
            if narrative:
                sentence += (
                    f" Narrative: {json.dumps(narrative, ensure_ascii=False)}."
                )
            content = record.get("content")
            rendered_value: Any = []
            if isinstance(content, list):
                rendered_value = content[0] if len(content) == 1 else content
            rendered = json.dumps(
                rendered_value,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            )
            sentence += f" Content: {rendered}."
            sentences.append(sentence)
        return sentences

    def _unique_active_senders(self) -> list[dict[str, Any]]:
        """Deduplicate claimed inbound senders by typed identity, keeping order."""
        senders: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for record in self._pending_or_active_inbound_snapshot():
            sender_id = record.get("sender_id")
            try:
                key = _receiver_key(sender_id)
            except (TypeError, ValueError):
                key = (type(sender_id).__name__, repr(sender_id))
            if key in seen:
                continue
            seen.add(key)
            senders.append(
                {
                    "sender_id": sender_id,
                    "sender_kind": str(record.get("sender_kind") or "element"),
                }
            )
        return senders

    def _resolve_activation_abm_snapshot(self) -> Any:
        """Resolve fresh ABM context for the current activation, failing closed."""
        mode = normalize_generator_abm_access(self.abm_snapshot_access)

        # Clear first so a failed or unavailable resolution can never reuse stale
        # context from a previous sender or activation.
        self.update_ABM_snapshot_to_json_task(None)
        if mode == "local":
            return self._resolve_sender_local_abm_snapshots(mode)

        status = "unavailable"
        reason = "access_none" if mode == "none" else "resolver_unavailable"

        if mode != "none" and self.element_active and callable(
            self._abm_snapshot_resolver
        ):
            try:
                snapshot = self._abm_snapshot_resolver(self.id, mode, None)
            except Exception as exc:
                snapshot = None
                reason = f"resolver_error:{_safe_error(exc)}"
            if snapshot is not None:
                snapshot = _json_copy(
                    snapshot,
                    label="Generator activation ABM snapshot",
                )
                self.update_ABM_snapshot_to_json_task(snapshot)
                status = "resolved"
                reason = "resolved"
            elif not reason.startswith("resolver_error:"):
                reason = "snapshot_unavailable"
        elif mode != "none" and not self.element_active:
            reason = "generator_inactive"

        if self._activation_running:
            self.internal_memory_stream["context_resolution"] = {
                "abm_access": mode,
                "sender_id": None,
                "status": status,
                "reason": reason,
            }
        return self.ABM_snapshot

    def _resolve_sender_local_abm_snapshots(self, mode: str) -> Any:
        """Resolve one current Agent-local snapshot per unique claimed sender.

        A nonempty claimed batch always produces the sender-local wrapper: a
        missing resolver or inactive Generator yields one ``snapshot: null``
        row per unique typed sender instead of dropping the batch.
        """
        senders = self._unique_active_senders()
        if not senders:
            if self._activation_running:
                self.internal_memory_stream["context_resolution"] = {
                    "abm_access": mode,
                    "senders": [],
                    "status": "unavailable",
                    "reason": "sender_local_unavailable",
                }
            return None

        batch_blocked_reason = None
        if not self.element_active:
            batch_blocked_reason = "generator_inactive"
        elif not callable(self._abm_snapshot_resolver):
            batch_blocked_reason = "resolver_unavailable"

        sender_rows: list[dict[str, Any]] = []
        resolution_rows: list[dict[str, Any]] = []
        for sender in senders:
            sender_id = sender["sender_id"]
            snapshot = None
            status = "unavailable"
            reason = batch_blocked_reason or "sender_local_unavailable"
            if batch_blocked_reason is None:
                try:
                    snapshot = self._abm_snapshot_resolver(
                        self.id, "local", sender_id
                    )
                except Exception as exc:
                    status = "resolver_error"
                    reason = f"resolver_error:{_safe_error(exc)}"
                else:
                    if snapshot is not None:
                        snapshot = _json_copy(
                            snapshot,
                            label="Generator activation ABM snapshot",
                        )
                        status = "resolved"
                        reason = "resolved"
            sender_rows.append(
                {
                    "sender_id": sender_id,
                    "sender_kind": sender["sender_kind"],
                    "snapshot": snapshot,
                }
            )
            resolution_rows.append(
                {"sender_id": sender_id, "status": status, "reason": reason}
            )

        wrapper = _json_copy(
            {
                "access_scope": "sender_local_batch",
                "sender_snapshots": sender_rows,
            },
            label="Generator sender-local ABM snapshot",
        )
        self.update_ABM_snapshot_to_json_task(wrapper)
        if self._activation_running:
            all_resolved = all(
                row["status"] == "resolved" for row in resolution_rows
            )
            aggregate_reason = (
                "resolved"
                if all_resolved
                else (batch_blocked_reason or "sender_local_unavailable")
            )
            self.internal_memory_stream["context_resolution"] = {
                "abm_access": mode,
                "senders": resolution_rows,
                "status": "resolved" if all_resolved else "unavailable",
                "reason": aggregate_reason,
            }
        return self.ABM_snapshot

    def _prepare_activation_context(
        self,
        prompt_input: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Refresh protected context and freeze one Generator activation."""
        self._resolve_activation_abm_snapshot()
        if prompt_input is None:
            return self.build_task_from_json_task()
        context = _json_copy(
            dict(prompt_input),
            label="Generator activation context",
        )
        # Protected runtime fields: a caller-supplied context can never bypass
        # the claimed inbox or refreshed snapshots.
        context["schema_version"] = GENERATOR_CONTEXT_SCHEMA_VERSION
        context.pop("decision_point", None)
        context.pop("tick", None)
        context.update(self._execution_time_context())
        context["inbound_memory"] = self._project_inbound_memory(
            self._pending_or_active_inbound_snapshot()
        )
        context["ABM_snapshot"] = _json_copy(
            self.json_task.get("ABM_snapshot"),
            label="Generator activation ABM snapshot",
        )
        context["network_snapshot"] = _json_copy(
            self.json_task.get("network_snapshot"),
            label="Generator activation network snapshot",
        )
        self._sync_tracking_to_json_task()
        if "tracking" in self.json_task:
            context["tracking"] = _json_copy(
                self.json_task["tracking"],
                label="Generator activation tracking state",
            )
        else:
            context.pop("tracking", None)
        return context

    @staticmethod
    def _tracking_directives_from_mapping(payload: Any) -> dict[str, str]:
        if not isinstance(payload, Mapping):
            return {}

        tracking = payload.get("tracking")
        directives: dict[str, str] = {}
        if isinstance(tracking, Mapping):
            for channel in ("trend", "snapshot"):
                channel_config = tracking.get(channel)
                if not isinstance(channel_config, Mapping):
                    continue
                if channel_config.get("enabled") is not True:
                    continue
                directive = str(channel_config.get("directive", "")).strip()
                if directive:
                    directives[channel] = directive
            return directives

        runtime_directives = payload.get("tracking_directives")
        if isinstance(runtime_directives, Mapping):
            for channel in ("trend", "snapshot"):
                directive = runtime_directives.get(channel)
                if isinstance(directive, str) and directive.strip():
                    directives[channel] = directive.strip()
        return directives

    @staticmethod
    def _tracking_directives_from_markdown(text: str) -> dict[str, str]:
        tracking_match = re.search(
            r"(?ims)^#\s*tracking\s*:?\s*(.*?)\s*(?=^#\s*(?:prompt|task|profile)\b|\Z)",
            text,
        )
        if tracking_match is None:
            return {}

        tracking_text = tracking_match.group(1)
        directives: dict[str, str] = {}
        for channel, heading in (
            ("trend", "trend tracking"),
            ("snapshot", "snapshot tracking"),
        ):
            directive_match = re.search(
                rf"(?ims)^##\s*{re.escape(heading)}\s*:?\s*(.*?)\s*"
                r"(?=^##\s*(?:trend tracking|snapshot tracking)\b|\Z)",
                tracking_text,
            )
            if directive_match is None:
                continue
            directive = directive_match.group(1).strip()
            if directive:
                directives[channel] = directive
        return directives

    @staticmethod
    def _parse_contract_payload(payload: Any) -> dict[str, Any]:
        if hasattr(payload, "getvalue"):
            payload = payload.getvalue()
        elif hasattr(payload, "read"):
            payload = payload.read()
        if isinstance(payload, bytes):
            payload = payload.decode("utf-8", errors="ignore")

        if isinstance(payload, Mapping):
            prompt = str(payload.get("prompt", "")).strip()
            legacy_profile = str(payload.get("profile", "")).strip()
            if legacy_profile:
                prompt = (
                    "## Behaviour and Domain Context\n"
                    f"{legacy_profile}\n\n"
                    f"{prompt}"
                ).strip()
            parsed: dict[str, Any] = {
                "prompt": prompt,
                "task": str(payload.get("task", "")).strip(),
            }
            tracking_directives = Generator._tracking_directives_from_mapping(
                payload
            )
            if tracking_directives:
                parsed["tracking_directives"] = tracking_directives
            return parsed

        text = str(payload).strip()
        prompt_match = re.search(
            r"(?is)#+\s*prompt\s*:?\s*(.*?)\s*(?=#+\s*(?:task|profile|tracking)\b|$)",
            text,
        )
        task_match = re.search(
            r"(?is)#+\s*task\s*:?\s*(.*?)\s*(?=#+\s*(?:prompt|profile|tracking)\b|$)",
            text,
        )
        profile_match = re.search(
            r"(?is)#+\s*profile\s*:?\s*(.*?)\s*(?=#+\s*(?:prompt|task|tracking)\b|$)",
            text,
        )
        prompt = prompt_match.group(1).strip() if prompt_match else text
        legacy_profile = (
            profile_match.group(1).strip() if profile_match else ""
        )
        if legacy_profile:
            prompt = (
                "## Behaviour and Domain Context\n"
                f"{legacy_profile}\n\n"
                f"{prompt}"
            ).strip()
        parsed = {
            "prompt": prompt,
            "task": task_match.group(1).strip() if task_match else "",
        }
        tracking_directives = Generator._tracking_directives_from_markdown(text)
        if tracking_directives:
            parsed["tracking_directives"] = tracking_directives
        return parsed

    def _tracking_content(self) -> dict[str, Any]:
        if self.tracking_tool_box is None:
            return {}

        content: dict[str, Any] = {}
        if "trend" in self.tracking_directives:
            content["trend"] = {
                "directive": self.tracking_directives["trend"],
                "content": self.tracking_tool_box.trend_track("get"),
            }
        if "snapshot" in self.tracking_directives:
            content["snapshot"] = {
                "directive": self.tracking_directives["snapshot"],
                "content": self.tracking_tool_box.snapshot("get"),
            }
        return content

    def _sync_tracking_to_json_task(self) -> None:
        tracking = self._tracking_content()
        if tracking:
            self.json_task["tracking"] = _json_copy(
                tracking,
                label="Generator tracking state",
            )
        else:
            self.json_task.pop("tracking", None)

    def _configure_tracking(self, directives: Any) -> None:
        normalized: dict[str, str] = {}
        if isinstance(directives, Mapping):
            for channel in ("trend", "snapshot"):
                directive = directives.get(channel)
                if isinstance(directive, str) and directive.strip():
                    normalized[channel] = directive.strip()

        self.tracking_directives = normalized
        if normalized:
            if self.tracking_tool_box is None:
                self.tracking_tool_box = Generator_tool_box()
        else:
            self.tracking_tool_box = None
        self._sync_tracking_to_json_task()

    def read_contract(self, contract: Any | None = None) -> dict[str, Any]:
        if contract is not None:
            self.contract = contract
            self.json_task["contract"] = contract
        if self.contract is None:
            raise ValueError("Contract is required.")

        parsed = self._parse_contract_payload(self.contract)
        self.prompt_static = parsed["prompt"]
        self.json_task["prompt_static"] = self.prompt_static
        self.json_task["task"] = parsed["task"]
        self._configure_tracking(parsed.get("tracking_directives", {}))
        result: dict[str, Any] = {
            "prompt": self.prompt_static,
            "task": parsed["task"],
        }
        if self.tracking_directives:
            result["tracking_directives"] = dict(self.tracking_directives)
        return result

    def build_task_from_json_task(self) -> dict[str, Any]:
        """Freeze the current externally supplied context for one activation."""
        self._sync_tracking_to_json_task()
        jt = self.json_task
        context = {
            "schema_version": GENERATOR_CONTEXT_SCHEMA_VERSION,
            "generator_id": jt.get("generator_id"),
            "element_type": jt.get("element_type"),
            "narrative": jt.get("narrative", ""),
            "authored_prompt": jt.get("prompt_static", ""),
            "task": jt.get("task", ""),
            "inbound_memory": self._project_inbound_memory(
                self._pending_or_active_inbound_snapshot()
            ),
            "ABM_snapshot": jt.get("ABM_snapshot"),
            "network_snapshot": jt.get("network_snapshot"),
            "pdf_uploads": jt.get("pdf_uploads", []),
            **self._execution_time_context(),
        }
        if "tracking" in jt:
            context["tracking"] = jt["tracking"]
        return _json_copy(context, label="Generator activation context")

    @staticmethod
    def _validate_execution_time(
        context: Mapping[str, Any],
        *,
        allow_unavailable: bool = False,
    ) -> None:
        decision_point = context.get("current_decision_point")
        tick = context.get("current_tick")
        if allow_unavailable and decision_point is None and tick is None:
            return
        if (
            not isinstance(decision_point, int)
            or isinstance(decision_point, bool)
            or decision_point < 1
            or not isinstance(tick, int)
            or isinstance(tick, bool)
            or tick < 0
        ):
            raise GeneratorValidationError(
                "Generator current_decision_point must be an integer >= 1 and "
                "current_tick must be an integer >= 0; both are required for activation"
            )

    def _execution_time_context(self) -> dict[str, int | None]:
        """Copy the processor clock; pre-run inspection may have no clock yet."""
        temporal = self.ABM_snapshot_temporal
        context = {
            "current_decision_point": (
                temporal.get("decision_point") if isinstance(temporal, Mapping) else None
            ),
            "current_tick": (
                temporal.get("tick") if isinstance(temporal, Mapping) else None
            ),
        }
        self._validate_execution_time(context, allow_unavailable=True)
        return context

    @staticmethod
    def _model_activation_context(context: Mapping[str, Any]) -> dict[str, Any]:
        """Project the validated backend context without its internal marker."""
        projected = _json_copy(dict(context), label="Generator model activation context")
        projected.pop("schema_version", None)
        return projected

    def describe_llm_budget(
        self,
        request_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        context = self.build_task_from_json_task()
        payload = self._build_contract_payload(
            gmc.decision_contract(tuple(self.tracking_directives)),
            self._model_activation_context(context),
        )
        max_tokens = None
        if isinstance(request_kwargs, dict):
            raw_max_tokens = request_kwargs.get("max_tokens")
            if (
                isinstance(raw_max_tokens, int)
                and not isinstance(raw_max_tokens, bool)
                and raw_max_tokens > 0
            ):
                max_tokens = raw_max_tokens

        prompt_tokens = _count_tokens(payload["prompt"])
        system_tokens = _count_tokens(payload["system_message"])
        return {
            "element_id": self.id,
            "element_type": self.element_type,
            "system_tokens": system_tokens,
            "prompt_tokens": prompt_tokens,
            "total_input_tokens": system_tokens + prompt_tokens,
            "max_tokens": max_tokens,
            "budget_formula": "input_tokens + output_tokens <= model_context_window",
            "allowed_input_formula": (
                f"input_tokens <= model_context_window - {max_tokens}"
                if max_tokens is not None
                else "input_tokens <= model_context_window - output_tokens"
            ),
            "memory_mode": "activation_scoped_inbound_batch_plus_ephemeral_working_stream",
            "memory_token_limit": None,
            "stage": "decision",
        }

    def update_pdf_to_json_task(
        self,
        pdf_name: str,
        pdf_bytes: bytes,
        pdf_text: str = "",
    ) -> dict[str, Any]:
        if not pdf_name.lower().endswith(".pdf"):
            raise ValueError("Only PDF files are supported.")
        self.pdf_uploads.append({"name": pdf_name, "bytes": pdf_bytes})
        pdf_entry = {
            "name": pdf_name,
            "size_bytes": len(pdf_bytes),
            "text": pdf_text,
        }
        self.json_task.setdefault("pdf_uploads", []).append(pdf_entry)
        self.json_task["pdf_context"] = "\n\n".join(
            item["text"]
            for item in self.json_task["pdf_uploads"]
            if item.get("text")
        )
        return pdf_entry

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
        routing_ids = (
            list(prompt_ids)
            if routing_receiver_ids is None
            else list(routing_receiver_ids)
        )
        if not lifecycle_disabled:
            prompt_keys = {(type(value).__name__, str(value)) for value in prompt_ids}
            routing_keys = {(type(value).__name__, str(value)) for value in routing_ids}
            if prompt_keys != routing_keys:
                raise ValueError(
                    "Network prompt visibility must match outgoing routing authorization"
                )
        self.network = _json_copy(
            {
                "connected_elements": (
                    []
                    if lifecycle_disabled
                    else prompt_snapshot["connected_elements"]
                )
            },
            label="Generator outgoing network snapshot",
        )
        self.json_task["network_snapshot"] = _json_copy(
            prompt_snapshot,
            label="Generator network prompt snapshot",
        )
        if isinstance(lifecycle_state, Mapping):
            self.json_task["lifecycle_state"] = dict(lifecycle_state)
        return {
            "network_snapshot": _json_copy(
                prompt_snapshot,
                label="Generator network snapshot result",
            ),
            "lifecycle_disabled": bool(lifecycle_disabled),
        }

    def update_ABM_snapshot_to_json_task(
        self,
        ABM_snapshot: Any,
    ) -> dict[str, Any]:
        self.ABM_snapshot = ABM_snapshot
        self.json_task["ABM_snapshot"] = ABM_snapshot
        return {"ABM_snapshot": ABM_snapshot}

    def update_element_active_to_json_task(
        self,
        element_active: bool,
    ) -> dict[str, Any]:
        if not isinstance(element_active, bool):
            raise TypeError("element_active must be bool")
        self.element_active = element_active
        self.json_task["element_active"] = element_active
        return {"element_active": element_active}

    def content_landing(self, docking_payload: Any) -> dict[str, Any]:
        """Append in O(new record size), independent of the pending backlog.

        Storage, the public compatibility mirror, and the returned receipt
        are detached before committing. Full inbox copies belong only at
        explicit snapshot or exceptional requeue boundaries.
        """
        if isinstance(docking_payload, Mapping):
            payload = dict(docking_payload)
        elif hasattr(docking_payload, "__dataclass_fields__"):
            payload = asdict(docking_payload)
        else:
            payload = {
                "sender_id": getattr(docking_payload, "sender_id", None),
                "receiver_id": getattr(docking_payload, "receiver_id", self.id),
                "element_type": getattr(docking_payload, "element_type", ""),
                "content_id": getattr(docking_payload, "content_id", None),
                "message_id": getattr(docking_payload, "message_id", None),
                "narrative": getattr(docking_payload, "narrative", ""),
                "content": getattr(docking_payload, "content", []),
            }

        record = self._normalize_inbound_record(payload)
        mirror_record = _json_copy(record, label="Generator inbound mirror record")
        returned_record = _json_copy(record, label="Generator landed inbound record")
        with self._inbox_lock:
            sequence = self._inbound_sequence + 1
            record["sequence"] = sequence
            mirror_record["sequence"] = sequence
            returned_record["sequence"] = sequence
            self._pending_inbound.append(record)
            self._pending_memory_mirror.append(mirror_record)
            self.json_task["memory"] = self._pending_memory_mirror
            self._inbound_sequence = sequence
        return returned_record

    def _claim_inbound_batch(self) -> None:
        """Atomically claim the pending inbox as the frozen activation batch."""
        with self._inbox_lock:
            if self._activation_running:
                raise RuntimeError("Generator activation is already running")
            self._activation_running = True
            self._activation_counter += 1
            self._active_inbound = self._pending_inbound
            self._pending_inbound = []
            self._pending_memory_mirror = []
            self.json_task["memory"] = self._pending_memory_mirror

    def _settle_activation(self, *, completed: bool) -> None:
        """Keep late arrivals on success; rebuild the mirror only on requeue."""
        with self._inbox_lock:
            if not completed:
                restored = (
                    self._active_inbound + self._pending_inbound
                )
                mirror = _json_copy(restored, label="Generator pending inbound inbox")
                self._pending_inbound = restored
                self._pending_memory_mirror = mirror
            self._active_inbound = []
            self.json_task["memory"] = self._pending_memory_mirror
            self._activation_running = False
        self.internal_memory_stream = {}
        self._activation_rejections = []

    def _begin_activation(self) -> None:
        self._claim_inbound_batch()
        self._activation_rejections = []
        self.local_repairs = []
        self.internal_memory_stream = {
            "schema_version": GENERATOR_MEMORY_SCHEMA_VERSION,
            "activation_id": self._activation_counter,
            "status": "running",
            "phase": "decision",
            "decision": None,
            "tool_plan": None,
            "builds": [],
            "docking": [],
            "stage_attempts": {},
            "context_resolution": None,
        }
        if self.tracking_directives:
            self.internal_memory_stream["tracking"] = {
                channel: {
                    "planned": False,
                    "updated": False,
                    "error": None,
                }
                for channel in self.tracking_directives
            }

    @staticmethod
    def _build_contract_payload(
        contract: Mapping[str, Any],
        context: Any,
    ) -> dict[str, str]:
        system_message = str(contract.get("system_message", "")).strip()
        prompt_template = str(contract.get("prompt", "")).strip()
        if not system_message or "{{task}}" not in prompt_template:
            raise ValueError(
                "Generator contract requires a system message and {{task}} placeholder"
            )
        context_json = json.dumps(
            _json_copy(context, label="Generator stage context"),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        return {
            "system_message": system_message,
            "prompt": prompt_template.replace("{{task}}", context_json),
        }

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
            raise GeneratorValidationError(
                "LLM response did not contain a repairable JSON object"
            )
        raise GeneratorValidationError(
            "LLM response must be a dictionary or JSON string"
        )

    def _call_stage(
        self,
        *,
        stage: str,
        contract: Mapping[str, str],
        context: Mapping[str, Any],
        validator: Callable[[Any], dict[str, Any]],
        repair_policy: RepairPolicy,
        capture: Any = None,
    ) -> dict[str, Any]:
        stage_llm = self._stage_llm(stage)
        if not callable(stage_llm):
            raise GeneratorStageError("llm must be callable")
        from simulation_engine.continuation.content_recovery import ContentStage
        recovery = ContentStage(stage_llm, 'generator_' + stage,
                                context.get('current_tool_task', {}).get('tool_task_id', stage),
                                self._build_contract_payload(contract, context))
        recovery.local_repairs = self.local_repairs
        attempts: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []           # metadata.rejected_attempts
        last_payload: dict[str, str] | None = None
        last_reply: Any = generator_behaviour_trace.NO_REPLY
        llm_role = self.STAGE_LLM_ROLES.get(str(stage).split(":", 1)[0]) or "default"
        last_error = recovery.previous_error
        for attempt in range(1, recovery.attempt_limit(DEFAULT_RETRY_COUNT) + 1):
            if attempt > 1:
                delay = DEFAULT_RETRY_INITIAL_DELAY * (
                    DEFAULT_RETRY_BACKOFF ** (attempt - 2)
                )
                if delay > 0:
                    time.sleep(delay)
            attempt_context = _json_copy(
                dict(context),
                label=f"{stage} context",
            )
            if last_error:
                attempt_context["previous_error"] = last_error
                attempt_context["retry_instruction"] = (
                    "Correct the validation error and return only the required JSON."
                )
            repair_start = len(self.local_repairs)
            payload = None
            raw_response: Any = generator_behaviour_trace.NO_REPLY
            try:
                payload = self._build_contract_payload(contract, attempt_context)
                raw_response = recovery.call(payload)
                try:
                    value = validator(self._repair_response(raw_response))
                except GeneratorValidationError as exc:
                    value = recovery.repair(
                        raw_response, exc, parse=self._repair_response,
                        validate=validator, policy=repair_policy)
                recovery.accept(value)
            except Exception as exc:
                recovery.reject(exc)
                last_error = _safe_error(exc)
                attempts.append(
                    {
                        "attempt": attempt,
                        "status": "error",
                        "error": last_error,
                    }
                )
                rejected.append({
                    "attempt": attempt,
                    "error": last_error,
                    "repair": (self.local_repairs[-1]
                               if len(self.local_repairs) > repair_start else None),
                })
                last_payload, last_reply = payload, raw_response
                continue
            attempts.append({"attempt": attempt, "status": "ok"})
            self.internal_memory_stream["stage_attempts"][stage] = attempts
            if capture is not None:
                capture.accepted_phase(
                    stage=stage, task=context.get("current_tool_task"), attempt=attempt,
                    payload=payload, reply=raw_response, accepted=value,
                    repair=(self.local_repairs[-1]
                            if len(self.local_repairs) > repair_start else None),
                    rejected_attempts=rejected, recovery=recovery, llm_role=llm_role,
                )
            return value
        self.internal_memory_stream["stage_attempts"][stage] = attempts
        if capture is not None:
            capture.failed_phase(
                stage=stage, task=context.get("current_tool_task"), payload=last_payload,
                reply=last_reply, rejected_attempts=rejected,
                error=last_error or "Content repairs exhausted",
                recovery=recovery, llm_role=llm_role,
            )
        recovery.exhaust(last_error or "Content repairs exhausted")
        from simulation_engine.continuation.provider import halt_content_exhausted
        halt_content_exhausted(stage_llm, stage, last_error or "Content repairs exhausted")
        raise GeneratorStageError(
            f"{stage} failed after {DEFAULT_RETRY_COUNT} attempts: {last_error}"
        )

    @staticmethod
    def _validate_decision(response: Any) -> dict[str, Any]:
        if not isinstance(response, Mapping) or set(response) != {"decision"}:
            raise GeneratorValidationError(
                "Decision response must contain exactly one 'decision' object"
            )
        decision = response.get("decision")
        if not isinstance(decision, Mapping):
            raise GeneratorValidationError("decision must be an object")
        if set(decision) != {"status", "objective", "reason"}:
            raise GeneratorValidationError(
                "decision requires exactly status, objective, and reason"
            )
        status = decision.get("status")
        reason = _clean_text(decision.get("reason"))
        if status not in {"action_required", "no_action"} or not reason:
            raise GeneratorValidationError(
                "decision status must be action_required|no_action with a reason"
            )
        objective = decision.get("objective")
        if status == "action_required":
            objective = _clean_text(objective)
            if not objective:
                raise GeneratorValidationError(
                    "action_required decision requires an objective"
                )
        elif objective is not None:
            raise GeneratorValidationError(
                "no_action decision requires objective to be null"
            )
        return {
            "status": status,
            "objective": objective,
            "reason": reason,
        }

    def _visible_receivers(self, network_snapshot: Any) -> list[Any]:
        if not isinstance(network_snapshot, Mapping):
            return []
        visible: list[Any] = []
        seen: set[tuple[str, str]] = set()
        try:
            candidates = connected_element_ids(network_snapshot)
        except Exception:
            return []
        for receiver_id in candidates:
            key = _receiver_key(receiver_id)
            if receiver_id == self.id or key in seen:
                continue
            seen.add(key)
            visible.append(receiver_id)
        return visible

    def _validate_tool_plan(
        self,
        response: Any,
        visible_receiver_ids: list[Any],
        *,
        decision_status: str = "action_required",
        tracking_channels: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        if not isinstance(response, Mapping) or set(response) != {"tool_plan"}:
            raise GeneratorValidationError(
                "Tool Planner response must contain exactly one 'tool_plan' object"
            )
        raw_plan = response.get("tool_plan")
        expected_plan_keys = {"tasks"}
        if tracking_channels:
            expected_plan_keys.add("tracking_update")
        if (
            not isinstance(raw_plan, Mapping)
            or set(raw_plan) != expected_plan_keys
        ):
            raise GeneratorValidationError(
                "tool_plan fields do not match the authorized planning schema"
            )
        raw_tasks = raw_plan.get("tasks")
        if not isinstance(raw_tasks, list):
            raise GeneratorValidationError("tool_plan.tasks must be a list")
        if decision_status == "no_action" and raw_tasks:
            raise GeneratorValidationError(
                "no_action tool_plan.tasks must be exactly empty"
            )
        if decision_status == "action_required" and not (
            1 <= len(raw_tasks) <= self.max_tool_tasks
        ):
            raise GeneratorValidationError(
                f"Generator {self.id!r} planned {len(raw_tasks)} tasks; "
                f"this activation allows 1 through {self.max_tool_tasks}"
            )
        if decision_status not in {"action_required", "no_action"}:
            raise GeneratorValidationError("Unsupported Generator decision status")

        visible_keys = {_receiver_key(item) for item in visible_receiver_ids}
        tasks: list[dict[str, Any]] = []
        for index, raw_task in enumerate(raw_tasks, start=1):
            expected_id = f"GT{index}"
            if not isinstance(raw_task, Mapping) or set(raw_task) != {
                "tool_task_id",
                "receiver_id",
                "instruction",
            }:
                raise GeneratorValidationError(
                    f"{expected_id} requires exactly tool_task_id, receiver_id, and instruction"
                )
            if raw_task.get("tool_task_id") != expected_id:
                raise GeneratorValidationError(
                    "Tool task IDs must be sequential GT1..GTn"
                )
            receiver_id = _normalize_receiver_id(
                raw_task.get("receiver_id"),
                label=f"{expected_id}.receiver_id",
            )
            if (
                receiver_id != "ALL"
                and _receiver_key(receiver_id) not in visible_keys
            ):
                raise GeneratorValidationError(
                    f"{expected_id}.receiver_id is not visible in the network snapshot"
                )
            instruction = _clean_text(raw_task.get("instruction"))
            if not instruction:
                raise GeneratorValidationError(
                    f"{expected_id}.instruction must be non-empty"
                )
            tasks.append(
                {
                    "tool_task_id": expected_id,
                    "receiver_id": receiver_id,
                    "instruction": instruction,
                }
            )

        plan: dict[str, Any] = {"tasks": tasks}
        if tracking_channels:
            raw_update = raw_plan.get("tracking_update")
            expected_tracking_keys = {
                field_name
                for channel, field_name in (
                    ("trend", "trend_values"),
                    ("snapshot", "snapshot"),
                )
                if channel in tracking_channels
            }
            if (
                not isinstance(raw_update, Mapping)
                or set(raw_update) != expected_tracking_keys
            ):
                raise GeneratorValidationError(
                    "tracking_update fields do not match authorized tracking access"
                )
            plan["tracking_update"] = {
                field_name: _json_copy(
                    raw_update.get(field_name),
                    label=f"tracking_update.{field_name}",
                )
                for field_name in expected_tracking_keys
            }
        return plan

    def _current_tracking_result(self) -> dict[str, Any]:
        if self.tracking_tool_box is None:
            return {}

        result: dict[str, Any] = {}
        if "trend" in self.tracking_directives:
            result["trend"] = {
                "updated": False,
                "content": self.tracking_tool_box.trend_track("get"),
                "error": None,
            }
        if "snapshot" in self.tracking_directives:
            result["snapshot"] = {
                "updated": False,
                "content": self.tracking_tool_box.snapshot("get"),
                "error": None,
            }
        return result

    def _tracking_for_trace(self) -> dict[str, Any] | None:
        if not self.tracking_directives:
            return None
        try:
            tracking = self._current_tracking_result()
            flags = self.internal_memory_stream.get("tracking") or {}
            for channel, flag in flags.items():
                if channel in tracking and isinstance(flag, Mapping):
                    tracking[channel]["updated"] = flag.get("updated")
                    tracking[channel]["error"] = flag.get("error")
            return generator_behaviour_trace.tracking_cell(tracking, self.tracking_tool_box)
        except Exception:
            return None

    def _tracking_failure_result(self, error: Any) -> dict[str, Any]:
        safe_error = _safe_error(error)
        result = self._current_tracking_result()
        for channel in result:
            result[channel]["error"] = safe_error
            tracking_memory = self.internal_memory_stream.get("tracking")
            if isinstance(tracking_memory, dict):
                tracking_memory[channel] = {
                    "planned": False,
                    "updated": False,
                    "error": safe_error,
                }
        return result

    def _apply_tracking_update(
        self,
        tracking_update: Mapping[str, Any],
        *,
        decision_point: int,
    ) -> dict[str, Any]:
        if self.tracking_tool_box is None or not self.tracking_directives:
            raise RuntimeError("Generator tracking is not configured")

        field_by_channel = {
            "trend": ("trend_track", "trend_values"),
            "snapshot": ("snap", "snapshot"),
        }
        results: dict[str, Any] = {}
        tracking_memory = self.internal_memory_stream.get("tracking")

        for channel in self.tracking_directives:
            internal_tool_type, field_name = field_by_channel[channel]
            if isinstance(tracking_memory, dict):
                tracking_memory[channel]["planned"] = True
            routed_json = self.tracking_tool_box.tool_to_route(
                internal_tool_type,
                "set",
                decision_point,
                tracking_update.get(field_name),
            )
            routed = json.loads(routed_json)
            tracking_data = routed.get("tracking_data")
            error = (
                str(tracking_data.get("error"))
                if isinstance(tracking_data, Mapping)
                and tracking_data.get("error")
                else None
            )
            content = (
                self.tracking_tool_box.trend_track("get")
                if channel == "trend"
                else self.tracking_tool_box.snapshot("get")
            )
            results[channel] = {
                "updated": error is None,
                "content": content,
                "error": error,
            }
            if isinstance(tracking_memory, dict):
                tracking_memory[channel] = {
                    "planned": True,
                    "updated": error is None,
                    "error": error,
                }

        self._sync_tracking_to_json_task()
        return results

    @staticmethod
    def _validate_tool(
        response: Any,
        expected_receiver: Any,
    ) -> dict[str, Any]:
        if not isinstance(response, Mapping) or set(response) != {"tool"}:
            raise GeneratorValidationError(
                "Tool Builder response must contain exactly one 'tool' object"
            )
        raw_tool = response.get("tool")
        if not isinstance(raw_tool, Mapping):
            raise GeneratorValidationError("tool must be an object")
        missing = {"receiver_id", "content"} - set(raw_tool)
        extras = set(raw_tool) - _TOOL_KEYS
        if missing:
            raise GeneratorValidationError(
                "tool is missing required fields: " + ", ".join(sorted(missing))
            )
        if extras:
            raise GeneratorValidationError(
                "tool contains unsupported fields: " + ", ".join(sorted(extras))
            )
        receiver_id = _normalize_receiver_id(
            raw_tool.get("receiver_id"),
            label="tool.receiver_id",
        )
        if (
            type(receiver_id) is not type(expected_receiver)
            or receiver_id != expected_receiver
        ):
            raise GeneratorValidationError(
                "tool.receiver_id must exactly match the planned receiver"
            )
        content = raw_tool.get("content")
        if not isinstance(content, list) or not content:
            raise GeneratorValidationError(
                "tool.content must be a non-empty list"
            )
        tool: dict[str, Any] = {
            "receiver_id": receiver_id,
            "content": _json_copy(content, label="tool.content"),
        }
        for optional_key in ("action_key", "element_type", "narrative"):
            if optional_key not in raw_tool:
                continue
            value = raw_tool.get(optional_key)
            if not isinstance(value, str) or not value.strip():
                raise GeneratorValidationError(
                    f"tool.{optional_key} must be a non-empty string"
                )
            tool[optional_key] = value.strip()
        return tool

    def _record_rejection(
        self,
        *,
        stage: str,
        error: Any,
        plan_index: int | None = None,
        tool_task_id: str | None = None,
    ) -> None:
        rejection: dict[str, Any] = {
            "reason": f"generator_stage_failed:{stage}",
            "stage": stage,
            "error": _safe_error(error),
        }
        if plan_index is not None:
            rejection["plan_index"] = plan_index
        if tool_task_id is not None:
            rejection["tool_task_id"] = tool_task_id
        self._activation_rejections.append(rejection)

    def _recent_built_tools(self) -> list[dict[str, Any]]:
        """Return the six latest successful builds from this activation."""
        builds = self.internal_memory_stream.get("builds", [])
        if not isinstance(builds, list):
            return []
        recent: list[dict[str, Any]] = []
        for build in builds:
            if not isinstance(build, Mapping) or build.get("status") != "built":
                continue
            tool = build.get("tool")
            if not isinstance(tool, Mapping):
                continue
            recent.append(
                {
                    "plan_index": build.get("plan_index"),
                    "tool_task_id": build.get("tool_task_id"),
                    "tool": _json_copy(
                        dict(tool),
                        label=f"{build.get('tool_task_id')} recent Generator tool",
                    ),
                }
            )
        return recent[-RECENT_TOOL_HISTORY_LIMIT:]

    def _generate_tools(
        self,
        context: Mapping[str, Any],
        capture: Any = None,
    ) -> dict[str, Any]:
        if not self._activation_running:
            raise RuntimeError("Generator activation has not been started")
        frozen = _json_copy(dict(context), label="Generator activation context")
        if frozen.get("schema_version") != GENERATOR_CONTEXT_SCHEMA_VERSION:
            raise ValueError(
                f"Generator context must use {GENERATOR_CONTEXT_SCHEMA_VERSION}"
            )
        self._validate_execution_time(frozen)
        model_context = self._model_activation_context(frozen)
        tracking_channels = tuple(self.tracking_directives)

        try:
            decision = self._call_stage(
                capture=capture,
                stage="decision",
                contract=gmc.decision_contract(tracking_channels),
                context={"activation_context": model_context},
                validator=self._validate_decision,
                repair_policy=_DECISION_REPAIR_POLICY,
            )
        except Exception as exc:
            self.internal_memory_stream["status"] = "failed"
            self._record_rejection(stage="decision", error=exc)
            output: dict[str, Any] = {"tools": []}
            if tracking_channels:
                output["tracking"] = self._tracking_failure_result(exc)
            return output

        self.internal_memory_stream["decision"] = _json_copy(
            decision,
            label="Generator decision",
        )
        if decision["status"] == "no_action" and not tracking_channels:
            self.internal_memory_stream["phase"] = "completed"
            self.internal_memory_stream["status"] = "completed"
            return {"tools": []}

        self.internal_memory_stream["phase"] = "tool_planning"
        visible_receiver_ids = self._visible_receivers(
            frozen.get("network_snapshot")
        )
        plan_context = {
            "activation_context": model_context,
            "decision": decision,
            "visible_receiver_ids": visible_receiver_ids,
            "memory_stream": self.internal_memory_stream,
            "max_tool_tasks": self.max_tool_tasks,
        }
        try:
            tool_plan = self._call_stage(
                capture=capture,
                stage="tool_planning",
                contract=gmc.tool_planning_contract(
                    decision_status=decision["status"],
                    tracking_channels=tracking_channels,
                ),
                context=plan_context,
                validator=lambda response: self._validate_tool_plan(
                    response,
                    visible_receiver_ids,
                    decision_status=decision["status"],
                    tracking_channels=tracking_channels,
                ),
                repair_policy=_tool_plan_repair_policy(tracking_channels),
            )
        except Exception as exc:
            output = {"tools": []}
            if tracking_channels:
                output["tracking"] = self._tracking_failure_result(exc)
            if decision["status"] == "action_required":
                self.internal_memory_stream["status"] = "failed"
                self._record_rejection(stage="tool_planning", error=exc)
            else:
                self.internal_memory_stream["phase"] = "completed"
                self.internal_memory_stream["status"] = "completed_with_errors"
            return output

        external_tool_plan = {"tasks": tool_plan["tasks"]}
        self.internal_memory_stream["tool_plan"] = _json_copy(
            external_tool_plan,
            label="Generator Tool Plan",
        )
        tracking_result = None
        if tracking_channels:
            self.internal_memory_stream["phase"] = "tracking"
            tracking_result = self._apply_tracking_update(
                tool_plan["tracking_update"],
                decision_point=frozen["current_decision_point"],
            )

        if decision["status"] == "no_action":
            has_tracking_error = any(
                channel_result.get("error")
                for channel_result in (tracking_result or {}).values()
            )
            self.internal_memory_stream["phase"] = "completed"
            self.internal_memory_stream["status"] = (
                "completed_with_errors"
                if has_tracking_error
                else "completed"
            )
            return {
                "tools": [],
                "tracking": tracking_result,
            }

        self.internal_memory_stream["phase"] = "tool_building"
        built_tools: list[dict[str, Any]] = []

        for plan_index, plan_item in enumerate(
            external_tool_plan["tasks"],
            start=1,
        ):
            stage_name = f"tool_builder:{plan_index}"
            build_context = {
                "activation_context": model_context,
                "decision": decision,
                "tool_plan": external_tool_plan,
                "current_tool_task_index": plan_index - 1,
                "current_tool_task": plan_item,
                "recent_tools": self._recent_built_tools(),
            }
            try:
                tool = self._call_stage(
                    capture=capture,
                    stage=stage_name,
                    contract=gmc.tool_builder_contract(),
                    context=build_context,
                    validator=lambda response, receiver=plan_item["receiver_id"]: (
                        self._validate_tool(response, receiver)
                    ),
                    repair_policy=_TOOL_REPAIR_POLICY,
                )
                built_tools.append(tool)
                self.internal_memory_stream["builds"].append(
                    {
                        "plan_index": plan_index,
                        "tool_task_id": plan_item["tool_task_id"],
                        "status": "built",
                        "tool": _json_copy(tool, label="built Generator tool"),
                    }
                )
            except Exception as exc:
                error = _safe_error(exc)
                self.internal_memory_stream["builds"].append(
                    {
                        "plan_index": plan_index,
                        "tool_task_id": plan_item["tool_task_id"],
                        "status": "failed",
                        "tool": None,
                        "error": error,
                    }
                )
                self._record_rejection(
                    stage="tool_builder",
                    error=exc,
                    plan_index=plan_index,
                    tool_task_id=plan_item["tool_task_id"],
                )

        self.internal_memory_stream["phase"] = "docking"
        output = {"tools": built_tools}
        if tracking_result is not None:
            output["tracking"] = tracking_result
        return output

    def tool_generator(
        self,
        prompt_input: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run generation without docking as a compatibility entry point."""
        completed = False
        self._begin_activation()
        try:
            context = self._prepare_activation_context(prompt_input)
            result = self._generate_tools(context)
            completed = True
            return result
        finally:
            self._settle_activation(completed=completed)

    def decompose_tool(self, tool_generator_output: Any) -> dict[str, Any]:
        self.tool_id = 0
        self.tools_detected = []
        self.decomposed_tools = {}
        malformed_output = False

        if isinstance(tool_generator_output, Mapping):
            if "tools" in tool_generator_output:
                raw_tools = tool_generator_output.get("tools")
                if isinstance(raw_tools, list):
                    tools = raw_tools
                else:
                    tools = []
                    malformed_output = True
            else:
                tools = [dict(tool_generator_output)]
        elif isinstance(tool_generator_output, list):
            tools = tool_generator_output
        elif tool_generator_output is None:
            tools = []
        else:
            tools = []
            malformed_output = True

        for tool in tools:
            if not isinstance(tool, Mapping):
                malformed_output = True
                continue
            normalized_tool = dict(tool)
            self.tools_detected.append(normalized_tool)
            self.tool_id += 1
            content = normalized_tool.get("content", [])
            if content is None:
                content = []
            if not isinstance(content, list):
                content = [content]
            decomposed_tool = {
                "sender_id": self.id,
                "sender_element_type": self.element_type,
                "receiver_id": normalized_tool.get("receiver_id", self.id),
                "element_type": normalized_tool.get("element_type", "tool"),
                "narrative": normalized_tool.get("narrative", self.narrative),
                "content": content,
            }
            action_key = normalized_tool.get("action_key")
            if action_key is not None:
                decomposed_tool["action_key"] = action_key
            self.decomposed_tools[self.tool_id] = decomposed_tool

        result = {
            "tools_detected_count": len(self.tools_detected),
            "decomposed_tools": dict(self.decomposed_tools),
            "sent_payloads": [],
            "malformed_output": malformed_output,
            "raw_output_type": type(tool_generator_output).__name__,
        }
        self.tool_id = 0
        self.tools_detected = []
        self.decomposed_tools = {}
        return result

    def _routing_allowed(self, receiver_id: Any) -> tuple[bool, str]:
        if _receiver_key(receiver_id) in {
            _receiver_key(item) for item in self._visible_receivers(self.network)
        }:
            return True, "allowed"
        if not isinstance(self.network, Mapping):
            return False, "invalid_network_snapshot"
        return False, "receiver_not_allowed_by_snapshot"

    def _dock_one(
        self,
        *,
        tool_id: int,
        tool: Mapping[str, Any],
        target_id: Any,
        payload_content: list[Any],
        narrative: str,
        element_type: str,
        reason_on_success: str,
    ) -> tuple[dict[str, Any], bool]:
        payload = DockingProtocol(
            sender_id=self.id,
            receiver_id=target_id,
            element_type=element_type,
            content=list(payload_content),
            narrative=narrative,
        )
        self.docking_procedure.append(payload)
        docking_result = Docking_procedure(
            payload=payload,
            latest_elements_from_ABM=getattr(
                self,
                "latest_elements_from_ABM",
                {},
            ),
        )
        success = bool(
            isinstance(docking_result, Mapping)
            and docking_result.get("success")
        )
        reason = (
            reason_on_success
            if success
            else (
                docking_result.get("reason")
                if isinstance(docking_result, Mapping)
                else "docking_failed"
            )
            or "docking_failed"
        )
        row = {
            "tool_id": tool_id,
            "action_key": tool.get("action_key"),
            "allowed": success,
            "reason": reason,
            "payload": asdict(payload),
            "docking_result": docking_result,
        }
        self.internal_memory_stream["docking"].append(
            {
                "tool_id": tool_id,
                "receiver_id": target_id,
                "success": success,
                "reason": reason,
            }
        )
        return row, success

    def export_continuation_state(self, *, streaming: bool = False) -> dict[str, Any]:
        """Typed continuation export of persistent Generator state.

        Covers the activation counter/claimed-inbox bookkeeping, ordered
        pending arrivals, sequence counters, tracking directives and tracker
        history. Live callables and the tool box object are rebuilt; only data
        crosses the checkpoint boundary.
        """
        from simulation_engine.continuation.chunks import json_copy_view
        copy_value = (lambda value, **kwargs: json_copy_view(value, generator=True)) if streaming else _json_copy
        tool_box_state = None
        tool_box = getattr(self, "tracking_tool_box", None)
        if tool_box is not None:
            # ``Generator_tool_box`` is the tracker object itself.
            tool_box_state = {
                "long_horizon_latest": tool_box.long_horizon_latest,
                "short_horizon_latest": tool_box.short_horizon_latest,
                "mid_horizon_latest": tool_box.mid_horizon_latest,
                "raw_values_horizon": copy_value(
                    tool_box.raw_values_horizon, label="tracker horizon history"
                ),
                "raw_values_snapshot": copy_value(
                    tool_box.raw_values_snapshot, label="tracker snapshot history"
                ),
            }
        return {
            "schema_version": "simulation_generator_continuation.v1",
            "element_id": self.id,
            "tool_id": int(self.tool_id),
            "tools_detected": copy_value(
                self.tools_detected, label="tools detected"
            ),
            "decomposed_tools": copy_value(
                self.decomposed_tools, label="decomposed tools"
            ),
            "activation_counter": int(self._activation_counter),
            "activation_rejections": copy_value(
                self._activation_rejections, label="activation rejections"
            ),
            "pending_inbound": copy_value(
                self._pending_inbound, label="pending inbound"
            ),
            "pending_memory_mirror": copy_value(
                self._pending_memory_mirror, label="pending memory mirror"
            ),
            "active_inbound": copy_value(
                self._active_inbound, label="active inbound"
            ),
            "activation_running": bool(self._activation_running),
            "inbound_sequence": int(self._inbound_sequence),
            "tracking_directives": copy_value(
                self.tracking_directives, label="tracking directives"
            ),
            "tracking_tool_box": tool_box_state,
        }

    def import_continuation_state(self, state: dict[str, Any]) -> None:
        """Install committed Generator state; refuses unsupported shapes."""
        if not isinstance(state, dict) or state.get("schema_version") != "simulation_generator_continuation.v1":
            raise GeneratorValidationError("Unsupported Generator continuation state schema")
        if state.get("element_id") != self.id:
            raise GeneratorValidationError("Generator continuation identity mismatch")
        if state.get("activation_running"):
            # A mid-activation suspension is a valid restorable boundary only
            # when the activation was quiescent at the committed barrier.
            raise GeneratorValidationError(
                "Generator continuation state holds a non-quiescent activation"
            )
        if self._activation_running or self._active_inbound:
            raise GeneratorValidationError(
                "Generator continuation restore requires a quiescent live object"
            )
        self.tool_id = int(state["tool_id"])
        self.tools_detected = _json_copy(state["tools_detected"], label="restore tools detected")
        self.decomposed_tools = _json_copy(state["decomposed_tools"], label="restore decomposed tools")
        self._activation_counter = int(state["activation_counter"])
        self._activation_rejections = _json_copy(
            state["activation_rejections"], label="restore activation rejections"
        )
        self._pending_inbound = _json_copy(state["pending_inbound"], label="restore pending inbound")
        self._pending_memory_mirror = _json_copy(
            state["pending_memory_mirror"], label="restore pending memory mirror"
        )
        self._active_inbound = []
        self._inbound_sequence = int(state["inbound_sequence"])
        self.tracking_directives = _json_copy(
            state["tracking_directives"], label="restore tracking directives"
        )
        tool_box_state = state.get("tracking_tool_box")
        if tool_box_state is not None:
            if self.tracking_tool_box is None:
                self.tracking_tool_box = Generator_tool_box()
            tool_box = self.tracking_tool_box
            tool_box.long_horizon_latest = tool_box_state.get("long_horizon_latest")
            tool_box.short_horizon_latest = tool_box_state.get("short_horizon_latest")
            tool_box.mid_horizon_latest = tool_box_state.get("mid_horizon_latest")
            tool_box.raw_values_horizon = _json_copy(
                tool_box_state.get("raw_values_horizon", []),
                label="restore tracker horizon history",
            )
            tool_box.raw_values_snapshot = _json_copy(
                tool_box_state.get("raw_values_snapshot", []),
                label="restore tracker snapshot history",
            )
        self.internal_memory_stream = {}

    def dock_and_send(
        self,
        receiver_id: int | str | None = None,
        content: list[Any] | Any | None = None,
        narrative: str = "",
        element_type: str | None = None,
    ) -> dict[str, Any]:
        """Run one complete Generator activation and clear its working stream."""
        completed = False
        self._begin_activation()
        capture = generator_behaviour_trace.claim_activation(self._activation_counter)
        try:
            context = self._prepare_activation_context()
            tool_output = self._generate_tools(context, capture=capture)
            tracking_output = (
                _json_copy(
                    tool_output.get("tracking"),
                    label="Generator tracking activation result",
                )
                if isinstance(tool_output, Mapping)
                and "tracking" in tool_output
                else None
            )
            generation_rejections = _json_copy(
                self._activation_rejections,
                label="Generator activation rejections",
            )
            decomposed = self.decompose_tool(tool_output)
            decomposed_tools = decomposed.get("decomposed_tools", {})
            if not isinstance(decomposed_tools, dict):
                decomposed_tools = {}

            if not hasattr(self, "docking_procedure") or not isinstance(
                self.docking_procedure,
                list,
            ):
                self.docking_procedure = []

            results: list[dict[str, Any]] = []
            tools_allowed = 0
            tools_rejected = 0
            malformed_output = bool(decomposed.get("malformed_output", False))
            if malformed_output:
                tools_rejected += 1
                results.append(
                    {
                        "tool_id": None,
                        "allowed": False,
                        "reason": (
                            "malformed_llm_output:"
                            + str(decomposed.get("raw_output_type"))
                        ),
                        "payload": None,
                        "docking_result": None,
                    }
                )

            for rejection in generation_rejections:
                tools_rejected += 1
                results.append(
                    {
                        "tool_id": None,
                        "allowed": False,
                        "reason": rejection["reason"],
                        "payload": None,
                        "docking_result": None,
                        "generation_error": rejection,
                    }
                )

            for tool_id in sorted(decomposed_tools):
                tool = decomposed_tools[tool_id]
                if not isinstance(tool, Mapping):
                    continue
                payload_content = tool.get(
                    "content",
                    content if content is not None else [],
                )
                if payload_content is None:
                    payload_content = []
                if not isinstance(payload_content, list):
                    payload_content = [payload_content]
                raw_receiver = tool.get(
                    "receiver_id",
                    receiver_id if receiver_id is not None else self.id,
                )
                payload_narrative = str(
                    tool.get("narrative", narrative or self.narrative)
                )
                payload_element_type = str(
                    tool.get(
                        "element_type",
                        element_type or self.element_type,
                    )
                )

                if raw_receiver == "ALL":
                    broadcast_ids = self._visible_receivers(self.network)
                    if not broadcast_ids:
                        tools_rejected += 1
                        results.append(
                            {
                                "tool_id": tool_id,
                                "action_key": tool.get("action_key"),
                                "allowed": False,
                                "reason": "broadcast_has_no_receivers",
                                "payload": None,
                                "docking_result": None,
                            }
                        )
                        self.internal_memory_stream["docking"].append(
                            {
                                "tool_id": tool_id,
                                "receiver_id": "ALL",
                                "success": False,
                                "reason": "broadcast_has_no_receivers",
                            }
                        )
                        continue
                    for broadcast_id in broadcast_ids:
                        row, success = self._dock_one(
                            tool_id=tool_id,
                            tool=tool,
                            target_id=broadcast_id,
                            payload_content=payload_content,
                            narrative=payload_narrative,
                            element_type=payload_element_type,
                            reason_on_success="broadcast_all",
                        )
                        results.append(row)
                        if success:
                            tools_allowed += 1
                        else:
                            tools_rejected += 1
                    continue

                allowed, reason = self._routing_allowed(raw_receiver)
                if not allowed:
                    tools_rejected += 1
                    payload = DockingProtocol(
                        sender_id=self.id,
                        receiver_id=raw_receiver,
                        element_type=payload_element_type,
                        content=payload_content,
                        narrative=payload_narrative,
                    )
                    results.append(
                        {
                            "tool_id": tool_id,
                            "action_key": tool.get("action_key"),
                            "allowed": False,
                            "reason": reason,
                            "payload": asdict(payload),
                            "docking_result": None,
                        }
                    )
                    self.internal_memory_stream["docking"].append(
                        {
                            "tool_id": tool_id,
                            "receiver_id": raw_receiver,
                            "success": False,
                            "reason": reason,
                        }
                    )
                    continue

                row, success = self._dock_one(
                    tool_id=tool_id,
                    tool=tool,
                    target_id=raw_receiver,
                    payload_content=payload_content,
                    narrative=payload_narrative,
                    element_type=payload_element_type,
                    reason_on_success="allowed",
                )
                results.append(row)
                if success:
                    tools_allowed += 1
                else:
                    tools_rejected += 1

            self.internal_memory_stream["phase"] = "completed"
            has_tracking_error = bool(
                isinstance(tracking_output, Mapping)
                and any(
                    isinstance(channel_result, Mapping)
                    and channel_result.get("error")
                    for channel_result in tracking_output.values()
                )
            )
            self.internal_memory_stream["status"] = (
                "completed"
                if tools_rejected == 0 and not has_tracking_error
                else "completed_with_errors"
            )
            for row in results:
                if isinstance(row, dict) and row.get("action_key") is None:
                    row.pop("action_key", None)
            activation_result = {
                "tools_total": len(results),
                "tools_allowed": tools_allowed,
                "tools_rejected": tools_rejected,
                "malformed_output": malformed_output,
                "results": results,
            }
            if tracking_output is not None:
                activation_result["tracking"] = tracking_output
            if capture is not None:
                capture.finish(
                    builds=self.internal_memory_stream.get("builds", []),
                    result=activation_result,
                    tracking_box=self.tracking_tool_box,
                    status=self.internal_memory_stream.get("status"),
                )
            completed = True
            return activation_result
        except Exception as exc:                      # R1: the run continues; keep the rows
            if capture is not None:
                capture.abort(
                    error=exc,
                    builds=self.internal_memory_stream.get("builds", []),
                    docking=self.internal_memory_stream.get("docking", []),
                    rejections=list(self._activation_rejections),
                    tracking=self._tracking_for_trace(),
                    status=self.internal_memory_stream.get("status"),
                )
            raise
        except BaseException:                         # pause, suspension, interrupt: replayed
            if capture is not None:
                capture.discard()
            raise
        finally:
            self._settle_activation(completed=completed)
