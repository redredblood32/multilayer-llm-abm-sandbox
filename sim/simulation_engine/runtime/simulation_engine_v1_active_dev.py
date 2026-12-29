import networkx as nx 
import numpy as np
import contextlib
import contextvars
from dataclasses import asdict, dataclass , field
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from simulation_engine.runtime import generator_behaviour_trace
from simulation_engine.runtime.conditional_execution_scheduler import (
    ConditionalExecutionScheduler,
    ConditionalMatchAccessors,
)
from simulation_engine.runtime.exposure_backend import (
    EXPOSURE_SCHEMA_VERSION,
    project_outgoing_edge_exposure,
    redact_edge_exposure,
)
from simulation_engine.runtime.prompt_snapshot_projection import (
    PromptSnapshotProjectionError,
    build_network_prompt_snapshot,
    connected_element_ids,
    project_abm_prompt_snapshot,
    validate_network_prompt_snapshot,
)
from simulation_engine.contracts.temporary_exit_configuration import validate_temporary_exit_configuration
from simulation_engine.runtime.life_cycle_engine import (
    LifeCycleRule,
    LifecycleDecision,
    LifeCycleRuntime,
    TemporaryExitRule,
    _validate_unique_rule_ids,
)

from simulation_engine.contracts.contract import (
    ensure_run_layout,
    simulation_engine_run_report_path,
    simulation_engine_stage_paths,
    simulation_engine_step_0_plan_path,
)
from simulation_engine.runtime.reflection_ingestion_collector import ReflectionIngestionCollector
from simulation_engine.runtime.structures import (
    OUTSIDE_OWNER,
    DeliveryPolicy,
    ProviderCapacityController,
    SectionScheduler,
    Structure,
    StructureConfigError,
    StructurePlan,
    StructureSectionFailure,
    StructureSnapshotAccess,
    VisitIdentity,
    build_structure_plan,
    current_execution_context,
    delivery_violation,
    element_execution_guard,
    element_identity_key,
    normalize_section_step,
    gated_provider_call,
    wrap_role_for_structures,
)
from simulation_engine.shared.report_json import normalize_report_json, report_json_bytes
from simulation_engine.headless.atomic_io import atomic_write_bytes, atomic_write_json, json_fingerprint
from simulation_engine.sub_agents import agent_main as _agent_main_runtime
from simulation_engine.sub_agents import generator_main as _generator_main_runtime
from simulation_engine.sub_agents.agent_grounding_schema import (
    normalize_agent_pathways,
    validate_agent_profile,
)
from simulation_engine.sub_agents.agent_prompt_design import (
    reject_legacy_agent_prompt_fields,
    validate_agent_prompt_design,
)
from simulation_engine.sub_agents.generator_settings import (
    DEFAULT_GENERATOR_MAX_TOOL_TASKS,
)
from simulation_engine.llm.llm_model_capabilities_sim_engine import (
    SIM_ENGINE_AGENT_LLM_ROLES,
    SIM_ENGINE_GENERATOR_LLM_ROLES,
    validate_sim_engine_llm_configuration,
)
from simulation_engine.llm.llm_router_sim_engine import (
    LLMrouter,
    SimulationEngineOllamaProvider as Ollama,
    SimulationEngineOpenAIProvider as OpenAIProvider,
    SimulationEngineOpenRouterProvider as OpenRouter,
)
from simulation_engine.llm.response_preview_context import bind_preview_role
from simulation_engine.shared.terminal_logger import (
    TerminalLogger,
    classify_rejection,
    level_from_legacy_trace,
)
from simulation_engine.continuation.provider import (
    NeedsAttentionError,
    ProviderSuspension,
    SimulationComplete,
    StateIntegrityError,
    UnsupportedRestoreContractError,
)

@dataclass
class DockingProtocol:
    sender_id: str
    receiver_id: str
    element_type: str = ""
    content: list[Any] = field(default_factory=list)
    narrative: str = ""

@dataclass 
class signaling_protocol:
    layer_id: int 
    element: str 
    task_type: str #ADD | DELETE
    element_type: str 
    element_id: int | str 
    element_connections: list[dict[str, Any]] # it is a list of other element ids it is connected to with element and element_type + reasoning/extra information for each connection


@dataclass
class _LifecycleAttemptFinalizer:
    """Finalize one dispatched Agent lifecycle attempt at most once."""

    callback: Any
    finalized: bool = False
    result: Any = None
    error: Exception | None = None

    def finalize(self) -> Any:
        if self.finalized:
            if self.error is not None:
                raise self.error
            return self.result

        # Guard first so a lifecycle failure can never make the attempt retryable.
        self.finalized = True
        try:
            self.result = self.callback()
        except Exception as exc:
            self.error = exc
            raise
        return self.result


class RuntimeNetworkIdentityError(ValueError):
    """Fatal runtime topology error; continuing would publish invalid recipients."""


_LAYER_METADATA_KEYS = {
    "layer_kind",
    "layer_key",
    "layer_label",
    "synthetic_layer_key",
    "bottom_layer_key",
    "top_layer_key",
    "order_id",
    "source_system",
}
_ELEMENT_METADATA_KEYS = {
    "narrative",
    "source_layer_key",
    "origin_layer_key",
    "inter_layer_role",
    "source_system",
}

# Local step scope (visit key + local step position) of the running structure
# lane; consulted when a local work unit opens its continuation scope.
_STRUCTURE_LOCAL_SCOPE: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "simulation_structure_local_scope", default=()
)
# (structure id, 1-based local step position) of the running structure lane;
# selects that local cycle's frozen UI progress units.
_STRUCTURE_PROGRESS_SCOPE: contextvars.ContextVar[tuple[str, int] | None] = contextvars.ContextVar(
    "simulation_structure_progress_scope", default=None
)

_SUPPORTED_EXECUTION_STEP_TYPES = {
    "abm_progress",
    "network_snapshot",
    "element_cycle",
    "abm_push",
    "plugin",
    "structure_section",
}
_MISSING = object()


def _simulation_engine_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _to_jsonable(value: Any) -> Any:
    return normalize_report_json(value)


def _element_identity_key(value: Any) -> tuple[str, Any]:
    """Return a hashable key that never aliases distinct Python ID types."""
    value_type = type(value)
    key = (f"{value_type.__module__}.{value_type.__qualname__}", value)
    hash(key)
    return key


def _identity_from_entry(entry: Any) -> Any:
    """Rebuild an element id from a ``[type_name, value]`` continuation entry.

    Preserves the JSON-visible type of the id so ``1`` never aliases ``"1"``
    across a checkpoint round trip.
    """
    kind_name, value = entry
    if kind_name == "int":
        return int(value)
    if kind_name == "float":
        return float(value)
    if kind_name == "bool":
        return bool(value)
    if kind_name == "str":
        return str(value)
    return value


def _plain_continuation_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_plain_continuation_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain_continuation_value(item) for key, item in value.items()}
    return str(value)


def _normalize_agent_type(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    normalized = str(value).strip()
    return normalized or None


def _write_json_file(path: Path, payload: Any) -> None:
    atomic_write_bytes(path, report_json_bytes(normalize_report_json(payload)))



@lru_cache(maxsize=1)
def _token_encoder():
    try:
        import tiktoken
    except Exception:
        return None
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def _normalize_text_for_token_count(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple, set)):
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        except TypeError:
            return str(value)
    return str(value)


def _count_tokens(value: Any) -> int:
    text = _normalize_text_for_token_count(value)
    if not text:
        return 0
    encoder = _token_encoder()
    if encoder is not None:
        return len(encoder.encode(text))
    return max(1, len(text) // 4)


def _normalize_graph_metadata(raw_metadata: Any, *, allowed_keys: set[str]) -> dict[str, Any]:
    if not isinstance(raw_metadata, dict):
        return {}
    normalized: dict[str, Any] = {}
    for key in allowed_keys:
        value = raw_metadata.get(key)
        if key == "narrative":
            normalized[key] = str(value or "")
            continue
        if value in ("", None):
            continue
        normalized[key] = value
    return normalized


def Docking_procedure(
    payload,
    latest_elements_from_ABM,
    docking_result=None,
):
    """
    One-payload docking transition:
    - normalize payload
    - resolve receiver
    - call receiver.content_landing(...)
    - append (payload, bool) to docking_result
    - return deterministic status object
    """
    if docking_result is None:
        docking_result = []

    # STEP 1 - normalize payload to dict + keep original object for logging.
    payload_obj = payload
    if isinstance(payload, dict):
        payload_dict = dict(payload)
    elif hasattr(payload, "__dataclass_fields__"):
        payload_dict = asdict(payload)
    else:
        payload_dict = {
            "sender_id": getattr(payload, "sender_id", None),
            "receiver_id": getattr(payload, "receiver_id", None),
            "element_type": getattr(payload, "element_type", ""),
            "narrative": getattr(payload, "narrative", ""),
            "content": getattr(payload, "content", []),
        }

    # STEP 2 - validate required payload and registry shape.
    if not isinstance(latest_elements_from_ABM, dict):
        docking_result.append((payload_obj, False))
        return {
            "success": False,
            "reason": "invalid_element_registry",
            "receiver_id": payload_dict.get("receiver_id"),
            "landing_result": None,
            "docking_result_size": len(docking_result),
        }

    receiver_id = payload_dict.get("receiver_id")
    if receiver_id is None:
        docking_result.append((payload_obj, False))
        return {
            "success": False,
            "reason": "invalid_payload_missing_receiver_id",
            "receiver_id": None,
            "landing_result": None,
            "docking_result_size": len(docking_result),
        }

    # STEP 3 - resolve receiver object.
    receiver_obj = latest_elements_from_ABM.get(receiver_id)
    if receiver_obj is None:
        docking_result.append((payload_obj, False))
        return {
            "success": False,
            "reason": "receiver_not_found",
            "receiver_id": receiver_id,
            "landing_result": None,
            "docking_result_size": len(docking_result),
        }

    # STEP 4 - verify receiver endpoint availability.
    landing_fn = getattr(receiver_obj, "content_landing", None)
    if not callable(landing_fn):
        docking_result.append((payload_obj, False))
        return {
            "success": False,
            "reason": "receiver_missing_content_landing",
            "receiver_id": receiver_id,
            "landing_result": None,
            "docking_result_size": len(docking_result),
        }

    # Optional strictness: if receiver is explicitly inactive, block docking.
    if hasattr(receiver_obj, "element_active") and getattr(receiver_obj, "element_active") is False:
        docking_result.append((payload_obj, False))
        return {
            "success": False,
            "reason": "receiver_inactive",
            "receiver_id": receiver_id,
            "landing_result": None,
            "docking_result_size": len(docking_result),
        }

    # STEP 4.1 - parallel structures: a visit may not deliver directly into a
    # peer structure's members (no inbox change, no conditional trigger).
    structure_violation = delivery_violation(receiver_id)
    if structure_violation is not None:
        docking_result.append((payload_obj, False))
        return {
            "success": False,
            "reason": structure_violation["reason"],
            "receiver_id": receiver_id,
            "landing_result": None,
            "docking_result_size": len(docking_result),
            "structure_guard": structure_violation,
        }

    # STEP 5 - perform docking transition.
    try:
        with element_execution_guard(receiver_id, executing=False):
            landing_result = landing_fn(payload_obj)
    except Exception as exc:
        docking_result.append((payload_obj, False))
        return {
            "success": False,
            "reason": f"landing_exception:{exc}",
            "receiver_id": receiver_id,
            "landing_result": None,
            "docking_result_size": len(docking_result),
        }

    docking_result.append((payload_obj, True))
    return {
        "success": True,
        "reason": "ok",
        "receiver_id": receiver_id,
        "landing_result": landing_result,
        "docking_result_size": len(docking_result),
    }


# Bind the isolated Agent implementation to this engine's existing host
# services.  No docking, serialization, or token-counting behavior is copied:
# agent_main resolves these names in its defining module at call time.
_agent_main_runtime._normalize_agent_type = _normalize_agent_type
_agent_main_runtime._to_jsonable = _to_jsonable
_agent_main_runtime._count_tokens = _count_tokens
_agent_main_runtime.DockingProtocol = DockingProtocol
_agent_main_runtime.Docking_procedure = Docking_procedure
_generator_main_runtime._to_jsonable = _to_jsonable
_generator_main_runtime._count_tokens = _count_tokens
_generator_main_runtime.DockingProtocol = DockingProtocol
_generator_main_runtime.Docking_procedure = Docking_procedure

# Canonical simulation Agent and Generator.  The runtime exposes the canonical
# isolated Agent and Generator implementations and injects only shared host
# services (token-counting, serialization, docking).
Agent = _agent_main_runtime.Agent
Generator = _generator_main_runtime.Generator



class network:
    """
    Network control-plane manager.

    This class receives signaling payloads, resolves target layers, and stores one
    networkx graph per `layer_id`. It also builds personalized per-element network
    snapshots and pushes them into element runtime state when supported.

    Design split:
    - signaling protocol: defines topology updates (create/update/remove nodes/edges)
    - docking protocol: carries runtime content/messages over the resulting topology
    """

    def __init__(self, graph_factory: Any = nx.DiGraph):
        """
        STEP 1: Initialize element/object registry used for snapshot push.
        STEP 2: Initialize layer containers for graph objects and O(1) layer lookup.
        STEP 3: Initialize snapshot containers for per-element layered views.
        STEP 4: Initialize signaling audit/runtime metadata.
        STEP 5: Validate and store graph factory used for new layer creation.
        """

        # STEP 1 - element registry: element_id -> element object (optional).
        # Used later to push personalized network snapshots back to live objects.
        self.elements_container: dict[int | str, Any] = {}
        # Graph builders/previews may stage placeholders. Processor-owned
        # networks must resolve every authored node before publishing context.
        self._require_registered_elements: bool = False

        # STEP 2 - graph layer storage/index.
        # `networkx_objects_container` preserves ordered layer tuples for inspection/export.
        self.networkx_objects_container: list[tuple[int, Any]] = []
        # `layer_index` is the fast lookup map used by build/update routing.
        self.layer_index: dict[int, Any] = {}

        # STEP 3 - snapshot storage/index.
        # `network_snapshot` stores row-style snapshot payloads: [element_id, layer_1, ...].
        self.network_snapshot: list[list[Any]] = []
        # `snapshot_index` contains only prompt-facing outgoing ego networks.
        self.snapshot_index: dict[int | str, dict[str, Any]] = {}
        # Private send authorization is stored separately from prompt context.
        self.routing_index: dict[int | str, tuple[Any, ...]] = {}

        # STEP 4 - audit/temporal metadata for control-plane operations.
        # Append-only signaling event history for traceability/debugging.
        self.signaling_log: list[dict[str, Any]] = []
        # Monotonic snapshot version incremented after each snapshot rebuild.
        self.snapshot_version: int = 0
        # Mirrors last known simulation temporal coordinates from signaling payloads.
        self.last_decision_point: Any = None
        self.last_tick: Any = None
        # Controls delivery to inactive recipients only; it never makes them
        # visible to other elements.
        self.push_inactive_element_snapshots: bool = True

        # STEP 5 - graph factory validation for new layer objects.
        # Guard against invalid constructor inputs before any layer is built.
        if not callable(graph_factory):
            raise TypeError("graph_factory must be callable (e.g., nx.DiGraph)")
        # Persist factory so all future layers are created through one abstraction point.
        self.graph_factory = graph_factory

    def export_continuation_state(self) -> Dict[str, Any]:
        """Typed continuation export of all network layers and indexes.

        Graphs serialize via node-link data (attributes, types and edge order
        preserved); routing and snapshot indexes restore so prompt projections
        and send authorization are identical without a rebuild.
        """
        layers = []
        for layer_id, graph_obj in self.networkx_objects_container:
            layers.append(
                {
                    "layer_id": int(layer_id),
                    "graph": nx.node_link_data(graph_obj, edges="edges"),
                }
            )
        return {
            "schema_version": "simulation_network_continuation.v1",
            "layers": layers,
            "network_snapshot": [list(row) for row in self.network_snapshot],
            "snapshot_index": [
                {"element_id": [type(element_id).__name__, element_id], "snapshot": snapshot}
                for element_id, snapshot in self.snapshot_index.items()
            ],
            "routing_index": [
                {"element_id": [type(element_id).__name__, element_id], "routes": list(routes)}
                for element_id, routes in self.routing_index.items()
            ],
            "signaling_log": list(self.signaling_log),
            "snapshot_version": int(self.snapshot_version),
            "last_decision_point": _plain_continuation_value(self.last_decision_point),
            "last_tick": _plain_continuation_value(self.last_tick),
            "push_inactive_element_snapshots": bool(self.push_inactive_element_snapshots),
            "require_registered_elements": bool(self._require_registered_elements),
        }

    def import_continuation_state(self, state: Dict[str, Any]) -> None:
        """Install committed network state; no rebuilds, no version bump."""
        if not isinstance(state, dict) or state.get("schema_version") != "simulation_network_continuation.v1":
            raise ValueError("Unsupported network continuation state schema")
        self.networkx_objects_container = [
            (int(layer["layer_id"]), nx.node_link_graph(layer["graph"], edges="edges"))
            for layer in state.get("layers", [])
        ]
        self.layer_index = {layer_id: graph for layer_id, graph in self.networkx_objects_container}
        self.network_snapshot = [list(row) for row in state.get("network_snapshot", [])]
        self.snapshot_index = {
            _identity_from_entry(entry["element_id"]): entry["snapshot"]
            for entry in state.get("snapshot_index", [])
        }
        self.routing_index = {
            _identity_from_entry(entry["element_id"]): tuple(entry["routes"])
            for entry in state.get("routing_index", [])
        }
        self.signaling_log = list(state.get("signaling_log") or [])
        self.snapshot_version = int(state.get("snapshot_version", 0))
        self.last_decision_point = state.get("last_decision_point")
        self.last_tick = state.get("last_tick")
        self.push_inactive_element_snapshots = bool(
            state.get("push_inactive_element_snapshots", True)
        )
        self._require_registered_elements = bool(
            state.get("require_registered_elements", False)
        )

    def network_object_landing(self, network_json):
        """
        STEP 1: Normalize signaling input to a dict (supports dict/dataclass-like).
        STEP 2: Validate `layer_id` and coerce to int.
        STEP 3: Determine route (build vs update) from layer existence.
        STEP 4: Persist transient payload context for downstream handler methods.
        STEP 5: Append a signaling audit entry.
        STEP 6: Execute selected handler and return a structured routing result.
        """

        # Normalize signaling payload from accepted input shapes.
        if isinstance(network_json, dict):
            # Clone dict input so downstream mutation does not affect caller data.
            payload = dict(network_json)
        elif hasattr(network_json, "__dataclass_fields__"):
            # Convert dataclass-like signaling envelope to plain dict.
            payload = asdict(network_json)
        else:
            # Reject unsupported payload carriers early.
            raise TypeError("network_json must be a dict or dataclass-like signaling payload")

        # Enforce mandatory routing key presence before coercion.
        if "layer_id" not in payload:
            raise ValueError("network_json must include 'layer_id'")

        # Coerce layer id to int so all layer lookups use one canonical key type.
        try:
            layer_id = int(payload["layer_id"])
        except (TypeError, ValueError):
            raise ValueError("network_json['layer_id'] must be int-like")

        # Decide whether this payload creates a new layer or mutates an existing one.
        is_new_layer = layer_id not in self.layer_index
        route = "build_network_object" if is_new_layer else "update_network_object"

        # STEP 4 - stash payload/layer context for build/update handlers.
        # Handlers consume these transient fields instead of taking explicit args.
        self.current_signaling_payload = payload
        self.current_layer_id = layer_id

        # STEP 5 - append lightweight audit event.
        # Persist route decision + selected payload fields for control-plane traceability.
        self.signaling_log.append(
            {
                "layer_id": layer_id,
                "route": route,
                "task_type": payload.get("task_type"),
                "element_id": payload.get("element_id"),
                "element_type": payload.get("element_type"),
            }
        )

        # Resolve and execute the selected handler based on new/existing layer state.
        handler = self.build_network_object if is_new_layer else self.update_network_object
        handler_result = handler()

        # Return routing metadata + handler output as a JSON-friendly response envelope.
        return {
            "routed": True,
            "route": route,
            "is_new_layer": is_new_layer,
            "layer_id": layer_id,
            "network_json": payload,
            "handler_result": handler_result,
        }
    def build_network_object(self):
        """
        STEP 1: Read and validate latest signaling payload.
        STEP 2: Ensure target layer does not already exist.
        STEP 3: Validate source element and connections payload shape.
        STEP 4: Create a new graph object and set layer metadata.
        STEP 5: Add source node from top-level signaling fields.
        STEP 6: Add connected nodes and source->target edges.
        STEP 7: Register graph in both list and dict layer containers.
        STEP 8: Return created networkx object.
        """

        # Read transient signaling payload staged by `network_object_landing`.
        payload = getattr(self, "current_signaling_payload", None)
        if not isinstance(payload, dict):
            raise ValueError("build_network_object requires a prior network_object_landing payload")

        # Normalize/validate target layer id.
        try:
            layer_id = int(payload.get("layer_id"))
        except (TypeError, ValueError):
            raise ValueError("signaling payload requires int-like 'layer_id'")

        # Guard against accidental rebuild of an existing layer.
        if layer_id in self.layer_index:
            raise ValueError(f"Layer {layer_id} already exists. Use update_network_object for existing layers.")

        # Extract and validate required source node id.
        source_element_id = payload.get("element_id")
        if source_element_id is None:
            raise ValueError("signaling payload requires 'element_id' for the source node")

        # Normalize outbound connection collection to a list container.
        raw_connections = payload.get("element_connections", [])
        if raw_connections is None:
            raw_connections = []
        if not isinstance(raw_connections, list):
            raise TypeError("'element_connections' must be a list")
        layer_metadata = _normalize_graph_metadata(
            payload.get("layer_metadata", {}),
            allowed_keys=_LAYER_METADATA_KEYS,
        )
        source_metadata = _normalize_graph_metadata(
            payload.get("element_metadata", {}),
            allowed_keys=_ELEMENT_METADATA_KEYS,
        )

        # Create fresh graph object for this layer via injected graph factory.
        graph_obj = self.graph_factory()
        # Stamp layer-level metadata used later in snapshot and audit flows.
        graph_obj.graph["layer_id"] = layer_id
        graph_obj.graph["task_type"] = payload.get("task_type")
        graph_obj.graph["source_element"] = payload.get("element")
        graph_obj.graph["source_element_type"] = payload.get("element_type")
        graph_obj.graph.update(layer_metadata)

        # STEP 5 - add source node.
        source_attrs = {
            "element": payload.get("element"),
            "element_type": payload.get("element_type"),
            "layer_id": layer_id,
        }
        source_attrs.update(source_metadata)
        graph_obj.add_node(source_element_id, **source_attrs)
        # Ensure source id exists in the push registry even before a live object is attached.
        self.elements_container.setdefault(source_element_id, None)

        # STEP 6 - add target nodes and directed edges.
        for connection in raw_connections:
            # Validate per-connection envelope shape.
            if not isinstance(connection, dict):
                raise TypeError("each item in 'element_connections' must be a dict")

            target_id = connection.get("element_id")
            if target_id is None:
                raise ValueError("each connection must include 'element_id'")

            # Upsert target node metadata scoped to this layer.
            target_attrs = {
                "element": connection.get("element"),
                "element_type": connection.get("element_type"),
                "layer_id": layer_id,
            }
            target_attrs.update(
                _normalize_graph_metadata(
                    connection.get("element_metadata", {}),
                    allowed_keys=_ELEMENT_METADATA_KEYS,
                )
            )
            graph_obj.add_node(target_id, **target_attrs)
            # Register target id for future snapshot push targeting.
            self.elements_container.setdefault(target_id, None)

            # Keep non-identity keys as edge attributes (reasoning/weights/flags/etc).
            edge_attrs = {
                key: value
                for key, value in connection.items()
                if key not in {"element_id", "element", "element_type", "element_metadata"}
            }
            # Create directed edge from source -> target with derived edge attributes.
            graph_obj.add_edge(source_element_id, target_id, **edge_attrs)

        # Write graph into canonical layer map for future update/snapshot operations.
        self.layer_index[layer_id] = graph_obj
        # Also keep ordered tuple list representation for deterministic inspection.
        self.networkx_objects_container.append((layer_id, graph_obj))
        # Normalize tuple list order by layer id to keep read paths deterministic.
        self.networkx_objects_container.sort(key=lambda item: item[0])

        # Return created graph object so caller can inspect immediate build result.
        return graph_obj 
    def update_network_object(self):
        """
        STEP 1: Read and validate latest signaling payload.
        STEP 2: Resolve existing layer graph and update mode (`task_type`).
        STEP 3: Validate source element and connection payload shape.
        STEP 4: If `ADD`, upsert source/targets and add edges.
        STEP 5: If `REMOVE`, remove specified edges and optional nodes; if no
                connections are provided, remove the source node.
        STEP 6: Update graph metadata/index and return updated graph object.
        """

        # Read transient signaling payload staged by `network_object_landing`.
        payload = getattr(self, "current_signaling_payload", None)
        if not isinstance(payload, dict):
            raise ValueError("update_network_object requires a prior network_object_landing payload")

        # Normalize/validate layer id for index lookup.
        try:
            layer_id = int(payload.get("layer_id"))
        except (TypeError, ValueError):
            raise ValueError("signaling payload requires int-like 'layer_id'")

        # Update path only applies to an already-built layer.
        if layer_id not in self.layer_index:
            raise ValueError(f"Layer {layer_id} does not exist. Use build_network_object for new layers.")

        # Load mutable graph reference and normalize operation mode.
        graph_obj = self.layer_index[layer_id]
        task_type = str(payload.get("task_type", "ADD")).strip().upper()
        # Validate required source node id used by both ADD and REMOVE paths.
        source_element_id = payload.get("element_id")
        if source_element_id is None:
            raise ValueError("signaling payload requires 'element_id'")

        # Shared source node metadata used in ADD upsert path.
        source_attrs = {
            "element": payload.get("element"),
            "element_type": payload.get("element_type"),
            "layer_id": layer_id,
        }
        source_attrs.update(
            _normalize_graph_metadata(
                payload.get("element_metadata", {}),
                allowed_keys=_ELEMENT_METADATA_KEYS,
            )
        )

        # Normalize outbound connection list for both ADD and REMOVE logic.
        raw_connections = payload.get("element_connections", [])
        if raw_connections is None:
            raw_connections = []
        if not isinstance(raw_connections, list):
            raise TypeError("'element_connections' must be a list")
        graph_obj.graph.update(
            _normalize_graph_metadata(
                payload.get("layer_metadata", {}),
                allowed_keys=_LAYER_METADATA_KEYS,
            )
        )

        if task_type == "ADD":
            # Upsert source node to refresh metadata even when node already exists.
            graph_obj.add_node(source_element_id, **source_attrs)
            # Track source id in registry for downstream snapshot push attempts.
            self.elements_container.setdefault(source_element_id, None)

            for connection in raw_connections:
                # Validate per-connection envelope.
                if not isinstance(connection, dict):
                    raise TypeError("each item in 'element_connections' must be a dict")

                target_id = connection.get("element_id")
                if target_id is None:
                    raise ValueError("each connection must include 'element_id'")

                # Upsert target node for this layer.
                target_attrs = {
                    "element": connection.get("element"),
                    "element_type": connection.get("element_type"),
                    "layer_id": layer_id,
                }
                target_attrs.update(
                    _normalize_graph_metadata(
                        connection.get("element_metadata", {}),
                        allowed_keys=_ELEMENT_METADATA_KEYS,
                    )
                )
                graph_obj.add_node(target_id, **target_attrs)
                # Ensure target id is available to snapshot push registry.
                self.elements_container.setdefault(target_id, None)

                # Derive edge attributes from non-identity keys.
                edge_attrs = {
                    key: value
                    for key, value in connection.items()
                    if key not in {"element_id", "element", "element_type", "element_metadata"}
                }
                # Add/overwrite source->target edge with derived attributes.
                graph_obj.add_edge(source_element_id, target_id, **edge_attrs)

        elif task_type == "REMOVE":
            # Surgical remove mode: when connections are provided, remove targeted links.
            if raw_connections:
                for connection in raw_connections:
                    # Validate per-connection envelope.
                    if not isinstance(connection, dict):
                        raise TypeError("each item in 'element_connections' must be a dict")

                    target_id = connection.get("element_id")
                    if target_id is None:
                        raise ValueError("each connection must include 'element_id'")

                    # Remove only when edge is present; silent no-op otherwise.
                    if graph_obj.has_edge(source_element_id, target_id):
                        graph_obj.remove_edge(source_element_id, target_id)

                    # Optional node delete for explicit surgical removal events.
                    if bool(connection.get("remove_node", False)) and graph_obj.has_node(target_id):
                        # Remove target node when caller explicitly asks for node deletion.
                        graph_obj.remove_node(target_id)
            else:
                # No connection list means remove the full source node from this layer.
                if graph_obj.has_node(source_element_id):
                    graph_obj.remove_node(source_element_id)
        else:
            # Reject unsupported operation modes to preserve control-plane contract.
            raise ValueError("task_type must be one of: ADD, REMOVE")

        # Mirror latest operation mode in graph metadata for downstream introspection.
        graph_obj.graph["task_type"] = task_type
        # Write back to layer index (same object reference, explicit for clarity/safety).
        self.layer_index[layer_id] = graph_obj

        # Return updated graph object so caller can inspect post-update state.
        return graph_obj
    

    def _validate_runtime_element_registration(self) -> None:
        if not self._require_registered_elements:
            return

        # A normal dictionary lookup equates e.g. 2 and 2.0. Runtime identity
        # includes the type, just as lifecycle membership and routing do.
        registered = {
            (type(element_id), element_id): element
            for element_id, element in self.elements_container.items()
        }
        for layer_id, graph in sorted(self.layer_index.items()):
            for node_id in graph.nodes:
                element = registered.get((type(node_id), node_id))
                live_id = getattr(element, "id", _MISSING)
                if (
                    element is None
                    or type(live_id) is not type(node_id)
                    or live_id != node_id
                ):
                    raise RuntimeNetworkIdentityError(
                        f"Network node {node_id!r} ({type(node_id).__name__}) "
                        f"in layer {layer_id!r} has no matching live element "
                        "with the same ID value and type"
                    )

    def update_network_snapshot(self):
        """
        Build one active-only, outgoing prompt snapshot for every recipient.

        The authored layered topology remains intact so inactive elements can
        reappear after reactivation. Prompt visibility and send authorization
        are projected from currently active outgoing targets only. Inactive
        recipients may still receive refreshed context when configured, but
        they receive no routing authorization while inactive.
        """

        # Validate the entire topology before replacing any snapshot, routing
        # index, version, or recipient context (including on later updates).
        self._validate_runtime_element_registration()

        def _is_runtime_active(element_id: Any) -> bool:
            element_obj = self.elements_container.get(element_id)
            if element_obj is None:
                return True
            active = getattr(element_obj, "element_active", True)
            return active if isinstance(active, bool) else True

        # Build deterministic layer traversal order by ascending layer id.
        layer_items = sorted(self.layer_index.items(), key=lambda item: item[0])

        # STEP 2 - merge known ids from registry and layer graphs.
        # Start with ids known to the network registry (may include nodes not in graphs yet).
        all_element_ids: set[Any] = set(self.elements_container.keys())
        for _, graph_obj in layer_items:
            # Union graph node ids so snapshots include every currently present node.
            all_element_ids.update(graph_obj.nodes)

        active_element_ids = {
            element_id for element_id in all_element_ids
            if _is_runtime_active(element_id)
        }
        visible_element_ids = set(active_element_ids)
        active_sorted_ids = sorted(visible_element_ids, key=lambda value: str(value))
        next_snapshot_version = self.snapshot_version + 1

        # Accumulators for full snapshot table, direct element row lookup, and push outcomes.
        snapshots_rows: list[list[Any]] = []
        snapshot_index: dict[int | str, dict[str, Any]] = {}
        routing_index: dict[int | str, tuple[Any, ...]] = {}
        pushed_results: dict[int | str, Any] = {}

        for element_id in active_sorted_ids:
            active_layers = self._build_personalized_layer_snapshots(
                element_id=element_id,
                layer_items=layer_items,
                visible_element_ids=visible_element_ids,
                include_exposure=False,
            )
            snapshots_rows.append([element_id, *active_layers])

        # Commit rebuilt full-table snapshot before per-element push payloads are assembled.
        self.network_snapshot = snapshots_rows

        # Build one active-only outgoing snapshot for every possible recipient.
        for element_id in sorted(all_element_ids, key=lambda value: str(value)):
            element_obj = self.elements_container.get(element_id)
            lifecycle_disabled = element_id not in visible_element_ids

            prompt_snapshot = self._build_prompt_network_snapshot(
                element_id=element_id,
                layer_items=layer_items,
                visible_element_ids=visible_element_ids,
            )
            receiver_ids = tuple(
                record["id"]
                for record in prompt_snapshot["connected_elements"]
            )
            routing_receiver_ids = () if lifecycle_disabled else receiver_ids

            lifecycle_runtime = getattr(element_obj, "lifecycle_runtime", None) if element_obj is not None else None
            if lifecycle_runtime is not None and hasattr(lifecycle_runtime, "export_state"):
                lifecycle_state = dict(lifecycle_runtime.export_state())
                lifecycle_state["element_active"] = not lifecycle_disabled
                lifecycle_state["terminal"] = bool(lifecycle_state.get("terminated", False))
            else:
                lifecycle_state = {
                    "element_active": not lifecycle_disabled,
                    "terminal": False,
                    "status": "active" if not lifecycle_disabled else "inactive",
                }

            snapshot_index[element_id] = prompt_snapshot
            routing_index[element_id] = routing_receiver_ids

            should_push_inactive = self.push_inactive_element_snapshots
            if element_obj is not None:
                should_push_inactive = bool(
                    getattr(element_obj, "push_inactive_snapshots", self.push_inactive_element_snapshots)
                )

            if lifecycle_disabled and not should_push_inactive:
                pushed_results[element_id] = {"pushed": False, "reason": "inactive_push_disabled"}
                continue

            if element_obj is not None and hasattr(element_obj, "update_network_snapshot_to_json_task"):
                try:
                    pushed_results[element_id] = element_obj.update_network_snapshot_to_json_task(
                        prompt_snapshot,
                        routing_receiver_ids=routing_receiver_ids,
                        lifecycle_state=lifecycle_state,
                        lifecycle_disabled=lifecycle_disabled,
                    )
                except Exception as exc:
                    pushed_results[element_id] = {"pushed": False, "error": str(exc)}
            elif element_obj is not None:
                setattr(element_obj, "network", prompt_snapshot)
                pushed_results[element_id] = {"pushed": False, "reason": "no update_network_snapshot_to_json_task"}

        self.snapshot_index = snapshot_index
        self.routing_index = routing_index
        self.snapshot_version = next_snapshot_version

        # Mirror temporal hints from last signaling payload when those fields exist.
        payload = getattr(self, "current_signaling_payload", {})
        if isinstance(payload, dict):
            self.last_decision_point = payload.get("decision_point", self.last_decision_point)
            self.last_tick = payload.get("tick", self.last_tick)

        # Return summary envelope with counts, push outcomes, and latest snapshot table.
        return {
            "snapshot_version": self.snapshot_version,
            "elements_count": len(snapshots_rows),
            "layers_count": len(layer_items),
            "pushed": pushed_results,
            "network_snapshot": self.network_snapshot,
        }

    def _build_prompt_network_snapshot(
        self,
        element_id: Any,
        layer_items: list[tuple[int, Any]],
        visible_element_ids: set[Any],
    ) -> dict[str, Any]:
        """Project all outgoing targets across layers into one ego network."""
        connected: list[dict[str, Any]] = []
        for _, graph_obj in layer_items:
            if not graph_obj.has_node(element_id):
                continue
            if graph_obj.is_directed():
                edges = graph_obj.out_edges(element_id, data=True)
                candidates = (
                    (target_id, attrs)
                    for _, target_id, attrs in edges
                )
            else:
                candidates = (
                    (
                        neighbor_id,
                        graph_obj.get_edge_data(
                            element_id,
                            neighbor_id,
                            default={},
                        ),
                    )
                    for neighbor_id in graph_obj.neighbors(element_id)
                )
            for target_id, raw_attrs in candidates:
                if target_id == element_id or target_id not in visible_element_ids:
                    continue
                node_attrs = (
                    dict(graph_obj.nodes[target_id])
                    if graph_obj.has_node(target_id)
                    else {}
                )
                attributes: dict[str, Any] = {
                    "narrative": str(node_attrs.get("narrative", "") or "")
                }
                _, target_exposure = project_outgoing_edge_exposure(raw_attrs)
                if target_exposure is not None:
                    values = target_exposure.get("values", {})
                    if not isinstance(values, Mapping):
                        raise PromptSnapshotProjectionError(
                            f"target exposure for {target_id!r} must contain values"
                        )
                    if "narrative" in values:
                        raise PromptSnapshotProjectionError(
                            "target exposure cannot overwrite reserved narrative"
                        )
                    attributes.update(dict(values))
                connected.append({"id": target_id, "attributes": attributes})
        return build_network_prompt_snapshot(connected)
    def ensure_layer_exists(self, layer_id: int):
        layer_id = int(layer_id)
        if layer_id in self.layer_index:
            return self.layer_index[layer_id]

        graph_obj = self.graph_factory()
        graph_obj.graph["layer_id"] = layer_id
        graph_obj.graph["task_type"] = "EMPTY"

        self.layer_index[layer_id] = graph_obj
        self.networkx_objects_container.append((layer_id, graph_obj))
        self.networkx_objects_container.sort(key=lambda item: item[0])
        return graph_obj
    
    def _build_personalized_layer_snapshots(
        self,
        element_id: Any,
        layer_items: list[tuple[int, Any]],
        visible_element_ids: set[Any],
        *,
        include_exposure: bool = True,
    ) -> list[dict[str, Any]]:
        snapshots: list[dict[str, Any]] = []

        def _layer_snapshot_metadata(layer_id: int, graph_obj: Any) -> dict[str, Any]:
            return {
                "layer_id": layer_id,
                "layer_kind": str(graph_obj.graph.get("layer_kind", "manual") or "manual"),
                "layer_key": str(graph_obj.graph.get("layer_key", "") or ""),
                "layer_label": str(graph_obj.graph.get("layer_label", "") or ""),
                "synthetic_layer_key": str(graph_obj.graph.get("synthetic_layer_key", "") or ""),
                "bottom_layer_key": str(graph_obj.graph.get("bottom_layer_key", "") or ""),
                "top_layer_key": str(graph_obj.graph.get("top_layer_key", "") or ""),
                "order_id": str(graph_obj.graph.get("order_id", "") or ""),
                "source_system": str(graph_obj.graph.get("source_system", "") or ""),
            }

        def _neighbor_summary(graph_obj: Any, neighbor_id: Any) -> dict[str, Any]:
            attrs = dict(graph_obj.nodes[neighbor_id]) if graph_obj.has_node(neighbor_id) else {}
            return {
                "element_id": neighbor_id,
                "element_type": str(attrs.get("element_type", "") or ""),
                "narrative": str(attrs.get("narrative", "") or ""),
            }

        for layer_id, graph_obj in layer_items:
            base = _layer_snapshot_metadata(layer_id, graph_obj)
            if not graph_obj.has_node(element_id):
                snapshots.append({**base, "present": False, "node": {}})
                continue

            node_payload = dict(graph_obj.nodes[element_id])
            node_payload.pop("narrative", None)
            if graph_obj.is_directed():
                outgoing: list[dict[str, Any]] = []
                for _, target_id, attrs in graph_obj.out_edges(
                    element_id,
                    data=True,
                ):
                    if target_id not in visible_element_ids:
                        continue
                    if include_exposure:
                        public_attrs, target_exposure = (
                            project_outgoing_edge_exposure(attrs)
                        )
                    else:
                        public_attrs = redact_edge_exposure(attrs)
                        target_exposure = None
                    outgoing_entry = {
                        "to": target_id,
                        **_neighbor_summary(graph_obj, target_id),
                        "attrs": public_attrs,
                    }
                    if target_exposure is not None:
                        outgoing_entry["target_exposure"] = target_exposure
                    outgoing.append(outgoing_entry)
                incoming = [
                    {
                        "from": source_id,
                        **_neighbor_summary(graph_obj, source_id),
                        "attrs": redact_edge_exposure(attrs),
                    }
                    for source_id, _, attrs in graph_obj.in_edges(element_id, data=True)
                    if source_id in visible_element_ids
                ]
                snapshots.append(
                    {
                        **base,
                        "present": True,
                        "node": node_payload,
                        "outgoing": outgoing,
                        "incoming": incoming,
                    }
                )
            else:
                edges = []
                for neighbor_id in graph_obj.neighbors(element_id):
                    if neighbor_id not in visible_element_ids:
                        continue
                    attrs = graph_obj.get_edge_data(element_id, neighbor_id, default={})
                    edges.append(
                        {
                            "with": neighbor_id,
                            **_neighbor_summary(graph_obj, neighbor_id),
                            "attrs": redact_edge_exposure(attrs or {}),
                        }
                    )
                snapshots.append(
                    {
                        **base,
                        "present": True,
                        "node": node_payload,
                        "edges": edges,
                    }
                )

        return snapshots


    
class eligibility:
    ##################### dead content

    # this class is responsible for editing edges and nodes
    # it has rules for this task for example, if an agent is in a red zone, government generator cannot connect to it (no information flow).
    # decides what agent will remian and will be removed from the system.
    # once network applied , ntwork class will be updated
    # it updates agent snapshot inside the ABM class
    pass    


 


class ABM:
    """
    Spatial simulation manager for agents and generators.

    Responsibilities:
    - Maintain grid/subgrid topology, occupancy, and temporal state.
    - Register simulation elements and track active/inactive runtime state.
    - Apply state transitions (features, colors, activation, movement).
    - Build full and scoped snapshots, then push them to elements by access policy.
    """

    # NOTE:
    # - Position is intentionally local to ABM for spatial typing.
    # - It represents one cell coordinate in the grid: (x, y).
    Position = tuple[int, int]

    def __init__(
        self,
        grid_size: int,
        subgrid_size: int,
        cell_capacity: int,
        seed: Optional[int] = None,
        default_color: str = "white",
    ) -> None:
        """
        STEP 1: Validate constructor parameters and geometry constraints.
        STEP 2: Store ABM identity/configuration values.
        STEP 3: Initialize registries for elements, spatial state, and snapshots.
        STEP 4: Initialize temporal/state tracking containers.
        STEP 5: Build grid topology immediately.
        """

        # STEP 1 - Validate constructor inputs.
        # VARS:
        # - grid_size: full grid width/height (grid is grid_size x grid_size).
        # - subgrid_size: width/height of each subgrid block.
        # - cell_capacity: max number of agents allowed in one cell.
        # - seed: random seed for deterministic placement.
        # - default_color: initial color for every subgrid.
        if not isinstance(grid_size, int) or grid_size <= 0:
            raise ValueError("grid_size must be a positive integer")
        if not isinstance(subgrid_size, int) or subgrid_size <= 0:
            raise ValueError("subgrid_size must be a positive integer")
        if grid_size % subgrid_size != 0:
            raise ValueError("grid_size must be divisible by subgrid_size")
        if not isinstance(cell_capacity, int) or cell_capacity <= 0:
            raise ValueError("cell_capacity must be a positive integer")
        if not isinstance(default_color, str) or not default_color.strip():
            raise ValueError("default_color must be a non-empty string")

        # STEP 2 - Store base ABM identity and config.
        self.id = "ABM"
        self.grid_size = grid_size
        self.subgrid_size = subgrid_size
        self.cell_capacity = cell_capacity
        self.seed = seed
        self.default_color = default_color

        # STEP 3 - Precompute subgrid geometry and deterministic RNG.
        # VARS:
        # - subgrids_per_dim: number of subgrids per row/column.
        # - total_subgrids: total number of subgrids in the grid.
        # - _rng: random.Random instance scoped to ABM.
        self.subgrids_per_dim = self.grid_size // self.subgrid_size
        self.total_subgrids = self.subgrids_per_dim * self.subgrids_per_dim
        self._rng = random.Random(seed)

        # STEP 4 - Initialize element registries.
        # VARS:
        # - elements_list: canonical list of loaded element objects.
        # - element_index: id -> element object (all elements).
        # - agent_elements: id -> Agent object subset.
        # - generator_elements: id -> Generator object subset.
        self.elements_list: List[Any] = []
        self.element_index: Dict[Any, Any] = {}
        self.agent_elements: Dict[Any, Any] = {}
        self.generator_elements: Dict[Any, Any] = {}

        # STEP 5 - Initialize spatial runtime maps (agent-only).
        # VARS:
        # - agent_positions: agent_id -> (x, y).
        # - cell_occupancy: (x, y) -> [agent_ids currently in cell].
        self.agent_positions: Dict[Any, tuple[int, int]] = {}
        self.cell_occupancy: Dict[tuple[int, int], List[Any]] = {}

        # STEP 6 - Initialize subgrid attributes.
        # VARS:
        # - subgrid_features: subgrid_id -> arbitrary feature dict.
        # - subgrid_colors: subgrid_id -> color string.
        self.subgrid_features: Dict[int, Dict[str, Any]] = {
            idx: {} for idx in range(self.total_subgrids)
        }
        self.subgrid_colors: Dict[int, str] = {
            idx: self.default_color for idx in range(self.total_subgrids)
        }

        # STEP 7 - Initialize temporal and state-tracking containers.
        # VARS:
        # - movement_history: append-only agent move events.
        # - temporal: decision_point/tick clock for snapshots/events.
        # - element_states: element_id -> element_active mirror.
        self.movement_history: List[Dict[str, Any]] = []
        self.temporal: Dict[str, Optional[int]] = {"decision_point": None, "tick": None}
        self.element_states: Dict[Any, bool] = {}
        # Controls delivery only; internal snapshot building still remains available.
        self.push_inactive_element_snapshots: bool = True

        # STEP 8 - Initialize grid topology caches.
        # VARS:
        # - grid_cells: all cells as (x, y).
        # - subgrids: subgrid_id -> list[(x, y)] cells.
        # - cell_to_subgrid: (x, y) -> subgrid_id reverse map.
        # - progressive_row_cursor: state for progressive row coloring mode.
        self.grid_cells: List[tuple[int, int]] = []
        self.subgrids: Dict[int, List[tuple[int, int]]] = {}
        self.cell_to_subgrid: Dict[tuple[int, int], int] = {}
        self.progressive_row_cursor = 0

        # STEP 9 - Initialize snapshot routing/persistence containers.
        # VARS:
        # - access_level: element_id -> access rule ('abm' or {'scope': 'subgrid', 'subgrid_id': n}).
        # - Grid_level_snapshot: latest full ABM snapshot.
        # - subgrid_level_snapshots: subgrid_id -> latest subgrid snapshot.
        self.access_level: Dict[Any, Any] = {}
        self.Grid_level_snapshot: Dict[str, Any] = {}
        self.subgrid_level_snapshots: Dict[int, Dict[str, Any]] = {}

        # STEP 10 - Build grid topology immediately.
        self.build_grid()

    def export_continuation_state(self) -> Dict[str, Any]:
        """Typed continuation export of complete ABM world state.

        Positions keep tuple keys, occupancy lists stay ordered, the ABM RNG
        state round-trips exactly, and derived topology is rebuilt without new
        random draws or graph-version changes.
        """
        return {
            "schema_version": "simulation_abm_continuation.v1",
            "config": {
                "grid_size": self.grid_size,
                "subgrid_size": self.subgrid_size,
                "cell_capacity": self.cell_capacity,
                "seed": self.seed,
                "default_color": self.default_color,
            },
            "rng": list(self._rng.getstate()),
            "agent_positions": dict(self.agent_positions),
            "cell_occupancy": [
                {"cell": list(cell), "occupants": list(occupants)}
                for cell, occupants in sorted(
                    self.cell_occupancy.items(),
                    key=lambda item: (item[0][0], item[0][1]),
                )
            ],
            "subgrid_features": {
                str(subgrid_id): features
                for subgrid_id, features in sorted(self.subgrid_features.items())
            },
            "subgrid_colors": {
                str(subgrid_id): color
                for subgrid_id, color in sorted(self.subgrid_colors.items())
            },
            "movement_history": list(self.movement_history),
            "temporal": dict(self.temporal),
            "element_states": [
                {"element_id": [type(element_id).__name__, element_id], "active": bool(active)}
                for element_id, active in self.element_states.items()
            ],
            "push_inactive_element_snapshots": bool(self.push_inactive_element_snapshots),
            "progressive_row_cursor": int(self.progressive_row_cursor),
            "access_level": [
                {"element_id": [type(element_id).__name__, element_id], "access": access}
                for element_id, access in self.access_level.items()
            ],
            "grid_level_snapshot": dict(self.Grid_level_snapshot),
            "subgrid_level_snapshots": {
                str(subgrid_id): snapshot
                for subgrid_id, snapshot in sorted(self.subgrid_level_snapshots.items())
            },
        }

    def import_continuation_state(self, state: Dict[str, Any]) -> None:
        """Install committed ABM state; rebuild derived topology without draws."""
        if not isinstance(state, dict) or state.get("schema_version") != "simulation_abm_continuation.v1":
            raise ValueError("Unsupported ABM continuation state schema")
        config = state.get("config") or {}
        if (
            int(config.get("grid_size", -1)) != self.grid_size
            or int(config.get("subgrid_size", -1)) != self.subgrid_size
            or int(config.get("cell_capacity", -1)) != self.cell_capacity
            or str(config.get("default_color", "")) != self.default_color
        ):
            raise ValueError("ABM continuation state geometry differs from configuration")
        observed_seed = config.get("seed")
        if observed_seed != self.seed:
            raise ValueError("ABM continuation state seed differs from configuration")
        rng_state = state.get("rng")
        if not isinstance(rng_state, list):
            raise ValueError("ABM continuation state has no RNG state")
        # Derived topology first: build_grid resets occupancy, so the
        # committed positions/occupancy are installed after it.
        self.build_grid()
        self._rng.setstate((int(rng_state[0]), tuple(int(v) for v in rng_state[1]), rng_state[2]))
        self.agent_positions = dict(state["agent_positions"])
        self.cell_occupancy = {
            (int(entry["cell"][0]), int(entry["cell"][1])): list(entry["occupants"])
            for entry in state.get("cell_occupancy", [])
        }
        self.subgrid_features = {
            int(subgrid_id): features
            for subgrid_id, features in (state.get("subgrid_features") or {}).items()
        }
        self.subgrid_colors = {
            int(subgrid_id): color
            for subgrid_id, color in (state.get("subgrid_colors") or {}).items()
        }
        for subgrid_id in range(self.total_subgrids):
            self.subgrid_features.setdefault(subgrid_id, {})
            self.subgrid_colors.setdefault(subgrid_id, self.default_color)
        self.movement_history = list(state.get("movement_history") or [])
        temporal = state.get("temporal") or {}
        self.temporal = {
            "decision_point": temporal.get("decision_point"),
            "tick": temporal.get("tick"),
        }
        self.element_states = {
            _identity_from_entry(entry["element_id"]): bool(entry["active"])
            for entry in state.get("element_states", [])
        }
        self.push_inactive_element_snapshots = bool(
            state.get("push_inactive_element_snapshots", True)
        )
        self.progressive_row_cursor = int(state.get("progressive_row_cursor", 0))
        self.access_level = {
            _identity_from_entry(entry["element_id"]): entry["access"]
            for entry in state.get("access_level", [])
        }
        self.Grid_level_snapshot = dict(state.get("grid_level_snapshot") or {})
        self.subgrid_level_snapshots = {
            int(subgrid_id): snapshot
            for subgrid_id, snapshot in (state.get("subgrid_level_snapshots") or {}).items()
        }

    def build_grid(self) -> Dict[str, Any]:
        """
        STEP 1: Recompute the full set of grid cells.
        STEP 2: Rebuild subgrid partitions and reverse cell->subgrid index.
        STEP 3: Reset occupancy for every cell.
        STEP 4: Return topology metadata.
        """

        # STEP 1 - Create full list of grid cells.
        self.grid_cells = [(x, y) for x in range(self.grid_size) for y in range(self.grid_size)]

        # STEP 2 - Reset subgrid maps before rebuilding.
        self.subgrids = {}
        self.cell_to_subgrid = {}

        # STEP 3 - Partition grid into subgrids and build reverse lookup.
        idx = 0
        for row_start in range(0, self.grid_size, self.subgrid_size):
            for col_start in range(0, self.grid_size, self.subgrid_size):
                cells: List[tuple[int, int]] = []
                for x in range(row_start, row_start + self.subgrid_size):
                    for y in range(col_start, col_start + self.subgrid_size):
                        pos = (x, y)
                        cells.append(pos)
                        self.cell_to_subgrid[pos] = idx
                self.subgrids[idx] = cells
                idx += 1

        # STEP 4 - Reset occupancy for every cell.
        self.cell_occupancy = {pos: [] for pos in self.grid_cells}

        # STEP 5 - Return topology metadata.
        return {
            "grid_size": self.grid_size,
            "subgrid_size": self.subgrid_size,
            "total_subgrids": self.total_subgrids,
            "total_cells": len(self.grid_cells),
        }

    def load_elements(self, elements: Iterable[Any]) -> Dict[str, Any]:
        """
        STEP 1: Validate the input container type.
        STEP 2: Validate each element object and enforce unique ids.
        STEP 3: Persist validated list and rebuild element indexes.
        STEP 4: Remove stale agent positions for unloaded agents.
        STEP 5: Return a compact registry summary.
        """

        # STEP 1 - Validate the input container.
        if not isinstance(elements, Iterable) or isinstance(elements, (str, bytes, dict)):
            raise TypeError("elements must be an iterable of element objects")

        # STEP 2 - Validate each element object and enforce unique ids.
        # VARS:
        # - loaded: validated objects in insertion order.
        # - seen_ids: duplicate-protection set.
        loaded: List[Any] = []
        seen_ids: set[Any] = set()

        for element_obj in elements:
            if isinstance(element_obj, dict):
                raise TypeError("elements must be objects, not dictionaries")

            element_id = self._require_element_id(element_obj)
            element_type = self._require_element_type(element_obj)
            self._require_element_active(element_obj)

            if element_id in seen_ids:
                raise ValueError(f"Duplicate element id in input: {element_id}")
            seen_ids.add(element_id)

            if element_type not in {"agent", "generator"}:
                raise ValueError(f"Unsupported element_type '{element_type}' for element id {element_id}")

            loaded.append(element_obj)

        # STEP 3 - Persist list and rebuild all indexes.
        self.elements_list = list(loaded)
        self._rebuild_element_indexes()

        # STEP 4 - Remove stale agent positions for agents no longer loaded.
        valid_agent_ids = set(self.agent_elements.keys())
        for aid in list(self.agent_positions.keys()):
            if aid in valid_agent_ids:
                continue
            pos = self.agent_positions.pop(aid)
            self.cell_occupancy[pos] = [x for x in self.cell_occupancy[pos] if x != aid]

        # STEP 5 - Return registry summary.
        return {
            "element_count": len(self.elements_list),
            "agent_ids": self._sorted_ids(self.agent_elements.keys()),
            "generator_ids": self._sorted_ids(self.generator_elements.keys()),
        }

    def put_agents_in_grid(self, agent_ids: Optional[Iterable[Any]] = None) -> Dict[Any, List[int]]:
        """
        STEP 1: Resolve target agents (explicit subset or all registered agents).
        STEP 2: Keep existing placements or place unplaced agents into free cells.
        STEP 3: Enforce per-cell capacity during placement.
        STEP 4: Return final position map for requested agents.
        """

        # STEP 1 - Resolve target agent id list.
        if agent_ids is None:
            ids_to_place = self._sorted_ids(self.agent_elements.keys())
        else:
            if not isinstance(agent_ids, Iterable) or isinstance(agent_ids, (str, bytes, dict)):
                raise TypeError("agent_ids must be an iterable of agent ids")
            ids_to_place = list(agent_ids)

        # STEP 2 - Place each agent or return existing placement.
        results: Dict[Any, List[int]] = {}
        for aid in ids_to_place:
            if aid not in self.agent_elements:
                raise ValueError(f"Agent {aid} is not present in ABM agent registry")

            if aid in self.agent_positions:
                existing = self._to_list_pos(self.agent_positions[aid])
                if existing is None:
                    raise RuntimeError("Invariant violation: positioned agent has no position")
                results[aid] = existing
                continue

            # STEP 2a - Collect candidate cells under capacity.
            candidates = [pos for pos, occ in self.cell_occupancy.items() if len(occ) < self.cell_capacity]
            if not candidates:
                raise RuntimeError(f"No available cell capacity for agent {aid}")

            # STEP 2b - Randomly assign one candidate cell and persist occupancy/position.
            pos = self._rng.choice(candidates)
            self.cell_occupancy[pos].append(aid)
            self.agent_positions[aid] = pos

            placed = self._to_list_pos(pos)
            if placed is None:
                raise RuntimeError("Invariant violation: generated position is None")
            results[aid] = placed

        # STEP 3 - Return map of placed/existing positions.
        return results

    def set_subgrid_feature(
        self,
        feature_name: str,
        value: Any,
        subgrid_id: Optional[int] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """
        STEP 1: Validate feature name.
        STEP 2: Resolve update scope (single subgrid or all subgrids).
        STEP 3: Apply feature assignment(s).
        STEP 4: Return updated feature blocks for affected subgrids.
        """

        # STEP 1 - Validate feature name.
        if not isinstance(feature_name, str) or not feature_name.strip():
            raise ValueError("feature_name must be a non-empty string")
        feature_name = feature_name.strip()
        if feature_name in {"subgrid_colour", "agent_ids"}:
            raise ValueError(
                f"{feature_name} is a runtime-owned subgrid attribute"
            )

        # STEP 2 - Resolve update target(s): one subgrid or all subgrids.
        if subgrid_id is None:
            updated_ids = sorted(self.subgrid_features.keys())
        else:
            sid = int(subgrid_id)
            if not self._valid_subgrid(sid):
                raise ValueError(f"Invalid subgrid id: {subgrid_id}")
            updated_ids = [sid]

        # STEP 3 - Apply feature assignment.
        for sid in updated_ids:
            self.subgrid_features[sid][feature_name] = value

        # STEP 4 - Return updated feature views.
        return {sid: dict(self.subgrid_features[sid]) for sid in updated_ids}

    def set_element_active(self, element_id: Any, element_active: bool) -> None:
        """
        STEP 1: Validate target element and requested active value.
        STEP 2: Update the element object and ABM state mirror.
        """

        # STEP 1 - Validate requested active value and element existence.
        if not isinstance(element_active, bool):
            raise TypeError("element_active must be bool")
        if element_id not in self.element_index:
            raise ValueError(f"Element {element_id} not found.")

        # STEP 2 - Apply active state directly on object and ABM mirror map.
        element_obj = self.element_index[element_id]
        setattr(element_obj, "element_active", element_active)
        self.element_states[element_id] = element_active
        update_active_fn = getattr(element_obj, "update_element_active_to_json_task", None)
        if callable(update_active_fn):
            update_active_fn(element_active)
        elif isinstance(getattr(element_obj, "json_task", None), dict):
            element_obj.json_task["element_active"] = element_active

    def move_agents(
        self,
        move_plan: Dict[Any, tuple[int, int]],
        decision_point: Optional[int] = None,
        tick: Optional[int] = None,
    ) -> Dict[Any, Dict[str, Any]]:
        """
        STEP 1: Validate move plan and optional temporal overrides.
        STEP 2: Validate all requested moves before mutating state.
        STEP 3: Pre-check projected occupancy against cell capacity.
        STEP 4: Apply moves and emit movement events.
        STEP 5: Return move events keyed by agent id.
        """

        # STEP 1 - Validate move plan container.
        if not isinstance(move_plan, dict):
            raise TypeError("move_plan must be dict[agent_id, (x, y)]")

        # STEP 2 - Optionally update temporal clock.
        if decision_point is not None:
            self.temporal["decision_point"] = int(decision_point)
        if tick is not None:
            self.temporal["tick"] = int(tick)

        # STEP 3 - Validate all moves first (fail-fast before mutation).
        # VARS:
        # - normalized_moves: [(agent_id, current_pos, target_pos)]
        normalized_moves: List[Tuple[Any, tuple[int, int], tuple[int, int]]] = []
        for aid, target in move_plan.items():
            if aid not in self.agent_elements:
                raise ValueError(f"Agent {aid} not in ABM registry.")
            if aid not in self.agent_positions:
                raise ValueError(f"Agent {aid} has no grid position.")
            if not bool(getattr(self.agent_elements[aid], "element_active", False)):
                raise ValueError(f"Agent {aid} is inactive and cannot move.")
            if not self._valid_position(target):
                raise ValueError(f"Target position is invalid: {target}")

            current = self.agent_positions[aid]
            target_pos = (int(target[0]), int(target[1]))
            normalized_moves.append((aid, current, target_pos))

        # STEP 4 - Capacity pre-check using projected occupancy.
        projected = {pos: len(occ) for pos, occ in self.cell_occupancy.items()}
        for aid, current, target_pos in normalized_moves:
            if current == target_pos:
                continue
            projected[current] -= 1
            projected[target_pos] += 1
            if projected[target_pos] > self.cell_capacity:
                raise ValueError(f"Target cell has reached capacity for agent {aid}: {target_pos}")

        # STEP 5 - Apply validated moves and emit movement events.
        events: Dict[Any, Dict[str, Any]] = {}
        for aid, current, target_pos in normalized_moves:
            from_subgrid = self.cell_to_subgrid[current]
            to_subgrid = self.cell_to_subgrid[target_pos]

            if current != target_pos:
                self.cell_occupancy[current] = [x for x in self.cell_occupancy[current] if x != aid]
                self.cell_occupancy[target_pos].append(aid)
                self.agent_positions[aid] = target_pos

            event = {
                "agent_id": aid,
                "from": self._to_list_pos(current),
                "to": self._to_list_pos(target_pos),
                "from_subgrid": from_subgrid,
                "to_subgrid": to_subgrid,
                "decision_point": self.temporal.get("decision_point"),
                "tick": self.temporal.get("tick"),
            }
            self.movement_history.append(event)
            events[aid] = event

        # STEP 6 - Return move events keyed by agent id.
        return events

    def set_subgrid_colors(self, updates: List[Dict[str, Any]]) -> Dict[int, str]:
        """
        STEP 1: Validate color update collection.
        STEP 2: Apply each operation through color dispatcher.
        STEP 3: Return latest subgrid color map.
        """

        # STEP 1 - Validate update collection type.
        if not isinstance(updates, list):
            raise TypeError("updates must be list[dict]")

        # STEP 2 - Apply each color operation.
        for item in updates:
            self._apply_color_update(item)

        # STEP 3 - Return latest color map.
        return dict(self.subgrid_colors)

    def build_abm_system_snapshot(
        self,
        decision_point: Optional[int] = None,
        tick: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        STEP 1: Optionally advance temporal clock.
        STEP 2: Serialize agents with spatial fields.
        STEP 3: Serialize generators (non-spatial payload).
        STEP 4: Serialize subgrid state (cells, occupants, colors, features).
        STEP 5: Assemble complete ABM snapshot document.
        STEP 6: Persist and return the latest full snapshot.
        """

        # STEP 1 - Optionally advance temporal clock.
        if decision_point is not None:
            self.temporal["decision_point"] = int(decision_point)
        if tick is not None:
            self.temporal["tick"] = int(tick)

        # STEP 2 - Build serialized agent payload including spatial fields.
        agents_payload: List[Dict[str, Any]] = []
        for aid in self._sorted_ids(self.agent_elements.keys()):
            agent_obj = self.agent_elements[aid]
            serialized = self._serialize_element(agent_obj)
            pos = self.agent_positions.get(aid)
            serialized["position"] = self._to_list_pos(pos) if pos is not None else None
            serialized["subgrid"] = self.cell_to_subgrid[pos] if pos is not None else None
            agents_payload.append(serialized)

        # STEP 3 - Build serialized generator payload (non-spatial).
        generators_payload = [
            self._serialize_element(self.generator_elements[gid])
            for gid in self._sorted_ids(self.generator_elements.keys())
        ]

        # STEP 4 - Build subgrid payload including occupants/colors/features.
        subgrids_payload: Dict[int, Dict[str, Any]] = {}
        for sid, cells in self.subgrids.items():
            occupants = sorted(
                [aid for cell in cells for aid in self.cell_occupancy[cell]],
                key=lambda x: f"{type(x).__name__}:{x}",
            )
            subgrids_payload[sid] = {
                "cells": [self._to_list_pos(cell) for cell in cells],
                "occupants": occupants,
                "color": self.subgrid_colors[sid],
                "features": dict(self.subgrid_features[sid]),
            }

        # STEP 5 - Assemble full snapshot document.
        snapshot = {
            "abm_id": self.id,
            "temporal": dict(self.temporal),
            "grid": {
                "grid_size": self.grid_size,
                "subgrid_size": self.subgrid_size,
                "subgrids_per_dim": self.subgrids_per_dim,
                "total_subgrids": self.total_subgrids,
                "cell_capacity": self.cell_capacity,
            },
            "elements": {
                "agents": agents_payload,
                "generators": generators_payload,
            },
            "subgrids": subgrids_payload,
            "subgrid_colors": dict(self.subgrid_colors),
            "subgrid_features": {sid: dict(features) for sid, features in self.subgrid_features.items()},
            "movement_history": list(self.movement_history),
        }

        # STEP 6 - Persist and return latest full snapshot.
        self.Grid_level_snapshot = snapshot
        return snapshot

    def build_subgrid_snapshot(
        self,
        subgrid_id: int,
        decision_point: Optional[int] = None,
        tick: Optional[int] = None,
        include_adjacent: bool = True,
    ) -> Dict[str, Any]:
        """
        STEP 1: Optionally advance temporal clock.
        STEP 2: Validate target subgrid id.
        STEP 3: Collect local cells and occupants.
        STEP 4: Serialize local agents for that subgrid.
        STEP 5: Optionally include adjacent-subgrid summary context.
        STEP 6: Assemble, persist, and return subgrid-scoped snapshot.
        """

        # STEP 1 - Optionally update temporal clock.
        if decision_point is not None:
            self.temporal["decision_point"] = int(decision_point)
        if tick is not None:
            self.temporal["tick"] = int(tick)

        # STEP 2 - Validate and normalize target subgrid id.
        sid = int(subgrid_id)
        if not self._valid_subgrid(sid):
            raise ValueError(f"Invalid subgrid id: {subgrid_id}")

        # STEP 3 - Collect local cell list and occupants.
        cells = self.subgrids[sid]
        occupants = sorted(
            [aid for cell in cells for aid in self.cell_occupancy[cell]],
            key=lambda x: f"{type(x).__name__}:{x}",
        )

        # STEP 4 - Build local agent payload (only agents occupying this subgrid).
        agents_payload: List[Dict[str, Any]] = []
        for aid in occupants:
            agent_obj = self.agent_elements.get(aid)
            if agent_obj is None:
                continue
            serialized = self._serialize_element(agent_obj)
            pos = self.agent_positions.get(aid)
            serialized["position"] = self._to_list_pos(pos) if pos is not None else None
            serialized["subgrid"] = sid
            agents_payload.append(serialized)

        # STEP 5 - Optionally build adjacent subgrid summary blocks.
        adjacent_payload: List[Dict[str, Any]] = []
        if include_adjacent:
            for adj_sid in self._adjacent_subgrids(sid, include_self=False):
                adjacent_payload.append(
                    {
                        "subgrid": adj_sid,
                        "color": self.subgrid_colors[adj_sid],
                        "features": dict(self.subgrid_features[adj_sid]),
                    }
                )

        # STEP 6 - Assemble subgrid-scoped snapshot.
        snapshot = {
            "abm_id": self.id,
            "temporal": dict(self.temporal),
            "grid": {
                "grid_size": self.grid_size,
                "subgrid_size": self.subgrid_size,
                "subgrids_per_dim": self.subgrids_per_dim,
                "total_subgrids": self.total_subgrids,
            },
            "subgrid": sid,
            "cells": [self._to_list_pos(cell) for cell in cells],
            "occupants": occupants,
            "color": self.subgrid_colors[sid],
            "features": dict(self.subgrid_features[sid]),
            "agents": agents_payload,
            "adjacent_subgrids": adjacent_payload,
        }

        # STEP 7 - Persist and return latest subgrid snapshot.
        self.subgrid_level_snapshots[sid] = snapshot
        return snapshot

    def _visible_agent_ids_for_observer(self, observer_id: Any, include_self: bool = False) -> set[Any]:
        visible_ids = {
            agent_id
            for agent_id, agent_obj in self.agent_elements.items()
            if bool(getattr(agent_obj, "element_active", False))
        }
        if include_self and observer_id in self.agent_elements:
            visible_ids.add(observer_id)
        return visible_ids

    def _filter_abm_snapshot_for_observer(
        self,
        snapshot: Any,
        observer_id: Any,
        include_self: bool = False,
    ) -> Any:
        """Hide inactive Agents without mutating the internal ABM snapshot."""
        if not isinstance(snapshot, dict):
            return snapshot

        visible_agent_ids = self._visible_agent_ids_for_observer(
            observer_id=observer_id,
            include_self=include_self,
        )
        filtered = dict(snapshot)

        elements_block = snapshot.get("elements")
        if isinstance(elements_block, dict):
            filtered_elements = dict(elements_block)
            agents_payload = elements_block.get("agents", [])
            if isinstance(agents_payload, list):
                filtered_elements["agents"] = [
                    dict(agent_payload)
                    for agent_payload in agents_payload
                    if isinstance(agent_payload, dict) and agent_payload.get("id") in visible_agent_ids
                ]
            filtered["elements"] = filtered_elements

        agents_payload = snapshot.get("agents")
        if isinstance(agents_payload, list):
            filtered["agents"] = [
                dict(agent_payload)
                for agent_payload in agents_payload
                if isinstance(agent_payload, dict) and agent_payload.get("id") in visible_agent_ids
            ]

        occupants = snapshot.get("occupants")
        if isinstance(occupants, list):
            filtered["occupants"] = [
                occupant_id
                for occupant_id in occupants
                if occupant_id in visible_agent_ids
            ]

        subgrids_block = snapshot.get("subgrids")
        if isinstance(subgrids_block, dict):
            filtered_subgrids: dict[Any, Any] = {}
            for subgrid_id, subgrid_payload in subgrids_block.items():
                if not isinstance(subgrid_payload, dict):
                    filtered_subgrids[subgrid_id] = subgrid_payload
                    continue
                cloned_payload = dict(subgrid_payload)
                subgrid_occupants = subgrid_payload.get("occupants", [])
                if isinstance(subgrid_occupants, list):
                    cloned_payload["occupants"] = [
                        occupant_id
                        for occupant_id in subgrid_occupants
                        if occupant_id in visible_agent_ids
                    ]
                filtered_subgrids[subgrid_id] = cloned_payload
            filtered["subgrids"] = filtered_subgrids

        movement_history = snapshot.get("movement_history")
        if isinstance(movement_history, list):
            filtered["movement_history"] = [
                dict(event)
                for event in movement_history
                if isinstance(event, dict) and event.get("agent_id") in visible_agent_ids
            ]

        return filtered

    def _build_observer_abm_payload(
        self,
        element_id: Any,
        access_value: Any | None = None,
    ) -> Any:
        if access_value is None:
            access_value = self.access_level.get(
                element_id,
                {"scope": "dynamic_subgrid", "include_adjacent": False},
            )

        scope, subgrid_id = self._resolve_access_scope(element_id, access_value)
        target_obj = self._resolve_element_target(element_id, access_value)
        observer_id = getattr(target_obj, "id", element_id)
        include_adjacent = bool(
            isinstance(access_value, Mapping)
            and access_value.get("include_adjacent", False)
        ) or (
            isinstance(access_value, str)
            and access_value.strip().lower() == "personal_adjacent"
        )

        if scope == "sender_local":
            if self._require_element_type(target_obj) != "generator":
                return None
            return self._build_generator_sender_local_payload(target_obj)
        if scope == "abm":
            raw_payload = self.build_abm_system_snapshot()
            visible_payload = self._filter_abm_snapshot_for_observer(
                raw_payload,
                observer_id=observer_id,
            )
            return project_abm_prompt_snapshot(
                visible_payload,
                access_scope="full",
            )
        elif scope == "none":
            return None
        elif scope == "dynamic_subgrid":
            if self._require_element_type(target_obj) != "agent":
                return None
            else:
                agent_position = self.agent_positions.get(observer_id)
                if agent_position is None:
                    return None
                else:
                    subgrid_for_agent = self.cell_to_subgrid.get(agent_position)
                    if subgrid_for_agent is None or not self._valid_subgrid(int(subgrid_for_agent)):
                        return None
                    else:
                        raw_payload = self.build_subgrid_snapshot(
                            subgrid_id=int(subgrid_for_agent),
                            include_adjacent=include_adjacent,
                        )
        else:
            if self._require_element_type(target_obj) != "agent":
                raise ValueError("Subgrid snapshot scope is only valid for agent elements")
            raw_payload = self.build_subgrid_snapshot(
                subgrid_id=subgrid_id,
                include_adjacent=include_adjacent,
            )
        visible_payload = self._filter_abm_snapshot_for_observer(
            raw_payload,
            observer_id=observer_id,
        )
        return project_abm_prompt_snapshot(
            visible_payload,
            access_scope="personal",
            include_adjacent=include_adjacent,
        )

    def _build_generator_sender_local_payload(self, generator_obj: Any) -> Any:
        """Project one current Agent-local snapshot per unique pending sender.

        Reads a detached authoritative pending snapshot, never the mutable
        json_task compatibility view. Deduplicates senders by
        typed identity preserving first-occurrence order, and resolves one
        personal snapshot per sender. Generator or unavailable senders keep a
        ``snapshot: null`` row so no sender is silently dropped.
        """
        memory = generator_obj.pending_inbound_snapshot()
        sender_rows: List[Dict[str, Any]] = []
        seen: set = set()
        for record in memory:
            if not isinstance(record, dict):
                continue
            sender_id = record.get("sender_id")
            try:
                identity = _element_identity_key(sender_id)
            except TypeError:
                identity = (type(sender_id).__name__, repr(sender_id))
            if identity in seen:
                continue
            seen.add(identity)
            sender_rows.append(
                {
                    "sender_id": sender_id,
                    "sender_kind": str(record.get("sender_kind") or "element"),
                    "snapshot": self.build_agent_local_snapshot(sender_id),
                }
            )
        if not sender_rows:
            return None
        return {
            "access_scope": "sender_local_batch",
            "sender_snapshots": sender_rows,
        }

    def build_agent_local_snapshot(self, agent_id: Any) -> Any:
        """Build the current personal ABM view for one active, positioned Agent."""
        if agent_id is None:
            return None
        agent_obj = self.agent_elements.get(agent_id)
        if agent_obj is None or not bool(getattr(agent_obj, "element_active", False)):
            return None
        if agent_id not in self.agent_positions:
            return None
        return self._build_observer_abm_payload(
            element_id=agent_id,
            access_value={
                "scope": "dynamic_subgrid",
                "include_adjacent": False,
            },
        )

    def resolve_generator_snapshot(
        self,
        generator_id: Any,
        access_mode: Any,
        sender_id: Any = None,
    ) -> Any:
        """Resolve fresh Generator ABM context at activation time."""
        generator_obj = self.generator_elements.get(generator_id)
        if generator_obj is None or not bool(
            getattr(generator_obj, "element_active", False)
        ):
            return None
        mode = _generator_main_runtime.normalize_generator_abm_access(
            access_mode
        )
        if mode == "all":
            return self._build_observer_abm_payload(
                element_id=generator_id,
                access_value="abm",
            )
        if mode == "local":
            return self.build_agent_local_snapshot(sender_id)
        return None

    def _sorted_ids(self, ids: Iterable[Any]) -> List[Any]:
        """
        STEP 1: Sort mixed-type ids deterministically by type and value string.
        """

        # STEP 1 - Sort mixed-type ids deterministically by type+string representation.
        return sorted(list(ids), key=lambda x: f"{type(x).__name__}:{x}")

    def _require_element_id(self, element_obj: Any) -> Any:
        """
        STEP 1: Validate `.id` presence.
        STEP 2: Reject `None` ids.
        STEP 3: Return validated id.
        """

        # STEP 1 - Enforce .id presence on the object.
        if not hasattr(element_obj, "id"):
            raise ValueError("Element object must expose .id")

        # STEP 2 - Reject None ids.
        element_id = getattr(element_obj, "id")
        if element_id is None:
            raise ValueError("Element id cannot be None")

        # STEP 3 - Return validated id value.
        return element_id

    def _require_element_type(self, element_obj: Any) -> str:
        """
        STEP 1: Validate `.element_type` presence.
        STEP 2: Normalize to lowercase non-empty string.
        STEP 3: Return normalized type value.
        """

        # STEP 1 - Enforce .element_type presence.
        if not hasattr(element_obj, "element_type"):
            raise ValueError("Element object must expose .element_type")

        # STEP 2 - Normalize and validate non-empty string value.
        element_type = str(getattr(element_obj, "element_type", "")).strip().lower()
        if not element_type:
            raise ValueError("element_type cannot be empty")

        # STEP 3 - Return normalized element type.
        return element_type

    def _require_element_active(self, element_obj: Any) -> bool:
        """
        STEP 1: Validate `.element_active` presence.
        STEP 2: Enforce bool type.
        STEP 3: Return validated value.
        """

        # STEP 1 - Enforce .element_active presence.
        if not hasattr(element_obj, "element_active"):
            raise ValueError("Element object must expose .element_active")

        # STEP 2 - Enforce bool type.
        active = getattr(element_obj, "element_active")
        if not isinstance(active, bool):
            raise ValueError("element_active must be bool")

        # STEP 3 - Return validated active value.
        return active

    def _rebuild_element_indexes(self) -> None:
        """
        STEP 1: Reset all element indexes/maps.
        STEP 2: Re-index each loaded element and mirror active state.
        STEP 3: Split elements into agent and generator indexes.
        """

        # STEP 1 - Reset all element indexes.
        self.element_index = {}
        self.agent_elements = {}
        self.generator_elements = {}

        # STEP 2 - Rebuild global and type-specific indexes from elements_list.
        for element_obj in self.elements_list:
            element_id = self._require_element_id(element_obj)
            element_type = self._require_element_type(element_obj)
            active = self._require_element_active(element_obj)

            if element_id in self.element_index:
                raise ValueError(f"Duplicate element id in registry: {element_id}")

            self.element_index[element_id] = element_obj
            self.element_states[element_id] = active

            if element_type == "agent":
                self.agent_elements[element_id] = element_obj
            elif element_type == "generator":
                self.generator_elements[element_id] = element_obj
            else:
                raise ValueError(f"Unsupported element_type '{element_type}'")

    def _serialize_element(self, element_obj: Any) -> Dict[str, Any]:
        """
        STEP 1: Build stable JSON-friendly summary for one element object.
        """

        # STEP 1 - Extract a stable, JSON-friendly summary of one element object.
        return {
            "id": self._require_element_id(element_obj),
            "element_type": self._require_element_type(element_obj),
            "element_active": bool(getattr(element_obj, "element_active", False)),
            "narrative": str(getattr(element_obj, "narrative", "")),
            "state": getattr(element_obj, "state", None),
        }

    def _valid_subgrid(self, subgrid_id: int) -> bool:
        """
        STEP 1: Return True only for in-range integer subgrid ids.
        """

        # STEP 1 - Return True only for in-range integer subgrid ids.
        return isinstance(subgrid_id, int) and 0 <= subgrid_id < self.total_subgrids

    def _valid_position(self, pos: Any) -> bool:
        """
        STEP 1: Validate coordinate container shape.
        STEP 2: Validate coordinate types and bounds.
        STEP 3: Return True/False validity result.
        """

        # STEP 1 - Validate tuple/list shape.
        if not isinstance(pos, (tuple, list)) or len(pos) != 2:
            return False

        # STEP 2 - Validate coordinate types and bounds.
        x, y = pos
        if not isinstance(x, int) or not isinstance(y, int):
            return False
        return 0 <= x < self.grid_size and 0 <= y < self.grid_size

    def _to_list_pos(self, pos: Optional[tuple[int, int]]) -> Optional[List[int]]:
        """
        STEP 1: Convert tuple position to JSON-safe list format.
        STEP 2: Preserve None for missing positions.
        """

        # STEP 1 - Convert tuple coordinates to JSON-safe list coordinates.
        if pos is None:
            return None
        return [int(pos[0]), int(pos[1])]

    def _adjacent_subgrids(self, subgrid_id: int, include_self: bool = True) -> List[int]:
        """
        STEP 1: Convert subgrid id to row/column coordinates.
        STEP 2: Collect valid orthogonal neighbor subgrid ids.
        STEP 3: Optionally include the center subgrid.
        STEP 4: Return adjacency list.
        """

        # STEP 1 - Convert subgrid id to row/column index in subgrid matrix.
        row = subgrid_id // self.subgrids_per_dim
        col = subgrid_id % self.subgrids_per_dim
        out: List[int] = []

        # STEP 2 - Add orthogonal neighbors (left/right/up/down) when valid.
        if col > 0:
            out.append(subgrid_id - 1)
        if col < self.subgrids_per_dim - 1:
            out.append(subgrid_id + 1)
        if row > 0:
            out.append(subgrid_id - self.subgrids_per_dim)
        if row < self.subgrids_per_dim - 1:
            out.append(subgrid_id + self.subgrids_per_dim)

        # STEP 3 - Optionally include the center subgrid itself.
        if include_self:
            out.append(subgrid_id)
        return out

    def _set_all_colors(self, color: str) -> None:
        """
        STEP 1: Assign one color value to every subgrid.
        """

        # STEP 1 - Assign one color to every subgrid.
        for sid in self.subgrid_colors:
            self.subgrid_colors[sid] = color

    def _set_row_color(self, row_idx: int, color: str) -> None:
        """
        STEP 1: Validate row index.
        STEP 2: Apply color to each subgrid in that row.
        """

        # STEP 1 - Validate row index bounds.
        if not isinstance(row_idx, int) or row_idx < 0 or row_idx >= self.subgrids_per_dim:
            raise ValueError(f"Invalid row index: {row_idx}")

        # STEP 2 - Color each subgrid in the row.
        for col in range(self.subgrids_per_dim):
            sid = row_idx * self.subgrids_per_dim + col
            self.subgrid_colors[sid] = color

    def _set_column_color(self, col_idx: int, color: str) -> None:
        """
        STEP 1: Validate column index.
        STEP 2: Apply color to each subgrid in that column.
        """

        # STEP 1 - Validate column index bounds.
        if not isinstance(col_idx, int) or col_idx < 0 or col_idx >= self.subgrids_per_dim:
            raise ValueError(f"Invalid column index: {col_idx}")

        # STEP 2 - Color each subgrid in the column.
        for row in range(self.subgrids_per_dim):
            sid = row * self.subgrids_per_dim + col_idx
            self.subgrid_colors[sid] = color

    def _set_region_color(
        self,
        start_row: int,
        start_col: int,
        end_row: int,
        end_col: int,
        color: str,
    ) -> None:
        """
        STEP 1: Validate region coordinate types and ordering.
        STEP 2: Validate region bounds within the subgrid matrix.
        STEP 3: Apply color to every subgrid in the rectangular region.
        """

        # STEP 1 - Validate coordinate types and ordering.
        bounds = [start_row, start_col, end_row, end_col]
        if not all(isinstance(v, int) for v in bounds):
            raise ValueError("Region coordinates must be integers")
        if start_row > end_row or start_col > end_col:
            raise ValueError("Region start must be <= region end")

        # STEP 2 - Validate region bounds against subgrid matrix dimensions.
        if (
            start_row < 0
            or start_col < 0
            or end_row >= self.subgrids_per_dim
            or end_col >= self.subgrids_per_dim
        ):
            raise ValueError("Region coordinates out of range")

        # STEP 3 - Color all subgrids in the rectangular region.
        for row in range(start_row, end_row + 1):
            for col in range(start_col, end_col + 1):
                sid = row * self.subgrids_per_dim + col
                self.subgrid_colors[sid] = color

    def _apply_color_update(self, update: Dict[str, Any]) -> None:
        """
        STEP 1: Validate update envelope and shared color value.
        STEP 2: Dispatch to color operation handler by `type`.
        STEP 3: Update progressive cursor when progressive mode is used.
        """

        # STEP 1 - Validate update envelope and shared color field.
        if not isinstance(update, dict):
            raise ValueError("Each color update must be a dictionary")

        op_type = update.get("type")
        color = update.get("color", self.default_color)
        if not isinstance(color, str) or not color.strip():
            raise ValueError("Color value must be a non-empty string")

        # STEP 2 - Dispatch operation by type.
        if op_type == "all":
            self._set_all_colors(color)
            self.progressive_row_cursor = 0
        elif op_type == "subgrid":
            sid = update.get("index")
            if sid is None:
                raise ValueError("subgrid color update requires 'index'")
            sid = int(sid)
            if not self._valid_subgrid(sid):
                raise ValueError(f"Invalid subgrid index: {sid}")
            self.subgrid_colors[sid] = color
        elif op_type == "row":
            index = update.get("index")
            if index is None:
                raise ValueError("row color update requires 'index'")
            self._set_row_color(int(index), color)
        elif op_type == "column":
            index = update.get("index")
            if index is None:
                raise ValueError("column color update requires 'index'")
            self._set_column_color(int(index), color)
        elif op_type == "region":
            coords = update.get("coordinates")
            if not isinstance(coords, list) or len(coords) != 4:
                raise ValueError("Region update requires coordinates: [start_row, start_col, end_row, end_col]")
            self._set_region_color(int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3]), color)
        elif op_type == "progressive_row":
            if self.progressive_row_cursor < self.subgrids_per_dim:
                self._set_row_color(self.progressive_row_cursor, color)
                self.progressive_row_cursor += 1
        else:
            raise ValueError(
                "Unsupported color update type. Use one of: all, subgrid, row, column, region, progressive_row"
            )

    def _resolve_access_scope(self, element_id: Any, access_value: Any) -> Tuple[str, Optional[int]]:
        """
        STEP 1: Resolve string-based access values.
        STEP 2: Resolve dict-based access values (abm/subgrid/dynamic/none).
        STEP 3: Validate subgrid ids when subgrid scope is requested.
        STEP 4: Raise error for unsupported access definitions.
        """

        # STEP 1 - Resolve simple string scope values.
        if isinstance(access_value, str):
            normalized = str(access_value).strip().lower()
            normalized = {
                "all": "abm",
                "full": "abm",
                "local": "sender_local",
            }.get(normalized, normalized)
            if normalized in {
                "abm",
                "none",
                "dynamic_subgrid",
                "personal",
                "personal_adjacent",
                "sender_local",
            }:
                if normalized in {"personal", "personal_adjacent"}:
                    normalized = "dynamic_subgrid"
                return normalized, None
            raise ValueError(f"Invalid access scope for {element_id}: {access_value}")

        # STEP 2 - Resolve dict-based scope values.
        if isinstance(access_value, dict):
            scope = str(access_value.get("scope", "")).strip().lower()
            scope = {
                "all": "abm",
                "full": "abm",
                "local": "sender_local",
            }.get(scope, scope)
            if scope in {
                "abm",
                "none",
                "dynamic_subgrid",
                "personal",
                "personal_adjacent",
                "sender_local",
            }:
                if scope in {"personal", "personal_adjacent"}:
                    scope = "dynamic_subgrid"
                return scope, None
            if scope == "subgrid":
                subgrid_id = access_value.get("subgrid_id")
                if subgrid_id is None:
                    raise ValueError(f"subgrid access for {element_id} requires 'subgrid_id'")
                sid = int(subgrid_id)
                if not self._valid_subgrid(sid):
                    raise ValueError(f"Invalid subgrid id in access map for {element_id}: {sid}")
                return "subgrid", sid

        # STEP 3 - Reject unsupported access definitions.
        raise ValueError(f"Invalid access map value for {element_id}: {access_value}")

    def _resolve_element_target(self, element_id: Any, access_value: Any) -> Any:
        """
        STEP 1: Resolve target from ABM element index by id.
        STEP 2: Resolve explicit object from access config when provided.
        STEP 3: Accept direct object key when updater method exists.
        STEP 4: Raise error if no target can be resolved.
        """

        # STEP 1 - Resolve from ABM element index by element id.
        if element_id in self.element_index:
            return self.element_index[element_id]

        # STEP 2 - Resolve explicit object from access config.
        if isinstance(access_value, dict) and "element" in access_value:
            return access_value["element"]

        # STEP 3 - Accept direct element object key if it exposes snapshot update method.
        if hasattr(element_id, "update_ABM_snapshot_to_json_task"):
            return element_id

        # STEP 4 - Fail when no resolution path exists.
        raise ValueError(f"Cannot resolve target element for id/key: {element_id}")

    def push_ABM_snapshots_to_elements(
        self,
        element_ids: Optional[Iterable[Any]] = None,
        decision_point: Optional[int] = None,
        tick: Optional[int] = None,
    ) -> Dict[Any, Any]:
        """
        STEP 1: Optionally advance temporal clock.
        STEP 2: Resolve target element ids for push operation.
        STEP 3: For each target, resolve access scope and payload type.
        STEP 4: Push snapshot payload via element updater method.
        STEP 5: Return push results keyed by element id.
        """

        # STEP 1 - Optionally update temporal clock.
        if decision_point is not None:
            self.temporal["decision_point"] = int(decision_point)
        if tick is not None:
            self.temporal["tick"] = int(tick)

        # STEP 2 - Resolve target elements to push.
        if element_ids is None:
            targets = list(self.access_level.keys())
        else:
            if not isinstance(element_ids, Iterable) or isinstance(element_ids, (str, bytes, dict)):
                raise TypeError("element_ids must be an iterable when provided")
            targets = list(element_ids)

        # STEP 3 - For each target, compute scope, payload, and call target updater.
        pushed: Dict[Any, Any] = {}

        for element_id in targets:
            if element_id not in self.access_level:
                raise ValueError(f"Missing access level for element: {element_id}")

            access_value = self.access_level[element_id]
            target_obj = self._resolve_element_target(element_id, access_value)
            if not hasattr(target_obj, "update_ABM_snapshot_to_json_task"):
                raise ValueError(
                    f"Element {element_id} does not expose update_ABM_snapshot_to_json_task(snapshot)"
                )

            target_is_inactive = not bool(getattr(target_obj, "element_active", True))
            payload = self._build_observer_abm_payload(
                element_id=element_id,
                access_value=access_value,
            )

            should_push_inactive = bool(
                getattr(target_obj, "push_inactive_snapshots", self.push_inactive_element_snapshots)
            )

            if target_is_inactive and not should_push_inactive:
                pushed[element_id] = {"pushed": False, "reason": "inactive_push_disabled"}
                continue

            # Temporal and lifecycle controls remain private runtime state; they
            # are not part of the prompt-facing ABM snapshot schema.
            setattr(target_obj, "ABM_snapshot_temporal", dict(self.temporal))
            target_position = self.agent_positions.get(
                getattr(target_obj, "id", element_id)
            )
            target_subgrid = (
                self.cell_to_subgrid.get(target_position)
                if target_position is not None
                else None
            )
            spatial_state: dict[str, Any] = {}
            if target_subgrid is not None:
                spatial_state = {
                    "subgrid_id": int(target_subgrid),
                    "attributes": {
                        "subgrid_colour": self.subgrid_colors[int(target_subgrid)]
                    },
                }
            setattr(target_obj, "ABM_snapshot_spatial", spatial_state)
            lifecycle_runtime = getattr(target_obj, "lifecycle_runtime", None)
            if lifecycle_runtime is not None and hasattr(
                lifecycle_runtime, "export_state"
            ):
                lifecycle_state = dict(lifecycle_runtime.export_state())
            else:
                lifecycle_state = {
                    "element_active": not target_is_inactive,
                    "terminal": False,
                    "status": "inactive" if target_is_inactive else "active",
                }
            json_task = getattr(target_obj, "json_task", None)
            if isinstance(json_task, dict):
                json_task["lifecycle_state"] = lifecycle_state

            pushed[element_id] = target_obj.update_ABM_snapshot_to_json_task(payload)

        return pushed


    def progress_ABM(
        self,
        commands: Dict[str, Any],
        decision_point: Optional[int] = None,
        tick: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        STEP 1: Validate command envelope and optional temporal inputs.
        STEP 2: Apply feature, color, and state updates.
        STEP 3: Apply movement updates when provided.
        STEP 4: Rebuild snapshots (full + optional subgrid scope).
        STEP 5: Optionally push snapshots to registered elements.
        STEP 6: Return consolidated run summary.
        """

        # STEP 1 - Validate command envelope and optional temporal updates.
        if not isinstance(commands, dict):
            raise TypeError("commands must be a dictionary")

        if decision_point is not None:
            self.temporal["decision_point"] = int(decision_point)
        if tick is not None:
            self.temporal["tick"] = int(tick)

        # STEP 2 - Apply feature updates.
        features_cmd = commands.get("features", [])
        if not isinstance(features_cmd, list):
            raise TypeError("commands['features'] must be list[dict]")
        for feature_cmd in features_cmd:
            if not isinstance(feature_cmd, dict):
                raise TypeError("Each feature command must be a dict")
            if "feature_name" not in feature_cmd:
                raise ValueError("Each feature command requires 'feature_name'")
            self.set_subgrid_feature(
                feature_name=feature_cmd["feature_name"],
                value=feature_cmd.get("value"),
                subgrid_id=feature_cmd.get("subgrid_id"),
            )

        # STEP 3 - Apply color updates.
        colors_cmd = commands.get("colors", [])
        if not isinstance(colors_cmd, list):
            raise TypeError("commands['colors'] must be list[dict]")
        if colors_cmd:
            self.set_subgrid_colors(colors_cmd)

        # STEP 4 - Apply element state updates.
        states_cmd = commands.get("states", [])
        if not isinstance(states_cmd, list):
            raise TypeError("commands['states'] must be list[dict]")
        for state_cmd in states_cmd:
            if not isinstance(state_cmd, dict):
                raise TypeError("Each state command must be a dict")
            if "element_id" not in state_cmd or "element_active" not in state_cmd:
                raise ValueError("Each state command requires 'element_id' and 'element_active'")
            self.set_element_active(
                element_id=state_cmd["element_id"],
                element_active=state_cmd["element_active"],
            )

        # STEP 5 - Apply movement updates (agents only).
        moves_cmd = commands.get("moves")
        move_events: Dict[Any, Dict[str, Any]] = {}
        if moves_cmd is not None:
            move_events = self.move_agents(
                move_plan=moves_cmd,
                decision_point=self.temporal.get("decision_point"),
                tick=self.temporal.get("tick"),
            )

        # STEP 6 - Rebuild full system snapshot.
        full_snapshot = self.build_abm_system_snapshot()

        # STEP 7 - Optionally build specific subgrid snapshots.
        snapshot_subgrids = commands.get("snapshot_subgrids", [])
        if not isinstance(snapshot_subgrids, list):
            raise TypeError("commands['snapshot_subgrids'] must be list[int]")
        subgrid_snapshots: Dict[int, Dict[str, Any]] = {}
        for sid in snapshot_subgrids:
            sid_int = int(sid)
            subgrid_snapshots[sid_int] = self.build_subgrid_snapshot(sid_int)

        # STEP 8 - Optionally push snapshots to registered elements.
        pushed: Dict[Any, Any] = {}
        if bool(commands.get("push", False)):
            pushed = self.push_ABM_snapshots_to_elements(
                element_ids=commands.get("push_element_ids"),
                decision_point=self.temporal.get("decision_point"),
                tick=self.temporal.get("tick"),
            )

        # STEP 9 - Return run summary.
        return {
            "temporal": dict(self.temporal),
            "features_applied": len(features_cmd),
            "colors_applied": len(colors_cmd),
            "states_applied": len(states_cmd),
            "moves_applied": len(move_events),
            "full_snapshot": full_snapshot,
            "subgrid_snapshots": subgrid_snapshots,
            "pushed": pushed,
        }
class processor:
    """
    Summary:
        Central simulation orchestrator that receives a declarative step-0 plan,
        materializes all subsystems (elements, ABM, network), wires them together,
        executes deterministic decision-point/tick plans, and collects structured
        run reports.

    Process Steps:
        1. Receive a step-0 plan dictionary describing elements, ABM, network, and run config.
        2. Materialize subsystem instances from step-0 descriptors during initialization.
        3. Wire subsystem state and shared registries before execution.
        4. Execute declarative step plans for every decision point and tick.
        5. Route built-in step types to subsystem-specific executors.
        6. Collect structured outputs and errors into a deterministic run report.

    Args:
        None at class level.

    Returns:
        None at class level.

    Raises:
        None at class declaration time.
    """
    def __init__(
        self,
        step_0_plan: dict,
        llm: Any = None,
        plugins: list | None = None,
        dashboard: Any = None,
        terminal_trace: bool | None = None,
        terminal_log_level: str | None = None,
        artifact_repo_root: str | Path | None = None,
        continuation: Any = None,
    ) -> None:
        """
        Summary:
            Construct a processor instance from a declarative step-0 plan,
            validate the plan structure, bootstrap internal registries, and
            register optional plugin instances.

        Process Steps:
            1. Validate step-0 plan is a dict with required top-level keys.
            2. Store the step-0 plan and set subsystems to None (created during initialize).
            3. Attach optional shared LLM reference.
            4. Initialize internal plugin/error/initialization tracking registries.
            5. Load and normalize the run config section through `load_config`.
            6. Register provided plugin objects using dict-style or object-style
               plugin id discovery.

        Args:
            step_0_plan: Declarative plan dictionary with keys: elements, abm, network, run_config.
            llm: Optional default LLM callable to inject into elements.
            plugins: Optional list of plugin descriptors or plugin objects.

        Returns:
            None.

        Raises:
            TypeError: If `step_0_plan` is not a dict.
            ValueError: If required top-level keys are missing from step_0_plan.
        """
        # STEP 1 - Config normalization subsystem: enforce step-0 plan type and structure.
        if not isinstance(step_0_plan, dict):
            raise TypeError("step_0_plan must be a dictionary")
        if "feedback" in step_0_plan:
            raise ValueError(
                "step_0_plan field 'feedback' is no longer supported"
            )
        required_keys = {"elements", "abm", "network", "run_config"}
        missing_keys = required_keys - set(step_0_plan.keys())
        if missing_keys:
            raise ValueError(f"step_0_plan missing required keys: {sorted(missing_keys)}")
        elements_plan = step_0_plan.get("elements")
        if isinstance(elements_plan, list):
            for descriptor in elements_plan:
                if isinstance(descriptor, dict):
                    reserved_id = str(descriptor.get("id", "")).strip().casefold()
                    if reserved_id == "outcome-system":
                        raise ValueError(
                            "Element id 'outcome-system' belongs to a removed subsystem"
                        )
                    if reserved_id in {"terminate", "temporary_exit"}:
                        raise ValueError(
                            f"Element id {reserved_id!r} is reserved runtime vocabulary"
                        )

        # STEP 2 - Step-0 plan storage: persist plan, defer subsystem creation to initialize().
        self._step_0_plan = dict(step_0_plan)
        self.artifact_repo_root = (
            Path(artifact_repo_root).resolve() if artifact_repo_root is not None
            else _simulation_engine_repo_root()
        )
        self.abm = None
        self.network_obj = None
        self.elements: dict[Any, Any] = {}
        self.llm = llm
        self._explicit_llm_override = callable(llm)
        self.llm_router: Any = None
        self.generator_llms: dict[str, Any] = (
            {role: llm for role in SIM_ENGINE_GENERATOR_LLM_ROLES}
            if callable(llm)
            else {}
        )
        self.generator_llm: Any = llm if callable(llm) else None
        self.agent_llms: dict[str, Any] = (
            {role: llm for role in SIM_ENGINE_AGENT_LLM_ROLES}
            if callable(llm)
            else {}
        )
        self.seed: int | None = None
        self.dashboard = dashboard
        # Continuation controller (durable checkpoint/continuation support).
        # ``None`` preserves the exact legacy non-resumable execution path.
        self.continuation = continuation
        self.terminal_trace = bool(terminal_trace)
        # Terminal diagnostics: an explicit level wins; otherwise the legacy
        # ``terminal_trace`` flag maps onto a level. Default (neither given) is
        # ``debug`` so the UI run produces structured diagnostics by default.
        self.terminal_log_level = (
            terminal_log_level
            if terminal_log_level is not None
            else level_from_legacy_trace(terminal_trace)
        )
        self._term = TerminalLogger(self.terminal_log_level)

        # STEP 3 - Processor control-plane state: initialize plugin/error/run flags.
        self._plugins: dict[str, Any] = {}
        self._plugins_used: set[str] = set()
        self._errors: list[dict[str, Any]] = []
        self._initialized: bool = False

        self.element_lifecycle_state: dict[Any, dict[str, Any]] = {}
        self._lifecycle_events: list[dict[str, Any]] = []
        self._lifecycle_revision: int = 0



        self._lifecycle_config = self._step_0_plan.get("lifecycle")
        if not isinstance(self._lifecycle_config, dict):
            self._lifecycle_config = None
        self._exposure_config = self._step_0_plan.get(
            "exposure",
            {
                "schema_version": EXPOSURE_SCHEMA_VERSION,
                "policies": [],
            },
        )
        if not isinstance(self._exposure_config, dict):
            raise TypeError("step_0_plan['exposure'] must be a dictionary")
        exposure_schema = str(
            self._exposure_config.get("schema_version", "") or ""
        ).strip()
        if exposure_schema != EXPOSURE_SCHEMA_VERSION:
            raise ValueError(
                "step_0_plan exposure schema_version must be "
                f"{EXPOSURE_SCHEMA_VERSION!r}"
            )
        self._push_inactive_element_snapshots = True
        if isinstance(self._lifecycle_config, dict):
            self._push_inactive_element_snapshots = bool(
                self._lifecycle_config.get("pushInactiveElementSnapshots", True)
            )




        # STEP 4 - Config normalization subsystem: parse and persist run config.
        self.load_config(self._step_0_plan["run_config"])

        # STEP 5 - Plugin subsystem: normalize and register optional plugins.
        for plugin_obj in plugins or []:
            if isinstance(plugin_obj, dict):
                plugin_id = plugin_obj.get("plugin_id", plugin_obj.get("id"))
                plugin_ref = plugin_obj.get("plugin", plugin_obj.get("obj"))
                if plugin_id is not None and plugin_ref is not None:
                    self.register_plugin(plugin_id=plugin_id, plugin_obj=plugin_ref)
                    continue
            plugin_id = getattr(plugin_obj, "plugin_id", getattr(plugin_obj, "id", None))
            if plugin_id is None:
                plugin_id = plugin_obj.__class__.__name__
            self.register_plugin(plugin_id=plugin_id, plugin_obj=plugin_obj)

    def _notify_dashboard(self, method_name: str, *args, **kwargs) -> None:
        del method_name, args, kwargs
        return

    def _write_run_state(self, status: str) -> None:
        """Atomically persist the compact UI-visible state for this run."""

        if status not in {"running", "success", "error"}:
            raise ValueError(f"Unsupported simulation run state: {status!r}")

        run_id = str(self.run_id or "").strip()
        if not run_id or re.fullmatch(r"[A-Za-z0-9._-]+", run_id) is None:
            raise ValueError("Simulation run_id is not safe for run-state storage")

        repo_root = getattr(self, "artifact_repo_root", None) or _simulation_engine_repo_root()
        ensure_run_layout(repo_root, run_id)
        state_path = (
            simulation_engine_stage_paths(repo_root, run_id).raw_dir
            / "run_state.json"
        )
        payload = {
            "run_id": run_id,
            "status": status,
            "updated_at": datetime.now(timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z"),
        }
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )

        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=state_path.parent,
                prefix=f".{state_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_name = handle.name
                handle.write(serialized)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, state_path)
        except Exception:
            if temporary_name is not None:
                try:
                    Path(temporary_name).unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    def _trace_terminal(self, event: str, **fields: Any) -> None:
        """Emit a structured terminal diagnostic line via the terminal logger.

        Single entry point for the existing trace call sites (run_start,
        phase_start/complete, element_start/complete, llm_start/complete, ...).
        Output is leveled and redacted by ``self._term``; traces that carry
        ``status='error'`` are promoted to WARN so failures stand out.
        """
        if fields.get("status") == "error":
            self._term.warn(event, **fields)
        else:
            self._term.info(event, **fields)

    def _emit_cycle_trace(
        self,
        message: str,
        *,
        dp: int | None = None,
        tick: int | None = None,
        category: str = "ELEMENT",
    ) -> None:
        """Forward a cycle/LLM-level breadcrumb to the dashboard event feed.

        Prints to stdout are already emitted at the call site with richer
        context; this helper only mirrors a short human-readable summary
        into the Streamlit UI so the user can watch cycle progress without
        switching to the terminal.
        """
        try:
            self._notify_dashboard(
                "on_element_cycle_trace",
                self,
                {
                    "category": str(category or "ELEMENT"),
                    "message": str(message),
                    "dp": dp,
                    "tick": tick,
                },
            )
        except Exception:
            # Dashboard tracing is best-effort; never block the run on it.
            pass

    def _run_dashboard_phase(
        self,
        phase_id: str,
        func: Any,
        *args,
        meta: dict[str, Any] | None = None,
        **kwargs,
    ) -> Any:
        phase_meta = dict(meta or {})
        self._trace_terminal(
            "phase_start",
            phase=phase_id,
            dp=phase_meta.get("decision_point"),
            tick=phase_meta.get("tick"),
            step_id=phase_meta.get("step_id"),
            step_index=phase_meta.get("step_index"),
        )
        self._notify_dashboard("on_phase_start", self, phase_id, phase_meta)
        try:
            result = func(*args, **kwargs)
        except Exception as exc:
            error_text = f"{exc.__class__.__name__}: {exc}"
            self._trace_terminal(
                "phase_complete",
                phase=phase_id,
                dp=phase_meta.get("decision_point"),
                tick=phase_meta.get("tick"),
                step_id=phase_meta.get("step_id"),
                step_index=phase_meta.get("step_index"),
                status="error",
                error=error_text,
            )
            self._notify_dashboard(
                "on_phase_complete",
                self,
                phase_id,
                phase_meta,
                {
                    "ok": False,
                    "error": error_text,
                },
            )
            raise
        self._trace_terminal(
            "phase_complete",
            phase=phase_id,
            dp=phase_meta.get("decision_point"),
            tick=phase_meta.get("tick"),
            step_id=phase_meta.get("step_id"),
            step_index=phase_meta.get("step_index"),
            status="ok",
        )
        self._notify_dashboard("on_phase_complete", self, phase_id, phase_meta, result)
        return result

    @contextlib.contextmanager
    def _generator_behaviour_binding(self, element_obj, *, dp, tick, step_id, element_id,
                                     trace_scope=None):
        writer = getattr(self, "generator_behaviour", None)
        is_generator = (
            str(getattr(element_obj, "element_type", "") or "").strip().lower() == "generator"
        )
        if writer is None or not is_generator:
            yield
            return
        scope = dict(trace_scope or {})
        conditional = bool(scope.get("conditional"))
        lane = current_execution_context()
        if lane is not None:
            execution_scope = "structure_conditional" if conditional else "structure"
        else:
            execution_scope = "conditional" if conditional else "flat"
        identity = {
            "run_id": self.run_id, "decision_point": dp, "tick": tick, "step_id": step_id,
            "execution_scope": execution_scope,
            "flow_id": scope.get("flow_id"), "stage_index": scope.get("stage_index"),
            "parent_element_id": scope.get("parent_element_id"),
            "structure_id": lane.structure_id if lane is not None else None,
            "visit_key": lane.visit.key if lane is not None else None,
            "generator_id": element_id, "generator_id_type": type(element_id).__name__,
        }
        with generator_behaviour_trace.bind(writer, identity, lane):
            yield

    def _open_generator_behaviour(self, controller):
        writer = getattr(self, "generator_behaviour", None)
        if writer is None:
            return
        if controller is None:
            writer.open(None)
        else:
            restored, pre_feature = controller.generator_behaviour_restore()
            writer.open(restored, pre_feature=pre_feature)
        self._trace_terminal("generator_behaviour_trace", path=str(writer.path),
                             status=writer.status, coverage=writer.coverage)

    def _queue_generator_section_status(self, scheduler, *, section_key, dp, tick, step_id):
        writer = getattr(self, "generator_behaviour", None)
        if writer is None or not writer.accepting:
            return
        for ctx in scheduler.contexts:
            identity = {"run_id": self.run_id, "decision_point": dp, "tick": tick,
                        "step_id": step_id, "execution_scope": "structure",
                        "structure_id": ctx.structure_id, "visit_key": ctx.visit.key}
            metadata = {"section_key": section_key, "status": ctx.status}
            ctx.deferred_effects.append(
                lambda identity=identity, metadata=metadata:
                    writer.write_section_status(identity, metadata))

    def _close_generator_behaviour(self):
        writer = getattr(self, "generator_behaviour", None)
        if writer is not None:
            writer.close()

    def _call_with_dashboard_llm_wait(
        self,
        llm_owner: Any,
        *,
        dp: int,
        tick: int,
        step_id: str,
        element_id: Any,
        llm_role: str,
        call: Any,
        trace_scope: Mapping[str, Any] | None = None,
    ) -> Any:
        # Inside a structure section the live element is held for the whole
        # invocation (including its provider waits), so a conditional branch
        # from another lane cannot enter the same element concurrently.
        with element_execution_guard(element_id):
            plan = getattr(self, "structure_plan", None)
            if plan is not None and plan.enabled:
                self._structure_trace_event(
                    "element_action", element_id=repr(element_id), step_id=str(step_id),
                    element_owner=plan.owner_of(element_id), dp=int(dp), tick=int(tick),
                )
            with self._generator_behaviour_binding(
                llm_owner, dp=dp, tick=tick, step_id=step_id,
                element_id=element_id, trace_scope=trace_scope,
            ):
                return self._call_with_dashboard_llm_wait_unguarded(
                    llm_owner, dp=dp, tick=tick, step_id=step_id,
                    element_id=element_id, llm_role=llm_role, call=call,
                )

    def _call_with_dashboard_llm_wait_unguarded(
        self,
        llm_owner: Any,
        *,
        dp: int,
        tick: int,
        step_id: str,
        element_id: Any,
        llm_role: str,
        call: Any,
    ) -> Any:
        original_llm = getattr(llm_owner, "llm", None)
        if not callable(original_llm):
            return call()

        def _instrumented_llm(payload: Any) -> Any:
            self._term.info(
                "llm_start",
                dp=dp,
                tick=tick,
                step_id=step_id,
                element=element_id,
                role=llm_role,
                payload_type=type(payload).__name__,
            )
            self._emit_cycle_trace(
                f"LLM start · {llm_role} · element {element_id}",
                dp=dp,
                tick=tick,
            )
            self._notify_dashboard(
                "on_llm_start",
                self,
                dp,
                tick,
                step_id,
                element_id,
                llm_role,
            )
            try:
                result = original_llm(payload)
            except Exception as exc:
                error_text = f"{exc.__class__.__name__}: {exc}"
                self._term.warn(
                    "llm_complete",
                    dp=dp,
                    tick=tick,
                    step_id=step_id,
                    element=element_id,
                    role=llm_role,
                    status="error",
                    error=error_text,
                )
                self._emit_cycle_trace(
                    f"LLM error · {llm_role} · element {element_id} · {error_text}",
                    dp=dp,
                    tick=tick,
                )
                self._notify_dashboard(
                    "on_llm_complete",
                    self,
                    dp,
                    tick,
                    step_id,
                    element_id,
                    llm_role,
                    False,
                    error_text,
                )
                raise
            self._term.info(
                "llm_complete",
                dp=dp,
                tick=tick,
                step_id=step_id,
                element=element_id,
                role=llm_role,
                status="ok",
                result_type=type(result).__name__,
            )
            self._emit_cycle_trace(
                f"LLM complete · {llm_role} · element {element_id}",
                dp=dp,
                tick=tick,
            )
            self._notify_dashboard(
                "on_llm_complete",
                self,
                dp,
                tick,
                step_id,
                element_id,
                llm_role,
                True,
                None,
            )
            return result

        setattr(llm_owner, "llm", _instrumented_llm)
        try:
            return call()
        finally:
            setattr(llm_owner, "llm", original_llm)

    def _plan_element_identity_keys(self) -> set[tuple[str, Any]]:
        elements_plan = self._step_0_plan.get("elements", [])
        if not isinstance(elements_plan, list):
            raise TypeError("step_0_plan['elements'] must be a list of element descriptors")
        identities: set[tuple[str, Any]] = set()
        for position, descriptor in enumerate(elements_plan, start=1):
            if not isinstance(descriptor, dict):
                raise TypeError(
                    f"Element descriptor at position {position} must be a dictionary"
                )
            if "id" not in descriptor or descriptor.get("id") is None:
                raise ValueError(
                    f"Element descriptor at position {position} is missing an id"
                )
            try:
                identity = _element_identity_key(descriptor["id"])
            except TypeError as exc:
                raise ValueError(
                    f"Element descriptor at position {position} has an unhashable id"
                ) from exc
            if identity in identities:
                raise ValueError(
                    "Duplicate element id after typed normalization: "
                    f"{descriptor['id']!r}"
                )
            identities.add(identity)
        return identities

    def _validate_execution_element_ids(
        self,
        raw_element_ids: Any,
        *,
        step_id: str,
        field_name: str = "element_ids",
    ) -> list[Any] | None:
        if raw_element_ids is None:
            return None
        if not isinstance(raw_element_ids, list):
            raise TypeError(f"Execution step {step_id!r} {field_name} must be a list")
        known = self._plan_element_identity_keys()
        normalized: list[Any] = []
        seen: set[tuple[str, Any]] = set()
        for position, element_id in enumerate(raw_element_ids, start=1):
            try:
                identity = _element_identity_key(element_id)
            except TypeError as exc:
                raise ValueError(
                    f"Execution step {step_id!r} {field_name}[{position}] "
                    "must be a hashable typed element id"
                ) from exc
            if identity not in known:
                raise ValueError(
                    f"Execution step {step_id!r} references unknown typed "
                    f"element id {element_id!r}"
                )
            if identity in seen:
                continue
            seen.add(identity)
            normalized.append(element_id)
        return normalized

    def _validate_and_normalize_execution_plan(
        self,
        execution_plan: Any,
    ) -> list[dict[str, Any]]:
        if not isinstance(execution_plan, list):
            raise TypeError("execution_plan must be a list of step dictionaries")

        normalized_steps: list[dict[str, Any]] = []
        seen_step_ids: set[str] = set()
        for step_index, raw_step in enumerate(execution_plan, start=1):
            if not isinstance(raw_step, dict):
                raise TypeError(
                    f"execution_plan[{step_index}] must be a step dictionary"
                )
            step = dict(raw_step)
            if "step_id" in step:
                raw_step_id = step.get("step_id")
                if not isinstance(raw_step_id, str) or not raw_step_id.strip():
                    raise ValueError(
                        f"execution_plan[{step_index}].step_id must be a non-empty string"
                    )
                step_id = raw_step_id.strip()
            else:
                step_id = f"step_{step_index}"
            if step_id in seen_step_ids:
                raise ValueError(
                    f"Duplicate execution step_id after normalization: {step_id!r}"
                )
            seen_step_ids.add(step_id)
            step["step_id"] = step_id

            raw_step_type = step.get("type")
            if not isinstance(raw_step_type, str) or not raw_step_type.strip():
                raise ValueError(
                    f"Execution step {step_id!r} type must be a non-empty string"
                )
            step_type = raw_step_type.strip()
            if step_type not in _SUPPORTED_EXECUTION_STEP_TYPES:
                raise ValueError(
                    f"Unsupported execution step type for {step_id!r}: {step_type}"
                )
            step["type"] = step_type

            if step_type == "abm_progress":
                commands = step.get("commands", {})
                if commands is None:
                    commands = {}
                if not isinstance(commands, dict):
                    raise TypeError(
                        f"Execution step {step_id!r} commands must be a dictionary"
                    )
                step["commands"] = commands
            elif step_type == "element_cycle":
                action = step.get("action", "dock_and_send")
                if not isinstance(action, str) or not action.strip():
                    raise ValueError(
                        f"Execution step {step_id!r} action must be a non-empty string"
                    )
                step["action"] = action.strip()
                step["element_ids"] = self._validate_execution_element_ids(
                    step.get("element_ids"), step_id=step_id
                )
                kwargs = step.get("kwargs", {})
                if kwargs is None:
                    kwargs = {}
                if not isinstance(kwargs, dict):
                    raise TypeError(
                        f"Execution step {step_id!r} kwargs must be a dictionary"
                    )
                step["kwargs"] = kwargs
            elif step_type == "abm_push":
                step["element_ids"] = self._validate_execution_element_ids(
                    step.get("element_ids"), step_id=step_id
                )
            elif step_type == "plugin":
                plugin_id = step.get("plugin_id")
                if not isinstance(plugin_id, str) or not plugin_id.strip():
                    raise ValueError(
                        f"Execution step {step_id!r} plugin_id must be a non-empty string"
                    )
                step["plugin_id"] = plugin_id.strip()
            elif step_type == "structure_section":
                step = normalize_section_step(step, step_id=step_id)

            normalized_steps.append(step)
        return normalized_steps

    def _validate_execution_plugins(self) -> None:
        registered = getattr(self, "_plugins", {})
        for step in self.execution_plan:
            if step.get("type") != "plugin":
                continue
            plugin_id = step["plugin_id"]
            if plugin_id not in registered:
                raise ValueError(
                    f"Execution plugin is not registered: {plugin_id!r}"
                )
            if not callable(getattr(registered[plugin_id], "execute", None)):
                raise ValueError(
                    f"Execution plugin has no callable execute method: {plugin_id!r}"
                )

    def load_config(self, config: dict) -> dict[str, Any]:
        """
        Summary:
            Parse and normalize the run configuration into deterministic
            instance attributes with validated defaults.

        Process Steps:
            1. Validate incoming config container type.
            2. Persist run identifiers and optional seed override.
            3. Resolve temporal controls (decision points and ticks per DP).
            4. Normalize execution plan, decision-point hooks, and report options.
            5. Reset initialization state so the new config is applied on next run.
            6. Return a compact config summary for observability.

        Args:
            config: Run configuration dictionary (the run_config section of the step-0 plan).

        Returns:
            Dictionary summarizing loaded run controls and execution-plan size.

        Raises:
            TypeError: If config sections have invalid container types.
            ValueError: If temporal controls are non-positive.
        """
        # STEP 1 - Config normalization subsystem: validate top-level config type.
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary")

        # STEP 2 - Config normalization subsystem: persist raw config and run identity.
        self.config = dict(config)
        from simulation_engine.sub_agents.decomposition_v2 import check_version
        check_version(self.config.get("decomposition_contract_version"))
        self.run_id = str(self.config.get("run_id", "run_default"))

        # STEP 3 - Config normalization subsystem: apply optional config-level seed.
        cfg_seed = self.config.get("seed")
        if cfg_seed is not None:
            self.seed = int(cfg_seed)

        # STEP 4 - Temporal control subsystem: parse decision point and tick counts.
        self.decision_points = int(self.config.get("decision_points", 1))
        self.ticks_per_decision_point = int(self.config.get("ticks_per_decision_point", 1))
        if self.decision_points <= 0:
            raise ValueError("decision_points must be > 0")
        if self.ticks_per_decision_point <= 0:
            raise ValueError("ticks_per_decision_point must be > 0")

        # STEP 5 - Execution-plan subsystem: load user plan or deterministic default.
        self.execution_plan = self.config.get("execution_plan")
        if self.execution_plan is None:
            self.execution_plan = self._default_execution_plan()
        self.execution_plan = self._validate_and_normalize_execution_plan(
            self.execution_plan
        )
        self._progress_dp_work_units: dict[str, Any] = {}

        # STEP 6 - Hook subsystem: normalize per-decision-point override map.
        self.decision_point_hooks = self.config.get("decision_point_hooks", {})
        if self.decision_point_hooks is None:
            self.decision_point_hooks = {}
        if not isinstance(self.decision_point_hooks, dict):
            raise TypeError("decision_point_hooks must be a dictionary")

        # STEP 7 - Report aggregation subsystem: normalize report options.
        self.report_config = self.config.get("report", {})
        if self.report_config is None:
            self.report_config = {}
        if not isinstance(self.report_config, dict):
            raise TypeError("report must be a dictionary")

        # STEP 7.1 - Reflection ingestion subsystem: normalize optional collector config.
        reflection_ingestion_config = self.config.get("reflection_ingestion", {})
        if reflection_ingestion_config is None:
            reflection_ingestion_config = {}
        if not isinstance(reflection_ingestion_config, dict):
            raise TypeError("reflection_ingestion must be a dictionary")
        supported_reflection_keys = {
            "enabled",
            "write_incremental",
            "include_simulation_context",
        }
        unknown_reflection_keys = (
            set(reflection_ingestion_config) - supported_reflection_keys
        )
        if unknown_reflection_keys:
            raise ValueError(
                "reflection_ingestion contains unsupported keys: "
                + ", ".join(sorted(unknown_reflection_keys))
            )
        for key in supported_reflection_keys:
            if key in reflection_ingestion_config and not isinstance(
                reflection_ingestion_config[key],
                bool,
            ):
                raise TypeError(f"reflection_ingestion.{key} must be bool")
        self.reflection_ingestion_config = {
            "enabled": bool(reflection_ingestion_config.get("enabled", True)),
            "write_incremental": bool(reflection_ingestion_config.get("write_incremental", True)),
            "include_simulation_context": bool(
                reflection_ingestion_config.get("include_simulation_context", True)
            ),
        }
        self.reflection_collector = ReflectionIngestionCollector(
            repo_root=getattr(self, "artifact_repo_root", None) or _simulation_engine_repo_root(),
            run_id=self.run_id,
            enabled=self.reflection_ingestion_config["enabled"],
            write_incremental=self.reflection_ingestion_config["write_incremental"],
            include_simulation_context=self.reflection_ingestion_config["include_simulation_context"],
        )

        trace_config = self.config.get("generator_behaviour_trace", {}) or {}
        trace_root = getattr(self, "artifact_repo_root", None) or _simulation_engine_repo_root()
        self.generator_behaviour = generator_behaviour_trace.GeneratorBehaviourWriter(
            simulation_engine_stage_paths(trace_root, self.run_id).raw_dir
            / generator_behaviour_trace.FILE_NAME,
            enabled=bool(trace_config.get("enabled", True)),
        )

        # STEP 7.2 - Conditional execution subsystem: load optional event-driven flows.
        self.conditional_scheduler = ConditionalExecutionScheduler(
            self.config.get("conditional_execution", {})
        )

        # STEP 7.3 - Structure subsystem: parse the optional parallel-structure
        # registry and the run-wide LLM capacity. Plans without structures keep
        # the legacy execution path unchanged.
        self.structure_plan = self._load_structure_plan()
        self.structures: dict[str, Any] = {}
        self.structure_capacity = ProviderCapacityController(
            self.structure_plan.max_in_flight_llm_calls
        )

        # STEP 8 - Lifecycle subsystem: mark processor as needing re-initialize.
        self._initialized = False

        # STEP 9 - Report aggregation subsystem: return compact load summary.
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "decision_points": self.decision_points,
            "ticks_per_decision_point": self.ticks_per_decision_point,
            "execution_steps": len(self.execution_plan),
            "conditional_flows": len(getattr(self.conditional_scheduler, "flows", [])),
            "reflection_ingestion_enabled": self.reflection_ingestion_config["enabled"],
            "structures": len(self.structure_plan.structures),
            "max_in_flight_llm_calls": self.structure_plan.max_in_flight_llm_calls,
        }

    def _load_structure_plan(self) -> StructurePlan:
        """Parse and validate ``structures`` and ``run_config.structure_execution``."""
        def normalize_local(raw_step: dict[str, Any], structure_id: str, position: int) -> dict[str, Any]:
            step = dict(raw_step)
            if "step_id" not in step:
                step["step_id"] = f"step_{position}"
            try:
                return self._validate_and_normalize_execution_plan([step])[0]
            except (TypeError, ValueError) as exc:
                if isinstance(exc, StructureConfigError):
                    raise
                raise StructureConfigError(f"Structure {structure_id!r}: {exc}") from exc

        elements_plan = self._step_0_plan.get("elements", [])
        plan = build_structure_plan(
            raw_structures=self._step_0_plan.get("structures"),
            outer_plan=self.execution_plan,
            element_descriptors=elements_plan if isinstance(elements_plan, list) else [],
            structure_execution=self.config.get("structure_execution"),
            normalize_local_step=normalize_local,
            network_config=self._step_0_plan.get("network"),
            agent_type_normalizer=_normalize_agent_type,
            outer_conditional_scheduler=self.conditional_scheduler,
        )
        return plan

    def _persist_step_0_plan_artifacts(self) -> dict[str, str]:
        repo_root = getattr(self, "artifact_repo_root", None) or _simulation_engine_repo_root()
        ensure_run_layout(repo_root, self.run_id)
        stage = simulation_engine_stage_paths(repo_root, self.run_id)
        canonical_path = simulation_engine_step_0_plan_path(repo_root, self.run_id)
        raw_path = stage.raw_dir / "step_0_plan.json"
        _write_json_file(canonical_path, self._step_0_plan)
        _write_json_file(raw_path, self._step_0_plan)
        return {
            "canonical_path": str(canonical_path.resolve()),
            "raw_path": str(raw_path.resolve()),
        }

    def _persist_run_report_artifacts(self, run_report: dict[str, Any]) -> dict[str, str]:
        repo_root = getattr(self, "artifact_repo_root", None) or _simulation_engine_repo_root()
        ensure_run_layout(repo_root, self.run_id)
        stage = simulation_engine_stage_paths(repo_root, self.run_id)
        canonical_path = simulation_engine_run_report_path(repo_root, self.run_id)
        raw_path = stage.raw_dir / "run_report.json"
        from simulation_engine.headless.report_artifacts import persist_report
        fingerprint = (json_fingerprint(normalize_report_json(self._step_0_plan))
                       if run_report.get("status") == "success" else None)
        persist_report(stage.stage_dir, canonical_path, run_report, self.run_id, fingerprint)
        return {
            "canonical_path": str(canonical_path.resolve()),
            "raw_path": str(raw_path.resolve()),
        }

    def _register_reflection_ingestion_agents(self) -> dict[str, Any]:
        collector = getattr(self, "reflection_collector", None)
        if collector is None:
            return {"enabled": False, "registered_agents": 0}
        try:
            return collector.register_agents(self.elements)
        except Exception as exc:
            msg = f"reflection_ingestion_register_failed:{exc}"
            self._record_error(
                stage="reflection_ingestion",
                dp=None,
                tick=None,
                step_id="register_agents",
                error=msg,
            )
            return {"enabled": True, "registered_agents": 0, "error": msg}

    def _record_reflection_ingestion_event(
        self,
        *,
        execution_token: str | None,
        element_obj: Any,
        action: str,
        action_result: Any,
        dp: int,
        tick: int,
        step_id: str,
        lifecycle_after_result: Any = None,
        conditional_report: Any = None,
        execution_scope: str = "flat",
    ) -> dict[str, Any]:
        collector = getattr(self, "reflection_collector", None)
        if collector is None or not collector.enabled:
            return {"enabled": False, "recorded": False}
        lane = current_execution_context()
        if lane is not None:
            # Parallel structures: Reflection rows are committed at the join
            # in execution-occurrence order (see _apply_structure_deferred_effects).
            recorded_result = dict(action_result) if isinstance(action_result, dict) else action_result
            arguments = dict(element_obj=element_obj, action=action, action_result=recorded_result,
                             dp=dp, tick=tick, step_id=step_id,
                             lifecycle_after_result=lifecycle_after_result,
                             conditional_report=conditional_report, execution_scope=execution_scope)

            def record_at_join() -> None:
                token = lane.deferred_tokens.get(execution_token) if execution_token else None
                result = self._record_reflection_ingestion_event(execution_token=token, **arguments)
                if isinstance(action_result, dict) and isinstance(result, dict) and result.get("recorded"):
                    action_result["reflection_ingestion"] = result

            lane.deferred_effects.append(record_at_join)
            return {"enabled": True, "recorded": False, "deferred": True}
        if str(action or "").strip() != "dock_and_send":
            return {"enabled": True, "recorded": False, "reason": "unsupported_action"}
        if str(getattr(element_obj, "element_type", "")).strip().lower() != "agent":
            try:
                return collector.record_docking_execution(
                    element_id=getattr(element_obj, "id", None),
                    action_result=action_result,
                    decision_point=dp,
                    tick=tick,
                    step_id=step_id,
                    execution_scope=execution_scope,
                )
            except Exception as exc:
                msg = f"reflection_docking_record_failed:{exc}"
                self._record_error(
                    stage="reflection_ingestion",
                    dp=dp,
                    tick=tick,
                    step_id=step_id,
                    error=msg,
                    detail={"element_id": getattr(element_obj, "id", None)},
                )
                return {"enabled": True, "recorded": False, "error": msg}
        if not execution_token:
            return {"enabled": True, "recorded": False, "reason": "no_capture_token"}

        try:
            return collector.record_agent_execution(
                execution_token=execution_token,
                agent_id=getattr(element_obj, "id", None),
                action_result=action_result,
                decision_point=dp,
                tick=tick,
                step_id=step_id,
                execution_scope=execution_scope,
            )
        except Exception as exc:
            msg = f"reflection_ingestion_record_failed:{exc}"
            self._record_error(
                stage="reflection_ingestion",
                dp=dp,
                tick=tick,
                step_id=step_id,
                error=msg,
                detail={"element_id": getattr(element_obj, "id", None)},
            )
            return {"enabled": True, "recorded": False, "error": msg}

    def _begin_reflection_ingestion_event(
        self,
        *,
        element_obj: Any,
        action: str,
        dp: int,
        tick: int,
        step_id: str,
        execution_scope: str,
    ) -> str | None:
        collector = getattr(self, "reflection_collector", None)
        if (
            collector is None or not collector.enabled
            or str(action or "").strip() != "dock_and_send"
            or str(getattr(element_obj, "element_type", "")).strip().lower()
            != "agent"
        ):
            return None
        lane = current_execution_context()
        if lane is not None:
            placeholder = f"structure_deferred:{lane.structure_id}:{len(lane.deferred_tokens) + 1}"
            lane.deferred_tokens[placeholder] = None
            arguments = dict(element_obj=element_obj, action=action, dp=dp, tick=tick,
                             step_id=step_id, execution_scope=execution_scope)

            def begin_at_join() -> None:
                lane.deferred_tokens[placeholder] = self._begin_reflection_ingestion_event(**arguments)

            lane.deferred_effects.append(begin_at_join)
            return placeholder
        try:
            result = collector.begin_agent_execution(
                agent_id=getattr(element_obj, "id", None),
                decision_point=dp,
                tick=tick,
                step_id=step_id,
                action="dock_and_send",
                execution_scope=execution_scope,
            )
            token = result.get("capture_token") if isinstance(result, dict) else None
            return token if isinstance(token, str) and token else None
        except Exception as exc:
            msg = f"reflection_ingestion_begin_failed:{exc}"
            self._record_error(
                stage="reflection_ingestion",
                dp=dp,
                tick=tick,
                step_id=step_id,
                error=msg,
                detail={"element_id": getattr(element_obj, "id", None)},
            )
            return None

    def _record_reflection_ingestion_failure(
        self,
        *,
        execution_token: str | None,
        element_obj: Any,
        error: Any,
        dp: int,
        tick: int,
        step_id: str,
        execution_scope: str,
    ) -> dict[str, Any]:
        collector = getattr(self, "reflection_collector", None)
        if collector is None or not collector.enabled or not execution_token:
            return {"enabled": bool(collector and collector.enabled), "recorded": False}
        lane = current_execution_context()
        if lane is not None:
            arguments = dict(element_obj=element_obj, error=error, dp=dp, tick=tick,
                             step_id=step_id, execution_scope=execution_scope)

            def record_failure_at_join() -> None:
                self._record_reflection_ingestion_failure(
                    execution_token=lane.deferred_tokens.get(execution_token), **arguments)

            lane.deferred_effects.append(record_failure_at_join)
            return {"enabled": True, "recorded": False, "deferred": True}
        try:
            return collector.record_agent_execution_failure(
                execution_token=execution_token,
                agent_id=getattr(element_obj, "id", None),
                error=error,
                decision_point=dp,
                tick=tick,
                step_id=step_id,
                execution_scope=execution_scope,
            )
        except Exception as exc:
            msg = f"reflection_ingestion_failure_record_failed:{exc}"
            self._record_error(
                stage="reflection_ingestion",
                dp=dp,
                tick=tick,
                step_id=step_id,
                error=msg,
                detail={"element_id": getattr(element_obj, "id", None)},
            )
            return {"enabled": True, "recorded": False, "error": msg}

    def _finalize_reflection_ingestion(self, *, status: str) -> dict[str, Any]:
        collector = getattr(self, "reflection_collector", None)
        if collector is None:
            return {"enabled": False, "saved": False}
        try:
            return collector.finalize(status=status)
        except Exception as exc:
            msg = f"reflection_ingestion_finalize_failed:{exc}"
            self._record_error(
                stage="reflection_ingestion",
                dp=None,
                tick=None,
                step_id="finalize",
                error=msg,
            )
            return {"enabled": True, "saved": False, "error": msg}

    def materialize_llm(self) -> None:
        """Materialize three Generator-stage and six Agent-stage LLM callables."""
        if self._explicit_llm_override:
            self.generator_llms = {
                role: self._continuation_wrap_role(role, self.llm)
                for role in SIM_ENGINE_GENERATOR_LLM_ROLES
            }
            self.generator_llm = self.llm
            self.agent_llms = {
                role: self._continuation_wrap_role(role, self.llm)
                for role in SIM_ENGINE_AGENT_LLM_ROLES
            }
            return

        configuration = validate_sim_engine_llm_configuration(
            self._step_0_plan.get("llm")
        )
        config_dir = Path(__file__).resolve().parents[2] / "llm API"
        self.llm_router = LLMrouter(config_dir=config_dir, request_timeout=120)

        def materialize(descriptor: dict[str, Any], role: str) -> Any:
            request_kwargs = dict(descriptor["request_kwargs"])
            request_kwargs["timeout"] = int(descriptor["timeout"])
            base = self.llm_router.route(
                descriptor["provider"],
                descriptor["model"],
                request_kwargs=request_kwargs,
            )
            return self._continuation_wrap_role(role, base)

        self.generator_llms = {
            role: materialize(configuration["generator"][role], role)
            for role in SIM_ENGINE_GENERATOR_LLM_ROLES
        }
        self.agent_llms = {
            role: materialize(configuration["agent"][role], role)
            for role in SIM_ENGINE_AGENT_LLM_ROLES
        }
        # Compatibility only for engine subsystems that still inspect
        # self.llm/self.generator_llm; Generator and Agent execution receive
        # the explicit stage/role registries below.
        self.generator_llm = self.generator_llms["planner"]
        self.llm = self.generator_llm

    def _continuation_wrap_role(self, role: str, base_callable: Any) -> Any:
        """Route one role callable through the durable invocation ledger.

        With no continuation controller this returns the callable unchanged,
        preserving the exact legacy execution path.
        """
        controller = getattr(self, "continuation", None)
        structure_plan = getattr(self, "structure_plan", None)
        structures_enabled = bool(structure_plan is not None and structure_plan.enabled)
        if controller is None or not callable(base_callable):
            if structures_enabled and callable(base_callable):
                # Parallel structures without continuation: give the engine
                # turn back at the provider wait, inside a capacity slot.
                return wrap_role_for_structures(
                    role, base_callable, lambda: getattr(self, "structure_capacity", None)
                )
            return base_callable
        if structures_enabled:
            controller.ledger.structure_capacity = self.structure_capacity
        return controller.wrap_role(role, base_callable)

    def _materialize_elements(self) -> dict[str, Any]:
        """
        Summary:
            Create Agent and Generator runtime objects from the step-0 plan
            element descriptors, apply attributes, parse contracts, inject
            shared LLM, and mirror state into each element's json_task.

        Process Steps:
            1. Validate the elements section of the step-0 plan.
            2. Iterate element descriptors and create objects by type.
            3. Apply runtime attributes from each descriptor.
            4. Parse contract content when provided.
            5. Inject shared LLM when element lacks a callable LLM.
            6. Mirror key runtime values into element json_task.
            7. Enforce unique ids and populate self.elements registry.
            8. Return creation summary.

        Args:
            None.

        Returns:
            Dictionary with created element ids and counts.

        Raises:
            TypeError: If elements section is not a list or descriptor is not a dict.
            ValueError: If descriptor is missing required keys, has unsupported type,
                        or has duplicate ids.
        """
        # STEP 1 - Config normalization subsystem: validate elements section.
        elements_plan = self._step_0_plan.get("elements", [])
        if not isinstance(elements_plan, list):
            raise TypeError("step_0_plan['elements'] must be a list of element descriptors")

        # STEP 2 - Element runtime subsystem: iterate descriptors and create objects.
        created_elements: dict[Any, Any] = {}
        created_agent_ids: list[Any] = []
        created_generator_ids: list[Any] = []
        contract_digestion: dict[Any, dict[str, Any]] = {}

        for desc in elements_plan:
            if not isinstance(desc, dict):
                raise TypeError("Each element descriptor must be a dictionary")

            element_id = desc.get("id")
            element_type = str(desc.get("type", "")).strip().lower()

            if element_id is None:
                raise ValueError("Element descriptor missing required 'id' key")
            if str(element_id).strip().casefold() == "outcome-system":
                raise ValueError(
                    "Element id 'outcome-system' belongs to a removed subsystem"
                )
            if str(element_id).strip().casefold() in {"terminate", "temporary_exit"}:
                raise ValueError(
                    f"Element id {element_id!r} is reserved runtime vocabulary"
                )
            if element_type not in ("agent", "generator"):
                raise ValueError(f"Unsupported element type '{element_type}' for element '{element_id}'. Must be 'agent' or 'generator'.")
            if element_id in created_elements:
                raise ValueError(f"Duplicate element id: {element_id}")

            legacy_memory_keys = sorted({"memory_enabled", "memory_capacity"} & set(desc.keys()))
            if legacy_memory_keys:
                raise ValueError(
                    f"Legacy memory keys are not supported for element '{element_id}': {', '.join(legacy_memory_keys)}"
                )
            if "network_snapshot_access" in desc:
                raise ValueError(
                    f"Element descriptor '{element_id}' uses removed "
                    "network_snapshot_access; authored directed edges define "
                    "network visibility and routing"
                )

            # STEP 3 - Element runtime subsystem: create object by type with descriptor values.
            narrative = str(desc.get("narrative", ""))
            element_active = bool(desc.get("element_active", True))
            contract_content = desc.get("contract") if element_type == "generator" else None
            digestion_trace = {
                "contract_present": contract_content is not None,
                "prompt_design_present": desc.get("agent_prompt_design") is not None,
                "read_contract_called": False,
                "status": "not_provided",
                "ingestion_owner": "agent_prompt_design" if element_type == "agent" else "generator",
                "prompt_static_populated": False,
                "task_planner_instructions_populated": False,
                "responder_instructions_populated": False,
                "profile_populated": False,
                "profile_field_count": 0,
                "pathways_present": False,
                "pathway_record_count": 0,
                "task_populated": False,
                "error": None,
            }

            if element_type == "agent":
                reject_legacy_agent_prompt_fields(
                    desc, label=f"Agent descriptor {element_id!r}"
                )
                if "memory_summarize" not in desc or "memory_token_limit" not in desc:
                    raise ValueError(
                        f"Agent descriptor '{element_id}' must define memory_summarize and memory_token_limit"
                    )
                memory_summarize = desc.get("memory_summarize")
                memory_token_limit = desc.get("memory_token_limit")
                if not isinstance(memory_summarize, bool):
                    raise TypeError(f"Agent descriptor '{element_id}' memory_summarize must be bool")
                if (
                    isinstance(memory_token_limit, bool)
                    or not isinstance(memory_token_limit, int)
                    or memory_token_limit <= 0
                ):
                    raise ValueError(
                        f"Agent descriptor '{element_id}' memory_token_limit must be a positive integer"
                    )
                agent_type = _normalize_agent_type(desc.get("agent_type"))
                if agent_type is None:
                    raise ValueError(
                        f"Agent descriptor '{element_id}' must define a non-empty agent_type"
                    )
                if "profile" not in desc:
                    raise ValueError(
                        f"Agent descriptor '{element_id}' must define profile"
                    )
                profile = validate_agent_profile(desc.get("profile"))
                pathways = normalize_agent_pathways(desc.get("pathways"))
                self_termination_access = desc.get("self_termination_access", False)
                if not isinstance(self_termination_access, bool):
                    raise TypeError(
                        f"Agent descriptor '{element_id}' self_termination_access must be bool"
                    )
                temporary_exit_access = desc.get("temporary_exit_access", False)
                if not isinstance(temporary_exit_access, bool):
                    raise TypeError(
                        f"Agent descriptor '{element_id}' temporary_exit_access must be bool"
                    )
                prompt_design = validate_agent_prompt_design(
                    desc.get("agent_prompt_design"),
                    self_termination_access=self_termination_access,
                    temporary_exit_access=temporary_exit_access,
                )
                element_obj = Agent(
                    id=element_id,
                    narrative=narrative,
                    element_active=element_active,
                    memory_summarize=memory_summarize,
                    memory_token_limit=memory_token_limit,
                    profile=profile,
                    agent_prompt_design=prompt_design,
                    allow_sharing=desc.get("allow_sharing", True),
                    pathway_retention_limit=desc.get("pathway_retention_limit", 60),
                    decomposition_query_limit=desc.get("decomposition_query_limit"),
                    pathway_embeddings=self._step_0_plan.get("run_config", {}).get("pathway_embeddings"),
                    self_termination_access=self_termination_access,
                    temporary_exit_access=temporary_exit_access,
                    agent_type=agent_type,
                    pathways=pathways,
                    exposures=desc.get("exposures", {}),
                )
                digestion_trace["status"] = "success"
                digestion_trace["profile_populated"] = True
                digestion_trace["profile_field_count"] = len(profile)
                digestion_trace["pathways_present"] = pathways is not None
                digestion_trace["pathway_record_count"] = len(pathways or [])
                setattr(
                    element_obj,
                    "push_inactive_snapshots",
                    bool(desc.get("push_inactive_snapshots", self._push_inactive_element_snapshots)),
                )
                created_agent_ids.append(element_id)
            else:
                generator_memory_keys = sorted({"memory_summarize", "memory_token_limit"} & set(desc.keys()))
                if generator_memory_keys:
                    raise ValueError(
                        f"Generator descriptor '{element_id}' does not support memory configuration keys: {', '.join(generator_memory_keys)}"
                    )
                element_obj = Generator(
                    id=element_id,
                    narrative=narrative,
                    element_active=element_active,
                    abm_snapshot_access=desc.get(
                        "abm_snapshot_access",
                        "none",
                    ),
                    max_tool_tasks=desc.get(
                        "max_tool_tasks",
                        DEFAULT_GENERATOR_MAX_TOOL_TASKS,
                    ),
                )
                created_generator_ids.append(element_id)

            # STEP 4 - Generator retains its existing contract ingestion. Agent
            # prompt design was already validated and installed atomically.
            if contract_content is not None:
                element_obj.contract = contract_content
                json_task = getattr(element_obj, "json_task", None)
                if isinstance(json_task, dict):
                    json_task["contract"] = contract_content
                read_contract_fn = getattr(element_obj, "read_contract", None)
                if callable(read_contract_fn):
                    digestion_trace["read_contract_called"] = True
                    try:
                        read_contract_fn(contract_content)
                        digestion_trace["status"] = "success"
                    except Exception as exc:
                        digestion_trace["status"] = "failed"
                        digestion_trace["error"] = str(exc)
                        self._record_error(
                            stage="materialize_elements",
                            dp=None,
                            tick=None,
                            step_id="read_contract",
                            error=f"contract_parse_failed:{element_id}:{exc}",
                        )
                else:
                    digestion_trace["status"] = "missing_reader"

            # STEP 5 - LLM subsystem: Generator receives its three-stage
            # registry; Agent receives the complete six-stage registry.
            if element_type == "agent":
                element_obj.configure_agentic_runtime(
                    run_id=self.run_id,
                    **({"decomposition_contract_version": self.config["decomposition_contract_version"]}
                       if self.config.get("decomposition_contract_version") is not None else {}),
                    llm_roles={role: bind_preview_role(fn, element_type="Agent", element_id=element_id, role=role)
                               for role, fn in self.agent_llms.items()},
                )
            elif self.generator_llms:
                element_obj.configure_generator_runtime(
                    stage_llms={role: bind_preview_role(fn, element_type="Generator", element_id=element_id, role=role)
                                for role, fn in self.generator_llms.items()},
                )
            elif callable(self.generator_llm):
                element_obj.llm = self.generator_llm

            # STEP 6 - Element runtime subsystem: mirror runtime values into json_task.
            json_task = getattr(element_obj, "json_task", None)
            if isinstance(json_task, dict):
                json_task["element_active"] = element_active
                if element_type == "agent":
                    json_task["agent_id"] = element_id
                    json_task["agent_type"] = _normalize_agent_type(
                        getattr(element_obj, "agent_type", None)
                    )
                    json_task["push_inactive_snapshots"] = bool(
                        getattr(element_obj, "push_inactive_snapshots", self._push_inactive_element_snapshots)
                    )
                    digestion_trace["task_planner_instructions_populated"] = bool(
                        str(json_task.get("task_planner_instructions", "")).strip()
                    )
                    digestion_trace["responder_instructions_populated"] = bool(
                        str(json_task.get("responder_instructions", "")).strip()
                    )
                else:
                    json_task["generator_id"] = element_id
                if contract_content is not None:
                    json_task["contract"] = contract_content
                digestion_trace["prompt_static_populated"] = bool(
                    str(json_task.get("prompt_static", "")).strip()
                )
                if element_type != "agent":
                    digestion_trace["profile_populated"] = bool(
                        str(json_task.get("profile", "")).strip()
                    )
                digestion_trace["task_populated"] = bool(
                    str(json_task.get("task", "")).strip()
                )

            # STEP 7 - Element runtime subsystem: add to created registry.
            created_elements[element_id] = element_obj
            contract_digestion[element_id] = digestion_trace

        # STEP 8 - Lifecycle subsystem: populate processor element registry.
        self.elements = created_elements
        self._install_structure_dispatch_gates()

        # STEP 9 - Report aggregation subsystem: return creation summary.
        return {
            "created_count": len(created_elements),
            "agent_ids": sorted(created_agent_ids, key=str),
            "generator_ids": sorted(created_generator_ids, key=str),
            "contract_digestion": contract_digestion,
        }

    def _install_structure_dispatch_gates(self) -> None:
        """Parallel structures without continuation: Agent embedding requests
        are provider requests too. Route them through the run-wide capacity
        limit and give the engine turn back while they wait (continuation
        runs gate them in the invocation ledger instead)."""
        structure_plan = getattr(self, "structure_plan", None)
        if (structure_plan is None or not structure_plan.enabled
                or getattr(self, "continuation", None) is not None):
            return

        def gate(provider: Any, function: Any, *, label: str = "embedding") -> Any:
            return gated_provider_call(function, provider, getattr(self, "structure_capacity", None),
                                       label=label)

        for element_obj in self.elements.values():
            registry = getattr(element_obj, "pathway_retrieval_registry", None)
            if registry is not None:
                registry.dispatch_gate = gate

    def _materialize_abm(self) -> dict[str, Any]:
        """
        Summary:
            Create the ABM subsystem instance from the step-0 plan ABM descriptor
            and store DP color maps for later application during execution.

        Process Steps:
            1. Validate the ABM section of the step-0 plan.
            2. Extract grid geometry and create ABM instance.
            3. Store ABM setup keys for use by existing _apply_abm_setup().
            4. Store DP color maps for application during execution.
            5. Return creation summary.

        Args:
            None.

        Returns:
            Dictionary with ABM creation details.

        Raises:
            TypeError: If ABM section is not a dict.
            ValueError: If required ABM config keys are missing.
        """
        # STEP 1 - Config normalization subsystem: validate ABM section.
        abm_plan = self._step_0_plan.get("abm", {})
        if not isinstance(abm_plan, dict):
            raise TypeError("step_0_plan['abm'] must be a dictionary")

        # STEP 2 - ABM subsystem: extract grid geometry and create instance.
        grid_size = int(abm_plan.get("grid_size", 10))
        subgrid_size = int(abm_plan.get("subgrid_size", 5))
        cell_capacity = int(abm_plan.get("cell_capacity", 4))
        default_color = str(abm_plan.get("default_color", "white"))

        self.abm = ABM(
            grid_size=grid_size,
            subgrid_size=subgrid_size,
            cell_capacity=cell_capacity,
            seed=self.seed,
            default_color=default_color,
        )

        # STEP 3 - Config normalization subsystem: store ABM setup keys for _apply_abm_setup().
        self.abm_setup = {
            "initial_positions": abm_plan.get("initial_positions", {}),
            "initial_features": abm_plan.get("initial_features", []),
            "access_level": abm_plan.get("access_level", {}),
            "access_level_entries": abm_plan.get("access_level_entries", []),
        }

        # STEP 4 - DP color subsystem: store raw DP color maps for execution-time application.
        self._dp_colors: dict[int, dict[int, str]] = {}
        raw_dp_colors = abm_plan.get("dp_colors", {})
        if isinstance(raw_dp_colors, dict):
            for dp_key, color_map in raw_dp_colors.items():
                if isinstance(color_map, dict):
                    self._dp_colors[int(dp_key)] = {int(k): str(v) for k, v in color_map.items()}

        # STEP 5 - Report aggregation subsystem: return creation summary.
        return {
            "grid_size": grid_size,
            "subgrid_size": subgrid_size,
            "cell_capacity": cell_capacity,
            "default_color": default_color,
            "dp_color_maps_loaded": len(self._dp_colors),
        }

    def _materialize_network(self) -> dict[str, Any]:
        """
        Summary:
            Create the network subsystem instance from the step-0 plan network
            descriptor and store the signaling payload batch for later replay.

        Process Steps:
            1. Validate the network section of the step-0 plan.
            2. Create network instance.
            3. Extract and store signaling payload batch.
            4. Return creation summary.

        Args:
            None.

        Returns:
            Dictionary with network creation details.

        Raises:
            TypeError: If network section or signaling batch has invalid types.
        """
        # STEP 1 - Config normalization subsystem: validate network section.
        network_plan = self._step_0_plan.get("network", {})
        if not isinstance(network_plan, dict):
            raise TypeError("step_0_plan['network'] must be a dictionary")
        if "access_level" in network_plan:
            raise ValueError(
                "network.access_level has been removed; authored directed edges "
                "are the sole network visibility and routing policy"
            )

        # STEP 2 - Network subsystem: create fresh network instance.
        self.network_obj = network()
        self.network_obj._require_registered_elements = True

        # STEP 3 - Network subsystem: extract and store signaling payload batch.
        self.signaling_payload_batch = network_plan.get("signaling_payload_batch", [])
        if self.signaling_payload_batch is None:
            self.signaling_payload_batch = []
        if not isinstance(self.signaling_payload_batch, list):
            raise TypeError("signaling_payload_batch must be a list")

        # STEP 4 - Report aggregation subsystem: return creation summary.
        return {
            "network_created": True,
            "signaling_payloads_count": len(self.signaling_payload_batch),
        }

    def build_agent_lifecycle_rules(self) -> list[LifeCycleRule]:
        cfg = self._lifecycle_config
        if not isinstance(cfg, dict):
            return []

        raw_rules = cfg.get("rules", [])
        if raw_rules is None:
            raw_rules = []
        if not isinstance(raw_rules, list):
            raise TypeError("lifecycle.rules must be a list")

        rules: list[LifeCycleRule] = []
        for idx, raw_rule in enumerate(raw_rules, start=1):
            if not isinstance(raw_rule, dict):
                raise TypeError("Each lifecycle rule must be a dict")

            target_element_type = str(raw_rule.get("target_element_type", "agent")).strip().lower()
            if target_element_type != "agent":
                continue

            if "rule_id" in raw_rule:
                raw_rule_id = raw_rule["rule_id"]
                if not isinstance(raw_rule_id, str) or not raw_rule_id.strip():
                    raise ValueError(
                        f"Lifecycle rule {idx} rule_id must be a non-empty string"
                    )
                rule_id = raw_rule_id.strip()
            else:
                rule_id = f"rule_{idx}"

            agent_type = (
                _normalize_agent_type(raw_rule.get("agent_type"))
                if "agent_type" in raw_rule
                else "*"
            )

            layer_id = raw_rule.get("layer_id")
            if layer_id is not None:
                layer_id = int(layer_id)

            trigger_color = raw_rule.get("trigger_color")
            if trigger_color is not None:
                trigger_color = str(trigger_color).strip().lower() or None

            budget_raw = raw_rule.get("budget", raw_rule.get("depth", 1))

            rules.append(
                LifeCycleRule(
                    rule_id=rule_id,
                    target_element_type=target_element_type,
                    agent_type=agent_type,
                    layer_id=layer_id,
                    trigger_color=trigger_color,
                    budget=int(budget_raw),
                    action=str(raw_rule.get("action", "activate")).strip().lower(),
                    reason=str(raw_rule.get("reason", "")).strip(),
                )
            )

        _validate_unique_rule_ids(rules)
        return rules

    def _build_agent_temporary_exit_rules(
        self,
        element_obj: Any,
    ) -> list[TemporaryExitRule]:
        """Build the per-agent ordered temporary-exit rows from locked config."""
        prompt_design = getattr(element_obj, "agent_prompt_design", None)
        raw_rules = (
            prompt_design.get("temporary_exit_rules", [])
            if isinstance(prompt_design, dict)
            else []
        )
        if not isinstance(raw_rules, list):
            raw_rules = []
        temporary_rules: list[TemporaryExitRule] = []
        for raw_rule in raw_rules:
            if not isinstance(raw_rule, dict):
                continue
            temporary_rules.append(
                TemporaryExitRule(
                    rule_id=str(raw_rule.get("rule_id", "")).strip(),
                    exit_colors=tuple(
                        str(color).strip().lower()
                        for color in raw_rule.get("exit_colors", [])
                        if str(color).strip()
                    ),
                    return_colors=tuple(
                        str(color).strip().lower()
                        for color in raw_rule.get("return_colors", [])
                        if str(color).strip()
                    ),
                    condition=str(raw_rule.get("condition", "")).strip(),
                )
            )
        return temporary_rules

    def initialize_lifecycle_policy(self) -> dict[str, Any]:
        rules = self.build_agent_lifecycle_rules()
        configuration_issues = validate_temporary_exit_configuration(
            {
                element_id: {
                    "temporary_exit_access": getattr(element, "temporary_exit_access", False),
                    "agent_type": getattr(element, "agent_type", None),
                    "agent_prompt_design": getattr(element, "agent_prompt_design", None),
                }
                for element_id, element in self.elements.items()
                if str(getattr(element, "element_type", "")).strip().lower() == "agent"
            },
            {"rules": [asdict(rule) for rule in rules]},
            self._step_0_plan.get("abm"),
        )
        if configuration_issues:
            raise ValueError("\n".join(issue.message for issue in configuration_issues))
        attached_agent_ids: list[Any] = []
        temporary_exit_agent_count = 0
        if self.abm is not None:
            self.abm.push_inactive_element_snapshots = self._push_inactive_element_snapshots
        if self.network_obj is not None:
            self.network_obj.push_inactive_element_snapshots = self._push_inactive_element_snapshots

        for element_id, element_obj in self.elements.items():
            if str(getattr(element_obj, "element_type", "")).strip().lower() != "agent":
                continue

            temporary_rules = self._build_agent_temporary_exit_rules(element_obj)
            if not rules and not temporary_rules:
                continue

            element_obj.lifecycle_runtime = LifeCycleRuntime(
                element_id=element_id,
                rules=rules,
                temporary_rules=temporary_rules,
            )
            if temporary_rules:
                temporary_exit_agent_count += 1
            update_active_fn = getattr(element_obj, "update_element_active_to_json_task", None)
            if callable(update_active_fn):
                update_active_fn(False)
            else:
                setattr(element_obj, "element_active", False)
                if isinstance(getattr(element_obj, "json_task", None), dict):
                    element_obj.json_task["element_active"] = False
            if isinstance(getattr(element_obj, "json_task", None), dict):
                element_obj.json_task["lifecycle_state"] = element_obj.lifecycle_runtime.export_state()
            attached_agent_ids.append(element_id)

        return {
            "enabled": bool(attached_agent_ids),
            "rules_count": len(rules),
            "temporary_exit_agents": temporary_exit_agent_count,
            "attached_agent_ids": sorted(attached_agent_ids, key=str),
            "push_inactive_element_snapshots": self._push_inactive_element_snapshots,
        }

    def _build_agent_lifecycle_snapshot_bundle(
        self,
        agent_obj: Any,
        dp: int,
        tick: int,
    ) -> dict[str, Any]:
        agent_id = getattr(agent_obj, "id", None)
        subgrid_id = None
        if self.abm is not None:
            pos = getattr(self.abm, "agent_positions", {}).get(agent_id)
            if pos is not None:
                subgrid_id = getattr(self.abm, "cell_to_subgrid", {}).get(pos)

        return {
            "element_snapshot": {
                "element_id": agent_id,
                "element_type": str(getattr(agent_obj, "element_type", "")).strip().lower(),
                "agent_type": _normalize_agent_type(getattr(agent_obj, "agent_type", None)),
                "element_active": bool(getattr(agent_obj, "element_active", False)),
                "subgrid": subgrid_id,
            },
            "abm_snapshot": self._build_internal_lifecycle_abm_snapshot(agent_id),
            "network_snapshot": self._build_internal_lifecycle_network_snapshot(agent_id),
            "decision_point": dp,
            "tick": tick,
        }

    def _build_internal_lifecycle_abm_snapshot(self, agent_id: Any) -> Any:
        if self.abm is None:
            return None
        try:
            position = self.abm.agent_positions.get(agent_id)
            subgrid_id = self.abm.cell_to_subgrid.get(position)
            if subgrid_id is None:
                return None
            return self.abm.build_subgrid_snapshot(
                subgrid_id=int(subgrid_id),
                include_adjacent=False,
            )
        except Exception:
            return None

    def _build_internal_lifecycle_network_snapshot(
        self,
        agent_id: Any,
    ) -> dict[str, Any] | None:
        if self.network_obj is None:
            return None

        layers: list[dict[str, Any]] = []
        for layer_id, graph_obj in sorted(
            self.network_obj.layer_index.items(),
            key=lambda item: item[0],
        ):
            has_exact_identity = any(
                type(node_id) is type(agent_id) and node_id == agent_id
                for node_id in graph_obj.nodes
            )
            if not has_exact_identity:
                continue

            layers.append(
                {
                    "layer_id": int(layer_id),
                    "present": True,
                }
            )

        return {
            "element_id": agent_id,
            "layers": layers,
        }

    def _sync_element_lifecycle_state_record(
        self,
        element_id: Any,
        dp: int,
        tick: int,
        step_id: str,
        source: str,
    ) -> dict[str, Any]:
        element_obj = self.elements.get(element_id)
        runtime = getattr(element_obj, "lifecycle_runtime", None) if element_obj is not None else None
        runtime_state = dict(runtime.export_state()) if isinstance(runtime, LifeCycleRuntime) else {}
        record = {
            "element_id": element_id,
            "element_active": bool(getattr(element_obj, "element_active", False)) if element_obj is not None else False,
            "terminal": bool(runtime_state.get("terminated", False)),
            "reason": "",
            "source": source,
            "source_dp": dp,
            "source_tick": tick,
            "source_step_id": step_id,
            "rule_id": runtime_state.get("currentRuleId"),
            "revision": self._lifecycle_revision,
            **runtime_state,
        }
        self.element_lifecycle_state[element_id] = record
        if element_obj is not None and isinstance(getattr(element_obj, "json_task", None), dict):
            element_obj.json_task["lifecycle_state"] = runtime_state
        return record

    def _evaluate_active_agent_lifecycle_after_execution(
        self,
        agent_obj: Any,
        dp: int,
        tick: int,
        step_id: str,
    ) -> dict[str, Any]:
        runtime = getattr(agent_obj, "lifecycle_runtime", None)
        if not isinstance(runtime, LifeCycleRuntime):
            return {"enabled": False, "reason": "not_lifecycle_managed"}

        consumption = runtime.consume_execution(
            decision_point=dp,
            reason="scheduled_execution_attempt",
        )
        desired_active = bool(consumption.element_active_for_current_dp) and not bool(runtime.terminated)
        terminal = bool(runtime.terminated)
        lifecycle_change = self._apply_element_lifecycle_command(
            command={
                "target_element_id": getattr(agent_obj, "id", None),
                "element_active": desired_active,
                "terminal": terminal,
                "reason": consumption.reason,
                "rule_id": consumption.rule_id,
                "configured_budget": consumption.configured_budget,
                "remaining_executions": consumption.remaining_executions,
                "current_rule_entry_decision_point": consumption.current_rule_entry_decision_point,
                "last_execution_decision_point": consumption.last_execution_decision_point,
            },
            dp=dp,
            tick=tick,
            step_id=step_id,
            source="policy_post_execution",
        )

        refresh_result = None
        if lifecycle_change.get("changed"):
            refresh_result = self._refresh_runtime_context_after_lifecycle_change(dp=dp, tick=tick)
            lifecycle_change["refresh_result"] = refresh_result

        return {
            "enabled": True,
            "consumption": asdict(consumption),
            "lifecycle_change": lifecycle_change,
            "refresh_result": refresh_result,
        }

    def _apply_agent_self_termination_request(
        self,
        *,
        agent_obj: Any,
        action_result: Any,
        dp: int,
        tick: int,
        step_id: str,
    ) -> dict[str, Any]:
        """Validate and apply one processor-owned Agent self-termination request."""
        report: dict[str, Any] = {
            "requested": 0,
            "applied": 0,
            "rejected": 0,
            "rejections": [],
            "lifecycle_change": None,
            "refresh_result": None,
        }
        if not isinstance(action_result, dict):
            return report
        requests = action_result.get("lifecycle_requests", [])
        if not isinstance(requests, list):
            report["rejected"] = 1
            report["rejections"].append({"reason": "lifecycle_requests_must_be_list"})
            return report
        report["requested"] = len(requests)
        if not requests:
            return report
        if len(requests) != 1:
            report["rejected"] = len(requests)
            report["rejections"].append({"reason": "exactly_one_request_required"})
            return report

        request = requests[0]
        agent_id = getattr(agent_obj, "id", None)
        expected_keys = {
            "type",
            "requester_id",
            "target_element_id",
            "receiver_id",
            "content",
            "tool_task_id",
            "source_task_id",
            "decision_context_id",
            "plan_schema_version",
            "termination_decision",
            "final_leaf",
        }
        reason = None
        if not bool(getattr(agent_obj, "self_termination_access", False)):
            reason = "self_termination_access_disabled"
        elif not isinstance(request, dict) or set(request) != expected_keys:
            reason = "invalid_lifecycle_request_schema"
        elif request.get("type") != "terminate_self":
            reason = "invalid_lifecycle_request_type"
        elif request.get("requester_id") != agent_id or request.get("target_element_id") != agent_id:
            reason = "requester_must_target_self"
        elif request.get("receiver_id") != "terminate" or request.get("content") != ["TRUE"]:
            reason = "invalid_reserved_termination_tool"
        elif request.get("source_task_id") is not None:
            reason = "termination_source_task_id_must_be_null"
        elif not isinstance(request.get("tool_task_id"), str) or not re.fullmatch(
            r"TP[1-9][0-9]*", request.get("tool_task_id")
        ):
            reason = "invalid_termination_tool_task_id"
        elif not isinstance(request.get("decision_context_id"), str) or not request.get(
            "decision_context_id"
        ).strip():
            reason = "invalid_termination_decision_context_id"
        elif request.get("plan_schema_version") != "simulation_agent_tool_plan.v3" and not (
            bool(getattr(agent_obj, "temporary_exit_access", False))
            and request.get("plan_schema_version") == "simulation_agent_tool_plan.v4"
        ):
            reason = "invalid_tool_plan_schema_version"
        elif request.get("final_leaf") is not True:
            reason = "termination_control_must_be_final_leaf"
        else:
            decision = request.get("termination_decision")
            if (
                not isinstance(decision, dict)
                or set(decision) != {"decision", "reason", "tool_task_id"}
                or decision.get("decision") != "terminate"
                or decision.get("tool_task_id") != request.get("tool_task_id")
                or not str(decision.get("reason", "")).strip()
            ):
                reason = "invalid_termination_decision_provenance"

        if reason is not None:
            report["rejected"] = 1
            report["rejections"].append(
                {"reason": reason, "tool_task_id": request.get("tool_task_id") if isinstance(request, dict) else None}
            )
            return report

        runtime = getattr(agent_obj, "lifecycle_runtime", None)
        runtime_state = (
            dict(runtime.export_state()) if isinstance(runtime, LifeCycleRuntime) else {}
        )
        decision_reason = str(request["termination_decision"]["reason"]).strip()
        lifecycle_change = self._apply_element_lifecycle_command(
            command={
                "target_element_id": agent_id,
                "element_active": False,
                "terminal": True,
                "reason": decision_reason,
                "rule_id": runtime_state.get("currentRuleId"),
                "configured_budget": runtime_state.get("configuredBudget"),
                "remaining_executions": runtime_state.get("remainingExecutions"),
                "current_rule_entry_decision_point": runtime_state.get("currentRuleEntryDecisionPoint"),
                "last_execution_decision_point": runtime_state.get("lastExecutionDecisionPoint"),
            },
            dp=dp,
            tick=tick,
            step_id=step_id,
            source="agent_self_termination_tool",
        )
        report["lifecycle_change"] = lifecycle_change
        if lifecycle_change.get("ok"):
            report["applied"] = 1
            refresh_result = self._refresh_runtime_context_after_lifecycle_change(
                dp=dp,
                tick=tick,
            )
            report["refresh_result"] = refresh_result
            lifecycle_change["refresh_result"] = refresh_result
        else:
            report["rejected"] = 1
            report["rejections"].append(
                {"reason": lifecycle_change.get("error", "lifecycle_apply_failed")}
            )
        return report

    def _apply_agent_temporary_exit_request(
        self,
        *,
        agent_obj: Any,
        action_result: Any,
        dp: int,
        tick: int,
        step_id: str,
    ) -> dict[str, Any]:
        """Validate and apply one processor-owned Agent temporary-exit request.

        Return colours always resolve from the locked prompt-design rules; the
        generated control content only names an already-configured rule_id.
        """
        report: dict[str, Any] = {
            "requested": 0,
            "applied": 0,
            "rejected": 0,
            "rejections": [],
            "lifecycle_change": None,
            "refresh_result": None,
            "control_type": "temporary_exit",
        }
        if not isinstance(action_result, dict):
            return report
        requests = action_result.get("lifecycle_requests", [])
        if not isinstance(requests, list):
            report["rejected"] = 1
            report["rejections"].append({"reason": "lifecycle_requests_must_be_list"})
            return report
        report["requested"] = len(requests)
        if not requests:
            return report
        if len(requests) != 1:
            report["rejected"] = len(requests)
            report["rejections"].append({"reason": "exactly_one_request_required"})
            return report

        request = requests[0]
        agent_id = getattr(agent_obj, "id", None)
        expected_keys = {
            "type",
            "requester_id",
            "target_element_id",
            "receiver_id",
            "content",
            "tool_task_id",
            "source_task_id",
            "decision_context_id",
            "plan_schema_version",
            "temporary_exit_decision",
            "final_leaf",
        }
        reason = None
        exit_rule_id: str | None = None
        if not bool(getattr(agent_obj, "temporary_exit_access", False)):
            reason = "temporary_exit_access_disabled"
        elif not isinstance(request, dict) or set(request) != expected_keys:
            reason = "invalid_lifecycle_request_schema"
        elif request.get("type") != "temporary_exit":
            reason = "invalid_lifecycle_request_type"
        elif request.get("requester_id") != agent_id or request.get("target_element_id") != agent_id:
            reason = "requester_must_target_self"
        elif request.get("receiver_id") != "temporary_exit":
            reason = "invalid_reserved_temporary_exit_tool"
        elif not (
            isinstance(request.get("content"), list)
            and len(request["content"]) == 1
            and isinstance(request["content"][0], dict)
            and set(request["content"][0]) == {"rule_id"}
            and isinstance(request["content"][0].get("rule_id"), str)
            and request["content"][0].get("rule_id").strip()
        ):
            reason = "invalid_temporary_exit_content_shape"
        else:
            exit_rule_id = request["content"][0]["rule_id"].strip()
            configured_rule_ids: set[str] = set()
            prompt_design = getattr(agent_obj, "agent_prompt_design", None)
            raw_rules = (
                prompt_design.get("temporary_exit_rules", [])
                if isinstance(prompt_design, dict)
                else []
            )
            if isinstance(raw_rules, list):
                for raw_rule in raw_rules:
                    if (
                        isinstance(raw_rule, dict)
                        and isinstance(raw_rule.get("rule_id"), str)
                        and raw_rule["rule_id"].strip()
                    ):
                        configured_rule_ids.add(raw_rule["rule_id"].strip())
            if exit_rule_id not in configured_rule_ids:
                reason = "unknown_temporary_exit_rule"
            elif request.get("source_task_id") is not None:
                reason = "temporary_exit_source_task_id_must_be_null"
            elif not isinstance(request.get("tool_task_id"), str) or not re.fullmatch(
                r"TP[1-9][0-9]*", request.get("tool_task_id")
            ):
                reason = "invalid_temporary_exit_tool_task_id"
            elif not isinstance(request.get("decision_context_id"), str) or not request.get(
                "decision_context_id"
            ).strip():
                reason = "invalid_temporary_exit_decision_context_id"
            elif request.get("plan_schema_version") != "simulation_agent_tool_plan.v4":
                reason = "invalid_tool_plan_schema_version"
            elif request.get("final_leaf") is not True:
                reason = "temporary_exit_control_must_be_final_leaf"
            else:
                decision = request.get("temporary_exit_decision")
                if (
                    not isinstance(decision, dict)
                    or set(decision) != {"decision", "reason", "tool_task_id", "rule_id"}
                    or decision.get("decision") != "temporary_exit"
                    or decision.get("tool_task_id") != request.get("tool_task_id")
                    or decision.get("rule_id") != exit_rule_id
                    or not str(decision.get("reason", "")).strip()
                ):
                    reason = "invalid_temporary_exit_decision_provenance"

        if reason is not None:
            report["rejected"] = 1
            report["rejections"].append(
                {"reason": reason, "tool_task_id": request.get("tool_task_id") if isinstance(request, dict) else None}
            )
            return report

        runtime = getattr(agent_obj, "lifecycle_runtime", None)
        if not isinstance(runtime, LifeCycleRuntime):
            report["rejected"] = 1
            report["rejections"].append({"reason": "not_lifecycle_managed"})
            return report

        decision_reason = str(request["temporary_exit_decision"]["reason"]).strip()
        exit_result = runtime.enter_temporary_exit(
            rule_id=exit_rule_id,
            decision_point=dp,
            reason=decision_reason or f"temporary_exit:{exit_rule_id}",
        )
        if not exit_result.get("ok"):
            report["rejected"] = 1
            report["rejections"].append(
                {"reason": exit_result.get("reason", "temporary_exit_apply_failed")}
            )
            return report
        report["exit_result"] = exit_result

        runtime_state = dict(runtime.export_state())
        lifecycle_change = self._apply_element_lifecycle_command(
            command={
                "target_element_id": agent_id,
                "element_active": False,
                "terminal": False,
                "reason": decision_reason or f"temporary_exit:{exit_rule_id}",
                "rule_id": runtime_state.get("currentRuleId"),
                "configured_budget": runtime_state.get("configuredBudget"),
                "remaining_executions": runtime_state.get("remainingExecutions"),
                "current_rule_entry_decision_point": runtime_state.get("currentRuleEntryDecisionPoint"),
                "last_execution_decision_point": runtime_state.get("lastExecutionDecisionPoint"),
            },
            dp=dp,
            tick=tick,
            step_id=step_id,
            source="agent_temporary_exit_tool",
        )
        report["lifecycle_change"] = lifecycle_change
        if lifecycle_change.get("ok"):
            report["applied"] = 1
            refresh_result = self._refresh_runtime_context_after_lifecycle_change(
                dp=dp,
                tick=tick,
            )
            report["refresh_result"] = refresh_result
            lifecycle_change["refresh_result"] = refresh_result
        else:
            report["rejected"] = 1
            report["rejections"].append(
                {"reason": lifecycle_change.get("error", "lifecycle_apply_failed")}
            )
        return report

    def _apply_agent_lifecycle_control_request(
        self,
        *,
        agent_obj: Any,
        action_result: Any,
        dp: int,
        tick: int,
        step_id: str,
    ) -> dict[str, Any]:
        """Dispatch one processor-owned lifecycle control from a plan leaf."""
        if isinstance(action_result, dict):
            requests = action_result.get("lifecycle_requests")
            request_type = (
                requests[0].get("type")
                if isinstance(requests, list)
                and requests
                and isinstance(requests[0], dict)
                else None
            )
            if request_type == "temporary_exit":
                return self._apply_agent_temporary_exit_request(
                    agent_obj=agent_obj,
                    action_result=action_result,
                    dp=dp,
                    tick=tick,
                    step_id=step_id,
                )
        report = self._apply_agent_self_termination_request(
            agent_obj=agent_obj,
            action_result=action_result,
            dp=dp,
            tick=tick,
            step_id=step_id,
        )
        report["control_type"] = "terminate_self"
        return report

    def _run_dp_boundary_lifecycle(self, dp: int, refresh: bool) -> dict[str, Any]:
        changes: list[dict[str, Any]] = []
        element_results: dict[Any, Any] = {}

        for element_id in sorted(self.elements.keys(), key=str):
            element_obj = self.elements[element_id]
            if str(getattr(element_obj, "element_type", "")).strip().lower() != "agent":
                continue

            runtime = getattr(element_obj, "lifecycle_runtime", None)
            if not isinstance(runtime, LifeCycleRuntime):
                continue

            snapshot_bundle = self._build_agent_lifecycle_snapshot_bundle(
                agent_obj=element_obj,
                dp=dp,
                tick=0,
            )
            decision = runtime.calculate(
                snapshot_bundle=snapshot_bundle,
                decision_point=dp,
            )

            desired_active = bool(decision.element_active_for_current_dp) and not bool(runtime.terminated)
            terminal = bool(runtime.terminated)
            current_active = bool(getattr(element_obj, "element_active", False))
            existing_record = self.element_lifecycle_state.get(element_id, {})
            current_terminal = bool(existing_record.get("terminal", False))

            lifecycle_change = None
            if current_active != desired_active or current_terminal != terminal:
                lifecycle_change = self._apply_element_lifecycle_command(
                    command={
                        "target_element_id": element_id,
                        "element_active": desired_active,
                        "terminal": terminal,
                        "reason": decision.reason,
                        "rule_id": decision.rule_id or decision.matched_rule_id,
                        "configured_budget": decision.configured_budget,
                        "remaining_executions": decision.remaining_executions,
                        "current_rule_entry_decision_point": decision.current_rule_entry_decision_point,
                        "last_execution_decision_point": decision.last_execution_decision_point,
                    },
                    dp=dp,
                    tick=0,
                    step_id="dp_boundary_lifecycle",
                    source="policy_dp_boundary",
                )
                changes.append(lifecycle_change)
            else:
                self._sync_element_lifecycle_state_record(
                    element_id=element_id,
                    dp=dp,
                    tick=0,
                    step_id="dp_boundary_lifecycle",
                    source="policy_dp_boundary",
                )

            element_results[element_id] = {
                "enabled": True,
                "decision": asdict(decision),
                "lifecycle_change": lifecycle_change,
            }

        refresh_result = None
        if refresh and any(change.get("changed") for change in changes):
            refresh_result = self._refresh_runtime_context_after_lifecycle_change(dp=dp, tick=0)
            for change in changes:
                if change.get("changed"):
                    change["refresh_result"] = refresh_result

        return {
            "changes": changes,
            "element_results": element_results,
            "refresh_result": refresh_result,
        }

    def _run_inactive_lifecycle_checks(self, dp: int, tick: int, refresh: bool) -> dict[str, Any]:
        if int(tick) != 0:
            return {
                "changes": [],
                "element_results": {},
                "refresh_result": None,
                "authority": "dp_boundary_only",
            }
        return self._run_dp_boundary_lifecycle(dp=dp, refresh=refresh)



                 
 
 
    def _resolve_agent_spatial_context(self, agent_id: Any) -> dict[str, Any]:
        """
        Summary:
            Resolve the agent's current ABM spatial context.

        Process Steps:
            1. Initialize empty context structure.
            2. Resolve agent position from ABM state.
            3. Resolve subgrid id and color from position mapping.
            4. Return normalized context payload.

        Args:
            agent_id: Target agent identifier.

        Returns:
            Dictionary with `position`, `subgrid_id`, and `subgrid_color`.

        Raises:
            None.
        """
        out = {"position": None, "subgrid_id": None, "subgrid_color": None}
        if self.abm is None:
            return out

        pos = getattr(self.abm, "agent_positions", {}).get(agent_id)
        if pos is None:
            return out

        pos_tuple = tuple(pos)
        sid = getattr(self.abm, "cell_to_subgrid", {}).get(pos_tuple)
        color = None
        if sid is not None:
            color = getattr(self.abm, "subgrid_colors", {}).get(sid)

        out["position"] = [int(pos_tuple[0]), int(pos_tuple[1])]
        out["subgrid_id"] = sid
        out["subgrid_color"] = color
        return out

    def _apply_element_lifecycle_command(
        self,
        command: dict[str, Any],
        dp: int,
        tick: int,
        step_id: str,
        source: str,
        sync_abm: bool = True,
    ) -> dict[str, Any]:
        target_element_id = command.get("target_element_id")
        element_obj = self.elements.get(target_element_id)
        if element_obj is None:
            msg = "element_not_found"
            self._record_error(
                stage="lifecycle",
                dp=dp,
                tick=tick,
                step_id=step_id,
                error=msg,
                detail={"element_id": target_element_id},
            )
            return {"ok": False, "changed": False, "element_id": target_element_id, "error": msg, "source": source}

        terminal = bool(command.get("terminal", False))
        requested_active = False if terminal else command.get("element_active")
        if not isinstance(requested_active, bool):
            msg = "element_active_must_be_bool"
            self._record_error(
                stage="lifecycle",
                dp=dp,
                tick=tick,
                step_id=step_id,
                error=msg,
                detail={"element_id": target_element_id},
            )
            return {"ok": False, "changed": False, "element_id": target_element_id, "error": msg, "source": source}

        # Fail closed before publishing any ABM/agent active flag: an
        # activation must never violate permanent termination or a temporary
        # hold. Rejections here keep the published state divergent-free.
        lifecycle_guard = getattr(element_obj, "lifecycle_runtime", None)
        if (
            not terminal
            and requested_active is True
            and isinstance(lifecycle_guard, LifeCycleRuntime)
        ):
            if bool(lifecycle_guard.terminated):
                msg = "activation_blocked_element_terminated"
                self._record_error(
                    stage="lifecycle",
                    dp=dp,
                    tick=tick,
                    step_id=step_id,
                    error=msg,
                    detail={"element_id": target_element_id},
                )
                return {"ok": False, "changed": False, "element_id": target_element_id, "error": msg, "source": source}
            if bool(getattr(lifecycle_guard, "temporarily_exited", False)):
                msg = "activation_blocked_temporary_hold"
                self._record_error(
                    stage="lifecycle",
                    dp=dp,
                    tick=tick,
                    step_id=step_id,
                    error=msg,
                    detail={
                        "element_id": target_element_id,
                        "hold_rule_id": getattr(lifecycle_guard, "hold_rule_id", None),
                    },
                )
                return {"ok": False, "changed": False, "element_id": target_element_id, "error": msg, "source": source}

        reason_text = str(command.get("reason", "")).strip()
        existing_record = self.element_lifecycle_state.get(target_element_id, {})
        current_active = bool(getattr(element_obj, "element_active", False))
        current_terminal = bool(existing_record.get("terminal", False))
        rule_id = command.get("rule_id")
        configured_budget = command.get("configured_budget")
        remaining_executions = command.get("remaining_executions")
        current_rule_entry_decision_point = command.get("current_rule_entry_decision_point")
        last_execution_decision_point = command.get("last_execution_decision_point")

        changed = (
            current_active != requested_active
            or current_terminal != terminal
            or existing_record.get("reason", "") != reason_text
            or existing_record.get("rule_id") != rule_id
            or existing_record.get("configured_budget") != configured_budget
            or existing_record.get("remaining_executions") != remaining_executions
            or existing_record.get("current_rule_entry_decision_point") != current_rule_entry_decision_point
            or existing_record.get("last_execution_decision_point") != last_execution_decision_point
        )

        if sync_abm and self.abm is not None and target_element_id in getattr(self.abm, "element_index", {}):
            self.abm.set_element_active(target_element_id, requested_active)
        else:
            update_active_fn = getattr(element_obj, "update_element_active_to_json_task", None)
            if callable(update_active_fn):
                update_active_fn(requested_active)
            else:
                setattr(element_obj, "element_active", requested_active)
                if isinstance(getattr(element_obj, "json_task", None), dict):
                    element_obj.json_task["element_active"] = requested_active
            if self.abm is not None:
                self.abm.element_states[target_element_id] = requested_active

        runtime = getattr(element_obj, "lifecycle_runtime", None)
        runtime_state: dict[str, Any] = {}
        if isinstance(runtime, LifeCycleRuntime):
            if terminal:
                runtime.terminate(reason=reason_text or "policy_termination")
            elif requested_active:
                runtime.activate(reason=reason_text or "policy_reactivation")
            else:
                runtime.deactivate(reason=reason_text or "policy_deactivation")
            runtime_state = dict(runtime.export_state())
            if isinstance(getattr(element_obj, "json_task", None), dict):
                element_obj.json_task["lifecycle_state"] = runtime_state

        self._lifecycle_revision += 1
        event = {
            "ok": True,
            "changed": changed,
            "element_id": target_element_id,
            "element_active": requested_active,
            "terminal": terminal,
            "reason": reason_text,
            "source": source,
            "source_dp": dp,
            "source_tick": tick,
            "source_step_id": step_id,
            "rule_id": rule_id,
            "configured_budget": configured_budget,
            "remaining_executions": remaining_executions,
            "current_rule_entry_decision_point": current_rule_entry_decision_point,
            "last_execution_decision_point": last_execution_decision_point,
            "revision": self._lifecycle_revision,
            "noop_reason": None if changed else "state_unchanged",
            **runtime_state,
        }
        self.element_lifecycle_state[target_element_id] = {
            "element_id": target_element_id,
            "element_active": requested_active,
            "terminal": terminal,
            "reason": reason_text,
            "source": source,
            "source_dp": dp,
            "source_tick": tick,
            "source_step_id": step_id,
            "rule_id": rule_id,
            "configured_budget": configured_budget,
            "remaining_executions": remaining_executions,
            "current_rule_entry_decision_point": current_rule_entry_decision_point,
            "last_execution_decision_point": last_execution_decision_point,
            "revision": self._lifecycle_revision,
            **runtime_state,
        }
        self._lifecycle_events.append(event)
        return event


    def _refresh_runtime_context_after_lifecycle_change(self, dp: int, tick: int) -> dict[str, Any]:
        """
        Summary:
            Refresh ABM and network runtime context after a lifecycle state change.
        """
        self._inject_element_registry()
        abm_push_result: dict[Any, Any] = {}
        if self.abm is not None:
            self.abm.build_abm_system_snapshot(decision_point=dp, tick=tick)
            if getattr(self.abm, "access_level", {}):
                abm_push_result = self.abm.push_ABM_snapshots_to_elements(
                    decision_point=dp,
                    tick=tick,
                )
        network_result = {}
        if self.network_obj is not None:
            network_result = self.network_obj.update_network_snapshot()
        return {
            "abm_push_count": len(abm_push_result),
            "network_snapshot_version": network_result.get("snapshot_version"),
            "network_elements_count": network_result.get("elements_count", 0),
        }

    def _strip_lifecycle_managed_state_commands(
        self,
        commands: dict[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """
        Summary:
            Remove ABM state commands that target lifecycle-managed elements.

        Notes:
            DP-boundary lifecycle policy is the only authority for managed
            agents. State commands for unmanaged elements are preserved.
        """
        if not isinstance(commands, dict):
            return {}, []

        sanitized = dict(commands)
        states_cmd = commands.get("states")
        if not isinstance(states_cmd, list):
            return sanitized, []

        retained_states: list[dict[str, Any]] = []
        blocked_states: list[dict[str, Any]] = []
        for state_cmd in states_cmd:
            if not isinstance(state_cmd, dict):
                retained_states.append(state_cmd)
                continue

            element_id = state_cmd.get("element_id")
            element_obj = self.elements.get(element_id)
            runtime = getattr(element_obj, "lifecycle_runtime", None) if element_obj is not None else None
            if isinstance(runtime, LifeCycleRuntime):
                blocked_states.append(
                    {
                        **state_cmd,
                        "reason": "lifecycle_authority",
                    }
                )
                continue

            retained_states.append(state_cmd)

        if retained_states:
            sanitized["states"] = retained_states
        else:
            sanitized.pop("states", None)

        return sanitized, blocked_states

    def _mirror_lifecycle_from_abm_state_commands(
        self,
        commands: dict[str, Any],
        dp: int,
        tick: int,
        step_id: str,
    ) -> list[dict[str, Any]]:
        """
        Summary:
            Mirror ABM-applied state commands into processor lifecycle state.
        """
        if not isinstance(commands, dict):
            return []

        states_cmd = commands.get("states", [])
        if not isinstance(states_cmd, list):
            return []

        lifecycle_changes: list[dict[str, Any]] = []
        for state_cmd in states_cmd:
            if not isinstance(state_cmd, dict):
                continue
            if "element_id" not in state_cmd or "element_active" not in state_cmd:
                continue
            element_obj = self.elements.get(state_cmd.get("element_id"))
            runtime = getattr(element_obj, "lifecycle_runtime", None) if element_obj is not None else None
            if isinstance(runtime, LifeCycleRuntime):
                continue
            lifecycle_changes.append(
                self._apply_element_lifecycle_command(
                    command={
                        "target_element_id": state_cmd.get("element_id"),
                        "element_active": state_cmd.get("element_active"),
                        "reason": state_cmd.get("reason", "abm_state_command"),
                    },
                    dp=dp,
                    tick=tick,
                    step_id=step_id,
                    source="abm_command",
                    sync_abm=False,
                )
            )
        return lifecycle_changes

    def initialize(self, *, restore_only: bool = False) -> dict[str, Any]:
        """
        Summary:
            Perform one-time runtime bootstrap by materializing all subsystems
            from the step-0 plan, wiring them together, and creating initial
            snapshots required for execution.

        Process Steps:
            1. Reset run-local error/plugin-use trackers.
            2. Apply deterministic seed settings to shared RNG backends.
            3. Materialize element objects from step-0 plan descriptors.
            4. Materialize ABM subsystem from step-0 plan ABM config.
            5. Materialize network subsystem from step-0 plan network config.
            6. Inject element docking registry into all elements.
            7. Register elements in Network subsystem and apply signaling payloads.
            8. Rebuild network snapshots and push them to live elements.
            9. Load elements into ABM subsystem and apply ABM initial setup.
            10. Configure ABM access-level map and optionally push initial snapshots.
            11. Mark processor initialized and return bootstrap diagnostics.

        Args:
            None.

        Returns:
            Dictionary with initialization results from each subsystem stage.

        Raises:
            Propagates any exceptions raised by called subsystem methods.
        """
        # STEP 1 - Lifecycle subsystem: reset per-run trackers.
        self._errors = []
        self._plugins_used = set()
        self.element_lifecycle_state = {}
        self._lifecycle_events = []
        self._lifecycle_revision = 0

        # STEP 2 - Determinism subsystem: synchronize RNG state.
        self._apply_seed()

        # STEP 2.5 - LLM subsystem: materialize LLM callable from step-0 plan descriptor.
        self.materialize_llm()

        # STEP 3 - Step-0 materialization: create element objects from descriptors.
        materialize_elements_result = self._run_dashboard_phase(
            "materialize_elements",
            self._materialize_elements,
            meta={"stage": "initialize"},
        )

        # STEP 4 - Step-0 materialization: create ABM subsystem from config.
        materialize_abm_result = self._run_dashboard_phase(
            "materialize_abm",
            self._materialize_abm,
            meta={"stage": "initialize"},
        )

        # STEP 5 - Step-0 materialization: create network subsystem from config.
        materialize_network_result = self._run_dashboard_phase(
            "materialize_network",
            self._materialize_network,
            meta={"stage": "initialize"},
        )

        # special step: triggers lifecycle 
        lifecycle_system_result = self._run_dashboard_phase(
            "initialize_lifecycle_policy",
            self.initialize_lifecycle_policy,
            meta={"stage": "initialize"},
        )






        # STEP 6 - Element runtime subsystem: inject docking registry.
        injected_result = self._inject_element_registry()

        # STEP 6.1 - Structure subsystem: persistent structures around the
        # same live element objects (restore installs their saved state).
        structures_result = self._build_structures()

        if restore_only:
            # Rebuild object references only. Do not apply signals, setup,
            # initial pushes, callbacks, or provider/scientific operations.
            self._register_elements_to_network()
            self.abm.load_elements(self.elements.values())
            self._configure_abm_access_level()
            self._initialized = True
            return {"initialized": True, "restored": True}

        # STEP 7 - Network subsystem: register elements, apply signaling, build snapshot.
        self._register_elements_to_network()
        network_apply_result = self._run_dashboard_phase(
            "apply_signaling_payloads",
            self._apply_signaling_payloads,
            meta={"stage": "initialize"},
        )
        network_snapshot_result = self.network_obj.update_network_snapshot()

        # STEP 8 - ABM subsystem: load elements, apply setup payload, configure access.
        loaded_elements = self.abm.load_elements(self.elements.values())
        abm_setup_result = self._run_dashboard_phase(
            "apply_abm_setup",
            self._apply_abm_setup,
            meta={"stage": "initialize"},
        )
        self._configure_abm_access_level()

        # STEP 9 - ABM subsystem: optionally push initial ABM snapshots to elements.
        initial_abm_push = {}
        if self.abm.access_level:
            initial_abm_push = self._run_dashboard_phase(
                "initial_abm_push",
                self.abm.push_ABM_snapshots_to_elements,
                decision_point=1,
                tick=0,
                meta={"stage": "initialize"},
            )

        # STEP 10 - Reflection ingestion subsystem: register stable agent id mapping.
        reflection_ingestion_result = self._register_reflection_ingestion_agents()

        # STEP 11 - Lifecycle subsystem: mark initialization complete.
        self._initialized = True

        # STEP 12 - Report aggregation subsystem: return stage-by-stage output.
        initialize_result = {
            "initialized": True,

            "lifecycle_system" : lifecycle_system_result,
            "materialized_elements": materialize_elements_result,
            "materialized_abm": materialize_abm_result,
            "materialized_network": materialize_network_result,
            "registry_injected": injected_result,
            "network_signaling_applied": network_apply_result,
            "network_snapshot": network_snapshot_result,
            "abm_loaded_elements": loaded_elements,
            "abm_setup": abm_setup_result,
            "initial_abm_push": initial_abm_push,
            "reflection_ingestion": reflection_ingestion_result,
        }
        if structures_result.get("structures"):
            initialize_result["structures"] = structures_result
        self._notify_dashboard("on_initialized", self, initialize_result)
        return initialize_result

    def run(self) -> dict[str, Any]:
        """
        Summary:
            Execute the full deterministic simulation run across decision points
            and ticks, then emit a nested run report with global summaries.

        Process Steps:
            1. Ensure processor is initialized (lazy initialize if needed).
            2. Iterate decision points in ascending deterministic order.
            3. Execute each decision point and aggregate tick-level tool metrics.
            4. Optionally build final ABM snapshot based on report options.
            5. Return run-level report including summaries, plugin usage, and errors.

        Args:
                None.

        Returns:
            Complete run report dictionary keyed by decision points and summaries.

        Raises:
            Propagates exceptions from `initialize` or downstream execution methods.
        """
        self._validate_execution_plugins()
        self._write_run_state("running")
        self._trace_terminal(
            "run_start",
            decision_points=self.decision_points,
            ticks_per_decision_point=self.ticks_per_decision_point,
            execution_steps=len(self.execution_plan),
        )
        initialize_result: dict[str, Any] = {"initialized": False, "skipped": False}
        decision_points_report: dict[int, dict[str, Any]] = {}
        total_ticks_run = 0
        total_tools_allowed = 0
        total_tools_rejected = 0
        execution_failures: list[dict[str, Any]] = []
        start_dp = 1
        controller = getattr(self, "continuation", None)
        if controller is not None:
            # Verify support contracts before any state or provider work;
            # unsupported plugins or code drift refuse continuation here.
            controller.verify_support(self)
        try:
            self._persist_step_0_plan_artifacts()
            self._notify_dashboard(
                "start_run",
                self._step_0_plan,
                list(self.execution_plan),
                self.run_id,
            )

            # STEP 1 - Lifecycle subsystem: lazy initialize before executing ticks.
            if not self._initialized:
                initialize_result = self.initialize(restore_only=True) if controller is not None and controller.has_snapshot() else self.initialize()
            else:
                initialize_result = {"initialized": True, "skipped": True}
            execution_failures.extend(
                self._initialization_execution_failures(initialize_result)
            )

            if controller is None:
                self._open_generator_behaviour(None)

            # STEP 1.5 - Continuation subsystem: restore the latest committed
            # boundary (work unit inside a DP or a DP barrier) after
            # materialization. Committed actions are never rerun; the run
            # continues at the exact next element with restored partial
            # report accumulators.
            if controller is not None:
                try:
                    cursor = controller.restore_or_start(self)
                except SimulationComplete:
                    # Every DP barrier is committed; skip straight to verified
                    # finalization with zero provider calls.
                    cursor = {"next_dp": self.decision_points + 1, "active_dp": None}
                self._open_generator_behaviour(controller)
                start_dp = (
                    int(cursor["active_dp"])
                    if cursor.get("active_dp") is not None
                    else int(cursor.get("next_dp", 1))
                )
                restored_report = cursor.get("decision_points_report") or {}
                decision_points_report = {
                    int(key): dict(value) for key, value in restored_report.items()
                }
                for completed_report in decision_points_report.values():
                    completed_summary = completed_report.get("dp_summary", {})
                    total_ticks_run += int(completed_summary.get("ticks_run", 0))
                    total_tools_allowed += int(completed_summary.get("total_tools_allowed", 0))
                    total_tools_rejected += int(completed_summary.get("total_tools_rejected", 0))
                    execution_failures.extend(
                        list(completed_report.get("execution_failures", []) or [])
                    )
                self._trace_terminal(
                    "resume_cursor",
                    start_dp=start_dp,
                    restored_dps=sorted(decision_points_report),
                    active_tick=cursor.get("active_tick"),
                    next_element_ordinal=cursor.get("next_element_ordinal"),
                )

            # STEP 2 - Report aggregation subsystem: initialize run-level counters.
            # STEP 3 - Execution subsystem: iterate configured decision points.
            # A resumable run starts at its active in-progress DP or after its
            # latest committed DP barrier; completed DPs arrive restored from
            # the snapshot cursor.
            for dp in range(start_dp, self.decision_points + 1):
                dp_report = self._run_decision_point(dp=dp)
                decision_points_report[dp] = dp_report
                if controller is not None:
                    controller.commit_dp_barrier(dp, self, decision_points_report)
                dp_summary = dp_report.get("dp_summary", {})
                total_ticks_run += int(dp_summary.get("ticks_run", 0))
                total_tools_allowed += int(dp_summary.get("total_tools_allowed", 0))
                total_tools_rejected += int(dp_summary.get("total_tools_rejected", 0))
                execution_failures.extend(
                    list(dp_report.get("execution_failures", []) or [])
                )

            # STEP 4 - ABM subsystem/report subsystem: optionally include final snapshot.
            include_abm_snapshots = bool(self.report_config.get("include_abm_snapshots", True))
            final_abm_snapshot = (
                self.abm.build_abm_system_snapshot(
                    decision_point=self.decision_points,
                    tick=self.ticks_per_decision_point,
                )
                if include_abm_snapshots
                else None
            )
            run_status = "error" if execution_failures else "success"
            reflection_ingestion_summary = self._finalize_reflection_ingestion(
                status=run_status
            )

            # STEP 5 - Report aggregation subsystem: assemble and return final run report.
            run_report = {
                "status": run_status,
                "run_id": self.run_id,
                "seed": self.seed,
                "config_summary": {
                    "decision_points": self.decision_points,
                    "ticks_per_decision_point": self.ticks_per_decision_point,
                    "execution_steps": len(self.execution_plan),
                },
                "initialize_result": initialize_result,
                "decision_points": decision_points_report,
                "run_summary": {
                    "total_ticks_run": total_ticks_run,
                    "total_tools_allowed": total_tools_allowed,
                    "total_tools_rejected": total_tools_rejected,
                    "final_abm_snapshot": final_abm_snapshot,
                    "final_network_snapshot_version": getattr(self.network_obj, "snapshot_version", None),
                    "lifecycle_events": list(self._lifecycle_events),
                    "plugins_used": sorted(self._plugins_used),
                    "reflection_ingestion": reflection_ingestion_summary,
                    "execution_failure_count": len(execution_failures),
                    "execution_failures": execution_failures,
                    "errors": list(self._errors),
                },
            }
            if getattr(self, "structure_plan", None) is not None and self.structure_plan.enabled:
                run_report["run_summary"]["structure_execution"] = self.structure_execution_diagnostics()
            writer = getattr(self, "generator_behaviour", None)
            if writer is not None:
                writer.close()
                run_report["run_summary"]["generator_behaviour"] = writer.diagnostics()
            self._trace_terminal(
                "run_complete",
                total_ticks_run=total_ticks_run,
                tools_allowed=total_tools_allowed,
                tools_rejected=total_tools_rejected,
                status="ok" if run_status == "success" else "error",
            )
            if controller is not None:
                controller.complete_run(self, run_report)
        except KeyboardInterrupt:
            self._close_generator_behaviour()
            # Cancellation is not a computation failure and never was: keep
            # the legacy propagation contract for the runner's cancel path.
            raise
        except ProviderSuspension as suspension:
            self._close_generator_behaviour()
            # Provider/control suspension: never a scientific failure. No
            # failure report, no lifecycle consumption, no error state.
            if controller is not None:
                controller.suspension(suspension)
            self._trace_terminal(
                "run_suspended",
                status=str(getattr(suspension, "kind", "suspended")),
            )
            raise
        except (
            NeedsAttentionError,
            StateIntegrityError,
            UnsupportedRestoreContractError,
            SimulationComplete,
        ) as attention_exc:
            self._close_generator_behaviour()
            self._trace_terminal(
                "run_needs_attention",
                status=type(attention_exc).__name__,
                error=str(attention_exc)[:500],
            )
            raise
        except Exception as exc:
            self._close_generator_behaviour()
            error_message = f"{exc.__class__.__name__}: {exc}"
            if not any(
                isinstance(item, dict) and item.get("error") == error_message
                for item in getattr(self, "_errors", [])
            ):
                self._record_error(
                    stage="run",
                    dp=None,
                    tick=None,
                    step_id="run",
                    error=error_message,
                )
            reflection_ingestion_summary = self._finalize_reflection_ingestion(status="error")
            failure_run_report = {
                "status": "error",
                "run_id": self.run_id,
                "seed": self.seed,
                "config_summary": {
                    "decision_points": self.decision_points,
                    "ticks_per_decision_point": self.ticks_per_decision_point,
                    "execution_steps": len(self.execution_plan),
                },
                "initialize_result": initialize_result,
                "decision_points": decision_points_report,
                "run_summary": {
                    "total_ticks_run": total_ticks_run,
                    "total_tools_allowed": total_tools_allowed,
                    "total_tools_rejected": total_tools_rejected,
                    "final_abm_snapshot": None,
                    "final_network_snapshot_version": getattr(self.network_obj, "snapshot_version", None),
                    "lifecycle_events": list(self._lifecycle_events),
                    "plugins_used": sorted(self._plugins_used),
                    "reflection_ingestion": reflection_ingestion_summary,
                    "execution_failure_count": len(execution_failures) + 1,
                    "execution_failures": [
                        *execution_failures,
                        {
                            "scope": "run",
                            "error": error_message,
                        },
                    ],
                    "errors": list(self._errors),
                },
            }
            if getattr(self, "structure_plan", None) is not None and self.structure_plan.enabled:
                failure_run_report["run_summary"]["structure_execution"] = (
                    self.structure_execution_diagnostics()
                )
            writer = getattr(self, "generator_behaviour", None)
            if writer is not None:
                failure_run_report["run_summary"]["generator_behaviour"] = writer.diagnostics()
            try:
                self._persist_run_report_artifacts(failure_run_report)
            except Exception:
                pass
            try:
                self._write_run_state("error")
            except Exception as state_exc:
                self._trace_terminal(
                    "run_state_write_error",
                    status="error",
                    target_state="error",
                    error=f"{state_exc.__class__.__name__}: {state_exc}",
                )
            self._trace_terminal(
                "run_error",
                status="error",
                error=error_message,
            )
            raise

        # Final persistence is outside the computation error handler: a save
        # failure must not replace a completed report or Reflection capture.
        self._persist_run_report_artifacts(run_report)
        try:
            self._write_run_state(run_status)
        except Exception as state_exc:
            self._trace_terminal(
                "run_state_write_error", status="error", target_state=run_status,
                error=f"{state_exc.__class__.__name__}: {state_exc}",
            )
        self._notify_dashboard("on_run_complete", self, run_report)
        return run_report

    def _default_execution_plan(self) -> list[dict[str, Any]]:
        """
        Summary:
            Provide the deterministic built-in execution plan used when config
            does not provide a custom `execution_plan`.

        Process Steps:
            1. Define generator element cycle stage.
            2. Define agent element cycle stage.
            3. Return the ordered list of step descriptors.

        Args:
            None.

        Returns:
            Ordered list of default execution step dictionaries.

        Raises:
            None.

        Notes:
            ABM state (colors, snapshots, push) and network snapshots are
            handled by the DP hook mechanism before the tick loop. The
            execution plan contains only element_cycle steps.
        """
        # STEP 1 - Execution-plan subsystem: return canonical default step ordering.
        return [
            # STEP 1.1 - Element runtime stage: run generator docking cycles.
            {
                "step_id": "generator_cycle",
                "type": "element_cycle",
                "element_ids": None,
                "element_type": "Generator",
                "action": "dock_and_send",
            },
            # STEP 1.2 - Element runtime stage: run agent docking cycles.
            {
                "step_id": "agent_cycle",
                "type": "element_cycle",
                "element_ids": None,
                "element_type": "Agent",
                "action": "dock_and_send",
            },
        ]

    def _apply_seed(self) -> None:
        """
        Summary:
            Apply deterministic seed state across processor-used random backends.

        Process Steps:
            1. Return early when no seed is configured.
            2. Seed Python global random generator.
            3. Seed NumPy global random generator.
            4. Seed ABM-local RNG when available.

        Args:
            None.

        Returns:
            None.

        Raises:
            None explicitly.
        """
        # STEP 1 - Determinism subsystem: skip seeding when no seed is set.
        if self.seed is None:
            return

        # STEP 2 - Determinism subsystem: seed process-level random backends.
        random.seed(self.seed)
        np.random.seed(self.seed)

        # STEP 3 - ABM subsystem: seed ABM-scoped RNG when exposed.
        if hasattr(self.abm, "_rng") and hasattr(self.abm._rng, "seed"):
            self.abm._rng.seed(self.seed)

    def _register_elements_to_network(self) -> dict[str, Any]:
        """
        Summary:
            Register processor-managed live elements in the Network subsystem
            registry used for snapshot pushes.

        Process Steps:
            1. Ensure `network_obj.elements_container` exists and is a dictionary.
            2. Merge processor element registry into network registry.
            3. Return deterministic list of registered element ids.

        Args:
            None.

        Returns:
            Dictionary containing sorted registered element ids.

        Raises:
            None explicitly.
        """
        # STEP 1 - Network subsystem: ensure mutable element registry exists.
        if not hasattr(self.network_obj, "elements_container") or not isinstance(
            getattr(self.network_obj, "elements_container"),
            dict,
        ):
            setattr(self.network_obj, "elements_container", {})

        # STEP 2 - Network subsystem: attach current processor elements to network registry.
        self.network_obj.elements_container.update(self.elements)

        # STEP 3 - Report aggregation subsystem: return deterministic registration summary.
        return {"registered_element_ids": sorted(self.elements.keys(), key=lambda x: str(x))}

    def _apply_signaling_payloads(self) -> dict[str, Any]:
        """
        Summary:
            Replay signaling payload batch into the Network subsystem while
            capturing per-payload success or structured failure output.

        Process Steps:
            1. Iterate signaling payloads in provided order.
            2. Dispatch each payload to `network_object_landing`.
            3. Record successful dispatch outcomes.
            4. Capture failed payload outcomes and persist structured errors.
            5. Return aggregate replay report.

        Args:
            None.

        Returns:
            Dictionary with payload count and per-payload results.

        Raises:
            None directly. Payload errors are captured and returned.
        """
        # STEP 1 - Network subsystem: collect replay outcomes per signaling payload.
        results: list[dict[str, Any]] = []

        # STEP 2 - Network subsystem: replay signaling payloads in deterministic order.
        for payload in self.signaling_payload_batch:
            try:
                outcome = self.network_obj.network_object_landing(payload)
                results.append({"ok": True, "result": outcome})
            except Exception as exc:
                # STEP 3 - Report aggregation subsystem: convert exception into structured error.
                msg = f"network_payload_failed:{exc}"
                self._record_error(
                    stage="initialize",
                    dp=None,
                    tick=None,
                    step_id="network_object_landing",
                    error=msg,
                    detail={"payload": payload},
                )
                results.append({"ok": False, "error": msg, "payload": payload})

        # STEP 4 - Report aggregation subsystem: return payload replay summary.
        return {"payloads": len(self.signaling_payload_batch), "results": results}

    def _apply_abm_setup(self) -> dict[str, Any]:
        """
        Summary:
            Materialize ABM initial state from config-provided setup values
            (positions, colors, features) and build initial ABM snapshot.
            When DP1 colors are available from the step-0 plan dp_colors map,
            they are converted into initial color commands automatically.

        Process Steps:
            1. Normalize setup dictionary source.
            2. Apply initial positions (manual + auto placement fallback).
            3. Build initial color commands from dp_colors DP1 map when available,
               otherwise fall back to explicit initial_colors from abm_setup.
            4. Apply initial feature directives across targeted subgrids.
            5. Build and store initial ABM snapshot for run bootstrap.
            6. Return setup stage results.

        Args:
            None.

        Returns:
            Dictionary describing setup operations and resulting snapshot.

        Raises:
            Propagates ABM subsystem validation errors from called methods.
        """
        # STEP 1 - ABM subsystem: normalize setup payload and output container.
        setup = self.abm_setup if isinstance(self.abm_setup, dict) else {}
        setup_result: dict[str, Any] = {}

        # STEP 2 - ABM subsystem: apply initial positions or default placement path.
        initial_positions = setup.get("initial_positions")
        if isinstance(initial_positions, dict) and initial_positions:
            setup_result["initial_positions"] = self._apply_initial_positions(initial_positions)
        else:
            setup_result["initial_positions"] = self.abm.put_agents_in_grid()

        # STEP 3 - ABM subsystem: build initial colors from dp_colors DP1 or explicit list.
        dp_colors = getattr(self, "_dp_colors", {})
        dp1_colors = dp_colors.get(1, {})

        if dp1_colors:
            # Convert {subgrid_id: color} map to set_subgrid_colors format.
            initial_colors = [
                {"type": "subgrid", "index": int(sg_id), "color": str(color)}
                for sg_id, color in dp1_colors.items()
            ]
        else:
            initial_colors = setup.get("initial_colors", [])
            if initial_colors is None:
                initial_colors = []

        if initial_colors:
            setup_result["initial_colors"] = self.abm.set_subgrid_colors(initial_colors)
        else:
            setup_result["initial_colors"] = dict(getattr(self.abm, "subgrid_colors", {}))

        # STEP 4 - ABM subsystem: apply initial subgrid feature updates.
        initial_features = setup.get("initial_features", [])
        if initial_features is None:
            initial_features = []
        features_applied: list[dict[str, Any]] = []
        for feature_cmd in initial_features:
            if not isinstance(feature_cmd, dict):
                continue
            feature_name = feature_cmd.get("feature_name")
            if feature_name is None:
                continue
            features_applied.append(
                self.abm.set_subgrid_feature(
                    feature_name=str(feature_name),
                    value=feature_cmd.get("value"),
                    subgrid_id=feature_cmd.get("subgrid_id"),
                )
            )
        setup_result["initial_features"] = features_applied

        # STEP 5 - ABM subsystem: build initial snapshot at temporal coordinate (0, 0).
        setup_result["initial_snapshot"] = self.abm.build_abm_system_snapshot(decision_point=0, tick=0)

        # STEP 6 - Report aggregation subsystem: return ABM setup summary.
        return setup_result

    def _apply_initial_positions(self, initial_positions: dict[Any, Any]) -> dict[str, Any]:
        """
        Summary:
            Apply explicit initial agent positions into ABM occupancy maps, then
            auto-place any remaining agents while preserving capacity constraints.

        Process Steps:
            1. Validate incoming initial position mapping type.
            2. Reset ABM occupancy and agent-position maps.
            3. Validate and assign each manual position request.
            4. Auto-place unassigned agents through ABM placement helper.
            5. Return combined placement statistics and final assignments.

        Args:
            initial_positions: Mapping of `agent_id -> [x, y]` position.

        Returns:
            Dictionary with assignment map and manual/auto placement counts.

        Raises:
            TypeError: If `initial_positions` is not a dictionary.
            ValueError: If unknown agents, invalid positions, or capacity overflow occur.
        """
        # STEP 1 - Config normalization subsystem: validate initial position map type.
        if not isinstance(initial_positions, dict):
            raise TypeError("initial_positions must be a dictionary")

        # STEP 2 - ABM subsystem: reset occupancy and positional state for fresh assignment.
        for position in self.abm.cell_occupancy:
            self.abm.cell_occupancy[position] = []
        self.abm.agent_positions = {}

        # STEP 3 - ABM subsystem: validate and apply manual assignments.
        assigned: dict[Any, list[int]] = {}
        for agent_id, pos in initial_positions.items():
            if agent_id not in self.abm.agent_elements:
                raise ValueError(f"initial_positions references unknown agent: {agent_id}")
            if not self.abm._valid_position(pos):
                raise ValueError(f"Invalid initial position for {agent_id}: {pos}")
            pos_tuple = (int(pos[0]), int(pos[1]))
            if len(self.abm.cell_occupancy[pos_tuple]) >= self.abm.cell_capacity:
                raise ValueError(f"Cell capacity exceeded at position {pos_tuple}")
            self.abm.cell_occupancy[pos_tuple].append(agent_id)
            self.abm.agent_positions[agent_id] = pos_tuple
            assigned[agent_id] = [pos_tuple[0], pos_tuple[1]]

        # STEP 4 - ABM subsystem: auto-place agents that were not manually positioned.
        remaining_agents = [
            agent_id
            for agent_id in self.abm._sorted_ids(self.abm.agent_elements.keys())
            if agent_id not in self.abm.agent_positions
        ]
        auto_placed = self.abm.put_agents_in_grid(remaining_agents)
        assigned.update(auto_placed)

        # STEP 5 - Report aggregation subsystem: return final placement metrics.
        return {
            "assigned": assigned,
            "assigned_count": len(assigned),
            "manual_assigned_count": len(initial_positions),
            "auto_assigned_count": len(auto_placed),
        }

    def _configure_abm_access_level(self) -> dict[str, Any]:
        """
        Summary:
            Build and apply ABM access-level routing map used when pushing ABM
            snapshots to elements.

        Process Steps:
            1. Validate mutually exclusive legacy-map and typed-record inputs.
            2. Resolve typed records by exact element-id type and value.
            3. Apply exact-string legacy overrides and current element defaults.
            4. Validate every resolved access scope before publishing it.
            5. Persist the final access-level map into the ABM subsystem.

        Args:
            None.

        Returns:
            Dictionary containing access-level entry count.

        Raises:
            TypeError: If either access container has the wrong type.
            ValueError: If an entry, id, scope, or element reference is invalid.
        """
        # STEP 1 - Config normalization subsystem: load and validate access inputs.
        configured_access = self.abm_setup.get("access_level", {})
        if configured_access is None:
            configured_access = {}
        if not isinstance(configured_access, dict):
            raise TypeError("abm_setup.access_level must be a dictionary")
        for key in configured_access:
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    "abm_setup.access_level keys must be non-empty strings; "
                    "use access_level_entries for typed element ids"
                )

        raw_entries = self.abm_setup.get("access_level_entries", [])
        if raw_entries is None:
            raw_entries = []
        if not isinstance(raw_entries, list):
            raise TypeError("abm_setup.access_level_entries must be a list")
        if configured_access and raw_entries:
            raise ValueError(
                "abm_setup.access_level and access_level_entries cannot both be non-empty"
            )

        elements_by_identity: dict[tuple[str, Any], tuple[Any, Any]] = {}
        for element_id, element_obj in self.elements.items():
            elements_by_identity[_element_identity_key(element_id)] = (
                element_id,
                element_obj,
            )

        typed_access: dict[tuple[str, Any], Any] = {}
        for position, entry in enumerate(raw_entries, start=1):
            if not isinstance(entry, dict) or set(entry) != {"element_id", "access"}:
                raise ValueError(
                    "Each abm_setup.access_level_entries record must contain "
                    "exactly element_id and access"
                )
            element_id = entry.get("element_id")
            if (
                element_id is None
                or isinstance(element_id, bool)
                or not isinstance(element_id, (str, int, float))
                or (isinstance(element_id, str) and not element_id.strip())
                or (
                    isinstance(element_id, float)
                    and not np.isfinite(element_id)
                )
            ):
                raise ValueError(
                    f"ABM access entry {position} element_id must be a JSON-safe "
                    "nonblank string or finite number"
                )
            try:
                identity = _element_identity_key(element_id)
            except TypeError as exc:
                raise ValueError(
                    f"ABM access entry {position} element_id must be hashable"
                ) from exc
            if identity in typed_access:
                raise ValueError(
                    "Duplicate ABM access element_id after typed normalization: "
                    f"{element_id!r}"
                )
            if identity not in elements_by_identity:
                raise ValueError(
                    f"ABM access entry references unknown typed element id {element_id!r}"
                )
            typed_access[identity] = entry.get("access")

        known_string_ids = {
            element_id
            for element_id in self.elements
            if isinstance(element_id, str)
        }
        unknown_legacy_ids = sorted(
            set(configured_access) - known_string_ids,
            key=str,
        )
        if unknown_legacy_ids:
            raise ValueError(
                "abm_setup.access_level references unknown string element ids: "
                + ", ".join(repr(item) for item in unknown_legacy_ids)
            )

        # STEP 2 - ABM subsystem: seed access map for all processor-registered elements.
        final_access: dict[Any, Any] = {}
        for element_id, element_obj in self.elements.items():
            raw_access = typed_access.get(_element_identity_key(element_id), _MISSING)
            if raw_access is _MISSING and isinstance(element_id, str):
                raw_access = configured_access.get(element_id, _MISSING)
            element_type = str(
                getattr(element_obj, "element_type", "")
            ).strip().lower()
            if element_type == "generator":
                if raw_access is _MISSING:
                    raw_access = getattr(
                        element_obj,
                        "abm_snapshot_access",
                        "none",
                    )
                raw_generator_scope = (
                    raw_access.get("scope")
                    if isinstance(raw_access, Mapping)
                    else raw_access
                )
                normalized_generator_scope = str(
                    raw_generator_scope or ""
                ).strip().lower()
                if normalized_generator_scope not in {
                    "all",
                    "full",
                    "abm",
                    "local",
                    "personal",
                    "dynamic_subgrid",
                    "sender_local",
                    "none",
                }:
                    raise ValueError(
                        f"Invalid Generator ABM access scope for {element_id!r}: "
                        f"{raw_access!r}"
                    )
                generator_mode = (
                    _generator_main_runtime.normalize_generator_abm_access(
                        raw_access
                    )
                )
                final_access[element_id] = {
                    "all": "abm",
                    "local": {"scope": "sender_local"},
                    "none": {"scope": "none"},
                }[generator_mode]
                configure_fn = getattr(
                    element_obj,
                    "configure_abm_snapshot_access",
                    None,
                )
                if callable(configure_fn):
                    configure_fn(
                        generator_mode,
                        self.abm.resolve_generator_snapshot,
                    )
                continue
            final_access[element_id] = (
                {
                    "scope": "dynamic_subgrid",
                    "include_adjacent": False,
                }
                if raw_access is _MISSING
                else raw_access
            )

        # STEP 3 - ABM subsystem: validate every resolved scope before publishing.
        for element_id, access_value in final_access.items():
            self.abm._resolve_access_scope(element_id, access_value)

        # STEP 4 - ABM subsystem: persist final access-level routing map.
        self.abm.access_level = final_access

        # STEP 5 - Report aggregation subsystem: return configuration summary.
        return {"access_level_count": len(final_access)}

    def _finalize_agent_decision_point(self, dp: int) -> dict[str, Any]:
        """Run the global post-DP Agent Memory barrier synchronously."""
        agent_items = [
            (element_id, element_obj)
            for element_id, element_obj in self.elements.items()
            if str(getattr(element_obj, "element_type", "")).strip().lower()
            == "agent"
        ]
        agent_items.sort(key=lambda item: (type(item[0]).__name__, str(item[0])))
        active_invocations = [
            element_id
            for element_id, agent_obj in agent_items
            if any(
                getattr(agent_obj, name, None) is not None
                for name in (
                    "agent_task_planner",
                    "agent_decomposition",
                    "agent_responder",
                    "agent_tool_planner",
                    "agent_tool_execution",
                )
            )
        ]
        barrier = {
            "agent_invocations_active": active_invocations,
            "conditional_executions_active": 0,
            "tool_dispatches_active": 0,
            "quiescent": not active_invocations,
        }
        reports: list[dict[str, Any]] = []
        if active_invocations:
            return {
                "decision_point": dp,
                "barrier": barrier,
                "agents": reports,
                "degraded": True,
                "degraded_reason": "agent_invocation_still_active",
            }

        abm = getattr(self, "abm", None)
        if abm is not None:
            abm.build_abm_system_snapshot(
                decision_point=dp,
                tick=self.ticks_per_decision_point,
            )
        for element_id, agent_obj in agent_items:
            snapshot = None
            snapshot_error = None
            try:
                if abm is not None:
                    access_value = getattr(abm, "access_level", {}).get(
                        element_id, "none"
                    )
                    snapshot = abm._build_observer_abm_payload(
                        element_id=element_id,
                        access_value=access_value,
                    )
            except Exception as exc:
                snapshot_error = " ".join(str(exc).split()) or type(exc).__name__
                snapshot = None
            try:
                if getattr(self, "continuation", None) is None:
                    report = agent_obj.finalize_decision_point(
                        decision_point=dp,
                        final_abm_snapshot=snapshot,
                    )
                else:
                    from dataclasses import replace
                    from simulation_engine.continuation.ledger import (
                        InvocationScope, current_scope, invocation_scope,
                    )
                    parent = current_scope()
                    scope = (
                        replace(parent, element_type="agent", element_id=element_id)
                        if parent is not None else
                        InvocationScope(dp, 0, 0, "dp_summary", "agent", element_id)
                    )
                    # Summaries share a DP barrier, not a citizen identity.
                    # Keep the phase ancestry but bind each call to its owner.
                    with invocation_scope(scope):
                        report = agent_obj.finalize_decision_point(
                            decision_point=dp,
                            final_abm_snapshot=snapshot,
                        )
                report = {"agent_id": element_id, **report}
                if snapshot_error:
                    report["snapshot_capture_error"] = snapshot_error[:2000]
                    report["degraded"] = True
                    report["degraded_reason"] = "final_abm_snapshot_capture_failed"
                reports.append(report)
            except Exception as exc:
                reports.append(
                    {
                        "agent_id": element_id,
                        "decision_point": dp,
                        "already_finalized": False,
                        "final_ABM_snapshot_available": snapshot is not None,
                        "summary_required": False,
                        "summary_attempted": False,
                        "summary_registered": False,
                        "summary_ranges": [],
                        "degraded": True,
                        "degraded_reason": "agent_finalization_failed",
                        "error": (" ".join(str(exc).split()) or type(exc).__name__)[
                            :2000
                        ],
                    }
                )
        degraded_reports = [report for report in reports if report.get("degraded")]
        return {
            "decision_point": dp,
            "barrier": barrier,
            "agents": reports,
            "degraded": bool(degraded_reports),
            "degraded_reason": (
                "one_or_more_agent_finalizations_degraded"
                if degraded_reports
                else None
            ),
        }

    @staticmethod
    def _push_execution_failures(
        pushed: Any,
        *,
        scope: str,
    ) -> list[dict[str, Any]]:
        failures: list[dict[str, Any]] = []
        if not isinstance(pushed, Mapping):
            return failures
        for element_id, outcome in pushed.items():
            if not isinstance(outcome, Mapping):
                continue
            if outcome.get("error"):
                error = str(outcome["error"])
            elif outcome.get("ok") is False:
                error = "snapshot_push_failed"
            else:
                continue
            failures.append(
                {
                    "scope": scope,
                    "element_id": element_id,
                    "error": error,
                }
            )
        return failures

    def _initialization_execution_failures(
        self,
        initialize_result: Any,
    ) -> list[dict[str, Any]]:
        failures: list[dict[str, Any]] = []
        if not isinstance(initialize_result, Mapping):
            return failures

        for operation in (
            "materialized_elements",
            "materialized_abm",
            "materialized_network",
            "registry_injected",
            "abm_loaded_elements",
            "abm_setup",
        ):
            operation_result = initialize_result.get(operation)
            if (
                isinstance(operation_result, Mapping)
                and operation_result.get("ok") is False
            ):
                failures.append(
                    {
                        "scope": f"initialization.{operation}",
                        "error": str(
                            operation_result.get(
                                "error",
                                f"{operation}_failed",
                            )
                        ),
                    }
                )

        signaling = initialize_result.get("network_signaling_applied")
        signaling_rows = signaling.get("results", []) if isinstance(signaling, Mapping) else []
        if isinstance(signaling_rows, list):
            for position, result in enumerate(signaling_rows, start=1):
                if not isinstance(result, Mapping) or result.get("ok") is not False:
                    continue
                failures.append(
                    {
                        "scope": "initialization.network_signaling",
                        "payload_index": position,
                        "error": str(result.get("error", "network_payload_failed")),
                    }
                )

        network_snapshot = initialize_result.get("network_snapshot")
        if isinstance(network_snapshot, Mapping):
            failures.extend(
                self._push_execution_failures(
                    network_snapshot.get("pushed"),
                    scope="initialization.network_snapshot_push",
                )
            )
        failures.extend(
            self._push_execution_failures(
                initialize_result.get("initial_abm_push"),
                scope="initialization.abm_push",
            )
        )
        return failures

    def _run_decision_point(self, dp: int) -> dict[str, Any]:
        """
        Summary:
            Execute one decision point by applying pre-tick hooks, running all
            ticks, and aggregating decision-point metrics.

        Process Steps:
            1. Apply optional decision-point hook commands.
            2. Iterate ticks for the configured tick count.
            3. Execute each tick and collect tick reports.
            4. Aggregate tool metrics across all ticks.
            5. Return structured decision-point report.

        Args:
            dp: 1-based decision point index.

        Returns:
            Decision-point report including hook output, tick reports, and summary.

        Raises:
            Propagates exceptions from `_apply_dp_hooks` and `_run_tick`.
        """
        self._trace_terminal("dp_start", dp=dp)
        controller = getattr(self, "continuation", None)
        def prepare_dp():
            # STEP 1 - Hook subsystem: run optional DP-start ABM override logic.
            hook_payload = self._run_dashboard_phase(
                "dp_hooks",
                self._apply_dp_hooks,
                dp,
                meta={"decision_point": dp},
            )

            # STEP 2 - Lifecycle subsystem: evaluate trigger segments after DP-start state changes are applied.
            dp_start_lifecycle = self._run_dashboard_phase(
                "dp_boundary_lifecycle",
                self._run_dp_boundary_lifecycle,
                dp=dp,
                refresh=True,
                meta={"decision_point": dp},
            )
            progress_counts = self._build_decision_point_progress_roster(dp)
            return {
                "hook_payload": hook_payload,
                "lifecycle": dp_start_lifecycle,
                "progress_counts": progress_counts,
                "progress_units": self._progress_dp_work_units,
            }
        if controller is None:
            prepared_dp = prepare_dp()
        else:
            prepared_dp = controller.run_phase(f"dp:{dp}:prepare", prepare_dp)
        hook_payload = prepared_dp["hook_payload"]
        dp_start_lifecycle = prepared_dp["lifecycle"]
        progress_roster = prepared_dp.get("progress_counts")
        # Keep this object shared with the checkpointed preparation result so
        # exclusions survive the next normal work-unit/barrier checkpoint.
        self._progress_dp_work_units = prepared_dp.get("progress_units", {
            "decision_point": int(dp), "cycles": {}, "excluded_keys": [],
        })
        self._progress_completed_keys = self._committed_progress_keys(dp)
        if progress_roster is None:
            # An old partial checkpoint cannot reconstruct its DP-start roster.
            self._trace_terminal("dp_roster", dp=dp, metrics_available=0)
        else:
            self._trace_terminal(
                "dp_roster", dp=dp, **progress_roster,
                **self._progress_restore_fields(),
            )
        self._notify_dashboard(
            "on_decision_point_start",
            self,
            dp,
            hook_payload,
            dp_start_lifecycle,
        )

        # STEP 3 - Report aggregation subsystem: initialize DP-level accumulators.
        # A resumed in-progress DP restores its completed ticks from the
        # durable cursor and skips them (their effects live in the restored
        # subsystem state; their reports in the cursor).
        controller = getattr(self, "continuation", None)
        ticks_report: dict[int, dict[str, Any]] = {}
        total_tools_allowed = 0
        total_tools_rejected = 0
        execution_failures: list[dict[str, Any]] = []
        resume_from_tick = 1
        if controller is not None:
            begin_dp = controller.begin_decision_point(dp)
            resume_from_tick = int(begin_dp["resume_from_tick"])
            for restored_tick, restored_report in sorted(
                begin_dp["ticks_report"].items()
            ):
                ticks_report[int(restored_tick)] = dict(restored_report)
                restored_summary = restored_report.get("tick_summary", {})
                total_tools_allowed += int(restored_summary.get("total_tools_allowed", 0))
                total_tools_rejected += int(restored_summary.get("total_tools_rejected", 0))
                execution_failures.extend(
                    list(restored_report.get("execution_failures", []) or [])
                )

        # STEP 4 - Execution subsystem: run all ticks for this decision point.
        for tick in range(resume_from_tick, self.ticks_per_decision_point + 1):
            tick_report = self._run_tick(dp=dp, tick=tick)
            ticks_report[tick] = tick_report
            if controller is not None:
                controller.record_tick_result(dp, tick, tick_report)
                controller.checkpoint(f"dp:{dp}:tick:{tick}:complete")
            tick_summary = tick_report.get("tick_summary", {})
            total_tools_allowed += int(tick_summary.get("total_tools_allowed", 0))
            total_tools_rejected += int(tick_summary.get("total_tools_rejected", 0))
            execution_failures.extend(
                list(tick_report.get("execution_failures", []) or [])
            )

        # Global barrier: every tick, conditional action, tool execution,
        # docking outcome, and Memory write above has terminated before this
        # synchronous Agent finalization phase begins.
        if controller is None:
            agent_memory_finalization = self._finalize_agent_decision_point(dp)
        else:
            from simulation_engine.continuation.ledger import invocation_scope, InvocationScope
            with invocation_scope(InvocationScope(dp, 0, 0, "dp_summary", "processor", "summaries")):
                agent_memory_finalization = controller.run_phase(
                    f"dp:{dp}:summaries", lambda: self._finalize_agent_decision_point(dp))

        # STEP 5 - Report aggregation subsystem: return DP report payload.
        return {
            "ok": not execution_failures,
            "dp": dp,
            "dp_start_lifecycle": dp_start_lifecycle,
            "hook_applied": bool(hook_payload.get("hook_applied", False)),
            "hook_result": hook_payload.get("hook_result", {}),
            "ticks": ticks_report,
            "agent_memory_finalization": agent_memory_finalization,
            "execution_failures": execution_failures,
            "dp_summary": {
                "ticks_run": len(ticks_report),
                "total_tools_allowed": total_tools_allowed,
                "total_tools_rejected": total_tools_rejected,
                "failed_ticks": sum(
                    1 for report in ticks_report.values() if report.get("ok") is False
                ),
                "execution_failure_count": len(execution_failures),
                "agent_memory_finalization_degraded": bool(
                    agent_memory_finalization.get("degraded")
                ),
            },
        }

    def _run_tick(self, dp: int, tick: int) -> dict[str, Any]:
        """
        Summary:
            Execute one tick by injecting element docking registry, running each
            configured step in order, and aggregating tick-level metrics.

        Process Steps:
            1. Re-inject latest element registry into all runtime elements.
            2. Iterate execution-plan steps in declared order.
            3. Dispatch and execute each step through `_execute_step`.
            4. Aggregate tool allow/reject counters across step outputs.
            5. Return structured tick report.

        Args:
            dp: 1-based decision point index.
            tick: 1-based tick index within the decision point.

        Returns:
            Tick report including per-step results and summary counters.

        Raises:
            Propagates exceptions from called step handlers where not internally handled.
        """
        # STEP 1 - Lifecycle subsystem: DP-boundary-only authority; no tick-start changes.
        tick_start_lifecycle = {
            "changes": [],
            "element_results": {},
            "refresh_result": None,
            "authority": "dp_boundary_only",
        }
        self._trace_terminal("tick_start", dp=dp, tick=tick)
        self._notify_dashboard("on_tick_start", self, dp, tick)


        # STEP 2 - Element runtime subsystem: refresh shared docking registry for this tick.
        self._inject_element_registry()

        execution_temporal = {
            "decision_point": int(dp),
            "tick": int(tick),
        }

        if self.abm is not None:
            abm_temporal = getattr(self.abm, "temporal", None)
            if isinstance(abm_temporal, dict):
                abm_temporal["decision_point"] = execution_temporal["decision_point"]
                abm_temporal["tick"] = execution_temporal["tick"]

        for element_obj in self.elements.values():
            if hasattr(element_obj, "ABM_snapshot_temporal"):
                element_obj.ABM_snapshot_temporal = dict(execution_temporal)


        # STEP 3 - Report aggregation subsystem: initialize tick-level collectors.
        # A resumed in-progress tick restores completed step reports from the
        # durable cursor and skips them.
        controller = getattr(self, "continuation", None)
        steps_report: dict[str, Any] = {}
        total_tools_allowed = 0
        total_tools_rejected = 0
        execution_failures: list[dict[str, Any]] = []
        resume_from_step_index = 1
        if controller is not None:
            begin_tick = controller.begin_tick(dp, tick)
            resume_from_step_index = int(begin_tick["resume_from_step_index"])
            for restored_step_id, restored_result in begin_tick["steps_report"].items():
                steps_report[str(restored_step_id)] = dict(restored_result)
                total_tools_allowed += int(restored_result.get("tools_allowed", 0))
                total_tools_rejected += int(restored_result.get("tools_rejected", 0))
            for enriched in begin_tick.get("enriched_failures", []):
                execution_failures.append(dict(enriched))

        # STEP 4 - Execution subsystem: run each configured step in order.
        for idx, step in enumerate(self.execution_plan, start=1):
            step_id = step.get("step_id", f"step_{idx}") if isinstance(step, dict) else f"step_{idx}"
            if idx < resume_from_step_index:
                continue
            step_enriched_failures: list[dict[str, Any]] = []
            step_result = self._execute_step(step=step, dp=dp, tick=tick, step_index=idx)
            steps_report[step_id] = step_result

            # STEP 5 - Report aggregation subsystem: roll up tool counters from step output.
            if isinstance(step_result, dict):
                total_tools_allowed += int(step_result.get("tools_allowed", 0))
                total_tools_rejected += int(step_result.get("tools_rejected", 0))
                raw_failures = step_result.get("failures", [])
                if not isinstance(raw_failures, list):
                    raw_failures = []
                if step_result.get("ok") is False and not raw_failures:
                    raw_failures = [{
                        "scope": "step",
                        "error": str(step_result.get("error", "step_execution_failed")),
                    }]
                for raw_failure in raw_failures:
                    failure = (
                        dict(raw_failure)
                        if isinstance(raw_failure, Mapping)
                        else {"scope": "step", "error": str(raw_failure)}
                    )
                    failure.update({
                        "dp": int(dp),
                        "tick": int(tick),
                        "step_index": int(idx),
                        "step_id": str(step_id),
                        "step_type": str(step.get("type", "")),
                    })
                    execution_failures.append(failure)
                    step_enriched_failures.append(failure)
            if controller is not None:
                controller.record_step_result(
                    dp, tick, str(step_id), idx, step_result,
                    enriched_failures=execution_failures,
                )
                controller.checkpoint(f"dp:{dp}:tick:{tick}:step:{idx}:complete")

        # STEP 6 - Report aggregation subsystem: return tick report payload.
        tick_report = {
            "ok": not execution_failures,
            "dp": dp,
            "tick": tick,
            "tick_start_lifecycle": tick_start_lifecycle,
            "steps": steps_report,
            "execution_failures": execution_failures,
            "tick_summary": {
                "total_tools_allowed": total_tools_allowed,
                "total_tools_rejected": total_tools_rejected,
                "failed_steps": sum(
                    1
                    for result in steps_report.values()
                    if isinstance(result, Mapping) and result.get("ok") is False
                ),
                "execution_failure_count": len(execution_failures),
            },
        }
        self._trace_terminal(
            "tick_complete",
            dp=dp,
            tick=tick,
            tools_allowed=total_tools_allowed,
            tools_rejected=total_tools_rejected,
            status="ok" if not execution_failures else "error",
        )
        self._notify_dashboard("on_tick_complete", self, dp, tick, tick_report)
        return tick_report

    def _execute_step(
        self,
        step: dict[str, Any],
        dp: int,
        tick: int,
        step_index: int | None = None,
    ) -> dict[str, Any]:
        """
        Summary:
            Validate one execution-plan step, resolve its handler, execute it, and
            normalize success/failure envelopes.

        Process Steps:
            1. Validate step container shape.
            2. Resolve step metadata (`type`, `step_id`).
            3. Resolve the dispatcher target from built-in handler table.
            4. Execute the selected handler with guarded exception capture.
            5. Normalize and return success or failure result.

        Args:
            step: One execution-plan step dictionary.
            dp: Current decision point index.
            tick: Current tick index.

        Returns:
            Step result dictionary with `ok` flag and handler payload/error.

        Raises:
            None directly. Failures are captured and converted into result payloads.
        """
        # STEP 1 - Execution-plan subsystem: validate step envelope.
        if not isinstance(step, dict):
            error_msg = "step must be a dictionary"
            self._record_error(stage="run", dp=dp, tick=tick, step_id="unknown", error=error_msg)
            return {
                "ok": False,
                "error": error_msg,
                "failures": [{"scope": "step", "error": error_msg}],
            }

        # STEP 2 - Execution-plan subsystem: resolve step identity and type.
        step_type = str(step.get("type", "")).strip()
        step_id = str(step.get("step_id", step_type or "unknown"))

        # STEP 3 - Dispatcher subsystem: map step type to built-in executor.
        dispatch = {
            "abm_progress": self._step_abm_progress,
            "network_snapshot": self._step_network_snapshot,
            "element_cycle": self._step_element_cycle,
            "abm_push": self._step_abm_push,
            "plugin": self._step_plugin,
            "structure_section": self._step_structure_section,
        }
        self._trace_terminal(
            "step_start",
            dp=dp,
            tick=tick,
            step_id=step_id,
            step_index=step_index,
            step_type=step_type,
        )
        self._notify_dashboard("on_step_start", self, dp, tick, step, step_index)

        # STEP 4 - Dispatcher subsystem: reject unknown step types.
        handler = dispatch.get(step_type)
        if handler is None:
            error_msg = f"unsupported_step_type:{step_type}"
            self._record_error(stage="run", dp=dp, tick=tick, step_id=step_id, error=error_msg)
            result = {
                "ok": False,
                "error": error_msg,
                "failures": [{"scope": "step", "error": error_msg}],
            }
            self._trace_terminal(
                "step_complete",
                dp=dp,
                tick=tick,
                step_id=step_id,
                step_index=step_index,
                step_type=step_type,
                status="error",
                error=error_msg,
                tools_total=0,
                tools_allowed=0,
                tools_rejected=0,
            )
            self._notify_dashboard("on_step_complete", self, dp, tick, step, step_index, result)
            return result

        # STEP 5 - Execution subsystem: run handler with guarded exception handling.
        try:
            result = handler(step=step, dp=dp, tick=tick, step_index=step_index)
            if not isinstance(result, dict):
                result = {"ok": True, "result": result, "failures": []}
            result.setdefault("ok", True)
            failures = result.get("failures")
            if not isinstance(failures, list):
                failures = []
            if result.get("ok") is False and not failures:
                failures = [{
                    "scope": "step",
                    "error": str(result.get("error", "step_execution_failed")),
                }]
            result["failures"] = failures
            tools_allowed = int(result.get("tools_allowed", 0)) if isinstance(result, dict) else 0
            tools_rejected = int(result.get("tools_rejected", 0)) if isinstance(result, dict) else 0
            tools_total = (
                int(result.get("tools_total", tools_allowed + tools_rejected))
                if isinstance(result, dict)
                else 0
            )
            step_status = "ok"
            step_error = None
            if isinstance(result, dict) and result.get("ok") is False:
                step_status = "error"
                step_error = str(result.get("error", "step_execution_failed"))
            self._trace_terminal(
                "step_complete",
                dp=dp,
                tick=tick,
                step_id=step_id,
                step_index=step_index,
                step_type=step_type,
                status=step_status,
                error=step_error,
                tools_total=tools_total,
                tools_allowed=tools_allowed,
                tools_rejected=tools_rejected,
            )
            self._notify_dashboard("on_step_complete", self, dp, tick, step, step_index, result)
            return result
        except RuntimeNetworkIdentityError:
            raise
        except StructureSectionFailure as exc:
            # An unresolved section failure stops the tick: neither the next
            # Outside step nor the next section may run after a missing join.
            self._record_error(
                stage="structure_section", dp=dp, tick=tick, step_id=step_id,
                error=f"structure_section_failed:{exc}", detail=dict(exc.detail),
            )
            self._trace_terminal(
                "step_complete", dp=dp, tick=tick, step_id=step_id,
                step_index=step_index, step_type=step_type, status="error",
                error=f"structure_section_failed:{exc}",
                tools_total=0, tools_allowed=0, tools_rejected=0,
            )
            raise
        except Exception as exc:
            # STEP 5.1 - Report aggregation subsystem: normalize handler exception.
            error_msg = f"step_execution_failed:{exc}"
            self._record_error(stage="run", dp=dp, tick=tick, step_id=step_id, error=error_msg)
            result = {
                "ok": False,
                "error": error_msg,
                "failures": [{"scope": "step", "error": error_msg}],
            }
            self._trace_terminal(
                "step_complete",
                dp=dp,
                tick=tick,
                step_id=step_id,
                step_index=step_index,
                step_type=step_type,
                status="error",
                error=error_msg,
                tools_total=0,
                tools_allowed=0,
                tools_rejected=0,
            )
            self._notify_dashboard("on_step_complete", self, dp, tick, step, step_index, result)
            return result

    def _step_abm_progress(
        self,
        step: dict[str, Any],
        dp: int,
        tick: int,
        step_index: int | None = None,
    ) -> dict[str, Any]:
        """
        Summary:
            Execute ABM progression for the current tick using step-level command
            payload and optionally redact heavy snapshot content from output.

        Process Steps:
            1. Normalize and validate `commands` payload.
            2. Dispatch commands into ABM `progress_ABM`.
            3. Optionally redact snapshot-heavy fields by report config.
            4. Return ABM progression result.

        Args:
            step: Step definition containing optional `commands`.
            dp: Current decision point index.
            tick: Current tick index.

        Returns:
            ABM progression result dictionary.

        Raises:
            TypeError: If `commands` is not a dictionary.
            Propagates ABM errors raised by `progress_ABM`.
        """
        # STEP 1 - ABM subsystem input normalization: load and validate commands.
        commands = step.get("commands", {})
        if commands is None:
            commands = {}
        if not isinstance(commands, dict):
            raise TypeError("abm_progress step requires commands as dict")
        commands, blocked_state_commands = self._strip_lifecycle_managed_state_commands(commands)

        # STEP 2 - ABM subsystem: execute progression command set for this temporal point.
        result = self.abm.progress_ABM(
            commands=commands,
            decision_point=dp,
            tick=tick,
        )
        result["lifecycle_changes"] = self._mirror_lifecycle_from_abm_state_commands(
            commands=commands,
            dp=dp,
            tick=tick,
            step_id=str(step.get("step_id", "abm_progress")),
        )
        result["blocked_lifecycle_state_commands"] = blocked_state_commands

        # STEP 3 - Report aggregation subsystem: redact snapshots when disabled.
        if not bool(self.report_config.get("include_abm_snapshots", True)):
            result = dict(result)
            result["full_snapshot"] = None
            result["subgrid_snapshots"] = {}

        failures = self._push_execution_failures(
            result.get("pushed"),
            scope="abm_progress.push",
        )
        if result.get("ok") is False:
            failures.insert(
                0,
                {
                    "scope": "abm_progress",
                    "error": str(result.get("error", "abm_progress_failed")),
                },
            )
        result["ok"] = not failures
        result["failures"] = failures
        if failures:
            result["error"] = "abm_progress_push_failed"

        # STEP 4 - Execution subsystem: return ABM step payload.
        return result

    def _step_network_snapshot(
        self,
        step: dict[str, Any],
        dp: int,
        tick: int,
        step_index: int | None = None,
    ) -> dict[str, Any]:
        """
        Summary:
            Rebuild and push personalized network snapshots for all known elements
            through the Network subsystem.

        Process Steps:
            1. Delegate snapshot rebuild/push to `network_obj.update_network_snapshot`.
            2. Return resulting network snapshot summary.

        Args:
            step: Step dictionary (unused by implementation).
            dp: Current decision point index (unused by network call).
            tick: Current tick index (unused by network call).

        Returns:
            Network snapshot update result dictionary.

        Raises:
            Propagates exceptions from Network subsystem snapshot update.
        """
        # STEP 1 - Network subsystem: single-responsibility call for snapshot refresh.
        result = self.network_obj.update_network_snapshot()
        if not isinstance(result, dict):
            return result
        failures = self._push_execution_failures(
            result.get("pushed"),
            scope="network_snapshot.push",
        )
        if result.get("ok") is False:
            failures.insert(
                0,
                {
                    "scope": "network_snapshot",
                    "error": str(result.get("error", "network_snapshot_failed")),
                },
            )
        result["ok"] = not failures
        result["failures"] = failures
        if failures:
            result["error"] = "network_snapshot_push_failed"
        return result

    def _conditional_match_accessors(self) -> ConditionalMatchAccessors:
        return ConditionalMatchAccessors(
            get_element=lambda element_id: self.elements.get(element_id),
            is_active=self._conditional_element_is_active,
            is_terminal=self._conditional_element_is_terminal,
            get_agent_color=self._conditional_agent_color,
            element_in_layer=self._conditional_element_in_layer,
        )

    def _conditional_element_is_active(self, element_id: Any) -> bool:
        element_obj = self.elements.get(element_id)
        if element_obj is None:
            return False
        return bool(getattr(element_obj, "element_active", False))

    def _conditional_element_is_terminal(self, element_id: Any) -> bool:
        record = self.element_lifecycle_state.get(element_id, {})
        if bool(record.get("terminal", False)) or bool(record.get("terminated", False)):
            return True
        element_obj = self.elements.get(element_id)
        runtime = getattr(element_obj, "lifecycle_runtime", None) if element_obj is not None else None
        return bool(getattr(runtime, "terminated", False))

    def _conditional_agent_color(self, element_id: Any) -> str | None:
        spatial_ctx = self._resolve_agent_spatial_context(element_id)
        color = spatial_ctx.get("subgrid_color")
        return str(color).strip().lower() if color is not None and str(color).strip() else None

    def _conditional_element_in_layer(self, element_id: Any, layer_id: int) -> bool:
        if self.network_obj is None:
            return False
        layer_index = getattr(self.network_obj, "layer_index", {})
        graph_obj = layer_index.get(int(layer_id)) if isinstance(layer_index, dict) else None
        if graph_obj is None:
            return False
        return any(
            type(node_id) is type(element_id) and node_id == element_id
            for node_id in graph_obj.nodes
        )

    def _conditional_redact_result(
        self,
        result: Any,
        *,
        include_docking_results: bool,
        lifecycle_after_result: Any = None,
        conditional_report: Any = None,
    ) -> Any:
        conditional_payload = (
            conditional_report
            if conditional_report is not None and conditional_report.get("triggered")
            else None
        )
        if not isinstance(result, dict):
            report = {"result": result}
            if lifecycle_after_result is not None:
                report["lifecycle_after_execution"] = lifecycle_after_result
            if conditional_payload is not None:
                report["conditional_execution"] = conditional_payload
            return (
                report
                if len(report) > 1
                else result
            )

        report = result
        if not include_docking_results:
            report = {
                "tools_total": int(result.get("tools_total", 0)),
                "tools_allowed": int(result.get("tools_allowed", 0)),
                "tools_rejected": int(result.get("tools_rejected", 0)),
            }
        if lifecycle_after_result is not None:
            report["lifecycle_after_execution"] = lifecycle_after_result
        if conditional_payload is not None:
            report["conditional_execution"] = conditional_payload
        return report

    def _run_conditional_execution_after_element(
        self,
        *,
        element_id: Any,
        element_obj: Any,
        action: str,
        action_result: Any,
        dp: int,
        tick: int,
        step_id: str,
        kwargs: dict[str, Any],
        include_docking_results: bool,
        branch_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        structure_context = current_execution_context()
        scheduler = (
            structure_context.structure.conditional_scheduler
            if structure_context is not None
            else getattr(self, "conditional_scheduler", None)
        )
        if scheduler is None or not bool(getattr(scheduler, "enabled", False)):
            return {
                "enabled": False,
                "triggered": False,
                "tools_total": 0,
                "tools_allowed": 0,
                "tools_rejected": 0,
            }

        accessors = self._conditional_match_accessors()
        if isinstance(branch_context, dict):
            expansion = scheduler.next_requests_after_execution(
                flow_id=str(branch_context.get("flow_id", "")),
                stage_index=int(branch_context.get("stage_index", 0)),
                element_id=element_id,
                action_result=action_result,
                visited=set(branch_context.get("visited", set()) or set()),
                accessors=accessors,
            )
            matches = [{
                "flow_id": expansion.get("flow_id"),
                "stage_index": expansion.get("stage_index"),
                "element_id": element_id,
                "next_stage_index": expansion.get("next_stage_index"),
                "request_count": len(expansion.get("requests", [])),
            }]
        else:
            expansion = scheduler.root_requests_after_execution(
                element_id=element_id,
                action=action,
                action_result=action_result,
                accessors=accessors,
            )
            matches = list(expansion.get("matches", []))

        requests, boundary_skips = self._structure_filter_conditional_requests(
            list(expansion.get("requests", []))
        )
        if boundary_skips:
            expansion = {**expansion, "skips": list(expansion.get("skips", [])) + boundary_skips}
        executions: list[dict[str, Any]] = []
        tools_allowed = 0
        tools_rejected = 0
        failures: list[dict[str, Any]] = []

        for request in requests:
            child_report = self._execute_conditional_element_request(
                request=request,
                dp=dp,
                tick=tick,
                step_id=step_id,
                kwargs=kwargs,
                include_docking_results=include_docking_results,
            )
            executions.append(child_report)
            tools_allowed += int(child_report.get("tools_allowed", 0))
            tools_rejected += int(child_report.get("tools_rejected", 0))
            child_error = str(
                child_report.get("error", "conditional_element_failed")
            )
            if (
                child_report.get("ok") is False
                and child_error not in {"element_inactive", "element_terminal"}
            ):
                failures.append({
                    "scope": "conditional_element",
                    "flow_id": child_report.get("flow_id"),
                    "stage_index": child_report.get("stage_index"),
                    "parent_element_id": child_report.get("parent_element_id"),
                    "element_id": child_report.get("element_id"),
                    "error": child_error,
                })

        triggered = bool(requests or executions or matches)
        return {
            "ok": not failures,
            "enabled": True,
            "triggered": triggered,
            "source_element_id": element_id,
            "source_element_type": str(getattr(element_obj, "element_type", "") or ""),
            "matches": matches,
            "requests": [
                {
                    "flow_id": req.get("flow_id"),
                    "stage_index": req.get("stage_index"),
                    "element_id": req.get("element_id"),
                    "action": req.get("action"),
                    "parent_element_id": req.get("parent_element_id"),
                }
                for req in requests
            ],
            "skips": list(expansion.get("skips", [])),
            "executions": executions,
            "failures": failures,
            "tools_total": tools_allowed + tools_rejected,
            "tools_allowed": tools_allowed,
            "tools_rejected": tools_rejected,
        }

    def _execute_conditional_element_request(
        self,
        *,
        request: dict[str, Any],
        dp: int,
        tick: int,
        step_id: str,
        kwargs: dict[str, Any],
        include_docking_results: bool,
    ) -> dict[str, Any]:
        element_id = request.get("element_id")
        action = str(request.get("action", "dock_and_send"))
        branch_context = {
            "flow_id": request.get("flow_id"),
            "stage_index": int(request.get("stage_index", 0)),
            "visited": set(request.get("visited", set()) or set()),
        }
        element_obj = self.elements.get(element_id)
        base_report = {
            "flow_id": request.get("flow_id"),
            "stage_index": request.get("stage_index"),
            "parent_element_id": request.get("parent_element_id"),
            "element_id": element_id,
            "action": action,
        }
        if element_obj is None:
            return {
                **base_report,
                "ok": False,
                "error": "element_not_found",
                "tools_allowed": 0,
                "tools_rejected": 0,
                "tools_total": 0,
            }
        if not bool(getattr(element_obj, "element_active", False)):
            return {
                **base_report,
                "ok": False,
                "error": "element_inactive",
                "tools_allowed": 0,
                "tools_rejected": 0,
                "tools_total": 0,
            }
        if self._conditional_element_is_terminal(element_id):
            return {
                **base_report,
                "ok": False,
                "error": "element_terminal",
                "tools_allowed": 0,
                "tools_rejected": 0,
                "tools_total": 0,
            }

        action_fn = getattr(element_obj, action, None)
        if not callable(action_fn):
            return {
                **base_report,
                "ok": False,
                "error": f"missing_action:{action}",
                "tools_allowed": 0,
                "tools_rejected": 0,
                "tools_total": 0,
            }

        self._inject_element_registry()
        conditional_context = current_execution_context()
        self._trace_terminal(
            "conditional_element_start",
            dp=dp,
            tick=tick,
            step_id=step_id,
            flow_id=request.get("flow_id"),
            stage_index=request.get("stage_index"),
            parent_element_id=request.get("parent_element_id"),
            element_id=element_id,
            **(
                {"structure_id": conditional_context.structure_id}
                if conditional_context is not None else {}
            ),
        )
        self._emit_cycle_trace(
            f"Conditional stage {request.get('stage_index')} · element {element_id}",
            dp=dp,
            tick=tick,
            category="CONDITIONAL",
        )

        flow_ancestry = (
            f"{request.get('flow_id')}:{int(request.get('stage_index', 0))}",
        )
        conditional_scope_token = self._continuation_enter_work_unit(
            dp=dp,
            tick=tick,
            step_index=0,
            step_id=f"{step_id}:conditional",
            element_type=str(getattr(element_obj, "element_type", "") or "").strip().lower() or "element",
            element_id=element_id,
            ordinal=int(request.get("stage_index", 0)),
            ancestry=flow_ancestry,
            commit_on_exit=False,
        )
        reflection_execution_token = self._begin_reflection_ingestion_event(
            element_obj=element_obj,
            action=action,
            dp=dp,
            tick=tick,
            step_id=f"{step_id}:conditional",
            execution_scope="conditional",
        )
        element_is_agent = (
            str(getattr(element_obj, "element_type", "") or "").strip().lower()
            == "agent"
        )
        lifecycle_finalizer = (
            _LifecycleAttemptFinalizer(
                callback=lambda: self._evaluate_active_agent_lifecycle_after_execution(
                    agent_obj=element_obj,
                    dp=dp,
                    tick=tick,
                    step_id=f"{step_id}:conditional",
                )
            )
            if element_is_agent
            else None
        )
        action_dispatched = False
        try:
            try:
                if action == "dock_and_send":
                    element_llm_role = (
                        str(getattr(element_obj, "element_type", "") or "").strip().lower()
                        or "agent"
                    )
                    action_dispatched = True
                    result = self._call_with_dashboard_llm_wait(
                        element_obj,
                        dp=dp,
                        tick=tick,
                        step_id=f"{step_id}:conditional",
                        trace_scope={
                            "conditional": True,
                            "flow_id": request.get("flow_id"),
                            "stage_index": request.get("stage_index"),
                            "parent_element_id": request.get("parent_element_id"),
                        },
                        element_id=element_id,
                        llm_role=element_llm_role,
                        call=lambda: action_fn(**kwargs),
                    )
                else:
                    action_dispatched = True
                    with element_execution_guard(element_id):
                        result = action_fn(**kwargs)
            except Exception as action_exc:
                self._record_reflection_ingestion_failure(
                    execution_token=reflection_execution_token,
                    element_obj=element_obj,
                    error=action_exc,
                    dp=dp,
                    tick=tick,
                    step_id=f"{step_id}:conditional",
                    execution_scope="conditional",
                )
                raise

            raw_result = result
            reflection_ingestion_result = self._record_reflection_ingestion_event(
                execution_token=reflection_execution_token,
                element_obj=element_obj,
                action=action,
                action_result=raw_result,
                dp=dp,
                tick=tick,
                step_id=f"{step_id}:conditional",
                execution_scope="conditional",
            )
            if isinstance(raw_result, dict) and reflection_ingestion_result.get("recorded"):
                raw_result["reflection_ingestion"] = reflection_ingestion_result

            lifecycle_after_result = None
            lifecycle_control_result = None
            if lifecycle_finalizer is not None:
                lifecycle_after_result = lifecycle_finalizer.finalize()
                if action == "dock_and_send":
                    lifecycle_control_result = self._apply_agent_lifecycle_control_request(
                        agent_obj=element_obj,
                        action_result=raw_result,
                        dp=dp,
                        tick=tick,
                        step_id=f"{step_id}:conditional",
                    )

            if isinstance(raw_result, dict):
                if lifecycle_after_result is not None:
                    raw_result["lifecycle_after_execution"] = lifecycle_after_result
                if lifecycle_control_result is not None:
                    control_report_key = (
                        "temporary_exit"
                        if lifecycle_control_result.get("control_type") == "temporary_exit"
                        else "self_termination"
                    )
                    raw_result[control_report_key] = lifecycle_control_result
                    existing_control = dict(
                        raw_result.get("lifecycle_control", {}) or {}
                    )
                    raw_result["lifecycle_control"] = {
                        "requested": max(
                            int(existing_control.get("requested", 0)),
                            lifecycle_control_result["requested"],
                        ),
                        "applied": lifecycle_control_result["applied"],
                        "rejected": int(existing_control.get("rejected", 0))
                        + lifecycle_control_result["rejected"],
                        "rejections": list(existing_control.get("rejections", []))
                        + lifecycle_control_result["rejections"],
                    }

            conditional_report = self._run_conditional_execution_after_element(
                element_id=element_id,
                element_obj=element_obj,
                action=action,
                action_result=raw_result,
                dp=dp,
                tick=tick,
                step_id=step_id,
                kwargs=kwargs,
                include_docking_results=include_docking_results,
                branch_context=branch_context,
            )
            if isinstance(raw_result, dict) and conditional_report.get("triggered"):
                raw_result["conditional_execution"] = conditional_report

            tools_allowed = int(raw_result.get("tools_allowed", 0)) if isinstance(raw_result, dict) else 0
            tools_rejected = int(raw_result.get("tools_rejected", 0)) if isinstance(raw_result, dict) else 0
            tools_allowed += int(conditional_report.get("tools_allowed", 0))
            tools_rejected += int(conditional_report.get("tools_rejected", 0))
            report_result = self._conditional_redact_result(
                raw_result,
                include_docking_results=include_docking_results,
                lifecycle_after_result=lifecycle_after_result,
                conditional_report=conditional_report,
            )
            action_failed = (
                isinstance(raw_result, Mapping) and raw_result.get("ok") is False
            )
            descendant_failed = conditional_report.get("ok") is False
            execution_failed = action_failed or descendant_failed
            execution_error = None
            if action_failed:
                execution_error = str(
                    raw_result.get("error", "conditional_element_action_failed")
                )
            elif descendant_failed:
                execution_error = "conditional_descendant_failed"
            self._trace_terminal(
                "conditional_element_complete",
                dp=dp,
                tick=tick,
                step_id=step_id,
                flow_id=request.get("flow_id"),
                stage_index=request.get("stage_index"),
                element_id=element_id,
                status="error" if execution_failed else "ok",
                error=execution_error,
                tools_allowed=tools_allowed,
                tools_rejected=tools_rejected,
            )
            self._continuation_exit_work_unit(conditional_scope_token)
            return {
                **base_report,
                "ok": not execution_failed,
                "error": execution_error,
                "result": report_result,
                "tools_total": tools_allowed + tools_rejected,
                "tools_allowed": tools_allowed,
                "tools_rejected": tools_rejected,
            }
        except Exception as exc:
            msg = f"conditional_element_failed:{exc}"
            lifecycle_after_result = None
            if action_dispatched and lifecycle_finalizer is not None:
                try:
                    lifecycle_after_result = lifecycle_finalizer.finalize()
                except RuntimeNetworkIdentityError:
                    raise
                except Exception as lifecycle_exc:
                    lifecycle_msg = f"post_execution_lifecycle_failed:{lifecycle_exc}"
                    self._record_error(
                        stage="conditional_execution",
                        dp=dp,
                        tick=tick,
                        step_id=step_id,
                        error=lifecycle_msg,
                        detail={
                            "element_id": element_id,
                            "flow_id": request.get("flow_id"),
                        },
                    )
                    lifecycle_after_result = {
                        "enabled": True,
                        "error": lifecycle_msg,
                    }
            if isinstance(exc, RuntimeNetworkIdentityError):
                raise
            self._record_error(
                stage="conditional_execution",
                dp=dp,
                tick=tick,
                step_id=step_id,
                error=msg,
                detail={"element_id": element_id, "flow_id": request.get("flow_id")},
            )
            self._trace_terminal(
                "conditional_element_complete",
                dp=dp,
                tick=tick,
                step_id=step_id,
                flow_id=request.get("flow_id"),
                stage_index=request.get("stage_index"),
                element_id=element_id,
                status="error",
                error=msg,
            )
            failure_report = {
                **base_report,
                "ok": False,
                "error": msg,
                "tools_total": 0,
                "tools_allowed": 0,
                "tools_rejected": 0,
            }
            if lifecycle_after_result is not None:
                failure_report["lifecycle_after_execution"] = lifecycle_after_result
            self._continuation_exit_work_unit(conditional_scope_token)
            return failure_report

    def _step_element_cycle(
        self,
        step: dict[str, Any],
        dp: int,
        tick: int,
        step_index: int | None = None,
    ) -> dict[str, Any]:
        """
        Summary:
            Execute one element-cycle step (Generator/Agent/custom action) for a
            deterministic target set while aggregating docking/tool metrics.

        Process Steps:
            1. Resolve target element ids from explicit list or active-type filter.
            2. Normalize action kwargs and reporting options.
            3. Re-inject element registry for docking compatibility.
            4. For each target element, validate existence/activity/action endpoint.
            5. Execute element action.
            6. Consume Agent lifecycle execution budget.
            7. Expand eligible conditional flows.
            8. Aggregate tool counters and capture failures.
            9. Return element-cycle step report.

        Args:
            step: Element-cycle step dictionary.
            dp: Current decision point index.
            tick: Current tick index.

        Returns:
            Dictionary with executed ids, per-element results, and tool counters.

        Raises:
            TypeError: If `element_ids`/`kwargs` have invalid types.
        """
        # STEP 1 - Execution-plan subsystem: resolve type/action/target configuration.
        element_type = step.get("element_type")
        action = str(step.get("action", "dock_and_send"))
        explicit_element_ids = step.get("element_ids")

        # STEP 2 - Element runtime subsystem: resolve deterministic target ids.
        if explicit_element_ids is None:
            target_ids = self._structure_owned_targets(
                self._build_active_elements(element_type=element_type)
            )
            active_schedule = []
            for active_element_id in target_ids:
                active_element_obj = self.elements.get(active_element_id)
                active_element_type = getattr(active_element_obj, "element_type", element_type or "element")
                active_schedule.append(f"{active_element_type}:{active_element_id}")
            self._term.info("cycle_targets", dp=dp, tick=tick, runnable=len(target_ids))
            self._term.debug("cycle_targets_schedule", dp=dp, tick=tick, schedule=active_schedule)

        else:
            if not isinstance(explicit_element_ids, Iterable) or isinstance(explicit_element_ids, (str, bytes, dict)):
                raise TypeError("element_ids must be an iterable when provided")
            seen: set[Any] = set()
            target_ids = []
            for element_id in explicit_element_ids:
                if element_id in seen:
                    continue
                seen.add(element_id)
                target_ids.append(element_id)

        controller = getattr(self, "continuation", None)
        if controller is not None:
            key = f"dp:{dp}:tick:{tick}:step:{step_index}:targets"
            target_ids = list(controller.run_phase(key, lambda: list(target_ids)))

        expected_work_units = self._progress_cycle_work_units(
            dp=dp,
            tick=tick,
            step_index=step_index,
        )
        skipped_dynamic_work_units: list[tuple[Any, str]] = []
        if explicit_element_ids is None and expected_work_units:
            current_target_keys = {
                _element_identity_key(element_id) for element_id in target_ids
            }
            skipped_dynamic_work_units = [
                work_unit
                for identity, work_unit in expected_work_units.items()
                if identity not in current_target_keys
            ]

        # STEP 3 - Config normalization subsystem: normalize action kwargs.
        kwargs = step.get("kwargs", {})
        if kwargs is None:
            kwargs = {}
        if not isinstance(kwargs, dict):
            raise TypeError("element_cycle step kwargs must be a dictionary")

        # STEP 4 - Report aggregation subsystem: resolve result-shaping config and counters.
        # A resumed in-progress step restores committed element results from
        # the durable cursor and skips those elements: committed actions are
        # never rerun.
        controller = getattr(self, "continuation", None)
        resume_from_element_ordinal = 1
        include_docking_results = bool(self.report_config.get("include_docking_results", True))
        element_results: dict[Any, Any] = {}
        tools_allowed = 0
        tools_rejected = 0
        failures: list[dict[str, Any]] = []
        if controller is not None:
            begin_cycle = controller.begin_element_cycle(dp, tick, int(step_index or 0))
            resume_from_element_ordinal = int(begin_cycle["resume_from_element_ordinal"])
            tools_allowed = int(begin_cycle["tools_allowed"])
            tools_rejected = int(begin_cycle["tools_rejected"])
            for restored_key, restored_result in begin_cycle["element_results"].items():
                entry = json.loads(restored_key)
                element_results[_identity_from_entry(entry)] = restored_result
            for restored_failure in begin_cycle["element_failures"]:
                failures.append(dict(restored_failure))
        phase_id = str(step.get("type", "element_cycle") or "element_cycle")
        step_id = str(step.get("step_id", "element_cycle"))
        element_total = len(target_ids)

        # STEP 5 - Element runtime subsystem: refresh docking registry before action loop.
        self._inject_element_registry()

        self._term.info(
            "cycle_start",
            step_id=step_id,
            dp=dp,
            tick=tick,
            action=action,
            element_type=element_type,
            targets=element_total,
        )
        for skipped_element_id, skipped_work_unit_id in skipped_dynamic_work_units:
            self._record_progress_exclusion(skipped_work_unit_id)
            self._trace_terminal(
                "element_skipped",
                dp=dp,
                tick=tick,
                step_id=step_id,
                step_index=step_index,
                element_id=skipped_element_id,
                work_unit_id=skipped_work_unit_id,
                reason="element_inactive",
            )
        self._emit_cycle_trace(
            f"Cycle start · {action} · {element_type or 'any'} · {element_total} target(s)",
            dp=dp,
            tick=tick,
        )

        # STEP 6 - Element runtime subsystem: execute action per target element.
        structure_cycle = current_execution_context() is not None
        for element_index, element_id in enumerate(target_ids, start=1):
            if structure_cycle and failures:
                break
            if element_index < resume_from_element_ordinal:
                continue
            expected_work_unit = expected_work_units.get(
                _element_identity_key(element_id)
            )
            work_unit_id = (
                expected_work_unit[1] if expected_work_unit is not None else None
            )
            self._term.debug(
                "cycle_iter",
                element=element_id,
                progress=f"{element_index}/{element_total}",
                action=action,
            )
            self._emit_cycle_trace(
                f"Cycle {element_index}/{element_total} · element {element_id}",
                dp=dp,
                tick=tick,
            )
            self._trace_terminal(
                "element_start",
                dp=dp,
                tick=tick,
                step_id=step_id,
                step_index=step_index,
                element_id=element_id,
                element_progress=f"{element_index}/{element_total}",
            )
            self._notify_dashboard(
                "on_element_start",
                self,
                dp,
                tick,
                step,
                step_index,
                element_id,
                element_index,
                element_total,
                phase_id,
            )
            element_obj = self.elements.get(element_id)
            if element_obj is None:
                result = {"ok": False, "error": "element_not_found"}
                element_results[element_id] = result
                failures.append({
                    "scope": "element",
                    "element_id": element_id,
                    "error": result["error"],
                })
                self._trace_terminal(
                    "element_complete",
                    dp=dp,
                    tick=tick,
                    step_id=step_id,
                    step_index=step_index,
                    element_id=element_id,
                    element_progress=f"{element_index}/{element_total}",
                    status="error",
                    error=result["error"],
                )
                self._notify_dashboard(
                    "on_element_complete",
                    self,
                    dp,
                    tick,
                    step,
                    step_index,
                    element_id,
                    element_index,
                    element_total,
                    phase_id,
                    result,
                    result["error"],
                )
                if work_unit_id is not None:
                    self._record_progress_exclusion(work_unit_id)
                    self._trace_terminal(
                        "element_skipped",
                        dp=dp,
                        tick=tick,
                        step_id=step_id,
                        step_index=step_index,
                        element_id=element_id,
                        work_unit_id=work_unit_id,
                        reason=result["error"],
                    )
                continue

            if not bool(getattr(element_obj, "element_active", False)):
                result = {"ok": False, "error": "element_inactive"}
                element_results[element_id] = result
                if structure_cycle:
                    # An exited member listed in its structure's cycle is a
                    # skip, not an error (never counted as a failure).
                    if work_unit_id is not None:
                        self._record_progress_exclusion(work_unit_id)
                    skip_fields = {"work_unit_id": work_unit_id} if work_unit_id is not None else {}
                    self._trace_terminal(
                        "element_skipped",
                        dp=dp,
                        tick=tick,
                        step_id=step_id,
                        step_index=step_index,
                        structure_id=current_execution_context().structure_id,
                        element_id=element_id,
                        element_progress=f"{element_index}/{element_total}",
                        **skip_fields,
                        reason=result["error"],
                    )
                    self._notify_dashboard(
                        "on_element_complete",
                        self,
                        dp,
                        tick,
                        step,
                        step_index,
                        element_id,
                        element_index,
                        element_total,
                        phase_id,
                        result,
                        result["error"],
                    )
                    continue
                self._trace_terminal(
                    "element_complete",
                    dp=dp,
                    tick=tick,
                    step_id=step_id,
                    step_index=step_index,
                    element_id=element_id,
                    element_progress=f"{element_index}/{element_total}",
                    status="error",
                    error=result["error"],
                )
                self._notify_dashboard(
                    "on_element_complete",
                    self,
                    dp,
                    tick,
                    step,
                    step_index,
                    element_id,
                    element_index,
                    element_total,
                    phase_id,
                    result,
                    result["error"],
                )
                if work_unit_id is not None:
                    self._record_progress_exclusion(work_unit_id)
                    self._trace_terminal(
                        "element_skipped",
                        dp=dp,
                        tick=tick,
                        step_id=step_id,
                        step_index=step_index,
                        element_id=element_id,
                        work_unit_id=work_unit_id,
                        reason=result["error"],
                    )
                continue

            action_fn = getattr(element_obj, action, None)
            if not callable(action_fn):
                result = {"ok": False, "error": f"missing_action:{action}"}
                element_results[element_id] = result
                failures.append({
                    "scope": "element",
                    "element_id": element_id,
                    "error": result["error"],
                })
                self._trace_terminal(
                    "element_complete",
                    dp=dp,
                    tick=tick,
                    step_id=step_id,
                    step_index=step_index,
                    element_id=element_id,
                    element_progress=f"{element_index}/{element_total}",
                    status="error",
                    error=result["error"],
                )
                self._notify_dashboard(
                    "on_element_complete",
                    self,
                    dp,
                    tick,
                    step,
                    step_index,
                    element_id,
                    element_index,
                    element_total,
                    phase_id,
                    result,
                    result["error"],
                )
                if work_unit_id is not None:
                    self._record_progress_exclusion(work_unit_id)
                    self._trace_terminal(
                        "element_skipped",
                        dp=dp,
                        tick=tick,
                        step_id=step_id,
                        step_index=step_index,
                        element_id=element_id,
                        work_unit_id=work_unit_id,
                        reason=result["error"],
                    )
                continue

            structure_fields = (
                {"structure_id": current_execution_context().structure_id}
                if structure_cycle else {}
            )
            self._trace_terminal(
                "element_processing_start",
                dp=dp,
                tick=tick,
                step_id=step_id,
                step_index=step_index,
                element_id=element_id,
                work_unit_id=work_unit_id,
                **structure_fields,
            )

            work_unit_scope_token = self._continuation_enter_work_unit(
                dp=dp,
                tick=tick,
                step_index=step_index,
                step_id=step_id,
                element_type=str(getattr(element_obj, "element_type", "") or "").strip().lower() or "element",
                element_id=element_id,
                ordinal=element_index,
            )
            def report_completion(error):
                self._trace_terminal(
                    "element_complete", dp=dp, tick=tick, step_id=step_id,
                    step_index=step_index, element_id=element_id,
                    work_unit_id=work_unit_id,
                    element_progress=f"{element_index}/{element_total}",
                    status="error" if error else "ok", error=error,
                )

            reflection_execution_token = self._begin_reflection_ingestion_event(
                element_obj=element_obj,
                action=action,
                dp=dp,
                tick=tick,
                step_id=step_id,
                execution_scope="flat",
            )
            element_is_agent = (
                str(getattr(element_obj, "element_type", "") or "").strip().lower()
                == "agent"
            )
            lifecycle_finalizer = (
                _LifecycleAttemptFinalizer(
                    callback=lambda: self._evaluate_active_agent_lifecycle_after_execution(
                        agent_obj=element_obj,
                        dp=dp,
                        tick=tick,
                        step_id=str(step.get("step_id", "element_cycle")),
                    )
                )
                if element_is_agent
                else None
            )
            action_dispatched = False
            try:
                try:
                    if action == "dock_and_send":
                        element_llm_role = (
                            str(getattr(element_obj, "element_type", "") or "").strip().lower()
                            or "agent"
                        )
                        self._term.debug(
                            "element_dispatch",
                            element=element_id,
                            action="dock_and_send",
                            role=element_llm_role,
                        )
                        action_dispatched = True
                        result = self._call_with_dashboard_llm_wait(
                            element_obj,
                            dp=dp,
                            tick=tick,
                            step_id=step_id,
                            element_id=element_id,
                            llm_role=element_llm_role,
                            call=lambda: action_fn(**kwargs),
                        )
                        if isinstance(result, dict):
                            self._term.info(
                                "element_result",
                                element=element_id,
                                tools_total=result.get("tools_total", 0),
                                allowed=result.get("tools_allowed", 0),
                                rejected=result.get("tools_rejected", 0),
                                malformed=result.get("malformed_output", False),
                            )
                            self._emit_cycle_trace(
                                f"Cycle result · element {element_id}"
                                f" · allowed {result.get('tools_allowed', 0)}"
                                f" / rejected {result.get('tools_rejected', 0)}",
                                dp=dp,
                                tick=tick,
                            )
                        else:
                            self._term.debug(
                                "element_result",
                                element=element_id,
                                result_type=type(result).__name__,
                            )
                    else:
                        self._term.debug(
                            "element_dispatch",
                            element=element_id,
                            action=action,
                        )
                        action_dispatched = True
                        with element_execution_guard(element_id):
                            result = action_fn(**kwargs)
                except Exception as action_exc:
                    self._record_reflection_ingestion_failure(
                        execution_token=reflection_execution_token,
                        element_obj=element_obj,
                        error=action_exc,
                        dp=dp,
                        tick=tick,
                        step_id=step_id,
                        execution_scope="flat",
                    )
                    raise

                raw_result = result
                reflection_ingestion_result = self._record_reflection_ingestion_event(
                    execution_token=reflection_execution_token,
                    element_obj=element_obj,
                    action=action,
                    action_result=raw_result,
                    dp=dp,
                    tick=tick,
                    step_id=step_id,
                    execution_scope="flat",
                )
                if isinstance(raw_result, dict) and reflection_ingestion_result.get("recorded"):
                    raw_result["reflection_ingestion"] = reflection_ingestion_result

                lifecycle_after_result = None
                lifecycle_control_result = None
                if lifecycle_finalizer is not None:
                    lifecycle_after_result = lifecycle_finalizer.finalize()
                    if action == "dock_and_send":
                        lifecycle_control_result = self._apply_agent_lifecycle_control_request(
                            agent_obj=element_obj,
                            action_result=raw_result,
                            dp=dp,
                            tick=tick,
                            step_id=str(step.get("step_id", "element_cycle")),
                        )

                if isinstance(raw_result, dict):
                    if lifecycle_after_result is not None:
                        raw_result["lifecycle_after_execution"] = lifecycle_after_result
                    if lifecycle_control_result is not None:
                        control_report_key = (
                            "temporary_exit"
                            if lifecycle_control_result.get("control_type") == "temporary_exit"
                            else "self_termination"
                        )
                        raw_result[control_report_key] = lifecycle_control_result
                        existing_control = dict(
                            raw_result.get("lifecycle_control", {}) or {}
                        )
                        raw_result["lifecycle_control"] = {
                            "requested": max(
                                int(existing_control.get("requested", 0)),
                                lifecycle_control_result["requested"],
                            ),
                            "applied": lifecycle_control_result["applied"],
                            "rejected": int(existing_control.get("rejected", 0))
                            + lifecycle_control_result["rejected"],
                            "rejections": list(existing_control.get("rejections", []))
                            + lifecycle_control_result["rejections"],
                        }

                conditional_report = self._run_conditional_execution_after_element(
                    element_id=element_id,
                    element_obj=element_obj,
                    action=action,
                    action_result=raw_result,
                    dp=dp,
                    tick=tick,
                    step_id=str(step.get("step_id", "element_cycle")),
                    kwargs=kwargs,
                    include_docking_results=include_docking_results,
                )

                if isinstance(raw_result, dict):
                    tools_allowed += int(raw_result.get("tools_allowed", 0))
                    tools_rejected += int(raw_result.get("tools_rejected", 0))
                    tools_allowed += int(conditional_report.get("tools_allowed", 0))
                    tools_rejected += int(conditional_report.get("tools_rejected", 0))
                    result = self._conditional_redact_result(
                        raw_result,
                        include_docking_results=include_docking_results,
                        lifecycle_after_result=lifecycle_after_result,
                        conditional_report=conditional_report,
                    )
                else:
                    result = self._conditional_redact_result(
                        raw_result,
                        include_docking_results=include_docking_results,
                        lifecycle_after_result=lifecycle_after_result,
                        conditional_report=conditional_report,
                    )
                element_results[element_id] = result
                element_error = None
                if isinstance(raw_result, Mapping) and raw_result.get("ok") is False:
                    element_error = str(
                        raw_result.get("error", "element_execution_failed")
                    )
                    failures.append({
                        "scope": "element",
                        "element_id": element_id,
                        "error": element_error,
                    })
                conditional_failures = conditional_report.get("failures", [])
                if isinstance(conditional_failures, list):
                    failures.extend(
                        dict(item)
                        for item in conditional_failures
                        if isinstance(item, Mapping)
                    )
                if work_unit_scope_token is None:
                    report_completion(element_error)
                self._notify_dashboard(
                    "on_element_complete",
                    self,
                    dp,
                    tick,
                    step,
                    step_index,
                    element_id,
                    element_index,
                    element_total,
                    phase_id,
                    result,
                    element_error,
                )
                self._continuation_record_element_result(
                    work_unit_scope_token,
                    result=result,
                    failures=failures,
                    tools_allowed=tools_allowed,
                    tools_rejected=tools_rejected,
                )
                self._continuation_exit_work_unit(work_unit_scope_token)
                if work_unit_id is not None:
                    self._progress_completed_keys = getattr(self, "_progress_completed_keys", set()) | {work_unit_id}
                if work_unit_scope_token is not None:
                    report_completion(element_error)
            except Exception as exc:
                # STEP 6.4 - Report aggregation subsystem: capture element execution failure.
                msg = f"element_cycle_failed:{exc}"
                _rej_category, _rej_stage, _rej_reason = classify_rejection(exc)
                self._term.warn(
                    "rejection",
                    element=element_id,
                    category=_rej_category,
                    stage=_rej_stage,
                    reason=_rej_reason,
                    error=msg,
                )
                self._emit_cycle_trace(
                    f"Cycle exception · element {element_id} · {exc.__class__.__name__}: {exc}",
                    dp=dp,
                    tick=tick,
                )
                self._record_error(
                    stage="element_cycle",
                    dp=dp,
                    tick=tick,
                    step_id=str(step.get("step_id", "element_cycle")),
                    error=msg,
                    detail={"element_id": element_id},
                )
                result = {"ok": False, "error": msg}
                if action_dispatched and lifecycle_finalizer is not None:
                    try:
                        result["lifecycle_after_execution"] = lifecycle_finalizer.finalize()
                    except RuntimeNetworkIdentityError:
                        raise
                    except Exception as lifecycle_exc:
                        lifecycle_msg = f"post_execution_lifecycle_failed:{lifecycle_exc}"
                        self._record_error(
                            stage="element_cycle",
                            dp=dp,
                            tick=tick,
                            step_id=str(step.get("step_id", "element_cycle")),
                            error=lifecycle_msg,
                            detail={"element_id": element_id},
                        )
                        result["lifecycle_after_execution"] = {
                            "enabled": True,
                            "error": lifecycle_msg,
                        }
                if isinstance(exc, RuntimeNetworkIdentityError):
                    raise
                element_results[element_id] = result
                failures.append({
                    "scope": "element",
                    "element_id": element_id,
                    "error": msg,
                })
                if work_unit_scope_token is None:
                    report_completion(msg)
                self._notify_dashboard(
                    "on_element_complete",
                    self,
                    dp,
                    tick,
                    step,
                    step_index,
                    element_id,
                    element_index,
                    element_total,
                    phase_id,
                    result,
                    msg,
                )
                self._continuation_record_element_result(
                    work_unit_scope_token,
                    result=result,
                    failures=failures,
                    tools_allowed=tools_allowed,
                    tools_rejected=tools_rejected,
                )
                self._continuation_exit_work_unit(work_unit_scope_token)
                if work_unit_id is not None:
                    self._progress_completed_keys = getattr(self, "_progress_completed_keys", set()) | {work_unit_id}
                if work_unit_scope_token is not None:
                    report_completion(msg)

        # STEP 6.5 - Terminal diagnostics: classify element outcomes and surface a
        # redacted, aggregated rejection summary. Terminal-only — never persisted.
        _summary = self._cycle_rejection_summary(
            element_results,
            tools_allowed=tools_allowed,
            tools_rejected=tools_rejected,
            element_total=element_total,
        )
        self._term.info(
            "cycle_complete",
            step_id=step_id,
            dp=dp,
            tick=tick,
            **_summary,
        )
        self._emit_cycle_trace(
            f"Cycle exit · allowed {tools_allowed} / rejected {tools_rejected + _summary['elements_failed']}",
            dp=dp,
            tick=tick,
        )
        # STEP 7 - Report aggregation subsystem: return element-cycle summary payload.
        return {
            "ok": not failures,
            "action": action,
            "element_type": element_type,
            "element_ids": target_ids,
            "element_results": element_results,
            "failures": failures,
            "error": "element_cycle_failed" if failures else None,
            "tools_total": tools_allowed + tools_rejected,
            "tools_allowed": tools_allowed,
            "tools_rejected": tools_rejected,
        }

    # ------------------------------------------------------------------
    # Parallel structures

    def _build_structures(self) -> dict[str, Any]:
        """Construct persistent structures around the live element objects.

        Structures reference the same element instances as ``self.elements``;
        element memory, inbox and lifecycle state stay with the element.
        """
        plan = getattr(self, "structure_plan", None)
        self.structures = {}
        self.structure_trace: list[dict[str, Any]] = []
        self._structure_section_reports: list[dict[str, Any]] = []
        self._structure_replay_saved_incremental: bool | None = None
        if plan is None or not plan.enabled:
            return {"structures": []}
        for structure_id, definition in plan.structures.items():
            missing = [eid for eid in definition.element_ids if eid not in self.elements]
            if missing:
                raise StructureConfigError(
                    f"Structure {structure_id!r} members were not materialized: {missing!r}"
                )
            self.structures[structure_id] = Structure(
                definition,
                elements={eid: self.elements[eid] for eid in definition.element_ids},
                snapshot_access=StructureSnapshotAccess(
                    structure_id=structure_id,
                    member_ids=definition.element_ids,
                    abm_getter=lambda: self.abm,
                    network_getter=lambda: self.network_obj,
                ),
                conditional_scheduler=plan.schedulers[structure_id],
            )
        return {"structures": list(self.structures), **plan.summary()}

    def _structure_trace_event(self, event: str, **fields: Any) -> None:
        """Append one engine-side structure event (always inside the turn)."""
        if not getattr(self, "structures", None):
            return
        context = current_execution_context()
        entry = {"event": event, "owner": context.structure_id if context else OUTSIDE_OWNER}
        if context is not None:
            entry["visit_key"] = context.visit.key
        entry.update(fields)
        self.structure_trace.append(entry)

    def _structure_owned_targets(self, element_ids: list[Any], *, owner: str | None = None) -> list[Any]:
        """Resolve a selector's targets against the current execution owner."""
        plan = getattr(self, "structure_plan", None)
        if plan is None or not plan.enabled:
            return list(element_ids)
        if owner is None:
            context = current_execution_context()
            owner = context.structure_id if context is not None else OUTSIDE_OWNER
        return [element_id for element_id in element_ids if plan.owner_of(element_id) == owner]

    def _structure_filter_conditional_requests(
        self, requests: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Drop runtime conditional requests that cross a structure boundary.

        A visit may trigger its own members and Outside elements; outer flows
        may trigger Outside elements only. Selector, broadcast or model-output
        resolution that reaches another structure is skipped, not executed.
        """
        plan = getattr(self, "structure_plan", None)
        if plan is None or not plan.enabled or not requests:
            return requests, []
        context = current_execution_context()
        owner = context.structure_id if context is not None else OUTSIDE_OWNER
        peers: set[str] = set()
        if context is not None:
            peers = {
                peer for peer in getattr(context.scheduler, "section_ids", context.scheduler._by_id)
                if peer != owner
            }
        kept: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        for request in requests:
            target_owner = plan.owner_of(request.get("element_id"))
            if target_owner in (owner, OUTSIDE_OWNER):
                kept.append(request)
                continue
            reason = (
                "peer_trigger_prohibited" if target_owner in peers
                else "structure_boundary_trigger_prohibited"
            )
            skipped.append({
                "flow_id": request.get("flow_id"),
                "stage_index": request.get("stage_index"),
                "element_id": request.get("element_id"),
                "parent_element_id": request.get("parent_element_id"),
                "reason": reason,
                "target_owner": target_owner,
            })
            self._structure_trace_event(
                "conditional_request_dropped", element_id=repr(request.get("element_id")),
                reason=reason, target_owner=target_owner,
            )
        return kept, skipped

    def _structure_delivery_policy(self, structure: Any, section_ids: tuple[str, ...],
                                   section_step_id: str) -> DeliveryPolicy:
        plan = self.structure_plan
        prohibited = frozenset(
            element_identity_key(element_id)
            for peer in section_ids if peer != structure.id
            for element_id in plan.members(peer)
        )
        return DeliveryPolicy(
            structure_id=structure.id,
            section_step_id=section_step_id,
            prohibited=prohibited,
            owner_of=plan.owner_of,
        )

    def _apply_structure_deferred_effects(self, scheduler: SectionScheduler) -> None:
        """Commit the section's buffered Reflection captures at the join.

        Lanes run concurrently and replies return in any order, but the
        Reflection collector numbers captures and publishes rows in the order
        it receives them. Applying each lane's captures here, lane by lane in
        section order, gives the same capture sequence, docking IDs and table
        order a serial run of the section would, whatever the reply timing.

        The raw capture file is written once for the whole drain, not once
        per capture: each write re-serializes the full capture history, so
        per-capture writes made the join cost grow with captures x file size.
        """
        batch_writes = getattr(
            getattr(self, "reflection_collector", None),
            "batch_incremental_writes",
            None,
        )
        batch = batch_writes() if batch_writes is not None else contextlib.nullcontext()
        with batch:
            for ctx in scheduler.contexts:
                # popleft() drops each callback (and the action result it
                # holds) as soon as it has run, instead of keeping the whole
                # lane's list alive until the drain ends.
                effects = ctx.deferred_effects
                try:
                    while effects:
                        effects.popleft()()
                finally:
                    effects.clear()
                    ctx.deferred_tokens.clear()

    def _set_structure_replay(self, replaying: bool) -> None:
        """While Continue replays a section, incremental Reflection writes are
        held back: the restored section re-applies effects already exported."""
        collector = getattr(self, "reflection_collector", None)
        if collector is None:
            return
        if replaying and self._structure_replay_saved_incremental is None:
            self._structure_replay_saved_incremental = bool(collector.write_incremental)
            collector.write_incremental = False
        elif not replaying and self._structure_replay_saved_incremental is not None:
            collector.write_incremental = self._structure_replay_saved_incremental
            self._structure_replay_saved_incremental = None

    def _step_structure_section(
        self,
        step: dict[str, Any],
        dp: int,
        tick: int,
        step_index: int | None = None,
    ) -> dict[str, Any]:
        """Run the named structures together until every participant joins.

        Each active participant runs its local plan in its own live execution
        context. Exactly one context holds the engine turn at a time; a
        context hands the turn back only while it waits for a provider reply.
        Membership and participants stay fixed for the visit.
        """
        plan = self.structure_plan
        step_id = str(step.get("step_id"))
        section_ids = tuple(step.get("structure_ids") or ())
        section_def = next(
            (section for section in plan.sections
             if section.step_id == step_id),
            None,
        )
        if section_def is None:
            raise StructureSectionFailure(
                f"structure_section {step_id!r} is not part of the validated plan",
                {"step_id": step_id},
            )
        section_index = int(step_index if step_index is not None else section_def.step_index)
        occurrence = plan.sections.index(section_def) + 1
        visits = {
            structure_id: VisitIdentity(
                decision_point=int(dp),
                tick=int(tick),
                section_step_id=step_id,
                section_step_index=section_index,
                section_occurrence=occurrence,
                structure_id=structure_id,
            )
            for structure_id in section_ids
        }
        section_key = next(iter(visits.values())).section_key
        participants = [
            structure_id for structure_id in section_ids
            if self.structures[structure_id].active
        ]
        structures_report: dict[str, Any] = {
            structure_id: {
                "status": "inactive",
                "visit": visits[structure_id].to_dict(),
                "local_steps": {},
            }
            for structure_id in section_ids
        }
        self._structure_trace_event(
            "section_enter", section_key=section_key, step_id=step_id,
            participants=list(participants),
        )
        self._progress_skip_section_structures(
            dp=dp, tick=tick, step_index=section_index, step_id=step_id,
            structure_ids=[sid for sid in section_ids if sid not in participants],
        )
        if not participants:
            self._structure_trace_event("section_exit", section_key=section_key, step_id=step_id)
            return {
                "ok": True,
                "section_key": section_key,
                "structure_ids": list(section_ids),
                "participants": [],
                "structures": structures_report,
                "failures": [],
                "tools_total": 0,
                "tools_allowed": 0,
                "tools_rejected": 0,
            }

        controller = getattr(self, "continuation", None)
        replay_turns: list[str] = []
        record_turn = None
        if controller is not None:
            controller.begin_structure_section(
                dp=dp, tick=tick, step_index=section_index, step_id=step_id,
                section_key=section_key,
            )
            replay_turns = controller.structure_turns(section_key)

            def record_turn(sequence: int, structure_id: str) -> None:
                controller.record_structure_turn(section_key, sequence, structure_id)

        for structure_id in participants:
            self.structures[structure_id].begin_visit(visits[structure_id])
        scheduler = SectionScheduler(
            section_key=section_key,
            participants=[(self.structures[sid], visits[sid]) for sid in participants],
            run_participant=self._run_structure_visit,
            # Every peer named in the section is protected, including one that
            # is inactive for this visit and therefore not scheduled.
            delivery_policy_for=lambda structure: self._structure_delivery_policy(
                structure, section_ids, step_id
            ),
            replay_turns=replay_turns,
            record_turn=record_turn,
            on_replay_change=self._set_structure_replay,
        )
        scheduler.section_ids = section_ids
        self._active_section_scheduler = scheduler
        interrupted = False
        section_failed = False
        try:
            results = scheduler.run()
        except StructureSectionFailure as exc:
            section_failed = True
            self._mark_section_failed(participants, scheduler, str(exc))
            raise
        except Exception as exc:
            section_failed = True
            self._mark_section_failed(participants, scheduler, str(exc))
            raise StructureSectionFailure(
                f"structure_section {step_id!r} did not reach its join: "
                f"{exc.__class__.__name__}: {exc}",
                {
                    "section_key": section_key,
                    "failed_structures": [
                        ctx.structure_id for ctx in scheduler.contexts if ctx.status == "failed"
                    ],
                },
            ) from exc
        except BaseException:
            interrupted = True
            for structure_id in participants:
                self.structures[structure_id].state["status"] = "paused"
            raise
        finally:
            self._active_section_scheduler = None
            if controller is not None:
                controller.end_structure_section()
            self._set_structure_replay(False)
            if not interrupted:
                if section_failed:
                    self._queue_generator_section_status(
                        scheduler, section_key=section_key, dp=dp, tick=tick, step_id=step_id)
                self._apply_structure_deferred_effects(scheduler)

        failures: list[dict[str, Any]] = []
        tools_allowed = 0
        tools_rejected = 0
        for structure_id in section_ids:
            if structure_id not in results:
                continue
            visit_report = results[structure_id]
            self.structures[structure_id].finish_visit()
            structures_report[structure_id] = {
                "status": "finished",
                "visit": visits[structure_id].to_dict(),
                "local_steps": visit_report["local_steps"],
            }
            failures.extend(visit_report["failures"])
            tools_allowed += visit_report["tools_allowed"]
            tools_rejected += visit_report["tools_rejected"]
        self._structure_trace_event("section_exit", section_key=section_key, step_id=step_id)
        section_report = {
            "ok": not failures,
            "section_key": section_key,
            "structure_ids": list(section_ids),
            "participants": list(participants),
            "structures": structures_report,
            "failures": failures,
            "error": "structure_section_failed" if failures else None,
            "tools_total": tools_allowed + tools_rejected,
            "tools_allowed": tools_allowed,
            "tools_rejected": tools_rejected,
        }
        self._structure_section_reports.append({
            "section_key": section_key,
            "participants": list(participants),
            "engine_turns": len(scheduler.turn_sequence),
            "max_running_engine_operations": scheduler.max_running_engine_operations,
            "completion_order": list(scheduler.completion_order),
        })
        return section_report

    def _mark_section_failed(self, participants: list[str], scheduler: Any, error: str) -> None:
        for ctx in scheduler.contexts:
            state = self.structures[ctx.structure_id].state
            if ctx.status == "failed":
                state.update(status="failed", error=str(ctx.exception or error))
            elif ctx.status != "finished":
                state.update(status="failed", error=f"section_aborted:{error}")

    def _run_structure_visit(self, context: Any) -> dict[str, Any]:
        """Run one structure's local plan for one visit (inside its lane)."""
        structure = context.structure
        visit = context.visit
        self._structure_trace_event("structure_enter", structure_id=structure.id)
        local_reports: dict[str, Any] = {}
        failures: list[dict[str, Any]] = []
        tools_allowed = 0
        tools_rejected = 0
        handlers = {
            "element_cycle": self._step_element_cycle,
            "abm_push": self._step_abm_push,
        }
        for local_index, local_step in enumerate(structure.plan["execution_plan"], start=1):
            local_step_id = str(local_step["step_id"])
            composed = dict(local_step)
            composed["step_id"] = f"{visit.section_step_id}/{structure.id}/{local_step_id}"
            structure.state.update(status="running", local_step_id=local_step_id)
            self._structure_trace_event(
                "local_step_start", structure_id=structure.id, local_step_id=local_step_id,
            )
            scope_token = _STRUCTURE_LOCAL_SCOPE.set(
                (f"visit:{visit.key}", f"local:{local_index}:{local_step_id}")
            )
            progress_token = _STRUCTURE_PROGRESS_SCOPE.set((str(structure.id), int(local_index)))
            try:
                result = handlers[local_step["type"]](
                    step=composed,
                    dp=visit.decision_point,
                    tick=visit.tick,
                    step_index=visit.section_step_index,
                )
            finally:
                _STRUCTURE_PROGRESS_SCOPE.reset(progress_token)
                _STRUCTURE_LOCAL_SCOPE.reset(scope_token)
            if not isinstance(result, dict):
                result = {"ok": True, "result": result, "failures": []}
            self._structure_trace_event(
                "local_step_complete", structure_id=structure.id, local_step_id=local_step_id,
                ok=result.get("ok", True) is not False,
            )
            local_reports[local_step_id] = result
            tools_allowed += int(result.get("tools_allowed", 0) or 0)
            tools_rejected += int(result.get("tools_rejected", 0) or 0)
            raw_failures = result.get("failures") or []
            if result.get("ok") is False and not raw_failures:
                raw_failures = [{"scope": "step", "error": str(result.get("error", "step_execution_failed"))}]
            step_failures = []
            for raw_failure in raw_failures:
                failure = dict(raw_failure) if isinstance(raw_failure, Mapping) else {"error": str(raw_failure)}
                failure.update(structure_id=structure.id, local_step_id=local_step_id,
                               local_step_type=local_step["type"])
                step_failures.append(failure)
            if step_failures:
                # No recovery policy exists for a failed element action, so the
                # failure stays unresolved: the structure stops here and the
                # section cannot join (inactive-element skips record none).
                failures.extend(step_failures)
                structure.state.update(status="failed", error=step_failures[0].get("error"))
                self._structure_trace_event(
                    "local_step_failed", structure_id=structure.id, local_step_id=local_step_id,
                    failures=step_failures,
                )
                raise StructureSectionFailure(
                    f"structure {structure.id!r} local step {local_step_id!r} failed: "
                    f"{step_failures[0].get('error')}",
                    {"structure_id": structure.id, "local_step_id": local_step_id,
                     "failures": step_failures, "local_steps": local_reports},
                )
        structure.state.update(status="completion_ready", local_step_id=None)
        self._structure_trace_event("structure_exit", structure_id=structure.id)
        return {
            "local_steps": local_reports,
            "failures": failures,
            "tools_allowed": tools_allowed,
            "tools_rejected": tools_rejected,
        }

    def structure_execution_diagnostics(self) -> dict[str, Any]:
        """Requested capacity, effective provider limits and observed peaks."""
        plan = getattr(self, "structure_plan", None)
        capacity = getattr(self, "structure_capacity", None)
        diagnostics: dict[str, Any] = {
            "enabled": bool(plan is not None and plan.enabled),
        }
        if capacity is not None:
            diagnostics.update(capacity.diagnostics())
        diagnostics["sections"] = list(getattr(self, "_structure_section_reports", []))
        diagnostics["max_running_engine_operations"] = max(
            [entry["max_running_engine_operations"] for entry in diagnostics["sections"]] or [0]
        )
        diagnostics["structures"] = {
            sid: structure.export_state()
            for sid, structure in (getattr(self, "structures", None) or {}).items()
        }
        return diagnostics

    def _step_abm_push(
        self,
        step: dict[str, Any],
        dp: int,
        tick: int,
        step_index: int | None = None,
    ) -> dict[str, Any]:
        """
        Summary:
            Push ABM snapshots to selected or default target elements using ABM
            access-level routing.

        Process Steps:
            1. Read and validate optional `element_ids`.
            2. Invoke ABM snapshot push with current temporal coordinates.
            3. Return pushed snapshot results.

        Args:
            step: Step dictionary containing optional `element_ids`.
            dp: Current decision point index.
            tick: Current tick index.

        Returns:
            Dictionary with ABM push results keyed by element id.

        Raises:
            TypeError: If provided `element_ids` is not a valid iterable.
            Propagates ABM errors raised by push operation.
        """
        # STEP 1 - ABM subsystem input normalization: validate optional target list.
        element_ids = step.get("element_ids")
        if element_ids is not None and (
            not isinstance(element_ids, Iterable) or isinstance(element_ids, (str, bytes, dict))
        ):
            raise TypeError("abm_push element_ids must be an iterable when provided")

        # STEP 2 - ABM subsystem: push snapshots at current DP/tick. With
        # structures, a local push goes through the structure's snapshot
        # access (members only, existing access levels) and an outer push
        # without explicit targets reaches Outside elements only.
        structure_context = current_execution_context()
        structure_plan = getattr(self, "structure_plan", None)
        if structure_context is not None:
            pushed = structure_context.structure.snapshot_access.push_abm_snapshots(
                element_ids, decision_point=dp, tick=tick,
            )
            self._structure_trace_event(
                "snapshot_push", step_id=str(step.get("step_id")),
                element_ids=sorted(map(repr, pushed)),
            )
        elif structure_plan is not None and structure_plan.enabled and element_ids is None:
            pushed = self.abm.push_ABM_snapshots_to_elements(
                element_ids=self._structure_owned_targets(
                    list(self.abm.access_level.keys()), owner=OUTSIDE_OWNER
                ),
                decision_point=dp,
                tick=tick,
            )
        else:
            pushed = self.abm.push_ABM_snapshots_to_elements(
                element_ids=element_ids,
                decision_point=dp,
                tick=tick,
            )

        # STEP 3 - Report aggregation subsystem: return push results.
        failures = self._push_execution_failures(
            pushed,
            scope="abm_push",
        )
        return {
            "ok": not failures,
            "pushed": pushed,
            "failures": failures,
            "error": "abm_push_failed" if failures else None,
        }

    def _step_plugin(
        self,
        step: dict[str, Any],
        dp: int,
        tick: int,
        step_index: int | None = None,
    ) -> dict[str, Any]:
        """
        Summary:
            Execute one plugin step by resolving plugin id, invoking plugin
            implementation, and tracking plugin usage.

        Process Steps:
            1. Validate and normalize `plugin_id`.
            2. Resolve registered plugin object and executable endpoint.
            3. Invoke plugin with preferred named-argument signature.
            4. Fallback to positional invocation for compatibility.
            5. Track plugin usage and normalize return payload shape.

        Args:
            step: Plugin step dictionary.
            dp: Current decision point index.
            tick: Current tick index.

        Returns:
            Plugin result dictionary or wrapped non-dict result payload.

        Raises:
            ValueError: If plugin id is missing, not registered, or missing execute.
            Propagates plugin runtime exceptions not covered by signature fallback.
        """
        # STEP 1 - Plugin subsystem: validate plugin identifier.
        plugin_id = step.get("plugin_id")
        if plugin_id is None:
            raise ValueError("plugin step requires plugin_id")
        plugin_id = str(plugin_id)

        # STEP 2 - Plugin subsystem: resolve plugin object and execute endpoint.
        plugin_obj = self._plugins.get(plugin_id)
        if plugin_obj is None:
            raise ValueError(f"plugin_not_registered:{plugin_id}")

        execute_fn = getattr(plugin_obj, "execute", None)
        if not callable(execute_fn):
            raise ValueError(f"plugin_missing_execute:{plugin_id}")

        # STEP 3 - Plugin subsystem: run plugin with named args, fallback to positional.
        try:
            result = execute_fn(step=step, dp=dp, tick=tick, processor=self)
        except TypeError:
            result = execute_fn(step, dp, tick, self)

        # STEP 4 - Plugin subsystem/report subsystem: track usage and normalize output.
        self._plugins_used.add(plugin_id)
        if isinstance(result, dict):
            return result
        return {"plugin_id": plugin_id, "result": result}

    def _inject_element_registry(self) -> dict[str, Any]:
        """
        Summary:
            Inject processor-owned element registry into each element so docking
            procedures can resolve receivers by id during runtime.

        Process Steps:
            1. Iterate all known runtime elements.
            2. Set `latest_elements_from_ABM` attribute on each element.
            3. Return injection summary.

        Args:
            None.

        Returns:
            Dictionary confirming injection and element count.

        Raises:
            None explicitly.
        """
        # STEP 1 - Element runtime subsystem: propagate registry to all elements.
        for element_obj in self.elements.values():
            setattr(element_obj, "latest_elements_from_ABM", self.elements)

        # STEP 2 - Report aggregation subsystem: return registry injection summary.
        return {"injected": True, "element_count": len(self.elements)}

    @staticmethod
    def _progress_work_unit_id(
        *,
        tick: int,
        step_index: int,
        element_id: Any,
    ) -> str:
        """Build one compact typed identity for a top-level DP work unit."""
        element_identity = _element_identity_key(element_id)
        try:
            encoded_identity = json.dumps(
                [element_identity[0], _to_jsonable(element_identity[1])],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError):
            encoded_identity = repr(element_identity)
        digest = hashlib.sha256(encoded_identity.encode("utf-8")).hexdigest()[:20]
        return f"tick-{int(tick)}:step-{int(step_index)}:{digest}"

    def _progress_structure_work_unit_id(
        self,
        *,
        tick: int,
        step_index: int,
        structure_id: str,
        local_index: int,
        element_id: Any,
    ) -> str:
        """Identity for one element of one structure-local cycle in a section.

        Every structure in a section shares the section's top-level step
        index, so the structure id and local step position are part of the
        identity (the digest covers the raw structure id; the readable token
        is display only).
        """
        element_identity = _element_identity_key(element_id)
        try:
            encoded_identity = json.dumps(
                [str(structure_id), element_identity[0], _to_jsonable(element_identity[1])],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError):
            encoded_identity = repr((str(structure_id), element_identity))
        digest = hashlib.sha256(encoded_identity.encode("utf-8")).hexdigest()[:20]
        token = re.sub(r"[^A-Za-z0-9_.-]", "_", str(structure_id))[:32] or "structure"
        return (
            f"tick-{int(tick)}:step-{int(step_index)}:{token}:"
            f"local-{int(local_index)}:{digest}"
        )

    def _progress_runnable_cycle_targets(
        self, step: Mapping[str, Any], *, owner: str,
    ) -> list[Any]:
        """Elements a cycle step will run, judged at DP start."""
        action = str(step.get("action", "dock_and_send"))
        explicit_ids = step.get("element_ids")
        if explicit_ids is None:
            target_ids = self._structure_owned_targets(
                self._build_active_elements(element_type=step.get("element_type")),
                owner=owner,
            )
        else:
            target_ids = list(explicit_ids)
        runnable: list[Any] = []
        for element_id in target_ids:
            element_obj = self.elements.get(element_id)
            if element_obj is None:
                continue
            if not bool(getattr(element_obj, "element_active", False)):
                continue
            if not callable(getattr(element_obj, action, None)):
                continue
            runnable.append(element_id)
        return runnable

    def _build_decision_point_progress_roster(self, dp: int) -> dict[str, int]:
        """Freeze authoritative roster counts and direct runnable DP work."""
        agents_total = 0
        active_agents = 0
        active_generators = 0
        for element_obj in self.elements.values():
            element_type = str(
                getattr(element_obj, "element_type", "") or ""
            ).strip().casefold()
            is_active = bool(getattr(element_obj, "element_active", False))
            if element_type == "agent":
                agents_total += 1
                active_agents += int(is_active)
            elif element_type == "generator":
                active_generators += int(is_active)

        cycles: dict[tuple[int, int], dict[tuple[str, Any], tuple[Any, str]]] = {}
        for tick in range(1, self.ticks_per_decision_point + 1):
            for step_index, step in enumerate(self.execution_plan, start=1):
                if (
                    not isinstance(step, Mapping)
                    or step.get("type") != "element_cycle"
                ):
                    continue
                action = str(step.get("action", "dock_and_send"))
                explicit_ids = step.get("element_ids")
                if explicit_ids is None:
                    target_ids = self._structure_owned_targets(
                        self._build_active_elements(
                            element_type=step.get("element_type")
                        ),
                        owner=OUTSIDE_OWNER,
                    )
                else:
                    target_ids = list(explicit_ids)

                cycle_units: dict[tuple[str, Any], tuple[Any, str]] = {}
                for element_id in target_ids:
                    element_obj = self.elements.get(element_id)
                    if element_obj is None:
                        continue
                    if not bool(getattr(element_obj, "element_active", False)):
                        continue
                    if not callable(getattr(element_obj, action, None)):
                        continue
                    identity = _element_identity_key(element_id)
                    cycle_units[identity] = (
                        element_id,
                        self._progress_work_unit_id(
                            tick=tick,
                            step_index=step_index,
                            element_id=element_id,
                        ),
                    )
                cycles[(tick, step_index)] = cycle_units

        # Structure sections: each participant active at DP start runs its
        # local element cycles once per visit, keyed per structure and local
        # step because all structures share the section's step index.
        structure_cycles: dict[
            tuple[int, int, str, int], dict[tuple[str, Any], tuple[Any, str]]
        ] = {}
        structures = getattr(self, "structures", None) or {}
        for tick in range(1, self.ticks_per_decision_point + 1):
            for step_index, step in enumerate(self.execution_plan, start=1):
                if (
                    not isinstance(step, Mapping)
                    or step.get("type") != "structure_section"
                ):
                    continue
                for structure_id in step.get("structure_ids") or ():
                    structure = structures.get(structure_id)
                    if structure is None or not structure.active:
                        continue
                    local_plan = (structure.plan or {}).get("execution_plan") or []
                    for local_index, local_step in enumerate(local_plan, start=1):
                        if (
                            not isinstance(local_step, Mapping)
                            or local_step.get("type") != "element_cycle"
                        ):
                            continue
                        local_units: dict[tuple[str, Any], tuple[Any, str]] = {}
                        for element_id in self._progress_runnable_cycle_targets(
                            local_step, owner=str(structure_id),
                        ):
                            local_units[_element_identity_key(element_id)] = (
                                element_id,
                                self._progress_structure_work_unit_id(
                                    tick=tick,
                                    step_index=step_index,
                                    structure_id=str(structure_id),
                                    local_index=local_index,
                                    element_id=element_id,
                                ),
                            )
                        structure_cycles[
                            (tick, step_index, str(structure_id), local_index)
                        ] = local_units

        self._progress_dp_work_units = {
            "decision_point": int(dp),
            "cycles": cycles,
            "excluded_keys": [],
        }
        if structure_cycles:
            # Only present for plans with sections, so flat checkpoints and
            # rosters stay exactly as before.
            self._progress_dp_work_units["structure_cycles"] = structure_cycles
        return {
            "active_agents": active_agents,
            "agents_total": agents_total,
            "active_generators": active_generators,
            "work_total": (
                sum(len(units) for units in cycles.values())
                + sum(len(units) for units in structure_cycles.values())
            ),
        }

    def _progress_restore_fields(self) -> dict[str, Any]:
        """Keep every terminal field below the logger's 300-character limit."""
        fields = {}
        for name, keys in (
            ("completed_keys", self._progress_completed_keys),
            ("excluded_keys", self._progress_dp_work_units.get("excluded_keys", [])),
        ):
            encoded = json.dumps(sorted(keys), separators=(",", ":"))
            chunks = [encoded[i:i + 240] for i in range(0, len(encoded), 240)]
            fields[name + "_parts"] = len(chunks)
            fields.update({f"{name}_{i}": chunk for i, chunk in enumerate(chunks)})
        return fields

    def _committed_progress_keys(self, dp: int) -> set[str]:
        """Translate durable work identities into this DP's frozen UI keys."""
        controller = getattr(self, "continuation", None)
        if controller is None:
            return set()
        by_committed_id = {}
        for (tick, step_index), cycle in self._progress_dp_work_units["cycles"].items():
            for element_id, ui_key in cycle.values():
                element_type = str(getattr(self.elements.get(element_id), "element_type", "") or "").strip().lower() or "element"
                durable_id = controller.work_unit_id(dp, tick, step_index, element_type, element_id)
                by_committed_id[durable_id] = ui_key
        completed = {
            by_committed_id[row["work_unit_id"]]
            for row in controller.store.committed_work_units(dp)
            if row["work_unit_id"] in by_committed_id
        }
        # Structure-local work units are never committed one by one: a section
        # commits as one outer step, and a section interrupted before its join
        # replays from its entry boundary. So a structure unit is complete
        # exactly when the restored cursor has passed its section.
        excluded = set(self._progress_dp_work_units.get("excluded_keys", []))
        for (tick, step_index, _sid, _local), cycle in (
            self._progress_dp_work_units.get("structure_cycles") or {}
        ).items():
            if not controller.top_level_step_passed(dp, tick, step_index):
                continue
            completed.update(
                ui_key for _element_id, ui_key in cycle.values()
                if ui_key not in excluded
            )
        return completed

    def _record_progress_exclusion(self, work_unit_id: str) -> None:
        if work_unit_id in getattr(self, "_progress_completed_keys", set()):
            return
        metadata = getattr(self, "_progress_dp_work_units", {})
        excluded = metadata.setdefault("excluded_keys", [])
        if work_unit_id not in excluded:
            excluded.append(work_unit_id)

    def _progress_cycle_work_units(
        self,
        *,
        dp: int,
        tick: int,
        step_index: int | None,
    ) -> dict[tuple[str, Any], tuple[Any, str]]:
        state = getattr(self, "_progress_dp_work_units", {})
        if not isinstance(state, Mapping) or state.get("decision_point") != int(dp):
            return {}
        structure_scope = _STRUCTURE_PROGRESS_SCOPE.get()
        if structure_scope is not None and current_execution_context() is not None:
            structure_cycles = state.get("structure_cycles")
            if not isinstance(structure_cycles, Mapping):
                return {}
            structure_id, local_index = structure_scope
            cycle = structure_cycles.get(
                (int(tick), int(step_index or 0), str(structure_id), int(local_index)), {}
            )
            return dict(cycle) if isinstance(cycle, Mapping) else {}
        cycles = state.get("cycles")
        if not isinstance(cycles, Mapping):
            return {}
        cycle = cycles.get((int(tick), int(step_index or 0)), {})
        return dict(cycle) if isinstance(cycle, Mapping) else {}

    def _progress_skip_section_structures(
        self,
        *,
        dp: int,
        tick: int,
        step_index: int,
        step_id: str,
        structure_ids: Iterable[str],
    ) -> None:
        """Exclude roster units of structures that will not run this visit."""
        state = getattr(self, "_progress_dp_work_units", {})
        if not isinstance(state, Mapping) or state.get("decision_point") != int(dp):
            return
        structure_cycles = state.get("structure_cycles")
        if not isinstance(structure_cycles, Mapping):
            return
        skipped = {str(structure_id) for structure_id in structure_ids}
        if not skipped:
            return
        for (unit_tick, unit_step, structure_id, _local), cycle in structure_cycles.items():
            if (
                unit_tick != int(tick)
                or unit_step != int(step_index)
                or structure_id not in skipped
            ):
                continue
            for element_id, work_unit_id in cycle.values():
                self._record_progress_exclusion(work_unit_id)
                self._trace_terminal(
                    "element_skipped",
                    dp=dp,
                    tick=tick,
                    step_id=f"{step_id}/{structure_id}",
                    step_index=step_index,
                    structure_id=structure_id,
                    element_id=element_id,
                    work_unit_id=work_unit_id,
                    reason="structure_inactive",
                )

    def _build_active_elements(self, element_type: Any = None) -> list[Any]:
        """
        Summary:
            Build deterministic list of active element ids, optionally filtered
            by normalized element type.

        Process Steps:
            1. Normalize optional element-type filter value.
            2. Iterate element ids in stable sorted order.
            3. Filter inactive elements and mismatched types.
            4. Return deterministic active id list.

        Args:
            element_type: Optional type filter (Agent/Generator variants accepted).

        Returns:
            Sorted list of active element ids passing optional type filter.

        Raises:
            None explicitly.
        """
        # STEP 1 - Config normalization subsystem: normalize optional element type filter.
        normalized_type = None
        if element_type is not None:
            normalized_type = str(element_type).strip().lower()
            if normalized_type.endswith("s"):
                normalized_type = normalized_type[:-1]

        # STEP 2 - Element runtime subsystem: iterate deterministic ids and filter actives.
        out: list[Any] = []
        for element_id in sorted(self.elements.keys(), key=lambda x: str(x)):
            element_obj = self.elements[element_id]
            if not bool(getattr(element_obj, "element_active", False)):
                continue

            # STEP 3 - Element runtime subsystem: apply optional element-type filter.
            if normalized_type is not None:
                obj_type = str(getattr(element_obj, "element_type", "")).strip().lower()
                if obj_type != normalized_type:
                    continue

            out.append(element_id)

        # STEP 4 - Report aggregation subsystem: return deterministic active list.
        return out

    def _apply_dp_hooks(self, dp: int) -> dict[str, Any]:
        """
        Summary:
            Execute the full DP setup phase before tick execution begins.

            This method handles all subsystem state updates at the start of
            each decision point (tick=0):
            1. ABM: apply DP color maps, rebuild snapshots, push to elements.
            2. Network: rebuild and push network snapshots to elements.

            This publishes ABM changes with the previous lifecycle state.
            The DP-boundary lifecycle pass then establishes eligibility and
            refreshes changed visibility before any tick/planner execution.

        Process Steps:
            1. Check for DP color map from step-0 plan dp_colors for this DP (DP >= 2).
            2. Resolve user-defined hook payload by string/int decision-point key.
            3. Merge DP color commands and user hook commands into a single ABM command set.
            4. Push existing ABM snapshots when no commands are present (elements
               still need fresh context at DP start).
            5. Execute ABM progression with merged commands at `(dp, tick=0)`.
            6. Push fresh ABM snapshots to elements based on access levels.
            7. Build and push network snapshots to elements based on access levels.
            8. Optionally redact snapshot-heavy fields by report config.
            9. Return hook application status, result, push, and network payloads.

        Args:
            dp: Current decision point index.

        Returns:
            Dictionary containing `hook_applied` flag, hook result, push result,
            and network result.

        Raises:
            TypeError: If hook `abm_commands` is not a dictionary.
            Propagates ABM/Network errors raised by subsystem calls.
        """
        # STEP 1 - DP color subsystem: build color commands from step-0 dp_colors for this DP.
        dp_colors = getattr(self, "_dp_colors", {})
        dp_color_map = dp_colors.get(dp, {})
        dp_color_commands: list[dict[str, Any]] = []
        if dp_color_map and dp >= 2:
            dp_color_commands = [
                {"type": "subgrid", "index": int(sg_id), "color": str(color)}
                for sg_id, color in dp_color_map.items()
            ]

        # STEP 2 - Hook subsystem: resolve user-defined hook by string/int key variants.
        hook = self.decision_point_hooks.get(str(dp), self.decision_point_hooks.get(dp))
        has_user_hook = isinstance(hook, dict)

        # STEP 3 - Config normalization subsystem: normalize and merge ABM commands.
        abm_commands: dict[str, Any] = {}
        if has_user_hook:
            abm_commands = hook.get("abm_commands", {})
            if abm_commands is None:
                abm_commands = {}
            if not isinstance(abm_commands, dict):
                raise TypeError(f"decision_point_hooks[{dp}].abm_commands must be a dictionary")
            abm_commands = dict(abm_commands)

        # STEP 4 - Merge subsystem: combine DP color commands with user hook color commands.
        if dp_color_commands:
            existing_colors = abm_commands.get("colors", [])
            if existing_colors is None:
                existing_colors = []
            if not isinstance(existing_colors, list):
                existing_colors = []
            abm_commands["colors"] = dp_color_commands + existing_colors

        abm_commands, blocked_state_commands = self._strip_lifecycle_managed_state_commands(abm_commands)

        lifecycle_changes: list[dict[str, Any]] = []

        # STEP 5 - No ABM commands: still push existing snapshots so elements
        #          have fresh ABM context at the start of every DP.
        if not abm_commands:
            push_result = self.abm.push_ABM_snapshots_to_elements(
                decision_point=dp,
                tick=0,
            )
            # STEP 5.1 - Network subsystem: build and push network snapshots.
            network_result = self.network_obj.update_network_snapshot()
            return {
                "hook_applied": False,
                "hook_result": {
                    "lifecycle_changes": lifecycle_changes,
                    "blocked_lifecycle_state_commands": blocked_state_commands,
                },
                "push_result": push_result,
                "network_result": network_result,
            }

        # STEP 6 - ABM subsystem: apply merged commands before normal tick loop.
        hook_result = self.abm.progress_ABM(
            commands=abm_commands,
            decision_point=dp,
            tick=0,
        )
        lifecycle_changes = self._mirror_lifecycle_from_abm_state_commands(
            commands=abm_commands,
            dp=dp,
            tick=0,
            step_id=f"dp_hook_{dp}",
        )

        # STEP 7 - ABM subsystem: push fresh snapshots to elements before tick loop.
        push_result = self.abm.push_ABM_snapshots_to_elements(
            decision_point=dp,
            tick=0,
        )

        # STEP 8 - Network subsystem: build and push network snapshots.
        network_result = self.network_obj.update_network_snapshot()

        # STEP 9 - Report aggregation subsystem: redact snapshots when disabled.
        if not bool(self.report_config.get("include_abm_snapshots", True)):
            hook_result = dict(hook_result)
            hook_result["full_snapshot"] = None
            hook_result["subgrid_snapshots"] = {}

        # STEP 10 - Hook subsystem/report subsystem: return hook result envelope.
        return {
            "hook_applied": True,
            "hook_result": {
                **hook_result,
                "lifecycle_changes": lifecycle_changes,
                "blocked_lifecycle_state_commands": blocked_state_commands,
            },
            "push_result": push_result,
            "network_result": network_result,
        }

    def register_plugin(self, plugin_id: str, plugin_obj: Any) -> None:
        """
        Summary:
            Register a plugin object under a stable plugin id for future plugin
            step execution.

        Process Steps:
            1. Validate plugin identifier presence.
            2. Store plugin object in processor plugin registry.

        Args:
            plugin_id: Unique plugin identifier string.
            plugin_obj: Plugin object exposing `execute(...)`.

        Returns:
            None.

        Raises:
            ValueError: If `plugin_id` is missing.
        """
        # STEP 1 - Plugin subsystem: require non-null plugin identifier.
        if plugin_id is None:
            raise ValueError("plugin_id is required")

        # STEP 2 - Plugin subsystem: upsert plugin into registry.
        self._plugins[str(plugin_id)] = plugin_obj

    def _record_error(
        self,
        stage: str,
        dp: int | None,
        tick: int | None,
        step_id: str,
        error: str,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """
        Summary:
            Build and append a normalized structured error payload to the
            processor's run-local error list.

        Process Steps:
            1. Build normalized base error payload.
            2. Merge optional detail block when provided.
            3. Append payload to internal error list.

        Args:
            stage: High-level stage label where error occurred.
            dp: Decision point index or None.
            tick: Tick index or None.
            step_id: Execution step identifier.
            error: Error message/category string.
            detail: Optional extra diagnostic payload.

        Returns:
            None.

        Raises:
            None explicitly.
        """
        # STEP 1 - Report aggregation subsystem: build base normalized error payload.
        payload = {
            "stage": stage,
            "dp": dp,
            "tick": tick,
            "step_id": step_id,
            "error": error,
        }

        # STEP 2 - Report aggregation subsystem: merge optional diagnostic detail block.
        if isinstance(detail, dict):
            payload["detail"] = detail

        # STEP 3 - Lifecycle/report subsystem: append error payload to run-local log.
        self._errors.append(payload)

    def _continuation_enter_work_unit(
        self,
        *,
        dp: int,
        tick: int,
        step_index: int | None,
        step_id: str,
        element_type: str,
        element_id: Any,
        ordinal: int,
        ancestry: tuple[str, ...] = (),
        commit_on_exit: bool = True,
    ) -> Any:
        """Open one continuation work unit; None when continuation is off."""
        controller = getattr(self, "continuation", None)
        if controller is None:
            return None
        if not ancestry and current_execution_context() is not None:
            # Local step identity: visit + local step position keep two
            # local occurrences of one element distinct and durable.
            ancestry = _STRUCTURE_LOCAL_SCOPE.get() or ()
        return controller.enter_work_unit(
            dp=int(dp),
            tick=int(tick),
            step_index=int(step_index or 0),
            step_id=str(step_id),
            element_type=element_type,
            element_id=element_id,
            ordinal=int(ordinal),
            ancestry=tuple(ancestry),
            commit_on_exit=commit_on_exit,
        )

    def _continuation_exit_work_unit(self, token: Any) -> None:
        if token is None:
            return
        controller = getattr(self, "continuation", None)
        if controller is not None:
            controller.exit_work_unit(token)

    def _continuation_record_element_result(
        self,
        token: Any,
        *,
        result: Any,
        failures: list,
        tools_allowed: int,
        tools_rejected: int,
    ) -> None:
        if token is None:
            return
        controller = getattr(self, "continuation", None)
        if controller is not None:
            controller.record_element_result(
                dp=int(token["dp"]),
                tick=int(token["tick"]),
                step_index=int(token["step_index"]),
                element_id=token["element_id"],
                result=result,
                failures=list(failures),
                tools_allowed=int(tools_allowed),
                tools_rejected=int(tools_rejected),
                ordinal=int(token["ordinal"]),
            )

    def _cycle_rejection_summary(
        self,
        element_results: dict[Any, Any],
        *,
        tools_allowed: int,
        tools_rejected: int,
        element_total: int,
    ) -> dict[str, Any]:
        """
        Summary:
            Classify failed element outcomes into a terminal-only rejection
            summary (counts + aggregated ``rejection_reasons``). Reads results
            without mutating them; never persisted into the run report.

        Args:
            element_results: Per-element result dicts from the cycle.
            tools_allowed: Docking tools allowed across the cycle.
            tools_rejected: Docking tools rejected across the cycle.
            element_total: Number of elements targeted this cycle.

        Returns:
            Field dict suitable for the ``cycle_complete`` terminal log line.
        """
        failure_reasons: dict[str, int] = {}
        elements_failed = 0
        for _result in element_results.values():
            if not (isinstance(_result, dict) and _result.get("ok") is False):
                continue
            _err = str(_result.get("error", "element_execution_failed"))
            # Pure control-flow skips are not failures; reflected elsewhere.
            if _err in ("element_inactive", "element_not_found") or _err.startswith("missing_action"):
                continue
            elements_failed += 1
            _cat, _stg, _rsn = classify_rejection(_err)
            failure_reasons[_rsn] = failure_reasons.get(_rsn, 0) + 1
        rejection_reasons = " ".join(
            f"{reason}:{count}" for reason, count in sorted(failure_reasons.items())
        )
        return {
            "executed": element_total,
            "tools_total": tools_allowed + tools_rejected,
            "allowed": tools_allowed,
            "rejected": tools_rejected + elements_failed,
            "elements_failed": elements_failed,
            "rejection_reasons": rejection_reasons,
        }






 
