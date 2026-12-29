"""Isolated Plotly component for multi-layer topology editing.

This module is intentionally not wired into ``interface_v0.0004_1.py`` yet.
It keeps the same topology/data shapes used by the main interface so the
component can be imported as a plugin once the 3D workflow is finalized.

Run tests:
    ./.venv/bin/python interface_designs/cross_layer_plotly_editor_mock.py --self-test

Run app:
    ./.venv/bin/streamlit run interface_designs/cross_layer_plotly_editor_mock.py --server.headless true --server.port 8514
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar, Token
import json
import logging
import math
import re
import sys
from threading import RLock
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol
import weakref

import plotly.graph_objects as go
import plotly.offline as plotly_offline

from simulation_engine.sub_agents.decomposition_settings import normalize_decomposition_settings
from simulation_engine.sub_agents.generator_settings import (
    DEFAULT_GENERATOR_MAX_TOOL_TASKS,
    validate_generator_task_limit,
)
from simulation_engine.sub_agents.agent_prompt_design import (
    LEGACY_AGENT_PROMPT_FIELDS,
)


logger = logging.getLogger(__name__)


NODE_AGENT = "agent"
NODE_GENERATOR = "generator"
NODE_CLUSTER = "cluster"

EDGE_WITHIN_LAYER = "within_layer"
EDGE_CLUSTER_MEMBERSHIP = "cluster_membership"
EDGE_CROSS_LAYER = "cross_layer"

ABM_SNAPSHOT_ACCESS_VALUES = ("personal", "personal_adjacent", "none", "full")
GENERATOR_ABM_ACCESS_VALUES = ("none", "local", "all")
AGENT_MEMORY_TOKEN_LIMIT_DEFAULT = 65000
DEFAULT_PUSH_INACTIVE_SNAPSHOTS = True
DEFAULT_LAYER_Z_SPACING = 2.25
DEFAULT_PLANE_SIZE = 5.0
DEFAULT_CLUSTER_AGENT_COUNT = 5
CLUSTER_AGENT_MIN = 1
CLUSTER_AGENT_MAX = 30
CLUSTER_RADIUS_OPTIONS = [0.75, 1.15, 1.55, 2.0]
DEFAULT_CLUSTER_RADIUS = 1.15
MIN_CLUSTER_MEMBER_SPACING = 0.45
CLUSTER_RING_GAP = 0.65
CLUSTER_FOOTPRINT_MARGIN = 0.60
STANDALONE_FOOTPRINT_RADIUS = 0.28
DENSE_LAYER_NODE_THRESHOLD = 40
DENSE_LAYER_EDGE_THRESHOLD = 120
ELEMENT_SETTINGS_PANEL_HEIGHT = 620
TOOLBOX_ELEMENTS_CONTAINER_HEIGHT = 660

CLUSTER_PROMPT_DRAFT_KEY = "_cluster_prompt_editor_draft"
TOPOLOGY_VIEW_UIREVISION = "topology_view"
PLOTLY_COMPONENT_HEIGHT = 780
_PLOTLY_JS_CACHE: str | None = None

PAGE_TITLE = "3D Topology Editor"
APP_TITLE = "3D Topology Editor"
RESET_BUTTON_LABEL = "Reset editor state"


@dataclass(frozen=True)
class TopologyActionHooks:
    """Atomic action boundary supplied by an embedding topology interface."""

    begin: Callable[[], None]
    commit: Callable[[], bool]
    rollback: Callable[[], None]


class TopologyActionCover(Protocol):
    """Loading-cover boundary supplied by an embedding topology interface.

    ``show`` paints the shared workspace cover before the action's rollback
    snapshot or first mutation; ``finish`` either keeps it for the committed
    rebuild (``carry``) or clears it over a failed, stale or no-change
    outcome. A cover is shown only by the heavy Tier 1 actions; staging
    inputs and single-node additions never call it.
    """

    def show(self) -> None: ...

    def finish(self, carry: bool) -> None: ...


_WIDGET_KEY_SUFFIXES = {
    "STATE_KEY": "state",
    "NOTICE_KEY": "notice",
    "SELECTED_ELEMENT_KEY": "selected_element",
    "LAST_SELECTION_KEY": "last_selection",
    "VISIBLE_LAYERS_WIDGET_KEY": "visible_layers_widget",
    "ADD_LAYER_TARGET_KEY": "add_layer_target",
    "EDGE_SOURCE_KEY": "edge_source",
    "EDGE_TARGET_KEY": "edge_target",
    "EDGE_SOURCES_KEY": "edge_sources",
    "EDGE_TARGETS_KEY": "edge_targets",
    "REMOVE_EDGES_KEY": "remove_edges",
    "SWAP_LAYER_A_KEY": "swap_layer_a",
    "SWAP_LAYER_B_KEY": "swap_layer_b",
    "REMOVE_LAYER_KEY": "remove_layer",
    "LAYER_ACTION_LAYERS_KEY": "layer_action_layers",
    "REMOVE_ELEMENT_KEY": "remove_element",
    "REMOVE_ELEMENTS_KEY": "remove_elements",
    "CLUSTER_AGENT_COUNT_KEY": "cluster_agent_count",
    "CLUSTER_RADIUS_KEY": "cluster_radius",
    "HIDE_CLUSTERS_KEY": "hide_clusters",
    "CHART_KEY": "chart",
    "PENDING_VISIBLE_LAYERS_KEY": "pending_visible_layers",
    "PENDING_SELECTED_ELEMENT_KEY": "pending_selected_element",
    "PENDING_HIDE_CLUSTERS_KEY": "pending_hide_clusters",
}


_KEY_PREFIX = ContextVar("topology_widget_prefix", default="topology_plotly_editor")


def _widget_key(suffix: str) -> str:
    return f"{_KEY_PREFIX.get()}_{suffix}"


def __getattr__(name: str) -> str:
    # External editor integrations also read these keys inside render callbacks.
    if name in _WIDGET_KEY_SUFFIXES:
        return _widget_key(_WIDGET_KEY_SUFFIXES[name])
    raise AttributeError(name)


def _apply_widget_key_prefix(key_prefix: str) -> Token:
    return _KEY_PREFIX.set(str(key_prefix or "").strip() or "topology_plotly_editor")


def _restore_widget_keys(previous: Token) -> None:
    _KEY_PREFIX.reset(previous)


@dataclass(frozen=True)
class _ActionBindings:
    hooks: TopologyActionHooks | None = None
    before_rerun: Callable[[], None] | None = None
    cover: TopologyActionCover | None = None


_ACTIONS = ContextVar("topology_action_bindings", default=_ActionBindings())


@contextmanager
def _toolbox_scope(key_prefix, action_hooks, before_rerun, action_cover=None):
    # A different Streamlit session can render while this one yields its cover.
    keys = _apply_widget_key_prefix(key_prefix)
    actions = _ACTIONS.set(_ActionBindings(action_hooks, before_rerun, action_cover))
    try:
        yield
    finally:
        _ACTIONS.reset(actions)
        _restore_widget_keys(keys)


def touch_topology(state: "TopologyEditorState") -> None:
    _invalidate_visibility_snapshot(state)
    state.render_revision = int(getattr(state, "render_revision", 0) or 0) + 1


class TopologyValidationError(ValueError):
    """Raised when a requested topology edit is invalid."""


@dataclass
class StreamlitFlowNode:
    id: str
    hidden: bool = False
    pos: tuple[float, float] = (0.0, 0.0)
    data: dict[str, Any] = field(default_factory=dict)
    selected: bool = False
    dragging: bool = False
    draggable: bool = True
    selectable: bool = True
    connectable: bool = True
    resizing: bool = True
    deletable: bool = True

    def asdict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["pos"] = [float(self.pos[0]), float(self.pos[1])]
        return payload


@dataclass
class StreamlitFlowEdge:
    id: str
    source: str
    target: str
    animated: bool = True
    deletable: bool = True
    data: dict[str, Any] = field(default_factory=dict)

    def asdict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class layer_container:
    layer_id: int
    nodes: list[StreamlitFlowNode] = field(default_factory=list)
    edges: list[StreamlitFlowEdge] = field(default_factory=list)
    node_form: dict[str, dict[str, Any]] = field(default_factory=dict)
    cluster_membership: dict[str, set[str]] = field(default_factory=dict)
    cluster_form: dict[str, dict[str, Any]] = field(default_factory=dict)
    layer_kind: str = "manual"
    layer_key: str = ""
    layer_label: str = ""
    edge_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    layer_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class CrossLayerDefinition:
    """Identity and presentation state for one synthetic cross-layer."""

    layer_id: int
    layer_key: str
    bottom_layer_key: str
    top_layer_key: str
    layer_label: str = ""
    layer_meta: dict[str, Any] = field(default_factory=dict)
    participant_positions: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class ClusterLayout:
    """Deterministic member positions and footprint for one cluster."""

    positions: tuple[tuple[float, float], ...]
    ring_radii: tuple[float, ...]
    outer_radius: float


@dataclass(frozen=True)
class LayoutFootprint:
    """One occupied circular footprint in a source-layer layout."""

    center_x: float
    center_y: float
    radius: float
    node_ids: frozenset[str]


@dataclass
class TopologyEditorState:
    layer_: list[layer_container] = field(default_factory=list)
    cross_layer_definitions: list[CrossLayerDefinition] = field(default_factory=list)
    agent_descriptors: dict[str, dict[str, Any]] = field(default_factory=dict)
    generator_descriptors: dict[str, dict[str, Any]] = field(default_factory=dict)
    element_import_context: dict[str, dict[str, Any]] = field(default_factory=dict)
    active_layer_id: int = 1
    visible_layer_ids: set[int] = field(default_factory=set)
    selected_element_id: str = ""
    collapsed_by_layer: dict[int, set[str]] = field(default_factory=dict)
    next_layer_id: int = 1
    next_agent_id: int = 1
    agent_id_padding_width: int | None = None
    next_generator_id: int = 1
    next_cluster_id: int = 1
    render_revision: int = 0


@dataclass(frozen=True)
class _TopologyVisibilitySnapshot:
    """Immutable, revision-scoped projection used by all visibility readers."""

    render_revision: int
    layer_lookup: Mapping[int, layer_container]
    node_lookup: Mapping[str, StreamlitFlowNode]
    membership_by_layer: Mapping[int, Mapping[str, frozenset[str]]]
    hidden_child_ids_by_layer: Mapping[int, frozenset[str]]
    visible_nodes: tuple[StreamlitFlowNode, ...]
    visible_node_ids: frozenset[str]
    visible_edges: tuple[StreamlitFlowEdge, ...]


@dataclass(frozen=True)
class _VisibilitySnapshotCacheEntry:
    state_ref: weakref.ReferenceType[TopologyEditorState]
    revision: int
    snapshot: _TopologyVisibilitySnapshot


_VISIBILITY_SNAPSHOT_CACHE: dict[int, _VisibilitySnapshotCacheEntry] = {}
_VISIBILITY_SNAPSHOT_CACHE_LOCK = RLock()


def abm_snapshot_access_label(value: str) -> str:
    return {
        "personal": "Personal",
        "personal_adjacent": "Personal + adjacent",
        "none": "No access",
        "full": "All",
    }.get(value, "Personal")


def normalize_abm_snapshot_access(value: Any, default: str = "personal") -> str:
    normalized_default = str(default or "personal").strip().lower()
    if normalized_default not in ABM_SNAPSHOT_ACCESS_VALUES:
        normalized_default = "personal"
    normalized = str(value or "").strip().lower()
    return normalized if normalized in ABM_SNAPSHOT_ACCESS_VALUES else normalized_default


def normalize_generator_abm_access(value: Any) -> str:
    if isinstance(value, dict):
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


def generator_abm_access_label(value: str) -> str:
    return {
        "all": "All (entire ABM)",
        "local": "Local (per-sender subgrid)",
        "none": "None",
    }.get(value, "None")


def normalize_push_inactive_snapshots(
    value: Any,
    default: bool = DEFAULT_PUSH_INACTIVE_SNAPSHOTS,
) -> bool:
    if isinstance(value, bool):
        return value
    return bool(default)


def _bool_setting(settings: dict[str, Any], canonical_key: str, legacy_key: str, default: bool) -> bool:
    if canonical_key in settings:
        return bool(settings.get(canonical_key))
    if legacy_key in settings:
        return bool(settings.get(legacy_key))
    return bool(default)


def _copy_preserved_fields(
    source: dict[str, Any], target: dict[str, Any], *, reuse_pathways: bool = False
) -> dict[str, Any]:
    for key, value in dict(source or {}).items():
        if key == "active":
            continue
        if key not in target:
            # Within one agent, both mirrors read this list. Editors replace it on save.
            # Imports and detached settings keep the default defensive copy.
            if reuse_pathways and key == "pathways" and isinstance(value, list):
                target[key] = value
            else:
                target[key] = deepcopy(value)
    return target


def default_agent_settings(element_id: str = "") -> dict[str, Any]:
    return {
        "id": str(element_id or ""),
        "type": NODE_AGENT,
        "element_type": "Agent",
        "narrative": "",
        "element_active": True,
        "memory_summarize": True,
        "memory_token_limit": AGENT_MEMORY_TOKEN_LIMIT_DEFAULT,
        "pathway_retention_limit": 60,
        "decomposition_query_limit": None,
        "push_inactive_snapshots": DEFAULT_PUSH_INACTIVE_SNAPSHOTS,
        "abm_snapshot_access": "personal",
        "allow_sharing": True,
        "self_termination_access": False,
        "temporary_exit_access": False,
    }


def default_generator_settings(element_id: str = "") -> dict[str, Any]:
    return {
        "id": str(element_id or ""),
        "type": NODE_GENERATOR,
        "element_type": "Generator",
        "narrative": "",
        "element_active": True,
        "contract": None,
        "abm_snapshot_access": "none",
        "max_tool_tasks": DEFAULT_GENERATOR_MAX_TOOL_TASKS,
    }


def default_cluster_settings() -> dict[str, Any]:
    settings = default_agent_settings("")
    settings.pop("id", None)
    settings["type"] = NODE_CLUSTER
    settings["element_type"] = "Cluster"
    return settings


def _normalized_agent_settings(
    settings: dict[str, Any], *, element_id: str = "", reuse_pathways: bool = False
) -> dict[str, Any]:
    normalized = {
        "id": str(settings.get("id", element_id) or element_id),
        "type": NODE_AGENT,
        "element_type": "Agent",
        "narrative": str(settings.get("narrative", "") or ""),
        "element_active": _bool_setting(settings, "element_active", "active", True),
        "memory_summarize": bool(settings.get("memory_summarize", True)),
        "memory_token_limit": max(
            1,
            int(settings.get("memory_token_limit", AGENT_MEMORY_TOKEN_LIMIT_DEFAULT) or 1),
        ),
        "push_inactive_snapshots": normalize_push_inactive_snapshots(
            settings.get("push_inactive_snapshots", DEFAULT_PUSH_INACTIVE_SNAPSHOTS)
        ),
        "abm_snapshot_access": normalize_abm_snapshot_access(settings.get("abm_snapshot_access", "personal")),
        "allow_sharing": bool(settings.get("allow_sharing", True)),
        "self_termination_access": bool(settings.get("self_termination_access", False)),
        "temporary_exit_access": bool(settings.get("temporary_exit_access", False)),
    }
    normalized.update(normalize_decomposition_settings(settings))
    normalized = _copy_preserved_fields(settings, normalized, reuse_pathways=reuse_pathways)
    normalized.pop("network_snapshot_access", None)
    if not normalized["self_termination_access"] and isinstance(
        normalized.get("agent_prompt_design"), dict
    ):
        normalized["agent_prompt_design"] = deepcopy(
            normalized["agent_prompt_design"]
        )
        normalized["agent_prompt_design"].pop("termination_condition", None)
    if not normalized["temporary_exit_access"] and isinstance(
        normalized.get("agent_prompt_design"), dict
    ):
        normalized["agent_prompt_design"] = deepcopy(
            normalized["agent_prompt_design"]
        )
        normalized["agent_prompt_design"].pop("temporary_exit_rules", None)
        if normalized["agent_prompt_design"].get("schema_version") == "simulation_agent_prompt_design.v4":
            normalized["agent_prompt_design"]["schema_version"] = "simulation_agent_prompt_design.v3"
    for legacy_key in LEGACY_AGENT_PROMPT_FIELDS:
        if normalized.get(legacy_key) is None:
            normalized.pop(legacy_key, None)
    return normalized


def _normalized_generator_settings(settings: dict[str, Any], *, element_id: str = "") -> dict[str, Any]:
    normalized = {
        "id": str(settings.get("id", element_id) or element_id),
        "type": NODE_GENERATOR,
        "element_type": "Generator",
        "narrative": str(settings.get("narrative", "") or ""),
        "element_active": _bool_setting(settings, "element_active", "active", True),
        "contract": settings.get("contract", None),
        "abm_snapshot_access": normalize_generator_abm_access(
            settings.get("abm_snapshot_access", "none")
        ),
        "max_tool_tasks": validate_generator_task_limit(
            settings.get("max_tool_tasks", DEFAULT_GENERATOR_MAX_TOOL_TASKS),
            generator_id=str(settings.get("id", element_id) or element_id),
        ),
    }
    normalized = _copy_preserved_fields(settings, normalized)
    normalized.pop("network_snapshot_access", None)
    return normalized


def _normalized_cluster_settings(settings: dict[str, Any]) -> dict[str, Any]:
    normalized = _normalized_agent_settings(settings, element_id="")
    normalized.pop("id", None)
    normalized["type"] = NODE_CLUSTER
    normalized["element_type"] = "Cluster"
    return normalized


def node_kind_label(kind: str) -> str:
    return {
        NODE_AGENT: "Agent",
        NODE_GENERATOR: "Generator",
        NODE_CLUSTER: "Cluster",
    }.get(kind, str(kind).title())


def layer_z(layer_id: int) -> float:
    return float(layer_id) * DEFAULT_LAYER_Z_SPACING


def _slug(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value or "").strip())
    return normalized.strip("-") or "item"


def _edge_id(source_id: str, target_id: str, edge_kind: str) -> str:
    return f"edge-{_slug(source_id)}-{_slug(target_id)}-{_slug(edge_kind)}"


def _ensure_layer_key(layer: layer_container) -> str:
    key = str(layer.layer_key or "").strip()
    if not key:
        key = f"layer_{int(layer.layer_id)}"
        layer.layer_key = key
    return key


def layer_display_label(layer: layer_container) -> str:
    return str(layer.layer_label or "").strip() or f"Layer {int(layer.layer_id)}"


def layer_id_display_label(layer_id: int) -> str:
    return f"Layer: {int(layer_id)}"


def node_kind(node: StreamlitFlowNode) -> str:
    node_id = str(node.id or "")
    if node_id.startswith("cluster-"):
        return NODE_CLUSTER
    data = dict(node.data or {})
    explicit = str(data.get("element_type") or data.get("type") or "").strip().lower()
    if explicit in {NODE_AGENT, NODE_GENERATOR, NODE_CLUSTER}:
        return explicit
    if node_id.startswith("generator-"):
        return NODE_GENERATOR
    return NODE_AGENT


def set_node_kind(node: StreamlitFlowNode, kind: str) -> None:
    data = dict(node.data or {})
    data["element_type"] = kind
    node.data = data


def node_label(node: StreamlitFlowNode) -> str:
    data = dict(node.data or {})
    return str(data.get("base_label") or data.get("label") or node.id)


def node_display_name(node: StreamlitFlowNode) -> str:
    return str(node.id)


def node_display_label(node: StreamlitFlowNode) -> str:
    """Saved element name for display, with the ID as the fallback."""

    return node_label(node).strip() or str(node.id)


def set_node_label(node: StreamlitFlowNode, label: str) -> None:
    next_label = str(label or node_label(node)).strip() or node_label(node)
    data = dict(node.data or {})
    data["label"] = next_label
    data["base_label"] = next_label
    node.data = data


def node_layer_id(node: StreamlitFlowNode) -> int:
    try:
        return int((node.data or {}).get("layer_id", 0) or 0)
    except (TypeError, ValueError):
        return 0


def set_node_layer_id(node: StreamlitFlowNode, layer_id: int) -> None:
    data = dict(node.data or {})
    data["layer_id"] = int(layer_id)
    node.data = data


def node_xy(node: StreamlitFlowNode) -> tuple[float, float]:
    pos = getattr(node, "pos", (0.0, 0.0)) or (0.0, 0.0)
    return float(pos[0]), float(pos[1])


def set_node_xy(node: StreamlitFlowNode, x: float, y: float) -> None:
    node.pos = (float(x), float(y))


def edge_kind(edge: StreamlitFlowEdge) -> str:
    kind = str((edge.data or {}).get("edge_kind", "") or "").strip()
    return kind if kind in {EDGE_WITHIN_LAYER, EDGE_CLUSTER_MEMBERSHIP, EDGE_CROSS_LAYER} else ""


def set_edge_kind(edge: StreamlitFlowEdge, kind: str) -> None:
    data = dict(edge.data or {})
    data["edge_kind"] = kind
    edge.data = data


def make_edge(
    source_id: str,
    target_id: str,
    kind: str,
    *,
    edge_id: str | None = None,
    data: dict[str, Any] | None = None,
) -> StreamlitFlowEdge:
    edge_data = dict(data or {})
    edge_data["edge_kind"] = kind
    return StreamlitFlowEdge(
        id=edge_id or _edge_id(source_id, target_id, kind),
        source=str(source_id),
        target=str(target_id),
        animated=True,
        deletable=True,
        data=edge_data,
    )


def expand_cluster_shortcut_pair(
    source_id: str,
    target_id: str,
    *,
    cluster_membership: dict[str, set[str]],
    cluster_ids: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Expand one directed authoring edge into concrete runtime pairs.

    Cluster heads are authoring-only proxies.  A cluster endpoint expands to
    its current children, while an agent/generator endpoint expands to itself.
    When both endpoints are clusters this produces the directed Cartesian
    product of source children and target children.
    """
    source_key = str(source_id or "").strip()
    target_key = str(target_id or "").strip()
    if not source_key or not target_key or source_key == target_key:
        return []

    normalized_membership = {
        str(cluster_id): {
            str(child_id)
            for child_id in set(child_ids or set())
            if str(child_id).strip()
        }
        for cluster_id, child_ids in dict(cluster_membership or {}).items()
    }
    normalized_cluster_ids = {
        str(cluster_id)
        for cluster_id in set(cluster_ids or set())
        if str(cluster_id).strip()
    }
    normalized_cluster_ids.update(normalized_membership)

    source_endpoints = (
        sorted(normalized_membership.get(source_key, set()))
        if source_key in normalized_cluster_ids
        else [source_key]
    )
    target_endpoints = (
        sorted(normalized_membership.get(target_key, set()))
        if target_key in normalized_cluster_ids
        else [target_key]
    )

    return sorted(
        {
            (concrete_source, concrete_target)
            for concrete_source in source_endpoints
            for concrete_target in target_endpoints
            if concrete_source != concrete_target
        }
    )


def make_node(
    *,
    node_id: str,
    kind: str,
    layer_id: int,
    label: str,
    x: float,
    y: float,
) -> StreamlitFlowNode:
    return StreamlitFlowNode(
        id=str(node_id),
        hidden=False,
        pos=(float(x), float(y)),
        data={
            "label": str(label or node_id),
            "base_label": str(label or node_id),
            "element_type": str(kind),
            "layer_id": int(layer_id),
        },
        selected=False,
        dragging=False,
        draggable=True,
        selectable=True,
        connectable=True,
        resizing=True,
        deletable=True,
    )


def layer_by_id(state: TopologyEditorState) -> dict[int, layer_container]:
    return {int(layer.layer_id): layer for layer in state.layer_}


def get_layer(state: TopologyEditorState, layer_id: int) -> layer_container:
    lookup = layer_by_id(state)
    layer_id = int(layer_id)
    if layer_id not in lookup:
        raise TopologyValidationError(f"Unknown layer id: {layer_id}")
    return lookup[layer_id]


def all_nodes(state: TopologyEditorState) -> list[StreamlitFlowNode]:
    nodes: list[StreamlitFlowNode] = []
    for layer in state.layer_:
        nodes.extend(layer.nodes)
    return nodes


def node_by_id(state: TopologyEditorState) -> dict[str, StreamlitFlowNode]:
    return {str(node.id): node for node in all_nodes(state) if str(node.id)}


def get_node(state: TopologyEditorState, node_id: str) -> StreamlitFlowNode:
    node_id = str(node_id or "").strip()
    lookup = node_by_id(state)
    if node_id not in lookup:
        raise TopologyValidationError(f"Unknown node id: {node_id}")
    return lookup[node_id]


def layer_for_node(state: TopologyEditorState, node_id: str) -> layer_container:
    return get_layer(state, node_layer_id(get_node(state, node_id)))


def all_edges(state: TopologyEditorState) -> list[StreamlitFlowEdge]:
    edges: list[StreamlitFlowEdge] = []
    for layer in state.layer_:
        edges.extend(layer.edges)
    return edges


def edge_pairs(state: TopologyEditorState) -> set[tuple[str, str]]:
    return {(str(edge.source), str(edge.target)) for edge in all_edges(state)}


def edge_exists(
    state: TopologyEditorState,
    source_id: str,
    target_id: str,
    *,
    kind: str | None = None,
) -> bool:
    for edge in all_edges(state):
        if str(edge.source) == str(source_id) and str(edge.target) == str(target_id):
            if kind is None or edge_kind(edge) == kind:
                return True
    return False


def cluster_child_ids(layer: layer_container, cluster_id: str) -> set[str]:
    child_ids = {
        str(child_id)
        for child_id in layer.cluster_membership.get(str(cluster_id), set())
    }
    child_ids.update(
        str(edge.target)
        for edge in layer.edges
        if edge_kind(edge) == EDGE_CLUSTER_MEMBERSHIP
        and str(edge.source) == str(cluster_id)
    )
    return child_ids


def _build_visibility_snapshot(
    state: TopologyEditorState,
    *,
    revision: int,
) -> _TopologyVisibilitySnapshot:
    """Build one visibility projection with a single pass over nodes and edges."""

    layer_lookup: dict[int, layer_container] = {}
    node_lookup: dict[str, StreamlitFlowNode] = {}
    membership_by_layer: dict[int, Mapping[str, frozenset[str]]] = {}
    hidden_child_ids_by_layer: dict[int, frozenset[str]] = {}
    ordered_nodes: list[StreamlitFlowNode] = []
    ordered_edges: list[StreamlitFlowEdge] = []

    for layer in state.layer_:
        layer_id = int(layer.layer_id)
        layer_lookup[layer_id] = layer
        mutable_membership = {
            str(cluster_id): {
                str(child_id)
                for child_id in set(child_ids or set())
            }
            for cluster_id, child_ids in dict(
                layer.cluster_membership or {}
            ).items()
        }
        for node in layer.nodes:
            ordered_nodes.append(node)
            node_id = str(node.id)
            if node_id:
                node_lookup[node_id] = node
        for edge in layer.edges:
            ordered_edges.append(edge)
            if edge_kind(edge) == EDGE_CLUSTER_MEMBERSHIP:
                mutable_membership.setdefault(str(edge.source), set()).add(
                    str(edge.target)
                )

        frozen_membership = {
            cluster_id: frozenset(child_ids)
            for cluster_id, child_ids in mutable_membership.items()
        }
        membership_by_layer[layer_id] = MappingProxyType(frozen_membership)
        hidden_child_ids: set[str] = set()
        for cluster_id in state.collapsed_by_layer.get(layer_id, set()):
            hidden_child_ids.update(
                frozen_membership.get(str(cluster_id), frozenset())
            )
        hidden_child_ids_by_layer[layer_id] = frozenset(hidden_child_ids)

    visible_layer_ids = {int(layer_id) for layer_id in state.visible_layer_ids}
    ordered_visible_nodes = tuple(
        node
        for node in ordered_nodes
        if node_layer_id(node) in visible_layer_ids
        and not bool(node.hidden)
        and str(node.id)
        not in hidden_child_ids_by_layer.get(
            node_layer_id(node),
            frozenset(),
        )
    )
    visible_node_ids = frozenset(
        str(node.id) for node in ordered_visible_nodes
    )
    ordered_visible_edges = tuple(
        edge
        for edge in ordered_edges
        if str(edge.source) in visible_node_ids
        and str(edge.target) in visible_node_ids
    )
    return _TopologyVisibilitySnapshot(
        render_revision=int(revision),
        layer_lookup=MappingProxyType(layer_lookup),
        node_lookup=MappingProxyType(node_lookup),
        membership_by_layer=MappingProxyType(membership_by_layer),
        hidden_child_ids_by_layer=MappingProxyType(hidden_child_ids_by_layer),
        visible_nodes=ordered_visible_nodes,
        visible_node_ids=visible_node_ids,
        visible_edges=ordered_visible_edges,
    )


def _discard_visibility_cache_entry(
    state_identity: int,
    state_ref: weakref.ReferenceType[TopologyEditorState],
) -> None:
    with _VISIBILITY_SNAPSHOT_CACHE_LOCK:
        entry = _VISIBILITY_SNAPSHOT_CACHE.get(state_identity)
        if entry is not None and entry.state_ref is state_ref:
            _VISIBILITY_SNAPSHOT_CACHE.pop(state_identity, None)


def _invalidate_visibility_snapshot(state: TopologyEditorState) -> None:
    """Forget a state's cached projection before a visibility-affecting edit."""

    state_identity = id(state)
    with _VISIBILITY_SNAPSHOT_CACHE_LOCK:
        entry = _VISIBILITY_SNAPSHOT_CACHE.get(state_identity)
        if entry is not None and entry.state_ref() is state:
            _VISIBILITY_SNAPSHOT_CACHE.pop(state_identity, None)


def _topology_visibility_snapshot(
    state: TopologyEditorState,
    *,
    force_refresh: bool = False,
) -> _TopologyVisibilitySnapshot:
    """Return the one cached visibility projection for this state revision."""

    state_identity = id(state)
    while True:
        revision = int(getattr(state, "render_revision", 0) or 0)
        if not force_refresh:
            with _VISIBILITY_SNAPSHOT_CACHE_LOCK:
                entry = _VISIBILITY_SNAPSHOT_CACHE.get(state_identity)
                if (
                    entry is not None
                    and entry.state_ref() is state
                    and entry.revision == revision
                ):
                    return entry.snapshot

        snapshot = _build_visibility_snapshot(state, revision=revision)
        if int(getattr(state, "render_revision", 0) or 0) != revision:
            force_refresh = False
            continue

        state_ref: weakref.ReferenceType[TopologyEditorState]

        def remove_dead_state(
            dead_ref: weakref.ReferenceType[TopologyEditorState],
            *,
            identity: int = state_identity,
        ) -> None:
            _discard_visibility_cache_entry(identity, dead_ref)

        state_ref = weakref.ref(state, remove_dead_state)
        with _VISIBILITY_SNAPSHOT_CACHE_LOCK:
            if not force_refresh:
                existing = _VISIBILITY_SNAPSHOT_CACHE.get(state_identity)
                if (
                    existing is not None
                    and existing.state_ref() is state
                    and existing.revision == revision
                ):
                    return existing.snapshot
            _VISIBILITY_SNAPSHOT_CACHE[state_identity] = (
                _VisibilitySnapshotCacheEntry(
                    state_ref=state_ref,
                    revision=revision,
                    snapshot=snapshot,
                )
            )
        return snapshot


def hidden_child_ids_for_layer(state: TopologyEditorState, layer: layer_container) -> set[str]:
    snapshot = _topology_visibility_snapshot(state)
    cached_layer = snapshot.layer_lookup.get(int(layer.layer_id))
    if cached_layer is layer:
        return set(
            snapshot.hidden_child_ids_by_layer.get(
                int(layer.layer_id),
                frozenset(),
            )
        )
    hidden: set[str] = set()
    for cluster_id in state.collapsed_by_layer.get(int(layer.layer_id), set()):
        hidden.update(cluster_child_ids(layer, cluster_id))
    return hidden


def is_node_visible(state: TopologyEditorState, node_id: str) -> bool:
    node_id = str(node_id or "").strip()
    snapshot = _topology_visibility_snapshot(state)
    if node_id not in snapshot.node_lookup:
        raise TopologyValidationError(f"Unknown node id: {node_id}")
    return node_id in snapshot.visible_node_ids


def visible_nodes(state: TopologyEditorState) -> list[StreamlitFlowNode]:
    return list(_topology_visibility_snapshot(state).visible_nodes)


def visible_node_ids(state: TopologyEditorState) -> set[str]:
    return set(_topology_visibility_snapshot(state).visible_node_ids)


def visible_edges(state: TopologyEditorState) -> list[StreamlitFlowEdge]:
    return list(_topology_visibility_snapshot(state).visible_edges)


def node_active(state: TopologyEditorState, node: StreamlitFlowNode) -> bool:
    kind = node_kind(node)
    if kind == NODE_AGENT:
        return bool(state.agent_descriptors.get(node.id, {}).get("element_active", True))
    if kind == NODE_GENERATOR:
        return bool(state.generator_descriptors.get(node.id, {}).get("element_active", True))
    if kind == NODE_CLUSTER:
        try:
            layer = get_layer(state, node_layer_id(node))
        except TopologyValidationError:
            return True
        return bool(layer.cluster_form.get(node.id, {}).get("element_active", True))
    return True


def topology_render_signature(state: TopologyEditorState) -> tuple[Any, ...]:
    normalize_topology_editor_state(state)
    nodes = tuple(
        sorted(
            (
                node.id,
                node_layer_id(node),
                node_kind(node),
                round(node_xy(node)[0], 4),
                round(node_xy(node)[1], 4),
                node_label(node),
                node_active(state, node),
                bool(node.hidden),
            )
            for node in all_nodes(state)
        )
    )
    edges = tuple(
        sorted(
            (edge.source, edge.target, edge_kind(edge))
            for edge in all_edges(state)
        )
    )
    return (
        int(getattr(state, "render_revision", 0) or 0),
        tuple(sorted(state.visible_layer_ids)),
        state.selected_element_id,
        nodes,
        edges,
        tuple(
            sorted(
                (int(layer_id), tuple(sorted(cluster_ids)))
                for layer_id, cluster_ids in state.collapsed_by_layer.items()
            )
        ),
    )


def topology_chart_key(state: TopologyEditorState) -> str:
    return _widget_key('chart')


def topology_camera_storage_key() -> str:
    return f"{_widget_key('chart')}:scene_camera"


def _plotly_js_bundle() -> str:
    global _PLOTLY_JS_CACHE
    if _PLOTLY_JS_CACHE is None:
        _PLOTLY_JS_CACHE = plotly_offline.get_plotlyjs()
    return _PLOTLY_JS_CACHE


def _safe_js_literal(value: Any) -> str:
    return json.dumps(value).replace("</", "<\\/")


def _next_layer_id(state: TopologyEditorState) -> int:
    occupied_ids = {
        int(layer.layer_id)
        for layer in state.layer_
        if int(layer.layer_id) > 0
    }
    occupied_ids.update(
        int(definition.layer_id)
        for definition in state.cross_layer_definitions
        if int(definition.layer_id) > 0
    )
    if occupied_ids:
        return max(occupied_ids) + 1
    return 1


def default_node_position_for_count(visible_count: int) -> tuple[float, float]:
    """Return the deterministic Plotly-scale position for a sequential node."""
    visible_count = max(0, int(visible_count))
    column = visible_count % 5
    row = visible_count // 5
    return (-2.4 + (column * 1.2), 2.2 - (row * 1.15))


def circular_cluster_positions(
    center_x: float,
    center_y: float,
    agent_count: int,
    radius: float = DEFAULT_CLUSTER_RADIUS,
) -> list[tuple[float, float]]:
    """Return evenly spaced child positions around one cluster hub."""
    agent_count = max(0, int(agent_count))
    if agent_count == 0:
        return []
    radius = float(radius)
    return [
        (
            float(center_x) + (radius * math.cos((2.0 * math.pi * idx) / float(agent_count))),
            float(center_y) + (radius * math.sin((2.0 * math.pi * idx) / float(agent_count))),
        )
        for idx in range(agent_count)
    ]


def adaptive_cluster_layout(
    center_x: float,
    center_y: float,
    agent_count: int,
    radius: float = DEFAULT_CLUSTER_RADIUS,
    *,
    minimum_spacing: float = MIN_CLUSTER_MEMBER_SPACING,
    ring_gap: float = CLUSTER_RING_GAP,
) -> ClusterLayout:
    """Lay out cluster members on one or more readable circular rings."""

    agent_count = max(0, int(agent_count))
    base_radius = max(float(radius), 0.05)
    minimum_spacing = max(float(minimum_spacing), 0.05)
    ring_gap = max(float(ring_gap), minimum_spacing)
    if agent_count == 0:
        return ClusterLayout(positions=(), ring_radii=(), outer_radius=base_radius)

    def ring_capacity(ring_radius: float) -> int:
        if minimum_spacing >= (2.0 * ring_radius):
            return 1
        return max(
            1,
            int(
                math.floor(
                    math.pi
                    / math.asin(minimum_spacing / (2.0 * ring_radius))
                )
            ),
        )

    first_ring_capacity = ring_capacity(base_radius)
    if agent_count <= first_ring_capacity:
        return ClusterLayout(
            positions=tuple(
                circular_cluster_positions(
                    center_x,
                    center_y,
                    agent_count,
                    base_radius,
                )
            ),
            ring_radii=(base_radius,),
            outer_radius=base_radius,
        )

    positions: list[tuple[float, float]] = []
    ring_radii: list[float] = []
    remaining = agent_count
    ring_index = 0
    while remaining > 0:
        ring_radius = base_radius + (ring_index * ring_gap)
        ring_count = min(remaining, ring_capacity(ring_radius))
        phase = (math.pi / float(ring_count)) if ring_index % 2 else 0.0
        positions.extend(
            (
                float(center_x)
                + ring_radius
                * math.cos(phase + ((2.0 * math.pi * index) / ring_count)),
                float(center_y)
                + ring_radius
                * math.sin(phase + ((2.0 * math.pi * index) / ring_count)),
            )
            for index in range(ring_count)
        )
        ring_radii.append(ring_radius)
        remaining -= ring_count
        ring_index += 1

    return ClusterLayout(
        positions=tuple(positions),
        ring_radii=tuple(ring_radii),
        outer_radius=ring_radii[-1],
    )


def _layer_layout_footprints(layer: layer_container) -> list[LayoutFootprint]:
    """Collapse cluster hubs and their children into visual footprints."""

    lookup = {
        str(node.id): node
        for node in list(layer.nodes or [])
        if str(node.id or "").strip()
    }
    consumed_ids: set[str] = set()
    footprints: list[LayoutFootprint] = []
    for cluster_id, child_ids in sorted(
        dict(layer.cluster_membership or {}).items()
    ):
        cluster = lookup.get(str(cluster_id))
        if cluster is None or node_kind(cluster) != NODE_CLUSTER:
            continue
        center_x, center_y = node_xy(cluster)
        live_child_ids = {
            str(child_id)
            for child_id in set(child_ids or set())
            if str(child_id) in lookup
        }
        child_center_radius = max(
            [
                math.hypot(
                    node_xy(lookup[child_id])[0] - center_x,
                    node_xy(lookup[child_id])[1] - center_y,
                )
                for child_id in live_child_ids
            ]
            or [0.0]
        )
        footprint_ids = frozenset({str(cluster_id), *live_child_ids})
        footprints.append(
            LayoutFootprint(
                center_x=float(center_x),
                center_y=float(center_y),
                radius=max(
                    float(child_center_radius) + STANDALONE_FOOTPRINT_RADIUS,
                    STANDALONE_FOOTPRINT_RADIUS,
                ),
                node_ids=footprint_ids,
            )
        )
        consumed_ids.update(footprint_ids)

    for node in sorted(layer.nodes, key=lambda item: str(item.id)):
        node_id = str(node.id)
        if node_id in consumed_ids:
            continue
        x_pos, y_pos = node_xy(node)
        footprints.append(
            LayoutFootprint(
                center_x=float(x_pos),
                center_y=float(y_pos),
                radius=STANDALONE_FOOTPRINT_RADIUS,
                node_ids=frozenset({node_id}),
            )
        )
    return footprints


def _footprints_overlap(
    center_x: float,
    center_y: float,
    radius: float,
    occupied: LayoutFootprint,
) -> bool:
    distance = math.hypot(
        float(center_x) - occupied.center_x,
        float(center_y) - occupied.center_y,
    )
    required_distance = (
        float(radius) + occupied.radius + CLUSTER_FOOTPRINT_MARGIN
    )
    return (distance + 1e-9) < required_distance


def _footprint_bounds(
    footprints: list[LayoutFootprint],
) -> tuple[float, float, float, float]:
    """Return the axis-aligned bounds occupied by circular footprints."""

    if not footprints:
        raise TopologyValidationError("Cannot calculate bounds for an empty layout.")
    return (
        min(item.center_x - item.radius for item in footprints),
        max(item.center_x + item.radius for item in footprints),
        min(item.center_y - item.radius for item in footprints),
        max(item.center_y + item.radius for item in footprints),
    )


def _clockwise_adjacent_position(
    footprints: list[LayoutFootprint],
    footprint_radius: float,
) -> tuple[float, float]:
    """Place a footprint beside the occupied box in clockwise order."""

    x_min, x_max, y_min, y_max = _footprint_bounds(footprints)
    center_x = (x_min + x_max) / 2.0
    center_y = (y_min + y_max) / 2.0
    side_index = (len(footprints) - 1) % 4
    candidates = (
        (x_max + CLUSTER_FOOTPRINT_MARGIN + footprint_radius, center_y),
        (center_x, y_min - CLUSTER_FOOTPRINT_MARGIN - footprint_radius),
        (x_min - CLUSTER_FOOTPRINT_MARGIN - footprint_radius, center_y),
        (center_x, y_max + CLUSTER_FOOTPRINT_MARGIN + footprint_radius),
    )
    return candidates[side_index]


def _next_node_position(
    layer: layer_container,
    *,
    footprint_radius: float = STANDALONE_FOOTPRINT_RADIUS,
) -> tuple[float, float]:
    """Find a deterministic empty position beside the occupied layer area."""

    footprints = _layer_layout_footprints(layer)
    if not footprints:
        return 0.0, 0.0

    footprint_radius = max(float(footprint_radius), STANDALONE_FOOTPRINT_RADIUS)
    candidate_x, candidate_y = _clockwise_adjacent_position(
        footprints,
        footprint_radius,
    )
    if any(
        _footprints_overlap(
            candidate_x,
            candidate_y,
            footprint_radius,
            occupied,
        )
        for occupied in footprints
    ):
        raise TopologyValidationError(
            "Unable to place the new element outside the occupied layer area."
        )
    return float(candidate_x), float(candidate_y)


def next_node_position(
    layer: layer_container,
    *,
    footprint_radius: float = STANDALONE_FOOTPRINT_RADIUS,
) -> tuple[float, float]:
    """Public collision-aware placement helper for import integrations."""

    return _next_node_position(
        layer,
        footprint_radius=footprint_radius,
    )


def unique_agent_node_ids(state: TopologyEditorState) -> set[str]:
    """Return unique source-layer Agent IDs, excluding synthetic layer copies."""
    return {
        str(node.id)
        for layer in state.layer_
        if str(layer.layer_kind or "").strip() != "cross_layer_synthetic"
        for node in layer.nodes
        if node_kind(node) == NODE_AGENT and str(node.id or "").strip()
    }


def agent_node_count(state: TopologyEditorState) -> int:
    """Return the live unique Agent population in the editable topology."""
    return len(unique_agent_node_ids(state))


def _numeric_id_suffixes(prefix: str, ids: set[str]) -> dict[str, int]:
    pattern = re.compile(rf"^{re.escape(prefix)}-(\d+)$")
    return {
        match.group(1): int(match.group(1))
        for element_id in ids
        if (match := pattern.match(str(element_id)))
    }


def _inferred_agent_id_padding_width(state: TopologyEditorState) -> int:
    suffixes = _numeric_id_suffixes("agent", unique_agent_node_ids(state))
    if not suffixes:
        return 3
    if any(suffix == "0" or not suffix.startswith("0") for suffix in suffixes):
        return 0
    return max(len(suffix) for suffix in suffixes)


def _agent_id_padding_width(state: TopologyEditorState) -> int:
    """Return the persistent Agent ID style; zero means an unpadded suffix."""
    stored_width = state.agent_id_padding_width
    if stored_width is not None:
        return max(0, int(stored_width))
    return _inferred_agent_id_padding_width(state)


def _next_available_agent_counter(state: TopologyEditorState) -> int:
    agent_ids = unique_agent_node_ids(state)
    numeric_suffixes = set(_numeric_id_suffixes("agent", agent_ids).values())
    highest_suffix_next = max(numeric_suffixes, default=0) + 1
    candidate = max(
        int(state.next_agent_id or 1),
        len(agent_ids),
        highest_suffix_next,
    )
    padding_width = _agent_id_padding_width(state)
    while True:
        suffix = str(candidate).zfill(padding_width) if padding_width else str(candidate)
        if candidate not in numeric_suffixes and f"agent-{suffix}" not in agent_ids:
            return candidate
        candidate += 1


def next_agent_id_preview(state: TopologyEditorState) -> str:
    """Return the collision-safe next Agent ID without mutating the allocator."""
    candidate = _next_available_agent_counter(state)
    padding_width = _agent_id_padding_width(state)
    suffix = str(candidate).zfill(padding_width) if padding_width else str(candidate)
    return f"agent-{suffix}"


def _new_agent_id(state: TopologyEditorState) -> str:
    candidate = _next_available_agent_counter(state)
    node_id = next_agent_id_preview(state)
    state.next_agent_id = candidate + 1
    return node_id


def _new_generator_id(state: TopologyEditorState) -> str:
    node_id = f"generator-{state.next_generator_id:03d}"
    state.next_generator_id += 1
    return node_id


def _new_cluster_id(state: TopologyEditorState) -> str:
    node_id = f"cluster-{state.next_cluster_id:03d}"
    state.next_cluster_id += 1
    return node_id


def _counter_from_ids(prefix: str, ids: set[str]) -> int:
    max_seen = 0
    pattern = re.compile(rf"^{re.escape(prefix)}-(\d+)$")
    for element_id in ids:
        match = pattern.match(str(element_id))
        if match:
            max_seen = max(max_seen, int(match.group(1)))
    return max_seen + 1


def _refresh_next_counters(state: TopologyEditorState) -> None:
    ids = set(node_by_id(state))
    state.next_layer_id = _next_layer_id(state)
    if state.agent_id_padding_width is None:
        state.agent_id_padding_width = _inferred_agent_id_padding_width(state)
    agent_ids = unique_agent_node_ids(state)
    numeric_agent_suffixes = set(_numeric_id_suffixes("agent", agent_ids).values())
    state.next_agent_id = max(
        int(state.next_agent_id or 1),
        len(agent_ids),
        max(numeric_agent_suffixes, default=0) + 1,
    )
    state.next_generator_id = max(state.next_generator_id, _counter_from_ids("generator", ids))
    state.next_cluster_id = max(state.next_cluster_id, _counter_from_ids("cluster", ids))


def _descriptor_for_node(state: TopologyEditorState, node: StreamlitFlowNode) -> dict[str, Any]:
    kind = node_kind(node)
    if kind == NODE_AGENT:
        return state.agent_descriptors.get(node.id, {})
    if kind == NODE_GENERATOR:
        return state.generator_descriptors.get(node.id, {})
    layer = get_layer(state, node_layer_id(node))
    return layer.cluster_form.get(node.id, {})


def _ensure_descriptor_for_node(
    state: TopologyEditorState,
    layer: layer_container,
    node: StreamlitFlowNode,
    *,
    detach_agent_pathways: bool = False,
) -> None:
    kind = node_kind(node)
    if kind == NODE_AGENT:
        previous = state.agent_descriptors.get(node.id, {})
        form = layer.node_form.get(node.id, {})
        existing = {
            **default_agent_settings(node.id),
            **previous,
            **form,
        }
        descriptor = _normalized_agent_settings(
            existing,
            element_id=node.id,
            reuse_pathways=(
                not detach_agent_pathways and form.get("pathways") is previous.get("pathways")
            ),
        )
        state.agent_descriptors[node.id] = descriptor
        layer.node_form[node.id] = dict(descriptor)
    elif kind == NODE_GENERATOR:
        existing = {
            **default_generator_settings(node.id),
            **state.generator_descriptors.get(node.id, {}),
            **layer.node_form.get(node.id, {}),
        }
        descriptor = _normalized_generator_settings(existing, element_id=node.id)
        state.generator_descriptors[node.id] = descriptor
        layer.node_form[node.id] = dict(descriptor)
    elif kind == NODE_CLUSTER:
        layer.cluster_form[node.id] = _normalized_cluster_settings(
            {
                **default_cluster_settings(),
                **layer.cluster_form.get(node.id, {}),
            }
        )


def add_layer(state: TopologyEditorState) -> layer_container:
    layer_id = max(_next_layer_id(state), int(state.next_layer_id or 1))
    layer = layer_container(
        layer_id=layer_id,
        layer_key=f"layer_{layer_id}",
        layer_label=f"Layer {layer_id}",
        layer_kind="manual",
    )
    state.layer_.append(layer)
    state.active_layer_id = layer_id
    state.visible_layer_ids.add(layer_id)
    state.collapsed_by_layer.setdefault(layer_id, set())
    state.next_layer_id = max(_next_layer_id(state), layer_id + 1)
    touch_topology(state)
    return layer


def add_node(
    state: TopologyEditorState,
    *,
    kind: str,
    layer_id: int | None = None,
    label: str | None = None,
    x: float | None = None,
    y: float | None = None,
) -> StreamlitFlowNode:
    if kind not in {NODE_AGENT, NODE_GENERATOR, NODE_CLUSTER}:
        raise TopologyValidationError(f"Unsupported node kind: {kind}")

    target_layer = get_layer(state, layer_id or state.active_layer_id)
    if x is None or y is None:
        x, y = _next_node_position(target_layer)

    if kind == NODE_AGENT:
        node_id = _new_agent_id(state)
        default_label = f"Agent {node_id.split('-')[-1]}"
    elif kind == NODE_GENERATOR:
        node_id = _new_generator_id(state)
        default_label = f"Generator {node_id.split('-')[-1]}"
    else:
        node_id = _new_cluster_id(state)
        default_label = f"Cluster {node_id.split('-')[-1]}"

    node = make_node(
        node_id=node_id,
        label=label or default_label,
        kind=kind,
        layer_id=target_layer.layer_id,
        x=float(x),
        y=float(y),
    )
    target_layer.nodes.append(node)
    _ensure_descriptor_for_node(state, target_layer, node)
    normalize_topology_editor_state(state)
    touch_topology(state)
    return node


def add_cluster(
    state: TopologyEditorState,
    *,
    layer_id: int | None = None,
    agent_count: int = DEFAULT_CLUSTER_AGENT_COUNT,
    radius: float = DEFAULT_CLUSTER_RADIUS,
) -> StreamlitFlowNode:
    agent_count = max(CLUSTER_AGENT_MIN, min(CLUSTER_AGENT_MAX, int(agent_count)))
    radius = float(radius)
    target_layer = get_layer(state, layer_id or state.active_layer_id)
    relative_layout = adaptive_cluster_layout(
        0.0,
        0.0,
        agent_count,
        radius,
    )
    center_x, center_y = _next_node_position(
        target_layer,
        footprint_radius=(
            relative_layout.outer_radius + STANDALONE_FOOTPRINT_RADIUS
        ),
    )
    cluster = add_node(
        state,
        kind=NODE_CLUSTER,
        layer_id=target_layer.layer_id,
        x=center_x,
        y=center_y,
    )

    target_layer.cluster_membership.setdefault(cluster.id, set())
    child_positions = adaptive_cluster_layout(
        center_x,
        center_y,
        agent_count,
        radius,
    ).positions
    for child_x, child_y in child_positions:
        child = add_node(
            state,
            kind=NODE_AGENT,
            layer_id=target_layer.layer_id,
            x=child_x,
            y=child_y,
        )
        child.data["cluster_parent_id"] = cluster.id
        target_layer.cluster_membership.setdefault(cluster.id, set()).add(child.id)
        target_layer.edges.append(make_edge(cluster.id, child.id, EDGE_CLUSTER_MEMBERSHIP))

    normalize_topology_editor_state(state)
    touch_topology(state)
    return cluster


def _sync_membership_edges_from_cache(state: TopologyEditorState) -> None:
    lookup = node_by_id(state)
    for layer in state.layer_:
        existing_pairs = {
            (str(edge.source), str(edge.target))
            for edge in layer.edges
            if edge_kind(edge) == EDGE_CLUSTER_MEMBERSHIP
        }
        next_membership: dict[str, set[str]] = {}
        for cluster_id, child_ids in dict(layer.cluster_membership or {}).items():
            cluster = lookup.get(str(cluster_id))
            if cluster is None or node_kind(cluster) != NODE_CLUSTER or node_layer_id(cluster) != layer.layer_id:
                continue
            for child_id in set(str(child_id) for child_id in child_ids):
                child = lookup.get(child_id)
                if child is None or node_kind(child) != NODE_AGENT or node_layer_id(child) != layer.layer_id:
                    continue
                next_membership.setdefault(str(cluster_id), set()).add(child_id)
                if (str(cluster_id), child_id) not in existing_pairs:
                    layer.edges.append(make_edge(str(cluster_id), child_id, EDGE_CLUSTER_MEMBERSHIP))
        layer.cluster_membership = next_membership


def _infer_edge_kind(edge: StreamlitFlowEdge, lookup: dict[str, StreamlitFlowNode]) -> str:
    current = edge_kind(edge)
    source = lookup.get(str(edge.source))
    target = lookup.get(str(edge.target))
    if source is None or target is None:
        return current or EDGE_WITHIN_LAYER
    if current == EDGE_CLUSTER_MEMBERSHIP and node_layer_id(source) == node_layer_id(target):
        return EDGE_CLUSTER_MEMBERSHIP
    return EDGE_WITHIN_LAYER if node_layer_id(source) == node_layer_id(target) else EDGE_CROSS_LAYER


def _normalize_edge_ownership(state: TopologyEditorState) -> None:
    lookup = node_by_id(state)
    valid_layer_ids = set(layer_by_id(state))
    next_edges_by_layer: dict[int, list[StreamlitFlowEdge]] = {
        int(layer.layer_id): [] for layer in state.layer_
    }
    seen: set[tuple[str, str, str]] = set()

    for edge in list(all_edges(state)):
        source = lookup.get(str(edge.source))
        target = lookup.get(str(edge.target))
        if source is None or target is None:
            continue
        source_layer_id = node_layer_id(source)
        target_layer_id = node_layer_id(target)
        if source_layer_id not in valid_layer_ids or target_layer_id not in valid_layer_ids:
            continue
        kind = _infer_edge_kind(edge, lookup)
        if kind == EDGE_CLUSTER_MEMBERSHIP:
            if source_layer_id != target_layer_id or node_kind(source) != NODE_CLUSTER or node_kind(target) != NODE_AGENT:
                continue
        identity = (source.id, target.id, kind)
        if identity in seen:
            continue
        seen.add(identity)
        next_edges_by_layer[source_layer_id].append(
            make_edge(source.id, target.id, kind, edge_id=edge.id, data=edge.data)
        )

    for layer in state.layer_:
        layer.edges = next_edges_by_layer[int(layer.layer_id)]
        layer.cluster_membership = {}
        for edge in layer.edges:
            if edge_kind(edge) == EDGE_CLUSTER_MEMBERSHIP:
                layer.cluster_membership.setdefault(str(edge.source), set()).add(str(edge.target))


def normalize_topology_editor_state(
    state: TopologyEditorState, *, detach_agent_pathways: bool = False
) -> None:
    valid_layer_ids = {int(layer.layer_id) for layer in state.layer_}

    for layer in state.layer_:
        layer.layer_id = int(layer.layer_id)
        _ensure_layer_key(layer)
        if not str(layer.layer_label or "").strip():
            layer.layer_label = f"Layer {layer.layer_id}"
        state.collapsed_by_layer.setdefault(layer.layer_id, set())
        for node in layer.nodes:
            node.id = str(node.id or "").strip()
            set_node_layer_id(node, layer.layer_id)
            set_node_kind(node, node_kind(node))
            if not node_label(node):
                set_node_label(node, node.id)
            _ensure_descriptor_for_node(
                state, layer, node, detach_agent_pathways=detach_agent_pathways
            )

    source_layer_by_key = {
        _ensure_layer_key(layer): layer
        for layer in state.layer_
    }
    normalized_cross_definitions: list[CrossLayerDefinition] = []
    for raw_definition in list(state.cross_layer_definitions or []):
        definition = (
            raw_definition
            if isinstance(raw_definition, CrossLayerDefinition)
            else _hydrate_cross_layer_definition(raw_definition)
        )
        bottom_key = str(definition.bottom_layer_key or "").strip()
        top_key = str(definition.top_layer_key or "").strip()
        if (
            not bottom_key
            or not top_key
            or bottom_key == top_key
            or bottom_key not in source_layer_by_key
            or top_key not in source_layer_by_key
        ):
            continue
        definition.layer_id = int(definition.layer_id or 0)
        definition.bottom_layer_key = bottom_key
        definition.top_layer_key = top_key
        definition.layer_key = str(definition.layer_key or "").strip() or (
            f"cross__{bottom_key}__to__{top_key}"
        )
        definition.layer_label = str(definition.layer_label or "") or (
            f"Cross {bottom_key} -> {top_key}"
        )
        definition.layer_meta = dict(definition.layer_meta or {})
        definition.layer_meta.update(
            {
                "synthetic_layer_key": definition.layer_key,
                "bottom_layer_key": bottom_key,
                "top_layer_key": top_key,
            }
        )
        allowed_participant_ids = {
            node.id
            for layer_key in (bottom_key, top_key)
            for node in source_layer_by_key[layer_key].nodes
        }
        definition.participant_positions = {
            str(element_id): _xy_value(position)
            for element_id, position in dict(
                definition.participant_positions or {}
            ).items()
            if str(element_id) in allowed_participant_ids
        }
        normalized_cross_definitions.append(definition)
    state.cross_layer_definitions = normalized_cross_definitions

    _sync_membership_edges_from_cache(state)
    _normalize_edge_ownership(state)

    # Nothing below renames, moves or retypes nodes, so one lookup serves the
    # cluster-form filter instead of a full map rebuild per cluster.
    node_lookup = node_by_id(state)
    valid_node_ids = set(node_lookup)
    valid_agent_ids = {
        node.id for node in all_nodes(state) if node_kind(node) == NODE_AGENT
    }
    valid_generator_ids = {
        node.id for node in all_nodes(state) if node_kind(node) == NODE_GENERATOR
    }
    state.agent_descriptors = {
        element_id: _normalized_agent_settings(descriptor, element_id=element_id, reuse_pathways=True)
        for element_id, descriptor in state.agent_descriptors.items()
        if element_id in valid_agent_ids
    }
    state.generator_descriptors = {
        element_id: _normalized_generator_settings(descriptor, element_id=element_id)
        for element_id, descriptor in state.generator_descriptors.items()
        if element_id in valid_generator_ids
    }
    state.element_import_context = {
        element_id: dict(context)
        for element_id, context in state.element_import_context.items()
        if element_id in valid_node_ids
    }

    for layer in state.layer_:
        layer.node_form = {
            element_id: dict(form)
            for element_id, form in layer.node_form.items()
            if element_id in valid_agent_ids or element_id in valid_generator_ids
        }
        layer.cluster_form = {
            cluster_id: _normalized_cluster_settings(form)
            for cluster_id, form in layer.cluster_form.items()
            if cluster_id in valid_node_ids and node_kind(node_lookup[cluster_id]) == NODE_CLUSTER
        }
        valid_layer_node_ids = {node.id for node in layer.nodes}
        layer.cluster_membership = {
            cluster_id: {
                child_id
                for child_id in child_ids
                if child_id in valid_layer_node_ids
            }
            for cluster_id, child_ids in layer.cluster_membership.items()
            if cluster_id in valid_layer_node_ids
        }
        layer.edge_metadata = {
            key: dict(value)
            for key, value in layer.edge_metadata.items()
            if "->" not in key
            or (
                key.split("->", 1)[0] in valid_node_ids
                and key.split("->", 1)[1] in valid_node_ids
            )
        }

    state.visible_layer_ids = set(state.visible_layer_ids) & valid_layer_ids
    if not state.visible_layer_ids and state.layer_:
        state.visible_layer_ids = {state.layer_[0].layer_id}

    if state.active_layer_id not in valid_layer_ids and state.layer_:
        state.active_layer_id = sorted(valid_layer_ids)[0]

    state.collapsed_by_layer = {
        int(layer_id): {
            cluster_id
            for cluster_id in set(cluster_ids or set())
            if cluster_id in valid_node_ids
        }
        for layer_id, cluster_ids in state.collapsed_by_layer.items()
        if int(layer_id) in valid_layer_ids
    }

    visibility = _topology_visibility_snapshot(state, force_refresh=True)
    # Selection identifies the element being edited. Collapsing its cluster
    # removes its geometry, not its identity or its unsaved editor state.
    if state.selected_element_id not in valid_node_ids:
        visible_ids = sorted(visibility.visible_node_ids)
        state.selected_element_id = visible_ids[0] if visible_ids else ""

    _refresh_next_counters(state)


def validate_topology_identity_integrity(
    state: TopologyEditorState,
    *,
    require_cross_layer_ids: bool = True,
) -> None:
    """Reject duplicate, dangling, or stale canonical topology identities."""

    source_layer_ids = [int(layer.layer_id) for layer in state.layer_]
    if any(layer_id <= 0 for layer_id in source_layer_ids):
        raise TopologyValidationError("Source layer IDs must be positive.")
    if len(source_layer_ids) != len(set(source_layer_ids)):
        raise TopologyValidationError("Topology contains duplicate source layer IDs.")

    cross_layer_ids = [
        int(definition.layer_id)
        for definition in state.cross_layer_definitions
        if int(definition.layer_id) > 0
    ]
    if require_cross_layer_ids and len(cross_layer_ids) != len(
        state.cross_layer_definitions
    ):
        raise TopologyValidationError(
            "Synthetic cross-layer IDs must be positive."
        )
    all_layer_ids = [*source_layer_ids, *cross_layer_ids]
    if len(all_layer_ids) != len(set(all_layer_ids)):
        raise TopologyValidationError("Topology contains duplicate layer IDs.")

    source_layer_keys = [_ensure_layer_key(layer) for layer in state.layer_]
    cross_layer_keys = [
        str(definition.layer_key or "").strip()
        for definition in state.cross_layer_definitions
    ]
    all_layer_keys = [*source_layer_keys, *cross_layer_keys]
    if any(not key for key in all_layer_keys):
        raise TopologyValidationError("Topology layer keys must be non-empty.")
    if len(all_layer_keys) != len(set(all_layer_keys)):
        raise TopologyValidationError("Topology contains duplicate layer keys.")

    nodes = all_nodes(state)
    node_ids = [str(node.id or "").strip() for node in nodes]
    if any(not node_id for node_id in node_ids):
        raise TopologyValidationError("Topology nodes must have non-empty IDs.")
    if len(node_ids) != len(set(node_ids)):
        raise TopologyValidationError("Topology contains duplicate element IDs.")
    node_lookup = {node.id: node for node in nodes}

    edge_ids = [str(edge.id or "").strip() for edge in all_edges(state)]
    if any(not edge_id for edge_id in edge_ids):
        raise TopologyValidationError("Topology edges must have non-empty IDs.")
    if len(edge_ids) != len(set(edge_ids)):
        raise TopologyValidationError("Topology contains duplicate edge IDs.")
    for edge in all_edges(state):
        if edge.source not in node_lookup or edge.target not in node_lookup:
            raise TopologyValidationError(
                f"Edge {edge.id!r} has a dangling endpoint."
            )

    agent_ids = {
        node.id for node in nodes if node_kind(node) == NODE_AGENT
    }
    generator_ids = {
        node.id for node in nodes if node_kind(node) == NODE_GENERATOR
    }
    if set(state.agent_descriptors) != agent_ids:
        raise TopologyValidationError(
            "Agent descriptor keys do not match live Agent IDs."
        )
    if set(state.generator_descriptors) != generator_ids:
        raise TopologyValidationError(
            "Generator descriptor keys do not match live Generator IDs."
        )
    for element_id, descriptor in {
        **state.agent_descriptors,
        **state.generator_descriptors,
    }.items():
        embedded_id = str(descriptor.get("id", element_id) or element_id)
        if embedded_id != element_id:
            raise TopologyValidationError(
                f"Descriptor identity mismatch for {element_id!r}."
            )

    valid_node_ids = set(node_ids)
    if not set(state.element_import_context).issubset(valid_node_ids):
        raise TopologyValidationError(
            "Element import context contains stale IDs."
        )
    layer_by_key = {
        _ensure_layer_key(layer): layer for layer in state.layer_
    }
    for layer in state.layer_:
        layer_node_ids = {node.id for node in layer.nodes}
        expected_node_form_ids = {
            node.id
            for node in layer.nodes
            if node_kind(node) in {NODE_AGENT, NODE_GENERATOR}
        }
        if set(layer.node_form) != expected_node_form_ids:
            raise TopologyValidationError(
                f"Layer {layer.layer_id} node forms do not match live elements."
            )
        expected_cluster_ids = {
            node.id
            for node in layer.nodes
            if node_kind(node) == NODE_CLUSTER
        }
        if set(layer.cluster_form) != expected_cluster_ids:
            raise TopologyValidationError(
                f"Layer {layer.layer_id} cluster forms do not match live Clusters."
            )
        for cluster_id, child_ids in layer.cluster_membership.items():
            if (
                cluster_id not in expected_cluster_ids
                or not set(child_ids).issubset(layer_node_ids)
                or any(
                    node_kind(node_lookup[child_id]) != NODE_AGENT
                    for child_id in child_ids
                )
            ):
                raise TopologyValidationError(
                    f"Layer {layer.layer_id} cluster membership contains stale IDs."
                )

    for definition in state.cross_layer_definitions:
        bottom = layer_by_key.get(definition.bottom_layer_key)
        top = layer_by_key.get(definition.top_layer_key)
        if bottom is None or top is None or bottom is top:
            raise TopologyValidationError(
                f"Cross-layer {definition.layer_key!r} has stale source keys."
            )
        participant_ids = {
            node.id for node in [*bottom.nodes, *top.nodes]
        }
        if not set(definition.participant_positions).issubset(
            participant_ids
        ):
            raise TopologyValidationError(
                f"Cross-layer {definition.layer_key!r} has stale participants."
            )

    definition_by_key = {
        definition.layer_key: definition
        for definition in state.cross_layer_definitions
    }
    source_key_by_layer_id = {
        layer.layer_id: _ensure_layer_key(layer) for layer in state.layer_
    }
    for edge in all_edges(state):
        if edge_kind(edge) != EDGE_CROSS_LAYER:
            continue
        definition_key = str(
            (edge.data or {}).get("synthetic_layer_key", "") or ""
        )
        if not definition_key:
            continue
        definition = definition_by_key.get(definition_key)
        if definition is None:
            raise TopologyValidationError(
                f"Cross-layer edge {edge.id!r} references a stale synthetic layer."
            )
        endpoint_layer_keys = {
            source_key_by_layer_id[node_layer_id(node_lookup[edge.source])],
            source_key_by_layer_id[node_layer_id(node_lookup[edge.target])],
        }
        definition_layer_keys = {
            definition.bottom_layer_key,
            definition.top_layer_key,
        }
        if endpoint_layer_keys != definition_layer_keys:
            raise TopologyValidationError(
                f"Cross-layer edge {edge.id!r} has stale participants."
            )

    expected_next_layer_id = _next_layer_id(state)
    if int(state.next_layer_id or 0) < expected_next_layer_id:
        raise TopologyValidationError("Next layer ID counter is stale.")
    canonical_suffixes = {
        prefix: _numeric_id_suffixes(prefix, valid_node_ids)
        for prefix in ("agent", "generator", "cluster")
    }
    if int(state.next_agent_id or 0) <= max(
        canonical_suffixes["agent"].values(),
        default=0,
    ):
        raise TopologyValidationError("Next Agent ID counter is stale.")
    if int(state.next_generator_id or 0) <= max(
        canonical_suffixes["generator"].values(),
        default=0,
    ):
        raise TopologyValidationError("Next Generator ID counter is stale.")
    if int(state.next_cluster_id or 0) <= max(
        canonical_suffixes["cluster"].values(),
        default=0,
    ):
        raise TopologyValidationError("Next Cluster ID counter is stale.")


def swap_layer_contents(
    state: TopologyEditorState,
    layer_a_id: int,
    layer_b_id: int,
) -> str:
    if int(layer_a_id) == int(layer_b_id):
        raise TopologyValidationError("Choose two different layers to swap.")
    layer_a = get_layer(state, int(layer_a_id))
    layer_b = get_layer(state, int(layer_b_id))

    layer_a.nodes, layer_b.nodes = layer_b.nodes, layer_a.nodes
    layer_a.edges, layer_b.edges = layer_b.edges, layer_a.edges
    layer_a.node_form, layer_b.node_form = layer_b.node_form, layer_a.node_form
    layer_a.cluster_membership, layer_b.cluster_membership = (
        layer_b.cluster_membership,
        layer_a.cluster_membership,
    )
    layer_a.cluster_form, layer_b.cluster_form = layer_b.cluster_form, layer_a.cluster_form
    layer_a.edge_metadata, layer_b.edge_metadata = layer_b.edge_metadata, layer_a.edge_metadata
    state.collapsed_by_layer[layer_a.layer_id], state.collapsed_by_layer[layer_b.layer_id] = (
        set(state.collapsed_by_layer.get(layer_b.layer_id, set())),
        set(state.collapsed_by_layer.get(layer_a.layer_id, set())),
    )

    for node in layer_a.nodes:
        set_node_layer_id(node, layer_a.layer_id)
    for node in layer_b.nodes:
        set_node_layer_id(node, layer_b.layer_id)

    # Before normalizing: it would prune participants that changed layers.
    _move_cross_layer_contents_for_swap(state, layer_a, layer_b)
    normalize_topology_editor_state(state)
    touch_topology(state)
    return f"Swapped contents of {layer_display_label(layer_a)} and {layer_display_label(layer_b)}."


def _move_cross_layer_contents_for_swap(
    state: TopologyEditorState,
    layer_a: layer_container,
    layer_b: layer_container,
) -> None:
    """Carry cross-layer definition contents across a layer-contents swap.

    A definition is the identity of one source-layer pair; its participant
    positions and the cross-layer edges tagged with it are its contents.
    After swapping A and B, what pair {A, C} held now spans {B, C}, so it
    moves to that pair's definition, created if missing. Identities stay
    with their pair, as the interface keys committed cross layers by pair.
    """

    key_a = _ensure_layer_key(layer_a)
    key_b = _ensure_layer_key(layer_b)
    swapped_key = {key_a: key_b, key_b: key_a}
    moves = []
    for definition in state.cross_layer_definitions:
        pair = _cross_layer_pair(definition)
        moved_pair = frozenset(swapped_key.get(key, key) for key in pair)
        if moved_pair != pair:
            moves.append(
                (definition, moved_pair, dict(definition.participant_positions))
            )
    if not moves:
        return

    layer_by_key = {_ensure_layer_key(layer): layer for layer in state.layer_}
    definition_by_pair = {
        _cross_layer_pair(definition): definition
        for definition in state.cross_layer_definitions
    }
    occupied_ids = {int(layer.layer_id) for layer in state.layer_} | {
        int(definition.layer_id)
        for definition in state.cross_layer_definitions
        if int(definition.layer_id) > 0
    }
    occupied_keys = {
        *layer_by_key,
        *(definition.layer_key for definition in state.cross_layer_definitions),
    }
    next_layer_id = max(occupied_ids, default=0) + 1

    # Every moving definition hands its contents on; collect before writing,
    # because two definitions can trade contents.
    for definition, _moved_pair, _participants in moves:
        definition.participant_positions = {}
    retagged_keys: dict[str, str] = {}
    for definition, moved_pair, participants in moves:
        target = definition_by_pair.get(moved_pair)
        if target is None:
            first_key, second_key = sorted(moved_pair)
            target = _new_cross_layer_definition(
                layer_by_key[first_key],
                layer_by_key[second_key],
                layer_id=next_layer_id,
                occupied_keys=occupied_keys,
                participant_positions={},
            )
            next_layer_id += 1
            state.cross_layer_definitions.append(target)
            definition_by_pair[moved_pair] = target
        target.participant_positions.update(participants)
        retagged_keys[definition.layer_key] = target.layer_key

    for edge in all_edges(state):
        tag = str((edge.data or {}).get("synthetic_layer_key", "") or "")
        if edge_kind(edge) == EDGE_CROSS_LAYER and tag in retagged_keys:
            edge.data = {**dict(edge.data or {}), "synthetic_layer_key": retagged_keys[tag]}


def _node_ids_removed_by_node_delete(state: TopologyEditorState, node_id: str) -> set[str]:
    node = get_node(state, node_id)
    if node_kind(node) != NODE_CLUSTER:
        return {node.id}
    layer = get_layer(state, node_layer_id(node))
    return {node.id, *cluster_child_ids(layer, node.id)}


def _prune_descriptor_state_for_removed_ids(state: TopologyEditorState, removed_ids: set[str]) -> None:
    for element_id in removed_ids:
        state.agent_descriptors.pop(element_id, None)
        state.generator_descriptors.pop(element_id, None)
        state.element_import_context.pop(element_id, None)
    for layer in state.layer_:
        for element_id in removed_ids:
            layer.node_form.pop(element_id, None)
            layer.cluster_form.pop(element_id, None)
            layer.cluster_membership.pop(element_id, None)
        layer.cluster_membership = {
            cluster_id: set(child_ids) - removed_ids
            for cluster_id, child_ids in layer.cluster_membership.items()
            if cluster_id not in removed_ids
        }
        layer.edge_metadata = {
            key: value
            for key, value in layer.edge_metadata.items()
            if "->" not in key
            or (
                key.split("->", 1)[0] not in removed_ids
                and key.split("->", 1)[1] not in removed_ids
            )
        }


def remove_node_cascade(state: TopologyEditorState, node_id: str) -> str:
    removed_ids = _node_ids_removed_by_node_delete(state, node_id)
    label = node_label(get_node(state, node_id))

    for layer in state.layer_:
        layer.nodes = [
            node for node in layer.nodes if node.id not in removed_ids
        ]
        layer.edges = [
            edge
            for edge in layer.edges
            if edge.source not in removed_ids and edge.target not in removed_ids
        ]
        state.collapsed_by_layer.setdefault(layer.layer_id, set()).difference_update(removed_ids)

    _prune_descriptor_state_for_removed_ids(state, removed_ids)
    if state.selected_element_id in removed_ids:
        state.selected_element_id = ""
    normalize_topology_editor_state(state)
    touch_topology(state)
    return f"Removed {label} ({', '.join(sorted(removed_ids))})."


def remove_layer(state: TopologyEditorState, layer_id: int) -> str:
    if len(state.layer_) <= 1:
        raise TopologyValidationError("Cannot remove the last remaining layer.")
    layer = get_layer(state, int(layer_id))
    removed_node_ids = {node.id for node in layer.nodes}
    removed_label = layer_display_label(layer)

    state.layer_ = [
        existing_layer
        for existing_layer in state.layer_
        if existing_layer.layer_id != layer.layer_id
    ]
    for existing_layer in state.layer_:
        existing_layer.edges = [
            edge
            for edge in existing_layer.edges
            if edge.source not in removed_node_ids and edge.target not in removed_node_ids
        ]
    _prune_descriptor_state_for_removed_ids(state, removed_node_ids)

    state.visible_layer_ids.discard(layer.layer_id)
    state.collapsed_by_layer.pop(layer.layer_id, None)
    if state.active_layer_id == layer.layer_id and state.layer_:
        state.active_layer_id = sorted(layer.layer_id for layer in state.layer_)[0]
    if state.selected_element_id in removed_node_ids:
        state.selected_element_id = ""

    normalize_topology_editor_state(state)
    touch_topology(state)
    return f"Removed {removed_label}."


def set_full_view(state: TopologyEditorState) -> None:
    state.visible_layer_ids = {layer.layer_id for layer in state.layer_}
    touch_topology(state)


def set_visible_layers(state: TopologyEditorState, layer_ids: list[int] | set[int]) -> None:
    valid_ids = {layer.layer_id for layer in state.layer_}
    requested = {int(layer_id) for layer_id in layer_ids}
    state.visible_layer_ids = requested & valid_ids
    if not state.visible_layer_ids and state.layer_:
        fallback = state.active_layer_id if state.active_layer_id in valid_ids else sorted(valid_ids)[0]
        state.visible_layer_ids = {fallback}
    normalize_topology_editor_state(state)
    touch_topology(state)


def cluster_layer_id_map(state: TopologyEditorState) -> dict[str, int]:
    """Return a fresh canonical source-cluster to source-layer identity map."""

    cluster_layers: dict[str, int] = {}
    for layer in state.layer_:
        layer_id = int(layer.layer_id)
        for node in layer.nodes:
            if node_kind(node) != NODE_CLUSTER:
                continue
            cluster_id = str(node.id)
            previous_layer_id = cluster_layers.get(cluster_id)
            if previous_layer_id is not None and previous_layer_id != layer_id:
                raise TopologyValidationError(
                    f"Cluster {cluster_id!r} exists on multiple source layers."
                )
            cluster_layers[cluster_id] = layer_id
    return cluster_layers


def cluster_options_across_layers(state: TopologyEditorState) -> list[str]:
    """List every canonical source cluster in deterministic layer/ID order."""

    cluster_layers = cluster_layer_id_map(state)
    return sorted(
        cluster_layers,
        key=lambda cluster_id: (cluster_layers[cluster_id], cluster_id),
    )


def _selector_text_with_id_disambiguation(
    state: TopologyEditorState,
    node: StreamlitFlowNode,
    base_for: Callable[[StreamlitFlowNode], str],
) -> str:
    """Show the ID next to the name while a rival node reads identically."""

    text = base_for(node)
    for other in all_nodes(state):
        if other.id != node.id and base_for(other) == text:
            return f"{text} ({node.id})"
    return text


def _layer_qualified_node_label(
    state: TopologyEditorState,
    node: StreamlitFlowNode,
) -> str:
    return _selector_text_with_id_disambiguation(
        state,
        node,
        lambda item: f"Layer {int(node_layer_id(item))} · {node_display_label(item)}",
    )


def option_label_formatter(
    state: TopologyEditorState,
    option_ids: Any,
    label_for_node: Callable[[TopologyEditorState, StreamlitFlowNode], str],
    fallback: Callable[[TopologyEditorState, str], str],
) -> Callable[[str], str]:
    """Label one widget's options from a single node lookup.

    Streamlit formats each option several times while creating the widget,
    and a per-option ``get_node`` rebuilds the whole node map every time.
    Build the formatter in the function that creates its widget: Streamlit
    formats options only during that call and every topology edit reruns, so
    the map never outlives the state it was read from. Never store or share
    it across fragments. Ids outside the map use ``fallback`` on live state.
    """

    lookup = node_by_id(state)
    labels = {
        option_id: label_for_node(state, lookup[option_id])
        for option_id in option_ids
        if option_id in lookup
    }

    def format_option(option_id: str) -> str:
        label = labels.get(option_id)
        return label if label is not None else fallback(state, option_id)

    return format_option


def cluster_visibility_option_label(
    state: TopologyEditorState,
    cluster_id: str,
) -> str:
    """Show the canvas cluster name with a source-layer qualifier."""

    return _layer_qualified_node_label(state, get_node(state, cluster_id))


def apply_cluster_visibility_across_layers(
    state: TopologyEditorState,
    collapsed_cluster_ids: list[str] | set[str] | tuple[str, ...],
) -> bool:
    """Apply one complete staged collapsed-cluster set across source layers."""

    cluster_layers = cluster_layer_id_map(state)
    next_collapsed_by_layer = {
        int(layer.layer_id): set()
        for layer in state.layer_
    }
    for cluster_id in _unique_strings(collapsed_cluster_ids):
        layer_id = cluster_layers.get(cluster_id)
        if layer_id is not None:
            next_collapsed_by_layer[layer_id].add(cluster_id)

    current_collapsed_by_layer = {
        int(layer.layer_id): {
            cluster_id
            for cluster_id in set(
                state.collapsed_by_layer.get(int(layer.layer_id), set())
            )
            if cluster_layers.get(cluster_id) == int(layer.layer_id)
        }
        for layer in state.layer_
    }
    changed = next_collapsed_by_layer != current_collapsed_by_layer
    state.collapsed_by_layer = next_collapsed_by_layer
    if changed:
        touch_topology(state)
    return changed


def update_cluster_visibility_view(
    state: TopologyEditorState,
    collapsed_cluster_ids: list[str],
    *,
    sync_view: Callable[[TopologyEditorState], None] | None = None,
) -> bool:
    """Commit only visibility; the embedding callback atomically syncs mirrors.

    No nodes, edges, descriptors or editing selections are copied or changed.
    The callback must restore its own view mirrors if it raises.
    """
    previous = {key: set(value) for key, value in state.collapsed_by_layer.items()}
    try:
        changed = apply_cluster_visibility_across_layers(state, collapsed_cluster_ids)
        if changed and sync_view is not None:
            sync_view(state)
        return changed
    except Exception:
        state.collapsed_by_layer = previous
        touch_topology(state)
        raise


def validate_edge_endpoints(
    state: TopologyEditorState,
    source_id: str,
    target_id: str,
    *,
    kind: str,
    must_be_new: bool,
    must_exist: bool,
    require_visible: bool,
) -> tuple[StreamlitFlowNode, StreamlitFlowNode]:
    source_id = str(source_id or "").strip()
    target_id = str(target_id or "").strip()
    if not source_id:
        raise TopologyValidationError("Source node is required.")
    if not target_id:
        raise TopologyValidationError("Target node is required.")
    if source_id == target_id:
        raise TopologyValidationError("Source and target must be different nodes.")

    source = get_node(state, source_id)
    target = get_node(state, target_id)

    if require_visible and (
        not is_node_visible(state, source.id)
        or not is_node_visible(state, target.id)
    ):
        raise TopologyValidationError("Both endpoints must be visible in the current view.")

    pair_exists = edge_exists(state, source.id, target.id, kind=kind)
    any_pair_exists = edge_exists(state, source.id, target.id)
    if must_be_new and any_pair_exists:
        raise TopologyValidationError(f"Edge already exists: {source.id} -> {target.id}")
    if must_exist and not pair_exists:
        raise TopologyValidationError(f"Edge does not exist: {source.id} -> {target.id}")

    return source, target


def _edge_kind_for_nodes(source: StreamlitFlowNode, target: StreamlitFlowNode) -> str:
    if node_layer_id(source) == node_layer_id(target):
        return EDGE_WITHIN_LAYER
    return EDGE_CROSS_LAYER


def add_directed_edge(
    state: TopologyEditorState,
    source_id: str,
    target_id: str,
    *,
    require_visible: bool = True,
) -> str:
    source, target = validate_edge_endpoints(
        state,
        source_id,
        target_id,
        kind=EDGE_WITHIN_LAYER,
        must_be_new=False,
        must_exist=False,
        require_visible=require_visible,
    )
    if edge_exists(state, source.id, target.id):
        raise TopologyValidationError(f"Edge already exists: {source.id} -> {target.id}")
    kind = _edge_kind_for_nodes(source, target)
    layer = get_layer(state, node_layer_id(source))
    layer.edges.append(make_edge(source.id, target.id, kind))
    normalize_topology_editor_state(state)
    touch_topology(state)
    if kind == EDGE_CROSS_LAYER:
        return f"Added cross-layer edge: {source.id} -> {target.id}"
    return f"Added directed edge: {source.id} -> {target.id}"


def remove_directed_edge(
    state: TopologyEditorState,
    source_id: str,
    target_id: str,
    *,
    require_visible: bool = True,
) -> str:
    source, target = validate_edge_endpoints(
        state,
        source_id,
        target_id,
        kind=EDGE_WITHIN_LAYER,
        must_be_new=False,
        must_exist=False,
        require_visible=require_visible,
    )
    edge_to_remove = next(
        (
            edge
            for edge in all_edges(state)
            if edge.source == source.id
            and edge.target == target.id
            and edge_kind(edge) != EDGE_CLUSTER_MEMBERSHIP
        ),
        None,
    )
    if edge_to_remove is None:
        raise TopologyValidationError(f"Edge does not exist: {source.id} -> {target.id}")

    layer = get_layer(state, node_layer_id(source))
    layer.edges = [
        edge
        for edge in layer.edges
        if not (
            edge.source == source.id
            and edge.target == target.id
            and edge_kind(edge) == edge_kind(edge_to_remove)
        )
    ]
    normalize_topology_editor_state(state)
    touch_topology(state)
    if edge_kind(edge_to_remove) == EDGE_CROSS_LAYER:
        return f"Removed cross-layer edge: {source.id} -> {target.id}"
    return f"Removed directed edge: {source.id} -> {target.id}"


def _unique_strings(values: Any) -> list[str]:
    if values is None or isinstance(values, (str, bytes)):
        raw_values = [values] if values is not None else []
    else:
        try:
            raw_values = list(values)
        except TypeError:
            raw_values = [values]
    normalized: list[str] = []
    seen: set[str] = set()
    for value in raw_values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
    return normalized


def _unique_ints(values: Any) -> list[int]:
    normalized: list[int] = []
    seen: set[int] = set()
    if values is None or isinstance(values, (str, bytes)):
        raw_values = [values] if values is not None else []
    else:
        try:
            raw_values = list(values)
        except TypeError:
            raw_values = [values]
    for value in raw_values:
        try:
            item = int(value)
        except (TypeError, ValueError):
            continue
        if item in seen:
            continue
        seen.add(item)
        normalized.append(item)
    return normalized


def _edge_option_key(source_id: Any, target_id: Any) -> str:
    return f"{source_id}->{target_id}"


def _edge_key_parts(edge_key: Any) -> tuple[str, str] | None:
    text = str(edge_key or "").strip()
    if "->" not in text:
        return None
    source_id, target_id = text.split("->", 1)
    source_id = source_id.strip()
    target_id = target_id.strip()
    if not source_id or not target_id:
        return None
    return source_id, target_id


def directed_edge_option_keys(
    state: TopologyEditorState,
    *,
    visible_only: bool = True,
) -> list[str]:
    edges = visible_edges(state) if visible_only else all_edges(state)
    return sorted(
        _edge_option_key(edge.source, edge.target)
        for edge in edges
        if edge_kind(edge) != EDGE_CLUSTER_MEMBERSHIP
    )


def preview_batch_add_directed_edges(
    state: TopologyEditorState,
    source_ids: Any,
    target_ids: Any,
    *,
    require_visible: bool = True,
) -> dict[str, Any]:
    sources = _unique_strings(source_ids)
    targets = _unique_strings(target_ids)
    visible_ids = visible_node_ids(state) if require_visible else set(node_by_id(state))
    new_pairs: list[tuple[str, str]] = []
    skipped_self: list[tuple[str, str]] = []
    skipped_existing: list[tuple[str, str]] = []
    skipped_missing: list[tuple[str, str]] = []

    for source_id in sources:
        for target_id in targets:
            if source_id == target_id:
                skipped_self.append((source_id, target_id))
                continue
            if source_id not in visible_ids or target_id not in visible_ids:
                skipped_missing.append((source_id, target_id))
                continue
            if edge_exists(state, source_id, target_id):
                skipped_existing.append((source_id, target_id))
                continue
            new_pairs.append((source_id, target_id))

    return {
        "source_count": len(sources),
        "target_count": len(targets),
        "new_pairs": new_pairs,
        "skipped_self": skipped_self,
        "skipped_existing": skipped_existing,
        "skipped_missing": skipped_missing,
    }


def batch_add_directed_edges(
    state: TopologyEditorState,
    source_ids: Any,
    target_ids: Any,
    *,
    require_visible: bool = True,
) -> dict[str, Any]:
    plan = preview_batch_add_directed_edges(
        state,
        source_ids,
        target_ids,
        require_visible=require_visible,
    )
    added_messages: list[str] = []
    errors: list[str] = []
    for source_id, target_id in plan["new_pairs"]:
        try:
            added_messages.append(
                add_directed_edge(
                    state,
                    source_id,
                    target_id,
                    require_visible=require_visible,
                )
            )
        except TopologyValidationError as exc:
            errors.append(str(exc))

    added_count = len(added_messages)
    skipped_count = (
        len(plan["skipped_self"])
        + len(plan["skipped_existing"])
        + len(plan["skipped_missing"])
    )
    message_parts = [f"Added {added_count} directed edge(s)."]
    if skipped_count:
        message_parts.append(f"Skipped {skipped_count}.")
    if errors:
        message_parts.append(f"Failed {len(errors)}.")
    return {
        **plan,
        "changed": added_count > 0,
        "added_count": added_count,
        "skipped_count": skipped_count,
        "errors": errors,
        "messages": added_messages,
        "message": " ".join(message_parts),
    }


def batch_remove_directed_edges(
    state: TopologyEditorState,
    edge_keys: Any,
    *,
    require_visible: bool = True,
) -> dict[str, Any]:
    requested_keys = _unique_strings(edge_keys)
    valid_keys = set(directed_edge_option_keys(state, visible_only=require_visible))
    removed_messages: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []

    for edge_key in requested_keys:
        if edge_key not in valid_keys:
            skipped.append(edge_key)
            continue
        parts = _edge_key_parts(edge_key)
        if parts is None:
            skipped.append(edge_key)
            continue
        source_id, target_id = parts
        try:
            removed_messages.append(
                remove_directed_edge(
                    state,
                    source_id,
                    target_id,
                    require_visible=require_visible,
                )
            )
        except TopologyValidationError as exc:
            errors.append(str(exc))

    removed_count = len(removed_messages)
    message_parts = [f"Removed {removed_count} directed edge(s)."]
    if skipped:
        message_parts.append(f"Skipped {len(skipped)}.")
    if errors:
        message_parts.append(f"Failed {len(errors)}.")
    return {
        "changed": removed_count > 0,
        "removed_count": removed_count,
        "skipped": skipped,
        "errors": errors,
        "messages": removed_messages,
        "message": " ".join(message_parts),
    }


def child_agents_for_cluster(state: TopologyEditorState, cluster_id: str) -> list[StreamlitFlowNode]:
    cluster = get_node(state, cluster_id)
    layer = get_layer(state, node_layer_id(cluster))
    child_ids = cluster_child_ids(layer, cluster_id)
    lookup = node_by_id(state)
    return [
        lookup[child_id]
        for child_id in child_ids
        if child_id in lookup and node_kind(lookup[child_id]) == NODE_AGENT
    ]


def batch_remove_nodes(state: TopologyEditorState, node_ids: Any) -> dict[str, Any]:
    requested_ids = _unique_strings(node_ids)
    lookup = node_by_id(state)
    selected_cluster_child_ids: set[str] = set()
    valid_requested: list[str] = []
    skipped: list[str] = []

    for node_id in requested_ids:
        if node_id not in lookup:
            skipped.append(node_id)
            continue
        valid_requested.append(node_id)
        node = lookup[node_id]
        if node_kind(node) == NODE_CLUSTER:
            selected_cluster_child_ids.update(
                child.id for child in child_agents_for_cluster(state, node_id)
            )

    removal_ids = [
        node_id
        for node_id in valid_requested
        if node_id not in selected_cluster_child_ids
    ]
    removal_ids.sort(
        key=lambda node_id: (
            0 if node_kind(get_node(state, node_id)) == NODE_CLUSTER else 1,
            node_layer_id(get_node(state, node_id)),
            node_id,
        )
    )

    removed_messages: list[str] = []
    errors: list[str] = []
    for node_id in removal_ids:
        if node_id not in node_by_id(state):
            skipped.append(node_id)
            continue
        try:
            removed_messages.append(remove_node_cascade(state, node_id))
        except TopologyValidationError as exc:
            errors.append(str(exc))

    removed_count = len(removed_messages)
    deduped_count = len(valid_requested) - len(removal_ids)
    message_parts = [f"Removed {removed_count} selected element(s)."]
    if deduped_count:
        message_parts.append(f"Deduplicated {deduped_count} cluster child selection(s).")
    if skipped:
        message_parts.append(f"Skipped {len(skipped)}.")
    if errors:
        message_parts.append(f"Failed {len(errors)}.")
    return {
        "changed": removed_count > 0,
        "removed_count": removed_count,
        "deduped_count": deduped_count,
        "skipped": skipped,
        "errors": errors,
        "messages": removed_messages,
        "message": " ".join(message_parts),
    }


def batch_remove_layers(state: TopologyEditorState, layer_ids: Any) -> dict[str, Any]:
    requested_ids = _unique_ints(layer_ids)
    existing_ids = {layer.layer_id for layer in state.layer_}
    valid_ids = [layer_id for layer_id in requested_ids if layer_id in existing_ids]
    skipped = [str(layer_id) for layer_id in requested_ids if layer_id not in existing_ids]
    if not valid_ids:
        return {
            "changed": False,
            "removed_count": 0,
            "skipped": skipped,
            "errors": [],
            "messages": [],
            "message": "Removed 0 layer(s).",
        }
    if len(existing_ids - set(valid_ids)) < 1:
        raise TopologyValidationError("Cannot remove every layer.")

    removed_messages: list[str] = []
    errors: list[str] = []
    for layer_id in sorted(valid_ids, reverse=True):
        try:
            removed_messages.append(remove_layer(state, layer_id))
        except TopologyValidationError as exc:
            errors.append(str(exc))

    removed_count = len(removed_messages)
    message_parts = [f"Removed {removed_count} layer(s)."]
    if skipped:
        message_parts.append(f"Skipped {len(skipped)}.")
    if errors:
        message_parts.append(f"Failed {len(errors)}.")
    return {
        "changed": removed_count > 0,
        "removed_count": removed_count,
        "skipped": skipped,
        "errors": errors,
        "messages": removed_messages,
        "message": " ".join(message_parts),
    }


_IDENTIFIER_TOKEN_CHARACTERS = r"A-Za-z0-9_.-"


def _deep_remap_identifiers(value: Any, replacements: dict[str, str]) -> Any:
    """Deep-copy a value while replacing exact canonical identifier tokens."""

    normalized = {
        str(source): str(target)
        for source, target in replacements.items()
        if str(source) and str(source) != str(target)
    }
    if not normalized:
        return deepcopy(value)
    ordered = sorted(normalized, key=len, reverse=True)
    pattern = re.compile(
        rf"(?<![{_IDENTIFIER_TOKEN_CHARACTERS}])"
        rf"(?:{'|'.join(re.escape(item) for item in ordered)})"
        rf"(?![{_IDENTIFIER_TOKEN_CHARACTERS}])"
    )

    def remap(current: Any) -> Any:
        if isinstance(current, str):
            if current in normalized:
                return normalized[current]
            return pattern.sub(
                lambda match: normalized[match.group(0)],
                current,
            )
        if isinstance(current, dict):
            return {
                remap(key): remap(item)
                for key, item in current.items()
            }
        if isinstance(current, list):
            return [remap(item) for item in current]
        if isinstance(current, tuple):
            return tuple(remap(item) for item in current)
        if isinstance(current, set):
            return {remap(item) for item in current}
        return deepcopy(current)

    return remap(value)


def _next_unique_layer_key(
    source_key: str,
    new_layer_id: int,
    occupied_keys: set[str],
) -> str:
    base = f"{str(source_key or 'layer')}__copy__{int(new_layer_id)}"
    candidate = base
    suffix = 2
    while candidate in occupied_keys:
        candidate = f"{base}__{suffix}"
        suffix += 1
    occupied_keys.add(candidate)
    return candidate


def next_copy_label(source_name: str, occupied_labels: set[str]) -> str:
    """First free ``_copy`` name for one duplicated element."""

    base = f"{str(source_name or '').strip()}_copy"
    candidate = base
    suffix = 2
    while candidate in occupied_labels:
        candidate = f"{base}_{suffix}"
        suffix += 1
    occupied_labels.add(candidate)
    return candidate


def _next_unique_edge_id(
    source_id: str,
    target_id: str,
    kind: str,
    occupied_ids: set[str],
) -> str:
    base = _edge_id(source_id, target_id, kind)
    candidate = base
    suffix = 2
    while candidate in occupied_ids:
        candidate = f"{base}-{suffix}"
        suffix += 1
    occupied_ids.add(candidate)
    return candidate


def _cross_layer_pair(definition: CrossLayerDefinition) -> frozenset[str]:
    return frozenset((definition.bottom_layer_key, definition.top_layer_key))


def _new_cross_layer_definition(
    layer_a: layer_container,
    layer_b: layer_container,
    *,
    layer_id: int,
    occupied_keys: set[str],
    requested_key: str = "",
    participant_positions: dict[str, tuple[float, float]] | None = None,
) -> CrossLayerDefinition:
    """Build the definition for one source-layer pair; the lower ID is bottom.

    Claims a free key in ``occupied_keys``. Without ``participant_positions``
    every node of both layers participates at its current position.
    """

    if layer_a.layer_id <= layer_b.layer_id:
        bottom_layer, top_layer = layer_a, layer_b
    else:
        bottom_layer, top_layer = layer_b, layer_a
    bottom_key = _ensure_layer_key(bottom_layer)
    top_key = _ensure_layer_key(top_layer)
    synthetic_key = requested_key or f"cross__{bottom_key}__to__{top_key}"
    if synthetic_key in occupied_keys:
        base = synthetic_key
        suffix = 2
        while synthetic_key in occupied_keys:
            synthetic_key = f"{base}__{suffix}"
            suffix += 1
    occupied_keys.add(synthetic_key)
    if participant_positions is None:
        participant_positions = {
            node.id: node_xy(node)
            for node in [*bottom_layer.nodes, *top_layer.nodes]
        }
    return CrossLayerDefinition(
        layer_id=layer_id,
        layer_key=synthetic_key,
        bottom_layer_key=bottom_key,
        top_layer_key=top_key,
        layer_label=f"Cross {bottom_key} -> {top_key}",
        layer_meta={
            "synthetic_layer_key": synthetic_key,
            "bottom_layer_key": bottom_key,
            "top_layer_key": top_key,
            "source_system": "topology_plotly_editor",
            "cross_layer_origin": "source_derived",
            "cross_layer_sync_policy": "explicit",
        },
        participant_positions=participant_positions,
    )


def _materialize_cross_layer_definitions(
    state: TopologyEditorState,
) -> None:
    """Ensure every authored cross-layer pair has a stable definition."""

    normalize_topology_editor_state(state)
    layer_lookup = layer_by_id(state)
    layer_key_by_id = {
        layer.layer_id: _ensure_layer_key(layer)
        for layer in state.layer_
    }
    occupied_ids = {
        int(layer.layer_id) for layer in state.layer_
    } | {
        int(definition.layer_id)
        for definition in state.cross_layer_definitions
        if int(definition.layer_id) > 0
    }
    occupied_keys = {
        *layer_key_by_id.values(),
        *(
            definition.layer_key
            for definition in state.cross_layer_definitions
        ),
    }

    next_layer_id = max(occupied_ids, default=0) + 1
    for definition in state.cross_layer_definitions:
        if int(definition.layer_id) <= 0:
            while next_layer_id in occupied_ids:
                next_layer_id += 1
            definition.layer_id = next_layer_id
            occupied_ids.add(next_layer_id)
            next_layer_id += 1

    definition_by_key = {
        definition.layer_key: definition
        for definition in state.cross_layer_definitions
    }
    definition_by_pair = {
        frozenset(
            (definition.bottom_layer_key, definition.top_layer_key)
        ): definition
        for definition in state.cross_layer_definitions
    }
    node_lookup = node_by_id(state)
    for edge in all_edges(state):
        if edge_kind(edge) != EDGE_CROSS_LAYER:
            continue
        source = node_lookup.get(str(edge.source))
        target = node_lookup.get(str(edge.target))
        if source is None or target is None:
            continue
        source_layer = layer_lookup.get(node_layer_id(source))
        target_layer = layer_lookup.get(node_layer_id(target))
        if source_layer is None or target_layer is None or source_layer is target_layer:
            continue
        source_key = layer_key_by_id[source_layer.layer_id]
        target_key = layer_key_by_id[target_layer.layer_id]
        requested_key = str(
            (edge.data or {}).get("synthetic_layer_key", "") or ""
        )
        definition = definition_by_key.get(requested_key) or definition_by_pair.get(
            frozenset((source_key, target_key))
        )
        if definition is None:
            while next_layer_id in occupied_ids:
                next_layer_id += 1
            definition = _new_cross_layer_definition(
                source_layer,
                target_layer,
                layer_id=next_layer_id,
                occupied_keys=occupied_keys,
                requested_key=requested_key,
            )
            state.cross_layer_definitions.append(definition)
            definition_by_key[definition.layer_key] = definition
            definition_by_pair[_cross_layer_pair(definition)] = definition
            occupied_ids.add(next_layer_id)
            next_layer_id += 1
        edge.data = {
            **dict(edge.data or {}),
            "edge_kind": EDGE_CROSS_LAYER,
            "synthetic_layer_key": definition.layer_key,
        }
    normalize_topology_editor_state(state)


def duplicate_layers(
    state: TopologyEditorState,
    layer_ids: Any,
) -> dict[str, Any]:
    """Atomically duplicate selected source layers and their induced graph."""

    requested_ids = _unique_ints(layer_ids)
    existing_ids = {int(layer.layer_id) for layer in state.layer_}
    valid_ids = [layer_id for layer_id in requested_ids if layer_id in existing_ids]
    skipped = [
        str(layer_id) for layer_id in requested_ids if layer_id not in existing_ids
    ]
    if not valid_ids:
        return {
            "changed": False,
            "duplicated_layer_count": 0,
            "duplicated_cross_layer_count": 0,
            "duplicated_element_count": 0,
            "duplicated_relationship_count": 0,
            "layer_id_map": {},
            "layer_key_map": {},
            "synthetic_layer_id_map": {},
            "synthetic_layer_key_map": {},
            "element_id_map": {},
            "edge_id_map": {},
            "skipped": skipped,
            "errors": [],
            "message": "Duplicated 0 layers.",
        }

    candidate = deepcopy(state)
    validate_topology_identity_integrity(
        candidate,
        require_cross_layer_ids=False,
    )
    normalize_topology_editor_state(candidate)
    _materialize_cross_layer_definitions(candidate)
    validate_topology_identity_integrity(candidate)

    selected_ids = set(valid_ids)
    selected_layers = [
        layer
        for layer in sorted(candidate.layer_, key=lambda item: item.layer_id)
        if layer.layer_id in selected_ids
    ]
    selected_node_ids = {
        node.id for layer in selected_layers for node in layer.nodes
    }
    node_lookup = node_by_id(candidate)

    occupied_layer_keys = {
        *(_ensure_layer_key(layer) for layer in candidate.layer_),
        *(definition.layer_key for definition in candidate.cross_layer_definitions),
    }
    layer_id_map: dict[int, int] = {}
    layer_key_map: dict[str, str] = {}
    for source_layer in selected_layers:
        new_layer_id = _next_layer_id(candidate)
        while new_layer_id in set(layer_id_map.values()):
            new_layer_id += 1
        layer_id_map[source_layer.layer_id] = new_layer_id
        layer_key_map[_ensure_layer_key(source_layer)] = _next_unique_layer_key(
            _ensure_layer_key(source_layer),
            new_layer_id,
            occupied_layer_keys,
        )
        candidate.next_layer_id = new_layer_id + 1

    element_id_map: dict[str, str] = {}
    for source_layer in selected_layers:
        for node in source_layer.nodes:
            kind = node_kind(node)
            if kind == NODE_AGENT:
                new_id = _new_agent_id(candidate)
            elif kind == NODE_GENERATOR:
                new_id = _new_generator_id(candidate)
            elif kind == NODE_CLUSTER:
                new_id = _new_cluster_id(candidate)
            else:
                raise TopologyValidationError(
                    f"Unsupported duplicated element kind: {kind}"
                )
            element_id_map[node.id] = new_id

    selected_cross_definitions = [
        definition
        for definition in candidate.cross_layer_definitions
        if definition.bottom_layer_key in layer_key_map
        and definition.top_layer_key in layer_key_map
    ]
    synthetic_layer_id_map: dict[int, int] = {}
    synthetic_layer_key_map: dict[str, str] = {}
    for definition in selected_cross_definitions:
        new_layer_id = _next_layer_id(candidate)
        while new_layer_id in {
            *layer_id_map.values(),
            *synthetic_layer_id_map.values(),
        }:
            new_layer_id += 1
        new_bottom_key = layer_key_map[definition.bottom_layer_key]
        new_top_key = layer_key_map[definition.top_layer_key]
        base_key = f"cross__{new_bottom_key}__to__{new_top_key}"
        new_key = base_key
        suffix = 2
        while new_key in occupied_layer_keys:
            new_key = f"{base_key}__{suffix}"
            suffix += 1
        occupied_layer_keys.add(new_key)
        synthetic_layer_id_map[int(definition.layer_id)] = new_layer_id
        synthetic_layer_key_map[definition.layer_key] = new_key
        candidate.next_layer_id = new_layer_id + 1

    eligible_edges: list[tuple[layer_container, StreamlitFlowEdge]] = []
    for source_layer in selected_layers:
        for edge in source_layer.edges:
            source = node_lookup.get(str(edge.source))
            target = node_lookup.get(str(edge.target))
            if source is None or target is None:
                continue
            if edge_kind(edge) == EDGE_CROSS_LAYER:
                if (
                    node_layer_id(source) not in selected_ids
                    or node_layer_id(target) not in selected_ids
                ):
                    continue
            elif edge.source not in selected_node_ids or edge.target not in selected_node_ids:
                continue
            eligible_edges.append((source_layer, edge))

    occupied_edge_ids = {edge.id for edge in all_edges(candidate)}
    edge_id_map: dict[str, str] = {}
    for _source_layer, edge in eligible_edges:
        if edge.id in edge_id_map:
            raise TopologyValidationError(
                f"Cannot duplicate ambiguous edge ID {edge.id!r}."
            )
        edge_id_map[edge.id] = _next_unique_edge_id(
            element_id_map[edge.source],
            element_id_map[edge.target],
            edge_kind(edge),
            occupied_edge_ids,
        )

    text_replacements = {
        **element_id_map,
        **layer_key_map,
        **synthetic_layer_key_map,
        **edge_id_map,
    }
    eligible_edges_by_layer: dict[int, list[StreamlitFlowEdge]] = {}
    for source_layer, edge in eligible_edges:
        eligible_edges_by_layer.setdefault(source_layer.layer_id, []).append(edge)

    occupied_labels = {
        node_display_label(node) for node in all_nodes(candidate)
    }
    cloned_layers: list[layer_container] = []
    for source_layer in selected_layers:
        new_layer_id = layer_id_map[source_layer.layer_id]
        cloned_nodes: list[StreamlitFlowNode] = []
        for source_node in source_layer.nodes:
            cloned_node = _clone_node(source_node)
            cloned_node.id = element_id_map[source_node.id]
            cloned_node.data = _deep_remap_identifiers(
                cloned_node.data,
                text_replacements,
            )
            source_name = node_label(source_node).strip() or source_node.id
            copy_name = _deep_remap_identifiers(
                next_copy_label(source_name, occupied_labels),
                text_replacements,
            )
            set_node_label(cloned_node, copy_name)
            set_node_layer_id(cloned_node, new_layer_id)
            set_node_kind(cloned_node, node_kind(source_node))
            cloned_node.selected = False
            cloned_nodes.append(cloned_node)

        cloned_edges: list[StreamlitFlowEdge] = []
        copied_old_edge_keys: set[str] = set()
        for source_edge in eligible_edges_by_layer.get(source_layer.layer_id, []):
            cloned_edge = _clone_edge(source_edge)
            cloned_edge.id = edge_id_map[source_edge.id]
            cloned_edge.source = element_id_map[source_edge.source]
            cloned_edge.target = element_id_map[source_edge.target]
            cloned_edge.data = _deep_remap_identifiers(
                cloned_edge.data,
                text_replacements,
            )
            set_edge_kind(cloned_edge, edge_kind(source_edge))
            cloned_edges.append(cloned_edge)
            copied_old_edge_keys.add(
                f"{source_edge.source}->{source_edge.target}"
            )

        cloned_edge_metadata: dict[str, dict[str, Any]] = {}
        for metadata_key, metadata_value in source_layer.edge_metadata.items():
            if "->" in metadata_key and metadata_key not in copied_old_edge_keys:
                continue
            new_key = _deep_remap_identifiers(
                metadata_key,
                text_replacements,
            )
            cloned_edge_metadata[str(new_key)] = _deep_remap_identifiers(
                metadata_value,
                text_replacements,
            )

        cloned_layer = layer_container(
            layer_id=new_layer_id,
            nodes=cloned_nodes,
            edges=cloned_edges,
            node_form=_deep_remap_identifiers(
                source_layer.node_form,
                text_replacements,
            ),
            cluster_membership=_deep_remap_identifiers(
                source_layer.cluster_membership,
                text_replacements,
            ),
            cluster_form=_deep_remap_identifiers(
                source_layer.cluster_form,
                text_replacements,
            ),
            layer_kind=str(source_layer.layer_kind or "manual"),
            layer_key=layer_key_map[_ensure_layer_key(source_layer)],
            layer_label=_deep_remap_identifiers(
                source_layer.layer_label,
                text_replacements,
            ),
            edge_metadata=cloned_edge_metadata,
            layer_meta=_deep_remap_identifiers(
                source_layer.layer_meta,
                text_replacements,
            ),
        )
        cloned_layers.append(cloned_layer)
        candidate.collapsed_by_layer[new_layer_id] = {
            element_id_map[cluster_id]
            for cluster_id in candidate.collapsed_by_layer.get(
                source_layer.layer_id,
                set(),
            )
            if cluster_id in element_id_map
        }

    for old_element_id, new_element_id in element_id_map.items():
        source_node = node_lookup[old_element_id]
        if node_kind(source_node) == NODE_AGENT:
            descriptor = _deep_remap_identifiers(
                candidate.agent_descriptors[old_element_id],
                text_replacements,
            )
            descriptor["id"] = new_element_id
            candidate.agent_descriptors[new_element_id] = descriptor
        elif node_kind(source_node) == NODE_GENERATOR:
            descriptor = _deep_remap_identifiers(
                candidate.generator_descriptors[old_element_id],
                text_replacements,
            )
            descriptor["id"] = new_element_id
            candidate.generator_descriptors[new_element_id] = descriptor
        if old_element_id in candidate.element_import_context:
            candidate.element_import_context[new_element_id] = (
                _deep_remap_identifiers(
                    candidate.element_import_context[old_element_id],
                    text_replacements,
                )
            )

    cloned_cross_definitions: list[CrossLayerDefinition] = []
    for definition in selected_cross_definitions:
        new_key = synthetic_layer_key_map[definition.layer_key]
        cloned_definition = CrossLayerDefinition(
            layer_id=synthetic_layer_id_map[int(definition.layer_id)],
            layer_key=new_key,
            bottom_layer_key=layer_key_map[definition.bottom_layer_key],
            top_layer_key=layer_key_map[definition.top_layer_key],
            layer_label=_deep_remap_identifiers(
                definition.layer_label,
                text_replacements,
            ),
            layer_meta=_deep_remap_identifiers(
                definition.layer_meta,
                text_replacements,
            ),
            participant_positions={
                element_id_map[element_id]: (
                    float(position[0]),
                    float(position[1]),
                )
                for element_id, position in definition.participant_positions.items()
                if element_id in element_id_map
            },
        )
        cloned_definition.layer_meta.update(
            {
                "synthetic_layer_key": new_key,
                "bottom_layer_key": cloned_definition.bottom_layer_key,
                "top_layer_key": cloned_definition.top_layer_key,
            }
        )
        cloned_cross_definitions.append(cloned_definition)

    copied_structural_payload = {
        "layers": [asdict(layer) for layer in cloned_layers],
        "cross_layers": [
            asdict(definition) for definition in cloned_cross_definitions
        ],
        "agent_descriptors": {
            new_element_id: candidate.agent_descriptors[new_element_id]
            for old_element_id, new_element_id in element_id_map.items()
            if old_element_id in candidate.agent_descriptors
        },
        "generator_descriptors": {
            new_element_id: candidate.generator_descriptors[new_element_id]
            for old_element_id, new_element_id in element_id_map.items()
            if old_element_id in candidate.generator_descriptors
        },
        "element_import_context": {
            new_element_id: candidate.element_import_context[new_element_id]
            for old_element_id, new_element_id in element_id_map.items()
            if old_element_id in candidate.element_import_context
        },
    }
    if (
        _deep_remap_identifiers(
            copied_structural_payload,
            text_replacements,
        )
        != copied_structural_payload
    ):
        raise TopologyValidationError(
            "Copied topology contains stale mapped identifiers."
        )

    candidate.layer_.extend(cloned_layers)
    candidate.cross_layer_definitions.extend(cloned_cross_definitions)
    candidate.visible_layer_ids.update(layer_id_map.values())
    if candidate.selected_element_id in element_id_map:
        candidate.selected_element_id = element_id_map[
            candidate.selected_element_id
        ]
        candidate.active_layer_id = node_layer_id(
            next(
                node
                for layer in cloned_layers
                for node in layer.nodes
                if node.id == candidate.selected_element_id
            )
        )
    else:
        focus_layer = max(cloned_layers, key=lambda layer: layer.layer_id)
        candidate.active_layer_id = focus_layer.layer_id
        if focus_layer.nodes:
            candidate.selected_element_id = focus_layer.nodes[0].id

    candidate.render_revision = int(state.render_revision or 0) + 1
    normalize_topology_editor_state(candidate)
    validate_topology_identity_integrity(candidate)

    _invalidate_visibility_snapshot(state)
    state.__dict__.clear()
    state.__dict__.update(candidate.__dict__)
    duplicated_relationship_count = len(eligible_edges)
    message = (
        f"Duplicated {len(cloned_layers)} layers, "
        f"{len(element_id_map)} elements, and "
        f"{duplicated_relationship_count} relationships."
    )
    if skipped:
        message += f" Skipped {len(skipped)} stale layer selection(s)."
    return {
        "changed": True,
        "duplicated_layer_count": len(cloned_layers),
        "duplicated_cross_layer_count": len(cloned_cross_definitions),
        "duplicated_element_count": len(element_id_map),
        "duplicated_relationship_count": duplicated_relationship_count,
        "layer_id_map": layer_id_map,
        "layer_key_map": layer_key_map,
        "synthetic_layer_id_map": synthetic_layer_id_map,
        "synthetic_layer_key_map": synthetic_layer_key_map,
        "element_id_map": element_id_map,
        "edge_id_map": edge_id_map,
        "skipped": skipped,
        "errors": [],
        "message": message,
    }


def save_node_settings(
    state: TopologyEditorState,
    node_id: str,
    *,
    label: str,
    settings: dict[str, Any],
    field_names: set[str] | None = None,
) -> str:
    node = get_node(state, node_id)
    set_node_label(node, label)
    layer = get_layer(state, node_layer_id(node))
    kind = node_kind(node)
    if kind == NODE_AGENT:
        existing = state.agent_descriptors.get(node.id, {})
        normalized = _normalized_agent_settings({**existing, **settings}, element_id=node.id)
        state.agent_descriptors[node.id] = normalized
        layer.node_form[node.id] = dict(normalized)
        touch_topology(state)
        return f"Saved settings for {node.id}."
    if kind == NODE_GENERATOR:
        existing = state.generator_descriptors.get(node.id, {})
        normalized = _normalized_generator_settings({**existing, **settings}, element_id=node.id)
        state.generator_descriptors[node.id] = normalized
        layer.node_form[node.id] = dict(normalized)
        touch_topology(state)
        return f"Saved settings for {node.id}."
    if kind == NODE_CLUSTER:
        normalized = _normalized_cluster_settings({**layer.cluster_form.get(node.id, {}), **settings})
        layer.cluster_form[node.id] = dict(normalized)
        shared_setting_names = {
            "agent_type",
            "narrative",
            "element_active",
            "memory_summarize",
            "memory_token_limit",
            "pathway_retention_limit",
            "decomposition_query_limit",
            "push_inactive_snapshots",
            "abm_snapshot_access",
            "allow_sharing",
            "self_termination_access",
            "temporary_exit_access",
        }
        propagated_settings = {
            key: deepcopy(value)
            for key, value in normalized.items()
            if key in shared_setting_names
            and (field_names is None or key in field_names)
        }
        children = child_agents_for_cluster(state, node.id)
        for child in children:
            child_existing = state.agent_descriptors.get(child.id, {})
            preserved_prompt_design = deepcopy(
                child_existing.get("agent_prompt_design")
            )
            if (
                "self_termination_access" in propagated_settings
                and not normalized.get("self_termination_access", False)
                and isinstance(preserved_prompt_design, dict)
            ):
                preserved_prompt_design.pop("termination_condition", None)
            if (
                "temporary_exit_access" in propagated_settings
                and not normalized.get("temporary_exit_access", False)
                and isinstance(preserved_prompt_design, dict)
            ):
                preserved_prompt_design.pop("temporary_exit_rules", None)
                if preserved_prompt_design.get("schema_version") == "simulation_agent_prompt_design.v4":
                    preserved_prompt_design["schema_version"] = "simulation_agent_prompt_design.v3"
            child_descriptor = _normalized_agent_settings(
                {
                    **child_existing,
                    **propagated_settings,
                    "id": child.id,
                    "type": NODE_AGENT,
                    "element_type": "Agent",
                },
                element_id=child.id,
            )
            if preserved_prompt_design is None:
                child_descriptor.pop("agent_prompt_design", None)
            else:
                child_descriptor["agent_prompt_design"] = preserved_prompt_design
            state.agent_descriptors[child.id] = child_descriptor
            child_layer = get_layer(state, node_layer_id(child))
            child_layer.node_form[child.id] = dict(child_descriptor)
        touch_topology(state)
        return f"Saved cluster settings and updated {len(children)} child agent(s)."
    raise TopologyValidationError(f"Unsupported node kind: {kind}")


def _build_seeded_topology_state() -> TopologyEditorState:
    state = TopologyEditorState()
    for _ in range(3):
        add_layer(state)

    state.active_layer_id = 1
    layer_1 = get_layer(state, 1)
    layer_2 = get_layer(state, 2)
    layer_3 = get_layer(state, 3)

    a1 = add_node(state, kind=NODE_AGENT, layer_id=1, label="Field Agent 1", x=-2.4, y=1.7)
    a2 = add_node(state, kind=NODE_AGENT, layer_id=1, label="Field Agent 2", x=-1.0, y=1.1)
    g1 = add_node(state, kind=NODE_GENERATOR, layer_id=1, label="Field Generator", x=1.4, y=1.4)
    c1 = add_cluster(state, layer_id=1, agent_count=3, radius=0.75)
    set_node_label(c1, "Field Cluster")

    a3 = add_node(state, kind=NODE_AGENT, layer_id=2, label="Coordination Agent 1", x=-1.8, y=0.6)
    a4 = add_node(state, kind=NODE_AGENT, layer_id=2, label="Coordination Agent 2", x=0.4, y=0.8)
    g2 = add_node(state, kind=NODE_GENERATOR, layer_id=2, label="Coordination Generator", x=1.8, y=-0.2)

    a5 = add_node(state, kind=NODE_AGENT, layer_id=3, label="Analysis Agent", x=-0.8, y=-0.4)
    g3 = add_node(state, kind=NODE_GENERATOR, layer_id=3, label="Analysis Generator", x=1.1, y=-0.2)

    layer_1.edges.append(make_edge(a1.id, a2.id, EDGE_WITHIN_LAYER))
    layer_1.edges.append(make_edge(a2.id, g1.id, EDGE_WITHIN_LAYER))
    layer_2.edges.append(make_edge(a3.id, a4.id, EDGE_WITHIN_LAYER))
    layer_2.edges.append(make_edge(a4.id, g2.id, EDGE_WITHIN_LAYER))
    layer_3.edges.append(make_edge(a5.id, g3.id, EDGE_WITHIN_LAYER))
    layer_1.edges.append(make_edge(g1.id, a3.id, EDGE_CROSS_LAYER))
    layer_2.edges.append(make_edge(g2.id, a5.id, EDGE_CROSS_LAYER))

    state.active_layer_id = 1
    set_full_view(state)
    state.selected_element_id = a1.id
    normalize_topology_editor_state(state)
    return state


def build_empty_topology_state() -> TopologyEditorState:
    state = TopologyEditorState()
    add_layer(state)
    state.active_layer_id = 1
    state.visible_layer_ids = {1}
    state.selected_element_id = ""
    normalize_topology_editor_state(state)
    return state


def build_demo_topology_state() -> TopologyEditorState:
    return build_empty_topology_state()


def build_default_state() -> TopologyEditorState:
    return build_empty_topology_state()


def renderable_layer_ids(state: TopologyEditorState) -> list[int]:
    return sorted(layer.layer_id for layer in state.layer_ if layer.layer_id in state.visible_layer_ids)


def _scene_bounds(state: TopologyEditorState) -> tuple[float, float, float, float, float, float]:
    visible_layers = [
        layer
        for layer in state.layer_
        if int(layer.layer_id) in state.visible_layer_ids
    ]
    layout_layers = visible_layers or list(state.layer_)
    footprints = [
        footprint
        for layer in layout_layers
        for footprint in _layer_layout_footprints(layer)
    ]
    if footprints:
        occupied_x_min, occupied_x_max, occupied_y_min, occupied_y_max = (
            _footprint_bounds(footprints)
        )
        center_x = (occupied_x_min + occupied_x_max) / 2.0
        center_y = (occupied_y_min + occupied_y_max) / 2.0
        side_length = max(
            DEFAULT_PLANE_SIZE,
            (occupied_x_max - occupied_x_min)
            + (2.0 * CLUSTER_FOOTPRINT_MARGIN),
            (occupied_y_max - occupied_y_min)
            + (2.0 * CLUSTER_FOOTPRINT_MARGIN),
        )
        half_side = side_length / 2.0
        x_min = center_x - half_side
        x_max = center_x + half_side
        y_min = center_y - half_side
        y_max = center_y + half_side
    else:
        half_side = DEFAULT_PLANE_SIZE / 2.0
        x_min, x_max = -half_side, half_side
        y_min, y_max = -half_side, half_side
    z_values = [layer_z(layer_id) for layer_id in renderable_layer_ids(state)]
    if z_values:
        z_min = min(z_values) - 0.8
        z_max = max(z_values) + 0.8
    else:
        z_min = 0.0
        z_max = DEFAULT_LAYER_Z_SPACING
    return x_min, x_max, y_min, y_max, z_min, z_max


def _scene_aspect_ratio(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> dict[str, float]:
    """Keep square layer planes square while controlling layer height."""

    _ = (x_min, x_max, y_min, y_max)
    return {
        "x": 1.25,
        "y": 1.25,
        "z": 1.15,
    }


def _layer_color(layer_id: int) -> str:
    palette = [
        "#6BAED6",
        "#74C476",
        "#FD8D3C",
        "#9E9AC8",
        "#E377C2",
        "#8C564B",
        "#17BECF",
    ]
    return palette[(int(layer_id) - 1) % len(palette)]


def _node_color(kind: str) -> str:
    return {
        NODE_AGENT: "#2F80ED",
        NODE_GENERATOR: "#F2994A",
        NODE_CLUSTER: "#6FCF97",
    }.get(kind, "#7F8C8D")


def _node_rgba(kind: str, active: bool) -> str:
    hex_color = _node_color(kind).lstrip("#")
    red = int(hex_color[0:2], 16)
    green = int(hex_color[2:4], 16)
    blue = int(hex_color[4:6], 16)
    alpha = 0.95 if active else 0.32
    return f"rgba({red},{green},{blue},{alpha})"


def _layer_plane_trace(
    layer_id: int,
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> go.Surface:
    z = layer_z(layer_id)
    return go.Surface(
        name=f"Layer {layer_id} plane",
        x=[[x_min, x_max], [x_min, x_max]],
        y=[[y_min, y_min], [y_max, y_max]],
        z=[[z, z], [z, z]],
        surfacecolor=[[0, 0], [0, 0]],
        colorscale=[[0, _layer_color(layer_id)], [1, _layer_color(layer_id)]],
        showscale=False,
        opacity=0.18,
        hoverinfo="skip",
    )


def _layer_label_trace(
    layer_id: int,
    *,
    x_min: float,
    y_max: float,
) -> go.Scatter3d:
    label = layer_id_display_label(layer_id)
    return go.Scatter3d(
        name=f"Layer {layer_id} label",
        x=[float(x_min) + 0.18],
        y=[float(y_max) - 0.18],
        z=[layer_z(layer_id) + 0.03],
        mode="text",
        text=[label],
        textposition="middle right",
        textfont={"size": 15, "color": "#111827"},
        hovertext=[label],
        hovertemplate="%{hovertext}<extra></extra>",
        showlegend=False,
    )


_NODE_KIND_RENDER_ORDER = (NODE_CLUSTER, NODE_AGENT, NODE_GENERATOR)
_EDGE_KIND_RENDER_ORDER = (
    EDGE_WITHIN_LAYER,
    EDGE_CLUSTER_MEMBERSHIP,
    EDGE_CROSS_LAYER,
)


@dataclass(frozen=True)
class TopologyNodeRenderInputs:
    """Ordered per-kind node columns, exactly as the node trace reads them."""

    ids: tuple[str, ...]
    labels: tuple[str, ...]
    layer_ids: tuple[int, ...]
    xs: tuple[float, ...]
    ys: tuple[float, ...]
    active: tuple[bool, ...]


@dataclass(frozen=True)
class TopologyEdgeRenderInputs:
    """Ordered per-kind edge endpoints with their resolved 3D geometry."""

    sources: tuple[str, ...]
    targets: tuple[str, ...]
    source_x: tuple[float, ...]
    source_y: tuple[float, ...]
    source_z: tuple[float, ...]
    target_x: tuple[float, ...]
    target_y: tuple[float, ...]
    target_z: tuple[float, ...]


@dataclass(frozen=True)
class TopologyRenderInputs:
    """Immutable, complete input of one topology figure.

    ``prepare_topology_render_inputs`` captures every value the figure
    builder reads, after the one normalization pass, so the builder never
    rereads mutable topology fields. Equality is exact: coordinates are not
    rounded and no model object is referenced, which makes two equal
    instances produce identical figures under the same renderer source.
    """

    render_revision: int
    layer_ids: tuple[int, ...]
    bounds: tuple[float, float, float, float, float, float]
    selected_element_id: Any
    dense: bool
    nodes: tuple[tuple[str, TopologyNodeRenderInputs], ...]
    edges: tuple[tuple[str, TopologyEdgeRenderInputs], ...]


def _prepare_node_render_inputs(
    state: TopologyEditorState,
    nodes: tuple[StreamlitFlowNode, ...],
) -> tuple[tuple[str, TopologyNodeRenderInputs], ...]:
    columns: dict[str, tuple[list[Any], ...]] = {
        kind: ([], [], [], [], [], []) for kind in _NODE_KIND_RENDER_ORDER
    }
    for node in nodes:
        kind = node_kind(node)
        if kind not in columns:
            continue
        ids, labels, layer_ids, xs, ys, active = columns[kind]
        x, y = node_xy(node)
        ids.append(node.id)
        labels.append(node_label(node))
        layer_ids.append(node_layer_id(node))
        xs.append(x)
        ys.append(y)
        active.append(node_active(state, node))
    return tuple(
        (kind, TopologyNodeRenderInputs(*(tuple(column) for column in columns[kind])))
        for kind in _NODE_KIND_RENDER_ORDER
        if columns[kind][0]
    )


def _prepare_edge_render_inputs(
    edges: tuple[StreamlitFlowEdge, ...],
    lookup: Mapping[str, StreamlitFlowNode],
) -> tuple[tuple[str, TopologyEdgeRenderInputs], ...]:
    """Scan visible edges once and resolve both endpoints' geometry."""

    columns: dict[str, tuple[list[Any], ...]] = {
        kind: ([], [], [], [], [], [], [], []) for kind in _EDGE_KIND_RENDER_ORDER
    }
    for edge in edges:
        source = lookup.get(str(edge.source))
        target = lookup.get(str(edge.target))
        if source is None or target is None:
            continue
        kind = edge_kind(edge) or EDGE_WITHIN_LAYER
        sources, targets, sx, sy, sz, tx, ty, tz = columns.get(
            kind,
            columns[EDGE_WITHIN_LAYER],
        )
        source_x, source_y = node_xy(source)
        target_x, target_y = node_xy(target)
        sources.append(str(edge.source))
        targets.append(str(edge.target))
        sx.append(source_x)
        sy.append(source_y)
        sz.append(layer_z(node_layer_id(source)))
        tx.append(target_x)
        ty.append(target_y)
        tz.append(layer_z(node_layer_id(target)))
    return tuple(
        (kind, TopologyEdgeRenderInputs(*(tuple(column) for column in columns[kind])))
        for kind in _EDGE_KIND_RENDER_ORDER
        if columns[kind][0]
    )


def prepare_topology_render_inputs(
    state: TopologyEditorState,
) -> TopologyRenderInputs:
    """Normalize once, then capture the complete figure input."""

    normalize_topology_editor_state(state)
    visibility = _topology_visibility_snapshot(state)
    visible_node_list = visibility.visible_nodes
    visible = visibility.visible_edges
    dense_nodes = len(visible_node_list) > DENSE_LAYER_NODE_THRESHOLD
    dense_edges = len(visible) > DENSE_LAYER_EDGE_THRESHOLD
    return TopologyRenderInputs(
        render_revision=int(getattr(state, "render_revision", 0) or 0),
        layer_ids=tuple(renderable_layer_ids(state)),
        bounds=tuple(float(value) for value in _scene_bounds(state)),
        selected_element_id=state.selected_element_id,
        dense=bool(dense_nodes or dense_edges),
        nodes=_prepare_node_render_inputs(state, visible_node_list),
        edges=_prepare_edge_render_inputs(visible, visibility.node_lookup),
    )


def _node_trace(
    kind: str,
    nodes: TopologyNodeRenderInputs,
    selected_id: Any,
    *,
    dense: bool = False,
) -> go.Scatter3d:
    labels: list[str] = []
    marker_sizes: list[int] = []
    marker_colors: list[str] = []
    hovertexts: list[str] = []
    for node_id, label, layer_id, active in zip(
        nodes.ids,
        nodes.labels,
        nodes.layer_ids,
        nodes.active,
    ):
        show_caption = not dense or kind == NODE_CLUSTER or node_id == selected_id
        labels.append((label.strip() or node_id) if show_caption else "")
        marker_sizes.append(
            (7 if dense else 10) if node_id != selected_id else 14
        )
        marker_colors.append(_node_rgba(kind, active))
        hovertexts.append(
            "<br>".join(
                [
                    f"ID: {node_id}",
                    f"Label: {label}",
                    f"Kind: {node_kind_label(kind)}",
                    f"Layer: {layer_id}",
                    f"Active: {active}",
                ]
            )
        )

    return go.Scatter3d(
        name=f"{node_kind_label(kind)} nodes",
        x=list(nodes.xs),
        y=list(nodes.ys),
        z=[layer_z(layer_id) for layer_id in nodes.layer_ids],
        mode="markers+text",
        text=labels,
        textposition="top center",
        customdata=list(nodes.ids),
        hovertext=hovertexts,
        marker={
            "size": marker_sizes,
            "color": marker_colors,
            "line": {"width": 1.5, "color": "#111827"},
        },
        hovertemplate="%{hovertext}<extra></extra>",
    )


_EDGE_LINE_STYLES: Mapping[str, tuple[str, int]] = MappingProxyType(
    {
        EDGE_WITHIN_LAYER: ("#374151", 3),
        EDGE_CLUSTER_MEMBERSHIP: ("#15803D", 3),
        EDGE_CROSS_LAYER: ("#B91C1C", 5),
    }
)


@dataclass
class _EdgeRenderGroup:
    """Per-render coordinate buffers shared by line and direction traces."""

    line_x: list[float | None] = field(default_factory=list)
    line_y: list[float | None] = field(default_factory=list)
    line_z: list[float | None] = field(default_factory=list)
    hovertext: list[str] = field(default_factory=list)
    cone_x: list[float] = field(default_factory=list)
    cone_y: list[float] = field(default_factory=list)
    cone_z: list[float] = field(default_factory=list)
    cone_u: list[float] = field(default_factory=list)
    cone_v: list[float] = field(default_factory=list)
    cone_w: list[float] = field(default_factory=list)


def _edge_render_group(kind: str, edges: TopologyEdgeRenderInputs) -> _EdgeRenderGroup:
    """Expand prepared endpoints into Plotly line and cone coordinates."""

    group = _EdgeRenderGroup()
    with_direction = kind in (EDGE_WITHIN_LAYER, EDGE_CROSS_LAYER)
    for source_id, target_id, sx, sy, sz, tx, ty, tz in zip(
        edges.sources,
        edges.targets,
        edges.source_x,
        edges.source_y,
        edges.source_z,
        edges.target_x,
        edges.target_y,
        edges.target_z,
    ):
        label = f"{source_id} -> {target_id}"
        group.line_x.extend((sx, tx, None))
        group.line_y.extend((sy, ty, None))
        group.line_z.extend((sz, tz, None))
        group.hovertext.extend((label, label, ""))

        if not with_direction:
            continue
        dx, dy, dz = tx - sx, ty - sy, tz - sz
        distance = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
        group.cone_x.append(sx + dx * 0.70)
        group.cone_y.append(sy + dy * 0.70)
        group.cone_z.append(sz + dz * 0.70)
        group.cone_u.append(dx / distance)
        group.cone_v.append(dy / distance)
        group.cone_w.append(dz / distance)
    return group


def _batched_edge_line_trace(
    kind: str,
    group: _EdgeRenderGroup,
    *,
    opacity: float = 1.0,
) -> dict[str, Any] | None:
    if not group.line_x:
        return None
    color, width = _EDGE_LINE_STYLES.get(
        kind,
        _EDGE_LINE_STYLES[EDGE_WITHIN_LAYER],
    )
    # Give Plotly the trace specification directly. Constructing a graph-object
    # trace here and then passing it to Figure.add_trace() makes Plotly validate
    # and copy these large coordinate arrays twice.
    return {
        "type": "scatter3d",
        "name": f"{kind} edges",
        "x": group.line_x,
        "y": group.line_y,
        "z": group.line_z,
        "mode": "lines",
        "line": {"color": color, "width": width},
        "hovertext": group.hovertext,
        "hovertemplate": "%{hovertext}<extra></extra>",
        "connectgaps": False,
        "showlegend": False,
        "opacity": float(opacity),
    }


def _edge_cone_trace(
    group: _EdgeRenderGroup,
    *,
    color: str,
    opacity: float = 1.0,
) -> dict[str, Any] | None:
    if not group.cone_x:
        return None

    return {
        "type": "cone",
        "name": "Direction",
        "x": group.cone_x,
        "y": group.cone_y,
        "z": group.cone_z,
        "u": group.cone_u,
        "v": group.cone_v,
        "w": group.cone_w,
        "sizemode": "absolute",
        "sizeref": 0.34,
        "anchor": "tip",
        "colorscale": [[0, color], [1, color]],
        "showscale": False,
        "hoverinfo": "skip",
        "opacity": float(opacity),
    }


def build_topology_figure(
    state: TopologyEditorState,
    *,
    inputs: TopologyRenderInputs | None = None,
) -> go.Figure:
    """Build the topology figure from its prepared inputs.

    ``inputs`` lets a caller that already prepared this state in the same
    render (to compare it with a cached chart) skip a second normalization.
    """

    if inputs is None:
        inputs = prepare_topology_render_inputs(state)
    x_min, x_max, y_min, y_max, z_min, z_max = inputs.bounds
    dense_render = inputs.dense
    fig = go.Figure()
    for layer_id in inputs.layer_ids:
        fig.add_trace(_layer_plane_trace(layer_id, x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max))
        fig.add_trace(_layer_label_trace(layer_id, x_min=x_min, y_max=y_max))

    edge_groups = {kind: _EdgeRenderGroup() for kind in _EDGE_KIND_RENDER_ORDER}
    edge_groups.update(
        (kind, _edge_render_group(kind, edges)) for kind, edges in inputs.edges
    )

    for kind in _EDGE_KIND_RENDER_ORDER:
        line = _batched_edge_line_trace(
            kind,
            edge_groups[kind],
            opacity=0.28 if dense_render else 1.0,
        )
        if line is not None:
            fig.add_trace(line)

    direction_styles = {
        EDGE_WITHIN_LAYER: "#374151",
        EDGE_CROSS_LAYER: "#B91C1C",
    }

    for kind, color in direction_styles.items():
        cone = _edge_cone_trace(
            edge_groups[kind],
            color=color,
            opacity=0.42 if dense_render else 1.0,
        )
        if cone is not None:
            fig.add_trace(cone)

    for kind, nodes in inputs.nodes:
        fig.add_trace(
            _node_trace(
                kind,
                nodes,
                inputs.selected_element_id,
                dense=dense_render,
            )
        )

    fig.update_layout(
        height=760,
        uirevision=TOPOLOGY_VIEW_UIREVISION,
        datarevision=str(inputs.render_revision),
        margin={"l": 0, "r": 0, "t": 12, "b": 0},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "left", "x": 0},
        scene={
            "xaxis": {"title": "X", "range": [x_min, x_max], "backgroundcolor": "#F8FAFC"},
            "yaxis": {"title": "Y", "range": [y_min, y_max], "backgroundcolor": "#F8FAFC"},
            "zaxis": {"title": "Layer", "range": [z_min, z_max], "backgroundcolor": "#F8FAFC"},
            "camera": {"eye": {"x": 1.7, "y": -2.15, "z": 1.45}, "up": {"x": 0, "y": 0, "z": 1}},
            "aspectmode": "manual",
            "aspectratio": _scene_aspect_ratio(x_min, x_max, y_min, y_max),
        },
    )
    return fig


def build_camera_persistent_plotly_html(
    fig: go.Figure,
    *,
    storage_key: str,
    include_plotlyjs: bool = True,
) -> str:
    figure_json_literal = _safe_js_literal(fig.to_json())
    storage_key_literal = _safe_js_literal(str(storage_key))
    plotly_script = f"<script>{_plotly_js_bundle()}</script>" if include_plotlyjs else ""
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <style>
    html, body {{
      height: 100%;
      margin: 0;
      overflow: hidden;
      background: transparent;
    }}
    #topology-plotly-chart {{
      width: 100%;
      height: {PLOTLY_COMPONENT_HEIGHT}px;
    }}
  </style>
</head>
<body>
  <div id="topology-plotly-chart" aria-label="3D topology chart"></div>
  {plotly_script}
  <script>
  (function() {{
    const chartDiv = document.getElementById("topology-plotly-chart");
    const figure = JSON.parse({figure_json_literal});
    const storageKey = {storage_key_literal};

    function clone(value) {{
      return value ? JSON.parse(JSON.stringify(value)) : null;
    }}

    function usableStorage(candidate) {{
      if (!candidate) {{
        return null;
      }}
      try {{
        const testKey = storageKey + "::storage_test";
        candidate.setItem(testKey, "1");
        candidate.removeItem(testKey);
        return candidate;
      }} catch (error) {{
        return null;
      }}
    }}

    function resolveStorage() {{
      return usableStorage(window.localStorage) ||
        usableStorage(window.parent && window.parent.localStorage);
    }}

    function readStoredCamera(storage) {{
      if (!storage) {{
        return null;
      }}
      try {{
        const raw = storage.getItem(storageKey);
        return raw ? JSON.parse(raw) : null;
      }} catch (error) {{
        return null;
      }}
    }}

    function writeStoredCamera(storage, camera) {{
      if (!storage || !camera) {{
        return;
      }}
      try {{
        storage.setItem(storageKey, JSON.stringify(camera));
      }} catch (error) {{
        // localStorage may be blocked by browser policy; the chart still works.
      }}
    }}

    function applyPath(target, dottedPath, value) {{
      const parts = dottedPath.split(".");
      let cursor = target;
      for (let index = 0; index < parts.length - 1; index += 1) {{
        const part = parts[index];
        if (!cursor[part] || typeof cursor[part] !== "object") {{
          cursor[part] = {{}};
        }}
        cursor = cursor[part];
      }}
      cursor[parts[parts.length - 1]] = value;
    }}

    function cameraFromRelayout(eventData) {{
      if (!eventData) {{
        return null;
      }}
      if (eventData["scene.camera"]) {{
        return eventData["scene.camera"];
      }}
      const cameraPatchKeys = Object.keys(eventData).filter(function(key) {{
        return key.indexOf("scene.camera.") === 0;
      }});
      if (!cameraPatchKeys.length) {{
        return null;
      }}
      const currentCamera =
        clone((chartDiv.layout && chartDiv.layout.scene && chartDiv.layout.scene.camera) ||
          (figure.layout && figure.layout.scene && figure.layout.scene.camera)) || {{}};
      cameraPatchKeys.forEach(function(key) {{
        applyPath(currentCamera, key.replace("scene.camera.", ""), eventData[key]);
      }});
      return currentCamera;
    }}

    figure.layout = figure.layout || {{}};
    figure.layout.scene = figure.layout.scene || {{}};
    figure.layout.scene.uirevision = { _safe_js_literal(TOPOLOGY_VIEW_UIREVISION) };
    figure.layout.datarevision = { _safe_js_literal(str(fig.layout.datarevision or "")) };

    const storage = resolveStorage();
    const storedCamera = readStoredCamera(storage);
    if (storedCamera) {{
      figure.layout.scene.camera = storedCamera;
    }}

    const config = {{
      responsive: true,
      displaylogo: false,
      scrollZoom: true,
    }};

    if (!window.Plotly || !window.Plotly.react) {{
      chartDiv.innerHTML = "Plotly renderer is unavailable.";
      return;
    }}

    window.Plotly.react(chartDiv, figure.data || [], figure.layout || {{}}, config).then(function() {{
      chartDiv.on("plotly_relayout", function(eventData) {{
        const camera = cameraFromRelayout(eventData);
        if (camera) {{
          writeStoredCamera(storage, camera);
        }}
      }});
      if (window.ResizeObserver) {{
        const observer = new ResizeObserver(function() {{
          window.Plotly.Plots.resize(chartDiv);
        }});
        observer.observe(document.body);
      }}
    }});
  }})();
  </script>
</body>
</html>
"""


def render_camera_persistent_plotly_chart(
    st: Any,
    fig: go.Figure,
    *,
    storage_key: str,
) -> None:
    html = build_camera_persistent_plotly_html(
        fig,
        storage_key=storage_key,
        include_plotlyjs=True,
    )
    _mount_camera_persistent_plotly_html(html)


def _mount_camera_persistent_plotly_html(html: str) -> None:
    import streamlit.components.v1 as components

    components.html(html, height=PLOTLY_COMPONENT_HEIGHT, scrolling=False)


# Bump when chart output changes in a way the source fingerprint cannot see.
TOPOLOGY_RENDERER_VERSION = 1
_RENDERER_FINGERPRINT: tuple[Any, ...] | None = None


def topology_renderer_fingerprint() -> tuple[Any, ...]:
    """Identify the code that turns render inputs into chart HTML."""

    global _RENDERER_FINGERPRINT
    if _RENDERER_FINGERPRINT is None:
        import hashlib
        from pathlib import Path

        import plotly

        try:
            source_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        except OSError:
            source_digest = ""
        _RENDERER_FINGERPRINT = (
            TOPOLOGY_RENDERER_VERSION,
            source_digest,
            str(plotly.__version__),
            PLOTLY_COMPONENT_HEIGHT,
            TOPOLOGY_VIEW_UIREVISION,
        )
    return _RENDERER_FINGERPRINT


@dataclass(frozen=True)
class TopologyChartHtmlCacheEntry:
    """The one disposable chart: its complete input key and final HTML.

    Every chart embeds the same Plotly bundle verbatim (about 10 MB as a
    Python string), so the entry keeps only the text around it and the
    module's single bundle copy completes ``html`` byte for byte.
    """

    key: tuple[Any, ...]
    html_head: str
    html_tail: str | None = None

    @classmethod
    def from_html(cls, key: tuple[Any, ...], html: str) -> "TopologyChartHtmlCacheEntry":
        head, bundle, tail = html.partition(_plotly_js_bundle())
        return cls(key, head, tail) if bundle else cls(key, html)

    @property
    def html(self) -> str:
        if self.html_tail is None:
            return self.html_head
        return self.html_head + _plotly_js_bundle() + self.html_tail


@dataclass
class TopologyChartHtmlReuse:
    """Caller-owned cache slot for the camera-persistent topology chart.

    ``store[store_key]`` holds at most one ``TopologyChartHtmlCacheEntry``,
    replaced after every successful build. ``allow_reuse`` is a one-use
    grant from the caller; without it the chart is always rebuilt.
    ``identity`` scopes the entry (for example project and run). ``outcome``
    reports ``"hit"``, ``"miss"`` or ``"built"`` after rendering.
    """

    store: Any
    store_key: str
    identity: tuple[Any, ...] = ()
    allow_reuse: bool = False
    outcome: str = ""


def topology_chart_html_cache_key(
    inputs: TopologyRenderInputs,
    *,
    storage_key: str,
    identity: tuple[Any, ...] = (),
) -> tuple[Any, ...]:
    return (inputs, str(storage_key), tuple(identity), topology_renderer_fingerprint())


def lookup_topology_chart_html(
    store: Any,
    store_key: str,
    cache_key: tuple[Any, ...],
) -> str | None:
    """Return the cached HTML only for an exactly equal, valid entry."""

    entry = store.get(store_key)
    if not isinstance(entry, TopologyChartHtmlCacheEntry):
        return None
    if not isinstance(entry.html_head, str) or not isinstance(entry.html_tail, (str, type(None))):
        return None
    if entry.key != cache_key:
        return None
    return entry.html


def _render_reusable_topology_chart(
    state: TopologyEditorState,
    inputs: TopologyRenderInputs,
    reuse: TopologyChartHtmlReuse,
) -> None:
    storage_key = topology_camera_storage_key()
    cache_key = topology_chart_html_cache_key(
        inputs,
        storage_key=storage_key,
        identity=reuse.identity,
    )
    html = (
        lookup_topology_chart_html(reuse.store, reuse.store_key, cache_key)
        if reuse.allow_reuse
        else None
    )
    if html is None:
        fig = build_topology_figure(state, inputs=inputs)
        html = build_camera_persistent_plotly_html(
            fig,
            storage_key=storage_key,
            include_plotlyjs=True,
        )
        # Publish only a completed build; a failure above leaves the old
        # entry, which can only ever match its own (different) inputs.
        reuse.store[reuse.store_key] = TopologyChartHtmlCacheEntry.from_html(cache_key, html)
        reuse.outcome = "miss" if reuse.allow_reuse else "built"
    else:
        reuse.outcome = "hit"
    # The HTML reads the latest stored camera when it mounts, so a reused
    # chart never restores a camera captured at build time.
    _mount_camera_persistent_plotly_html(html)


def selected_node_ids_from_event(event: Any) -> list[str]:
    if event is None:
        return []
    selection = event.get("selection") if isinstance(event, dict) else getattr(event, "selection", None)
    if selection is None:
        return []
    points = selection.get("points", []) if isinstance(selection, dict) else getattr(selection, "points", [])
    selected_ids: list[str] = []
    for point in list(points or []):
        if not isinstance(point, dict):
            continue
        customdata = point.get("customdata")
        if isinstance(customdata, (list, tuple)) and customdata:
            element_id = str(customdata[0]).strip()
        else:
            element_id = str(customdata or "").strip()
        if element_id and element_id not in selected_ids:
            selected_ids.append(element_id)
    return selected_ids


def sync_selection_from_plot_event(
    selected_ids: list[str],
    state: TopologyEditorState,
    session_state: Any,
) -> None:
    signature = "|".join(selected_ids)
    if not signature or session_state.get(_widget_key('last_selection')) == signature:
        return
    visible_ids = visible_node_ids(state)
    for element_id in selected_ids:
        if element_id in visible_ids:
            previous_selected = state.selected_element_id
            state.selected_element_id = element_id
            session_state[_widget_key('selected_element')] = element_id
            session_state.pop(_widget_key('pending_selected_element'), None)
            session_state[_widget_key('last_selection')] = signature
            if previous_selected != element_id:
                touch_topology(state)
            return


def _element_node_label(state: TopologyEditorState, node: StreamlitFlowNode) -> str:
    layer_labels: dict[int, str] = {}

    def base_for(item: StreamlitFlowNode) -> str:
        layer_id = node_layer_id(item)
        if layer_id not in layer_labels:
            layer_labels[layer_id] = layer_display_label(
                get_layer(state, layer_id)
            )
        return (
            f"{layer_labels[layer_id]} / "
            f"{node_kind_label(node_kind(item))} / {node_display_label(item)}"
        )

    return _selector_text_with_id_disambiguation(state, node, base_for)


def element_option_label(state: TopologyEditorState, node_id: str) -> str:
    return _element_node_label(state, get_node(state, node_id))


def visible_element_options(state: TopologyEditorState) -> list[str]:
    return [
        node.id
        for node in sorted(
            visible_nodes(state),
            key=lambda item: (node_layer_id(item), node_kind(item), node_display_name(item).lower()),
        )
    ]


def _session_state_for(st: Any) -> Any:
    return getattr(st, "session_state", st)


def _preview_draft_inputs(st: Any) -> bool:
    """Preview stages toolbox inputs as live drafts instead of form buffers.

    A form keeps typed values in the browser until submit, so a checkpoint
    could not see them. Original keeps its form behaviour unchanged.
    """
    try:
        return _session_state_for(st).get("simulation_dashboard_layout") == "Preview"
    except Exception:
        return False


def _coerce_layer_id(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _sanitize_layer_list(value: Any, valid_layer_ids: set[int]) -> list[int]:
    if isinstance(value, (str, bytes)) or value is None:
        raw_values = [value]
    else:
        try:
            raw_values = list(value)
        except TypeError:
            raw_values = [value]

    sanitized: list[int] = []
    seen: set[int] = set()
    for raw_value in raw_values:
        layer_id = _coerce_layer_id(raw_value)
        if layer_id in valid_layer_ids and layer_id not in seen:
            sanitized.append(layer_id)
            seen.add(layer_id)
    return sanitized


def _pop_invalid_layer_key(
    session_state: Any,
    key: str,
    valid_layer_ids: set[int],
) -> int | None:
    if key not in session_state:
        return None
    layer_id = _coerce_layer_id(session_state.get(key))
    if layer_id not in valid_layer_ids:
        session_state.pop(key, None)
        return None
    return layer_id


def _pop_invalid_node_key(session_state: Any, key: str, valid_node_ids: set[str]) -> str | None:
    if key not in session_state:
        return None
    node_id = str(session_state.get(key) or "").strip()
    if node_id not in valid_node_ids:
        session_state.pop(key, None)
        return None
    return node_id


def _sanitize_node_key_list(session_state: Any, key: str, valid_node_ids: set[str]) -> list[str]:
    if key not in session_state:
        return []
    sanitized = [
        node_id
        for node_id in _unique_strings(session_state.get(key))
        if node_id in valid_node_ids
    ]
    if sanitized:
        session_state[key] = sanitized
    else:
        session_state.pop(key, None)
    return sanitized


def _sanitize_layer_key_list(session_state: Any, key: str, valid_layer_ids: set[int]) -> list[int]:
    if key not in session_state:
        return []
    previous = session_state.get(key)
    sanitized = _sanitize_layer_list(previous, valid_layer_ids)
    if previous == sanitized:
        return sanitized
    if sanitized:
        session_state[key] = sanitized
    else:
        session_state.pop(key, None)
    return sanitized


def _sanitize_edge_key_list(session_state: Any, key: str, valid_edge_keys: set[str]) -> list[str]:
    if key not in session_state:
        return []
    sanitized = [
        edge_key
        for edge_key in _unique_strings(session_state.get(key))
        if edge_key in valid_edge_keys
    ]
    if sanitized:
        session_state[key] = sanitized
    else:
        session_state.pop(key, None)
    return sanitized


def _sanitize_visible_layer_widget_state(
    session_state: Any,
    state: TopologyEditorState,
) -> list[int]:
    """Sanitize staged visibility without applying it to canonical state."""

    valid_layer_ids = {int(layer.layer_id) for layer in state.layer_}
    if _widget_key('visible_layers_widget') not in session_state:
        sanitized = sorted(
            layer_id
            for layer_id in state.visible_layer_ids
            if layer_id in valid_layer_ids
        )
        # An unchanged widget key can retain client selections after restore.
        # Explicit state makes Streamlit send the restored value to the client.
        session_state[_widget_key('visible_layers_widget')] = sanitized
        return sanitized
    sanitized = _sanitize_layer_list(
        session_state.get(_widget_key('visible_layers_widget')),
        valid_layer_ids,
    )
    session_state[_widget_key('visible_layers_widget')] = sanitized
    return sanitized


def _sanitize_hide_cluster_widget_state(
    session_state: Any,
    state: TopologyEditorState,
) -> None:
    if _widget_key('hide_clusters') in session_state:
        session_state[_widget_key('hide_clusters')] = (
            _sanitize_cluster_visibility_selection(
                state,
                session_state.get(_widget_key('hide_clusters')),
            )
        )

    obsolete_key_prefix = f"{_widget_key('hide_clusters')}_"
    for raw_key in list(session_state.keys()):
        key = str(raw_key)
        if not key.startswith(obsolete_key_prefix):
            continue
        suffix = key[len(obsolete_key_prefix):]
        if suffix.isdigit():
            session_state.pop(raw_key, None)


def _sanitize_cluster_visibility_selection(
    state: TopologyEditorState,
    cluster_ids: Any,
) -> list[str]:
    """Drop stale submitted IDs without mutating staged widget state."""

    valid_cluster_ids = set(cluster_layer_id_map(state))
    return [
        cluster_id
        for cluster_id in _unique_strings(cluster_ids)
        if cluster_id in valid_cluster_ids
    ]


def _queue_visible_layers_sync(st: Any, state: TopologyEditorState) -> None:
    session_state = _session_state_for(st)
    session_state[_widget_key('pending_visible_layers')] = sorted(int(layer_id) for layer_id in state.visible_layer_ids)


def _queue_selected_element_sync(st: Any, element_id: str) -> None:
    session_state = _session_state_for(st)
    session_state[_widget_key('pending_selected_element')] = str(element_id or "").strip()


def _apply_pending_widget_sync(st: Any, state: TopologyEditorState) -> None:
    session_state = _session_state_for(st)
    if _widget_key('pending_hide_clusters') in session_state:
        session_state[_widget_key('hide_clusters')] = _sanitize_cluster_visibility_selection(
            state, session_state.pop(_widget_key('pending_hide_clusters'))
        )
    valid_layer_ids = {layer.layer_id for layer in state.layer_}
    if _widget_key('pending_visible_layers') in session_state:
        pending_visible = _sanitize_layer_list(
            session_state.pop(_widget_key('pending_visible_layers'), []),
            valid_layer_ids,
        )
        if pending_visible:
            session_state[_widget_key('visible_layers_widget')] = pending_visible
            next_visible = set(pending_visible)
            if next_visible != state.visible_layer_ids:
                state.visible_layer_ids = next_visible
                touch_topology(state)

    if _widget_key('pending_selected_element') in session_state:
        pending_selected = str(session_state.pop(_widget_key('pending_selected_element'), "") or "").strip()
        if pending_selected and pending_selected in node_by_id(state):
            previous_selected = state.selected_element_id
            state.selected_element_id = pending_selected
            session_state[_widget_key('selected_element')] = pending_selected
            if previous_selected != pending_selected:
                touch_topology(state)


def sanitize_widget_state(st: Any, state: TopologyEditorState) -> None:
    session_state = _session_state_for(st)
    all_layer_ids = {layer.layer_id for layer in state.layer_}

    _sanitize_visible_layer_widget_state(session_state, state)

    normalize_topology_editor_state(state)
    visible_layer_ids = set(renderable_layer_ids(state))
    all_layer_ids = {layer.layer_id for layer in state.layer_}
    _sanitize_hide_cluster_widget_state(session_state, state)

    _pop_invalid_layer_key(session_state, _widget_key('add_layer_target'), visible_layer_ids)
    _pop_invalid_layer_key(session_state, _widget_key('swap_layer_a'), all_layer_ids)
    _pop_invalid_layer_key(session_state, _widget_key('swap_layer_b'), all_layer_ids)
    _pop_invalid_layer_key(session_state, _widget_key('remove_layer'), all_layer_ids)
    _sanitize_layer_key_list(
        session_state,
        _widget_key('layer_action_layers'),
        all_layer_ids,
    )

    visible_options = visible_element_options(state)
    visible_node_id_set = set(visible_options)
    # Widget mirrors are not new user selections. Explicit picker/plot events
    # update the logical selection at their own action boundaries.
    if state.selected_element_id:
        session_state[_widget_key('selected_element')] = state.selected_element_id
    else:
        session_state.pop(_widget_key('selected_element'), None)

    source_id = _pop_invalid_node_key(session_state, _widget_key('edge_source'), visible_node_id_set)
    target_id = _pop_invalid_node_key(session_state, _widget_key('edge_target'), visible_node_id_set)
    if source_id and target_id and source_id == target_id:
        session_state.pop(_widget_key('edge_target'), None)
    _pop_invalid_node_key(session_state, _widget_key('remove_element'), visible_node_id_set)
    _sanitize_node_key_list(session_state, _widget_key('edge_sources'), visible_node_id_set)
    _sanitize_node_key_list(session_state, _widget_key('edge_targets'), visible_node_id_set)
    _sanitize_node_key_list(session_state, _widget_key('remove_elements'), visible_node_id_set)
    _sanitize_edge_key_list(
        session_state,
        _widget_key('remove_edges'),
        set(directed_edge_option_keys(state, visible_only=True)),
    )


def edge_rows(state: TopologyEditorState) -> list[dict[str, str]]:
    return [
        {"source": edge.source, "target": edge.target, "kind": edge_kind(edge)}
        for edge in all_edges(state)
    ]


def node_rows(state: TopologyEditorState) -> list[dict[str, str]]:
    return [
        {
            "layer": str(node_layer_id(node)),
            "id": node.id,
            "label": node_display_label(node),
            "kind": node_kind(node),
        }
        for node in all_nodes(state)
    ]


def _field_value(value: Any, field_name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(field_name, default)
    return getattr(value, field_name, default)


def _dict_value(value: Any) -> dict[str, Any]:
    return deepcopy(value) if isinstance(value, dict) else {}


def _dict_of_dicts_value(value: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, dict):
        return {}
    return {
        str(key): dict(item_value)
        for key, item_value in value.items()
        if isinstance(item_value, dict)
    }


def _string_set_map_value(value: Any) -> dict[str, set[str]]:
    if not isinstance(value, dict):
        return {}
    return {
        str(key): {str(item) for item in set(items or set())}
        for key, items in value.items()
    }


def _int_set_map_value(value: Any) -> dict[int, set[str]]:
    if not isinstance(value, dict):
        return {}
    normalized: dict[int, set[str]] = {}
    for key, items in value.items():
        try:
            layer_id = int(key)
        except (TypeError, ValueError):
            continue
        normalized[layer_id] = {str(item) for item in set(items or set())}
    return normalized


def _int_set_value(value: Any) -> set[int]:
    normalized: set[int] = set()
    for item in value or set():
        try:
            normalized.add(int(item))
        except (TypeError, ValueError):
            continue
    return normalized


def _int_value(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _xy_value(value: Any) -> tuple[float, float]:
    if isinstance(value, dict):
        raw_x = value.get("x", 0.0)
        raw_y = value.get("y", 0.0)
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        raw_x, raw_y = value[0], value[1]
    else:
        raw_x, raw_y = 0.0, 0.0
    try:
        return float(raw_x), float(raw_y)
    except (TypeError, ValueError):
        return 0.0, 0.0


def _hydrate_node(value: Any) -> StreamlitFlowNode:
    node_id = str(_field_value(value, "id", "") or "").strip()
    if not node_id:
        raise TopologyValidationError("Stored topology node is missing an id.")
    if node_id.casefold() in {"terminate", "temporary_exit"}:
        raise TopologyValidationError(
            f"Stored topology node id {node_id!r} is reserved for Agent lifecycle controls."
        )
    return StreamlitFlowNode(
        id=node_id,
        hidden=bool(_field_value(value, "hidden", False)),
        pos=_xy_value(_field_value(value, "pos", (0.0, 0.0))),
        data=_dict_value(_field_value(value, "data", {})),
        selected=bool(_field_value(value, "selected", False)),
        dragging=bool(_field_value(value, "dragging", False)),
        draggable=bool(_field_value(value, "draggable", True)),
        selectable=bool(_field_value(value, "selectable", True)),
        connectable=bool(_field_value(value, "connectable", True)),
        resizing=bool(_field_value(value, "resizing", True)),
        deletable=bool(_field_value(value, "deletable", True)),
    )


def _hydrate_edge(value: Any) -> StreamlitFlowEdge:
    source = str(_field_value(value, "source", _field_value(value, "source_id", "")) or "").strip()
    target = str(_field_value(value, "target", _field_value(value, "target_id", "")) or "").strip()
    if not source or not target:
        raise TopologyValidationError("Stored topology edge is missing a source or target.")
    data = _dict_value(_field_value(value, "data", {}))
    kind = str(data.get("edge_kind") or EDGE_WITHIN_LAYER)
    edge_id = str(_field_value(value, "id", "") or "").strip() or _edge_id(source, target, kind)
    return StreamlitFlowEdge(
        id=edge_id,
        source=source,
        target=target,
        animated=bool(_field_value(value, "animated", True)),
        deletable=bool(_field_value(value, "deletable", True)),
        data=data,
    )


def _hydrate_layer(value: Any) -> layer_container:
    layer_id = _int_value(_field_value(value, "layer_id", 0), 0)
    if layer_id <= 0:
        raise TopologyValidationError("Stored topology layer is missing a valid layer id.")
    nodes = [_hydrate_node(node) for node in (_field_value(value, "nodes", []) or [])]
    edges = [_hydrate_edge(edge) for edge in (_field_value(value, "edges", []) or [])]
    return layer_container(
        layer_id=layer_id,
        nodes=nodes,
        edges=edges,
        node_form=_dict_of_dicts_value(_field_value(value, "node_form", {})),
        cluster_membership=_string_set_map_value(_field_value(value, "cluster_membership", {})),
        cluster_form=_dict_of_dicts_value(_field_value(value, "cluster_form", {})),
        layer_kind=str(_field_value(value, "layer_kind", "manual") or "manual"),
        layer_key=str(_field_value(value, "layer_key", "") or ""),
        layer_label=str(_field_value(value, "layer_label", "") or ""),
        edge_metadata=_dict_of_dicts_value(_field_value(value, "edge_metadata", {})),
        layer_meta=_dict_value(_field_value(value, "layer_meta", {})),
    )


def _hydrate_cross_layer_definition(value: Any) -> CrossLayerDefinition:
    positions: dict[str, tuple[float, float]] = {}
    raw_positions = _field_value(value, "participant_positions", {}) or {}
    if isinstance(raw_positions, dict):
        positions = {
            str(element_id): _xy_value(position)
            for element_id, position in raw_positions.items()
            if str(element_id).strip()
        }
    return CrossLayerDefinition(
        layer_id=_int_value(_field_value(value, "layer_id", 0), 0),
        layer_key=str(_field_value(value, "layer_key", "") or "").strip(),
        bottom_layer_key=str(
            _field_value(value, "bottom_layer_key", "") or ""
        ).strip(),
        top_layer_key=str(
            _field_value(value, "top_layer_key", "") or ""
        ).strip(),
        layer_label=str(_field_value(value, "layer_label", "") or ""),
        layer_meta=_dict_value(_field_value(value, "layer_meta", {})),
        participant_positions=positions,
    )


def hydrate_topology_editor_state(value: Any) -> TopologyEditorState | None:
    if isinstance(value, TopologyEditorState):
        return value
    raw_layers = _field_value(value, "layer_", None)
    if raw_layers is None:
        return None
    try:
        layers = [_hydrate_layer(layer) for layer in (raw_layers or [])]
    except (TypeError, TopologyValidationError):
        return None
    if not layers:
        return None
    state = TopologyEditorState(
        layer_=layers,
        cross_layer_definitions=[
            _hydrate_cross_layer_definition(definition)
            for definition in (
                _field_value(value, "cross_layer_definitions", []) or []
            )
        ],
        agent_descriptors=_dict_of_dicts_value(_field_value(value, "agent_descriptors", {})),
        generator_descriptors=_dict_of_dicts_value(_field_value(value, "generator_descriptors", {})),
        element_import_context=_dict_of_dicts_value(_field_value(value, "element_import_context", {})),
        active_layer_id=_int_value(_field_value(value, "active_layer_id", layers[0].layer_id), layers[0].layer_id),
        visible_layer_ids=_int_set_value(_field_value(value, "visible_layer_ids", set())),
        selected_element_id=str(_field_value(value, "selected_element_id", "") or ""),
        collapsed_by_layer=_int_set_map_value(_field_value(value, "collapsed_by_layer", {})),
        next_layer_id=_int_value(_field_value(value, "next_layer_id", 1), 1),
        next_agent_id=_int_value(_field_value(value, "next_agent_id", 1), 1),
        agent_id_padding_width=(
            None
            if _field_value(value, "agent_id_padding_width", None) is None
            else max(
                0,
                _int_value(
                    _field_value(value, "agent_id_padding_width", 0),
                    0,
                ),
            )
        ),
        next_generator_id=_int_value(_field_value(value, "next_generator_id", 1), 1),
        next_cluster_id=_int_value(_field_value(value, "next_cluster_id", 1), 1),
        render_revision=_int_value(_field_value(value, "render_revision", 0), 0),
    )
    # Stored Python objects can already share a pathway list between mirrors or agents.
    normalize_topology_editor_state(state, detach_agent_pathways=True)
    return state


def _clone_node(node: StreamlitFlowNode) -> StreamlitFlowNode:
    return StreamlitFlowNode(
        id=str(node.id),
        hidden=bool(node.hidden),
        pos=(float(node.pos[0]), float(node.pos[1])),
        data=deepcopy(node.data or {}),
        selected=bool(node.selected),
        dragging=bool(node.dragging),
        draggable=bool(node.draggable),
        selectable=bool(node.selectable),
        connectable=bool(node.connectable),
        resizing=bool(node.resizing),
        deletable=bool(node.deletable),
    )


def _clone_edge(edge: StreamlitFlowEdge) -> StreamlitFlowEdge:
    return StreamlitFlowEdge(
        id=str(edge.id),
        source=str(edge.source),
        target=str(edge.target),
        animated=bool(edge.animated),
        deletable=bool(edge.deletable),
        data=deepcopy(edge.data or {}),
    )


def _clone_layer(layer: layer_container) -> layer_container:
    return layer_container(
        layer_id=int(layer.layer_id),
        nodes=[_clone_node(node) for node in layer.nodes],
        edges=[_clone_edge(edge) for edge in layer.edges],
        node_form=deepcopy(layer.node_form),
        cluster_membership={
            str(cluster_id): set(str(child_id) for child_id in child_ids)
            for cluster_id, child_ids in dict(layer.cluster_membership or {}).items()
        },
        cluster_form=deepcopy(layer.cluster_form),
        layer_kind=str(layer.layer_kind or "manual"),
        layer_key=str(layer.layer_key or ""),
        layer_label=str(layer.layer_label or ""),
        edge_metadata=deepcopy(layer.edge_metadata),
        layer_meta=deepcopy(layer.layer_meta),
    )


def _clone_cross_layer_definition(
    definition: CrossLayerDefinition,
) -> CrossLayerDefinition:
    return CrossLayerDefinition(
        layer_id=int(definition.layer_id),
        layer_key=str(definition.layer_key or ""),
        bottom_layer_key=str(definition.bottom_layer_key or ""),
        top_layer_key=str(definition.top_layer_key or ""),
        layer_label=str(definition.layer_label or ""),
        layer_meta=deepcopy(definition.layer_meta or {}),
        participant_positions={
            str(element_id): (float(position[0]), float(position[1]))
            for element_id, position in dict(
                definition.participant_positions or {}
            ).items()
        },
    )


def to_layer_containers(state: TopologyEditorState) -> list[layer_container]:
    normalize_topology_editor_state(state)
    return [_clone_layer(layer) for layer in state.layer_]


def from_layer_containers(
    layer_containers: list[layer_container],
    *,
    agent_descriptors: dict[str, dict[str, Any]] | None = None,
    generator_descriptors: dict[str, dict[str, Any]] | None = None,
    element_import_context: dict[str, dict[str, Any]] | None = None,
    visible_layer_ids: set[int] | list[int] | None = None,
) -> TopologyEditorState:
    state = TopologyEditorState(
        layer_=[_clone_layer(layer) for layer in layer_containers],
        agent_descriptors=deepcopy(agent_descriptors or {}),
        generator_descriptors=deepcopy(generator_descriptors or {}),
        element_import_context=deepcopy(element_import_context or {}),
        visible_layer_ids=set(visible_layer_ids or []),
    )
    if not state.visible_layer_ids:
        state.visible_layer_ids = {layer.layer_id for layer in state.layer_}
    if state.layer_:
        state.active_layer_id = sorted(layer.layer_id for layer in state.layer_)[0]
    normalize_topology_editor_state(state)
    return state


def _descriptor_payload_for_node(state: TopologyEditorState, node: StreamlitFlowNode) -> dict[str, Any]:
    kind = node_kind(node)
    descriptor = deepcopy(_descriptor_for_node(state, node))
    if kind == NODE_AGENT:
        descriptor = _normalized_agent_settings(descriptor, element_id=node.id)
    elif kind == NODE_GENERATOR:
        descriptor = _normalized_generator_settings(descriptor, element_id=node.id)
    else:
        descriptor = _normalized_cluster_settings(descriptor)
    descriptor["element_id"] = node.id
    descriptor["element_type"] = kind
    descriptor["label"] = node_label(node)
    return descriptor


def _expanded_layer_edge_pairs(state: TopologyEditorState, layer: layer_container) -> list[tuple[str, str, dict[str, Any]]]:
    expanded: set[tuple[str, str]] = set()
    metadata_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    membership = layer.cluster_membership
    lookup = node_by_id(state)
    cluster_ids = {
        node_id
        for node_id, node in lookup.items()
        if node_kind(node) == NODE_CLUSTER
    }
    for edge in layer.edges:
        if edge_kind(edge) != EDGE_WITHIN_LAYER:
            continue
        source_id = str(edge.source)
        target_id = str(edge.target)
        source = lookup.get(source_id)
        target = lookup.get(target_id)
        if source is None or target is None:
            continue
        pairs = expand_cluster_shortcut_pair(
            source_id,
            target_id,
            cluster_membership=membership,
            cluster_ids=cluster_ids,
        )
        for pair in pairs:
            expanded.add(pair)
            metadata_by_pair[pair] = deepcopy(layer.edge_metadata.get(f"{source_id}->{target_id}", {}))
    return [(source, target, metadata_by_pair.get((source, target), {})) for source, target in sorted(expanded)]


def to_unified_network_json(state: TopologyEditorState) -> dict[str, Any]:
    normalize_topology_editor_state(state)
    isolated_layers: list[dict[str, Any]] = []
    cross_groups: dict[
        tuple[str, str],
        dict[tuple[str, str], dict[str, Any]],
    ] = {}
    lookup = node_by_id(state)
    cluster_ids = {
        node_id
        for node_id, node in lookup.items()
        if node_kind(node) == NODE_CLUSTER
    }
    definition_by_key = {
        definition.layer_key: definition
        for definition in state.cross_layer_definitions
    }
    definition_by_unordered_pair = {
        frozenset(
            (definition.bottom_layer_key, definition.top_layer_key)
        ): definition
        for definition in state.cross_layer_definitions
    }

    for layer in sorted(state.layer_, key=lambda item: item.layer_id):
        standalone_nodes = []
        for node in sorted(layer.nodes, key=lambda item: (node_kind(item), node_label(item).lower(), item.id)):
            if node_kind(node) == NODE_CLUSTER:
                continue
            descriptor = _descriptor_payload_for_node(state, node)
            standalone_nodes.append(descriptor)

        edge_defs = []
        for source_id, target_id, extras in _expanded_layer_edge_pairs(state, layer):
            edge_def = {"source_element_id": source_id, "target_element_id": target_id}
            edge_def.update(deepcopy(extras))
            edge_defs.append(edge_def)

        isolated_layers.append(
            {
                "meta": {
                    "kind": "isolated_layer_network",
                    "layer_key": _ensure_layer_key(layer),
                    "layer_label": layer_display_label(layer),
                    "source_system": "topology_plotly_editor",
                    "editor_cluster_membership": {
                        cluster_id: sorted(child_ids)
                        for cluster_id, child_ids in layer.cluster_membership.items()
                    },
                    "editor_cluster_form": deepcopy(layer.cluster_form),
                },
                "network": {
                    "clusters": [],
                    "standalone_nodes": standalone_nodes,
                    "edges": edge_defs,
                },
            }
        )

        for edge in layer.edges:
            if edge_kind(edge) != EDGE_CROSS_LAYER:
                continue
            source = lookup.get(str(edge.source))
            target = lookup.get(str(edge.target))
            if source is None or target is None:
                continue
            source_layer_id = node_layer_id(source)
            target_layer_id = node_layer_id(target)
            source_layer = get_layer(state, source_layer_id)
            target_layer = get_layer(state, target_layer_id)
            source_key = _ensure_layer_key(source_layer)
            target_key = _ensure_layer_key(target_layer)
            definition = definition_by_key.get(
                str((edge.data or {}).get("synthetic_layer_key", "") or "")
            ) or definition_by_unordered_pair.get(
                frozenset((source_key, target_key))
            )
            group_key = (
                (
                    definition.bottom_layer_key,
                    definition.top_layer_key,
                )
                if definition is not None
                else (source_key, target_key)
            )
            cross_membership = {
                **source_layer.cluster_membership,
                **target_layer.cluster_membership,
            }
            shortcut_metadata = deepcopy(
                source_layer.edge_metadata.get(
                    f"{edge.source}->{edge.target}",
                    {},
                )
            )
            expanded_pairs = expand_cluster_shortcut_pair(
                str(edge.source),
                str(edge.target),
                cluster_membership=cross_membership,
                cluster_ids=cluster_ids,
            )
            if not expanded_pairs:
                continue
            group = cross_groups.setdefault(
                group_key,
                {},
            )
            for pair in expanded_pairs:
                group[pair] = deepcopy(shortcut_metadata)

    cross_layers: list[dict[str, Any]] = []
    layer_by_key = {
        _ensure_layer_key(layer): layer for layer in state.layer_
    }
    all_cross_pairs = set(cross_groups)
    all_cross_pairs.update(
        (definition.bottom_layer_key, definition.top_layer_key)
        for definition in state.cross_layer_definitions
    )
    for source_key, target_key in sorted(all_cross_pairs):
        source_layer = layer_by_key.get(source_key)
        target_layer = layer_by_key.get(target_key)
        if source_layer is None or target_layer is None:
            continue
        definition = definition_by_unordered_pair.get(
            frozenset((source_key, target_key))
        )
        edge_pairs = cross_groups.get((source_key, target_key), {})
        source_layer_id = int(source_layer.layer_id)
        participant_ids = sorted(
            {source_id for source_id, _ in edge_pairs}
            | {target_id for _, target_id in edge_pairs}
            | set(
                definition.participant_positions
                if definition is not None
                else {}
            )
        )
        participants = []
        for participant_id in participant_ids:
            node = lookup[participant_id]
            participant_layer = get_layer(state, node_layer_id(node))
            participants.append(
                {
                    "element_id": participant_id,
                    "element_type": node_kind(node),
                    "label": node_label(node),
                    "origin_layer_key": _ensure_layer_key(participant_layer),
                    "inter_layer_role": "bottom" if node_layer_id(node) == source_layer_id else "top",
                }
            )
        edge_defs = []
        for (source_id, target_id), edge_metadata in sorted(edge_pairs.items()):
            edge_def = {
                "source_element_id": source_id,
                "target_element_id": target_id,
            }
            edge_def.update(deepcopy(edge_metadata))
            edge_defs.append(edge_def)
        synthetic_key = (
            definition.layer_key
            if definition is not None
            else f"cross__{source_key}__to__{target_key}"
        )
        definition_meta = dict(
            definition.layer_meta if definition is not None else {}
        )
        source_system = str(
            definition_meta.get("source_system", "topology_plotly_editor")
            or "topology_plotly_editor"
        )
        cross_layers.append(
            {
                "meta": {
                    "kind": "cross_layer_network",
                    "layer_key": synthetic_key,
                    "layer_label": (
                        definition.layer_label
                        if definition is not None
                        else f"{source_key} -> {target_key}"
                    ),
                    "source_system": source_system,
                },
                "cross_layer_network": {
                    "synthetic_layer_key": synthetic_key,
                    "bottom_layer_key": source_key,
                    "top_layer_key": target_key,
                    "participants": participants,
                    "edges": edge_defs,
                },
            }
        )

    return {
        "meta": {"kind": "unified_network", "source_system": "topology_plotly_editor"},
        "isolated_layers": isolated_layers,
        "cross_layers": cross_layers,
    }


def from_unified_network_json(payload: dict[str, Any]) -> TopologyEditorState:
    meta = payload.get("meta", {})
    if meta.get("kind") != "unified_network":
        raise TopologyValidationError("Expected meta.kind 'unified_network'.")
    state = TopologyEditorState()
    layer_by_key: dict[str, layer_container] = {}
    for isolated in payload.get("isolated_layers", []):
        layer_id = _next_layer_id(state)
        layer_meta = dict(isolated.get("meta", {}) or {})
        layer = layer_container(
            layer_id=layer_id,
            layer_key=str(layer_meta.get("layer_key") or f"layer_{layer_id}"),
            layer_label=str(layer_meta.get("layer_label") or f"Layer {layer_id}"),
            layer_kind="isolated_import",
            layer_meta={"source_system": str(layer_meta.get("source_system", "") or "")},
        )
        state.layer_.append(layer)
        layer_by_key[layer.layer_key] = layer
        for raw_node in isolated.get("network", {}).get("standalone_nodes", []):
            kind = str(raw_node.get("element_type") or raw_node.get("type") or NODE_AGENT).lower()
            node_id = str(raw_node.get("element_id") or raw_node.get("id") or "").strip()
            if not node_id:
                continue
            node = make_node(
                node_id=node_id,
                kind=kind,
                layer_id=layer.layer_id,
                label=str(raw_node.get("label") or node_id),
                x=float(len(layer.nodes) % 5),
                y=float(len(layer.nodes) // 5),
            )
            layer.nodes.append(node)
            if kind == NODE_GENERATOR:
                state.generator_descriptors[node_id] = _normalized_generator_settings(raw_node, element_id=node_id)
            else:
                state.agent_descriptors[node_id] = _normalized_agent_settings(raw_node, element_id=node_id)
        for edge_def in isolated.get("network", {}).get("edges", []):
            source_id = str(edge_def.get("source_element_id", "")).strip()
            target_id = str(edge_def.get("target_element_id", "")).strip()
            if source_id and target_id:
                layer.edges.append(make_edge(source_id, target_id, EDGE_WITHIN_LAYER))
        editor_membership = layer_meta.get("editor_cluster_membership", {})
        if isinstance(editor_membership, dict):
            layer.cluster_membership = {
                str(cluster_id): set(str(child_id) for child_id in child_ids)
                for cluster_id, child_ids in editor_membership.items()
                if isinstance(child_ids, list)
            }
    for cross in payload.get("cross_layers", []):
        cross_payload = cross.get("cross_layer_network", {})
        cross_meta = dict(cross.get("meta", {}) or {})
        bottom_key = str(cross_payload.get("bottom_layer_key", "") or "")
        top_key = str(cross_payload.get("top_layer_key", "") or "")
        source_layer = layer_by_key.get(bottom_key)
        target_layer = layer_by_key.get(top_key)
        if source_layer is None or target_layer is None:
            continue
        synthetic_key = str(
            cross_payload.get("synthetic_layer_key")
            or cross_meta.get("layer_key")
            or f"cross__{bottom_key}__to__{top_key}"
        )
        participant_ids = {
            str(participant.get("element_id", "") or "").strip()
            for participant in list(cross_payload.get("participants", []) or [])
            if isinstance(participant, dict)
        }
        participant_positions = {
            node.id: node_xy(node)
            for node in [*source_layer.nodes, *target_layer.nodes]
            if not participant_ids or node.id in participant_ids
        }
        definition_meta = {
            key: deepcopy(value)
            for key, value in cross_meta.items()
            if key not in {"kind", "layer_key", "layer_label"}
        }
        definition_meta.update(
            {
                "synthetic_layer_key": synthetic_key,
                "bottom_layer_key": bottom_key,
                "top_layer_key": top_key,
            }
        )
        state.cross_layer_definitions.append(
            CrossLayerDefinition(
                layer_id=_next_layer_id(state),
                layer_key=synthetic_key,
                layer_label=str(
                    cross_meta.get("layer_label")
                    or f"Cross {bottom_key} -> {top_key}"
                ),
                bottom_layer_key=bottom_key,
                top_layer_key=top_key,
                layer_meta=definition_meta,
                participant_positions=participant_positions,
            )
        )
        for edge_def in cross_payload.get("edges", []):
            source_id = str(edge_def.get("source_element_id", "")).strip()
            target_id = str(edge_def.get("target_element_id", "")).strip()
            if source_id and target_id:
                source_layer.edges.append(
                    make_edge(
                        source_id,
                        target_id,
                        EDGE_CROSS_LAYER,
                        data={"synthetic_layer_key": synthetic_key},
                    )
                )
                extras = {
                    key: deepcopy(value)
                    for key, value in dict(edge_def).items()
                    if key not in {"source_element_id", "target_element_id"}
                }
                if extras:
                    source_layer.edge_metadata[
                        f"{source_id}->{target_id}"
                    ] = extras
    set_full_view(state)
    normalize_topology_editor_state(state)
    return state


def _set_notice(session_state: Any, level: str, message: str) -> None:
    session_state[_widget_key('notice')] = {"level": level, "message": message}


def _render_notice(st: Any) -> None:
    notice = st.session_state.pop(_widget_key('notice'), None)
    if not isinstance(notice, dict):
        return
    level = str(notice.get("level", "info"))
    message = str(notice.get("message", ""))
    if not message:
        return
    if level == "success":
        st.toast(message, icon=":material/check_circle:")
    elif level == "warning":
        st.warning(f"**Topology action partly completed**\n\n{message}")
    elif level == "error":
        st.error(f"**Topology action failed**\n\n{message}")
    else:
        st.caption(message)


def _ensure_streamlit_state(st: Any) -> TopologyEditorState:
    if _widget_key('state') not in st.session_state:
        st.session_state[_widget_key('state')] = build_default_state()
    state = hydrate_topology_editor_state(st.session_state[_widget_key('state')])
    if state is None:
        state = build_default_state()
    st.session_state[_widget_key('state')] = state
    if not isinstance(state.visible_layer_ids, set):
        state.visible_layer_ids = set(state.visible_layer_ids or [])
    if not state.visible_layer_ids and state.layer_:
        set_full_view(state)
    normalize_topology_editor_state(state)
    _apply_pending_widget_sync(st, state)
    sanitize_widget_state(st, state)
    return state


def _button_success(st: Any, message: str) -> None:
    _set_notice(st.session_state, "success", message)
    # A committed structural change rides the cover through the rebuild it
    # already triggers; a failed commit uncovers before its error notice.
    _finish_action_cover(_invoke_before_rerun_callback())
    st.rerun()


def _button_error(st: Any, exc: Exception) -> None:
    logger.warning("Topology action failed: %s", exc, exc_info=True)
    hooks = _ACTIONS.get().hooks
    if hooks is not None:
        hooks.rollback()
    _set_notice(
        st.session_state,
        "error",
        "Review the selected topology values and try again.",
    )
    if hooks is None:
        _invoke_before_rerun_callback()
    _finish_action_cover(False)
    st.rerun()


def _button_rejected(st: Any, message: str) -> None:
    """Report a stale or empty request without crossing the commit barrier."""

    _set_notice(
        st.session_state,
        "warning",
        str(message or "Selection is no longer valid."),
    )
    # Rejected before the mutation, so no cover was shown; finish stays a
    # no-op unless a future path rejects after showing one.
    _finish_action_cover(False)
    st.rerun()


def _button_batch_result(st: Any, result: dict[str, Any]) -> None:
    message = str(result.get("message", "") or "Batch action complete.")
    errors = list(result.get("errors", []) or [])
    skipped = list(result.get("skipped", []) or [])
    skipped_count = int(result.get("skipped_count", len(skipped)) or 0)
    changed = bool(result.get("changed", False))
    if errors:
        level = "warning" if changed else "error"
    elif skipped or skipped_count:
        level = "warning"
    else:
        level = "success" if changed else "info"
    _set_notice(st.session_state, level, message)
    committed = _invoke_before_rerun_callback()
    # Carry the cover only for an outcome that changed the committed
    # topology: partial success (errors on a changed batch) rebuilds like a
    # success, while a no-change or failed batch uncovers for its notice.
    _finish_action_cover(committed and changed)
    st.rerun()


def _invoke_before_rerun_callback() -> bool:
    """Cross the commit barrier and report whether the change held.

    A lazy controller reports its own commit; the legacy callback path has no
    transaction, so its completion counts as held.
    """
    actions = _ACTIONS.get()
    if actions.hooks is not None:
        return bool(actions.hooks.commit())
    if actions.before_rerun is not None:
        actions.before_rerun()
    return True


def _invoke_action_begin_callback() -> None:
    hooks = _ACTIONS.get().hooks
    if hooks is not None:
        hooks.begin()


def _show_action_cover() -> None:
    """Paint the shared loading cover before this action's heavy work."""
    cover = _ACTIONS.get().cover
    if cover is not None:
        cover.show()


def _finish_action_cover(carry: bool) -> None:
    """Hand the action's outcome to the cover shown for it, if any."""
    cover = _ACTIONS.get().cover
    if cover is not None:
        cover.finish(carry)


def _toolbox_layer_ids(state: TopologyEditorState) -> list[int]:
    return [layer.layer_id for layer in sorted(state.layer_, key=lambda item: item.layer_id)]


def _render_layer_visibility_control(
    st: Any,
    state: TopologyEditorState,
) -> None:
    layer_ids = _toolbox_layer_ids(state)
    default_kwargs = {}
    if _widget_key('visible_layers_widget') not in st.session_state:
        default_kwargs["default"] = [
            layer_id
            for layer_id in layer_ids
            if layer_id in state.visible_layer_ids
        ]
    visible = st.multiselect(
        "Visible layers",
        options=layer_ids,
        format_func=layer_id_display_label,
        key=_widget_key('visible_layers_widget'),
        help="Choose which layer planes, nodes, and edges are rendered.",
        **default_kwargs,
    )
    visible = _sanitize_layer_list(visible, set(layer_ids))
    if not visible:
        st.caption("At least one layer must remain visible.")
    apply_clicked = st.button(
        "Apply Visible Layers",
        width="stretch",
        disabled=(not visible or set(visible) == state.visible_layer_ids),
    )
    if not apply_clicked:
        return
    if not visible:
        _button_rejected(st, "Select at least one live layer before applying the view.")
        return
    try:
        _invoke_action_begin_callback()
        set_visible_layers(state, visible)
        validate_topology_identity_integrity(state)
    except Exception as exc:
        _button_error(st, exc)
        return
    _queue_selected_element_sync(st, state.selected_element_id)
    layer_word = "layer" if len(state.visible_layer_ids) == 1 else "layers"
    _button_success(
        st,
        f"Showing {len(state.visible_layer_ids)} {layer_word}.",
    )


def render_layer_visibility_controls(
    st: Any,
    state: TopologyEditorState,
    *,
    key_prefix: str = "topology_plotly_editor",
    before_rerun: Callable[[], None] | None = None,
    action_hooks: TopologyActionHooks | None = None,
) -> TopologyEditorState:
    """Render staged layer visibility and its explicit Apply action."""

    with _toolbox_scope(key_prefix, action_hooks, before_rerun):
        normalize_topology_editor_state(state)
        _sanitize_visible_layer_widget_state(_session_state_for(st), state)
        _render_layer_visibility_control(st, state)
        return state


def _render_add_layer_tools(st: Any, state: TopologyEditorState, *, disabled: bool = False) -> None:
    if st.button("Add Layer", width="stretch", disabled=disabled):
        # The cover paints before the rollback snapshot of this action.
        _show_action_cover()
        try:
            _invoke_action_begin_callback()
            layer = add_layer(state)
        except Exception as exc:
            _button_error(st, exc)
            return
        _queue_visible_layers_sync(st, state)
        _button_success(st, f"Added {layer_display_label(layer)}.")


def _layer_action_disabled_states(
    selected_layer_ids: list[int],
    all_layer_ids: list[int],
    *,
    disabled: bool = False,
) -> tuple[bool, bool, bool]:
    would_remove_all = bool(selected_layer_ids) and len(
        set(selected_layer_ids)
    ) >= len(all_layer_ids)
    remove_disabled = disabled or not selected_layer_ids or would_remove_all
    swap_disabled = disabled or len(selected_layer_ids) != 2
    return remove_disabled, swap_disabled, would_remove_all


def _render_layer_action_tools(
    st: Any,
    state: TopologyEditorState,
    *,
    disabled: bool = False,
) -> None:
    layer_ids = _toolbox_layer_ids(state)
    default_kwargs = {}
    if _widget_key('layer_action_layers') not in st.session_state:
        default_kwargs["default"] = []
    selected_layer_ids = st.multiselect(
        "Layer(s)",
        options=layer_ids,
        format_func=layer_id_display_label,
        key=_widget_key('layer_action_layers'),
        disabled=disabled,
        help=(
            "Duplicate or remove one or more selected layers, or select "
            "exactly two layers to swap their contents."
        ),
        **default_kwargs,
    )
    selected_layer_ids = _sanitize_layer_list(
        selected_layer_ids,
        set(layer_ids),
    )
    remove_disabled, swap_disabled, would_remove_all = (
        _layer_action_disabled_states(
            selected_layer_ids,
            layer_ids,
            disabled=disabled,
        )
    )
    if would_remove_all:
        st.caption("At least one layer must remain.")

    duplicate_disabled = disabled or not selected_layer_ids
    duplicate_col, swap_col, remove_col = st.columns(3)
    with duplicate_col:
        duplicate_clicked = st.button(
            "Duplicate Layers",
            width="stretch",
            disabled=duplicate_disabled,
        )
    with swap_col:
        swap_clicked = st.button(
            "Swap Contents",
            width="stretch",
            disabled=swap_disabled,
        )
    with remove_col:
        remove_clicked = st.button(
            "Remove Layers",
            width="stretch",
            disabled=remove_disabled,
        )

    if duplicate_clicked:
        # Cover the workspace before the full rollback deepcopy and the
        # layer clone run; the cover stays for the committed rebuild.
        _show_action_cover()
        try:
            _invoke_action_begin_callback()
            result = duplicate_layers(state, selected_layer_ids)
        except Exception as exc:
            _button_error(st, exc)
        else:
            _queue_visible_layers_sync(st, state)
            _queue_selected_element_sync(st, state.selected_element_id)
            _button_batch_result(st, result)

    if remove_clicked:
        # Same heavy cascade: snapshot, layer/cluster/edge removal, commit.
        _show_action_cover()
        try:
            _invoke_action_begin_callback()
            result = batch_remove_layers(state, selected_layer_ids)
        except Exception as exc:
            _button_error(st, exc)
        else:
            _queue_visible_layers_sync(st, state)
            _queue_selected_element_sync(st, state.selected_element_id)
            _button_batch_result(st, result)

    if swap_clicked:
        # Swapping two layers' contents copies as much state as duplicating
        # one, so it runs under the same cover.
        _show_action_cover()
        try:
            _invoke_action_begin_callback()
            message = swap_layer_contents(
                state,
                int(selected_layer_ids[0]),
                int(selected_layer_ids[1]),
            )
        except Exception as exc:
            _button_error(st, exc)
        else:
            _queue_visible_layers_sync(st, state)
            _button_success(st, message)


def _render_layer_tools(
    st: Any,
    state: TopologyEditorState,
    *,
    disabled: bool = False,
    layer_action_renderer: Callable[[Any, TopologyEditorState, bool], None]
    | None = None,
    before_add_layer: Callable[[], None] | None = None,
    show_add_layer: bool = True,
) -> None:
    st.subheader("Layer view")
    if before_add_layer is not None:
        before_add_layer()
    if show_add_layer:
        _render_add_layer_tools(st, state, disabled=disabled)
    if layer_action_renderer is None:
        _render_layer_action_tools(st, state, disabled=disabled)
    else:
        layer_action_renderer(st, state, disabled)


def render_add_layer_control(
    st: Any,
    state: TopologyEditorState,
    *,
    key_prefix: str = "topology_plotly_editor",
    disabled: bool = False,
    before_rerun: Callable[[], None] | None = None,
    action_hooks: TopologyActionHooks | None = None,
    action_cover: TopologyActionCover | None = None,
) -> TopologyEditorState:
    """Render Add Layer with the same transaction and widget ownership."""

    with _toolbox_scope(key_prefix, action_hooks, before_rerun, action_cover):
        normalize_topology_editor_state(state)
        _render_add_layer_tools(st, state, disabled=disabled)
        return state


def render_layer_action_controls(
    st: Any,
    state: TopologyEditorState,
    *,
    key_prefix: str = "topology_plotly_editor",
    disabled: bool = False,
    before_rerun: Callable[[], None] | None = None,
    action_hooks: TopologyActionHooks | None = None,
    action_cover: TopologyActionCover | None = None,
) -> TopologyEditorState:
    """Render only the fresh-state Layer(s) selector and action buttons."""

    with _toolbox_scope(key_prefix, action_hooks, before_rerun, action_cover):
        # Hydration and the parent toolbox prepare the graph. Staging only needs layer IDs.
        _sanitize_layer_key_list(
            _session_state_for(st),
            _widget_key('layer_action_layers'),
            {int(layer.layer_id) for layer in state.layer_},
        )
        _render_layer_action_tools(st, state, disabled=disabled)
        return state


def _add_target_layer_id_for_ui(st: Any, state: TopologyEditorState) -> int:
    visible_layer_ids = renderable_layer_ids(state)
    if not visible_layer_ids:
        set_full_view(state)
        visible_layer_ids = renderable_layer_ids(state)
    if len(visible_layer_ids) == 1:
        return int(visible_layer_ids[0])

    staged_layer_id = st.session_state.get(_widget_key('add_layer_target'))
    default_layer_id = (
        int(staged_layer_id)
        if staged_layer_id in visible_layer_ids
        else state.active_layer_id
        if state.active_layer_id in visible_layer_ids
        else int(visible_layer_ids[0])
    )
    selected_layer_id = st.selectbox(
        "Add to layer",
        options=visible_layer_ids,
        index=visible_layer_ids.index(default_layer_id),
        format_func=layer_id_display_label,
        key=_widget_key('add_layer_target'),
        help=(
            "Choose the visible layer that receives the next Agent, Generator, "
            "or Cluster. The topology changes only when an Add button is used."
        ),
    )
    return int(selected_layer_id)


def _node_option_label(state: TopologyEditorState, node_id: str) -> str:
    return _layer_qualified_node_label(state, get_node(state, node_id))


def apply_toolbox_add_action(
    state: TopologyEditorState,
    *,
    action: str,
    target_layer_id: int,
    agent_count: int = DEFAULT_CLUSTER_AGENT_COUNT,
    radius: float = DEFAULT_CLUSTER_RADIUS,
) -> tuple[StreamlitFlowNode, str]:
    """Apply one staged Add form action with the legacy canonical outcome."""

    target_layer_id = int(target_layer_id)
    get_layer(state, target_layer_id)
    state.active_layer_id = target_layer_id
    if action == NODE_CLUSTER:
        node = add_cluster(
            state,
            layer_id=target_layer_id,
            agent_count=agent_count,
            radius=radius,
        )
        message = (
            f"Added {node.id} with {int(agent_count)} child agent(s)."
        )
    elif action == NODE_AGENT:
        node = add_node(
            state,
            kind=NODE_AGENT,
            layer_id=target_layer_id,
        )
        message = f"Added {node.id}."
    elif action == NODE_GENERATOR:
        node = add_node(
            state,
            kind=NODE_GENERATOR,
            layer_id=target_layer_id,
        )
        message = f"Added {node.id}."
    else:
        raise TopologyValidationError(
            f"Unsupported Toolbox Add action: {action}"
        )
    state.selected_element_id = node.id
    touch_topology(state)
    return node, message


def _render_cluster_visibility_tools(
    st: Any,
    state: TopologyEditorState,
    *,
    cluster_visibility_callback: Callable[[TopologyEditorState], None] | None = None,
) -> None:
    """Render the globally staged canonical source-cluster visibility form."""

    cluster_ids = cluster_options_across_layers(state)
    if cluster_ids:
        cluster_layers = cluster_layer_id_map(state)
        default_kwargs = {}
        if _widget_key('hide_clusters') not in st.session_state:
            default_kwargs["default"] = [
                cluster_id
                for cluster_id in cluster_ids
                if cluster_id
                in state.collapsed_by_layer.get(
                    cluster_layers[cluster_id],
                    set(),
                )
            ]
        draft_inputs = _preview_draft_inputs(st)
        with st.form(f"{_widget_key('hide_clusters')}_form", border=False) if not draft_inputs else nullcontext():
            collapsed = st.multiselect(
                "Hide cluster(s)",
                options=cluster_ids,
                format_func=option_label_formatter(
                    state,
                    cluster_ids,
                    _layer_qualified_node_label,
                    cluster_visibility_option_label,
                ),
                key=_widget_key('hide_clusters'),
                help=(
                    "Collapsed clusters keep the hub visible and hide child "
                    "agents plus membership edges. Press Apply to update the view."
                ),
                **default_kwargs,
            )
            apply_clicked = st.button(
                "Apply", width="stretch", key=f"{_widget_key('hide_clusters')}_apply",
            ) if draft_inputs else st.form_submit_button(
                "Apply",
                width="stretch",
                key=f"{_widget_key('hide_clusters')}_apply",
            )
        if apply_clicked:
            current_state = state
            try:
                current_state = hydrate_topology_editor_state(
                    st.session_state.get(_widget_key('state'))
                ) or state
                changed = update_cluster_visibility_view(
                    current_state,
                    st.session_state.get(_widget_key('hide_clusters'), collapsed),
                    sync_view=cluster_visibility_callback,
                )
                st.session_state[_widget_key('state')] = current_state
            except Exception as exc:
                logger.warning("Cluster visibility update failed: %s", exc, exc_info=True)
                st.session_state[_widget_key('pending_hide_clusters')] = sorted(
                    cluster_id
                    for cluster_ids in current_state.collapsed_by_layer.values()
                    for cluster_id in cluster_ids
                )
                _set_notice(st.session_state, "error", "Cluster visibility could not be updated. The previous view was restored.")
                st.rerun()
                return
            if changed:
                _set_notice(st.session_state, "success", "Cluster visibility updated.")
                st.rerun()


def _render_node_tools(
    st: Any, state: TopologyEditorState, *, disabled: bool = False,
    cluster_visibility_callback: Callable[[TopologyEditorState], None] | None = None,
) -> None:
    st.subheader("Elements")
    draft_inputs = _preview_draft_inputs(st)
    submit = st.button if draft_inputs else st.form_submit_button
    with st.form(f"{_widget_key('state')}_add_element_form", border=False) if not draft_inputs else nullcontext():
        target_layer_id = _add_target_layer_id_for_ui(st, state)
        cluster_count_col, cluster_radius_col = st.columns(2)
        with cluster_count_col:
            agent_count = int(
                st.number_input(
                    "Agent per Cluster",
                    min_value=CLUSTER_AGENT_MIN,
                    max_value=CLUSTER_AGENT_MAX,
                    value=DEFAULT_CLUSTER_AGENT_COUNT,
                    step=1,
                    key=_widget_key('cluster_agent_count'),
                    disabled=disabled,
                )
            )
        with cluster_radius_col:
            radius = float(
                st.selectbox(
                    "Cluster radius",
                    options=CLUSTER_RADIUS_OPTIONS,
                    index=CLUSTER_RADIUS_OPTIONS.index(DEFAULT_CLUSTER_RADIUS),
                    key=_widget_key('cluster_radius'),
                    disabled=disabled,
                )
            )
        add_cluster_clicked = submit(
            "Add Agent Cluster",
            width="stretch",
            disabled=disabled,
        )
        add_agent_col, add_generator_col = st.columns(2)
        with add_agent_col:
            add_agent_clicked = submit(
                "Add Agent Node",
                width="stretch",
                disabled=disabled,
            )
        with add_generator_col:
            add_generator_clicked = submit(
                "Add Generator Node",
                width="stretch",
                disabled=disabled,
            )

    add_action = (
        NODE_CLUSTER
        if add_cluster_clicked
        else NODE_AGENT
        if add_agent_clicked
        else NODE_GENERATOR
        if add_generator_clicked
        else ""
    )
    if add_action:
        if add_action == NODE_CLUSTER:
            # Only the cluster spawn takes the cover: it snapshots, spawns a
            # hub plus up to CLUSTER_AGENT_MAX children and their membership
            # edges. Single-node additions keep their immediate feedback.
            _show_action_cover()
        try:
            _invoke_action_begin_callback()
            node, message = apply_toolbox_add_action(
                state,
                action=add_action,
                target_layer_id=target_layer_id,
                agent_count=agent_count,
                radius=radius,
            )
        except Exception as exc:
            _button_error(st, exc)
            return
        _queue_selected_element_sync(st, node.id)
        _button_success(st, message)

    _render_cluster_visibility_tools(st, state, cluster_visibility_callback=cluster_visibility_callback)


def _directed_target_options(state: TopologyEditorState, source_id: str) -> list[str]:
    visible_ids = sorted(visible_node_ids(state))
    if not source_id:
        return visible_ids
    try:
        source = get_node(state, source_id)
    except TopologyValidationError:
        return visible_ids
    return [node_id for node_id in visible_ids if node_id != source.id]


def _render_edge_tools(st: Any, state: TopologyEditorState, *, disabled: bool = False) -> None:
    st.subheader("Directed edges")
    visible_ids = sorted(visible_node_ids(state))
    if len(visible_ids) < 2:
        st.caption("Show at least two elements to edit directed edges.")
        return

    format_endpoint = option_label_formatter(
        state, visible_ids, _layer_qualified_node_label, _node_option_label
    )
    source_col, target_col = st.columns(2)
    with source_col:
        source_ids = st.multiselect(
            "Source(s)",
            options=visible_ids,
            default=[
                node_id
                for node_id in st.session_state.get(_widget_key('edge_sources'), [])
                if node_id in visible_ids
            ],
            format_func=format_endpoint,
            key=_widget_key('edge_sources'),
            disabled=disabled,
            help="Every selected source will be paired with every selected target.",
        )
    with target_col:
        target_ids = st.multiselect(
            "Target(s)",
            options=visible_ids,
            default=[
                node_id
                for node_id in st.session_state.get(_widget_key('edge_targets'), [])
                if node_id in visible_ids
            ],
            format_func=format_endpoint,
            key=_widget_key('edge_targets'),
            disabled=disabled,
            help="Self-pairs and existing edges are skipped automatically.",
        )

    add_preview = preview_batch_add_directed_edges(state, source_ids, target_ids)
    if source_ids or target_ids:
        st.caption(
            f"{len(add_preview['new_pairs'])} new edges · "
            f"{len(add_preview['skipped_self'])} self-links skipped · "
            f"{len(add_preview['skipped_existing'])} existing edges skipped"
        )

    add_clicked = st.button(
        "Add Directed Edges",
        width="stretch",
        disabled=disabled or not add_preview["new_pairs"],
    )
    if add_clicked:
        if not add_preview["new_pairs"]:
            _button_rejected(
                st,
                "The selected endpoints are stale or do not create a new edge.",
            )
            return
        # A Cartesian source-by-target batch can add hundreds of edges in one
        # commit; cover the workspace before the snapshot and the batch run.
        _show_action_cover()
        try:
            _invoke_action_begin_callback()
            result = batch_add_directed_edges(state, source_ids, target_ids)
            validate_topology_identity_integrity(state)
        except Exception as exc:
            _button_error(st, exc)
        else:
            _button_batch_result(st, result)


def render_edge_action_controls(
    st: Any,
    state: TopologyEditorState,
    *,
    key_prefix: str = "topology_plotly_editor",
    disabled: bool = False,
    before_rerun: Callable[[], None] | None = None,
    action_hooks: TopologyActionHooks | None = None,
    action_cover: TopologyActionCover | None = None,
) -> TopologyEditorState:
    """Render only fresh-state directed-edge staging and application."""

    with _toolbox_scope(key_prefix, action_hooks, before_rerun, action_cover):
        normalize_topology_editor_state(state)
        session_state = _session_state_for(st)
        live_node_ids = set(visible_node_ids(state))
        _sanitize_node_key_list(session_state, _widget_key('edge_sources'), live_node_ids)
        _sanitize_node_key_list(session_state, _widget_key('edge_targets'), live_node_ids)
        _render_edge_tools(st, state, disabled=disabled)
        return state


def _render_removal_tools(st: Any, state: TopologyEditorState, *, disabled: bool = False) -> None:
    removable_ids = sorted(visible_node_ids(state))
    edge_options = directed_edge_option_keys(state, visible_only=True)
    if not removable_ids and not edge_options:
        return

    st.divider()
    if st.session_state.get("simulation_dashboard_layout") != "Preview":
        st.caption("Remove elements and edges")
    element_col, edge_col = st.columns(2)
    with element_col:
        remove_node_ids = st.multiselect(
            "Element(s) to remove",
            options=removable_ids,
            default=[
                node_id
                for node_id in st.session_state.get(_widget_key('remove_elements'), [])
                if node_id in removable_ids
            ],
            format_func=option_label_formatter(
                state, removable_ids, _layer_qualified_node_label, _node_option_label
            ),
            key=_widget_key('remove_elements'),
            disabled=disabled or not removable_ids,
            help="Remove selected elements. Selecting a cluster also removes its child agents.",
        )
    with edge_col:
        remove_edge_keys = st.multiselect(
            "Directed edges to remove",
            options=edge_options,
            default=[
                edge_key
                for edge_key in st.session_state.get(_widget_key('remove_edges'), [])
                if edge_key in edge_options
            ],
            format_func=lambda edge_key: edge_key.replace("->", " -> "),
            key=_widget_key('remove_edges'),
            disabled=disabled or not edge_options,
            help="Cluster membership edges are not listed here.",
        )

    remove_element_col, remove_edge_col = st.columns(2)
    with remove_element_col:
        remove_elements_clicked = st.button(
            "Remove Selected Elements",
            width="stretch",
            disabled=disabled or not remove_node_ids,
        )
        if remove_elements_clicked:
            live_remove_node_ids = [
                node_id
                for node_id in remove_node_ids
                if node_id in visible_node_ids(state)
            ]
            if not live_remove_node_ids:
                _button_rejected(
                    st,
                    "The selected elements are no longer available for removal.",
                )
                return
            # Batch node removal cascades through clusters, child agents and
            # incident edges; cover before the snapshot and the cascade.
            _show_action_cover()
            try:
                _invoke_action_begin_callback()
                result = batch_remove_nodes(state, live_remove_node_ids)
                validate_topology_identity_integrity(state)
            except Exception as exc:
                _button_error(st, exc)
            else:
                _queue_selected_element_sync(st, state.selected_element_id)
                _button_batch_result(st, result)
    with remove_edge_col:
        remove_edges_clicked = st.button(
            "Remove Selected Edges",
            width="stretch",
            disabled=disabled or not remove_edge_keys,
        )
        if remove_edges_clicked:
            live_edge_options = set(edge_options)
            live_edge_keys = [
                edge_key
                for edge_key in remove_edge_keys
                if edge_key in live_edge_options
            ]
            if not live_edge_keys:
                _button_rejected(
                    st,
                    "The selected directed edges are no longer available for removal.",
                )
                return
            # A staged edge list can remove a large batch in one commit; cover
            # before the snapshot and the batch removal.
            _show_action_cover()
            try:
                _invoke_action_begin_callback()
                result = batch_remove_directed_edges(state, live_edge_keys)
                validate_topology_identity_integrity(state)
            except Exception as exc:
                _button_error(st, exc)
            else:
                _button_batch_result(st, result)


def render_removal_action_controls(
    st: Any,
    state: TopologyEditorState,
    *,
    key_prefix: str = "topology_plotly_editor",
    disabled: bool = False,
    before_rerun: Callable[[], None] | None = None,
    action_hooks: TopologyActionHooks | None = None,
    action_cover: TopologyActionCover | None = None,
) -> TopologyEditorState:
    """Render only fresh-state element and directed-edge removal actions."""

    with _toolbox_scope(key_prefix, action_hooks, before_rerun, action_cover):
        normalize_topology_editor_state(state)
        session_state = _session_state_for(st)
        live_node_ids = set(visible_node_ids(state))
        _sanitize_node_key_list(
            session_state,
            _widget_key('remove_elements'),
            live_node_ids,
        )
        _sanitize_edge_key_list(
            session_state,
            _widget_key('remove_edges'),
            set(directed_edge_option_keys(state, visible_only=True)),
        )
        _render_removal_tools(st, state, disabled=disabled)
        return state


def _render_toolbox(
    st: Any,
    state: TopologyEditorState,
    *,
    disabled: bool = False,
    show_reset: bool = True,
    show_debug_edges: bool = True,
    cluster_visibility_callback: Callable[[TopologyEditorState], None] | None = None,
    visibility_renderer: Callable[[Any, TopologyEditorState, bool], None]
    | None = None,
    edge_action_renderer: Callable[[Any, TopologyEditorState, bool], None]
    | None = None,
    removal_action_renderer: Callable[[Any, TopologyEditorState, bool], None]
    | None = None,
    layer_action_renderer: Callable[[Any, TopologyEditorState, bool], None]
    | None = None,
    before_add_layer: Callable[[], None] | None = None,
    show_add_layer: bool = True,
) -> None:
    if visibility_renderer is None:
        _render_layer_visibility_control(st, state)
    else:
        visibility_renderer(st, state, disabled)
    with st.container(border=True, height=TOOLBOX_ELEMENTS_CONTAINER_HEIGHT):
        _render_node_tools(st, state, disabled=disabled, cluster_visibility_callback=cluster_visibility_callback)
        st.divider()
        if edge_action_renderer is None:
            _render_edge_tools(st, state, disabled=disabled)
        else:
            edge_action_renderer(st, state, disabled)
        if removal_action_renderer is None:
            _render_removal_tools(st, state, disabled=disabled)
        else:
            removal_action_renderer(st, state, disabled)
    with st.container(border=True):
        _render_layer_tools(
            st,
            state,
            disabled=disabled,
            layer_action_renderer=layer_action_renderer,
            before_add_layer=before_add_layer,
            show_add_layer=show_add_layer,
        )
    if show_reset and st.button(RESET_BUTTON_LABEL, width="stretch", disabled=disabled):
        try:
            _invoke_action_begin_callback()
            st.session_state[_widget_key('state')] = build_default_state()
            st.session_state.pop(_widget_key('selected_element'), None)
            st.session_state.pop(_widget_key('last_selection'), None)
        except Exception as exc:
            _button_error(st, exc)
            return
        _button_success(st, "Editor state reset.")
    if show_debug_edges:
        with st.expander("Current edges"):
            st.dataframe(edge_rows(state), width="stretch", hide_index=True)


def render_topology_toolbox(
    st: Any,
    state: TopologyEditorState,
    *,
    key_prefix: str = "topology_plotly_editor",
    disabled: bool = False,
    show_reset: bool = True,
    show_debug_edges: bool = True,
    before_rerun: Callable[[], None] | None = None,
    action_hooks: TopologyActionHooks | None = None,
    action_cover: TopologyActionCover | None = None,
    cluster_visibility_callback: Callable[[TopologyEditorState], None] | None = None,
    full_rerun_on_view_change: bool = False,
    visibility_renderer: Callable[[Any, TopologyEditorState, bool], None]
    | None = None,
    edge_action_renderer: Callable[[Any, TopologyEditorState, bool], None]
    | None = None,
    removal_action_renderer: Callable[[Any, TopologyEditorState, bool], None]
    | None = None,
    layer_action_renderer: Callable[[Any, TopologyEditorState, bool], None]
    | None = None,
    before_add_layer: Callable[[], None] | None = None,
    show_add_layer: bool = True,
) -> TopologyEditorState:
    """Render only the topology editing toolbox for embedded integrations."""
    with _toolbox_scope(key_prefix, action_hooks, before_rerun, action_cover):
        normalize_topology_editor_state(state)
        prior_view_state = (
            tuple(sorted(state.visible_layer_ids)),
            tuple(
                sorted(
                    (
                        int(layer_id),
                        tuple(sorted(cluster_ids)),
                    )
                    for layer_id, cluster_ids in state.collapsed_by_layer.items()
                )
            ),
        )
        _apply_pending_widget_sync(st, state)
        sanitize_widget_state(st, state)
        _render_notice(st)
        _render_toolbox(
            st,
            state,
            disabled=disabled,
            show_reset=show_reset,
            show_debug_edges=show_debug_edges,
            cluster_visibility_callback=cluster_visibility_callback,
            visibility_renderer=visibility_renderer,
            edge_action_renderer=edge_action_renderer,
            removal_action_renderer=removal_action_renderer,
            layer_action_renderer=layer_action_renderer,
            before_add_layer=before_add_layer,
            show_add_layer=show_add_layer,
        )
        next_view_state = (
            tuple(sorted(state.visible_layer_ids)),
            tuple(
                sorted(
                    (
                        int(layer_id),
                        tuple(sorted(cluster_ids)),
                    )
                    for layer_id, cluster_ids in state.collapsed_by_layer.items()
                )
            ),
        )
        # Cluster Apply has its own view-only synchronization and rerun path.
        if full_rerun_on_view_change and next_view_state[0] != prior_view_state[0]:
            _invoke_before_rerun_callback()
            st.rerun()
        return state


def render_topology_chart(
    st: Any,
    state: TopologyEditorState,
    *,
    key_prefix: str = "topology_plotly_editor",
    selectable: bool = True,
    persist_camera: bool = False,
    show_debug_nodes: bool = True,
    html_reuse: TopologyChartHtmlReuse | None = None,
) -> TopologyEditorState:
    """Render only the Plotly topology chart for embedded integrations.

    ``html_reuse`` applies to the camera-persistent branch only; the
    selectable ``st.plotly_chart`` branch always rebuilds.
    """
    previous_keys = _apply_widget_key_prefix(key_prefix)
    try:
        if persist_camera and html_reuse is not None:
            # Preparation owns the single normalization for this render.
            _render_reusable_topology_chart(
                state,
                prepare_topology_render_inputs(state),
                html_reuse,
            )
        elif persist_camera:
            # build_topology_figure owns normalization for every figure.
            render_camera_persistent_plotly_chart(
                st,
                build_topology_figure(state),
                storage_key=topology_camera_storage_key(),
            )
        elif selectable:
            fig = build_topology_figure(state)
            event = st.plotly_chart(
                fig,
                width="stretch",
                key=_widget_key('chart'),
                on_select="rerun",
                selection_mode="points",
                config={
                    "displaylogo": False,
                    "scrollZoom": True,
                    "responsive": True,
                },
            )
            sync_selection_from_plot_event(
                selected_node_ids_from_event(event),
                state,
                st.session_state,
            )
        else:
            render_camera_persistent_plotly_chart(
                st,
                build_topology_figure(state),
                storage_key=topology_camera_storage_key(),
            )
        if show_debug_nodes:
            with st.expander("Current nodes"):
                st.dataframe(node_rows(state), width="stretch", hide_index=True)
        return state
    finally:
        _restore_widget_keys(previous_keys)


def _access_index(value: Any) -> int:
    normalized = normalize_abm_snapshot_access(value)
    return list(ABM_SNAPSHOT_ACCESS_VALUES).index(normalized)


def _generator_abm_access_index(value: Any) -> int:
    normalized = normalize_generator_abm_access(value)
    return list(GENERATOR_ABM_ACCESS_VALUES).index(normalized)


def _form_data_for_node(state: TopologyEditorState, node: StreamlitFlowNode) -> dict[str, Any]:
    layer = get_layer(state, node_layer_id(node))
    kind = node_kind(node)
    if kind == NODE_AGENT:
        return _normalized_agent_settings(
            {
                **default_agent_settings(node.id),
                **state.agent_descriptors.get(node.id, {}),
                **layer.node_form.get(node.id, {}),
            },
            element_id=node.id,
        )
    if kind == NODE_GENERATOR:
        return _normalized_generator_settings(
            {
                **default_generator_settings(node.id),
                **state.generator_descriptors.get(node.id, {}),
                **layer.node_form.get(node.id, {}),
            },
            element_id=node.id,
        )
    return _normalized_cluster_settings(
        {
            **default_cluster_settings(),
            **layer.cluster_form.get(node.id, {}),
        }
    )


def _render_agent_settings_form(st: Any, state: TopologyEditorState, node: StreamlitFlowNode) -> None:
    from simulation_engine.interface_designs.element_settings_card_editor import render_pathway_runtime_fields
    settings = _form_data_for_node(state, node)
    with st.form(f"settings_agent_{node.id}", border=False):
        st.text_input("ID", value=node.id, disabled=True)
        st.text_input("Element Type", value="Agent", disabled=True)
        label = st.text_input("Label", value=node_label(node))
        narrative = st.text_area("Element Narrative", value=str(settings.get("narrative", "")), height=100)
        element_active = st.checkbox("Element Active", value=bool(settings.get("element_active", True)))
        retrieval_values = render_pathway_runtime_fields(settings, key_for=lambda field: f"topology_{node.id}_{field}")
        memory_summarize = st.checkbox("Memory Summarization", value=bool(settings.get("memory_summarize", True)))
        memory_token_limit = st.number_input(
            "Memory Token Limit",
            min_value=1,
            step=1,
            value=int(settings.get("memory_token_limit", AGENT_MEMORY_TOKEN_LIMIT_DEFAULT)),
        )
        push_inactive = st.checkbox(
            "Push snapshots while inactive",
            value=normalize_push_inactive_snapshots(settings.get("push_inactive_snapshots", DEFAULT_PUSH_INACTIVE_SNAPSHOTS)),
        )
        abm_access = st.selectbox(
            "ABM Snapshot Access",
            options=list(ABM_SNAPSHOT_ACCESS_VALUES),
            index=_access_index(settings.get("abm_snapshot_access", "personal")),
            format_func=abm_snapshot_access_label,
        )
        self_termination_access = st.checkbox(
            "Self-Termination Access",
            value=bool(settings.get("self_termination_access", False)),
        )
        temporary_exit_access = st.checkbox(
            "Temporary exit",
            value=bool(settings.get("temporary_exit_access", False)),
        )
        save = st.form_submit_button("Save")
    if save:
        message = save_node_settings(
            state,
            node.id,
            label=label,
            settings={
                **settings,
                **retrieval_values,
                "narrative": narrative,
                "element_active": element_active,
                "memory_summarize": memory_summarize,
                "memory_token_limit": memory_token_limit,
                "push_inactive_snapshots": push_inactive,
                "abm_snapshot_access": abm_access,
                "self_termination_access": self_termination_access,
                "temporary_exit_access": temporary_exit_access,
            },
        )
        _button_success(st, message)


def _render_generator_settings_form(st: Any, state: TopologyEditorState, node: StreamlitFlowNode) -> None:
    settings = _form_data_for_node(state, node)
    with st.form(f"settings_generator_{node.id}", border=False):
        st.text_input("ID", value=node.id, disabled=True)
        st.text_input("Element Type", value="Generator", disabled=True)
        label = st.text_input("Label", value=node_label(node))
        narrative = st.text_area("Element Narrative", value=str(settings.get("narrative", "")), height=100)
        element_active = st.checkbox("Element Active", value=bool(settings.get("element_active", True)))
        abm_access = st.selectbox(
            "ABM Snapshot Access",
            options=list(GENERATOR_ABM_ACCESS_VALUES),
            index=_generator_abm_access_index(
                settings.get("abm_snapshot_access", "none")
            ),
            format_func=generator_abm_access_label,
            help=(
                "All = entire ABM. Local = one current personal subgrid per "
                "unique inbound Agent sender. None = no ABM data."
            ),
        )
        save = st.form_submit_button("Save")
    if save:
        message = save_node_settings(
            state,
            node.id,
            label=label,
            settings={
                **settings,
                "narrative": narrative,
                "element_active": element_active,
                "abm_snapshot_access": abm_access,
            },
        )
        _button_success(st, message)


def _render_cluster_settings_form(st: Any, state: TopologyEditorState, node: StreamlitFlowNode) -> None:
    from simulation_engine.interface_designs.element_settings_card_editor import render_pathway_runtime_fields
    settings = _form_data_for_node(state, node)
    children = child_agents_for_cluster(state, node.id)
    with st.form(f"settings_cluster_{node.id}", border=False):
        st.text_input("ID", value=node.id, disabled=True)
        st.text_input("Element Type", value="Cluster", disabled=True)
        label = st.text_input("Label", value=node_label(node))
        st.caption(f"Settings propagate to {len(children)} child agent(s).")
        narrative = st.text_area("Element Narrative", value=str(settings.get("narrative", "")), height=100)
        element_active = st.checkbox("Element Active", value=bool(settings.get("element_active", True)))
        retrieval_values = render_pathway_runtime_fields(settings, key_for=lambda field: f"topology_{node.id}_{field}")
        memory_summarize = st.checkbox("Memory Summarization", value=bool(settings.get("memory_summarize", True)))
        memory_token_limit = st.number_input(
            "Memory Token Limit",
            min_value=1,
            step=1,
            value=int(settings.get("memory_token_limit", AGENT_MEMORY_TOKEN_LIMIT_DEFAULT)),
        )
        push_inactive = st.checkbox(
            "Push snapshots while inactive",
            value=normalize_push_inactive_snapshots(settings.get("push_inactive_snapshots", DEFAULT_PUSH_INACTIVE_SNAPSHOTS)),
        )
        abm_access = st.selectbox(
            "ABM Snapshot Access",
            options=list(ABM_SNAPSHOT_ACCESS_VALUES),
            index=_access_index(settings.get("abm_snapshot_access", "personal")),
            format_func=abm_snapshot_access_label,
        )
        self_termination_access = st.checkbox(
            "Self-Termination Access",
            value=bool(settings.get("self_termination_access", False)),
        )
        temporary_exit_access = st.checkbox(
            "Temporary exit",
            value=bool(settings.get("temporary_exit_access", False)),
        )
        save = st.form_submit_button("Save Cluster Settings")
    if save:
        message = save_node_settings(
            state,
            node.id,
            label=label,
            settings={
                **settings,
                **retrieval_values,
                "narrative": narrative,
                "element_active": element_active,
                "memory_summarize": memory_summarize,
                "memory_token_limit": memory_token_limit,
                "push_inactive_snapshots": push_inactive,
                "abm_snapshot_access": abm_access,
                "self_termination_access": self_termination_access,
                "temporary_exit_access": temporary_exit_access,
            },
        )
        _button_success(st, message)


def _render_settings_panel(st: Any, state: TopologyEditorState) -> None:
    st.header("Element settings")
    options = sorted(node_by_id(state))
    if not options:
        st.caption("No elements are available to edit.")
        return
    current = st.session_state.get(_widget_key('selected_element')) or state.selected_element_id
    if current not in options:
        current = options[0]
    selected = st.selectbox(
        "Select element",
        options=options,
        index=options.index(current),
        format_func=option_label_formatter(
            state, options, _element_node_label, element_option_label
        ),
        key=_widget_key('selected_element'),
    )
    selected_id = str(selected or "")
    if state.selected_element_id != selected_id:
        state.selected_element_id = selected_id
        touch_topology(state)
    else:
        state.selected_element_id = selected_id
    node = get_node(state, state.selected_element_id)
    st.caption(f"Layer {node_layer_id(node)} / {node_kind_label(node_kind(node))}")
    with st.container(border=True, height=ELEMENT_SETTINGS_PANEL_HEIGHT):
        if node_kind(node) == NODE_AGENT:
            _render_agent_settings_form(st, state, node)
        elif node_kind(node) == NODE_GENERATOR:
            _render_generator_settings_form(st, state, node)
        elif node_kind(node) == NODE_CLUSTER:
            _render_cluster_settings_form(st, state, node)
        else:
            logger.warning("Unsupported topology element kind: %s", node_kind(node))
            st.error("This element type cannot be edited here.")


def render_topology_editor(
    st: Any,
    state: TopologyEditorState | None = None,
    *,
    key_prefix: str = "topology_plotly_editor",
) -> TopologyEditorState:
    previous_keys = _apply_widget_key_prefix(key_prefix)
    try:
        if state is None:
            state = _ensure_streamlit_state(st)
        else:
            normalize_topology_editor_state(state)
            _apply_pending_widget_sync(st, state)
            sanitize_widget_state(st, state)
        _render_notice(st)
        tool_col, plot_col, settings_col = st.columns([2.2, 6.2, 2.6], gap="small")
        with tool_col:
            st.header("Toolbox")
            _render_toolbox(st, state)

        with plot_col:
            st.header("System Architecture")
            fig = build_topology_figure(state)
            render_camera_persistent_plotly_chart(
                st,
                fig,
                storage_key=topology_camera_storage_key(),
            )
            with st.expander("Current nodes"):
                st.dataframe(node_rows(state), width="stretch", hide_index=True)

        with settings_col:
            _render_settings_panel(st, state)
        return state
    finally:
        _restore_widget_keys(previous_keys)


def render_streamlit_app() -> None:
    import streamlit as st

    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    state = _ensure_streamlit_state(st)

    st.title(APP_TITLE)
    st.caption("Component view. Layers are horizontal XY planes stacked by layer id on the Z axis.")
    render_topology_editor(st, state)


def _assert_raises_message(expected_fragment: str, fn: Any, *args: Any, **kwargs: Any) -> None:
    try:
        fn(*args, **kwargs)
    except TopologyValidationError as exc:
        message = str(exc)
        assert expected_fragment in message, (
            f"Expected error containing {expected_fragment!r}, got {message!r}"
        )
        return
    raise AssertionError(f"Expected TopologyValidationError containing {expected_fragment!r}")


def _figure_surface_layers(fig: go.Figure) -> list[tuple[str, float]]:
    layers: list[tuple[str, float]] = []
    for trace in fig.data:
        if trace.type != "surface":
            continue
        z_values = list(trace.z[0]) + list(trace.z[1])
        assert len(set(float(value) for value in z_values)) == 1
        layers.append((str(trace.name), float(z_values[0])))
    return layers


def _figure_layer_label_texts(fig: go.Figure) -> dict[str, str]:
    labels: dict[str, str] = {}
    for trace in fig.data:
        if trace.type != "scatter3d" or not str(trace.name).endswith(" label"):
            continue
        text_values = list(trace.text or [])
        if text_values:
            labels[str(trace.name)] = str(text_values[0])
    return labels


def _figure_node_ids(fig: go.Figure) -> set[str]:
    node_ids: set[str] = set()
    for trace in fig.data:
        if trace.type == "scatter3d" and trace.mode == "markers+text":
            node_ids.update(str(value) for value in list(trace.customdata or []))
    return node_ids


def _figure_node_text_by_id(fig: go.Figure) -> dict[str, str]:
    text_by_id: dict[str, str] = {}
    for trace in fig.data:
        if trace.type != "scatter3d" or trace.mode != "markers+text":
            continue
        customdata = list(trace.customdata or [])
        texts = list(trace.text or [])
        for element_id, text in zip(customdata, texts, strict=False):
            text_by_id[str(element_id)] = str(text)
    return text_by_id


def _figure_edge_trace_names(fig: go.Figure) -> set[str]:
    names: set[str] = set()
    for trace in fig.data:
        if trace.type != "scatter3d" or trace.mode != "lines":
            continue
        name = str(trace.name)
        if not name.endswith(" edges"):
            names.add(name)
            continue
        kind = name.removesuffix(" edges")
        hovertexts = list(trace.hovertext or [])
        for index in range(0, len(hovertexts), 3):
            edge_label = str(hovertexts[index] or "")
            if edge_label:
                names.add(f"{kind}: {edge_label}")
    return names


def _figure_node_hover_and_color(fig: go.Figure, element_id: str) -> tuple[str, str]:
    for trace in fig.data:
        if trace.type != "scatter3d" or trace.mode != "markers+text":
            continue
        customdata = list(trace.customdata or [])
        hovertexts = list(trace.hovertext or [])
        colors = list(trace.marker.color or [])
        for index, current_id in enumerate(customdata):
            if str(current_id) == str(element_id):
                return str(hovertexts[index]), str(colors[index])
    raise AssertionError(f"Node not found in figure: {element_id}")


def _assert_no_dangling_edges(state: TopologyEditorState) -> None:
    ids = set(node_by_id(state))
    for edge in all_edges(state):
        assert edge.source in ids, f"Dangling edge source: {edge}"
        assert edge.target in ids, f"Dangling edge target: {edge}"


class _FakeStreamlit:
    def __init__(self, session_state: dict[str, Any]) -> None:
        self.session_state = session_state


class _ObjectLike:
    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)


def _object_like_node(node: StreamlitFlowNode) -> _ObjectLike:
    return _ObjectLike(**deepcopy(node.__dict__))


def _object_like_edge(edge: StreamlitFlowEdge) -> _ObjectLike:
    return _ObjectLike(**deepcopy(edge.__dict__))


def _object_like_layer(layer: layer_container) -> _ObjectLike:
    fields = deepcopy(layer.__dict__)
    fields["nodes"] = [_object_like_node(node) for node in layer.nodes]
    fields["edges"] = [_object_like_edge(edge) for edge in layer.edges]
    return _ObjectLike(**fields)


def _object_like_state(state: TopologyEditorState) -> _ObjectLike:
    fields = deepcopy(state.__dict__)
    fields["layer_"] = [_object_like_layer(layer) for layer in state.layer_]
    return _ObjectLike(**fields)


def _test_default_state_starts_empty() -> None:
    state = build_default_state()
    assert len(state.layer_) == 1
    assert state.visible_layer_ids == {1}
    assert state.selected_element_id == ""
    assert all_nodes(state) == []
    assert all_edges(state) == []

    public_state = build_demo_topology_state()
    assert len(public_state.layer_) == 1
    assert all_nodes(public_state) == []
    assert all_edges(public_state) == []


def _test_ensure_streamlit_state_hydrates_state_like_object_without_reset() -> None:
    state = _build_seeded_topology_state()
    state.visible_layer_ids = {1, 2}
    state.selected_element_id = next(node.id for node in get_layer(state, 1).nodes)
    expected_nodes = {node.id for node in all_nodes(state)}
    expected_edges = {(edge.source, edge.target, edge_kind(edge)) for edge in all_edges(state)}
    expected_revision = state.render_revision
    fake = _FakeStreamlit({_widget_key('state'): _object_like_state(state)})

    hydrated = _ensure_streamlit_state(fake)

    assert isinstance(hydrated, TopologyEditorState)
    assert fake.session_state[_widget_key('state')] is hydrated
    assert {node.id for node in all_nodes(hydrated)} == expected_nodes
    assert {(edge.source, edge.target, edge_kind(edge)) for edge in all_edges(hydrated)} == expected_edges
    assert hydrated.visible_layer_ids == {1, 2}
    assert hydrated.selected_element_id == state.selected_element_id
    assert hydrated.render_revision == expected_revision


def _test_hydrated_mutations_render_after_rerun_simulation() -> None:
    state = build_default_state()
    source = add_node(state, kind=NODE_AGENT, layer_id=1)
    target = add_node(state, kind=NODE_GENERATOR, layer_id=1)
    add_directed_edge(state, source.id, target.id)
    fake = _FakeStreamlit({_widget_key('state'): _object_like_state(state)})

    hydrated = _ensure_streamlit_state(fake)
    fig = build_topology_figure(hydrated)

    assert {source.id, target.id}.issubset(_figure_node_ids(fig))
    assert f"{EDGE_WITHIN_LAYER}: {source.id} -> {target.id}" in _figure_edge_trace_names(fig)


def _test_layer_planes_are_horizontal_and_sorted() -> None:
    state = _build_seeded_topology_state()
    fig = build_topology_figure(state)
    surfaces = _figure_surface_layers(fig)
    assert [name for name, _ in surfaces] == ["Layer 1 plane", "Layer 2 plane", "Layer 3 plane"]
    z_values = [z for _, z in surfaces]
    assert z_values == sorted(z_values)
    assert z_values == [layer_z(1), layer_z(2), layer_z(3)]


def _test_layer_id_labels_render_for_visible_layers() -> None:
    state = build_default_state()
    add_layer(state)
    add_layer(state)
    for layer in state.layer_:
        layer.layer_label = f"Imported Layer Name {layer.layer_id}"
        layer.layer_key = f"imported-layer-key-{layer.layer_id}"
    set_visible_layers(state, {1, 3})

    fig = build_topology_figure(state)
    labels = _figure_layer_label_texts(fig)
    hovertexts = {
        str(trace.name): str(list(trace.hovertext or [""])[0])
        for trace in fig.data
        if trace.type == "scatter3d" and str(trace.name).endswith(" label")
    }

    assert labels == {
        "Layer 1 label": "Layer: 1",
        "Layer 3 label": "Layer: 3",
    }
    assert hovertexts == {
        "Layer 1 label": "Layer: 1",
        "Layer 3 label": "Layer: 3",
    }
    assert layer_display_label(get_layer(state, 1)) == "Imported Layer Name 1"
    assert _ensure_layer_key(get_layer(state, 1)) == "imported-layer-key-1"


def _test_layer_select_labels_use_only_layer_ids() -> None:
    state = build_default_state()
    add_layer(state)
    for layer in state.layer_:
        layer.layer_label = f"Imported Layer Name {layer.layer_id}"
        layer.layer_key = f"imported-layer-key-{layer.layer_id}"

    assert [
        layer_id_display_label(layer_id)
        for layer_id in _toolbox_layer_ids(state)
    ] == ["Layer: 1", "Layer: 2"]


def _test_full_view_and_visible_filtering() -> None:
    state = _build_seeded_topology_state()
    set_visible_layers(state, {1})
    fig = build_topology_figure(state)
    assert _figure_surface_layers(fig) == [("Layer 1 plane", layer_z(1))]
    assert all(node_layer_id(get_node(state, node_id)) == 1 for node_id in _figure_node_ids(fig))
    assert all(
        node_layer_id(get_node(state, edge.source)) == 1
        and node_layer_id(get_node(state, edge.target)) == 1
        for edge in visible_edges(state)
    )
    set_full_view(state)
    assert state.visible_layer_ids == {1, 2, 3}


def _test_layer_container_fields_match_interface() -> None:
    fields = set(layer_container.__dataclass_fields__)
    expected = {
        "layer_id",
        "nodes",
        "edges",
        "node_form",
        "cluster_membership",
        "cluster_form",
        "layer_kind",
        "layer_key",
        "layer_label",
        "edge_metadata",
        "layer_meta",
    }
    assert expected.issubset(fields)


def _test_node_and_edge_use_interface_field_names() -> None:
    state = _build_seeded_topology_state()
    node = all_nodes(state)[0]
    edge = all_edges(state)[0]
    node_dict = node.asdict()
    edge_dict = edge.asdict()
    assert {"id", "pos", "data"}.issubset(node_dict)
    assert "node_id" not in node_dict
    assert {"source", "target", "data"}.issubset(edge_dict)
    assert "source_id" not in edge_dict


def _test_ui_display_names_use_saved_labels() -> None:
    state = _build_seeded_topology_state()
    renamed = next(node for node in all_nodes(state) if node.id == "agent-001")
    set_node_label(renamed, "Human Label That Should Not Replace ID")
    fig = build_topology_figure(state)
    text_by_id = _figure_node_text_by_id(fig)
    assert text_by_id["agent-001"] == "Human Label That Should Not Replace ID"
    assert element_option_label(state, "agent-001").endswith(
        "/ Human Label That Should Not Replace ID"
    )
    assert element_option_label(state, "agent-001") == (
        f"{layer_display_label(get_layer(state, 1))} / "
        f"{node_kind_label(NODE_AGENT)} / Human Label That Should Not Replace ID"
    )
    rows = {row["id"]: row for row in node_rows(state)}
    assert rows["agent-001"]["label"] == "Human Label That Should Not Replace ID"
    assert rows["agent-001"]["id"] == "agent-001"

    blank = next(node for node in all_nodes(state) if node.id != "agent-001")
    blank.data = {**dict(blank.data), "label": "   ", "base_label": "   "}
    fig = build_topology_figure(state)
    assert _figure_node_text_by_id(fig)[blank.id] == blank.id
    assert element_option_label(state, blank.id).endswith(f"/ {blank.id}")
    rows = {row["id"]: row for row in node_rows(state)}
    assert rows[blank.id]["label"] == blank.id


def _test_toolbox_option_labels_are_compact() -> None:
    state = _build_seeded_topology_state()
    for node in all_nodes(state):
        label = _node_option_label(state, node.id)
        assert label == (
            f"Layer {int(node_layer_id(node))} · "
            f"{node_label(node).strip() or node.id}"
        )
    rival_state = _build_seeded_topology_state()
    first, second = (
        node for node in get_layer(rival_state, 1).nodes[:2]
    )
    set_node_label(first, "Shared Name")
    set_node_label(second, "Shared Name")
    assert _node_option_label(rival_state, first.id) == (
        f"Layer 1 · Shared Name ({first.id})"
    )
    assert _node_option_label(rival_state, second.id) == (
        f"Layer 1 · Shared Name ({second.id})"
    )


def _test_add_layer_and_nodes() -> None:
    state = _build_seeded_topology_state()
    layer = add_layer(state)
    assert layer.layer_id == 4
    assert state.active_layer_id == 4
    assert 4 in state.visible_layer_ids
    agent = add_node(state, kind=NODE_AGENT, layer_id=2)
    generator = add_node(state, kind=NODE_GENERATOR, layer_id=3)
    assert node_layer_id(agent) == 2
    assert node_layer_id(generator) == 3
    assert node_kind(get_node(state, agent.id)) == NODE_AGENT
    assert node_kind(get_node(state, generator.id)) == NODE_GENERATOR


def _test_add_cluster_creates_hub_children_and_memberships() -> None:
    state = _build_seeded_topology_state()
    before_nodes = len(all_nodes(state))
    cluster = add_cluster(state, layer_id=2, agent_count=4, radius=1.0)
    layer = get_layer(state, 2)
    children = child_agents_for_cluster(state, cluster.id)
    assert node_kind(cluster) == NODE_CLUSTER
    assert len(children) == 4
    assert len(all_nodes(state)) == before_nodes + 5
    assert len(layer.cluster_membership[cluster.id]) == 4
    assert sum(
        1
        for edge in layer.edges
        if edge.source == cluster.id and edge_kind(edge) == EDGE_CLUSTER_MEMBERSHIP
    ) == 4


def _test_cluster_shortcut_expansion_matrix() -> None:
    membership = {
        "cluster-a": {"agent-a1", "agent-a2"},
        "cluster-b": {"agent-b1", "agent-b2", "agent-b3"},
        "cluster-empty": set(),
    }
    cluster_ids = set(membership)

    assert expand_cluster_shortcut_pair(
        "cluster-a",
        "cluster-b",
        cluster_membership=membership,
        cluster_ids=cluster_ids,
    ) == [
        ("agent-a1", "agent-b1"),
        ("agent-a1", "agent-b2"),
        ("agent-a1", "agent-b3"),
        ("agent-a2", "agent-b1"),
        ("agent-a2", "agent-b2"),
        ("agent-a2", "agent-b3"),
    ]
    assert expand_cluster_shortcut_pair(
        "cluster-a",
        "agent-x",
        cluster_membership=membership,
        cluster_ids=cluster_ids,
    ) == [
        ("agent-a1", "agent-x"),
        ("agent-a2", "agent-x"),
    ]
    assert expand_cluster_shortcut_pair(
        "cluster-a",
        "generator-x",
        cluster_membership=membership,
        cluster_ids=cluster_ids,
    ) == [
        ("agent-a1", "generator-x"),
        ("agent-a2", "generator-x"),
    ]
    assert expand_cluster_shortcut_pair(
        "generator-x",
        "cluster-b",
        cluster_membership=membership,
        cluster_ids=cluster_ids,
    ) == [
        ("generator-x", "agent-b1"),
        ("generator-x", "agent-b2"),
        ("generator-x", "agent-b3"),
    ]
    assert expand_cluster_shortcut_pair(
        "cluster-empty",
        "agent-x",
        cluster_membership=membership,
        cluster_ids=cluster_ids,
    ) == []

    overlapping = {
        "cluster-a": {"agent-shared", "agent-a2"},
        "cluster-b": {"agent-shared", "agent-b2"},
    }
    assert expand_cluster_shortcut_pair(
        "cluster-a",
        "cluster-b",
        cluster_membership=overlapping,
        cluster_ids=set(overlapping),
    ) == [
        ("agent-a2", "agent-b2"),
        ("agent-a2", "agent-shared"),
        ("agent-shared", "agent-b2"),
    ]


def _test_cluster_shortcut_target_is_not_structural_child() -> None:
    state = build_default_state()
    cluster = add_cluster(state, agent_count=2)
    external_agent = add_node(state, kind=NODE_AGENT)
    original_children = set(
        get_layer(state, 1).cluster_membership[cluster.id]
    )

    add_directed_edge(
        state,
        cluster.id,
        external_agent.id,
        require_visible=False,
    )

    assert get_layer(state, 1).cluster_membership[cluster.id] == original_children
    remove_node_cascade(state, cluster.id)
    assert external_agent.id in node_by_id(state)


def _test_cluster_shortcut_deduplicates_explicit_edge_overlap() -> None:
    state = build_default_state()
    cluster = add_cluster(state, agent_count=2)
    external_agent = add_node(state, kind=NODE_AGENT)
    child_ids = sorted(get_layer(state, 1).cluster_membership[cluster.id])
    add_directed_edge(
        state,
        cluster.id,
        external_agent.id,
        require_visible=False,
    )
    add_directed_edge(
        state,
        child_ids[0],
        external_agent.id,
        require_visible=False,
    )

    expanded_pairs = {
        (source_id, target_id)
        for source_id, target_id, _ in _expanded_layer_edge_pairs(
            state,
            get_layer(state, 1),
        )
    }
    assert expanded_pairs == {
        (child_id, external_agent.id)
        for child_id in child_ids
    }


def _test_unified_same_layer_edge_add_remove() -> None:
    state = _build_seeded_topology_state()
    layer_1_nodes = [node for node in get_layer(state, 1).nodes if node_kind(node) == NODE_AGENT]
    source_id = layer_1_nodes[0].id
    target_id = layer_1_nodes[-1].id
    if edge_exists(state, source_id, target_id):
        remove_directed_edge(state, source_id, target_id)
    message = add_directed_edge(state, source_id, target_id)
    assert message.startswith("Added directed edge")
    assert edge_exists(state, source_id, target_id, kind=EDGE_WITHIN_LAYER)
    message = remove_directed_edge(state, source_id, target_id)
    assert message.startswith("Removed directed edge")
    assert not edge_exists(state, source_id, target_id, kind=EDGE_WITHIN_LAYER)


def _test_edge_edits_change_render_signature_and_figure_lines() -> None:
    state = _build_seeded_topology_state()
    source = next(node for node in get_layer(state, 1).nodes if node_kind(node) == NODE_GENERATOR)
    target = next(node for node in get_layer(state, 3).nodes if node_kind(node) == NODE_GENERATOR)
    before_signature = topology_render_signature(state)
    before_revision = state.render_revision

    add_directed_edge(state, source.id, target.id)
    after_add_signature = topology_render_signature(state)
    assert after_add_signature != before_signature
    assert state.render_revision > before_revision
    edge_name = f"{EDGE_CROSS_LAYER}: {source.id} -> {target.id}"
    assert edge_name in _figure_edge_trace_names(build_topology_figure(state))

    revision_after_add = state.render_revision
    remove_directed_edge(state, source.id, target.id)
    after_remove_signature = topology_render_signature(state)
    assert after_remove_signature != after_add_signature
    assert state.render_revision > revision_after_add
    assert edge_name not in _figure_edge_trace_names(build_topology_figure(state))


def _test_unified_cross_layer_edge_add_remove_both_directions() -> None:
    state = _build_seeded_topology_state()
    lower = next(node for node in get_layer(state, 1).nodes if node_kind(node) == NODE_AGENT)
    higher = next(node for node in get_layer(state, 3).nodes if node_kind(node) == NODE_AGENT)

    message = add_directed_edge(state, lower.id, higher.id)
    assert message.startswith("Added cross-layer edge")
    assert edge_exists(state, lower.id, higher.id, kind=EDGE_CROSS_LAYER)
    message = remove_directed_edge(state, lower.id, higher.id)
    assert message.startswith("Removed cross-layer edge")
    assert not edge_exists(state, lower.id, higher.id, kind=EDGE_CROSS_LAYER)

    message = add_directed_edge(state, higher.id, lower.id)
    assert message.startswith("Added cross-layer edge")
    assert edge_exists(state, higher.id, lower.id, kind=EDGE_CROSS_LAYER)
    message = remove_directed_edge(state, higher.id, lower.id)
    assert message.startswith("Removed cross-layer edge")
    assert not edge_exists(state, higher.id, lower.id, kind=EDGE_CROSS_LAYER)


def _test_cross_layer_edge_to_cluster_head_is_valid_authoring_edge() -> None:
    state = build_default_state()
    generator = add_node(state, kind=NODE_GENERATOR, layer_id=1)
    second_layer = add_layer(state)
    cluster = add_cluster(state, layer_id=second_layer.layer_id, agent_count=2)

    message = add_directed_edge(state, generator.id, cluster.id)

    assert message.startswith("Added cross-layer edge")
    assert edge_exists(state, generator.id, cluster.id, kind=EDGE_CROSS_LAYER)
    assert len(child_agents_for_cluster(state, cluster.id)) == 2


def _test_invalid_edges_are_rejected() -> None:
    state = _build_seeded_topology_state()
    layer_1_nodes = get_layer(state, 1).nodes
    source = layer_1_nodes[0]
    target = layer_1_nodes[1]
    _assert_raises_message("Source and target must be different", add_directed_edge, state, source.id, source.id)
    _assert_raises_message("Unknown node id", add_directed_edge, state, "missing-node", target.id)
    _assert_raises_message("Edge already exists", add_directed_edge, state, source.id, target.id)
    set_visible_layers(state, {1})
    hidden_target = next(node for node in get_layer(state, 2).nodes if node_kind(node) == NODE_AGENT)
    _assert_raises_message("Both endpoints must be visible", add_directed_edge, state, source.id, hidden_target.id)


def _test_removed_stale_widget_key_constants_are_absent() -> None:
    removed_names = {
        "ACTIVE_LAYER_WIDGET_KEY",
        "WITHIN_SOURCE_KEY",
        "WITHIN_TARGET_KEY",
        "CROSS_SOURCE_KEY",
        "CROSS_TARGET_KEY",
        "SWAP_LAYERS_KEY",
        "REMOVE_LAYERS_KEY",
        "HIDE_CLUSTERS_KEY_PREFIX",
    }
    assert removed_names.isdisjoint(set(globals()))
    assert all("mock" not in str(value).lower() for value in [
        _widget_key('state'),
        _widget_key('notice'),
        _widget_key('selected_element'),
        _widget_key('visible_layers_widget'),
    ])


def _test_no_user_facing_copy_contains_disallowed_terms() -> None:
    visible_copy = [PAGE_TITLE, APP_TITLE, RESET_BUTTON_LABEL, "Editor state reset."]
    assert all("mock" not in item.lower() for item in visible_copy)
    assert all("prototype" not in item.lower() for item in visible_copy)


def _test_widget_key_prefix_can_be_scoped_and_restored() -> None:
    default_state_key = _widget_key('state')
    previous = _apply_widget_key_prefix("custom_topology")
    try:
        assert _widget_key('state') == "custom_topology_state"
        assert _widget_key('selected_element') == "custom_topology_selected_element"
        assert _widget_key('hide_clusters') == "custom_topology_hide_clusters"
        assert _widget_key('chart') == "custom_topology_chart"
    finally:
        _restore_widget_keys(previous)
    assert _widget_key('state') == default_state_key
    assert _widget_key('selected_element') == "topology_plotly_editor_selected_element"


def _test_swap_layer_contents_preserves_graph_integrity() -> None:
    state = _build_seeded_topology_state()
    layer_1_node_ids_before = {node.id for node in get_layer(state, 1).nodes}
    layer_2_node_ids_before = {node.id for node in get_layer(state, 2).nodes}
    layer_1_within_pairs = {
        (edge.source, edge.target)
        for edge in get_layer(state, 1).edges
        if edge_kind(edge) == EDGE_WITHIN_LAYER
    }

    message = swap_layer_contents(state, 1, 2)
    assert "Swapped contents" in message
    assert {node.id for node in get_layer(state, 2).nodes} == layer_1_node_ids_before
    assert {node.id for node in get_layer(state, 1).nodes} == layer_2_node_ids_before
    assert all(node_layer_id(get_node(state, node_id)) == 2 for node_id in layer_1_node_ids_before)
    assert all(node_layer_id(get_node(state, node_id)) == 1 for node_id in layer_2_node_ids_before)
    assert layer_1_within_pairs.issubset(edge_pairs(state))
    _assert_no_dangling_edges(state)
    fig = build_topology_figure(state)
    assert _figure_node_ids(fig) == set(node_by_id(state))


def _test_swap_layer_contents_moves_cross_layer_definition_contents() -> None:
    state = _build_seeded_topology_state()
    _materialize_cross_layer_definitions(state)
    contents = {
        _cross_layer_pair(definition): dict(definition.participant_positions)
        for definition in state.cross_layer_definitions
    }
    pair_12 = frozenset(("layer_1", "layer_2"))
    pair_23 = frozenset(("layer_2", "layer_3"))

    swap_layer_contents(state, 1, 3)
    validate_topology_identity_integrity(state)
    by_pair = {
        _cross_layer_pair(definition): definition
        for definition in state.cross_layer_definitions
    }
    assert by_pair[pair_23].participant_positions == contents[pair_12]
    assert by_pair[pair_12].participant_positions == contents[pair_23]

    swap_layer_contents(state, 1, 3)
    validate_topology_identity_integrity(state)
    assert {
        _cross_layer_pair(definition): definition.participant_positions
        for definition in state.cross_layer_definitions
    } == contents


def _test_duplicate_layers_remaps_selected_graph_and_selection() -> None:
    state = build_empty_topology_state()
    lower_agent = add_node(state, kind=NODE_AGENT, layer_id=1)
    upper_layer = add_layer(state)
    upper_generator = add_node(
        state,
        kind=NODE_GENERATOR,
        layer_id=upper_layer.layer_id,
    )
    add_directed_edge(state, lower_agent.id, upper_generator.id)
    state.agent_descriptors[lower_agent.id]["profile"] = {
        "peer": upper_generator.id,
        "lookalike": f"{lower_agent.id}0",
    }
    get_layer(state, 1).node_form[lower_agent.id] = deepcopy(
        state.agent_descriptors[lower_agent.id]
    )
    state.selected_element_id = lower_agent.id

    result = duplicate_layers(state, [1, 2])

    copied_agent = result["element_id_map"][lower_agent.id]
    copied_generator = result["element_id_map"][upper_generator.id]
    assert result["duplicated_layer_count"] == 2
    assert result["duplicated_cross_layer_count"] == 1
    assert result["duplicated_relationship_count"] == 1
    assert state.selected_element_id == copied_agent
    assert edge_exists(
        state,
        copied_agent,
        copied_generator,
        kind=EDGE_CROSS_LAYER,
    )
    assert state.agent_descriptors[copied_agent]["profile"] == {
        "peer": copied_generator,
        "lookalike": f"{lower_agent.id}0",
    }
    validate_topology_identity_integrity(state)


def _test_global_cluster_visibility_after_layer_duplication() -> None:
    state = build_default_state()
    source_layer = get_layer(state, 1)
    source_layer.layer_kind = "isolated_import"
    source_cluster = add_cluster(state, layer_id=1, agent_count=2)
    generated_cluster_id = source_cluster.id
    imported_cluster_id = "cluster-import__source"
    source_cluster.id = imported_cluster_id
    source_cluster.data = _deep_remap_identifiers(
        source_cluster.data,
        {generated_cluster_id: imported_cluster_id},
    )
    source_layer.cluster_membership = _deep_remap_identifiers(
        source_layer.cluster_membership,
        {generated_cluster_id: imported_cluster_id},
    )
    source_layer.cluster_form = _deep_remap_identifiers(
        source_layer.cluster_form,
        {generated_cluster_id: imported_cluster_id},
    )
    for node in source_layer.nodes:
        node.data = _deep_remap_identifiers(
            node.data,
            {generated_cluster_id: imported_cluster_id},
        )
    for edge in source_layer.edges:
        if edge.source == generated_cluster_id:
            edge.source = imported_cluster_id
        if edge.target == generated_cluster_id:
            edge.target = imported_cluster_id
        edge.id = _edge_id(edge.source, edge.target, edge_kind(edge))
    normalize_topology_editor_state(state)
    set_node_label(source_cluster, "Imported Cluster")
    source_children = set(source_layer.cluster_membership[source_cluster.id])

    duplicated = duplicate_layers(state, [1])
    copied_layer_id = duplicated["layer_id_map"][1]
    copied_cluster_id = duplicated["element_id_map"][source_cluster.id]
    copied_layer = get_layer(state, copied_layer_id)
    copied_children = set(copied_layer.cluster_membership[copied_cluster_id])

    assert cluster_options_across_layers(state) == [
        source_cluster.id,
        copied_cluster_id,
    ]
    assert len(set(cluster_options_across_layers(state))) == 2
    assert cluster_layer_id_map(state) == {
        source_cluster.id: 1,
        copied_cluster_id: copied_layer_id,
    }
    canvas_names = _figure_node_text_by_id(build_topology_figure(state))
    assert cluster_visibility_option_label(
        state,
        source_cluster.id,
    ) == f"Layer 1 · {canvas_names[source_cluster.id]}"
    assert cluster_visibility_option_label(
        state,
        copied_cluster_id,
    ) == f"Layer {copied_layer_id} · {canvas_names[copied_cluster_id]}"
    assert canvas_names[source_cluster.id] == "Imported Cluster"
    assert canvas_names[copied_cluster_id] == "Imported Cluster_copy"
    assert source_children
    assert copied_children
    assert source_children.isdisjoint(copied_children)
    assert copied_children == {
        duplicated["element_id_map"][child_id]
        for child_id in source_children
    }
    assert sum(
        edge_kind(edge) == EDGE_CLUSTER_MEMBERSHIP
        and edge.source == source_cluster.id
        for edge in source_layer.edges
    ) == len(source_children)
    assert sum(
        edge_kind(edge) == EDGE_CLUSTER_MEMBERSHIP
        and edge.source == copied_cluster_id
        for edge in copied_layer.edges
    ) == len(copied_children)
    validate_topology_identity_integrity(state)

    initial_revision = state.render_revision
    assert apply_cluster_visibility_across_layers(
        state,
        [source_cluster.id],
    )
    assert state.render_revision == initial_revision + 1
    assert source_cluster.id in visible_node_ids(state)
    assert copied_cluster_id in visible_node_ids(state)
    assert source_children.isdisjoint(visible_node_ids(state))
    assert copied_children.issubset(visible_node_ids(state))
    assert all(
        edge.source != source_cluster.id
        for edge in visible_edges(state)
        if edge_kind(edge) == EDGE_CLUSTER_MEMBERSHIP
    )
    assert sum(
        edge.source == copied_cluster_id
        for edge in visible_edges(state)
        if edge_kind(edge) == EDGE_CLUSTER_MEMBERSHIP
    ) == len(copied_children)

    assert apply_cluster_visibility_across_layers(
        state,
        [source_cluster.id, copied_cluster_id],
    )
    assert source_children.isdisjoint(visible_node_ids(state))
    assert copied_children.isdisjoint(visible_node_ids(state))
    assert apply_cluster_visibility_across_layers(
        state,
        [copied_cluster_id],
    )
    assert source_children.issubset(visible_node_ids(state))
    assert copied_children.isdisjoint(visible_node_ids(state))

    set_visible_layers(state, {copied_layer_id})
    assert 1 not in state.visible_layer_ids
    assert cluster_options_across_layers(state) == [
        source_cluster.id,
        copied_cluster_id,
    ]
    assert state.collapsed_by_layer[copied_layer_id] == {copied_cluster_id}
    set_full_view(state)
    assert copied_children.isdisjoint(visible_node_ids(state))

    repeated = duplicate_layers(state, [1])
    repeated_cluster_id = repeated["element_id_map"][source_cluster.id]
    all_cluster_options = cluster_options_across_layers(state)
    assert repeated_cluster_id in all_cluster_options
    assert len(all_cluster_options) == len(set(all_cluster_options)) == 3
    canvas_names = _figure_node_text_by_id(build_topology_figure(state))
    cluster_layers = cluster_layer_id_map(state)
    for cluster_id in all_cluster_options:
        assert canvas_names[cluster_id] == node_label(get_node(state, cluster_id)).strip()
        assert cluster_visibility_option_label(
            state,
            cluster_id,
        ) == f"Layer {cluster_layers[cluster_id]} · {canvas_names[cluster_id]}"
    assert canvas_names[repeated_cluster_id] == "Imported Cluster_copy_2"
    validate_topology_identity_integrity(state)


def _test_global_cluster_visibility_prunes_stale_ids_and_expands_deselected() -> None:
    state = build_default_state()
    source_cluster = add_cluster(state, layer_id=1, agent_count=2)
    second_layer = add_layer(state)
    live_cluster = add_cluster(
        state,
        layer_id=second_layer.layer_id,
        agent_count=2,
    )

    assert apply_cluster_visibility_across_layers(
        state,
        [source_cluster.id, live_cluster.id],
    )
    remove_node_cascade(state, source_cluster.id)
    revision_before_apply = state.render_revision
    assert not apply_cluster_visibility_across_layers(
        state,
        [source_cluster.id, "deleted-cluster", live_cluster.id],
    )
    assert state.render_revision == revision_before_apply
    assert state.collapsed_by_layer == {
        1: set(),
        second_layer.layer_id: {live_cluster.id},
    }

    assert apply_cluster_visibility_across_layers(state, [])
    assert all(not cluster_ids for cluster_ids in state.collapsed_by_layer.values())
    revision_after_expand = state.render_revision
    assert not apply_cluster_visibility_across_layers(state, [])
    assert state.render_revision == revision_after_expand


def _test_global_hide_cluster_widget_sanitation_is_canonical_neutral() -> None:
    state = build_default_state()
    first_cluster = add_cluster(state, layer_id=1, agent_count=1)
    second_layer = add_layer(state)
    second_cluster = add_cluster(
        state,
        layer_id=second_layer.layer_id,
        agent_count=1,
    )
    canonical_before = deepcopy(state.collapsed_by_layer)
    revision_before = state.render_revision
    obsolete_first_key = f"{_widget_key('hide_clusters')}_1"
    obsolete_missing_key = f"{_widget_key('hide_clusters')}_999"
    fake = _FakeStreamlit(
        {
            _widget_key('hide_clusters'): [
                second_cluster.id,
                "deleted-cluster",
                first_cluster.id,
                second_cluster.id,
            ],
            obsolete_first_key: [first_cluster.id],
            obsolete_missing_key: ["deleted-cluster"],
        }
    )

    sanitize_widget_state(fake, state)

    assert fake.session_state[_widget_key('hide_clusters')] == [
        second_cluster.id,
        first_cluster.id,
    ]
    assert obsolete_first_key not in fake.session_state
    assert obsolete_missing_key not in fake.session_state
    assert state.collapsed_by_layer == canonical_before
    assert state.render_revision == revision_before


def _test_global_cluster_visibility_form_stages_then_applies_once() -> None:
    state = build_default_state()
    first_cluster = add_cluster(state, layer_id=1, agent_count=1)
    second_layer = add_layer(state)
    second_cluster = add_cluster(
        state,
        layer_id=second_layer.layer_id,
        agent_count=1,
    )

    class FormContext:
        def __enter__(self) -> "FormContext":
            return self

        def __exit__(self, *_args: Any) -> bool:
            return False

    class FakeClusterFormStreamlit:
        def __init__(self, *, submitted: bool) -> None:
            self.session_state = {
                _widget_key('state'): state,
                _widget_key('hide_clusters'): [first_cluster.id, second_cluster.id],
            }
            self.submitted = submitted
            self.rerun_count = 0
            self.form_keys: list[str] = []
            self.options: list[str] = []

        def form(self, key: str, *, border: bool) -> FormContext:
            assert border is False
            self.form_keys.append(key)
            return FormContext()

        def multiselect(
            self,
            _label: str,
            *,
            options: list[str],
            format_func: Callable[[str], str],
            key: str,
            **_kwargs: Any,
        ) -> list[str]:
            assert key == _widget_key('hide_clusters')
            self.options = list(options)
            assert all(format_func(cluster_id) for cluster_id in options)
            return list(self.session_state[key])

        def form_submit_button(self, *_args: Any, **_kwargs: Any) -> bool:
            return self.submitted

        def rerun(self) -> None:
            self.rerun_count += 1

    canonical_before = deepcopy(state.collapsed_by_layer)
    revision_before = state.render_revision
    staged = FakeClusterFormStreamlit(submitted=False)
    _render_cluster_visibility_tools(staged, state)
    assert staged.form_keys == [f"{_widget_key('hide_clusters')}_form"]
    assert staged.options == [first_cluster.id, second_cluster.id]
    assert staged.rerun_count == 0
    assert state.collapsed_by_layer == canonical_before
    assert state.render_revision == revision_before

    callback_count = 0

    def count_commit() -> None:
        nonlocal callback_count
        callback_count += 1

    applied = FakeClusterFormStreamlit(submitted=True)
    with _toolbox_scope("topology_plotly_editor", None, count_commit):
        _render_cluster_visibility_tools(applied, state)

    assert callback_count == 0  # visibility no longer invokes structural callbacks
    assert applied.rerun_count == 1
    assert state.collapsed_by_layer == {
        1: {first_cluster.id},
        second_layer.layer_id: {second_cluster.id},
    }
    assert state.render_revision == revision_before + 1


def _test_remove_agent_and_generator_prunes_connected_edges() -> None:
    state = _build_seeded_topology_state()
    agent = next(node for node in all_nodes(state) if node_kind(node) == NODE_AGENT)
    assert [edge for edge in all_edges(state) if agent.id in (edge.source, edge.target)]
    remove_node_cascade(state, agent.id)
    assert agent.id not in node_by_id(state)
    assert all(agent.id not in (edge.source, edge.target) for edge in all_edges(state))
    assert agent.id not in state.agent_descriptors
    _assert_no_dangling_edges(state)

    generator = next(node for node in all_nodes(state) if node_kind(node) == NODE_GENERATOR)
    assert [edge for edge in all_edges(state) if generator.id in (edge.source, edge.target)]
    remove_node_cascade(state, generator.id)
    assert generator.id not in node_by_id(state)
    assert all(generator.id not in (edge.source, edge.target) for edge in all_edges(state))
    assert generator.id not in state.generator_descriptors
    _assert_no_dangling_edges(state)


def _test_remove_cluster_cascades_to_children_and_edges() -> None:
    state = _build_seeded_topology_state()
    cluster = next(node for node in all_nodes(state) if node_kind(node) == NODE_CLUSTER)
    children = child_agents_for_cluster(state, cluster.id)
    removed_ids = {cluster.id, *(child.id for child in children)}
    assert children

    remove_node_cascade(state, cluster.id)
    remaining_ids = set(node_by_id(state))
    assert removed_ids.isdisjoint(remaining_ids)
    for edge in all_edges(state):
        assert edge.source not in removed_ids
        assert edge.target not in removed_ids
        assert edge_kind(edge) != EDGE_CLUSTER_MEMBERSHIP or edge.source != cluster.id
    for layer in state.layer_:
        assert cluster.id not in layer.cluster_membership
    _assert_no_dangling_edges(state)


def _test_remove_layer_prunes_nodes_edges_and_state() -> None:
    state = _build_seeded_topology_state()
    removed_layer = get_layer(state, 2)
    removed_node_ids = {node.id for node in removed_layer.nodes}
    state.selected_element_id = next(iter(removed_node_ids))
    state.visible_layer_ids = {2}
    state.active_layer_id = 2

    message = remove_layer(state, 2)
    assert message == "Removed Layer 2."
    assert 2 not in layer_by_id(state)
    assert removed_node_ids.isdisjoint(set(node_by_id(state)))
    assert 2 not in state.visible_layer_ids
    assert state.active_layer_id in layer_by_id(state)
    assert state.selected_element_id not in removed_node_ids
    for edge in all_edges(state):
        assert edge.source not in removed_node_ids
        assert edge.target not in removed_node_ids
    _assert_no_dangling_edges(state)


def _test_remove_last_layer_is_rejected() -> None:
    state = TopologyEditorState()
    add_layer(state)
    _assert_raises_message("Cannot remove the last remaining layer", remove_layer, state, 1)


def _test_batch_add_directed_edges_creates_valid_pairs_and_skips_invalid() -> None:
    state = build_default_state()
    source_a = add_node(state, kind=NODE_AGENT, layer_id=1)
    source_b = add_node(state, kind=NODE_AGENT, layer_id=1)
    target_same_layer = add_node(state, kind=NODE_GENERATOR, layer_id=1)
    layer_2 = add_layer(state)
    target_cross_layer = add_node(state, kind=NODE_AGENT, layer_id=layer_2.layer_id)
    add_directed_edge(state, source_a.id, target_same_layer.id)

    preview = preview_batch_add_directed_edges(
        state,
        [source_a.id, source_b.id],
        [source_a.id, target_same_layer.id, target_cross_layer.id],
    )
    result = batch_add_directed_edges(
        state,
        [source_a.id, source_b.id],
        [source_a.id, target_same_layer.id, target_cross_layer.id],
    )

    assert len(preview["new_pairs"]) == 4
    assert len(preview["skipped_self"]) == 1
    assert len(preview["skipped_existing"]) == 1
    assert result["added_count"] == 4
    assert edge_exists(state, source_a.id, target_cross_layer.id, kind=EDGE_CROSS_LAYER)
    assert edge_exists(state, source_b.id, target_same_layer.id, kind=EDGE_WITHIN_LAYER)
    assert edge_exists(state, source_b.id, target_cross_layer.id, kind=EDGE_CROSS_LAYER)
    assert edge_exists(state, source_b.id, source_a.id, kind=EDGE_WITHIN_LAYER)


def _test_batch_remove_directed_edges_does_not_list_membership_edges() -> None:
    state = build_default_state()
    agent = add_node(state, kind=NODE_AGENT, layer_id=1)
    generator = add_node(state, kind=NODE_GENERATOR, layer_id=1)
    cluster = add_cluster(state, layer_id=1, agent_count=2)
    add_directed_edge(state, agent.id, generator.id)

    options = directed_edge_option_keys(state)
    membership_keys = [
        _edge_option_key(edge.source, edge.target)
        for edge in all_edges(state)
        if edge_kind(edge) == EDGE_CLUSTER_MEMBERSHIP
    ]
    result = batch_remove_directed_edges(
        state,
        [_edge_option_key(agent.id, generator.id), *membership_keys],
    )

    assert _edge_option_key(agent.id, generator.id) in options
    assert set(membership_keys).isdisjoint(options)
    assert result["removed_count"] == 1
    assert not edge_exists(state, agent.id, generator.id)
    assert child_agents_for_cluster(state, cluster.id)
    assert any(edge_kind(edge) == EDGE_CLUSTER_MEMBERSHIP for edge in all_edges(state))


def _test_batch_remove_nodes_dedupes_cluster_child_selection() -> None:
    state = _build_seeded_topology_state()
    cluster = next(node for node in all_nodes(state) if node_kind(node) == NODE_CLUSTER)
    children = child_agents_for_cluster(state, cluster.id)
    selected_child = children[0]
    removed_ids = {cluster.id, *(child.id for child in children)}

    result = batch_remove_nodes(state, [cluster.id, selected_child.id])

    assert result["removed_count"] == 1
    assert result["deduped_count"] == 1
    assert removed_ids.isdisjoint(set(node_by_id(state)))
    assert cluster.id not in state.agent_descriptors
    _assert_no_dangling_edges(state)


def _test_batch_remove_layers_blocks_all_and_repairs_state() -> None:
    state = _build_seeded_topology_state()
    state.visible_layer_ids = {2, 3}
    state.active_layer_id = 3
    removed_node_ids = {
        node.id
        for layer_id in (2, 3)
        for node in get_layer(state, layer_id).nodes
    }

    _assert_raises_message("Cannot remove every layer", batch_remove_layers, state, [1, 2, 3])
    result = batch_remove_layers(state, [2, 3])

    assert result["removed_count"] == 2
    assert set(layer_by_id(state)) == {1}
    assert state.visible_layer_ids == {1}
    assert state.active_layer_id == 1
    assert removed_node_ids.isdisjoint(set(node_by_id(state)))
    _assert_no_dangling_edges(state)


def _test_render_revision_increments_for_topology_mutations() -> None:
    state = _build_seeded_topology_state()
    revision = state.render_revision
    layer = add_layer(state)
    assert state.render_revision > revision

    revision = state.render_revision
    node = add_node(state, kind=NODE_AGENT, layer_id=layer.layer_id)
    assert state.render_revision > revision

    revision = state.render_revision
    save_node_settings(
        state,
        node.id,
        label="Updated Label",
        settings={**state.agent_descriptors[node.id], "element_active": False},
    )
    assert state.render_revision > revision

    revision = state.render_revision
    source = next(node for node in get_layer(state, 1).nodes if node_kind(node) == NODE_AGENT)
    add_directed_edge(state, source.id, node.id)
    assert state.render_revision > revision

    revision = state.render_revision
    remove_directed_edge(state, source.id, node.id)
    assert state.render_revision > revision

    revision = state.render_revision
    swap_layer_contents(state, 1, 2)
    assert state.render_revision > revision

    revision = state.render_revision
    remove_node_cascade(state, node.id)
    assert state.render_revision > revision

    revision = state.render_revision
    remove_layer(state, layer.layer_id)
    assert state.render_revision > revision


def _test_sanitize_widget_state_replaces_deleted_selected_element() -> None:
    state = _build_seeded_topology_state()
    state.selected_element_id = "deleted-node"
    fake = _FakeStreamlit({_widget_key('selected_element'): "deleted-node"})

    sanitize_widget_state(fake, state)

    assert fake.session_state[_widget_key('selected_element')] in visible_node_ids(state)
    assert state.selected_element_id == fake.session_state[_widget_key('selected_element')]


def _test_sanitize_widget_state_removes_deleted_visible_layer_ids() -> None:
    state = _build_seeded_topology_state()
    canonical_visible_before = set(state.visible_layer_ids)
    fake = _FakeStreamlit({_widget_key('visible_layers_widget'): [1, 999, 2, "missing"]})

    sanitize_widget_state(fake, state)

    assert fake.session_state[_widget_key('visible_layers_widget')] == [1, 2]
    assert state.visible_layer_ids == canonical_visible_before


def _test_layer_action_disabled_states_follow_selection_rules() -> None:
    layer_ids = [1, 2, 3]

    assert _layer_action_disabled_states([], layer_ids) == (True, True, False)
    assert _layer_action_disabled_states([1], layer_ids) == (False, True, False)
    assert _layer_action_disabled_states([1, 2], layer_ids) == (False, False, False)
    assert _layer_action_disabled_states([1, 2, 3], layer_ids) == (True, True, True)
    assert _layer_action_disabled_states(
        [1, 2],
        layer_ids,
        disabled=True,
    ) == (True, True, False)


def _test_sanitize_widget_state_pops_stale_layer_widget_values() -> None:
    state = _build_seeded_topology_state()
    fake = _FakeStreamlit(
        {
            _widget_key('add_layer_target'): 999,
            _widget_key('swap_layer_a'): 999,
            _widget_key('swap_layer_b'): "not-a-layer",
            _widget_key('remove_layer'): 999,
            _widget_key('layer_action_layers'): [1, 999, "missing"],
        }
    )

    sanitize_widget_state(fake, state)

    assert _widget_key('add_layer_target') not in fake.session_state
    assert _widget_key('swap_layer_a') not in fake.session_state
    assert _widget_key('swap_layer_b') not in fake.session_state
    assert _widget_key('remove_layer') not in fake.session_state
    assert fake.session_state[_widget_key('layer_action_layers')] == [1]


def _test_sanitize_widget_state_pops_stale_node_widget_values() -> None:
    state = _build_seeded_topology_state()
    hidden_node_id = next(node.id for node in get_layer(state, 2).nodes)
    set_visible_layers(state, {1})
    fake = _FakeStreamlit(
        {
            _widget_key('edge_source'): "missing-source",
            _widget_key('edge_target'): hidden_node_id,
            _widget_key('remove_element'): "missing-remove",
            _widget_key('edge_sources'): ["missing-source", visible_element_options(state)[0]],
            _widget_key('edge_targets'): [hidden_node_id, visible_element_options(state)[0]],
            _widget_key('remove_elements'): ["missing-remove", visible_element_options(state)[0]],
            _widget_key('remove_edges'): ["missing->edge"],
        }
    )

    sanitize_widget_state(fake, state)

    assert _widget_key('edge_source') not in fake.session_state
    assert _widget_key('edge_target') not in fake.session_state
    assert _widget_key('remove_element') not in fake.session_state
    assert fake.session_state[_widget_key('edge_sources')] == [visible_element_options(state)[0]]
    assert fake.session_state[_widget_key('edge_targets')] == [visible_element_options(state)[0]]
    assert fake.session_state[_widget_key('remove_elements')] == [visible_element_options(state)[0]]
    assert _widget_key('remove_edges') not in fake.session_state


def _test_sanitize_widget_state_preserves_valid_widget_values() -> None:
    state = _build_seeded_topology_state()
    active_layer_id = state.active_layer_id
    visible_ids = visible_element_options(state)
    source_id = visible_ids[0]
    target_id = next(node_id for node_id in visible_ids if node_id != source_id)
    fake = _FakeStreamlit(
        {
            _widget_key('visible_layers_widget'): [1, 2, 3],
            _widget_key('add_layer_target'): 2,
            _widget_key('swap_layer_a'): 1,
            _widget_key('swap_layer_b'): 3,
            _widget_key('remove_layer'): 2,
            _widget_key('layer_action_layers'): [1, 3],
            _widget_key('selected_element'): source_id,
            _widget_key('edge_source'): source_id,
            _widget_key('edge_target'): target_id,
            _widget_key('remove_element'): target_id,
            _widget_key('edge_sources'): [source_id],
            _widget_key('edge_targets'): [target_id],
            _widget_key('remove_elements'): [target_id],
        }
    )
    if not edge_exists(state, source_id, target_id):
        add_directed_edge(state, source_id, target_id)
    fake.session_state[_widget_key('remove_edges')] = [_edge_option_key(source_id, target_id)]

    sanitize_widget_state(fake, state)

    assert fake.session_state[_widget_key('visible_layers_widget')] == [1, 2, 3]
    assert fake.session_state[_widget_key('add_layer_target')] == 2
    assert fake.session_state[_widget_key('swap_layer_a')] == 1
    assert fake.session_state[_widget_key('swap_layer_b')] == 3
    assert fake.session_state[_widget_key('remove_layer')] == 2
    assert fake.session_state[_widget_key('layer_action_layers')] == [1, 3]
    assert fake.session_state[_widget_key('selected_element')] == source_id
    assert fake.session_state[_widget_key('edge_source')] == source_id
    assert fake.session_state[_widget_key('edge_target')] == target_id
    assert fake.session_state[_widget_key('remove_element')] == target_id
    assert fake.session_state[_widget_key('edge_sources')] == [source_id]
    assert fake.session_state[_widget_key('edge_targets')] == [target_id]
    assert fake.session_state[_widget_key('remove_elements')] == [target_id]
    assert fake.session_state[_widget_key('remove_edges')] == [_edge_option_key(source_id, target_id)]
    assert state.visible_layer_ids == {1, 2, 3}
    assert state.active_layer_id == active_layer_id
    assert state.selected_element_id == source_id


def _test_pending_widget_sync_keeps_new_layer_visible() -> None:
    state = _build_seeded_topology_state()
    fake = _FakeStreamlit({_widget_key('visible_layers_widget'): [1]})
    layer = add_layer(state)
    _queue_visible_layers_sync(fake, state)

    _apply_pending_widget_sync(fake, state)
    sanitize_widget_state(fake, state)

    assert layer.layer_id in state.visible_layer_ids
    assert layer.layer_id in fake.session_state[_widget_key('visible_layers_widget')]


def _test_chart_key_and_uirevision_stay_stable_while_datarevision_changes() -> None:
    state = _build_seeded_topology_state()
    before_key = topology_chart_key(state)
    before_fig = build_topology_figure(state)
    before_uirevision = before_fig.layout.uirevision
    before_datarevision = before_fig.layout.datarevision

    source = next(node for node in get_layer(state, 1).nodes if node_kind(node) == NODE_GENERATOR)
    target = next(node for node in get_layer(state, 3).nodes if node_kind(node) == NODE_GENERATOR)
    add_directed_edge(state, source.id, target.id)
    after_edge_add = build_topology_figure(state)
    assert topology_chart_key(state) == before_key
    assert after_edge_add.layout.uirevision == before_uirevision == TOPOLOGY_VIEW_UIREVISION
    assert after_edge_add.layout.datarevision != before_datarevision

    edge_add_datarevision = after_edge_add.layout.datarevision
    remove_directed_edge(state, source.id, target.id)
    after_edge_remove = build_topology_figure(state)
    assert topology_chart_key(state) == before_key
    assert after_edge_remove.layout.uirevision == before_uirevision
    assert after_edge_remove.layout.datarevision != edge_add_datarevision

    node_datarevision = after_edge_remove.layout.datarevision
    add_node(state, kind=NODE_AGENT, layer_id=1)
    after_node_add = build_topology_figure(state)
    assert topology_chart_key(state) == before_key
    assert after_node_add.layout.uirevision == before_uirevision
    assert after_node_add.layout.datarevision != node_datarevision

    layer_datarevision = after_node_add.layout.datarevision
    add_layer(state)
    after_layer_add = build_topology_figure(state)
    assert topology_chart_key(state) == before_key
    assert after_layer_add.layout.uirevision == before_uirevision
    assert after_layer_add.layout.datarevision != layer_datarevision


def _test_camera_persistent_html_includes_scoped_storage_and_relayout_contract() -> None:
    state = _build_seeded_topology_state()
    fig = build_topology_figure(state)
    previous = _apply_widget_key_prefix("custom_topology")
    try:
        storage_key = topology_camera_storage_key()
        html = build_camera_persistent_plotly_html(
            fig,
            storage_key=storage_key,
            include_plotlyjs=False,
        )
    finally:
        _restore_widget_keys(previous)

    assert "custom_topology_chart:scene_camera" in html
    assert "plotly_relayout" in html
    assert "scene.camera" in html
    assert "storage.setItem(storageKey, JSON.stringify(camera))" in html
    assert "resetToken" not in html
    assert "resetStorageKey" not in html


def _test_camera_persistent_html_contains_current_figure_data_after_edits() -> None:
    state = build_default_state()
    source = add_node(state, kind=NODE_AGENT, layer_id=1)
    target = add_node(state, kind=NODE_GENERATOR, layer_id=1)
    add_directed_edge(state, source.id, target.id)
    fig = build_topology_figure(state)
    html = build_camera_persistent_plotly_html(
        fig,
        storage_key=topology_camera_storage_key(),
        include_plotlyjs=False,
    )

    assert source.id in html
    assert target.id in html
    decoded_html = html.replace("\\\\u003e", ">").replace("\\u003e", ">")
    assert f"{source.id} -> {target.id}" in decoded_html
    assert f"{EDGE_WITHIN_LAYER} edges" in decoded_html


def _test_render_topology_chart_persist_camera_uses_scoped_renderer() -> None:
    state = _build_seeded_topology_state()
    calls: list[str] = []

    class FakeStreamlit:
        session_state: dict[str, Any] = {}

        def plotly_chart(self, *_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("persistent camera mode must not use st.plotly_chart")

    original_renderer = render_camera_persistent_plotly_chart

    def fake_renderer(_st: Any, _fig: go.Figure, *, storage_key: str) -> None:
        calls.append(storage_key)

    globals()["render_camera_persistent_plotly_chart"] = fake_renderer
    try:
        render_topology_chart(
            FakeStreamlit(),
            state,
            key_prefix="embedded_topology",
            selectable=True,
            persist_camera=True,
            show_debug_nodes=False,
        )
    finally:
        globals()["render_camera_persistent_plotly_chart"] = original_renderer

    assert calls == ["embedded_topology_chart:scene_camera"]


def _test_settings_options_and_cluster_propagation() -> None:
    state = _build_seeded_topology_state()
    options = visible_element_options(state)
    assert any(node_kind(get_node(state, node_id)) == NODE_AGENT for node_id in options)
    assert any(node_kind(get_node(state, node_id)) == NODE_GENERATOR for node_id in options)
    assert any(node_kind(get_node(state, node_id)) == NODE_CLUSTER for node_id in options)

    cluster = next(node for node in all_nodes(state) if node_kind(node) == NODE_CLUSTER)
    children = child_agents_for_cluster(state, cluster.id)
    expected_pipeline_by_child: dict[str, dict[str, str]] = {}
    for index, child in enumerate(children, start=1):
        expected_pipeline_by_child[child.id] = {"mode": f"child-{index}"}
        state.agent_descriptors[child.id]["pipeline"] = deepcopy(
            expected_pipeline_by_child[child.id]
        )
        child_layer = get_layer(state, node_layer_id(child))
        child_layer.node_form[child.id] = dict(
            state.agent_descriptors[child.id]
        )
    message = save_node_settings(
        state,
        cluster.id,
        label="Updated Cluster",
        settings={
            "narrative": "shared cluster narrative",
            "element_active": False,
            "memory_summarize": False,
            "memory_token_limit": 123,
            "push_inactive_snapshots": False,
            "abm_snapshot_access": "full",
            "contract": "must not replace child contracts",
            "pipeline": {"mode": "must not replace child pipelines"},
            "pipeline_contracts": {"input": "must not propagate"},
        },
    )
    assert "child agent" in message
    assert node_label(cluster) == "Updated Cluster"
    assert children
    for child in children:
        descriptor = state.agent_descriptors[child.id]
        assert descriptor["narrative"] == "shared cluster narrative"
        assert descriptor["element_active"] is False
        assert descriptor["memory_summarize"] is False
        assert descriptor["memory_token_limit"] == 123
        assert descriptor["abm_snapshot_access"] == "full"
        assert "network_snapshot_access" not in descriptor
        assert "active" not in descriptor
        assert descriptor["pipeline"] == expected_pipeline_by_child[child.id]
        assert "pipeline_contracts" not in descriptor


def _test_agent_normalization_cleans_only_inert_legacy_fields() -> None:
    assert "contract" not in default_agent_settings("agent-001")
    assert "contract" in default_generator_settings("generator-001")

    cleaned = _normalized_agent_settings(
        {
            "id": "agent-001",
            "contract": None,
            "pipeline": None,
            "profile": {"age": 30},
        },
        element_id="agent-001",
    )
    assert "contract" not in cleaned
    assert "pipeline" not in cleaned
    assert cleaned["profile"] == {"age": 30}

    preserved = _normalized_agent_settings(
        {
            "id": "agent-001",
            "contract": "legacy authored contract",
        },
        element_id="agent-001",
    )
    assert preserved["contract"] == "legacy authored contract"

    generator = _normalized_generator_settings(
        {
            "id": "generator-001",
            "contract": "generator contract",
        },
        element_id="generator-001",
    )
    assert generator["contract"] == "generator contract"


def _test_inactive_setting_is_visible_in_node_trace_metadata() -> None:
    state = _build_seeded_topology_state()
    node = next(node for node in all_nodes(state) if node_kind(node) == NODE_AGENT)
    save_node_settings(
        state,
        node.id,
        label="Inactive Visual Label",
        settings={**state.agent_descriptors[node.id], "element_active": False},
    )
    fig = build_topology_figure(state)
    hovertext, color = _figure_node_hover_and_color(fig, node.id)
    assert f"ID: {node.id}" in hovertext
    assert "Label: Inactive Visual Label" in hovertext
    assert "Active: False" in hovertext
    assert color.endswith(",0.32)")
    assert _figure_node_text_by_id(fig)[node.id] == "Inactive Visual Label"


def _test_to_layer_containers_preserves_state() -> None:
    state = _build_seeded_topology_state()
    layer = get_layer(state, 1)
    layer.edge_metadata["agent-001->agent-002"] = {"reasoning": "test"}
    copied_layers = to_layer_containers(state)
    assert len(copied_layers) == len(state.layer_)
    assert copied_layers[0] is not state.layer_[0]
    assert copied_layers[0].nodes[0] is not state.layer_[0].nodes[0]
    assert copied_layers[0].node_form == state.layer_[0].node_form
    assert copied_layers[0].cluster_membership == state.layer_[0].cluster_membership
    assert copied_layers[0].edge_metadata == state.layer_[0].edge_metadata


def _test_to_unified_network_json_emits_interface_contracts() -> None:
    state = _build_seeded_topology_state()
    payload = to_unified_network_json(state)
    assert payload["meta"]["kind"] == "unified_network"
    assert payload["isolated_layers"]
    assert all(layer["meta"]["kind"] == "isolated_layer_network" for layer in payload["isolated_layers"])
    assert payload["cross_layers"]
    assert all(layer["meta"]["kind"] == "cross_layer_network" for layer in payload["cross_layers"])
    first_node = payload["isolated_layers"][0]["network"]["standalone_nodes"][0]
    assert "element_active" in first_node
    assert "active" not in first_node
    agent_nodes = [
        node
        for layer in payload["isolated_layers"]
        for node in layer["network"]["standalone_nodes"]
        if node["element_type"] == NODE_AGENT
    ]
    assert agent_nodes
    assert all("contract" not in node for node in agent_nodes)


def _test_unified_export_expands_cross_cluster_cartesian() -> None:
    state = TopologyEditorState()
    add_layer(state)
    add_layer(state)
    source_cluster = add_cluster(state, layer_id=1, agent_count=2)
    target_cluster = add_cluster(state, layer_id=2, agent_count=3)
    add_directed_edge(
        state,
        source_cluster.id,
        target_cluster.id,
        require_visible=False,
    )
    source_children = sorted(
        get_layer(state, 1).cluster_membership[source_cluster.id]
    )
    target_children = sorted(
        get_layer(state, 2).cluster_membership[target_cluster.id]
    )
    expected_pairs = {
        (source_id, target_id)
        for source_id in source_children
        for target_id in target_children
    }

    payload = to_unified_network_json(state)
    exported_pairs = {
        (
            edge["source_element_id"],
            edge["target_element_id"],
        )
        for cross_layer in payload["cross_layers"]
        for edge in cross_layer["cross_layer_network"]["edges"]
    }
    participant_ids = {
        participant["element_id"]
        for cross_layer in payload["cross_layers"]
        for participant in cross_layer["cross_layer_network"]["participants"]
    }

    assert exported_pairs == expected_pairs
    assert len(exported_pairs) == 6
    assert all(not element_id.startswith("cluster-") for element_id in participant_ids)

    restored = from_unified_network_json(payload)
    restored_pairs = {
        (edge.source, edge.target)
        for edge in all_edges(restored)
        if edge_kind(edge) == EDGE_CROSS_LAYER
    }
    assert restored_pairs == expected_pairs


def _test_export_import_round_trip_preserves_topology_and_settings() -> None:
    state = _build_seeded_topology_state()
    higher = next(node for node in get_layer(state, 3).nodes if node_kind(node) == NODE_AGENT)
    lower = next(node for node in get_layer(state, 1).nodes if node_kind(node) == NODE_AGENT)
    add_directed_edge(state, higher.id, lower.id)
    payload = to_unified_network_json(state)
    restored = from_unified_network_json(payload)
    assert {layer.layer_key for layer in restored.layer_} == {layer.layer_key for layer in state.layer_}
    assert set(restored.agent_descriptors).issuperset(set(state.agent_descriptors))
    assert edge_exists(restored, higher.id, lower.id, kind=EDGE_CROSS_LAYER)
    assert all("active" not in descriptor for descriptor in restored.agent_descriptors.values())
    _assert_no_dangling_edges(restored)


def run_self_tests() -> None:
    tests = [
        _test_default_state_starts_empty,
        _test_ensure_streamlit_state_hydrates_state_like_object_without_reset,
        _test_hydrated_mutations_render_after_rerun_simulation,
        _test_layer_planes_are_horizontal_and_sorted,
        _test_layer_id_labels_render_for_visible_layers,
        _test_layer_select_labels_use_only_layer_ids,
        _test_full_view_and_visible_filtering,
        _test_layer_container_fields_match_interface,
        _test_node_and_edge_use_interface_field_names,
        _test_ui_display_names_use_saved_labels,
        _test_toolbox_option_labels_are_compact,
        _test_add_layer_and_nodes,
        _test_add_cluster_creates_hub_children_and_memberships,
        _test_cluster_shortcut_expansion_matrix,
        _test_cluster_shortcut_target_is_not_structural_child,
        _test_cluster_shortcut_deduplicates_explicit_edge_overlap,
        _test_unified_same_layer_edge_add_remove,
        _test_edge_edits_change_render_signature_and_figure_lines,
        _test_unified_cross_layer_edge_add_remove_both_directions,
        _test_cross_layer_edge_to_cluster_head_is_valid_authoring_edge,
        _test_invalid_edges_are_rejected,
        _test_removed_stale_widget_key_constants_are_absent,
        _test_no_user_facing_copy_contains_disallowed_terms,
        _test_widget_key_prefix_can_be_scoped_and_restored,
        _test_swap_layer_contents_preserves_graph_integrity,
        _test_swap_layer_contents_moves_cross_layer_definition_contents,
        _test_duplicate_layers_remaps_selected_graph_and_selection,
        _test_global_cluster_visibility_after_layer_duplication,
        _test_global_cluster_visibility_prunes_stale_ids_and_expands_deselected,
        _test_global_hide_cluster_widget_sanitation_is_canonical_neutral,
        _test_global_cluster_visibility_form_stages_then_applies_once,
        _test_remove_agent_and_generator_prunes_connected_edges,
        _test_remove_cluster_cascades_to_children_and_edges,
        _test_remove_layer_prunes_nodes_edges_and_state,
        _test_remove_last_layer_is_rejected,
        _test_batch_add_directed_edges_creates_valid_pairs_and_skips_invalid,
        _test_batch_remove_directed_edges_does_not_list_membership_edges,
        _test_batch_remove_nodes_dedupes_cluster_child_selection,
        _test_batch_remove_layers_blocks_all_and_repairs_state,
        _test_render_revision_increments_for_topology_mutations,
        _test_sanitize_widget_state_replaces_deleted_selected_element,
        _test_sanitize_widget_state_removes_deleted_visible_layer_ids,
        _test_layer_action_disabled_states_follow_selection_rules,
        _test_sanitize_widget_state_pops_stale_layer_widget_values,
        _test_sanitize_widget_state_pops_stale_node_widget_values,
        _test_sanitize_widget_state_preserves_valid_widget_values,
        _test_pending_widget_sync_keeps_new_layer_visible,
        _test_chart_key_and_uirevision_stay_stable_while_datarevision_changes,
        _test_camera_persistent_html_includes_scoped_storage_and_relayout_contract,
        _test_camera_persistent_html_contains_current_figure_data_after_edits,
        _test_render_topology_chart_persist_camera_uses_scoped_renderer,
        _test_settings_options_and_cluster_propagation,
        _test_agent_normalization_cleans_only_inert_legacy_fields,
        _test_inactive_setting_is_visible_in_node_trace_metadata,
        _test_to_layer_containers_preserves_state,
        _test_to_unified_network_json_emits_interface_contracts,
        _test_unified_export_expands_cross_cluster_cartesian,
        _test_export_import_round_trip_preserves_topology_and_settings,
    ]
    for test in tests:
        test()
    print(f"{len(tests)} self-tests passed.")


def main() -> None:
    if "--self-test" in sys.argv:
        run_self_tests()
        return
    render_streamlit_app()


if __name__ == "__main__":
    main()
