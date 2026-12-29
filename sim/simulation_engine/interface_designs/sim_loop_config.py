"""Production Simulation Loop configuration and visual flow editor."""

from __future__ import annotations

from copy import deepcopy
from functools import wraps
from simulation_engine.interface_designs.lock_flow import require_runtime_authoring
from dataclasses import dataclass
import hashlib
from html import escape
import math
import random as _rng
import re
from textwrap import dedent
from typing import Any, Callable, Mapping, Sequence

import streamlit as st
from simulation_engine.interface_designs.authoring_checkpoint_contract import register_draft_sync_hook

from simulation_engine.interface_designs.configuration_fragment_routing import request_configuration_refresh
from streamlit_tags import st_tags

from simulation_engine.interface_designs.ui_feedback import (
    compact_items,
    metrics_line,
    render_empty_state,
    render_issue,
    render_locked_summary,
    render_prerequisite,
)

CONDITIONAL_EXECUTION_COLUMNS = (
    "flow_id",
    "stage_index",
    "layer_id",
    "trigger_color",
    "agent_type",
    "agent_ids",
    "generator_id",
    "action",
)

_FLOW_PALETTE = (
    "#9b72ff",
    "#52c7c3",
    "#f2ad3d",
    "#f071a5",
    "#5fa8ff",
    "#7fd35a",
    "#ff7a65",
    "#c58cff",
)

_SIM_LOOP_FULL_RERUN_REQUEST_KEY = "_sim_loop_full_rerun_requested"


@dataclass(frozen=True)
class SimLoopAgentContent:
    agent_id: str
    layer_ids: tuple[int, ...]
    agent_type: str | None = None


@dataclass(frozen=True)
class SimLoopBlockContent:
    block_id: str
    kind: str
    member_agent_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class SimLoopContent:
    blocks: tuple[SimLoopBlockContent, ...]
    agents: tuple[SimLoopAgentContent, ...]
    lifecycle_colors: tuple[str, ...]
    execution_options: tuple[str, ...]


@dataclass(frozen=True)
class _SimLoopFlowRoute:
    source_matches: dict[int, dict[str, Any]]
    target_matches: dict[int, dict[str, Any]]

    @property
    def participant_block_indices(self) -> tuple[int, ...]:
        return tuple(
            sorted(set(self.source_matches) | set(self.target_matches))
        )


def _natural_id_key(value: Any) -> tuple[Any, ...]:
    return tuple(
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(value))
    )


def _descriptor_for(
    descriptors: Mapping[str, Mapping[str, Any]],
    element_id: str,
) -> Mapping[str, Any]:
    descriptor = descriptors.get(element_id, {})
    return descriptor if isinstance(descriptor, Mapping) else {}


def normalize_agent_type(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    normalized = str(value).strip()
    return normalized or None


def _conditional_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def _normalize_conditional_layer_id(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        normalized = str(value).strip()
        return int(normalized) if normalized else None
    except (TypeError, ValueError):
        return None


def _normalize_conditional_action(value: Any) -> str:
    normalized = _conditional_text(value)
    return normalized or "dock_and_send"


def _normalize_conditional_agent_ids(value: Any) -> list[str]:
    if value is None:
        return []
    raw_values = (
        list(value)
        if isinstance(value, (list, tuple, set))
        else [value]
    )
    normalized = {
        str(agent_id).strip()
        for agent_id in raw_values
        if not isinstance(agent_id, bool) and str(agent_id).strip()
    }
    return sorted(normalized, key=_natural_id_key)


def _normalize_conditional_execution_rows(raw_rows: Any) -> list[dict[str, Any]]:
    if raw_rows is None:
        return []
    if hasattr(raw_rows, "to_dict"):
        raw_rows = raw_rows.to_dict("records")
    if not isinstance(raw_rows, list):
        return []
    rows: list[dict[str, Any]] = []
    for index, raw_row in enumerate(raw_rows):
        if not isinstance(raw_row, dict):
            continue
        flow_id = _conditional_text(raw_row.get("flow_id")) or "flow_0"
        raw_stage_index = raw_row.get("stage_index", index)
        try:
            stage_index = (
                index
                if raw_stage_index is None or str(raw_stage_index).strip() == ""
                else int(raw_stage_index)
            )
        except (TypeError, ValueError):
            stage_index = index
        row: dict[str, Any] = {
            "flow_id": flow_id,
            "stage_index": stage_index,
            "action": _normalize_conditional_action(raw_row.get("action")),
        }
        generator_id = _conditional_text(raw_row.get("generator_id"))
        if generator_id:
            row["generator_id"] = generator_id
            rows.append(row)
            continue
        layer_id = _normalize_conditional_layer_id(raw_row.get("layer_id"))
        trigger_color = _conditional_text(raw_row.get("trigger_color"))
        agent_type = normalize_agent_type(raw_row.get("agent_type"))
        agent_ids = _normalize_conditional_agent_ids(
            raw_row.get("agent_ids")
        )
        if layer_id is not None:
            row["layer_id"] = layer_id
        if trigger_color:
            row["trigger_color"] = trigger_color
        if agent_type is not None:
            row["agent_type"] = agent_type
        if agent_ids:
            row["agent_ids"] = agent_ids
        if any(
            key in row
            for key in ("layer_id", "trigger_color", "agent_type", "agent_ids")
        ):
            rows.append(row)
    return sorted(
        rows,
        key=lambda row: (_natural_id_key(row["flow_id"]), int(row["stage_index"])),
    )


def conditional_execution_config_from_rows(raw_rows: Any) -> dict[str, Any]:
    flows_by_id: dict[str, list[dict[str, Any]]] = {}
    for row in _normalize_conditional_execution_rows(raw_rows):
        flow_id = str(row["flow_id"])
        flows_by_id.setdefault(flow_id, []).append(
            {
                key: value
                for key, value in row.items()
                if key not in {"flow_id", "stage_index"}
            }
        )
    return {
        "flows": [
            {"flow_id": flow_id, "stages": stages}
            for flow_id, stages in flows_by_id.items()
            if stages
        ]
    }


def conditional_execution_rows_from_config(config: Any) -> list[dict[str, Any]]:
    if not isinstance(config, dict):
        return []
    rows: list[dict[str, Any]] = []
    for flow_index, flow in enumerate(list(config.get("flows", []) or [])):
        if not isinstance(flow, dict):
            continue
        flow_id = _conditional_text(flow.get("flow_id")) or f"flow_{flow_index}"
        for stage_index, stage in enumerate(list(flow.get("stages", []) or [])):
            if not isinstance(stage, dict):
                continue
            rows.append(
                {
                    "flow_id": flow_id,
                    "stage_index": stage_index,
                    **{
                        key: value
                        for key, value in stage.items()
                        if key
                        in {
                            "layer_id",
                            "trigger_color",
                            "agent_type",
                            "agent_ids",
                            "generator_id",
                            "action",
                        }
                    },
                }
            )
    return _normalize_conditional_execution_rows(rows)


def normalize_conditional_execution_config(config: Any) -> dict[str, Any]:
    return conditional_execution_config_from_rows(
        conditional_execution_rows_from_config(config)
        if isinstance(config, dict)
        else []
    )


def _conditional_execution_flow_ids(rows: Any) -> list[str]:
    return sorted(
        {
            str(row.get("flow_id"))
            for row in _normalize_conditional_execution_rows(rows)
            if str(row.get("flow_id", "")).strip()
        },
        key=_natural_id_key,
    )


def _next_conditional_execution_flow_id(rows: Any) -> str:
    existing = set(_conditional_execution_flow_ids(rows))
    index = 0
    while f"flow_{index}" in existing:
        index += 1
    return f"flow_{index}"


def build_sim_loop_content(
    *,
    layers: Sequence[Any],
    agent_descriptors: Mapping[str, Mapping[str, Any]],
    generator_descriptors: Mapping[str, Mapping[str, Any]],
    lifecycle_colors: Sequence[str],
    resolve_cluster_membership_fn: Callable[[Any], Mapping[str, set[str]]],
    is_agent_identifier_fn: Callable[..., bool],
    is_generator_identifier_fn: Callable[..., bool],
) -> SimLoopContent:
    agent_layers: dict[str, set[int]] = {}
    cluster_members: dict[str, set[str]] = {}
    topology_agents: set[str] = set()
    topology_generators: set[str] = set()

    for layer in layers:
        if (
            str(getattr(layer, "layer_kind", "") or "").strip()
            == "cross_layer_synthetic"
        ):
            continue
        layer_id = _normalize_conditional_layer_id(getattr(layer, "layer_id", None))
        membership = resolve_cluster_membership_fn(layer)
        for cluster_id, child_ids in membership.items():
            normalized_cluster = str(cluster_id)
            normalized_children = {str(child_id) for child_id in child_ids}
            cluster_members.setdefault(normalized_cluster, set()).update(
                normalized_children
            )
            topology_agents.update(normalized_children)
            if layer_id is not None:
                for agent_id in normalized_children:
                    agent_layers.setdefault(agent_id, set()).add(layer_id)

        for node in getattr(layer, "nodes", []):
            node_id = str(getattr(node, "id", "")).strip()
            node_data = getattr(node, "data", {}) or {}
            if not node_id:
                continue
            if is_generator_identifier_fn(node_id, node_data=node_data):
                topology_generators.add(node_id)
            elif is_agent_identifier_fn(node_id, node_data=node_data):
                topology_agents.add(node_id)
                if layer_id is not None:
                    agent_layers.setdefault(node_id, set()).add(layer_id)

    active_topology_agents = {
        agent_id
        for agent_id in topology_agents
        if _descriptor_for(agent_descriptors, agent_id).get(
            "element_active", True
        )
    }
    active_cluster_members = {
        cluster_id: {
            agent_id
            for agent_id in members
            if agent_id in active_topology_agents
        }
        for cluster_id, members in cluster_members.items()
    }
    active_cluster_members = {
        cluster_id: members
        for cluster_id, members in active_cluster_members.items()
        if members
    }
    clustered_agents = {
        agent_id
        for members in active_cluster_members.values()
        for agent_id in members
    }
    agents = tuple(
        SimLoopAgentContent(
            agent_id=agent_id,
            layer_ids=tuple(sorted(agent_layers.get(agent_id, set()))),
            agent_type=normalize_agent_type(
                _descriptor_for(agent_descriptors, agent_id).get("agent_type")
            ),
        )
        for agent_id in sorted(active_topology_agents, key=_natural_id_key)
    )

    blocks: list[SimLoopBlockContent] = [
        SimLoopBlockContent(
            block_id=cluster_id,
            kind="cluster",
            member_agent_ids=tuple(sorted(members, key=_natural_id_key)),
        )
        for cluster_id, members in sorted(
            active_cluster_members.items(),
            key=lambda item: _natural_id_key(item[0]),
        )
    ]
    blocks.extend(
        SimLoopBlockContent(
            block_id=agent_id,
            kind="agent",
            member_agent_ids=(agent_id,),
        )
        for agent_id in sorted(
            active_topology_agents - clustered_agents,
            key=_natural_id_key,
        )
    )
    blocks.extend(
        SimLoopBlockContent(block_id=generator_id, kind="generator")
        for generator_id in sorted(topology_generators, key=_natural_id_key)
        if _descriptor_for(generator_descriptors, generator_id).get(
            "element_active", True
        )
    )
    blocks.sort(key=lambda block: _natural_id_key(block.block_id))
    normalized_colors = tuple(
        sorted(
            {
                str(color).strip().lower()
                for color in lifecycle_colors
                if str(color).strip() and str(color).strip().lower() != "white"
            }
        )
    )
    return SimLoopContent(
        blocks=tuple(blocks),
        agents=agents,
        lifecycle_colors=normalized_colors,
        execution_options=tuple(block.block_id for block in blocks),
    )


def _normalize_tags(raw_tags: Any) -> list[str]:
    if raw_tags is None:
        return []
    if isinstance(raw_tags, (list, tuple)):
        return [str(tag).strip() for tag in raw_tags if str(tag).strip()]
    normalized = str(raw_tags).strip()
    return [normalized] if normalized else []


def ensure_sim_loop_config_state() -> None:
    defaults: dict[str, Any] = {
        "sim_loop_locked": False,
        "sim_loop_ordered_tags": [],
        "sim_loop_tags_version": 0,
        "sim_loop_tags_programmatic_update": False,
        "sim_loop_tag_picker": None,
        "locked_execution_plan": None,
        "conditional_execution_rows": [],
        "locked_conditional_execution": {"flows": []},
        "locked_decision_point_hooks": {},
        "conditional_execution_add_error": None,
        "sim_loop_draft_stages": [],
        "sim_loop_agent_layer": None,
        "sim_loop_agent_type": None,
        "sim_loop_agent_ids": [],
        "sim_loop_lifecycle_operator": "any",
        "sim_loop_lifecycle_color": None,
        "sim_loop_generator_picker": None,
        "sim_loop_flows_to_remove": [],
        "sim_loop_canvas_zoom": 100,
        "sim_loop_canvas_fullscreen": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = deepcopy(value)


def _set_sim_loop_tags_programmatically(
    ordered_tags: Sequence[str],
) -> list[str]:
    normalized = _normalize_tags(ordered_tags)
    st.session_state.sim_loop_ordered_tags = normalized
    st.session_state.sim_loop_tags_programmatic_update = True
    st.session_state.sim_loop_tags_version = int(
        st.session_state.get("sim_loop_tags_version", 0)
    ) + 1
    return normalized


def _reconcile_sim_loop_tags_component_return(component_tags: Any) -> list[str]:
    canonical = _normalize_tags(st.session_state.get("sim_loop_ordered_tags"))
    incoming = _normalize_tags(component_tags)
    if st.session_state.get("sim_loop_tags_programmatic_update", False):
        if incoming == canonical:
            st.session_state.sim_loop_tags_programmatic_update = False
        return canonical
    if incoming != canonical:
        st.session_state.sim_loop_ordered_tags = incoming
    return incoming


def _sync_sim_loop_tags_for_checkpoint(state: Any) -> None:
    """Checkpoint sync hook: fold a just-typed Execution Order tag like render does.

    Unlocked ordering is the working list; a locked loop or a pending
    programmatic update is left to the render-time reconcile.
    """
    key = f"sim_loop_tags_input_{state.get('sim_loop_tags_version', 0)}"
    if (
        key not in state
        or state.get("sim_loop_locked")
        # Structured typing can transfer ownership. Only the mounted editor
        # may commit it after validating every token against the active scope.
        or isinstance(state.get("sim_structure_design"), dict)
        or state.get("sim_loop_tags_programmatic_update", False)
    ):
        return
    incoming = _normalize_tags(state[key])
    if incoming != _normalize_tags(state.get("sim_loop_ordered_tags")):
        state["sim_loop_ordered_tags"] = incoming


register_draft_sync_hook("execution_order_tags", _sync_sim_loop_tags_for_checkpoint)


def _validate_sim_loop_flow_draft(
    draft_stages: Sequence[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    normalized_stages = [
        deepcopy(stage) for stage in draft_stages if isinstance(stage, dict)
    ]
    if len(normalized_stages) < 2:
        return "Add at least two flow stages.", []
    has_agent_condition = any(
        not _conditional_text(stage.get("generator_id"))
        and any(
            stage.get(key) is not None
            for key in (
                "layer_id",
                "trigger_color",
                "agent_type",
                "agent_ids",
            )
        )
        for stage in normalized_stages
    )
    generator_count = sum(
        bool(_conditional_text(stage.get("generator_id")))
        for stage in normalized_stages
    )
    if not has_agent_condition and generator_count < 2:
        return (
            "Add an Agent condition or at least two Generator stages.",
            [],
        )
    return None, normalized_stages


def _guard_execution_edit(fn):
    @wraps(fn)
    def guarded(*args, **kwargs):
        try:
            require_runtime_authoring(st.session_state, locking=True, own_lock="sim_loop_locked")
        except ValueError:
            return
        return fn(*args, **kwargs)
    return guarded


def _execution_generation():
    return tuple(st.session_state.get(key) for key in (
        "active_simulation_project_id", "active_run_id", "locked_grid_size",
        "locked_subgrid_size", "abm_authoring_mode", "is_network_locked",
        "abm_design_locked", "llm_locked", "provider_locked"))


def _queue_native_execution(fn, configuration_fragment_key=None):
    def queue(*args, **kwargs):
        st.session_state["_native_execution_pending"] = (_execution_generation(), fn, args, kwargs)
        if configuration_fragment_key is not None:
            st.rerun(configuration_fragment_key)
    return queue


def _consume_native_execution(content):
    pending = st.session_state.pop("_native_execution_pending", None)
    if not pending:
        return
    generation, fn, args, kwargs = pending
    if generation != _execution_generation():
        return
    try:
        require_runtime_authoring(st.session_state)
        if fn is _on_sim_loop_lock_and_sync:
            args = (content, *args[1:])
        fn(*args, **kwargs)
    except ValueError as exc:
        st.toast(str(exc))


@_guard_execution_edit
def _on_sim_loop_add_execution_tag() -> None:
    tag = str(st.session_state.get("sim_loop_tag_picker", "")).strip()
    if tag:
        current = _normalize_tags(st.session_state.get("sim_loop_ordered_tags"))
        _set_sim_loop_tags_programmatically([*current, tag])


@_guard_execution_edit
def _on_sim_loop_clear_execution_tags() -> None:
    _set_sim_loop_tags_programmatically([])


def _sim_loop_draft_stages() -> list[dict[str, Any]]:
    return [
        deepcopy(stage)
        for stage in st.session_state.get("sim_loop_draft_stages", [])
        if isinstance(stage, dict)
    ]


@_guard_execution_edit
def _on_sim_loop_commit_agent_condition() -> None:
    layer_id = st.session_state.get("sim_loop_agent_layer")
    agent_type = st.session_state.get("sim_loop_agent_type")
    agent_ids = _normalize_conditional_agent_ids(
        st.session_state.get("sim_loop_agent_ids")
    )
    lifecycle_operator = str(
        st.session_state.get("sim_loop_lifecycle_operator", "any")
    )
    lifecycle_color = str(
        st.session_state.get("sim_loop_lifecycle_color", "")
    ).strip()
    stage: dict[str, Any] = {"action": "dock_and_send"}
    if layer_id is not None:
        stage["layer_id"] = int(layer_id)
    if agent_type is not None:
        stage["agent_type"] = str(agent_type)
        if agent_ids:
            stage["agent_ids"] = agent_ids
    if lifecycle_operator == "equals" and lifecycle_color:
        stage["trigger_color"] = lifecycle_color
    if len(stage) == 1:
        return
    stages = _sim_loop_draft_stages()
    stages.append(stage)
    st.session_state.sim_loop_draft_stages = stages


@_guard_execution_edit
def _on_sim_loop_commit_generator_stage() -> None:
    generator_id = str(
        st.session_state.get("sim_loop_generator_picker", "")
    ).strip()
    if not generator_id:
        return
    stage = {
        "generator_id": generator_id,
        "action": "dock_and_send",
    }
    stages = _sim_loop_draft_stages()
    stages.append(stage)
    st.session_state.sim_loop_draft_stages = stages


@_guard_execution_edit
def _on_sim_loop_move_stage(stage_index: int, delta: int) -> None:
    stages = _sim_loop_draft_stages()
    destination = stage_index + delta
    if stage_index < 0 or stage_index >= len(stages):
        return
    if destination < 0 or destination >= len(stages):
        return
    stages[stage_index], stages[destination] = stages[destination], stages[stage_index]
    st.session_state.sim_loop_draft_stages = stages


@_guard_execution_edit
def _on_sim_loop_remove_stage(stage_index: int) -> None:
    stages = _sim_loop_draft_stages()
    if 0 <= stage_index < len(stages):
        del stages[stage_index]
        st.session_state.sim_loop_draft_stages = stages


@_guard_execution_edit
def _on_sim_loop_clear_draft() -> None:
    st.session_state.sim_loop_draft_stages = []


@_guard_execution_edit
def _on_sim_loop_add_flow() -> None:
    draft_stages = _sim_loop_draft_stages()
    error, _ = _validate_sim_loop_flow_draft(draft_stages)
    if error:
        st.session_state.conditional_execution_add_error = error
        return
    current_rows = _normalize_conditional_execution_rows(
        st.session_state.get("conditional_execution_rows", [])
    )
    flow_id = _next_conditional_execution_flow_id(current_rows)
    new_rows = [
        {
            "flow_id": flow_id,
            "stage_index": stage_index,
            **deepcopy(stage),
        }
        for stage_index, stage in enumerate(draft_stages)
    ]
    st.session_state.conditional_execution_rows = (
        _normalize_conditional_execution_rows([*current_rows, *new_rows])
    )
    st.session_state.conditional_execution_add_error = None
    _on_sim_loop_clear_draft()


@_guard_execution_edit
def _on_sim_loop_clear_flows() -> None:
    selected_ids = set(
        _normalize_tags(st.session_state.get("sim_loop_flows_to_remove"))
    )
    if not selected_ids:
        return
    st.session_state.conditional_execution_rows = [
        row
        for row in _normalize_conditional_execution_rows(
            st.session_state.get("conditional_execution_rows", [])
        )
        if str(row.get("flow_id", "")).strip() not in selected_ids
    ]
    st.session_state.sim_loop_flows_to_remove = []
    st.session_state.conditional_execution_add_error = None


def build_execution_plan_from_tags(
    ordered_tags: Sequence[str],
    content: SimLoopContent,
) -> list[dict[str, Any]]:
    block_by_id = {block.block_id: block for block in content.blocks}
    plan: list[dict[str, Any]] = []
    for index, tag in enumerate(_normalize_tags(ordered_tags)):
        block = block_by_id.get(tag)
        if block is None:
            continue
        kind = block.kind
        element_ids = list(block.member_agent_ids)
        if kind == "cluster":
            _rng.shuffle(element_ids)
        if kind == "generator":
            element_ids = [tag]
        plan.append(
            {
                "step_id": f"{kind}_cycle_{index}_{tag}",
                "type": "element_cycle",
                "element_ids": element_ids,
                "element_type": "Generator" if kind == "generator" else "Agent",
                "action": "dock_and_send",
            }
        )
    return plan


def _on_sim_loop_lock(content: SimLoopContent) -> None:
    require_runtime_authoring(st.session_state, locking=True, own_lock="sim_loop_locked")
    order = _normalize_tags(st.session_state.get("sim_loop_ordered_tags", []))
    flows = conditional_execution_config_from_rows(st.session_state.get("conditional_execution_rows", []))
    issues = execution_issues(content, order, flows.get("flows", []))
    if issues:
        raise ValueError(issues[0])
    plan = build_execution_plan_from_tags(order, content)
    st.session_state.locked_execution_plan = plan
    st.session_state.locked_conditional_execution = flows
    st.session_state.locked_decision_point_hooks = {}
    st.session_state.sim_loop_locked = True


def _on_sim_loop_lock_and_sync(content: SimLoopContent, configuration_fragment_key: str | None = None) -> None:
    """Commit the current loop draft and refresh its configuration owner."""

    _on_sim_loop_lock(content)
    # The picker disappears when locked. Parent fragment reruns retain nested
    # widget state, so clear the hidden picker explicitly.
    st.session_state.pop("sim_loop_tag_picker", None)
    if configuration_fragment_key is not None:
        request_configuration_refresh(configuration_fragment_key)
    else:
        st.session_state[_SIM_LOOP_FULL_RERUN_REQUEST_KEY] = True


def reset_sim_loop_transient_state() -> None:
    ensure_sim_loop_config_state()
    st.session_state.sim_loop_draft_stages = []
    st.session_state.sim_loop_flows_to_remove = []
    st.session_state.conditional_execution_add_error = None
    st.session_state.sim_loop_agent_layer = None
    st.session_state.sim_loop_agent_type = None
    st.session_state.sim_loop_agent_ids = []
    st.session_state.sim_loop_lifecycle_operator = "any"
    st.session_state.sim_loop_lifecycle_color = None
    st.session_state.sim_loop_generator_picker = None
    st.session_state.sim_loop_canvas_zoom = 100
    st.session_state.sim_loop_canvas_fullscreen = False


def reset_sim_loop_configuration_state() -> None:
    from simulation_engine.interface_designs import execution_structures

    st.session_state.pop("_native_execution_pending", None)
    # Structures and their per-scope drafts belong to the invalidated design.
    execution_structures.clear_structure_state(st.session_state)
    st.session_state.sim_loop_locked = False
    _set_sim_loop_tags_programmatically([])
    st.session_state.locked_execution_plan = None
    st.session_state.conditional_execution_rows = []
    st.session_state.locked_conditional_execution = {"flows": []}
    st.session_state.locked_decision_point_hooks = {}
    reset_sim_loop_transient_state()


def unlock_sim_loop_for_edit() -> None:
    """Release frozen runtime state, retaining the complete editable configuration."""
    require_runtime_authoring(st.session_state)
    if not st.session_state.get("sim_loop_locked"):
        return
    order = _normalize_tags(st.session_state.get("sim_loop_ordered_tags"))
    if not order:
        recovered = []
        for step in st.session_state.get("locked_execution_plan") or []:
            match = re.fullmatch(r"(?:agent|cluster|generator)_cycle_\d+_(.+)", str(step.get("step_id", "")))
            if match is None:
                raise ValueError("Execution order could not be recovered. Configuration remains locked.")
            recovered.append(match.group(1))
        order = recovered
    if not order:
        raise ValueError("Execution order could not be recovered. Configuration remains locked.")
    rows = conditional_execution_rows_from_config(
        normalize_conditional_execution_config(st.session_state.get("locked_conditional_execution", {"flows": []})))
    _set_sim_loop_tags_programmatically(order)
    st.session_state.conditional_execution_rows = rows
    st.session_state.locked_execution_plan = None
    st.session_state.locked_conditional_execution = {"flows": []}
    st.session_state.locked_decision_point_hooks = {}
    st.session_state.sim_loop_locked = False


def _on_sim_loop_unlock_and_sync(configuration_fragment_key: str | None = None) -> None:
    """Unlock for editing and refresh the configuration owner."""
    try:
        unlock_sim_loop_for_edit()
    except ValueError as exc:
        st.toast(str(exc))
        return
    if configuration_fragment_key is not None:
        request_configuration_refresh(configuration_fragment_key)
    else:
        st.session_state[_SIM_LOOP_FULL_RERUN_REQUEST_KEY] = True


def _consume_sim_loop_full_rerun_request() -> None:
    """Cross the full-app barrier outside the originating widget callback."""

    if st.session_state.pop(_SIM_LOOP_FULL_RERUN_REQUEST_KEY, False):
        st.rerun()


def _on_sim_loop_reset_zoom() -> None:
    st.session_state.sim_loop_canvas_zoom = 100


def _on_sim_loop_toggle_canvas_fullscreen() -> None:
    st.session_state.sim_loop_canvas_fullscreen = not bool(
        st.session_state.get("sim_loop_canvas_fullscreen", False)
    )


def _assign_sim_loop_flow_lanes(
    flow_blocks: Sequence[tuple[str, Sequence[int]]],
) -> dict[str, int]:
    """Assign each flow to the first lane with no overlapping block interval."""

    occupied_by_lane: list[list[tuple[int, int]]] = []
    assignments: dict[str, int] = {}
    for flow_id, block_ids in flow_blocks:
        if not block_ids:
            raise ValueError(f"{flow_id} must reference at least one block")
        start = min(block_ids)
        end = max(block_ids)
        for lane_index, occupied in enumerate(occupied_by_lane):
            if all(end < used_start or start > used_end for used_start, used_end in occupied):
                occupied.append((start, end))
                assignments[flow_id] = lane_index + 1
                break
        else:
            occupied_by_lane.append([(start, end)])
            assignments[flow_id] = len(occupied_by_lane)
    return assignments


def _content_block_map(
    content: SimLoopContent,
) -> dict[str, SimLoopBlockContent]:
    return {block.block_id: block for block in content.blocks}


def _content_agent_map(
    content: SimLoopContent,
) -> dict[str, SimLoopAgentContent]:
    return {agent.agent_id: agent for agent in content.agents}


def _block_agent_ids(tag: str, content: SimLoopContent) -> list[str]:
    block = _content_block_map(content).get(tag)
    return list(block.member_agent_ids) if block is not None else []


def _agent_matches_condition(
    agent_id: str,
    condition: dict[str, Any],
    content: SimLoopContent,
) -> bool:
    agent = _content_agent_map(content).get(agent_id)
    if agent is None:
        return False
    agent_ids = _normalize_conditional_agent_ids(condition.get("agent_ids"))
    if agent_ids and agent_id not in set(agent_ids):
        return False
    if "layer" in condition and int(condition["layer"]) not in agent.layer_ids:
        return False
    if "agent_type" in condition and str(agent.agent_type or "").casefold() != str(
        condition["agent_type"]
    ).casefold():
        return False
    return True


def _parsed_flow_stages(flow: dict[str, Any]) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    raw_stages = flow.get("stages", [])
    if isinstance(raw_stages, list):
        for raw_stage in raw_stages:
            if not isinstance(raw_stage, dict):
                continue
            generator_id = _conditional_text(raw_stage.get("generator_id"))
            if generator_id:
                parsed.append(
                    {
                        "kind": "generator",
                        "generator_id": generator_id,
                    }
                )
                continue
            stage: dict[str, Any] = {"kind": "agent"}
            layer_id = _normalize_conditional_layer_id(raw_stage.get("layer_id"))
            if layer_id is not None:
                stage["layer"] = layer_id
            trigger_color = _conditional_text(raw_stage.get("trigger_color"))
            if trigger_color:
                stage["color"] = trigger_color
            agent_type = normalize_agent_type(raw_stage.get("agent_type"))
            if agent_type is not None:
                stage["agent_type"] = agent_type
            agent_ids = _normalize_conditional_agent_ids(
                raw_stage.get("agent_ids")
            )
            if agent_ids:
                stage["agent_ids"] = agent_ids
            if len(stage) > 1:
                parsed.append(stage)
    return parsed


def _sim_loop_stage_matches(
    ordered_tags: Sequence[str],
    stage: Mapping[str, Any],
    content: SimLoopContent,
) -> dict[int, dict[str, Any]]:
    block_matches: dict[int, dict[str, Any]] = {}
    if stage.get("kind") == "generator":
        generator_id = str(stage.get("generator_id", "")).strip()
        if not generator_id:
            return block_matches
        for block_index, tag in enumerate(_normalize_tags(ordered_tags)):
            if tag == generator_id:
                block_matches[block_index] = {
                    "kind": "generator",
                    "element_ids": [generator_id],
                }
        return block_matches

    for block_index, tag in enumerate(_normalize_tags(ordered_tags)):
        eligible = [
            agent_id
            for agent_id in _block_agent_ids(tag, content)
            if _agent_matches_condition(
                agent_id,
                dict(stage),
                content,
            )
        ]
        if eligible:
            block_matches[block_index] = {
                "kind": "agent",
                "element_ids": eligible,
            }
    return block_matches


def _sim_loop_flow_routes(
    ordered_tags: Sequence[str],
    flows: Sequence[dict[str, Any]],
    content: SimLoopContent,
) -> dict[str, _SimLoopFlowRoute]:
    routes: dict[str, _SimLoopFlowRoute] = {}
    for flow in flows:
        flow_id = str(flow.get("flow_id", "")).strip()
        parsed_stages = _parsed_flow_stages(flow)
        if not parsed_stages:
            routes[flow_id] = _SimLoopFlowRoute({}, {})
            continue
        source_matches = _sim_loop_stage_matches(
            ordered_tags,
            parsed_stages[0],
            content,
        )
        target_matches = (
            _sim_loop_stage_matches(
                ordered_tags,
                parsed_stages[1],
                content,
            )
            if len(parsed_stages) > 1
            else {}
        )
        routes[flow_id] = _SimLoopFlowRoute(
            source_matches=source_matches,
            target_matches=target_matches,
        )
    return routes


def _flow_has_generator_source(flow: dict[str, Any]) -> bool:
    stages = _parsed_flow_stages(flow)
    return bool(stages and stages[0].get("kind") == "generator")


def _flow_color(flow: dict[str, Any]) -> str:
    flow_id = str(flow.get("flow_id", "")).strip()
    match = re.fullmatch(r"flow_(\d+)", flow_id)
    index = int(match.group(1)) if match else int(
        hashlib.sha256(flow_id.encode("utf-8")).hexdigest()[:8],
        16,
    )
    if index < len(_FLOW_PALETTE):
        return _FLOW_PALETTE[index]
    hue = round((262 + index * 137.508) % 360, 2)
    return f"hsl({hue} 76% 66%)"


def _flow_label(flow: dict[str, Any]) -> str:
    flow_id = str(flow.get("flow_id", "")).strip()
    match = re.fullmatch(r"flow_(\d+)", flow_id)
    if match:
        return f"Flow {int(match.group(1)) + 1:02d}"
    return flow_id or "Flow"


def _display_agent_type(value: Any) -> str:
    text = str(value or "").strip()
    compact = text.casefold().replace(" ", "")
    if compact.startswith("type") and compact[4:].isdigit():
        return f"Type {compact[4:]}"
    return text


def _condition_pill_labels(flow: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    for stage in _parsed_flow_stages(flow):
        if stage.get("kind") != "agent":
            continue
        candidates: list[str] = []
        if "layer" in stage:
            candidates.append(f"Layer {stage['layer']}")
        if "color" in stage:
            candidates.append(f"Lifecycle: {stage['color']}")
        if "agent_type" in stage:
            candidates.append(f"Agent type: {_display_agent_type(stage['agent_type'])}")
        if stage.get("agent_ids"):
            candidates.append(
                f"Specific Agents: {len(stage['agent_ids'])}"
            )
        for label in candidates:
            if label and label not in labels:
                labels.append(label)
    return labels


def _flow_chain_labels(flow: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    for stage in _parsed_flow_stages(flow):
        if stage.get("kind") == "generator":
            labels.append(str(stage.get("generator_id", "Generator")))
            continue
        condition_parts: list[str] = []
        if "layer" in stage:
            condition_parts.append(f"Layer {stage['layer']}")
        if "color" in stage:
            condition_parts.append(f"Lifecycle: {stage['color']}")
        if "agent_type" in stage:
            condition_parts.append(
                f"Agent type: {_display_agent_type(stage['agent_type'])}"
            )
        if stage.get("agent_ids"):
            condition_parts.append(
                f"Specific Agents: {len(stage['agent_ids'])}"
            )
        labels.append("Agents · " + " / ".join(condition_parts))
    return labels


def _escape(value: Any) -> str:
    return escape(str(value), quote=True)


def _render_flow_badges(flows: Sequence[dict[str, Any]]) -> str:
    if not flows:
        return ""
    badges = "".join(
        (
            f'<span class="slm-flow-badge" style="--flow-color:{_flow_color(flow)}">'
            f"{_escape(_flow_label(flow))}</span>"
        )
        for flow in flows
    )
    return f'<span class="slm-flow-tags">{badges}</span>'


def _render_sim_loop_agent_row(
    agent_id: str,
    applicable_flows: Sequence[dict[str, Any]],
    content: SimLoopContent,
) -> str:
    agent = _content_agent_map(content).get(agent_id)
    row_class = "slm-element"
    row_style = ""
    if applicable_flows:
        row_class += " slm-element-applicable"
        row_style = f' style="--row-flow-color:{_flow_color(applicable_flows[0])}"'
    agent_type = str(agent.agent_type if agent is not None else "").strip()
    type_html = (
        f'<span class="slm-element-meta">type: {_escape(agent_type)}</span>'
        if agent_type
        else ""
    )
    return (
        f'<div class="{row_class}"{row_style}>'
        '<span class="slm-marker"></span>'
        f'<span class="slm-element-name">{_escape(agent_id)}</span>'
        f"{_render_flow_badges(applicable_flows)}"
        f"{type_html}</div>"
    )


def _render_sim_loop_generator_row(
    generator_id: str,
    applicable_flows: Sequence[dict[str, Any]],
) -> str:
    row_class = "slm-element slm-generator-element"
    row_style = ""
    if applicable_flows:
        row_class += " slm-element-applicable"
        row_style = f' style="--row-flow-color:{_flow_color(applicable_flows[0])}"'
    return (
        f'<div class="{row_class}"{row_style}>'
        '<span class="slm-marker"></span>'
        f'<span class="slm-element-name">{_escape(generator_id)}</span>'
        f"{_render_flow_badges(applicable_flows)}</div>"
    )


def _render_sim_loop_block(
    block_index: int,
    tag: str,
    agent_flow_membership: dict[tuple[int, str], list[dict[str, Any]]],
    generator_flow_membership: dict[int, list[dict[str, Any]]],
    content: SimLoopContent,
) -> str:
    block = _content_block_map(content).get(tag)
    kind = block.kind if block is not None else "unknown"
    block_id_html = (
        ""
        if kind == "generator"
        else f'<span class="slm-block-id">{_escape(tag)}</span>'
    )
    agent_ids = _block_agent_ids(tag, content)
    if kind == "generator":
        elements_html = _render_sim_loop_generator_row(
            tag,
            generator_flow_membership.get(block_index, []),
        )
    else:
        elements_html = "".join(
            _render_sim_loop_agent_row(
                agent_id,
                agent_flow_membership.get((block_index, agent_id), []),
                content,
            )
            for agent_id in agent_ids
        )
    if elements_html:
        elements_html = f'<div class="slm-elements">{elements_html}</div>'
    if kind == "cluster":
        footer = f"{len(agent_ids)} Agents · random internal order"
    elif kind == "agent":
        footer = "1 Agent"
    elif kind == "unknown":
        footer = "Unknown execution tag"
    else:
        footer = ""
    footer_html = (
        f'<div class="slm-block-footer">{_escape(footer)}</div>' if footer else ""
    )
    row = block_index * 2 + 1
    return (
        f'<article class="slm-flow-block" style="grid-column:1;grid-row:{row}">'
        '<div class="slm-block-header"><div class="slm-step">'
        f'<span class="slm-step-number">{block_index + 1:02d}</span>'
        f"{block_id_html}"
        f"</div></div>{elements_html}{footer_html}</article>"
    )


def _sim_loop_agent_row_height(flow_count: int) -> int:
    badge_lines = max(1, (max(0, flow_count) + 5) // 6)
    badge_content_height = badge_lines * 19 + max(0, badge_lines - 1) * 5
    return max(44, 14 + badge_content_height)


def _sim_loop_block_height(
    tag: str,
    content: SimLoopContent,
    *,
    block_index: int | None = None,
    agent_flow_membership: dict[
        tuple[int, str], list[dict[str, Any]]
    ] | None = None,
) -> int:
    block = _content_block_map(content).get(tag)
    kind = block.kind if block is not None else "unknown"
    if kind == "generator":
        return 132
    agent_ids = _block_agent_ids(tag, content)
    agent_count = len(agent_ids)
    if agent_count:
        row_heights = [
            _sim_loop_agent_row_height(
                len(
                    (agent_flow_membership or {}).get(
                        (block_index, agent_id),
                        [],
                    )
                )
            )
            for agent_id in agent_ids
        ]
        elements_height = 28 + sum(row_heights) + max(0, agent_count - 1) * 7
        return 64 + elements_height + 36
    return 84


def _sim_loop_lane_width(flows: Sequence[dict[str, Any]]) -> int:
    required = 440
    for flow in flows:
        chain_text = " → ".join(_flow_chain_labels(flow))
        pill_text = " ".join(_condition_pill_labels(flow))
        flow_id = str(flow.get("flow_id", ""))
        longest_content = max(len(chain_text), len(pill_text), len(flow_id) + 28)
        required = max(required, 150 + longest_content * 7)
    return required


def _block_to_flow_path(
    *,
    block_x: float,
    flow_x: float,
    route_y: float,
    route_index: int,
    obstructed: bool,
    top_route_y: float,
    bottom_route_y: float,
) -> str:
    if not obstructed:
        horizontal_distance = max(40.0, flow_x - block_x)
        curve = 7.0 if route_index % 2 == 0 else -7.0
        control = min(90.0, horizontal_distance * 0.24)
        return (
            f"M {block_x:.1f} {route_y:.1f} "
            f"C {block_x + control:.1f} {route_y:.1f}, "
            f"{flow_x - control:.1f} {route_y + curve:.1f}, "
            f"{flow_x - 5:.1f} {route_y:.1f}"
        )

    detour_y = (
        top_route_y
        if abs(route_y - top_route_y)
        <= abs(bottom_route_y - route_y)
        else bottom_route_y
    )
    direction = 1.0 if detour_y > route_y else -1.0
    block_corridor_x = block_x + 32.0
    flow_corridor_x = flow_x - 24.0
    return (
        f"M {block_x:.1f} {route_y:.1f} "
        f"C {block_x + 16:.1f} {route_y:.1f}, "
        f"{block_corridor_x:.1f} {route_y + direction * 10:.1f}, "
        f"{block_corridor_x:.1f} {route_y + direction * 24:.1f} "
        f"L {block_corridor_x:.1f} {detour_y - direction * 14:.1f} "
        f"Q {block_corridor_x:.1f} {detour_y:.1f}, "
        f"{block_corridor_x + 14:.1f} {detour_y:.1f} "
        f"L {flow_corridor_x - 14:.1f} {detour_y:.1f} "
        f"Q {flow_corridor_x:.1f} {detour_y:.1f}, "
        f"{flow_corridor_x:.1f} {detour_y - direction * 14:.1f} "
        f"L {flow_corridor_x:.1f} "
        f"{route_y + direction * 14:.1f} "
        f"Q {flow_corridor_x:.1f} {route_y:.1f}, "
        f"{flow_x - 5:.1f} {route_y:.1f}"
    )


def _build_sim_loop_route_svg(
    *,
    matched_flows: Sequence[dict[str, Any]],
    routes: Mapping[str, _SimLoopFlowRoute],
    lane_assignments: dict[str, int],
    block_tops: Sequence[int],
    block_heights: Sequence[int],
    lane_width: int,
    map_width: int,
    map_height: int,
) -> str:
    if not matched_flows:
        return ""

    card_rectangles: list[tuple[int, float, float]] = []
    for flow in matched_flows:
        flow_id = str(flow.get("flow_id", "")).strip()
        block_indices = routes[flow_id].participant_block_indices
        lane = lane_assignments[flow_id]
        top = float(block_tops[block_indices[0]])
        bottom = float(
            block_tops[block_indices[-1]] + block_heights[block_indices[-1]]
        )
        card_rectangles.append((lane, top, bottom))

    definitions: list[str] = []
    paths: list[str] = []
    route_index = 0
    block_x = 720.0
    top_route_y = 20.0
    bottom_route_y = float(map_height - 20)

    for flow in matched_flows:
        flow_id = str(flow.get("flow_id", "")).strip()
        route = routes[flow_id]
        lane = lane_assignments[flow_id]
        color = _flow_color(flow)
        flow_x = float(720 + (lane - 1) * (80 + lane_width) + 80)
        shared_block_indices = set(route.source_matches) & set(
            route.target_matches
        )

        for route_kind, block_matches in (
            ("incoming", route.source_matches),
            ("outgoing", route.target_matches),
        ):
            for block_index in sorted(block_matches):
                center_y = float(
                    block_tops[block_index] + block_heights[block_index] / 2
                )
                if block_index in shared_block_indices:
                    center_y += -8.0 if route_kind == "incoming" else 8.0
                marker_id = f"slm-route-arrow-{route_index}"
                definitions.append(
                    f'<marker id="{marker_id}" markerWidth="9" markerHeight="9" '
                    'refX="8" refY="4.5" orient="auto-start-reverse" '
                    'markerUnits="strokeWidth">'
                    f'<path d="M0,0 L9,4.5 L0,9 Z" '
                    f'fill="{_escape(color)}"></path></marker>'
                )
                obstructed = any(
                    other_lane < lane
                    and obstacle_top - 12 <= center_y <= obstacle_bottom + 12
                    for other_lane, obstacle_top, obstacle_bottom in card_rectangles
                )
                path_data = _block_to_flow_path(
                    block_x=block_x,
                    flow_x=flow_x,
                    route_y=center_y,
                    route_index=route_index,
                    obstructed=obstructed,
                    top_route_y=top_route_y,
                    bottom_route_y=bottom_route_y,
                )
                marker_attribute = (
                    f'marker-end="url(#{marker_id})"'
                    if route_kind == "incoming"
                    else f'marker-start="url(#{marker_id})"'
                )
                origin_x = block_x if route_kind == "incoming" else flow_x
                paths.append(
                    f'<path class="slm-route-path slm-route-{route_kind}" '
                    f'data-flow-id="{_escape(flow_id)}" '
                    f'data-block-index="{block_index}" d="{path_data}" '
                    f'stroke="{_escape(color)}" {marker_attribute}></path>'
                    f'<circle class="slm-route-origin slm-route-origin-{route_kind}" '
                    f'cx="{origin_x:.1f}" cy="{center_y:.1f}" r="4" '
                    f'fill="{_escape(color)}"></circle>'
                )
                route_index += 1

    return (
        f'<svg class="slm-route-overlay" viewBox="0 0 {map_width} {map_height}" '
        f'width="{map_width}" height="{map_height}" aria-hidden="true">'
        f'<defs>{"".join(definitions)}</defs>{"".join(paths)}</svg>'
    )


def _render_sim_loop_flow_card(
    flow: dict[str, Any],
    *,
    route: _SimLoopFlowRoute,
    lane: int | None,
    unmatched: bool = False,
) -> str:
    color = _flow_color(flow)
    label = _flow_label(flow)
    flow_id = str(flow.get("flow_id", ""))
    generator_only = _flow_has_generator_source(flow)
    source_agents = {
        element_id
        for match in route.source_matches.values()
        if match.get("kind") == "agent"
        for element_id in match.get("element_ids", [])
    }
    source_generators = {
        element_id
        for match in route.source_matches.values()
        if match.get("kind") == "generator"
        for element_id in match.get("element_ids", [])
    }
    target_elements = {
        element_id
        for match in route.target_matches.values()
        for element_id in match.get("element_ids", [])
    }
    block_indices = list(route.participant_block_indices)
    non_adjacent = (
        len(block_indices) > 1
        and block_indices[-1] - block_indices[0] + 1 > len(block_indices)
    )
    if unmatched:
        count_text = "0 source Generators" if generator_only else "0 eligible Agents"
    else:
        block_text = "block" if len(block_indices) == 1 else "blocks"
        source_count = (
            len(source_generators) if generator_only else len(source_agents)
        )
        source_label = (
            "source Generator"
            if generator_only and source_count == 1
            else "source Generators"
            if generator_only
            else "source Agent"
            if source_count == 1
            else "source Agents"
        )
        target_label = (
            "possible target" if len(target_elements) == 1 else "possible targets"
        )
        count_text = (
            f"{source_count} {source_label} · "
            f"{len(target_elements)} {target_label} · "
            f"{len(block_indices)} {block_text}"
            + (" · non-adjacent" if non_adjacent else "")
        )
    pills = "".join(
        f'<span class="slm-condition-pill">{_escape(label_text)}</span>'
        for label_text in _condition_pill_labels(flow)
    )
    chain_parts: list[str] = []
    for index, chain_label in enumerate(_flow_chain_labels(flow)):
        if index:
            chain_parts.append('<span class="slm-string-arrow">→</span>')
        chain_parts.append(
            f'<span class="slm-string-node">{_escape(chain_label)}</span>'
        )
    if unmatched:
        warning_text = (
            "The source Generator is not present in the execution order."
            if generator_only
            else "No execution block currently contains an Agent matching this condition."
        )
    elif not route.target_matches:
        warning_text = "Next stage has no matching execution block."
    else:
        warning_text = ""
    warning_html = (
        f'<div class="slm-unmatched-warning">{_escape(warning_text)}</div>'
        if warning_text
        else ""
    )
    placement = ""
    classes = "slm-conditional slm-flow-card"
    if unmatched:
        classes += " slm-flow-card-unmatched"
    else:
        assert lane is not None
        card_column = lane * 2 + 1
        row_start = block_indices[0] * 2 + 1
        row_end = block_indices[-1] * 2 + 2
        placement = (
            f"grid-column:{card_column};grid-row:{row_start}/{row_end};"
        )
    return (
        f'<aside class="{classes}" style="--flow-color:{color};{placement}">'
        '<div class="slm-conditional-header">'
        f'<span class="slm-conditional-title">'
        f"Conditional · {_escape(label)}</span>"
        f'<span class="slm-conditional-count">{_escape(count_text)}</span>'
        "</div>"
        f'<span class="slm-flow-id">{_escape(flow_id)}</span>'
        f'<div class="slm-condition-pills">{pills}</div>'
        f'<div class="slm-conditional-string">{"".join(chain_parts)}</div>'
        f"{warning_html}</aside>"
    )


_SIM_LOOP_CSS = dedent(
    """
    <style>
      .sim-loop-config,
      .sim-loop-config * { box-sizing: border-box; }
      .sim-loop-config {
        --slm-bg: #050505;
        --slm-panel: #0b0b0c;
        --slm-card: #111214;
        --slm-border: #34363b;
        --slm-soft-border: #24262a;
        --slm-text: #f5f5f5;
        --slm-muted: #96999f;
        width: 100%;
        color: var(--slm-text);
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
      }
      .sim-loop-config .slm-shell {
        overflow: hidden;
        border: 1px solid var(--slm-border);
        border-radius: 16px;
        background: var(--slm-panel);
        box-shadow: 0 18px 50px rgba(0, 0, 0, .24);
      }
      .sim-loop-config .slm-canvas-heading {
        padding: 14px 24px;
        border-bottom: 1px solid #1d1f22;
        color: var(--slm-muted);
        background: var(--slm-bg);
        font-size: 11px;
        font-weight: 750;
        letter-spacing: .12em;
        text-transform: uppercase;
      }
      .sim-loop-config .slm-scroll {
        height: clamp(480px, 87vh, 2000px);
        overflow: auto;
        padding: 30px clamp(16px, 4vw, 48px) 52px;
        background:
          radial-gradient(circle at 40% 0, rgba(255,255,255,.025), transparent 34%),
          var(--slm-bg);
        scrollbar-color: #4b4e55 #111214;
        scrollbar-gutter: stable;
        scrollbar-width: thin;
      }
      .sim-loop-config.slm-fullscreen-canvas .slm-scroll {
        height: calc(100vh - 150px);
        min-height: 640px;
        max-height: none;
      }
      .sim-loop-config .slm-scroll::-webkit-scrollbar {
        width: 11px;
        height: 11px;
      }
      .sim-loop-config .slm-scroll::-webkit-scrollbar-track {
        background: #111214;
      }
      .sim-loop-config .slm-scroll::-webkit-scrollbar-thumb {
        border: 3px solid #111214;
        border-radius: 999px;
        background: #4b4e55;
      }
      .sim-loop-config .slm-zoom-stage {
        width: max-content;
        min-width: 100%;
        zoom: var(--slm-canvas-zoom);
      }
      @supports not (zoom: 1) {
        .sim-loop-config .slm-zoom-stage {
          width: calc(100% / var(--slm-canvas-zoom));
          min-width: 0;
          transform: scale(var(--slm-canvas-zoom));
          transform-origin: top left;
        }
      }
      .sim-loop-config .slm-map {
        position: relative;
        display: grid;
        align-items: stretch;
        width: max-content;
        min-width: 720px;
      }
      .sim-loop-config .slm-flow-block {
        position: relative;
        z-index: 2;
        width: 720px;
        height: 100%;
        overflow: hidden;
        border: 1px solid var(--slm-border);
        border-radius: 13px;
        background:
          linear-gradient(140deg, rgba(255,255,255,.018), transparent 45%),
          var(--slm-card);
        box-shadow: 0 12px 30px rgba(0,0,0,.24);
      }
      .sim-loop-config .slm-block-header {
        display: flex;
        align-items: center;
        padding: 14px 16px;
        border-bottom: 1px solid var(--slm-soft-border);
        background: rgba(255,255,255,.012);
      }
      .sim-loop-config .slm-step {
        display: flex;
        align-items: center;
        gap: 10px;
      }
      .sim-loop-config .slm-step-number {
        display: grid;
        width: 30px;
        height: 30px;
        place-items: center;
        border: 1px solid #3c3f45;
        border-radius: 8px;
        color: #f0f0f1;
        background: #191a1d;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 11px;
        font-weight: 750;
      }
      .sim-loop-config .slm-block-id {
        color: #d9dade;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 12px;
        font-weight: 700;
      }
      .sim-loop-config .slm-elements {
        display: grid;
        gap: 7px;
        padding: 13px 16px 15px;
      }
      .sim-loop-config .slm-element {
        display: flex;
        min-height: 44px;
        align-items: center;
        gap: 10px;
        padding: 7px 10px;
        border: 1px solid #26282d;
        border-radius: 8px;
        color: #dcdddf;
        background: #151619;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 11px;
      }
      .sim-loop-config .slm-element-applicable {
        border-color: color-mix(in srgb, var(--row-flow-color) 48%, #26282d);
        background:
          linear-gradient(90deg, #151619, color-mix(in srgb, var(--row-flow-color) 11%, #151619));
        box-shadow: inset -2px 0 0 var(--row-flow-color);
      }
      .sim-loop-config .slm-marker {
        flex: 0 0 auto;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #4f8cff;
        box-shadow: 0 0 0 3px rgba(79,140,255,.09);
      }
      .sim-loop-config .slm-generator-element .slm-marker {
        border-radius: 2px;
        background: #f2ad3d;
        box-shadow: 0 0 0 3px rgba(242,173,61,.09);
      }
      .sim-loop-config .slm-element-name {
        min-width: 0;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
      }
      .sim-loop-config .slm-element-meta {
        margin-left: auto;
        color: #777a80;
        font-family: Inter, ui-sans-serif, system-ui, sans-serif;
        font-size: 10px;
        white-space: nowrap;
      }
      .sim-loop-config .slm-flow-tags {
        display: inline-flex;
        flex: 0 0 auto;
        flex-wrap: wrap;
        gap: 5px;
        margin-left: 7px;
      }
      .sim-loop-config .slm-flow-badge {
        padding: 3px 6px;
        border: 1px solid var(--flow-color);
        border-radius: 999px;
        color: var(--flow-color);
        background: color-mix(in srgb, var(--flow-color) 10%, #151619);
        font-family: Inter, ui-sans-serif, system-ui, sans-serif;
        font-size: 9px;
        font-weight: 700;
      }
      .sim-loop-config .slm-block-footer {
        padding: 0 16px 13px;
        color: #6f7278;
        font-size: 9px;
        letter-spacing: .04em;
        text-align: right;
        text-transform: uppercase;
      }
      .sim-loop-config .slm-main-connector {
        position: relative;
        z-index: 2;
        width: 720px;
        height: 68px;
      }
      .sim-loop-config .slm-main-connector::before {
        position: absolute;
        top: -1px;
        bottom: -1px;
        left: 50%;
        width: 2px;
        background: linear-gradient(to bottom, #5d6168, #c7c9ce);
        content: "";
        transform: translateX(-50%);
      }
      .sim-loop-config .slm-main-connector::after {
        position: absolute;
        bottom: -1px;
        left: 50%;
        width: 11px;
        height: 11px;
        border-right: 2px solid #d2d4d8;
        border-bottom: 2px solid #d2d4d8;
        content: "";
        transform: translateX(-50%) rotate(45deg);
      }
      .sim-loop-config .slm-route-overlay {
        position: absolute;
        z-index: 1;
        top: 0;
        left: 0;
        overflow: visible;
        pointer-events: none;
      }
      .sim-loop-config .slm-route-path {
        fill: none;
        stroke-width: 2;
        stroke-linecap: round;
        stroke-linejoin: round;
        filter: drop-shadow(0 0 3px #050505);
        vector-effect: non-scaling-stroke;
      }
      .sim-loop-config .slm-route-origin {
        stroke: #050505;
        stroke-width: 1.5;
        vector-effect: non-scaling-stroke;
      }
      .sim-loop-config .slm-conditional {
        min-width: 0;
        width: 100%;
        padding: 16px;
        border: 1px solid var(--flow-color);
        border-left: 3px solid var(--flow-color);
        border-radius: 9px;
        color: #f2f2f3;
        background:
          linear-gradient(135deg, color-mix(in srgb, var(--flow-color) 12%, transparent), transparent),
          #17181b;
        box-shadow: 0 12px 30px rgba(0,0,0,.2);
      }
      .sim-loop-config .slm-flow-card {
        position: relative;
        z-index: 2;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-self: stretch;
      }
      .sim-loop-config .slm-conditional-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 18px;
        margin-bottom: 5px;
      }
      .sim-loop-config .slm-conditional-title {
        color: var(--flow-color);
        font-size: 10px;
        font-weight: 780;
        letter-spacing: .1em;
        text-transform: uppercase;
      }
      .sim-loop-config .slm-conditional-count {
        color: #aeb0b5;
        font-size: 9px;
        white-space: nowrap;
      }
      .sim-loop-config .slm-flow-id {
        margin-bottom: 12px;
        color: #777a80;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 9px;
      }
      .sim-loop-config .slm-condition-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 12px;
      }
      .sim-loop-config .slm-condition-pills:empty {
        display: none;
      }
      .sim-loop-config .slm-condition-pill {
        padding: 4px 7px;
        border: 1px solid color-mix(in srgb, var(--flow-color) 45%, #313238);
        border-radius: 6px;
        color: #d7d8da;
        background: #151619;
        font-size: 9px;
      }
      .sim-loop-config .slm-conditional-string {
        display: flex;
        align-items: center;
        flex-wrap: nowrap;
        gap: 7px;
        font-size: 10px;
        white-space: nowrap;
      }
      .sim-loop-config .slm-string-node {
        padding: 6px 8px;
        border: 1px solid #383a40;
        border-radius: 6px;
        background: #121216;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      }
      .sim-loop-config .slm-string-arrow {
        color: var(--flow-color);
        font-size: 13px;
      }
      .sim-loop-config .slm-unmatched {
        display: flex;
        width: max-content;
        min-width: 720px;
        flex-wrap: nowrap;
        gap: 18px;
        margin-top: 28px;
        padding-top: 20px;
        border-top: 1px dashed #34363b;
      }
      .sim-loop-config .slm-flow-card-unmatched {
        min-width: 440px;
        width: max-content;
        opacity: .56;
      }
      .sim-loop-config .slm-unmatched-warning {
        margin-top: 12px;
        color: #d7a8a8;
        font-size: 10px;
      }
      .sim-loop-config .slm-empty {
        display: grid;
        width: 720px;
        min-height: 180px;
        place-items: center;
        border: 1px dashed #34363b;
        border-radius: 12px;
        color: #85888e;
        font-size: 12px;
      }
      .sim-loop-config .slm-end {
        display: flex;
        width: 720px;
        align-items: center;
        justify-content: center;
        gap: 8px;
        margin-top: 26px;
        color: #62656b;
        font-size: 9px;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
      }
      .sim-loop-config .slm-end::before,
      .sim-loop-config .slm-end::after {
        width: 42px;
        height: 1px;
        background: #27292d;
        content: "";
      }
      @media (max-width: 700px) {
        .sim-loop-config .slm-canvas-heading { padding: 12px 16px; }
        .sim-loop-config .slm-scroll { padding: 22px 11px 38px; }
        .sim-loop-config .slm-map {
          display: block !important;
          width: 100% !important;
          height: auto !important;
          min-width: 0 !important;
          padding: 0 !important;
        }
        .sim-loop-config .slm-zoom-stage {
          min-width: 100%;
        }
        .sim-loop-config .slm-flow-block,
        .sim-loop-config .slm-main-connector,
        .sim-loop-config .slm-empty,
        .sim-loop-config .slm-end {
          width: 100%;
        }
        .sim-loop-config .slm-flow-block { margin: 0; }
        .sim-loop-config .slm-main-connector { height: 58px; }
        .sim-loop-config .slm-route-overlay { display: none; }
        .sim-loop-config .slm-flow-card {
          width: 100%;
          min-width: 0;
          margin-top: 14px;
        }
        .sim-loop-config .slm-conditional-string {
          flex-wrap: wrap;
          white-space: normal;
        }
        .sim-loop-config .slm-unmatched {
          width: 100%;
          min-width: 0;
          flex-direction: column;
        }
        .sim-loop-config .slm-element-meta { display: none; }
      }
    </style>
    """
).strip()


def _build_sim_loop_canvas_html(
    ordered_tags: Sequence[str],
    flows: Sequence[dict[str, Any]],
    content: SimLoopContent,
    *,
    zoom_percent: int = 100,
    fullscreen: bool = False,
) -> str:
    ordered = _normalize_tags(ordered_tags)
    normalized_zoom = max(50, min(int(zoom_percent), 160))
    zoom_scale = normalized_zoom / 100
    normalized_flows = [deepcopy(flow) for flow in flows if isinstance(flow, dict)]
    routes = _sim_loop_flow_routes(ordered, normalized_flows, content)
    matched_flows = [
        flow
        for flow in normalized_flows
        if routes.get(
            str(flow.get("flow_id", "")).strip(),
            _SimLoopFlowRoute({}, {}),
        ).source_matches
    ]
    flow_blocks = [
        (
            str(flow.get("flow_id", "")).strip(),
            routes[
                str(flow.get("flow_id", "")).strip()
            ].participant_block_indices,
        )
        for flow in matched_flows
    ]
    lane_assignments = _assign_sim_loop_flow_lanes(flow_blocks) if flow_blocks else {}
    max_lane = max(lane_assignments.values(), default=0)
    lane_width = _sim_loop_lane_width(matched_flows)

    agent_flow_membership: dict[tuple[int, str], list[dict[str, Any]]] = {}
    generator_flow_membership: dict[int, list[dict[str, Any]]] = {}

    def _append_flow_once(
        membership: dict[Any, list[dict[str, Any]]],
        key: Any,
        flow: dict[str, Any],
    ) -> None:
        flow_id = str(flow.get("flow_id", "")).strip()
        assigned = membership.setdefault(key, [])
        if all(
            str(existing.get("flow_id", "")).strip() != flow_id
            for existing in assigned
        ):
            assigned.append(flow)

    for flow in matched_flows:
        flow_id = str(flow.get("flow_id", "")).strip()
        route = routes[flow_id]
        for block_matches in (
            route.source_matches,
            route.target_matches,
        ):
            for block_index, match in block_matches.items():
                if match.get("kind") == "generator":
                    _append_flow_once(
                        generator_flow_membership,
                        block_index,
                        flow,
                    )
                    continue
                for agent_id in match.get("element_ids", []):
                    _append_flow_once(
                        agent_flow_membership,
                        (block_index, agent_id),
                        flow,
                    )

    route_padding = 40
    block_heights = [
        _sim_loop_block_height(
            tag,
            content,
            block_index=block_index,
            agent_flow_membership=agent_flow_membership,
        )
        for block_index, tag in enumerate(ordered)
    ]
    block_tops: list[int] = []
    next_top = route_padding
    for block_index, block_height in enumerate(block_heights):
        block_tops.append(next_top)
        next_top += block_height
        if block_index < len(block_heights) - 1:
            next_top += 68
    map_height = next_top + route_padding if ordered else 0
    map_width = 720 + max_lane * (80 + lane_width)
    row_template = " ".join(
        value
        for block_index, block_height in enumerate(block_heights)
        for value in (
            [f"{block_height}px", "68px"]
            if block_index < len(block_heights) - 1
            else [f"{block_height}px"]
        )
    )
    column_template = "720px" + f" 80px {lane_width}px" * max_lane
    map_parts: list[str] = []
    if ordered:
        for block_index, tag in enumerate(ordered):
            map_parts.append(
                _render_sim_loop_block(
                    block_index,
                    tag,
                    agent_flow_membership,
                    generator_flow_membership,
                    content,
                )
            )
            if block_index < len(ordered) - 1:
                connector_row = block_index * 2 + 2
                map_parts.append(
                    '<div class="slm-main-connector" '
                    f'style="grid-column:1;grid-row:{connector_row}" '
                    'aria-hidden="true"></div>'
                )
        for flow in matched_flows:
            flow_id = str(flow.get("flow_id", "")).strip()
            lane = lane_assignments[flow_id]
            map_parts.append(
                _render_sim_loop_flow_card(
                    flow,
                    route=routes[flow_id],
                    lane=lane,
                )
            )
        route_svg = _build_sim_loop_route_svg(
            matched_flows=matched_flows,
            routes=routes,
            lane_assignments=lane_assignments,
            block_tops=block_tops,
            block_heights=block_heights,
            lane_width=lane_width,
            map_width=map_width,
            map_height=map_height,
        )
        map_html = (
            f'<div class="slm-map" style="grid-template-columns:{column_template};'
            f'grid-template-rows:{row_template};width:{map_width}px;'
            f'height:{map_height}px;padding-top:{route_padding}px;'
            f'padding-bottom:{route_padding}px">'
            f'{"".join(map_parts)}{route_svg}</div>'
        )
    else:
        map_html = '<div class="slm-empty">Add an execution tag to create the first block.</div>'

    unmatched_cards = "".join(
        _render_sim_loop_flow_card(
            flow,
            route=routes.get(
                str(flow.get("flow_id", "")).strip(),
                _SimLoopFlowRoute({}, {}),
            ),
            lane=None,
            unmatched=True,
        )
        for flow in normalized_flows
        if not routes.get(
            str(flow.get("flow_id", "")).strip(),
            _SimLoopFlowRoute({}, {}),
        ).source_matches
    )
    unmatched_html = (
        f'<div class="slm-unmatched">{unmatched_cards}</div>'
        if unmatched_cards
        else ""
    )
    root_class = "sim-loop-config"
    if fullscreen:
        root_class += " slm-fullscreen-canvas"
    return (
        f"{_SIM_LOOP_CSS}"
        f'<section class="{root_class}" aria-label="Simulation loop visual component">'
        '<div class="slm-shell">'
        '<div class="slm-canvas-heading">Visual execution string</div>'
        '<div class="slm-scroll">'
        f'<div class="slm-zoom-stage" style="--slm-canvas-zoom:{zoom_scale:.2f}">'
        f"{map_html}"
        '<div class="slm-end">End of execution string</div>'
        f"{unmatched_html}</div></div></div></section>"
    )


def _sim_loop_agent_condition_summary(
    *,
    layer_id: Any,
    agent_type: Any,
    agent_ids: Sequence[str],
    lifecycle_operator: str,
    lifecycle_color: str,
) -> str:
    subject_parts: list[str] = []
    if agent_type is not None:
        subject_parts.append(_display_agent_type(agent_type))
    subject_parts.append("Agents")
    if layer_id is not None:
        subject_parts.append(f"in Layer {layer_id}")
    if agent_ids:
        subject_parts.append(
            "limited to " + ", ".join(str(agent_id) for agent_id in agent_ids)
        )
    if lifecycle_operator == "equals":
        subject_parts.append(f"when lifecycle color is {lifecycle_color}")
    return " ".join(subject_parts) + "."


def _render_sim_loop_draft_stage(
    stage: dict[str, Any],
    stage_index: int,
    stage_count: int,
    callback_factory=None,
    stage_owner=None,
) -> None:
    callback = callback_factory or (lambda fn: fn)
    owner = f" · {stage_owner(stage)}" if stage_owner is not None else ""
    is_generator = bool(_conditional_text(stage.get("generator_id")))
    with st.container(border=True):
        if not is_generator:
            st.markdown(f"**{stage_index + 1:02d} · Agent Condition**")
            labels: list[str] = []
            if stage.get("layer_id") is not None:
                labels.append(f"Layer {stage['layer_id']}")
            if stage.get("agent_type") is not None:
                labels.append(_display_agent_type(stage["agent_type"]))
            if stage.get("agent_ids"):
                labels.append(
                    "Agents: "
                    + ", ".join(
                        _normalize_conditional_agent_ids(stage["agent_ids"])
                    )
                )
            if stage.get("trigger_color"):
                labels.append(f"Color is {stage['trigger_color']}")
            else:
                labels.append("Any lifecycle color")
            st.caption(" · ".join(labels))
            st.caption(f"Eligible Agents{owner} → Dock and send")
        else:
            st.markdown(f"**{stage_index + 1:02d} · Generator**")
            st.caption(f"{stage.get('generator_id', 'Unknown generator')}{owner} → Dock and send")

        up_col, down_col, remove_col = st.columns([1, 1, 1])
        with up_col:
            st.button(
                "↑",
                width="stretch",
                key=f"sim_loop_move_stage_up_{stage_index}",
                disabled=stage_index == 0,
                on_click=callback(_on_sim_loop_move_stage),
                args=(stage_index, -1),
            )
        with down_col:
            st.button(
                "↓",
                width="stretch",
                key=f"sim_loop_move_stage_down_{stage_index}",
                disabled=stage_index == stage_count - 1,
                on_click=callback(_on_sim_loop_move_stage),
                args=(stage_index, 1),
            )
        with remove_col:
            st.button(
                "×",
                width="stretch",
                key=f"sim_loop_remove_stage_{stage_index}",
                on_click=callback(_on_sim_loop_remove_stage),
                args=(stage_index,),
            )


def _render_sim_loop_conditional_builder(
    content: SimLoopContent,
    callback_factory=None,
    *,
    allow_expanders: bool = True,
    stage_owner=None,
    before_draft=None,
) -> list[dict[str, Any]]:
    """Native conditional builder.

    ``allow_expanders=False`` omits the JSON detail expanders (workspaces show
    plan JSON in their own Step 0 dialog). ``stage_owner`` labels each draft
    stage with its owner; ``before_draft`` renders above the condition panels.
    """
    callback = callback_factory or (lambda fn: fn)
    preview = st.session_state.get("simulation_dashboard_layout") == "Preview"
    st.divider()
    current_rows = _normalize_conditional_execution_rows(
        st.session_state.get("conditional_execution_rows", [])
    )
    next_flow_id = _next_conditional_execution_flow_id(current_rows)
    draft_stages = _sim_loop_draft_stages()
    layer_options = (
        None,
        *sorted(
            {
                layer_id
                for agent in content.agents
                for layer_id in agent.layer_ids
            }
        ),
    )
    agent_type_options = (
        None,
        *sorted(
            {
                agent.agent_type
                for agent in content.agents
                if agent.agent_type is not None
            },
            key=lambda value: (value.casefold(), value),
        ),
    )
    generator_options = tuple(
        block.block_id for block in content.blocks if block.kind == "generator"
    )
    color_options = tuple(content.lifecycle_colors)
    if st.session_state.get("sim_loop_agent_layer") not in layer_options:
        st.session_state.sim_loop_agent_layer = None
    if st.session_state.get("sim_loop_agent_type") not in agent_type_options:
        st.session_state.sim_loop_agent_type = None
    if color_options:
        if st.session_state.get("sim_loop_lifecycle_color") not in color_options:
            st.session_state.sim_loop_lifecycle_color = color_options[0]
    else:
        st.session_state.sim_loop_lifecycle_operator = "any"
        st.session_state.sim_loop_lifecycle_color = None
    if generator_options:
        if st.session_state.get("sim_loop_generator_picker") not in generator_options:
            st.session_state.sim_loop_generator_picker = generator_options[0]
    else:
        st.session_state.sim_loop_generator_picker = None

    if before_draft is not None:
        before_draft()
    with st.container(border=True):
        st.markdown("**1. Agent Condition**")
        if not preview:
            st.caption("Agent Scope")
        scope_col1, scope_col2 = st.columns([1, 1])
        with scope_col1:
            layer_id = st.selectbox(
                "Layer",
                options=layer_options,
                format_func=lambda value: "Any layer" if value is None else f"Layer {value}",
                key="sim_loop_agent_layer",
            )
        with scope_col2:
            agent_type = st.selectbox(
                "Agent type",
                options=agent_type_options,
                format_func=lambda value: (
                    "Any Agent type" if value is None else _display_agent_type(value)
                ),
                key="sim_loop_agent_type",
            )

        if agent_type is None:
            st.session_state.sim_loop_agent_ids = []
            agent_ids: list[str] = []
        else:
            agent_options = tuple(
                sorted(
                    (
                        agent.agent_id
                        for agent in content.agents
                        if str(agent.agent_type or "").casefold()
                        == str(agent_type).casefold()
                        and (
                            layer_id is None
                            or int(layer_id) in agent.layer_ids
                        )
                    ),
                    key=_natural_id_key,
                )
            )
            selected_agent_ids = [
                agent_id
                for agent_id in _normalize_conditional_agent_ids(
                    st.session_state.get("sim_loop_agent_ids")
                )
                if agent_id in agent_options
            ]
            st.session_state.sim_loop_agent_ids = selected_agent_ids
            agent_ids = st.multiselect(
                "Specific Agents (optional)",
                options=agent_options,
                key="sim_loop_agent_ids",
                disabled=not agent_options,
                help=(
                    "Leave empty to match every Agent satisfying the selected "
                    "type, layer, and lifecycle conditions."
                ),
            )
            if not agent_options:
                st.caption(
                    "No active agents match the selected type and layer."
                )
            elif not agent_ids:
                st.caption(
                    "No agents selected · all matching agents are eligible."
                )

        if not preview:
            st.caption("Lifecycle Condition")
        lifecycle_col1, lifecycle_col2 = st.columns([1, 1])
        with lifecycle_col1:
            lifecycle_operator = st.selectbox(
                "Condition",
                options=("any", "equals") if color_options else ("any",),
                format_func=lambda value: (
                    "Any lifecycle color" if value == "any" else "Color is"
                ),
                key="sim_loop_lifecycle_operator",
            )
        with lifecycle_col2:
            lifecycle_color = st.selectbox(
                "Lifecycle color",
                options=color_options or (None,),
                format_func=lambda value: (
                    "No lifecycle colors available"
                    if value is None
                    else str(value)
                ),
                key="sim_loop_lifecycle_color",
                disabled=lifecycle_operator == "any" or not color_options,
            )

        condition_is_empty = (
            layer_id is None
            and agent_type is None
            and lifecycle_operator == "any"
        )
        if not preview:
            st.caption(
                "Matches · "
                + _sim_loop_agent_condition_summary(
                    layer_id=layer_id,
                    agent_type=agent_type,
                    agent_ids=agent_ids,
                    lifecycle_operator=lifecycle_operator,
                    lifecycle_color=lifecycle_color,
                )
            )
        st.button(
            "Add Agent Condition",
            width="stretch",
            key="sim_loop_commit_agent_condition_btn",
            disabled=condition_is_empty,
            on_click=callback(_on_sim_loop_commit_agent_condition),
        )

    with st.container(border=True):
        st.markdown("**2. Generator Command**")
        st.selectbox(
            "Generator",
            options=generator_options or (None,),
            format_func=lambda value: (
                "No Generators available" if value is None else str(value)
            ),
            key="sim_loop_generator_picker",
            disabled=not generator_options,
        )
        st.button(
            "Add Generator Stage",
            width="stretch",
            key="sim_loop_commit_generator_stage_btn",
            disabled=not generator_options,
            on_click=callback(_on_sim_loop_commit_generator_stage),
        )

    st.markdown("**Draft Flow**")
    draft_stages = _sim_loop_draft_stages()
    if draft_stages:
        for stage_index, stage in enumerate(draft_stages):
            _render_sim_loop_draft_stage(stage, stage_index, len(draft_stages), callback_factory, stage_owner)
    else:
        st.caption(
            "No stages yet · add an agent condition or generator command."
        )

    draft_error, normalized_stages = _validate_sim_loop_flow_draft(
        draft_stages,
    )
    if draft_error:
        if not preview:
            render_issue(
                "warning",
                "Flow is incomplete",
                "Complete the missing flow fields before adding this flow.",
            )
    elif normalized_stages and allow_expanders:
        with st.expander("View flow details", expanded=False):
            st.json(
                {
                    "flow_id": next_flow_id,
                    "stages": normalized_stages,
                }
            )

    clear_col, add_col = st.columns([1, 1])
    with clear_col:
        st.button(
            "Clear Draft",
            width="stretch",
            key="sim_loop_clear_draft_btn",
            disabled=not draft_stages,
            on_click=callback(_on_sim_loop_clear_draft),
        )
    with add_col:
        st.button(
            "Add Flow",
            width="stretch",
            key="sim_loop_add_flow_btn",
            disabled=draft_error is not None,
            on_click=callback(_on_sim_loop_add_flow),
        )

    current_flows = conditional_execution_config_from_rows(current_rows).get(
        "flows", []
    )
    flow_ids = [
        str(flow.get("flow_id", "")).strip()
        for flow in current_flows
        if isinstance(flow, dict) and str(flow.get("flow_id", "")).strip()
    ]
    flow_by_id = {
        str(flow.get("flow_id", "")).strip(): flow
        for flow in current_flows
        if isinstance(flow, dict) and str(flow.get("flow_id", "")).strip()
    }
    selected_flow_ids = [
        flow_id
        for flow_id in _normalize_tags(
            st.session_state.get("sim_loop_flows_to_remove")
        )
        if flow_id in flow_by_id
    ]
    st.session_state.sim_loop_flows_to_remove = selected_flow_ids
    selected_flow_ids = st.multiselect(
        "Flows to remove",
        options=flow_ids,
        format_func=lambda flow_id: (
            f"{_flow_label(flow_by_id[flow_id])} — {flow_id}"
        ),
        key="sim_loop_flows_to_remove",
        label_visibility="collapsed" if preview else "visible",
        disabled=not flow_ids,
        help="Choose one or more saved flows to remove from the canvas.",
    )
    st.button(
        "Clear Flows",
        width="stretch",
        key="sim_loop_clear_flows_btn",
        disabled=not selected_flow_ids,
        on_click=callback(_on_sim_loop_clear_flows),
    )
    if (
        st.session_state.get("conditional_execution_add_error")
        and not draft_error
    ):
        render_issue(
            "error",
            "Flow could not be added",
            "Review the flow stages and try again.",
        )
    if current_flows and allow_expanders:
        with st.expander("View saved flow details", expanded=False):
            st.json(current_flows)
    return current_flows


def _render_order_input(suggestions, reconcile):
    incoming = st_tags(
        label="Execution Order:",
        text="Type or select an element/cluster ID",
        value=_normalize_tags(st.session_state.get("sim_loop_ordered_tags")),
        suggestions=suggestions,
        key=f"sim_loop_tags_input_{st.session_state.sim_loop_tags_version}",
    )
    return (reconcile or _reconcile_sim_loop_tags_component_return)(incoming)


def _render_sim_loop_unlocked_controls(
    content: SimLoopContent,
    *,
    configuration_fragment_key: str | None = None,
    callback_factory=None,
    show_technical_plan: bool = True,
    order_controls=None,
    conditional_target=None,
    allow_expanders: bool = True,
    reconcile=None,
    render_order_input=None,
    render_conditional=None,
    lock_control=None,
    token_label=None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Native ordering controls, conditional builder and lock.

    Workspace hooks (all optional, native behaviour when omitted):
    ``reconcile`` replaces the typed-entry reconciliation, ``render_conditional``
    replaces the builder call inside ``conditional_target``, ``lock_control``
    replaces the lock button, ``token_label`` formats picker options and
    ``allow_expanders=False`` lists unavailable items without an expander.
    """
    callback = callback_factory or (lambda fn: fn)
    suggestions = list(content.execution_options)
    if suggestions:
        if st.session_state.get("sim_loop_tag_picker") not in suggestions:
            st.session_state.sim_loop_tag_picker = suggestions[0]
    else:
        render_empty_state(
            "No active execution elements · add or activate an agent, generator, "
            "or cluster to continue."
        )
        st.session_state.sim_loop_tag_picker = None
    picker_col, add_col, clear_col = st.columns(
        [3, 1, 1] if conditional_target is not None else [5, 1, 1]
    )
    with picker_col:
        st.selectbox(
            "Tag to append",
            options=suggestions or (None,),
            format_func=lambda value: (
                "No execution elements available" if value is None
                else (token_label(value) if token_label is not None else str(value))
            ),
            key="sim_loop_tag_picker",
            disabled=not suggestions,
            help=(
                "Choose an element or cluster to add to the execution order. "
                "Tags are executed left-to-right each tick; cluster members "
                "run together."
            ),
        )
    with add_col:
        st.write("")
        st.write("")
        st.button(
            "Add",
            width="stretch",
            key="sim_loop_add_tag_btn",
            disabled=not suggestions,
            on_click=callback(_on_sim_loop_add_execution_tag),
        )
    with clear_col:
        st.write("")
        st.write("")
        st.button(
            "Clear",
            width="stretch",
            key="sim_loop_clear_tag_btn",
            on_click=callback(_on_sim_loop_clear_execution_tags),
        )

    ordered_tags = (render_order_input or _render_order_input)(suggestions, reconcile)
    if order_controls is not None:
        order_controls(ordered_tags)
    invalid = [tag for tag in ordered_tags if tag not in suggestions]
    if invalid:
        render_issue(
            "warning",
            "Execution order needs attention",
            "Remove unavailable items from the execution order: "
            + compact_items(invalid),
        )
        if len(dict.fromkeys(invalid)) > 5 and allow_expanders:
            with st.expander("Review unavailable execution items", expanded=False):
                for item in dict.fromkeys(invalid):
                    st.caption(item)
    if ordered_tags and show_technical_plan:
        with st.expander("View technical execution plan", expanded=False):
            st.json(build_execution_plan_from_tags(ordered_tags, content))

    if conditional_target is not None:
        # Presentation-only split: the same owner renders the conditional
        # builder inside the provided column/container, then control returns
        # here so the lock action stays in the caller's column.
        with conditional_target:
            if render_conditional is not None:
                current_flows = render_conditional()
            else:
                current_flows = _render_sim_loop_conditional_builder(
                    content, callback_factory, allow_expanders=allow_expanders,
                )
    else:
        current_flows = _render_sim_loop_conditional_builder(
            content, callback_factory, allow_expanders=allow_expanders,
        )

    if lock_control is not None:
        lock_control(ordered_tags, invalid)
        return ordered_tags, current_flows
    st.button(
        "Lock the Simulation Loop",
        disabled=not ordered_tags or bool(invalid),
        width="stretch",
        key="lock_sim_loop_btn",
        on_click=callback(_on_sim_loop_lock_and_sync),
        args=(content, configuration_fragment_key),
    )
    return ordered_tags, current_flows


def _render_sim_loop_canvas_panel(
    ordered_tags: Sequence[str],
    flows: Sequence[dict[str, Any]],
    content: SimLoopContent,
    *,
    fullscreen: bool = False,
) -> None:
    zoom_col, reset_col, fullscreen_col = st.columns([3, 1, 1])
    with zoom_col:
        zoom_percent = st.slider(
            "Canvas zoom",
            min_value=50,
            max_value=160,
            step=10,
            value=int(st.session_state.sim_loop_canvas_zoom),
            key="sim_loop_canvas_zoom",
            help="Scale the complete execution canvas without changing its data.",
        )
    with reset_col:
        st.write("")
        st.write("")
        st.button(
            "Reset",
            width="stretch",
            key="sim_loop_reset_zoom_btn",
            disabled=int(zoom_percent) == 100,
            on_click=_on_sim_loop_reset_zoom,
        )
    with fullscreen_col:
        st.write("")
        st.write("")
        st.button(
            "Exit full screen" if fullscreen else "Full screen",
            width="stretch",
            key="sim_loop_toggle_fullscreen_btn",
            on_click=_on_sim_loop_toggle_canvas_fullscreen,
        )
    st.markdown(
        " ".join(
            _build_sim_loop_canvas_html(
                ordered_tags,
                flows,
                content,
                zoom_percent=int(zoom_percent),
                fullscreen=fullscreen,
            ).split()
        ),
        unsafe_allow_html=True,
    )


def _render_sim_loop_config_body(
    content: SimLoopContent,
    *,
    llm_locked: bool,
    provider_locked: bool,
    configuration_fragment_key: str | None = None,
) -> None:
    """Render production Simulation Loop authoring and its synchronized canvas."""

    ensure_sim_loop_config_state()
    st.divider()
    if not llm_locked:
        render_prerequisite(
            "LLM Configuration",
            "Lock LLM Configuration to continue.",
        )
        return
    st.subheader("Simulation Loop Configuration")
    if not provider_locked:
        render_prerequisite(
            "provider",
            "Lock the selected provider to continue.",
        )
        return

    _consume_native_execution(content)
    if st.session_state.get("simulation_headless_project_active") and not st.session_state.sim_loop_locked:
        st.caption("Read only: a simulation is active or its status is unavailable.")
        return

    if st.session_state.sim_loop_canvas_fullscreen:
        fullscreen_order = _normalize_tags(
            st.session_state.get("sim_loop_ordered_tags")
        )
        if st.session_state.sim_loop_locked:
            fullscreen_flows = list(
                normalize_conditional_execution_config(
                    st.session_state.get(
                        "locked_conditional_execution", {"flows": []}
                    )
                ).get("flows", [])
            )
        else:
            fullscreen_flows = list(
                conditional_execution_config_from_rows(
                    st.session_state.get("conditional_execution_rows", [])
                ).get("flows", [])
            )
        _render_sim_loop_canvas_panel(
            fullscreen_order,
            fullscreen_flows,
            content,
            fullscreen=True,
        )
        return

    controls_col, canvas_col = st.columns([5, 7], gap="large")
    if not st.session_state.sim_loop_locked:
        with controls_col:
            ordered_tags, current_flows = _render_sim_loop_unlocked_controls(
                content, configuration_fragment_key=configuration_fragment_key,
                callback_factory=lambda fn: _queue_native_execution(fn, configuration_fragment_key),
            )
        with canvas_col:
            _render_sim_loop_canvas_panel(ordered_tags, current_flows, content)
        return

    locked_order = _normalize_tags(st.session_state.get("sim_loop_ordered_tags"))
    locked_flows = list(
        normalize_conditional_execution_config(
            st.session_state.get("locked_conditional_execution", {"flows": []})
        ).get("flows", [])
    )
    with controls_col:
        locked_plan = list(
            st.session_state.get("locked_execution_plan") or []
        )
        render_locked_summary(
            metrics_line(
                f"{len(locked_plan)} stages",
                f"{len(locked_flows)} conditional flows",
            )
        )
        st.button(
            "Unlock Simulation Loop",
            width="stretch",
            key="unlock_sim_loop_btn",
            on_click=_queue_native_execution(_on_sim_loop_unlock_and_sync, configuration_fragment_key),
            args=(configuration_fragment_key,),
            disabled=bool(
                st.session_state.get(
                    "simulation_headless_project_active",
                    False,
                )
            ),
        )
    with canvas_col:
        _render_sim_loop_canvas_panel(locked_order, locked_flows, content)


@st.fragment
def render_sim_loop_config(
    content: SimLoopContent,
    *,
    llm_locked: bool,
    provider_locked: bool,
    configuration_fragment_key: str | None = None,
    synchronize=None,
) -> None:
    """Render the synchronized Simulation Loop workspace as one fragment."""

    if synchronize is not None:
        synchronize()
    _consume_sim_loop_full_rerun_request()
    with st.container(key="sim_loop_workspace"):
        _render_sim_loop_config_body(
            content,
            llm_locked=llm_locked,
            provider_locked=provider_locked,
            configuration_fragment_key=configuration_fragment_key,
        )


__all__ = [
    "CONDITIONAL_EXECUTION_COLUMNS",
    "SimLoopAgentContent",
    "SimLoopBlockContent",
    "SimLoopContent",
    "_conditional_execution_flow_ids",
    "_next_conditional_execution_flow_id",
    "_normalize_conditional_execution_rows",
    "_set_sim_loop_tags_programmatically",
    "build_execution_plan_from_tags",
    "build_sim_loop_content",
    "conditional_execution_config_from_rows",
    "conditional_execution_rows_from_config",
    "ensure_sim_loop_config_state",
    "normalize_conditional_execution_config",
    "render_sim_loop_config",
    "reset_sim_loop_configuration_state",
    "reset_sim_loop_transient_state",
]


def execution_issues(content, order, flows):
    issues = []
    if not order or any(tag not in content.execution_options for tag in order):
        issues.append("Choose a nonempty execution order containing available elements.")
    return issues + conditional_flow_issues(content, flows)


def conditional_flow_issues(content, flows):
    issues = []
    generators = {block.block_id for block in content.blocks if block.kind == "generator"}
    for flow in flows:
        stages = flow.get("stages", [])
        error, _ = _validate_sim_loop_flow_draft(stages)
        if error: issues.append(error)
        for stage in stages:
            if stage.get("generator_id"):
                if stage["generator_id"] not in generators:
                    issues.append("A flow references an unavailable Generator.")
            elif not any(stage.get(key) not in (None, "", []) for key in ("layer_id", "agent_type", "agent_ids", "trigger_color")):
                issues.append("Agent conditions require at least one restriction.")
            if stage.get("trigger_color") and stage["trigger_color"] not in content.lifecycle_colors:
                issues.append("A flow references an unavailable lifecycle color.")
    return issues
