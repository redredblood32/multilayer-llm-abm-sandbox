"""Structure authoring state for the Conditional Execution workspace.

A structure is an editing scope. The native Simulation Loop keys
(``sim_loop_ordered_tags``, ``conditional_execution_rows``, the draft stages
and the conditional form fields) always hold the *active* scope, so every
native editor, matcher and validator keeps working unchanged. The other scopes
are stashed in ``sim_structure_design``; switching scope swaps them. A design
without structures is the legacy flat design: Outside is the only scope and
nothing here changes its keys, locks or exports.

Order tokens are plain strings so the native tag editor can show them:

* an element, cluster or Generator ID (the native tag);
* a section token, the peers joined by ``" ∥ "`` (``"S1 ∥ S2"``), Outside only;
* a native non-cycle step, ``"<type>:<step_id>"`` (``"network_snapshot:outside_setup"``,
  ``"abm_push:push_E3"``). Its payload lives in the owner’s ``scope_steps`` table or, for a
  ``push_<tag>`` ID, is derived from that tag's members.

Every function takes the session mapping explicitly; Streamlit callbacks pass
``st.session_state`` and tests pass a dict.
"""
from __future__ import annotations

from copy import deepcopy
import json
import random as _rng
import re
from typing import Any, Iterable, Mapping, MutableMapping, Sequence

from simulation_engine.interface_designs import sim_loop_config as loop
from simulation_engine.interface_designs.sim_loop_config import (
    SimLoopBlockContent,
    SimLoopContent,
    _natural_id_key,
    _normalize_conditional_agent_ids,
    _normalize_conditional_execution_rows,
    _normalize_tags,
    _parsed_flow_stages,
    conditional_execution_config_from_rows,
    conditional_execution_rows_from_config,
    normalize_agent_type,
    normalize_conditional_execution_config,
)

OUTSIDE = "Outside"
DESIGN_KEY = "sim_structure_design"
LOCKED_STRUCTURES_KEY = "locked_structures"
LOCKED_STRUCTURE_EXECUTION_KEY = "locked_structure_execution"
LOCK_NOTE_KEY = "sim_structure_lock_note"
ERROR_KEY = "sim_structure_error"
STAGE_TARGET_KEY = "sim_loop_stage_target"
ORDER_OCCURRENCE_KEY = "preview_execution_order_occurrence"
SCHEMA = "sim_structure_design.v1"
SECTION_JOIN = " ∥ "
DEFAULT_CAPACITY = 2
NETWORK_SNAPSHOT = "network_snapshot"
ABM_PUSH = "abm_push"
NATIVE_STEP_TYPES = ("network_snapshot", "abm_push", "abm_progress", "plugin")
_STEP_TOKEN = re.compile(r"^(network_snapshot|abm_push|abm_progress|plugin):(.+)$")
_CYCLE_STEP = re.compile(r"^(?:agent|cluster|generator)_cycle_\d+_(.+)$")

# Native keys holding the active scope's editing state, with their defaults.
SCOPE_DEFAULTS: dict[str, Any] = {
    "sim_loop_ordered_tags": [],
    "conditional_execution_rows": [],
    "sim_loop_draft_stages": [],
    "sim_loop_agent_layer": None,
    "sim_loop_agent_type": None,
    "sim_loop_agent_ids": [],
    "sim_loop_lifecycle_operator": "any",
    "sim_loop_lifecycle_color": None,
    "sim_loop_generator_picker": None,
    "sim_loop_flows_to_remove": [],
    "sim_loop_tag_picker": None,
    "conditional_execution_add_error": None,
    STAGE_TARGET_KEY: None,
    ORDER_OCCURRENCE_KEY: 0,
}
SCOPE_KEYS = tuple(SCOPE_DEFAULTS)


class StructureEditError(ValueError):
    """A refused structure edit; the message names what blocks it."""


# --- design container --------------------------------------------------------------


def empty_design() -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "active_scope": OUTSIDE,
        "structures": {},
        "sections": [],
        "scope_state": {},
        "scope_steps": {},
        "max_in_flight_llm_calls": DEFAULT_CAPACITY,
        "next_structure": 1,
        "next_section": 1,
        # Authored stage owners: {scope: {flow_id: [{"target", "authored"}, ...]}}.
        "stage_targets": {},
    }


def design(state: Mapping[str, Any]) -> dict[str, Any]:
    """Read-only view; a missing design is the flat Outside-only design."""
    value = state.get(DESIGN_KEY)
    return value if isinstance(value, dict) else empty_design()


def ensure_design(state: MutableMapping[str, Any]) -> dict[str, Any]:
    value = state.get(DESIGN_KEY)
    if not isinstance(value, dict):
        value = empty_design()
        state[DESIGN_KEY] = value
    for key, default in empty_design().items():
        value.setdefault(key, deepcopy(default))
    return value


def has_design(state: Mapping[str, Any]) -> bool:
    """A structure design exists (structures or native non-cycle steps)."""
    return isinstance(state.get(DESIGN_KEY), dict)


def has_structures(state: Mapping[str, Any]) -> bool:
    return bool(design(state).get("structures"))


def structure_ids(state: Mapping[str, Any]) -> list[str]:
    return list(design(state).get("structures", {}))


def scope_ids(state: Mapping[str, Any]) -> list[str]:
    return [OUTSIDE, *structure_ids(state)]


def active_scope(state: Mapping[str, Any]) -> str:
    scope = design(state).get("active_scope", OUTSIDE)
    return scope if scope in scope_ids(state) else OUTSIDE


def capacity(state: Mapping[str, Any]) -> int:
    try:
        value = int(design(state).get("max_in_flight_llm_calls", DEFAULT_CAPACITY))
    except (TypeError, ValueError):
        return DEFAULT_CAPACITY
    return value if value > 0 else DEFAULT_CAPACITY


def sections(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [dict(section) for section in design(state).get("sections", [])]


def section_token(structure_ids_: Sequence[str]) -> str:
    return SECTION_JOIN.join(str(item) for item in structure_ids_)


def section_of(state: Mapping[str, Any], structure_id: str) -> dict[str, Any] | None:
    for section in design(state).get("sections", []):
        if structure_id in section.get("structure_ids", []):
            return section
    return None


def section_for_token(state: Mapping[str, Any], token: str) -> dict[str, Any] | None:
    for section in design(state).get("sections", []):
        if section_token(section.get("structure_ids", [])) == token:
            return section
    return None


def peers_of(state: Mapping[str, Any], structure_id: str) -> list[str]:
    section = section_of(state, structure_id)
    if section is None:
        return []
    return [sid for sid in section.get("structure_ids", []) if sid != structure_id]


# --- scope values and switching --------------------------------------------------------


def _scope_bucket(state: Mapping[str, Any], scope: str) -> dict[str, Any]:
    stored = design(state).get("scope_state", {}).get(scope)
    return stored if isinstance(stored, dict) else {}


def scope_value(state: Mapping[str, Any], scope: str, key: str) -> Any:
    """One native key for any scope: live for the active scope, stashed otherwise."""
    if scope == active_scope(state):
        return state.get(key, deepcopy(SCOPE_DEFAULTS[key]))
    return deepcopy(_scope_bucket(state, scope).get(key, SCOPE_DEFAULTS[key]))


def scope_order(state: Mapping[str, Any], scope: str) -> list[str]:
    return _normalize_tags(scope_value(state, scope, "sim_loop_ordered_tags"))


def scope_rows(state: Mapping[str, Any], scope: str) -> list[dict[str, Any]]:
    return _normalize_conditional_execution_rows(scope_value(state, scope, "conditional_execution_rows"))


def scope_flows(state: Mapping[str, Any], scope: str) -> list[dict[str, Any]]:
    return list(conditional_execution_config_from_rows(scope_rows(state, scope)).get("flows", []))


def scope_draft_stages(state: Mapping[str, Any], scope: str) -> list[dict[str, Any]]:
    return [dict(stage) for stage in scope_value(state, scope, "sim_loop_draft_stages") or [] if isinstance(stage, dict)]


def _set_scope_value(state: MutableMapping[str, Any], scope: str, key: str, value: Any) -> None:
    if scope == active_scope(state):
        if key == "sim_loop_ordered_tags":
            _set_live_order(state, value)
        else:
            state[key] = deepcopy(value)
        return
    bucket = ensure_design(state)["scope_state"].setdefault(scope, {})
    bucket[key] = deepcopy(value)


def _set_live_order(state: MutableMapping[str, Any], order: Sequence[str]) -> None:
    """Mirror of the native programmatic tag update, usable on any mapping."""
    state["sim_loop_ordered_tags"] = _normalize_tags(list(order))
    state["sim_loop_tags_programmatic_update"] = True
    state["sim_loop_tags_version"] = int(state.get("sim_loop_tags_version", 0) or 0) + 1


def set_scope_order(state: MutableMapping[str, Any], scope: str, order: Sequence[str]) -> None:
    _set_scope_value(state, scope, "sim_loop_ordered_tags", list(order))


def set_scope_rows(state: MutableMapping[str, Any], scope: str, rows: Sequence[Mapping[str, Any]]) -> None:
    _set_scope_value(state, scope, "conditional_execution_rows", _normalize_conditional_execution_rows(list(rows)))


def switch_scope(state: MutableMapping[str, Any], target: str) -> bool:
    """Stash the active scope's native keys and load ``target``'s.

    Returns False (no change) for the current or an unknown scope. Order
    occurrence, unfinished stages, form values and saved flows all travel
    with their scope; zoom and canvas selection are presentation state and
    do not.
    """
    if target not in scope_ids(state):
        return False
    current = active_scope(state)
    if target == current:
        return False
    data = ensure_design(state)
    buckets = data.setdefault("scope_state", {})
    buckets[current] = {key: deepcopy(state.get(key, SCOPE_DEFAULTS[key])) for key in SCOPE_KEYS}
    incoming = buckets.pop(target, {})
    for key in SCOPE_KEYS:
        value = deepcopy(incoming.get(key, SCOPE_DEFAULTS[key]))
        if key == "sim_loop_ordered_tags":
            _set_live_order(state, value)
        else:
            state[key] = value
    data["active_scope"] = target
    return True


def edit_context(state: Mapping[str, Any], occurrence: Any = None) -> tuple[Any, ...]:
    """Identity a queued edit carries: project, run, scope and occurrence."""
    return (
        state.get("active_simulation_project_id"),
        state.get("active_run_id"),
        active_scope(state),
        occurrence,
    )


def context_is_current(state: Mapping[str, Any], captured: Sequence[Any]) -> bool:
    """True while the edit's project, run and scope are still the ones on screen.

    The occurrence is checked by the edit itself against the order it saw.
    """
    return tuple(captured[:3]) == edit_context(state)[:3]


def scoped(state_getter, fn, *, occurrence: Any = None):
    """Bind ``fn`` to the current editing context; a stale call does nothing."""
    captured = edit_context(state_getter(), occurrence)

    def call(*args, **kwargs):
        if not context_is_current(state_getter(), captured):
            return None
        return fn(*args, **kwargs)

    call.__name__ = getattr(fn, "__name__", "scoped")
    call.__wrapped__ = fn
    call.edit_context = captured
    return call


# --- ownership ------------------------------------------------------------------------


def owner_map(state: Mapping[str, Any]) -> dict[str, str]:
    owners: dict[str, str] = {}
    for sid, definition in design(state).get("structures", {}).items():
        for element_id in definition.get("element_ids", []):
            owners[str(element_id)] = sid
    return owners


def owner_of(state: Mapping[str, Any], element_id: Any) -> str:
    return owner_map(state).get(str(element_id), OUTSIDE)


def members(state: Mapping[str, Any], structure_id: str) -> list[str]:
    definition = design(state).get("structures", {}).get(structure_id, {})
    return [str(item) for item in definition.get("element_ids", [])]


def initial_active(state: Mapping[str, Any], structure_id: str) -> bool:
    definition = design(state).get("structures", {}).get(structure_id, {})
    return bool(definition.get("initial_active", True))


def element_ids(content: SimLoopContent) -> list[str]:
    ids = [agent.agent_id for agent in content.agents]
    ids += [block.block_id for block in content.blocks if block.kind == "generator"]
    return ids


def block_members(content: SimLoopContent, tag: str) -> list[str]:
    block = loop._content_block_map(content).get(tag)
    if block is None:
        return []
    if block.kind == "generator":
        return [block.block_id]
    return [str(item) for item in block.member_agent_ids]


def tag_owner(state: Mapping[str, Any], content: SimLoopContent, tag: str) -> str | None:
    """Owner of every member of ``tag``; None when members are split or unknown."""
    owners = {owner_of(state, member) for member in block_members(content, tag)}
    return owners.pop() if len(owners) == 1 else None


def scope_tags(state: Mapping[str, Any], content: SimLoopContent, scope: str) -> list[str]:
    return [block.block_id for block in content.blocks if tag_owner(state, content, block.block_id) == scope]


# --- tokens ---------------------------------------------------------------------------


def push_token(tag: str) -> str:
    return f"{ABM_PUSH}:push_{tag}"


def parse_token(state: Mapping[str, Any], content: SimLoopContent, token: str, scope: str | None = None) -> tuple[str, Any]:
    """Classify an order token: tag, section, step or unknown."""
    token = str(token)
    if token in loop._content_block_map(content):
        return "tag", token
    section = section_for_token(state, token)
    if section is not None:
        return "section", section
    step = native_step(state, content, token, scope)
    if step is not None:
        return "step", step
    return "unknown", token


def native_step(state: Mapping[str, Any], content: SimLoopContent, token: str, scope: str | None = None) -> dict[str, Any] | None:
    match = _STEP_TOKEN.match(str(token))
    if not match:
        return None
    step_type, step_id = match.groups()
    data = design(state)
    stored = data.get("scope_steps", {}).get(scope or active_scope(state), {}).get(str(token))
    if stored is None:  # Original editable artifacts used one shared step table.
        stored = data.get("native_steps", {}).get(step_id)
    if isinstance(stored, dict) and stored.get("type") == step_type:
        return deepcopy(stored)
    if step_type == NETWORK_SNAPSHOT:
        return {"step_id": step_id, "type": NETWORK_SNAPSHOT}
    if step_type == ABM_PUSH and step_id.startswith("push_"):
        targets = block_members(content, step_id[len("push_"):])
        if targets:
            return {"step_id": step_id, "type": ABM_PUSH, "element_ids": targets}
    return None


def token_label(state: Mapping[str, Any], content: SimLoopContent, token: str, scope: str | None = None) -> str:
    kind, value = parse_token(state, content, token, scope)
    if kind == "step":
        if value["type"] == ABM_PUSH:
            return f"Snapshot push · {', '.join(map(str, value.get('element_ids', [])))}"
        return f"{value['type'].replace('_', ' ').capitalize()} · {value['step_id']}"
    return str(token)


def picker_options(state: Mapping[str, Any], content: SimLoopContent, scope: str) -> list[str]:
    """Tokens the scope's tag picker and typed entry accept."""
    own = scope_tags(state, content, scope)
    options = list(own)
    if scope == OUTSIDE:
        options += [section_token(section["structure_ids"]) for section in sections(state)]
        options.append(f"{NETWORK_SNAPSHOT}:snapshot")
    else:
        # A new local member is assigned and scheduled in one edit.
        options += [tag for tag in scope_tags(state, content, OUTSIDE) if tag not in options]
    options += [push_token(tag) for tag in own]
    # Restored native steps and sections stay valid even when not offered.
    for token in scope_order(state, scope):
        if token not in options and parse_token(state, content, token, scope)[0] in ("step", "section"):
            options.append(token)
    return list(dict.fromkeys(options))


def scope_content(state: Mapping[str, Any], content: SimLoopContent, scope: str) -> SimLoopContent:
    """Native content restricted to one owner, with that scope's picker options.

    The native editors derive their layer, type, Agent, Generator and tag
    choices from this content, so scope filtering happens before display.
    """
    owned = {member for member, owner in _element_owners(state, content).items() if owner == scope}
    agents = tuple(agent for agent in content.agents if agent.agent_id in owned)
    blocks = tuple(
        block for block in content.blocks
        if tag_owner(state, content, block.block_id) == scope
    )
    return SimLoopContent(
        blocks=blocks,
        agents=agents,
        lifecycle_colors=content.lifecycle_colors,
        execution_options=tuple(picker_options(state, content, scope)),
    )


def _element_owners(state: Mapping[str, Any], content: SimLoopContent) -> dict[str, str]:
    owners = owner_map(state)
    return {element_id: owners.get(element_id, OUTSIDE) for element_id in element_ids(content)}


# --- structure creation and deletion ------------------------------------------------------


def _new_structure_id(data: dict[str, Any]) -> str:
    index = int(data.get("next_structure", 1))
    existing = set(data.get("structures", {}))
    while f"S{index}" in existing:
        index += 1
    data["next_structure"] = index + 1
    return f"S{index}"


def _rename_section_tokens(state: MutableMapping[str, Any], old: str, new: str | None) -> None:
    order = scope_order(state, OUTSIDE)
    if new is None:
        updated = [token for token in order if token != old]
    else:
        updated = [new if token == old else token for token in order]
    if updated != order:
        set_scope_order(state, OUTSIDE, updated)


def outer_boundaries(state: Mapping[str, Any], content: SimLoopContent) -> list[tuple[int, str]]:
    """Insertion choices for New structure: (-1, start) then after each occurrence."""
    order = scope_order(state, OUTSIDE)
    choices = [(-1, "Start of order")]
    choices += [(index, f"After {index + 1} · {token_label(state, content, token, OUTSIDE)}") for index, token in enumerate(order)]
    return choices


def create_structure(state: MutableMapping[str, Any], insert_after: int) -> str:
    """Insert a new section after Outside position ``insert_after`` (-1 = start)."""
    data = ensure_design(state)
    order = scope_order(state, OUTSIDE)
    if not -1 <= int(insert_after) < len(order):
        raise StructureEditError("Choose an insertion point in the Outside order.")
    sid = _new_structure_id(data)
    data["structures"][sid] = {"name": sid, "initial_active": True, "element_ids": []}
    section_id = f"section_{int(data.get('next_section', 1))}"
    data["next_section"] = int(data.get("next_section", 1)) + 1
    data["sections"].append({"section_id": section_id, "structure_ids": [sid]})
    order.insert(int(insert_after) + 1, section_token([sid]))
    set_scope_order(state, OUTSIDE, order)
    switch_scope(state, sid)
    return sid


def add_peer(state: MutableMapping[str, Any], section_id: str) -> str:
    data = ensure_design(state)
    section = next((item for item in data["sections"] if item["section_id"] == section_id), None)
    if section is None:
        raise StructureEditError("Select a structure or a section in the Outside order first.")
    old = section_token(section["structure_ids"])
    sid = _new_structure_id(data)
    data["structures"][sid] = {"name": sid, "initial_active": True, "element_ids": []}
    section["structure_ids"].append(sid)
    _rename_section_tokens(state, old, section_token(section["structure_ids"]))
    switch_scope(state, sid)
    return sid


def target_section_id(state: Mapping[str, Any], content: SimLoopContent) -> str | None:
    """Section that Add parallel structure extends from the current editing context."""
    scope = active_scope(state)
    if scope != OUTSIDE:
        section = section_of(state, scope)
        return section["section_id"] if section else None
    order = scope_order(state, OUTSIDE)
    try:
        index = int(state.get(ORDER_OCCURRENCE_KEY, 0) or 0)
    except (TypeError, ValueError):
        return None
    if 0 <= index < len(order):
        section = section_for_token(state, order[index])
        return section["section_id"] if section else None
    return None


def delete_preview(state: Mapping[str, Any], structure_id: str) -> dict[str, Any]:
    section = section_of(state, structure_id)
    peers = peers_of(state, structure_id)
    token = section_token(section["structure_ids"]) if section else ""
    outside_positions = [index + 1 for index, item in enumerate(scope_order(state, OUTSIDE)) if item == token]
    return {
        "structure_id": structure_id,
        "occurrences": scope_order(state, structure_id),
        "flows": [flow["flow_id"] for flow in scope_flows(state, structure_id)],
        "draft_stages": len(scope_draft_stages(state, structure_id)),
        "members": members(state, structure_id),
        "section": token,
        "section_positions": outside_positions,
        "section_removed": not peers,
        "remaining_section": section_token(peers) if peers else None,
    }


def delete_structure(
    state: MutableMapping[str, Any], structure_id: str, content: SimLoopContent | None = None,
) -> None:
    """Remove a structure; its members return to Outside unscheduled.

    With ``content`` the remaining stages are recompiled for their authored
    owners, and a stage left without candidates refuses the deletion.
    """
    if content is not None:
        guarded_membership_edit(state, content, lambda: _delete_structure(state, structure_id))
        return
    _delete_structure(state, structure_id)


def _delete_structure(state: MutableMapping[str, Any], structure_id: str) -> None:
    data = ensure_design(state)
    if structure_id not in data["structures"]:
        raise StructureEditError(f"Structure {structure_id} no longer exists.")
    if active_scope(state) == structure_id:
        switch_scope(state, OUTSIDE)
    section = section_of(state, structure_id)
    if section is not None:
        old = section_token(section["structure_ids"])
        section["structure_ids"] = [sid for sid in section["structure_ids"] if sid != structure_id]
        if section["structure_ids"]:
            _rename_section_tokens(state, old, section_token(section["structure_ids"]))
        else:
            data["sections"] = [item for item in data["sections"] if item is not section]
            _rename_section_tokens(state, old, None)
    data["structures"].pop(structure_id, None)
    data["scope_state"].pop(structure_id, None)
    data.get("scope_steps", {}).pop(structure_id, None)
    if not data["structures"] and not any(
        _STEP_TOKEN.match(token) for token in scope_order(state, OUTSIDE)
    ):
        # The last structure is gone: the design is flat again.
        state.pop(DESIGN_KEY, None)


def set_initial_active(state: MutableMapping[str, Any], structure_id: str, value: bool) -> None:
    data = ensure_design(state)
    if structure_id in data["structures"]:
        data["structures"][structure_id]["initial_active"] = bool(value)


def set_capacity(state: MutableMapping[str, Any], value: Any) -> None:
    if isinstance(value, bool):
        raise StructureEditError("Max concurrent LLM calls must be a positive whole number.")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise StructureEditError("Max concurrent LLM calls must be a positive whole number.") from exc
    if number != value and not (isinstance(value, float) and value.is_integer()):
        raise StructureEditError("Max concurrent LLM calls must be a positive whole number.")
    if number < 1:
        raise StructureEditError("Max concurrent LLM calls must be at least 1.")
    ensure_design(state)["max_in_flight_llm_calls"] = number


# --- membership transfers -----------------------------------------------------------------


def _flow_explicit_targets(flow: Mapping[str, Any]) -> list[tuple[int, str]]:
    targets: list[tuple[int, str]] = []
    for stage_index, stage in enumerate(flow.get("stages", []) or []):
        if not isinstance(stage, Mapping):
            continue
        if str(stage.get("generator_id") or "").strip():
            targets.append((stage_index, str(stage["generator_id"]).strip()))
        for agent_id in _normalize_conditional_agent_ids(stage.get("agent_ids")):
            targets.append((stage_index, agent_id))
    return targets


def _flow_name(scope: str, flow: Mapping[str, Any]) -> str:
    return f"{scope} {loop._flow_label(dict(flow))}"


def _scope_token_members(state, content, scope, token) -> list[str]:
    kind, value = parse_token(state, content, token, scope)
    if kind == "tag":
        return block_members(content, value)
    if kind == "step":
        return [str(item) for item in value.get("element_ids", []) or []]
    return []


def transfer_blockers(
    state: Mapping[str, Any], content: SimLoopContent, tag: str, target: str,
) -> list[str]:
    """Every reason moving ``tag``'s members to ``target`` would break the design."""
    moving = block_members(content, tag)
    if not moving:
        return [f"{tag} is not an available Agent, cluster or Generator."]
    if target not in scope_ids(state):
        return [f"Structure {target} no longer exists."]
    reasons: list[str] = []
    moving_set = set(moving)
    sources = {owner_of(state, member) for member in moving}
    for member in moving:
        owner = owner_of(state, member)
        # Returning to Outside is always a direct move (release checks the source).
        if target != OUTSIDE and owner not in (OUTSIDE, target):
            reasons.append(f"{member} is owned by {owner}; return it to Outside first.")
    # A cluster transfers whole: a member shared with another block blocks it.
    for block in content.blocks:
        if block.block_id == tag or block.kind == "generator":
            continue
        shared = moving_set & set(block.member_agent_ids)
        if shared and not set(block.member_agent_ids) <= moving_set:
            reasons.append(
                f"{', '.join(sorted(shared, key=_natural_id_key))} also belongs to cluster "
                f"{block.block_id}; move {block.block_id} as one unit."
            )
    for source in sources - {target}:
        for position, token in enumerate(scope_order(state, source)):
            hit = moving_set & set(_scope_token_members(state, content, source, token))
            if hit:
                reasons.append(
                    f"{', '.join(sorted(hit, key=_natural_id_key))} is scheduled in {source} at "
                    f"position {position + 1}; remove that occurrence first."
                )
    for scope in scope_ids(state):
        for flow in scope_flows(state, scope):
            # Agent IDs a target compile added are not the author's selection.
            for stage_index, element_id in _flow_explicit_targets(_authored_flow(state, content, scope, flow)):
                if element_id not in moving_set:
                    continue
                if scope == target:
                    continue
                if scope == OUTSIDE or scope in sources or target != OUTSIDE:
                    reasons.append(
                        f"{_flow_name(scope, flow)} stage {stage_index + 1} targets {element_id}; "
                        f"it would no longer be reachable from {scope}."
                    )
    if target != OUTSIDE:
        agent_types = {
            agent.agent_id: normalize_agent_type(agent.agent_type)
            for agent in content.agents
        }
        moving_types = {agent_types.get(member) for member in moving if agent_types.get(member)}
        for peer in peers_of(state, target):
            peer_types = {agent_types.get(member) for member in members(state, peer) if agent_types.get(member)}
            clash = {value.casefold() for value in moving_types} & {value.casefold() for value in peer_types}
            for agent_type in sorted(clash):
                reasons.append(
                    f"Agent type {agent_type} is already used by peer {peer}; peers in one "
                    "section need disjoint Agent types."
                )
            for flow in scope_flows(state, peer):
                for stage_index, stage in enumerate(flow.get("stages", []) or []):
                    selected = normalize_agent_type(stage.get("agent_type"))
                    if selected and selected.casefold() in {value.casefold() for value in moving_types}:
                        reasons.append(
                            f"{_flow_name(peer, flow)} stage {stage_index + 1} selects Agent type "
                            f"{selected}, which {target} would own as a peer."
                        )
    return list(dict.fromkeys(reasons))


def assign_member(state: MutableMapping[str, Any], content: SimLoopContent, structure_id: str, tag: str) -> list[str]:
    """Transfer every member of ``tag`` into ``structure_id`` atomically."""
    return guarded_membership_edit(state, content, lambda: _assign_member(state, content, structure_id, tag))


def _assign_member(state: MutableMapping[str, Any], content: SimLoopContent, structure_id: str, tag: str) -> list[str]:
    blockers = transfer_blockers(state, content, tag, structure_id)
    if blockers:
        raise StructureEditError(blockers[0] if len(blockers) == 1 else "; ".join(blockers))
    data = ensure_design(state)
    current = data["structures"][structure_id]["element_ids"]
    for member in block_members(content, tag):
        if str(member) not in {str(item) for item in current}:
            current.append(member)
    return block_members(content, tag)


def release_member(state: MutableMapping[str, Any], content: SimLoopContent, structure_id: str, tag: str) -> None:
    """Return ``tag``'s members from ``structure_id`` to Outside."""
    guarded_membership_edit(state, content, lambda: _release_member(state, content, structure_id, tag))


def _release_member(state: MutableMapping[str, Any], content: SimLoopContent, structure_id: str, tag: str) -> None:
    moving = block_members(content, tag)
    if any(owner_of(state, member) != structure_id for member in moving):
        raise StructureEditError(f"{tag} is not owned by {structure_id}.")
    blockers = transfer_blockers(state, content, tag, OUTSIDE)
    if blockers:
        raise StructureEditError("; ".join(blockers))
    data = ensure_design(state)
    data["structures"][structure_id]["element_ids"] = [
        member for member in data["structures"][structure_id]["element_ids"] if str(member) not in set(moving)
    ]


def member_tags(state: Mapping[str, Any], content: SimLoopContent, structure_id: str) -> list[str]:
    """Owned blocks in content order (cluster before its members' agent IDs)."""
    return scope_tags(state, content, structure_id)


# --- order edits ------------------------------------------------------------------------


def append_token(state: MutableMapping[str, Any], content: SimLoopContent, scope: str, token: str) -> None:
    """The one path for the tag picker and typed entry."""
    token = str(token).strip()
    if not token:
        return
    kind, value = parse_token(state, content, token, scope)
    if kind == "unknown":
        raise StructureEditError(f"{token} is not available in {scope}.")
    if kind == "section" and scope != OUTSIDE:
        raise StructureEditError("Sections belong to the Outside order.")
    if kind == "tag":
        owner = tag_owner(state, content, token)
        if owner != scope:
            if scope == OUTSIDE or owner != OUTSIDE:
                raise StructureEditError(
                    f"{token} is owned by {owner or 'several scopes'}; schedule it there."
                )
            assign_member(state, content, scope, token)
    if kind == "step":
        _validate_native_step(state, scope, value)
        ensure_design(state).setdefault("scope_steps", {}).setdefault(scope, {})[token] = deepcopy(value)
    set_scope_order(state, scope, [*scope_order(state, scope), token])


def _validate_native_step(state, scope, value):
    if scope != OUTSIDE and value["type"] != ABM_PUSH:
        raise StructureEditError("Structures support element cycles and snapshot pushes only.")
    foreign = [element_id for element_id in value.get("element_ids", []) or []
               if owner_of(state, element_id) != scope]
    if foreign:
        raise StructureEditError(
            f"Snapshot push {value['step_id']} targets {', '.join(map(str, foreign))}, "
            f"which {scope} does not own."
        )


def clear_scope_order(state: MutableMapping[str, Any], content: SimLoopContent, scope: str) -> None:
    """Remove regular occurrences; section tokens, members and flows remain."""
    kept = [token for token in scope_order(state, scope) if parse_token(state, content, token)[0] == "section"]
    set_scope_order(state, scope, kept)


def edit_occurrence(
    state: MutableMapping[str, Any], content: SimLoopContent, scope: str,
    expected_order: Sequence[str], index: int, delta: int | None,
) -> bool:
    """Move (delta ±1) or remove (None) the occurrence at ``index``.

    The caller passes the order it rendered; a stale or out-of-range edit is
    ignored. Section tokens move as one unit and are never removed here.
    """
    current = scope_order(state, scope)
    if current != list(expected_order) or not 0 <= index < len(current):
        return False
    if delta is None:
        if parse_token(state, content, current[index])[0] == "section":
            raise StructureEditError("Delete a section with Delete structure.")
        current.pop(index)
    elif 0 <= index + delta < len(current):
        current[index], current[index + delta] = current[index + delta], current[index]
        state[ORDER_OCCURRENCE_KEY] = index + delta if scope == active_scope(state) else state.get(ORDER_OCCURRENCE_KEY)
    else:
        return False
    set_scope_order(state, scope, current)
    return True


def reconcile_typed_order(
    state: MutableMapping[str, Any], content: SimLoopContent, scope: str, incoming: Sequence[str],
) -> list[str]:
    """Apply a typed-entry change through the same checks as the picker.

    Added tokens go through :func:`append_token` semantics (including the
    one-edit transfer of a new local member); removing the last occurrence of
    a section is refused. A refused change restores the canonical order and
    records an actionable error.
    """
    canonical = scope_order(state, scope)
    incoming = _normalize_tags(list(incoming))
    if incoming == canonical:
        return canonical
    from collections import Counter

    before, after = Counter(canonical), Counter(incoming)
    added = list((after - before).elements())
    removed = list((before - after).elements())
    try:
        for token in removed:
            if parse_token(state, content, token)[0] == "section" and after[token] == 0:
                raise StructureEditError("Delete a section with Delete structure.")
        snapshot = _edit_snapshot(state)
        try:
            for token in added:
                kind, value = parse_token(state, content, token, scope)
                if kind == "step":
                    _validate_native_step(state, scope, value)
                    ensure_design(state).setdefault("scope_steps", {}).setdefault(scope, {})[token] = deepcopy(value)
                if kind == "unknown":
                    raise StructureEditError(f"{token} is not available in {scope}.")
                if kind == "section" and scope != OUTSIDE:
                    raise StructureEditError("Sections belong to the Outside order.")
                if kind == "tag" and tag_owner(state, content, token) != scope:
                    if scope == OUTSIDE or tag_owner(state, content, token) != OUTSIDE:
                        raise StructureEditError(
                            f"{token} is owned by {tag_owner(state, content, token) or 'several scopes'}; "
                            "schedule it there."
                        )
                    assign_member(state, content, scope, token)
        except StructureEditError:
            _restore_snapshot(state, snapshot)
            raise
    except StructureEditError as exc:
        state[ERROR_KEY] = str(exc)
        set_scope_order(state, scope, canonical)
        return canonical
    if scope == active_scope(state):
        # Typed edits keep the mounted tag editor (no remount, focus kept).
        state["sim_loop_ordered_tags"] = incoming
    else:
        set_scope_order(state, scope, incoming)
    state.pop(ERROR_KEY, None)
    return incoming


# --- conditional stage targets ----------------------------------------------------------------


def stage_target_options(state: Mapping[str, Any], scope: str, draft_count: int) -> list[str]:
    """First local stage starts in the structure; later stages may reach Outside."""
    if scope == OUTSIDE or draft_count == 0:
        return [scope]
    return [scope, OUTSIDE]


def current_stage_target(state: Mapping[str, Any], scope: str) -> str:
    options = stage_target_options(state, scope, len(scope_draft_stages(state, scope)))
    chosen = state.get(STAGE_TARGET_KEY) if scope == active_scope(state) else None
    return chosen if chosen in options else options[0]


def _agent_condition_candidates(content: SimLoopContent, stage: Mapping[str, Any], allowed: set[str]) -> list[str]:
    parsed = _parsed_flow_stages({"stages": [dict(stage)]})
    if not parsed or parsed[0].get("kind") != "agent":
        return []
    return [
        agent.agent_id for agent in content.agents
        if agent.agent_id in allowed and loop._agent_matches_condition(agent.agent_id, parsed[0], content)
    ]


def compile_stage_target(
    state: Mapping[str, Any], content: SimLoopContent, scope: str, target: str,
    stage: Mapping[str, Any],
) -> dict[str, Any]:
    """Express the chosen target with runtime predicates and typed IDs.

    The runtime resolves a selector over every element and keeps the visit's
    own members and Outside elements. When that set differs from the chosen
    target's candidates, the stage carries the target's explicit Agent IDs.
    An empty candidate set is refused rather than exported as a wider stage.
    """
    compiled = {key: deepcopy(value) for key, value in stage.items() if key != "target_scope"}
    if target not in ({scope, OUTSIDE} if scope != OUTSIDE else {OUTSIDE}):
        raise StructureEditError(f"{target} is not a permitted stage target for {scope}.")
    owners = _element_owners(state, content)
    if str(compiled.get("generator_id", "")).strip():
        generator_id = str(compiled["generator_id"]).strip()
        if generator_id not in owners or owners[generator_id] != target:
            raise StructureEditError(f"Generator {generator_id} is not in {target}.")
        return compiled
    reachable = {element for element, owner in owners.items() if owner in {scope, OUTSIDE}}
    in_target = {element for element, owner in owners.items() if owner == target}
    for agent_id in _normalize_conditional_agent_ids(compiled.get("agent_ids")):
        if agent_id not in in_target:
            raise StructureEditError(f"Agent {agent_id} is not in {target}.")
    candidates = _agent_condition_candidates(content, compiled, in_target)
    if not candidates:
        raise StructureEditError(f"No Agents in {target} satisfy this condition.")
    if scope != OUTSIDE:
        agent_type = normalize_agent_type(compiled.get("agent_type"))
        for peer in peers_of(state, scope):
            peer_types = {
                (agent.agent_type or "").casefold() for agent in content.agents
                if owners.get(agent.agent_id) == peer and agent.agent_type
            }
            if agent_type and agent_type.casefold() in peer_types:
                raise StructureEditError(
                    f"Agent type {agent_type} belongs to peer {peer}; choose specific Agents in {target}."
                )
    wider = _agent_condition_candidates(content, compiled, reachable)
    if sorted(wider) != sorted(candidates) and not compiled.get("agent_ids"):
        compiled["agent_ids"] = sorted(candidates, key=_natural_id_key)
    return compiled


def stage_owner_label(state: Mapping[str, Any], content: SimLoopContent, scope: str, stage: Mapping[str, Any]) -> str:
    """Owner shown beside a saved or draft stage (``Outside``, ``S2`` or a mix)."""
    owners = _element_owners(state, content)
    explicit = [element for _, element in _flow_explicit_targets({"stages": [dict(stage)]})]
    if explicit:
        found = sorted({owners.get(element, OUTSIDE) for element in explicit})
    else:
        reachable = {element for element, owner in owners.items() if owner in {scope, OUTSIDE}}
        found = sorted({owners[element] for element in _agent_condition_candidates(content, stage, reachable)})
    if not found:
        return scope
    return " + ".join(found)


# --- authored stage owners ---------------------------------------------------------------------
#
# A stage's target owner (its structure or Outside) is part of what the author
# chose. The runtime has no owner field, so a stage is exported as predicates
# plus, where needed, typed Agent IDs (``compile_stage_target``). The design
# keeps the authored predicate and owner per stage, and every membership edit
# recompiles each stage from them, so moving an Agent never widens or narrows
# a stage beyond its owner. Stages saved before owners were recorded are
# inferred: one owner among the current candidates is that owner; candidates
# already spanning owners stay exactly as saved and block edits that would
# move any of them to another owner.

STAGE_TARGETS_KEY = "stage_targets"
_STAGE_META_KEYS = ("flow_id", "stage_index", "target_scope", "authored_stage")


def _stage_payload(stage: Mapping[str, Any]) -> dict[str, Any]:
    return {key: deepcopy(value) for key, value in stage.items() if key not in _STAGE_META_KEYS}


def _is_explicit(stage: Mapping[str, Any]) -> bool:
    return bool(
        str(stage.get("generator_id") or "").strip()
        or _normalize_conditional_agent_ids(stage.get("agent_ids"))
    )


def _flow_rows(state: Mapping[str, Any], scope: str) -> dict[str, list[dict[str, Any]]]:
    flows: dict[str, list[dict[str, Any]]] = {}
    for row in scope_rows(state, scope):
        flows.setdefault(str(row.get("flow_id", "")).strip(), []).append(row)
    for rows in flows.values():
        rows.sort(key=lambda row: int(row.get("stage_index", 0)))
    return flows


def _candidate_owners(
    state: Mapping[str, Any], content: SimLoopContent, scope: str, stage: Mapping[str, Any],
) -> dict[str, str]:
    """Agents a stage selects in a ``scope`` visit, with their owners."""
    owners = _element_owners(state, content)
    reachable = {element for element, owner in owners.items() if owner in {scope, OUTSIDE}}
    return {
        agent_id: owners.get(agent_id, OUTSIDE)
        for agent_id in _agent_condition_candidates(content, _stage_payload(stage), reachable)
    }


def _infer_entry(
    state: Mapping[str, Any], content: SimLoopContent, scope: str, row: Mapping[str, Any], index: int,
) -> dict[str, Any]:
    payload = _stage_payload(row)
    if _is_explicit(payload):
        return {"target": None, "authored": payload}
    if scope == OUTSIDE or index == 0:
        # Outside reaches only Outside; a structure flow starts in its structure.
        return {"target": scope, "authored": payload}
    found = set(_candidate_owners(state, content, scope, payload).values())
    return {"target": found.pop() if len(found) == 1 else None, "authored": payload}


def _valid_entry(entry: Any, row: Mapping[str, Any]) -> bool:
    if not isinstance(entry, Mapping) or not isinstance(entry.get("authored"), Mapping):
        return False
    authored = entry["authored"]
    return bool(str(authored.get("generator_id") or "").strip()) == bool(str(row.get("generator_id") or "").strip())


def _flow_entries(
    state: Mapping[str, Any], content: SimLoopContent, scope: str, flow_id: str,
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    stored = design(state).get(STAGE_TARGETS_KEY, {}).get(scope, {}).get(flow_id)
    if isinstance(stored, list) and len(stored) == len(rows) and all(
        _valid_entry(entry, row) for entry, row in zip(stored, rows)
    ):
        return [
            {"target": entry.get("target"), "authored": _stage_payload(entry["authored"])}
            for entry in stored
        ]
    return [_infer_entry(state, content, scope, row, index) for index, row in enumerate(rows)]


def _authored_flow(
    state: Mapping[str, Any], content: SimLoopContent, scope: str, flow: Mapping[str, Any],
) -> dict[str, Any]:
    flow_id = str(flow.get("flow_id", "")).strip()
    rows = _flow_rows(state, scope).get(flow_id, [])
    if not rows:
        return dict(flow)
    entries = _flow_entries(state, content, scope, flow_id, rows)
    return {**dict(flow), "stages": [entry["authored"] for entry in entries]}


def stage_targets(state: Mapping[str, Any], content: SimLoopContent) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Every scope's flows with their authored owner entries (inferred where unrecorded)."""
    return {
        scope: {
            flow_id: _flow_entries(state, content, scope, flow_id, rows)
            for flow_id, rows in _flow_rows(state, scope).items()
        }
        for scope in scope_ids(state)
    }


def _owners_text(owner_map_: Mapping[str, str]) -> str:
    return " + ".join(sorted(set(owner_map_.values()))) or "no Agents"


def _recompile_stage_targets(
    state: MutableMapping[str, Any], content: SimLoopContent,
    entries: Mapping[str, Mapping[str, list[dict[str, Any]]]],
    before: Mapping[tuple[str, str, int], dict[str, str]],
) -> None:
    """Rewrite each stage from its authored predicate and owner; raise on the first that fails."""
    recorded: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for scope in scope_ids(state):
        flows = _flow_rows(state, scope)
        scope_entries = entries.get(scope, {})
        rewritten: list[dict[str, Any]] = []
        for flow_id, rows in flows.items():
            flow_entries = scope_entries.get(flow_id) or _flow_entries(state, content, scope, flow_id, rows)
            name = _flow_name(scope, {"flow_id": flow_id})
            for index, (row, entry) in enumerate(zip(rows, flow_entries)):
                authored = entry["authored"]
                _check_stage_owner(state, scope, index, authored, entry.get("target"), name)
                if _is_explicit(authored):
                    rewritten.append(row)
                    continue
                if entry["target"] is None:
                    now = _candidate_owners(state, content, scope, authored)
                    if now != before.get((scope, flow_id, index), now):
                        raise StructureEditError(
                            f"{name} stage {index + 1} has no recorded target and selects Agents in "
                            f"{_owners_text(before[(scope, flow_id, index)])}; this change would move them "
                            f"to {_owners_text(now)}. Remove the flow and add it again with a stage "
                            "target first. The change was not applied."
                        )
                    rewritten.append(row)
                    continue
                try:
                    compiled = compile_stage_target(state, content, scope, entry["target"], authored)
                except StructureEditError as exc:
                    raise StructureEditError(
                        f"{name} stage {index + 1} targets {entry['target']}: {exc} The change was not applied."
                    ) from exc
                rewritten.append({"flow_id": flow_id, "stage_index": row.get("stage_index", index), **compiled})
            recorded.setdefault(scope, {})[flow_id] = deepcopy(flow_entries)
        rewritten = _normalize_conditional_execution_rows(rewritten)
        if rewritten != scope_rows(state, scope):
            set_scope_rows(state, scope, rewritten)
    ensure_design(state)[STAGE_TARGETS_KEY] = recorded


def _edit_snapshot(state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "design": deepcopy(state.get(DESIGN_KEY)),
        "native": {key: deepcopy(state.get(key, SCOPE_DEFAULTS[key])) for key in SCOPE_KEYS},
    }


def _restore_snapshot(state: MutableMapping[str, Any], snapshot: Mapping[str, Any]) -> None:
    if snapshot["design"] is None:
        state.pop(DESIGN_KEY, None)
    else:
        state[DESIGN_KEY] = deepcopy(snapshot["design"])
    for key, value in snapshot["native"].items():
        if key == "sim_loop_ordered_tags":
            if _normalize_tags(state.get(key)) != _normalize_tags(value):
                _set_live_order(state, value)
        else:
            state[key] = deepcopy(value)


def guarded_membership_edit(state: MutableMapping[str, Any], content: SimLoopContent, mutate) -> Any:
    """Apply a membership edit, then recompile stage targets; all or nothing."""
    if not has_design(state):
        return mutate()
    snapshot = _edit_snapshot(state)
    entries = stage_targets(state, content)
    before = {
        (scope, flow_id, index): _candidate_owners(state, content, scope, entry["authored"])
        for scope, flows in entries.items()
        for flow_id, flow_entries in flows.items()
        for index, entry in enumerate(flow_entries)
        if entry["target"] is None and not _is_explicit(entry["authored"])
    }
    try:
        result = mutate()
        if has_design(state):
            _recompile_stage_targets(state, content, entries, before)
        return result
    except Exception:
        _restore_snapshot(state, snapshot)
        raise


def refresh_stage_targets(state: MutableMapping[str, Any], content: SimLoopContent) -> None:
    """Recompile every stage for the current members (used at lock)."""
    guarded_membership_edit(state, content, lambda: None)


def _check_stage_owner(state, scope, index, stage, target, name):
    explicit = [element for _, element in _flow_explicit_targets({"stages": [stage]})]
    expected = scope if index == 0 else target
    if index == 0 and target is not None and target != scope:
        raise StructureEditError(f"{name} stage 1 must start in {scope}.")
    if expected is not None:
        for element in explicit:
            if owner_of(state, element) != expected:
                raise StructureEditError(
                    f"{name} stage {index + 1} targets {element} in {expected}; "
                    f"its owner would be {owner_of(state, element)}."
                )


def compile_draft_flow(
    state: Mapping[str, Any], content: SimLoopContent, scope: str, drafts: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any] | None]]:
    """Draft stages recompiled from their authored form and target, with owner entries."""
    stages: list[dict[str, Any]] = []
    entries: list[dict[str, Any] | None] = []
    for index, draft in enumerate(drafts):
        authored = draft.get("authored_stage")
        target = draft.get("target_scope")
        _check_stage_owner(state, scope, index, authored or draft, target, "Draft flow")
        if not isinstance(authored, Mapping) or not target:
            payload = _stage_payload(draft)
            if index == 0:
                payload = compile_stage_target(state, content, scope, scope, payload)
            stages.append(payload)
            entries.append(None)
            continue
        authored = _stage_payload(authored)
        try:
            compiled = compile_stage_target(state, content, scope, str(target), authored)
        except StructureEditError as exc:
            raise StructureEditError(f"Draft stage {index + 1} targets {target}: {exc}") from exc
        stages.append({**compiled, "target_scope": target, "authored_stage": authored})
        entries.append({"target": str(target), "authored": authored})
    return stages, entries


def record_flow_targets(
    state: MutableMapping[str, Any], content: SimLoopContent, scope: str, flow_id: str,
    entries: Sequence[Mapping[str, Any] | None],
) -> None:
    if not has_design(state):
        return
    rows = _flow_rows(state, scope).get(flow_id, [])
    resolved = [
        deepcopy(dict(entry)) if entry is not None else _infer_entry(state, content, scope, row, index)
        for index, (row, entry) in enumerate(zip(rows, entries))
    ]
    ensure_design(state).setdefault(STAGE_TARGETS_KEY, {}).setdefault(scope, {})[flow_id] = resolved


def prune_stage_targets(state: MutableMapping[str, Any]) -> None:
    """Forget owner entries of flows and scopes that no longer exist."""
    if not has_design(state):
        return
    data = ensure_design(state)
    kept: dict[str, dict[str, Any]] = {}
    for scope, flows in dict(data.get(STAGE_TARGETS_KEY) or {}).items():
        if scope not in scope_ids(state) or not isinstance(flows, Mapping):
            continue
        live = _flow_rows(state, scope)
        kept[scope] = {flow_id: entries for flow_id, entries in flows.items() if flow_id in live}
    data[STAGE_TARGETS_KEY] = kept


# --- frozen plan compilation ------------------------------------------------------------------


def _cycle_step(tag: str, index: int, content: SimLoopContent, *, shuffle: bool) -> dict[str, Any] | None:
    if shuffle:
        steps = loop.build_execution_plan_from_tags([tag], content)
    else:
        state = _rng.getstate()
        try:
            # Draft preview: deterministic member order, never the runtime shuffle.
            _rng.seed(0)
            steps = loop.build_execution_plan_from_tags([tag], content)
        finally:
            _rng.setstate(state)
        block = loop._content_block_map(content).get(tag)
        if steps and block is not None and block.kind == "cluster":
            steps[0]["element_ids"] = list(block.member_agent_ids)
    if not steps:
        return None
    step = steps[0]
    step["step_id"] = f"{tag_kind(content, tag)}_cycle_{index}_{tag}"
    return step


def tag_kind(content: SimLoopContent, tag: str) -> str:
    block = loop._content_block_map(content).get(tag)
    return str(block.kind) if block is not None else "unknown"


def _unique_step_id(step_id: str, seen: set[str]) -> str:
    candidate, suffix = step_id, 2
    while candidate in seen:
        candidate = f"{step_id}_{suffix}"
        suffix += 1
    seen.add(candidate)
    return candidate


def compile_scope_steps(
    state: Mapping[str, Any], content: SimLoopContent, scope: str, *, shuffle: bool,
) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, token in enumerate(scope_order(state, scope)):
        kind, value = parse_token(state, content, token, scope)
        if kind == "tag":
            step = _cycle_step(value, index, content, shuffle=shuffle)
            if step is None:
                continue
        elif kind == "section":
            step = {
                "step_id": f"structure_section_{index}_{'_'.join(value['structure_ids'])}",
                "type": "structure_section",
                "structure_ids": list(value["structure_ids"]),
            }
        elif kind == "step":
            step = deepcopy(value)
        else:
            continue
        step["step_id"] = _unique_step_id(str(step["step_id"]), seen)
        steps.append(step)
    return steps


def compile_design(
    state: Mapping[str, Any], content: SimLoopContent, *, shuffle: bool,
) -> dict[str, Any]:
    """Outer plan, outer flows, structure registry and structure_execution."""
    # Native widgets use display strings. Resolve against Step 0's authoritative
    # descriptors before writing any runtime ID, including a saved predicate.
    typed_ids: dict[str, Any] = {}
    ambiguous = set()
    for desc in authoritative_descriptors(state, content):
        element = desc["id"]
        label = str(element)
        if label in typed_ids and type(typed_ids[label]) is not type(element):
            ambiguous.add(label)
        typed_ids[label] = element

    def resolve(element):
        if str(element) in ambiguous:
            raise StructureEditError(f"Element {element!r} has an ambiguous typed ID in the editor.")
        return typed_ids.get(str(element), element)

    def steps(scope):
        result = compile_scope_steps(state, content, scope, shuffle=shuffle)
        for step in result:
            if isinstance(step.get("element_ids"), list):
                step["element_ids"] = [resolve(item) for item in step["element_ids"]]
        return result

    def flows(scope):
        result = scope_flows(state, scope)
        for flow in result:
            for stage in flow["stages"]:
                if "agent_ids" in stage:
                    stage["agent_ids"] = [resolve(item) for item in stage["agent_ids"]]
                if "generator_id" in stage:
                    stage["generator_id"] = resolve(stage["generator_id"])
        return {"flows": result}

    registry: dict[str, Any] = {}
    for sid in structure_ids(state):
        registry[sid] = {
            "name": design(state)["structures"][sid].get("name", sid),
            "initial_active": initial_active(state, sid),
            "element_ids": [resolve(item) for item in members(state, sid)],
            "execution_plan": steps(sid),
            "conditional_execution": flows(sid),
        }
    return {
        "execution_plan": steps(OUTSIDE),
        "conditional_execution": flows(OUTSIDE),
        "structures": registry,
        "structure_execution": {"max_in_flight_llm_calls": capacity(state)} if registry else None,
    }


def descriptors_for_validation(content: SimLoopContent) -> list[dict[str, Any]]:
    descriptors = [
        {"id": agent.agent_id, "type": "agent", "agent_type": agent.agent_type}
        for agent in content.agents
    ]
    descriptors += [
        {"id": block.block_id, "type": "generator"}
        for block in content.blocks if block.kind == "generator"
    ]
    return descriptors


def authoritative_network(state: Mapping[str, Any]) -> dict[str, Any] | None:
    """The configured routes Step 0 exports as ``network``.

    Step 0 exports the locked Exposure compilation's enriched signaling batch;
    before Exposure is locked the network lock's batch carries the same
    routes. ``None`` when no network batch exists yet.
    """
    compilation = state.get("exposure_compilation")
    batch = None
    if state.get("exposure_locked") and isinstance(compilation, Mapping):
        batch = compilation.get("signaling_payload_batch")
    if not isinstance(batch, list):
        batch = state.get("signaling_payload_batch")
    if not isinstance(batch, list):
        return None
    return {"signaling_payload_batch": deepcopy(batch)}


def authoritative_descriptors(state: Mapping[str, Any], content: SimLoopContent) -> list[dict[str, Any]]:
    """Typed element descriptors as Step 0 exports them (``id`` and ``agent_type``)."""
    agents = state.get("agent_descriptors")
    generators = state.get("generator_descriptors")
    if not isinstance(agents, Mapping) or not isinstance(generators, Mapping) or not (agents or generators):
        return descriptors_for_validation(content)
    descriptors = []
    for agent_id, desc in agents.items():
        desc = desc if isinstance(desc, Mapping) else {}
        descriptors.append({
            "id": desc.get("id", agent_id), "type": "agent",
            "agent_type": normalize_agent_type(desc.get("agent_type")),
        })
    for generator_id, desc in generators.items():
        desc = desc if isinstance(desc, Mapping) else {}
        descriptors.append({"id": desc.get("id", generator_id), "type": "generator"})
    return descriptors


def backend_issues(
    compiled: Mapping[str, Any], content: SimLoopContent, state: Mapping[str, Any] | None = None,
) -> list[str]:
    """Run the loader's structure validation on a compiled design.

    With ``state`` the loader receives the same network and typed element
    descriptors Step 0 exports, so prohibited peer routes are refused here
    rather than at run start.
    """
    from simulation_engine.runtime.simulation_engine_v1_active_dev import processor

    network = authoritative_network(state) if state is not None else None
    if state is not None and compiled.get("structures") and network is None:
        return ["Lock the network design before locking structures; peer routes are checked against it."]
    descriptors = (authoritative_descriptors(state, content) if state is not None
                   else descriptors_for_validation(content))
    # Construction normalizes outer and local native steps and validates peer
    # routing. Provider materialization and simulation start only in initialize/run.
    try:
        processor({
            "elements": descriptors, "abm": {}, "network": network or {},
            "structures": compiled.get("structures") or {},
            "run_config": {key: compiled[key] for key in (
                "execution_plan", "conditional_execution", "structure_execution"
            ) if compiled.get(key) is not None},
        })
    except (TypeError, ValueError) as exc:
        return [str(exc)]
    return []


def design_issues(state: Mapping[str, Any], content: SimLoopContent) -> list[str]:
    """Native and structure validation for the whole design, scope by scope."""
    issues: list[str] = []
    outer = scope_order(state, OUTSIDE)
    if not outer:
        issues.append("Outside: choose a nonempty execution order.")
    for scope in scope_ids(state):
        order = scope_order(state, scope)
        unknown = [token for token in order if parse_token(state, content, token, scope)[0] == "unknown"]
        if unknown:
            issues.append(f"{scope}: remove unavailable items {', '.join(dict.fromkeys(unknown))}.")
        for token in order:
            kind, value = parse_token(state, content, token, scope)
            if kind == "tag" and tag_owner(state, content, value) != scope:
                issues.append(f"{scope}: {value} is owned by {tag_owner(state, content, value) or 'several scopes'}.")
            if kind == "section" and scope != OUTSIDE:
                issues.append(f"{scope}: sections belong to the Outside order.")
        # Flow shape and availability use every element; ownership of the
        # targets is checked by the loader below.
        native = loop.conditional_flow_issues(content, scope_flows(state, scope))
        issues.extend(f"{scope}: {issue}" for issue in native)
        if scope != OUTSIDE and not members(state, scope):
            issues.append(f"{scope}: assign at least one member before locking.")
    for sid in structure_ids(state):
        if section_of(state, sid) is None:
            issues.append(f"{sid}: add it to a section in the Outside order.")
    for section in sections(state):
        if section_token(section["structure_ids"]) not in outer:
            issues.append(f"Outside: section {section_token(section['structure_ids'])} is not in the order.")
    if issues:
        return list(dict.fromkeys(issues))
    return backend_issues(compile_design(state, content, shuffle=False), content, state)


def unfinished_draft_scopes(state: Mapping[str, Any]) -> list[str]:
    return [scope for scope in scope_ids(state) if scope_draft_stages(state, scope)]


def is_structured(state: Mapping[str, Any]) -> bool:
    """True when the design needs the structure-aware lock and export."""
    if has_structures(state):
        return True
    return any(_STEP_TOKEN.match(token) for token in scope_order(state, OUTSIDE))


def lock_design(state: MutableMapping[str, Any], content: SimLoopContent) -> dict[str, Any]:
    """Validate the assembled plan, then freeze it (cluster order once per occurrence).

    Raises ``ValueError`` with the first issue and leaves the draft untouched.
    """
    loop.require_runtime_authoring(state, locking=True, own_lock="sim_loop_locked")
    snapshot = _edit_snapshot(state)
    try:
        refresh_stage_targets(state, content)
        issues = design_issues(state, content)
        if issues:
            raise ValueError(issues[0])
        compiled = compile_design(state, content, shuffle=True)
        # The frozen plan itself (shuffled cluster order) passes the loader too.
        issues = backend_issues(compiled, content, state)
        if issues:
            raise ValueError(issues[0])
    except Exception:
        _restore_snapshot(state, snapshot)
        raise
    state["locked_execution_plan"] = compiled["execution_plan"]
    state["locked_conditional_execution"] = compiled["conditional_execution"]
    state[LOCKED_STRUCTURES_KEY] = compiled["structures"]
    state[LOCKED_STRUCTURE_EXECUTION_KEY] = compiled["structure_execution"]
    state["locked_decision_point_hooks"] = {}
    state["sim_loop_locked"] = True
    drafts = unfinished_draft_scopes(state)
    state[LOCK_NOTE_KEY] = (
        "Unfinished draft stages in " + ", ".join(drafts) + " were not included."
        if drafts else None
    )
    return compiled


_STRUCTURE_STATE_KEYS = (
    DESIGN_KEY, LOCKED_STRUCTURES_KEY, LOCKED_STRUCTURE_EXECUTION_KEY, LOCK_NOTE_KEY, ERROR_KEY,
    STAGE_TARGET_KEY, ORDER_OCCURRENCE_KEY, "sim_structure_stage_error", "preview_execution_pending",
)


def clear_structure_state(state: MutableMapping[str, Any]) -> None:
    """Forget every structure, its scope drafts and frozen fields (Outside only remains).

    Runs wherever the native execution configuration is invalidated, so a
    reset design never keeps another design's structure IDs, members or flows.
    """
    for key in _STRUCTURE_STATE_KEYS:
        state.pop(key, None)


def unlock_design(state: MutableMapping[str, Any]) -> None:
    """Retaining unlock for a structured design.

    The editable draft stays in session while locked, so unlocking only
    releases the frozen fields. A design restored from frozen steps alone is
    rebuilt first. Outside is the active scope afterwards.
    """
    loop.require_runtime_authoring(state)
    if not state.get("sim_loop_locked"):
        return
    if not isinstance(state.get(DESIGN_KEY), dict):
        rebuilt = design_from_locked(
            state.get("locked_execution_plan") or [],
            state.get(LOCKED_STRUCTURES_KEY) or {},
            state.get(LOCKED_STRUCTURE_EXECUTION_KEY),
        )
        state[DESIGN_KEY] = rebuilt["design"]
        _set_live_order(state, rebuilt["outside_order"])
        state["conditional_execution_rows"] = conditional_execution_rows_from_config(
            normalize_conditional_execution_config(state.get("locked_conditional_execution", {"flows": []}))
        )
    switch_scope(state, OUTSIDE)
    if not scope_order(state, OUTSIDE):
        raise ValueError("Execution order could not be recovered. Configuration remains locked.")
    state["locked_execution_plan"] = None
    state["locked_conditional_execution"] = {"flows": []}
    state["locked_decision_point_hooks"] = {}
    state.pop(LOCKED_STRUCTURES_KEY, None)
    state.pop(LOCKED_STRUCTURE_EXECUTION_KEY, None)
    state.pop(LOCK_NOTE_KEY, None)
    state["sim_loop_locked"] = False


# --- Step 0, artifacts and restore --------------------------------------------------------------


def extend_step_0_plan(payload: dict[str, Any], state: Mapping[str, Any]) -> dict[str, Any]:
    """Add the frozen structure registry and capacity to a Step 0 payload.

    Flat designs are returned unchanged, key for key.
    """
    registry = state.get(LOCKED_STRUCTURES_KEY)
    if not registry:
        return payload
    payload["structures"] = deepcopy(registry)
    payload.setdefault("run_config", {})["conditional_execution"] = deepcopy(
        state.get("locked_conditional_execution") or {"flows": []})
    execution = state.get(LOCKED_STRUCTURE_EXECUTION_KEY) or {"max_in_flight_llm_calls": DEFAULT_CAPACITY}
    payload.setdefault("run_config", {})["structure_execution"] = deepcopy(execution)
    return payload


def draft_step_0_fields(state: Mapping[str, Any], content: SimLoopContent) -> dict[str, Any]:
    """Execution fields for the read-only Draft preview (deterministic clusters)."""
    compiled = compile_design(state, content, shuffle=False)
    fields: dict[str, Any] = {
        "run_config": {
            "execution_plan": compiled["execution_plan"],
            "conditional_execution": compiled["conditional_execution"],
        }
    }
    if compiled["structures"]:
        fields["structures"] = compiled["structures"]
        fields["run_config"]["structure_execution"] = compiled["structure_execution"]
    return fields


def locked_step_0_fields(state: Mapping[str, Any]) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "run_config": {
            "execution_plan": deepcopy(state.get("locked_execution_plan")),
            "conditional_execution": normalize_conditional_execution_config(
                state.get("locked_conditional_execution", {"flows": []})
            ),
        }
    }
    return extend_step_0_plan(fields, state)


def serialize_simulation_loop(state: Mapping[str, Any], section: dict[str, Any]) -> dict[str, Any]:
    """Add structure fields to the artifact's ``simulation_loop`` section.

    The native keys keep describing the active scope, exactly as the live
    session does. Flat designs gain no keys, so their artifacts are unchanged.
    """
    if DESIGN_KEY in state and isinstance(state.get(DESIGN_KEY), dict):
        stored = deepcopy(state[DESIGN_KEY])
        stored["scope_state"] = {
            scope: _json_safe(values) for scope, values in stored.get("scope_state", {}).items()
        }
        stored["scope_state"][active_scope(state)] = _json_safe({
            key: state.get(key, default) for key, default in SCOPE_DEFAULTS.items()
        })
        section["structure_design"] = stored
    if state.get(LOCKED_STRUCTURES_KEY):
        section["locked_conditional_execution"] = deepcopy(state.get("locked_conditional_execution") or {"flows": []})
        section["locked_structures"] = deepcopy(state[LOCKED_STRUCTURES_KEY])
        section["locked_structure_execution"] = deepcopy(state.get(LOCKED_STRUCTURE_EXECUTION_KEY))
    return section


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def is_structured_artifact(simulation_loop: Mapping[str, Any]) -> bool:
    """Whether a saved ``simulation_loop`` section describes a structured design.

    Such a section keeps each owner's conditional flows in that owner's own
    fields, so the flat rows/flows reconstruction must not run on it.
    """
    if isinstance(simulation_loop.get("structure_design"), Mapping) or simulation_loop.get(LOCKED_STRUCTURES_KEY):
        return True
    return any(
        isinstance(step, Mapping) and step.get("type") in ("structure_section", *NATIVE_STEP_TYPES)
        for step in simulation_loop.get("locked_execution_plan") or []
    )


def restore_simulation_loop(simulation_loop: Mapping[str, Any], restored_state: dict[str, Any]) -> None:
    """Restore structure state into the native restore mapping.

    A flat artifact clears any previous structure state. A locked artifact
    without an editable structure draft is rebuilt from its frozen steps.
    """
    if simulation_loop.get(LOCKED_STRUCTURES_KEY):
        restored_state["locked_conditional_execution"] = deepcopy(simulation_loop.get("locked_conditional_execution") or {"flows": []})
    stored = simulation_loop.get("structure_design")
    restored_state[LOCKED_STRUCTURES_KEY] = deepcopy(simulation_loop.get("locked_structures")) or None
    restored_state[LOCKED_STRUCTURE_EXECUTION_KEY] = deepcopy(simulation_loop.get("locked_structure_execution"))
    restored_state[LOCK_NOTE_KEY] = None
    restored_state[ERROR_KEY] = None
    if isinstance(stored, dict):
        value = deepcopy(stored)
        for key, default in empty_design().items():
            value.setdefault(key, deepcopy(default))
        # Earlier frozen-only recoveries could persist one group per visit and
        # share a native payload across owners. The frozen plan identifies both.
        groups = set()
        unique = []
        for section in value["sections"]:
            peers = tuple(section["structure_ids"])
            if peers not in groups:
                unique.append(section)
                groups.add(peers)
        value["sections"] = unique
        if restored_state.get("sim_loop_locked"):
            recovered_steps = _locked_native_steps(restored_state.get("locked_execution_plan") or [],
                                                   restored_state[LOCKED_STRUCTURES_KEY] or {})
            for owner, steps in recovered_steps.items():
                saved = value["scope_steps"].setdefault(owner, {})
                for token, step in steps.items():
                    saved.setdefault(token, step)
        active = value.get("active_scope", OUTSIDE)
        live = value["scope_state"].pop(active, {})
        restored_state.update({key: live[key] for key in SCOPE_KEYS if key in live})
        restored_state[DESIGN_KEY] = value
        restored_state.setdefault(STAGE_TARGET_KEY, None)
        return
    restored_state[DESIGN_KEY] = None
    if restored_state.get(LOCKED_STRUCTURES_KEY) or any(
        isinstance(step, Mapping) and step.get("type") in ("structure_section", *NATIVE_STEP_TYPES)
        for step in restored_state.get("locked_execution_plan") or []
    ):
        rebuilt = design_from_locked(
            restored_state.get("locked_execution_plan") or [],
            restored_state.get(LOCKED_STRUCTURES_KEY) or {},
            restored_state.get(LOCKED_STRUCTURE_EXECUTION_KEY),
        )
        restored_state[DESIGN_KEY] = rebuilt["design"]
        restored_state["sim_loop_ordered_tags"] = rebuilt["outside_order"]
        restored_state["conditional_execution_rows"] = conditional_execution_rows_from_config(
            restored_state.get("locked_conditional_execution") or {"flows": []})


def _token_for_step(step: Mapping[str, Any]) -> tuple[str, dict[str, Any] | None]:
    step_type = str(step.get("type", ""))
    step_id = str(step.get("step_id", ""))
    if step_type == "element_cycle":
        match = _CYCLE_STEP.match(step_id)
        if match:
            return match.group(1), None
        ids = [str(item) for item in step.get("element_ids", []) or []]
        return (ids[0] if len(ids) == 1 else ", ".join(ids)), None
    if step_type == "structure_section":
        return section_token(step.get("structure_ids", [])), None
    return f"{step_type}:{step_id}", deepcopy(dict(step))


def tokens_from_steps(steps: Sequence[Mapping[str, Any]]) -> list[str]:
    return [_token_for_step(step)[0] for step in steps if isinstance(step, Mapping)]


def design_from_locked(
    outer_plan: Sequence[Mapping[str, Any]], registry: Mapping[str, Any], execution: Any,
) -> dict[str, Any]:
    """Editable structure draft recovered from a frozen plan."""
    data = empty_design()
    scope_steps: dict[str, Any] = {}

    def tokens(scope, steps):
        result = []
        for step in steps:
            if not isinstance(step, Mapping):
                continue
            token, payload = _token_for_step(step)
            if payload is not None:
                scope_steps.setdefault(scope, {})[token] = payload
            result.append(token)
        return result

    outside_order = tokens(OUTSIDE, outer_plan)
    for sid, definition in dict(registry or {}).items():
        data["structures"][sid] = {
            "name": str(definition.get("name", sid)),
            "initial_active": bool(definition.get("initial_active", True)),
            "element_ids": list(definition.get("element_ids", [])),
        }
        data["scope_state"][sid] = {
            "sim_loop_ordered_tags": tokens(sid, definition.get("execution_plan", []) or []),
            "conditional_execution_rows": conditional_execution_rows_from_config(
                normalize_conditional_execution_config(definition.get("conditional_execution") or {"flows": []})
            ),
        }
    seen_sections = set()
    for index, step in enumerate(outer_plan):
        if isinstance(step, Mapping) and step.get("type") == "structure_section":
            peers = tuple(step.get("structure_ids", []))
            if peers in seen_sections:
                continue
            seen_sections.add(peers)
            data["sections"].append({
                "section_id": f"section_{index + 1}",
                "structure_ids": [str(item) for item in step.get("structure_ids", [])],
            })
    numbers = [int(sid[1:]) for sid in data["structures"] if re.fullmatch(r"S\d+", sid)]
    data["next_structure"] = max(numbers, default=0) + 1
    data["next_section"] = len(outer_plan) + 1
    data["scope_steps"] = scope_steps
    if isinstance(execution, Mapping) and execution.get("max_in_flight_llm_calls"):
        data["max_in_flight_llm_calls"] = int(execution["max_in_flight_llm_calls"])
    return {"design": data, "outside_order": outside_order}


# --- canvas inputs ---------------------------------------------------------------------------------


def plan_input(state: Mapping[str, Any], content: SimLoopContent, *, locked: bool) -> dict[str, Any]:
    """Whole-plan canvas input: every scope, never the active scope only.

    Editing scope, zoom, selection and unfinished form values are absent,
    so they never reach the geometry cache key.
    """
    if locked:
        registry = state.get(LOCKED_STRUCTURES_KEY) or {}
        outer_steps = list(state.get("locked_execution_plan") or [])
        result = {
            "outside": {
                "order": tokens_from_steps(outer_steps),
                "flows": deepcopy((state.get("locked_conditional_execution") or {}).get("flows", [])),
                "frozen": deepcopy(outer_steps),
            },
            "structures": {},
            "sections": {},
        }
        for sid, definition in registry.items():
            steps = list(definition.get("execution_plan", []) or [])
            result["structures"][sid] = {
                "order": tokens_from_steps(steps),
                "flows": deepcopy((definition.get("conditional_execution") or {}).get("flows", [])),
                "element_ids": [str(item) for item in definition.get("element_ids", [])],
                "initial_active": bool(definition.get("initial_active", True)),
                "frozen": deepcopy(steps),
            }
        for step in outer_steps:
            if step.get("type") == "structure_section":
                result["sections"][section_token(step.get("structure_ids", []))] = list(step.get("structure_ids", []))
        result["steps"] = _locked_native_steps(outer_steps, registry)
        return result
    result = {
        "outside": {"order": scope_order(state, OUTSIDE), "flows": scope_flows(state, OUTSIDE), "frozen": None},
        "structures": {
            sid: {
                "order": scope_order(state, sid),
                "flows": scope_flows(state, sid),
                "element_ids": members(state, sid),
                "initial_active": initial_active(state, sid),
                "frozen": None,
            }
            for sid in structure_ids(state)
        },
        "sections": {section_token(section["structure_ids"]): list(section["structure_ids"]) for section in sections(state)},
        "steps": {},
    }
    for scope in scope_ids(state):
        for token in scope_order(state, scope):
            kind, value = parse_token(state, content, token, scope)
            if kind == "step":
                result["steps"].setdefault(scope, {})[token] = value
    return result


def _locked_native_steps(outer_steps, registry) -> dict[str, Any]:
    steps: dict[str, Any] = {}
    plans = {OUTSIDE: outer_steps}
    plans.update({sid: definition.get("execution_plan", []) for sid, definition in registry.items()})
    for scope, plan in plans.items():
        for step in plan or []:
            if isinstance(step, Mapping) and step.get("type") in NATIVE_STEP_TYPES:
                steps.setdefault(scope, {})[f"{step['type']}:{step['step_id']}"] = deepcopy(dict(step))
    return steps


def plan_is_structured(plan: Mapping[str, Any]) -> bool:
    return bool(plan.get("structures") or plan.get("steps"))


__all__ = [name for name in dir() if not name.startswith("__")]
