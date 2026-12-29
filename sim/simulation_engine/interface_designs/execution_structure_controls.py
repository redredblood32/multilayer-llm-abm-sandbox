"""Structure controls of the Conditional Execution workspace.

Rendering and callbacks only; state rules live in ``execution_structures``.

Refresh ownership

* Agent filters, lifecycle, Generator choice and unfinished stage edits run
  inside the conditional editor fragment and apply in their callbacks.
* Add Flow / Clear Flows, order, membership, structure and scope edits are
  queued with their project, run and scope, then applied once by the
  workspace before it renders (a named workspace rerun from the editor).
* Lock and unlock success use the native one-shot application refresh.

Every queued or direct callback is bound to the scope it was rendered in; a
callback that arrives after a scope, project or run change does nothing.
"""
from __future__ import annotations

from typing import Any, Callable

import streamlit as st

from simulation_engine.interface_designs import execution_render_counters as counters
from simulation_engine.interface_designs import execution_structures as xs
from simulation_engine.interface_designs import sim_loop_config as loop
from simulation_engine.interface_designs.sim_loop_config import SimLoopContent
from simulation_engine.interface_designs.ui_feedback import render_issue

WORKSPACE_FRAGMENT_KEY = "simulation_execution_preview"
CONDITIONAL_FRAGMENT_KEY = "simulation_execution_conditional"
PREFIX = "preview_execution_"
PENDING_KEY = PREFIX + "pending"
NEW_OPEN_KEY = PREFIX + "structure_new_open"
DELETE_KEY = PREFIX + "structure_delete"
NEW_AT_KEY = "sim_loop_structure_insert_after"
EDITING_KEY = "sim_loop_editing_scope"
MEMBER_PICKER_KEY = "sim_loop_member_picker"
RELEASE_PICKER_KEY = "sim_loop_member_release"
CAPACITY_KEY = "sim_loop_max_in_flight"
ACTIVE_KEY = "sim_loop_initial_active"
STAGE_ERROR_KEY = "sim_structure_stage_error"


# --- queue ---------------------------------------------------------------------------


def _generation(state) -> tuple:
    from simulation_engine.interface_designs.dashboard_workflow_view import action_generation
    return action_generation(state)


def with_content(fn: Callable) -> Callable:
    """Mark a queued action that receives the workspace content first."""
    fn._with_content = True  # type: ignore[attr-defined]
    return fn


def enqueue(fn: Callable, *args, scope: str | None = None, **kwargs) -> None:
    state = st.session_state
    state[PENDING_KEY] = (
        _generation(state), scope if scope is not None else xs.active_scope(state), fn, args, kwargs,
    )


def queue_factory(fn: Callable) -> Callable:
    """Workspace callback factory: capture context now, apply on the next workspace run."""
    state = st.session_state
    generation, scope = _generation(state), xs.active_scope(state)
    replacement = structured_replacement(fn)

    def queue(*args, **kwargs):
        st.session_state[PENDING_KEY] = (generation, scope, replacement, args, kwargs)

    queue.__name__ = getattr(replacement, "__name__", "queued")
    return queue


def normalize_pending(pending) -> tuple:
    """(generation, scope, fn, args, kwargs); a scope-less entry belongs to Outside."""
    if len(pending) == 4:
        generation, fn, args, kwargs = pending
        return generation, xs.OUTSIDE, fn, args, kwargs
    return tuple(pending)


def pending_matches(state, pending) -> bool:
    generation, scope = normalize_pending(pending)[:2]
    return generation == _generation(state) and scope == xs.active_scope(state)


def run_action(fn: Callable, content: SimLoopContent, args, kwargs) -> None:
    try:
        if getattr(fn, "_with_content", False):
            fn(content, *args, **kwargs)
        else:
            fn(*args, **kwargs)
    except (xs.StructureEditError, ValueError) as exc:
        st.session_state[xs.ERROR_KEY] = str(exc)


# --- structure-aware replacements of native order/lock callbacks ------------------------


def _structured(state) -> bool:
    return xs.has_design(state)


@with_content
def act_add_tag(content: SimLoopContent) -> None:
    state = st.session_state
    token = str(state.get("sim_loop_tag_picker") or "").strip()
    if not token:
        return
    if not _structured(state):
        loop._on_sim_loop_add_execution_tag()
        return
    xs.append_token(state, content, xs.active_scope(state), token)
    state.pop(xs.ERROR_KEY, None)


@with_content
def act_clear_order(content: SimLoopContent) -> None:
    state = st.session_state
    if not _structured(state):
        loop._on_sim_loop_clear_execution_tags()
        return
    xs.clear_scope_order(state, content, xs.active_scope(state))
    state.pop(xs.ERROR_KEY, None)


@with_content
def act_edit_occurrence(content: SimLoopContent, expected_order, index, delta) -> None:
    state = st.session_state
    if xs.edit_occurrence(state, content, xs.active_scope(state), expected_order, index, delta):
        state.pop(xs.ERROR_KEY, None)


@with_content
def act_lock(content: SimLoopContent, configuration_fragment_key=None) -> None:
    state = st.session_state
    if not _structured(state):
        loop._on_sim_loop_lock_and_sync(content, configuration_fragment_key)
        state.pop(xs.ERROR_KEY, None)
        return
    xs.lock_design(state, content)
    state.pop("sim_loop_tag_picker", None)
    state.pop(xs.ERROR_KEY, None)
    state[loop._SIM_LOOP_FULL_RERUN_REQUEST_KEY] = True


def act_unlock(configuration_fragment_key=None) -> None:
    state = st.session_state
    if not (state.get(xs.LOCKED_STRUCTURES_KEY) or _structured(state)):
        loop._on_sim_loop_unlock_and_sync(configuration_fragment_key)
        return
    try:
        xs.unlock_design(state)
    except ValueError as exc:
        st.toast(str(exc))
        return
    state[loop._SIM_LOOP_FULL_RERUN_REQUEST_KEY] = True


@with_content
def act_add_flow(content: SimLoopContent) -> None:
    """Native add; in a structured design each stage keeps its authored owner."""
    state = st.session_state
    if not _structured(state):
        loop._on_sim_loop_add_flow()
        return
    scope = xs.active_scope(state)
    drafts = [dict(stage) for stage in state.get("sim_loop_draft_stages") or []]
    stages, entries = xs.compile_draft_flow(state, content, scope, drafts)
    issues = loop.conditional_flow_issues(content, [{"stages": stages}])
    if issues:
        state["conditional_execution_add_error"] = issues[0]
        return
    before = {row["flow_id"] for row in xs.scope_rows(state, scope)}
    state["sim_loop_draft_stages"] = stages
    loop._on_sim_loop_add_flow()
    added = [flow_id for flow_id in xs._flow_rows(state, scope) if flow_id not in before]
    if not added:
        state["sim_loop_draft_stages"] = drafts
        return
    xs.record_flow_targets(state, content, scope, added[0], entries)


def act_clear_flows() -> None:
    loop._on_sim_loop_clear_flows()
    xs.prune_stage_targets(st.session_state)


_REPLACEMENTS = {
    "_on_sim_loop_add_execution_tag": act_add_tag,
    "_on_sim_loop_clear_execution_tags": act_clear_order,
    "_on_sim_loop_lock_and_sync": act_lock,
    "_on_sim_loop_unlock_and_sync": act_unlock,
}


def structured_replacement(fn: Callable) -> Callable:
    return _REPLACEMENTS.get(getattr(fn, "__name__", ""), fn)


# --- structure actions ------------------------------------------------------------------


@with_content
def act_switch(content: SimLoopContent, target: str) -> None:
    state = st.session_state
    if xs.switch_scope(state, target):
        state.pop(xs.ERROR_KEY, None)
        state.pop(DELETE_KEY, None)


@with_content
def act_create(content: SimLoopContent, insert_after: int) -> None:
    state = st.session_state
    xs.create_structure(state, int(insert_after))
    state[NEW_OPEN_KEY] = False
    state.pop(xs.ERROR_KEY, None)


@with_content
def act_add_peer(content: SimLoopContent, section_id: str) -> None:
    state = st.session_state
    xs.add_peer(state, section_id)
    state.pop(xs.ERROR_KEY, None)


@with_content
def act_delete(content: SimLoopContent, structure_id: str) -> None:
    state = st.session_state
    xs.delete_structure(state, structure_id, content)
    state.pop(DELETE_KEY, None)
    state.pop(xs.ERROR_KEY, None)


@with_content
def act_assign(content: SimLoopContent, structure_id: str, tag: str) -> None:
    state = st.session_state
    xs.assign_member(state, content, structure_id, tag)
    state.pop(xs.ERROR_KEY, None)


@with_content
def act_release(content: SimLoopContent, structure_id: str, tag: str) -> None:
    state = st.session_state
    xs.release_member(state, content, structure_id, tag)
    state.pop(xs.ERROR_KEY, None)


@with_content
def act_initial_active(content: SimLoopContent, structure_id: str, value: bool) -> None:
    xs.set_initial_active(st.session_state, structure_id, value)


@with_content
def act_capacity(content: SimLoopContent, value: Any) -> None:
    state = st.session_state
    xs.set_capacity(state, value)
    state.pop(xs.ERROR_KEY, None)


def _queue_widget_value(fn: Callable, key: str, *args) -> Callable:
    """on_change: queue ``fn(*args, value)`` with the widget's value now."""
    state = st.session_state
    generation, scope = _generation(state), xs.active_scope(state)

    def changed():
        st.session_state[PENDING_KEY] = (generation, scope, fn, (*args, st.session_state.get(key)), {})

    return changed


def _toggle(key: str, value: Any) -> Callable:
    def toggle():
        st.session_state[key] = value
    return toggle


# --- rendering: toolbar and panels -----------------------------------------------------


def render_toolbar(content: SimLoopContent, *, editable: bool) -> None:
    """Editing scope, New structure, Add parallel structure, Delete structure."""
    state = st.session_state
    scopes = xs.scope_ids(state)
    active = xs.active_scope(state)
    state[EDITING_KEY] = active
    section_id = xs.target_section_id(state, content)
    with st.container(key="preview_execution_structure_toolbar"):
        editing, new, peer, _, delete = st.columns([3, 2, 2.4, 0.6, 2], vertical_alignment="bottom")
        with editing:
            st.selectbox(
                "Editing", scopes, key=EDITING_KEY,
                disabled=not editable or len(scopes) < 2,
                on_change=_queue_widget_value(act_switch, EDITING_KEY),
            )
        with new:
            st.button(
                "New structure", key=PREFIX + "structure_new", width="stretch",
                disabled=not editable, on_click=_toggle(NEW_OPEN_KEY, True),
            )
        with peer:
            st.button(
                "Add parallel structure", key=PREFIX + "structure_peer", width="stretch",
                disabled=not editable or section_id is None,
                on_click=queue_factory(act_add_peer), args=(section_id,),
                help=None if section_id else "Edit a structure, or select a section in the Outside order.",
            )
        with delete:
            st.button(
                "Delete structure", key=PREFIX + "structure_delete_btn", width="stretch",
                type="secondary", disabled=not editable or active == xs.OUTSIDE,
                on_click=_toggle(DELETE_KEY, active),
            )
    if editable and state.get(NEW_OPEN_KEY):
        _render_new_panel(content)
    pending_delete = state.get(DELETE_KEY)
    if editable and pending_delete in xs.structure_ids(state):
        _render_delete_panel(pending_delete)
    elif pending_delete:
        state.pop(DELETE_KEY, None)
    if state.get(xs.ERROR_KEY):
        render_issue("error", "Change not applied", str(state[xs.ERROR_KEY]))


def _scope_label(state, scope: str) -> str:
    if scope == xs.OUTSIDE:
        return xs.OUTSIDE
    section = xs.section_of(state, scope)
    peers = xs.peers_of(state, scope)
    suffix = f" ∥ {', '.join(peers)}" if peers else ""
    return f"{scope}{suffix}" if section else scope


def _render_new_panel(content: SimLoopContent) -> None:
    state = st.session_state
    choices = xs.outer_boundaries(state, content)
    values = [index for index, _ in choices]
    labels = dict(choices)
    if state.get(NEW_AT_KEY) not in values:
        state[NEW_AT_KEY] = values[-1]
    with st.container(border=True, key="preview_execution_structure_new_panel"):
        st.selectbox(
            "Insert section in the Outside order", values, key=NEW_AT_KEY,
            format_func=lambda value: labels[value],
        )
        cancel, create = st.columns(2)
        cancel.button("Cancel", key=PREFIX + "structure_new_cancel", width="stretch",
                      on_click=_toggle(NEW_OPEN_KEY, False))
        create.button("Create structure", key=PREFIX + "structure_new_create", width="stretch",
                      type="primary", on_click=_queue_widget_value(act_create, NEW_AT_KEY))


def _render_delete_panel(structure_id: str) -> None:
    preview = xs.delete_preview(st.session_state, structure_id)
    lines = [
        "Members return to Outside unscheduled.",
        f"Removes {len(preview['occurrences'])} regular occurrences, "
        f"{len(preview['flows'])} saved flows and {preview['draft_stages']} unfinished stages.",
    ]
    if preview["section_removed"]:
        positions = ", ".join(str(item) for item in preview["section_positions"]) or "none"
        lines.append(f"Removes section {preview['section']} from Outside (positions {positions}).")
    else:
        lines.append(f"Section becomes {preview['remaining_section']}.")
    with st.container(border=True, key="preview_execution_structure_delete_panel"):
        st.markdown(f"**Delete {structure_id}?**")
        for line in lines:
            st.caption(line)
        cancel, delete = st.columns(2)
        cancel.button("Cancel", key=PREFIX + "structure_delete_cancel", width="stretch",
                      on_click=_toggle(DELETE_KEY, None))
        delete.button(f"Delete {structure_id}", key=PREFIX + "structure_delete_confirm",
                      width="stretch", on_click=queue_factory(act_delete), args=(structure_id,))


def render_membership(content: SimLoopContent) -> None:
    """Member-only assignment for the active structure, Initially active beside it."""
    state = st.session_state
    scope = xs.active_scope(state)
    if scope == xs.OUTSIDE:
        return
    available = xs.scope_tags(state, content, xs.OUTSIDE)
    owned = xs.member_tags(state, content, scope)
    if state.get(MEMBER_PICKER_KEY) not in available:
        state[MEMBER_PICKER_KEY] = available[0] if available else None
    if state.get(RELEASE_PICKER_KEY) not in owned:
        state[RELEASE_PICKER_KEY] = owned[0] if owned else None
    state[ACTIVE_KEY] = xs.initial_active(state, scope)
    with st.container(key="preview_execution_membership"):
        st.markdown(f"**Members of {scope}**")
        picker, assign, active = st.columns([3, 1.4, 2], vertical_alignment="bottom")
        picker.selectbox(
            "Assign from Outside", available or [None], key=MEMBER_PICKER_KEY,
            format_func=lambda value: "No Outside elements" if value is None else str(value),
            disabled=not available,
        )
        assign.button(
            "Assign", key=PREFIX + "member_assign", width="stretch", disabled=not available,
            on_click=_queue_widget_value(act_assign, MEMBER_PICKER_KEY, scope),
        )
        active.checkbox(
            "Initially active", key=ACTIVE_KEY,
            on_change=_queue_widget_value(act_initial_active, ACTIVE_KEY, scope),
        )
        release, button = st.columns([3, 3.4], vertical_alignment="bottom")
        release.selectbox(
            "Return to Outside", owned or [None], key=RELEASE_PICKER_KEY,
            format_func=lambda value: "No members" if value is None else str(value),
            disabled=not owned,
        )
        button.button(
            "Return to Outside", key=PREFIX + "member_release", width="stretch", disabled=not owned,
            on_click=_queue_widget_value(act_release, RELEASE_PICKER_KEY, scope),
        )


def render_lock_control(content: SimLoopContent) -> Callable:
    """Global lock at the bottom of the left column; capacity above it in Outside."""

    def lock_control(ordered_tags, invalid) -> None:
        state = st.session_state
        structured = xs.has_design(state)
        if structured and xs.active_scope(state) == xs.OUTSIDE and xs.has_structures(state):
            state[CAPACITY_KEY] = xs.capacity(state)
            st.number_input(
                "Max concurrent LLM calls", min_value=1, step=1, key=CAPACITY_KEY,
                on_change=_queue_widget_value(act_capacity, CAPACITY_KEY),
            )
        outer = xs.scope_order(state, xs.OUTSIDE) if structured else ordered_tags
        disabled = not outer or (bool(invalid) and not structured)
        st.button(
            "Lock the Simulation Loop", disabled=disabled, width="stretch",
            key="lock_sim_loop_btn", on_click=queue_factory(act_lock), args=(None,),
        )

    return lock_control


def render_order_controls(content: SimLoopContent) -> Callable:
    def controls(order) -> None:
        state = st.session_state
        if not order:
            return
        key = xs.ORDER_OCCURRENCE_KEY
        if state.get(key) not in range(len(order)):
            state[key] = 0
        structured = xs.has_design(state)
        selected = st.selectbox(
            "Order occurrence", range(len(order)), key=key,
            format_func=lambda i: f"{i + 1} · {xs.token_label(state, content, order[i]) if structured else order[i]}",
        )
        is_section = structured and xs.parse_token(state, content, order[selected])[0] == "section"
        columns = st.columns(3)
        for col, label, delta, disabled in zip(
            columns, ("Move up", "Move down", "Remove"), (-1, 1, None),
            (selected == 0, selected == len(order) - 1, is_section),
        ):
            col.button(
                label, key=PREFIX + "order_" + str(delta), width="stretch", disabled=disabled,
                on_click=queue_factory(act_edit_occurrence), args=(tuple(order), selected, delta),
                help="Delete a section with Delete structure." if is_section and delta is None else None,
            )

    return controls


@st.fragment(key="simulation_execution_tags")
def render_order_input(suggestions, reconcile):
    """Ignore component mount echoes locally. Only changed order or errors affect siblings."""
    state = st.session_state
    before = (tuple(loop._normalize_tags(state.get("sim_loop_ordered_tags"))), state.get(xs.ERROR_KEY))
    order = loop._render_order_input(suggestions, reconcile)
    if (tuple(order), state.get(xs.ERROR_KEY)) != before:
        st.rerun(WORKSPACE_FRAGMENT_KEY)
    return order


def typed_reconcile(content: SimLoopContent) -> Callable:
    def reconcile(component_tags):
        state = st.session_state
        if not xs.has_design(state) or state.get("sim_loop_tags_programmatic_update", False):
            return loop._reconcile_sim_loop_tags_component_return(component_tags)
        try:
            loop.require_runtime_authoring(state, locking=True, own_lock="sim_loop_locked")
        except ValueError:
            return xs.scope_order(state, xs.active_scope(state))
        incoming = loop._normalize_tags(component_tags)
        result = xs.reconcile_typed_order(state, content, xs.active_scope(state), incoming)
        return result

    return reconcile


# --- conditional editor fragment ----------------------------------------------------------


def _scoped_direct(fn: Callable) -> Callable:
    return xs.scoped(lambda: st.session_state, fn)


def _commit_with_target(content: SimLoopContent, native: Callable) -> Callable:
    def commit():
        state = st.session_state
        before = len(state.get("sim_loop_draft_stages") or [])
        native()
        stages = [dict(stage) for stage in state.get("sim_loop_draft_stages") or []]
        if len(stages) <= before or not xs.has_structures(state):
            state[STAGE_ERROR_KEY] = None
            return
        scope = xs.active_scope(state)
        target = xs.current_stage_target(state, scope) if before else scope
        try:
            compiled = xs.compile_stage_target(state, content, scope, target, stages[-1])
        except xs.StructureEditError as exc:
            state["sim_loop_draft_stages"] = stages[:-1]
            state[STAGE_ERROR_KEY] = str(exc)
            return
        compiled["target_scope"] = target
        compiled["authored_stage"] = xs._stage_payload(stages[-1])
        stages[-1] = compiled
        state["sim_loop_draft_stages"] = stages
        state[STAGE_ERROR_KEY] = None

    commit.__name__ = getattr(native, "__name__", "commit")
    return commit


def _editor_factory(content: SimLoopContent) -> Callable:
    commits = {
        "_on_sim_loop_commit_agent_condition", "_on_sim_loop_commit_generator_stage",
    }
    commits_to_workspace = {"_on_sim_loop_add_flow": act_add_flow, "_on_sim_loop_clear_flows": act_clear_flows}

    def factory(fn: Callable) -> Callable:
        name = getattr(fn, "__name__", "")
        if name in commits_to_workspace:
            queued = queue_factory(commits_to_workspace[name])

            def commit(*args, **kwargs):
                queued(*args, **kwargs)
                st.rerun(WORKSPACE_FRAGMENT_KEY)

            return commit
        if name in commits:
            return _scoped_direct(_commit_with_target(content, fn))
        return _scoped_direct(fn)

    return factory


def _stage_owner(content: SimLoopContent) -> Callable:
    def owner(stage) -> str:
        state = st.session_state
        target = stage.get("target_scope")
        if target:
            return str(target)
        return xs.stage_owner_label(state, content, xs.active_scope(state), stage)
    return owner


def _render_stage_target(content: SimLoopContent) -> None:
    state = st.session_state
    scope = xs.active_scope(state)
    options = xs.stage_target_options(state, scope, len(xs.scope_draft_stages(state, scope)))
    if state.get(xs.STAGE_TARGET_KEY) not in options:
        state[xs.STAGE_TARGET_KEY] = options[0]
    if len(options) > 1:
        st.selectbox(
            "Stage target", options, key=xs.STAGE_TARGET_KEY,
            help="The first stage starts in this structure; later stages may target it or Outside.",
        )
    if state.get(STAGE_ERROR_KEY):
        render_issue("error", "Stage not added", str(state[STAGE_ERROR_KEY]))


@st.fragment(key=CONDITIONAL_FRAGMENT_KEY)
def render_conditional_editor(content: SimLoopContent) -> None:
    """Native conditional builder for the active scope (and its stage target)."""
    counters.bump("editor_runs")
    state = st.session_state
    structured = xs.has_structures(state)
    scope = xs.active_scope(state)
    if structured:
        target = xs.current_stage_target(state, scope) if xs.scope_draft_stages(state, scope) else scope
        target_content = xs.scope_content(state, content, target)
    else:
        target_content = content
    loop._render_sim_loop_conditional_builder(
        target_content,
        _editor_factory(content),
        allow_expanders=False,
        stage_owner=_stage_owner(content) if structured else None,
        before_draft=(lambda: _render_stage_target(content)) if structured else None,
    )
