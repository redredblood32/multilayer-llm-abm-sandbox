"""Opt-in execution workspace over the native Simulation Loop owners.

The left column reuses the native ordering controls with their callbacks,
validation and lock flow; the middle mounts the readable canvas; the right
hosts the native conditional-flow builder (and its read-only frozen/current
snapshot while locked or while a run is active/unavailable). Scheduling,
matching, validation, commit, reset and persistence stay in their production
owners. The locked view renders the frozen native plan and flows and never
rebuilds the execution plan (that builder shuffles cluster order). Full view gives the entire dialog width to the execution canvas.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Mapping

import streamlit as st

from simulation_engine.interface_designs import execution_canvas_layout as layout
from simulation_engine.interface_designs import execution_render_counters as counters
from simulation_engine.interface_designs import execution_structure_controls as controls
from simulation_engine.interface_designs import execution_structures as xs
from simulation_engine.interface_designs import execution_canvas_view as canvas
from simulation_engine.interface_designs import sim_loop_config as sim_loop
from simulation_engine.interface_designs.configuration_fragment_routing import (
    configuration_render_context,
    flush_configuration_refresh,
)
from simulation_engine.interface_designs.sim_loop_config import (
    SimLoopContent,
    _agent_matches_condition,
    _block_agent_ids,
    _content_agent_map,
    _content_block_map,
    _display_agent_type,
    _flow_label,
    _on_sim_loop_unlock_and_sync,
    _parsed_flow_stages,
    ensure_sim_loop_config_state,
    normalize_conditional_execution_config,
    _validate_sim_loop_flow_draft,
    _consume_sim_loop_full_rerun_request,
    _set_sim_loop_tags_programmatically,
)
from simulation_engine.interface_designs.ui_feedback import (
    RUN_READ_ONLY_LABEL,
    metrics_line,
    render_locked_summary,
    render_prerequisite,
    render_read_only_badge,
)

FRAGMENT_KEY = "simulation_execution_preview"
PREFIX = "preview_execution_"


# --- session reconciliation and gates ---------------------------------------------


def reconcile_execution_context(state) -> None:
    """Clear disposable canvas/selection UI after project or run replacement.

    Canonical lock, plan and flow keys are never touched: restored payloads
    stay exactly as production restored them.
    """

    generation = (
        state.get("active_simulation_project_id"),
        state.get("active_run_id"),
    )
    previous = state.get(PREFIX + "generation")
    if previous is not None and previous != generation:
        for key in list(state):
            if str(key).startswith(PREFIX) and key != xs.ORDER_OCCURRENCE_KEY:
                state.pop(key, None)
    state[PREFIX + "generation"] = generation


def workspace_gate(state) -> str | None:
    """New dashboard prerequisites; restored locks remain inspectable."""
    if state.get("sim_loop_locked"):
        return None
    for key, label in (("is_network_locked", "Network Design"), ("abm_design_locked", "ABM Design")):
        if not state.get(key):
            return label
    return None


def _action_factory(fn):
    """Queue a native or structure action with its project, run and scope."""
    return controls.queue_factory(fn)


def _consume_action(content):
    """Run queued commits only after fresh durable-run synchronization.

    The action applies only while its project, run and editing scope are
    still the ones on screen; anything else is discarded.
    """
    pending = st.session_state.pop(PREFIX + "pending", None)
    if not pending:
        return
    if not controls.pending_matches(st.session_state, pending):
        return
    _, _, fn, args, kwargs = controls.normalize_pending(pending)
    if unlock_disabled(st.session_state):
        st.toast("Action not applied: a run is active or its status is unavailable.")
        return
    if fn in (_on_sim_loop_unlock_and_sync, controls.act_unlock):
        fn(*args, **kwargs)
        return
    gate = workspace_gate(st.session_state)
    if gate:
        st.toast(f"Action not applied: lock {gate} first.")
        return
    if st.session_state.get("sim_loop_locked"):
        st.toast("Action not applied: unlock Conditional Execution before editing.")
        return
    if fn is controls.act_lock and not xs.has_design(st.session_state):
        order, flows = canvas.draft_canvas_inputs()
        issues = execution_issues(content, order, flows)
        if issues:
            st.toast(issues[0])
            return
    controls.run_action(fn, content, args, kwargs)


def _edit_order(expected_order, index, delta):
    try:
        sim_loop.require_runtime_authoring(st.session_state, locking=True, own_lock="sim_loop_locked")
    except ValueError:
        return
    current = list(st.session_state.get("sim_loop_ordered_tags") or [])
    if current != list(expected_order) or not 0 <= index < len(current):
        return
    if delta is None:
        current.pop(index)
    elif 0 <= index + delta < len(current):
        current[index], current[index + delta] = current[index + delta], current[index]
    _set_sim_loop_tags_programmatically(current)


def _render_order_controls(order):
    if not order:
        return
    key = PREFIX + "order_occurrence"
    if st.session_state.get(key) not in range(len(order)):
        st.session_state[key] = 0
    selected = st.selectbox("Order occurrence", range(len(order)), key=key,
                            format_func=lambda i: f"{i+1} · {order[i]}")
    columns = st.columns(3)
    for col, label, delta, disabled in zip(columns, ("Move up", "Move down", "Remove"),
                                          (-1, 1, None), (selected == 0, selected == len(order)-1, False)):
        col.button(label, key=PREFIX+"order_"+str(delta), width="stretch", disabled=disabled,
                   on_click=_action_factory(_edit_order), args=(tuple(order), selected, delta))


def execution_issues(content, order, flows):
    return sim_loop.execution_issues(content, order, flows)


def unlock_disabled(state) -> bool:
    """Destructive unlock stays disabled while a headless project is active."""

    return bool(state.get("simulation_headless_project_active", False))


# --- pure inspector helpers --------------------------------------------------------


def occurrence_layers(content, block_id: str) -> list[int]:
    block = _content_block_map(content).get(block_id)
    members = [str(item) for item in getattr(block, "member_agent_ids", ())] if block else []
    agents = _content_agent_map(content)
    return sorted(
        {
            int(layer)
            for member in members or ([block_id] if block else [])
            for layer in getattr(agents.get(member), "layer_ids", ())
        }
    )


def stage_match_rows(model: Mapping[str, Any], flow_id: str, stage_index: int) -> list[dict]:
    """Sorted, exact candidate rows for one flow stage."""

    matches = model.get("stage_matches", {}).get((str(flow_id), int(stage_index)), {})
    order = list(model.get("order", ()))
    rows: list[dict] = []
    for occurrence in sorted(matches):
        match = matches[occurrence]
        rows.append(
            {
                "occurrence": int(occurrence),
                "block_id": order[occurrence] if occurrence < len(order) else "",
                "kind": str(match.get("kind", "")),
                "element_ids": [str(item) for item in match.get("element_ids", ())],
            }
        )
    return rows


def empty_stage_reason(content, model: Mapping[str, Any], flow_id: str, stage_index: int) -> str:
    """Explain an empty candidate set without simulating runtime eligibility."""

    if stage_match_rows(model, flow_id, stage_index):
        return ""
    stages = model.get("flow_stage_specs", {}).get(str(flow_id), ())
    if int(stage_index) >= len(stages):
        return "This flow stage is not part of the current configuration."
    stage = stages[int(stage_index)]
    if stage.get("kind") == "generator":
        generator_id = str(stage.get("generator_id", ""))
        available = any(
            block.block_id == generator_id and block.kind == "generator"
            for block in getattr(content, "blocks", ())
        )
        if not available:
            return "The selected Generator is unavailable in the active content."
        return "The source Generator is not present in the execution order."
    if any(
        _agent_matches_condition(agent.agent_id, dict(stage), content)
        for agent in getattr(content, "agents", ())
    ):
        return "Matching Agents exist, but their execution blocks are not in the execution order."
    return (
        "No active Agents satisfy the layer, type, and specific-Agent "
        "restrictions of this stage."
    )


def member_flow_badges(model: Mapping[str, Any], occurrence: int, member_id: str) -> list[str]:
    """Exact flow stages whose current match includes this member."""

    badges: list[str] = []
    for (flow_id, stage_index), matches in sorted(
        model.get("stage_matches", {}).items(), key=lambda item: (item[0][0], item[0][1])
    ):
        match = matches.get(int(occurrence))
        if match and member_id in {str(item) for item in match.get("element_ids", ())}:
            badges.append(f"{flow_id} · stage {stage_index + 1}")
    return badges


def stage_condition_lines(stage: Mapping[str, Any]) -> list[str]:
    """Exact restriction lines for one parsed stage."""

    if stage.get("kind") == "generator":
        return [f"Generator: {stage.get('generator_id', '')}"]
    lines: list[str] = []
    if stage.get("layer") is not None:
        lines.append(f"Layer {stage['layer']}")
    if stage.get("agent_type"):
        lines.append(f"Agent type: {_display_agent_type(stage['agent_type'])}")
    if stage.get("agent_ids"):
        lines.append("Agents: " + ", ".join(str(item) for item in stage["agent_ids"]))
    if stage.get("color"):
        lines.append(f"Color is {stage['color']}")
    return lines or ["Any Agent (choose a restriction)"]


# --- inspector rendering -----------------------------------------------------------


def _inspect_occurrence(model: Mapping[str, Any], content, occurrence: int, item_id: str) -> None:
    block = _content_block_map(content).get(item_id)
    kind = str(getattr(block, "kind", "unknown")) if block is not None else "unknown"
    st.subheader(item_id)
    st.caption(f"POSITION {occurrence + 1} · {kind.upper()}")
    layers = occurrence_layers(content, item_id)
    st.write("Layers:", ", ".join(str(layer) for layer in layers) or "—")
    frozen = model.get("frozen_plan")
    if kind == "unknown":
        st.caption("Unknown execution tag; it will not appear in the locked plan.")
    members = (_block_agent_ids(item_id, content) or [item_id])
    if frozen and occurrence < len(frozen):
        members = list(frozen[occurrence].get("element_ids", []))
    agents = _content_agent_map(content)
    for member in members:
        st.write(member)
        agent = agents.get(member)
        if agent is not None:
            st.caption("Agent type: " + (agent.agent_type or "Unassigned"))
        badges = member_flow_badges(model, occurrence, member)
        st.caption(" · ".join(badges) if badges else "No applicable flow stages")


def _inspect_stage(model: Mapping[str, Any], content, flow_id: str, stage_index: int) -> None:
    stages = model.get("flow_stage_specs", {}).get(flow_id, ())
    if stage_index < 0 or stage_index >= len(stages):
        st.caption("This flow stage is not part of the current configuration.")
        return
    stage = stages[stage_index]
    st.write(f"Stage {stage_index + 1} · " + " · ".join(stage_condition_lines(stage)))
    raw_flows = model.get("raw_flows", ())
    raw_stage: Any = stage
    for flow in raw_flows:
        if str(flow.get("flow_id", "")).strip() == flow_id:
            raw_stages = list(flow.get("stages", []) or [])
            if stage_index < len(raw_stages):
                raw_stage = raw_stages[stage_index]
            break
    st.json(raw_stage)
    rows = stage_match_rows(model, flow_id, stage_index)
    if not rows:
        st.info(empty_stage_reason(content, model, flow_id, stage_index))
    for row in rows:
        st.write(f"Position {row['occurrence'] + 1} · {row['block_id']}")
        if row["kind"] == "generator":
            st.caption("Generator: " + ", ".join(row["element_ids"]))
        else:
            st.caption("Matching Agents: " + ", ".join(row["element_ids"]))
    if stage.get("color"):
        st.caption(f"Requires colour {stage['color']}")


def _remaining_stages(stages, current: int) -> None:
    others = [(index, stage) for index, stage in enumerate(stages) if index != current]
    if not others:
        return
    st.markdown("**Remaining stages**")
    for index, stage in others:
        st.caption(f"Stage {index + 1} · " + " · ".join(stage_condition_lines(stage)))


def _frozen_members(plan: Mapping[str, Any], owner: str, occurrence: int) -> list[str] | None:
    scope = plan["outside"] if owner == xs.OUTSIDE else plan.get("structures", {}).get(owner, {})
    frozen = scope.get("frozen")
    if frozen and occurrence < len(frozen):
        return [str(item) for item in frozen[occurrence].get("element_ids", []) or []]
    return None


def render_structured_inspector(model: Mapping[str, Any], content, selected) -> None:
    """Members, stage criteria and payload, candidate matches and remaining stages."""
    kind, item_id, occurrence, _, _, owner, section_occurrence = selected
    scope = model["scopes"][owner]
    plan = model["plan"]
    where = owner if section_occurrence < 0 else f"{owner} · section at Outside {section_occurrence + 1}"
    st.subheader(str(item_id))
    if kind == layout.BLOCK:
        token = scope["order"][occurrence]
        st.caption(f"POSITION {occurrence + 1} · {where}".upper())
        step = plan.get("steps", {}).get(owner, {}).get(token)
        members = _frozen_members(plan, owner, occurrence)
        if members is None:
            members = list(step.get("element_ids", [])) if step else (_block_agent_ids(token, content) or [token])
        if step:
            st.write(xs.token_label({}, content, token) if step.get("type") != "abm_push"
                     else "Snapshot push")
        if model["plan"]["outside"].get("frozen") and kind == layout.BLOCK:
            st.caption("Members as frozen at lock")
        agents = _content_agent_map(content)
        for member in members:
            st.write(member)
            agent = agents.get(member)
            if agent is not None:
                st.caption("Agent type: " + (agent.agent_type or "Unassigned"))
            badges = [
                f"{flow_id} · stage {stage_index + 1}"
                for (flow_id, stage_index), matches in sorted(scope["matches"].items())
                if member in {str(e) for e in matches.get(occurrence, {}).get("element_ids", ())}
            ]
            st.caption(" · ".join(badges) if badges else "No applicable flow stages")
        return
    stages = scope["stage_specs"].get(item_id, [])
    if occurrence >= len(stages):
        st.caption("This flow stage is not part of the current configuration.")
        return
    stage = stages[occurrence]
    st.caption(f"STAGE {occurrence + 1} OF {len(stages)} · {where}".upper())
    owner_label = scope.get("stage_owners", {}).get((item_id, occurrence))
    st.write(" · ".join(stage_condition_lines(stage)) + (f" · {owner_label}" if owner_label else ""))
    raw = next((flow for flow in scope["flows"] if str(flow.get("flow_id", "")).strip() == item_id), {})
    raw_stages = list(raw.get("stages", []) or [])
    st.json(raw_stages[occurrence] if occurrence < len(raw_stages) else stage)
    st.markdown("**Candidate matches**")
    local = scope["matches"].get((item_id, occurrence), {})
    cross = scope.get("cross", {}).get((item_id, occurrence), {})
    if not local and not cross:
        eligible = scope["eligible"].get((item_id, occurrence), [])
        if eligible:
            st.caption("Eligible elements without a regular occurrence: " + ", ".join(map(str, eligible)))
        else:
            st.caption("No elements match this stage in its permitted scopes.")
    for position in sorted(local):
        st.caption(f"{owner} position {position + 1} · {scope['order'][position]} · "
                   + ", ".join(str(e) for e in local[position].get("element_ids", ())))
    outside_order = model["scopes"][xs.OUTSIDE]["order"]
    for position in sorted(cross):
        st.caption(f"Outside position {position + 1} · {outside_order[position]} · "
                   + ", ".join(str(e) for e in cross[position].get("element_ids", ())))
    _remaining_stages(stages, occurrence)


def render_execution_inspector(content, *, locked: bool, surface: str = "main", plan=None) -> None:
    """Exact occurrence/stage/flow inspection for the Full view details panel."""

    if plan is not None and canvas.structure_layout_needed(plan):
        model = canvas.cached_structured_model(content, plan)
        st.subheader("Execution inspector")
        selected = st.session_state.get(canvas.SELECTION_KEY)
        if not layout.valid_selection(model, selected):
            st.caption("Select an execution occurrence or flow stage to inspect it.")
            return
        render_structured_inspector(model, content, tuple(selected))
        return
    order, flows = (
        canvas.locked_canvas_inputs() if locked else canvas.draft_canvas_inputs()
    )
    model = canvas.cached_execution_model(content, order, flows)
    st.subheader("Execution inspector")
    selected = st.session_state.get(canvas.SELECTION_KEY)
    if not layout.valid_selection(model, selected):
        st.session_state.pop(canvas.SELECTION_KEY, None)
        st.caption("Select an execution occurrence or flow stage to inspect it.")
        return
    kind, item_id, occurrence = str(selected[0]), str(selected[1]), int(selected[2])
    if kind == layout.BLOCK:
        _inspect_occurrence(model, content, occurrence, item_id)
        return
    st.subheader(item_id)
    stage_count = len(model.get("flow_stage_specs", {}).get(item_id, ()))
    st.caption(f"SELECTED STAGE {occurrence + 1} OF {stage_count}")
    _inspect_stage(model, content, item_id, occurrence)
    _remaining_stages(model.get("flow_stage_specs", {}).get(item_id, ()), occurrence)


def _plan_flow_groups(plan) -> list[tuple[str, list]]:
    """(scope, saved flows) for Outside then each structure, in plan order."""
    groups = [(xs.OUTSIDE, list(plan["outside"].get("flows") or []))]
    groups += [(sid, list(scope.get("flows") or [])) for sid, scope in plan.get("structures", {}).items()]
    return groups


def render_conditional_flows_readonly(*, locked: bool, plan=None) -> None:
    """Read-only conditional flows for the right column.

    While locked it lists the frozen native flows; while a run is active or
    its status is unavailable it lists the current draft flows. A structured
    plan lists every scope's flows under its scope name. Everything reads the
    canonical keys through the canvas input helpers, so no authoring draft is
    mutated.
    """

    if plan is not None:
        groups = [(scope, flows) for scope, flows in _plan_flow_groups(plan) if flows]
    else:
        _, flows = (
            canvas.locked_canvas_inputs() if locked else canvas.draft_canvas_inputs()
        )
        groups = [(None, list(flows))] if flows else []
    render_read_only_badge("Read only" if locked else RUN_READ_ONLY_LABEL)
    if not groups:
        st.caption("No conditional flows are saved.")
        return
    for scope, flows in groups:
        if scope is not None:
            st.markdown(f"**{scope}**")
        for flow in flows:
            with st.container(border=True):
                st.markdown("**" + _flow_label(flow) + "**")
                for stage_index, stage in enumerate(_parsed_flow_stages(flow)):
                    st.write(
                        f"Stage {stage_index + 1} · "
                        + " · ".join(stage_condition_lines(stage))
                    )


# --- workspace fragment ------------------------------------------------------------

CANVAS_FRAGMENT_KEY = "simulation_execution_canvas"
STEP0_OPEN_KEY = PREFIX + "step0_open"


def _open_step0() -> None:
    st.session_state[STEP0_OPEN_KEY] = True


def _close_step0() -> None:
    st.session_state[STEP0_OPEN_KEY] = False


def step0_preview(content, *, locked: bool, build_locked_step0: Callable | None = None) -> dict:
    """Build the same locked payload as Run, or preview the editable execution fields."""
    if locked:
        if build_locked_step0 is None:
            raise ValueError("The full Step 0 plan requires the simulation dashboard.")
        return build_locked_step0()
    return xs.draft_step_0_fields(st.session_state, content)


@st.dialog("Step 0 execution plan", width="large", on_dismiss=_close_step0)
def _step0_dialog(content, locked: bool, build_locked_step0: Callable | None) -> None:
    if not st.session_state.get(STEP0_OPEN_KEY):
        st.rerun()
    st.caption("Frozen at lock" if locked else "Draft · cluster member order is randomized at lock")
    try:
        plan = step0_preview(content, locked=locked, build_locked_step0=build_locked_step0)
    except ValueError as exc:
        st.error(str(exc))
    else:
        payload = json.dumps(plan, ensure_ascii=False, indent=2)
        st.json(payload)
        st.download_button("Download JSON", payload, file_name="step_0_plan.json" if locked else "execution_draft.json",
                           mime="application/json", on_click="ignore", key=PREFIX + "step0_download")
    st.button("Close", key=PREFIX + "step0_close", on_click=_close_step0)


def _render_header(content, *, locked: bool, build_locked_step0: Callable | None) -> None:
    with st.container(key="preview_execution_header"):
        title, status = st.columns([7, 3], vertical_alignment="center")
        with title:
            st.subheader("Conditional Execution")
        with status:
            with st.container(horizontal=True, horizontal_alignment="right", key="preview_execution_header_status"):
                st.badge("Locked" if locked else "Draft", color="green" if locked else "gray")
                st.button("View Step 0", key=PREFIX + "step0", on_click=_open_step0)
    if st.session_state.get(STEP0_OPEN_KEY):
        _step0_dialog(content, locked, build_locked_step0)


@st.fragment(key=CANVAS_FRAGMENT_KEY)
def _render_canvas(content, order, flows, locked: bool, plan=None) -> None:
    """Zoom, fit, reset, selection and Full view rerun only this fragment."""
    counters.bump("canvas_runs")
    canvas.render_execution_canvas(
        content,
        order=list(order),
        flows=list(flows),
        locked=locked,
        plan=plan,
    )


def _canvas_plan(content, *, locked: bool):
    state = st.session_state
    if locked:
        steps = state.get("locked_execution_plan") or []
        structured = state.get(xs.LOCKED_STRUCTURES_KEY) or any(
            isinstance(step, Mapping) and step.get("type") != "element_cycle" for step in steps
        )
        return xs.plan_input(state, content, locked=True) if structured else None
    return xs.plan_input(state, content, locked=False) if xs.has_design(state) else None


@st.fragment(key=FRAGMENT_KEY)
def render_execution_workspace(
    content: SimLoopContent,
    *,
    navigation,
    synchronize,
    configuration_fragment_key: str | None = None,
    build_locked_step0: Callable | None = None,
) -> None:
    """Heading row, structure toolbar, then the 4:5:4 workspace: regular
    execution left, canvas middle, conditional flows right."""

    counters.bump("workspace_runs")
    synchronize()
    from simulation_engine.interface_designs.dashboard_preview import retain_editor_values

    retain_editor_values()
    reconcile_execution_context(st.session_state)
    ensure_sim_loop_config_state()
    with configuration_render_context(FRAGMENT_KEY, check_idle=synchronize):
        _consume_action(content)
        _consume_sim_loop_full_rerun_request()
        flush_configuration_refresh()
        gate = workspace_gate(st.session_state)
        locked = bool(st.session_state.get("sim_loop_locked"))
        running = unlock_disabled(st.session_state)
        if not gate:
            _render_header(content, locked=locked, build_locked_step0=build_locked_step0)
            registry = st.session_state.get(xs.LOCKED_STRUCTURES_KEY) or {}
            if locked and registry:
                options = [xs.OUTSIDE, *registry]
                if st.session_state.get(canvas.LOCKED_SCOPE_KEY) not in options:
                    initial = xs.active_scope(st.session_state)
                    st.session_state[canvas.LOCKED_SCOPE_KEY] = initial if initial in options else xs.OUTSIDE
                st.selectbox("Editing", options, key=canvas.LOCKED_SCOPE_KEY)
            elif not locked:
                controls.render_toolbar(content, editable=not running)
        scope = xs.active_scope(st.session_state)
        structured = xs.has_design(st.session_state)
        with st.container(key="preview_execution_columns"):
            left, middle, right = st.columns([4, 5, 4], gap="small")
            if not gate:
                # Rendered first so the heading stays above the builder that
                # the left column's controls pass routes into this column.
                with right:
                    st.subheader("Conditional Flows")
            with left:
                navigation()
                if gate:
                    render_prerequisite(gate, f"Lock {gate} to continue.")
                    return
                st.subheader("Regular Execution")
                if locked:
                    locked_flows = list(
                        normalize_conditional_execution_config(
                            st.session_state.get(
                                "locked_conditional_execution", {"flows": []}
                            )
                        ).get("flows", [])
                    )
                    plan = list(st.session_state.get("locked_execution_plan") or [])
                    structures = st.session_state.get(xs.LOCKED_STRUCTURES_KEY) or {}
                    flow_count = len(locked_flows) + sum(
                        len(normalize_conditional_execution_config(
                            definition.get("conditional_execution") or {"flows": []}
                        ).get("flows", []))
                        for definition in structures.values()
                    )
                    render_locked_summary(
                        metrics_line(
                            f"{len(plan)} stages",
                            f"{flow_count} conditional flows",
                            f"{len(structures)} structures" if structures else "",
                        )
                    )
                    if structures:
                        inspected = st.session_state.get(canvas.LOCKED_SCOPE_KEY, xs.OUTSIDE)
                        definition = structures.get(inspected)
                        steps = definition["execution_plan"] if definition is not None else plan
                        st.markdown(f"**{inspected} order**")
                        if definition is not None:
                            st.caption("Initially active" if definition.get("initial_active", True) else "Initially inactive")
                        else:
                            settings = st.session_state.get(xs.LOCKED_STRUCTURE_EXECUTION_KEY) or {}
                            st.caption(f"Max concurrent LLM calls: {settings.get('max_in_flight_llm_calls', 2)}")
                        for pos, step in enumerate(steps, 1):
                            targets = step.get("structure_ids") or step.get("element_ids") or []
                            st.text(f"{pos} · {step['step_id']}" + (" · " + ", ".join(map(str, targets)) if targets else ""))
                    note = st.session_state.get(xs.LOCK_NOTE_KEY)
                    if note:
                        st.caption(note)
                    # Retaining unlock with its callback-side active guard;
                    # the button mirrors the native disabled state.
                    st.button(
                        "Unlock Simulation Loop",
                        key="unlock_sim_loop_btn",
                        width="stretch",
                        on_click=_action_factory(_on_sim_loop_unlock_and_sync),
                        args=(None,),
                        disabled=unlock_disabled(st.session_state),
                    )
                    order, flows = canvas.locked_canvas_inputs()
                elif running:
                    render_read_only_badge(RUN_READ_ONLY_LABEL)
                    order, flows = canvas.draft_canvas_inputs()
                else:
                    if structured:
                        controls.render_membership(content)
                    view_content = xs.scope_content(st.session_state, content, scope) if structured else content
                    # Resolve the renderer on the module because a hot reload can
                    # replace it while this workspace remains imported.
                    order, _ = sim_loop._render_sim_loop_unlocked_controls(
                        view_content,
                        configuration_fragment_key=None,
                        callback_factory=_action_factory, show_technical_plan=False,
                        order_controls=controls.render_order_controls(content),
                        conditional_target=right,
                        allow_expanders=False,
                        reconcile=controls.typed_reconcile(content),
                        render_order_input=controls.render_order_input,
                        render_conditional=lambda: controls.render_conditional_editor(content),
                        lock_control=controls.render_lock_control(content),
                        token_label=(lambda token: xs.token_label(st.session_state, content, token)) if structured else None,
                    )
                    _, flows = canvas.draft_canvas_inputs()
                    flush_configuration_refresh()
            plan = _canvas_plan(content, locked=locked)
            with middle:
                _render_canvas(content, list(order), list(flows), locked, plan)
            with right:
                if locked or running:
                    render_conditional_flows_readonly(locked=locked, plan=plan)
