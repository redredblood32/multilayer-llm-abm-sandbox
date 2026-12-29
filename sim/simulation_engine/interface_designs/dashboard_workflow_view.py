"""Opt-in dashboard navigation over canonical production locks.

This module owns presentation routes only. It does not replace runtime readiness,
compile policies, publish descriptors, dispatch simulations, or persist designs.
"""
from __future__ import annotations

from collections.abc import Callable
import streamlit as st

STAGES = ('Parameters', 'Spawn & Color', 'LLM Models', 'Exposure & Lifecycle',
          'Conditional Execution', 'Run')
STAGE_KEY = 'preview_workflow_stage'
PREFIX = 'preview_workflow_'
LOCKS = ('is_network_locked', 'grid_lock', 'abm_spawn_design_locked',
         'abm_design_locked', 'llm_locked', 'exposure_locked',
         'lifecycle_locked', 'sim_loop_locked')
# Presentation hierarchy over the unchanged internal stages. Only ABM has
# subtabs; LLM Models and Run are main routes named after their stage.
VIEW_KEY = 'simulation_dashboard_view'  # dashboard_preview.VIEW_KEY
ABM_STAGES = (STAGES[0], STAGES[1], STAGES[3], STAGES[4])
MAIN_ROUTES = ('Layer view', 'ABM view', STAGES[2], STAGES[5])
ABM_MEMORY_KEY = PREFIX + 'abm_stage'
DISPLAY_NAMES = {STAGES[1]: 'Spawn & Colour', STAGES[3]: 'Lifecycle & Exposure',
                 STAGES[4]: 'Execution'}


def display_name(stage):
    return DISPLAY_NAMES.get(stage, stage)


def main_route(stage):
    return 'ABM view' if stage in ABM_STAGES else stage


def lock_signature(state):
    return tuple(bool(state.get(key)) for key in LOCKS)


def available_stages(state):
    """Resolve each dependency independently; retain locked views for inspection."""
    active = bool(state.get('simulation_headless_project_active'))
    abm = bool(state.get('abm_design_locked'))
    policy_progress = bool(state.get('exposure_locked') or state.get('lifecycle_locked'))
    execution = bool(state.get('sim_loop_locked'))
    available = {STAGES[0], STAGES[1]}
    if abm or policy_progress or execution or active or state.get('llm_locked') or state.get('provider_locked'):
        available.add(STAGES[2])
    if abm or policy_progress or execution or active:
        available.add(STAGES[3])
    if (abm and state.get('is_network_locked')) or execution or active:
        available.add(STAGES[4])
    # A frozen loop can be inspected without models, but launching still
    # requires the complete design. Native Run readiness validates payloads.
    if active or (all(lock_signature(state)) and state.get('provider_locked')):
        available.add(STAGES[5])
    return tuple(stage for stage in STAGES if stage in available)


def llm_unlock_blocked(state):
    """ABM locks preserve their design while models are independently edited."""
    return bool(state.get('simulation_headless_project_active'))


def abm_unlock_blocked(state):
    return bool(state.get('simulation_headless_project_active') or any(
        state.get(key) for key in ('llm_locked', 'provider_locked', 'exposure_locked',
                                  'lifecycle_locked', 'sim_loop_locked')))


def action_generation(state):
    return (state.get('active_simulation_project_id'), state.get('active_run_id'),
            state.get('locked_grid_size'), state.get('locked_subgrid_size'),
            state.get('abm_authoring_mode'))


def next_incomplete_stage(state):
    if not (state.get('is_network_locked') and state.get('grid_lock')): return STAGES[0]
    if not (state.get('abm_spawn_design_locked') and state.get('abm_design_locked')): return STAGES[1]
    if not (state.get('exposure_locked') and state.get('lifecycle_locked')): return STAGES[3]
    if not state.get('sim_loop_locked'): return STAGES[4]
    if not (state.get('llm_locked') and state.get('provider_locked')): return STAGES[2]
    return STAGES[5]


def reconcile_navigation(state):
    """Retain manual navigation; clamp invalid routes after resets/restoration.

    Returns whether the selected route or the set of available stages
    changed, i.e. whether the navigation rows are stale. Only UI keys are modified.
    Canonical locks and restored payloads are never fabricated or discarded.
    """
    generation = (state.get('active_simulation_project_id'), state.get('active_run_id'))
    previous_generation = state.get(PREFIX+'generation')
    old = state.get(PREFIX+'locks')
    previous_available = state.get(PREFIX+'available')
    # Same rule as dashboard_preview.reconcile_draft_generation: binding the
    # first run (project unchanged, previous run None) is not a replacement,
    # so the manual route and ABM memory survive it.
    if previous_generation is not None and previous_generation != generation and (
        previous_generation[0] != generation[0] or previous_generation[1] is not None
    ):
        old = None
        previous_available = None
        for key in list(state):
            if str(key).startswith(PREFIX): state.pop(key, None)
    current = lock_signature(state)
    before = (state.get(STAGE_KEY), state.get(VIEW_KEY))
    available = available_stages(state)
    if state.get(VIEW_KEY, MAIN_ROUTES[0]) not in MAIN_ROUTES:
        # The retired Configuration route (or any unknown value) opens ABM view.
        state[VIEW_KEY] = 'ABM view'
    if state.get(ABM_MEMORY_KEY) not in ABM_STAGES:
        # Seed memory once, e.g. after a hot reload into an ABM substage.
        stage = state.get(STAGE_KEY)
        state[ABM_MEMORY_KEY] = stage if stage in ABM_STAGES and stage in available else STAGES[0]
    if state.get(STAGE_KEY) not in available:
        route(state, next_incomplete_stage(state), keep_layer=True)
    elif state.get(VIEW_KEY, MAIN_ROUTES[0]) != MAIN_ROUTES[0]:
        # The internal stage decides the main route. This also migrates
        # sessions that showed LLM Models or Run inside ABM view.
        route(state, state[STAGE_KEY])
    if previous_available is None and old is not None:
        # Migrate sessions created before availability was tracked separately.
        previous_available = available_stages({
            **dict(zip(LOCKS, old)),
            'provider_locked': state.get('provider_locked'),
            'simulation_headless_project_active': state.get('simulation_headless_project_active'),
        })
    state[PREFIX+'generation'] = generation
    state[PREFIX+'locks'] = current
    state[PREFIX+'available'] = available
    # A tab that opened or closed must remount the rows above a nested editor
    # fragment even when the selected route itself is unchanged. The previous
    # availability also captures provider and worker changes without moving tabs.
    return before != (state.get(STAGE_KEY), state.get(VIEW_KEY)) or (
        previous_available is not None and available != tuple(previous_available))


def remembered_abm_stage(state):
    """Last ABM subtab, or the nearest earlier one still available."""
    available = available_stages(state)
    memory = state.get(ABM_MEMORY_KEY)
    if memory not in ABM_STAGES:
        return STAGES[0]
    for stage in reversed(ABM_STAGES[:ABM_STAGES.index(memory) + 1]):
        if stage in available:
            return stage
    return STAGES[0]


def route(state, destination, *, keep_layer=False):
    """The one writer of the main route, workflow stage and ABM memory.

    ``destination`` is a main route or an internal stage; callers check
    availability. Layer view keeps the previous stage. ``keep_layer`` lets
    an automatic clamp update the stage without leaving Layer view. Leaving
    a route discards its queued, not yet consumed canvas/commit actions so
    they never replay on return; native owners recheck anything they run.
    """
    before = (state.get(STAGE_KEY), state.get(VIEW_KEY))
    if destination == MAIN_ROUTES[0]:
        state[VIEW_KEY] = destination
    else:
        if destination == MAIN_ROUTES[1]:
            destination = remembered_abm_stage(state)
        state[STAGE_KEY] = destination
        if destination in ABM_STAGES:
            state[ABM_MEMORY_KEY] = destination
        if not (keep_layer and state.get(VIEW_KEY, MAIN_ROUTES[0]) == MAIN_ROUTES[0]):
            state[VIEW_KEY] = main_route(destination)
    if before != (state.get(STAGE_KEY), state.get(VIEW_KEY)):
        discard_pending_actions(state)


# Deferred one-shot actions queued by the ABM canvas and Execution controls.
PENDING_ACTION_KEYS = ('preview_abm_pending', 'preview_execution_pending', '_native_execution_pending')


def discard_pending_actions(state):
    for key in PENDING_ACTION_KEYS:
        state.pop(key, None)
    # Navigation never creates a checkpoint: an unconsumed click is dropped.
    from simulation_engine.interface_designs.authoring_checkpoint_contract import CHECKPOINT_REQUEST_KEY
    request = state.get(CHECKPOINT_REQUEST_KEY)
    if isinstance(request, dict) and request.get('status') == 'saving':
        state.pop(CHECKPOINT_REQUEST_KEY, None)


def main_route_available(state, destination):
    """Layer and ABM are always reachable; LLM Models and Run follow available_stages."""
    return destination in MAIN_ROUTES[:2] or destination in available_stages(state)


def current_route(state):
    """(main route, ABM stage or None): the unit one dashboard transition covers."""
    view = state.get(VIEW_KEY, MAIN_ROUTES[0])
    return (view, state.get(STAGE_KEY) if view == MAIN_ROUTES[1] else None)


def route_label(target):
    view, stage = target
    return display_name(stage) if view == MAIN_ROUTES[1] and stage else view


def _select_stage(stage, previous=None, force=False):
    from simulation_engine.interface_designs.dashboard_preview import retain_editor_values, FRAGMENT_KEY
    from simulation_engine.interface_designs import dashboard_transition_view as transition
    retain_editor_values()
    if stage not in available_stages(st.session_state): return
    source = current_route(st.session_state)
    route(st.session_state, stage)
    st.session_state.pop('preview_abm_pending', None)
    st.session_state.pop('preview_execution_selection', None)
    transition.request(st.session_state, previous or source,
                       current_route(st.session_state), force=force)
    st.rerun(FRAGMENT_KEY)


def _select_main_route(destination, previous=None, force=False):
    from simulation_engine.interface_designs import dashboard_preview as shell
    from simulation_engine.interface_designs import dashboard_transition_view as transition
    shell._route_changed()
    if not main_route_available(st.session_state, destination): return
    source = current_route(st.session_state)
    stage = st.session_state.get(STAGE_KEY)
    route(st.session_state, destination)
    st.session_state.pop('preview_abm_pending', None)
    if st.session_state.get(STAGE_KEY) != stage:
        st.session_state.pop('preview_execution_selection', None)
    transition.request(st.session_state, previous or source,
                       current_route(st.session_state), force=force)
    st.rerun(shell.FRAGMENT_KEY)


def open_route(target, previous):
    """Failure recovery (Try again / Return) through the guarded tab callbacks.

    A destination that is no longer available falls back to Layer view.
    """
    view, stage = target
    state = st.session_state
    if view == MAIN_ROUTES[1] and stage in ABM_STAGES and stage in available_stages(state):
        _select_stage(stage, previous, True)
    elif view != MAIN_ROUTES[1] and main_route_available(state, view):
        _select_main_route(view, previous, True)
    else:
        _select_main_route(MAIN_ROUTES[0], previous, True)


# Container keys are CSS hooks only; they hold no session state.
WORKSPACE_NAVIGATION_KEY = 'preview_workspace_navigation'
STAGE_NAVIGATION_KEY = 'preview_stage_navigation'
CHECKPOINT_KEY = 'preview_navigation_checkpoint'
# The native prerequisite of each stage, as encoded by available_stages.
_PREREQUISITES = {
    STAGES[2]: 'ABM Design is locked',
    STAGES[3]: 'Spawn & Colour is locked',
    STAGES[4]: 'Network and ABM Design are locked',
    STAGES[5]: 'Lifecycle, Exposure, Execution, LLM Configuration and the provider are locked',
}


def unavailable_reason(stage):
    """Help for a stage outside available_stages; text only, no lock logic."""
    return f'{display_name(stage)} opens after {_PREREQUISITES[stage]}.'


def checkpoint_origin(state):
    """Display name of the active page, as checkpoint names and toasts spell it."""
    view = state.get(VIEW_KEY, MAIN_ROUTES[0])
    if view == MAIN_ROUTES[0]:
        return MAIN_ROUTES[0]
    if view == MAIN_ROUTES[1]:
        stage = state.get(STAGE_KEY)
        return display_name(stage if stage in ABM_STAGES else remembered_abm_stage(state))
    return display_name(view)


def _render_tab(label, *, key, selected, enabled, reason, on_click, args):
    st.button(label, key=key, width='content',
              type='primary' if selected else 'secondary', disabled=not enabled,
              help=None if enabled else reason, on_click=on_click, args=args)


def render_workspace_navigation():
    """Main tab row, mounted once by the shell above every column layout.

    The page's one Update checkpoint action sits at the right end of this
    row on every route, outside the tab row so the tab styling never
    reaches it.
    """
    from simulation_engine.interface_designs.checkpoint_action_view import render_checkpoint_action
    view = st.session_state.get(VIEW_KEY)
    with st.container(key=WORKSPACE_NAVIGATION_KEY):
        with st.container(horizontal=True, vertical_alignment='top', gap='small',
                          key=WORKSPACE_NAVIGATION_KEY+'_bar'):
            with st.container(horizontal=True, gap=12, width='stretch',
                              key=WORKSPACE_NAVIGATION_KEY+'_row'):
                for index, destination in enumerate(MAIN_ROUTES):
                    enabled = main_route_available(st.session_state, destination)
                    _render_tab(destination, key=PREFIX+'main_'+str(index),
                                selected=view == destination, enabled=enabled,
                                reason=None if enabled else unavailable_reason(destination),
                                on_click=_select_main_route, args=(destination,))
            with st.container(width='content', horizontal_alignment='right',
                              key=CHECKPOINT_KEY):
                render_checkpoint_action(origin_page=checkpoint_origin(st.session_state))


def render_stage_navigation():
    """ABM subtab row above the stage columns.

    Every ABM stage is shown; those outside available_stages are disabled.
    The other main routes have no subtabs.
    """
    if st.session_state.get(VIEW_KEY) == MAIN_ROUTES[1]:
        available = available_stages(st.session_state)
        selected = st.session_state.get(STAGE_KEY)
        with st.container(key=STAGE_NAVIGATION_KEY):
            with st.container(horizontal=True, gap=8, key=STAGE_NAVIGATION_KEY+'_row'):
                for stage in ABM_STAGES:
                    _render_tab(display_name(stage), key=PREFIX+'nav_'+str(STAGES.index(stage)),
                                selected=selected == stage, enabled=stage in available,
                                reason=None if stage in available else unavailable_reason(stage),
                                on_click=_select_stage, args=(stage,))


def _no_navigation():
    """Children keep their navigation parameter; the owner mounts it above them."""


def render_workflow(*, synchronize: Callable[[],None], execution_content: Callable,
                    run_view: Callable[...,None], build_locked_step0: Callable | None = None):
    """Mount only the selected stage, with native owners injected by the page."""
    from simulation_engine.interface_designs import dashboard_preview as shell
    def sync():
        available = available_stages(st.session_state)
        synchronize()
        changed = reconcile_navigation(st.session_state)
        if changed or available != available_stages(st.session_state):
            # A lock/reset, or a native status change that opens or closes a
            # tab, is a dependency boundary, not a routine field edit.
            st.rerun()
    sync()
    render_stage_navigation()
    stage=st.session_state.get(STAGE_KEY,STAGES[0])
    if stage in STAGES[:2]:
        from simulation_engine.interface_designs.abm_workspace_view import render_abm_workspace
        render_abm_workspace(navigation=_no_navigation,synchronize=sync,
                             workflow_stage=stage)
    elif stage==STAGES[2]:
        from simulation_engine.interface_designs.llm_workspace_view import render_llm_workspace
        render_llm_workspace(navigation=_no_navigation,synchronize=sync)
    elif stage==STAGES[3]:
        from simulation_engine.interface_designs.policy_workspace_view import render_policy_workspace
        render_policy_workspace(navigation=_no_navigation,synchronize=sync)
    elif stage==STAGES[4]:
        from simulation_engine.interface_designs.execution_workspace_view import render_execution_workspace
        render_execution_workspace(execution_content(),navigation=_no_navigation,
                                   synchronize=sync,configuration_fragment_key=shell.FRAGMENT_KEY,
                                   build_locked_step0=build_locked_step0)
    else:
        _render_run_workspace(navigation=_no_navigation,synchronize=sync,run_view=run_view)


@st.fragment(key='simulation_preview_run')
def _render_run_workspace(*,navigation,synchronize,run_view):
    synchronize()
    with st.container(key='preview_run_columns'):
        controls,output=st.columns([1,3],gap='small')
        with controls: navigation()
        # The native Run interface independently validates every prerequisite
        # and performs its unchanged save-before-launch transaction. Progress
        # sits above Run and every applicable action in the narrow column; the
        # wide column holds live input/response and token usage. Narrow
        # screens stack progress, controls, input, response, counters, chart.
        run_view(launch_controls_container=controls,monitoring_container=output)
