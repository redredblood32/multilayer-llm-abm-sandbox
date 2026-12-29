"""Opt-in ABM presentation over the existing production authoring owners.

This module owns only transient navigation, event contexts and bounded display
caches. Algorithms, saved configurations, snapshots and persistence remain with
abm_grid_design_section and abm_spawn_design. Original rendering is unchanged.

In the Spawn & Color stage the left column holds navigation plus Spawn Design
and its separate Spawn lock, the middle the interactive canvas, and the right
the complete Color Design block with the ABM lock. The grid inspector remains
Parameters-stage presentation.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import streamlit as st

from simulation_engine.interface_designs import abm_grid_design_section as design
from simulation_engine.interface_designs import abm_spawn_design as spawn
from simulation_engine.interface_designs.ui_feedback import (
    RUN_READ_ONLY_LABEL,
    render_read_only_badge,
)
from simulation_engine.interface_designs.configuration_fragment_routing import (
    configuration_render_context, flush_configuration_refresh,
    request_configuration_refresh,
)
from simulation_engine.interface_designs.lock_flow import (
    abm_progress_is_locked, abm_design_unlock_is_blocked,
)

FRAGMENT_KEY = 'simulation_abm_preview'
PREFIX = 'preview_abm_'
# Invalidate figures that baked in selection outlines or per-tile annotations.
_FIGURE_CACHE_REVISION = 4
_UNSAVED_DP_GRID_ISSUE = 'Save every decision-point grid before locking ABM Design.'


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def reconcile_context(state):
    """Clear disposable UI after geometry, mode or project replacement."""
    generation = (state.get('active_simulation_project_id'), state.get('active_run_id'),
                  state.get('grid_lock'), state.get('locked_grid_size'),
                  state.get('locked_subgrid_size'), state.get('abm_authoring_mode'))
    previous = state.get(PREFIX + 'generation')
    if previous is not None and previous != generation:
        for key in list(state):
            if str(key).startswith(PREFIX):
                state.pop(key, None)
    state[PREFIX + 'generation'] = generation


def canvas_context(state):
    if state.get('preview_workflow_stage') not in (None, 'Spawn & Color'):
        return 'inspection', None
    if state.get(PREFIX + 'stage', 'Parameters') != 'Spawn & Color':
        return 'inspection', None
    if not state.get('abm_spawn_design_locked'):
        return 'inspection', None
    if design._is_spread_mode(state.get('abm_authoring_mode')):
        return ('result' if state.get(PREFIX + 'spread_view') == 'Spread Result' else 'seed'), None
    points = state.get('decision_points', [])
    ids = [str(dp['id']) for dp in points]
    selected = str(state.get(PREFIX + 'dp_id', ids[0] if ids else ''))
    return 'manual', selected if selected in ids else (ids[0] if ids else None)


def event_token(state):
    context, dp_id = canvas_context(state)
    return _digest((state.get(PREFIX + 'generation'), context, dp_id,
        state.get('is_network_locked'), state.get('abm_spawn_design_locked'),
        state.get('abm_design_locked'), state.get('simulation_headless_project_active'),
        state.get('dp_colors'), state.get('spread_abm_seed_state'),
        state.get('abm_spawn_initial_positions'), state.get('abm_spawn_layer_drafts'),
        sorted((str(k), str(v.get('id',k)), str(v.get('agent_type',''))) for k,v in state.get('agent_descriptors',{}).items()),
        state.get('spread_abm_crawl_colors_ordered'),
        [dp['id'] for dp in state.get('decision_points', [])]))


def consume_pending_event(state):
    from simulation_engine.interface_designs.abm_canvas_view import apply_canvas_event
    pending = state.pop(PREFIX + 'pending', None)
    if not pending or not state.get('grid_lock'):
        return False
    grid, subgrid = int(state['locked_grid_size']), int(state['locked_subgrid_size'])
    context, dp_id = canvas_context(state)
    locked = bool(state.get('abm_design_locked') or state.get('simulation_headless_project_active') or not state.get('is_network_locked'))
    if context == 'seed':
        state[PREFIX + 'seed_selection'] = design.seed_subgrid_ids_from_seed_state(state.get('spread_abm_seed_state', {}))
    changed = apply_canvas_event(state, pending, context=context,
        context_token=event_token(state), dp_id=dp_id,
        total_subgrids=design.total_subgrids_for_geometry(grid, subgrid), locked=locked)
    if pending.get('context_token') == event_token(state) and pending.get('agent_id'):
        state[PREFIX + 'locate'] = pending['agent_id']
    if changed and context == 'seed' and not locked:
        state['spread_abm_seed_state'] = design.seed_state_from_seed_ids(
            (grid // subgrid) ** 2, state.get(PREFIX + 'seed_selection', []))
    return changed


def inspect_canvas_event(state, event, *, expected_token):
    """Share inspection across workspaces without touching authoring selections."""
    if expected_token != event_token(state):
        return False
    ids = event.get('selected_ids', [])
    if ids:
        state[PREFIX+'inspected_subgrid'] = ids[-1]
    agent = event.get('agent_id')
    if agent:
        state[PREFIX+'inspected_agent'] = agent
        state[PREFIX+'locate'] = agent
    return bool(ids or agent)


def cached_generation(*, layer_specs, configs, grid_size, subgrid_size, cell_capacity):
    """One detached session-local preview; lock still recomputes natively."""
    state = st.session_state
    seed = int(state.get('abm_spawn_seed', spawn.DEFAULT_SPAWN_SEED))
    key = _digest((layer_specs, configs, grid_size, subgrid_size, cell_capacity, seed))
    cache = state.get(PREFIX + 'spawn_cache')
    if not cache or cache[0] != key:
        generation = spawn.generate_initial_positions(layer_specs, configs,
            grid_size=grid_size, subgrid_size=subgrid_size, cell_capacity=cell_capacity, seed=seed)
        state[PREFIX + 'spawn_cache'] = (key, deepcopy(generation))
    return deepcopy(state[PREFIX + 'spawn_cache'][1])


def preview_lock_issue(state):
    """Preview-only completeness gates; native payload validation still runs."""
    if not state.get('abm_spawn_design_locked'):
        return 'Lock Spawn Design before locking ABM Design.'
    if not design._is_spread_mode(state.get('abm_authoring_mode')):
        if any(not state.get('dp_is_saved', {}).get(dp['id']) for dp in state.get('decision_points', [])):
            return _UNSAVED_DP_GRID_ISSUE
        return None
    result = state.get('spread_abm_result')
    if result is None:
        return 'Run the spread before locking ABM Design.'
    # Production's signature appends GIF FPS/DPI. They affect rendered media,
    # not computed frames. Module identity is supplied by the result itself.
    current = design.build_run_input_signature(
        grid_size=state['locked_grid_size'], subgrid_size=state['locked_subgrid_size'],
        seed=state.get('spread_abm_seed_value', design.DEFAULT_SEED),
        crawl_colors=state.get('spread_abm_crawl_colors_ordered', design.DEFAULT_CRAWL_COLORS),
        initial_seed_subgrid_ids=design.seed_subgrid_ids_from_seed_state(state.get('spread_abm_seed_state', {})),
        module_params=state.get('spread_abm_module_params', {}),
        transition_delays=state.get('spread_abm_transition_delays', {}),
        transition_spread_probabilities=state.get('spread_abm_transition_probabilities', {}),
        transition_thresholds=state.get('spread_abm_transition_thresholds', {}))
    previous = state.get('spread_abm_active_signature')
    if (not previous or tuple(previous[:9]) != tuple(current[:9]) or
        getattr(result, 'module_id', None) != design._spread_module_id_from_mode(state.get('abm_authoring_mode'))):
        return 'Spread inputs changed. Run the spread again before locking ABM Design.'
    return None


def _queue_event(key, token, context, dp_id, grid, subgrid):
    from simulation_engine.interface_designs.abm_canvas_view import selection_from_event
    event = selection_from_event(st.session_state.get(key, {}), grid_size=grid, subgrid_size=subgrid)
    if event.get('selected_ids') or event.get('agent_id'):
        st.session_state[PREFIX + 'pending'] = dict(event, context_token=token, context=context, dp_id=dp_id)
        st.session_state[PREFIX + 'nonce'] = st.session_state.get(PREFIX + 'nonce', 0) + 1
    st.rerun(FRAGMENT_KEY)


def _render_spawn(grid, subgrid, display):
    capacity = design._cell_capacity_for_agent_count(grid_size=grid, subgrid_size=subgrid,
        total_agents=len(st.session_state.get('agent_descriptors', {})))
    result = spawn.render_spawn_design_section(layers=st.session_state.get('layer_', []),
        agent_descriptors=st.session_state.get('agent_descriptors', {}), grid_size=grid,
        subgrid_size=subgrid, cell_capacity=capacity,
        allow_unlock=not st.session_state.get('abm_design_locked') and not abm_design_unlock_is_blocked(st.session_state),
        layout='stacked', configuration_fragment_key=FRAGMENT_KEY, show_locked_summary=False,
        preview_renderer=lambda **values: display.update(values), generation_provider=cached_generation)
    if result.just_locked:
        initializer = design._initialize_spread_abm_state if design._is_spread_mode(st.session_state.abm_authoring_mode) else design._initialize_manual_abm_state
        initializer(grid_size=grid, subgrid_size=subgrid)
    if result.just_unlocked:
        design._reset_manual_abm_state()
        design._reset_spread_abm_state()
    if result.just_locked or result.just_unlocked:
        st.session_state.abm_design_locked = False
        st.session_state.locked_abm_payload = None
        design._reset_abm_downstream_configuration_state()
        request_configuration_refresh(FRAGMENT_KEY)


def _frame_maps():
    state = st.session_state
    payload = state.get('locked_abm_payload') or {}
    if state.get('abm_design_locked') and payload.get('dp_colors'):
        return {int(key): design._normalize_subgrid_color_map(value) for key,value in payload['dp_colors'].items()}
    result = state.get('spread_abm_result')
    return design.spread_result_to_dp_color_maps(result) if result is not None else {}


def _result_controls():
    state = st.session_state
    result = state.get('spread_abm_result')
    maps = _frame_maps()
    options = ['Seed Grid', 'Spread Result'] if maps else ['Seed Grid']
    if state.get(PREFIX + 'spread_view') not in options:
        state[PREFIX + 'spread_view'] = 'Spread Result' if maps and state.get('abm_design_locked') else options[0]
    st.radio('Canvas view', options, key=PREFIX + 'spread_view', horizontal=True)
    if maps and state.get(PREFIX + 'spread_view') == 'Spread Result':
        count = len(maps)
        state.spread_abm_preview_decision_point = min(max(1, int(state.get('spread_abm_preview_decision_point') or 1)), count)
        if count > 1:
            st.slider('Preview decision point', 1, count, key='spread_abm_preview_decision_point')


def _colors_and_selection(grid, subgrid):
    state = st.session_state
    context, dp_id = canvas_context(state)
    if context == 'manual' and dp_id:
        index = next(i for i, dp in enumerate(state.decision_points, 1) if dp['id'] == dp_id)
        colors = _frame_maps().get(index, {}) if state.get('abm_design_locked') else design._manual_preview_dp_color_map(dp_id, index)
        return colors, state.get(f'subgrid_multiselect_{dp_id}', [])
    if context == 'result':
        maps = _frame_maps()
        return maps.get(int(state.get('spread_abm_preview_decision_point') or 1), {}), []
    if context == 'seed':
        hierarchy = state.get('spread_abm_crawl_colors_ordered', [])
        seeds = design.seed_subgrid_ids_from_seed_state(state.get('spread_abm_seed_state', {}))
        return design._spread_seed_preview_color_map((grid // subgrid)**2, seeds, hierarchy[0] if hierarchy else None), []
    if state.get('abm_design_locked'):
        return _frame_maps().get(int(state.get('spread_abm_preview_decision_point') or 1), {}), []
    return {}, []


def _agent_types():
    result = {}
    for aid, descriptor in st.session_state.get('agent_descriptors', {}).items():
        result[str(descriptor.get('id') or aid)] = str(descriptor.get('agent_type') or 'untyped')
    return result


def _run_spread(expected_context):
    from simulation_engine.interface_designs import abm_authoring_view as authoring
    if authoring._authoring_consumption_blocked(False, context=expected_context):
        return
    st.session_state.pop(PREFIX+'animation_cache', None)
    design._on_run_spread_abm(render_animation=False)


def _animation_for_result():
    """Construct native media only when the Animation panel requests it."""
    from simulation_engine.spread_modules.render_result import build_spread_result_gif
    state = st.session_state
    result = state.get('spread_abm_result')
    if result is None:
        return None
    rows, specs = design._current_spread_agent_overlay_inputs()
    fps, dpi = int(state.get('spread_abm_gif_fps', 4)), int(state.get('spread_abm_gif_dpi', 120))
    key = _digest((state.get('spread_abm_active_signature'), result.module_id, fps, dpi, rows, specs))
    cache = state.get(PREFIX+'animation_cache')
    if cache and cache[0] == key:
        return cache[1]
    try:
        media = build_spread_result_gif(result, fps=fps, dpi=dpi,
            figure_decorator=design._spread_agent_figure_decorator(
                spawn_position_rows=rows, spawn_layer_specs=specs, grid_size=result.grid_spec.grid_size))
    except Exception:
        st.warning('Animation could not be rendered. Computed frames remain available.')
        return None
    state[PREFIX+'animation_cache'] = (key, media)
    return media


def _render_canvas(grid, subgrid, display, *, show_media=True):
    """Render the interactive canvas; optionally expose result animation."""
    from simulation_engine.interface_designs.abm_canvas_view import (
        build_grid_figure, selection_outline_shapes,
    )
    state = st.session_state
    colors, selected = _colors_and_selection(grid, subgrid)
    if display.get('generation') is not None:
        specs = tuple(display['layer_specs'])
        visible = set(display['visible_layer_ids'])
        rows = tuple(row for row in spawn.locked_position_rows(positions=display['generation'].positions, layer_specs=specs) if row[0] in visible)
    else:
        rows, specs = design._current_spread_agent_overlay_inputs() if state.get('abm_spawn_design_locked') else ((), ())
    st.subheader('ABM workspace')
    st.radio('Canvas select', ['Click', 'Box'], key=PREFIX+'selection_mode', horizontal=True,
        help='Click toggles one subgrid. Box adds the dragged subgrids, or removes them '
             'when they are all already selected.')
    mode = state.get(PREFIX+'selection_mode', 'Click')
    types = _agent_types()
    guides = {lid:cells for lid,cells in display['generation'].shape_cells_by_layer.items() if lid in visible} if display.get('generation') is not None else {}
    guide_colors = spawn.spawn_layer_colors(specs)
    # The selection is not part of the key: the cached figure carries no
    # outlines, so a click only overlays shapes instead of rebuilding.
    spec_key = _digest((_FIGURE_CACHE_REVISION, grid, subgrid, colors, rows, specs, types, guides, mode, state.get(PREFIX+'inspected_agent')))
    cached = state.get(PREFIX+'figure_cache')
    if not cached or cached[0] != spec_key:
        figure = build_grid_figure(grid_size=grid, subgrid_size=subgrid, colors=colors,
            spawn_position_rows=rows, spawn_layer_specs=specs,
            inspected_agent=state.get(PREFIX+'inspected_agent'), selection_mode=mode,
            agent_type_by_id=types, shape_cells_by_layer=guides, shape_colors_by_layer=guide_colors)
        state[PREFIX+'figure_cache'] = (spec_key, figure.to_dict())
    import plotly.graph_objects as go
    base = state[PREFIX+'figure_cache'][1]
    # The cached spec comes from a validated Figure. Skip repeat validation.
    # st.plotly_chart uses to_dict() to deep-copy the spec, leaving the cache intact.
    figure = go.Figure(dict(data=base['data'], layout=dict(base['layout'],
        shapes=selection_outline_shapes(grid, subgrid, selected))), _validate=False)
    context, dp_id = canvas_context(state)
    token = event_token(state)
    key = PREFIX+'chart_'+str(state.get(PREFIX+'nonce', 0))+'_'+token[:10]
    with st.container(key='preview_abm_scroll'):
        st.plotly_chart(figure, key=key, width='content', theme=None, on_select=lambda: _queue_event(key, token, context, dp_id, grid, subgrid),
            selection_mode=('points','box'), config={'displaylogo':False,'displayModeBar':False})
    if show_media and context == 'result':
        with st.expander('Animation', expanded=False, on_change='rerun') as animation:
            if animation.open:
                media = _animation_for_result()
                if media is not None:
                    design._render_inline_media_bytes(media.gif_bytes, mime_type='image/gif', alt_text='Spread animation')
                else:
                    st.caption('Animation unavailable for this result.')
    return rows, colors


def _locate_agent():
    state = st.session_state
    agent = state.get(PREFIX+'locate')
    state[PREFIX+'inspected_agent'] = agent
    positions = spawn.get_locked_initial_positions(state) if state.get('abm_spawn_design_locked') else (state.get(PREFIX+'spawn_cache') or (None, None))[1]
    if isinstance(positions, spawn.SpawnGenerationResult):
        positions = positions.positions
    if agent and positions and agent in positions and state.get('locked_subgrid_size'):
        x,y = positions[agent]
        subgrid = int(state.locked_subgrid_size)
        state[PREFIX+'inspected_subgrid'] = (y//subgrid)*(int(state.locked_grid_size)//subgrid)+x//subgrid


def _render_inspector(grid, subgrid, rows, colors):
    state = st.session_state
    st.subheader('Grid inspector')
    agents = sorted({row[1] for row in rows})
    state.setdefault(PREFIX+'locate', None)
    if state.get(PREFIX+'locate') not in agents:
        state[PREFIX+'locate'] = None
    st.selectbox('Element', agents, index=None, key=PREFIX+'locate', placeholder='Pick an Agent to locate it…', on_change=_locate_agent)
    total = (grid // subgrid)**2
    inspected = state.get(PREFIX+'inspected_subgrid')
    if inspected is not None and 0 <= inspected < total:
        matching = [dict(Layer=l, Agent=a, Type=_agent_types().get(a,'untyped'), Cell=f'({x}, {y})')
            for l,a,x,y in rows if (y//subgrid)*(grid//subgrid)+x//subgrid == inspected]
        if matching:
            st.dataframe(matching, hide_index=True, width='stretch')
        else:
            st.caption('No Agents in this subgrid.')


def _render_color_design(grid, subgrid, workflow_stage):
    """The complete Color Design block, moved as one unit to the right column.

    Owner logic (manual controls, spread settings/seed/result controls and the
    ABM lock barrier) is unchanged; only its column placement differs.
    """
    from simulation_engine.interface_designs import abm_authoring_view as authoring
    if not st.session_state.get('abm_spawn_design_locked'):
        return
    st.subheader('Color Design')
    locked = bool(st.session_state.get('abm_design_locked'))
    if design._is_spread_mode(st.session_state.get('abm_authoring_mode')):
        design._render_spread_color_design(grid_size=grid, subgrid_size=subgrid,
            total_subgrids=(grid//subgrid)**2, abm_design_locked=locked,
            spawn_position_rows=(), spawn_layer_specs=(),
            seed_editor=authoring.render_seed_controls, result_renderer=_result_controls,
            run_action=lambda context=authoring._authoring_context(st.session_state): _run_spread(context), compact=True)
    else:
        authoring.render_manual_controls(grid_size=grid, subgrid_size=subgrid, disabled=locked)
    issue = preview_lock_issue(st.session_state) if not locked else None
    if issue:
        st.button('Lock ABM Design', disabled=True, width='stretch')
        if issue != _UNSAVED_DP_GRID_ISSUE:
            st.caption(issue)
    elif workflow_stage is not None and locked and (
        st.session_state.get('llm_locked') or st.session_state.get('provider_locked')
    ):
        st.button('Unlock ABM Design', disabled=True, width='stretch',
                  help='Unlock LLM Configuration before ABM Design.')
    else:
        design._render_abm_lock_controls(configuration_fragment_key=FRAGMENT_KEY)


@st.fragment(key=FRAGMENT_KEY)
def render_abm_workspace(*, navigation, synchronize, workflow_stage=None):
    synchronize()
    from simulation_engine.interface_designs.dashboard_preview import retain_editor_values
    retain_editor_values()
    reconcile_context(st.session_state)
    if workflow_stage is not None:
        st.session_state[PREFIX+'stage'] = workflow_stage
    consume_pending_event(st.session_state)
    with configuration_render_context(FRAGMENT_KEY):
        display = {}
        with st.container(key='preview_abm_columns'):
            left, middle, right = st.columns([4,5,4], gap='small')
            with left:
                navigation()
                if not st.session_state.get('is_network_locked'):
                    st.info('Lock Network Design in Layer view first.')
                    return
                if workflow_stage is None and not (st.session_state.get('llm_locked') or abm_progress_is_locked(st.session_state)):
                    st.info('Lock LLM Models first.')
                    return
                if workflow_stage is None:
                    st.radio('ABM stage', ['Parameters', 'Spawn & Color'], key=PREFIX+'stage', horizontal=True)
                else:
                    st.session_state[PREFIX+'stage'] = workflow_stage
                stage = st.session_state.get(PREFIX+'stage', 'Parameters')
                if st.session_state.get('simulation_headless_project_active'):
                    render_read_only_badge(RUN_READ_ONLY_LABEL)
                    if st.session_state.get('grid_lock'):
                        grid, subgrid = int(st.session_state.locked_grid_size), int(st.session_state.locked_subgrid_size)
                        if grid > 0 and subgrid > 0 and grid % subgrid == 0:
                            if stage == 'Spawn & Color':
                                with middle:
                                    _render_canvas(grid, subgrid, display, show_media=False)
                            else:
                                with middle:
                                    rows, colors = _render_canvas(grid, subgrid, display)
                                with right:
                                    _render_inspector(grid, subgrid, rows, colors)
                    return
                if stage == 'Parameters':
                    design._render_abm_parameters_card(configuration_fragment_key=FRAGMENT_KEY, validate_geometry=True)
                    flush_configuration_refresh()
                if st.session_state.get('grid_lock'):
                    grid, subgrid = int(st.session_state.locked_grid_size), int(st.session_state.locked_subgrid_size)
                else:
                    grid, subgrid = st.session_state.get('grid_subgrid_size', design.GRID_SUBGRID_PAIRS[0])
                if grid <= 0 or subgrid <= 0 or grid % subgrid:
                    if stage != 'Parameters': st.warning('Choose a subgrid side that divides the grid side exactly.')
                    return
                if stage == 'Spawn & Color':
                    if not st.session_state.get('grid_lock'):
                        st.info('Lock the grid in Parameters first.')
                    else:
                        _render_spawn(grid, subgrid, display)
                        flush_configuration_refresh()
                        # The right column renders before the middle so the
                        # staged selection state keeps its previous order.
                        with right:
                            _render_color_design(grid, subgrid, workflow_stage)
                            flush_configuration_refresh()
                    with middle:
                        _render_canvas(grid, subgrid, display, show_media=False)
                else:
                    with middle:
                        rows, colors = _render_canvas(grid, subgrid, display)
                    with right:
                        _render_inspector(grid, subgrid, rows, colors)
