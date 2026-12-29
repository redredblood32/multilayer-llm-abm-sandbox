"""Opt-in Exposure and Lifecycle policy workspace over the native owners.

The named ``4:5:4`` fragment places navigation and Lifecycle Configuration
in the left toolbox. The middle panel shows the ABM canvas in inspection
mode. The right panel contains Exposure Design and its Lock/Unlock
controls.
The workspace hides the native guidance captions with
``show_guidance=False`` and ``show_audience_summary=False``. The Original
layout retains its captions.

This module owns only transient ``preview_policy_`` presentation state.
Audience discovery, cluster expansion, membership-edge exclusion, connection
counts, shared-field/narrative-only semantics, budget validation, compilation,
locks, snapshots and unlock blocking remain with ``exposure_ui``,
``lifecycle_config_section``, ``exposure_backend`` and ``lock_flow``. Original
rendering and the production Configuration owner are unchanged.

The middle panel resolves locked ABM frames through ``abm_workspace_view``
current-state helpers instead of calling its interactive ``_render_canvas``:
that helper derives its context from ``preview_abm_stage`` and mounts
selection widgets plus an event queue, which the policy stage must not do. If
exact renderer reuse is preferred later, the required hook in
``abm_workspace_view`` (deliberately NOT changed here) is an optional explicit
display context, e.g. ``_render_canvas(grid, subgrid, display,
display_context=None)`` where ``display_context='inspection'`` bypasses
``canvas_context`` and skips event queuing.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import streamlit as st

from simulation_engine.interface_designs import abm_grid_design_section as design
from simulation_engine.interface_designs import abm_workspace_view as abm
from simulation_engine.interface_designs import exposure_ui
from simulation_engine.interface_designs import lifecycle_config_section as lifecycle
from simulation_engine.interface_designs.configuration_fragment_routing import (
    configuration_render_context,
    flush_configuration_refresh,
)
from simulation_engine.interface_designs.lock_flow import (
    abm_progress_is_locked,
)
from simulation_engine.interface_designs.ui_feedback import (
    RUN_READ_ONLY_LABEL,
    render_empty_state,
    render_read_only,
    render_read_only_badge,
)

FRAGMENT_KEY = 'simulation_policy_preview'
PREFIX = 'preview_policy_'

# Queued lock/unlock intents are consumed by the native sections; this module
# only drops a stale intent addressed to this fragment after a boundary change.
_ACTION_KEY = '_simulation_configuration_action'


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def upstream_signature(state):
    """Presentation guard tuple: project/run identity plus boundary locks."""
    return (state.get('active_simulation_project_id'), state.get('active_run_id'),
            bool(state.get('is_network_locked')),
            bool(state.get('grid_lock')), bool(state.get('abm_design_locked')),
            bool(state.get('sim_loop_locked')),
            bool(state.get('simulation_headless_project_active')))


def authoring_blocked(state):
    """Consumption-time recheck of the workspace authoring gates.

    The native sections keep every prerequisite of their own; this guard only
    decides whether the workspace mounts an authoring body at all, so an
    action queued before a run start or an upstream unlock can never be
    consumed against changed gates.
    """
    if bool(state.get('simulation_headless_project_active')):
        return True
    if not state.get('is_network_locked'):
        return True
    return not state.get('abm_design_locked')


def reconcile_context(state):
    """Clear disposable UI and a stale queued policy action after a boundary change.

    Only ``preview_policy_*`` keys die here; canonical policy state, locks and
    restored payloads are never touched. A queued Exposure/Lifecycle intent is
    dropped only when it belongs to this fragment and its boundary moved.
    """
    generation = upstream_signature(state)
    previous = state.get(PREFIX + 'generation')
    if previous is not None and previous != generation:
        for key in list(state):
            if str(key).startswith(PREFIX):
                state.pop(key, None)
        pending = state.get(_ACTION_KEY)
        if pending and pending[0] == FRAGMENT_KEY:
            state.pop(_ACTION_KEY, None)
    state[PREFIX + 'generation'] = generation


def inspection_colors(state, maps):
    """Forced-inspection colors: locked ABM payload frames only.

    Unlike ``abm_workspace_view._colors_and_selection``, this resolution never
    consults ``preview_abm_stage``, so draft, seed and spread-result contexts
    from the ABM stage cannot leak into the policy canvas. Unknown or
    out-of-range frames fall back to the first stored frame; when ABM Design
    is not locked there are no colors at all — no fabricated defaults.
    """
    if not state.get('abm_design_locked') or not maps:
        return {}
    try:
        frame = int(state.get(PREFIX + 'frame', 1))
    except (TypeError, ValueError):
        frame = 1
    if not 1 <= frame <= len(maps):
        frame = 1
    return maps.get(frame, {})


def lifecycle_value_rows(state):
    """Read-only display rows derived from the actual native lifecycle rows.

    Retained exported helper: the workspace no longer renders a second
    lifecycle table, but diagnostics and tests still read the derived rows.
    Hidden enabled/action/reason fields are preserved by the owner; no rows
    are fabricated when state is empty.
    """
    if state.get('lifecycle_locked'):
        rows = [dict(row, color=row.get('trigger_color')) for row in
                (state.get('lifecycle_locked_payload') or {}).get('rules', [])]
    else:
        rows = state.get('lifecycle_rule_rows', [])
    rows = lifecycle._normalize_lifecycle_rule_rows(rows)
    return [
        {
            'agent type': lifecycle._lifecycle_agent_type_label(row['agent_type']),
            'color': row['color'],
            'budget': row['budget'],
            'action': row['action'],
        }
        for row in rows
    ]


def exposure_selection_lines(state):
    """Bounded read-only lines of the actual current exposure selections.

    Retained exported helper: the workspace no longer renders raw audience
    keys, but diagnostics and tests still read the derived lines. Empty
    selections are narrative-only policies exactly as the owner defines
    them; nothing is shown when no selections exist.
    """
    selections = exposure_ui._normalized_selections(
        state.get('exposure_policy_selections', {}))
    if state.get('exposure_locked'):
        selections = {}
        for policy in (state.get('exposure_locked_payload') or {}).get('policies', []):
            viewer = policy.get('viewer', {})
            audience = exposure_ui.AudienceRef(kind=viewer.get('kind'), ref=viewer.get('ref')).key
            selections.setdefault(policy['owner_agent_type'], {})[audience] = policy.get('fields', [])
    lines: list[str] = []
    for owner_type, audience_rows in selections.items():
        for audience_key, fields in audience_rows.items():
            if fields:
                shown = ', '.join(fields[:4])
                if len(fields) > 4:
                    shown += f' · +{len(fields) - 4} more'
                detail = shown
            else:
                detail = 'narrative only'
            lines.append(f'{owner_type} · {audience_key} · {detail}')
    return lines


def _inspect_selection(key, token, grid, subgrid):
    from simulation_engine.interface_designs.abm_canvas_view import selection_from_event
    event = selection_from_event(st.session_state.get(key, {}), grid_size=grid, subgrid_size=subgrid)
    if abm.inspect_canvas_event(st.session_state, event, expected_token=token):
        st.session_state[PREFIX+'nonce'] = st.session_state.get(PREFIX+'nonce', 0) + 1
    st.rerun(FRAGMENT_KEY)


def _render_inspection_canvas(grid, subgrid):
    """Inspection-only ABM canvas: no event queue, no authoring context."""
    from simulation_engine.interface_designs.abm_canvas_view import build_grid_figure
    state = st.session_state
    maps = abm._frame_maps()
    colors = inspection_colors(state, maps)
    if len(maps) > 1:
        frame = state.get(PREFIX + 'frame', 1)
        try:
            frame = int(frame)
        except (TypeError, ValueError):
            frame = 1
        if not 1 <= frame <= len(maps):
            state[PREFIX + 'frame'] = 1
        st.slider('Inspected decision point', 1, len(maps), key=PREFIX + 'frame')
    rows, specs = (design._current_spread_agent_overlay_inputs()
                   if state.get('abm_spawn_design_locked') else ((), ()))
    st.subheader('ABM inspection')
    types = abm._agent_types()
    inspected = state.get(abm.PREFIX + 'inspected_agent')
    spec_key = _digest((grid, subgrid, colors, rows, specs, types, inspected))
    cached = state.get(PREFIX + 'figure_cache')
    if not cached or cached[0] != spec_key:
        figure = build_grid_figure(grid_size=grid, subgrid_size=subgrid, colors=colors,
            spawn_position_rows=rows, spawn_layer_specs=specs,
            inspected_agent=inspected, agent_type_by_id=types)
        state[PREFIX + 'figure_cache'] = (spec_key, figure.to_dict())
    import plotly.graph_objects as go
    figure = go.Figure(deepcopy(state[PREFIX + 'figure_cache'][1]))
    token = abm.event_token(state)
    key = PREFIX+'chart_'+str(state.get(PREFIX+'nonce', 0))+'_'+token[:10]
    with st.container(key='preview_policy_scroll'):
        st.plotly_chart(figure, key=key, width='content', theme=None,
            on_select=lambda: _inspect_selection(key, token, grid, subgrid),
            selection_mode='points', config={'displaylogo': False, 'displayModeBar': False})


POLICY_WORKSPACE_CSS = """
<style>
.st-key-preview_policy_columns [data-testid="stMultiSelect"],
.st-key-preview_policy_columns [data-baseweb="select"],
.st-key-preview_policy_columns [data-testid="stDataEditor"],
.st-key-preview_policy_columns [data-testid="stDataFrame"] {
 width:100%; max-width:100%;
}
.st-key-preview_policy_columns [data-testid="stMarkdownContainer"] p {
 white-space:normal; overflow:visible; text-overflow:clip;
}
.st-key-preview_policy_columns [data-testid="stDataFrame"] {
 border:1px solid #242424; border-radius:2px;
}
.st-key-preview_policy_scroll {
 width:100%; max-width:100%; overflow-x:auto; overflow-y:hidden;
}
.st-key-preview_policy_scroll [data-testid="stPlotlyChart"] {
 width:460px !important; min-width:460px !important;
}
.st-key-preview_policy_scroll > [data-testid="stElementContainer"] {
 width:460px !important; min-width:460px !important; overflow:visible;
}
@media(max-width:700px) {
 .st-key-preview_policy_columns > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] {
 flex-direction:column;
 }
 .st-key-preview_policy_columns > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
 width:100%; flex:1 1 100%; min-width:0;
 }
}
</style>
"""


@st.fragment(key=FRAGMENT_KEY)
def render_policy_workspace(*, navigation, synchronize):
    """Mount the policy stage: lifecycle left, ABM inspection middle, exposure right."""
    synchronize()
    from simulation_engine.interface_designs.dashboard_preview import retain_editor_values
    retain_editor_values()
    reconcile_context(st.session_state)
    with configuration_render_context(FRAGMENT_KEY, check_idle=synchronize):
        st.markdown(POLICY_WORKSPACE_CSS, unsafe_allow_html=True)
        with st.container(key='preview_policy_columns'):
            left, middle, right = st.columns([4, 5, 4], gap='small')
            with left:
                navigation()
                if not st.session_state.get('is_network_locked') and not (st.session_state.get('lifecycle_locked') or st.session_state.get('exposure_locked')):
                    st.info('Lock Network Design in Layer view first.')
                    return
                if st.session_state.get('simulation_headless_project_active'):
                    # Read-only while a run is active or its status is unavailable:
                    # no authoring body mounts, so a queued action dies in the
                    # render-context cleanup instead of consuming later.
                    render_read_only_badge(RUN_READ_ONLY_LABEL)
                else:
                    if authoring_blocked(st.session_state):
                        # A stage reached before its prerequisite (restored or
                        # partially unwound state) keeps the native prerequisite
                        # summaries; no fake lock flags are shown anywhere.
                        render_read_only(
                            'Lock Network Design and ABM Design to edit policies.')
                    # Native owners keep validation, compilation, locks and
                    # independent unlock; the workspace only supplies its fragment.
                    # Inline the native renderer body within this named owner
                    # so every edit refreshes values and rechecks run guards.
                    if not authoring_blocked(st.session_state) or st.session_state.get('lifecycle_locked'):
                        lifecycle.render_lifecycle_configuration_section.__wrapped__(
                            configuration_fragment_key=FRAGMENT_KEY, show_guidance=False)
                    flush_configuration_refresh()
            grid = subgrid = 0
            if st.session_state.get('grid_lock'):
                try:
                    grid = int(st.session_state.get('locked_grid_size'))
                    subgrid = int(st.session_state.get('locked_subgrid_size'))
                except (TypeError, ValueError):
                    grid = subgrid = 0
            canvas_ready = (
                bool(st.session_state.get('abm_design_locked'))
                and grid > 0 and subgrid > 0 and grid % subgrid == 0
            )
            with middle:
                if canvas_ready:
                    _render_inspection_canvas(grid, subgrid)
                else:
                    st.subheader('ABM inspection')
                    render_empty_state(
                        'ABM inspection needs a locked ABM grid.')
            with right:
                if not st.session_state.get('simulation_headless_project_active') and (
                    not authoring_blocked(st.session_state)
                    or st.session_state.get('exposure_locked')
                ):
                    exposure_ui.render_exposure_design_section.__wrapped__(
                        configuration_fragment_key=FRAGMENT_KEY,
                        show_audience_summary=False)
                    flush_configuration_refresh()


__all__ = [
    'FRAGMENT_KEY',
    'PREFIX',
    'authoring_blocked',
    'exposure_selection_lines',
    'inspection_colors',
    'lifecycle_value_rows',
    'reconcile_context',
    'render_policy_workspace',
    'upstream_signature',
]
