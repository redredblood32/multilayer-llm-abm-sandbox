"""Opt-in presentation routing; production callbacks remain the canonical owners.

No model copies, artifact state, or alternate lock predicates live here. Widget
retention detaches only registered, namespaced editor values from Streamlit's
cleanup; it never snapshots values which a project restore could resurrect.
"""
from __future__ import annotations

from collections.abc import Callable
import re
import streamlit as st
from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx
from streamlit.runtime.state import get_session_state
from simulation_engine.interface_designs.artifact_adapter import is_artifact_managed_session_key
from simulation_engine.interface_designs import preview_element_workspace
from simulation_engine.interface_designs import preview_static_chart
from simulation_engine.interface_designs import dashboard_transition_view
from simulation_engine.interface_designs.authoring_checkpoint_contract import CHECKPOINT_UI_KEY_PREFIX

LAYOUT_KEY = 'simulation_dashboard_layout'
VIEW_KEY = 'simulation_dashboard_view'
FRAGMENT_KEY = 'simulation_dashboard_preview'
ROUTE_INTENT_KEY = '_dashboard_route_intent'
TRANSIENT_KEYS = ('_simulation_configuration_action', '_simulation_configuration_refresh_requested',
    ROUTE_INTENT_KEY)
_WORKSPACE_VIEWS = ('Layer view', 'Configuration', 'ABM view')
_TOPOLOGY_FIELDS = frozenset('visible_layers_widget add_layer_target edge_source edge_target edge_sources edge_targets remove_edges swap_layer_a swap_layer_b remove_layer layer_action_layers remove_element remove_elements cluster_agent_count cluster_radius hide_clusters selected_element'.split())
_EDITOR_PREFIXES = (
    'element_settings_', 'element_identity_', 'agent_prompt_', 'contract_editor_form_',
    'contract_editor_existing_', 'contract_editor_replace_', 'cluster_narrative_',
    'agent_abm_snapshot_access_', 'generator_abm_snapshot_access_', 'cluster_abm_snapshot_access_',
    'topology_sequence_', 'abm_spawn_', 'spread_abm_', 'subgrid_multiselect_', 'color_select_',
    'exposure_', 'lifecycle_', 'sim_loop_',
)
_EDITOR_KEYS = frozenset(('grid_subgrid_size', 'simulation_type', 'abm_authoring_mode', 'abm_authoring_mode_label',
    'project_network_selector', 'artifact_catalog_selector', 'preview_execution_order_occurrence'))
# A full rerun can leave a nested fragment before its route radio remounts.
# Retain that selection through widget cleanup, alongside safe editor values.
_NAVIGATION_KEYS = frozenset((VIEW_KEY,))
# Only the ABM workspace's intentional selectors are drafts. The wider
# preview_abm_ namespace (caches, pending events, digests) is never retained
# as widget state or artifact data; the workspace reconciles it per generation.
_ABM_PREVIEW_DRAFT_KEYS = frozenset((
    'preview_abm_stage', 'preview_abm_dp_id', 'preview_abm_spread_view',
    'preview_abm_selection_mode', 'preview_abm_locate',
))
_LLM_FIELD = re.compile(r'^(param_(?:openai|openrouter|ollama)_[A-Za-z0-9_]+|provider_selectbox|model_selectbox|ollama_host|timeout|temperature|max_tokens|top_p|presence_penalty|frequency_penalty|seed|stop|reasoning(?:_.*)?|fixed_concurrency)_sim_engine_')
_VALUE_TYPES = frozenset(('bool_value', 'int_value', 'double_value', 'string_value',
    'string_array_value', 'int_array_value', 'double_array_value'))
_DRAFT_SERDE_MODULES = frozenset('checkbox radio selectbox multiselect slider select_slider number_input text_widgets button_group time_widgets'.split())


def owns_draft_key(key: str) -> bool:
    if key.startswith('interface_plotly_topology_'):
        return key.removeprefix('interface_plotly_topology_') in _TOPOLOGY_FIELDS
    # Diagram events and upload payloads are never authoring drafts.
    if ('canvas' in key and key != 'sim_loop_canvas_zoom') or any(word in key for word in ('uploader', 'chart_event', 'api_key_')):
        return False
    return key in _NAVIGATION_KEYS or key in _EDITOR_KEYS or key in _ABM_PREVIEW_DRAFT_KEYS or key.startswith(_EDITOR_PREFIXES) or bool(_LLM_FIELD.match(key))


def reconcile_draft_generation(state) -> None:
    """Forget detached UI-only values after the production workspace is replaced.

    Artifact-owned keys are already reset/restored transactionally by production.
    Keep those restored values; clear only our formerly retained UI-only keys.
    """
    generation = (state.get('active_simulation_project_id'), state.get('active_run_id'))
    previous = state.get('_dashboard_draft_generation')
    if previous is not None and previous != generation and (
        previous[0] != generation[0] or previous[1] is not None
    ):
        for key in state.get('_dashboard_retained_widget_keys', ()):
            if key != preview_static_chart.PREFERENCE_KEY and not is_artifact_managed_session_key(key):
                state.pop(key, None)
        for key in list(state):
            text = str(key)
            # Disposable ABM preview UI (caches, pending events, selections)
            # dies with the generation; artifact-restored canonical state in
            # other namespaces is never touched.
            if text.startswith(('preview_abm_', 'preview_workflow_', 'preview_llm_',
                                'preview_policy_', 'preview_execution_',
                                preview_static_chart.DISPOSABLE_PREFIX,
                                *preview_element_workspace.DISPOSABLE_PREFIXES)) and not is_artifact_managed_session_key(text):
                state.pop(key, None)
        for key in TRANSIENT_KEYS:
            state.pop(key, None)
        # A pending tab transition or failure belongs to the old workspace.
        dashboard_transition_view.discard(state)
        # Checkpoint requests/feedback never outlive their project generation.
        for key in list(state):
            if str(key).startswith(CHECKPOINT_UI_KEY_PREFIX):
                state.pop(key, None)
        state[VIEW_KEY] = 'Layer view'
        state['_dashboard_retained_widget_keys'] = ()
    state['_dashboard_draft_generation'] = generation


def retain_editor_values(*, additional_keys: tuple[str, ...] = ()) -> None:
    """Preserve still-present registered editor and navigation values.

    This small compatibility adapter uses Streamlit's widget metadata solely to
    exclude trigger/upload/component values. It does not mutate that metadata.
    Deleted values remain deleted after project/artifact replacement.
    """
    reconcile_draft_generation(st.session_state)
    retained = set(st.session_state.get("_dashboard_retained_widget_keys", ()))
    state = get_session_state()._state
    metadata = state._new_widget_state.widget_metadata
    # Streamlit's own guard: a widget mounted earlier in this run (the shell's
    # Workspace radio, seen from a child fragment) is live and cannot be reassigned.
    ctx = get_script_run_ctx()
    mounted = ctx.shared.widget_ids_this_run if ctx is not None else frozenset()
    for key in list(st.session_state):
        if not owns_draft_key(str(key)) and key not in additional_keys:
            continue
        widget_id = state._get_widget_id(key)
        meta = metadata.get(widget_id)
        serde_module = getattr(getattr(meta, 'deserializer', None), '__module__', '').rsplit('.', 1)[-1]
        if meta is not None and meta.value_type in _VALUE_TYPES and serde_module in _DRAFT_SERDE_MODULES:
            if widget_id not in mounted:
                st.session_state[key] = st.session_state[key]
            if owns_draft_key(str(key)):
                # Recovery-only presentation keys survive widget cleanup,
                # but do not become project-owned retained drafts.
                retained.add(key)
    st.session_state["_dashboard_retained_widget_keys"] = tuple(key for key in retained if key in st.session_state)


def clear_route_intents() -> None:
    for key in TRANSIENT_KEYS:
        st.session_state.pop(key, None)


def _route_changed() -> None:
    from simulation_engine.interface_designs.dashboard_workflow_view import discard_pending_actions
    retain_editor_values()
    clear_route_intents()
    # Leaving Preview (or any route change) closes the Preview design
    # window; its disposable drafts are kept for the next open.
    preview_element_workspace.close_element_window(st.session_state)
    # A Layout or route change never replays a queued canvas/Execution action.
    discard_pending_actions(st.session_state)
    # Hidden topology controls need no cross-owner synchronization barrier.
    # Original/Layer rendering installs the actual current signature again.
    st.session_state['_configuration_upstream_rendered_signature'] = None
    if st.session_state.get(VIEW_KEY) == 'Configuration' and not st.session_state.get('is_network_locked') and not st.session_state.get('simulation_headless_project_active'):
        st.session_state['_dashboard_route_toast'] = 'Lock Network Design in Layer view to configure the simulation.'


def _show_route_toast() -> None:
    message = st.session_state.pop('_dashboard_route_toast', None)
    if message:
        st.toast(message)


def _consume_route_intent() -> None:
    """Apply a deferred navigation before the Workspace radio instantiates."""
    destination = st.session_state.pop(ROUTE_INTENT_KEY, None)
    if destination and destination != st.session_state.get(VIEW_KEY):
        st.session_state[VIEW_KEY] = destination


def _render_abm_navigation() -> None:
    """Route from the nested ABM fragment through its workspace owner once."""
    def change_route():
        _route_changed()
        st.rerun(FRAGMENT_KEY)
    st.radio('Workspace', _WORKSPACE_VIEWS, key=VIEW_KEY,
             on_change=change_route, horizontal=True)


def resolve_layout() -> str:
    """Backend-only layout selection; ordinary sessions always use Preview."""
    layout = ('Original' if st.session_state.get('_simulation_dashboard_layout_override') == 'Original'
              else 'Preview')
    previous = st.session_state.get(LAYOUT_KEY)
    if previous is not None and previous != layout:
        for key in ("_native_execution_pending", "preview_execution_pending", "_simulation_configuration_action"):
            st.session_state.pop(key, None)
    st.session_state[LAYOUT_KEY] = layout
    return layout


def render_layout_selector() -> str:
    layout = resolve_layout()
    if layout == 'Preview':
        retain_editor_values()
    else:
        reconcile_draft_generation(st.session_state)
        dashboard_transition_view.discard(st.session_state, replacement=True)
    _show_route_toast()
    st.session_state.setdefault(VIEW_KEY, 'Layer view')
    return layout


PREVIEW_CSS = """
<style>
.stApp:has(.simulation-dashboard-preview-marker) { background:#000; color:#f5f5f5; }
.stApp:has(.simulation-dashboard-preview-marker) [data-testid="stBaseButton-secondary"],
.stApp:has(.simulation-dashboard-preview-marker) [data-testid="stBaseButton-primary"] {
 border-radius:2px; box-shadow:none; white-space:normal;
}
.stApp:has(.simulation-dashboard-preview-marker) [data-baseweb="select"] > div,
.stApp:has(.simulation-dashboard-preview-marker) [data-baseweb="input"] {
 background:#090909; border-color:#343434; border-radius:2px; box-shadow:none;
}
.stApp:has(.simulation-dashboard-preview-marker) button:focus-visible {
 outline:2px solid #8fb7ff; outline-offset:2px;
}
.stApp:has(.simulation-dashboard-preview-marker) button [data-testid="stMarkdownContainer"],
.stApp:has(.simulation-dashboard-preview-marker) button [data-testid="stMarkdownContainer"] p {
 white-space:normal; overflow:visible; text-overflow:clip;
}
.stApp:has(.simulation-dashboard-preview-marker) [data-rac][role="group"]:has(input[role="combobox"]),
.stApp:has(.simulation-dashboard-preview-marker) [data-testid="stMultiSelect"] [data-testid="stMultiSelectTagsContainer"] {
 background:#090909; border-color:#343434; border-radius:2px;
}
.stApp:has(.simulation-dashboard-preview-marker) [data-tag] {
 background:#f5f5f5; color:#000; border-radius:2px;
}
.stApp:has(.simulation-dashboard-preview-marker) [data-tag] button { color:#000; }
.stApp:has(.simulation-dashboard-preview-marker) .st-key-simulation_dashboard_view [role="radiogroup"] {
 flex-wrap:nowrap; gap:0;
}
.stApp:has(.simulation-dashboard-preview-marker) .st-key-simulation_dashboard_view [data-testid="stRadioOption"] {
 flex:1 1 0; min-width:0; justify-content:center;
 border:1px solid #343434; padding:8px 4px; background:#050505; border-radius:2px;
}
.stApp:has(.simulation-dashboard-preview-marker) .st-key-simulation_dashboard_view [data-testid="stRadioOption"] p {
 white-space:nowrap;
}
.stApp:has(.simulation-dashboard-preview-marker) .st-key-simulation_dashboard_view [data-testid="stRadioOption"][data-selected="true"] {
 border-color:#8fb7ff;
}
.stApp:has(.simulation-dashboard-preview-marker) .st-key-simulation_dashboard_view [data-testid="stRadioOption"] > div > div > div:first-child {
 display:none;
}
/* Navigation tabs: native buttons scoped to the two keyed tab rows, never to
   action buttons. Every rule below names its row, the stButton wrapper and
   button[data-testid^="stBaseButton"]: specificity (0,5,2) and up, above the
   page-wide pale button rules and their :hover/:disabled variants (0,4,2).
   Add/Save/Lock actions outside these rows keep the pale style. No markers
   and no reserved marker slots; selection is surface, weight and underline. */
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation,.st-key-preview_stage_navigation) {
 border-bottom:1px solid #242424; padding-bottom:6px; min-width:0; max-width:100%;
}
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation_row,.st-key-preview_stage_navigation_row) {
 flex-wrap:nowrap; overflow-x:auto; overflow-y:hidden; min-width:0; max-width:100%;
 padding-bottom:6px; scrollbar-width:thin; scrollbar-color:#343434 transparent;
}
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation_row,.st-key-preview_stage_navigation_row) > * { flex:0 0 auto; width:auto; }
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation_row,.st-key-preview_stage_navigation_row) div[data-testid="stButton"] button[data-testid^="stBaseButton"] {
 position:relative; display:inline-flex; align-items:center; justify-content:center;
 min-height:44px; margin:0; padding:0 16px; white-space:nowrap; border-radius:2px; box-shadow:none;
 background:transparent; border:1px solid transparent; color:#8d8d8d; font-size:.8rem; font-weight:560;
}
.stApp:has(.simulation-dashboard-preview-marker) .st-key-preview_stage_navigation_row div[data-testid="stButton"] button[data-testid^="stBaseButton"] { min-height:40px; padding:0 14px; }
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation_row,.st-key-preview_stage_navigation_row) div[data-testid="stButton"] button[data-testid^="stBaseButton"] p { margin:0; color:#8d8d8d; font-weight:560; white-space:nowrap; }
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation_row,.st-key-preview_stage_navigation_row) div[data-testid="stButton"] button[data-testid^="stBaseButton"]:hover:not(:disabled) { background:#0c0c0c; border-color:transparent; color:#c8c8c8; }
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation_row,.st-key-preview_stage_navigation_row) div[data-testid="stButton"] button[data-testid^="stBaseButton"]:hover:not(:disabled) p { color:#c8c8c8; }
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation_row,.st-key-preview_stage_navigation_row) div[data-testid="stButton"] button[data-testid^="stBaseButton"]:disabled { background:transparent; border:1px dashed #2e2e2e; color:#5c5c5c; cursor:not-allowed; }
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation_row,.st-key-preview_stage_navigation_row) div[data-testid="stButton"] button[data-testid^="stBaseButton"]:disabled p { color:#5c5c5c; }
/* Selected (after the hover rules so it wins at equal specificity): dark
   surface, bold white text and a 3px monochrome underline. */
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation_row,.st-key-preview_stage_navigation_row) div[data-testid="stButton"] button[data-testid="stBaseButton-primary"],
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation_row,.st-key-preview_stage_navigation_row) div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover:not(:disabled) { background:#151515; border:1px solid #4a4a4a; color:#fff; }
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation_row,.st-key-preview_stage_navigation_row) div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] p,
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation_row,.st-key-preview_stage_navigation_row) div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover:not(:disabled) p { color:#fff; font-weight:780; }
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation_row,.st-key-preview_stage_navigation_row) div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]::after {
 content:""; position:absolute; left:-1px; right:-1px; bottom:-1px; height:3px; background:#f5f5f5;
}
/* Blue is reserved for keyboard focus; inset so the scrolling row never clips it. */
.stApp:has(.simulation-dashboard-preview-marker) :is(.st-key-preview_workspace_navigation_row,.st-key-preview_stage_navigation_row) div[data-testid="stButton"] button[data-testid^="stBaseButton"]:focus-visible { outline:2px solid #8fb7ff; outline-offset:-2px; }
/* Update checkpoint: right end of the main tab row on every route, at tab height. */
.stApp:has(.simulation-dashboard-preview-marker) .st-key-preview_workspace_navigation_bar { flex-wrap:nowrap; min-width:0; }
.stApp:has(.simulation-dashboard-preview-marker) .st-key-preview_navigation_checkpoint { flex:0 0 auto; max-width:360px; }
.stApp:has(.simulation-dashboard-preview-marker) .st-key-preview_navigation_checkpoint div[data-testid="stButton"] button[data-testid^="stBaseButton"] { min-height:44px; white-space:nowrap; }
.stApp:has(.simulation-dashboard-preview-marker) .st-key-preview_abm_scroll {
 width:100%; max-width:100%; overflow-x:auto; overflow-y:hidden;
}
.stApp:has(.simulation-dashboard-preview-marker) .st-key-preview_abm_scroll [data-testid="stPlotlyChart"] {
    width:460px !important; min-width:460px !important;
}
.stApp:has(.simulation-dashboard-preview-marker) .st-key-preview_abm_scroll > [data-testid="stElementContainer"] {
    width:460px !important; min-width:460px !important; overflow:visible;
}
@media(max-width:700px) {
 .st-key-dashboard_preview_columns > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] {
 flex-direction:column;
 }
 .st-key-dashboard_preview_columns > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
 width:100%; flex:1 1 100%; min-width:0;
 }
 :is(.st-key-preview_abm_columns,.st-key-preview_llm_columns,.st-key-preview_policy_columns,.st-key-preview_execution_columns,.st-key-preview_run_columns) > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] {
 flex-direction:column;
 }
 :is(.st-key-preview_abm_columns,.st-key-preview_llm_columns,.st-key-preview_policy_columns,.st-key-preview_execution_columns,.st-key-preview_run_columns) > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
 width:100%; flex:1 1 100%; min-width:0;
 }
}
</style>
"""


@st.fragment(key=FRAGMENT_KEY)
def render_preview(*, toolbox: Callable[[], None], architecture: Callable[[], None],
                   element: Callable[[], None], configuration: Callable[[], None],
                   upstream_signature: Callable[[], tuple],
                   abm_view: Callable[..., None] | None = None,
                   abm_synchronize: Callable[[], None] | None = None,
                   workflow_view: Callable[[], None] | None = None,
                   ensure_ready: Callable[[], bool] | None = None) -> None:
    if ensure_ready is not None and not ensure_ready():
        # A replacement covers only the run that consumed it.
        st.session_state.pop(dashboard_transition_view.REPLACEMENT_KEY, None)
        return
    retain_editor_values()
    _consume_route_intent()
    _show_route_toast()
    st.markdown('<div class="simulation-dashboard-preview-marker"></div>'+PREVIEW_CSS
                + dashboard_transition_view.WORKSPACE_CSS, unsafe_allow_html=True)
    from simulation_engine.interface_designs.dashboard_workflow_view import (
        current_route, open_route, reconcile_navigation, render_workspace_navigation,
        route_label)
    if workflow_view is not None:
        # Normalizes the main route (including the retired Configuration
        # route) against the workflow stage before any tab mounts.
        reconcile_navigation(st.session_state)
        # One full-width main tab row above every column layout. It stays
        # inside this container so the workspace wrapper keeps one delta
        # path on every route; a moved
        # wrapper could leave the previous route's subtree behind when a
        # second tab click is queued behind a running transition.
        with st.container(key='preview_navigation_shell'):
            render_workspace_navigation()
    # Every destination renders once inside the shared workspace wrapper,
    # which covers it while a newly selected tab is still rendering.
    dashboard_transition_view.render_workspace(
        st.session_state, current_route(st.session_state),
        lambda: _render_destination(
            toolbox=toolbox, architecture=architecture, element=element,
            configuration=configuration, upstream_signature=upstream_signature,
            abm_view=abm_view, abm_synchronize=abm_synchronize,
            workflow_view=workflow_view),
        label=route_label, open_route=open_route)


def _render_destination(*, toolbox, architecture, element, configuration,
                        upstream_signature, abm_view, abm_synchronize,
                        workflow_view) -> None:
    view = st.session_state.get(VIEW_KEY, 'Layer view')
    if workflow_view is not None and view != 'Layer view':
        # ABM view, LLM Models and Run own full-width grids, so the shell's
        # columns must not wrap them.
        st.session_state['_configuration_upstream_rendered_signature'] = None
        workflow_view()
        return
    if view == 'ABM view':
        # Legacy harness path: LLM configuration stays with the production
        # Configuration owner.
        st.session_state['_configuration_upstream_rendered_signature'] = None
        if abm_view is None:
            st.info('ABM view is not wired by this caller.')
            return
        abm_view(navigation=_render_abm_navigation,
                 synchronize=abm_synchronize or (lambda: None))
        return
    with st.container(key='dashboard_preview_columns'):
        columns = st.columns([3, 6, 5] if view == 'Layer view' else [3, 11], gap='small')
        with columns[0]:
            if workflow_view is None:
                st.radio('Workspace', _WORKSPACE_VIEWS, key=VIEW_KEY,
                         on_change=_route_changed, horizontal=True)
            if view == 'Layer view':
                toolbox()
        if view == 'Layer view':
            with columns[1]:
                architecture()
            with columns[2]:
                element()
            st.session_state['_configuration_upstream_rendered_signature'] = upstream_signature()
        else:
            st.session_state['_configuration_upstream_rendered_signature'] = None
            with columns[1]:
                # Existing production owner preserves every gate and run guard.
                configuration()
