"""Streamlit interface for building and locking simulation design artifacts.

This module hosts the complete UI workflow for authoring:
1. Network topology (layers, nodes, clusters, edges).
2. ABM decision-point grid states.
3. LLM provider/model/runtime request configuration.
4. Simulation loop execution ordering.

The lock progression is intentionally sequential so downstream configuration
always depends on stable upstream data:
topology lock -> provider/LLM lock -> grid lock -> spawn lock -> ABM lock ->
independent lifecycle/exposure/execution locks -> complete Run readiness.

All helper functions in this file are written to transform session state into
serialized payloads consumed by the runtime engine without mutating business
logic outside this UI module.
"""

from simulation_engine.interface_designs.lock_flow import runtime_authoring_context
from uuid import uuid4
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
import logging
import math
import os
import random as _rng
import re
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]

import streamlit as st
from simulation_engine.interface_designs import project_popup
from streamlit_tags import st_tags
from streamlit_flow import streamlit_flow
from streamlit_flow.elements import StreamlitFlowNode, StreamlitFlowEdge
from streamlit_flow.layouts import RadialLayout, ManualLayout
from streamlit_flow.state import StreamlitFlowState
from typing import Any, Callable
import functools
import json
import base64
import hashlib
import html
import requests

from shared_ui.run_progress_panel import MinorStep, RunProgressView, render_run_progress
from simulation_engine.interface_designs.response_preview_panel import render_response_preview
from simulation_engine.interface_designs.run_usage_panel import render_token_usage
from simulation_engine.headless.run_preferences import read_run_preferences
from simulation_engine.headless.monitoring import read_attempt_metadata, read_monitoring_run
from simulation_engine.headless.run_store import SimulationRunStore
from simulation_engine.headless.watcher import read_watcher_control
from simulation_engine.interface_designs.run_operations_panel import render_run_operations

from simulation_engine.interface_designs import contract_builder_helpers as cbh
from simulation_engine.interface_designs import cluster_profile_csv as cpc
from simulation_engine.interface_designs import element_settings_card_editor as esc
from simulation_engine.interface_designs import element_setup_view
from simulation_engine.interface_designs import preview_element_workspace as pew
from simulation_engine.interface_designs import design_window_routing
from simulation_engine.interface_designs import checkpoint_action_view
from simulation_engine.interface_designs import workspace_session_state
from simulation_engine.interface_designs import preview_static_chart
from simulation_engine.interface_designs import dashboard_transition_view
from simulation_engine.interface_designs import execution_structures
from simulation_engine.interface_designs.artifact_adapter import (
    ArtifactConflictError,
    ArtifactCorruptError,
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    ArtifactNameValidationError,
    ArtifactPathError,
    ArtifactProjectNotFoundError,
    ArtifactRecord,
    ArtifactRepository,
    ArtifactSnapshot,
    ArtifactUnsupportedVersionError,
    ArtifactValidationError,
    LoadedArtifact,
    build_artifact_snapshot,
    clear_project_workspace,
    replace_session_state_transactionally,
)
from simulation_engine.interface_designs import cross_layer_layout_helpers as clh
from simulation_engine.interface_designs import isolated_layer_layout_helpers as ilh
from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import topology_canvas_view as tcv
from simulation_engine.interface_designs import topology_toolbox_view
from simulation_engine.interface_designs import project_workspace_view
from simulation_engine.interface_designs.topology_action_transaction import (
    LazyRollbackTransaction,
)
from simulation_engine.interface_designs import abm_spawn_design as spawn_design
from simulation_engine.interface_designs.mermaid_render import (
    MermaidRenderRequest,
    render_topology_sequence_mermaid,
    topology_sequence_element_ids,
    topology_sequence_layer_pairs,
    topology_sequence_owner_pairs,
)
from simulation_engine.interface_designs.project_network_loader import (
    LOADED_PROJECT_NETWORK_STATE_KEY,
    replace_project_network_session,
)
from simulation_engine.headless import (
    SimulationProgressSnapshot,
    SimulationRunView,
    verify_simulation_report,
    save_verified_artifact_to_downloads,
    load_verified_simulation_artifact,
    read_active_simulation_attempt_id,
    read_simulation_run_view,
    reconcile_simulation_run,
    request_simulation_cancel,
    request_simulation_pause,
    continue_simulation_run,
    retry_unresolved_operation,
    retry_simulation_run,
    retry_simulation_finalization,
    start_simulation_run,
)
from simulation_engine.shared import pre_simulation_project_reader as project_publication_reader
from simulation_engine.shared.pre_simulation_project_reader import (
    LoadedNetworkPublication,
    NetworkPublication,
    load_network_publication,
)

from simulation_engine.spread_modules.integration_helpers import (
    DEFAULT_CRAWL_COLORS,
    DEFAULT_SEED,
    SEED_EDITOR_BASE_STATE,
    _layer_label as spread_layer_label,
    build_demo_request,
    build_run_input_signature,
    build_spread_config_payload,
    can_run_spread,
    default_initial_seed_subgrid_ids,
    default_transition_delays_for_layers,
    default_transition_spread_probabilities_for_layers,
    default_transition_thresholds_for_layers,
    displayed_hierarchy_text,
    hierarchy_preview_text,
    invalidate_stale_run_artifacts,
    move_crawl_color_in_hierarchy,
    normalize_crawl_colors,
    run_spread_demo_with_optional_gif,
    seed_editor_state_options,
    seed_state_from_seed_ids,
    seed_subgrid_ids_from_seed_state,
    set_seed_subgrid_state,
    spread_result_to_dp_color_maps,
    sync_crawl_color_membership,
    total_subgrids_for_geometry,
    transition_keys_for_layers,
    build_layers_for_crawl_colors,
)
from simulation_engine.spread_modules.render_result import render_figure_to_png_bytes, render_spread_frame_figure
from simulation_engine.spread_modules.spread_registry import (
    DEFAULT_SPREAD_MODULE_ID,
    get_spread_module_spec,
    list_spread_module_specs,
)

# interface_designs -> simulation_engine -> sim -> repo root
_LOGO_PATH = Path(__file__).resolve().parents[3] / "logo.jpeg"
_BITA_LOGO_PATH = Path(__file__).resolve().parents[3] / "BITA-main-page.png"
_page_config: dict[str, object] = {"layout": "wide"}
if _LOGO_PATH.is_file():
    _page_config["page_icon"] = str(_LOGO_PATH)
st.set_page_config(**_page_config)


# --- ABM grid and cluster defaults ---
GRID_SUBGRID_PAIRS = [
    (20, 20), (20, 10), (20, 5), (20, 4), (20, 2),(20,1),
    (18, 18), (18, 9), (18, 6), (18, 3), (18, 2), (18, 1),
    (16, 16), (16, 8), (16, 4), (16, 2), (16, 1),
    (15, 15), (15, 5), (15, 3), (15, 1),
    (14, 14), (14, 7), (14, 2), (14, 1),
    (12, 12), (12, 6), (12, 4), (12, 3), (12, 2), (12, 1),
    (10, 10), (10, 5), (10, 4), (10, 2), (10, 1),
    (9, 9), (9, 3), (9, 1),
    (8, 8), (8, 4), (8, 2), (8, 1)
]
CLUSTER_AGENT_MIN = 5
CLUSTER_AGENT_MAX = 100
CLUSTER_AGENT_DEFAULT = 10
CLUSTER_RADIUS_OPTIONS = [220, 320, 420]

CLUSTER_RADIUS_DEFAULT = 220 

ABM_SNAPSHOT_ACCESS_VALUES = ("personal", "personal_adjacent", "none", "full")
GENERATOR_ABM_ACCESS_VALUES = ("none", "local", "all")
AGENT_MEMORY_TOKEN_LIMIT_DEFAULT = 65000
ELEMENT_SETTINGS_PANEL_HEIGHT = 937
ELEMENT_SETTINGS_VIEW_SETTINGS = "runtime_settings"
ELEMENT_SETTINGS_VIEW_CONTRACT = "design"
ELEMENT_SETTINGS_VIEW_OPTIONS = (
    ELEMENT_SETTINGS_VIEW_SETTINGS,
    ELEMENT_SETTINGS_VIEW_CONTRACT,
)
ELEMENT_SETTINGS_VIEW_LEGACY_VALUES = {
    "Element Settings": ELEMENT_SETTINGS_VIEW_SETTINGS,
    "Contract Editor": ELEMENT_SETTINGS_VIEW_CONTRACT,
}
ELEMENT_SETTINGS_SAVE_RECEIPTS_KEY = "element_settings_save_receipts"
ELEMENT_IDENTITY_SAVE_RECEIPTS_KEY = "element_identity_save_receipts"
ELEMENT_IDENTITY_DRAFTS_KEY = "element_identity_drafts"
ELEMENT_SETTINGS_PENDING_PICKER_SYNC_KEY = (
    "element_settings_pending_picker_sync"
)
CLUSTER_PROFILE_IMPORT_EVENTS_KEY = (
    "element_settings_cluster_profile_import_events"
)
CLUSTER_PROFILE_IMPORT_RECEIPTS_KEY = (
    "element_settings_cluster_profile_import_receipts"
)
ELEMENT_SETUP_FEEDBACK_QUEUE_KEY = "element_settings_feedback_queue"
CLUSTER_PROMPT_DRAFT_KEY = pte.CLUSTER_PROMPT_DRAFT_KEY
CLUSTER_PROMPT_DRAFT_SCHEMA_VERSION = 1
CLUSTER_PROMPT_PAGE_TASK_PLANNER = "task_planner"
CLUSTER_PROMPT_PAGE_SIMULATION_AGENT = "simulation_agent"
CLUSTER_PROMPT_PAGE_TOOL_PLANNER = "tool_planner"
CLUSTER_PROMPT_PAGE_TEMPORARY_EXIT = "temporary_exit"
DEFAULT_PUSH_INACTIVE_SNAPSHOTS = True
LIFECYCLE_COLOR_ORDER = ("white", "yellow", "orange", "red", "blue")
MANUAL_ABM_MODE = "manual"
SPREAD_MODE_PREFIX = "spread:"
DEFAULT_SPREAD_GIF_FPS = 4
DEFAULT_SPREAD_GIF_DPI = 120


SIMULATION_ENGINE_FLAT_DARK_CSS = """
<style>
    .stApp:has(.simulation-engine-flat-page-marker),
    body:has(.simulation-engine-flat-page-marker) {
        --sim-flat-bg: #000000;
        --sim-flat-well: #020202;
        --sim-flat-inset: #030303;
        --sim-flat-surface: #050505;
        --sim-flat-metric: #080808;
        --sim-flat-raised: #090909;
        --sim-flat-border: #242424;
        --sim-flat-border-strong: #343434;
        --sim-flat-text: #f5f5f5;
        --sim-flat-soft: #c8c8c8;
        --sim-flat-muted: #8d8d8d;
        --sim-flat-accent: #8fb7ff;
        background: var(--sim-flat-bg);
        color: var(--sim-flat-text);
    }
    .simulation-engine-flat-page-marker {
        display: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stMarkdownContainer"]:has(
        > .simulation-engine-flat-page-marker
    ) {
        display: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker),
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stAppViewContainer"],
    .stApp:has(.simulation-engine-flat-page-marker) [data-testid="stMain"],
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stMainBlockContainer"] {
        background: var(--sim-flat-bg);
        color: var(--sim-flat-text);
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    header[data-testid="stHeader"],
    .stApp:has(.simulation-engine-flat-page-marker)
    section[data-testid="stSidebar"] {
        background: var(--sim-flat-bg);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    section[data-testid="stSidebar"] {
        border-right: 1px solid var(--sim-flat-border);
    }
    .stApp:has(.simulation-engine-flat-page-marker) h1,
    .stApp:has(.simulation-engine-flat-page-marker) h2,
    .stApp:has(.simulation-engine-flat-page-marker) h3,
    .stApp:has(.simulation-engine-flat-page-marker) h4,
    .stApp:has(.simulation-engine-flat-page-marker) h5,
    .stApp:has(.simulation-engine-flat-page-marker) h6,
    .stApp:has(.simulation-engine-flat-page-marker) p,
    .stApp:has(.simulation-engine-flat-page-marker) li,
    .stApp:has(.simulation-engine-flat-page-marker) label,
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stMarkdownContainer"] {
        color: var(--sim-flat-text);
    }
    .stApp:has(.simulation-engine-flat-page-marker) h1 {
        color: #ffffff;
    }
    .stApp:has(.simulation-engine-flat-page-marker) h1 .simulation-engine-project-name {
        margin-left: .75rem;
        color: var(--sim-flat-muted);
        font-size: 1.05rem;
        font-weight: 500;
        letter-spacing: 0;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stCaptionContainer"],
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stCaptionContainer"] p {
        color: var(--sim-flat-muted);
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stWidgetLabel"],
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stWidgetLabel"] p {
        color: var(--sim-flat-muted);
        font-size: .66rem;
        font-weight: 750;
        letter-spacing: .06em;
        text-transform: uppercase;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stVerticalBlockBorderWrapper"],
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stVerticalBlock"][data-test-scroll-behavior],
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stForm"] {
        border-color: var(--sim-flat-border);
        border-radius: 2px;
        background: var(--sim-flat-surface);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stExpander"] {
        border: 1px solid var(--sim-flat-border);
        border-radius: 2px;
        background: var(--sim-flat-well);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stExpander"] details,
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stExpander"] summary {
        border-radius: 2px;
        background: transparent;
        color: var(--sim-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stExpander"] summary:hover {
        background: #171717;
        color: #ffffff;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-baseweb="tab-list"] {
        border-bottom: 1px solid var(--sim-flat-border);
        background: transparent;
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    button[data-baseweb="tab"],
    .stApp:has(.simulation-engine-flat-page-marker) button[role="tab"] {
        border-radius: 2px 2px 0 0;
        background: transparent;
        color: var(--sim-flat-muted);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    button[data-baseweb="tab"]:hover,
    .stApp:has(.simulation-engine-flat-page-marker) button[role="tab"]:hover {
        background: #171717;
        color: var(--sim-flat-soft);
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    button[data-baseweb="tab"][aria-selected="true"],
    .stApp:has(.simulation-engine-flat-page-marker)
    button[role="tab"][aria-selected="true"] {
        border-bottom-color: var(--sim-flat-accent);
        background: var(--sim-flat-inset);
        color: #ffffff;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stButton"] button,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stDownloadButton"] button,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stLinkButton"] a {
        min-height: 2.35rem;
        border: 1px solid #f5f5f5;
        border-radius: 2px;
        background: #f5f5f5;
        color: #000000;
        box-shadow: none;
        font-size: .74rem;
        font-weight: 780;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stButton"] button p,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stButton"] button svg,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button p,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button svg,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stDownloadButton"] button p,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stDownloadButton"] button svg,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stLinkButton"] a p,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stLinkButton"] a svg {
        color: #000000;
        fill: #000000;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stButton"] button:hover,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button:hover,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stDownloadButton"] button:hover,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stLinkButton"] a:hover {
        border-color: #ffffff;
        background: #ffffff;
        color: #000000;
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stButton"] button:disabled,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button:disabled,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stDownloadButton"] button:disabled {
        border-color: #303030;
        background: #141414;
        color: #606060;
        box-shadow: none;
        cursor: not-allowed;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stButton"] button:disabled p,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stButton"] button:disabled svg,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button:disabled p,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button:disabled svg,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stDownloadButton"] button:disabled p,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stDownloadButton"] button:disabled svg {
        color: #606060;
        fill: #606060;
    }
    .stApp:has(.simulation-engine-flat-page-marker) button:focus-visible,
    .stApp:has(.simulation-engine-flat-page-marker) a:focus-visible,
    .stApp:has(.simulation-engine-flat-page-marker) input:focus-visible,
    .stApp:has(.simulation-engine-flat-page-marker) textarea:focus-visible,
    .stApp:has(.simulation-engine-flat-page-marker) [role="slider"]:focus-visible,
    body:has(.simulation-engine-flat-page-marker)
    [role="option"]:focus-visible {
        outline: 2px solid var(--sim-flat-accent);
        outline-offset: 2px;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-baseweb="select"] > div,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-baseweb="input"],
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-baseweb="textarea"],
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stNumberInput"] > div > div,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stTextInputRootElement"] {
        border-color: var(--sim-flat-border-strong);
        border-radius: 2px;
        background: var(--sim-flat-raised);
        color: var(--sim-flat-text);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-baseweb="select"] > div:hover,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-baseweb="input"]:hover,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-baseweb="textarea"]:hover {
        border-color: #505050;
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-baseweb="select"] > div:focus-within,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-baseweb="input"]:focus-within,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-baseweb="textarea"]:focus-within,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stNumberInput"] > div > div:focus-within,
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stTextInputRootElement"]:focus-within {
        border-color: var(--sim-flat-accent);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker) input,
    .stApp:has(.simulation-engine-flat-page-marker) textarea {
        background: transparent;
        color: var(--sim-flat-text);
    }
    .stApp:has(.simulation-engine-flat-page-marker) input::placeholder,
    .stApp:has(.simulation-engine-flat-page-marker) textarea::placeholder {
        color: #606060;
        opacity: 1;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    input:disabled,
    .stApp:has(.simulation-engine-flat-page-marker)
    textarea:disabled {
        color: #606060;
        -webkit-text-fill-color: #606060;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stNumberInput"] button {
        border-color: var(--sim-flat-border-strong);
        border-radius: 2px;
        background: transparent;
        color: var(--sim-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stNumberInput"] button:hover {
        background: #171717;
        color: #ffffff;
    }
    /* Scope through body so the same native tag styles reach portal dialogs.
       Streamlit's current multiselect uses data-tag; retain Base Web support. */
    body:has(.simulation-engine-flat-page-marker)
    [data-testid="stMultiSelect"] .react-aria-ComboBox > [role="group"] {
        border: 1px solid var(--sim-flat-border-strong);
        border-radius: 2px;
        background: var(--sim-flat-raised);
        color: var(--sim-flat-text);
        box-shadow: none;
    }
    body:has(.simulation-engine-flat-page-marker)
    [data-testid="stMultiSelect"] .react-aria-ComboBox > [role="group"]:focus-within {
        border-color: var(--sim-flat-accent);
    }
    body:has(.simulation-engine-flat-page-marker)
    [data-testid="stMultiSelect"] [data-tag],
    body:has(.simulation-engine-flat-page-marker)
    span[data-baseweb="tag"] {
        border: 1px solid var(--sim-flat-border-strong);
        border-radius: 2px;
        background: var(--sim-flat-raised);
        color: var(--sim-flat-text);
        box-shadow: none;
    }
    body:has(.simulation-engine-flat-page-marker)
    [data-testid="stMultiSelect"] [data-tag] span,
    body:has(.simulation-engine-flat-page-marker)
    span[data-baseweb="tag"] span,
    body:has(.simulation-engine-flat-page-marker)
    span[data-baseweb="tag"] svg {
        color: inherit;
    }
    body:has(.simulation-engine-flat-page-marker)
    [data-testid="stMultiSelect"] [data-tag] button {
        border: 0;
        border-radius: 2px;
        background: transparent;
        color: inherit;
        box-shadow: none;
    }
    body:has(.simulation-engine-flat-page-marker)
    [data-testid="stMultiSelect"] [data-tag] button:hover {
        background: #171717;
    }
    body:has(.simulation-engine-flat-page-marker)
    [data-testid="stMultiSelect"] [data-tag]:focus-visible,
    body:has(.simulation-engine-flat-page-marker)
    [data-testid="stMultiSelect"] [data-tag] button:focus-visible {
        outline: 2px solid var(--sim-flat-accent);
        outline-offset: 2px;
    }
    body:has(.simulation-engine-flat-page-marker)
    [data-testid="stMultiSelect"] .react-aria-ComboBox > [role="group"][data-disabled],
    body:has(.simulation-engine-flat-page-marker)
    [data-testid="stMultiSelect"] [data-disabled] [data-tag] {
        border-color: #303030;
        background: #141414;
        color: #606060;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stCheckbox"] label > div:first-child {
        border: 1px solid var(--sim-flat-border-strong);
        border-radius: 2px;
        background: var(--sim-flat-raised);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stCheckbox"] label:hover > div:first-child {
        border-color: #505050;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stCheckbox"]
    label:has(input[aria-checked="true"]) > div:first-child {
        border-color: #f5f5f5;
        background: #f5f5f5;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stCheckbox"]
    label:has(input:focus-visible) > div:first-child {
        outline: 2px solid var(--sim-flat-accent);
        outline-offset: 2px;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    button[role="switch"] {
        border: 1px solid var(--sim-flat-border-strong);
        background: #141414;
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    button[role="switch"][aria-checked="true"] {
        border-color: #f5f5f5;
        background: #f5f5f5;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-baseweb="slider"] [role="slider"] {
        border-color: #f5f5f5;
        background: #f5f5f5;
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-baseweb="slider"] [role="progressbar"] {
        background: var(--sim-flat-soft);
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stDataFrame"],
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stMetric"] {
        border: 1px solid var(--sim-flat-border);
        border-radius: 2px;
        background: var(--sim-flat-metric);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stDataFrame"] button {
        border: 0;
        border-radius: 2px;
        background: transparent;
        color: var(--sim-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    div[data-testid="stDataFrame"] button:hover {
        background: #171717;
        color: #ffffff;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stAlert"],
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stAlertContainer"] {
        border: 1px solid var(--sim-flat-border-strong);
        border-radius: 2px;
        background: var(--sim-flat-metric);
        color: var(--sim-flat-soft);
        box-shadow: none;
    }
    body:has(.simulation-engine-flat-page-marker)
    [data-testid="stBadge"],
    body:has(.simulation-engine-flat-page-marker)
    .stMarkdownBadge {
        border: 1px solid var(--sim-flat-border-strong);
        border-radius: 2px;
        background: var(--sim-flat-raised) !important;
        color: var(--sim-flat-soft) !important;
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stCode"],
    .stApp:has(.simulation-engine-flat-page-marker) pre {
        border-color: var(--sim-flat-border);
        border-radius: 2px;
        background: var(--sim-flat-metric);
        color: var(--sim-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stMarkdownContainer"] code {
        border: 1px solid var(--sim-flat-border-strong);
        border-radius: 2px;
        background: var(--sim-flat-raised);
        color: var(--sim-flat-accent);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stCode"] button {
        border: 1px solid var(--sim-flat-border-strong);
        border-radius: 2px;
        background: transparent;
        color: var(--sim-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stCode"] button:hover {
        background: #171717;
        color: #ffffff;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stSpinner"] {
        color: var(--sim-flat-muted);
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stSpinner"] svg {
        color: var(--sim-flat-accent);
        fill: var(--sim-flat-accent);
    }
    .stApp:has(.simulation-engine-flat-page-marker) hr {
        border-color: var(--sim-flat-border);
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stSidebarNav"] a {
        border-radius: 2px;
        background: transparent;
        color: var(--sim-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stSidebarNav"] a:hover {
        background: #171717;
        color: #ffffff;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stSidebarNav"] a[aria-current="page"] {
        background: #f5f5f5;
        color: #000000;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stSidebarNav"] a[aria-current="page"] p,
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stSidebarNav"] a[aria-current="page"] span,
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stSidebarNav"] a[aria-current="page"] svg {
        color: #000000;
        fill: #000000;
    }
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stMainBlockContainer"],
    .stApp:has(.simulation-engine-flat-page-marker)
    [data-testid="stSidebarContent"],
    .stApp:has(.simulation-engine-flat-page-marker) textarea {
        scrollbar-color: #555555 #111111;
    }
    body:has(.simulation-engine-flat-page-marker)
    [data-baseweb="popover"] > div,
    body:has(.simulation-engine-flat-page-marker)
    [data-baseweb="menu"],
    body:has(.simulation-engine-flat-page-marker)
    [role="listbox"] {
        border: 1px solid var(--sim-flat-border-strong);
        border-radius: 2px;
        background: var(--sim-flat-raised);
        color: var(--sim-flat-text);
        box-shadow: none;
        scrollbar-color: #555555 #111111;
    }
    body:has(.simulation-engine-flat-page-marker) [role="option"] {
        border-radius: 2px;
        background: transparent;
        color: var(--sim-flat-soft);
    }
    body:has(.simulation-engine-flat-page-marker) [role="option"]:hover,
    body:has(.simulation-engine-flat-page-marker)
    [role="option"][aria-selected="true"] {
        background: #171717;
        color: #ffffff;
    }
    body:has(.simulation-engine-flat-page-marker)
    [data-baseweb="tooltip"] {
        border: 1px solid var(--sim-flat-border-strong);
        border-radius: 2px;
        background: #171717;
        color: var(--sim-flat-text);
        box-shadow: none;
    }
    body:has(.simulation-engine-flat-page-marker)
    [data-testid="stDialog"] [role="dialog"],
    body:has(.simulation-engine-flat-page-marker)
    [data-baseweb="modal"] [role="dialog"] {
        border: 1px solid var(--sim-flat-border-strong);
        border-radius: 2px;
        background: var(--sim-flat-surface);
        color: var(--sim-flat-text);
        box-shadow: none;
    }
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] [data-testid="stWidgetLabel"],
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] [data-testid="stWidgetLabel"] p {
        color: var(--sim-flat-muted);
        font-size: .66rem;
        font-weight: 750;
        letter-spacing: .06em;
        text-transform: uppercase;
    }
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-baseweb="select"] > div,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-baseweb="input"],
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-baseweb="textarea"],
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stNumberInput"] > div > div,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stTextInputRootElement"] {
        border-color: var(--sim-flat-border-strong);
        border-radius: 2px;
        background: var(--sim-flat-raised);
        color: var(--sim-flat-text);
        box-shadow: none;
    }
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-baseweb="select"] > div:focus-within,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-baseweb="input"]:focus-within,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-baseweb="textarea"]:focus-within,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stNumberInput"] > div > div:focus-within,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stTextInputRootElement"]:focus-within {
        border-color: var(--sim-flat-accent);
        box-shadow: none;
    }
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] input,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] textarea {
        background: transparent;
        color: var(--sim-flat-text);
    }
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] input::placeholder,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] textarea::placeholder {
        color: #606060;
        opacity: 1;
    }
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stButton"] button,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stFormSubmitButton"] button,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stDownloadButton"] button {
        min-height: 2.35rem;
        border: 1px solid #f5f5f5;
        border-radius: 2px;
        background: #f5f5f5;
        color: #000000;
        box-shadow: none;
        font-size: .74rem;
        font-weight: 780;
    }
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stButton"] button p,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stButton"] button svg,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stFormSubmitButton"] button p,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stFormSubmitButton"] button svg,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stDownloadButton"] button p,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stDownloadButton"] button svg {
        color: #000000;
        fill: #000000;
    }
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stButton"] button:hover,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stFormSubmitButton"] button:hover,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stDownloadButton"] button:hover {
        border-color: #ffffff;
        background: #ffffff;
        color: #000000;
        box-shadow: none;
    }
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stButton"] button:disabled,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stFormSubmitButton"] button:disabled,
    body:has(.simulation-engine-flat-page-marker)
    [role="dialog"] div[data-testid="stDownloadButton"] button:disabled {
        border-color: #303030;
        background: #141414;
        color: #606060;
        box-shadow: none;
        cursor: not-allowed;
    }
    body:has(.simulation-engine-flat-page-marker)
    [data-testid="stToast"] {
        border: 1px solid var(--sim-flat-border-strong);
        border-radius: 2px;
        background: var(--sim-flat-metric);
        color: var(--sim-flat-soft);
        box-shadow: none;
    }
</style>
"""




# --- LLM provider and model configuration defaults ---
# Provider/model catalogs and parameter maps live in
# simulation_engine.llm.llm_config_panel_sim_engine and are imported below.


# --- LLM provider configuration helpers ---











from simulation_engine.sub_agents.decomposition_settings import normalize_decomposition_settings
from simulation_engine.sub_agents.generator_settings import (
    DEFAULT_GENERATOR_MAX_TOOL_TASKS,
    validate_generator_task_limit,
)
from simulation_engine.sub_agents.agent_prompt_design import (
    AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
    AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4,
    AgentPromptDesignError,
    LEGACY_AGENT_PROMPT_FIELDS,
    reject_legacy_agent_prompt_fields,
    validate_authored_items,
    validate_agent_prompt_design,
    validate_sharing_policy,
    validate_temporary_exit_rules,
)
from simulation_engine.contracts.agent_grounding_contract import (
    normalize_agent_pathways,
    validate_agent_profile,
)

from simulation_engine.interface_designs.abm_grid_design_section import (
    _cached_spread_result_png,
    _cell_capacity_for_agent_count,
    _current_locked_abm_payload,
    _current_spread_abm_run_payload_from_session,
    _initialize_manual_abm_state,
    _initialize_spread_abm_state,
    _is_spread_mode,
    _manual_abm_mode_options,
    _manual_dp_colors_from_state,
    _manual_preview_dp_color_map,
    _normalize_subgrid_color_map,
    _on_lock_abm_design,
    _on_run_spread_abm,
    _on_unlock_abm_design,
    _render_inline_figure,
    _render_inline_media_bytes,
    _render_spread_param_widget,
    _reset_manual_abm_state,
    _reset_spread_abm_state,
    _resolved_abm_payload_for_export,
    _spread_module_id_from_mode,
    _switch_abm_authoring_mode,
    add_new_tab,
    build_locked_abm_payload,
    remove_last_dp,
    render_abm_design_section,
)
from simulation_engine.interface_designs.lifecycle_config_section import (
    _build_locked_lifecycle_payload,
    _default_lifecycle_rule_rows,
    _ensure_lifecycle_rule_rows_initialized,
    _extract_locked_lifecycle_colors,
    _lifecycle_rows_signature,
    _lifecycle_unlock_is_blocked,
    _normalize_lifecycle_rule_rows,
    _render_lifecycle_configuration_section,
    _reset_lifecycle_configuration_state,
    _sorted_lifecycle_colors,
    lock_lifecycle_configuration,
    render_lifecycle_configuration_section,
    unlock_lifecycle_configuration,
)
from simulation_engine.interface_designs.configuration_fragment_routing import (
    CONFIGURATION_FRAGMENT_KEY,
    configuration_render_context,
    flush_configuration_refresh,
)

from simulation_engine.interface_designs.lock_flow import (
    abm_progress_is_locked,
    llm_unlock_is_blocked,
    network_unlock_is_blocked,
)
from simulation_engine.interface_designs.exposure_ui import (
    apply_prepared_exposure_design,
    ensure_exposure_design_state,
    export_exposure_design_state,
    get_locked_exposure_compilation,
    prepare_exposure_design_restoration,
    render_exposure_design_section,
)
from simulation_engine.runtime.exposure_backend import (
    ExposureValidationError,
    element_identity_key,
    index_exposure_entries,
)
from simulation_engine.interface_designs.run_readiness import (
    SimulationRunReadinessReport,
    build_simulation_run_readiness,
    build_simulation_run_readiness_view,
)
from simulation_engine.interface_designs.ui_feedback import (
    compact_items,
    render_empty_state,
    render_issue,
    render_json_details,
    render_locked_summary,
    render_prerequisite,
    render_read_only,
    toast_success,
)
from simulation_engine.llm.llm_config_panel_sim_engine import (
    AGENT_NAMESPACES as SIM_ENGINE_AGENT_LLM_NAMESPACES,
    GENERATOR_NAMESPACE as SIM_ENGINE_GENERATOR_LLM_NAMESPACE,
    PROVIDER_DISPLAY_MAP,
    _read_provider_config,
    render_sim_engine_llm_configuration,
    restore_sim_engine_llm_artifact_state,
    shared_provider_locked,
    validate_sim_engine_llm_artifact_state,
)
from simulation_engine.llm.llm_model_capabilities_sim_engine import (
    SIM_ENGINE_AGENT_LLM_ROLES,
    SIM_ENGINE_GENERATOR_LLM_ROLES,
    SIM_ENGINE_LLM_SCHEMA_VERSION,
    validate_sim_engine_llm_configuration,
)


from simulation_engine.interface_designs.authoring_checkpoint_contract import (
    CheckpointBindings,
    CheckpointError,
    bind_checkpoint_interface,
)
from simulation_engine.interface_designs import authoring_checkpoint_service as checkpoint_service


logger = logging.getLogger(__name__)
ARTIFACT_RUNTIME_ROOT_ENV = "SIMULATION_ARTIFACT_RUNTIME_ROOT"
ARTIFACT_REPOSITORY = ArtifactRepository(
    os.environ.get(ARTIFACT_RUNTIME_ROOT_ENV, PACKAGE_ROOT / "runtime_data")
)
ACTIVE_SIMULATION_PROJECT_KEY = "active_simulation_project_id"
SIMULATION_PROJECT_SELECTOR_KEY = "simulation_project_selector"
SIMULATION_PROJECT_NOTICE_KEY = "simulation_project_notice"
ARTIFACT_NAME_RESET_KEY = "simulation_artifact_name_reset"
PENDING_ARTIFACT_LOAD_KEY = "pending_simulation_artifact_load"
PENDING_PROJECT_SWITCH_KEY = "pending_simulation_project_switch"
ARTIFACT_RESTORE_FAILURE_KEY = "artifact_restore_failure"


def _checkpoint_blocked_reason(project_id: str) -> str | None:
    """Consumption-time checkpoint guard; disabled UI alone is insufficient."""
    if str(st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY) or "") != str(project_id or ""):
        return "The active Simulation Project changed. Try again."
    if not list(st.session_state.get("layer_", []) or []):
        return "Add a topology layer before saving a checkpoint."
    if st.session_state.get("simulation_headless_project_active"):
        return "Checkpoints are unavailable while a simulation is running."
    try:
        active = _simulation_run_is_nonterminal(_read_project_simulation_view(project_id))
    except Exception:
        logger.exception("Checkpoint run-ownership check failed")
        return "Simulation run ownership could not be verified. Try again."
    return "Checkpoints are unavailable while a simulation is running." if active else None


# Lambdas resolve the interface helpers at call time (defined further below).
bind_checkpoint_interface(CheckpointBindings(
    repository=ARTIFACT_REPOSITORY,
    serialize_applied=lambda: _serialize_simulation_design_artifact(),
    blocked_reason=lambda project_id: _checkpoint_blocked_reason(project_id),
    generation=lambda state: (state.get(ACTIVE_SIMULATION_PROJECT_KEY), state.get("active_run_id")),
))


def _configured_llm_output_caps(element_scope: str) -> dict[str, int]:
    bundle = st.session_state.get("sim_engine_llm_configuration")
    if not isinstance(bundle, dict):
        return {}
    descriptors: dict[str, Any]
    if element_scope == "generator":
        generator = bundle.get("generator")
        if not isinstance(generator, dict):
            return {}
        descriptors = {
            f"Generator {role.title()}": generator.get(role)
            for role in SIM_ENGINE_GENERATOR_LLM_ROLES
        }
    else:
        agent = bundle.get("agent")
        if not isinstance(agent, dict):
            return {}
        descriptors = {
            role.replace("_", " ").title(): agent.get(role)
            for role in SIM_ENGINE_AGENT_LLM_ROLES
        }
    caps: dict[str, int] = {}
    for label, descriptor in descriptors.items():
        if not isinstance(descriptor, dict):
            continue
        kwargs = descriptor.get("request_kwargs")
        cap = kwargs.get("max_tokens") if isinstance(kwargs, dict) else None
        if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
            caps[label] = cap
    return caps


def _render_token_budget_note(
    *,
    memory_token_limit: int | None = None,
    element_scope: str = "This element",
) -> None:
    llm_scope = "generator" if "generator" in element_scope.casefold() else "agent"
    caps = _configured_llm_output_caps(llm_scope)
    lines = ["Token budget math: input_tokens + output_tokens <= model_context_window."]
    if caps:
        rendered = ", ".join(f"{role}={value}" for role, value in caps.items())
        lines.append(f"Configured LLM output caps (max_tokens): {rendered}.")
    else:
        lines.append(
            "No locked max_tokens value is available yet; output limits do not replace the model context-window limit."
        )
    if memory_token_limit is not None:
        lines.append(
            f"{element_scope} memory_token_limit = {memory_token_limit}. "
            "This is a memory retention threshold, not a prompt cap or output cap."
        )
    lines.append(
        "ABM snapshots, network snapshots, documents, and prompt framing also consume input tokens."
    )

from simulation_engine.interface_designs.sim_loop_config import (
    _normalize_conditional_execution_rows,
    build_sim_loop_content,
    conditional_execution_config_from_rows,
    conditional_execution_rows_from_config,
    ensure_sim_loop_config_state,
    normalize_conditional_execution_config,
    render_sim_loop_config,
    reset_sim_loop_transient_state,
)


@dataclass
class layer_container:
    """Canvas state container for one user-authored network layer.

    Attributes:
        layer_id: Numeric layer identifier displayed on the canvas.
        nodes: List of ``StreamlitFlowNode`` objects currently on the layer.
        edges: List of ``StreamlitFlowEdge`` objects currently on the layer.
        node_form: Per-node form snapshots used by the element settings panel.
        cluster_membership: Cached mapping ``cluster_id -> set(agent_ids)`` used
            for cluster expansion and visibility logic.
        cluster_form: Optional cluster-level form snapshots that can be applied
            to member agents in bulk.
        layer_kind: Origin type — ``"manual"`` for user-created layers,
            ``"isolated_import"`` for network-engine isolated layer imports,
            ``"cross_layer_synthetic"`` for cross-layer synthetic layers.
        layer_key: Stable identifier from the network engine (e.g.
            ``"citizen_type_1"``).  Empty for manually created layers.
        layer_label: Human-readable label from the network engine (e.g.
            ``"Layer citizen_type_1"``).  Empty for manually created layers.
        edge_metadata: Extra attributes per directed edge, keyed by
            ``"source_id->target_id"``.  Populated during network-engine
            imports and forwarded to signaling payloads at topology lock.
    """
    layer_id : int
    nodes: list = field(default_factory=list)
    edges : list = field(default_factory=list)
    node_form :dict[str, dict[str, Any]] = field(default_factory = dict)
    cluster_membership : dict[str, set[str]] = field(default_factory=dict)
    cluster_form: dict[str, dict[str, Any]] = field(default_factory=dict)
    layer_kind: str = "manual"
    layer_key: str = ""
    layer_label: str = ""
    edge_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    layer_meta: dict[str, Any] = field(default_factory=dict)



def normalize_abm_snapshot_access(value: Any, default: str = "personal") -> str:
    """Normalize Agent ABM access to one of the canonical UI values."""
    normalized_default = str(default).strip().lower()
    if normalized_default not in ABM_SNAPSHOT_ACCESS_VALUES:
        normalized_default = "personal"
    normalized = str(value).strip().lower()
    return (
        normalized
        if normalized in ABM_SNAPSHOT_ACCESS_VALUES
        else normalized_default
    )


def abm_snapshot_access_label(value: str) -> str:
    """Return the user-facing label for Agent ABM access."""
    return {
        "personal": "Personal",
        "personal_adjacent": "Personal + adjacent",
        "none": "No access",
        "full": "All",
    }.get(value, "Personal")


def normalize_generator_abm_access(value: Any) -> str:
    """Normalize current and legacy Generator ABM access values."""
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
    """Return a user-facing label for Generator ABM access."""
    return {
        "all": "All (entire ABM)",
        "local": "Local (per-sender subgrid)",
        "none": "None",
    }.get(value, "None")


def normalize_generator_descriptor(
    descriptor: dict[str, Any] | None,
    *,
    generator_id: Any = None,
) -> dict[str, Any]:
    """Normalize Generator persistence and remove legacy network access."""
    normalized = dict(descriptor or {})
    resolved_id = normalized.get("id", generator_id)
    if resolved_id is not None:
        if str(resolved_id).strip().casefold() in {"terminate", "temporary_exit"}:
            raise ValueError(
                f"Generator id {resolved_id!r} is reserved for Agent lifecycle controls"
            )
        normalized["id"] = str(resolved_id)
    normalized["type"] = "generator"
    normalized["abm_snapshot_access"] = normalize_generator_abm_access(
        normalized.get("abm_snapshot_access", "none")
    )
    normalized["max_tool_tasks"] = validate_generator_task_limit(
        normalized.get("max_tool_tasks", DEFAULT_GENERATOR_MAX_TOOL_TASKS),
        generator_id=normalized.get("id", generator_id),
    )
    normalized.pop("network_snapshot_access", None)
    return normalized


def normalize_push_inactive_snapshots(value: Any, default: bool = DEFAULT_PUSH_INACTIVE_SNAPSHOTS) -> bool:
    """Normalize inactive-snapshot push control to a stable boolean."""
    if isinstance(value, bool):
        return value
    return bool(default)


def normalize_agent_type(value: Any) -> str | None:
    """Normalize semantic agent type metadata to a non-empty string."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    normalized = str(value).strip()
    return normalized or None


CONDITIONAL_EXECUTION_COLUMNS = [
    "flow_id",
    "stage_index",
    "layer_id",
    "trigger_color",
    "agent_type",
    "agent_ids",
    "generator_id",
    "action",
]








































def _is_cross_layer_synthetic(layer_obj: Any) -> bool:
    return str(getattr(layer_obj, "layer_kind", "")).strip() == "cross_layer_synthetic"


def _repair_duplicate_synthetic_layer_ids(
    layers: list[layer_container],
) -> None:
    """Repair only synthetic layer-ID collisions while preserving source IDs."""
    source_layers = [
        layer for layer in layers if not _is_cross_layer_synthetic(layer)
    ]
    source_layer_ids = [int(layer.layer_id) for layer in source_layers]
    if len(source_layer_ids) != len(set(source_layer_ids)):
        raise ValueError("Topology contains duplicate source layer IDs.")

    layer_ids = [int(layer.layer_id) for layer in layers]
    if len(layer_ids) == len(set(layer_ids)):
        return

    synthetic_layers = [
        layer for layer in layers if _is_cross_layer_synthetic(layer)
    ]
    synthetic_id_counts: dict[int, int] = {}
    for layer in synthetic_layers:
        layer_id = int(layer.layer_id)
        synthetic_id_counts[layer_id] = synthetic_id_counts.get(layer_id, 0) + 1

    claimed_ids = set(source_layer_ids)
    claimed_ids.update(
        int(layer.layer_id)
        for layer in synthetic_layers
        if synthetic_id_counts[int(layer.layer_id)] == 1
        and int(layer.layer_id) not in claimed_ids
    )
    next_layer_id = max(source_layer_ids, default=0) + 1

    for layer in synthetic_layers:
        layer_id = int(layer.layer_id)
        is_unique_synthetic_id = synthetic_id_counts[layer_id] == 1
        if is_unique_synthetic_id and layer_id not in source_layer_ids:
            continue
        if layer_id not in claimed_ids:
            claimed_ids.add(layer_id)
            continue
        while next_layer_id in claimed_ids:
            next_layer_id += 1
        layer.layer_id = next_layer_id
        claimed_ids.add(next_layer_id)
        next_layer_id += 1


def _ensure_layer_key(layer_obj: layer_container) -> str:
    """Return the layer's key, auto-assigning one if empty."""
    key = str(getattr(layer_obj, "layer_key", "") or "").strip()
    if not key:
        key = f"layer_{layer_obj.layer_id}"
        layer_obj.layer_key = key
    return key


def _runtime_element_type_for_identifier(
    identifier: str,
    *,
    node_data: dict[str, Any] | None = None,
    agent_descriptors: Mapping[Any, Any] | None = None,
    generator_descriptors: Mapping[Any, Any] | None = None,
) -> str | None:
    """Resolve one non-cluster element kind without relying on ID prefixes."""
    element_id = str(identifier or "").strip()
    if not element_id or is_cluster_id(element_id):
        return None

    effective_generators = (
        st.session_state.get("generator_descriptors", {})
        if generator_descriptors is None
        else generator_descriptors
    )
    if element_id in effective_generators:
        return "generator"

    effective_agents = (
        st.session_state.get("agent_descriptors", {})
        if agent_descriptors is None
        else agent_descriptors
    )
    if element_id in effective_agents:
        return "agent"

    normalized_node_data = node_data or {}
    explicit_type = str(
        normalized_node_data.get("element_type")
        or normalized_node_data.get("type")
        or ""
    ).strip().lower()
    if explicit_type in {"agent", "generator"}:
        return explicit_type

    if element_id.startswith("generator-"):
        return "generator"
    if element_id.startswith("agent-"):
        return "agent"
    return None


def _runtime_element_type_for_node(node_obj: Any) -> str | None:
    """Resolve the runtime element kind for one canvas node object."""
    return _runtime_element_type_for_identifier(
        str(getattr(node_obj, "id", "") or ""),
        node_data=getattr(node_obj, "data", {}) or {},
    )


def _is_agent_identifier(
    identifier: str,
    *,
    node_data: dict[str, Any] | None = None,
    agent_descriptors: Mapping[Any, Any] | None = None,
    generator_descriptors: Mapping[Any, Any] | None = None,
) -> bool:
    return (
        _runtime_element_type_for_identifier(
            identifier,
            node_data=node_data,
            agent_descriptors=agent_descriptors,
            generator_descriptors=generator_descriptors,
        )
        == "agent"
    )


def _is_generator_identifier(
    identifier: str,
    *,
    node_data: dict[str, Any] | None = None,
) -> bool:
    return _runtime_element_type_for_identifier(identifier, node_data=node_data) == "generator"


def _is_runtime_element_identifier(
    identifier: str,
    *,
    node_data: dict[str, Any] | None = None,
) -> bool:
    return _runtime_element_type_for_identifier(identifier, node_data=node_data) in {
        "agent",
        "generator",
    }


def _layer_signaling_metadata(layer_obj: Any) -> dict[str, Any]:
    metadata = {
        "layer_kind": str(getattr(layer_obj, "layer_kind", "") or "manual"),
        "layer_key": str(getattr(layer_obj, "layer_key", "") or ""),
        "layer_label": str(getattr(layer_obj, "layer_label", "") or ""),
    }
    extra_meta = getattr(layer_obj, "layer_meta", {})
    if isinstance(extra_meta, dict):
        for key, value in extra_meta.items():
            if value not in ("", None):
                metadata[str(key)] = value
    return metadata


def _layer_option_label(layer_obj: Any, layer_idx: int) -> str:
    if _is_cross_layer_synthetic(layer_obj):
        layer_meta = getattr(layer_obj, "layer_meta", {})
        if isinstance(layer_meta, dict):
            bottom_layer_key = str(layer_meta.get("bottom_layer_key", "")).strip()
            top_layer_key = str(layer_meta.get("top_layer_key", "")).strip()
            if bottom_layer_key and top_layer_key:
                return f"Cross · {bottom_layer_key} -> {top_layer_key}"
    layer_id = getattr(layer_obj, "layer_id", None) or layer_idx + 1
    base_label = f"Layer {layer_id}"
    name = (
        str(getattr(layer_obj, "layer_label", "") or "").strip()
        or str(getattr(layer_obj, "layer_key", "") or "").strip()
    )
    if name and name.casefold() != base_label.casefold():
        return f"{base_label} · {name}"
    return base_label


def _layer_element_label(node_object: Any) -> str:
    node_data = getattr(node_object, "data", {}) or {}
    return str(
        node_data.get("base_label")
        or node_data.get("label")
        or getattr(node_object, "id", "")
    )


def _element_signaling_metadata(
    node_identifier: str,
    node_data: Mapping[str, Any] | None = None,
    *,
    agent_descriptors: Mapping[Any, Any],
    generator_descriptors: Mapping[Any, Any],
    element_import_context: Mapping[Any, Any],
) -> dict[str, Any]:
    node_data = node_data or {}
    import_context = element_import_context.get(str(node_identifier), {})
    if not isinstance(import_context, Mapping):
        import_context = {}
    descriptor = agent_descriptors.get(
        str(node_identifier),
        generator_descriptors.get(str(node_identifier), {}),
    )
    if not isinstance(descriptor, Mapping):
        descriptor = {}
    metadata: dict[str, Any] = {}

    metadata["narrative"] = str(descriptor.get("narrative", "") or "")

    source_layer_key = str(import_context.get("source_layer_key", "") or "").strip()
    if source_layer_key:
        metadata["source_layer_key"] = source_layer_key

    origin_layer_key = str(node_data.get("origin_layer_key", "") or "").strip()
    if origin_layer_key:
        metadata["origin_layer_key"] = origin_layer_key
    elif source_layer_key:
        metadata["origin_layer_key"] = source_layer_key

    inter_layer_role = str(
        node_data.get("inter_layer_role", import_context.get("inter_layer_role", "")) or ""
    ).strip()
    if inter_layer_role:
        metadata["inter_layer_role"] = inter_layer_role

    source_system = str(import_context.get("source_system", "") or "").strip()
    if source_system:
        metadata["source_system"] = source_system

    return metadata


def _resolve_uploaded_builder_state(
    contract_kind: str,
    payload: dict[str, Any],
    *,
    narrative: str = "",
    import_profile: str = "",
) -> dict[str, Any] | None:
    raw_builder_state = payload.get(cbh.BUILDER_STATE_KEY)
    if raw_builder_state is not None:
        if not isinstance(raw_builder_state, dict):
            raise ValueError(f"'{cbh.BUILDER_STATE_KEY}' must be an object when provided.")
        return cbh.normalize_editor_draft(
            raw_builder_state,
            contract_kind=contract_kind,
            narrative=narrative,
            import_profile=import_profile,
        )

    contract_text = payload.get("contract")
    if isinstance(contract_text, str) and contract_text.strip():
        loaded = cbh.load_canonical_editor_state(
            contract_kind,
            contract_text,
            narrative=narrative,
            import_profile=import_profile,
        )
        if loaded["status"] == "unsupported":
            raise ValueError(
                f"Imported contract for {contract_kind} must match the canonical unified template."
            )
        return loaded["draft"]

    return None


def cluster_from_defaults(active_layer, cluster_id: str) -> dict[str, Any]:
    """Build initial cluster form data from cached values or child defaults.

    Args:
        active_layer: Active ``layer_container`` instance.
        cluster_id: Cluster node identifier.

    Returns:
        Dictionary matching the element settings schema for cluster editing.

    Notes:
        Cached cluster settings remain authoritative for non-identity fields.
        Agent Type and Element Narrative are derived from the current children
        whenever the cluster has members so an empty topology cache cannot hide
        identity metadata imported or saved on those children.
    """
    defaults = {
        "narrative": "",
        "agent_type": None,
        "element_active": True,
        "memory_summarize": True,
        "memory_token_limit": AGENT_MEMORY_TOKEN_LIMIT_DEFAULT,
        "pathway_retention_limit": 60,
        "decomposition_query_limit": None,
        "profile": "",
        "pathways": None,
        "push_inactive_snapshots": DEFAULT_PUSH_INACTIVE_SNAPSHOTS,
        "abm_snapshot_access": "personal",
        "allow_sharing": True,
        "self_termination_access": False,
        "temporary_exit_access": False,
    }
    cached = active_layer.cluster_form.get(cluster_id)
    if isinstance(cached, dict):
        defaults.update(cached)

    identity = _cluster_child_identity_summary(active_layer, cluster_id)
    if identity["child_ids"]:
        agent_types = identity["agent_types"]
        narratives = identity["narratives"]
        if len(agent_types) == 1:
            defaults["agent_type"] = agent_types[0]
        else:
            defaults.pop("agent_type", None)
        defaults["narrative"] = narratives[0] if len(narratives) == 1 else ""
    return defaults


def _cluster_child_identity_summary(
    active_layer,
    cluster_id: str,
) -> dict[str, tuple[str, ...]]:
    """Summarize distinct non-empty identity values across cluster children."""
    child_ids = tuple(
        sorted(resolve_cluster_membership(active_layer).get(cluster_id, set()))
    )
    agent_types: set[str] = set()
    narratives: set[str] = set()
    descriptor_store = st.session_state.get("agent_descriptors", {})
    if not isinstance(descriptor_store, dict):
        descriptor_store = {}

    for child_id in child_ids:
        descriptor = descriptor_store.get(child_id)
        if not isinstance(descriptor, dict):
            descriptor = active_layer.node_form.get(child_id, {})
        agent_type = normalize_agent_type(descriptor.get("agent_type"))
        if agent_type is not None:
            agent_types.add(agent_type)
        narrative = str(descriptor.get("narrative", "") or "").strip()
        if narrative:
            narratives.add(narrative)

    return {
        "child_ids": child_ids,
        "agent_types": tuple(
            sorted(agent_types, key=lambda value: (value.casefold(), value))
        ),
        "narratives": tuple(
            sorted(narratives, key=lambda value: (value.casefold(), value))
        ),
    }


def _render_cluster_identity_conflict(
    identity: dict[str, tuple[str, ...]],
) -> None:
    """Render compact guidance when cluster children disagree on identity."""
    multiple_agent_types = len(identity.get("agent_types", ())) > 1
    multiple_narratives = len(identity.get("narratives", ())) > 1
    if not multiple_agent_types and not multiple_narratives:
        return

    st.badge("Needs attention", color="orange")
    if multiple_agent_types and multiple_narratives:
        st.caption(
            "Multiple Agent roles and Public descriptions exist across this "
            "cluster's child agents. Enter one Shared agent role and Shared "
            "public description, then save shared identity to resolve them."
        )
    elif multiple_agent_types:
        st.caption(
            "Multiple Agent roles exist across this cluster's child agents. "
            "Enter one Shared agent role, then save shared identity to resolve them."
        )
    else:
        st.caption(
            "Multiple Public descriptions exist across this cluster's child agents. "
            "Enter one Shared public description, then save shared identity to "
            "resolve them."
        )


def _apply_cluster_form_to_children(active_layer, cluster_id: str, form_data: dict[str, Any]) -> list[str]:
    """Apply one cluster form payload to all current child agents.

    Args:
        active_layer: Active ``layer_container`` instance.
        cluster_id: Cluster node identifier whose members should be updated.
        form_data: Cluster form data captured from the settings panel.

    Returns:
        Sorted list of child-agent IDs that were updated.

    Side Effects:
        Mutates ``st.session_state.agent_descriptors``, ``active_layer.node_form``,
        and ``active_layer.cluster_form``.
    """
    child_ids = sorted(resolve_cluster_membership(active_layer).get(cluster_id, set()))
    shared_prompt_design = form_data.get("agent_prompt_design")
    allow_sharing = bool(form_data.get("allow_sharing", True))
    self_termination_access = bool(form_data.get("self_termination_access", False))
    temporary_exit_access = bool(form_data.get("temporary_exit_access", False))
    if shared_prompt_design is not None:
        # Settings saves may enable access before the required condition is
        # authored. Preserve that temporarily invalid contract so readiness can
        # block the run and the Tool Planner tab can be saved next.
        shared_prompt_design = deepcopy(shared_prompt_design)
    agent_type = normalize_agent_type(form_data.get("agent_type"))

    for child_id in child_ids:
        descriptor = st.session_state.agent_descriptors.get(child_id, {})
        normalized_abm_access = normalize_abm_snapshot_access(
            form_data.get("abm_snapshot_access", "personal")
        )
        preserved_profile = deepcopy(descriptor.get("profile", ""))
        preserved_pathways = deepcopy(descriptor.get("pathways"))
        preserved_prompt_design = deepcopy(
            shared_prompt_design
            if shared_prompt_design is not None
            else descriptor.get("agent_prompt_design")
        )
        descriptor = {
            "id": child_id,
            "type": "agent",
            "narrative": form_data.get("narrative", ""),
            "element_active": form_data.get("element_active", True),
            "memory_summarize": bool(form_data.get("memory_summarize", True)),
            "memory_token_limit": int(
                form_data.get("memory_token_limit", AGENT_MEMORY_TOKEN_LIMIT_DEFAULT)
            ),
            "profile": preserved_profile,
            "pathways": preserved_pathways,
            "push_inactive_snapshots": normalize_push_inactive_snapshots(
                form_data.get("push_inactive_snapshots", DEFAULT_PUSH_INACTIVE_SNAPSHOTS)
            ),
            "abm_snapshot_access": normalized_abm_access,
            **normalize_decomposition_settings(form_data),
            "allow_sharing": allow_sharing,
            "self_termination_access": self_termination_access,
            "temporary_exit_access": temporary_exit_access,
        }
        if preserved_prompt_design is not None:
            descriptor["agent_prompt_design"] = preserved_prompt_design
        if agent_type is None:
            descriptor.pop("agent_type", None)
        else:
            descriptor["agent_type"] = agent_type
        st.session_state.agent_descriptors[child_id] = descriptor
        child_form = dict(form_data)
        for legacy_key in (
            "contract",
            cbh.BUILDER_STATE_KEY,
            "pipeline",
            "pipeline_contracts",
            "prompt_static",
            CLUSTER_PROMPT_DRAFT_KEY,
        ):
            child_form.pop(legacy_key, None)
        child_form["profile"] = preserved_profile
        child_form["pathways"] = deepcopy(preserved_pathways)
        if preserved_prompt_design is not None:
            child_form["agent_prompt_design"] = deepcopy(preserved_prompt_design)
        child_form["push_inactive_snapshots"] = normalize_push_inactive_snapshots(
            child_form.get("push_inactive_snapshots", DEFAULT_PUSH_INACTIVE_SNAPSHOTS)
        )
        child_form["abm_snapshot_access"] = normalized_abm_access
        child_form.pop("network_snapshot_access", None)
        child_form["allow_sharing"] = allow_sharing
        child_form["self_termination_access"] = self_termination_access
        child_form["temporary_exit_access"] = temporary_exit_access
        if agent_type is None:
            child_form.pop("agent_type", None)
        else:
            child_form["agent_type"] = agent_type
        active_layer.node_form[child_id] = child_form

    cluster_form = dict(form_data)
    for legacy_key in (
        "contract",
        cbh.BUILDER_STATE_KEY,
        "pipeline",
        "pipeline_contracts",
        "prompt_static",
    ):
        cluster_form.pop(legacy_key, None)
    cluster_form["push_inactive_snapshots"] = normalize_push_inactive_snapshots(
        cluster_form.get("push_inactive_snapshots", DEFAULT_PUSH_INACTIVE_SNAPSHOTS)
    )
    cluster_form["abm_snapshot_access"] = normalize_abm_snapshot_access(
        cluster_form.get("abm_snapshot_access", "personal")
    )
    cluster_form.pop("network_snapshot_access", None)
    cluster_form["allow_sharing"] = allow_sharing
    cluster_form["self_termination_access"] = self_termination_access
    cluster_form["temporary_exit_access"] = temporary_exit_access
    if agent_type is None:
        cluster_form.pop("agent_type", None)
    else:
        cluster_form["agent_type"] = agent_type
    active_layer.cluster_form[cluster_id] = cluster_form
    return child_ids

def layer_to_signaling_protocol_translator(
    layer_container_instance,
    *,
    agent_descriptors: Mapping[Any, Any],
    generator_descriptors: Mapping[Any, Any],
    element_import_context: Mapping[Any, Any],
):
    """Translate one layer canvas into runtime signaling payload entries.

    Args:
        layer_container_instance: Layer containing nodes, edges, and metadata.
        agent_descriptors: Agent metadata for the design being translated.
        generator_descriptors: Generator metadata for the translated design.
        element_import_context: Imported source metadata for its elements.

    Returns:
        List of signaling payload dictionaries, one per non-cluster source node.

    Notes:
        Cluster hubs are authoring constructs only. This translator expands
        cluster shortcut edges and emits payloads that reference only concrete
        agent/generator nodes.
    """
    # Build metadata for concrete runtime elements (agents/generators only).
    node_metadata_by_identifier = build_non_cluster_node_metadata(
        layer_container_instance,
        agent_descriptors=agent_descriptors,
        generator_descriptors=generator_descriptors,
        element_import_context=element_import_context,
    )
    layer_metadata = _layer_signaling_metadata(layer_container_instance)
    outgoing_connections_by_source_identifier: dict[str, list[str]] = {
        node_identifier: [] for node_identifier in node_metadata_by_identifier
    }

    # Expand cluster shortcuts before collecting direct source->target adjacency.
    for source_id, target_id in expand_cluster_shortcut_edges(
        layer_container_instance,
        agent_descriptors=agent_descriptors,
        generator_descriptors=generator_descriptors,
    ):
        if is_cluster_id(source_id) or is_cluster_id(target_id):
            continue
        if source_id in node_metadata_by_identifier and target_id in node_metadata_by_identifier:
            outgoing_connections_by_source_identifier[source_id].append(target_id)


    signaling_payload_batch: list[dict[str, Any]] = []
    # Build deterministic payload order so lock/unlock cycles are reproducible.
    for source_id in sorted(node_metadata_by_identifier.keys()):
        source_metadata = node_metadata_by_identifier[source_id]
        element_connections = []

        for target_id in sorted(set(outgoing_connections_by_source_identifier[source_id])):
            target_metadata = node_metadata_by_identifier[target_id]
            connection_entry = {
                "element_id": target_id,
                "element": target_metadata["element"],
                "element_type": target_metadata["element_type"],
            }
            if target_metadata.get("element_metadata"):
                connection_entry["element_metadata"] = dict(target_metadata["element_metadata"])
            # Merge stored edge metadata (e.g. reasoning from network-engine
            # imports) so downstream networkx graph receives them as edge attrs.
            edge_key = f"{source_id}->{target_id}"
            edge_extras = layer_container_instance.edge_metadata.get(edge_key, {})
            if edge_extras:
                connection_entry.update(edge_extras)
            element_connections.append(connection_entry)

        signaling_payload_batch.append(
            {
                "layer_id": int(layer_container_instance.layer_id),
                "element": source_metadata["element"],
                "task_type": "ADD",
                "element_type": source_metadata["element_type"],
                "element_id": source_id,
                "element_connections": element_connections,
            }
        )
        if source_metadata.get("element_metadata"):
            signaling_payload_batch[-1]["element_metadata"] = dict(
                source_metadata["element_metadata"]
            )
        if layer_metadata:
            signaling_payload_batch[-1]["layer_metadata"] = dict(layer_metadata)
    return signaling_payload_batch


def build_signaling_payload_batch_from_all_layers(
    all_layer_containers,
    *,
    agent_descriptors: Mapping[Any, Any],
    generator_descriptors: Mapping[Any, Any],
    element_import_context: Mapping[Any, Any],
):
    """Aggregate translated signaling payloads from every layer.

    Args:
        all_layer_containers: Iterable of layer containers in UI order.
        agent_descriptors: Agent metadata for the design being translated.
        generator_descriptors: Generator metadata for the translated design.
        element_import_context: Imported source metadata for its elements.

    Returns:
        Flat list of signaling payload entries across all layers.
    """
    signaling_payload_batch: list[dict[str, Any]] = []
    for layer in all_layer_containers:
        signaling_payload_batch.extend(
            layer_to_signaling_protocol_translator(
                layer,
                agent_descriptors=agent_descriptors,
                generator_descriptors=generator_descriptors,
                element_import_context=element_import_context,
            )
        )
    return signaling_payload_batch


def is_cluster_id(identifier: str)-> bool:
    """Return whether an identifier represents a cluster hub node.

    Args:
        identifier: Element identifier string to classify.

    Returns:
        ``True`` when the identifier starts with ``"cluster-"``.
    """
    return str(identifier).startswith("cluster-")


def _flow_edge_data(edge_obj: Any) -> dict[str, Any]:
    """Read optional edge data from Plotly or streamlit-flow edge objects."""
    direct_data = getattr(edge_obj, "data", None)
    if isinstance(direct_data, dict):
        return dict(direct_data)

    kwargs = getattr(edge_obj, "kwargs", None)
    if isinstance(kwargs, dict) and isinstance(kwargs.get("data"), dict):
        return dict(kwargs["data"])

    asdict_fn = getattr(edge_obj, "asdict", None)
    if callable(asdict_fn):
        try:
            serialized = asdict_fn()
        except (TypeError, ValueError):
            serialized = {}
        if isinstance(serialized, dict) and isinstance(serialized.get("data"), dict):
            return dict(serialized["data"])
    return {}


def _flow_edge_kind(edge_obj: Any) -> str:
    kind = str(_flow_edge_data(edge_obj).get("edge_kind", "") or "").strip()
    if kind in {
        pte.EDGE_WITHIN_LAYER,
        pte.EDGE_CLUSTER_MEMBERSHIP,
        pte.EDGE_CROSS_LAYER,
    }:
        return kind
    return ""


def _derive_structural_cluster_membership(
    layer_container_instance: Any,
    *,
    agent_descriptors: Mapping[Any, Any] | None = None,
    generator_descriptors: Mapping[Any, Any] | None = None,
) -> dict[str, set[str]]:
    """Resolve structural ownership without consuming directed shortcuts."""
    nodes = list(getattr(layer_container_instance, "nodes", []) or [])
    edges = list(getattr(layer_container_instance, "edges", []) or [])
    node_data_by_id = {
        str(getattr(node, "id", "") or "").strip(): getattr(node, "data", {}) or {}
        for node in nodes
        if str(getattr(node, "id", "") or "").strip()
    }
    cluster_ids = {
        node_id for node_id in node_data_by_id if is_cluster_id(node_id)
    }
    refreshed: dict[str, set[str]] = {
        cluster_id: set() for cluster_id in cluster_ids
    }
    authoritative_clusters: set[str] = set()

    cached_membership = getattr(
        layer_container_instance,
        "cluster_membership",
        {},
    )
    if isinstance(cached_membership, dict):
        for raw_cluster_id, raw_child_ids in cached_membership.items():
            cluster_id = str(raw_cluster_id)
            if cluster_id not in refreshed:
                continue
            authoritative_clusters.add(cluster_id)
            for raw_child_id in set(raw_child_ids or set()):
                child_id = str(raw_child_id)
                if child_id in node_data_by_id and _is_agent_identifier(
                    child_id,
                    node_data=node_data_by_id.get(child_id, {}),
                    agent_descriptors=agent_descriptors,
                    generator_descriptors=generator_descriptors,
                ):
                    refreshed[cluster_id].add(child_id)

    for child_id, node_data in node_data_by_id.items():
        parent_id = str(node_data.get("cluster_parent_id", "") or "").strip()
        if parent_id not in refreshed or not _is_agent_identifier(
            child_id,
            node_data=node_data,
            agent_descriptors=agent_descriptors,
            generator_descriptors=generator_descriptors,
        ):
            continue
        authoritative_clusters.add(parent_id)
        refreshed[parent_id].add(child_id)

    for edge in edges:
        source_id = str(getattr(edge, "source", "") or "")
        target_id = str(getattr(edge, "target", "") or "")
        edge_kind = _flow_edge_kind(edge)
        if source_id in refreshed and edge_kind:
            # Any explicit kind proves this is modern typed topology data. Only
            # structural membership edges may update ownership.
            authoritative_clusters.add(source_id)
        if (
            source_id in refreshed
            and edge_kind == pte.EDGE_CLUSTER_MEMBERSHIP
            and target_id in node_data_by_id
            and _is_agent_identifier(
                target_id,
                node_data=node_data_by_id.get(target_id, {}),
                agent_descriptors=agent_descriptors,
                generator_descriptors=generator_descriptors,
            )
        ):
            refreshed[source_id].add(target_id)

    if _is_cross_layer_synthetic(layer_container_instance):
        # Synthetic layers carry copied membership caches. Their directed
        # cluster shortcuts must never be reinterpreted as ownership edges.
        authoritative_clusters.update(cluster_ids)

    # Backward compatibility for legacy layers that predate membership caches,
    # cluster_parent_id, and typed edge data.
    for edge in edges:
        source_id = str(getattr(edge, "source", "") or "")
        target_id = str(getattr(edge, "target", "") or "")
        if source_id not in refreshed or source_id in authoritative_clusters:
            continue
        if target_id in node_data_by_id and _is_agent_identifier(
            target_id,
            node_data=node_data_by_id.get(target_id, {}),
            agent_descriptors=agent_descriptors,
            generator_descriptors=generator_descriptors,
        ):
            refreshed[source_id].add(target_id)

    return refreshed


def sync_cluster_membership_from_edges(
    layer_container_instance,
    *,
    agent_descriptors: Mapping[Any, Any] | None = None,
    generator_descriptors: Mapping[Any, Any] | None = None,
):
    """Rebuild cached cluster membership from authoritative structural state.

    Args:
        layer_container_instance: Layer container to refresh.

    Returns:
        None.

    Side Effects:
        Replaces ``layer_container_instance.cluster_membership`` with a fresh
        validated mapping. Directed cluster shortcuts are never treated as
        structural ownership.
    """
    layer_container_instance.cluster_membership = (
        _derive_structural_cluster_membership(
            layer_container_instance,
            agent_descriptors=agent_descriptors,
            generator_descriptors=generator_descriptors,
        )
    )



def expand_cluster_shortcut_edges(
    layer_container_instance,
    *,
    agent_descriptors: Mapping[Any, Any] | None = None,
    generator_descriptors: Mapping[Any, Any] | None = None,
) -> list[tuple[str, str]]:
    """Expand cluster shortcut edges into concrete runtime node edges.

    Args:
        layer_container_instance: Layer whose edges should be expanded.

    Returns:
        Sorted list of unique ``(source_id, target_id)`` tuples where cluster
        hub IDs have been replaced by child-agent IDs when applicable.

    Notes:
        Every cluster endpoint expands to its current children. When both
        endpoints are clusters, the result is their directed Cartesian
        product. Structural membership edges are not runtime connections.
    """
    membership = resolve_cluster_membership(
        layer_container_instance,
        agent_descriptors=agent_descriptors,
        generator_descriptors=generator_descriptors,
    )
    expanded : set[tuple[str,str]] = set()
    cluster_ids = {
        str(getattr(node, "id", "") or "")
        for node in list(getattr(layer_container_instance, "nodes", []) or [])
        if is_cluster_id(str(getattr(node, "id", "") or ""))
    }
    membership_pairs = {
        (cluster_id, child_id)
        for cluster_id, child_ids in membership.items()
        for child_id in child_ids
    }
    for edge in layer_container_instance.edges:
        source_id = str(getattr(edge, "source", ""))
        target_id = str(getattr(edge, "target", ""))

        if not source_id or not target_id or source_id == target_id:
            continue
        if (
            _flow_edge_kind(edge) == pte.EDGE_CLUSTER_MEMBERSHIP
            or (source_id, target_id) in membership_pairs
        ):
            continue
        expanded.update(
            pte.expand_cluster_shortcut_pair(
                source_id,
                target_id,
                cluster_membership=membership,
                cluster_ids=cluster_ids,
            )
        )
    return sorted(expanded)



def build_non_cluster_node_metadata(
    layer_container_instance,
    *,
    agent_descriptors: Mapping[Any, Any],
    generator_descriptors: Mapping[Any, Any],
    element_import_context: Mapping[Any, Any],
) -> dict[str, dict[str, Any]]:
    node_metadata_by_identifier: dict[str, dict[str, Any]] = {}

    for node_object in layer_container_instance.nodes:
        node_identifier = str(getattr(node_object, "id", ""))
        if not node_identifier or is_cluster_id(node_identifier):
            continue

        node_data = getattr(node_object, "data", {}) or {}
        node_label = _layer_element_label(node_object)
        element_type = _runtime_element_type_for_identifier(
            node_identifier,
            node_data=node_data,
            agent_descriptors=agent_descriptors,
            generator_descriptors=generator_descriptors,
        ) or "agent"

        node_metadata_by_identifier[node_identifier] = {
            "element": str(node_label),
            "element_type": element_type,
            "element_metadata": _element_signaling_metadata(
                node_identifier,
                node_data,
                agent_descriptors=agent_descriptors,
                generator_descriptors=generator_descriptors,
                element_import_context=element_import_context,
            ),
        }

    return node_metadata_by_identifier





def resolve_cluster_membership(
    layer_container_instance,
    *,
    agent_descriptors: Mapping[Any, Any] | None = None,
    generator_descriptors: Mapping[Any, Any] | None = None,
) -> dict[str, set[str]]:
    """Resolve ``cluster_id -> child_agent_ids`` for a layer.

    Args:
        layer_container_instance: Layer container to inspect.

    Returns:
        Cluster membership mapping using the cached mapping when available,
        otherwise reconstructed from structural cluster->agent edges.
    """
    return _derive_structural_cluster_membership(
        layer_container_instance,
        agent_descriptors=agent_descriptors,
        generator_descriptors=generator_descriptors,
    )


def _cascade_delete_removed_cluster_children(
    previous_membership: dict[str, set[str]],
    previous_nodes: list[StreamlitFlowNode],
    nodes_after_canvas: list[StreamlitFlowNode],
    edges_after_canvas: list[StreamlitFlowEdge],
) -> tuple[list[StreamlitFlowNode], list[StreamlitFlowEdge], set[str], set[str]]:
    """Cascade-delete orphaned cluster children after hub deletion.

    Args:
        previous_membership: Membership map before processing the latest canvas.
        previous_nodes: Node list before processing the latest canvas event.
        nodes_after_canvas: Candidate node list returned by the canvas component.
        edges_after_canvas: Candidate edge list returned by the canvas component.

    Returns:
        Tuple of ``(pruned_nodes, pruned_edges, removed_cluster_ids, removed_child_ids)``.

    Notes:
        Children are preserved if they are still owned by any surviving cluster.
    """

    current_node_ids = {str(getattr(node, "id", "")) for node in nodes_after_canvas}
    current_cluster_ids = {nid for nid in current_node_ids if is_cluster_id(nid)}
    previous_cluster_ids = {
        str(getattr(node, "id", ""))
        for node in previous_nodes
        if is_cluster_id(str(getattr(node, "id", "")))
    }
    removed_cluster_ids = previous_cluster_ids - current_cluster_ids

    previous_node_by_id = _index_nodes_by_id(previous_nodes)
    removed_child_ids: set[str] = set()
    for cluster_id in removed_cluster_ids:
        owned_child_ids = set(previous_membership.get(cluster_id, set()))
        if not owned_child_ids:
            for node_id, node in previous_node_by_id.items():
                if not _is_agent_identifier(node_id, node_data=getattr(node, "data", {}) or {}):
                    continue
                node_data = getattr(node, "data", {}) or {}
                if str(node_data.get("cluster_parent_id", "")) == cluster_id:
                    owned_child_ids.add(node_id)
        removed_child_ids.update(owned_child_ids)

    # Preserve children still referenced by any surviving cluster hub.
    surviving_cluster_ids = set(previous_membership.keys()) & current_cluster_ids
    still_owned_child_ids: set[str] = set()
    for cluster_id in surviving_cluster_ids:
        still_owned_child_ids.update(previous_membership.get(cluster_id, set()))

    child_ids_to_delete = removed_child_ids - still_owned_child_ids

    pruned_nodes = [
        node
        for node in nodes_after_canvas
        if str(getattr(node, "id", "")) not in child_ids_to_delete
    ]
    pruned_node_ids = {str(getattr(node, "id", "")) for node in pruned_nodes}

    # Remove edges connected to deleted children and any dangling endpoints.
    pruned_edges = [
        edge
        for edge in edges_after_canvas
        if (
            str(getattr(edge, "source", "")) in pruned_node_ids
            and str(getattr(edge, "target", "")) in pruned_node_ids
            and str(getattr(edge, "source", "")) not in child_ids_to_delete
            and str(getattr(edge, "target", "")) not in child_ids_to_delete
        )
    ]

    return pruned_nodes, pruned_edges, removed_cluster_ids, child_ids_to_delete


def _cleanup_removed_cluster_state(
    layer_idx: int,
    active_layer: layer_container,
    removed_cluster_ids: set[str],
    removed_child_ids: set[str],
) -> None:
    """Clear per-layer caches after cluster hub deletion cascades to children.

    Args:
        layer_idx: Zero-based layer index used by per-layer session caches.
        active_layer: Layer being reconciled from the latest canvas state.
        removed_cluster_ids: Cluster hub ids deleted on the latest canvas pass.
        removed_child_ids: Child agent ids cascade-deleted for removed hubs.

    Returns:
        None.

    Side Effects:
        Mutates cluster-form, membership, collapsed-state, hub-position, and
        selected-node caches so downstream authoring state stays aligned with
        the pruned canvas topology.
    """
    if not removed_cluster_ids and not removed_child_ids:
        return

    for cluster_id in removed_cluster_ids:
        active_layer.cluster_form.pop(cluster_id, None)
        active_layer.cluster_membership.pop(cluster_id, None)

    collapsed = st.session_state.collapsed_by_layer.get(layer_idx, set())
    if collapsed:
        st.session_state.collapsed_by_layer[layer_idx] = {
            cid for cid in collapsed if cid not in removed_cluster_ids
        }

    hub_positions = dict(st.session_state.cluster_hub_positions_by_layer.get(layer_idx, {}))
    if hub_positions:
        for cluster_id in removed_cluster_ids:
            hub_positions.pop(cluster_id, None)
        if hub_positions:
            st.session_state.cluster_hub_positions_by_layer[layer_idx] = hub_positions
        else:
            st.session_state.cluster_hub_positions_by_layer.pop(layer_idx, None)

    selected_id = str(st.session_state.flow_state.selected_id or "")
    if selected_id in removed_cluster_ids or selected_id in removed_child_ids:
        st.session_state.flow_state.selected_id = None


def _cross_layer_node_ids(nodes: list[StreamlitFlowNode]) -> set[str]:
    """Return the live node-ID set for one cross-layer canvas snapshot."""
    return {
        str(getattr(node, "id", "")).strip()
        for node in nodes
        if str(getattr(node, "id", "")).strip()
    }


def _cross_layer_edge_pairs(edges: list[StreamlitFlowEdge]) -> set[tuple[str, str]]:
    """Return normalized ``(source, target)`` pairs for one edge list."""
    return {
        (
            str(getattr(edge, "source", "")).strip(),
            str(getattr(edge, "target", "")).strip(),
        )
        for edge in edges
        if (
            str(getattr(edge, "source", "")).strip()
            and str(getattr(edge, "target", "")).strip()
        )
    }


def _clear_cross_layer_mount_guard() -> None:
    """Drop any pending synthetic-layer mount acknowledgement state."""
    st.session_state.cross_layer_mount_guard = None


def _set_cross_layer_mount_guard(cross_layer: layer_container) -> None:
    """Record the snapshot shape expected back from the mounted cross-layer."""
    st.session_state.cross_layer_mount_guard = {
        "layer_id": int(getattr(cross_layer, "layer_id", 0) or 0),
        "layer_key": str(getattr(cross_layer, "layer_key", "") or ""),
        "expected_node_ids": _cross_layer_node_ids(list(getattr(cross_layer, "nodes", []))),
        "expected_edge_pairs": _cross_layer_edge_pairs(list(getattr(cross_layer, "edges", []))),
        "pending": True,
    }


def _get_pending_cross_layer_mount_guard(
    cross_layer: layer_container,
) -> dict[str, Any] | None:
    """Return the pending guard for the active cross-layer, if any."""
    guard = st.session_state.get("cross_layer_mount_guard")
    if not isinstance(guard, dict) or not bool(guard.get("pending", False)):
        return None
    if int(guard.get("layer_id", 0) or 0) != int(getattr(cross_layer, "layer_id", 0) or 0):
        return None
    return guard


def _flow_state_matches_cross_layer_mount(
    cross_layer: layer_container,
    flow_state: StreamlitFlowState,
) -> bool:
    """Return whether the component has acknowledged the mounted snapshot."""
    guard = _get_pending_cross_layer_mount_guard(cross_layer)
    if guard is None:
        return False
    return (
        _cross_layer_node_ids(list(getattr(flow_state, "nodes", []) or []))
        == set(guard.get("expected_node_ids", set()))
        and _cross_layer_edge_pairs(list(getattr(flow_state, "edges", []) or []))
        == set(guard.get("expected_edge_pairs", set()))
    )


def _normalize_cross_layer_edges_for_storage(
    cross_layer: layer_container,
    flow_state: StreamlitFlowState,
) -> tuple[list[StreamlitFlowEdge], bool]:
    """Filter canvas edges down to valid stored cross-layer edges."""
    node_origin: dict[str, str] = {}
    for node in getattr(cross_layer, "nodes", []):
        node_id = str(getattr(node, "id", "")).strip()
        node_data = getattr(node, "data", {}) or {}
        node_origin[node_id] = str(node_data.get("origin_layer_key", "")).strip()

    had_invalid = False
    valid_edges: list[StreamlitFlowEdge] = []
    for edge in list(getattr(flow_state, "edges", []) or []):
        source_id = str(getattr(edge, "source", "")).strip()
        target_id = str(getattr(edge, "target", "")).strip()
        if not source_id or not target_id:
            continue
        source_origin = node_origin.get(source_id, "")
        target_origin = node_origin.get(target_id, "")
        if not source_origin or not target_origin:
            continue
        if source_origin == target_origin:
            had_invalid = True
            continue
        stored_edge = _clone_flow_edge(edge)
        stored_edge.deletable = True
        valid_edges.append(stored_edge)

    return valid_edges, had_invalid


def _process_cross_layer_canvas_return(
    cross_layer: layer_container,
    returned_state: StreamlitFlowState,
    render_state: StreamlitFlowState,
    *,
    topology_locked: bool,
) -> dict[str, Any]:
    """Apply mount-safe cross-layer canvas handling for one component return."""
    if _get_pending_cross_layer_mount_guard(cross_layer) is not None:
        if _flow_state_matches_cross_layer_mount(cross_layer, returned_state):
            _clear_cross_layer_mount_guard()
            return {
                "flow_state": _clone_flow_state(returned_state),
                "had_invalid_same_partition": False,
                "committed": False,
                "ignored_stale_return": False,
                "mount_acknowledged": True,
            }
        return {
            "flow_state": _clone_flow_state(render_state),
            "had_invalid_same_partition": False,
            "committed": False,
            "ignored_stale_return": True,
            "mount_acknowledged": False,
        }

    if topology_locked:
        return {
            "flow_state": _clone_flow_state(returned_state),
            "had_invalid_same_partition": False,
            "committed": False,
            "ignored_stale_return": False,
            "mount_acknowledged": False,
        }

    flow_node_by_id = {
        str(getattr(node, "id", "")).strip(): node
        for node in list(getattr(returned_state, "nodes", []) or [])
    }
    for node in getattr(cross_layer, "nodes", []):
        node_id = str(getattr(node, "id", "")).strip()
        flow_node = flow_node_by_id.get(node_id)
        if flow_node is None:
            continue
        flow_x, flow_y = _get_node_xy(flow_node)
        _set_node_xy(node, flow_x, flow_y)

    cross_layer.edges, had_invalid = _normalize_cross_layer_edges_for_storage(
        cross_layer,
        returned_state,
    )

    if cross_layer.edge_metadata:
        live_edge_keys = {
            f"{getattr(edge, 'source', '')}->{getattr(edge, 'target', '')}"
            for edge in cross_layer.edges
        }
        for stale_key in list(cross_layer.edge_metadata.keys()):
            if stale_key not in live_edge_keys:
                del cross_layer.edge_metadata[stale_key]

    return {
        "flow_state": _build_canvas_flow_state(
            cross_layer,
            base_state=returned_state,
            topology_locked=topology_locked,
        ),
        "had_invalid_same_partition": had_invalid,
        "committed": True,
        "ignored_stale_return": False,
        "mount_acknowledged": False,
    }


def _get_node_xy(node: StreamlitFlowNode) -> tuple[float, float]:
    """Read node coordinates from the Streamlit Flow position payload.

    Args:
        node: Node object that may expose a ``position`` dictionary.

    Returns:
        Tuple ``(x, y)`` as floats. Missing coordinates default to ``0.0``.
    """
    position = getattr(node, "position", {}) or {}
    if isinstance(position, dict) and ("x" in position or "y" in position):
        return float(position.get("x", 0.0)), float(position.get("y", 0.0))
    pos = getattr(node, "pos", None)
    if isinstance(pos, (tuple, list)) and len(pos) >= 2:
        return float(pos[0]), float(pos[1])
    return 0.0, 0.0


def _set_node_xy(node: StreamlitFlowNode, x: float, y: float) -> None:
    """Write node coordinates to the mutable Streamlit Flow position payload.

    Args:
        node: Node object to mutate.
        x: X coordinate to persist.
        y: Y coordinate to persist.

    Returns:
        None.

    Side Effects:
        Ensures ``node.position`` is a dictionary and mutates its ``x``/``y``
        keys in place.
    """
    if not hasattr(node, "position") or not isinstance(node.position, dict):
        node.position = {}
    node.position["x"] = float(x)
    node.position["y"] = float(y)
    if hasattr(node, "pos"):
        node.pos = (float(x), float(y))


def _index_nodes_by_id(nodes: list[StreamlitFlowNode]) -> dict[str, StreamlitFlowNode]:
    """Build a lookup table for node IDs in the provided list.

    Args:
        nodes: Sequence of nodes to index.

    Returns:
        Mapping ``node_id -> node_object`` for nodes with non-empty IDs.
    """
    indexed: dict[str, StreamlitFlowNode] = {}
    for node in nodes:
        node_id = str(getattr(node, "id", ""))
        if node_id:
            indexed[node_id] = node
    return indexed


def _translate_cluster_children_with_hub_delta(
    layer_idx: int,
    layer_nodes: list[StreamlitFlowNode],
    layer_edges: list[StreamlitFlowEdge],
) -> list[StreamlitFlowNode]:
    """Move cluster children when their hub node has been repositioned.

    Args:
        layer_idx: Zero-based layer index.
        layer_nodes: Current layer nodes from the canvas event.
        layer_edges: Current layer edges from the canvas event.

    Returns:
        Updated ``layer_nodes`` list with translated child coordinates.

    Side Effects:
        Updates ``st.session_state.cluster_hub_positions_by_layer`` cache.
    """
    # Resolve membership from the latest canvas snapshot before translating.
    working_layer = layer_container(layer_id=layer_idx + 1, nodes=layer_nodes, edges=layer_edges)
    sync_cluster_membership_from_edges(working_layer)
    membership = resolve_cluster_membership(working_layer)

    hub_positions_by_layer = st.session_state.cluster_hub_positions_by_layer
    prior_positions = dict(hub_positions_by_layer.get(layer_idx, {}))
    node_by_id = _index_nodes_by_id(layer_nodes)
    epsilon = 0.1

    for cluster_id, child_ids in membership.items():
        hub_node = node_by_id.get(cluster_id)
        if hub_node is None:
            continue

        hub_x, hub_y = _get_node_xy(hub_node)
        prev = prior_positions.get(cluster_id)
        if prev is not None:
            dx = hub_x - float(prev[0])
            dy = hub_y - float(prev[1])
            # Only propagate movement when the hub delta is meaningful.
            if abs(dx) > epsilon or abs(dy) > epsilon:
                for child_id in child_ids:
                    child_node = node_by_id.get(child_id)
                    if child_node is None:
                        continue
                    cx, cy = _get_node_xy(child_node)
                    _set_node_xy(child_node, cx + dx, cy + dy)

        for child_id in child_ids:
            child_node = node_by_id.get(child_id)
            if child_node is None:
                continue
            child_data = getattr(child_node, "data", {}) or {}
            child_data["cluster_parent_id"] = cluster_id
            child_node.data = child_data

        prior_positions[cluster_id] = (hub_x, hub_y)

    # Remove cached entries for hubs that no longer exist on this layer.
    active_cluster_ids = {cid for cid in membership.keys() if cid in node_by_id}
    for stale_cluster_id in set(prior_positions.keys()) - active_cluster_ids:
        prior_positions.pop(stale_cluster_id, None)

    hub_positions_by_layer[layer_idx] = prior_positions
    return layer_nodes


def _resolve_spawn_anchor(
    layer_idx: int,
    nodes: list[StreamlitFlowNode],
    selected_id: str | None,
) -> tuple[float, float]:
    """Choose the anchor position used when spawning new nodes.

    Args:
        layer_idx: Zero-based layer index.
        nodes: Current nodes in the active layer.
        selected_id: Optional currently selected node ID from the canvas.

    Returns:
        Anchor coordinate tuple ``(x, y)``.

    Notes:
        Anchor resolution order:
        1. Selected node position.
        2. Centroid of visible nodes (excluding children of collapsed clusters).
        3. Previously used spawn anchor for the layer.
        4. Deterministic fallback based on node count.
    """
    node_by_id = _index_nodes_by_id(nodes)
    if selected_id:
        selected_node = node_by_id.get(str(selected_id))
        if selected_node is not None:
            return _get_node_xy(selected_node)

    collapsed = st.session_state.collapsed_by_layer.get(layer_idx, set())
    effective_layer = layer_container(layer_id=layer_idx + 1, nodes=nodes, edges=list(st.session_state.layer_[layer_idx].edges))
    sync_cluster_membership_from_edges(effective_layer)

    agent_to_cluster: dict[str, str] = {}
    for cluster_id, child_ids in resolve_cluster_membership(effective_layer).items():
        for child_id in child_ids:
            agent_to_cluster[child_id] = cluster_id

    visible_nodes: list[StreamlitFlowNode] = []
    for node in nodes:
        node_id = str(getattr(node, "id", ""))
        if _is_agent_identifier(node_id, node_data=getattr(node, "data", {}) or {}) and agent_to_cluster.get(node_id) in collapsed:
            continue
        if bool(getattr(node, "hidden", False)):
            continue
        visible_nodes.append(node)

    if visible_nodes:
        xs = []
        ys = []
        for node in visible_nodes:
            nx, ny = _get_node_xy(node)
            xs.append(nx)
            ys.append(ny)
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    prior_anchor = st.session_state.spawn_anchor_by_layer.get(layer_idx)
    if prior_anchor is not None:
        return (float(prior_anchor[0]), float(prior_anchor[1]))

    fallback_x = 100 + (len(nodes) * 40)
    fallback_y = 160
    return (float(fallback_x), float(fallback_y))


def _next_spawn_position(
    layer_idx: int,
    nodes: list[StreamlitFlowNode],
    selected_id: str | None,
    element_type: str,
) -> tuple[float, float]:
    """Compute and persist the next spawn position around the current anchor.

    Args:
        layer_idx: Zero-based layer index.
        nodes: Current nodes in the active layer.
        selected_id: Optional selected node ID used for anchor selection.
        element_type: ``"agent"`` or ``"generator"`` to bias vertical offset.

    Returns:
        Spawn coordinate tuple ``(x, y)``.

    Side Effects:
        Increments ``st.session_state.spawn_count_by_layer[layer_idx]`` and
        stores the chosen anchor in ``spawn_anchor_by_layer``.
    """
    anchor_x, anchor_y = _resolve_spawn_anchor(layer_idx, nodes, selected_id)
    offsets = [
        (0, 0),
        (70, 0),
        (-70, 0),
        (0, 70),
        (0, -70),
        (70, 70),
        (-70, 70),
        (70, -70),
        (-70, -70),
    ]
    count = int(st.session_state.spawn_count_by_layer.get(layer_idx, 0))
    dx, dy = offsets[count % len(offsets)]

    if element_type == "generator":
        dy -= 45
    else:
        dy += 45

    x = float(anchor_x + dx)
    y = float(anchor_y + dy)
    st.session_state.spawn_count_by_layer[layer_idx] = count + 1
    st.session_state.spawn_anchor_by_layer[layer_idx] = (x, y)
    return x, y


def validate_no_cluster_leaks(signaling_payload_batch):
    """Ensure signaling payloads do not contain authoring-only cluster IDs.

    Args:
        signaling_payload_batch: Payload list generated from locked topology.

    Returns:
        None.

    Raises:
        RuntimeError: If any payload element or connection references
            ``cluster-*`` identifiers.
    """
    for payload in signaling_payload_batch:
        element_id = payload.get("element_id", "")
        if is_cluster_id(str(element_id)):
            raise RuntimeError(
                f"Cluster node leaked into signaling payload: {element_id}"
            )
        for conn in payload.get("element_connections", []):
            conn_id = conn.get("element_id", "")
            if is_cluster_id(str(conn_id)):
                raise RuntimeError(
                    f"Cluster node leaked into connection: {conn_id}"
                )


def _validate_network_lock_agent_descriptors(agent_descriptors: Any) -> None:
    """Reject incomplete Agent identity/profile data before topology lock."""
    if not isinstance(agent_descriptors, dict):
        raise ValueError(
            "Network Design cannot be locked because Agent descriptors are invalid."
        )

    issues_by_agent: dict[str, list[str]] = {}
    canonical_id_owners: dict[str, str] = {}

    for raw_agent_id, raw_descriptor in agent_descriptors.items():
        fallback_label = str(raw_agent_id).strip() or repr(raw_agent_id)
        if not isinstance(raw_descriptor, dict):
            issues_by_agent.setdefault(fallback_label, []).append(
                "descriptor must be an object"
            )
            continue

        raw_canonical_id = raw_descriptor.get("id", raw_agent_id)
        if (
            raw_canonical_id is None
            or isinstance(raw_canonical_id, bool)
            or not str(raw_canonical_id).strip()
        ):
            agent_label = fallback_label
            issues_by_agent.setdefault(agent_label, []).append(
                "Agent ID must be a non-empty identifier"
            )
        else:
            canonical_id = str(raw_canonical_id).strip()
            agent_label = canonical_id
            previous_owner = canonical_id_owners.get(canonical_id)
            if previous_owner is None:
                canonical_id_owners[canonical_id] = fallback_label
            else:
                issues_by_agent.setdefault(agent_label, []).append(
                    "Agent ID is duplicated"
                )

        if normalize_agent_type(raw_descriptor.get("agent_type")) is None:
            issues_by_agent.setdefault(agent_label, []).append(
                "Agent role must be a non-empty identifier"
            )

        try:
            validate_agent_profile(raw_descriptor.get("profile"))
        except (TypeError, ValueError) as exc:
            issues_by_agent.setdefault(agent_label, []).append(
                f"Profile variables: {exc}"
            )

    if not issues_by_agent:
        return

    rendered_agents = "; ".join(
        f"{agent_id}: {', '.join(issues)}"
        for agent_id, issues in sorted(
            issues_by_agent.items(),
            key=lambda item: (item[0].casefold(), item[0]),
        )
    )
    raise ValueError(
        "Network Design cannot be locked. Complete the required Agent settings. "
        f"{rendered_agents}. Set the Agent role in Agent design and add at "
        "least one profile variable in Agent design, then retry."
    )


def _build_validated_network_payload() -> list:
    """Build the network lock payload without committing workspace state."""
    if not st.session_state.layer_:
        raise ValueError("Add a topology layer before locking Network Design.")
    _validate_network_lock_agent_descriptors(
        st.session_state.get("agent_descriptors", {})
    )
    batch = build_signaling_payload_batch_from_all_layers(
        st.session_state.layer_,
        agent_descriptors=st.session_state.get("agent_descriptors", {}),
        generator_descriptors=st.session_state.get("generator_descriptors", {}),
        element_import_context=st.session_state.get("element_import_context", {}),
    )
    validate_no_cluster_leaks(batch)
    return batch


def lock_network_design_from_interface():
    """Lock topology by rebuilding and validating signaling payloads.

    Args:
        None.

    Returns:
        Number of payload entries generated from all layers.

    Side Effects:
        Writes ``st.session_state.signaling_payload_batch`` and sets
        ``st.session_state.is_network_locked`` to ``True``. Schedules the
        sequence-diagram view to open on the next rerun.
    """
    batch = _build_validated_network_payload()
    st.session_state.signaling_payload_batch = batch
    st.session_state.is_network_locked = True
    st.session_state.network_lock_error = None
    st.session_state.exposure_lock_error = None
    st.session_state[TOPOLOGY_SEQUENCE_DIAGRAM_VIEW_PENDING_KEY] = True
    return len(batch)


def unlock_network_design_from_interface():
    """Unlock topology editing and clear cached signaling payloads.

    Args:
        None.

    Returns:
        None.

    Side Effects:
        Resets network lock flags in ``st.session_state``.
    """
    st.session_state.signaling_payload_batch = []
    st.session_state.is_network_locked = False
    st.session_state.network_lock_error = None


def _validated_agent_descriptor_for_persistence(
    agent_id: Any,
    descriptor: Any,
    *,
    require_pathways_field: bool = False,
) -> dict[str, Any]:
    if str(agent_id).strip().casefold() in {"terminate", "temporary_exit"}:
        raise ValueError(
            f"Agent id {agent_id!r} is reserved for Agent lifecycle controls"
        )
    if not isinstance(descriptor, dict):
        raise ValueError(f"Agent descriptor {agent_id!r} must be an object")
    reject_legacy_agent_prompt_fields(
        descriptor, label=f"Agent descriptor {agent_id!r}"
    )
    if "profile" not in descriptor:
        raise ValueError(f"Agent descriptor {agent_id!r} must define profile")
    if require_pathways_field and "pathways" not in descriptor:
        raise ValueError(f"Agent descriptor {agent_id!r} must define pathways")
    normalized = deepcopy(descriptor)
    normalized["allow_sharing"] = bool(descriptor.get("allow_sharing", True))
    self_termination_access = descriptor.get("self_termination_access", False)
    if not isinstance(self_termination_access, bool):
        raise ValueError(
            f"Agent descriptor {agent_id!r} self_termination_access must be bool"
        )
    normalized["self_termination_access"] = self_termination_access
    temporary_exit_access = descriptor.get("temporary_exit_access", False)
    if not isinstance(temporary_exit_access, bool):
        raise ValueError(
            f"Agent descriptor {agent_id!r} temporary_exit_access must be bool"
        )
    normalized["temporary_exit_access"] = temporary_exit_access
    normalized["profile"] = validate_agent_profile(descriptor.get("profile"))
    normalized["pathways"] = normalize_agent_pathways(descriptor.get("pathways"))
    normalized["agent_prompt_design"] = validate_agent_prompt_design(
        descriptor.get("agent_prompt_design"),
        self_termination_access=self_termination_access,
        temporary_exit_access=temporary_exit_access,
    )
    return normalized


def _new_interface_run_id() -> str:
    return f"run_{datetime.now().strftime('%d%m%Y')}_{uuid4().hex[:8]}"


def _ensure_active_run_id() -> str:
    current = str(st.session_state.get("active_run_id", "") or "").strip()
    if current:
        return current
    run_id = _new_interface_run_id()
    st.session_state.active_run_id = run_id
    return run_id


def _serialize_layer_container(layer_obj: layer_container) -> dict[str, Any]:
    return {
        "layer_id": int(getattr(layer_obj, "layer_id", 0) or 0),
        "nodes": [
            dict(node.asdict())
            for node in list(getattr(layer_obj, "nodes", []) or [])
        ],
        "edges": [
            dict(edge.asdict())
            for edge in list(getattr(layer_obj, "edges", []) or [])
        ],
        "node_form": dict(getattr(layer_obj, "node_form", {}) or {}),
        "cluster_membership": {
            str(cluster_id): sorted(str(child_id) for child_id in child_ids)
            for cluster_id, child_ids in dict(
                getattr(layer_obj, "cluster_membership", {}) or {}
            ).items()
        },
        "cluster_form": dict(getattr(layer_obj, "cluster_form", {}) or {}),
        "layer_kind": str(getattr(layer_obj, "layer_kind", "") or "manual"),
        "layer_key": str(getattr(layer_obj, "layer_key", "") or ""),
        "layer_label": str(getattr(layer_obj, "layer_label", "") or ""),
        "edge_metadata": dict(getattr(layer_obj, "edge_metadata", {}) or {}),
        "layer_meta": dict(getattr(layer_obj, "layer_meta", {}) or {}),
    }


def _deserialize_streamlit_flow_edge(
    edge_payload: dict[str, Any],
) -> StreamlitFlowEdge:
    """Deserialize a legacy flow edge while retaining optional typed data."""
    edge_obj = StreamlitFlowEdge.from_dict(dict(edge_payload))
    edge_data = edge_payload.get("data")
    if isinstance(edge_data, dict):
        edge_kwargs = dict(getattr(edge_obj, "kwargs", {}) or {})
        edge_kwargs["data"] = deepcopy(edge_data)
        edge_obj.kwargs = edge_kwargs
    return edge_obj


def _deserialize_layer_container(
    raw_layer: dict[str, Any], agent_descriptors: dict[str, Any],
) -> layer_container:
    # The flow constructors retain nested data and style values. Detach the
    # whole layer once, after selecting the form fields that will survive.
    forms = dict(raw_layer.get("node_form", {}) or {})
    for agent_id in forms.keys() & agent_descriptors.keys():
        descriptor = agent_descriptors[agent_id]
        form = dict(forms[agent_id] or {})
        for key in ("profile", "pathways", "agent_prompt_design"):
            if key in descriptor:
                form[key] = descriptor[key]
        forms[agent_id] = form
    raw_layer = deepcopy({**raw_layer, "node_form": forms})
    layer_obj = layer_container(
        layer_id=int(raw_layer.get("layer_id", 0) or 0),
        nodes=[
            StreamlitFlowNode.from_dict(dict(node_payload))
            for node_payload in list(raw_layer.get("nodes", []) or [])
            if isinstance(node_payload, dict)
        ],
        edges=[
            _deserialize_streamlit_flow_edge(dict(edge_payload))
            for edge_payload in list(raw_layer.get("edges", []) or [])
            if isinstance(edge_payload, dict)
        ],
        node_form=dict(raw_layer.get("node_form", {}) or {}),
        cluster_membership={
            str(cluster_id): {
                str(child_id)
                for child_id in list(child_ids or [])
            }
            for cluster_id, child_ids in dict(
                raw_layer.get("cluster_membership", {}) or {}
            ).items()
        },
        cluster_form=dict(raw_layer.get("cluster_form", {}) or {}),
        layer_kind=str(raw_layer.get("layer_kind", "") or "manual"),
        layer_key=str(raw_layer.get("layer_key", "") or ""),
        layer_label=str(raw_layer.get("layer_label", "") or ""),
        edge_metadata=dict(raw_layer.get("edge_metadata", {}) or {}),
        layer_meta=dict(raw_layer.get("layer_meta", {}) or {}),
    )
    return layer_obj


def _serialize_simulation_design_artifact() -> ArtifactSnapshot:
    run_id = _ensure_active_run_id()
    ready = _simulation_run_is_ready()
    raw_agent_descriptors = dict(
        st.session_state.get("agent_descriptors", {}) or {}
    )
    for agent_id, descriptor in raw_agent_descriptors.items():
        if not isinstance(descriptor, dict):
            raise ValueError(f"Agent descriptor {agent_id!r} must be an object")
    persisted_agents = (
        {
            str(agent_id): _validated_agent_descriptor_for_persistence(
                agent_id, descriptor
            )
            for agent_id, descriptor in raw_agent_descriptors.items()
        }
        if ready
        else deepcopy(raw_agent_descriptors)
    )
    topology = {
        "layers": [
            _serialize_layer_container(layer_obj)
            for layer_obj in list(st.session_state.get("layer_", []) or [])
        ],
        "agent_descriptors": persisted_agents,
        "generator_descriptors": {
            str(generator_id): normalize_generator_descriptor(
                descriptor,
                generator_id=generator_id,
            )
            for generator_id, descriptor in dict(
                st.session_state.get("generator_descriptors", {}) or {}
            ).items()
        },
        "element_import_context": dict(st.session_state.get("element_import_context", {}) or {}),
        "collapsed_by_layer": {
            str(layer_idx): sorted(str(cluster_id) for cluster_id in cluster_ids)
            for layer_idx, cluster_ids in dict(
                st.session_state.get("collapsed_by_layer", {}) or {}
            ).items()
        },
        "cluster_hub_positions_by_layer": {
            str(layer_idx): {
                str(cluster_id): [float(position[0]), float(position[1])]
                for cluster_id, position in dict(positions or {}).items()
                if isinstance(position, (list, tuple)) and len(position) >= 2
            }
            for layer_idx, positions in dict(
                st.session_state.get("cluster_hub_positions_by_layer", {}) or {}
            ).items()
        },
        "network_locked": bool(st.session_state.get("is_network_locked", False)),
    }
    raw_grid_selection = st.session_state.get("grid_subgrid_size")
    if (
        not isinstance(raw_grid_selection, (list, tuple))
        or len(raw_grid_selection) != 2
    ):
        raw_grid_selection = (
            st.session_state.get("locked_grid_size") or GRID_SUBGRID_PAIRS[0][0],
            st.session_state.get("locked_subgrid_size") or GRID_SUBGRID_PAIRS[0][1],
        )
    simulation_type_selection = str(
        st.session_state.get("simulation_type")
        or st.session_state.get("locked_simulation_type")
        or "Bushfires"
    )
    abm_state = {
        "grid_size_selection": [
            int(raw_grid_selection[0]),
            int(raw_grid_selection[1]),
        ],
        "simulation_type_selection": simulation_type_selection,
        "grid_lock": bool(st.session_state.get("grid_lock", False)),
        "locked_grid_size": st.session_state.get("locked_grid_size"),
        "locked_subgrid_size": st.session_state.get("locked_subgrid_size"),
        "locked_simulation_type": st.session_state.get("locked_simulation_type"),
        "decision_points": list(st.session_state.get("decision_points", []) or []),
        "dp_colors": dict(st.session_state.get("dp_colors", {}) or {}),
        "dp_is_saved": dict(st.session_state.get("dp_is_saved", {}) or {}),
        "abm_design_locked": bool(st.session_state.get("abm_design_locked", False)),
        "abm_authoring_mode": str(
            st.session_state.get("abm_authoring_mode", MANUAL_ABM_MODE)
        ),
        "locked_abm_payload": st.session_state.get("locked_abm_payload"),
        "spawn_state": spawn_design.export_spawn_design_state(st.session_state),
        "spread_state": {
            "spread_abm_crawl_colors_ordered": list(
                st.session_state.get("spread_abm_crawl_colors_ordered", []) or []
            ),
            "spread_abm_crawl_colors_widget": list(
                st.session_state.get("spread_abm_crawl_colors_widget", []) or []
            ),
            "spread_abm_grid_cache": list(
                st.session_state.get("spread_abm_grid_cache", ()) or []
            ),
            "spread_abm_seed_state": dict(
                st.session_state.get("spread_abm_seed_state", {}) or {}
            ),
            "spread_abm_selected_subgrid": st.session_state.get(
                "spread_abm_selected_subgrid"
            ),
            "spread_abm_selected_state": st.session_state.get(
                "spread_abm_selected_state"
            ),
            "spread_abm_preview_decision_point": st.session_state.get(
                "spread_abm_preview_decision_point"
            ),
            "spread_abm_seed_value": st.session_state.get("spread_abm_seed_value"),
            "spread_abm_gif_fps": st.session_state.get("spread_abm_gif_fps"),
            "spread_abm_gif_dpi": st.session_state.get("spread_abm_gif_dpi"),
            "spread_abm_module_params": dict(
                st.session_state.get("spread_abm_module_params", {}) or {}
            ),
            "spread_abm_transition_delays": dict(
                st.session_state.get("spread_abm_transition_delays", {}) or {}
            ),
            "spread_abm_transition_probabilities": dict(
                st.session_state.get("spread_abm_transition_probabilities", {}) or {}
            ),
            "spread_abm_transition_thresholds": dict(
                st.session_state.get("spread_abm_transition_thresholds", {}) or {}
            ),
        },
    }
    llm_configuration = deepcopy(
        st.session_state.get("sim_engine_llm_configuration")
        or {
            "schema_version": SIM_ENGINE_LLM_SCHEMA_VERSION,
            "generator": {
                role: None for role in SIM_ENGINE_GENERATOR_LLM_ROLES
            },
            "agent": {role: None for role in SIM_ENGINE_AGENT_LLM_ROLES},
            "all_locked": False,
        }
    )
    return build_artifact_snapshot(
        source_run_id=run_id,
        ready=ready,
        topology=topology,
        abm=abm_state,
        lifecycle={
            "lifecycle_locked": bool(st.session_state.get("lifecycle_locked", False)),
            "lifecycle_locked_payload": st.session_state.get("lifecycle_locked_payload"),
            "lifecycle_rule_rows": list(
                st.session_state.get("lifecycle_rule_rows", []) or []
            ),
            "lifecycle_rule_source_signature": list(
                st.session_state.get("lifecycle_rule_source_signature", ()) or []
            ),
        },
        exposure=export_exposure_design_state(),
        llm_configuration=llm_configuration,
        simulation_loop=execution_structures.serialize_simulation_loop(st.session_state, {
            "sim_loop_locked": bool(st.session_state.get("sim_loop_locked", False)),
            "sim_loop_ordered_tags": list(
                st.session_state.get("sim_loop_ordered_tags", []) or []
            ),
            "locked_execution_plan": st.session_state.get("locked_execution_plan"),
            "conditional_execution_rows": _normalize_conditional_execution_rows(
                st.session_state.get("conditional_execution_rows", [])
            ),
            "locked_conditional_execution": normalize_conditional_execution_config(
                st.session_state.get("locked_conditional_execution", {"flows": []})
            ),
            "locked_decision_point_hooks": dict(
                st.session_state.get("locked_decision_point_hooks", {}) or {}
            ),
        }),
        ui_context={
            "active_layer_idx": st.session_state.get("active_layer_idx"),
        },
    )


def _missing_artifact_provider_credentials(
    llm_configuration: dict[str, Any],
) -> tuple[str, ...]:
    normalized = validate_sim_engine_llm_configuration(llm_configuration)
    descriptors = {
        f"Generator {role.title()}": normalized["generator"][role]
        for role in SIM_ENGINE_GENERATOR_LLM_ROLES
    }
    descriptors.update(
        {
            role.replace("_", " ").title(): normalized["agent"][role]
            for role in SIM_ENGINE_AGENT_LLM_ROLES
        }
    )
    if "pathway_embeddings" in normalized:
        descriptors["Pathway embeddings"] = {"provider": normalized["pathway_embeddings"]["embedding_provider"]}
    missing: list[str] = []
    for role, descriptor in descriptors.items():
        provider = descriptor["provider"]
        if provider == "ollama":
            continue
        provider_config = _read_provider_config(provider)
        if not str(provider_config.get("apikey", "") or "").strip():
            missing.append(f"{role} ({provider})")
    return tuple(missing)


def _artifact_restore_notice(llm_configuration: dict[str, Any]) -> str | None:
    missing = _missing_artifact_provider_credentials(llm_configuration)
    if not missing:
        return None
    return (
        "Add credentials for "
        + compact_items(missing)
        + " in LLM Configuration before running the simulation."
    )


def _apply_simulation_design_artifact(
    loaded_artifact: LoadedArtifact,
) -> None:
    if not isinstance(loaded_artifact, LoadedArtifact):
        raise TypeError("Artifact restore requires a validated LoadedArtifact.")
    # Validate and rebind every checkpoint draft before the workspace changes.
    prepared_authoring = checkpoint_service.prepare_checkpoint_restore(loaded_artifact)
    artifact = loaded_artifact.snapshot
    if not isinstance(artifact.exposure, dict):
        raise ValueError(
            "Simulation design artifact requires an exposure section."
        )
    restored_agents = dict(artifact.topology.get("agent_descriptors", {}) or {})
    for agent_id, descriptor in restored_agents.items():
        if not isinstance(descriptor, dict):
            raise ValueError(f"Agent descriptor {agent_id!r} must be an object")
    if artifact.status == "ready":
        restored_agents = {
            str(agent_id): _validated_agent_descriptor_for_persistence(
                agent_id,
                descriptor,
                require_pathways_field=True,
            )
            for agent_id, descriptor in restored_agents.items()
        }
    else:
        restored_agents = deepcopy(restored_agents)

    layers = [
        _deserialize_layer_container(layer_payload, restored_agents)
        for layer_payload in list(artifact.topology.get("layers", []) or [])
        if isinstance(layer_payload, dict)
    ]
    _repair_duplicate_synthetic_layer_ids(layers)

    raw_active_layer_idx = artifact.ui_context.get("active_layer_idx")
    try:
        active_layer_idx = int(raw_active_layer_idx)
    except (TypeError, ValueError):
        active_layer_idx = 0 if layers else None
    if active_layer_idx is not None and not (0 <= active_layer_idx < len(layers)):
        active_layer_idx = 0 if layers else None

    collapsed_by_layer = {
        int(layer_idx): {str(cluster_id) for cluster_id in list(cluster_ids or [])}
        for layer_idx, cluster_ids in dict(
            artifact.topology.get("collapsed_by_layer", {}) or {}
        ).items()
    }
    cluster_hub_positions_by_layer = {
        int(layer_idx): {
            str(cluster_id): (float(position[0]), float(position[1]))
            for cluster_id, position in dict(positions or {}).items()
            if isinstance(position, (list, tuple)) and len(position) >= 2
        }
        for layer_idx, positions in dict(
            artifact.topology.get("cluster_hub_positions_by_layer", {}) or {}
        ).items()
    }

    spread_state = dict(artifact.abm.get("spread_state", {}) or {})
    restored_spawn_state: dict[str, Any] = {}
    spawn_design.restore_spawn_design_state(
        restored_spawn_state,
        artifact.abm.get("spawn_state", {}),
    )
    restored_spawn_layers = spawn_design.collect_spawn_layers(
        layers,
        restored_agents,
    )
    spawn_design.ensure_spawn_design_state(
        restored_spawn_state,
        layer_specs=restored_spawn_layers,
    )
    restored_spawn_locked = bool(
        restored_spawn_state.get("abm_spawn_design_locked", False)
    )
    if bool(artifact.abm.get("abm_design_locked", False)) and not restored_spawn_locked:
        raise ValueError("Locked ABM artifact is missing a locked Spawn Design.")
    if restored_spawn_locked:
        restored_grid_size = int(artifact.abm.get("locked_grid_size", 0) or 0)
        restored_subgrid_size = int(
            artifact.abm.get("locked_subgrid_size", 0) or 0
        )
        if (
            restored_grid_size <= 0
            or restored_subgrid_size <= 0
            or restored_grid_size % restored_subgrid_size != 0
        ):
            raise ValueError("Locked Spawn Design has invalid grid geometry.")
        restored_base_cell_capacity = _cell_capacity_for_agent_count(
            grid_size=restored_grid_size,
            subgrid_size=restored_subgrid_size,
            total_agents=len(restored_agents),
        )
        restored_cell_capacity = spawn_design.get_locked_cell_capacity(
            restored_spawn_state,
            fallback=restored_base_cell_capacity,
        )
        restored_positions = spawn_design.get_locked_initial_positions(
            restored_spawn_state
        )
        restored_agent_ids = [
            agent_id
            for layer_spec in restored_spawn_layers
            for agent_id in layer_spec.agent_ids
        ]
        spawn_design.validate_initial_positions(
            restored_positions,
            expected_agent_ids=restored_agent_ids,
            grid_size=restored_grid_size,
            cell_capacity=restored_cell_capacity,
        )
        regenerated_generation = spawn_design.generate_initial_positions(
            restored_spawn_layers,
            restored_spawn_state.get(
                "abm_spawn_saved_layer_configs",
                {},
            ),
            grid_size=restored_grid_size,
            subgrid_size=restored_subgrid_size,
            cell_capacity=restored_base_cell_capacity,
            seed=int(
                restored_spawn_state.get(
                    "abm_spawn_seed",
                    spawn_design.DEFAULT_SPAWN_SEED,
                )
            ),
        )
        if regenerated_generation.positions != restored_positions:
            raise ValueError(
                "Artifact Spawn Design settings do not reproduce its locked positions."
            )
        if regenerated_generation.required_cell_capacity != restored_cell_capacity:
            raise ValueError(
                "Artifact Spawn Design capacity does not match regenerated occupancy."
            )
        restored_shape_cells = {
            int(layer_id): tuple(tuple(cell) for cell in cells)
            for layer_id, cells in dict(
                restored_spawn_state.get(
                    "abm_spawn_shape_cells_by_layer", {}
                )
                or {}
            ).items()
        }
        restored_shape_agent_ids = {
            int(layer_id): tuple(str(agent_id) for agent_id in agent_ids)
            for layer_id, agent_ids in dict(
                restored_spawn_state.get(
                    "abm_spawn_shape_agent_ids_by_layer", {}
                )
                or {}
            ).items()
        }
        if regenerated_generation.shape_cells_by_layer != restored_shape_cells:
            raise ValueError(
                "Artifact Spawn Design guide geometry does not match its settings."
            )
        if (
            regenerated_generation.shape_agent_ids_by_layer
            != restored_shape_agent_ids
        ):
            raise ValueError(
                "Artifact Spawn Design shape assignments do not match its settings."
            )
        locked_payload = artifact.abm.get("locked_abm_payload")
        if isinstance(locked_payload, dict):
            payload_positions = {
                str(agent_id): [int(position[0]), int(position[1])]
                for agent_id, position in dict(
                    locked_payload.get("initial_positions", {}) or {}
                ).items()
            }
            if payload_positions != restored_positions:
                raise ValueError(
                    "Artifact Spawn Design positions do not match the locked ABM payload."
                )
            if int(locked_payload.get("cell_capacity", 0) or 0) != restored_cell_capacity:
                raise ValueError(
                    "Artifact Spawn Design capacity does not match the locked ABM payload."
                )
    lifecycle_rows = _normalize_lifecycle_rule_rows(
        artifact.lifecycle.get("lifecycle_rule_rows", [])
    )
    lifecycle_signature = tuple(
        str(color)
        for color in list(
            artifact.lifecycle.get("lifecycle_rule_source_signature", []) or []
        )
    )
    restored_generators = {
        str(generator_id): normalize_generator_descriptor(
            descriptor,
            generator_id=generator_id,
        )
        for generator_id, descriptor in dict(
            artifact.topology.get("generator_descriptors", {}) or {}
        ).items()
    }
    restored_import_context = dict(
        artifact.topology.get("element_import_context", {}) or {}
    )
    for layer_obj in layers:
        sync_cluster_membership_from_edges(
            layer_obj,
            agent_descriptors=restored_agents,
            generator_descriptors=restored_generators,
        )
    if bool(artifact.topology.get("network_locked", False)):
        _validate_network_lock_agent_descriptors(restored_agents)
        rebuilt_signaling = build_signaling_payload_batch_from_all_layers(
            layers,
            agent_descriptors=restored_agents,
            generator_descriptors=restored_generators,
            element_import_context=restored_import_context,
        )
        validate_no_cluster_leaks(rebuilt_signaling)
    else:
        rebuilt_signaling = []
    prepared_exposure = prepare_exposure_design_restoration(
        artifact.exposure,
        agent_descriptors=restored_agents,
        generator_descriptors=restored_generators,
        signaling_payload_batch=rebuilt_signaling,
    )
    validated_llm = validate_sim_engine_llm_artifact_state(
        artifact.llm_configuration
    )
    restored_dp_colors = {
        str(dp_id): _normalize_subgrid_color_map(color_map)
        for dp_id, color_map in dict(artifact.abm.get("dp_colors", {}) or {}).items()
    }
    restored_dp_saved = {
        str(dp_id): bool(saved)
        for dp_id, saved in dict(artifact.abm.get("dp_is_saved", {}) or {}).items()
    }

    raw_locked_abm_payload = artifact.abm.get("locked_abm_payload")
    restored_locked_abm_payload = None
    if isinstance(raw_locked_abm_payload, dict):
        restored_locked_abm_payload = build_locked_abm_payload(
            design_mode=str(raw_locked_abm_payload.get("design_mode", "")),
            grid_size=int(raw_locked_abm_payload.get("grid_size", 0) or 0),
            subgrid_size=int(
                raw_locked_abm_payload.get("subgrid_size", 0) or 0
            ),
            total_agents=len(restored_agents),
            dp_colors={
                int(dp_index): _normalize_subgrid_color_map(color_map)
                for dp_index, color_map in dict(
                    raw_locked_abm_payload.get("dp_colors", {}) or {}
                ).items()
            },
            initial_positions=dict(
                raw_locked_abm_payload.get("initial_positions", {}) or {}
            ),
            cell_capacity=int(
                raw_locked_abm_payload.get("cell_capacity", 0) or 0
            ),
            spread_config=(
                dict(raw_locked_abm_payload["spread_config"])
                if isinstance(
                    raw_locked_abm_payload.get("spread_config"), dict
                )
                else None
            ),
        )
        canonical_locked_abm_payload = json.loads(
            json.dumps(restored_locked_abm_payload, allow_nan=False)
        )
        if canonical_locked_abm_payload != raw_locked_abm_payload:
            raise ValueError("Artifact locked ABM payload is not canonical.")

    raw_grid_selection = artifact.abm.get("grid_size_selection")
    if (
        not isinstance(raw_grid_selection, (list, tuple))
        or len(raw_grid_selection) != 2
    ):
        raise ValueError("Artifact ABM grid_size_selection must contain two values.")
    grid_selection = (int(raw_grid_selection[0]), int(raw_grid_selection[1]))
    if grid_selection not in GRID_SUBGRID_PAIRS:
        raise ValueError("Artifact ABM grid selection is not supported.")
    simulation_type_selection = str(
        artifact.abm.get("simulation_type_selection", "") or ""
    )
    if simulation_type_selection not in {"Bushfires", "Flooding", "Crime"}:
        raise ValueError("Artifact ABM simulation type is not supported.")

    restored_run_id = _new_interface_run_id()
    # Literal key: dashboard_preview is imported after the deferred restore runs.
    restore_in_preview = st.session_state.get("simulation_dashboard_layout") == "Preview"
    restored_generation = (
        st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY),
        restored_run_id,
    )
    restored_state: dict[str, Any] = {
        "new_cluster_agent_count": CLUSTER_AGENT_DEFAULT,
        "new_cluster_radius": CLUSTER_RADIUS_DEFAULT,
        "layer_": layers,
        "active_layer_idx": active_layer_idx,
        "canvas_layout": ManualLayout(),
        "collapsed_by_layer": collapsed_by_layer,
        "cluster_hub_positions_by_layer": cluster_hub_positions_by_layer,
        "spawn_anchor_by_layer": {},
        "spawn_count_by_layer": {},
        "signaling_payload_batch": deepcopy(rebuilt_signaling),
        "is_network_locked": bool(
            artifact.topology.get("network_locked", False)
        ),
        "network_lock_error": None,
        "active_run_id": restored_run_id,
        "restored_artifact_source_run_id": artifact.source_run_id,
        "last_loaded_artifact_id": loaded_artifact.record.artifact_id,
        "agent_descriptors": restored_agents,
        "generator_descriptors": deepcopy(restored_generators),
        ELEMENT_SETTINGS_SAVE_RECEIPTS_KEY: _settings_receipts_for_state(
            layers,
            restored_agents,
            restored_generators,
        ),
        "element_import_context": deepcopy(restored_import_context),
        "decision_points": deepcopy(list(artifact.abm.get("decision_points", []) or [])),
        "grid_subgrid_size": grid_selection,
        "simulation_type": simulation_type_selection,
        "grid_lock": bool(artifact.abm.get("grid_lock", False)),
        "dp_colors": restored_dp_colors,
        "dp_is_saved": restored_dp_saved,
        "locked_grid_size": artifact.abm.get("locked_grid_size"),
        "locked_subgrid_size": artifact.abm.get("locked_subgrid_size"),
        "locked_simulation_type": artifact.abm.get("locked_simulation_type"),
        "abm_design_locked": bool(
            artifact.abm.get("abm_design_locked", False)
        ),
        "abm_authoring_mode": str(
            artifact.abm.get("abm_authoring_mode", MANUAL_ABM_MODE)
        ),
        "locked_abm_payload": deepcopy(restored_locked_abm_payload),
        "abm_lock_error": None,
        "lifecycle_locked": bool(
            artifact.lifecycle.get("lifecycle_locked", False)
        ),
        "lifecycle_locked_payload": deepcopy(
            artifact.lifecycle.get("lifecycle_locked_payload")
        ),
        "lifecycle_rule_rows": lifecycle_rows,
        "lifecycle_rule_source_signature": lifecycle_signature or None,
        "lifecycle_lock_error": None,
        "sim_engine_llm_configuration": deepcopy(artifact.llm_configuration),
        "llm_locked": False,
        "provider_locked": False,
        "sim_loop_locked": bool(
            artifact.simulation_loop.get("sim_loop_locked", False)
        ),
        "sim_loop_ordered_tags": list(
            artifact.simulation_loop.get("sim_loop_ordered_tags", []) or []
        ),
        "sim_loop_tags_version": 0,
        "sim_loop_tags_programmatic_update": False,
        "locked_execution_plan": deepcopy(
            artifact.simulation_loop.get("locked_execution_plan")
        ),
        "conditional_execution_rows": _normalize_conditional_execution_rows(
            artifact.simulation_loop.get("conditional_execution_rows", [])
        ),
        "locked_decision_point_hooks": deepcopy(dict(
            artifact.simulation_loop.get("locked_decision_point_hooks", {}) or {}
        )),
        "sim_loop_draft_stages": [],
        "sim_loop_flows_to_remove": [],
        "conditional_execution_add_error": None,
        "sim_loop_agent_layer": None,
        "sim_loop_agent_type": None,
        "sim_loop_agent_ids": [],
        "sim_loop_lifecycle_operator": "any",
        "sim_loop_lifecycle_color": None,
        "sim_loop_generator_picker": None,
        "sim_loop_canvas_zoom": 100,
        "sim_loop_canvas_fullscreen": False,
        "simulation_last_step_0_plan": None,
        "simulation_last_run_report": None,
        "simulation_last_run_error": None,
        "simulation_last_run_status": None,
        "simulation_last_run_at": None,
        "artifact_restore_notice": None,
        "last_saved_artifact_path": None,
    }
    if active_layer_idx is not None:
        restored_state["pending_layer_select"] = active_layer_idx

    spawn_design.restore_spawn_design_state(
        restored_state,
        artifact.abm.get("spawn_state", {}),
    )
    spawn_design.ensure_spawn_design_state(
        restored_state,
        layer_specs=restored_spawn_layers,
    )

    for key, value in spread_state.items():
        if key == "spread_abm_grid_cache" and isinstance(value, list):
            restored_state[key] = tuple(deepcopy(value))
        else:
            restored_state[key] = deepcopy(value)

    restored_mode = str(restored_state["abm_authoring_mode"])
    if restored_mode.startswith(SPREAD_MODE_PREFIX):
        module_id = restored_mode[len(SPREAD_MODE_PREFIX):] or DEFAULT_SPREAD_MODULE_ID
        for name, value in dict(
            spread_state.get("spread_abm_module_params", {}) or {}
        ).items():
            restored_state[f"spread_abm_param_{module_id}_{name}"] = deepcopy(value)
        for name, value in dict(
            spread_state.get("spread_abm_transition_delays", {}) or {}
        ).items():
            restored_state[f"spread_abm_transition_delay_{name}"] = int(value)
        for name, value in dict(
            spread_state.get("spread_abm_transition_probabilities", {}) or {}
        ).items():
            restored_state[f"spread_abm_transition_probability_{name}"] = float(value)
        for name, value in dict(
            spread_state.get("spread_abm_transition_thresholds", {}) or {}
        ).items():
            restored_state[f"spread_abm_transition_threshold_{name}"] = float(value)
        restored_colors = list(
            spread_state.get("spread_abm_crawl_colors_ordered", []) or []
        )
        if restored_colors:
            restored_state["spread_abm_hierarchy_selected_color"] = restored_colors[0]
        restored_state["spread_abm_hierarchy_preview"] = hierarchy_preview_text(
            restored_colors
        )

    restored_conditional_execution = normalize_conditional_execution_config(
        artifact.simulation_loop.get("locked_conditional_execution", {"flows": []})
    )
    # Flat artifacts may store frozen flows or editable rows only, and each is
    # rebuilt from the other. A structured artifact stores each owner's flows
    # in its own fields (the frozen Outside flows here, the native rows for
    # whichever scope was being edited), so an empty list is a saved value.
    structured_artifact = execution_structures.is_structured_artifact(artifact.simulation_loop)
    if (
        not structured_artifact
        and not restored_conditional_execution.get("flows")
        and restored_state["conditional_execution_rows"]
    ):
        restored_conditional_execution = conditional_execution_config_from_rows(
            restored_state["conditional_execution_rows"]
        )
    restored_state["locked_conditional_execution"] = restored_conditional_execution
    if (
        not structured_artifact
        and not restored_state["conditional_execution_rows"]
        and restored_conditional_execution.get("flows")
    ):
        restored_state["conditional_execution_rows"] = conditional_execution_rows_from_config(
            restored_conditional_execution
        )
    # Structure registry and per-scope drafts; flat artifacts clear them.
    execution_structures.restore_simulation_loop(artifact.simulation_loop, restored_state)

    def _finalize_restored_session() -> None:
        apply_prepared_exposure_design(prepared_exposure)
        normalized_llm = restore_sim_engine_llm_artifact_state(
            validated_llm
        )
        st.session_state.sim_engine_llm_configuration = normalized_llm
        st.session_state.llm_locked = bool(normalized_llm["all_locked"])
        st.session_state.provider_locked = shared_provider_locked()
        # A saved Execution lock is independent of model completion. Drafts
        # restore both states; native Run readiness still requires models.
        if normalized_llm["all_locked"]:
            st.session_state.artifact_restore_notice = _artifact_restore_notice(
                normalized_llm
            )

        if layers and active_layer_idx is not None:
            mount_layer_flow_state(layers[active_layer_idx])
        else:
            replace_flow_state(nodes=[], edges=[])
            st.session_state.cross_layer_mount_guard = None
            st.session_state.layer_mount_guard = None

        # Drafts and editing context land last, after the native Exposure and
        # LLM owners restored applied state, so those owners cannot overwrite
        # them; markers bind the restored generation so cleanup keeps them.
        if restore_in_preview:
            for key, value in checkpoint_service.materialize_restore_patch(
                prepared_authoring,
                active_run_id=restored_run_id,
            ).items():
                st.session_state[key] = value
        else:
            checkpoint_service.retain_authoring_envelope(
                st.session_state,
                prepared_authoring,
                generation=restored_generation,
            )
        checkpoint_service.restore_generation_markers(
            st.session_state,
            restored_generation,
        )

    replace_session_state_transactionally(
        st.session_state,
        restored_state,
        finalize=_finalize_restored_session,
        before_patch=lambda: checkpoint_service.clear_authoring_draft_state(
            st.session_state
        ),
    )
    if prepared_authoring.dropped_owners:
        # Separate from artifact_restore_notice, which is the credential notice.
        st.session_state["_authoring_checkpoint_restore_notice"] = (
            "Some unfinished edits referred to elements that no longer exist "
            "and were not restored."
        )


def _apply_pending_simulation_artifact_load() -> None:
    """Apply a deferred artifact restore before any widget is instantiated."""

    pending = st.session_state.pop(PENDING_ARTIFACT_LOAD_KEY, None)
    if pending is None:
        return
    # The workspace re-renders the restored (or, on failure, unchanged)
    # design either way; Preview covers that render.
    _request_preview_workspace_replacement()
    operation = "restore_artifact"
    try:
        project_id = pending["project_id"]
        _require_active_idle_simulation_project(project_id)
        artifact_id = pending.get("artifact_id")
        if artifact_id is None:
            # A session already queued by the previous interface version.
            record = pending["artifact"].record
            if record.project_id != project_id:
                raise ValueError("The artifact belongs to a different active project.")
            artifact_id = record.artifact_id
        if st.session_state.get(project_popup.OPEN_KEY):
            # Preserve the selection if this run stops before the picker mounts.
            st.session_state["artifact_catalog_selector"] = artifact_id
        operation = "load_artifact"
        loaded = ARTIFACT_REPOSITORY.load(artifact_id)
        if loaded.record.project_id != project_id:
            raise ValueError("The artifact no longer belongs to the active project.")
        project_popup.close()
        operation = "restore_artifact"
        _apply_simulation_design_artifact(loaded)
    except Exception as exc:
        logger.exception("Deferred simulation artifact restore failed")
        title, guidance = _artifact_operation_error_copy(operation, exc)
        st.session_state[ARTIFACT_RESTORE_FAILURE_KEY] = {
            "title": title,
            "guidance": guidance,
            "detail": {
                "error_type": type(exc).__name__,
                "message": str(exc),
            },
        }
    else:
        st.session_state.pop(ARTIFACT_RESTORE_FAILURE_KEY, None)
        dropped_notice = st.session_state.pop("_authoring_checkpoint_restore_notice", None)
        _set_simulation_project_notice(
            "Simulation artifact loaded" + (f". {dropped_notice}" if dropped_notice else "")
        )


def build_step_0_plan() -> dict:
    """Assemble the runtime step-0 plan as a JSON-serializable dictionary.

    Args:
        None.

    Returns:
        Dictionary containing ``elements``, ``abm``, ``network``,
        ``run_config``, and ``llm`` sections.

    Notes:
        This helper is intentionally deterministic for structure and key names
        so backend processors can consume a stable payload schema.
    """
    exposure_compilation = get_locked_exposure_compilation()
    try:
        exposures_by_identity = index_exposure_entries(
            exposure_compilation.get("exposure_entries", [])
        )
    except (ExposureValidationError, TypeError, ValueError) as exc:
        raise ValueError(
            "Locked Exposure Design has invalid per-Agent exposure data."
        ) from exc
    enriched_signaling_batch = exposure_compilation.get(
        "signaling_payload_batch",
        [],
    )
    if not isinstance(enriched_signaling_batch, list):
        raise ValueError(
            "Locked Exposure Design has invalid signaling payload data."
        )
    exposure_payload = exposure_compilation.get("locked_payload")
    if not isinstance(exposure_payload, dict):
        raise ValueError("Locked Exposure Design payload is invalid.")

    # Collect concrete element descriptors from the per-element form caches.
    elements = []
    abm_access_level_entries: list[dict[str, Any]] = []
    for agent_id, desc in st.session_state.agent_descriptors.items():
        reject_legacy_agent_prompt_fields(
            desc, label=f"Agent descriptor {agent_id!r}"
        )
        if "profile" not in desc:
            raise AgentPromptDesignError(
                f"Agent descriptor {agent_id!r} must define profile"
            )
        profile = validate_agent_profile(desc.get("profile"))
        pathways = normalize_agent_pathways(desc.get("pathways"))
        self_termination_access = desc.get("self_termination_access", False)
        if not isinstance(self_termination_access, bool):
            raise AgentPromptDesignError(
                f"Agent descriptor {agent_id!r} self_termination_access must be bool"
            )
        temporary_exit_access = desc.get("temporary_exit_access", False)
        if not isinstance(temporary_exit_access, bool):
            raise AgentPromptDesignError(
                f"Agent descriptor {agent_id!r} temporary_exit_access must be bool"
            )
        prompt_design = validate_agent_prompt_design(
            desc.get("agent_prompt_design"),
            self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        )
        resolved_agent_id = desc.get("id", agent_id)
        abm_snapshot_access = normalize_abm_snapshot_access(
            desc.get("abm_snapshot_access", "personal")
        )
        agent_element = {
            "id": resolved_agent_id,
            "type": "agent",
            "narrative": desc.get("narrative", ""),
            "element_active": desc.get("element_active", True),
            "memory_summarize": bool(desc.get("memory_summarize", True)),
            "memory_token_limit": int(
                desc.get("memory_token_limit", AGENT_MEMORY_TOKEN_LIMIT_DEFAULT)
            ),
            "profile": deepcopy(profile),
            "pathways": deepcopy(pathways),
            "agent_prompt_design": deepcopy(prompt_design),
            "push_inactive_snapshots": normalize_push_inactive_snapshots(
                desc.get("push_inactive_snapshots", DEFAULT_PUSH_INACTIVE_SNAPSHOTS)
            ),
            "abm_snapshot_access": abm_snapshot_access,
            **normalize_decomposition_settings(desc),
            "allow_sharing": bool(desc.get("allow_sharing", True)),
            "self_termination_access": self_termination_access,
            "temporary_exit_access": temporary_exit_access,
            "exposures": deepcopy(
                exposures_by_identity.get(
                    element_identity_key(resolved_agent_id),
                    {},
                )
            ),
        }
        agent_type = normalize_agent_type(desc.get("agent_type"))
        if agent_type is None:
            raise AgentPromptDesignError(
                f"Agent descriptor {agent_id!r} must define a non-empty agent_type"
            )
        agent_element["agent_type"] = agent_type
        elements.append(agent_element)
        if abm_snapshot_access == "full":
            resolved_access: Any = "abm"
        elif abm_snapshot_access == "personal_adjacent":
            resolved_access = {
                "scope": "dynamic_subgrid",
                "include_adjacent": True,
            }
        elif abm_snapshot_access == "personal":
            resolved_access = {
                "scope": "dynamic_subgrid",
                "include_adjacent": False,
            }
        else:
            resolved_access = {"scope": "none"}
        abm_access_level_entries.append(
            {"element_id": resolved_agent_id, "access": resolved_access}
        )
    for gen_id, desc in st.session_state.generator_descriptors.items():
        resolved_generator_id = desc.get("id", gen_id)
        abm_snapshot_access = normalize_generator_abm_access(
            desc.get("abm_snapshot_access", "none")
        )
        elements.append({
            "id": resolved_generator_id,
            "type": "generator",
            "narrative": desc.get("narrative", ""),
            "element_active": desc.get("element_active", True),
            "contract": desc.get("contract", None),
            "abm_snapshot_access": abm_snapshot_access,
            "max_tool_tasks": validate_generator_task_limit(
                desc.get("max_tool_tasks", DEFAULT_GENERATOR_MAX_TOOL_TASKS),
                generator_id=resolved_generator_id,
            ),
        })
        if abm_snapshot_access == "all":
            resolved_access = "abm"
        elif abm_snapshot_access == "local":
            resolved_access = {"scope": "sender_local"}
        else:
            resolved_access = {"scope": "none"}
        abm_access_level_entries.append(
            {"element_id": resolved_generator_id, "access": resolved_access}
        )

    abm = _resolved_abm_payload_for_export()
    abm["access_level"] = {}
    abm_access_level_entries.sort(
        key=lambda entry: (
            f"{type(entry['element_id']).__module__}."
            f"{type(entry['element_id']).__qualname__}",
            str(entry["element_id"]),
        )
    )
    abm["access_level_entries"] = abm_access_level_entries

    # Copy locked network payloads generated during topology lock.
    network = {
        "signaling_payload_batch": deepcopy(enriched_signaling_batch),
    }

    # Build run-level metadata consumed by the runtime loop.
    run_config = {
        "run_id": _ensure_active_run_id(),
        "seed": 42,
        "decision_points": len(dict(abm.get("dp_colors", {}))),
        "ticks_per_decision_point": 1,
        "execution_plan": st.session_state.get("locked_execution_plan", None),
        "conditional_execution": normalize_conditional_execution_config(
            st.session_state.get("locked_conditional_execution", {"flows": []})
        ),
        "decision_point_hooks": st.session_state.get("locked_decision_point_hooks", {}),
        "report": {
            "include_abm_snapshots": True,
            "include_docking_results": True,
        },
    }

    # Export only the complete aggregate Generator + six-stage Agent schema.
    llm_cfg = validate_sim_engine_llm_configuration(
        st.session_state.get("sim_engine_llm_configuration")
    )
    from simulation_engine.sub_agents.pathway_retrieval import normalize_pathway_embeddings
    run_config["pathway_embeddings"] = normalize_pathway_embeddings(llm_cfg.pop("pathway_embeddings", None))
    lifecycle_cfg = st.session_state.get("lifecycle_locked_payload")
    if not isinstance(lifecycle_cfg, dict):
        lifecycle_cfg = {"rules": []}

    # Structured designs add the frozen registry and run_config.structure_execution;
    # flat designs are returned key for key.
    return execution_structures.extend_step_0_plan({
        "elements": elements,
        "abm": abm,
        "network": network,
        "run_config": run_config,
        "llm": llm_cfg,
        "lifecycle": lifecycle_cfg,
        "exposure": deepcopy(exposure_payload),
    }, st.session_state)


def _simulation_run_readiness() -> SimulationRunReadinessReport:
    llm_configuration = st.session_state.get("sim_engine_llm_configuration")
    llm_locked = bool(
        isinstance(llm_configuration, dict)
        and llm_configuration.get("all_locked") is True
    )
    exposure_locked = bool(st.session_state.get("exposure_locked", False))
    exposure_error = None
    if exposure_locked:
        try:
            get_locked_exposure_compilation()
        except (TypeError, ValueError) as exc:
            exposure_error = str(exc)
    return build_simulation_run_readiness(
        network_locked=bool(
            st.session_state.get("is_network_locked", False)
        ),
        abm_locked=bool(st.session_state.get("abm_design_locked", False)),
        agent_descriptors=st.session_state.get("agent_descriptors", {}),
        lifecycle_payload=st.session_state.get("lifecycle_locked_payload"),
        abm_payload=st.session_state.get("locked_abm_payload"),
        lifecycle_locked=bool(
            st.session_state.get("lifecycle_locked", False)
        ),
        exposure_locked=exposure_locked,
        exposure_error=exposure_error,
        llm_locked=llm_locked,
        sim_loop_locked=bool(
            st.session_state.get("sim_loop_locked", False)
        ),
    )


def _simulation_run_lock_state() -> dict[str, bool]:
    return dict(_simulation_run_readiness().lock_state)


def _simulation_run_is_ready() -> bool:
    return _simulation_run_readiness().ready


def _save_current_simulation_design_artifact(
    *, project_id: str, name: str
) -> ArtifactRecord:
    snapshot = _serialize_simulation_design_artifact()
    return ARTIFACT_REPOSITORY.save(
        snapshot,
        project_id=project_id,
        name=name,
    )


def _simulation_run_progress_view(
    status: str | None,
    progress_snapshot: SimulationProgressSnapshot | None = None,
    *,
    finalization_available: bool = False,
) -> RunProgressView | None:
    """Build the single durable progress narrative for a simulation run."""

    def running_detail_lines(
        snapshot: SimulationProgressSnapshot,
    ) -> tuple[str, ...]:
        metrics_available = snapshot.has_authoritative_dp_metrics
        current = snapshot.current_element if metrics_available else None
        current_label = (
            f"{current.element_name} : {current.element_id}" if current else "—"
        )
        current_line = f"Current element being processed: {current_label}"
        running = snapshot.active_elements if metrics_available else ()
        if len(running) > 1:
            # Parallel structures: one entry per running element.
            current_line = "Current elements: " + " · ".join(
                " ".join(
                    part for part in (
                        getattr(element, "structure_id", ""),
                        f"{element.element_name} : {element.element_id}",
                    ) if part
                )
                for element in running
            )
        active_agents = (
            f"{snapshot.active_agents_at_dp}/{snapshot.agents_total}"
            if metrics_available
            else "—"
        )
        active_generators = (
            str(snapshot.active_generators_at_dp) if metrics_available else "—"
        )
        progress_percent = snapshot.decision_point_progress_percent
        progression = (
            f"{progress_percent}%" if progress_percent is not None else "—"
        )
        return (
            f"Decision point: {snapshot.decision_point}/{snapshot.decision_points_total}",
            f"Agents active at DP start: {active_agents}",
            f"Generators active at DP start: {active_generators}",
            current_line,
            f"Decision point progression: {progression}",
        )

    recovery_copy = {
        "pausing": ("Pausing simulation", "Finishing the current operation and saving a recovery point."),
        "paused": ("Simulation paused", "Continue to resume the saved run."),
        "waiting_provider": ("Waiting for provider", "Progress is saved. Retry the unresolved operation when the provider is available."),
        "needs_attention": ("Simulation needs attention", "Progress is saved. Resolve the reported issue before continuing."),
        "interrupted": ("Simulation interrupted", "A recovery point is available. Continue to resume the saved run."),
        "continued": ("Simulation continued", "Open the linked active attempt to follow progress."),
    }
    if status in recovery_copy:
        label, description = recovery_copy[status]
        return RunProgressView(
            major_key=f"simulation.{status}", major_label=label, major_description=description,
            minor_steps=(), active_minor_key=None, completed_minor_keys=(), detail="",
            state="running" if status == "pausing" else "waiting", transition="steady",
        )

    if status in {"completed", "success"}:
        return RunProgressView(
            major_key="simulation.success",
            major_label="Simulation complete",
            major_description="The run finished successfully.",
            minor_steps=(),
            active_minor_key=None,
            completed_minor_keys=(),
            detail="",
            state="success",
            transition="steady",
        )
    if status in {"failed", "error"}:
        return RunProgressView(
            major_key="simulation.error",
            major_label=("Simulation finished; results need verification"
                         if finalization_available else "Simulation stopped"),
            major_description=(
                "Saved outputs are retained. Retry finalization does not rerun agents."
                if finalization_available else
                "Review the run settings before retrying from the beginning."
            ),
            minor_steps=(),
            active_minor_key=None,
            completed_minor_keys=(),
            detail="",
            state="error",
            transition="steady",
        )
    if status == "cancelled":
        return RunProgressView(
            major_key="simulation.cancelled",
            major_label="Simulation cancelled",
            major_description=(
                "The run was cancelled. Retry starts from the beginning."
            ),
            minor_steps=(),
            active_minor_key=None,
            completed_minor_keys=(),
            detail="",
            state="cancelled",
            transition="steady",
        )

    snapshot = progress_snapshot
    if snapshot is None:
        if status == "running":
            return RunProgressView(
                major_key="simulation.running",
                major_label="Running simulation:",
                major_description="",
                minor_steps=(
                    MinorStep("running.prepare_dp", "Prepare decision content"),
                    MinorStep("running.process_dp", "Process decision point"),
                ),
                active_minor_key="running.process_dp",
                completed_minor_keys=("running.prepare_dp",),
                detail="",
                detail_lines=(
                    "Decision point: —",
                    "Active Agents at this DP: —",
                    "Active Generators at this DP: —",
                    "Current element being processed: —",
                    "Decision point progression: —",
                ),
                state="running",
                transition="steady",
            )
        return RunProgressView(
            major_key="simulation.preparing",
            major_label="Preparing simulation",
            major_description="Start the isolated run and protect existing output.",
            minor_steps=(
                MinorStep("preparing.start_worker", "Start isolated worker"),
                MinorStep("preparing.protect_output", "Protect existing output"),
                MinorStep(
                    "preparing.initialize_processor",
                    "Initialize simulation processor",
                ),
            ),
            active_minor_key="preparing.start_worker",
            completed_minor_keys=(),
            detail="",
            state="running",
            transition="steady",
        )

    if status == "cancelling" or snapshot.phase == "cancelling":
        return RunProgressView(
            major_key="simulation.cancelling",
            major_label="Cancelling simulation",
            major_description=(
                "Wait for the active provider or native operation to return."
            ),
            minor_steps=(
                MinorStep("cancelling.stop", "Stop active processing"),
            ),
            active_minor_key="cancelling.stop",
            completed_minor_keys=(),
            detail="",
            detail_lines=running_detail_lines(snapshot),
            state="waiting",
            transition="steady",
        )

    if snapshot.phase.startswith("preparing_"):
        return RunProgressView(
            major_key="simulation.preparing",
            major_label="Preparing simulation",
            major_description="Start the isolated run and protect existing output.",
            minor_steps=(
                MinorStep("preparing.start_worker", "Start isolated worker"),
                MinorStep("preparing.protect_output", "Protect existing output"),
                MinorStep(
                    "preparing.initialize_processor",
                    "Initialize simulation processor",
                ),
            ),
            active_minor_key=snapshot.active_minor_key,
            completed_minor_keys=snapshot.completed_minor_keys,
            detail="",
            state="running",
            transition="steady",
        )

    if snapshot.phase in {"verifying_output", "publishing_output"}:
        return RunProgressView(
            major_key="simulation.verifying",
            major_label="Verifying simulation",
            major_description="Check the completed output and publish its handoff.",
            minor_steps=(
                MinorStep("verifying.verify_output", "Verify output artifacts"),
                MinorStep("verifying.publish_handoff", "Publish verified handoff"),
            ),
            active_minor_key=snapshot.active_minor_key,
            completed_minor_keys=snapshot.completed_minor_keys,
            detail="",
            state="running",
            transition="steady",
        )

    return RunProgressView(
        major_key="simulation.running",
        major_label="Running simulation:",
        major_description="",
        minor_steps=(
            MinorStep("running.prepare_dp", "Prepare decision content"),
            MinorStep("running.process_dp", "Process decision point"),
        ),
        active_minor_key=snapshot.active_minor_key or "running.prepare_dp",
        completed_minor_keys=snapshot.completed_minor_keys,
        detail="",
        detail_lines=running_detail_lines(snapshot),
        state="running",
        transition="steady",
    )


def _run_simulation_from_ui(progress_host: Any | None = None) -> str | None:
    """Save the current locked design, then launch its frozen execution plan."""

    st.session_state.simulation_last_run_status = "running"
    st.session_state.simulation_last_run_error = None
    st.session_state.simulation_last_run_report = None

    if not _simulation_run_is_ready():
        st.session_state.simulation_last_step_0_plan = None
        st.session_state.simulation_last_run_status = "blocked"
        st.session_state.simulation_last_run_error = (
            "Simulation cannot run until every authoring stage is locked."
        )
        st.session_state.simulation_last_run_at = datetime.now().isoformat(timespec="seconds")
        return None

    project_id = str(
        st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY) or ""
    ).strip()
    if not project_id:
        st.session_state.simulation_last_run_status = "blocked"
        st.session_state.simulation_last_run_error = (
            "Select a Simulation Project before starting a run."
        )
        return None

    try:
        step_0_plan = build_step_0_plan()
        step_0_plan["run_config"]["continuation_enabled"] = True
        snapshot = _serialize_simulation_design_artifact()
        if snapshot.status != "ready" or snapshot.source_run_id != step_0_plan["run_config"]["run_id"]:
            raise ValueError("The saved design must be ready and match the submitted run")
    except Exception:
        logger.exception("Simulation settings snapshot could not be prepared")
        st.session_state.simulation_last_step_0_plan = None
        st.session_state.simulation_last_run_status = "error"
        st.session_state.simulation_last_run_error = (
            "Settings artifact could not be saved. Simulation was not started."
        )
        st.session_state.simulation_last_run_at = datetime.now().isoformat(timespec="seconds")
        render_issue("error", "Settings artifact could not be saved", "Simulation was not started.")
        return None

    st.session_state.simulation_last_step_0_plan = step_0_plan
    if progress_host is not None:
        render_run_progress(progress_host, _simulation_run_progress_view("starting"))

    saved_artifact: ArtifactRecord | None = None
    artifact_save_failed = False

    def save_design_artifact() -> str:
        nonlocal saved_artifact, artifact_save_failed
        try:
            saved_artifact = ARTIFACT_REPOSITORY.save(
                snapshot, project_id=project_id, name=_default_run_artifact_name(),
            )
            return saved_artifact.artifact_id
        except Exception:
            artifact_save_failed = True
            raise

    try:
        run_preferences = read_run_preferences(ARTIFACT_REPOSITORY.runtime_root, project_id)
        attempt_id = start_simulation_run(
            ARTIFACT_REPOSITORY.runtime_root,
            PACKAGE_ROOT,
            project_id,
            step_0_plan,
            save_design_artifact=save_design_artifact,
            continuation_storage_root=run_preferences.storage_root,
            watcher_enabled=run_preferences.watcher_enabled,
        )
    except Exception:
        logger.exception("Simulation design save or worker launch failed")
        if progress_host is not None:
            progress_host.empty()
        st.session_state.simulation_last_run_report = None
        if artifact_save_failed:
            title, guidance = "Settings artifact could not be saved", "Simulation was not started."
        elif saved_artifact is not None:
            title, guidance = "Simulation could not start", "The settings artifact was saved and remains available."
        else:
            title, guidance = "Simulation could not start", "No settings artifact or new run was created. Check the current run status."
        st.session_state.simulation_last_run_error = f"{title}. {guidance}"
        st.session_state.simulation_last_run_status = "error"
        st.session_state.simulation_last_run_at = datetime.now().isoformat(timespec="seconds")
        render_issue("error", title, guidance)
        return None
    finally:
        if saved_artifact is not None:
            # No rerun here: manual Save's completion helper would abort launch.
            # UI bookkeeping also must not invalidate a committed artifact/run.
            try:
                st.session_state.last_saved_artifact_path = str(saved_artifact.path.resolve())
                _set_simulation_project_notice("Settings artifact saved.")
            except Exception:
                logger.exception("Automatic artifact save UI bookkeeping failed")

    st.session_state.simulation_headless_attempt_id = attempt_id
    st.session_state.simulation_headless_project_active = True
    st.session_state.simulation_last_run_at = datetime.now().isoformat(timespec="seconds")
    return attempt_id


def _read_project_simulation_view(
    project_id: str,
    *,
    after_sequence: int = 0,
) -> SimulationRunView | None:
    attempt_id = read_active_simulation_attempt_id(
        ARTIFACT_REPOSITORY.runtime_root,
        project_id,
    )
    if attempt_id is None:
        # The headless reader treats an invalid pointer as absent. UI ownership
        # checks must distinguish that from a project which has never run.
        active_path = (
            ARTIFACT_REPOSITORY.runtime_root / "simulation_headless"
            / project_id / "runtime" / "active_run.json"
        )
        if active_path.exists():
            raise ValueError("The active simulation pointer could not be verified.")
        return None
    return read_simulation_run_view(
        ARTIFACT_REPOSITORY.runtime_root,
        project_id,
        attempt_id,
        after_sequence=after_sequence,
    )


def _simulation_run_is_nonterminal(view: SimulationRunView | None) -> bool:
    return view is not None and not view.state.is_terminal


def _hydrate_completed_simulation_report(
    project_id: str,
    view: SimulationRunView,
) -> None:
    cache_key = f"{view.state.attempt_id}:{view.state.revision}"
    if st.session_state.get("simulation_headless_report_cache_key") == cache_key:
        return
    verify_simulation_report(
        ARTIFACT_REPOSITORY.runtime_root,
        project_id,
        view.state.attempt_id,
    )
    st.session_state.simulation_last_run_report = None
    st.session_state.simulation_last_run_error = None
    st.session_state.simulation_last_run_status = "success"
    st.session_state.simulation_last_run_at = view.state.finished_at
    st.session_state.simulation_headless_report_cache_key = cache_key


def _read_live_simulation_run_view(project_id: str, attempt_id: str) -> SimulationRunView:
    """Poll only the worker's small status files.

    The frozen input can be hundreds of MB, so it is read and verified once
    per attempt; every later poll uses state.json, progress/current.json and
    the control files.
    """
    runtime_root = ARTIFACT_REPOSITORY.runtime_root
    state, frozen = read_attempt_metadata(runtime_root, project_id, attempt_id)
    identity = (attempt_id, state.input_fingerprint)
    known = st.session_state.get("simulation_live_run_operation")
    if state.is_terminal or known is None or known[0] != identity:
        view = read_simulation_run_view(runtime_root, project_id, attempt_id)
        st.session_state["simulation_live_run_operation"] = (identity, view.operation)
        return view
    state = reconcile_simulation_run(
        runtime_root, Path(str(frozen["repo_root"])).resolve(), project_id, attempt_id,
    )
    run_store = SimulationRunStore(
        Path(runtime_root).resolve() / "simulation_headless" / project_id
        / "runtime" / "runs" / attempt_id
    )
    try:
        progress_snapshot = run_store.read_progress_snapshot()
    except (OSError, TypeError, ValueError, RuntimeError):
        progress_snapshot = None
    return SimulationRunView(
        state=state,
        progress_snapshot=progress_snapshot,
        cancel_submitted=run_store.cancel_path.is_file(),
        operation=known[1],
        continuation=frozen.get("continuation"),
    )


@st.fragment(run_every=2.0)
def _render_simulation_live_fragment(project_id: str, attempt_id: str, split_controls: bool = False) -> None:
    """Render the complete, committed nonterminal live region.

    ``split_controls`` (Preview Run) renders the disabled Run control between
    the progress status and the run actions, so each control renders once.
    """

    try:
        current = read_monitoring_run(ARTIFACT_REPOSITORY.runtime_root, project_id)
        if current is not None:
            attempt_id = current.attempt_id
        view = _read_live_simulation_run_view(project_id, attempt_id)
    except Exception:
        logger.exception("Detached Simulation state could not be read")
        render_issue(
            "warning",
            "Simulation status unavailable",
            "The worker state could not be read. The worker has not been interrupted.",
        )
        return

    if view.state.is_terminal:
        terminal_key = f"{attempt_id}:{view.state.revision}"
        if st.session_state.get("simulation_headless_terminal_rerun_key") != terminal_key:
            st.session_state.simulation_headless_terminal_rerun_key = terminal_key
            st.rerun()
        return

    render_run_progress(
        st.empty(),
        _simulation_run_progress_view(
            "pausing" if view.state.phase == "pausing" else view.state.status,
            view.progress_snapshot,
        ),
    )
    awaiting_action = view.state.status in {"paused", "waiting_provider", "needs_attention", "interrupted"}
    if awaiting_action and view.state.error and view.state.error.get("message"):
        st.caption(str(view.state.error["message"]))
    if getattr(view, "continuation", None):
        try:
            watcher_control = read_watcher_control(ARTIFACT_REPOSITORY.runtime_root, project_id, attempt_id)
            watcher_issue = (watcher_control or {}).get("issue")
        except Exception:
            watcher_issue = "The watcher state could not be read."
        if watcher_issue:
            render_issue("warning", "Run controls need attention", str(watcher_issue))
    if split_controls:
        st.subheader("Run controls")
        st.button("Run Simulation", width="stretch", key="run_simulation_btn", disabled=True)
    if awaiting_action:
        retry_provider = view.state.status == "waiting_provider"
        label = "Retry unresolved operation" if retry_provider else "Continue Simulation"
        if st.button(label, width="stretch", key=f"continue_simulation_{attempt_id}"):
            try:
                if retry_provider:
                    retry_unresolved_operation(ARTIFACT_REPOSITORY.runtime_root, project_id, attempt_id,
                                               request_id=f"ui_{attempt_id}_{view.state.revision}")
                fresh = continue_simulation_run(ARTIFACT_REPOSITORY.runtime_root, PACKAGE_ROOT,
                                                project_id, attempt_id)
                st.session_state.simulation_headless_attempt_id = fresh
            except Exception as exc:
                logger.exception("Simulation continuation refused")
                render_issue("warning", "Simulation could not continue", str(exc))
            else:
                st.rerun(scope="fragment")
    elif getattr(view, "continuation", None):
        if st.button("Pause Simulation", width="stretch", key=f"pause_simulation_{attempt_id}",
                     disabled=view.state.phase in {"pausing", "verifying", "publishing"}
                     or view.state.status == "cancelling" or view.operation == "finalize_only"):
            try:
                request_simulation_pause(ARTIFACT_REPOSITORY.runtime_root, project_id, attempt_id)
            except RuntimeError:
                pass
            st.rerun(scope="fragment")

    cancel_clicked = st.button(
        "Cancel Simulation",
        width="stretch",
        key=f"cancel_simulation_{attempt_id}",
        disabled=(
            view.cancel_submitted
            or view.state.status == "cancelling"
            or view.state.phase in {"verifying", "publishing"}
            or view.operation == "finalize_only"
        ),
    )
    if cancel_clicked:
        try:
            request_simulation_cancel(
                ARTIFACT_REPOSITORY.runtime_root,
                project_id,
                attempt_id,
            )
        except RuntimeError:
            pass
        st.rerun(scope="fragment")


def _render_simulation_downloads(project_id: str, view: SimulationRunView) -> None:
    """Each download is re-read through the verified artifact API."""
    manifest = (view.result or {}).get("output_manifest") or {}
    paths = manifest.get("paths") or {}
    for key, label in (
        ("canonical_run_report", "Download report"),
        ("canonical_reflection_signals", "Download Reflection data"),
        ("reflection_capture", "Download diagnostic capture"),
    ):
        if not paths.get(key):
            continue
        filename = Path(paths[key]).name
        size = next((entry["size"] for entry in manifest.get("files", [])
                     if entry["path"] == "/".join(Path(paths[key]).parts[-2:])), None)
        args = (ARTIFACT_REPOSITORY.runtime_root, project_id, view.state.attempt_id, key)
        if size is not None and size <= 8 * 1024 * 1024:
            st.download_button(label, data=lambda args=args: load_verified_simulation_artifact(*args)[1],
                               file_name=filename, mime="application/json", width="stretch",
                               key=f"download_{view.state.attempt_id}_{key}")
        elif st.button(f"Save {label.removeprefix('Download ')} to Downloads",
                       key=f"save_{view.state.attempt_id}_{key}", width="stretch"):
            try:
                destination = save_verified_artifact_to_downloads(*args)
            except (ValueError, OSError) as exc:
                st.error(f"Could not save {filename}. {exc}")
            else:
                st.caption(f"Saved to {destination}")
    reflection = manifest.get("reflection") or {}
    if reflection.get("status") == "diagnostic_only":
        st.caption("Reflection data is not ready. The diagnostic capture contains the saved evidence; "
                   "Reflection can use it only if its embedded data passes validation.")
    elif reflection.get("status") in {"unavailable", "disabled"}:
        st.caption("Reflection data is unavailable for this run. The simulation report remains available.")


def _render_project_simulation_run(
    project_id: str,
    *,
    initial_view: SimulationRunView | None = None,
    stacked_monitoring: bool = False,
    controls_container: Any | None = None,
    output_container: Any | None = None,
    progress_host: Any | None = None,
    render_launch: Callable[[], None] | None = None,
) -> None:
    """Reconnect to the selected project's durable attempt in any session.

    ``stacked_monitoring`` is an optional presentation seam: progress and
    run controls render above the live response panel in one column. The
    default keeps the original side-by-side response/progress columns.

    ``output_container`` selects the Preview split: progress (in
    ``progress_host``), ``render_launch`` and every run action mount in
    ``controls_container``; live input/response and token usage mount in
    ``output_container``.
    """

    try:
        view = initial_view or _read_project_simulation_view(project_id)
    except Exception:
        logger.exception("Detached Simulation state could not be opened")
        render_issue(
            "warning",
            "Simulation status unavailable",
            "The saved worker state could not be read. No new run was started.",
        )
        return
    if view is None:
        return

    attempt_id = view.state.attempt_id
    st.session_state.simulation_headless_attempt_id = attempt_id

    split = output_container is not None

    def _progress_host() -> Any:
        return progress_host if progress_host is not None else st.empty()

    def _after_progress() -> None:
        if render_launch is not None:
            render_launch()

    def _render_progress_and_controls() -> None:
        if not view.state.is_terminal:
            st.session_state.simulation_last_run_status = "running"
            if split:
                _render_simulation_live_fragment(project_id, attempt_id, split_controls=True)
            else:
                _render_simulation_live_fragment(project_id, attempt_id)
            return

        if view.state.status == "completed":
            try:
                _hydrate_completed_simulation_report(project_id, view)
            except Exception:
                logger.exception("Completed Simulation report could not be verified")
                render_issue(
                    "error",
                    "Simulation report unavailable",
                    "The completed report failed its worker fingerprint check.",
                )
                return
            render_run_progress(
                _progress_host(),
                _simulation_run_progress_view("success", view.progress_snapshot),
            )
            report_path = ((view.result or {}).get("paths") or {}).get(
                "canonical_run_report"
            )
            if report_path:
                st.caption(f"Verified run report · {_project_relative_artifact_label(report_path)}")
            _after_progress()
            _render_simulation_downloads(project_id, view)
            return

        st.session_state.simulation_last_run_report = None
        st.session_state.simulation_last_run_status = view.state.status
        st.session_state.simulation_last_run_error = "Simulation attempt did not complete."
        render_run_progress(
            _progress_host(),
            _simulation_run_progress_view(view.state.status, view.progress_snapshot,
                                          finalization_available=view.finalization_available),
        )
        _after_progress()
        _render_simulation_downloads(project_id, view)
        if view.finalization_available:
            if st.button("Retry finalization", width="stretch", key=f"finalize_simulation_{attempt_id}"):
                try:
                    new_attempt_id = retry_simulation_finalization(
                        ARTIFACT_REPOSITORY.runtime_root, PACKAGE_ROOT, project_id, attempt_id,
                    )
                except Exception:
                    logger.exception("Simulation finalization retry failed")
                    render_issue("error", "Finalization could not start",
                                 "The saved results need attention. No agents were rerun.")
                else:
                    st.session_state.simulation_headless_attempt_id = new_attempt_id
                    st.session_state.simulation_headless_project_active = True
                    st.session_state.simulation_last_run_status = "running"
                    st.session_state.simulation_last_run_error = None
                    st.rerun()
            return
        if st.button(
            "Restart Simulation" if getattr(view, "continuation", None) else "Retry Simulation",
            width="stretch",
            key=f"retry_simulation_{attempt_id}",
        ):
            try:
                run_preferences = read_run_preferences(ARTIFACT_REPOSITORY.runtime_root, project_id)
                new_attempt_id = retry_simulation_run(
                    ARTIFACT_REPOSITORY.runtime_root,
                    PACKAGE_ROOT,
                    project_id,
                    attempt_id,
                    continuation_storage_root=run_preferences.storage_root,
                    watcher_enabled=run_preferences.watcher_enabled,
                )
            except Exception:
                logger.exception("Detached Simulation retry failed")
                render_issue(
                    "error",
                    "Simulation retry could not start",
                    "Review the worker log and try again.",
                )
            else:
                st.session_state.simulation_headless_attempt_id = new_attempt_id
                st.session_state.simulation_headless_project_active = True
                st.session_state.simulation_last_run_status = "running"
                st.session_state.simulation_last_run_error = None
                st.rerun()

    if split:
        with controls_container:
            _render_progress_and_controls()
        with output_container:
            render_response_preview(ARTIFACT_REPOSITORY.runtime_root, project_id, attempt_id,
                                    live=not view.state.is_terminal, include_input=True)
            render_token_usage(getattr(view, "continuation", None), attempt_id=attempt_id,
                               live=not view.state.is_terminal,
                               runtime_root=ARTIFACT_REPOSITORY.runtime_root, project_id=project_id)
        return
    if stacked_monitoring:
        # Wide Preview output: monitoring above the live response panel, with
        # no nested side-by-side columns. The response panel still renders for
        # running, completed and error states even when a progress/control
        # branch above returned early.
        _render_progress_and_controls()
        render_response_preview(ARTIFACT_REPOSITORY.runtime_root, project_id, attempt_id,
                                live=not view.state.is_terminal)
        return
    progress_column, log_column = st.columns(2, gap="medium")
    with log_column:
        render_response_preview(ARTIFACT_REPOSITORY.runtime_root, project_id, attempt_id,
                                live=not view.state.is_terminal)
    with progress_column:
        _render_progress_and_controls()




























def _agent_form_defaults(descriptor: dict):
    """Normalize agent descriptor data into form-friendly defaults.

    Args:
        descriptor: Agent descriptor dictionary from session state.

    Returns:
        Dictionary matching the agent settings form schema.
    """
    defaults = {
        "id": str(descriptor.get("id", "")),
        "element_type": "Agent",
        "agent_type": normalize_agent_type(descriptor.get("agent_type")),
        "narrative": descriptor.get("narrative", ""),
        "element_active": bool(descriptor.get("element_active", True)),
        "memory_summarize": bool(descriptor.get("memory_summarize", True)),
        "memory_token_limit": int(
            descriptor.get("memory_token_limit", AGENT_MEMORY_TOKEN_LIMIT_DEFAULT)
        ),
        "profile": deepcopy(descriptor.get("profile", "")),
        "pathways": deepcopy(descriptor.get("pathways")),
        "agent_prompt_design": deepcopy(
            descriptor.get("agent_prompt_design")
        ),
        "push_inactive_snapshots": normalize_push_inactive_snapshots(
            descriptor.get("push_inactive_snapshots", DEFAULT_PUSH_INACTIVE_SNAPSHOTS)
        ),
        "abm_snapshot_access": normalize_abm_snapshot_access(
            descriptor.get("abm_snapshot_access", "personal")
        ),
        **normalize_decomposition_settings(descriptor),
        "allow_sharing": bool(descriptor.get("allow_sharing", True)),
        "self_termination_access": bool(
            descriptor.get("self_termination_access", False)
        ),
    }
    return defaults


def generator_form_defaults(descriptor: dict):
    """Normalize generator descriptor data into form-friendly defaults.

    Args:
        descriptor: Generator descriptor dictionary from session state.

    Returns:
        Dictionary matching the generator settings form schema.
    """
    defaults = {
        "id": str(descriptor.get("id", "")),
        "element_type": "Generator",
        "narrative": descriptor.get("narrative", ""),
        "element_active": bool(descriptor.get("element_active", True)),
        "contract": descriptor.get("contract", None),
        "abm_snapshot_access": normalize_generator_abm_access(
            descriptor.get("abm_snapshot_access", "none")
        ),
        "max_tool_tasks": validate_generator_task_limit(
            descriptor.get("max_tool_tasks", DEFAULT_GENERATOR_MAX_TOOL_TASKS),
            generator_id=str(descriptor.get("id", "") or ""),
        ),
    }
    if isinstance(descriptor.get(cbh.BUILDER_STATE_KEY), dict):
        defaults[cbh.BUILDER_STATE_KEY] = dict(descriptor[cbh.BUILDER_STATE_KEY])
    return defaults


def _settings_fingerprint_payload(
    element_kind: str,
    form_data: dict[str, Any],
    *,
    element_id: str,
) -> dict[str, Any]:
    """Return only the normalized fields owned by Element Settings."""
    kind = str(element_kind or "").strip().lower()
    if kind == "generator":
        normalized = pte._normalized_generator_settings(
            dict(form_data or {}),
            element_id=element_id,
        )
        field_names = (
            "element_active",
            "abm_snapshot_access",
        )
    else:
        source = dict(form_data or {})
        if kind == "cluster":
            normalized = pte._normalized_cluster_settings(source)
        else:
            normalized = pte._normalized_agent_settings(
                source,
                element_id=element_id,
            )
        field_names = (
            "memory_summarize",
            "memory_token_limit",
            "pathway_retention_limit",
            "decomposition_query_limit",
            "abm_snapshot_access",
            "allow_sharing",
            "self_termination_access",
        )
    return {
        field_name: deepcopy(normalized.get(field_name))
        for field_name in field_names
        if field_name in normalized
    }


def _settings_fingerprint(
    element_kind: str,
    form_data: dict[str, Any],
    *,
    element_id: str,
) -> str:
    payload = _settings_fingerprint_payload(
        element_kind,
        form_data,
        element_id=element_id,
    )
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _settings_receipts() -> dict[str, str]:
    receipts = st.session_state.get(ELEMENT_SETTINGS_SAVE_RECEIPTS_KEY)
    if not isinstance(receipts, dict):
        receipts = {}
        st.session_state[ELEMENT_SETTINGS_SAVE_RECEIPTS_KEY] = receipts
    return receipts


def _identity_fingerprint_payload(
    element_kind: str,
    form_data: dict[str, Any],
) -> dict[str, Any]:
    payload = {"narrative": str(form_data.get("narrative", "") or "")}
    if str(element_kind).lower() != "generator":
        payload["agent_type"] = normalize_agent_type(form_data.get("agent_type"))
    return payload


def _identity_fingerprint(element_kind: str, form_data: dict[str, Any]) -> str:
    encoded = json.dumps(
        _identity_fingerprint_payload(element_kind, form_data),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _identity_receipts() -> dict[str, str]:
    receipts = st.session_state.get(ELEMENT_IDENTITY_SAVE_RECEIPTS_KEY)
    if not isinstance(receipts, dict):
        receipts = {}
        st.session_state[ELEMENT_IDENTITY_SAVE_RECEIPTS_KEY] = receipts
    return receipts


def _mark_identity_saved(
    element_id: str,
    element_kind: str,
    form_data: dict[str, Any],
) -> None:
    _identity_receipts()[str(element_id)] = _identity_fingerprint(
        element_kind,
        form_data,
    )


def _identity_is_saved(
    element_id: str,
    element_kind: str,
    form_data: dict[str, Any],
) -> bool:
    return _identity_receipts().get(str(element_id)) == _identity_fingerprint(
        element_kind,
        form_data,
    )


def _mark_settings_saved(
    element_id: str,
    element_kind: str,
    form_data: dict[str, Any],
) -> None:
    _settings_receipts()[str(element_id)] = _settings_fingerprint(
        element_kind,
        form_data,
        element_id=str(element_id),
    )


def _settings_are_saved(
    element_id: str,
    element_kind: str,
    form_data: dict[str, Any],
) -> bool:
    receipt = _settings_receipts().get(str(element_id))
    if not isinstance(receipt, str) or not receipt:
        return False
    return receipt == _settings_fingerprint(
        element_kind,
        form_data,
        element_id=str(element_id),
    )


def _render_saved_settings_badge(
    target: Any,
    element_id: str,
    element_kind: str,
    form_data: dict[str, Any],
) -> None:
    if _settings_are_saved(
        element_id,
        element_kind,
        form_data,
    ):
        target.badge(
            "Saved settings",
            icon=":material/check_circle:",
            color="green",
        )


def _settings_receipts_for_state(
    layers: list[Any],
    agent_descriptors: dict[str, Any],
    generator_descriptors: dict[str, Any],
) -> dict[str, str]:
    receipts: dict[str, str] = {}
    agent_ids = set(agent_descriptors)
    generator_ids = set(generator_descriptors)
    for layer_obj in layers:
        if _is_cross_layer_synthetic(layer_obj):
            continue
        for node_obj in list(getattr(layer_obj, "nodes", []) or []):
            element_id = str(getattr(node_obj, "id", "") or "").strip()
            if not element_id:
                continue
            if is_cluster_id(element_id):
                kind = "cluster"
                form_data = dict(
                    getattr(layer_obj, "cluster_form", {}).get(element_id, {})
                    or {}
                )
            elif element_id in generator_ids:
                kind = "generator"
                form_data = dict(
                    getattr(layer_obj, "node_form", {}).get(
                        element_id,
                        generator_descriptors.get(element_id, {}),
                    )
                    or {}
                )
            elif element_id in agent_ids:
                kind = "agent"
                form_data = dict(
                    getattr(layer_obj, "node_form", {}).get(
                        element_id,
                        agent_descriptors.get(element_id, {}),
                    )
                    or {}
                )
            else:
                continue
            receipts[element_id] = _settings_fingerprint(
                kind,
                form_data,
                element_id=element_id,
            )
    return receipts


def _seed_element_settings_receipts_from_session() -> None:
    st.session_state[ELEMENT_SETTINGS_SAVE_RECEIPTS_KEY] = (
        _settings_receipts_for_state(
            list(st.session_state.get("layer_", []) or []),
            dict(st.session_state.get("agent_descriptors", {}) or {}),
            dict(st.session_state.get("generator_descriptors", {}) or {}),
        )
    )


def _contract_editor_contract_kind(element_id: str) -> str:
    element_identifier = str(element_id or "")
    if _is_generator_identifier(element_identifier):
        return cbh.CONTRACT_KIND_GENERATOR
    if element_identifier.startswith("cluster-"):
        return cbh.CONTRACT_KIND_CLUSTER_CHILDREN_AGENT
    return cbh.CONTRACT_KIND_AGENT


def _contract_editor_import_profile(element_id: str) -> str:
    import_context = st.session_state.element_import_context.get(str(element_id), {})
    return str(import_context.get("profile", "")).strip()


def _contract_editor_buffer_key(element_id: str) -> str:
    return f"contract_editor_buffer_{element_id}"


def _contract_editor_buffer_version_key(element_id: str) -> str:
    return f"contract_editor_buffer_version_{element_id}"


def _contract_editor_form_widget_key(
    element_id: str,
    field_name: str,
) -> str:
    version = int(st.session_state.get(_contract_editor_buffer_version_key(element_id), 0))
    return f"contract_editor_form_{field_name}_{element_id}_{version}"


def _contract_editor_replace_mode_key(element_id: str) -> str:
    return f"contract_editor_replace_mode_{element_id}"


def _get_contract_editor_buffered_draft(
    element_id: str,
    contract_kind: str,
    canonical_draft: dict[str, Any],
) -> dict[str, Any]:
    buffer_key = _contract_editor_buffer_key(element_id)
    buffered_draft = st.session_state.get(buffer_key)
    if isinstance(buffered_draft, dict):
        if contract_kind == cbh.CONTRACT_KIND_GENERATOR and "max_tool_tasks" not in buffered_draft:
            buffered_draft = {**buffered_draft, "max_tool_tasks": canonical_draft["max_tool_tasks"]}
        normalized_draft = cbh.normalize_editor_draft(
            buffered_draft,
            contract_kind=contract_kind,
            narrative=canonical_draft.get("narrative", ""),
            import_profile=_contract_editor_import_profile(element_id),
        )
        st.session_state[buffer_key] = dict(normalized_draft)
        return normalized_draft

    normalized_draft = cbh.normalize_editor_draft(
        canonical_draft,
        contract_kind=contract_kind,
        narrative=canonical_draft.get("narrative", ""),
        import_profile=_contract_editor_import_profile(element_id),
    )
    st.session_state[buffer_key] = dict(normalized_draft)
    st.session_state.setdefault(_contract_editor_buffer_version_key(element_id), 0)
    return normalized_draft


def _set_contract_editor_buffer(
    element_id: str,
    contract_kind: str,
    draft: dict[str, Any],
) -> dict[str, Any]:
    normalized_draft = cbh.normalize_editor_draft(
        draft,
        contract_kind=contract_kind,
        narrative=draft.get("narrative", ""),
        import_profile=_contract_editor_import_profile(element_id),
    )
    st.session_state[_contract_editor_buffer_key(element_id)] = dict(normalized_draft)
    st.session_state[_contract_editor_buffer_version_key(element_id)] = (
        int(st.session_state.get(_contract_editor_buffer_version_key(element_id), 0)) + 1
    )
    return normalized_draft


def _load_contract_editor_state(
    element_id: str,
    form_data: dict[str, Any],
) -> dict[str, Any]:
    contract_kind = _contract_editor_contract_kind(element_id)
    loaded = cbh.load_canonical_editor_state(
        contract_kind,
        form_data.get("contract"),
        narrative=form_data.get("narrative", ""),
        import_profile=_contract_editor_import_profile(element_id),
        stored_draft=form_data.get(cbh.BUILDER_STATE_KEY),
    )
    if contract_kind == cbh.CONTRACT_KIND_GENERATOR:
        # Markdown reconstruction and older builder drafts supply a default.
        # The published numeric setting is authoritative when reopening.
        loaded["draft"]["max_tool_tasks"] = form_data["max_tool_tasks"]
    return loaded


def _persist_direct_contract_editor_submission(
    active_layer,
    element_id: str,
    contract_kind: str,
    form_data: dict[str, Any],
    draft: dict[str, Any],
    *,
    include_identity: bool = False,
    label: str | None = None,
) -> None:
    normalized_draft = cbh.normalize_editor_draft(
        draft,
        contract_kind=contract_kind,
        narrative=draft.get("narrative", ""),
    )
    contract_text = cbh.compile_contract_markdown(contract_kind, normalized_draft)
    if contract_kind != cbh.CONTRACT_KIND_GENERATOR:
        raise AgentPromptDesignError(
            "Agent prompt content must be saved through the two-tab prompt editor"
        )
    _publish_generator_contract_transaction(
        element_id,
        contract_text=contract_text,
        draft=normalized_draft,
        narrative=normalized_draft["narrative"] if include_identity else None,
        label=label if include_identity else None,
    )


def _agent_profile_editor_text(profile: Any) -> str:
    if isinstance(profile, dict):
        return json.dumps(profile, ensure_ascii=False, indent=2, sort_keys=True)
    return str(profile or "")


def _agent_profile_from_editor(text: str) -> dict[str, Any]:
    normalized = str(text or "").strip()
    if not normalized:
        raise AgentPromptDesignError(
            "Profile Variables and Values must be a non-empty JSON object"
        )
    try:
        decoded = json.loads(
            normalized,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"Unsupported JSON constant: {token}")
            ),
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise AgentPromptDesignError(
            "Profile Variables and Values must be valid JSON"
        ) from exc
    return validate_agent_profile(decoded)


def _agent_pathways_editor_text(pathways: Any) -> str:
    if pathways is None or pathways == []:
        return ""
    return json.dumps(pathways, ensure_ascii=False, indent=2)


def _agent_pathways_from_editor(text: str) -> list[dict[str, Any]] | None:
    normalized = str(text or "").strip()
    if not normalized:
        return None
    try:
        decoded = json.loads(
            normalized,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"Unsupported JSON constant: {token}")
            ),
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise AgentPromptDesignError("Pathways must be a valid JSON array") from exc
    return normalize_agent_pathways(decoded)


def _agent_pathway_summary(pathways: Any) -> str:
    normalized = normalize_agent_pathways(pathways)
    if not normalized:
        return "No pathways supplied."
    depths: set[int] = set()
    mechanisms = 0
    for item in normalized:
        kind = str(item.get("kind", "") or "").strip().lower()
        if kind == "edge":
            depths.add(2)
            mechanisms += 1
            continue
        variables = list(item.get("variables", []) or [])
        depth = item.get("group_size", len(variables))
        if isinstance(depth, int) and not isinstance(depth, bool):
            depths.add(depth)
        if isinstance(item.get("reasonings"), list):
            mechanisms += len(item["reasonings"])
        elif isinstance(item.get("entries"), list):
            mechanisms += len(item["entries"])
        elif str(item.get("mechanism", "") or "").strip():
            mechanisms += 1
    rendered_depths = ", ".join(str(depth) for depth in sorted(depths)) or "unknown"
    return (
        f"{len(normalized)} pathway records · depths {rendered_depths} · "
        f"{mechanisms} mechanisms"
    )


_AGENT_PROFILE_PLACEHOLDER = """{
  "age": 42,
  "employment_status": "full_time",
  "occupation": "warehouse_operator",
  "risk_tolerance": "medium",
  "household_size": 3
}"""

_AGENT_PATHWAYS_PLACEHOLDER = """[
  {
    "kind": "edge",
    "source_var": "risk_tolerance",
    "target_var": "protective_action",
    "mechanism": "Higher risk tolerance can delay protective action.",
    "group_size": 2
  }
]"""

_AGENT_AUTHORED_ITEMS_PLACEHOLDER = """[
  {
    "item_id": "A1",
    "kind": "question",
    "text": "Which action will you take this tick?",
    "authored_subitem_ordinal": 1,
    "outcome_contract": {
      "mode": "catalogue",
      "options": [
        {"key": "ACT_NOW", "label": "Act now"},
        {"key": "WAIT", "label": "Wait"}
      ]
    }
  }
]"""


def _has_valid_saved_agent_prompt_design(
    value: Any,
    *,
    self_termination_access: bool,
    temporary_exit_access: bool = False,
) -> bool:
    try:
        validate_agent_prompt_design(
            value,
            self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        )
    except (AgentPromptDesignError, TypeError, ValueError):
        return False
    return True


def _render_saved_contract_badge(target: Any) -> None:
    target.badge(
        "Saved contract",
        icon=":material/check_circle:",
        color="green",
    )


def _cluster_prompt_page_status_key(element_id: str, page: str) -> str:
    return f"cluster_prompt_page_status_{element_id}_{page}"


def _validate_cluster_task_planner_page(value: Any) -> str:
    normalized = str(value or "").strip()
    if not normalized:
        raise AgentPromptDesignError(
            "Add Task Selection and Routing Instructions before saving this page."
        )
    return normalized


def _validate_cluster_simulation_agent_page(
    *,
    responder_instructions: Any,
    authored_task: Any,
    authored_items: Any,
) -> dict[str, Any]:
    responder = str(responder_instructions or "").strip()
    if not responder:
        raise AgentPromptDesignError(
            "Add Agent Behaviour Instructions before saving this page."
        )
    task = str(authored_task or "").strip()
    if not task:
        raise AgentPromptDesignError(
            "Add an Authored Agent Task before saving this page."
        )
    try:
        decoded_items = (
            json.loads(str(authored_items or ""))
            if isinstance(authored_items, str)
            else authored_items
        )
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise AgentPromptDesignError(
            "Atomic Authored Items must be a valid non-empty JSON array."
        ) from exc
    try:
        normalized_items = validate_authored_items(decoded_items)
    except AgentPromptDesignError as exc:
        raise AgentPromptDesignError(
            "Atomic Authored Items must use the required A1..AN item schema."
        ) from exc
    return {
        "responder_instructions": responder,
        "authored_task": task,
        "authored_items": normalized_items,
    }


def _validate_cluster_tool_planner_page(value: Any) -> str:
    normalized = str(value or "").strip()
    if not normalized:
        raise AgentPromptDesignError(
            "Add a Self-Termination Condition before saving this page."
        )
    return normalized


def _cluster_prompt_required_pages(
    *,
    self_termination_access: bool,
    temporary_exit_access: bool = False,
) -> tuple[str, ...]:
    pages = [
        CLUSTER_PROMPT_PAGE_TASK_PLANNER,
        CLUSTER_PROMPT_PAGE_SIMULATION_AGENT,
    ]
    if self_termination_access:
        pages.append(CLUSTER_PROMPT_PAGE_TOOL_PLANNER)
    if temporary_exit_access:
        pages.append(CLUSTER_PROMPT_PAGE_TEMPORARY_EXIT)
    return tuple(pages)


def _normalize_cluster_prompt_draft(
    form_data: dict[str, Any],
) -> dict[str, Any]:
    self_termination_access = bool(
        form_data.get("self_termination_access", False)
    )
    temporary_exit_access = bool(form_data.get("temporary_exit_access", False))
    published = form_data.get("agent_prompt_design")
    published = dict(published) if isinstance(published, dict) else {}
    raw_draft = form_data.get(CLUSTER_PROMPT_DRAFT_KEY)
    raw_draft = dict(raw_draft) if isinstance(raw_draft, dict) else {}
    raw_values = raw_draft.get("values")
    raw_values = dict(raw_values) if isinstance(raw_values, dict) else {}
    values = {
        "schema_version": (
            AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4
            if temporary_exit_access else AGENT_PROMPT_DESIGN_SCHEMA_VERSION
        ),
        "task_planner_instructions": str(
            raw_values.get(
                "task_planner_instructions",
                published.get("task_planner_instructions", ""),
            )
            or ""
        ),
        "responder_instructions": str(
            raw_values.get(
                "responder_instructions",
                published.get("responder_instructions", ""),
            )
            or ""
        ),
        "authored_task": str(
            raw_values.get(
                "authored_task",
                published.get("authored_task", ""),
            )
            or ""
        ),
        "authored_items": deepcopy(
            raw_values.get(
                "authored_items",
                published.get("authored_items", []),
            )
        ),
    }
    if "sharing_policy" in raw_values:
        values["sharing_policy"] = deepcopy(raw_values["sharing_policy"])
    elif not raw_draft and "sharing_policy" in published:
        values["sharing_policy"] = deepcopy(published["sharing_policy"])
    values["decomposition_instructions"] = str(raw_values.get(
        "decomposition_instructions", published.get("decomposition_instructions", "")
    ) or "")
    values["tool_planner_instructions"] = str(raw_values.get(
        "tool_planner_instructions", published.get("tool_planner_instructions", "")
    ) or "")
    # Disabled lifecycle drafts stay in the buffer (never in the candidate)
    # so re-enabling the permission restores them for review.
    termination_condition = str(
        raw_values.get(
            "termination_condition",
            published.get("termination_condition", ""),
        )
        or ""
    )
    if self_termination_access or termination_condition.strip():
        values["termination_condition"] = termination_condition
    temporary_exit_rules = deepcopy(
        raw_values.get(
            "temporary_exit_rules",
            published.get("temporary_exit_rules", []),
        )
    )
    if temporary_exit_access or temporary_exit_rules:
        values["temporary_exit_rules"] = temporary_exit_rules

    saved_pages = {
        str(page)
        for page in list(raw_draft.get("saved_pages", []) or [])
        if str(page) in {"decomposition", "tool_planning"} or str(page) in _cluster_prompt_required_pages(
            self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        )
    }
    if not raw_draft:
        try:
            _validate_cluster_task_planner_page(
                values["task_planner_instructions"]
            )
        except AgentPromptDesignError:
            pass
        else:
            saved_pages.add(CLUSTER_PROMPT_PAGE_TASK_PLANNER)
        try:
            _validate_cluster_simulation_agent_page(
                responder_instructions=values["responder_instructions"],
                authored_task=values["authored_task"],
                authored_items=values["authored_items"],
            )
        except AgentPromptDesignError:
            pass
        else:
            saved_pages.add(CLUSTER_PROMPT_PAGE_SIMULATION_AGENT)
        if self_termination_access:
            try:
                _validate_cluster_tool_planner_page(
                    values.get("termination_condition")
                )
            except AgentPromptDesignError:
                pass
            else:
                saved_pages.add(CLUSTER_PROMPT_PAGE_TOOL_PLANNER)
        if temporary_exit_access:
            try:
                validate_temporary_exit_rules(values.get("temporary_exit_rules"))
            except AgentPromptDesignError:
                pass
            else:
                saved_pages.add(CLUSTER_PROMPT_PAGE_TEMPORARY_EXIT)

    return {
        "schema_version": CLUSTER_PROMPT_DRAFT_SCHEMA_VERSION,
        "values": values,
        "saved_pages": sorted(saved_pages),
    }


def _cluster_prompt_candidate(
    draft: dict[str, Any],
    *,
    self_termination_access: bool,
    temporary_exit_access: bool = False,
) -> dict[str, Any]:
    values = dict(draft.get("values", {}) or {})
    candidate = {
        "schema_version": (
            AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4
            if temporary_exit_access else AGENT_PROMPT_DESIGN_SCHEMA_VERSION
        ),
        "task_planner_instructions": values.get(
            "task_planner_instructions", ""
        ),
        "responder_instructions": values.get("responder_instructions", ""),
        "decomposition_instructions": values.get("decomposition_instructions", ""),
        "tool_planner_instructions": values.get("tool_planner_instructions", ""),
        "authored_task": values.get("authored_task", ""),
        "authored_items": deepcopy(values.get("authored_items", [])),
    }
    if "sharing_policy" in values:
        candidate["sharing_policy"] = deepcopy(values["sharing_policy"])
    if self_termination_access:
        candidate["termination_condition"] = values.get(
            "termination_condition", ""
        )
    if temporary_exit_access:
        candidate["temporary_exit_rules"] = deepcopy(
            values.get("temporary_exit_rules", [])
        )
    return candidate


def _render_cluster_prompt_page_feedback(
    *,
    element_id: str,
    page: str,
    saved_pages: set[str],
) -> tuple[Any, Any]:
    badge_slot = st.empty()
    error_slot = st.empty()
    status = st.session_state.get(
        _cluster_prompt_page_status_key(element_id, page)
    )
    is_invalid = isinstance(status, dict) and status.get("state") == "invalid"
    if page in saved_pages and not is_invalid:
        badge_slot.badge(
            "Draft saved",
            icon=":material/check_circle:",
            color="green",
        )
    if is_invalid:
        error_slot.error(
            f"**This page could not be saved**\n\n{status.get('message', 'Review this page and try again.')}"
        )
    return badge_slot, error_slot


def _set_cluster_prompt_page_invalid(
    element_id: str,
    page: str,
    message: str,
    *,
    badge_slot: Any,
    error_slot: Any,
) -> None:
    st.session_state[_cluster_prompt_page_status_key(element_id, page)] = {
        "state": "invalid",
        "message": str(message),
    }
    badge_slot.empty()
    error_slot.error(f"**This page could not be saved**\n\n{message}")


def _set_cluster_prompt_page_saved(
    element_id: str,
    page: str,
    *,
    badge_slot: Any,
    error_slot: Any,
) -> None:
    st.session_state[_cluster_prompt_page_status_key(element_id, page)] = "saved"
    error_slot.empty()
    badge_slot.badge(
        "Draft saved",
        icon=":material/check_circle:",
        color="green",
    )


def _render_cluster_prompt_editor_legacy(
    active_layer: Any,
    element_id: str,
    form_data: dict[str, Any],
) -> str:
    self_termination_access = bool(
        form_data.get("self_termination_access", False)
    )
    required_pages = set(
        _cluster_prompt_required_pages(
            self_termination_access=self_termination_access
        )
    )
    draft = _normalize_cluster_prompt_draft(form_data)
    values = dict(draft["values"])
    saved_pages = set(draft["saved_pages"])
    overall_badge_slot = st.empty()
    st.caption(
        "Save each cluster page as a draft. Publish only after every required "
        "page is complete; publishing updates the current child Agents while "
        "preserving their profiles and pathways."
    )

    tab_labels = ["Task Planner Agent", "Simulation Agent"]
    if self_termination_access:
        tab_labels.append("Tool Planner Agent")
    tabs = st.tabs(tab_labels)

    with tabs[0]:
        planner_badge, planner_error = _render_cluster_prompt_page_feedback(
            element_id=element_id,
            page=CLUSTER_PROMPT_PAGE_TASK_PLANNER,
            saved_pages=saved_pages,
        )
        with st.form(f"cluster_prompt_task_planner_form_{element_id}", border=False):
            planner_instructions = st.text_area(
                "Task Selection and Routing Instructions",
                value=str(values.get("task_planner_instructions", "") or ""),
                height=220,
                key=f"agent_prompt_planner_{element_id}",
                placeholder=(
                    "Routing criteria, private to the Task Planner. Activate the "
                    "'routine_reporting' section by default; activate "
                    "'incident_response' only when the frozen network snapshot "
                    "shows a safety notice from the inspectorate. Order incident "
                    "items before routine items, and select nothing when no "
                    "section's route is resolved."
                ),
                help=(
                    "Private selection and routing criteria shared by the "
                    "cluster's current child Agents: which conditional section of "
                    "the Authored Task is active, how items are ordered, and when "
                    "nothing is selected. Behaviour and answers belong in Agent "
                    "Behaviour Instructions — the Task Planner never sees those."
                ),
            )
            save_planner = st.form_submit_button(
                "Save Task Planner Draft",
                type="primary",
                width="stretch",
            )
        if save_planner:
            try:
                normalized = _validate_cluster_task_planner_page(
                    planner_instructions
                )
            except AgentPromptDesignError as exc:
                _set_cluster_prompt_page_invalid(
                    element_id,
                    CLUSTER_PROMPT_PAGE_TASK_PLANNER,
                    str(exc),
                    badge_slot=planner_badge,
                    error_slot=planner_error,
                )
            else:
                values["task_planner_instructions"] = normalized
                saved_pages.add(CLUSTER_PROMPT_PAGE_TASK_PLANNER)
                draft = {
                    **draft,
                    "values": deepcopy(values),
                    "saved_pages": sorted(saved_pages),
                }
                draft = _save_cluster_prompt_draft_transaction(
                    element_id,
                    draft,
                )
                _set_cluster_prompt_page_saved(
                    element_id,
                    CLUSTER_PROMPT_PAGE_TASK_PLANNER,
                    badge_slot=planner_badge,
                    error_slot=planner_error,
                )
                toast_success("Task Planner draft saved")

    with tabs[1]:
        agent_badge, agent_error = _render_cluster_prompt_page_feedback(
            element_id=element_id,
            page=CLUSTER_PROMPT_PAGE_SIMULATION_AGENT,
            saved_pages=saved_pages,
        )
        with st.form(f"cluster_prompt_simulation_agent_form_{element_id}", border=False):
            responder_instructions = st.text_area(
                "Agent Behaviour Instructions",
                value=str(values.get("responder_instructions", "") or ""),
                height=180,
                key=f"agent_prompt_responder_{element_id}",
                placeholder=(
                    "Answer as this Agent would. Base every decision on the "
                    "supplied profile facts, retrieved pathways, memory, and "
                    "surroundings evidence; weigh direct observations above "
                    "hearsay and state uncertainty plainly when evidence "
                    "conflicts. Choose exactly one authored outcome option and "
                    "write the story in first person, 2–4 sentences."
                ),
                help=(
                    "Behaviour and voice rules shared by every current child "
                    "Agent's responder: reasoning style, evidence use, uncertainty "
                    "handling, tone, response format. It cannot influence which "
                    "items are selected and cannot override the authored outcome "
                    "options."
                ),
            )
            st.caption(
                "Publishing applies this prompt design to each child while "
                "preserving individual profiles and pathways."
            )
            authored_task = st.text_area(
                "Authored Agent Task",
                value=str(values.get("authored_task", "") or ""),
                height=280,
                key=f"agent_prompt_task_{element_id}",
                placeholder=(
                    "Overview of the assignment (descriptive context — the work "
                    "itself is defined in Atomic Authored Items). Section "
                    "'routine_reporting': standard weekly items. Section "
                    "'incident_response': active only after a safety notice is "
                    "received. Both sections' questions are listed atomically "
                    "below."
                ),
                help=(
                    "Descriptive author context shared by all child Agents — "
                    "never parsed into work and never authorising new items. Use "
                    "it to label conditional sections that the routing "
                    "instructions select between; every indivisible item must "
                    "also appear in Atomic Authored Items."
                ),
            )
            authored_items_text = st.text_area(
                "Atomic Authored Items (JSON)",
                value=(
                    json.dumps(
                        values.get("authored_items", []),
                        ensure_ascii=False,
                        indent=2,
                    )
                    if values.get("authored_items")
                    else ""
                ),
                height=320,
                key=f"agent_prompt_authored_items_{element_id}",
                placeholder=_AGENT_AUTHORED_ITEMS_PLACEHOLDER,
                help=(
                    "Required JSON array — the only source of selectable work, "
                    "shared by all children. Catalogue keys become the recorded "
                    "decision variables and must not collide with M/L/V/P/SURR "
                    "evidence IDs; open_response is fixed-form. The Task Planner "
                    "selects and orders but never splits, merges, or invents items."
                ),
            )
            save_agent_page = st.form_submit_button(
                "Save Simulation Agent Draft",
                type="primary",
                width="stretch",
            )
        if save_agent_page:
            try:
                normalized_page = _validate_cluster_simulation_agent_page(
                    responder_instructions=responder_instructions,
                    authored_task=authored_task,
                    authored_items=authored_items_text,
                )
            except AgentPromptDesignError as exc:
                _set_cluster_prompt_page_invalid(
                    element_id,
                    CLUSTER_PROMPT_PAGE_SIMULATION_AGENT,
                    str(exc),
                    badge_slot=agent_badge,
                    error_slot=agent_error,
                )
            else:
                values.update(normalized_page)
                saved_pages.add(CLUSTER_PROMPT_PAGE_SIMULATION_AGENT)
                draft = {
                    **draft,
                    "values": deepcopy(values),
                    "saved_pages": sorted(saved_pages),
                }
                draft = _save_cluster_prompt_draft_transaction(
                    element_id,
                    draft,
                )
                _set_cluster_prompt_page_saved(
                    element_id,
                    CLUSTER_PROMPT_PAGE_SIMULATION_AGENT,
                    badge_slot=agent_badge,
                    error_slot=agent_error,
                )
                toast_success("Simulation Agent draft saved")

    if self_termination_access:
        with tabs[2]:
            tool_badge, tool_error = _render_cluster_prompt_page_feedback(
                element_id=element_id,
                page=CLUSTER_PROMPT_PAGE_TOOL_PLANNER,
                saved_pages=saved_pages,
            )
            with st.form(f"cluster_prompt_tool_planner_form_{element_id}", border=False):
                termination_condition = st.text_area(
                    "Self-Termination Condition",
                    value=str(values.get("termination_condition", "") or ""),
                    height=220,
                    key=f"agent_prompt_termination_condition_{element_id}",
                    placeholder=(
                        "Terminate permanently when the completed narrated "
                        "responses clearly establish that this Agent has accepted "
                        "permanent employment outside the region and narrates no "
                        "remaining employment relationship. Absence of further "
                        "work alone must not trigger termination."
                    ),
                    help=(
                        "Shared self-termination condition copied to all "
                        "children; required when Self-Termination Access is "
                        "enabled. Evaluated once per decision point by the Tool "
                        "Planner against only the completed narrated responses — "
                        "memory, snapshots, failed narrations, or 'no more work "
                        "to do' cannot satisfy it."
                    ),
                )
                save_tool = st.form_submit_button(
                    "Save Tool Planner Draft",
                    type="primary",
                    width="stretch",
                )
            if save_tool:
                try:
                    normalized_condition = _validate_cluster_tool_planner_page(
                        termination_condition
                    )
                except AgentPromptDesignError as exc:
                    _set_cluster_prompt_page_invalid(
                        element_id,
                        CLUSTER_PROMPT_PAGE_TOOL_PLANNER,
                        str(exc),
                        badge_slot=tool_badge,
                        error_slot=tool_error,
                    )
                else:
                    values["termination_condition"] = normalized_condition
                    saved_pages.add(CLUSTER_PROMPT_PAGE_TOOL_PLANNER)
                    draft = {
                        **draft,
                        "values": deepcopy(values),
                        "saved_pages": sorted(saved_pages),
                    }
                    draft = _save_cluster_prompt_draft_transaction(
                        element_id,
                        draft,
                    )
                    _set_cluster_prompt_page_saved(
                        element_id,
                        CLUSTER_PROMPT_PAGE_TOOL_PLANNER,
                        badge_slot=tool_badge,
                        error_slot=tool_error,
                    )
                    toast_success("Tool Planner draft saved")

    candidate = _cluster_prompt_candidate(
        draft,
        self_termination_access=self_termination_access,
    )
    ready_to_publish = required_pages.issubset(saved_pages)
    invalid_page_exists = any(
        isinstance(
            st.session_state.get(_cluster_prompt_page_status_key(element_id, page)),
            dict,
        )
        for page in required_pages
    )
    published = form_data.get("agent_prompt_design")
    try:
        normalized_published = validate_agent_prompt_design(
            published,
            self_termination_access=self_termination_access,
        )
    except (AgentPromptDesignError, TypeError, ValueError):
        normalized_published = None

    publish_clicked = st.button(
        "Publish Cluster Contract",
        key=f"publish_cluster_contract_{element_id}",
        type="primary",
        width="stretch",
        disabled=not ready_to_publish or invalid_page_exists,
    )
    child_count: int | None = None
    if publish_clicked:
        try:
            normalized_candidate = validate_agent_prompt_design(
                candidate,
                self_termination_access=self_termination_access,
            )
            child_count = _publish_cluster_prompt_transaction(
                element_id,
                prompt_design=normalized_candidate,
                draft=draft,
                narrative=str(form_data.get("narrative", "") or ""),
            )
        except (AgentPromptDesignError, TypeError, ValueError):
            render_issue(
                "error",
                "Cluster contract could not be published",
                "Review the saved cluster pages and try again.",
            )
        else:
            normalized_published = normalized_candidate
            invalid_page_exists = False
            toast_success(
                f"Cluster contract published to {child_count} child agents"
                if child_count
                else "Cluster contract published"
            )
            if child_count == 0:
                st.caption("No child agents were available to update.")

    if invalid_page_exists:
        overall_badge_slot.badge("Needs attention", color="orange")
    elif (
        normalized_published is not None
        and ready_to_publish
        and normalized_published
        == validate_agent_prompt_design(
            candidate,
            self_termination_access=self_termination_access,
        )
    ):
        overall_badge_slot.badge(
            "Published contract",
            icon=":material/check_circle:",
            color="green",
        )
    elif normalized_published is not None and saved_pages:
        overall_badge_slot.badge("Unpublished changes", color="orange")
    elif ready_to_publish:
        overall_badge_slot.badge("Ready to publish", color="blue")
    elif saved_pages:
        overall_badge_slot.badge("Draft incomplete", color="gray")
    return "published" if child_count is not None else "editing"


def _cluster_child_grounding_summary(
    active_layer: Any,
    element_id: str,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    child_ids = list(
        getattr(active_layer, "cluster_membership", {}).get(element_id, []) or []
    )
    for child_id in child_ids:
        descriptor = dict(
            st.session_state.agent_descriptors.get(child_id, {}) or {}
        )
        form_data = dict(
            getattr(active_layer, "node_form", {}).get(child_id, {}) or {}
        )
        profile = form_data.get("profile", descriptor.get("profile"))
        pathways = form_data.get("pathways", descriptor.get("pathways"))
        summaries.append(
            {
                "element_id": str(child_id),
                "profile_count": len(profile) if isinstance(profile, Mapping) else 0,
                "pathway_count": len(pathways) if isinstance(pathways, list) else 0,
            }
        )
    return summaries


def _render_cluster_prompt_editor(
    active_layer: Any,
    element_id: str,
    form_data: dict[str, Any],
    active_section: str | None = None,
    *,
    save_cover: Callable[[], None] | None = None,
) -> str:
    """Render cluster prompt drafts as compact in-place cards."""
    self_termination_access = bool(
        form_data.get("self_termination_access", False)
    )
    temporary_exit_access = bool(form_data.get("temporary_exit_access", False))
    required_pages = set(
        _cluster_prompt_required_pages(
            self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        )
    )
    draft = _normalize_cluster_prompt_draft(form_data)
    saved_pages = set(draft["saved_pages"])
    invalid_pages = {
        page
        for page in required_pages
        if isinstance(
            st.session_state.get(
                _cluster_prompt_page_status_key(element_id, page)
            ),
            dict,
        )
    }
    overall_badge_slot = st.empty()
    rendered = esc.render_cluster_contract_cards(
        st.session_state,
        element_id,
        draft=draft,
        self_termination_access=self_termination_access,
        temporary_exit_access=temporary_exit_access,
        saved_pages=saved_pages,
        invalid_pages=invalid_pages,
        child_grounding=_cluster_child_grounding_summary(
            active_layer, element_id
        ),
        ready_to_publish=required_pages.issubset(saved_pages),
        start_position=2,
        identity_active_key=_identity_active_key(element_id),
        active_section=active_section,
    )
    state = rendered["state"]
    action = rendered["action"]

    if action:
        values = dict(draft.get("values", {}) or {})
        saved_now: set[str] = set()
        try:
            if action == "save_task_planner":
                page = CLUSTER_PROMPT_PAGE_TASK_PLANNER
                values["task_planner_instructions"] = (
                    _validate_cluster_task_planner_page(
                        state.get("task_planner_instructions")
                    )
                )
                toast_message = "Task Planner draft saved"
            elif action == "save_simulation_agent":
                page = CLUSTER_PROMPT_PAGE_SIMULATION_AGENT
                normalized_page = _validate_cluster_simulation_agent_page(
                    responder_instructions=state.get(
                        "responder_instructions"
                    ),
                    authored_task=state.get("authored_task"),
                    authored_items=esc.authored_items_from_cards(
                        state.get("authored_item_rows", [])
                    ),
                )
                values.update(normalized_page)
                toast_message = "Simulation Agent draft saved"
            elif action == "save_decomposition":
                page = "decomposition"
                values["decomposition_instructions"] = str(state.get("decomposition_instructions", "") or "").strip()
                toast_message = "Decomposition draft saved"
            else:
                # One atomic panel save: stage every field, then commit all
                # or none. Disabled lifecycle drafts are left untouched.
                lifecycle_pages = [
                    page
                    for page, enabled in (
                        (CLUSTER_PROMPT_PAGE_TOOL_PLANNER, self_termination_access),
                        (CLUSTER_PROMPT_PAGE_TEMPORARY_EXIT, temporary_exit_access),
                    )
                    if enabled
                ]
                for page in lifecycle_pages:
                    if isinstance(st.session_state.get(_cluster_prompt_page_status_key(element_id, page)), dict):
                        st.session_state.pop(_cluster_prompt_page_status_key(element_id, page), None)
                        invalid_pages.discard(page)
                staged = {
                    "tool_planner_instructions": str(
                        state.get("tool_planner_instructions", "") or ""
                    ).strip(),
                }
                policy_text = str(state.get("sharing_policy_text") or "").strip()
                if policy_text:
                    staged["sharing_policy"] = validate_sharing_policy(
                        json.loads(policy_text), values.get("authored_items", [])
                    )
                else:
                    values.pop("sharing_policy", None)
                if self_termination_access:
                    page = CLUSTER_PROMPT_PAGE_TOOL_PLANNER
                    staged["termination_condition"] = (
                        _validate_cluster_tool_planner_page(
                            state.get("termination_condition")
                        )
                    )
                if temporary_exit_access:
                    page = CLUSTER_PROMPT_PAGE_TEMPORARY_EXIT
                    staged["temporary_exit_rules"] = validate_temporary_exit_rules(
                        state.get("temporary_exit_rules")
                    )
                values.update(staged)
                page = "tool_planning"
                saved_now = {page, *lifecycle_pages}
                toast_message = "Tool Planner draft saved"
        except (AgentPromptDesignError, TypeError, ValueError) as exc:
            st.session_state[
                _cluster_prompt_page_status_key(element_id, page)
            ] = {"state": "invalid", "message": str(exc)}
            state["validation_error"] = str(exc)
            render_issue(
                "error",
                "This page could not be saved",
                str(exc),
            )
            invalid_pages.add(page)
        else:
            if save_cover is not None:
                save_cover()
            saved_now = saved_now or {page}
            saved_pages |= saved_now
            draft = {
                **draft,
                "values": deepcopy(values),
                "saved_pages": sorted(saved_pages),
            }
            draft = _save_cluster_prompt_draft_transaction(
                element_id,
                draft,
            )
            for saved_page in saved_now:
                st.session_state[
                    _cluster_prompt_page_status_key(element_id, saved_page)
                ] = "saved"
                invalid_pages.discard(saved_page)
            state["source_fingerprint"] = esc.canonical_fingerprint(
                {
                    "draft": draft,
                    "self_termination_access": self_termination_access,
                    "temporary_exit_access": temporary_exit_access,
                }
            )
            _queue_element_setup_feedback(toast_message)
            _finish_element_editor_commit(active_section)
            return "editing"

    candidate = _cluster_prompt_candidate(
        draft,
        self_termination_access=self_termination_access,
        temporary_exit_access=temporary_exit_access,
    )
    normalized_published = None
    try:
        normalized_published = validate_agent_prompt_design(
            form_data.get("agent_prompt_design"),
            self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        )
    except (AgentPromptDesignError, TypeError, ValueError):
        pass

    child_count: int | None = None
    if rendered["publish_clicked"]:
        child_ids = list(
            getattr(active_layer, "cluster_membership", {}).get(
                element_id,
                [],
            )
            or []
        )
        try:
            normalized_candidate = validate_agent_prompt_design(
                candidate,
                self_termination_access=self_termination_access,
                temporary_exit_access=temporary_exit_access,
            )
            if save_cover is not None:
                save_cover()
            child_count = _publish_cluster_prompt_transaction(
                element_id,
                prompt_design=normalized_candidate,
                draft=draft,
                narrative=str(form_data.get("narrative", "") or ""),
            )
        except (AgentPromptDesignError, TypeError, ValueError) as exc:
            render_issue(
                "error",
                "Cluster contract could not be published",
                str(exc),
            )
        else:
            normalized_published = normalized_candidate
            for child_id in child_ids:
                child_descriptor = dict(
                    st.session_state.agent_descriptors.get(child_id, {}) or {}
                )
                esc.rebase_cluster_child_prompt_state(
                    st.session_state,
                    str(child_id),
                    profile=child_descriptor.get("profile"),
                    pathways=child_descriptor.get("pathways"),
                    prompt_design=normalized_candidate,
                    self_termination_access=bool(
                        child_descriptor.get("self_termination_access", False)
                    ),
                    temporary_exit_access=bool(
                        child_descriptor.get("temporary_exit_access", False)
                    ),
                )
            esc.mark_cluster_saved(
                st.session_state,
                element_id,
                draft=draft,
                self_termination_access=self_termination_access,
                temporary_exit_access=temporary_exit_access,
            )
            if active_section is not None:
                esc.set_expanded_section(element_id, active_section, _identity_active_key(element_id))
            _queue_element_setup_feedback(
                f"Cluster contract published to {child_count} child agents"
                if child_count
                else "Cluster contract published"
            )
            if child_count == 0:
                st.caption("No child agents were available to update.")
            _finish_element_editor_commit(active_section)
            return "published"

    ready_to_publish = required_pages.issubset(saved_pages)
    if invalid_pages:
        overall_badge_slot.badge("Needs attention", color="orange")
    elif normalized_published is not None and ready_to_publish:
        try:
            matches_published = normalized_published == validate_agent_prompt_design(
                candidate,
                self_termination_access=self_termination_access,
                temporary_exit_access=temporary_exit_access,
            )
        except (AgentPromptDesignError, TypeError, ValueError):
            matches_published = False
        if matches_published:
            overall_badge_slot.badge(
                "Published contract",
                icon=":material/check_circle:",
                color="green",
            )
        else:
            overall_badge_slot.badge("Unpublished changes", color="orange")
    elif normalized_published is not None and saved_pages:
        overall_badge_slot.badge("Unpublished changes", color="orange")
    elif ready_to_publish:
        overall_badge_slot.badge("Ready to publish", color="blue")
    elif saved_pages:
        overall_badge_slot.badge("Draft incomplete", color="gray")
    return "published" if child_count is not None else "editing"


def _render_agent_prompt_editor_legacy(
    active_layer,
    element_id: str,
    form_data: dict[str, Any],
) -> str:
    """Render the only supported Agent authoring workflow."""
    is_cluster = is_cluster_id(element_id)
    if is_cluster:
        return _render_cluster_prompt_editor(
            active_layer,
            element_id,
            form_data,
        )
    descriptor = (
        {}
        if is_cluster
        else dict(st.session_state.agent_descriptors.get(element_id, {}) or {})
    )
    raw_design = form_data.get(
        "agent_prompt_design", descriptor.get("agent_prompt_design")
    )
    self_termination_access = bool(
        form_data.get(
            "self_termination_access",
            descriptor.get("self_termination_access", False),
        )
    )
    if isinstance(raw_design, dict):
        planner_default = str(raw_design.get("task_planner_instructions", "") or "")
        responder_default = str(raw_design.get("responder_instructions", "") or "")
        task_default = str(raw_design.get("authored_task", "") or "")
        authored_items_default = json.dumps(
            raw_design.get("authored_items", []),
            ensure_ascii=False,
            indent=2,
        )
        termination_condition_default = str(
            raw_design.get("termination_condition", "") or ""
        )
    else:
        planner_default = responder_default = task_default = ""
        authored_items_default = ""
        termination_condition_default = ""

    profile_default = _agent_profile_editor_text(
        form_data.get("profile", descriptor.get("profile", ""))
    )
    pathways_default = _agent_pathways_editor_text(
        form_data.get("pathways", descriptor.get("pathways"))
    )
    status_key = f"agent_prompt_editor_status_{element_id}"
    previous_status = st.session_state.get(status_key)
    saved_badge_slot = st.empty()
    contract_error_slot = st.empty()
    if _has_valid_saved_agent_prompt_design(
        raw_design,
        self_termination_access=self_termination_access,
    ) and previous_status != "invalid":
        _render_saved_contract_badge(saved_badge_slot)
    if previous_status == "invalid":
        render_issue(
            "error",
            "Agent prompt design is incomplete",
            "Complete the required prompt fields and add a valid non-empty "
            "profile before saving.",
            target=contract_error_slot,
        )

    st.caption(
        "The Agent uses one fixed six-stage runtime. Only the bounded Task "
        "Planner and Simulation Agent instructions are researcher-authored."
    )
    with st.form(f"agent_prompt_design_form_{element_id}", border=False):
        tab_labels = ["Task Planner Agent", "Simulation Agent"]
        if self_termination_access:
            tab_labels.append("Tool Planner Agent")
        tabs = st.tabs(tab_labels)
        planner_tab, agent_tab = tabs[:2]
        with planner_tab:
            st.caption(
                "Private to the Task Planner. These instructions select and "
                "split authored work; they never reach the Simulation Agent."
            )
            planner_instructions = st.text_area(
                "Task Selection and Routing Instructions",
                value=planner_default,
                height=220,
                key=f"agent_prompt_planner_{element_id}",
                placeholder=(
                    "Routing criteria, private to the Task Planner. Activate the "
                    "'routine_reporting' section by default; activate "
                    "'incident_response' only when the frozen network snapshot "
                    "shows a safety notice from the inspectorate. Order incident "
                    "items before routine items, and select nothing when no "
                    "section's route is resolved."
                ),
                help=(
                    "Private selection and routing criteria for the Task Planner, "
                    "read together with the frozen ABM/network snapshots. Say "
                    "which conditional section of the Authored Task is active, how "
                    "competing items are ordered, and when to select nothing. "
                    "Behaviour and answers belong in Agent Behaviour Instructions "
                    "— the Task Planner never sees those."
                ),
            )
            planner_preview = (
                "[Locked Task Planner contract]\n\n"
                "## Researcher-Defined Task Selection\n"
                f"{str(planner_instructions or '').strip()}\n\n"
                "## Frozen Routing Context\n"
                "<current DP/tick, snapshots, previous decision point>\n\n"
                "## Authored Agent Task\n"
                "<task authored in the Simulation Agent tab>\n\n"
                "[Locked splitting rules and output schema]"
            )
            st.text_area(
                "Task Planner Composition Preview",
                value=planner_preview,
                disabled=True,
                height=260,
                key=(
                    f"agent_prompt_planner_preview_{element_id}_"
                    + hashlib.sha256(planner_preview.encode("utf-8")).hexdigest()[:12]
                ),
            )

        termination_condition = ""
        if self_termination_access:
            with tabs[2]:
                st.caption(
                    "The global Tool Planner evaluates this condition once against "
                    "the complete finished narrator response bundle. Ambiguous "
                    "evidence fails closed to continue."
                )
                termination_condition = st.text_area(
                    "Self-Termination Condition",
                    value=termination_condition_default,
                    height=220,
                    key=f"agent_prompt_termination_condition_{element_id}",
                    placeholder=(
                        "Terminate permanently when the completed narrated "
                        "responses clearly establish that this Agent has accepted "
                        "permanent employment outside the region and narrates no "
                        "remaining employment relationship. Absence of further "
                        "work alone must not trigger termination."
                    ),
                    help=(
                        "Required while Self-Termination Access is enabled. "
                        "Evaluated once per decision point by the Tool Planner "
                        "against only the completed narrated responses — memory, "
                        "snapshots, failed narrations, or 'no more work to do' "
                        "cannot satisfy it."
                    ),
                )
                termination_preview = (
                    "[Locked global Tool Planner contract]\n\n"
                    "## Self-Termination Capability\n"
                    "enabled: true\n\n"
                    "## Researcher-Authored Termination Condition\n"
                    f"{str(termination_condition or '').strip()}\n\n"
                    "## Evaluation Context\n"
                    "<complete finished narrator response bundle>\n\n"
                    "[Ambiguous or unmet => continue; clearly met => one final "
                    "terminate_self leaf]"
                )
                st.text_area(
                    "Tool Planner Composition Preview",
                    value=termination_preview,
                    disabled=True,
                    height=280,
                    key=(
                        f"agent_prompt_termination_preview_{element_id}_"
                        + hashlib.sha256(
                            termination_preview.encode("utf-8")
                        ).hexdigest()[:12]
                    ),
                )

        with agent_tab:
            st.caption(
                "Private to the Simulation Agent. The Responder receives this "
                "behaviour plus only the selected current Tn."
            )
            responder_instructions = st.text_area(
                "Agent Behaviour Instructions",
                value=responder_default,
                height=180,
                key=f"agent_prompt_responder_{element_id}",
                placeholder=(
                    "Answer as this Agent would. Base every decision on the "
                    "supplied profile facts, retrieved pathways, memory, and "
                    "surroundings evidence; weigh direct observations above "
                    "hearsay and state uncertainty plainly when evidence "
                    "conflicts. Choose exactly one authored outcome option and "
                    "write the story in first person, 2–4 sentences."
                ),
                help=(
                    "Behaviour and voice rules for the Simulation Agent: reasoning "
                    "style, evidence use, uncertainty handling, tone, response "
                    "format. It cannot influence which items are selected and "
                    "cannot override the authored outcome options. The Task "
                    "Planner never sees this field."
                ),
            )
            if is_cluster:
                st.caption(
                    "Saving this cluster applies the prompt design to each child "
                    "while preserving individual profiles and pathways."
                )
                profile_text = ""
                pathways_text = ""
            else:
                profile_text = st.text_area(
                    "Profile Variables and Values",
                    value=profile_default,
                    height=180,
                    key=f"agent_prompt_profile_{element_id}",
                    placeholder=_AGENT_PROFILE_PLACEHOLDER,
                    help=(
                        "Required non-empty JSON object of stable characteristics. "
                        "Variable names are load-bearing — the grounding stage "
                        "matches them to each task and to pathways — so use "
                        "descriptive flat keys; id, type, underscore-prefixed, and "
                        "credential-shaped keys are dropped. JSON-compatible "
                        "values only; no instructions here."
                    ),
                )
                if not str(profile_text or "").strip():
                    st.caption("Add a non-empty JSON object before saving.")
                pathways_text = st.text_area(
                    "Pathways (optional)",
                    value=pathways_default,
                    height=240,
                    key=f"agent_prompt_pathways_{element_id}",
                    placeholder=_AGENT_PATHWAYS_PLACEHOLDER,
                    help=(
                        "Optional JSON array of causal mechanisms between profile "
                        "variables, supplied to the Responder as retrieval "
                        "evidence. Write mechanisms as retrievable prose naming "
                        "the profile variables they connect; edge records link "
                        "two variables, pathway records three or more. Leave "
                        "blank, null, or [] to clear pathways."
                    ),
                )
                try:
                    st.caption(_agent_pathway_summary(_agent_pathways_from_editor(pathways_text)))
                except (AgentPromptDesignError, TypeError, ValueError):
                    st.caption(
                        "Pathways need attention. Enter a valid JSON array or "
                        "leave the field blank."
                    )
            authored_task = st.text_area(
                "Authored Agent Task",
                value=task_default,
                height=280,
                key=f"agent_prompt_task_{element_id}",
                placeholder=(
                    "Overview of the assignment (descriptive context — the work "
                    "itself is defined in Atomic Authored Items). Section "
                    "'routine_reporting': standard weekly items. Section "
                    "'incident_response': active only after a safety notice is "
                    "received. Both sections' questions are listed atomically "
                    "below."
                ),
                help=(
                    "Descriptive author context only — the Task Planner never "
                    "parses it into work and it never authorises new items. Use it "
                    "to describe the assignment and label conditional sections "
                    "that the routing instructions select between. Anything meant "
                    "to be answered must also exist as an Atomic Authored Item."
                ),
            )
            authored_items_text = st.text_area(
                "Atomic Authored Items (JSON)",
                value=authored_items_default,
                height=320,
                key=f"agent_prompt_authored_items_{element_id}",
                placeholder=_AGENT_AUTHORED_ITEMS_PLACEHOLDER,
                help=(
                    "Required JSON array — the only source of selectable work. "
                    "Each indivisible item needs item_id (A1..AN), kind (question "
                    "or task), self-contained text with options embedded "
                    "verbatim, authored_subitem_ordinal, and a closed "
                    "outcome_contract. Catalogue keys become the recorded "
                    "decision variables and must not collide with M/L/V/P/SURR "
                    "evidence IDs; open_response is fixed-form. The Task Planner "
                    "selects and orders but never splits, merges, or invents items."
                ),
            )
            responder_preview = (
                "[Locked Responder contract]\n\n"
                "## Researcher-Defined Agent Behaviour\n"
                f"{str(responder_instructions or '').strip()}\n\n"
                "## Frozen Agent Context\n"
                "<Memory, surroundings, earlier Q/A, V/P grounding>\n\n"
                "## Current Assignment\n"
                "<selected Tn inserted at runtime>\n\n"
                "[Locked Responder output schema]"
            )
            st.text_area(
                "Simulation Agent Composition Preview",
                value=responder_preview,
                disabled=True,
                height=260,
                key=(
                    f"agent_prompt_responder_preview_{element_id}_"
                    + hashlib.sha256(responder_preview.encode("utf-8")).hexdigest()[:12]
                ),
            )

        submitted = st.form_submit_button(
            "Save Agent Prompt and Grounding Design",
            type="primary",
            width="stretch",
        )

    if not submitted:
        return "editing"
    try:
        authored_items = json.loads(str(authored_items_text or ""))
        prompt_payload = {
                "schema_version": AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
                "task_planner_instructions": planner_instructions,
                "responder_instructions": responder_instructions,
                "authored_task": authored_task,
                "authored_items": authored_items,
            }
        if "sharing_policy" in raw_design:
            prompt_payload["sharing_policy"] = deepcopy(raw_design["sharing_policy"])
        if self_termination_access:
            prompt_payload["termination_condition"] = termination_condition
        prompt_design = validate_agent_prompt_design(
            prompt_payload,
            self_termination_access=self_termination_access,
        )
        profile = None if is_cluster else _agent_profile_from_editor(profile_text)
        pathways = None if is_cluster else _agent_pathways_from_editor(pathways_text)
    except (AgentPromptDesignError, TypeError, ValueError):
        st.session_state[status_key] = "invalid"
        saved_badge_slot.empty()
        if previous_status != "invalid":
            render_issue(
                "error",
                "Agent prompt design is incomplete",
                "Complete the required prompt fields and add a valid non-empty "
                "profile before saving.",
                target=contract_error_slot,
            )
        return "invalid"

    _publish_agent_prompt_transaction(
        element_id,
        prompt_design=prompt_design,
        profile=profile,
        pathways=pathways,
    )

    st.session_state[status_key] = "saved"
    contract_error_slot.empty()
    _render_saved_contract_badge(saved_badge_slot)
    toast_success("Agent contract saved")
    return "saved"


def _render_agent_prompt_editor(
    active_layer,
    element_id: str,
    form_data: dict[str, Any],
    active_section: str | None = None,
    *,
    save_cover: Callable[[], None] | None = None,
) -> str:
    """Render the in-place card authoring flow for Agents and cluster heads."""
    if is_cluster_id(element_id):
        return _render_cluster_prompt_editor(
            active_layer,
            element_id,
            form_data,
            active_section=active_section,
            save_cover=save_cover,
        )

    descriptor = dict(
        st.session_state.agent_descriptors.get(element_id, {}) or {}
    )
    raw_design = form_data.get(
        "agent_prompt_design", descriptor.get("agent_prompt_design")
    )
    self_termination_access = bool(
        form_data.get(
            "self_termination_access",
            descriptor.get("self_termination_access", False),
        )
    )
    temporary_exit_access = bool(
        form_data.get(
            "temporary_exit_access",
            descriptor.get("temporary_exit_access", False),
        )
    )
    profile = form_data.get("profile", descriptor.get("profile", ""))
    pathways = form_data.get("pathways", descriptor.get("pathways"))
    status_key = f"agent_prompt_editor_status_{element_id}"
    previous_status = st.session_state.get(status_key)
    saved_badge_slot = st.empty()
    contract_error_slot = st.empty()
    if _has_valid_saved_agent_prompt_design(
        raw_design,
        self_termination_access=self_termination_access,
        temporary_exit_access=temporary_exit_access,
    ) and previous_status != "invalid" and not (
        active_section is not None and _preview_design_has_unsaved_changes(element_id)
    ):
        _render_saved_contract_badge(saved_badge_slot)
    if previous_status == "invalid":
        render_issue(
            "error",
            "Agent prompt design is incomplete",
            (
                _preview_design_validation_error(element_id)
                if active_section is not None else ""
            ) or (
                "Complete the required prompt fields and add a valid non-empty "
                "profile before saving."
            ),
            target=contract_error_slot,
        )

    rendered = esc.render_agent_contract_cards(
        st.session_state,
        element_id,
        profile=profile,
        pathways=pathways,
        prompt_design=raw_design,
        self_termination_access=self_termination_access,
        temporary_exit_access=temporary_exit_access,
        start_position=2,
        identity_active_key=_identity_active_key(element_id),
        active_section=active_section,
        show_validation_error=active_section is None,
    )
    if not rendered["submitted"]:
        return "editing"

    try:
        candidate_state = rendered["state"]
        if active_section is not None:
            candidate_state = {
                **candidate_state,
                "profile_rows": esc.profile_to_cards(profile),
                "pathway_rows": esc.pathways_to_cards(pathways),
            }
        candidate = esc.agent_candidate_from_state(
            candidate_state,
            self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        )
    except (AgentPromptDesignError, TypeError, ValueError, json.JSONDecodeError) as exc:
        rendered["state"]["validation_error"] = str(exc)
        st.session_state[status_key] = "invalid"
        saved_badge_slot.empty()
        render_issue(
            "error",
            "Agent prompt design is incomplete",
            str(exc),
            target=contract_error_slot,
        )
        return "invalid"

    if save_cover is not None:
        save_cover()
    _publish_agent_prompt_transaction(
        element_id,
        prompt_design=candidate["prompt_design"],
        profile=candidate["profile"],
        pathways=candidate["pathways"],
    )
    if active_section is not None:
        esc.reconcile_preview_agent_save(
            rendered["state"], profile=candidate["profile"], pathways=candidate["pathways"],
            prompt_design=candidate["prompt_design"],
            self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        )
        rendered["state"]["validation_error"] = ""
        esc.set_expanded_section(element_id, active_section, _identity_active_key(element_id))
    else:
        esc.mark_agent_saved(
            st.session_state,
            element_id,
            profile=candidate["profile"],
            pathways=candidate["pathways"],
            prompt_design=candidate["prompt_design"],
            self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        )
    st.session_state[status_key] = "saved"
    contract_error_slot.empty()
    _render_saved_contract_badge(saved_badge_slot)
    _queue_element_setup_feedback("Agent contract saved")
    _finish_element_editor_commit(active_section)
    return "saved"


def _replace_contract_editor_buffer(
    element_id: str,
    contract_kind: str,
    replacement_draft: dict[str, Any],
) -> None:
    _set_contract_editor_buffer(
        element_id,
        contract_kind,
        replacement_draft,
    )
    st.session_state[_contract_editor_replace_mode_key(element_id)] = True
    st.session_state[f"contract_editor_status_{element_id}"] = "replacement"


# Element whose design-window Save/Publish is still covered by the loader
# until the follow-up run has re-rendered its editor.
DESIGN_SAVE_COVER_KEY = "_design_window_save_cover"


def _open_design_window_save_cover(element_id: str) -> tuple[Any, bool, Callable[[], None]]:
    """Stable loader slot for one window editor: (slot, resumed, cover_save).

    The slot is present on every run, so filling it never shifts later
    elements. ``resumed`` keeps the loader from a save that just reran the
    app until this editor has rendered again.
    """
    cover_slot = st.empty()
    resumed = st.session_state.pop(DESIGN_SAVE_COVER_KEY, None) == element_id
    if resumed:
        dashboard_transition_view.cover_dialog(cover_slot)

    def cover_save() -> None:
        dashboard_transition_view.cover_dialog(cover_slot, before_rerun=True)
        st.session_state[DESIGN_SAVE_COVER_KEY] = element_id

    return cover_slot, resumed, cover_save


def _close_design_window_save_cover(cover_slot: Any, resumed: bool) -> None:
    # A successful save keeps its cover into the window body's refresh run
    # (or reruns the app before reaching here); a rejected one clears it.
    if design_window_routing.refresh_pending():
        return
    if st.session_state.pop(DESIGN_SAVE_COVER_KEY, None) is not None or resumed:
        cover_slot.empty()


def _finish_element_editor_commit(active_section: str | None) -> None:
    """After a successful design commit, refresh only what shows it.

    The Preview window (``active_section``) refreshes its own body; the
    window body escalates to the page when the commit changed something
    rendered outside the window. Original keeps its full-app refresh.
    """

    if active_section is None:
        design_window_routing.refresh_app("original_layout")
    design_window_routing.request_refresh()


@st.fragment
def _render_contract_editor_body(
    layer_idx: int,
    element_id: str,
    active_section: str | None = None,
) -> str:
    """Render one design editor from fresh canonical state in isolation.

    ``active_section`` is the Preview window's optional one-section
    presentation; Original passes nothing and renders the full accordion.
    In the window, a validated Save or Publish shows the shared loader over
    the window until the editor has rendered the saved state.
    """

    if active_section is None:
        return _render_contract_editor_content(layer_idx, element_id)
    cover_slot, resumed, cover_save = _open_design_window_save_cover(element_id)
    status = _render_contract_editor_content(
        layer_idx, element_id, active_section, save_cover=cover_save,
    )
    _close_design_window_save_cover(cover_slot, resumed)
    return status


def _render_contract_editor_content(
    layer_idx: int,
    element_id: str,
    active_section: str | None = None,
    *,
    save_cover: Callable[[], None] | None = None,
) -> str:
    target = _resolve_element_settings_target(layer_idx, element_id)
    if target is None:
        st.rerun()
        return "editing"
    active_layer = target["active_layer"]
    if is_cluster_id(element_id):
        form_data = cluster_from_defaults(active_layer, element_id)
    elif _is_generator_identifier(element_id):
        descriptor = st.session_state.generator_descriptors.get(element_id, {})
        form_data = generator_form_defaults(
            {**descriptor, **active_layer.node_form.get(element_id, {})}
        )
    else:
        descriptor = st.session_state.agent_descriptors.get(element_id, {})
        form_data = active_layer.node_form.get(
            element_id,
            _agent_form_defaults(descriptor),
        )
        if normalize_agent_type(form_data.get("agent_type")) is None:
            descriptor_agent_type = normalize_agent_type(
                descriptor.get("agent_type")
            )
            if descriptor_agent_type is not None:
                form_data = {**dict(form_data), "agent_type": descriptor_agent_type}

    contract_kind = _contract_editor_contract_kind(element_id)
    if contract_kind in {
        cbh.CONTRACT_KIND_AGENT,
        cbh.CONTRACT_KIND_CLUSTER_CHILDREN_AGENT,
    }:
        return _render_agent_prompt_editor(
            active_layer,
            element_id,
            form_data,
            active_section=active_section,
            save_cover=save_cover,
        )
    load_result = _load_contract_editor_state(element_id, form_data)
    draft = load_result["draft"]
    status = load_result["status"]
    buffered_draft = _get_contract_editor_buffered_draft(
        element_id,
        contract_kind,
        draft,
    )
    status_key = f"contract_editor_status_{element_id}"
    prev_status = st.session_state.get(status_key, "")
    saved_badge_slot = st.empty()
    contract_error_slot = st.empty()
    if status == "loaded" and prev_status != "invalid" and not (
        active_section is not None and _preview_design_has_unsaved_changes(element_id)
    ):
        _render_saved_contract_badge(saved_badge_slot)
    if prev_status == "invalid":
        render_issue(
            "error",
            "Generator contract is incomplete",
            _preview_design_validation_error(element_id)
            or "Complete each required contract section before saving.",
            target=contract_error_slot,
        )
    elif prev_status == "no_children":
        st.caption("This cluster has no child agents to update.")

    replace_mode = bool(st.session_state.get(_contract_editor_replace_mode_key(element_id), False))
    if status == "unsupported" and not replace_mode:
        render_issue(
            "warning",
            "Structured editing unavailable",
            "Replace the existing contract with the canonical format to edit it "
            "here. Replacing it will overwrite the current markdown.",
        )
        existing_contract = str(form_data.get("contract") or "").strip()
        if existing_contract:
            st.text_area(
                "Existing Markdown",
                value=existing_contract,
                disabled=True,
                height=240,
                key=f"contract_editor_existing_contract_{element_id}",
            )
        st.button(
            "Replace With Canonical Contract",
            key=f"contract_editor_replace_{element_id}",
            type="primary",
            on_click=_replace_contract_editor_buffer,
            args=(element_id, contract_kind, draft),
        )
        return "editing"
    if status == "migrated":
        render_issue(
            "warning",
            "Review imported contract",
            "Complete Message requirements and review each section before saving.",
        )
    if status != "unsupported":
        st.session_state[_contract_editor_replace_mode_key(element_id)] = False

    editor_status = _render_direct_contract_editor_body(
        active_layer,
        element_id,
        contract_kind,
        form_data,
        buffered_draft,
        status_key,
        active_section=active_section,
        validation_target=contract_error_slot if active_section is not None else None,
        save_cover=save_cover,
    )
    if editor_status == "saved":
        contract_error_slot.empty()
        _render_saved_contract_badge(saved_badge_slot)
    return editor_status


def _render_direct_contract_editor_body_legacy(
    active_layer,
    element_id: str,
    contract_kind: str,
    form_data: dict[str, Any],
    buffered_draft: dict[str, Any],
    status_key: str,
) -> str:
    st.caption(
        f"{cbh.TEMPLATE_LABEL_BY_KIND.get(contract_kind, 'Agent')} editor for {element_id}"
    )
    if contract_kind == cbh.CONTRACT_KIND_CLUSTER_CHILDREN_AGENT:
        st.caption(
            "Saving compiles one canonical agent contract and applies it to the "
            "current child agents."
        )

    with st.form(f"contract_editor_form_{element_id}", border=False):
        behaviour_domain_context = st.text_area(
            "Behaviour and Domain Context",
            value=buffered_draft.get("behaviour_domain_context", ""),
            key=_contract_editor_form_widget_key(
                element_id,
                "behaviour_domain_context",
            ),
            height=140,
            placeholder=(
                "Operate in the workplace-coordination domain. Treat verified "
                "incident reports as stronger evidence than rumours, state "
                "uncertainty instead of resolving it silently, and prioritise "
                "worker safety over throughput."
            ),
            help=(
                "Domain principles applied to every activation across all three "
                "LLM stages (Decision, Tool Planner, Tool Builder): evidence "
                "priorities, risk posture, stable domain vocabulary. This "
                "Generator's specific duties, triggers, and payload fields belong "
                "in the fields below."
            ),
        )
        role_operational_scope = st.text_area(
            "Role and Operational Scope",
            value=buffered_draft.get("role_operational_scope", ""),
            key=_contract_editor_form_widget_key(
                element_id,
                "role_operational_scope",
            ),
            height=120,
            placeholder=(
                "Monitor incident reports and inspection outcomes across the "
                "region and send targeted safety notices to the affected employers "
                "and employees. Never infer working conditions that no report or "
                "snapshot states."
            ),
            help=(
                "What this specific Generator is responsible for, which actors and "
                "situations are in scope, and explicit boundaries on what it must "
                "not infer or do. This field differentiates two Generators sharing "
                "the same domain."
            ),
        )
        tool_planning_policy = st.text_area(
            "Tool Planning Policy",
            value=buffered_draft.get("tool_planning_policy", ""),
            key=_contract_editor_form_widget_key(
                element_id,
                "tool_planning_policy",
            ),
            height=180,
            placeholder=(
                "Decide action_required only when a verified incident report in "
                "the ordered inbound batch crosses the severity threshold; "
                "otherwise decide no_action. When acting, plan one notice per "
                "affected employer visible in the network snapshot, skip receivers "
                "already notified this cycle, and give each planned task the "
                "concrete content the builder must preserve."
            ),
            help=(
                "Read first by the Decision stage (action_required vs no_action), "
                "then by the Tool Planner to build its sequenced tasks. Write "
                "triggers over visible inputs only (inbound records, snapshots, "
                "reachable receivers), receiver-selection, deduplication, and "
                "explicit no-action conditions. Payload fields belong in Content "
                "Requirements."
            ),
        )
        broadcast_policy = st.selectbox(
            "Broadcast Policy",
            options=list(cbh.GENERATOR_BROADCAST_POLICY_OPTIONS),
            index=list(cbh.GENERATOR_BROADCAST_POLICY_OPTIONS).index(
                buffered_draft.get(
                    "broadcast_policy",
                    cbh.GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY,
                )
            ),
            format_func=lambda value: cbh.GENERATOR_BROADCAST_POLICY_LABELS[value],
            key=_contract_editor_form_widget_key(
                element_id,
                "broadcast_policy",
            ),
            help=(
                "Advisory to the planning stages, not hard-enforced. 'Never "
                "broadcast' instructs receiver-specific tasks only; 'Allow ALL only "
                "for identical broadcasts' permits ALL when every connected receiver "
                "should get identical content — ALL expands to identical payloads at "
                "docking. Receivers must always be visible in the network snapshot."
            ),
        )
        content_requirements = st.text_area(
            "Content Requirements",
            value=buffered_draft.get("content_requirements", ""),
            key=_contract_editor_form_widget_key(
                element_id,
                "content_requirements",
            ),
            height=160,
            placeholder=(
                "Every notice must state: event type, affected site or group, "
                "severity, supporting evidence, remaining uncertainty, required "
                "action, and the decision-point or tick it refers to."
            ),
            help=(
                "Mandatory information and shape of every outbound payload: the "
                "Tool Planner bakes these into each planned task and the Tool "
                "Builder preserves them verbatim. Not enforced programmatically, "
                "and not the trigger for acting — that is the Tool Planning Policy."
            ),
        )
        save_submitted = st.form_submit_button(
            "Save Contract",
            type="primary",
            width="stretch",
        )

    if not save_submitted:
        return "editing"

    current_draft = {
        "narrative": str(buffered_draft.get("narrative", "") or ""),
        "behaviour_domain_context": str(behaviour_domain_context or ""),
        "role_operational_scope": str(role_operational_scope or ""),
        "tool_planning_policy": str(tool_planning_policy or ""),
        "broadcast_policy": str(broadcast_policy or ""),
        "content_requirements": str(content_requirements or ""),
    }
    normalized_draft = cbh.normalize_editor_draft(
        current_draft,
        contract_kind=contract_kind,
        narrative=current_draft.get("narrative", ""),
    )
    _set_contract_editor_buffer(
        element_id,
        contract_kind,
        normalized_draft,
    )
    required_text_fields = (
        "behaviour_domain_context",
        "role_operational_scope",
        "tool_planning_policy",
        "content_requirements",
    )
    if (
        any(not normalized_draft[field_name].strip() for field_name in required_text_fields)
        or normalized_draft["broadcast_policy"]
        not in cbh.GENERATOR_BROADCAST_POLICY_OPTIONS
    ):
        st.session_state[status_key] = "invalid"
        st.rerun()
        return "invalid"

    if contract_kind == cbh.CONTRACT_KIND_CLUSTER_CHILDREN_AGENT:
        contract_text = cbh.compile_contract_markdown(contract_kind, normalized_draft)
        next_form = dict(form_data)
        next_form["narrative"] = str(form_data.get("narrative", "") or "")
        next_form["contract"] = contract_text
        next_form[cbh.BUILDER_STATE_KEY] = dict(normalized_draft)
        updated_children = _apply_cluster_form_to_children(
            active_layer,
            element_id,
            next_form,
        )
        if not updated_children:
            st.session_state[status_key] = "no_children"
            return "no_children"
    else:
        _persist_direct_contract_editor_submission(
            active_layer,
            element_id,
            contract_kind,
            form_data,
            normalized_draft,
        )

    _set_contract_editor_buffer(
        element_id,
        contract_kind,
        normalized_draft,
    )
    st.session_state[_contract_editor_replace_mode_key(element_id)] = False
    st.session_state[status_key] = "saved"
    toast_success("Generator contract saved")
    return "saved"


def _render_direct_contract_editor_body(
    active_layer,
    element_id: str,
    contract_kind: str,
    form_data: dict[str, Any],
    buffered_draft: dict[str, Any],
    status_key: str,
    active_section: str | None = None,
    validation_target: Any = None,
    save_cover: Callable[[], None] | None = None,
) -> str:
    """Render the Generator cards, combining identity in the Preview design view."""
    if contract_kind != cbh.CONTRACT_KIND_GENERATOR:
        raise AgentPromptDesignError(
            "Agent prompt content must be saved through the Agent card editor"
        )
    combined_design = active_section == "generator_design"
    identity_draft = None
    next_generator_label: str | None = None
    if combined_design:
        st.markdown("**Generator design**")
        identity_draft = _identity_draft_for(element_id, "generator", form_data)
        identity_draft.setdefault(
            "label",
            _layer_node_display_label(active_layer, element_id),
        )
        if _preview_design_has_unsaved_changes(element_id):
            st.caption("Unsaved changes")
        st.markdown("**Identity**")
        label_key = _identity_widget_key(
            element_id, int(identity_draft.get("version", 0)), "label"
        )
        st.text_input(
            "Label",
            value=str(identity_draft.get("label") or ""),
            key=label_key,
            on_change=_update_identity_draft_widget,
            args=(element_id, "label", label_key),
            help=(
                "Saved element name shown above the marker on the canvas and "
                "in topology selectors. Blank keeps the current name; the "
                "element ID never changes."
            ),
        )
        _render_identity_narrative_field(element_id, "generator", identity_draft)
        next_generator_label = (
            str(identity_draft.get("label") or "").strip() or None
        )
    rendered = esc.render_generator_contract_cards(
        st.session_state,
        element_id,
        draft=buffered_draft,
        start_position=2,
        identity_active_key=_identity_active_key(element_id),
        active_section=active_section,
        preview_design=combined_design,
    )
    if not rendered["submitted"]:
        return "editing"

    try:
        normalized_draft = esc.generator_candidate_from_state(
            rendered["state"],
            narrative=str((identity_draft if combined_design else buffered_draft).get("narrative", "") or ""),
            generator_id=element_id,
        )
    except ValueError:
        # Keep the operator's draft (cards and buffer) available for correction.
        message = "Enter a whole number of 1 or greater for Maximum tool tasks per activation."
        rendered["state"]["validation_error"] = message
        st.session_state[status_key] = "invalid"
        if active_section is not None and validation_target is not None:
            render_issue(
                "error", "Generator contract is incomplete",
                message,
                target=validation_target,
            )
        else:
            st.error(message)
        return "invalid"
    _set_contract_editor_buffer(
        element_id,
        contract_kind,
        normalized_draft,
    )
    # Operating context is saved inside Role, so it is no longer required.
    required_text_fields = (
        "role_operational_scope",
        "tool_planning_policy",
        "content_requirements",
    )
    tracking = cbh.normalize_generator_tracking(
        normalized_draft.get("tracking")
    )
    missing = [esc.GENERATOR_FIELD_LABELS[name] for name in required_text_fields
               if not normalized_draft[name].strip()]
    if normalized_draft["broadcast_policy"] not in cbh.GENERATOR_BROADCAST_POLICY_OPTIONS:
        missing.append("Recipient policy")
    missing.extend(f"{channel.title()} tracking directive" for channel in ("trend", "snapshot")
                   if tracking[channel]["enabled"] and not tracking[channel]["directive"].strip())
    if missing:
        message = "Complete the required fields: " + ", ".join(missing) + "."
        rendered["state"]["validation_error"] = message
        st.session_state[status_key] = "invalid"
        if active_section is not None and validation_target is not None:
            render_issue(
                "error", "Generator contract is incomplete",
                message,
                target=validation_target,
            )
        else:
            st.error("Generator contract is incomplete. " + message)
        return "invalid"

    if save_cover is not None:
        save_cover()
    try:
        _persist_direct_contract_editor_submission(
            active_layer,
            element_id,
            contract_kind,
            form_data,
            normalized_draft,
            include_identity=combined_design,
            label=next_generator_label,
        )
    except Exception:
        if not combined_design:
            raise
        logger.exception("Generator design save failed for %s", element_id)
        st.error("Generator design could not be saved. Your edits are retained; try saving again.")
        return "editing"
    if combined_design:
        saved_form = {**form_data, "narrative": normalized_draft["narrative"]}
        _mark_identity_saved(element_id, "generator", saved_form)
        identity_draft.update(_identity_fingerprint_payload("generator", saved_form))
        identity_draft["source_fingerprint"] = _identity_fingerprint("generator", saved_form)
        identity_draft["label"] = str(next_generator_label or _layer_node_display_label(active_layer, element_id))
        identity_draft["dirty"] = False
        identity_draft["version"] = int(identity_draft.get("version", 0)) + 1
    _set_contract_editor_buffer(
        element_id,
        contract_kind,
        normalized_draft,
    )
    esc.mark_generator_saved(
        st.session_state,
        element_id,
        draft=normalized_draft,
    )
    if active_section is not None and not combined_design:
        esc.set_expanded_section(element_id, active_section, _identity_active_key(element_id))
    st.session_state[_contract_editor_replace_mode_key(element_id)] = False
    st.session_state[status_key] = "saved"
    _queue_element_setup_feedback("Generator design saved" if combined_design else "Generator contract saved")
    _finish_element_editor_commit(active_section)
    return "saved"


def _element_settings_view_key(element_id: str) -> str:
    return f"element_settings_view_{element_id}"


def _element_settings_view_choice_key(element_id: str) -> str:
    return f"element_settings_view_choice_{element_id}"


def _cluster_narrative_widget_key(element_id: str) -> str:
    """Scope an unsaved cluster narrative to one run and cluster."""
    return f"cluster_narrative_{_ensure_active_run_id()}_{element_id}"


def _sync_cluster_narrative_widget(
    element_id: str,
    source_narrative: Any,
) -> str:
    """Refresh an untouched narrative widget while preserving user edits."""
    widget_key = _cluster_narrative_widget_key(element_id)
    source_key = f"{widget_key}_source"
    normalized_source = str(source_narrative or "")
    previous_source = st.session_state.get(source_key)
    current_widget_value = st.session_state.get(widget_key)
    if widget_key not in st.session_state or previous_source is None or (
        previous_source != normalized_source
        and current_widget_value == previous_source
    ):
        st.session_state[widget_key] = normalized_source
    st.session_state[source_key] = normalized_source
    return widget_key


def _element_settings_view_labels(element_id: str) -> tuple[str, str]:
    """Return the (design, runtime) area labels for one element."""

    if is_cluster_id(element_id):
        return "Cluster design", "Cluster runtime"
    if _is_generator_identifier(element_id):
        return "Generator design", "Generator runtime"
    return "Agent design", "Agent runtime"


def _preview_element_settings_view(element_id: str) -> str:
    """Read the remembered per-element edit area without rendering a widget.

    The full-width Preview window navigates areas from its own section
    navigation, so it reads the same ``element_settings_view_`` keys the
    mounted selector owns instead of forking separate state.
    """

    current_view = str(
        st.session_state.get(
            _element_settings_view_key(element_id),
            st.session_state.get(
                _element_settings_view_choice_key(element_id),
                ELEMENT_SETTINGS_VIEW_SETTINGS,
            ),
        )
        or ELEMENT_SETTINGS_VIEW_SETTINGS
    )
    current_view = ELEMENT_SETTINGS_VIEW_LEGACY_VALUES.get(
        current_view,
        current_view,
    )
    if current_view not in ELEMENT_SETTINGS_VIEW_OPTIONS:
        return ELEMENT_SETTINGS_VIEW_SETTINGS
    return current_view


def _set_element_settings_view(element_id: str, view: str) -> None:
    """Remember one element's edit area (navigation, not a settings save)."""

    if view not in ELEMENT_SETTINGS_VIEW_OPTIONS:
        view = ELEMENT_SETTINGS_VIEW_SETTINGS
    st.session_state[_element_settings_view_key(element_id)] = view
    st.session_state[_element_settings_view_choice_key(element_id)] = view


def _render_element_settings_view_selector(element_id: str) -> str:
    view_key = _element_settings_view_key(element_id)
    choice_key = _element_settings_view_choice_key(element_id)
    current_view = str(
        st.session_state.get(
            view_key,
            st.session_state.get(
                choice_key,
                ELEMENT_SETTINGS_VIEW_SETTINGS,
            ),
        )
        or ELEMENT_SETTINGS_VIEW_SETTINGS
    )
    current_view = ELEMENT_SETTINGS_VIEW_LEGACY_VALUES.get(
        current_view,
        current_view,
    )
    if current_view not in ELEMENT_SETTINGS_VIEW_OPTIONS:
        st.session_state[view_key] = ELEMENT_SETTINGS_VIEW_SETTINGS
        current_view = ELEMENT_SETTINGS_VIEW_SETTINGS
    elif st.session_state.get(view_key) != current_view:
        st.session_state[view_key] = current_view
    design_label, runtime_label = _element_settings_view_labels(element_id)
    view_labels = {
        ELEMENT_SETTINGS_VIEW_CONTRACT: design_label,
        ELEMENT_SETTINGS_VIEW_SETTINGS: runtime_label,
    }
    selected_view = st.selectbox(
        "Edit area",
        options=list(ELEMENT_SETTINGS_VIEW_OPTIONS),
        index=list(ELEMENT_SETTINGS_VIEW_OPTIONS).index(current_view),
        key=view_key,
        format_func=lambda value: view_labels[value],
        help=(
            f"{design_label} contains authored data and instructions. Runtime "
            "contains execution controls and simulation-data access. This "
            "choice is remembered separately for each element."
        ),
    )
    st.session_state[choice_key] = selected_view
    return selected_view


def _node_ids_for_layer(layer_obj: Any) -> set[str]:
    return {
        str(getattr(node_object, "id", "") or "")
        for node_object in list(getattr(layer_obj, "nodes", []) or [])
        if str(getattr(node_object, "id", "") or "").strip()
    }


def _element_settings_option_value(layer_idx: int, element_id: str) -> tuple[int, str]:
    return int(layer_idx), str(element_id)


def _element_settings_node_type(element_id: str, node_data: dict[str, Any]) -> str:
    if is_cluster_id(element_id):
        return "Cluster"
    if _is_generator_identifier(element_id, node_data=node_data):
        return "Generator"
    return "Agent"


def _element_settings_node_label(node_object: Any, element_id: str) -> str:
    label = _layer_element_label(node_object).strip()
    return label or str(element_id)


def _layer_node_display_label(active_layer: Any, element_id: str) -> str:
    """Saved element name on one layer, with the ID as the fallback."""

    element_id = str(element_id)
    for node_object in list(getattr(active_layer, "nodes", []) or []):
        if str(getattr(node_object, "id", "") or "").strip() == element_id:
            return _element_settings_node_label(node_object, element_id)
    return element_id


def _is_element_settings_candidate(element_id: str, node_data: dict[str, Any]) -> bool:
    """Return whether a layer node is an editable cluster, agent or generator."""

    return bool(element_id) and (
        is_cluster_id(element_id)
        or _is_agent_identifier(element_id, node_data=node_data)
        or _is_generator_identifier(element_id, node_data=node_data)
    )


def _available_element_settings_options() -> list[dict[str, Any]]:
    options: list[dict[str, Any]] = []
    for layer_idx, layer_obj in enumerate(list(st.session_state.get("layer_", []) or [])):
        if _is_cross_layer_synthetic(layer_obj):
            continue
        layer_label = _layer_option_label(layer_obj, layer_idx)
        for node_object in list(getattr(layer_obj, "nodes", []) or []):
            element_id = str(getattr(node_object, "id", "") or "").strip()
            if not element_id:
                continue
            node_data = getattr(node_object, "data", {}) or {}
            if not _is_element_settings_candidate(element_id, node_data):
                continue
            element_type = _element_settings_node_type(element_id, node_data)
            element_label = _element_settings_node_label(node_object, element_id)
            options.append(
                {
                    "value": _element_settings_option_value(layer_idx, element_id),
                    "label": f"{layer_label} / {element_type} / {element_label}",
                    "layer_idx": layer_idx,
                    "element_id": element_id,
                }
            )
    return options


def _coerce_element_settings_option_value(value: Any) -> tuple[int, str] | None:
    if isinstance(value, tuple) and len(value) == 2:
        layer_idx, element_id = value
    elif isinstance(value, list) and len(value) == 2:
        layer_idx, element_id = value
    else:
        return None
    try:
        return int(layer_idx), str(element_id)
    except (TypeError, ValueError):
        return None


def _sync_element_settings_selection_from_picker(layer_idx: int, element_id: str) -> None:
    target = _resolve_element_settings_target(layer_idx, element_id)
    if target is None:
        return
    _sync_element_settings_selection_from_canvas(layer_idx, element_id)
    # Apply this before the topology toolbox sanitizes selection on the next rerun.
    st.session_state[PLOTLY_TOPOLOGY_PENDING_SELECTED_ELEMENT_KEY] = str(element_id)
    st.session_state.active_layer_idx = int(layer_idx)
    mount_layer_flow_state(target["active_layer"], selected_id=str(element_id))

    state = pte.hydrate_topology_editor_state(
        st.session_state.get(PLOTLY_TOPOLOGY_STATE_KEY)
    )
    if state is not None and str(element_id) in set(pte.node_by_id(state)):
        state.selected_element_id = str(element_id)
        try:
            state.active_layer_id = int(getattr(target["active_layer"], "layer_id", 0) or 0)
            state.visible_layer_ids.add(int(state.active_layer_id))
        except (TypeError, ValueError):
            pass
        st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = state


def _on_element_settings_picker_change() -> None:
    picked_pair = _coerce_element_settings_option_value(
        st.session_state.get("element_settings_element_picker")
    )
    if picked_pair is None:
        return
    _sync_element_settings_selection_from_picker(
        int(picked_pair[0]),
        str(picked_pair[1]),
    )
    st.session_state["element_settings_last_synced_option"] = picked_pair


def _render_element_settings_element_picker() -> dict[str, Any] | None:
    options = _available_element_settings_options()
    if not options:
        return None

    option_values = [option["value"] for option in options]
    option_by_value = {option["value"]: option for option in options}
    label_by_value = {
        option["value"]: option["label"]
        for option in options
    }
    pending_marker = object()
    pending_value = st.session_state.pop(
        ELEMENT_SETTINGS_PENDING_PICKER_SYNC_KEY,
        pending_marker,
    )
    if pending_value is not pending_marker:
        pending_pair = _coerce_element_settings_option_value(pending_value)
        if pending_pair in option_by_value:
            st.session_state["element_settings_element_picker"] = pending_pair
            st.session_state["element_settings_last_synced_option"] = (
                pending_pair
            )
        else:
            st.session_state.pop("element_settings_element_picker", None)
            st.session_state.pop(
                "element_settings_last_synced_option",
                None,
            )
    canonical_pair = _coerce_element_settings_option_value(
        (
            st.session_state.get("element_settings_selected_layer_idx"),
            st.session_state.get("element_settings_selected_element_id"),
        )
    )
    picker_pair = _coerce_element_settings_option_value(
        st.session_state.get("element_settings_element_picker")
    )
    last_synced_pair = _coerce_element_settings_option_value(
        st.session_state.get("element_settings_last_synced_option")
    )

    if picker_pair in option_by_value and picker_pair != last_synced_pair:
        selected_pair = picker_pair
    elif canonical_pair in option_by_value:
        selected_pair = canonical_pair
    elif picker_pair in option_by_value:
        selected_pair = picker_pair
    else:
        selected_pair = option_values[0]

    if selected_pair != canonical_pair:
        _sync_element_settings_selection_from_picker(
            int(selected_pair[0]),
            str(selected_pair[1]),
        )

    st.session_state["element_settings_last_synced_option"] = selected_pair
    if picker_pair != selected_pair:
        st.session_state["element_settings_element_picker"] = selected_pair
    picked_pair = st.selectbox(
        "Element",
        options=option_values,
        index=option_values.index(selected_pair),
        format_func=lambda value: label_by_value.get(value, str(value)),
        key="element_settings_element_picker",
        on_change=_on_element_settings_picker_change,
        help=(
            "Choose the Agent, Generator, or Cluster to configure. This selection "
            "stays synchronized with the topology selection and is preserved when "
            "a form save reruns the app."
        ),
    )
    picked_pair = _coerce_element_settings_option_value(picked_pair) or selected_pair
    if picked_pair != selected_pair:
        _sync_element_settings_selection_from_picker(
            int(picked_pair[0]),
            str(picked_pair[1]),
        )
        st.session_state["element_settings_last_synced_option"] = picked_pair
    return option_by_value.get(picked_pair)


def _resolve_element_settings_target(
    selected_layer_idx: int | None,
    selected_node_id: str | None,
) -> dict[str, Any] | None:
    if selected_layer_idx is None or selected_node_id is None:
        return None
    try:
        layer_idx_value = int(selected_layer_idx)
    except (TypeError, ValueError):
        return None
    if not 0 <= layer_idx_value < len(st.session_state.layer_):
        return None

    element_id = str(selected_node_id)
    active_layer = st.session_state.layer_[layer_idx_value]
    if element_id not in _node_ids_for_layer(active_layer):
        return None

    element_type = "Agent"
    if _is_generator_identifier(element_id):
        element_type = "Generator"
    elif element_id.startswith("cluster-"):
        element_type = "Cluster"

    return {
        "layer_idx": layer_idx_value,
        "active_layer": active_layer,
        "element_id": element_id,
        "element_type": element_type,
    }


def _sync_element_settings_selection_from_canvas(
    selected_layer_idx: int | None,
    selected_node_id: str | None,
) -> None:
    target = _resolve_element_settings_target(selected_layer_idx, selected_node_id)
    if target is None:
        return
    element_id = str(target["element_id"])
    st.session_state.element_settings_selected_layer_idx = int(target["layer_idx"])
    st.session_state.element_settings_selected_element_id = element_id
    # A new explicit target supersedes earlier queued picker synchronization.
    st.session_state.pop(PLOTLY_TOPOLOGY_PENDING_SELECTED_ELEMENT_KEY, None)
    st.session_state[ELEMENT_SETTINGS_PENDING_PICKER_SYNC_KEY] = (
        int(target["layer_idx"]), element_id
    )
    state = st.session_state.get(PLOTLY_TOPOLOGY_STATE_KEY)
    if isinstance(state, pte.TopologyEditorState) and element_id in pte.node_by_id(state):
        state.selected_element_id = element_id
    active_editor_id = st.session_state.get("contract_editor_active_element_id")
    if active_editor_id and str(active_editor_id) != element_id:
        st.session_state.contract_editor_active_element_id = None


def _clear_stale_element_settings_selection() -> None:
    selected_layer_idx = st.session_state.get("element_settings_selected_layer_idx")
    selected_element_id = st.session_state.get("element_settings_selected_element_id")
    if selected_layer_idx is None or selected_element_id is None:
        return
    if _resolve_element_settings_target(selected_layer_idx, selected_element_id) is None:
        st.session_state.element_settings_selected_layer_idx = None
        st.session_state.element_settings_selected_element_id = None
        if st.session_state.get("contract_editor_active_element_id") == selected_element_id:
            st.session_state.contract_editor_active_element_id = None





def cleanup_runtime_objects(active_layer):
    """Remove descriptor/form entries for nodes that no longer exist.

    Args:
        active_layer: Active ``layer_container`` whose form cache is pruned.

    Returns:
        None.

    Side Effects:
        Mutates agent/generator descriptor stores, ``active_layer.node_form``,
        and ``element_import_context``.
    """
    alive_node_identifiers_from_all_layers: set[str] = set()
    for layer_container_instance in st.session_state.layer_:
        for node_object in layer_container_instance.nodes:
            alive_node_identifiers_from_all_layers.add(str(getattr(node_object, "id", "")))

    for agent_identifier in list(st.session_state.agent_descriptors.keys()):
        if agent_identifier not in alive_node_identifiers_from_all_layers:
            st.session_state.agent_descriptors.pop(agent_identifier, None)

    for generator_identifier in list(st.session_state.generator_descriptors.keys()):
        if generator_identifier not in alive_node_identifiers_from_all_layers:
            st.session_state.generator_descriptors.pop(generator_identifier, None)

    for import_id in list(st.session_state.element_import_context.keys()):
        if import_id not in alive_node_identifiers_from_all_layers:
            st.session_state.element_import_context.pop(import_id, None)

    esc.clear_orphaned_card_state(
        st.session_state,
        alive_node_identifiers_from_all_layers,
    )

    receipts = st.session_state.get(ELEMENT_SETTINGS_SAVE_RECEIPTS_KEY)
    if isinstance(receipts, dict):
        for element_id in list(receipts):
            if element_id not in alive_node_identifiers_from_all_layers:
                receipts.pop(element_id, None)

    identity_receipts = st.session_state.get(ELEMENT_IDENTITY_SAVE_RECEIPTS_KEY)
    if isinstance(identity_receipts, dict):
        for element_id in list(identity_receipts):
            if element_id not in alive_node_identifiers_from_all_layers:
                identity_receipts.pop(element_id, None)

    identity_drafts = st.session_state.get(ELEMENT_IDENTITY_DRAFTS_KEY)
    if isinstance(identity_drafts, dict):
        for element_id in list(identity_drafts):
            if element_id not in alive_node_identifiers_from_all_layers:
                identity_drafts.pop(element_id, None)

    import_receipts = st.session_state.get(CLUSTER_PROFILE_IMPORT_RECEIPTS_KEY)
    if isinstance(import_receipts, dict):
        for cluster_id in list(import_receipts):
            if cluster_id not in alive_node_identifiers_from_all_layers:
                import_receipts.pop(cluster_id, None)

    import_events = st.session_state.get(CLUSTER_PROFILE_IMPORT_EVENTS_KEY)
    if isinstance(import_events, dict):
        for event_id, event in list(import_events.items()):
            if (
                str(event.get("cluster_id", ""))
                not in alive_node_identifiers_from_all_layers
            ):
                import_events.pop(event_id, None)

    for node_identifier in list(active_layer.node_form.keys()):
        if node_identifier not in alive_node_identifiers_from_all_layers:
            active_layer.node_form.pop(node_identifier, None)

    active_editor_id = st.session_state.get("contract_editor_active_element_id")
    if active_editor_id and str(active_editor_id) not in alive_node_identifiers_from_all_layers:
        st.session_state.contract_editor_active_element_id = None
    _clear_stale_element_settings_selection()

    # Clean up orphaned contract editor buffer/status keys for deleted elements.
    _buffer_prefix = "contract_editor_buffer_"
    _buffer_version_prefix = "contract_editor_buffer_version_"
    _replace_mode_prefix = "contract_editor_replace_mode_"
    _status_prefix = "contract_editor_status_"
    for key in list(st.session_state.keys()):
        if key.startswith(_buffer_version_prefix):
            element_id = key[len(_buffer_version_prefix):]
        elif key.startswith(_buffer_prefix):
            element_id = key[len(_buffer_prefix):]
        elif key.startswith(_replace_mode_prefix):
            element_id = key[len(_replace_mode_prefix):]
        elif key.startswith(_status_prefix):
            element_id = key[len(_status_prefix):]
        else:
            continue
        if element_id not in alive_node_identifiers_from_all_layers:
            del st.session_state[key]

    for key in list(st.session_state.keys()):
        if key.startswith("element_settings_view_choice_"):
            element_id = key[len("element_settings_view_choice_"):]
        elif key.startswith("element_settings_view_"):
            element_id = key[len("element_settings_view_"):]
        else:
            continue
        if element_id not in alive_node_identifiers_from_all_layers:
            st.session_state.pop(key, None)


def set_topology_editable(nodes, edges, editable: bool):
    """Apply editable/deletable flags across node and edge collections.

    Args:
        nodes: Node collection from either layer state or flow state.
        edges: Edge collection from either layer state or flow state.
        editable: Whether topology editing controls should be enabled.

    Returns:
        None.
    """
    for node in nodes:
        if hasattr(node, "draggable"):
            node.draggable = editable
        if hasattr(node, "connectable"):
            node.connectable = editable
        if hasattr(node, "resizing"):
            node.resizing = editable
        if hasattr(node, "deletable"):
            node.deletable = editable

    for edge in edges:
        if hasattr(edge, "deletable"):
            edge.deletable = editable


def _clone_flow_node(node: StreamlitFlowNode) -> StreamlitFlowNode:
    """Return a detached copy of one flow node."""
    return StreamlitFlowNode.from_dict(node.asdict())


def _clone_flow_edge(edge: StreamlitFlowEdge) -> StreamlitFlowEdge:
    """Return a detached copy of one flow edge."""
    return StreamlitFlowEdge.from_dict(edge.asdict())


def _clone_flow_nodes(nodes: list[StreamlitFlowNode]) -> list[StreamlitFlowNode]:
    return [_clone_flow_node(node) for node in nodes]


def _clone_flow_edges(edges: list[StreamlitFlowEdge]) -> list[StreamlitFlowEdge]:
    return [_clone_flow_edge(edge) for edge in edges]


def _clone_flow_state(flow_state: StreamlitFlowState | None) -> StreamlitFlowState:
    """Return a detached copy of one flow-state snapshot."""
    source_state = flow_state or StreamlitFlowState(nodes=[], edges=[])
    cloned_nodes = _clone_flow_nodes(list(getattr(source_state, "nodes", []) or []))
    cloned_edges = _clone_flow_edges(list(getattr(source_state, "edges", []) or []))
    timestamp = int(getattr(source_state, "timestamp", 0) or 0)
    if timestamp <= 0:
        timestamp = int(datetime.now().timestamp() * 1000)
    return StreamlitFlowState(
        nodes=cloned_nodes,
        edges=cloned_edges,
        selected_id=_normalize_selected_id(
            getattr(source_state, "selected_id", None),
            cloned_nodes,
            cloned_edges,
        ),
        timestamp=timestamp,
    )


def _coerce_flow_timestamp(previous_state: Any | None) -> int:
    previous_timestamp = 0
    if previous_state is not None:
        previous_timestamp = int(getattr(previous_state, "timestamp", 0) or 0)
    now_ms = int(datetime.now().timestamp() * 1000)
    return max(now_ms, previous_timestamp + 1)


def _normalize_selected_id(
    selected_id: str | None,
    nodes: list[StreamlitFlowNode],
    edges: list[StreamlitFlowEdge],
) -> str | None:
    candidate = str(selected_id or "").strip()
    if not candidate:
        return None
    live_ids = {str(getattr(node, "id", "")) for node in nodes}
    live_ids.update(str(getattr(edge, "id", "")) for edge in edges)
    return candidate if candidate in live_ids else None


_KEEP_FLOW_SELECTION = object()


def replace_flow_state(
    *,
    layer_obj: layer_container | None = None,
    nodes: list[StreamlitFlowNode] | None = None,
    edges: list[StreamlitFlowEdge] | None = None,
    selected_id: str | None | object = None,
) -> StreamlitFlowState:
    """Replace ``st.session_state.flow_state`` with a detached, monotonic copy."""
    if layer_obj is not None:
        source_nodes = list(getattr(layer_obj, "nodes", []))
        source_edges = list(getattr(layer_obj, "edges", []))
    else:
        source_nodes = list(nodes or [])
        source_edges = list(edges or [])

    cloned_nodes = _clone_flow_nodes(source_nodes)
    cloned_edges = _clone_flow_edges(source_edges)
    previous_state = st.session_state.get("flow_state")
    if selected_id is _KEEP_FLOW_SELECTION:
        selected_candidate = getattr(previous_state, "selected_id", None)
    else:
        selected_candidate = selected_id

    st.session_state.flow_state = StreamlitFlowState(
        nodes=cloned_nodes,
        edges=cloned_edges,
        selected_id=_normalize_selected_id(
            selected_candidate,
            cloned_nodes,
            cloned_edges,
        ),
        timestamp=_coerce_flow_timestamp(previous_state),
    )
    return st.session_state.flow_state


def mount_layer_flow_state(
    layer_obj: layer_container,
    *,
    selected_id: str | None | object = None,
) -> StreamlitFlowState:
    """Mount one canonical layer snapshot and update synthetic-layer guard state."""
    flow_state = replace_flow_state(layer_obj=layer_obj, selected_id=selected_id)
    if _is_cross_layer_synthetic(layer_obj):
        _set_cross_layer_mount_guard(layer_obj)
        st.session_state.layer_mount_guard = None
    else:
        _clear_cross_layer_mount_guard()
        st.session_state.layer_mount_guard = {
            "expected_node_ids": frozenset(
                str(getattr(n, "id", ""))
                for n in getattr(layer_obj, "nodes", [])
            ),
            "pending": True,
        }
    return flow_state


def _canvas_height_for_layer(layer_obj: layer_container | None) -> int:
    """Return the render height for the active canvas layer."""
    if layer_obj is None or not _is_cross_layer_synthetic(layer_obj):
        return 600

    bottom_count = 0
    top_count = 0
    for node in getattr(layer_obj, "nodes", []):
        node_data = getattr(node, "data", {}) or {}
        role = str(node_data.get("inter_layer_role", "")).strip().lower()
        if role == "bottom":
            bottom_count += 1
        elif role == "top":
            top_count += 1

    return clh.cross_layer_canvas_height(max(bottom_count, top_count))


def _apply_canvas_edit_policy(
    nodes: list[StreamlitFlowNode],
    edges: list[StreamlitFlowEdge],
    *,
    is_cross_layer: bool,
    editable: bool,
) -> None:
    """Apply the current canvas edit policy to detached render copies."""
    if not is_cross_layer:
        set_topology_editable(nodes, edges, editable=editable)
        return

    for node in nodes:
        if hasattr(node, "draggable"):
            node.draggable = editable
        if hasattr(node, "connectable"):
            node.connectable = editable
        if hasattr(node, "deletable"):
            node.deletable = False
        if hasattr(node, "resizing"):
            node.resizing = False

    for edge in edges:
        if hasattr(edge, "deletable"):
            edge.deletable = editable


def _build_canvas_flow_state(
    layer_obj: layer_container | None,
    *,
    base_state: StreamlitFlowState | None,
    topology_locked: bool,
) -> StreamlitFlowState:
    """Build a detached canvas snapshot from canonical layer state."""
    if layer_obj is None:
        current_state = base_state or st.session_state.get("flow_state")
        cloned_nodes = _clone_flow_nodes(list(getattr(current_state, "nodes", []) or []))
        cloned_edges = _clone_flow_edges(list(getattr(current_state, "edges", []) or []))
        selected_id = _normalize_selected_id(
            getattr(current_state, "selected_id", None),
            cloned_nodes,
            cloned_edges,
        )
        timestamp = int(getattr(current_state, "timestamp", 0) or 0)
        if timestamp <= 0:
            timestamp = int(datetime.now().timestamp() * 1000)
        return StreamlitFlowState(
            nodes=cloned_nodes,
            edges=cloned_edges,
            selected_id=selected_id,
            timestamp=timestamp,
        )

    cloned_nodes = _clone_flow_nodes(list(getattr(layer_obj, "nodes", [])))
    cloned_edges = _clone_flow_edges(list(getattr(layer_obj, "edges", [])))
    _apply_canvas_edit_policy(
        cloned_nodes,
        cloned_edges,
        is_cross_layer=_is_cross_layer_synthetic(layer_obj),
        editable=not topology_locked,
    )

    timestamp = int(getattr(base_state, "timestamp", 0) or 0)
    if timestamp <= 0:
        timestamp = int(datetime.now().timestamp() * 1000)

    return StreamlitFlowState(
        nodes=cloned_nodes,
        edges=cloned_edges,
        selected_id=_normalize_selected_id(
            getattr(base_state, "selected_id", None),
            cloned_nodes,
            cloned_edges,
        ),
        timestamp=timestamp,
    )


def _build_cross_layer_node(
    *,
    element_id: str,
    x: float,
    y: float,
    display_label: str,
    base_label: str,
    origin_layer_key: str,
    role: str,
) -> StreamlitFlowNode:
    """Create one canonical cross-layer participant node."""
    return StreamlitFlowNode(
        id=element_id,
        hidden=False,
        pos=(x, y),
        data={
            "label": display_label,
            "base_label": base_label,
            "origin_layer_key": origin_layer_key,
            "inter_layer_role": role,
        },
        selected=False,
        dragging=False,
        draggable=True,
        selectable=True,
        connectable=True,
        resizing=False,
        deletable=False,
    )


def _build_cross_layer_edge(
    *,
    source_id: str,
    target_id: str,
) -> StreamlitFlowEdge:
    """Create one canonical cross-layer edge."""
    return StreamlitFlowEdge(
        id=f"edge-{uuid4().hex[:8]}",
        source=source_id,
        target=target_id,
        animated=True,
        deletable=True,
    )


def _layer_source_rank_by_element_id(layer_obj: layer_container) -> dict[str, int]:
    """Rank one source layer's live elements by current canvas position."""
    ordered = sorted(
        [
            (
                _get_node_xy(node)[1],
                _get_node_xy(node)[0],
                str(getattr(node, "id", "")).strip(),
            )
            for node in getattr(layer_obj, "nodes", [])
            if str(getattr(node, "id", "")).strip()
        ],
        key=lambda item: (float(item[0]), float(item[1]), item[2]),
    )
    return {
        element_id: idx
        for idx, (_, _, element_id) in enumerate(ordered)
    }


def _cluster_membership_for_layers(
    layers: list[layer_container],
) -> dict[str, set[str]]:
    """Return cluster memberships keyed by cluster id for source layers."""
    membership_by_cluster_id: dict[str, set[str]] = {}
    for layer_obj in layers:
        for cluster_id, child_ids in resolve_cluster_membership(layer_obj).items():
            membership_by_cluster_id[str(cluster_id)] = {
                str(child_id)
                for child_id in child_ids
                if str(child_id).strip()
            }
    return membership_by_cluster_id


def _source_rank_by_element_id_for_layer_keys(
    all_layers: list[layer_container],
    *,
    bottom_layer_key: str,
    top_layer_key: str,
) -> dict[str, int]:
    """Build a source-rank map for the two isolated layers behind a cross-layer."""
    rank_by_element_id: dict[str, int] = {}
    for layer_key in (str(bottom_layer_key).strip(), str(top_layer_key).strip()):
        source_layer = next(
            (
                layer
                for layer in all_layers
                if str(getattr(layer, "layer_key", "")).strip() == layer_key
            ),
            None,
        )
        if source_layer is None:
            continue
        rank_by_element_id.update(_layer_source_rank_by_element_id(source_layer))
    return rank_by_element_id


def _build_synthetic_cross_layer_layer(
    *,
    layer_id: int,
    synthetic_layer_key: str,
    bottom_layer_key: str,
    top_layer_key: str,
    participants: list[dict[str, Any]],
    edge_defs: list[dict[str, Any]],
    label_by_element_id: dict[str, str],
    source_rank_by_element_id: dict[str, int] | None,
    layer_label: str,
    source_system: str,
    cross_layer_origin: str,
    cluster_membership_by_id: dict[str, set[str]] | None = None,
    order_id: str = "",
) -> layer_container:
    """Build one canonical synthetic cross-layer container."""
    node_specs, role_by_element_id = clh.build_cross_layer_node_specs(
        participants,
        label_by_element_id=label_by_element_id,
        bottom_layer_key=bottom_layer_key,
        top_layer_key=top_layer_key,
        source_rank_by_element_id=source_rank_by_element_id,
    )
    clh.validate_cross_layer_edges(
        edge_defs,
        role_by_element_id=role_by_element_id,
    )

    new_layer = layer_container(
        layer_id=layer_id,
        layer_kind="cross_layer_synthetic",
        layer_key=synthetic_layer_key,
        layer_label=layer_label,
        layer_meta={
            "synthetic_layer_key": synthetic_layer_key,
            "bottom_layer_key": bottom_layer_key,
            "top_layer_key": top_layer_key,
            "order_id": order_id,
            "source_system": source_system,
            "cross_layer_origin": str(cross_layer_origin or "source_derived"),
            "cross_layer_sync_policy": "explicit",
        },
    )

    for node_spec in node_specs:
        eid = node_spec["element_id"]
        desc = st.session_state.agent_descriptors.get(
            eid,
            st.session_state.generator_descriptors.get(eid, {}),
        )
        new_layer.nodes.append(
            _build_cross_layer_node(
                element_id=eid,
                x=node_spec["x"],
                y=node_spec["y"],
                display_label=node_spec["display_label"],
                base_label=node_spec["base_label"],
                origin_layer_key=node_spec["origin_layer_key"],
                role=node_spec["role"],
            )
        )

        if eid in st.session_state.element_import_context:
            st.session_state.element_import_context[eid]["inter_layer_role"] = node_spec["role"]
        else:
            st.session_state.element_import_context[eid] = {
                "profile": "",
                "source_layer_key": node_spec["origin_layer_key"],
                "agent_type": desc.get("agent_type", "agent"),
                "movement_module": "",
                "inter_layer_role": node_spec["role"],
                "source_system": source_system,
            }

    edge_identity_keys = {"source_element_id", "target_element_id"}
    for edge_def in edge_defs:
        source_id = str(edge_def.get("source_element_id", "")).strip()
        target_id = str(edge_def.get("target_element_id", "")).strip()
        new_layer.edges.append(
            _build_cross_layer_edge(
                source_id=source_id,
                target_id=target_id,
            )
        )

        edge_extras = {
            key: value
            for key, value in edge_def.items()
            if key not in edge_identity_keys
        }
        if edge_extras:
            edge_key = f"{source_id}->{target_id}"
            new_layer.edge_metadata[edge_key] = edge_extras

    live_node_ids = {
        str(getattr(node, "id", "") or "")
        for node in list(getattr(new_layer, "nodes", []) or [])
    }
    for cluster_id, child_ids in dict(cluster_membership_by_id or {}).items():
        cluster_key = str(cluster_id)
        if cluster_key not in live_node_ids:
            continue
        live_child_ids = {
            str(child_id)
            for child_id in child_ids
            if str(child_id) in live_node_ids
        }
        if live_child_ids:
            new_layer.cluster_membership[cluster_key] = live_child_ids

    return new_layer



def build_agent_cluster(
    cluster_index: int,
    center_x: float,
    center_y: float,
    agent_count: int = 19,
    radius: float = 220,
):
    """Generate one cluster hub with circularly distributed child agents.

    Args:
        cluster_index: One-based cluster sequence for readable IDs/labels.
        center_x: Hub X coordinate.
        center_y: Hub Y coordinate.
        agent_count: Number of child agents to generate.
        radius: Distance of child agents from the hub center.

    Returns:
        Tuple ``(nodes, edges)`` representing the cluster subgraph.

    Side Effects:
        Initializes missing entries in ``st.session_state.agent_descriptors``
        for all newly created child agents.
    """
    cluster_token = uuid4().hex[:8]
    cluster_id = f"cluster-{cluster_index}-{cluster_token}"

    nodes = [
        StreamlitFlowNode(
            id=cluster_id,
            hidden=False,
            pos=(center_x, center_y),
            data={"label": f"Cluster {cluster_index}"},
            selected=False,
            dragging=False,
            draggable=True,
            selectable=True,
            connectable=True,
            resizing=True,
            deletable=True,
        )
    ]
    edges = []

    for i in range(agent_count):
        theta = (2 * math.pi * i) / agent_count
        x = center_x + radius * math.cos(theta)
        y = center_y + radius * math.sin(theta)
        agent_id = f"agent-{cluster_index}-{uuid4().hex[:8]}"

        nodes.append(
            StreamlitFlowNode(
                id=agent_id,
                hidden=False,
                pos=(x, y),
                data={
                    "label": "Agent",
                    "cluster_parent_id": cluster_id,
                },
                selected=False,
                dragging=False,
                draggable=True,
                selectable=True,
                connectable=True,
                resizing=True,
                deletable=True,
            )
        )
        edges.append(
            StreamlitFlowEdge(
                id=f"edge-{uuid4().hex[:8]}",
                source=cluster_id,
                target=agent_id,
                animated=True,
                deletable=True,
            )
        )

    # Ensure each generated agent has a descriptor before user form edits.
    for node in nodes:
        node_id = str(node.id)
        if node_id.startswith("agent-") and node_id not in st.session_state.agent_descriptors:
            st.session_state.agent_descriptors[node_id] = {
                "id": node_id,
                "type": "agent",
                "narrative": "",
                "element_active": True,
                "memory_summarize": True,
                "memory_token_limit": AGENT_MEMORY_TOKEN_LIMIT_DEFAULT,
                "pathway_retention_limit": 60,
                "decomposition_query_limit": None,
                "profile": "",
                "pathways": None,
                "push_inactive_snapshots": DEFAULT_PUSH_INACTIVE_SNAPSHOTS,
                "abm_snapshot_access": "personal",
            }

    return nodes, edges


def _next_imported_cluster_id(
    layer_obj: layer_container,
    *,
    layer_key: str,
    reserved_ids: set[str] | None = None,
) -> str:
    """Return a deterministic imported-cluster ID unique within one layer."""
    normalized_layer_key = str(layer_key or f"layer_{layer_obj.layer_id}").strip()
    base_id = f"cluster-import__{normalized_layer_key}"
    used_ids = {
        str(getattr(node, "id", "")).strip()
        for node in getattr(layer_obj, "nodes", [])
        if str(getattr(node, "id", "")).strip()
    }
    used_ids.update(str(identifier).strip() for identifier in (reserved_ids or set()))
    if base_id not in used_ids:
        return base_id

    suffix = 2
    while f"{base_id}__{suffix}" in used_ids:
        suffix += 1
    return f"{base_id}__{suffix}"


def _build_imported_agent_cluster(
    layer_obj: layer_container,
    imported_agent_nodes: list[StreamlitFlowNode],
    *,
    layer_key: str,
    layer_label: str,
    hub_position: tuple[float, float] | None = None,
    reserved_ids: set[str] | None = None,
) -> tuple[list[StreamlitFlowNode], list[StreamlitFlowEdge]]:
    """Create one expanded cluster hub for a batch of imported agent nodes."""
    if not imported_agent_nodes:
        return [], []

    cluster_id = _next_imported_cluster_id(
        layer_obj,
        layer_key=layer_key,
        reserved_ids=reserved_ids,
    )
    cluster_label_source = str(layer_key or layer_label or f"layer_{layer_obj.layer_id}").strip()
    x_positions = []
    y_positions = []
    for node in imported_agent_nodes:
        node_x, node_y = _get_node_xy(node)
        x_positions.append(node_x)
        y_positions.append(node_y)
        node_data = dict(getattr(node, "data", {}) or {})
        node_data["cluster_parent_id"] = cluster_id
        node.data = node_data

    if hub_position is None:
        hub_x = sum(x_positions) / float(len(x_positions))
        hub_y = sum(y_positions) / float(len(y_positions))
    else:
        hub_x = float(hub_position[0])
        hub_y = float(hub_position[1])
    cluster_node = StreamlitFlowNode(
        id=cluster_id,
        hidden=False,
        pos=(hub_x, hub_y),
        data={
            "label": f"Imported Cluster · {cluster_label_source}",
            "source_layer_key": str(layer_key or "").strip(),
            "imported_cluster": True,
        },
        selected=False,
        dragging=False,
        draggable=True,
        selectable=True,
        connectable=True,
        resizing=True,
        deletable=True,
    )

    cluster_edges: list[StreamlitFlowEdge] = []
    for node in imported_agent_nodes:
        cluster_edges.append(
            StreamlitFlowEdge(
                id=f"edge-{uuid4().hex[:8]}",
                source=cluster_id,
                target=str(getattr(node, "id", "")).strip(),
                animated=True,
                deletable=True,
            )
        )
    return [cluster_node], cluster_edges


def _validate_uploaded_standalone_nodes(
    standalone_nodes: Any,
    *,
    label: str = "standalone_nodes",
) -> None:
    if not isinstance(standalone_nodes, list):
        raise ValueError(f"'{label}' must be an array.")
    valid_element_types = {"agent", "generator"}
    for index, raw_node in enumerate(standalone_nodes):
        item_label = f"{label}[{index}]"
        if not isinstance(raw_node, dict):
            raise ValueError(f"{item_label} must be an object.")
        element_type = str(raw_node.get("element_type", "")).lower()
        if element_type not in valid_element_types:
            raise ValueError(
                f"{item_label}.element_type must be 'agent' or 'generator', "
                f"got '{element_type}'."
            )
        if not str(raw_node.get("element_id", "")).strip():
            raise ValueError(f"{item_label} missing required 'element_id'.")
        if element_type == "generator":
            validate_generator_task_limit(
                raw_node.get("max_tool_tasks", DEFAULT_GENERATOR_MAX_TOOL_TASKS),
                generator_id=raw_node["element_id"],
            )
            builder_state = raw_node.get(cbh.BUILDER_STATE_KEY)
            if isinstance(builder_state, dict) and "max_tool_tasks" in builder_state:
                validate_generator_task_limit(
                    builder_state["max_tool_tasks"], generator_id=raw_node["element_id"]
                )
            continue
        profile_aliases = {
            "profile_var_value",
            "profile_var_values",
            "profile_var_value_json",
        }
        present_aliases = sorted(profile_aliases & set(raw_node))
        if present_aliases:
            raise ValueError(
                f"{item_label} uses unsupported profile aliases: "
                + ", ".join(present_aliases)
                + "; use 'profile'."
            )
        if "profile" not in raw_node:
            raise ValueError(f"{item_label} Agent must define 'profile'.")
        if normalize_agent_type(raw_node.get("agent_type")) is None:
            raise ValueError(
                f"{item_label} Agent must define a non-empty 'agent_type'."
            )
        validate_agent_profile(raw_node.get("profile"))
        normalize_agent_pathways(raw_node.get("pathways"))


def resolve_uploaded_network_json(
    uploaded_json: dict,
    active_layer_ref: layer_container,
) -> tuple[list, list]:
    """Convert uploaded network JSON into Streamlit Flow nodes and edges.

    Args:
        uploaded_json: Parsed JSON object from the uploaded file.
        active_layer_ref: Active layer receiving the imported nodes/edges.

    Returns:
        Tuple ``(all_new_nodes, all_new_edges)`` ready to append to the layer.

    Raises:
        ValueError: If required sections are missing, malformed, or reference
            unknown objects in edge declarations.

    Side Effects:
        Populates ``st.session_state.agent_descriptors`` and
        ``st.session_state.generator_descriptors`` for imported nodes.

    Notes:
        Import phases:
        1. Validate top-level schema.
        2. Compute cluster index offset from existing canvas state.
        3. Materialize cluster hubs and child agents.
        4. Materialize standalone nodes.
        5. Resolve declarative edge references through a ref-to-ID map.
    """

    if _is_cross_layer_synthetic(active_layer_ref):
        raise ValueError(
            "Select a within-layer canvas layer before importing isolated-layer JSON."
        )

    meta = uploaded_json.get("meta", {})
    if not isinstance(meta, dict) or meta.get("kind") != "isolated_layer_network":
        raise ValueError("Expected meta.kind 'isolated_layer_network'.")

    network = uploaded_json.get("network")
    if not isinstance(network, dict):
        raise ValueError("JSON must contain a top-level 'network' object.")

    clusters = network.get("clusters", [])
    standalone_nodes = network.get("standalone_nodes", [])
    edge_defs = network.get("edges", [])

    if not isinstance(clusters, list):
        raise ValueError("'clusters' must be an array.")
    _validate_uploaded_standalone_nodes(standalone_nodes)
    if not isinstance(edge_defs, list):
        raise ValueError("'edges' must be an array.")
    if clusters:
        raise ValueError("Official isolated-layer imports do not support 'clusters'.")

    all_new_nodes: list = []
    all_new_edges: list = []
    existing_ids = {
        str(getattr(node, "id", "")).strip()
        for node in active_layer_ref.nodes
    }
    imported_node_ids: set[str] = set()
    imported_agent_nodes: list[StreamlitFlowNode] = []
    layer_key_from_meta = str(meta.get("layer_key", "") or "").strip()
    layer_label_from_meta = str(meta.get("layer_label", "") or "").strip()
    layout_payload = ilh.build_isolated_import_layout(standalone_nodes)
    layout_specs = list(layout_payload.get("node_specs", []) or [])

    for si, node_spec in enumerate(layout_specs):
        sn_def = dict(node_spec.get("raw", {}) or {})
        et = str(node_spec.get("element_type", sn_def.get("element_type", "agent"))).lower()
        node_id = str(node_spec.get("element_id", sn_def.get("element_id", ""))).strip()
        if node_id.casefold() in {"terminate", "temporary_exit"}:
            raise ValueError(
                f"standalone_nodes[{si}]: element_id {node_id!r} is reserved for Agent lifecycle controls."
            )
        if node_id in existing_ids or node_id in imported_node_ids:
            raise ValueError(
                f"standalone_nodes[{si}]: element_id '{node_id}' already exists on the active layer."
            )
        label = str(node_spec.get("label") or sn_def.get("label", "Agent" if et == "agent" else "Generator"))
        x = float(node_spec.get("x", 0.0))
        y = float(node_spec.get("y", 0.0))

        all_new_nodes.append(
            StreamlitFlowNode(
                id=node_id,
                hidden=False,
                pos=(x, y),
                data={
                    "label": label,
                    "base_label": label,
                    "element_type": et,
                },
                selected=False,
                dragging=False,
                draggable=True,
                selectable=True,
                connectable=True,
                resizing=True,
                deletable=True,
            )
        )
        imported_node_ids.add(node_id)
        if et == "agent":
            imported_agent_nodes.append(all_new_nodes[-1])

        narrative = str(sn_def.get("narrative", "") or "")
        raw_import_profile = sn_def.get("profile", "")
        import_profile = (
            json.dumps(raw_import_profile, ensure_ascii=False, sort_keys=True)
            if isinstance(raw_import_profile, dict)
            else str(raw_import_profile or "").strip()
        )
        descriptor = {
            "id": node_id,
            "type": et,
            "narrative": narrative,
            "element_active": sn_def.get("element_active", True),
        }
        if et == "agent":
            reject_legacy_agent_prompt_fields(
                sn_def, label=f"Imported agent {node_id!r}"
            )
            descriptor["profile"] = validate_agent_profile(raw_import_profile)
            descriptor["pathways"] = normalize_agent_pathways(
                sn_def.get("pathways")
            )
            self_termination_access = sn_def.get("self_termination_access", False)
            if not isinstance(self_termination_access, bool):
                raise ValueError(
                    f"Imported agent '{node_id}' self_termination_access must be bool"
                )
            descriptor["self_termination_access"] = self_termination_access
            temporary_exit_access = sn_def.get("temporary_exit_access", False)
            if not isinstance(temporary_exit_access, bool):
                raise ValueError(
                    f"Imported agent '{node_id}' temporary_exit_access must be bool"
                )
            descriptor["temporary_exit_access"] = temporary_exit_access
            if sn_def.get("agent_prompt_design") is not None:
                descriptor["agent_prompt_design"] = validate_agent_prompt_design(
                    sn_def.get("agent_prompt_design"),
                    self_termination_access=self_termination_access,
                    temporary_exit_access=temporary_exit_access,
                )
            if "memory_enabled" in sn_def or "memory_capacity" in sn_def:
                raise ValueError(
                    f"Imported agent '{node_id}' uses legacy memory keys; use memory_summarize and memory_token_limit."
                )
            descriptor.update(normalize_decomposition_settings(sn_def))
            descriptor["memory_summarize"] = bool(sn_def.get("memory_summarize", True))
            descriptor["memory_token_limit"] = int(
                sn_def.get("memory_token_limit", AGENT_MEMORY_TOKEN_LIMIT_DEFAULT)
            )
            descriptor["push_inactive_snapshots"] = normalize_push_inactive_snapshots(
                sn_def.get("push_inactive_snapshots", DEFAULT_PUSH_INACTIVE_SNAPSHOTS)
            )
            descriptor["abm_snapshot_access"] = normalize_abm_snapshot_access(
                sn_def.get("abm_snapshot_access", "personal")
            )
            descriptor.pop("network_snapshot_access", None)
            agent_type = normalize_agent_type(sn_def.get("agent_type"))
            if agent_type is not None:
                descriptor["agent_type"] = agent_type
            st.session_state.agent_descriptors[node_id] = descriptor
        else:
            builder_state = _resolve_uploaded_builder_state(
                cbh.CONTRACT_KIND_GENERATOR,
                sn_def,
                narrative=narrative,
                import_profile=import_profile,
            )
            descriptor["contract"] = sn_def.get("contract", None)
            if any(
                key in sn_def
                for key in ("memory_enabled", "memory_capacity", "memory_summarize", "memory_token_limit")
            ):
                raise ValueError(
                    f"Imported generator '{node_id}' must not define memory configuration keys."
                )
            descriptor["abm_snapshot_access"] = normalize_generator_abm_access(
                sn_def.get("abm_snapshot_access", "none")
            )
            descriptor["max_tool_tasks"] = sn_def.get(
                "max_tool_tasks", DEFAULT_GENERATOR_MAX_TOOL_TASKS
            )
            if builder_state is not None:
                descriptor[cbh.BUILDER_STATE_KEY] = {
                    **builder_state,
                    "max_tool_tasks": descriptor["max_tool_tasks"],
                }
            st.session_state.generator_descriptors[node_id] = (
                normalize_generator_descriptor(
                    descriptor,
                    generator_id=node_id,
                )
            )

        st.session_state.element_import_context[node_id] = {
            "profile": import_profile,
            "source_layer_key": str(meta.get("layer_key", "") or ""),
            "agent_type": et,
            "movement_module": "",
            "inter_layer_role": None,
            "source_system": str(meta.get("source_system", "") or ""),
        }

    cluster_nodes, cluster_edges = _build_imported_agent_cluster(
        active_layer_ref,
        imported_agent_nodes,
        layer_key=layer_key_from_meta or _ensure_layer_key(active_layer_ref),
        layer_label=layer_label_from_meta,
        hub_position=layout_payload.get("hub_position"),
        reserved_ids=existing_ids | imported_node_ids,
    )
    if cluster_nodes:
        all_new_nodes = [*cluster_nodes, *all_new_nodes]
        all_new_edges.extend(cluster_edges)

    known_element_ids = existing_ids | imported_node_ids
    _EDGE_IDENTITY_KEYS = {"source_element_id", "target_element_id"}
    for ei, edge_def in enumerate(edge_defs):
        if not isinstance(edge_def, dict):
            raise ValueError(f"edges[{ei}] must be an object.")

        source_id = str(edge_def.get("source_element_id", "")).strip()
        target_id = str(edge_def.get("target_element_id", "")).strip()
        if not source_id or not target_id:
            raise ValueError(
                f"edges[{ei}]: both 'source_element_id' and 'target_element_id' are required."
            )
        if source_id not in known_element_ids:
            raise ValueError(
                f"edges[{ei}]: source_element_id '{source_id}' is not present on the active layer."
            )
        if target_id not in known_element_ids:
            raise ValueError(
                f"edges[{ei}]: target_element_id '{target_id}' is not present on the active layer."
            )

        all_new_edges.append(
            StreamlitFlowEdge(
                id=f"edge-{uuid4().hex[:8]}",
                source=source_id,
                target=target_id,
                animated=True,
                deletable=True,
            )
        )

        # Persist any extra keys (e.g. reasoning) as edge metadata on the
        # layer so the signaling translator can forward them at lock time.
        edge_extras = {
            k: v for k, v in edge_def.items() if k not in _EDGE_IDENTITY_KEYS
        }
        if edge_extras:
            edge_key = f"{source_id}->{target_id}"
            active_layer_ref.edge_metadata[edge_key] = edge_extras

    active_layer_ref.layer_kind = "isolated_import"
    active_layer_ref.layer_key = str(meta.get("layer_key", "") or "")
    active_layer_ref.layer_label = str(meta.get("layer_label", "") or "")
    active_layer_ref.layer_meta = {
        "source_system": str(meta.get("source_system", "") or ""),
        "import_layout_mode": str(layout_payload.get("layout_mode", "") or ""),
        "import_position_policy": "toolbox_default_override",
        "import_coordinate_system": str(
            layout_payload.get("coordinate_system", "plotly") or "plotly"
        ),
        "import_cluster_radius": float(
            layout_payload.get("cluster_radius", pte.DEFAULT_CLUSTER_RADIUS)
        ),
    }

    return all_new_nodes, all_new_edges


def resolve_uploaded_cross_layer_json(
    uploaded_json: dict,
    all_layers: list[layer_container],
) -> layer_container:
    """Convert uploaded cross-layer JSON into a synthetic layer container.

    Args:
        uploaded_json: Parsed JSON conforming to the ``cross_layer_network``
            handoff contract.
        all_layers: Existing layer containers; used to verify that referenced
            isolated layers have already been imported.

    Returns:
        A new ``layer_container`` representing the synthetic cross-layer,
        ready to be appended to ``st.session_state.layer_``.

    Raises:
        ValueError: If referenced layers or element IDs do not exist or if
            the payload structure is invalid.

    Side Effects:
        Updates ``st.session_state.element_import_context`` with
        ``inter_layer_role`` for each participant.
    """
    meta = uploaded_json.get("meta", {})
    if meta.get("kind") != "cross_layer_network":
        raise ValueError(
            "Expected meta.kind 'cross_layer_network', got "
            f"'{meta.get('kind', '')}'."
        )

    cross = uploaded_json.get("cross_layer_network")
    if not isinstance(cross, dict):
        raise ValueError(
            "JSON must contain a top-level 'cross_layer_network' object."
        )

    synthetic_layer_key = cross.get("synthetic_layer_key", "")
    bottom_layer_key = cross.get("bottom_layer_key", "")
    top_layer_key = cross.get("top_layer_key", "")
    participants = cross.get("participants", [])
    edge_defs = cross.get("edges", [])

    if not isinstance(participants, list):
        raise ValueError("'participants' must be an array.")
    if not isinstance(edge_defs, list):
        raise ValueError("'edges' must be an array.")
    if not synthetic_layer_key:
        raise ValueError("'synthetic_layer_key' is required.")
    if not bottom_layer_key:
        raise ValueError("'bottom_layer_key' is required.")
    if not top_layer_key:
        raise ValueError("'top_layer_key' is required.")

    # Verify referenced isolated layers exist.
    known_layer_keys = {lc.layer_key for lc in all_layers if lc.layer_key}
    if bottom_layer_key not in known_layer_keys:
        raise ValueError(
            f"Bottom layer '{bottom_layer_key}' not found among imported "
            f"layers. Import the isolated layer first."
        )
    if top_layer_key not in known_layer_keys:
        raise ValueError(
            f"Top layer '{top_layer_key}' not found among imported layers. "
            f"Import the isolated layer first."
        )

    source_layer_by_key = {
        str(getattr(layer_obj, "layer_key", "") or ""): layer_obj
        for layer_obj in all_layers
        if str(getattr(layer_obj, "layer_key", "") or "")
    }
    all_node_ids = {
        str(getattr(node, "id", "") or "")
        for layer_obj in all_layers
        for node in list(getattr(layer_obj, "nodes", []) or [])
        if str(getattr(node, "id", "") or "").strip()
    }

    # Verify every participant's element_id exists in descriptor stores or as
    # a source-layer cluster hub.
    all_descriptor_ids = set(st.session_state.agent_descriptors.keys()) | set(
        st.session_state.generator_descriptors.keys()
    )
    expanded_participants = [dict(participant) for participant in participants]
    participant_ids = {
        str(participant.get("element_id", "") or "").strip()
        for participant in expanded_participants
        if isinstance(participant, dict)
    }
    for pi, participant in enumerate(participants):
        eid = participant.get("element_id", "")
        if not eid:
            raise ValueError(
                f"participants[{pi}] missing required 'element_id'."
            )
        if eid not in all_descriptor_ids and eid not in all_node_ids:
            raise ValueError(
            f"participants[{pi}]: element_id '{eid}' not found. "
            f"Import the isolated layer containing this element first."
        )
        if is_cluster_id(str(eid)):
            origin_layer_key = str(participant.get("origin_layer_key", "") or "")
            role = str(participant.get("role", "") or "").strip().lower()
            source_layer = source_layer_by_key.get(origin_layer_key)
            if source_layer is None:
                continue
            for child_id in sorted(resolve_cluster_membership(source_layer).get(str(eid), set())):
                child_key = str(child_id)
                if child_key in participant_ids:
                    continue
                expanded_participants.append(
                    {
                        "element_id": child_key,
                        "origin_layer_key": origin_layer_key,
                        "role": role,
                    }
                )
                participant_ids.add(child_key)

    label_by_element_id: dict[str, str] = {}
    for layer in all_layers:
        for node in getattr(layer, "nodes", []):
            element_id = str(getattr(node, "id", "")).strip()
            if not element_id:
                continue
            label_by_element_id[element_id] = _layer_element_label(node)
    source_rank_by_element_id = _source_rank_by_element_id_for_layer_keys(
        all_layers,
        bottom_layer_key=str(bottom_layer_key),
        top_layer_key=str(top_layer_key),
    )
    return _build_synthetic_cross_layer_layer(
        layer_id=len(all_layers) + 1,
        synthetic_layer_key=str(synthetic_layer_key),
        bottom_layer_key=str(bottom_layer_key),
        top_layer_key=str(top_layer_key),
        participants=expanded_participants,
        edge_defs=edge_defs,
        label_by_element_id=label_by_element_id,
        source_rank_by_element_id=source_rank_by_element_id,
        layer_label=str(meta.get("layer_label", "") or ""),
        source_system=str(meta.get("source_system", "") or ""),
        cross_layer_origin="imported",
        cluster_membership_by_id=_cluster_membership_for_layers(all_layers),
        order_id=str(meta.get("order_id", "") or ""),
    )


# ---------------------------------------------------------------------------
# Unified network import (all layers + cross-layers in one file)
# ---------------------------------------------------------------------------

def resolve_unified_network_json(
    uploaded_json: dict,
    existing_layers: list,
) -> dict:
    """Import a unified network JSON that contains isolated layers and cross-layers.

    The unified format wraps the per-layer handoff schemas in a single envelope:

        {
          "meta": {"kind": "unified_network", ...},
          "isolated_layers": [ ...isolated_layer_network objects... ],
          "cross_layers":    [ ...cross_layer_network objects... ]
        }

    Each sub-object is delegated to the existing ``resolve_uploaded_network_json``
    or ``resolve_uploaded_cross_layer_json`` resolvers unchanged.

    Args:
        uploaded_json: Parsed JSON dictionary with ``meta.kind == "unified_network"``.
        existing_layers: The current ``st.session_state.layer_`` list (not mutated).

    Returns:
        Summary dictionary with keys ``created_layers``, ``total_nodes``,
        ``total_edges``, ``isolated_count``, ``cross_count``,
        ``first_layer_idx``, and ``running_layers``.

    Raises:
        ValueError: On schema violations, duplicate layer keys, or duplicate
            element IDs across isolated layers.
    """
    meta = uploaded_json.get("meta", {})
    if meta.get("kind") != "unified_network":
        raise ValueError("Expected meta.kind 'unified_network'.")

    isolated_defs = uploaded_json.get("isolated_layers", [])
    cross_defs = uploaded_json.get("cross_layers", [])

    if not isinstance(isolated_defs, list) or len(isolated_defs) == 0:
        raise ValueError("'isolated_layers' must be a non-empty array.")
    if not isinstance(cross_defs, list):
        raise ValueError("'cross_layers' must be an array.")

    # ------------------------------------------------------------------
    # Pre-flight validation (no mutations until all checks pass)
    # ------------------------------------------------------------------

    # Validate each isolated layer's meta.kind.
    for i, iso_def in enumerate(isolated_defs):
        if not isinstance(iso_def, dict):
            raise ValueError(f"isolated_layers[{i}] must be an object.")
        iso_meta = iso_def.get("meta", {})
        if iso_meta.get("kind") != "isolated_layer_network":
            raise ValueError(
                f"isolated_layers[{i}].meta.kind must be 'isolated_layer_network'."
            )
        layer_key = str(iso_meta.get("layer_key", "")).strip()
        if layer_key:
            for lc in existing_layers:
                if getattr(lc, "layer_key", "") == layer_key:
                    raise ValueError(
                        f"isolated_layers[{i}]: layer_key '{layer_key}' "
                        f"already exists. Remove or rename the existing layer first."
                    )
        isolated_network = iso_def.get("network")
        if not isinstance(isolated_network, dict):
            raise ValueError(f"isolated_layers[{i}].network must be an object.")
        _validate_uploaded_standalone_nodes(
            isolated_network.get("standalone_nodes", []),
            label=f"isolated_layers[{i}].network.standalone_nodes",
        )

    # Validate cross-layer meta.kind.
    for j, cross_def in enumerate(cross_defs):
        cross_meta = cross_def.get("meta", {})
        if cross_meta.get("kind") != "cross_layer_network":
            raise ValueError(
                f"cross_layers[{j}].meta.kind must be 'cross_layer_network'."
            )

    # Element-ID uniqueness across all isolated layers.
    all_element_ids: set[str] = set()
    for i, iso_def in enumerate(isolated_defs):
        for sn in iso_def.get("network", {}).get("standalone_nodes", []):
            eid = str(sn.get("element_id", "")).strip()
            if eid and eid in all_element_ids:
                raise ValueError(
                    f"Duplicate element_id '{eid}' across isolated_layers. "
                    f"Each element must appear in exactly one layer."
                )
            if eid:
                all_element_ids.add(eid)

    # ------------------------------------------------------------------
    # Phase 1: import isolated layers sequentially
    # ------------------------------------------------------------------
    created_layers: list = []
    total_nodes = 0
    total_edges = 0
    first_layer_idx = len(existing_layers)

    running_layers = list(existing_layers)

    for iso_def in isolated_defs:
        new_layer_id = len(running_layers) + 1
        new_layer = layer_container(new_layer_id)

        new_nodes, new_edges = resolve_uploaded_network_json(iso_def, new_layer)
        new_layer.nodes.extend(new_nodes)
        new_layer.edges.extend(new_edges)
        sync_cluster_membership_from_edges(new_layer)

        running_layers.append(new_layer)
        created_layers.append(new_layer)
        total_nodes += len(new_nodes)
        total_edges += len(new_edges)

    # ------------------------------------------------------------------
    # Phase 2: import cross-layers (reference isolated layers by key)
    # ------------------------------------------------------------------
    for cross_def in cross_defs:
        synthetic_key = str(
            cross_def.get("cross_layer_network", {}).get("synthetic_layer_key", "")
        ).strip()

        already_exists_idx = next(
            (
                idx
                for idx, lc in enumerate(running_layers)
                if _is_cross_layer_synthetic(lc)
                and str(getattr(lc, "layer_key", "")).strip() == synthetic_key
            ),
            None,
        )

        new_cross = resolve_uploaded_cross_layer_json(cross_def, running_layers)
        sync_cluster_membership_from_edges(new_cross)

        if already_exists_idx is not None:
            new_cross.layer_id = running_layers[already_exists_idx].layer_id
            running_layers[already_exists_idx] = new_cross
        else:
            running_layers.append(new_cross)
            created_layers.append(new_cross)

        total_nodes += len(new_cross.nodes)
        total_edges += len(new_cross.edges)

    return {
        "created_layers": created_layers,
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "isolated_count": len(isolated_defs),
        "cross_count": len(cross_defs),
        "first_layer_idx": first_layer_idx,
        "running_layers": running_layers,
    }


# ---------------------------------------------------------------------------
# UI-driven cross-layer creation and reactive reconciliation
# ---------------------------------------------------------------------------

def build_cross_layer_from_source_layers(
    bottom_layer: layer_container,
    top_layer: layer_container,
    all_layers: list[layer_container],
    *,
    include_element_ids: set[str] | None = None,
) -> layer_container:
    """Create a synthetic cross-layer from two existing source layers.

    Collects runtime elements from both layers and arranges them in
    a bipartite layout.  Starts with zero edges — the user draws them on the
    canvas.

    Returns:
        A new ``layer_container`` ready to be appended to
        ``st.session_state.layer_``.
    """
    bottom_key = _ensure_layer_key(bottom_layer)
    top_key = _ensure_layer_key(top_layer)
    synthetic_layer_key = f"cross__{bottom_key}__{top_key}"
    required_element_ids = {
        str(element_id)
        for element_id in set(include_element_ids or set())
        if str(element_id).strip()
    }

    def _include_cross_layer_participant(element_id: str) -> bool:
        return bool(element_id) and (
            not is_cluster_id(element_id)
            or element_id in required_element_ids
        )

    # Collect participants from both source layers.
    participants: list[dict[str, Any]] = []
    for node in getattr(bottom_layer, "nodes", []):
        eid = str(getattr(node, "id", "")).strip()
        if not _include_cross_layer_participant(eid):
            continue
        participants.append({
            "element_id": eid,
            "origin_layer_key": bottom_key,
            "role": "bottom",
    })
    for node in getattr(top_layer, "nodes", []):
        eid = str(getattr(node, "id", "")).strip()
        if not _include_cross_layer_participant(eid):
            continue
        participants.append({
            "element_id": eid,
            "origin_layer_key": top_key,
            "role": "top",
        })

    # Gather labels from all layers for display.
    label_by_element_id: dict[str, str] = {}
    for layer in all_layers:
        for node in getattr(layer, "nodes", []):
            element_id = str(getattr(node, "id", "")).strip()
            if not _include_cross_layer_participant(element_id):
                continue
            label_by_element_id[element_id] = _layer_element_label(node)
    source_rank_by_element_id = {}
    source_rank_by_element_id.update(_layer_source_rank_by_element_id(bottom_layer))
    source_rank_by_element_id.update(_layer_source_rank_by_element_id(top_layer))
    return _build_synthetic_cross_layer_layer(
        layer_id=len(all_layers) + 1,
        synthetic_layer_key=synthetic_layer_key,
        bottom_layer_key=bottom_key,
        top_layer_key=top_key,
        participants=participants,
        edge_defs=[],
        label_by_element_id=label_by_element_id,
        source_rank_by_element_id=source_rank_by_element_id,
        layer_label=f"Cross {bottom_key} -> {top_key}",
        source_system="ui",
        cross_layer_origin="source_derived",
        cluster_membership_by_id=_cluster_membership_for_layers([bottom_layer, top_layer]),
    )


def rebuild_cross_layer_from_sources(
    cross_layer: layer_container,
    all_layers: list[layer_container],
) -> bool:
    """Explicitly rebuild one synthetic layer from its current source layers."""
    meta = getattr(cross_layer, "layer_meta", {}) or {}
    bottom_key = str(meta.get("bottom_layer_key", "")).strip()
    top_key = str(meta.get("top_layer_key", "")).strip()
    if not bottom_key or not top_key:
        raise ValueError("Cross-layer is missing bottom/top source metadata.")

    bottom_layer = next(
        (lc for lc in all_layers if str(getattr(lc, "layer_key", "")).strip() == bottom_key),
        None,
    )
    top_layer = next(
        (lc for lc in all_layers if str(getattr(lc, "layer_key", "")).strip() == top_key),
        None,
    )
    if bottom_layer is None or top_layer is None:
        raise ValueError("One or both source layers for this cross-layer no longer exist.")

    rebuilt_layer = build_cross_layer_from_source_layers(
        bottom_layer,
        top_layer,
        all_layers,
    )
    rebuilt_layer.layer_id = cross_layer.layer_id
    rebuilt_layer.layer_label = cross_layer.layer_label or rebuilt_layer.layer_label
    rebuilt_layer.layer_meta["order_id"] = str(meta.get("order_id", "") or "")
    rebuilt_layer.layer_meta["source_system"] = str(meta.get("source_system", "") or "")
    rebuilt_layer.layer_meta["cross_layer_origin"] = "source_derived"
    rebuilt_layer.layer_meta["cross_layer_sync_policy"] = "explicit"

    current_positions = {
        str(getattr(node, "id", "")).strip(): _get_node_xy(node)
        for node in getattr(cross_layer, "nodes", [])
    }
    for node in rebuilt_layer.nodes:
        node_id = str(getattr(node, "id", "")).strip()
        if node_id in current_positions:
            node_x, node_y = current_positions[node_id]
            _set_node_xy(node, node_x, node_y)

    rebuilt_node_ids = _cross_layer_node_ids(list(rebuilt_layer.nodes))
    rebuilt_origins = {
        str(getattr(node, "id", "")).strip(): str(
            (getattr(node, "data", {}) or {}).get("origin_layer_key", "")
        ).strip()
        for node in rebuilt_layer.nodes
    }

    preserved_edges: list[StreamlitFlowEdge] = []
    preserved_metadata: dict[str, dict[str, Any]] = {}
    for edge in getattr(cross_layer, "edges", []):
        source_id = str(getattr(edge, "source", "")).strip()
        target_id = str(getattr(edge, "target", "")).strip()
        if source_id not in rebuilt_node_ids or target_id not in rebuilt_node_ids:
            continue
        source_origin = rebuilt_origins.get(source_id, "")
        target_origin = rebuilt_origins.get(target_id, "")
        if not source_origin or not target_origin or source_origin == target_origin:
            continue
        kept_edge = _clone_flow_edge(edge)
        kept_edge.deletable = True
        preserved_edges.append(kept_edge)
        edge_key = f"{source_id}->{target_id}"
        if edge_key in cross_layer.edge_metadata:
            preserved_metadata[edge_key] = dict(cross_layer.edge_metadata[edge_key])

    mutated = (
        _cross_layer_node_ids(list(cross_layer.nodes)) != rebuilt_node_ids
        or _cross_layer_edge_pairs(list(cross_layer.edges))
        != _cross_layer_edge_pairs(list(preserved_edges))
        or cross_layer.layer_meta.get("cross_layer_origin") != "source_derived"
        or any(
            (_get_node_xy(node) != current_positions.get(str(getattr(node, "id", "")).strip()))
            for node in rebuilt_layer.nodes
            if str(getattr(node, "id", "")).strip() in current_positions
        )
    )

    cross_layer.nodes = rebuilt_layer.nodes
    cross_layer.edges = preserved_edges
    cross_layer.edge_metadata = preserved_metadata
    cross_layer.layer_key = rebuilt_layer.layer_key
    cross_layer.layer_kind = rebuilt_layer.layer_kind
    cross_layer.layer_label = rebuilt_layer.layer_label
    cross_layer.layer_meta = dict(rebuilt_layer.layer_meta)

    return mutated


def reconcile_cross_layer_with_sources(
    cross_layer: layer_container,
    all_layers: list[layer_container],
) -> bool:
    """Backward-compatible alias for explicit cross-layer rebuild."""
    return rebuild_cross_layer_from_sources(cross_layer, all_layers)


PLOTLY_TOPOLOGY_STATE_KEY = "interface_plotly_topology_state"
PLOTLY_TOPOLOGY_KEY_PREFIX = "interface_plotly_topology"
TOPOLOGY_SEQUENCE_DIAGRAM_VIEW_KEY = "topology_sequence_diagram_view"
TOPOLOGY_SEQUENCE_DIAGRAM_VIEW_PENDING_KEY = (
    "topology_sequence_diagram_view_pending"
)
TOPOLOGY_SEQUENCE_SCOPE_KEY = "topology_sequence_diagram_scope"
TOPOLOGY_SEQUENCE_LAYER_PAIR_KEY = "topology_sequence_layer_pair"
TOPOLOGY_SEQUENCE_OWNER_PAIR_KEY = "topology_sequence_owner_pair"
TOPOLOGY_SEQUENCE_ELEMENT_KEY = "topology_sequence_element"
TOPOLOGY_SEQUENCE_PAGE_KEY_PREFIX = "topology_sequence_page"
PLOTLY_TOPOLOGY_PENDING_SELECTED_ELEMENT_KEY = (
    f"{PLOTLY_TOPOLOGY_KEY_PREFIX}_pending_selected_element"
)
TOPOLOGY_TOOLBOX_PENDING_WIDGET_ROLLBACK_KEY = (
    "topology_toolbox_pending_widget_rollback"
)


def _flow_node_data_for_plotly(node_obj: Any) -> dict[str, Any]:
    data = dict(getattr(node_obj, "data", {}) or {})
    if "label" not in data and "content" in data:
        data["label"] = data.get("content")
    if "base_label" not in data:
        data["base_label"] = str(
            data.get("label")
            or data.get("content")
            or getattr(node_obj, "id", "")
        )
    return data


def _plotly_kind_for_flow_node(node_obj: Any) -> str:
    node_id = str(getattr(node_obj, "id", "") or "")
    if is_cluster_id(node_id):
        return pte.NODE_CLUSTER
    element_type = _runtime_element_type_for_identifier(
        node_id,
        node_data=getattr(node_obj, "data", {}) or {},
    )
    if element_type == "generator":
        return pte.NODE_GENERATOR
    return pte.NODE_AGENT


def _plotly_node_from_flow(node_obj: Any, layer_id: int) -> pte.StreamlitFlowNode:
    node_id = str(getattr(node_obj, "id", "") or "").strip()
    node_x, node_y = _get_node_xy(node_obj)
    data = _flow_node_data_for_plotly(node_obj)
    data["element_type"] = _plotly_kind_for_flow_node(node_obj)
    data["layer_id"] = int(layer_id)
    return pte.StreamlitFlowNode(
        id=node_id,
        hidden=bool(getattr(node_obj, "hidden", False)),
        pos=(node_x, node_y),
        data=data,
        selected=bool(getattr(node_obj, "selected", False)),
        dragging=bool(getattr(node_obj, "dragging", False)),
        draggable=bool(getattr(node_obj, "draggable", True)),
        selectable=bool(getattr(node_obj, "selectable", True)),
        connectable=bool(getattr(node_obj, "connectable", True)),
        resizing=bool(getattr(node_obj, "resizing", True)),
        deletable=bool(getattr(node_obj, "deletable", True)),
    )


def _flow_node_from_plotly(node_obj: pte.StreamlitFlowNode) -> StreamlitFlowNode:
    data = dict(getattr(node_obj, "data", {}) or {})
    data.pop("layer_id", None)
    if "label" not in data and "base_label" in data:
        data["label"] = data["base_label"]
    return StreamlitFlowNode(
        id=str(node_obj.id),
        pos=pte.node_xy(node_obj),
        data=data,
        hidden=bool(getattr(node_obj, "hidden", False)),
        selected=bool(getattr(node_obj, "selected", False)),
        dragging=bool(getattr(node_obj, "dragging", False)),
        draggable=bool(getattr(node_obj, "draggable", True)),
        selectable=bool(getattr(node_obj, "selectable", True)),
        connectable=bool(getattr(node_obj, "connectable", True)),
        resizing=bool(getattr(node_obj, "resizing", True)),
        deletable=bool(getattr(node_obj, "deletable", True)),
    )


def _plotly_edge_from_flow(
    edge_obj: Any,
    edge_kind: str,
    *,
    data: dict[str, Any] | None = None,
) -> pte.StreamlitFlowEdge:
    edge_data = _flow_edge_data(edge_obj)
    edge_data.update(dict(data or {}))
    edge_data["edge_kind"] = edge_kind
    return pte.StreamlitFlowEdge(
        id=str(getattr(edge_obj, "id", "") or f"edge-{uuid4().hex[:8]}"),
        source=str(getattr(edge_obj, "source", "") or ""),
        target=str(getattr(edge_obj, "target", "") or ""),
        animated=bool(getattr(edge_obj, "animated", True)),
        deletable=bool(getattr(edge_obj, "deletable", True)),
        data=edge_data,
    )


def _flow_edge_from_plotly(edge_obj: pte.StreamlitFlowEdge) -> StreamlitFlowEdge:
    return StreamlitFlowEdge(
        id=str(edge_obj.id or f"edge-{uuid4().hex[:8]}"),
        source=str(edge_obj.source),
        target=str(edge_obj.target),
        animated=bool(getattr(edge_obj, "animated", True)),
        deletable=bool(getattr(edge_obj, "deletable", True)),
        data=deepcopy(getattr(edge_obj, "data", {}) or {}),
    )


def _source_layers_from_interface() -> list[layer_container]:
    return [
        layer_obj
        for layer_obj in list(st.session_state.get("layer_", []) or [])
        if not _is_cross_layer_synthetic(layer_obj)
    ]


def _source_layer_idx_by_layer_id() -> dict[int, int]:
    return {
        int(getattr(layer_obj, "layer_id", 0) or 0): idx
        for idx, layer_obj in enumerate(list(st.session_state.get("layer_", []) or []))
        if not _is_cross_layer_synthetic(layer_obj)
    }


def _plotly_state_reserved_next_layer_id() -> int:
    layer_ids = [
        int(getattr(layer_obj, "layer_id", 0) or 0)
        for layer_obj in list(st.session_state.get("layer_", []) or [])
    ]
    return (max(layer_ids) + 1) if layer_ids else 1


def _sync_legacy_flow_selection_to_plotly_state(
    state: pte.TopologyEditorState,
) -> None:
    # A flow snapshot may predate a hierarchy/editor selection. Only recover
    # from it when the logical selection is no longer a live element.
    valid_ids = set(pte.node_by_id(state))
    if state.selected_element_id in valid_ids:
        return
    flow_selected_id = str(
        getattr(st.session_state.get("flow_state"), "selected_id", "") or ""
    ).strip()
    if flow_selected_id and flow_selected_id in valid_ids:
        state.selected_element_id = flow_selected_id


def _plotly_edge_kind_for_source_layer(
    layer_obj: layer_container,
    edge_obj: Any,
    membership_pairs: set[tuple[str, str]],
) -> str:
    stored_kind = _flow_edge_kind(edge_obj)
    if stored_kind in {
        pte.EDGE_WITHIN_LAYER,
        pte.EDGE_CLUSTER_MEMBERSHIP,
    }:
        return stored_kind
    pair = (
        str(getattr(edge_obj, "source", "") or ""),
        str(getattr(edge_obj, "target", "") or ""),
    )
    if pair in membership_pairs:
        return pte.EDGE_CLUSTER_MEMBERSHIP
    return pte.EDGE_WITHIN_LAYER


def _plotly_state_from_interface_layers() -> pte.TopologyEditorState:
    previous_state = pte.hydrate_topology_editor_state(
        st.session_state.get(PLOTLY_TOPOLOGY_STATE_KEY)
    )
    source_layers = _source_layers_from_interface()
    if not source_layers:
        state = pte.TopologyEditorState(
            active_layer_id=0,
            visible_layer_ids=set(),
        )
        state.agent_descriptors = deepcopy(st.session_state.get("agent_descriptors", {}) or {})
        state.generator_descriptors = {
            str(generator_id): normalize_generator_descriptor(
                descriptor,
                generator_id=generator_id,
            )
            for generator_id, descriptor in dict(
                st.session_state.get("generator_descriptors", {}) or {}
            ).items()
        }
        state.element_import_context = deepcopy(st.session_state.get("element_import_context", {}) or {})
        if previous_state is not None:
            state.visible_layer_ids = set(previous_state.visible_layer_ids)
            state.selected_element_id = str(previous_state.selected_element_id or "")
            state.render_revision = int(
                previous_state.render_revision or 0
            )
            state.next_agent_id = max(
                int(state.next_agent_id or 1),
                int(previous_state.next_agent_id or 1),
            )
            state.agent_id_padding_width = (
                previous_state.agent_id_padding_width
            )
            state.next_generator_id = max(
                int(state.next_generator_id or 1),
                int(previous_state.next_generator_id or 1),
            )
            state.next_cluster_id = max(
                int(state.next_cluster_id or 1),
                int(previous_state.next_cluster_id or 1),
            )
        pte.normalize_topology_editor_state(state)
        state.next_layer_id = max(state.next_layer_id, _plotly_state_reserved_next_layer_id())
        st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = state
        return state

    source_layer_ids = {int(layer.layer_id) for layer in source_layers}
    state = pte.TopologyEditorState(
        # These entries are inputs to normalization, which replaces each live
        # agent's settings and drops stale descriptors before publishing state.
        agent_descriptors=dict(st.session_state.get("agent_descriptors", {}) or {}),
        generator_descriptors={
            str(generator_id): normalize_generator_descriptor(
                descriptor,
                generator_id=generator_id,
            )
            for generator_id, descriptor in dict(
                st.session_state.get("generator_descriptors", {}) or {}
            ).items()
        },
        element_import_context=deepcopy(st.session_state.get("element_import_context", {}) or {}),
    )
    layer_id_to_plotly_layer: dict[int, pte.layer_container] = {}

    for layer_obj in source_layers:
        layer_id = int(getattr(layer_obj, "layer_id", 0) or 0)
        nodes = [
            _plotly_node_from_flow(node_obj, layer_id)
            for node_obj in list(getattr(layer_obj, "nodes", []) or [])
            if str(getattr(node_obj, "id", "") or "").strip()
        ]
        agent_ids = {node.id for node in nodes if pte.node_kind(node) == pte.NODE_AGENT}
        plotly_layer = pte.layer_container(
            layer_id=layer_id,
            nodes=nodes,
            node_form={
                node_id: form if node_id in agent_ids else deepcopy(form)
                for node_id, form in (getattr(layer_obj, "node_form", {}) or {}).items()
            },
            cluster_membership={
                str(cluster_id): {str(child_id) for child_id in child_ids}
                for cluster_id, child_ids in dict(
                    getattr(layer_obj, "cluster_membership", {}) or {}
                ).items()
            },
            cluster_form=deepcopy(getattr(layer_obj, "cluster_form", {}) or {}),
            layer_kind=str(getattr(layer_obj, "layer_kind", "") or "manual"),
            layer_key=str(getattr(layer_obj, "layer_key", "") or ""),
            layer_label=str(getattr(layer_obj, "layer_label", "") or ""),
            edge_metadata=deepcopy(getattr(layer_obj, "edge_metadata", {}) or {}),
            layer_meta=deepcopy(getattr(layer_obj, "layer_meta", {}) or {}),
        )
        membership = resolve_cluster_membership(layer_obj)
        membership_pairs = {
            (str(cluster_id), str(child_id))
            for cluster_id, child_ids in membership.items()
            for child_id in child_ids
        }
        live_node_ids = {str(getattr(node, "id", "") or "") for node in plotly_layer.nodes}
        for edge_obj in list(getattr(layer_obj, "edges", []) or []):
            source_id = str(getattr(edge_obj, "source", "") or "")
            target_id = str(getattr(edge_obj, "target", "") or "")
            if source_id not in live_node_ids or target_id not in live_node_ids:
                continue
            edge_kind = _plotly_edge_kind_for_source_layer(
                layer_obj,
                edge_obj,
                membership_pairs,
            )
            plotly_layer.edges.append(
                _plotly_edge_from_flow(edge_obj, edge_kind)
            )
        state.layer_.append(plotly_layer)
        layer_id_to_plotly_layer[layer_id] = plotly_layer

    source_layer_by_key: dict[str, layer_container] = {}
    node_source_layer_id: dict[str, int] = {}
    for layer_obj in source_layers:
        layer_key = _ensure_layer_key(layer_obj)
        source_layer_by_key[layer_key] = layer_obj
        for node_obj in list(getattr(layer_obj, "nodes", []) or []):
            node_id = str(getattr(node_obj, "id", "") or "").strip()
            if node_id:
                node_source_layer_id[node_id] = int(getattr(layer_obj, "layer_id", 0) or 0)

    for cross_layer in list(st.session_state.get("layer_", []) or []):
        if not _is_cross_layer_synthetic(cross_layer):
            continue
        cross_pair = _synthetic_layer_pair(cross_layer)
        if cross_pair is None:
            for edge_obj in list(getattr(cross_layer, "edges", []) or []):
                source_layer_id = node_source_layer_id.get(
                    str(getattr(edge_obj, "source", "") or "")
                )
                target_layer_id = node_source_layer_id.get(
                    str(getattr(edge_obj, "target", "") or "")
                )
                if (
                    source_layer_id is None
                    or target_layer_id is None
                    or source_layer_id == target_layer_id
                ):
                    continue
                source_plotly_layer = layer_id_to_plotly_layer.get(
                    source_layer_id
                )
                target_plotly_layer = layer_id_to_plotly_layer.get(
                    target_layer_id
                )
                if source_plotly_layer is None or target_plotly_layer is None:
                    continue
                cross_pair = (
                    _ensure_layer_key(source_plotly_layer),
                    _ensure_layer_key(target_plotly_layer),
                )
                break
        if cross_pair is None:
            continue
        bottom_key, top_key = cross_pair
        cross_key = str(getattr(cross_layer, "layer_key", "") or "").strip()
        if not cross_key:
            cross_key = f"cross__{bottom_key}__to__{top_key}"
        cross_meta = deepcopy(getattr(cross_layer, "layer_meta", {}) or {})
        cross_meta.update(
            {
                "synthetic_layer_key": cross_key,
                "bottom_layer_key": bottom_key,
                "top_layer_key": top_key,
            }
        )
        state.cross_layer_definitions.append(
            pte.CrossLayerDefinition(
                layer_id=int(getattr(cross_layer, "layer_id", 0) or 0),
                layer_key=cross_key,
                layer_label=str(
                    getattr(cross_layer, "layer_label", "")
                    or f"Cross {bottom_key} -> {top_key}"
                ),
                bottom_layer_key=bottom_key,
                top_layer_key=top_key,
                layer_meta=cross_meta,
                participant_positions={
                    str(getattr(node_obj, "id", "") or ""): _get_node_xy(
                        node_obj
                    )
                    for node_obj in list(
                        getattr(cross_layer, "nodes", []) or []
                    )
                    if str(getattr(node_obj, "id", "") or "").strip()
                },
            )
        )
        for edge_obj in list(getattr(cross_layer, "edges", []) or []):
            source_id = str(getattr(edge_obj, "source", "") or "")
            target_id = str(getattr(edge_obj, "target", "") or "")
            source_layer_id = node_source_layer_id.get(source_id)
            target_layer_id = node_source_layer_id.get(target_id)
            if (
                source_layer_id is None
                or target_layer_id is None
                or source_layer_id == target_layer_id
            ):
                continue
            source_plotly_layer = layer_id_to_plotly_layer.get(source_layer_id)
            if source_plotly_layer is None:
                continue
            edge_key = f"{source_id}->{target_id}"
            edge_data = {
                "synthetic_layer_key": cross_key,
                "edge_kind": pte.EDGE_CROSS_LAYER,
            }
            source_plotly_layer.edges.append(
                _plotly_edge_from_flow(
                    edge_obj,
                    pte.EDGE_CROSS_LAYER,
                    data=edge_data,
                )
            )
            edge_extras = dict(getattr(cross_layer, "edge_metadata", {}) or {}).get(
                edge_key,
                {},
            )
            if edge_extras:
                source_plotly_layer.edge_metadata[edge_key] = deepcopy(edge_extras)

    if previous_state is not None:
        state.render_revision = int(previous_state.render_revision or 0)
        state.next_agent_id = max(
            int(state.next_agent_id or 1),
            int(previous_state.next_agent_id or 1),
        )
        state.agent_id_padding_width = previous_state.agent_id_padding_width
        state.next_generator_id = max(
            int(state.next_generator_id or 1),
            int(previous_state.next_generator_id or 1),
        )
        state.next_cluster_id = max(
            int(state.next_cluster_id or 1),
            int(previous_state.next_cluster_id or 1),
        )
        state.visible_layer_ids = {
            int(layer_id)
            for layer_id in set(previous_state.visible_layer_ids)
            if int(layer_id) in source_layer_ids
        }
        state.selected_element_id = str(previous_state.selected_element_id or "")
        state.active_layer_id = (
            int(previous_state.active_layer_id)
            if int(previous_state.active_layer_id or 0) in source_layer_ids
            else int(source_layers[0].layer_id)
        )
        state.collapsed_by_layer = {
            int(layer_id): set(cluster_ids)
            for layer_id, cluster_ids in previous_state.collapsed_by_layer.items()
            if int(layer_id) in source_layer_ids
        }
    else:
        state.visible_layer_ids = set(source_layer_ids)
        active_idx = st.session_state.get("active_layer_idx")
        if isinstance(active_idx, int) and 0 <= active_idx < len(st.session_state.layer_):
            active_layer_obj = st.session_state.layer_[active_idx]
            if not _is_cross_layer_synthetic(active_layer_obj):
                state.active_layer_id = int(active_layer_obj.layer_id)
        if state.active_layer_id not in source_layer_ids:
            state.active_layer_id = int(source_layers[0].layer_id)

    for layer_id, layer_idx in _source_layer_idx_by_layer_id().items():
        collapsed = st.session_state.get("collapsed_by_layer", {}).get(layer_idx, set())
        if layer_idx in st.session_state.get("collapsed_by_layer", {}):
            state.collapsed_by_layer[layer_id] = {str(cluster_id) for cluster_id in collapsed}

    selected_id = str(st.session_state.get("element_settings_selected_element_id") or "")
    valid_node_ids = set(pte.node_by_id(state))
    if selected_id in valid_node_ids:
        state.selected_element_id = selected_id
    _sync_legacy_flow_selection_to_plotly_state(state)

    # Copy the winning pathways once for each agent, even when several input
    # forms or descriptors point to the same mutable list.
    pte.normalize_topology_editor_state(state, detach_agent_pathways=True)
    state.next_layer_id = max(state.next_layer_id, _plotly_state_reserved_next_layer_id())
    st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = state
    return state


def _synthetic_layer_pair(layer_obj: layer_container) -> tuple[str, str] | None:
    meta = getattr(layer_obj, "layer_meta", {}) or {}
    bottom_key = str(meta.get("bottom_layer_key", "") or "").strip()
    top_key = str(meta.get("top_layer_key", "") or "").strip()
    if bottom_key and top_key:
        return bottom_key, top_key
    layer_key = str(getattr(layer_obj, "layer_key", "") or "")
    if layer_key.startswith("cross__") and "__to__" in layer_key:
        middle = layer_key[len("cross__"):]
        bottom_key, top_key = middle.split("__to__", 1)
        if bottom_key and top_key:
            return bottom_key, top_key
    return None


def _cross_edge_metadata_from_plotly_state(
    state: pte.TopologyEditorState,
) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for layer_obj in state.layer_:
        for edge_key, value in dict(layer_obj.edge_metadata or {}).items():
            if isinstance(value, dict):
                metadata[str(edge_key)] = deepcopy(value)
    return metadata


def _group_plotly_cross_edges(
    state: pte.TopologyEditorState,
    source_layers: list[layer_container],
    existing_cross_layers: list[layer_container],
) -> dict[tuple[str, str], list[pte.StreamlitFlowEdge]]:
    node_lookup = pte.node_by_id(state)
    source_by_layer_id = {
        int(layer_obj.layer_id): layer_obj for layer_obj in source_layers
    }
    existing_pair_by_unordered = {
        frozenset(pair): pair
        for pair in (
            _synthetic_layer_pair(layer_obj) for layer_obj in existing_cross_layers
        )
        if pair is not None
    }
    definition_by_key = {
        str(definition.layer_key): definition
        for definition in state.cross_layer_definitions
    }
    definition_pair_by_unordered = {
        frozenset(
            (definition.bottom_layer_key, definition.top_layer_key)
        ): (
            definition.bottom_layer_key,
            definition.top_layer_key,
        )
        for definition in state.cross_layer_definitions
    }
    groups: dict[tuple[str, str], list[pte.StreamlitFlowEdge]] = {}
    for edge_obj in pte.all_edges(state):
        if pte.edge_kind(edge_obj) != pte.EDGE_CROSS_LAYER:
            continue
        source_node = node_lookup.get(str(edge_obj.source))
        target_node = node_lookup.get(str(edge_obj.target))
        if source_node is None or target_node is None:
            continue
        source_layer_id = pte.node_layer_id(source_node)
        target_layer_id = pte.node_layer_id(target_node)
        if source_layer_id == target_layer_id:
            continue
        source_layer = source_by_layer_id.get(source_layer_id)
        target_layer = source_by_layer_id.get(target_layer_id)
        if source_layer is None or target_layer is None:
            continue
        source_key = _ensure_layer_key(source_layer)
        target_key = _ensure_layer_key(target_layer)
        definition = definition_by_key.get(
            str((edge_obj.data or {}).get("synthetic_layer_key", "") or "")
        )
        definition_pair = (
            (
                definition.bottom_layer_key,
                definition.top_layer_key,
            )
            if definition is not None
            else definition_pair_by_unordered.get(
                frozenset((source_key, target_key))
            )
        )
        existing_pair = existing_pair_by_unordered.get(
            frozenset((source_key, target_key))
        )
        if definition_pair is not None:
            pair = definition_pair
        elif existing_pair is not None:
            pair = existing_pair
        elif source_layer_id <= target_layer_id:
            pair = (source_key, target_key)
        else:
            pair = (target_key, source_key)
        groups.setdefault(pair, []).append(edge_obj)
    return groups


def _build_committed_cross_layers(
    state: pte.TopologyEditorState,
    source_layers: list[layer_container],
    existing_cross_layers: list[layer_container],
) -> list[layer_container]:
    _repair_duplicate_synthetic_layer_ids(
        [*source_layers, *existing_cross_layers]
    )
    source_by_key = {_ensure_layer_key(layer_obj): layer_obj for layer_obj in source_layers}
    existing_by_pair = {
        pair: layer_obj
        for layer_obj in existing_cross_layers
        for pair in [_synthetic_layer_pair(layer_obj)]
        if pair is not None
    }
    definition_by_pair = {
        (
            str(definition.bottom_layer_key),
            str(definition.top_layer_key),
        ): definition
        for definition in state.cross_layer_definitions
    }
    groups = _group_plotly_cross_edges(state, source_layers, existing_cross_layers)
    metadata_by_edge_key = _cross_edge_metadata_from_plotly_state(state)
    all_pairs = set(groups)
    for pair in existing_by_pair:
        if pair[0] in source_by_key and pair[1] in source_by_key:
            all_pairs.add(pair)
    for pair in definition_by_pair:
        if pair[0] in source_by_key and pair[1] in source_by_key:
            all_pairs.add(pair)

    committed: list[layer_container] = []
    source_layer_bundle: list[layer_container] = list(source_layers)
    used_layer_ids = {
        int(layer.layer_id)
        for layer in [*source_layers, *existing_cross_layers]
    }
    next_layer_id = max(used_layer_ids, default=0) + 1

    for pair in sorted(all_pairs):
        bottom_key, top_key = pair
        bottom_layer = source_by_key.get(bottom_key)
        top_layer = source_by_key.get(top_key)
        if bottom_layer is None or top_layer is None:
            continue
        existing_layer = existing_by_pair.get(pair)
        definition = definition_by_pair.get(pair)
        cross_edge_endpoint_ids = {
            str(edge_obj.source)
            for edge_obj in groups.get(pair, [])
        } | {
            str(edge_obj.target)
            for edge_obj in groups.get(pair, [])
        }
        new_cross = build_cross_layer_from_source_layers(
            bottom_layer,
            top_layer,
            [*source_layer_bundle, *existing_cross_layers],
            include_element_ids=cross_edge_endpoint_ids,
        )

        if existing_layer is not None:
            new_cross.layer_id = int(existing_layer.layer_id)
        elif definition is not None and int(definition.layer_id or 0) > 0:
            proposed_layer_id = int(definition.layer_id)
            if proposed_layer_id in {
                int(layer.layer_id) for layer in source_layers
            }:
                raise ValueError(
                    "Synthetic cross-layer ID collides with a source layer ID."
                )
            new_cross.layer_id = proposed_layer_id
            used_layer_ids.add(proposed_layer_id)
        else:
            while next_layer_id in used_layer_ids:
                next_layer_id += 1

            new_cross.layer_id = next_layer_id
            used_layer_ids.add(next_layer_id)
            next_layer_id += 1

        if existing_layer is not None:
            new_cross.layer_key = str(getattr(existing_layer, "layer_key", "") or new_cross.layer_key)
            new_cross.layer_label = str(getattr(existing_layer, "layer_label", "") or new_cross.layer_label)
            preserved_meta = dict(getattr(existing_layer, "layer_meta", {}) or {})
            preserved_meta.update(
                {
                    "synthetic_layer_key": new_cross.layer_key,
                    "bottom_layer_key": bottom_key,
                    "top_layer_key": top_key,
                    "cross_layer_sync_policy": "explicit",
                }
            )
            new_cross.layer_meta.update(preserved_meta)
            prior_positions = {
                str(getattr(node_obj, "id", "") or ""): _get_node_xy(node_obj)
                for node_obj in list(getattr(existing_layer, "nodes", []) or [])
            }
            for node_obj in new_cross.nodes:
                node_id = str(getattr(node_obj, "id", "") or "")
                if node_id in prior_positions:
                    node_x, node_y = prior_positions[node_id]
                    _set_node_xy(node_obj, node_x, node_y)
        elif definition is not None:
            new_cross.layer_key = str(definition.layer_key or new_cross.layer_key)
            new_cross.layer_label = str(
                definition.layer_label or new_cross.layer_label
            )
            preserved_meta = deepcopy(definition.layer_meta or {})
            preserved_meta.update(
                {
                    "synthetic_layer_key": new_cross.layer_key,
                    "bottom_layer_key": bottom_key,
                    "top_layer_key": top_key,
                    "cross_layer_sync_policy": "explicit",
                }
            )
            new_cross.layer_meta.update(preserved_meta)
            for node_obj in new_cross.nodes:
                node_id = str(getattr(node_obj, "id", "") or "")
                position = definition.participant_positions.get(node_id)
                if position is not None:
                    _set_node_xy(node_obj, position[0], position[1])

        new_cross.edges = []
        new_cross.edge_metadata = {}
        for edge_obj in groups.get(pair, []):
            source_id = str(edge_obj.source)
            target_id = str(edge_obj.target)
            new_cross.edges.append(
                _build_cross_layer_edge(source_id=source_id, target_id=target_id)
            )
            edge_key = f"{source_id}->{target_id}"
            edge_extras = metadata_by_edge_key.get(edge_key)
            if edge_extras is None and existing_layer is not None:
                edge_extras = dict(getattr(existing_layer, "edge_metadata", {}) or {}).get(edge_key)
            if isinstance(edge_extras, dict) and edge_extras:
                new_cross.edge_metadata[edge_key] = deepcopy(edge_extras)
        committed.append(new_cross)
    return committed


def _commit_plotly_topology_to_interface_state(
    state: pte.TopologyEditorState | None = None,
    *,
    allow_empty_default: bool = False,
) -> None:
    state = state or pte.hydrate_topology_editor_state(
        st.session_state.get(PLOTLY_TOPOLOGY_STATE_KEY)
    )
    if state is None:
        return
    pte.normalize_topology_editor_state(state)
    pte.validate_topology_identity_integrity(state)
    pending_selected_id = str(
        st.session_state.pop(
            PLOTLY_TOPOLOGY_PENDING_SELECTED_ELEMENT_KEY,
            "",
        )
        or ""
    ).strip()
    if pending_selected_id in set(pte.node_by_id(state)):
        state.selected_element_id = pending_selected_id
    else:
        _sync_legacy_flow_selection_to_plotly_state(state)
    if (
        not allow_empty_default
        and not st.session_state.get("layer_")
        and len(state.layer_) == 1
        and not pte.all_nodes(state)
        and not pte.all_edges(state)
    ):
        return

    existing_layers = list(st.session_state.get("layer_", []) or [])
    existing_source_by_layer_id = {
        int(getattr(layer_obj, "layer_id", 0) or 0): layer_obj
        for layer_obj in existing_layers
        if not _is_cross_layer_synthetic(layer_obj)
    }
    existing_cross_layers = [
        layer_obj for layer_obj in existing_layers if _is_cross_layer_synthetic(layer_obj)
    ]
    plotly_cross_edge_keys = {
        f"{edge_obj.source}->{edge_obj.target}"
        for edge_obj in pte.all_edges(state)
        if pte.edge_kind(edge_obj) == pte.EDGE_CROSS_LAYER
    }

    committed_source_layers: list[layer_container] = []
    for plotly_layer in sorted(state.layer_, key=lambda item: int(item.layer_id)):
        existing_layer = existing_source_by_layer_id.get(int(plotly_layer.layer_id))
        if existing_layer is None:
            committed_layer = layer_container(
                layer_id=int(plotly_layer.layer_id),
                layer_kind=str(plotly_layer.layer_kind or "manual"),
                layer_key=str(plotly_layer.layer_key or ""),
                layer_label=str(plotly_layer.layer_label or ""),
                layer_meta=deepcopy(plotly_layer.layer_meta),
            )
        else:
            committed_layer = existing_layer
            committed_layer.layer_id = int(plotly_layer.layer_id)
            committed_layer.layer_kind = str(getattr(existing_layer, "layer_kind", "") or plotly_layer.layer_kind or "manual")
            if str(getattr(existing_layer, "layer_key", "") or "").strip():
                committed_layer.layer_key = str(existing_layer.layer_key)
            else:
                committed_layer.layer_key = str(plotly_layer.layer_key or "")
            committed_layer.layer_label = str(getattr(existing_layer, "layer_label", "") or plotly_layer.layer_label or "")
            committed_layer.layer_meta = deepcopy(getattr(existing_layer, "layer_meta", {}) or plotly_layer.layer_meta or {})

        committed_layer.nodes = [
            _flow_node_from_plotly(node_obj)
            for node_obj in list(plotly_layer.nodes)
        ]
        committed_layer.edges = [
            _flow_edge_from_plotly(edge_obj)
            for edge_obj in list(plotly_layer.edges)
            if pte.edge_kind(edge_obj) != pte.EDGE_CROSS_LAYER
        ]
        committed_layer.node_form = deepcopy(plotly_layer.node_form)
        committed_layer.cluster_membership = {
            str(cluster_id): {str(child_id) for child_id in child_ids}
            for cluster_id, child_ids in dict(plotly_layer.cluster_membership or {}).items()
        }
        committed_layer.cluster_form = deepcopy(plotly_layer.cluster_form)
        committed_layer.edge_metadata = {
            str(edge_key): deepcopy(value)
            for edge_key, value in dict(plotly_layer.edge_metadata or {}).items()
            if str(edge_key) not in plotly_cross_edge_keys
        }
        sync_cluster_membership_from_edges(committed_layer)
        committed_source_layers.append(committed_layer)

    st.session_state.agent_descriptors = deepcopy(state.agent_descriptors)
    st.session_state.generator_descriptors = {
        str(generator_id): normalize_generator_descriptor(
            descriptor,
            generator_id=generator_id,
        )
        for generator_id, descriptor in dict(
            state.generator_descriptors or {}
        ).items()
    }
    st.session_state.element_import_context = deepcopy(state.element_import_context)

    committed_cross_layers = _build_committed_cross_layers(
        state,
        committed_source_layers,
        existing_cross_layers,
    )
    committed_layers = sorted(
        [*committed_source_layers, *committed_cross_layers],
        key=lambda layer_obj: int(getattr(layer_obj, "layer_id", 0) or 0),
    )

    committed_layer_ids = [
        int(layer.layer_id)
        for layer in committed_layers
    ]

    if len(committed_layer_ids) != len(set(committed_layer_ids)):
        raise ValueError("Topology contains duplicate layer IDs.")

    st.session_state.layer_ = committed_layers

    layer_idx_by_id = {
        int(getattr(layer_obj, "layer_id", 0) or 0): idx
        for idx, layer_obj in enumerate(committed_layers)
    }
    active_layer_idx = layer_idx_by_id.get(int(state.active_layer_id or 0))
    if active_layer_idx is None:
        active_layer_idx = 0 if committed_layers else None
    st.session_state.active_layer_idx = active_layer_idx
    st.session_state.collapsed_by_layer = {
        layer_idx_by_id[int(layer_id)]: {str(cluster_id) for cluster_id in cluster_ids}
        for layer_id, cluster_ids in dict(state.collapsed_by_layer or {}).items()
        if int(layer_id) in layer_idx_by_id
    }

    if committed_layers and active_layer_idx is not None:
        active_layer_obj = committed_layers[active_layer_idx]
        replace_flow_state(
            layer_obj=active_layer_obj,
            selected_id=str(state.selected_element_id or "") or None,
        )
    else:
        replace_flow_state(nodes=[], edges=[])

    for layer_obj in committed_source_layers:
        cleanup_runtime_objects(layer_obj)
    _sync_element_settings_selection_from_plotly_state(state)
    _reconcile_topology_identity_session_state(state)
    st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = state


def _sync_element_settings_selection_from_plotly_state(
    state: pte.TopologyEditorState,
) -> None:
    selected_id = str(getattr(state, "selected_element_id", "") or "").strip()
    if not selected_id:
        return
    for idx, layer_obj in enumerate(list(st.session_state.get("layer_", []) or [])):
        if _is_cross_layer_synthetic(layer_obj):
            continue
        if selected_id in _node_ids_for_layer(layer_obj):
            _sync_element_settings_selection_from_canvas(idx, selected_id)
            return


def _reconcile_topology_identity_session_state(
    state: pte.TopologyEditorState,
) -> None:
    """Remove stale UI IDs after one canonical topology commit."""

    valid_node_ids = set(pte.node_by_id(state))
    selected_id = str(state.selected_element_id or "").strip()
    layer_idx_by_id = {
        int(getattr(layer_obj, "layer_id", 0) or 0): idx
        for idx, layer_obj in enumerate(
            list(st.session_state.get("layer_", []) or [])
        )
    }
    selected_layer_idx: int | None = None
    if selected_id in valid_node_ids:
        selected_node = pte.get_node(state, selected_id)
        selected_layer_idx = layer_idx_by_id.get(
            pte.node_layer_id(selected_node)
        )
    if selected_layer_idx is not None:
        selected_pair = (selected_layer_idx, selected_id)
        st.session_state.element_settings_selected_layer_idx = (
            selected_layer_idx
        )
        st.session_state.element_settings_selected_element_id = selected_id
        st.session_state[ELEMENT_SETTINGS_PENDING_PICKER_SYNC_KEY] = (
            selected_pair
        )
    else:
        st.session_state.element_settings_selected_layer_idx = None
        st.session_state.element_settings_selected_element_id = None
        st.session_state[ELEMENT_SETTINGS_PENDING_PICKER_SYNC_KEY] = None

    active_editor_id = str(
        st.session_state.get("contract_editor_active_element_id", "") or ""
    )
    if active_editor_id not in valid_node_ids or active_editor_id != selected_id:
        st.session_state.contract_editor_active_element_id = None
    st.session_state.cross_layer_mount_guard = None

    esc.clear_orphaned_card_state(st.session_state, valid_node_ids)
    receipts = st.session_state.get(ELEMENT_SETTINGS_SAVE_RECEIPTS_KEY)
    if isinstance(receipts, dict):
        for element_id in list(receipts):
            if str(element_id) not in valid_node_ids:
                receipts.pop(element_id, None)


def _commit_topology_state_transaction(
    mutator: Any,
    *,
    finalize: Any | None = None,
) -> tuple[Any, pte.TopologyEditorState]:
    """Apply one topology mutation atomically across Plotly and legacy mirrors."""
    current = pte.hydrate_topology_editor_state(
        st.session_state.get(PLOTLY_TOPOLOGY_STATE_KEY)
    )
    if current is None:
        current = _plotly_state_from_interface_layers()
    candidate = deepcopy(current)
    result = mutator(candidate)
    pte.normalize_topology_editor_state(candidate)

    rollback_keys = {
        PLOTLY_TOPOLOGY_STATE_KEY,
        "layer_",
        "agent_descriptors",
        "generator_descriptors",
        "element_import_context",
        "active_layer_idx",
        "collapsed_by_layer",
        "flow_state",
        "element_settings_selected_layer_idx",
        "element_settings_selected_element_id",
        ELEMENT_SETTINGS_PENDING_PICKER_SYNC_KEY,
        "contract_editor_active_element_id",
        "cross_layer_mount_guard",
        esc.CARD_STATE_REGISTRY_KEY,
        ELEMENT_SETTINGS_SAVE_RECEIPTS_KEY,
        ELEMENT_IDENTITY_SAVE_RECEIPTS_KEY,
        ELEMENT_IDENTITY_DRAFTS_KEY,
        CLUSTER_PROFILE_IMPORT_RECEIPTS_KEY,
        CLUSTER_PROFILE_IMPORT_EVENTS_KEY,
    }
    rollback_keys.update(
        str(key) for key in st.session_state
        if str(key).startswith("agent_prompt_editor_status_")
    )
    # Copy as one object graph, preserving aliases between the legacy mirrors.
    rollback = deepcopy({
        key: st.session_state[key]
        for key in rollback_keys if key in st.session_state
    })
    try:
        st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = candidate
        _commit_plotly_topology_to_interface_state(
            candidate,
            allow_empty_default=True,
        )
        if finalize is not None:
            finalize(result, candidate)
    except Exception:
        # Restore directly: the synchronizer itself may be the failing code.
        for key in rollback_keys:
            if key in rollback:
                st.session_state[key] = rollback[key]
            else:
                st.session_state.pop(key, None)
        raise
    return result, candidate


def _mark_candidate_settings_saved(
    state: pte.TopologyEditorState,
    element_ids: list[str],
) -> None:
    for element_id in element_ids:
        node = pte.get_node(state, element_id)
        kind = pte.node_kind(node)
        layer = pte.get_layer(state, pte.node_layer_id(node))
        if kind == pte.NODE_CLUSTER:
            form_data = dict(layer.cluster_form.get(element_id, {}) or {})
        else:
            form_data = dict(layer.node_form.get(element_id, {}) or {})
        _mark_settings_saved(element_id, kind, form_data)


def _save_element_settings_transaction(
    element_id: str,
    settings: dict[str, Any],
    *,
    field_names: set[str] | None = None,
    mark_runtime_saved: bool = True,
    label: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """Save settings once, then synchronize every in-memory representation."""

    affected_ids: list[str] = [str(element_id)]

    def mutate(candidate: pte.TopologyEditorState) -> int:
        node = pte.get_node(candidate, element_id)
        kind = pte.node_kind(node)
        pte.save_node_settings(
            candidate,
            element_id,
            label=label if label is not None else pte.node_label(node),
            settings=deepcopy(settings),
            field_names=field_names,
        )
        if kind != pte.NODE_CLUSTER:
            return 0
        children = pte.child_agents_for_cluster(candidate, element_id)
        affected_ids.extend(child.id for child in children)
        return len(children)

    child_count, candidate = _commit_topology_state_transaction(mutate)
    retrieval_fields = {"pathway_retention_limit", "decomposition_query_limit"} & set(settings)
    if field_names is not None:
        retrieval_fields &= field_names
    for child_id in affected_ids[1:]:
        pew.rebase_runtime_fields(st.session_state, child_id, {
            field: candidate.agent_descriptors[child_id][field] for field in retrieval_fields
        })
    if mark_runtime_saved:
        _mark_candidate_settings_saved(candidate, affected_ids)
    node = pte.get_node(candidate, element_id)
    layer = pte.get_layer(candidate, pte.node_layer_id(node))
    if pte.node_kind(node) == pte.NODE_CLUSTER:
        saved_form = dict(layer.cluster_form.get(element_id, {}) or {})
    else:
        saved_form = dict(layer.node_form.get(element_id, {}) or {})
    return int(child_count), saved_form


def _save_cluster_prompt_draft_transaction(
    element_id: str,
    draft: dict[str, Any],
) -> dict[str, Any]:
    def mutate(candidate: pte.TopologyEditorState) -> None:
        node = pte.get_node(candidate, element_id)
        if pte.node_kind(node) != pte.NODE_CLUSTER:
            raise ValueError("Cluster prompt drafts require a cluster head")
        layer = pte.get_layer(candidate, pte.node_layer_id(node))
        cluster_form = dict(layer.cluster_form.get(element_id, {}) or {})
        cluster_form[CLUSTER_PROMPT_DRAFT_KEY] = deepcopy(draft)
        layer.cluster_form[element_id] = cluster_form
        pte.touch_topology(candidate)

    _, candidate = _commit_topology_state_transaction(mutate)
    node = pte.get_node(candidate, element_id)
    layer = pte.get_layer(candidate, pte.node_layer_id(node))
    return deepcopy(layer.cluster_form[element_id][CLUSTER_PROMPT_DRAFT_KEY])


def _publish_agent_prompt_transaction(
    element_id: str,
    *,
    prompt_design: dict[str, Any],
    profile: dict[str, Any],
    pathways: list[dict[str, Any]] | None,
) -> None:
    def mutate(candidate: pte.TopologyEditorState) -> None:
        node = pte.get_node(candidate, element_id)
        if pte.node_kind(node) != pte.NODE_AGENT:
            raise ValueError("Agent prompt publishing requires an Agent")
        layer = pte.get_layer(candidate, pte.node_layer_id(node))
        descriptor = dict(candidate.agent_descriptors.get(element_id, {}) or {})
        form_data = dict(layer.node_form.get(element_id, {}) or {})
        for legacy_key in LEGACY_AGENT_PROMPT_FIELDS:
            descriptor.pop(legacy_key, None)
            form_data.pop(legacy_key, None)
        descriptor["profile"] = deepcopy(profile)
        descriptor["pathways"] = deepcopy(pathways)
        descriptor["agent_prompt_design"] = deepcopy(prompt_design)
        form_data["profile"] = deepcopy(profile)
        form_data["pathways"] = deepcopy(pathways)
        form_data["agent_prompt_design"] = deepcopy(prompt_design)
        candidate.agent_descriptors[element_id] = descriptor
        layer.node_form[element_id] = form_data
        pte.touch_topology(candidate)

    _commit_topology_state_transaction(mutate)


def _publish_cluster_prompt_transaction(
    element_id: str,
    *,
    prompt_design: dict[str, Any],
    draft: dict[str, Any],
    narrative: str,
) -> int:
    def mutate(candidate: pte.TopologyEditorState) -> int:
        node = pte.get_node(candidate, element_id)
        if pte.node_kind(node) != pte.NODE_CLUSTER:
            raise ValueError("Cluster prompt publishing requires a cluster head")
        layer = pte.get_layer(candidate, pte.node_layer_id(node))
        cluster_form = dict(layer.cluster_form.get(element_id, {}) or {})
        pte.save_node_settings(
            candidate,
            element_id,
            label=pte.node_label(node),
            settings={
                **cluster_form,
                "narrative": str(narrative or ""),
            },
        )
        layer = pte.get_layer(candidate, pte.node_layer_id(node))
        cluster_form = dict(layer.cluster_form.get(element_id, {}) or {})
        for legacy_key in LEGACY_AGENT_PROMPT_FIELDS:
            cluster_form.pop(legacy_key, None)
        cluster_form["agent_prompt_design"] = deepcopy(prompt_design)
        cluster_form[CLUSTER_PROMPT_DRAFT_KEY] = deepcopy(draft)
        layer.cluster_form[element_id] = cluster_form

        children = pte.child_agents_for_cluster(candidate, element_id)
        for child in children:
            child_layer = pte.get_layer(candidate, pte.node_layer_id(child))
            descriptor = dict(
                candidate.agent_descriptors.get(child.id, {}) or {}
            )
            child_form = dict(child_layer.node_form.get(child.id, {}) or {})
            for legacy_key in LEGACY_AGENT_PROMPT_FIELDS:
                descriptor.pop(legacy_key, None)
                child_form.pop(legacy_key, None)
            descriptor.pop(CLUSTER_PROMPT_DRAFT_KEY, None)
            child_form.pop(CLUSTER_PROMPT_DRAFT_KEY, None)
            descriptor["agent_prompt_design"] = deepcopy(prompt_design)
            child_form["agent_prompt_design"] = deepcopy(prompt_design)
            candidate.agent_descriptors[child.id] = descriptor
            child_layer.node_form[child.id] = child_form
        pte.touch_topology(candidate)
        return len(children)

    child_count, candidate = _commit_topology_state_transaction(mutate)
    children = pte.child_agents_for_cluster(candidate, element_id)
    for child in children:
        pew.rebase_runtime_fields(st.session_state, child.id, {
            field: candidate.agent_descriptors[child.id][field]
            for field in ("pathway_retention_limit", "decomposition_query_limit")
        })
    _mark_candidate_settings_saved(
        candidate,
        [element_id, *(child.id for child in children)],
    )
    return int(child_count)


def _publish_generator_contract_transaction(
    element_id: str,
    *,
    contract_text: str,
    draft: dict[str, Any],
    narrative: str | None = None,
    label: str | None = None,
) -> None:
    def mutate(candidate: pte.TopologyEditorState) -> None:
        node = pte.get_node(candidate, element_id)
        if pte.node_kind(node) != pte.NODE_GENERATOR:
            raise ValueError("Generator contract publishing requires a Generator")
        if label is not None:
            pte.set_node_label(node, label)
        layer = pte.get_layer(candidate, pte.node_layer_id(node))
        form_data = dict(layer.node_form.get(element_id, {}) or {})
        descriptor = dict(
            candidate.generator_descriptors.get(element_id, {}) or {}
        )
        limit = validate_generator_task_limit(
            draft.get("max_tool_tasks", DEFAULT_GENERATOR_MAX_TOOL_TASKS),
            generator_id=element_id,
        )
        form_data["max_tool_tasks"] = limit
        descriptor["max_tool_tasks"] = limit
        form_data["contract"] = contract_text
        form_data[cbh.BUILDER_STATE_KEY] = deepcopy(draft)
        descriptor["contract"] = contract_text
        descriptor[cbh.BUILDER_STATE_KEY] = deepcopy(draft)
        if narrative is not None:
            form_data["narrative"] = narrative
            descriptor["narrative"] = narrative
        candidate.generator_descriptors[element_id] = (
            pte._normalized_generator_settings(
                descriptor,
                element_id=element_id,
            )
        )
        layer.node_form[element_id] = pte._normalized_generator_settings(
            form_data,
            element_id=element_id,
        )
        pte.touch_topology(candidate)

    _commit_topology_state_transaction(mutate)


def _queue_element_setup_feedback(message: str) -> None:
    """Queue one success toast to drain after the following full rerun."""

    queue = st.session_state.get(ELEMENT_SETUP_FEEDBACK_QUEUE_KEY)
    if not isinstance(queue, list):
        queue = []
        st.session_state[ELEMENT_SETUP_FEEDBACK_QUEUE_KEY] = queue
    queue.append(str(message))


def _drain_element_setup_feedback() -> None:
    """Render queued Element Setup toasts once, then clear the queue."""

    queue = st.session_state.pop(ELEMENT_SETUP_FEEDBACK_QUEUE_KEY, None)
    if isinstance(queue, list):
        for message in queue:
            toast_success(str(message))


def _simulation_worker_active() -> bool:
    return bool(
        st.session_state.get("simulation_headless_project_active", False)
    )


def _cluster_profile_import_blocker() -> str | None:
    """Return why child profile imports are currently unavailable, if at all."""

    if st.session_state.get("is_network_locked", False):
        return "Network Design is locked, so child profiles cannot be imported."
    if _simulation_worker_active():
        return (
            "A simulation worker is active, so child profiles cannot be "
            "imported right now."
        )
    return None


def _cluster_profile_import_events() -> dict[str, dict[str, Any]]:
    events = st.session_state.get(CLUSTER_PROFILE_IMPORT_EVENTS_KEY)
    if not isinstance(events, dict):
        events = {}
        st.session_state[CLUSTER_PROFILE_IMPORT_EVENTS_KEY] = events
    return events


def _cluster_profile_import_receipts() -> dict[str, Any]:
    receipts = st.session_state.get(CLUSTER_PROFILE_IMPORT_RECEIPTS_KEY)
    if not isinstance(receipts, dict):
        receipts = {}
        st.session_state[CLUSTER_PROFILE_IMPORT_RECEIPTS_KEY] = receipts
    return receipts


def _cluster_profile_uploader_key(cluster_id: str) -> str:
    return f"element_settings_cluster_profile_uploader_{_ensure_active_run_id()}_{cluster_id}"


def _on_cluster_profile_upload_change(cluster_id: str) -> None:
    """Capture one intentional attachment as a pending import event.

    Removing the attachment clears pending input and error receipts but never
    undoes a completed import.
    """

    uploaded = st.session_state.get(_cluster_profile_uploader_key(cluster_id))
    events = _cluster_profile_import_events()
    # Only the latest attachment for this cluster can be pending.
    for event_id, event in list(events.items()):
        if str(event.get("cluster_id", "")) == str(cluster_id):
            events.pop(event_id, None)
    if uploaded is None:
        receipts = st.session_state.get(CLUSTER_PROFILE_IMPORT_RECEIPTS_KEY)
        if isinstance(receipts, dict):
            receipt = receipts.get(str(cluster_id))
            if isinstance(receipt, dict) and not receipt.get("ok", False):
                receipts.pop(str(cluster_id), None)
        return

    event_id = f"{cluster_id}:{uuid4()}"
    events[event_id] = {
        "event_id": event_id,
        "cluster_id": str(cluster_id),
        "filename": str(getattr(uploaded, "name", "") or "profiles.csv"),
        "content": bytes(uploaded.getvalue()),
        "run_id": _ensure_active_run_id(),
    }


def _import_cluster_profiles_transaction(
    cluster_id: str,
    content: bytes,
    *,
    filename: str,
    event_id: str,
) -> cpc.ClusterProfileImportReceipt:
    """Replace every child profile as one atomic authoring transaction."""

    blocker = _cluster_profile_import_blocker()
    if blocker is not None:
        raise ValueError(blocker)

    profiles = cpc.parse_cluster_profile_csv(content)

    prepared_registry = {
        esc.CARD_STATE_REGISTRY_KEY: deepcopy(
            st.session_state.get(esc.CARD_STATE_REGISTRY_KEY, {})
        )
    }

    import_rng = _rng.Random()

    def mutate(
        candidate: pte.TopologyEditorState,
    ) -> list[cpc.ProfileAssignment]:
        if cluster_id not in set(pte.node_by_id(candidate)):
            raise ValueError(
                "This cluster no longer exists; it may have been deleted."
            )
        node = pte.get_node(candidate, cluster_id)
        if pte.node_kind(node) != pte.NODE_CLUSTER:
            raise ValueError("Child profiles can only be imported at a cluster head.")
        children = pte.child_agents_for_cluster(candidate, cluster_id)
        if not children:
            raise ValueError("This cluster has no child agents to profile.")
        assignments = cpc.assign_cluster_profiles(
            profiles,
            sorted(child.id for child in children),
            rng=import_rng,
        )
        for assignment in assignments:
            child = pte.get_node(candidate, assignment.child_id)
            child_layer = pte.get_layer(candidate, pte.node_layer_id(child))
            descriptor = dict(
                candidate.agent_descriptors.get(assignment.child_id, {}) or {}
            )
            descriptor["profile"] = deepcopy(assignment.profile)
            candidate.agent_descriptors[assignment.child_id] = descriptor
            form_data = dict(
                child_layer.node_form.get(assignment.child_id, {}) or {}
            )
            form_data["profile"] = deepcopy(assignment.profile)
            child_layer.node_form[assignment.child_id] = form_data
        pte.touch_topology(candidate)
        return assignments

    def finalize(assignments, candidate) -> None:
        for assignment in assignments:
            descriptor = candidate.agent_descriptors[assignment.child_id]
            esc.rebase_agent_profile_state(
                prepared_registry,
                assignment.child_id,
                profile=descriptor.get("profile"),
                pathways=descriptor.get("pathways"),
                prompt_design=descriptor.get("agent_prompt_design"),
                self_termination_access=bool(
                    descriptor.get("self_termination_access", False)
                ),
                temporary_exit_access=bool(
                    descriptor.get("temporary_exit_access", False)
                ),
            )
        receipt = cpc.build_cluster_profile_import_receipt(
            event_id=event_id,
            filename=filename,
            profiles=profiles,
            assignments=assignments,
        )
        st.session_state[esc.CARD_STATE_REGISTRY_KEY] = prepared_registry[
            esc.CARD_STATE_REGISTRY_KEY
        ]
        for assignment in assignments:
            st.session_state.pop(
                f"agent_prompt_editor_status_{assignment.child_id}", None
            )
        _cluster_profile_import_receipts()[str(cluster_id)] = receipt

    _commit_topology_state_transaction(mutate, finalize=finalize)
    return _cluster_profile_import_receipts()[str(cluster_id)]


def _process_pending_cluster_profile_import_events() -> bool:
    """Consume queued upload events once; return True after a success."""

    events = _cluster_profile_import_events()
    if not events:
        return False
    rerun_requested = False
    for event_id, event in list(events.items()):
        events.pop(event_id, None)
        cluster_id = str(event.get("cluster_id", "") or "")
        if event.get("run_id") != _ensure_active_run_id():
            continue
        try:
            receipt = _import_cluster_profiles_transaction(
                cluster_id,
                bytes(event.get("content") or b""),
                filename=str(event.get("filename") or "profiles.csv"),
                event_id=str(event.get("event_id") or event_id),
            )
        except cpc.ClusterProfileCsvError as exc:
            _cluster_profile_import_receipts()[cluster_id] = {
                "ok": False,
                "message": exc.display_message,
            }
            continue
        except ValueError as exc:
            _cluster_profile_import_receipts()[cluster_id] = {
                "ok": False,
                "message": str(exc),
            }
            continue
        except Exception:
            logger.exception(
                "Cluster profile import failed for %s", cluster_id
            )
            _cluster_profile_import_receipts()[cluster_id] = {
                "ok": False,
                "message": (
                    "The profiles could not be imported. The topology and "
                    "every child profile are unchanged."
                ),
            }
            continue
        _queue_element_setup_feedback(receipt.summary_text)
        rerun_requested = True
    return rerun_requested


def _identity_drafts() -> dict[str, dict[str, Any]]:
    drafts = st.session_state.get(ELEMENT_IDENTITY_DRAFTS_KEY)
    if not isinstance(drafts, dict):
        drafts = {}
        st.session_state[ELEMENT_IDENTITY_DRAFTS_KEY] = drafts
    return drafts


def _identity_draft_for(
    element_id: str,
    element_kind: str,
    form_data: dict[str, Any],
) -> dict[str, Any]:
    drafts = _identity_drafts()
    source = _identity_fingerprint_payload(element_kind, form_data)
    source_fingerprint = _identity_fingerprint(element_kind, form_data)
    draft = drafts.get(str(element_id))
    if not isinstance(draft, dict) or draft.get("kind") != element_kind:
        draft = {
            "kind": element_kind,
            **source,
            "source_fingerprint": source_fingerprint,
            "dirty": False,
            "version": 0,
        }
        drafts[str(element_id)] = draft
    elif (
        draft.get("source_fingerprint") != source_fingerprint
        and not draft.get("dirty", False)
    ):
        draft.update(source)
        draft["source_fingerprint"] = source_fingerprint
        draft["version"] = int(draft.get("version", 0)) + 1
    return draft


def _identity_widget_key(element_id: str, version: int, field_name: str) -> str:
    return (
        f"element_identity_{_ensure_active_run_id()}_{element_id}_"
        f"{version}_{field_name}"
    )


def _identity_active_key(element_id: str) -> str:
    return f"element_identity_active_{_ensure_active_run_id()}_{element_id}"


def _activate_identity_card(active_key: str) -> None:
    st.session_state[active_key] = True


def _update_identity_draft_widget(
    element_id: str,
    field_name: str,
    widget_key: str,
) -> None:
    draft = _identity_drafts().get(str(element_id))
    if not isinstance(draft, dict):
        return
    value = st.session_state.get(widget_key, "")
    normalized = (
        normalize_agent_type(value)
        if field_name == "agent_type"
        else str(value or "")
    )
    if draft.get(field_name) != normalized:
        draft[field_name] = normalized
        draft["dirty"] = True


def _render_identity_narrative_field(
    element_id: str,
    element_kind: str,
    draft: dict[str, Any],
) -> None:
    """Render the public description with the shared identity draft callback."""
    version = int(draft.get("version", 0))
    is_cluster = element_kind == "cluster"
    is_generator = element_kind == "generator"
    narrative_key = _identity_widget_key(element_id, version, "narrative")
    st.text_area(
        "Shared public description" if is_cluster else "Public description",
        value=str(draft.get("narrative") or ""),
        height=100,
        key=narrative_key,
        on_change=_update_identity_draft_widget,
        args=(element_id, "narrative", narrative_key),
        placeholder=(
            "Seasonal warehouse workers in the regional labour market."
            if is_cluster
            else "Regional Safety Inspectorate"
            if is_generator
            else "Riverside Logistics — a regional warehouse employer."
        ),
        help=(
            "Shared external identity copied to every current child Agent."
            if is_cluster
            else "External identity visible to connected elements and used as "
            "the default outbound label. Responsibilities go in Role."
            if is_generator
            else "External identity visible to connected elements and used as "
            "the default outbound label."
        ),
    )


def _render_identity_card(
    element_id: str,
    element_kind: str,
    form_data: dict[str, Any],
    *,
    cluster_identity: dict[str, Any] | None = None,
    compact: bool = False,
    include_grounding: bool = False,
    current_label: str | None = None,
) -> None:
    """Render and independently save the first Design card."""

    draft = _identity_draft_for(element_id, element_kind, form_data)
    draft.setdefault("label", str(current_label or "").strip())
    grounding_state = None
    if include_grounding and element_kind == "agent":
        grounding_state = esc.ensure_agent_state(
            st.session_state, element_id,
            profile=form_data.get("profile", ""), pathways=form_data.get("pathways"),
            prompt_design=form_data.get("agent_prompt_design"),
            self_termination_access=bool(form_data.get("self_termination_access", False)),
            temporary_exit_access=bool(form_data.get("temporary_exit_access", False)),
        )
    version = int(draft.get("version", 0))
    is_cluster = element_kind == "cluster"
    is_generator = element_kind == "generator"
    title = "Shared identity" if is_cluster else "Identity"
    active_key = _identity_active_key(element_id)
    if active_key not in st.session_state:
        st.session_state[active_key] = True
    identity_active = bool(st.session_state.get(active_key, True))
    with st.container(border=not compact):
        st.markdown(
            f"**{title if compact else '1. ' + title}**",
            help=(
                "Define the shared public identity copied to current child Agents."
                if is_cluster
                else "Define the public identity used by this element."
            ),
        )
        if compact and (draft.get("dirty") or (
            grounding_state is not None and esc.preview_agent_identity_dirty(
                grounding_state, form_data.get("profile", ""), form_data.get("pathways")
            )
        )):
            st.caption("Unsaved changes")
        elif _identity_is_saved(element_id, element_kind, form_data):
            st.badge(
                "Identity saved",
                icon=":material/check_circle:",
                color="green",
            )
        if not identity_active:
            st.caption(
                "Identity saved"
                if _identity_is_saved(element_id, element_kind, form_data)
                else "Needs review"
            )
            st.button(
                "Edit shared identity" if is_cluster else "Edit identity",
                key=_identity_widget_key(element_id, version, "edit"),
                width="stretch",
                on_click=_activate_identity_card,
                args=(active_key,),
            )
            return
        if cluster_identity is not None:
            _render_cluster_identity_conflict(cluster_identity)

        label_key = _identity_widget_key(element_id, version, "label")
        st.text_input(
            "Label",
            value=str(draft.get("label") or ""),
            key=label_key,
            on_change=_update_identity_draft_widget,
            args=(element_id, "label", label_key),
            help=(
                "Saved element name shown above the marker on the canvas and "
                "in topology selectors. Blank keeps the current name; the "
                "element ID never changes."
            ),
        )

        if not is_generator:
            role_key = _identity_widget_key(element_id, version, "agent_type")
            st.text_input(
                "Shared agent role" if is_cluster else "Agent role",
                value=str(draft.get("agent_type") or ""),
                placeholder="employee" if is_cluster else "employer",
                key=role_key,
                on_change=_update_identity_draft_widget,
                args=(element_id, "agent_type", role_key),
                help=(
                    "Shared role category copied to current child Agents and used "
                    "for identity metadata and exposure grouping."
                    if is_cluster
                    else "Stable role category used for identity metadata, exposure "
                    "grouping, and runtime diagnostics."
                ),
            )

        _render_identity_narrative_field(element_id, element_kind, draft)
        if grounding_state is not None:
            esc.render_preview_agent_identity_fields(grounding_state, element_id)
            identity_error_slot = st.empty()
            if grounding_state.get("validation_error") and any(
                grounding_state.get(f"advanced_{name}_pending")
                for name in ("profile", "pathways")
            ):
                identity_error_slot.error(str(grounding_state["validation_error"]))
        save_identity = st.button(
            "Save shared identity" if is_cluster else "Save identity",
            key=_identity_widget_key(element_id, version, "save"),
            width="stretch",
        )

    if not save_identity:
        return
    identity_fields = {"narrative"}
    next_identity = {"narrative": str(draft.get("narrative") or "")}
    if not is_generator:
        identity_fields.add("agent_type")
        next_identity["agent_type"] = normalize_agent_type(
            draft.get("agent_type")
        )
    if grounding_state is not None:
        try:
            next_identity.update(esc.preview_agent_identity_candidate(grounding_state))
        except (TypeError, ValueError) as exc:
            identity_error_slot.error(str(exc))
            return
        identity_fields.update({"profile", "pathways"})
    next_label = str(draft.get("label") or "").strip()
    _, saved_form = _save_element_settings_transaction(
        element_id,
        next_identity,
        field_names=identity_fields,
        mark_runtime_saved=False,
        label=next_label or None,
    )
    if grounding_state is not None:
        esc.reconcile_preview_agent_save(
            grounding_state, profile=saved_form.get("profile"), pathways=saved_form.get("pathways"),
            prompt_design=saved_form.get("agent_prompt_design"),
            self_termination_access=bool(saved_form.get("self_termination_access", False)),
            temporary_exit_access=bool(saved_form.get("temporary_exit_access", False)),
        )
    _mark_identity_saved(element_id, element_kind, saved_form)
    draft.update(_identity_fingerprint_payload(element_kind, saved_form))
    draft["source_fingerprint"] = _identity_fingerprint(element_kind, saved_form)
    draft["label"] = next_label or str(current_label or "").strip()
    draft["dirty"] = False
    draft["version"] = version + 1
    _queue_element_setup_feedback(
        "Shared identity saved" if is_cluster else "Identity saved"
    )
    design_window_routing.refresh_app("identity_saved")


def _render_cluster_profile_import_receipt(cluster_id: str) -> None:
    receipts = st.session_state.get(CLUSTER_PROFILE_IMPORT_RECEIPTS_KEY)
    receipt = (
        receipts.get(str(cluster_id)) if isinstance(receipts, dict) else None
    )
    if receipt is None:
        return
    if isinstance(receipt, dict) and not receipt.get("ok", False):
        st.error(
            "**Profiles could not be imported**\n\n"
            f"{str(receipt.get('message') or 'The CSV file is invalid.')}\n\n"
            "No child profiles were changed. Remove the attachment to clear "
            "this message."
        )
        return
    if not isinstance(receipt, cpc.ClusterProfileImportReceipt):
        return
    st.badge(
        "Profiles imported",
        icon=":material/check_circle:",
        color="green",
    )
    st.caption(receipt.summary_text)
    with st.expander("Assignment details", expanded=False):
        assignment_rows = [
            {
                "Child agent": assignment.child_id,
                "Source CSV row": assignment.source_row,
                "Imported values": json.dumps(
                    assignment.profile, ensure_ascii=False
                ),
            }
            for assignment in receipt.assignments
        ]
        st.dataframe(assignment_rows, hide_index=True, width="stretch")
        type_rows = [
            {
                "Variable": name,
                "Observed types": ", ".join(types),
            }
            for name, types in receipt.column_types.items()
        ]
        st.dataframe(type_rows, hide_index=True, width="stretch")


def _render_cluster_profile_import_area(cluster_id: str, *, compact: bool = False) -> None:
    """Render the cluster-head CSV uploader outside every settings form."""

    topology_state = pte.hydrate_topology_editor_state(
        st.session_state.get(PLOTLY_TOPOLOGY_STATE_KEY)
    )
    child_count = 0
    if topology_state is not None and cluster_id in set(
        pte.node_by_id(topology_state)
    ):
        child_count = len(
            pte.child_agents_for_cluster(topology_state, cluster_id)
        )
    blocker = _cluster_profile_import_blocker()
    disabled = child_count == 0 or blocker is not None
    if child_count == 0:
        reason = "This cluster has no child agents yet."
    else:
        reason = blocker
    with st.expander(
        "Import child profiles (CSV)" if compact else (
            f"Child agent profiles · {child_count} "
            f"{'child' if child_count == 1 else 'children'}"
        ),
        expanded=False,
    ):
        st.caption(
            "Uploading replaces every child's profile, including unsaved profile edits."
            if compact else (
                "Uploading replaces every child's profile, including unsaved "
                "profile edits. Rows are assigned randomly and reused only when "
                "needed."
            )
        )
        if reason:
            st.caption(reason)
        st.file_uploader(
            "Import child profiles (CSV)",
            type="csv",
            key=_cluster_profile_uploader_key(cluster_id),
            on_change=_on_cluster_profile_upload_change,
            args=(str(cluster_id),),
            disabled=disabled,
            accept_multiple_files=False,
            help=(
                "Each column is a profile variable; each row supplies one profile. "
                "Numbers, booleans and JSON values are inferred; blank cells become null. "
                "Rows are assigned randomly and reused only when needed."
            ) if compact else (
                "Each column is a profile variable; each row supplies one "
                "profile. No agent ID is required. Example column → content: "
                "age → 34, income → 72000, employment_status → full_time, "
                "risk_tolerance → 0.65, is_manager → false. Numbers, true/false "
                "and JSON values are inferred; blank cells or null become null. "
                "Other values remain text. Rows are assigned randomly and reused "
                "only when needed."
            ),
        )
        _render_cluster_profile_import_receipt(cluster_id)


def _render_agent_element_setup_panel(
    panel_target: dict[str, Any],
    *,
    window_mode: bool = False,
) -> None:
    """Render one Agent editor from the freshly resolved panel target.

    ``window_mode`` is the Preview presentation seam: the full-width
    window supplies the remembered edit area and the staged runtime
    fields instead of the mounted selectbox and buffered form. Field
    names, widget keys, help texts, validation and the canonical save
    owner are identical in both presentations.
    """

    panel_layer = panel_target["active_layer"]
    element_id = str(panel_target["element_id"])
    descriptor = st.session_state.agent_descriptors.get(element_id)
    if descriptor is None:
        descriptor = {
            "id": element_id,
            "type": "agent",
            "narrative": "",
            "element_active": True,
            "memory_summarize": True,
            "memory_token_limit": AGENT_MEMORY_TOKEN_LIMIT_DEFAULT,
            "pathway_retention_limit": 60,
            "decomposition_query_limit": None,
            "profile": "",
            "pathways": None,
            "push_inactive_snapshots": DEFAULT_PUSH_INACTIVE_SNAPSHOTS,
            "abm_snapshot_access": "personal",
            "self_termination_access": False,
        }
        st.session_state.agent_descriptors[element_id] = descriptor

    form_data = panel_layer.node_form.get(
        element_id,
        _agent_form_defaults(descriptor),
    )
    if normalize_agent_type(form_data.get("agent_type")) is None:
        descriptor_agent_type = normalize_agent_type(descriptor.get("agent_type"))
        if descriptor_agent_type is not None:
            form_data = dict(form_data)
            form_data["agent_type"] = descriptor_agent_type

    save = False
    saved_settings_slot = None
    panel_container = (
        st.container(key=f"element_settings_panel_agent_{element_id}")
        if window_mode
        else st.container(
            border=True,
            height=ELEMENT_SETTINGS_PANEL_HEIGHT,
            key=f"element_settings_panel_agent_{element_id}",
        )
    )
    with panel_container:
        selected_settings_view = (
            _preview_element_settings_view(element_id)
            if window_mode
            else _render_element_settings_view_selector(element_id)
        )
        if selected_settings_view == ELEMENT_SETTINGS_VIEW_CONTRACT:
            # Window presentation: exactly one active editor — the
            # Identity card, or the one active design section.
            identity_editor_only = (
                window_mode and _element_window_identity_only(panel_target)
            )
            if not window_mode or identity_editor_only:
                _render_identity_card(
                    element_id,
                    "agent",
                    form_data,
                    compact=window_mode,
                    include_grounding=window_mode,
                    current_label=_layer_node_display_label(panel_layer, element_id),
                )
            if not identity_editor_only:
                _render_contract_editor_body(
                    panel_target["layer_idx"],
                    element_id,
                    active_section=(
                        _element_window_active_design_section(panel_target)
                        if window_mode
                        else None
                    ),
                )
        else:
            saved_settings_slot = st.empty()
            _render_saved_settings_badge(
                saved_settings_slot,
                element_id,
                "agent",
                form_data,
            )
            if window_mode:
                _render_element_window_runtime_fields(
                    "agent",
                    element_id,
                    form_data,
                    saved_settings_slot,
                )
            else:
                with st.form(f"agent_form_{element_id}", border=False):
                    retrieval_values = esc.render_pathway_runtime_fields(
                        form_data, key_for=lambda field: f"agent_runtime_{field}_{element_id}"
                    )
                    memory_col, limit_col = st.columns(2)
                    with memory_col:
                        memory_summarize = st.checkbox(
                            "Memory",
                            value=form_data.get("memory_summarize", True),
                            help=_AGENT_RUNTIME_FIELD_HELP["memory_summarize"],
                        )
                    with limit_col:
                        memory_token_limit = st.number_input(
                            "Memory limit (tokens)",
                            min_value=1,
                            step=1,
                            value=int(
                                form_data.get(
                                    "memory_token_limit",
                                    AGENT_MEMORY_TOKEN_LIMIT_DEFAULT,
                                )
                            ),
                            help=_AGENT_RUNTIME_FIELD_HELP["memory_token_limit"],
                        )
                    self_termination_access = st.checkbox(
                        "Self-termination",
                        value=bool(form_data.get("self_termination_access", False)),
                        help=_AGENT_RUNTIME_FIELD_HELP["self_termination_access"],
                    )
                    temporary_exit_access = st.checkbox(
                        "Temporary exit",
                        value=bool(form_data.get("temporary_exit_access", False)),
                        help=_AGENT_RUNTIME_FIELD_HELP["temporary_exit_access"],
                    )
                    current_abm_access = normalize_abm_snapshot_access(
                        form_data.get("abm_snapshot_access", "personal")
                    )
                    abm_snapshot_access = st.selectbox(
                        "Spatial data access",
                        options=list(ABM_SNAPSHOT_ACCESS_VALUES),
                        index=list(ABM_SNAPSHOT_ACCESS_VALUES).index(current_abm_access),
                        format_func=abm_snapshot_access_label,
                        key=f"agent_abm_snapshot_access_{element_id}",
                        help=_AGENT_RUNTIME_FIELD_HELP["abm_snapshot_access"],
                    )
                    save = st.form_submit_button(
                        "Save agent settings",
                        type="primary",
                        width="stretch",
                    )

    if not save:
        return
    next_form = {
        **retrieval_values,
        "memory_summarize": bool(memory_summarize),
        "memory_token_limit": int(memory_token_limit),
        "abm_snapshot_access": normalize_abm_snapshot_access(abm_snapshot_access),
        "self_termination_access": bool(self_termination_access),
        "temporary_exit_access": bool(temporary_exit_access),
    }
    _, form_data = _save_element_settings_transaction(
        element_id,
        next_form,
        field_names=set(next_form),
    )
    if saved_settings_slot is not None:
        _render_saved_settings_badge(
            saved_settings_slot,
            element_id,
            "agent",
            form_data,
        )
    _queue_element_setup_feedback("Agent settings saved")
    st.rerun()


def _render_generator_element_setup_panel(
    panel_target: dict[str, Any],
    *,
    window_mode: bool = False,
) -> None:
    """Render one Generator editor from the freshly resolved panel target.

    See ``_render_agent_element_setup_panel`` for the Preview
    ``window_mode`` presentation seam.
    """

    panel_layer = panel_target["active_layer"]
    element_id = str(panel_target["element_id"])
    descriptor = st.session_state.generator_descriptors.get(element_id)
    if descriptor is None:
        descriptor = {
            "id": element_id,
            "type": "generator",
            "narrative": "",
            "element_active": True,
            "contract": None,
            "abm_snapshot_access": "none",
        }
        st.session_state.generator_descriptors[element_id] = descriptor

    form_data = generator_form_defaults(
        panel_layer.node_form.get(element_id, descriptor)
    )
    save = False
    saved_settings_slot = None
    panel_container = (
        st.container(key=f"element_settings_panel_generator_{element_id}")
        if window_mode
        else st.container(
            border=True,
            height=ELEMENT_SETTINGS_PANEL_HEIGHT,
            key=f"element_settings_panel_generator_{element_id}",
        )
    )
    with panel_container:
        selected_settings_view = (
            _preview_element_settings_view(element_id)
            if window_mode
            else _render_element_settings_view_selector(element_id)
        )
        if selected_settings_view == ELEMENT_SETTINGS_VIEW_CONTRACT:
            if not window_mode:
                _render_identity_card(
                    element_id,
                    "generator",
                    form_data,
                    current_label=_layer_node_display_label(panel_layer, element_id),
                )
            _render_contract_editor_body(
                panel_target["layer_idx"],
                element_id,
                active_section="generator_design" if window_mode else None,
            )
        else:
            saved_settings_slot = st.empty()
            _render_saved_settings_badge(
                saved_settings_slot,
                element_id,
                "generator",
                form_data,
            )
            if window_mode:
                _render_element_window_runtime_fields(
                    "generator",
                    element_id,
                    form_data,
                    saved_settings_slot,
                )
            else:
                with st.form(f"generator_form_{element_id}", border=False):
                    element_active = st.checkbox(
                        "Generator is active",
                        value=form_data.get("element_active", True),
                        help=_GENERATOR_RUNTIME_FIELD_HELP["element_active"],
                    )
                    current_abm_access = normalize_generator_abm_access(
                        form_data.get("abm_snapshot_access", "none")
                    )
                    abm_snapshot_access = st.selectbox(
                        "Spatial data access",
                        options=list(GENERATOR_ABM_ACCESS_VALUES),
                        index=list(GENERATOR_ABM_ACCESS_VALUES).index(current_abm_access),
                        format_func=generator_abm_access_label,
                        key=f"generator_abm_snapshot_access_{element_id}",
                        help=_GENERATOR_RUNTIME_FIELD_HELP["abm_snapshot_access"],
                    )
                    save = st.form_submit_button(
                        "Save generator settings",
                        type="primary",
                        width="stretch",
                    )

    if not save:
        return
    next_form = {
        "element_active": bool(element_active),
        "abm_snapshot_access": normalize_generator_abm_access(
            abm_snapshot_access
        ),
    }
    _, form_data = _save_element_settings_transaction(
        element_id,
        next_form,
        field_names=set(next_form),
    )
    if saved_settings_slot is not None:
        _render_saved_settings_badge(
            saved_settings_slot,
            element_id,
            "generator",
            form_data,
        )
    _queue_element_setup_feedback("Generator settings saved")
    st.rerun()


def _render_cluster_element_setup_panel(
    panel_target: dict[str, Any],
    *,
    window_mode: bool = False,
) -> None:
    """Render one Cluster editor from the freshly resolved panel target.

    See ``_render_agent_element_setup_panel`` for the Preview
    ``window_mode`` presentation seam.
    """

    panel_layer = panel_target["active_layer"]
    element_id = str(panel_target["element_id"])
    cluster_identity = _cluster_child_identity_summary(panel_layer, element_id)
    form_data = cluster_from_defaults(panel_layer, element_id)
    save = False
    saved_settings_slot = None
    panel_container = (
        st.container(key=f"element_settings_panel_cluster_{element_id}")
        if window_mode
        else st.container(
            border=True,
            height=ELEMENT_SETTINGS_PANEL_HEIGHT,
            key=f"element_settings_panel_cluster_{element_id}",
        )
    )
    with panel_container:
        selected_settings_view = (
            _preview_element_settings_view(element_id)
            if window_mode
            else _render_element_settings_view_selector(element_id)
        )
        if selected_settings_view == ELEMENT_SETTINGS_VIEW_CONTRACT:
            identity_editor_only = (
                window_mode and _element_window_identity_only(panel_target)
            )
            if not window_mode or identity_editor_only:
                _render_identity_card(
                    element_id,
                    "cluster",
                    form_data,
                    cluster_identity=cluster_identity,
                    compact=window_mode,
                    current_label=_layer_node_display_label(panel_layer, element_id),
                )
            if not identity_editor_only:
                _render_cluster_profile_import_area(element_id, compact=window_mode)
                _render_contract_editor_body(
                    panel_target["layer_idx"],
                    element_id,
                    active_section=(
                        _element_window_active_design_section(panel_target)
                        if window_mode
                        else None
                    ),
                )
        else:
            saved_settings_slot = st.empty()
            _render_saved_settings_badge(
                saved_settings_slot,
                element_id,
                "cluster",
                form_data,
            )
            if window_mode:
                _render_element_window_runtime_fields(
                    "cluster",
                    element_id,
                    form_data,
                    saved_settings_slot,
                )
            else:
                with st.form(f"cluster_form_{element_id}", border=False):
                    retrieval_values = esc.render_pathway_runtime_fields(
                        form_data, key_for=lambda field: f"cluster_runtime_{field}_{element_id}"
                    )
                    memory_col, limit_col = st.columns(2)
                    with memory_col:
                        memory_summarize = st.checkbox(
                            "Memory",
                            value=form_data.get("memory_summarize", True),
                            help=_CLUSTER_RUNTIME_FIELD_HELP["memory_summarize"],
                        )
                    with limit_col:
                        memory_token_limit = st.number_input(
                            "Memory limit (tokens)",
                            min_value=1,
                            step=1,
                            value=int(
                                form_data.get(
                                    "memory_token_limit",
                                    AGENT_MEMORY_TOKEN_LIMIT_DEFAULT,
                                )
                            ),
                            help=_CLUSTER_RUNTIME_FIELD_HELP["memory_token_limit"],
                        )
                    self_termination_access = st.checkbox(
                        "Self-termination",
                        value=bool(form_data.get("self_termination_access", False)),
                        help=_CLUSTER_RUNTIME_FIELD_HELP["self_termination_access"],
                    )
                    temporary_exit_access = st.checkbox(
                        "Temporary exit",
                        value=bool(form_data.get("temporary_exit_access", False)),
                        help=_CLUSTER_RUNTIME_FIELD_HELP["temporary_exit_access"],
                    )
                    current_abm_access = normalize_abm_snapshot_access(
                        form_data.get("abm_snapshot_access", "personal")
                    )
                    abm_snapshot_access = st.selectbox(
                        "Spatial data access",
                        options=list(ABM_SNAPSHOT_ACCESS_VALUES),
                        index=list(ABM_SNAPSHOT_ACCESS_VALUES).index(current_abm_access),
                        format_func=abm_snapshot_access_label,
                        key=f"cluster_abm_snapshot_access_{element_id}",
                        help=_CLUSTER_RUNTIME_FIELD_HELP["abm_snapshot_access"],
                    )
                    save = st.form_submit_button(
                        "Save shared settings",
                        type="primary",
                        width="stretch",
                    )

    if not save:
        return
    prompt_draft = _normalize_cluster_prompt_draft(
        {
            **dict(form_data),
            "self_termination_access": bool(self_termination_access),
            "temporary_exit_access": bool(temporary_exit_access),
        }
    )
    next_form = {
        **retrieval_values,
        "memory_summarize": bool(memory_summarize),
        "memory_token_limit": int(memory_token_limit),
        "abm_snapshot_access": normalize_abm_snapshot_access(abm_snapshot_access),
        "self_termination_access": bool(self_termination_access),
        "temporary_exit_access": bool(temporary_exit_access),
        CLUSTER_PROMPT_DRAFT_KEY: prompt_draft,
    }
    child_count, form_data = _save_element_settings_transaction(
        element_id,
        next_form,
        field_names={
            "memory_summarize",
            "memory_token_limit",
            "pathway_retention_limit",
            "decomposition_query_limit",
            "abm_snapshot_access",
            "self_termination_access",
            "temporary_exit_access",
        },
    )
    if saved_settings_slot is not None:
        _render_saved_settings_badge(
            saved_settings_slot,
            element_id,
            "cluster",
            form_data,
        )
    if child_count:
        _queue_element_setup_feedback(
            f"Cluster settings saved for {child_count} child agents"
        )
    else:
        _queue_element_setup_feedback("Cluster settings saved")
    st.rerun()


@st.fragment
def _render_selected_element_setup_fragment(
    layer_idx: int,
    element_id: str,
) -> None:
    """Render the chosen Element Setup panel from current canonical state."""

    _guard_workspace_fragment()

    if _process_pending_cluster_profile_import_events():
        st.rerun()
    _drain_element_setup_feedback()
    panel_target = _resolve_element_settings_target(layer_idx, element_id)
    if panel_target is None:
        _clear_stale_element_settings_selection()
        st.rerun()
        return

    panel_layer = panel_target["active_layer"]
    if _is_cross_layer_synthetic(panel_layer):
        descriptor = st.session_state.agent_descriptors.get(
            element_id,
            st.session_state.generator_descriptors.get(element_id, {}),
        )
        render_read_only("Edit this element on its source layer.")
        st.caption(f"**ID:** {element_id}")
        st.caption(f"**Type:** {descriptor.get('type', 'unknown')}")
        narrative = descriptor.get("narrative", "")
        if narrative:
            st.caption(f"**Narrative:** {narrative[:120]}...")
        context = st.session_state.element_import_context.get(element_id, {})
        source_key = str(context.get("source_layer_key", "")).strip()
        if source_key:
            st.caption(f"**Source layer:** {source_key}")
        return

    element_setup_view.render_selected_element_setup_panel(
        panel_target,
        is_agent_identifier=_is_agent_identifier,
        is_generator_identifier=_is_generator_identifier,
        is_cluster_identifier=is_cluster_id,
        render_agent_panel=_render_agent_element_setup_panel,
        render_generator_panel=_render_generator_element_setup_panel,
        render_cluster_panel=_render_cluster_element_setup_panel,
    )


_TOPOLOGY_TOOLBOX_DYNAMIC_ROLLBACK_PREFIXES = (
    "contract_editor_buffer_",
    "contract_editor_buffer_version_",
    "contract_editor_replace_mode_",
    "contract_editor_status_",
    "element_settings_view_",
    "element_settings_view_choice_",
)


@dataclass
class _TopologyToolboxRollbackSnapshot:
    """One composite object graph copied at the start of a real action."""

    state: pte.TopologyEditorState
    session_values: dict[str, Any]
    rollback_keys: frozenset[str]
    widget_keys: frozenset[str]


def _topology_toolbox_widget_rollback_keys() -> frozenset[str]:
    excluded_suffixes = {"state", "notice", "chart"}
    return frozenset(
        f"{PLOTLY_TOPOLOGY_KEY_PREFIX}_{suffix}"
        for suffix in pte._WIDGET_KEY_SUFFIXES.values()
        if suffix not in excluded_suffixes
    )


def _topology_toolbox_rollback_keys(
    widget_keys: frozenset[str],
) -> frozenset[str]:
    fixed_keys = {
        PLOTLY_TOPOLOGY_STATE_KEY,
        "layer_",
        "agent_descriptors",
        "generator_descriptors",
        "element_import_context",
        "active_layer_idx",
        "collapsed_by_layer",
        "flow_state",
        "element_settings_selected_layer_idx",
        "element_settings_selected_element_id",
        "element_settings_element_picker",
        "element_settings_last_synced_option",
        ELEMENT_SETTINGS_PENDING_PICKER_SYNC_KEY,
        "contract_editor_active_element_id",
        "cross_layer_mount_guard",
        ELEMENT_SETTINGS_SAVE_RECEIPTS_KEY,
        esc.CARD_STATE_REGISTRY_KEY,
        TOPOLOGY_TOOLBOX_PENDING_WIDGET_ROLLBACK_KEY,
        *widget_keys,
    }
    fixed_keys.update(
        str(key)
        for key in st.session_state.keys()
        if str(key).startswith(_TOPOLOGY_TOOLBOX_DYNAMIC_ROLLBACK_PREFIXES)
    )
    return frozenset(fixed_keys)


def _capture_topology_toolbox_rollback_payload(
    state: pte.TopologyEditorState,
) -> _TopologyToolboxRollbackSnapshot:
    """Build a shallow composite; the transaction deep-copies it once."""

    widget_keys = _topology_toolbox_widget_rollback_keys()
    rollback_keys = _topology_toolbox_rollback_keys(widget_keys)
    return _TopologyToolboxRollbackSnapshot(
        state=state,
        session_values={
            key: st.session_state[key]
            for key in rollback_keys
            if key in st.session_state
        },
        rollback_keys=rollback_keys,
        widget_keys=widget_keys,
    )


def _current_dynamic_topology_rollback_keys() -> set[str]:
    return {
        str(key)
        for key in st.session_state.keys()
        if str(key).startswith(_TOPOLOGY_TOOLBOX_DYNAMIC_ROLLBACK_PREFIXES)
    }


def _restore_topology_toolbox_rollback_payload(
    state: pte.TopologyEditorState,
    snapshot: _TopologyToolboxRollbackSnapshot,
) -> None:
    """Restore canonical and mirror state, deferring instantiated widgets."""

    state.__dict__.clear()
    state.__dict__.update(snapshot.state.__dict__)
    all_rollback_keys = set(snapshot.rollback_keys)
    all_rollback_keys.update(_current_dynamic_topology_rollback_keys())
    for key in all_rollback_keys - set(snapshot.widget_keys):
        if key in snapshot.session_values:
            st.session_state[key] = snapshot.session_values[key]
        else:
            st.session_state.pop(key, None)
    st.session_state[TOPOLOGY_TOOLBOX_PENDING_WIDGET_ROLLBACK_KEY] = {
        key: {
            "present": key in snapshot.session_values,
            "value": snapshot.session_values.get(key),
        }
        for key in snapshot.widget_keys
    }
    st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = state


def _topology_toolbox_action_controller(
    state: pte.TopologyEditorState,
) -> LazyRollbackTransaction:
    """Create a copy-free controller for one possible toolbox action."""

    def _commit() -> None:
        current = pte.hydrate_topology_editor_state(
            st.session_state.get(PLOTLY_TOPOLOGY_STATE_KEY)
        )
        _commit_plotly_topology_to_interface_state(
            current or state,
            allow_empty_default=True,
        )

    def _on_commit_error(exc: Exception) -> None:
        logger.error(
            "Topology toolbox commit failed; restoring the pre-action state",
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        st.session_state[f"{PLOTLY_TOPOLOGY_KEY_PREFIX}_notice"] = {
            "level": "error",
            "message": (
                "The topology change could not be committed. "
                "The previous topology was restored."
            ),
        }

    return LazyRollbackTransaction(
        capture_payload=lambda: _capture_topology_toolbox_rollback_payload(state),
        commit_action=_commit,
        restore_payload=lambda snapshot: _restore_topology_toolbox_rollback_payload(
            state,
            snapshot,
        ),
        on_commit_error=_on_commit_error,
    )


def _topology_toolbox_action_hooks(
    state: pte.TopologyEditorState,
) -> pte.TopologyActionHooks:
    """Expose one lazy controller through the Plotly toolbox hook contract."""

    controller = _topology_toolbox_action_controller(state)
    return pte.TopologyActionHooks(
        begin=controller.begin,
        commit=controller.commit,
        rollback=controller.rollback,
    )


def _topology_toolbox_action_cover(slot):
    """The shared loading cover one toolbox fragment owns for its own run.

    Preview only: the Original layout keeps its current immediate feedback.
    The slot is the fragment's stable placeholder, present on every run, so
    painting the bridge marker never shifts later delta paths.
    """
    if st.session_state.get("simulation_dashboard_layout") != "Preview":
        return None
    return dashboard_transition_view.WorkspaceActionCover(
        slot, carry_request=_request_preview_workspace_replacement,
    )


def _commit_cluster_visibility_view(state: pte.TopologyEditorState) -> None:
    """Synchronize the presentation mirrors without a structural transaction."""
    index_by_id = _source_layer_idx_by_layer_id()
    next_collapsed = {
        index_by_id[int(layer_id)]: set(cluster_ids)
        for layer_id, cluster_ids in state.collapsed_by_layer.items()
        if int(layer_id) in index_by_id
    }
    # These assignments replace values; retaining the previous references is
    # sufficient for rollback and does not copy any part of the network.
    missing = object()
    keys = ("collapsed_by_layer", PLOTLY_TOPOLOGY_STATE_KEY)
    previous = {key: st.session_state.get(key, missing) for key in keys}
    try:
        st.session_state["collapsed_by_layer"] = next_collapsed
        st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = state
    except Exception:
        for key, value in previous.items():
            if value is missing:
                st.session_state.pop(key, None)
            else:
                st.session_state[key] = value
        raise


def _apply_pending_toolbox_widget_rollback() -> None:
    """Restore fragment widget buffers before any of them are instantiated."""

    pending = st.session_state.pop(
        TOPOLOGY_TOOLBOX_PENDING_WIDGET_ROLLBACK_KEY,
        None,
    )
    if not isinstance(pending, dict):
        return
    for key, payload in pending.items():
        if not isinstance(payload, dict):
            continue
        if bool(payload.get("present", False)):
            st.session_state[str(key)] = deepcopy(payload.get("value"))
        else:
            st.session_state.pop(str(key), None)


def _fresh_embedded_plotly_toolbox_state() -> pte.TopologyEditorState | None:
    """Hydrate the latest canonical topology for one toolbox fragment run."""

    _guard_workspace_fragment()

    state = pte.hydrate_topology_editor_state(
        st.session_state.get(PLOTLY_TOPOLOGY_STATE_KEY)
    )
    if state is None:
        state = _plotly_state_from_interface_layers()
    if not state.layer_:
        return None
    st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = state
    return state


@st.fragment
def _render_embedded_plotly_visibility_actions() -> None:
    """Rerender only staged layer visibility and its Apply action."""

    state = _fresh_embedded_plotly_toolbox_state()
    if state is None:
        return
    pte.render_layer_visibility_controls(
        st,
        state,
        key_prefix=PLOTLY_TOPOLOGY_KEY_PREFIX,
        action_hooks=_topology_toolbox_action_hooks(state),
    )
    st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = state


def _mount_embedded_plotly_visibility_actions(
    _st: Any,
    _state: pte.TopologyEditorState,
    _disabled: bool,
) -> None:
    """Mount the visibility micro-fragment in the toolbox layout slot."""

    _render_embedded_plotly_visibility_actions()


@st.fragment
def _render_embedded_plotly_edge_actions(topology_locked: bool) -> None:
    """Rerender only directed-edge staging and its batch action."""

    cover_slot = st.empty()
    state = _fresh_embedded_plotly_toolbox_state()
    if state is None:
        return
    topology_locked = bool(
        st.session_state.get("is_network_locked", topology_locked)
    )
    pte.render_edge_action_controls(
        st,
        state,
        key_prefix=PLOTLY_TOPOLOGY_KEY_PREFIX,
        disabled=topology_locked,
        action_hooks=_topology_toolbox_action_hooks(state),
        action_cover=_topology_toolbox_action_cover(cover_slot),
    )
    st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = state


def _mount_embedded_plotly_edge_actions(
    _st: Any,
    _state: pte.TopologyEditorState,
    disabled: bool,
) -> None:
    """Mount the Directed Edges micro-fragment in its toolbox slot."""

    _render_embedded_plotly_edge_actions(bool(disabled))


@st.fragment
def _render_embedded_plotly_removal_actions(topology_locked: bool) -> None:
    """Rerender only element and edge removal staging and actions."""

    cover_slot = st.empty()
    state = _fresh_embedded_plotly_toolbox_state()
    if state is None:
        return
    topology_locked = bool(
        st.session_state.get("is_network_locked", topology_locked)
    )
    pte.render_removal_action_controls(
        st,
        state,
        key_prefix=PLOTLY_TOPOLOGY_KEY_PREFIX,
        disabled=topology_locked,
        action_hooks=_topology_toolbox_action_hooks(state),
        action_cover=_topology_toolbox_action_cover(cover_slot),
    )
    st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = state


def _mount_embedded_plotly_removal_actions(
    _st: Any,
    _state: pte.TopologyEditorState,
    disabled: bool,
) -> None:
    """Mount the removal micro-fragment in its toolbox layout slot."""

    _render_embedded_plotly_removal_actions(bool(disabled))


@st.fragment
def _render_embedded_plotly_layer_actions(topology_locked: bool) -> None:
    """Rerender only Layer(s) selection and its structural actions."""

    # The loading-cover slot exists on every fragment run so filling it
    # never shifts the delta paths of the controls below.
    cover_slot = st.empty()
    state = _fresh_embedded_plotly_toolbox_state()
    if state is None:
        return
    topology_locked = bool(
        st.session_state.get("is_network_locked", topology_locked)
    )
    pte.render_layer_action_controls(
        st,
        state,
        key_prefix=PLOTLY_TOPOLOGY_KEY_PREFIX,
        disabled=topology_locked,
        action_hooks=_topology_toolbox_action_hooks(state),
        action_cover=_topology_toolbox_action_cover(cover_slot),
    )


def _mount_embedded_plotly_layer_actions(
    _st: Any,
    _state: pte.TopologyEditorState,
    disabled: bool,
) -> None:
    """Mount the nested Layer-action fragment in the toolbox layout slot."""

    _render_embedded_plotly_layer_actions(bool(disabled))


def _render_empty_add_layer(topology_locked: bool, cover=None) -> None:
    if st.button("Add Layer", width="stretch", disabled=topology_locked):
        # The first layer mounts directly with no rollback snapshot; the
        # cover still hides the empty workspace before that first mutation.
        if cover is not None:
            cover.show()
        # Mounting replaces these three session values. Keep their references
        # until the new flow is ready, then publish the first layer.
        guards = ("flow_state", "cross_layer_mount_guard", "layer_mount_guard")
        previous = {key: st.session_state[key] for key in guards if key in st.session_state}
        try:
            new_layer = layer_container(1)
            mount_layer_flow_state(new_layer)
        except Exception:
            logger.exception("First topology layer could not be mounted")
            for key in guards:
                if key in previous:
                    st.session_state[key] = previous[key]
                else:
                    st.session_state.pop(key, None)
            if cover is not None:
                cover.finish(carry=False)
            st.error("The first layer could not be added. Click Add Layer to try again.")
            return
        st.session_state.layer_ = [new_layer]
        st.session_state.active_layer_idx = 0
        st.session_state.pop(PLOTLY_TOPOLOGY_STATE_KEY, None)
        if cover is not None:
            # The full rerun below mounts the new workspace; keep one cover
            # over that rebuild instead of clearing back to the empty view.
            cover.finish(carry=True)
        st.rerun()


@st.fragment
def _render_embedded_plotly_toolbox(topology_locked: bool) -> None:
    """Render Toolbox controls without rerunning the surrounding workspace."""

    cover_slot = st.empty()
    _guard_workspace_fragment()

    _apply_pending_toolbox_widget_rollback()
    is_preview = st.session_state.get("simulation_dashboard_layout") == "Preview"
    if not _source_layers_from_interface():
        if is_preview:
            st.subheader("Layer view")
        if not is_preview:
            _render_empty_add_layer(topology_locked)
        st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = (
            _plotly_state_from_interface_layers()
        )
        return

    state = pte.hydrate_topology_editor_state(
        st.session_state.get(PLOTLY_TOPOLOGY_STATE_KEY)
    )
    if state is None:
        state = _plotly_state_from_interface_layers()
    st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = state

    topology_toolbox_view.render_embedded_topology_toolbox(
        st,
        state,
        key_prefix=PLOTLY_TOPOLOGY_KEY_PREFIX,
        disabled=topology_locked,
        show_reset=False,
        show_debug_edges=False,
        action_hooks=_topology_toolbox_action_hooks(state),
        action_cover=_topology_toolbox_action_cover(cover_slot),
        cluster_visibility_callback=_commit_cluster_visibility_view,
        full_rerun_on_view_change=True,
        visibility_renderer=_mount_embedded_plotly_visibility_actions,
        edge_action_renderer=_mount_embedded_plotly_edge_actions,
        removal_action_renderer=_mount_embedded_plotly_removal_actions,
        layer_action_renderer=_mount_embedded_plotly_layer_actions,
        show_add_layer=not is_preview,
    )
    st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = state


def _render_embedded_plotly_chart(state: pte.TopologyEditorState) -> None:
    html_reuse = None
    if st.session_state.get("simulation_dashboard_layout") == "Preview":
        if preview_static_chart.enabled(st.session_state):
            preview_static_chart.render_static_chart(
                st, state, identity=(
                    st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY),
                    st.session_state.get("active_run_id"), PLOTLY_TOPOLOGY_KEY_PREFIX,
                ),
            )
            _sync_element_settings_selection_from_plotly_state(state)
            return
        # Preview keeps one chart entry; only the full-app render right
        # after an explicit design-window Close may reuse it, and only for
        # exactly equal render inputs.
        html_reuse = pte.TopologyChartHtmlReuse(
            store=st.session_state,
            store_key=pew.CHART_HTML_CACHE_KEY,
            identity=(
                st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY),
                st.session_state.get("active_run_id"),
                PLOTLY_TOPOLOGY_KEY_PREFIX,
            ),
            allow_reuse=pew.consume_close_chart_reuse(st.session_state),
        )
    tcv.render_embedded_topology_plotly_chart(
        st,
        state,
        key_prefix=PLOTLY_TOPOLOGY_KEY_PREFIX,
        after_render=_sync_element_settings_selection_from_plotly_state,
        html_reuse=html_reuse,
    )


@st.fragment
def _render_topology_visualization_fragment() -> None:
    """Render the topology toolbar and visualization against current state."""

    cover_slot = st.empty()
    _guard_workspace_fragment()
    project_workspace_view._sync_worker_status(
        _ensure_simulation_project, _read_project_simulation_view,
        _simulation_run_is_nonterminal,
    )

    state = pte.hydrate_topology_editor_state(
        st.session_state.get(PLOTLY_TOPOLOGY_STATE_KEY)
    )
    if state is None:
        state = _plotly_state_from_interface_layers()
    is_preview = st.session_state.get("simulation_dashboard_layout") == "Preview"
    if is_preview:
        st.markdown("""<style>
        .st-key-topology_chart_toolbar [data-testid="stHorizontalBlock"] {flex-wrap:nowrap;align-items:center;}
        .st-key-topology_chart_toolbar [data-testid="stColumn"] {min-width:0 !important;}
        .st-key-topology_chart_toolbar [data-testid="stWidgetLabel"] p {
            white-space:normal !important;overflow:visible !important;
            text-overflow:clip !important;text-transform:none !important;
            letter-spacing:normal !important;
        }
        @media (max-width:900px) {
            .st-key-topology_chart_toolbar [data-testid="stHorizontalBlock"] {flex-wrap:wrap;}
            .st-key-topology_chart_toolbar [data-testid="stColumn"] {min-width:125px !important;}
        }
        </style>""", unsafe_allow_html=True)
        with st.container(key="topology_chart_toolbar"):
            sequence_col, static_col, add_col = st.columns([2, 1.3, 1.2], gap="small")
            with sequence_col:
                sequence_diagram_view = st.toggle("Sequence diagram view", key=TOPOLOGY_SEQUENCE_DIAGRAM_VIEW_KEY)
            with static_col:
                preview_static_chart.render_toggle(st)
            with add_col:
                blocked = bool(st.session_state.is_network_locked or st.session_state.get("simulation_headless_project_active"))
                if not _source_layers_from_interface():
                    _render_empty_add_layer(
                        blocked, cover=_topology_toolbox_action_cover(cover_slot),
                    )
                else:
                    st.session_state[PLOTLY_TOPOLOGY_STATE_KEY] = state
                    pte.render_add_layer_control(st, state, key_prefix=PLOTLY_TOPOLOGY_KEY_PREFIX,
                        disabled=blocked, action_hooks=_topology_toolbox_action_hooks(state),
                        action_cover=_topology_toolbox_action_cover(cover_slot))
    else:
        sequence_diagram_view = st.toggle(
            "Sequence diagram view",
            key=TOPOLOGY_SEQUENCE_DIAGRAM_VIEW_KEY,
            help=(
                "Switch between the interactive 3D topology and a Mermaid "
                "sequence view of every source layer and authored signaling "
                "edge. The 3D visibility controls do not limit the diagram."
            ),
        )
    if not _source_layers_from_interface():
        render_empty_state("No topology layers yet · use Add Layer above to begin." if is_preview
                           else "No topology layers yet · add a layer in the Toolbox to begin.")
        return
    if sequence_diagram_view:
        _render_embedded_mermaid_chart(state)
    else:
        _render_embedded_plotly_chart(state)


def _diagram_layer_pair_label(
    state: pte.TopologyEditorState,
    pair: tuple[int, int],
) -> str:
    layer_by_id = {int(layer.layer_id): layer for layer in state.layer_}

    def label(layer_id: int) -> str:
        layer = layer_by_id.get(int(layer_id))
        return (
            pte.layer_display_label(layer)
            if layer is not None
            else f"Layer {int(layer_id)}"
        )

    first, second = pair
    return label(first) if first == second else f"{label(first)} ↔ {label(second)}"


def _diagram_element_label(
    state: pte.TopologyEditorState,
    element_id: str,
) -> str:
    node = pte.node_by_id(state).get(str(element_id))
    if node is None:
        return str(element_id)
    layer_id = pte.node_layer_id(node)
    layer_by_id = {int(layer.layer_id): layer for layer in state.layer_}
    layer = layer_by_id.get(layer_id)
    layer_label = (
        pte.layer_display_label(layer)
        if layer is not None
        else f"Layer {layer_id}"
    )
    return f"{layer_label} · {pte.node_label(node)} · {element_id}"


def _diagram_pair_label(
    state: pte.TopologyEditorState,
    pair: tuple[str, str],
) -> str:
    first, second = pair
    first_label = _diagram_element_label(state, first).rsplit(" · ", 1)[0]
    second_label = _diagram_element_label(state, second).rsplit(" · ", 1)[0]
    return first_label if first == second else f"{first_label} ↔ {second_label}"


def _sanitize_diagram_choice(key: str, options: list[Any]) -> None:
    if options and st.session_state.get(key) not in options:
        st.session_state[key] = options[0]


def _render_embedded_mermaid_chart(state: pte.TopologyEditorState) -> None:
    scope_labels = (
        "Auto overview",
        "Layer pair",
        "Cluster pair",
        "Element",
    )
    scope_by_label = {
        "Auto overview": "auto",
        "Layer pair": "layer_pair",
        "Cluster pair": "cluster_pair",
        "Element": "element",
    }
    if st.session_state.get(TOPOLOGY_SEQUENCE_SCOPE_KEY) not in scope_labels:
        st.session_state[TOPOLOGY_SEQUENCE_SCOPE_KEY] = "Auto overview"

    layer_pair: tuple[int, int] | None = None
    owner_pair: tuple[str, str] | None = None
    element_id = ""
    control_columns = st.columns([1, 1.6, 2.2])
    with control_columns[0]:
        scope_label = st.selectbox(
            "Diagram detail",
            options=scope_labels,
            key=TOPOLOGY_SEQUENCE_SCOPE_KEY,
            help=(
                "Auto keeps small diagrams exact and summarizes dense ones. "
                "The other modes progressively inspect one layer pair, group "
                "pair, or element without changing the 3D topology."
            ),
        )
    scope = scope_by_label[scope_label]

    layer_pairs = list(topology_sequence_layer_pairs(state))
    if scope in {"layer_pair", "cluster_pair"} and layer_pairs:
        _sanitize_diagram_choice(TOPOLOGY_SEQUENCE_LAYER_PAIR_KEY, layer_pairs)
        with control_columns[1]:
            layer_pair = st.selectbox(
                "Layer pair",
                options=layer_pairs,
                key=TOPOLOGY_SEQUENCE_LAYER_PAIR_KEY,
                format_func=lambda pair: _diagram_layer_pair_label(state, pair),
            )

    if scope == "cluster_pair" and layer_pair is not None:
        owner_pairs = list(topology_sequence_owner_pairs(state, layer_pair))
        if owner_pairs:
            _sanitize_diagram_choice(
                TOPOLOGY_SEQUENCE_OWNER_PAIR_KEY,
                owner_pairs,
            )
            with control_columns[2]:
                owner_pair = st.selectbox(
                    "Cluster or element pair",
                    options=owner_pairs,
                    key=TOPOLOGY_SEQUENCE_OWNER_PAIR_KEY,
                    format_func=lambda pair: _diagram_pair_label(state, pair),
                )
    elif scope == "element":
        element_ids = list(topology_sequence_element_ids(state))
        if element_ids:
            _sanitize_diagram_choice(TOPOLOGY_SEQUENCE_ELEMENT_KEY, element_ids)
            with control_columns[1]:
                element_id = st.selectbox(
                    "Element",
                    options=element_ids,
                    key=TOPOLOGY_SEQUENCE_ELEMENT_KEY,
                    format_func=lambda value: _diagram_element_label(state, value),
                )

    request = MermaidRenderRequest(
        scope=scope,
        layer_pair=layer_pair,
        owner_pair=owner_pair,
        element_id=element_id,
    )
    preview = render_topology_sequence_mermaid(state, request)
    if preview.page_count > 1:
        page_key = f"{TOPOLOGY_SEQUENCE_PAGE_KEY_PREFIX}_{scope}"
        page_options = list(range(1, preview.page_count + 1))
        _sanitize_diagram_choice(page_key, page_options)
        page = st.selectbox(
            "Diagram page",
            options=page_options,
            key=page_key,
            format_func=lambda value: f"Page {value} of {preview.page_count}",
        )
        request = MermaidRenderRequest(
            scope=scope,
            layer_pair=layer_pair,
            owner_pair=owner_pair,
            element_id=element_id,
            page=page,
        )
    result = render_topology_sequence_mermaid(state, request)

    if result.represented_edge_count == 0:
        st.caption("No authored signaling connections match this diagram scope.")
    elif result.abstraction_level == "exact":
        if result.page_count == 1:
            st.caption(
                f"{result.represented_edge_count:,} authored connections shown exactly."
            )
        else:
            start = (result.page - 1) * request.message_budget + 1
            end = start + result.displayed_message_count - 1
            st.caption(
                f"Showing exact connections {start:,}–{end:,} of "
                f"{result.represented_edge_count:,}."
            )
    else:
        level_label = f"{result.abstraction_level}-level"
        caption = (
            f"{result.represented_edge_count:,} authored connections summarized "
            f"into {result.total_message_count:,} {level_label} messages."
        )
        if result.page_count > 1:
            caption += f" Showing page {result.page} of {result.page_count}."
        st.caption(caption)

    source = result.source
    tcv.mount_sequence_mermaid_source(
        st,
        source,
        logger=logger,
    )


def _project_publication_display_time(published_at: str) -> str:
    text = str(published_at or "").strip()
    if not text:
        return "unknown time"
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text
    return parsed.strftime("%d %b %Y %H:%M %Z").strip()


def _project_publication_caption(publication: NetworkPublication) -> str:
    pathway_label = (
        "Pathways included"
        if publication.pathways_included
        else "Profile-only network"
    )
    return (
        f"{publication.agent_count} agents · {pathway_label} · published "
        f"{_project_publication_display_time(publication.published_at)}"
    )


def _loaded_project_source_metadata(
    loaded: LoadedNetworkPublication,
) -> dict[str, Any]:
    publication = loaded.publication
    return {
        "project_id": publication.project_id,
        "project_name": publication.project_name,
        "revision": publication.revision,
        "published_at": publication.published_at,
        "publication_fingerprint": publication.publication_fingerprint,
        "artifact_sha256": publication.artifact_sha256,
        "agent_count": publication.agent_count,
        "pathways_included": publication.pathways_included,
    }


def _artifact_display_time(created_at: str) -> str:
    text = str(created_at or "").strip()
    if not text:
        return "unknown time"
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text
    return parsed.strftime("%d %b %Y %H:%M UTC")


def _artifact_option_label(record: Any) -> str:
    status = {"ready": "Ready", "draft": "Draft"}.get(record.status, "Unknown status")
    return (
        f"{record.name} · {status} · {_artifact_display_time(record.created_at)} · "
        f"{record.source_run_id or 'unknown source'}"
    )


_ARTIFACT_OPERATION_TITLES = {
    "create_project": "Project could not be created",
    "rename_project": "Project could not be renamed",
    "delete_project": "Project could not be deleted",
    "initialize_project": "A replacement project could not be created",
    "list_projects": "Simulation projects are unavailable",
    "discover_artifacts": "Saved artifacts are unavailable",
    "save_artifact": "Artifact could not be saved",
    "rename_artifact": "Artifact could not be renamed",
    "delete_artifact": "Artifact could not be deleted",
    "load_artifact": "Artifact could not be loaded",
    "restore_artifact": "Artifact could not be restored",
}


def _artifact_operation_error_copy(
    operation: str,
    error: Exception,
) -> tuple[str, str]:
    """Map repository failures to safe, actionable primary feedback."""

    title = _ARTIFACT_OPERATION_TITLES.get(
        operation,
        "Artifact operation could not be completed",
    )
    if isinstance(error, ArtifactConflictError):
        return title, "Choose a different unique name and try again."
    if isinstance(
        error,
        (
            ArtifactCorruptError,
            ArtifactIntegrityError,
            ArtifactUnsupportedVersionError,
            CheckpointError,
        ),
    ):
        return title, "The saved design is invalid or incomplete. Choose another artifact."
    if isinstance(
        error,
        (ArtifactNotFoundError, ArtifactProjectNotFoundError),
    ):
        return title, "Refresh the project list, select an available item, and try again."
    if isinstance(error, (ArtifactPathError, OSError)):
        return title, "Artifact storage is unavailable. Refresh the page and try again."
    if operation == "restore_artifact":
        return title, (
            "The current design was left unchanged. "
            "The saved design could not be applied to this session."
        )
    if isinstance(error, ArtifactNameValidationError):
        if operation in {"create_project", "rename_project"}:
            return title, "Enter a project name between 1 and 100 characters."
        if operation in {"save_artifact", "rename_artifact"}:
            return title, "Enter an artifact name between 1 and 100 characters."
    if isinstance(error, ArtifactValidationError):
        return title, "Review the current simulation design and try again."
    return title, "Refresh the page and try again."


def _render_artifact_operation_error(
    operation: str,
    error: Exception,
    *,
    target: Any | None = None,
) -> None:
    """Log complete diagnostics and render only approved primary copy."""

    logger.exception(
        "Simulation project or artifact operation failed: %s",
        operation,
    )
    title, guidance = _artifact_operation_error_copy(operation, error)
    render_issue("error", title, guidance, target=target)


def _set_simulation_project_notice(message: str, *, kind: str = "success") -> None:
    st.session_state[SIMULATION_PROJECT_NOTICE_KEY] = {
        "message": str(message),
        "kind": kind,
    }


def _render_simulation_project_notice() -> None:
    notice = st.session_state.pop(SIMULATION_PROJECT_NOTICE_KEY, None)
    if not isinstance(notice, dict):
        return
    message = str(notice.get("message") or "")
    kind = str(notice.get("kind") or "success")
    if kind == "success":
        toast_success(message)
        return
    severity = "error" if kind == "error" else "warning"
    render_issue(severity, "Simulation project update", message)


def _complete_committed_artifact_action(
    *,
    success_message: str,
    update_state: Callable[[], None],
    request_refresh: Callable[[], None] | None = None,
    notice_kind: str = "success",
) -> None:
    """Finish optional UI bookkeeping after a durable repository commit."""

    try:
        update_state()
        _set_simulation_project_notice(success_message, kind=notice_kind)
    except Exception:
        _render_committed_artifact_bookkeeping_failure(success_message)
        return
    if request_refresh is not None:
        request_refresh()
        return
    st.rerun()


def _render_committed_artifact_bookkeeping_failure(success_message: str) -> None:
    """Report a committed change without misclassifying UI-state failure."""

    logger.exception("Committed artifact action UI bookkeeping failed")
    toast_success(success_message)
    render_issue(
        "warning",
        "The saved change needs a refresh",
        "Refresh the page to synchronize the project controls.",
    )


def _require_idle_simulation_project(project_id: str | None) -> None:
    if project_id and _simulation_run_is_nonterminal(
        _read_project_simulation_view(project_id)
    ):
        raise ValueError(
            "Project switching is unavailable while this simulation is active."
        )


def _require_active_idle_simulation_project(project_id: str | None) -> None:
    if not project_id or project_id != st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY):
        raise ValueError("The active project changed. Reopen the project controls and try again.")
    if PENDING_PROJECT_SWITCH_KEY in st.session_state or PENDING_ARTIFACT_LOAD_KEY in st.session_state:
        raise ValueError("A workspace replacement is pending. Wait for it to finish.")
    if project_id not in {project.project_id for project in ARTIFACT_REPOSITORY.list_projects()}:
        raise ValueError("The active project was removed. Refresh the project controls.")
    _require_idle_simulation_project(project_id)


def _refresh_project_dialog_callback() -> None:
    """Only invoked from widget callbacks: named reruns are callback-only."""
    if st.session_state.get(project_popup.OPEN_KEY):
        # Metadata listings re-check their catalogue signature; only the
        # popup content redraws.
        project_popup.show_manager()
    if st.session_state.get("simulation_dashboard_layout") == "Preview":
        st.rerun(scope="app")
    st.rerun()


def _cancel_project_dialog_callback() -> None:
    """Return to the popup manager, or close a legacy native modal."""
    if st.session_state.get(project_popup.OPEN_KEY):
        project_popup.show_manager()
    # Legacy dialogs live in a separate event container. Refreshing only the
    # project panel leaves that native modal mounted after Cancel.
    st.rerun(scope="app")


def _store_project_dialog_error(operation: str, exc: Exception) -> None:
    logger.exception("Project dialog action failed: %s", operation)
    st.session_state["_simulation_project_dialog_error"] = _artifact_operation_error_copy(operation, exc)


def _render_project_dialog_error() -> None:
    error = st.session_state.pop("_simulation_project_dialog_error", None)
    if error is not None:
        render_issue("error", error[0], error[1])


def _committed_cleanup_problem(exc: Exception) -> bool:
    return getattr(exc, "committed", False) is True and hasattr(exc, "cleanup_paths")


def _submit_project_rename(project_id: str, name_key: str) -> None:
    try:
        _require_active_idle_simulation_project(project_id)
        ARTIFACT_REPOSITORY.rename_project(project_id, st.session_state.get(name_key, ""))
    except Exception as exc:
        _store_project_dialog_error("rename_project", exc)
        return
    _complete_committed_artifact_action(
        success_message="Simulation project renamed.", update_state=lambda: None,
        request_refresh=_refresh_project_dialog_callback,
    )


def _submit_artifact_rename(artifact_id: str, project_id: str, name_key: str) -> None:
    try:
        _require_active_idle_simulation_project(project_id)
        rename = getattr(ARTIFACT_REPOSITORY, "rename_artifact_metadata", None)
        if not callable(rename):
            st.session_state["_simulation_project_dialog_error"] = (
                "Metadata controls are unavailable", "Restart the application to enable metadata-only project controls.",
            )
            return
        rename(artifact_id, st.session_state.get(name_key, ""), expected_project_id=project_id)
    except Exception as exc:
        _store_project_dialog_error("rename_artifact", exc)
        return
    _complete_committed_artifact_action(
        success_message="Artifact renamed.", update_state=lambda: None,
        request_refresh=_refresh_project_dialog_callback,
    )


def _submit_artifact_delete(artifact_id: str, project_id: str, artifact_path: str) -> None:
    cleanup_problem = False
    try:
        _require_active_idle_simulation_project(project_id)
        ARTIFACT_REPOSITORY.delete_artifact(artifact_id, expected_project_id=project_id)
    except Exception as exc:
        if not _committed_cleanup_problem(exc):
            _store_project_dialog_error("delete_artifact", exc)
            return
        cleanup_problem = True
        logger.warning("Artifact deletion committed with cleanup remaining: %s", exc)
    def clear_deleted_state() -> None:
        st.session_state["artifact_catalog_selector"] = None
        if st.session_state.get("last_loaded_artifact_id") == artifact_id:
            st.session_state["last_loaded_artifact_id"] = None
        if st.session_state.get("last_saved_artifact_path") == artifact_path:
            st.session_state["last_saved_artifact_path"] = None
    _complete_committed_artifact_action(
        success_message=("Artifact deleted. Some staged files still need cleanup." if cleanup_problem else "Artifact deleted."),
        notice_kind="warning" if cleanup_problem else "success",
        update_state=clear_deleted_state, request_refresh=_refresh_project_dialog_callback,
    )


def _queue_simulation_project_switch(project_id: str) -> None:
    if project_id != st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY):
        project_popup.close()
        st.session_state[PENDING_PROJECT_SWITCH_KEY] = project_id


def _apply_pending_simulation_project_switch() -> None:
    """Validate and commit a project transition before bootstrap or widgets."""
    destination = st.session_state.pop(PENDING_PROJECT_SWITCH_KEY, None)
    if destination is None:
        return
    previous = st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY)
    if destination == previous:
        st.session_state[SIMULATION_PROJECT_SELECTOR_KEY] = previous
        return
    try:
        projects = ARTIFACT_REPOSITORY.list_projects()
        if destination not in {project.project_id for project in projects}:
            raise ValueError("The selected simulation project is no longer available.")
        _require_idle_simulation_project(previous)
    except Exception:
        logger.exception("Simulation project switch could not be committed")
        st.session_state[SIMULATION_PROJECT_SELECTOR_KEY] = previous
        _set_simulation_project_notice(
            "Project could not be changed. Check the simulation status and try again.",
            kind="warning",
        )
        return
    clear_project_workspace(st.session_state)
    st.session_state[ACTIVE_SIMULATION_PROJECT_KEY] = destination
    st.session_state[SIMULATION_PROJECT_SELECTOR_KEY] = destination
    _request_preview_workspace_replacement()


def _request_preview_workspace_replacement() -> None:
    if st.session_state.get("simulation_dashboard_layout") == "Preview":
        dashboard_transition_view.request_replacement(st.session_state)


def _active_simulation_project_name() -> str:
    """Display name of the open project, or empty when it cannot be read."""
    try:
        projects = ARTIFACT_REPOSITORY.list_projects()
    except Exception:
        logger.exception("Active project name could not be read")
        return ""
    active_id = st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY)
    # Before the first _ensure_simulation_project() call, the first project is
    # the one that becomes active.
    active = next((project for project in projects if project.project_id == active_id), None)
    if active is None and projects:
        active = projects[0]
    return active.name if active is not None else ""


def _render_simulation_engine_title() -> None:
    project_name = _active_simulation_project_name()
    suffix = (
        f'<span class="simulation-engine-project-name">{html.escape(project_name)}</span>'
        if project_name else ""
    )
    st.markdown(f"<h1>Simulation Engine{suffix}</h1>", unsafe_allow_html=True)


def _ensure_simulation_project():
    projects = ARTIFACT_REPOSITORY.list_projects()
    if not projects:
        ARTIFACT_REPOSITORY.create_project("Untitled Project")
        projects = ARTIFACT_REPOSITORY.list_projects()
    project_ids = {project.project_id for project in projects}
    active_id = st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY)
    if active_id not in project_ids:
        if active_id is not None:
            _require_idle_simulation_project(active_id)
            _queue_simulation_project_switch(projects[0].project_id)
            st.rerun(scope="app")
        active_id = projects[0].project_id
        st.session_state[ACTIVE_SIMULATION_PROJECT_KEY] = active_id
    if st.session_state.get(SIMULATION_PROJECT_SELECTOR_KEY) not in project_ids:
        st.session_state[SIMULATION_PROJECT_SELECTOR_KEY] = active_id
    return projects


@project_popup.action_dialog("Create Simulation Project", width="small")
def _create_simulation_project_dialog(project_id: str | None = None) -> None:
    with project_popup.form("create_simulation_project_form", clear_on_submit=False):
        name = st.text_input("Project name", max_chars=100, key="project_popup_new_name")
        submitted = project_popup.submit_button("Create project", width="stretch")
    if not submitted:
        return
    try:
        _require_active_idle_simulation_project(project_id or st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY))
        project = ARTIFACT_REPOSITORY.create_project(name)
    except Exception as exc:
        _render_artifact_operation_error("create_project", exc)
        return

    def _select_created_project() -> None:
        _queue_simulation_project_switch(project.project_id)

    _complete_committed_artifact_action(
        success_message="Simulation project created.",
        update_state=_select_created_project,
    )


@project_popup.action_dialog("Rename Simulation Project", width="small")
def _rename_simulation_project_dialog(project_id: str, current_name: str) -> None:
    _render_project_dialog_error()
    with project_popup.form(f"rename_simulation_project_form_{project_id}"):
        name = st.text_input(
            "Project name",
            value=current_name,
            max_chars=100,
            key=f"rename_simulation_project_name_{project_id}",
        )
        project_popup.submit_button(
            "Save", width="stretch", on_click=_submit_project_rename,
            args=(project_id, f"rename_simulation_project_name_{project_id}"),
        )


@project_popup.action_dialog("Permanently delete project?", width="small")
def _delete_simulation_project_dialog(
    project_id: str,
    project_name: str,
    artifact_count: int,
) -> None:
    noun = "artifact" if artifact_count == 1 else "artifacts"
    st.warning(
        f"{project_name} contains {artifact_count} {noun}. The project and all "
        "its saved artifacts will be permanently deleted."
    )
    confirmation = st.text_input(
        f'Type "{project_name}" to confirm',
        key=f"delete_simulation_project_confirmation_{project_id}",
    )
    cancel_col, delete_col = st.columns(2)
    cancel_col.button("Cancel", width="stretch", on_click=_cancel_project_dialog_callback)
    if delete_col.button(
        "Delete project",
        type="primary",
        width="stretch",
        disabled=confirmation != project_name,
        key=f"confirm_delete_simulation_project_{project_id}",
    ):
        try:
            _require_active_idle_simulation_project(project_id)
            current = next((p for p in ARTIFACT_REPOSITORY.list_projects() if p.project_id == project_id), None)
            if confirmation != project_name or current is None or current.name != project_name:
                raise ValueError("The project changed. Reopen the delete dialog and confirm again.")
            ARTIFACT_REPOSITORY.delete_project(project_id)
        except Exception as exc:
            if not _committed_cleanup_problem(exc):
                _render_artifact_operation_error("delete_project", exc)
                return
            logger.warning("Project deletion committed with cleanup remaining: %s", exc)
            cleanup_problem = True
        else:
            cleanup_problem = False

        try:
            remaining = ARTIFACT_REPOSITORY.list_projects()
            fallback = (
                remaining[0]
                if remaining
                else ARTIFACT_REPOSITORY.create_project("Untitled Project")
            )
        except Exception as exc:
            toast_success("Simulation project deleted.")
            if cleanup_problem:
                render_issue("warning", "Deletion completed", "Some staged files still need cleanup.")
            _render_artifact_operation_error("initialize_project", exc)
            return

        def _select_fallback_project() -> None:
            _queue_simulation_project_switch(fallback.project_id)

        _complete_committed_artifact_action(
            success_message=("Simulation project deleted. Some staged files still need cleanup." if cleanup_problem else "Simulation project deleted."),
            notice_kind="warning" if cleanup_problem else "success",
            update_state=_select_fallback_project,
        )


@project_popup.action_dialog("Rename artifact", width="small")
def _rename_artifact_dialog(artifact_id: str, current_name: str, project_id: str) -> None:
    _render_project_dialog_error()
    with project_popup.form(f"rename_artifact_form_{artifact_id}"):
        name = st.text_input(
            "Artifact name",
            value=current_name,
            max_chars=100,
            key=f"rename_artifact_name_{artifact_id}",
        )
        project_popup.submit_button(
            "Save", width="stretch", on_click=_submit_artifact_rename,
            args=(artifact_id, project_id, f"rename_artifact_name_{artifact_id}"),
        )


@project_popup.action_dialog("Delete artifact?", width="small")
def _delete_artifact_dialog(
    artifact_id: str,
    artifact_name: str,
    artifact_path: str,
    project_id: str,
) -> None:
    _render_project_dialog_error()
    st.warning(
        f'"{artifact_name}" will be permanently deleted. The design currently '
        "open in the workspace will not be changed."
    )
    cancel_col, delete_col = st.columns(2)
    cancel_col.button("Cancel", width="stretch", on_click=_cancel_project_dialog_callback)
    delete_col.button(
        "Delete",
        type="primary",
        width="stretch",
        key=f"confirm_delete_artifact_{artifact_id}",
        on_click=_submit_artifact_delete, args=(artifact_id, project_id, artifact_path),
    )


def _default_artifact_name() -> str:
    simulation_type = str(
        st.session_state.get("simulation_type")
        or st.session_state.get("locked_simulation_type")
        or "Simulation"
    )
    return (
        f"{simulation_type} design · "
        f"{datetime.now().strftime('%d %b %Y %H:%M:%S')}"
    )


def _default_run_artifact_name() -> str:
    return f"Run settings · {datetime.now().strftime('%d %b %Y %H:%M:%S')} · {uuid4().hex[:8]}"


def _render_artifact_save(
    project_id: str, *, run_active: bool = False,
    on_saved: Callable[[], None] | None = None,
) -> None:
    st.markdown("**Save the current simulation design**")
    artifact_name_key = f"simulation_artifact_name_{project_id}"
    if st.session_state.pop(ARTIFACT_NAME_RESET_KEY, None) == project_id:
        st.session_state.pop(artifact_name_key, None)
        project_popup.forget_field(artifact_name_key)
    name_col, save_col = st.columns([3, 1])
    with name_col:
        artifact_name = st.text_input(
            "Artifact name",
            value=_default_artifact_name(),
            max_chars=100,
            key=artifact_name_key,
        )
    with save_col:
        st.write("")
        save_clicked = st.button(
            "Save",
            width="stretch",
            key="save_artifact_btn",
            disabled=(
                run_active
                or not bool(list(st.session_state.get("layer_", []) or []))
            ),
        )
    if not save_clicked:
        return
    try:
        _require_active_idle_simulation_project(project_id)
        record = _save_current_simulation_design_artifact(
            project_id=project_id,
            name=artifact_name,
        )
    except Exception as exc:
        _render_artifact_operation_error("save_artifact", exc)
        return

    def _record_saved_artifact_state() -> None:
        st.session_state.last_saved_artifact_path = str(record.path.resolve())
        st.session_state[ARTIFACT_NAME_RESET_KEY] = project_id

    _complete_committed_artifact_action(
        success_message="Simulation artifact saved.",
        update_state=_record_saved_artifact_state,
        request_refresh=on_saved,
    )


def _render_saved_artifact_loader(
    project_id: str,
    *,
    run_active: bool = False,
    use_summary_cache: bool = False,
    on_saved: Callable[[], None] | None = None,
) -> None:
    metadata_listing = getattr(ARTIFACT_REPOSITORY, "list_metadata", None)
    if not callable(metadata_listing):
        render_issue("warning", "Saved metadata is unavailable", "Restart the application to enable metadata-only project controls.")
        return
    _render_artifact_save(project_id, run_active=run_active, on_saved=on_saved)
    force_refresh = st.button(
        "Refresh checkpoints", key="refresh_saved_checkpoints_btn", disabled=run_active,
        help="Refresh saved checkpoint metadata without checking full contents.",
    )
    try:
        cache = st.session_state.setdefault(project_workspace_view.SUMMARY_CACHE_KEY, {}) if use_summary_cache else None
        catalog = metadata_listing(project_id, cache=cache, force_refresh=force_refresh)
    except Exception as exc:
        _render_artifact_operation_error("discover_artifacts", exc)
        render_empty_state("Saved artifacts are temporarily unavailable.")
        return
    records_by_id = {record.artifact_id: record for record in catalog.records}
    artifact_options = list(records_by_id)
    current_selection = st.session_state.get("artifact_catalog_selector")
    if current_selection not in artifact_options:
        st.session_state.artifact_catalog_selector = None

    selected_id = st.selectbox(
        "Saved artifacts",
        options=artifact_options,
        index=None,
        format_func=lambda artifact_id: _artifact_option_label(
            records_by_id[artifact_id]
        ),
        key="artifact_catalog_selector",
        placeholder="Select a saved artifact",
        disabled=run_active or not artifact_options,
        help=(
            "Load a saved Simulation Design artifact from the active project."
        ),
    )
    if not artifact_options:
        render_empty_state("No saved artifacts in this project yet.")

    # In the popup these callbacks open the form view (content rerun only).
    rename_view = delete_view = {}
    if selected_id in records_by_id:
        selected = records_by_id[selected_id]
        rename_view = _rename_artifact_dialog.trigger(selected.artifact_id, selected.name, project_id)
        delete_view = _delete_artifact_dialog.trigger(
            selected.artifact_id, selected.name, str(selected.path), project_id,
        )
    load_col, rename_col, delete_col = st.columns(3)
    with load_col:
        load_clicked = st.button(
            "Load artifact",
            width="stretch",
            key="load_saved_artifact_btn",
            disabled=run_active or selected_id is None,
        )
    with rename_col:
        rename_clicked = st.button(
            "Rename",
            width="stretch",
            key="rename_saved_artifact_btn",
            disabled=run_active or selected_id is None,
            **rename_view,
        )
    with delete_col:
        delete_clicked = st.button(
            "Delete",
            width="stretch",
            key="delete_saved_artifact_btn",
            disabled=run_active or selected_id is None,
            **delete_view,
        )

    # Present on every run so filling it never shifts later elements.
    load_bridge = st.empty()

    if rename_clicked and selected_id in records_by_id:
        selected = records_by_id[selected_id]
        _rename_artifact_dialog(selected.artifact_id, selected.name, project_id)

    if delete_clicked and selected_id in records_by_id:
        selected = records_by_id[selected_id]
        _delete_artifact_dialog(
            selected.artifact_id,
            selected.name,
            str(selected.path),
            project_id,
        )

    if load_clicked and selected_id in records_by_id:
        if st.session_state.get("simulation_dashboard_layout") == "Preview":
            # Cover the workspace, and the open popup in front of it, while
            # the artifact is read and validated; sent first, so it reaches
            # the browser before the full rerun.
            dashboard_transition_view.signal_replacement(
                load_bridge, popup=bool(st.session_state.get(project_popup.OPEN_KEY)),
            )
        try:
            _require_active_idle_simulation_project(project_id)
        except Exception as exc:
            load_bridge.empty()
            _render_artifact_operation_error("load_artifact", exc)
        else:
            # Defer the session restore to the top of the next run, before any
            # widget is instantiated: applying it here would write widget-keyed
            # session state after those widgets already exist, which Streamlit
            # rejects with StreamlitAPIException.
            st.session_state[PENDING_ARTIFACT_LOAD_KEY] = {
                "project_id": project_id, "artifact_id": selected_id,
            }
            st.rerun()


def _apply_project_network_import(selected_project_id, token, *, use_publication_cache=False, deferred=False):
    metadata_listing = project_publication_reader.list_network_publication_metadata
    if st.session_state.get("is_network_locked"):
        _set_simulation_project_notice("Unlock Network Design before importing a network.", kind="warning")
        return
    try:
        _require_active_idle_simulation_project(st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY))
    except Exception:
        _set_simulation_project_notice("Network import is unavailable while run status cannot be confirmed idle.", kind="warning")
        return
    replacement_started = False
    try:
        loaded = load_network_publication(
            selected_project_id, expected_revision=token["revision"],
            expected_fingerprint=token["fingerprint"], expected_root=token["root"],
        )
        def finalize_import() -> None:
            # Native cleanup/reconciliation prunes these existing owners
            # in place. Detach just these JSON-safe maps so rollback keeps
            # their original contents without copying the entire session.
            mutable_owners = (
                ELEMENT_SETTINGS_SAVE_RECEIPTS_KEY, ELEMENT_IDENTITY_SAVE_RECEIPTS_KEY,
                ELEMENT_IDENTITY_DRAFTS_KEY, CLUSTER_PROFILE_IMPORT_RECEIPTS_KEY,
                CLUSTER_PROFILE_IMPORT_EVENTS_KEY,
            )
            detached_owners = deepcopy({
                key: st.session_state[key] for key in mutable_owners if key in st.session_state
            })
            for key, value in detached_owners.items():
                st.session_state[key] = value
            imported_state = _plotly_state_from_interface_layers()
            _commit_plotly_topology_to_interface_state(imported_state, allow_empty_default=True)
            _seed_element_settings_receipts_from_session()
        replacement_started = True
        replace_project_network_session(
            st.session_state,
            payload=loaded.payload,
            source_metadata=_loaded_project_source_metadata(loaded),
            resolver=resolve_unified_network_json,
            mount_first_layer=mount_layer_flow_state,
            manual_layout_factory=ManualLayout,
            new_run_id=_new_interface_run_id,
            finalize=finalize_import,
        )
    except Exception:
        logger.exception("Project network import failed")
        if deferred:
            _set_simulation_project_notice("Project network could not be loaded. The current workspace was left unchanged. Review the publication and try again.", kind="error")
        try:
            refreshed = metadata_listing(
                cache=project_workspace_view.publication_cache() if use_publication_cache else None,
                force_refresh=True,
            )
            fresh_selected = next((p for p in refreshed.publications if p.project_id == selected_project_id), None)
            project_workspace_view.publication_selection_token(
                st.session_state, root=refreshed.project_root, publication=fresh_selected,
            )
            if fresh_selected is not None:
                st.caption(f"Available publication: {fresh_selected.option_label}")
        except Exception:
            st.session_state.pop(project_workspace_view.PUBLICATION_SELECTION_TOKEN_KEY, None)
        if replacement_started:
            # Native rollback restores user-key values, but removing old
            # dynamic widget keys also drops their Streamlit bindings.
            # Remount the restored workspace through a controlled app run;
            # the durable notice survives and Import is never queued again.
            _set_simulation_project_notice(
                "Project network could not be loaded. The current workspace was left unchanged. Review the publication and click Import Network again.",
                kind="error",
            )
            st.rerun(scope="app")
        render_issue(
            "error",
            "Project network could not be loaded",
            "Review the refreshed publication, then click Import Network again. The current workspace was left unchanged.",
        )
    else:
        project_popup.close()
        toast_success("Project network loaded")
        # The rerun mounts the entire replaced workspace (topology, Plotly
        # chart, Elements panel); Preview covers that rebuild like an
        # artifact load, from the bootstrap bridge until the workspace
        # wrapper sends its own cover.
        _request_preview_workspace_replacement()
        st.rerun()


def _render_project_network_loader(
    topology_locked: bool,
    *,
    run_active: bool = False,
    use_publication_cache: bool = False,
) -> None:
    metadata_listing = getattr(project_publication_reader, "list_network_publication_metadata", None)
    if not callable(metadata_listing) or not callable(getattr(project_workspace_view, "publication_selection_token", None)):
        render_issue("warning", "Published metadata is unavailable", "Restart the application to enable metadata-only project controls.")
        return
    simulation_project_id = st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY)
    try:
        catalog = metadata_listing(
            cache=project_workspace_view.publication_cache() if use_publication_cache else None,
            force_refresh=project_workspace_view.consume_publication_refresh(),
        )
    except Exception:
        logger.exception("Published network metadata could not be read")
        render_issue("warning", "Published metadata is unavailable", "Refresh the project controls and try again.")
        return
    publications_by_id = {
        publication.project_id: publication
        for publication in catalog.publications
    }
    project_options = list(publications_by_id)
    current_selection = st.session_state.get("project_network_selector")
    if current_selection not in project_options:
        st.session_state.project_network_selector = None
    else:
        # The stable widget key outlives revision/name label changes. Explicit
        # state sends the fresh label to the client without replacing its
        # separately saved, pre-click publication freshness token.
        st.session_state["project_network_selector"] = current_selection

    selected_project_id = st.selectbox(
        "Published Project Network",
        options=project_options,
        index=None,
        format_func=lambda project_id: publications_by_id[project_id].option_label,
        key="project_network_selector",
        placeholder="Select a published project",
        disabled=run_active or topology_locked or not project_options,
        help=(
            "Load the selected unified Network publication from a "
            "pre-simulation project."
        ),
    )
    if selected_project_id in publications_by_id:
        st.caption(
            _project_publication_caption(
                publications_by_id[selected_project_id]
            )
        )
    elif not catalog.project_root.is_dir():
        render_empty_state(
            "No pre-simulation project folder was found. Open or create a "
            "project, then refresh."
        )
    elif not project_options:
        render_empty_state("No published project networks are available yet.")

    load_col, refresh_col = st.columns(2)
    with load_col:
        load_clicked = st.button(
            "Import Network",
            width="stretch",
            key="load_project_network_btn",
            disabled=(
                run_active or topology_locked or selected_project_id is None
            ),
        )
    with refresh_col:
        refresh_clicked = st.button(
            "Refresh Networks",
            width="stretch",
            key="refresh_project_networks_btn",
            on_click=project_workspace_view.request_publication_refresh,
            help="Refresh publication metadata without checking network contents.",
        )

    # Present on every run so filling it never shifts later elements.
    import_bridge = st.empty()

    selected = publications_by_id.get(selected_project_id)
    token = project_workspace_view.publication_selection_token(
        st.session_state, root=catalog.project_root, publication=selected, importing=load_clicked,
    )

    if load_clicked and selected_project_id is not None:
        try:
            if run_active or topology_locked or st.session_state.get("is_network_locked"):
                raise ValueError("Project network import is unavailable.")
            _require_active_idle_simulation_project(simulation_project_id)
            if token is None:
                project_workspace_view.publication_selection_token(
                    st.session_state, root=catalog.project_root, publication=selected,
                )
                render_issue("warning", "Review the publication selection", "Review the available publication, then click Import Network again.")
                load_clicked = False
        except Exception as exc:
            logger.warning("Project network import refused: %s", exc)
            render_issue(
                "warning",
                "Project network import is unavailable",
                "Unlock Network Design and wait for any active simulation to "
                "finish, then try again.",
            )
            load_clicked = False

    if load_clicked and selected_project_id is not None:
        if st.session_state.get(project_popup.OPEN_KEY):
            if st.session_state.get("simulation_dashboard_layout") == "Preview":
                # The click passed validation; the queued run reads, validates
                # and replaces the network before any widget mounts. Cover
                # the popup (and the workspace behind it) from this click.
                # The yield lets the marker reach the browser before the
                # immediate rerun discards unflushed output.
                dashboard_transition_view.signal_replacement(
                    import_bridge, popup=True, before_rerun=True,
                )
            st.session_state[project_popup.NETWORK_IMPORT_KEY] = {
                "project_id": simulation_project_id,
                "publication_id": selected_project_id,
                "token": dict(token),
            }
            st.rerun(scope="app")
        if st.session_state.get("simulation_dashboard_layout") == "Preview":
            # Applied inline in this run: cover the workspace while the
            # publication is read, validated and committed; the import's own
            # work gives the marker time to reach the browser.
            dashboard_transition_view.signal_replacement(import_bridge)
        _apply_project_network_import(selected_project_id, token, use_publication_cache=use_publication_cache)
        # A successful import reruns above, so only a refused or failed one
        # returns; release the cover so its notice shows immediately.
        import_bridge.empty()

    loaded_source = st.session_state.get(LOADED_PROJECT_NETWORK_STATE_KEY)
    if isinstance(loaded_source, dict):
        st.markdown("**Current workspace source**")
        pathway_label = (
            "Pathways included"
            if loaded_source.get("pathways_included")
            else "Profile-only network"
        )
        st.caption(
            f"Project {loaded_source.get('project_name')} · revision "
            f"{loaded_source.get('revision')} · "
            f"{loaded_source.get('agent_count', 0)} agents · {pathway_label}"
        )


def _on_simulation_project_selector_change() -> None:
    """Queue intent; the owning fragment promotes it to a full app rerun."""

    selected_id = st.session_state.get(SIMULATION_PROJECT_SELECTOR_KEY)
    popup_open = bool(st.session_state.get(project_popup.OPEN_KEY))
    _queue_simulation_project_switch(selected_id)
    if popup_open and PENDING_PROJECT_SWITCH_KEY in st.session_state:
        # The bootstrap applies the switch; skip the popup redraw it would abort.
        st.rerun(scope="app")


def _render_artifact_restore_failure() -> None:
    artifact_restore_failure = st.session_state.pop(
        ARTIFACT_RESTORE_FAILURE_KEY,
        None,
    )
    if isinstance(artifact_restore_failure, dict):
        render_issue(
            "error",
            str(
                artifact_restore_failure.get("title")
                or "Artifact could not be restored"
            ),
            str(artifact_restore_failure.get("guidance") or ""),
        )
        render_json_details(
            "Restore diagnostics",
            artifact_restore_failure.get("detail") or {},
        )


def _render_simulation_project_manager(
    topology_locked: bool, *, use_summary_cache: bool = False,
    use_publication_cache: bool = False,
    on_saved: Callable[[], None] | None = None,
) -> None:
    if PENDING_PROJECT_SWITCH_KEY in st.session_state:
        st.rerun(scope="app")
    if st.session_state.get(project_popup.OPEN_KEY):
        _render_artifact_restore_failure()
    _render_simulation_project_notice()
    try:
        projects = _ensure_simulation_project()
    except Exception as exc:
        _render_artifact_operation_error("list_projects", exc)
        return

    projects_by_id = {project.project_id: project for project in projects}
    active_project = projects_by_id[st.session_state[ACTIVE_SIMULATION_PROJECT_KEY]]

    try:
        run_view = _read_project_simulation_view(active_project.project_id)
    except Exception:
        logger.exception("Detached Simulation state could not be opened")
        run_view = None
        run_state_read_failed = True
    else:
        run_state_read_failed = False
    run_active = run_state_read_failed or _simulation_run_is_nonterminal(run_view)
    st.session_state.simulation_headless_project_active = run_active

    st.selectbox(
        "Active project",
        options=list(projects_by_id),
        format_func=lambda project_id: projects_by_id[project_id].name,
        key=SIMULATION_PROJECT_SELECTOR_KEY,
        on_change=_on_simulation_project_selector_change,
        disabled=run_active,
        help="Switching projects clears unsaved workspace edits. Saved artifacts are kept.",
    )
    if run_state_read_failed:
        render_issue(
            "warning", "Simulation status unavailable",
            "Project switching is disabled until the simulation status can be verified.",
        )
        if st.button("Retry simulation status", key="retry_project_simulation_status"):
            if st.session_state.get(project_popup.OPEN_KEY):
                # The re-read status promotes to the app only if it changed.
                project_popup.rerun_here()
            st.rerun(scope="app")
    elif run_active:
        st.caption("Project switching is unavailable while this simulation is active.")

    new_col, rename_col, delete_col = st.columns(3)
    if new_col.button(
        "+ New project", width="stretch", disabled=run_active,
        **_create_simulation_project_dialog.trigger(active_project.project_id),
    ):
        _create_simulation_project_dialog(active_project.project_id)
    if rename_col.button(
        "Rename project",
        width="stretch",
        disabled=run_active,
        **_rename_simulation_project_dialog.trigger(active_project.project_id, active_project.name),
    ):
        _rename_simulation_project_dialog(
            active_project.project_id,
            active_project.name,
        )
    if delete_col.button(
        "Delete project",
        width="stretch",
        disabled=run_active,
        **_delete_simulation_project_dialog.trigger(
            active_project.project_id, active_project.name, active_project.artifact_count,
        ),
    ):
        _delete_simulation_project_dialog(
            active_project.project_id,
            active_project.name,
            active_project.artifact_count,
        )

    st.markdown("#### 1. Import a starting network")
    _render_project_network_loader(
        topology_locked,
        run_active=run_active,
        use_publication_cache=use_publication_cache,
    )
    st.divider()
    st.markdown("#### 2. Project artifacts")
    _render_saved_artifact_loader(
        active_project.project_id,
        run_active=run_active,
        use_summary_cache=use_summary_cache,
        on_saved=on_saved,
    )


def _project_relative_artifact_label(value: str | Path) -> str:
    """Format a saved path lexically; labels never resolve snapshot files."""
    path = Path(value)
    try:
        return str(path.relative_to(PACKAGE_ROOT))
    except ValueError:
        try:
            repository_relative = path.relative_to(
                ARTIFACT_REPOSITORY.runtime_root
            )
        except ValueError:
            return path.name
        return str(
            Path(ARTIFACT_REPOSITORY.runtime_root.name)
            / repository_relative
        )


def _network_lock_error_guidance(error: Any) -> str:
    """Return corrective Network Design guidance without exposing raw errors."""

    normalized = str(error or "").casefold()
    if "agent type" in normalized or "agent role" in normalized:
        return "Choose an Agent role for every agent and try again."
    if any(token in normalized for token in ("layer", "topology")):
        return "Review the topology layers and try again."
    if any(token in normalized for token in ("edge", "node", "element")):
        return "Review the elements and directed edges, then try again."
    if any(token in normalized for token in ("profile", "pathway")):
        return "Correct the affected agent profiles or pathways and try again."
    return "Review the Network Design settings and try again."


def _simulation_run_terminal_copy(
    status: str | None,
    error: str | None,
) -> tuple[str, str]:
    """Map internal terminal state to one safe, stable UI narrative."""

    if status == "success":
        return "Simulation complete", "The run finished successfully."
    if status == "blocked":
        return (
            "Simulation not started",
            "Complete the remaining setup items and try again.",
        )

    normalized_error = str(error or "").casefold()
    if any(
        token in normalized_error
        for token in (
            "llm",
            "provider",
            "api key",
            "apikey",
            "credential",
            "openai",
            "anthropic",
            "ollama",
        )
    ):
        guidance = "Review LLM Configuration and try again."
    elif any(
        token in normalized_error
        for token in (
            "locked",
            "lock state",
            "execution plan",
            "simulation loop",
            "lifecycle",
            "exposure design",
        )
    ):
        guidance = "Review the locked simulation settings and try again."
    elif any(
        token in normalized_error
        for token in (
            "source",
            "artifact",
            "publication",
            "file not found",
            "no such file",
            "missing file",
        )
    ):
        guidance = "Restore the required source data and try again."
    else:
        guidance = (
            "The run could not finish. Review the locked settings and try again."
        )
    return "Simulation stopped", guidance


def _render_simulation_readiness(
    readiness: SimulationRunReadinessReport,
) -> None:
    view = build_simulation_run_readiness_view(readiness)
    st.badge("Needs attention", color="orange")
    st.caption(view.headline.removeprefix("Needs attention · "))
    for action in view.actions:
        st.caption(f"• {action}")
    if view.remaining_action_count:
        st.caption(f"+{view.remaining_action_count} more")
    if view.details:
        with st.expander("Review all setup issues", expanded=False):
            for detail in view.details:
                st.caption(detail)


def _render_run_section(
    *,
    launch_controls_container: Any | None = None,
    stacked_monitoring: bool = False,
    monitoring_container: Any | None = None,
) -> None:
    """Render launch and durable observation controls in one bottom region.

    Optional presentation seam with unchanged defaults: when
    ``launch_controls_container`` is given, the launch heading and button
    mount inside it while observation keeps rendering here;
    ``stacked_monitoring`` forwards the stacked monitoring presentation to
    the project run panel. Given both containers, ``monitoring_container``
    selects the Preview split (see ``_render_split_run_section``).
    """
    if launch_controls_container is not None and monitoring_container is not None:
        _render_split_run_section(launch_controls_container, monitoring_container)
        return

    def _render_launch_heading() -> None:
        st.divider()
        st.subheader("Run Simulation")

    def _render_launch_button() -> bool:
        return st.button(
            "Run Simulation",
            width="stretch",
            key="run_simulation_btn",
            disabled=not run_ready or not project_id or run_active,
        )

    if launch_controls_container is None:
        _render_launch_heading()
    else:
        with launch_controls_container:
            _render_launch_heading()
    readiness = _simulation_run_readiness()
    run_ready = readiness.ready
    project_id = str(
        st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY) or ""
    ).strip()
    try:
        active_view = (
            _read_project_simulation_view(project_id)
            if project_id
            else None
        )
    except Exception:
        logger.exception("Detached Simulation state could not be read for launch")
        active_view = None
        run_ready = False
        run_state_read_failed = True
    else:
        run_state_read_failed = False
    run_active = _simulation_run_is_nonterminal(active_view)
    if launch_controls_container is None:
        run_clicked = _render_launch_button()
    else:
        with launch_controls_container:
            run_clicked = _render_launch_button()
    with st.container(key="simulation_run_status_host"):
        progress_host = st.empty()

        if run_state_read_failed:
            render_issue(
                "warning",
                "Simulation status unavailable",
                "The current worker ownership could not be verified, so launch is disabled.",
            )

        if run_clicked:
            attempt_id = _run_simulation_from_ui(progress_host)
            if attempt_id is not None:
                st.rerun()

        if active_view is not None:
            _render_project_simulation_run(
                project_id,
                initial_view=active_view,
                stacked_monitoring=stacked_monitoring,
            )
        elif not run_ready and not run_state_read_failed:
            _render_simulation_readiness(readiness)

        if st.session_state.get("simulation_last_run_status") == "blocked":
            title, guidance = _simulation_run_terminal_copy(
                "blocked",
                st.session_state.get("simulation_last_run_error"),
            )
            render_issue("warning", title, guidance)


def _render_split_run_section(controls: Any, output: Any) -> None:
    """Preview Run: progress above Run and every applicable action (left);
    live input/response and token usage (right).

    Readiness, ownership checks and launch are the native ones; the Run
    button renders exactly once per run, inside the live fragment while a
    worker owns the project and here otherwise.
    """
    readiness = _simulation_run_readiness()
    run_ready = readiness.ready
    project_id = str(
        st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY) or ""
    ).strip()
    try:
        active_view = (
            _read_project_simulation_view(project_id)
            if project_id
            else None
        )
    except Exception:
        logger.exception("Detached Simulation state could not be read for launch")
        active_view = None
        run_ready = False
        run_state_read_failed = True
    else:
        run_state_read_failed = False
    run_active = _simulation_run_is_nonterminal(active_view)
    launch_rendered = False

    with controls:
        st.subheader("Live progress")
        with st.container(key="simulation_run_status_host"):
            progress_host = st.empty()
            if run_state_read_failed:
                render_issue(
                    "warning",
                    "Simulation status unavailable",
                    "The current worker ownership could not be verified, so launch is disabled.",
                )
            elif active_view is None and not run_ready:
                _render_simulation_readiness(readiness)

    def render_launch() -> None:
        nonlocal launch_rendered
        if launch_rendered:
            return
        launch_rendered = True
        st.subheader("Run controls")
        if st.button(
            "Run Simulation",
            width="stretch",
            key="run_simulation_btn",
            disabled=not run_ready or not project_id or run_active,
        ):
            if _run_simulation_from_ui(progress_host) is not None:
                st.rerun()

    if active_view is not None:
        _render_project_simulation_run(
            project_id,
            initial_view=active_view,
            controls_container=controls,
            output_container=output,
            progress_host=progress_host,
            render_launch=render_launch,
        )
    if active_view is None and project_id:
        with output:
            render_token_usage(None, attempt_id="", live=False,
                               runtime_root=ARTIFACT_REPOSITORY.runtime_root, project_id=project_id)
    if project_id:
        with controls:
            render_run_operations(ARTIFACT_REPOSITORY.runtime_root, project_id, render_issue)
    with controls:
        if not run_active:
            # Idle projects, and terminal branches that returned before
            # their actions (e.g. an unverifiable report), still get Run.
            render_launch()
        if st.session_state.get("simulation_last_run_status") == "blocked":
            title, guidance = _simulation_run_terminal_copy(
                "blocked",
                st.session_state.get("simulation_last_run_error"),
            )
            render_issue("warning", title, guidance)


def _active_interface_layer() -> tuple[int | None, Any | None]:
    """Return the current legacy-layer index and object without caching either."""

    layers = list(st.session_state.get("layer_", []) or [])
    active_idx = st.session_state.get("active_layer_idx")
    if isinstance(active_idx, int) and 0 <= active_idx < len(layers):
        return active_idx, layers[active_idx]
    return None, None


def _require_network_recovery_idle() -> None:
    project_id = st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY)
    _require_active_idle_simulation_project(project_id)
    # A missing/unreadable run view must never be interpreted as ownership
    # being idle when the durable project still has an active pointer.
    view = _read_project_simulation_view(project_id)
    active_path = (
        ARTIFACT_REPOSITORY.runtime_root / "simulation_headless"
        / project_id / "runtime" / "active_run.json"
    )
    if (view is None and active_path.exists()) or _simulation_run_is_nonterminal(view):
        raise ValueError("The simulation is active or its run status is unavailable.")


def _guard_workspace_fragment() -> bool:
    """Promote partial initialization once, then gate uncertain lock state."""
    if not workspace_session_state.is_ready(st.session_state):
        # Recovery temporarily unmounts editors. Retain their safe values
        # before Streamlit's widget cleanup, just as normal route changes do.
        from simulation_engine.interface_designs import dashboard_preview
        dashboard_preview.retain_editor_values(
            additional_keys=(dashboard_preview.LAYOUT_KEY, "preview_llm_group", "preview_llm_role")
        )
    if workspace_session_state.ensure_ready(
        st.session_state, lambda: st.rerun(scope="app")
    ):
        return True
    with st.container(border=True, key="workspace_state_recovery"):
        st.subheader("Network lock needs revalidation")
        st.write(
            "The workspace could not confirm the network lock. Your current design "
            "and settings have been retained. Revalidate the topology to restore its lock."
        )
        blocked = None
        try:
            _require_network_recovery_idle()
        except Exception:
            logger.exception("Network lock recovery ownership could not be verified")
            blocked = "Recovery is unavailable while the simulation is active or its run status cannot be verified."
        if blocked:
            st.warning(blocked)
            if st.button("Check run status", key="workspace_recheck_run_status"):
                st.rerun(scope="app")
        if st.button("Revalidate Network Lock", disabled=blocked is not None, key="workspace_revalidate_network_lock"):
            try:
                workspace_session_state.recover_network_lock(
                    st.session_state,
                    require_idle=_require_network_recovery_idle,
                    build_payload=_build_validated_network_payload,
                )
            except Exception as exc:
                logger.exception("Network lock revalidation failed")
                st.session_state[workspace_session_state.RECOVERY_ERROR_KEY] = str(exc)
            else:
                workspace_session_state.finish_initialization(st.session_state)
                toast_success("Network lock revalidated")
                st.rerun(scope="app")
        error = st.session_state.get(workspace_session_state.RECOVERY_ERROR_KEY)
        if error:
            st.error(f"Network lock could not be revalidated: {error}")
    st.stop()
    return False


def _render_topology_toolbox_card() -> None:
    """Render the Toolbox card inside the topology-workspace fragment."""

    with st.container(border=True, key="topology_toolbox_card"):
        st.header("Toolbox")
        topology_locked = bool(st.session_state.is_network_locked)
        if topology_locked:
            render_locked_summary(
                "" if st.session_state.get("simulation_dashboard_layout") == "Preview"
                else "Unlock Network Design to edit nodes and edges."
            )

        _plotly_state_from_interface_layers()
        _render_embedded_plotly_toolbox(topology_locked)


def _render_simulation_project_panel(*, preview: bool = False) -> None:
    """Mount the Simulation Project expander for either layout.

    Preview lazily mounts the collapsed expander's display and reruns only its
    own fragment on toggle; the Original layout keeps the always-mounted
    manager. Pending project switches and deferred artifact loads stay with
    the bootstrap (they are consumed before any widget mounts); a missing
    default project is initialized before the detached status read so a fresh
    session is never gated as an active run.
    """

    _guard_workspace_fragment()
    project_workspace_view.render_project_expander(
        bool(st.session_state.is_network_locked),
        lazy=preview,
        render_manager=lambda locked: _render_simulation_project_manager(
            locked, use_summary_cache=preview, use_publication_cache=preview,
            on_saved=(
                project_workspace_view.request_panel_refresh
                if preview and project_workspace_view._fragment_scoped_run() else None
            ),
        ),
        ensure_project=_ensure_simulation_project,
        read_run_view=_read_project_simulation_view,
        run_is_nonterminal=_simulation_run_is_nonterminal,
        rerun_target=(
            project_workspace_view.PROJECT_PANEL_FRAGMENT_KEY if preview else None
        ),
    )


@st.fragment(key=project_workspace_view.PROJECT_PANEL_FRAGMENT_KEY)
def _render_preview_project_panel_fragment() -> None:
    """Preview project panel; reads lock and run state on every execution."""

    _guard_workspace_fragment()
    project_workspace_view.render_scoped_project_panel(
        lambda: _render_simulation_project_panel(preview=True),
        pending_keys=(PENDING_PROJECT_SWITCH_KEY, PENDING_ARTIFACT_LOAD_KEY),
    )


def _render_popup_project_manager() -> None:
    """Popup content body; reads lock, project and run state on every execution."""

    project_workspace_view.render_scoped_project_panel(
        lambda: _render_simulation_project_manager(
            bool(st.session_state.is_network_locked), use_summary_cache=True,
            use_publication_cache=True, on_saved=project_workspace_view.request_panel_refresh),
        pending_keys=(PENDING_PROJECT_SWITCH_KEY, PENDING_ARTIFACT_LOAD_KEY, project_popup.NETWORK_IMPORT_KEY),
    )


def _render_topology_architecture_card() -> None:
    """Render architecture controls from current synchronized topology state."""

    with st.container(border=True, key="topology_architecture_card"):
        st.header("System Architecture")
        artifact_restore_notice = st.session_state.get("artifact_restore_notice")
        if artifact_restore_notice:
            render_issue(
                "warning",
                "Provider credentials required",
                str(artifact_restore_notice),
            )
            missing_credentials = _missing_artifact_provider_credentials(
                st.session_state.get("sim_engine_llm_configuration", {})
            )
            if len(missing_credentials) > 5:
                with st.expander(
                    "Review required provider credentials",
                    expanded=False,
                ):
                    for role in missing_credentials:
                        st.caption(role)

        if st.session_state.get("simulation_dashboard_layout") != "Preview":
            _render_simulation_project_panel()

        _render_topology_visualization_fragment()

        lock_button_label = (
            "Unlock" if st.session_state.is_network_locked else "Lock"
        )
        network_unlock_blocked = bool(
            st.session_state.is_network_locked
            and network_unlock_is_blocked(st.session_state)
        )
        simulation_worker_active = bool(
            st.session_state.get("simulation_headless_project_active", False)
        )
        missing_layer = not st.session_state.is_network_locked and not st.session_state.layer_
        if simulation_worker_active:
            lock_help = "Network Design stays locked while a simulation runs."
        elif network_unlock_blocked:
            lock_help = "Unlock the ABM view stages and LLM Models first."
        elif missing_layer:
            lock_help = "Add a topology layer first."
        else:
            lock_help = None
        if st.button(
            lock_button_label,
            width="stretch",
            disabled=network_unlock_blocked or simulation_worker_active or missing_layer,
            help=lock_help,
        ):
            if st.session_state.is_network_locked:
                unlock_network_design_from_interface()
                toast_success("Network Design unlocked")
                st.rerun()
            else:
                try:
                    lock_network_design_from_interface()
                except (TypeError, ValueError, RuntimeError) as exc:
                    st.session_state.network_lock_error = str(exc)
                    st.session_state.is_network_locked = False
                else:
                    toast_success("Network Design locked")
                    st.rerun()

        if st.session_state.get("network_lock_error"):
            render_issue(
                "error",
                "Network Design could not be locked",
                _network_lock_error_guidance(
                    st.session_state.get("network_lock_error")
                ),
            )


_PREVIEW_AGENT_RUNTIME_FIELDS = (
    "allow_sharing",
    "memory_summarize",
    "memory_token_limit",
    "pathway_retention_limit",
    "decomposition_query_limit",
    "self_termination_access",
    "temporary_exit_access",
    "abm_snapshot_access",
)
_PREVIEW_GENERATOR_RUNTIME_FIELDS = ("element_active", "abm_snapshot_access")
_PREVIEW_RUNTIME_FIELD_DEFAULTS = {
    "allow_sharing": True,
    "memory_summarize": True,
    "memory_token_limit": AGENT_MEMORY_TOKEN_LIMIT_DEFAULT,
    "pathway_retention_limit": 60,
    "decomposition_query_limit": None,
    "self_termination_access": False,
    "temporary_exit_access": False,
    "abm_snapshot_access": "personal",
    "element_active": True,
}
# One shared field spec per kind so the mounted forms and the Preview
# window render the same labels and help for the same canonical fields.
_AGENT_RUNTIME_FIELD_HELP = {
    "memory_summarize": (
        "Agents always retain memory. Enable this to summarize "
        "older entries when the token limit is exceeded; disable "
        "it to omit the oldest entries without summarization."
    ),
    "memory_token_limit": (
        "Raw-memory evidence budget included in prompts. When "
        "exceeded, oldest entries are summarized or omitted. "
        "Default: 65000."
    ),
    "self_termination_access": (
        "Allow the Tool Planner to request permanent termination at "
        "the end of a decision point. The stopping rule is authored "
        "in Agent design."
    ),
    "temporary_exit_access": (
        "Allow the Tool Planner to pause this Agent after a narrated action "
        "until a configured return colour appears. Author ordered rules in Agent design."
    ),
    "abm_snapshot_access": (
        "Spatial evidence received each tick: Personal = the "
        "subgrid containing the Agent's current position; "
        "Personal + adjacent = plus orthogonal neighbours; "
        "All = every subgrid; No access = none. An unpositioned "
        "Agent with Personal sees nothing."
    ),
}
_CLUSTER_RUNTIME_FIELD_HELP = {
    "memory_summarize": (
        "Child Agents always retain memory. Enable this to "
        "summarize older entries at the limit; disable it to "
        "omit them without summarization. Copied to current children."
    ),
    "memory_token_limit": (
        "Per-child raw-memory evidence budget. Oldest entries "
        "are summarized or omitted when exceeded. Default: 65000."
    ),
    "self_termination_access": (
        "Allow current child Agents to request permanent termination. "
        "The shared stopping rule is authored in Cluster design."
    ),
    "temporary_exit_access": (
        "Allow child Agents to pause after a narrated action until a return "
        "colour appears. Shared rules are authored in Cluster design."
    ),
    "abm_snapshot_access": (
        "Shared spatial-evidence policy copied to all children: "
        "Personal = each child's own position subgrid; "
        "Personal + adjacent = plus orthogonal neighbours; "
        "All = every subgrid; No access = none. An unpositioned "
        "child with Personal sees nothing."
    ),
}
_GENERATOR_RUNTIME_FIELD_HELP = {
    "element_active": (
        "Whether this Generator is eligible to run. Inactive "
        "Generators are skipped and cannot receive docked work. "
        "Active Generators process their ordered inbound batch "
        "atomically on each invocation."
    ),
    "abm_snapshot_access": (
        "Spatial evidence resolved fresh at every activation: "
        "All = the entire ABM; Local = one personal subgrid per "
        "unique inbound Agent sender; None = no snapshot. The "
        "Generator always receives its personalized network "
        "connections."
    ),
}


def _preview_hierarchy_layer_payloads(
    open_layers: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Collect editable source-layer elements with structural membership.

    Only layers and elements the mounted picker offers participate.
    Cluster children come from ``resolve_cluster_membership`` (the
    structural owner) ordered by stable node order, never from directed
    adjacency or inferred edges. Only ``open_layers`` (``None`` loads
    every layer) resolve labels, types and membership; a closed layer
    is a heading carrying ``has_content`` from a short-circuiting scan.
    Returns ``[]`` when no layer has an editable element.
    """

    payloads: list[dict[str, Any]] = []
    any_editable = False
    layers = list(st.session_state.get("layer_") or [])
    # Branch keys cover every layer, synthetic ones included, so the
    # positional fallback can never mix with the identity form.
    branch_keys = pew.layer_branch_keys(layers)
    for layer_idx, layer_obj in enumerate(layers):
        # Every real source layer appears, including layers whose
        # elements are not currently editable — those render as layer
        # headings with an empty state.
        if _is_cross_layer_synthetic(layer_obj):
            continue
        nodes = list(getattr(layer_obj, "nodes", []) or [])
        layer_label = _layer_option_label(layer_obj, layer_idx)
        if open_layers is not None and layer_idx not in open_layers:
            has_content = any(
                _is_element_settings_candidate(
                    str(getattr(node_object, "id", "") or "").strip(),
                    getattr(node_object, "data", {}) or {},
                )
                for node_object in nodes
            )
            any_editable = any_editable or has_content
            payloads.append(
                {
                    "layer_idx": layer_idx,
                    "branch_key": branch_keys[layer_idx],
                    "layer_label": layer_label,
                    "elements": [],
                    "membership": {},
                    "has_content": has_content,
                }
            )
            continue
        elements: list[dict[str, str]] = []
        source_order: list[str] = []
        for node_object in nodes:
            element_id = str(getattr(node_object, "id", "") or "").strip()
            if not element_id:
                continue
            node_data = getattr(node_object, "data", {}) or {}
            source_order.append(element_id)
            if not _is_element_settings_candidate(element_id, node_data):
                continue
            elements.append(
                {
                    "element_id": element_id,
                    "element_label": _element_settings_node_label(
                        node_object,
                        element_id,
                    ),
                    "element_type": _element_settings_node_type(
                        element_id,
                        node_data,
                    ),
                }
            )
        any_editable = any_editable or bool(elements)
        membership: dict[str, list[str]] = {}
        for cluster_id, child_ids in resolve_cluster_membership(layer_obj).items():
            child_set = {str(child_id) for child_id in (child_ids or set())}
            membership[str(cluster_id)] = [
                child_id for child_id in source_order if child_id in child_set
            ]
        payloads.append(
            {
                "layer_idx": layer_idx,
                "branch_key": branch_keys[layer_idx],
                "layer_label": layer_label,
                "elements": elements,
                "membership": membership,
            }
        )
    return payloads if any_editable else []


def _preview_hierarchy_branches() -> tuple[dict[str, int], set[str]]:
    """Return current source-layer branch keys (to index) and cluster keys."""

    layers = list(st.session_state.get("layer_") or [])
    layer_index: dict[str, int] = {}
    cluster_keys: set[str] = set()
    for index, (key, layer) in enumerate(zip(pew.layer_branch_keys(layers), layers)):
        if _is_cross_layer_synthetic(layer):
            continue
        layer_index[key] = index
        for node in list(getattr(layer, "nodes", []) or []):
            node_id = str(getattr(node, "id", "") or "").strip()
            if is_cluster_id(node_id):
                cluster_keys.add(f"cluster:{node_id}")
    return layer_index, cluster_keys


def _preview_element_selected_pair() -> tuple[int, str] | None:
    selected_layer_idx = st.session_state.get("element_settings_selected_layer_idx")
    selected_element_id = st.session_state.get("element_settings_selected_element_id")
    if selected_layer_idx is None or selected_element_id is None:
        return None
    target = _resolve_element_settings_target(selected_layer_idx, selected_element_id)
    if target is None:
        _clear_stale_element_settings_selection()
        return None
    return int(target["layer_idx"]), str(target["element_id"])


def _on_preview_element_row_select(branch_key: str, element_id: str) -> None:
    """Hierarchy rows select via the canonical picker sync, then open.

    Clicking the already-selected row reopens the window; a canvas
    selection never reaches this callback, so the canvas only
    highlights the tree and never opens the window. A queued click
    carries the previous render's arguments, so the branch key is
    resolved against the current topology first: a row whose layer is
    gone or no longer holds the element opens nothing — only the
    Elements fragment refreshes from current topology.
    """

    layer_idx = _preview_hierarchy_branches()[0].get(str(branch_key))
    if (
        layer_idx is None
        or _resolve_element_settings_target(int(layer_idx), str(element_id)) is None
    ):
        _clear_stale_element_settings_selection()
        st.rerun(pew.PREVIEW_ELEMENTS_FRAGMENT_KEY)
        return
    _sync_element_settings_selection_from_picker(int(layer_idx), str(element_id))
    st.session_state["element_settings_last_synced_option"] = (
        int(layer_idx),
        str(element_id),
    )
    # The shared loader shows from the first output of the selection run
    # and covers the window until its editor has rendered.
    pew.open_element_window(st.session_state, loading=True)
    design_window_routing.refresh_app("row_select")


def _on_preview_element_branch_toggle(node_key: str) -> None:
    """Caret: flip one layer/cluster branch, then rerun only Elements.

    Collapse is presentation state, so the toolbox, canvas and design
    window are left untouched. A queued click carries the previous
    render's arguments, so a caret whose layer or cluster no longer
    exists flips nothing — the Elements refresh alone applies.
    """

    layer_index, cluster_keys = _preview_hierarchy_branches()
    if node_key in layer_index or node_key in cluster_keys:
        pew.toggle_expanded(st.session_state, node_key)
    st.rerun(pew.PREVIEW_ELEMENTS_FRAGMENT_KEY)


@st.fragment(key=pew.PREVIEW_ELEMENTS_FRAGMENT_KEY)
def _render_preview_element_hierarchy_card() -> None:
    """Preview Layer view right panel: the scrollable Elements hierarchy.

    Replaces the mounted Element picker and the inline editor entirely;
    the single editor for the selected element lives in the full-width
    design window owned by the full-app flow. Original keeps
    ``_render_topology_element_setup_card`` unchanged. A named fragment
    so caret clicks rerun only this card; it reads current topology on
    every render and never opens the window itself.
    """

    _guard_workspace_fragment()

    with st.container(border=True, key="topology_element_settings_card"):
        st.header("Elements")
        selected = _preview_element_selected_pair()
        # Prune branches that no longer exist, then load only the open
        # source layers; closed layers stay headings only. Only a caret
        # opens a branch — the selection never does.
        layer_index, cluster_keys = _preview_hierarchy_branches()
        open_keys = pew.prune_expanded(st.session_state, set(layer_index) | cluster_keys)
        payloads = _preview_hierarchy_layer_payloads(
            {index for key, index in layer_index.items() if key in open_keys}
        )
        if not payloads:
            _clear_stale_element_settings_selection()
            render_empty_state("No editable elements in the current view.")
            return
        pew.render_hierarchy_panel(
            tree=pew.build_hierarchy(payloads),
            selected=selected,
            session_state=st.session_state,
            on_select=_on_preview_element_row_select,
            on_toggle=_on_preview_element_branch_toggle,
        )


def _element_window_design_sections(
    panel_target: dict[str, Any],
) -> list[tuple[str, str]]:
    """List the window's Design navigation entries for one target.

    Mirrors the mounted design bodies: the identity card plus the card
    editor's sections. The Tool Planner panel is always listed; its
    lifecycle subsections follow the saved runtime access values.
    """

    element_id = str(panel_target["element_id"])
    if is_cluster_id(element_id):
        form_data = cluster_from_defaults(panel_target["active_layer"], element_id)
        sections: list[tuple[str, str]] = [
            ("identity", "Shared identity"),
            (
                esc.CLUSTER_SECTION_SIMULATION_AGENT,
                esc.CLUSTER_SECTION_LABELS[esc.CLUSTER_SECTION_SIMULATION_AGENT],
            ),
            (
                esc.CLUSTER_SECTION_TASK_PLANNER,
                esc.CLUSTER_SECTION_LABELS[esc.CLUSTER_SECTION_TASK_PLANNER],
            ),
            (esc.CLUSTER_SECTION_DECOMPOSITION, esc.CLUSTER_SECTION_LABELS[esc.CLUSTER_SECTION_DECOMPOSITION]),
            (
                esc.CLUSTER_SECTION_TOOL_PLANNING,
                esc.CLUSTER_SECTION_LABELS[esc.CLUSTER_SECTION_TOOL_PLANNING],
            ),
        ]
        return sections
    if _is_generator_identifier(element_id):
        return [("generator_design", "Generator design")]
    sections = [("identity", "Identity")]
    for section in (
        esc.AGENT_SECTION_TASKS,
        esc.AGENT_SECTION_BEHAVIOUR,
        esc.AGENT_SECTION_TASK_PLANNER,
        esc.AGENT_SECTION_DECOMPOSITION,
        esc.AGENT_SECTION_TOOL_PLANNING,
    ):
        sections.append((section, esc.AGENT_SECTION_LABELS[section]))
    return sections


def _expand_element_window_design_section(
    element_id: str,
    section_id: str,
) -> None:
    """Navigate the window to one Design section (never a settings save)."""

    _set_element_settings_view(element_id, ELEMENT_SETTINGS_VIEW_CONTRACT)
    if section_id == "generator_design":
        return
    if section_id == "identity":
        _activate_identity_card(_identity_active_key(element_id))
        return
    esc.set_expanded_section(
        element_id,
        section_id,
        identity_active_key=_identity_active_key(element_id),
    )


def _element_window_active_section(
    panel_target: dict[str, Any],
) -> str | None:
    """Return the currently active Design section for navigation styling."""

    element_id = str(panel_target["element_id"])
    registry = st.session_state.get(esc.CARD_STATE_REGISTRY_KEY)
    state = (
        registry.get(element_id)
        if isinstance(registry, dict) and element_id in registry
        else None
    )
    if not isinstance(state, dict):
        return None
    # Restored checkpoints may still name the retired lifecycle sections.
    expanded = esc.normalize_section_id(
        state.get("kind"), state.get("expanded_section")
    )
    return str(expanded) if expanded else None


def _element_window_active_design_section(
    panel_target: dict[str, Any],
) -> str | None:
    """Resolve the one Design section the window editor should render.

    Falls back to the first card section so the active-section-only
    presentation always has a valid single editor.
    """

    active = _element_window_active_section(panel_target)
    valid = [
        section_id
        for section_id, _ in _element_window_design_sections(panel_target)
        if section_id != "identity"
    ]
    if active in valid:
        return active
    return valid[0] if valid else None


def _element_window_identity_only(panel_target: dict[str, Any]) -> bool:
    """Whether the Identity card is the window's single active editor.

    Mirrors the identity card's own default (active until saved/collapsed).
    """

    element_id = str(panel_target["element_id"])
    return bool(st.session_state.get(_identity_active_key(element_id), True))


def _render_element_window_navigation(panel_target: dict[str, Any]) -> None:
    """Render Runtime first, preserving each editor's identity and selection."""

    element_id = str(panel_target["element_id"])
    design_label, runtime_label = _element_settings_view_labels(element_id)
    current_view = _preview_element_settings_view(element_id)
    active_section = _element_window_active_section(panel_target)
    identity_active = _element_window_identity_only(panel_target)
    with st.container(key="preview_element_window_nav_list"):
        agent_window = panel_target.get("element_type") == "Agent"
        runtime_position = len(_element_window_design_sections(panel_target)) + 1 + (2 if agent_window else 0)
        container_key = (
            f"preview_element_nav_{runtime_position}_selected"
            if current_view == ELEMENT_SETTINGS_VIEW_SETTINGS
            else f"preview_element_nav_{runtime_position}"
        )
        with st.container(key=container_key):
            st.button(
                runtime_label,
                width="stretch",
                key=f"preview_element_nav_button_{runtime_position}",
                on_click=_set_element_settings_view,
                args=(element_id, ELEMENT_SETTINGS_VIEW_SETTINGS),
            )

        with st.container(key="preview_element_window_nav_sep"):
            st.divider()
        generator_window = _is_generator_identifier(element_id)
        if not generator_window:
            st.caption("Design")
        for position, (section_id, label) in enumerate(
            _element_window_design_sections(panel_target),
            start=1,
        ):
            if agent_window and position > 1:
                position += 2  # Keep native Preview navigation widget keys stable.
            is_active = current_view == ELEMENT_SETTINGS_VIEW_CONTRACT and (
                generator_window
                or (section_id == "identity" and identity_active)
                or (section_id != "identity" and not identity_active and active_section == section_id)
            )
            container_key = (
                f"preview_element_nav_{position}_selected"
                if is_active
                else f"preview_element_nav_{position}"
            )
            with st.container(key=container_key):
                st.button(
                    label,
                    width="stretch",
                    key=f"preview_element_nav_button_{position}",
                    on_click=_expand_element_window_design_section,
                    args=(element_id, section_id),
                )


def _save_preview_element_runtime_settings(
    element_kind: str,
    element_id: str,
    form_data: dict[str, Any],
    next_form: dict[str, Any],
    saved_settings_slot: Any,
) -> None:
    """Commit the window's runtime values through the native save owner.

    This is the single Preview runtime-save seam: it calls the same
    ``_save_element_settings_transaction`` with the same field names as
    the mounted forms, then reuses the same badge/feedback owners.
    Staging stays disposable and is cleared only after the native
    transaction returned successfully (``pew.commit_runtime_draft``),
    so a failed save retains the staged input; closing or navigating
    never commits.
    """

    def commit() -> None:
        if element_kind == "cluster":
            prompt_draft = _normalize_cluster_prompt_draft(
                {
                    **dict(form_data),
                    "self_termination_access": bool(
                        next_form["self_termination_access"]
                    ),
                    "temporary_exit_access": bool(
                        next_form["temporary_exit_access"]
                    ),
                }
            )
            child_count, saved_form = _save_element_settings_transaction(
                element_id,
                {
                    **next_form,
                    CLUSTER_PROMPT_DRAFT_KEY: prompt_draft,
                },
                field_names={
                    "memory_summarize",
                    "memory_token_limit",
                    "pathway_retention_limit",
                    "decomposition_query_limit",
                    "abm_snapshot_access",
                    "allow_sharing",
                    "self_termination_access",
                    "temporary_exit_access",
                },
            )
            if saved_settings_slot is not None:
                _render_saved_settings_badge(
                    saved_settings_slot,
                    element_id,
                    "cluster",
                    saved_form,
                )
            if child_count:
                _queue_element_setup_feedback(
                    f"Cluster settings saved for {child_count} child agents"
                )
            else:
                _queue_element_setup_feedback("Cluster settings saved")
        else:
            _, saved_form = _save_element_settings_transaction(
                element_id,
                next_form,
                field_names=set(next_form),
            )
            if saved_settings_slot is not None:
                _render_saved_settings_badge(
                    saved_settings_slot,
                    element_id,
                    element_kind,
                    saved_form,
                )
            _queue_element_setup_feedback(
                "Generator settings saved"
                if element_kind == "generator"
                else "Agent settings saved"
            )

    pew.commit_runtime_draft(st.session_state, element_id, commit)
    # Runtime values can change the available sections: the window body
    # refreshes editor and navigation; a visible change refreshes the page.
    design_window_routing.request_refresh()


def _stage_preview_element_runtime_field(
    element_id: str,
    field: str,
    widget_key: str,
) -> None:
    """Stage one runtime edit into the disposable per-element draft."""

    if widget_key in st.session_state:
        pew.stage_runtime_input(
            st.session_state,
            element_id,
            field,
            st.session_state[widget_key],
        )


def _stage_preview_element_runtime_field_by_name(element_id: str, field: str) -> None:
    """Stage a window runtime field whose widget key follows the window naming."""

    _stage_preview_element_runtime_field(
        element_id, field, f"preview_element_runtime_{field}_{element_id}"
    )


# Pure draft-staging handlers: Update checkpoint replays them for widgets
# changed in the same interaction as its click, before capturing drafts.
for _staging_callback in (
    _stage_preview_element_runtime_field,
    _stage_preview_element_runtime_field_by_name,
    _update_identity_draft_widget,
):
    checkpoint_action_view.register_draft_staging_callback(_staging_callback)


def _preview_design_has_unsaved_changes(element_id: str) -> bool:
    registry = st.session_state.get(esc.CARD_STATE_REGISTRY_KEY, {})
    state = registry.get(element_id) if isinstance(registry, dict) else None
    identity = _identity_drafts().get(str(element_id), {})
    return bool((isinstance(state, dict) and state.get("dirty"))
                or (_is_generator_identifier(element_id) and identity.get("dirty")))


def _preview_design_validation_error(element_id: str) -> str:
    registry = st.session_state.get(esc.CARD_STATE_REGISTRY_KEY, {})
    state = registry.get(element_id) if isinstance(registry, dict) else None
    return str(state.get("validation_error") or "") if isinstance(state, dict) else ""


_PREVIEW_RUNTIME_HELP = {
    "allow_sharing": "Ask the Tool Planner to share only when completed responses express current intent and recipients are connected. When off, ask it not to share. Save runtime settings to apply.",
    "memory_summarize": "At the memory limit, summarize older entries. When off, omit the oldest entries instead.",
    "memory_token_limit": "Maximum raw-memory tokens included in prompts.",
    "self_termination_access": "Allow permanent stopping. Save runtime settings, then define its condition in Design.",
    "temporary_exit_access": "Allow pausing until a return colour appears. Save runtime settings, then define its rules in Design.",
}
_PREVIEW_GENERATOR_RUNTIME_HELP = {
    "element_active": "Allow this Generator to execute and receive docked work.",
    "abm_snapshot_access": "All: the entire grid. Local: the subgrid for each unique inbound Agent sender. None: no spatial snapshot. Network connections remain available.",
}


def _render_element_window_runtime_fields(
    element_kind: str,
    element_id: str,
    form_data: dict[str, Any],
    saved_settings_slot: Any,
) -> None:
    """Render the window's runtime fields with explicit draft staging.

    The mounted forms buffer browser input until submit, which a
    section change or Close would drop. The window therefore stages
    every edit into a disposable per-element draft as it is made and
    prefills from that draft; only the Save button commits canonically,
    beneath the shared loader.
    """

    cover_slot, resumed, cover_save = _open_design_window_save_cover(element_id)
    _render_element_window_runtime_field_inputs(
        element_kind, element_id, form_data, saved_settings_slot, cover_save,
    )
    _close_design_window_save_cover(cover_slot, resumed)


def _render_element_window_runtime_field_inputs(
    element_kind: str,
    element_id: str,
    form_data: dict[str, Any],
    saved_settings_slot: Any,
    save_cover: Callable[[], None],
) -> None:
    if element_kind == "generator":
        fields = _PREVIEW_GENERATOR_RUNTIME_FIELDS
        help_texts = _PREVIEW_GENERATOR_RUNTIME_HELP
    else:
        fields = _PREVIEW_AGENT_RUNTIME_FIELDS
        help_texts = (
            _CLUSTER_RUNTIME_FIELD_HELP
            if element_kind == "cluster"
            else _AGENT_RUNTIME_FIELD_HELP
        )
    values = pew.staged_runtime_values(
        st.session_state,
        element_id,
        form_data,
        fields,
        _PREVIEW_RUNTIME_FIELD_DEFAULTS,
    )

    help_texts = {**help_texts, **(_PREVIEW_RUNTIME_HELP if element_kind != "generator" else {})}
    runtime_draft = pew.load_runtime_draft(st.session_state, element_id)
    if saved_settings_slot is not None and any(
        value != form_data.get(field, _PREVIEW_RUNTIME_FIELD_DEFAULTS.get(field))
        for field, value in runtime_draft.items()
    ):
        saved_settings_slot.badge("Unsaved changes", color="gray")

    def widget_key(field: str) -> str:
        return f"preview_element_runtime_{field}_{element_id}"

    # A partial over a module-level handler (not a closure) so the checkpoint
    # sync hook can recognise and replay it.
    stage = functools.partial(_stage_preview_element_runtime_field_by_name, element_id)

    if element_kind == "generator":
        element_active = st.checkbox(
            "Generator is active",
            value=bool(values.get("element_active", True)),
            key=widget_key("element_active"),
            on_change=stage,
            args=("element_active",),
            help=help_texts["element_active"],
        )
        current_abm_access = normalize_generator_abm_access(
            values.get("abm_snapshot_access", "none")
        )
        abm_snapshot_access = st.selectbox(
            "Spatial data access",
            options=list(GENERATOR_ABM_ACCESS_VALUES),
            index=list(GENERATOR_ABM_ACCESS_VALUES).index(current_abm_access),
            format_func=generator_abm_access_label,
            key=f"generator_abm_snapshot_access_{element_id}",
            on_change=functools.partial(
                _stage_preview_element_runtime_field,
                element_id,
                "abm_snapshot_access",
                f"generator_abm_snapshot_access_{element_id}",
            ),
            help=help_texts["abm_snapshot_access"],
        )
        save_clicked = st.button(
            "Save generator runtime settings",
            key=f"preview_element_save_runtime_{element_id}",
            type="primary",
            width="stretch",
            **design_window_routing.action_kwargs("runtime_save", element_id),
        )
        if design_window_routing.action_triggered(save_clicked, "runtime_save", element_id):
            save_cover()
            _save_preview_element_runtime_settings(
                "generator",
                element_id,
                form_data,
                {
                    "element_active": bool(element_active),
                    "abm_snapshot_access": normalize_generator_abm_access(
                        abm_snapshot_access
                    ),
                },
                saved_settings_slot,
            )
        return

    retrieval_values = esc.render_pathway_runtime_fields(values, key_for=widget_key, on_change=stage)
    memory_col, limit_col = st.columns(2)
    with memory_col:
        memory_summarize = st.checkbox(
            "Summarize older memory",
            value=bool(values.get("memory_summarize", True)),
            key=widget_key("memory_summarize"),
            on_change=stage,
            args=("memory_summarize",),
            help=help_texts["memory_summarize"],
        )
    with limit_col:
        memory_token_limit = st.number_input(
            "Memory limit (tokens)",
            min_value=1,
            step=1,
            value=int(values.get("memory_token_limit", AGENT_MEMORY_TOKEN_LIMIT_DEFAULT)),
            key=widget_key("memory_token_limit"),
            on_change=stage,
            args=("memory_token_limit",),
            help=help_texts["memory_token_limit"],
        )
    allow_sharing = st.checkbox(
        "Allow sharing",
        value=bool(values.get("allow_sharing", True)),
        key=widget_key("allow_sharing"),
        on_change=stage,
        args=("allow_sharing",),
        help=help_texts["allow_sharing"],
    )
    self_termination_access = st.checkbox(
        "Self-termination",
        value=bool(values.get("self_termination_access", False)),
        key=widget_key("self_termination_access"),
        on_change=stage,
        args=("self_termination_access",),
        help=help_texts["self_termination_access"],
    )
    temporary_exit_access = st.checkbox(
        "Temporary exit",
        value=bool(values.get("temporary_exit_access", False)),
        key=widget_key("temporary_exit_access"),
        on_change=stage,
        args=("temporary_exit_access",),
        help=help_texts["temporary_exit_access"],
    )
    current_abm_access = normalize_abm_snapshot_access(
        values.get("abm_snapshot_access", "personal")
    )
    abm_access_key = f"{element_kind}_abm_snapshot_access_{element_id}"
    abm_snapshot_access = st.selectbox(
        "Spatial data access",
        options=list(ABM_SNAPSHOT_ACCESS_VALUES),
        index=list(ABM_SNAPSHOT_ACCESS_VALUES).index(current_abm_access),
        format_func=abm_snapshot_access_label,
        key=abm_access_key,
        on_change=functools.partial(
            _stage_preview_element_runtime_field,
            element_id,
            "abm_snapshot_access",
            abm_access_key,
        ),
        help=help_texts["abm_snapshot_access"],
    )
    save_label = (
        "Save shared runtime settings" if element_kind == "cluster" else "Save agent runtime settings"
    )
    save_clicked = st.button(
        save_label,
        key=f"preview_element_save_runtime_{element_id}",
        type="primary",
        width="stretch",
        **design_window_routing.action_kwargs("runtime_save", element_id),
    )
    if design_window_routing.action_triggered(save_clicked, "runtime_save", element_id):
        save_cover()
        _save_preview_element_runtime_settings(
            element_kind,
            element_id,
            form_data,
            {
                **retrieval_values,
                "memory_summarize": bool(memory_summarize),
                "memory_token_limit": int(memory_token_limit),
                "abm_snapshot_access": normalize_abm_snapshot_access(
                    abm_snapshot_access
                ),
                "allow_sharing": bool(allow_sharing),
                "self_termination_access": bool(self_termination_access),
                "temporary_exit_access": bool(temporary_exit_access),
            },
            saved_settings_slot,
        )


def _render_agent_element_window_panel(panel_target: dict[str, Any]) -> None:
    _render_agent_element_setup_panel(panel_target, window_mode=True)


def _render_generator_element_window_panel(panel_target: dict[str, Any]) -> None:
    _render_generator_element_setup_panel(panel_target, window_mode=True)


def _render_cluster_element_window_panel(panel_target: dict[str, Any]) -> None:
    _render_cluster_element_setup_panel(panel_target, window_mode=True)


def _element_window_target_label(panel_target: dict[str, Any]) -> str:
    for node_object in list(getattr(panel_target["active_layer"], "nodes", []) or []):
        element_id = str(getattr(node_object, "id", "") or "").strip()
        if element_id == str(panel_target["element_id"]):
            return _element_settings_node_label(node_object, element_id)
    return str(panel_target["element_id"])


def _preview_element_window_context() -> dict[str, Any] | None:
    """Resolve the fresh canonical target into stable header identity."""

    target = _resolve_element_settings_target(
        st.session_state.get("element_settings_selected_layer_idx"),
        st.session_state.get("element_settings_selected_element_id"),
    )
    if target is None:
        return None
    element_id = str(target["element_id"])
    if _preview_element_settings_view(element_id) == ELEMENT_SETTINGS_VIEW_SETTINGS:
        section = "runtime"
    elif _is_generator_identifier(element_id):
        section = "generator_design"
    elif _element_window_identity_only(target):
        section = "identity"
    else:
        section = _element_window_active_section(target)
    return {
        "type": str(target["element_type"]),
        "layer_label": _layer_option_label(
            target["active_layer"],
            int(target["layer_idx"]),
        ),
        "element_label": _element_window_target_label(target),
        "element_id": element_id,
        # Checkpoint origin only; the window header renders no extra copy.
        "section": section,
    }


def _on_preview_element_window_close() -> None:
    """Explicit Close (widget callback): dismiss the window; never save.

    Unfinished editor values are detached from widget cleanup first, then
    only the window host reruns: the page and its chart stay mounted and
    the disposable drafts stay for the next open.
    """

    from simulation_engine.interface_designs import dashboard_preview
    dashboard_preview.retain_editor_values()
    pew.close_element_window(st.session_state)
    design_window_routing.discard_intents()
    design_window_routing.rerun_host(fallback=_legacy_preview_element_window_close)


def _legacy_preview_element_window_close() -> None:
    """Close without a registered host: the earlier app-rerun dismissal.

    It may reuse the unchanged topology chart once, beneath the shared
    loader in Preview (a presentation transition only).
    """

    pew.request_close_chart_reuse(st.session_state)
    if st.session_state.get("simulation_dashboard_layout") == "Preview":
        from simulation_engine.interface_designs.dashboard_workflow_view import current_route
        dashboard_transition_view.request_close(st.session_state, current_route(st.session_state))
    design_window_routing.refresh_app("legacy_close")


def _render_preview_element_window() -> None:
    """Mount the single design window from its host fragment.

    Invoked only by ``pew.render_window_host`` (never inside a fragment
    callback) so the Streamlit single-dialog limit and fragment rules
    hold. The canonical target is resolved fresh on every render.
    """

    _guard_workspace_fragment()

    layer_idx = st.session_state.get("element_settings_selected_layer_idx")
    element_id = st.session_state.get("element_settings_selected_element_id")
    if _resolve_element_settings_target(layer_idx, element_id) is None:
        _clear_stale_element_settings_selection()
        pew.clear_runtime_draft(st.session_state, str(element_id or ""))
        pew.close_element_window(st.session_state)
        return
    pew.element_window(
        context=_preview_element_window_context,
        render_content=_render_preview_element_window_content,
        on_close=_on_preview_element_window_close,
    )


def _render_preview_element_window_content(
    nav_area: Any,
    editor_area: Any,
) -> None:
    """Render the window body: production panels plus section navigation."""

    target = _resolve_element_settings_target(
        st.session_state.get("element_settings_selected_layer_idx"),
        st.session_state.get("element_settings_selected_element_id"),
    )
    if target is None:
        element_id = st.session_state.get("element_settings_selected_element_id")
        _clear_stale_element_settings_selection()
        pew.clear_runtime_draft(st.session_state, str(element_id or ""))
        pew.close_element_window(st.session_state)
        with editor_area:
            render_empty_state("This element is no longer available.")
        design_window_routing.refresh_app("stale_target")
    # Reconcile retired Preview routes before any editor widgets mount.
    if target["element_type"] == "Agent":
        if _element_window_active_section(target) in (
            esc.AGENT_SECTION_PROFILE, esc.AGENT_SECTION_PATHWAYS,
        ):
            esc.set_expanded_section(str(target["element_id"]), esc.AGENT_SECTION_TASKS)
            _activate_identity_card(_identity_active_key(str(target["element_id"])))
    with editor_area:
        # The window replaces the mounted fragment as the once-only owner
        # of the import-event queue and feedback toasts.
        if _process_pending_cluster_profile_import_events():
            design_window_routing.refresh_app("profile_import")
        _drain_element_setup_feedback()
        if _is_cross_layer_synthetic(target["active_layer"]):
            render_read_only("Edit this element on its source layer.")
            st.caption(f"**ID:** {target['element_id']}")
            return
        element_setup_view.render_selected_element_setup_panel(
            target,
            is_agent_identifier=_is_agent_identifier,
            is_generator_identifier=_is_generator_identifier,
            is_cluster_identifier=is_cluster_id,
            render_agent_panel=_render_agent_element_window_panel,
            render_generator_panel=_render_generator_element_window_panel,
            render_cluster_panel=_render_cluster_element_window_panel,
        )
    with nav_area:
        with st.container(key="preview_element_window_nav_content"):
            _render_element_window_navigation(target)


def _render_topology_element_setup_card() -> None:
    """Render the picker and one nested, element-scoped editor fragment."""

    with st.container(border=True, key="topology_element_settings_card"):
        st.header("Element setup")
        _render_element_settings_element_picker()
        panel_target = _resolve_element_settings_target(
            st.session_state.get("element_settings_selected_layer_idx"),
            st.session_state.get("element_settings_selected_element_id"),
        )
        if panel_target is None:
            _clear_stale_element_settings_selection()
            if not _available_element_settings_options():
                render_empty_state("No editable elements in the current view.")
            return
        _render_selected_element_setup_fragment(
            int(panel_target["layer_idx"]),
            str(panel_target["element_id"]),
        )


@st.fragment
def _render_topology_workspace_fragment() -> None:
    """Synchronize Toolbox, Architecture, and Element Setup in one rerun."""

    _guard_workspace_fragment()
    with st.container(key="topology_workspace"):
        toolbox_col, architecture_col, panel3_col = st.columns(
            [3, 6, 5],
            gap="small",
        )
        with toolbox_col:
            _render_topology_toolbox_card()
        with architecture_col:
            _render_topology_architecture_card()
        with panel3_col:
            _render_topology_element_setup_card()
    st.session_state["_configuration_upstream_rendered_signature"] = _configuration_upstream_signature()


def _configuration_upstream_signature() -> tuple[str, bool, bool, bool]:
    """State reflected by controls outside the configuration owner."""
    return (
        str(st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY) or ""),
        bool(st.session_state.get("is_network_locked", False)),
        network_unlock_is_blocked(st.session_state),
        bool(st.session_state.get("simulation_headless_project_active", False)),
    )


def _design_window_visible_signature() -> tuple[Any, ...]:
    """State the page renders outside the design window.

    Hierarchy rows, canvas nodes (label, kind, active, hidden), the
    selection and the upstream lock/worker controls. A window commit that
    changes any of it refreshes the page instead of only the window body.
    """

    state = st.session_state.get(PLOTLY_TOPOLOGY_STATE_KEY)
    nodes: tuple[Any, ...] = ()
    if isinstance(state, pte.TopologyEditorState):
        nodes = tuple(sorted(
            (str(node.id), pte.node_kind(node), pte.node_label(node),
             pte.node_active(state, node), bool(node.hidden))
            for node in pte.all_nodes(state)
        ))
    return (
        _configuration_upstream_signature(),
        st.session_state.get("element_settings_selected_layer_idx"),
        st.session_state.get("element_settings_selected_element_id"),
        nodes,
    )


design_window_routing.register_visible_signature(_design_window_visible_signature)


def _synchronize_configuration_upstream_controls() -> None:
    """Check for an active project worker and refresh changed upstream controls."""
    project_id = str(st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY) or "").strip()
    if project_id:
        try:
            active = _simulation_run_is_nonterminal(_read_project_simulation_view(project_id))
        except Exception:
            logger.exception("Simulation ownership could not be verified during configuration")
            active = True
        st.session_state.simulation_headless_project_active = active
    rendered = st.session_state.get("_configuration_upstream_rendered_signature")
    if rendered is not None and rendered != _configuration_upstream_signature():
        st.rerun()


@st.fragment(key=CONFIGURATION_FRAGMENT_KEY)
def _render_configuration_workspace_fragment() -> None:
    """Coordinate lock boundaries while nested editors keep draft edits local."""
    _guard_workspace_fragment()
    _synchronize_configuration_upstream_controls()
    with runtime_authoring_context(lambda: _require_active_idle_simulation_project(st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY))), configuration_render_context(CONFIGURATION_FRAGMENT_KEY):
        sim_loop_content = None
        simulation_worker_active = bool(
            st.session_state.get("simulation_headless_project_active", False)
        )
        # Every configuration row stays behind the topology lock so it is authored
        # against a stable network and appears in forward dependency order.
        if st.session_state.is_network_locked:
            # LLM owns a dedicated full-width row immediately after Network Topology.
            with st.container(key="llm_configuration_workspace"):
                st.divider()
                st.header("LLM Configuration")
                render_sim_engine_llm_configuration(
                    downstream_locked=llm_unlock_is_blocked(st.session_state),
                    configuration_fragment_key=CONFIGURATION_FRAGMENT_KEY,
                )

            flush_configuration_refresh()

            # New sessions reveal ABM only after LLM lock. Existing restored or
            # partially unwound ABM locks stay visible so users can reverse-unlock them.
            if (
                st.session_state.llm_locked
                or abm_progress_is_locked(st.session_state)
            ):
                render_abm_design_section(configuration_fragment_key=CONFIGURATION_FRAGMENT_KEY)
                flush_configuration_refresh()

            # Lifecycle and Exposure are sibling policies in one equal-width row.
            if st.session_state.abm_design_locked:
                with st.container(key="lifecycle_exposure_workspace"):
                    lifecycle_configuration_col, exposure_design_col = st.columns(
                        [1, 1],
                        gap="large",
                    )
                    with lifecycle_configuration_col:
                        render_lifecycle_configuration_section(configuration_fragment_key=CONFIGURATION_FRAGMENT_KEY)
                    flush_configuration_refresh()
                    with exposure_design_col:
                        render_exposure_design_section(configuration_fragment_key=CONFIGURATION_FRAGMENT_KEY)
                    flush_configuration_refresh()

            if st.session_state.abm_design_locked or st.session_state.get("sim_loop_locked"):
                sim_loop_content = build_sim_loop_content(
                    layers=st.session_state.layer_,
                    agent_descriptors=st.session_state.get(
                        "agent_descriptors", {}
                    ),
                    generator_descriptors=st.session_state.get(
                        "generator_descriptors", {}
                    ),
                    lifecycle_colors=_extract_locked_lifecycle_colors(),
                    resolve_cluster_membership_fn=resolve_cluster_membership,
                    is_agent_identifier_fn=_is_agent_identifier,
                    is_generator_identifier_fn=_is_generator_identifier,
                )

        if not st.session_state.is_network_locked:
            # Restored frozen configurations remain inspectable while upstream
            # prerequisites are incomplete. Native owners still guard editing.
            if st.session_state.get("lifecycle_locked"):
                render_lifecycle_configuration_section(configuration_fragment_key=CONFIGURATION_FRAGMENT_KEY)
                flush_configuration_refresh()
            if st.session_state.get("exposure_locked"):
                render_exposure_design_section(configuration_fragment_key=CONFIGURATION_FRAGMENT_KEY)
                flush_configuration_refresh()
            if st.session_state.get("sim_loop_locked"):
                sim_loop_content = _build_preview_execution_content()

        run_workspace_available = simulation_worker_active
        if sim_loop_content is not None:
            render_sim_loop_config(
                sim_loop_content,
                llm_locked=st.session_state.llm_locked,
                provider_locked=st.session_state.provider_locked,
                configuration_fragment_key=CONFIGURATION_FRAGMENT_KEY,
                synchronize=_synchronize_configuration_upstream_controls,
            )
            flush_configuration_refresh()
            run_workspace_available = run_workspace_available or bool(
                st.session_state.llm_locked and st.session_state.sim_loop_locked
            )

        if run_workspace_available:
            with st.container(key="post_sim_loop_configuration_workspace"):
                _post_loop_left, post_sim_loop_center, _post_loop_right = st.columns(
                    [3, 6, 5],
                    gap="small",
                )
                with post_sim_loop_center:
                    _render_run_section()




def _build_preview_execution_content():
    """Feed the new presentation with the same production content owner."""
    return build_sim_loop_content(
        layers=st.session_state.layer_,
        agent_descriptors=st.session_state.get('agent_descriptors', {}),
        generator_descriptors=st.session_state.get('generator_descriptors', {}),
        lifecycle_colors=_extract_locked_lifecycle_colors(),
        resolve_cluster_membership_fn=resolve_cluster_membership,
        is_agent_identifier_fn=_is_agent_identifier,
        is_generator_identifier_fn=_is_generator_identifier,
    )


def _render_new_dashboard_workflow():
    from simulation_engine.interface_designs.dashboard_workflow_view import render_workflow
    with runtime_authoring_context(lambda: _require_active_idle_simulation_project(st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY))):
        render_workflow(synchronize=_synchronize_configuration_upstream_controls,
                        execution_content=_build_preview_execution_content,
                        build_locked_step0=build_step_0_plan,
                        run_view=_render_run_section)


active_layer = None
node_selected  : bool = False


def _initialize_simulation_workspace_state() -> None:
    """Fill missing defaults without replacing populated workspace values."""
    existing_design = workspace_session_state.has_existing_design(st.session_state)
    if "agent_descriptors" not in st.session_state:
        st.session_state.agent_descriptors = {}
    if "generator_descriptors" not in st.session_state:
        st.session_state.generator_descriptors = {}
    if "element_import_context" not in st.session_state:
        st.session_state.element_import_context = {}
    if "new_cluster_agent_count" not in st.session_state:
        st.session_state.new_cluster_agent_count = CLUSTER_AGENT_DEFAULT

    if "new_cluster_radius" not in st.session_state:
        st.session_state.new_cluster_radius = CLUSTER_RADIUS_DEFAULT

    if "layer_" not in st.session_state:
        st.session_state.layer_ = []

    if "flow_state" not in st.session_state:
        replace_flow_state(nodes=[], edges=[])

    if "active_layer_idx" not in st.session_state:
        st.session_state.active_layer_idx = None
    if "element_settings_selected_layer_idx" not in st.session_state:
        st.session_state.element_settings_selected_layer_idx = None
    if "element_settings_selected_element_id" not in st.session_state:
        st.session_state.element_settings_selected_element_id = None
    if ELEMENT_SETTINGS_SAVE_RECEIPTS_KEY not in st.session_state:
        st.session_state[ELEMENT_SETTINGS_SAVE_RECEIPTS_KEY] = {}

    if "cross_layer_mount_guard" not in st.session_state:
        st.session_state.cross_layer_mount_guard = None

    if "layer_mount_guard" not in st.session_state:
        st.session_state.layer_mount_guard = None

    if "canvas_layout" not in st.session_state:
        st.session_state.canvas_layout = RadialLayout(node_node_spacing=90)

    if "collapsed_by_layer" not in st.session_state:
        st.session_state.collapsed_by_layer = {}

    if "cluster_hub_positions_by_layer" not in st.session_state:
        st.session_state.cluster_hub_positions_by_layer = {}

    if "spawn_anchor_by_layer" not in st.session_state:
        st.session_state.spawn_anchor_by_layer = {}

    if "spawn_count_by_layer" not in st.session_state:
        st.session_state.spawn_count_by_layer = {}

    if "signaling_payload_batch" not in st.session_state:
        st.session_state.signaling_payload_batch = []

    if "is_network_locked" not in st.session_state and not existing_design:
        st.session_state.is_network_locked = False
    if "network_lock_error" not in st.session_state:
        st.session_state.network_lock_error = None
    if "active_run_id" not in st.session_state:
        st.session_state.active_run_id = None
    if "last_loaded_artifact_id" not in st.session_state:
        st.session_state.last_loaded_artifact_id = None
    if "artifact_restore_notice" not in st.session_state:
        st.session_state.artifact_restore_notice = None
    if "last_saved_artifact_path" not in st.session_state:
        st.session_state.last_saved_artifact_path = None

    # ABM authoring state (available after topology lock).
    if "decision_points" not in st.session_state:
        st.session_state.decision_points = [
            {"id": str(uuid4()), "name": "Decision point 1"}
        ]
    if "grid_lock" not in st.session_state:
        st.session_state.grid_lock = False
    if "dp_colors" not in st.session_state:
        st.session_state.dp_colors = {}
    if "dp_is_saved" not in st.session_state:
        st.session_state.dp_is_saved = {}
    if "locked_grid_size" not in st.session_state:
        st.session_state.locked_grid_size = None
    if "locked_subgrid_size" not in st.session_state:
        st.session_state.locked_subgrid_size = None
    if "locked_simulation_type" not in st.session_state:
        st.session_state.locked_simulation_type = None
    if "abm_design_locked" not in st.session_state:
        st.session_state.abm_design_locked = False
    if "abm_authoring_mode" not in st.session_state:
        st.session_state.abm_authoring_mode = MANUAL_ABM_MODE
    if "locked_abm_payload" not in st.session_state:
        st.session_state.locked_abm_payload = None
    if "abm_lock_error" not in st.session_state:
        st.session_state.abm_lock_error = None
    spawn_design.ensure_spawn_design_state(st.session_state)
    if "lifecycle_locked" not in st.session_state:
        st.session_state.lifecycle_locked = False
    if "lifecycle_locked_payload" not in st.session_state:
        st.session_state.lifecycle_locked_payload = None
    if "lifecycle_rule_rows" not in st.session_state:
        st.session_state.lifecycle_rule_rows = []
    if "lifecycle_rule_source_signature" not in st.session_state:
        st.session_state.lifecycle_rule_source_signature = None
    if "lifecycle_lock_error" not in st.session_state:
        st.session_state.lifecycle_lock_error = None
    ensure_exposure_design_state()

    # Aggregate Generator + six-stage Agent LLM configuration.
    if "sim_engine_llm_configuration" not in st.session_state:
        st.session_state.sim_engine_llm_configuration = {
            "schema_version": SIM_ENGINE_LLM_SCHEMA_VERSION,
            "generator": {
                role: None for role in SIM_ENGINE_GENERATOR_LLM_ROLES
            },
            "agent": {role: None for role in SIM_ENGINE_AGENT_LLM_ROLES},
            "all_locked": False,
        }
    if "llm_locked" not in st.session_state:
        st.session_state.llm_locked = False
    if "provider_locked" not in st.session_state:
        st.session_state.provider_locked = False

    # Simulation-loop planning state (available after LLM lock).
    ensure_sim_loop_config_state()

    if "simulation_last_step_0_plan" not in st.session_state:
        st.session_state.simulation_last_step_0_plan = None
    if "simulation_last_run_report" not in st.session_state:
        st.session_state.simulation_last_run_report = None
    if "simulation_last_run_error" not in st.session_state:
        st.session_state.simulation_last_run_error = None
    if "simulation_last_run_status" not in st.session_state:
        st.session_state.simulation_last_run_status = None
    if "simulation_last_run_at" not in st.session_state:
        st.session_state.simulation_last_run_at = None
    if "simulation_headless_attempt_id" not in st.session_state:
        st.session_state.simulation_headless_attempt_id = None
    if "simulation_headless_project_active" not in st.session_state:
        st.session_state.simulation_headless_project_active = False
    if "simulation_headless_terminal_rerun_key" not in st.session_state:
        st.session_state.simulation_headless_terminal_rerun_key = None
    if "simulation_headless_report_cache_key" not in st.session_state:
        st.session_state.simulation_headless_report_cache_key = None
    if "restored_artifact_source_run_id" not in st.session_state:
        st.session_state.restored_artifact_source_run_id = None
    if "contract_editor_active_element_id" not in st.session_state:
        st.session_state.contract_editor_active_element_id = None
    if TOPOLOGY_SEQUENCE_DIAGRAM_VIEW_KEY not in st.session_state:
        st.session_state[TOPOLOGY_SEQUENCE_DIAGRAM_VIEW_KEY] = False


from simulation_engine.interface_designs import dashboard_preview
dashboard_preview.resolve_layout()
project_popup.retain_fields()

# --- Streamlit application bootstrap and persistent session-state defaults ---
# First element on every run: while a pending artifact load or project switch
# is applied, a queued network import runs, a committed import or toolbox
# action reruns to remount the workspace it replaced, or a design-window Close
# returns to the workspace, its marker keeps the Preview workspace covered
# until the workspace sends its own cover. A window opened from an Elements
# row shows the same loader until it mounts.
_workspace_replacement_slot = st.empty()
if st.session_state.get("simulation_dashboard_layout") == "Preview" and (
    PENDING_PROJECT_SWITCH_KEY in st.session_state
    or PENDING_ARTIFACT_LOAD_KEY in st.session_state
    or project_popup.NETWORK_IMPORT_KEY in st.session_state
    or dashboard_transition_view.REPLACEMENT_KEY in st.session_state
    or dashboard_transition_view.close_pending(st.session_state)
):
    dashboard_transition_view.signal_replacement(_workspace_replacement_slot)
elif st.session_state.get("simulation_dashboard_layout") == "Preview" and pew.window_opening(
    st.session_state
):
    dashboard_transition_view.signal_replacement(_workspace_replacement_slot, opening=True)
_apply_pending_simulation_project_switch()
_initialize_simulation_workspace_state()
_pending_network_import = st.session_state.pop(project_popup.NETWORK_IMPORT_KEY, None)
if _pending_network_import is not None:
    if _pending_network_import["project_id"] == st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY):
        _apply_project_network_import(
            _pending_network_import["publication_id"], _pending_network_import["token"],
            use_publication_cache=True, deferred=True,
        )
if _BITA_LOGO_PATH.is_file():
    st.image(str(_BITA_LOGO_PATH), width=170)
_render_simulation_engine_title()

# Apply a deferred artifact load (if any) before any widget is instantiated,
# so writing widget-keyed session state is allowed on this run.
if PENDING_ARTIFACT_LOAD_KEY in st.session_state:
    # An artifact replacement never reuses the previous design's chart.
    pew.discard_chart_html_cache(st.session_state)
_apply_pending_simulation_artifact_load()
if not st.session_state.get(project_popup.OPEN_KEY):
    _render_artifact_restore_failure()
workspace_session_state.finish_initialization(st.session_state)
project_workspace_view._sync_worker_status(_ensure_simulation_project, _read_project_simulation_view, _simulation_run_is_nonterminal)
_guard_workspace_fragment()
if not st.session_state.pop('_simulation_entry_sidebar', False):
    project_popup.render_sidebar()
if st.session_state.pop(TOPOLOGY_SEQUENCE_DIAGRAM_VIEW_PENDING_KEY, False):
    st.session_state[TOPOLOGY_SEQUENCE_DIAGRAM_VIEW_KEY] = True

# Main three-column layout:
# - toolbox_col: authoring actions
# - architecture_col: interactive topology canvas and lock controls
# - panel3_col: selected-element settings
st.markdown(
    """
    <div class="simulation-engine-flat-page-marker"></div>
    """
    + SIMULATION_ENGINE_FLAT_DARK_CSS
    + """
    <style>
    .st-key-topology_workspace [data-testid="stHorizontalBlock"]:has(
        .st-key-topology_toolbox_card
    ),
    .st-key-abm_workspace [data-testid="stHorizontalBlock"]:has(
        .st-key-abm_parameters_card
    ) {
        align-items: stretch;
    }
    .st-key-topology_workspace [data-testid="stHorizontalBlock"]:has(
        .st-key-topology_toolbox_card
    ) > [data-testid="stColumn"],
    .st-key-abm_workspace [data-testid="stHorizontalBlock"]:has(
        .st-key-abm_parameters_card
    ) > [data-testid="stColumn"] {
        display: flex;
        flex-direction: column;
    }
    .st-key-topology_workspace [data-testid="stHorizontalBlock"]:has(
        .st-key-topology_toolbox_card
    ) > [data-testid="stColumn"] > div,
    .st-key-abm_workspace [data-testid="stHorizontalBlock"]:has(
        .st-key-abm_parameters_card
    ) > [data-testid="stColumn"] > div {
        flex: 1 1 auto;
        height: 100%;
    }
    .st-key-topology_toolbox_card,
    .st-key-topology_architecture_card,
    .st-key-topology_element_settings_card,
    .st-key-abm_parameters_card,
    .st-key-abm_spawn_card,
    .st-key-abm_color_card {
        height: 100%;
    }
    @media (max-width: 700px) {
        .st-key-sim_engine_llm_split
        > [data-testid="stLayoutWrapper"]
        > [data-testid="stHorizontalBlock"],
        .st-key-lifecycle_exposure_workspace
        > [data-testid="stLayoutWrapper"]
        > [data-testid="stHorizontalBlock"] {
            flex-direction: column;
        }
        .st-key-sim_engine_llm_split
        > [data-testid="stLayoutWrapper"]
        > [data-testid="stHorizontalBlock"]
        > [data-testid="stColumn"],
        .st-key-lifecycle_exposure_workspace
        > [data-testid="stLayoutWrapper"]
        > [data-testid="stHorizontalBlock"]
        > [data-testid="stColumn"] {
            width: 100%;
            flex: 1 1 100%;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)
# Opt-in presentation shell. Original component owners remain available.
from simulation_engine.interface_designs import dashboard_preview
from simulation_engine.interface_designs import abm_workspace_view

pew.begin_full_app_render(st.session_state)
try:
    if dashboard_preview.render_layout_selector() == "Original":
        # Original keeps its inline panel and legacy native dialogs.
        project_popup.discard()
        _render_topology_workspace_fragment()
        _render_configuration_workspace_fragment()
        # The first Original render after a checkpoint restore seeds widget
        # defaults; record them so they are not mistaken for explicit edits.
        checkpoint_service.observe_retained_baseline(st.session_state)
    else:
        if st.session_state.get(checkpoint_service.RETAINED_ENVELOPE_KEY) is not None:
            # A checkpoint restored in Original keeps its drafts dormant; they
            # mount here, before any Preview editor, unless Original changed
            # the same owner in the meantime.
            dropped_checkpoint_owners = checkpoint_service.activate_retained_authoring_envelope(
                st.session_state,
                generation=(
                    st.session_state.get(ACTIVE_SIMULATION_PROJECT_KEY),
                    st.session_state.get("active_run_id"),
                ),
                active_run_id=st.session_state.get("active_run_id"),
            )
            if dropped_checkpoint_owners:
                st.toast(
                    "Some restored unfinished edits were replaced by changes made in Original."
                )
        # The popup host is the only project dialog owner and registers on
        # every Preview render, so opening/dismissal rerun only the host.
        project_popup.render_host(_render_popup_project_manager, ensure_ready=_guard_workspace_fragment)
        # The design-window host also registers on every Preview render, so
        # Close reruns only the host. One native dialog at a time: the
        # window stays unmounted while the project popup is open.
        pew.render_window_host(
            _render_preview_element_window,
            blocked=lambda: bool(st.session_state.get(project_popup.OPEN_KEY)),
        )
        dashboard_preview.render_preview(
            toolbox=_render_topology_toolbox_card,
            architecture=_render_topology_architecture_card,
            element=_render_preview_element_hierarchy_card,
            configuration=_render_configuration_workspace_fragment,
            upstream_signature=_configuration_upstream_signature,
            abm_view=abm_workspace_view.render_abm_workspace,
            abm_synchronize=_synchronize_configuration_upstream_controls,
            workflow_view=_render_new_dashboard_workflow,
            ensure_ready=_guard_workspace_fragment,
        )
        _workspace_replacement_slot.empty()
finally:
    # The Close chart-reuse grant belongs to this one full-app render and
    # is dropped even when no chart mounted (other route, sequence view,
    # stopped or interrupted run).
    pew.consume_close_chart_reuse(st.session_state)
