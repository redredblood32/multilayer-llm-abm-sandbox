import streamlit as st 
from streamlit.runtime.scriptrunner import get_script_run_ctx
import pandas as pd
try:
    from pyvis.network import Network
except ImportError:
    Network = None
import streamlit.components.v1 as components 
import plotly.graph_objects as go

import copy
import inspect
import os
from dataclasses import dataclass, replace
import networkx as nx
import importlib
import io
import json
import re
import time
from pathlib import Path
from itertools import combinations
from math import atan2, comb, cos, hypot, pi, sin
from datetime import datetime
from shared_json_io import load_json
from pre_simulation.pathway_builder.llm.llm_config_panel_memory_pathway import (
    render_llm_config_panel_memory_pathway,
)
from pre_simulation.pathway_builder.llm.llm_model_capabilities_memory_pathway import (
    ASYNC_PROVIDERS,
)
from pre_simulation.shared.contracts.end_to_end_contract import (
    extract_agent_grounding_profile_builder_run_id,
    extract_profile_builder_memory_pathway_run_id,
)
from pre_simulation.shared.contracts.agent_grounding_contract import (
    build_agent_grounding_manifest,
    normalize_agent_grounding_manifest,
)
from pre_simulation.pathway_builder.algorithms.algo_1_optimise_sample import (
    MAX_SAMPLE_BUDGET,
    extract_profile_variables,
    maximum_supported_depth,
    optimise_sample_for_depth,
)
from pre_simulation.shared.contracts.profile_variable_contract import (
    flattened_profile_variable_names,
    normalize_variable_names,
    project_profile_values,
)
from pre_simulation.pathway_builder.algorithms.depth_stopping import (
    NOVELTY_DEPTH_STOP_RULE, fresh_stopping_settings, calibration_stop_explanation,
)
from pre_simulation.pathway_builder.algorithms.algo_2_redundancy import (
    DEFAULT_BI_ENCODER_MODEL,
    DEFAULT_LOCAL_BI_ENCODER_BATCH_SIZE,
    DEFAULT_OPENROUTER_BI_ENCODER_BATCH_SIZE,
    DEFAULT_STS_MODEL,
    RedundancySettings,
    make_semantic_scorer,
)
from pre_simulation.pathway_builder.algorithms.calibration_profiles import (
    CalibrationSettings,
    calibration_profile_count,
)
from pre_simulation.pathway_builder.retrieval.openrouter_embeddings import (
    LOCAL_EMBEDDING_PROVIDER,
    OPENROUTER_EMBEDDING_MODEL,
    OPENROUTER_OPENAI_EMBEDDING_MODEL,
    OPENROUTER_EMBEDDING_PROVIDER,
    normalise_embedding_provider,
    normalise_openrouter_model,
    normalise_parallel_requests,
    read_openrouter_config,
    write_openrouter_api_key,
)
from pre_simulation.pathway_builder.checkpoints.models import (
    ArtifactReference,
    MemoryPathwayProjectStore,
    ProjectStatus,
    sha256_path,
)
from pre_simulation.pathway_builder.checkpoints.runtime import (
    CHAT_PROFILE_MANIFEST_ARTIFACT_KEY,
    MemoryPathwayRunRepository,
)
from pre_simulation.pathway_builder.checkpoints import (
    sidebar as memory_pathway_project_sidebar,
)
from pre_simulation.pathway_builder.headless import (
    PathwayRunRequest,
    confirm_pathway_classifier_workload,
    continue_pathway_run,
    read_active_pathway_run_id,
    read_pathway_request_previews,
    read_pathway_resume_override,
    read_pathway_run_view,
    reconcile_pathway_run,
    request_pathway_pause,
    read_pathway_pause_status,
    confirm_pathway_publication_activation,
    request_pathway_cancel,
    start_pathway_run,
)
from pre_simulation.pathway_builder.profile_chat.headless import (
    ProfileChatRunRequest,
    create_profile_chat_conversation,
    finalize_failed_profile_chat_cancel,
    get_or_create_active_profile_chat_conversation,
    list_profile_chat_conversations,
    load_profile_chat_conversation,
    read_active_profile_chat_attempt,
    read_profile_chat_run_view,
    request_profile_chat_cancel,
    retry_profile_chat_turn,
    select_profile_chat_conversation,
    start_profile_chat_turn,
)
from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint
from pre_simulation.shared.run_progress_panel import (
    MinorStep,
    RunProgressView,
    render_run_progress,
    run_progress_view_html,
)
from shared_ui.survey_progress_grid import render_survey_progress_grid
from pre_simulation.shared.project_manager.pathway_adapter import (
    UnifiedPathwayProjectStore,
)
from pre_simulation.shared.project_manager.session import (
    EXECUTION_TOKEN_KEY as PRE_SIMULATION_EXECUTION_TOKEN_KEY,
    PROJECT_CHANGED_KEY as PRE_SIMULATION_PROJECT_CHANGED_KEY,
    ensure_active_project as ensure_pre_simulation_active_project,
    get_store as get_pre_simulation_project_store,
)
from pre_simulation.pathway_builder.orchestration.pathway_order_scheduler import (
    PathwayOrderBatchStore,
    PathwayOrderError,
    build_pathway_order,
    detect_agent_type_catalog,
    validate_complete_order_coverage,
)
from pre_simulation.pathway_builder.ui_feedback import (
    PathwayStatus,
    pathway_run_readiness_status,
    pathway_terminal_copy,
    render_status_badge,
    show_success_toast,
)
from pre_simulation.shared import json_repair as _json_repair
from pre_simulation.pathway_builder.orchestration.memory_pathway_backened import (
    CHAT_MEMORY_TOKEN_LIMIT,
    DEFAULT_CHAT_RAG_TOP_K,
    DEFAULT_PATHWAY_COMBINATION_BATCH_SIZE,
    PATHWAY_TEXT_MERGE_TOKEN_CAP,
    MAX_DECOMPOSITION_QUERIES,
    agent,
    build_pathway_builder_prompt,
    infusion_agent_prompt,
    enumerate_pathways,
    enumerate_profile_facts,
    render_completed_tasks_markdown,
)

if not hasattr(_json_repair, "repair_json_value"):
    _json_repair = importlib.reload(_json_repair)
repair_json_value = _json_repair.repair_json_value

if not bool(st.session_state.get("pre_simulation:hosted", False)):
    st.set_page_config(layout="wide")

PATHWAY_BUILDER_FLAT_DARK_CSS = """
<style>
    .stApp:has(.pathway-builder-flat-page-marker),
    body:has(.pathway-builder-flat-page-marker) {
        --pathway-flat-bg: #000000;
        --pathway-flat-well: #020202;
        --pathway-flat-inset: #030303;
        --pathway-flat-surface: #050505;
        --pathway-flat-metric: #080808;
        --pathway-flat-raised: #090909;
        --pathway-flat-border: #242424;
        --pathway-flat-border-strong: #343434;
        --pathway-flat-text: #f5f5f5;
        --pathway-flat-soft: #c8c8c8;
        --pathway-flat-muted: #8d8d8d;
        --pathway-flat-accent: #8fb7ff;
    }
    .pathway-builder-flat-page-marker {
        display: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stMarkdownContainer"]:has(
        > .pathway-builder-flat-page-marker
    ) {
        display: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker),
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stAppViewContainer"],
    .stApp:has(.pathway-builder-flat-page-marker) [data-testid="stMain"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stMainBlockContainer"] {
        background: var(--pathway-flat-bg);
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    header[data-testid="stHeader"],
    .stApp:has(.pathway-builder-flat-page-marker)
    section[data-testid="stSidebar"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSidebarContent"] {
        background: var(--pathway-flat-bg);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stHeading"] h1,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stHeading"] h2,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stHeading"] h3,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stHeading"] h4,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stHeading"] h5,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stHeading"] h6 {
        color: var(--pathway-flat-text);
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stMarkdownContainer"]:not(:has(
        [data-testid="stPlotlyChart"],
        [data-testid="stIFrame"],
        iframe,
        .js-plotly-plot,
        canvas
    )) {
        color: var(--pathway-flat-soft);
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stCaptionContainer"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stCaptionContainer"] p {
        color: var(--pathway-flat-muted);
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stWidgetLabel"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stWidgetLabel"] p {
        color: var(--pathway-flat-muted);
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stLayoutWrapper"]
    > [data-testid="stVerticalBlock"]:not(:has(
        [data-testid="stPlotlyChart"],
        [data-testid="stIFrame"],
        iframe,
        .js-plotly-plot,
        canvas
    )),
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stForm"]:not(:has(
        [data-testid="stPlotlyChart"],
        [data-testid="stIFrame"],
        iframe,
        .js-plotly-plot,
        canvas
    )) {
        border-color: var(--pathway-flat-border);
        border-radius: 2px;
        background: var(--pathway-flat-surface);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stExpander"] details:not(:has(
        [data-testid="stPlotlyChart"],
        [data-testid="stIFrame"],
        iframe,
        .js-plotly-plot,
        canvas
    )),
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stExpander"] summary:not(:has(
        [data-testid="stPlotlyChart"],
        [data-testid="stIFrame"],
        iframe,
        .js-plotly-plot,
        canvas
    )) {
        border-color: var(--pathway-flat-border);
        border-radius: 2px;
        background: var(--pathway-flat-well);
        color: var(--pathway-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stExpander"] summary:hover {
        background: #171717;
        color: #ffffff;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTabs"] [role="tablist"] {
        border-bottom-color: var(--pathway-flat-border);
        background: transparent;
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTab"] {
        border-radius: 2px 2px 0 0;
        background: transparent;
        color: var(--pathway-flat-muted);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTab"]:hover {
        background: #171717;
        color: var(--pathway-flat-soft);
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTab"][aria-selected="true"] {
        background: var(--pathway-flat-inset);
        color: #ffffff;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTab"] .react-aria-SelectionIndicator {
        background: var(--pathway-flat-accent);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stButton"] button,
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button,
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stDownloadButton"] button,
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stLinkButton"] a,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stChatInputSubmitButton"] {
        border-color: var(--pathway-flat-text);
        border-radius: 2px;
        background: var(--pathway-flat-text);
        color: #000000;
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stButton"] button:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stDownloadButton"] button:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stLinkButton"] a:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stChatInputSubmitButton"]:hover {
        border-color: #ffffff;
        background: #ffffff;
        color: #000000;
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stButton"] button:disabled,
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button:disabled,
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stDownloadButton"] button:disabled,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stChatInputSubmitButton"]:disabled {
        border-color: #303030;
        background: #141414;
        color: #606060;
        box-shadow: none;
        cursor: not-allowed;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stButton"] button [data-testid="stMarkdownContainer"],
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button
    [data-testid="stMarkdownContainer"],
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stDownloadButton"] button
    [data-testid="stMarkdownContainer"],
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stLinkButton"] a [data-testid="stMarkdownContainer"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stChatInputSubmitButton"] [data-testid="stIconMaterial"] {
        color: inherit;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stButton"] button:disabled
    [data-testid="stMarkdownContainer"],
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button:disabled
    [data-testid="stMarkdownContainer"],
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stDownloadButton"] button:disabled
    [data-testid="stMarkdownContainer"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stChatInputSubmitButton"]:disabled
    [data-testid="stIconMaterial"] {
        color: #606060;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [class*="st-key-edit_pathway_order_"]
    div[data-testid="stButton"] button,
    .stApp:has(.pathway-builder-flat-page-marker)
    [class*="st-key-move_up_pathway_order_"]
    div[data-testid="stButton"] button,
    .stApp:has(.pathway-builder-flat-page-marker)
    [class*="st-key-move_down_pathway_order_"]
    div[data-testid="stButton"] button,
    .stApp:has(.pathway-builder-flat-page-marker)
    [class*="st-key-delete_pathway_order_"]
    div[data-testid="stButton"] button,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stDataFrame"] button {
        border-color: transparent;
        border-radius: 2px;
        background: transparent;
        color: var(--pathway-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [class*="st-key-edit_pathway_order_"]
    div[data-testid="stButton"] button:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    [class*="st-key-move_up_pathway_order_"]
    div[data-testid="stButton"] button:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    [class*="st-key-move_down_pathway_order_"]
    div[data-testid="stButton"] button:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    [class*="st-key-delete_pathway_order_"]
    div[data-testid="stButton"] button:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stDataFrame"] button:hover {
        border-color: transparent;
        background: #171717;
        color: #ffffff;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [class*="st-key-edit_pathway_order_"]
    div[data-testid="stButton"] button:disabled,
    .stApp:has(.pathway-builder-flat-page-marker)
    [class*="st-key-move_up_pathway_order_"]
    div[data-testid="stButton"] button:disabled,
    .stApp:has(.pathway-builder-flat-page-marker)
    [class*="st-key-move_down_pathway_order_"]
    div[data-testid="stButton"] button:disabled,
    .stApp:has(.pathway-builder-flat-page-marker)
    [class*="st-key-delete_pathway_order_"]
    div[data-testid="stButton"] button:disabled {
        border-color: transparent;
        background: transparent;
        color: #606060;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSelectbox"] [role="group"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stMultiSelect"] [role="group"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTextInputRootElement"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTextAreaRootElement"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stNumberInputContainer"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stChatInput"] {
        border-color: var(--pathway-flat-border-strong);
        border-radius: 2px;
        background: var(--pathway-flat-raised);
        color: var(--pathway-flat-text);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSelectbox"] [role="group"]:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stMultiSelect"] [role="group"]:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTextInputRootElement"]:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTextAreaRootElement"]:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stNumberInputContainer"]:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stChatInput"]:hover {
        border-color: #505050;
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSelectbox"] [role="group"]:focus-within,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stMultiSelect"] [role="group"]:focus-within,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTextInputRootElement"]:focus-within,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTextAreaRootElement"]:focus-within,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stNumberInputContainer"]:focus-within,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stChatInput"]:focus-within {
        border-color: var(--pathway-flat-accent);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSelectbox"] input,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stMultiSelect"] input,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTextInputRootElement"] input,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTextAreaRootElement"] textarea,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stNumberInputField"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stChatInputTextArea"] {
        background: transparent;
        color: var(--pathway-flat-text);
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    input::placeholder,
    .stApp:has(.pathway-builder-flat-page-marker)
    textarea::placeholder {
        color: #606060;
        opacity: 1;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    input:disabled,
    .stApp:has(.pathway-builder-flat-page-marker)
    textarea:disabled {
        color: #606060;
        -webkit-text-fill-color: #606060;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stNumberInputStepDown"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stNumberInputStepUp"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTextInputRootElement"] > button,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSelectbox"] [role="group"] > button,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stMultiSelect"] [role="group"] > button {
        border-color: var(--pathway-flat-border-strong);
        border-radius: 2px;
        background: transparent;
        color: var(--pathway-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stNumberInputStepDown"]:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stNumberInputStepUp"]:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTextInputRootElement"] > button:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSelectbox"] [role="group"] > button:hover,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stMultiSelect"] [role="group"] > button:hover {
        background: #171717;
        color: #ffffff;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stFileUploaderDropzone"] {
        border-color: var(--pathway-flat-border-strong);
        border-radius: 2px;
        background: var(--pathway-flat-raised);
        color: var(--pathway-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stFileUploaderDropzone"] button {
        border-color: var(--pathway-flat-text);
        border-radius: 2px;
        background: var(--pathway-flat-text);
        color: #000000;
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stFileUploaderDropzone"] button:disabled {
        border-color: #303030;
        background: #141414;
        color: #606060;
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stCheckbox"] button[role="switch"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stCheckbox"]
    label:has(input[role="switch"]) > div:first-of-type {
        border-color: var(--pathway-flat-border-strong);
        border-radius: 2px;
        background: #141414;
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stCheckbox"] button[role="switch"][aria-checked="true"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stCheckbox"]
    label:has(input[role="switch"]:checked) > div:first-of-type {
        border-color: var(--pathway-flat-text);
        background: var(--pathway-flat-text);
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stCheckbox"]
    label:has(input[role="switch"]:focus-visible) > div:first-of-type {
        outline: 2px solid var(--pathway-flat-accent);
        outline-offset: 2px;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSlider"] [role="slider"] {
        border-color: var(--pathway-flat-text);
        background: var(--pathway-flat-text);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSlider"] [role="progressbar"] {
        background: var(--pathway-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stMetric"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTable"]:not(:has(canvas)) {
        border-color: var(--pathway-flat-border);
        border-radius: 2px;
        background: var(--pathway-flat-metric);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stAlert"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stAlertContainer"] {
        border-color: var(--pathway-flat-border-strong);
        border-radius: 2px;
        background: var(--pathway-flat-metric);
        color: var(--pathway-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stBadge"],
    .stApp:has(.pathway-builder-flat-page-marker)
    .stMarkdownBadge {
        border-radius: 2px;
        background: #0b0b0b !important;
        box-shadow: none;
        outline: 1px solid var(--pathway-flat-border-strong);
        outline-offset: -1px;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stCode"],
    .stApp:has(.pathway-builder-flat-page-marker)
    pre:not(:has(
        [data-testid="stPlotlyChart"],
        [data-testid="stIFrame"],
        iframe,
        .js-plotly-plot,
        canvas
    )) {
        border-color: var(--pathway-flat-border);
        border-radius: 2px;
        background: var(--pathway-flat-metric);
        color: var(--pathway-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stMarkdownContainer"] code {
        border-color: var(--pathway-flat-border-strong);
        border-radius: 2px;
        background: var(--pathway-flat-raised);
        color: var(--pathway-flat-accent);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSpinner"] {
        color: var(--pathway-flat-muted);
    }
    .stApp:has(.pathway-builder-flat-page-marker) hr {
        border-color: var(--pathway-flat-border);
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a {
        border-radius: 2px;
        background: transparent;
        color: var(--pathway-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a:hover {
        background: #171717;
        color: #ffffff;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a[aria-current="page"] {
        background: var(--pathway-flat-text);
        color: #000000;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a[aria-current="page"] * {
        color: #000000;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stMainBlockContainer"],
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSidebarContent"],
    .stApp:has(.pathway-builder-flat-page-marker) textarea {
        scrollbar-color: #555555 #111111;
    }
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stButton"] button:focus-visible,
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button:focus-visible,
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stDownloadButton"] button:focus-visible,
    .stApp:has(.pathway-builder-flat-page-marker)
    div[data-testid="stLinkButton"] a:focus-visible,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stChatInputSubmitButton"]:focus-visible,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a:focus-visible,
    .stApp:has(.pathway-builder-flat-page-marker)
    [data-testid="stTab"]:focus-visible,
    .stApp:has(.pathway-builder-flat-page-marker)
    input:focus-visible,
    .stApp:has(.pathway-builder-flat-page-marker)
    textarea:focus-visible,
    .stApp:has(.pathway-builder-flat-page-marker)
    [role="slider"]:focus-visible,
    body:has(.pathway-builder-flat-page-marker)
    [role="option"]:focus-visible {
        outline: 2px solid var(--pathway-flat-accent);
        outline-offset: 2px;
    }
    body:has(.pathway-builder-flat-page-marker) [role="listbox"] {
        border-color: var(--pathway-flat-border-strong);
        border-radius: 2px;
        background: var(--pathway-flat-raised);
        color: var(--pathway-flat-text);
        box-shadow: none;
        scrollbar-color: #555555 #111111;
    }
    body:has(.pathway-builder-flat-page-marker) [role="option"] {
        border-radius: 2px;
        background: transparent;
        color: var(--pathway-flat-soft);
        box-shadow: none;
    }
    body:has(.pathway-builder-flat-page-marker) [role="option"]:hover,
    body:has(.pathway-builder-flat-page-marker)
    [role="option"][aria-selected="true"] {
        background: #171717;
        color: #ffffff;
    }
    body:has(.pathway-builder-flat-page-marker) [role="tooltip"] {
        border-color: var(--pathway-flat-border-strong);
        border-radius: 2px;
        background: #171717;
        color: var(--pathway-flat-text);
        box-shadow: none;
    }
    body:has(.pathway-builder-flat-page-marker)
    [data-testid="stDialog"] [role="dialog"] {
        border-color: var(--pathway-flat-border-strong);
        border-radius: 2px;
        background: var(--pathway-flat-surface);
        color: var(--pathway-flat-text);
        box-shadow: none;
    }
    body:has(.pathway-builder-flat-page-marker)
    [role="dialog"] [data-testid="stWidgetLabel"],
    body:has(.pathway-builder-flat-page-marker)
    [role="dialog"] [data-testid="stWidgetLabel"] p {
        color: var(--pathway-flat-muted);
    }
    body:has(.pathway-builder-flat-page-marker)
    [role="dialog"] [data-testid="stTextInputRootElement"],
    body:has(.pathway-builder-flat-page-marker)
    [role="dialog"] [data-testid="stTextAreaRootElement"],
    body:has(.pathway-builder-flat-page-marker)
    [role="dialog"] [data-testid="stNumberInputContainer"] {
        border-color: var(--pathway-flat-border-strong);
        border-radius: 2px;
        background: var(--pathway-flat-raised);
        color: var(--pathway-flat-text);
        box-shadow: none;
    }
    body:has(.pathway-builder-flat-page-marker)
    [role="dialog"] [data-testid="stTextInputRootElement"]:focus-within,
    body:has(.pathway-builder-flat-page-marker)
    [role="dialog"] [data-testid="stTextAreaRootElement"]:focus-within,
    body:has(.pathway-builder-flat-page-marker)
    [role="dialog"] [data-testid="stNumberInputContainer"]:focus-within {
        border-color: var(--pathway-flat-accent);
        box-shadow: none;
    }
    body:has(.pathway-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stButton"] button,
    body:has(.pathway-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stFormSubmitButton"] button,
    body:has(.pathway-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stDownloadButton"] button {
        border-color: var(--pathway-flat-text);
        border-radius: 2px;
        background: var(--pathway-flat-text);
        color: #000000;
        box-shadow: none;
    }
    body:has(.pathway-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stButton"] button:disabled,
    body:has(.pathway-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stFormSubmitButton"] button:disabled,
    body:has(.pathway-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stDownloadButton"] button:disabled {
        border-color: #303030;
        background: #141414;
        color: #606060;
        box-shadow: none;
    }
    body:has(.pathway-builder-flat-page-marker)
    [data-testid="stToast"] {
        border-color: var(--pathway-flat-border-strong);
        border-radius: 2px;
        background: var(--pathway-flat-metric);
        color: var(--pathway-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker) .mp-run-card,
    .stApp:has(.pathway-builder-flat-page-marker) .mp-run-activity {
        border-color: var(--pathway-flat-border-strong);
        border-radius: 2px;
        background: var(--pathway-flat-surface);
        box-shadow: none;
    }
    .stApp:has(.pathway-builder-flat-page-marker) .mp-spinner {
        border-color: var(--pathway-flat-border-strong);
        border-top-color: var(--pathway-flat-accent);
    }
    .stApp:has(.pathway-builder-flat-page-marker) .mp-description,
    .stApp:has(.pathway-builder-flat-page-marker) .mp-detail {
        color: var(--pathway-flat-muted);
    }
    .stApp:has(.pathway-builder-flat-page-marker) .mp-minor-list {
        border-left-color: var(--pathway-flat-border);
    }
    .stApp:has(.pathway-builder-flat-page-marker) .mp-success,
    .stApp:has(.pathway-builder-flat-page-marker) .mp-check {
        background: #82d9bd;
        color: #000000;
    }
    .stApp:has(.pathway-builder-flat-page-marker) .mp-waiting {
        background: #e2bd72;
        color: #000000;
    }
    .stApp:has(.pathway-builder-flat-page-marker) .mp-error {
        background: #ff9898;
        color: #000000;
    }
</style>
"""

st.markdown(
    '<div class="pathway-builder-flat-page-marker"></div>'
    + PATHWAY_BUILDER_FLAT_DARK_CSS,
    unsafe_allow_html=True,
)

# Bounds the profile-chat transcript so long conversations scroll inside the
# chat pane instead of growing the page. Kept out of
# PATHWAY_BUILDER_FLAT_DARK_CSS because that constant must stay
# geometry-free (see test_flat_dark_css_does_not_change_existing_geometry).
PROFILE_CHAT_HISTORY_CSS = """
<style>
    .stApp:has(.pathway-builder-flat-page-marker) .st-key-profile_chat_history {
        min-height: 480px;
        max-height: calc(100vh - 160px);
        overflow-y: auto;
        scrollbar-color: #555555 #111111;
    }
</style>
"""

st.markdown(PROFILE_CHAT_HISTORY_CSS, unsafe_allow_html=True)

# memory_pathway_ui.py -> pathway_builder -> pre_simulation -> presim -> repo root
_BITA_LOGO_PATH = Path(__file__).resolve().parents[3] / "BITA-main-page.png"

MEMORY_PATHWAY_BUNDLE_SCHEMA_VERSION = "memory_pathway_bundle.v1"
VARIABLE_RING_MIN_RADIUS = 180.0
VARIABLE_RING_ARC_SPACING = 150.0
PATHWAY_RING_GAP = 140.0
PATHWAY_RING_ARC_SPACING = 52.0
RING_START_ANGLE = -pi / 2.0
CHAT_GRAPH_ALL_OPTION_ID = "__all__"
CHAT_GRAPH_ALL_OPTION_LABEL = "All questions"
SHARED_EMBEDDING_PROVIDER_KEY = "pathway_embedding_backend"
SHARED_EMBEDDING_API_KEY_WIDGET_KEY = "shared_qwen_openrouter_api_key"
AUDIT_TABLE_COLUMNS = [
    "agent_id",
    "pipeline_scope",
    "comparison_stage",
    "structural_relation",
    "shared_variables",
    "comparison_status",
    "skip_reason",
    "pathway_under_review",
    "compared_against",
    "decision_score",
    "decision_score_source",
    "qwen_score",
    "qwen_threshold_decision",
    "bi_encoder_score",
    "bi_encoder_gate_decision",
    "sts_evaluated",
    "sts_score",
    "sts_gate_decision",
    "llm_review_decision",
    "classifier_request_id",
    "classifier_batch_index",
    "classifier_batch_position",
    "classifier_batch_size",
    "classifier_attempt_count",
    "pair_decision",
    "reviewed_pathway_outcome",
    "comparison_pathway_outcome",
    "representative_or_matched_pathway_id",
]

DEPTH_PERMISSION_EXPLANATIONS = {
    "depth2_bootstrap": "Continuing after the required baseline depth.",
    "algorithm_2_continue": (
        "Continuing because the cumulative low-gain allowance is not exhausted."
    ),
    "algorithm_2_stop": "Stopped after exhausting the cumulative low-gain allowance.",
    "novelty_yield_stop": "Stopped because retained yield fell below the minimum for the configured consecutive depths.",
    "novelty_yield_continue": "Continuing because retained yield or the consecutive-depth allowance permits further exploration.",
    "max_depth_ceiling_reached": (
        "Stopped at the configured maximum pathway depth."
    ),
}

CLASSIFIER_CONFIRMATION_REQUEST_THRESHOLD = 100

PROJECT_BOUND_SESSION_KEYS = (
    "infusion_active_controller",
    "infusion_progress_snapshot",
    "infusion_progress_ui_state",
    "infusion_run_error",
    "infusion_run_failure_kind",
    "batch_rows",
    "batch_output_path",
    "memory_pathway_bundle_output_path",
    "simulation_ready_output_path",
    "batch_selected_agent_id",
    "batch_agent_centrality_df",
    "batch_aggregate_centrality_df",
    "last_sampler_results_by_depth",
    "last_sampler_variable_names",
    "last_depth_permission_by_depth",
    "last_algo2_results_by_depth",
    "last_algo2_audit_table_rows",
    "last_calibration",
    "last_final_flat_full_audit",
    "last_algo2_settings",
    "last_unparsed_response_count",
    "chat_uploaded_rows",
    "chat_uploaded_source_name",
    "chat_uploaded_source_kind",
    "chat_loaded_history_signature",
    "chat_history_selected_bundle",
    "chat_selected_agent_id",
    "dense_diagnostics_deferred",
    "pathway_project_source_bytes",
    "pathway_project_source_name",
    "pathway_project_source_fingerprint",
    "pathway_project_source_warning",
)


def _clear_project_bound_session_state():
    """Clear active-project views without clearing LLM or chat-thread settings."""
    for key in PROJECT_BOUND_SESSION_KEYS:
        st.session_state.pop(key, None)
    for key in list(st.session_state.keys()):
        if str(key).startswith("pathway_order_"):
            st.session_state.pop(key, None)
    st.session_state["infusion_run_in_progress"] = False
    st.session_state["infusion_cancel_requested"] = False


class _ProjectSourceUpload(io.BytesIO):
    """UploadedFile-compatible read boundary for a project publication."""

    def __init__(self, content: bytes, name: str):
        super().__init__(content)
        self.name = str(name)


def _load_current_profile_publication_into_pathway_state(
    *,
    announce_change: bool = False,
) -> _ProjectSourceUpload:
    resolution = pre_simulation_project_store.resolve_pathway_source(
        pre_simulation_active_project.project_id
    )
    manifest_payload = load_json(resolution.manifest_path, expected_type=dict)
    content = (
        json.dumps(
            manifest_payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    fingerprint = resolution.publication.publication_fingerprint
    previous = st.session_state.get("pathway_project_source_fingerprint")
    st.session_state.pop("pathway_project_source_bytes", None)
    st.session_state["pathway_project_source_name"] = (
        "agent_grounding_manifest.json"
    )
    st.session_state["pathway_project_source_fingerprint"] = fingerprint
    st.session_state["pathway_input_source_kind"] = "project"
    st.session_state["pathway_project_source_warning"] = (
        "The Profile publication changed after it was previewed. "
        "The Pathway input was refreshed to the current project content."
        if announce_change and previous and previous != fingerprint
        else None
    )
    return _ProjectSourceUpload(content, "agent_grounding_manifest.json")


def _current_pathway_project_upload() -> _ProjectSourceUpload | None:
    try:
        resolution = pre_simulation_project_store.resolve_pathway_source(
            pre_simulation_active_project.project_id
        )
    except (OSError, TypeError, ValueError, RuntimeError):
        return None
    loaded_fingerprint = str(
        st.session_state.get("pathway_project_source_fingerprint") or ""
    )
    return _load_current_profile_publication_into_pathway_state(
        announce_change=bool(
            loaded_fingerprint
            and resolution.publication.publication_fingerprint
            != loaded_fingerprint
        )
    )


def _acquire_pathway_project_execution(source_manifest):
    """Freeze the exact input and acquire the project-wide execution lock."""
    input_path = pre_simulation_project_store.write_input_json(
        pre_simulation_active_project.project_id,
        "pathway_builder",
        "source_manifest.json",
        source_manifest,
    )
    input_fingerprint = sha256_path(input_path)
    token = pre_simulation_project_store.acquire_execution(
        pre_simulation_active_project.project_id,
        "pathway_builder",
        input_fingerprint=input_fingerprint,
    )
    st.session_state["pre_simulation:pathway_builder:execution_token"] = token
    st.session_state[PRE_SIMULATION_EXECUTION_TOKEN_KEY] = token
    return token


def _release_pathway_project_execution(status, phase, error=None):
    token = st.session_state.get(
        "pre_simulation:pathway_builder:execution_token"
    )
    if not token:
        return
    try:
        pre_simulation_project_store.release_execution(
            pre_simulation_active_project.project_id,
            str(token),
            status=str(status),
            phase=str(phase),
            last_error=(str(error) if error else None),
            resumable=str(status) in {"running", "interrupted", "failed"},
        )
    finally:
        st.session_state.pop(
            "pre_simulation:pathway_builder:execution_token", None
        )
        if st.session_state.get(PRE_SIMULATION_EXECUTION_TOKEN_KEY) == token:
            st.session_state.pop(PRE_SIMULATION_EXECUTION_TOKEN_KEY, None)


pre_simulation_project_store = get_pre_simulation_project_store(st.session_state)
pre_simulation_active_project = ensure_pre_simulation_active_project(
    st.session_state
)
configured_memory_pathway_project_store = UnifiedPathwayProjectStore(
    pre_simulation_project_store,
    pre_simulation_active_project.project_id,
)
existing_memory_pathway_project_store = st.session_state.get(
    "memory_pathway_project_store"
)
memory_pathway_project_store = (
    existing_memory_pathway_project_store
    if isinstance(existing_memory_pathway_project_store, UnifiedPathwayProjectStore)
    and existing_memory_pathway_project_store.bound_project_id
    == pre_simulation_active_project.project_id
    else configured_memory_pathway_project_store
)
st.session_state["memory_pathway_project_store"] = memory_pathway_project_store
existing_memory_pathway_run_repository = st.session_state.get(
    "memory_pathway_run_repository"
)
memory_pathway_run_repository = (
    existing_memory_pathway_run_repository
    if isinstance(existing_memory_pathway_run_repository, MemoryPathwayRunRepository)
    and existing_memory_pathway_run_repository.store is memory_pathway_project_store
    else MemoryPathwayRunRepository(memory_pathway_project_store)
)
st.session_state["memory_pathway_run_repository"] = memory_pathway_run_repository
active_memory_pathway_project = memory_pathway_project_store.load_project(
    pre_simulation_active_project.project_id
)

if (
    st.session_state.get("memory_pathway_loaded_project_id")
    != active_memory_pathway_project.project_id
    or bool(
        st.session_state.get(
            PRE_SIMULATION_PROJECT_CHANGED_KEY,
            False,
        )
    )
):
    _clear_project_bound_session_state()
    st.session_state["memory_pathway_loaded_project_id"] = None
    st.session_state[memory_pathway_project_sidebar.PROJECT_CHANGED_KEY] = True
    st.session_state[PRE_SIMULATION_PROJECT_CHANGED_KEY] = False


def _depth_permission_explanation(reason, *, fallback="In progress"):
    """Return user-facing calibration text without exposing reason codes."""
    clean_reason = str(reason or "").strip()
    if not clean_reason:
        return fallback
    return DEPTH_PERMISSION_EXPLANATIONS.get(clean_reason, fallback)


def _read_uploaded_profile_columns(uploaded_file):
    """Return uploaded profile columns without consuming the file for later ingest."""
    if uploaded_file is None:
        return []

    filename = str(getattr(uploaded_file, "name", "")).lower()
    try:
        uploaded_file.seek(0)
    except Exception:
        pass

    try:
        if filename.endswith(".csv"):
            columns = list(pd.read_csv(uploaded_file, nrows=0).columns)
        elif filename.endswith(".xlsx"):
            columns = list(pd.read_excel(uploaded_file, engine="openpyxl", nrows=0).columns)
        else:
            columns = []
    except Exception:
        columns = []

    try:
        uploaded_file.seek(0)
    except Exception:
        pass

    return [str(column).strip() for column in columns]


def _read_uploaded_profile_count(uploaded_file):
    """Return uploaded data-row count without consuming the later ingestion read."""
    if uploaded_file is None:
        return 0
    filename = str(getattr(uploaded_file, "name", "")).lower()
    try:
        uploaded_file.seek(0)
    except Exception:
        pass
    try:
        if filename.endswith(".csv"):
            count = len(pd.read_csv(uploaded_file, usecols=[0]))
        elif filename.endswith(".xlsx"):
            count = len(pd.read_excel(uploaded_file, engine="openpyxl", usecols=[0]))
        else:
            count = 0
    except Exception:
        count = 0
    try:
        uploaded_file.seek(0)
    except Exception:
        pass
    return int(count)


def _read_uploaded_profiles_for_order_catalog(uploaded_file):
    """Read detached upload content for type detection without starting a run."""
    if uploaded_file is None:
        return [], None, None
    filename = str(getattr(uploaded_file, "name", "")).lower()
    try:
        uploaded_file.seek(0)
    except Exception:
        pass
    try:
        if filename.endswith(".json"):
            raw_payload = json.loads(uploaded_file.getvalue().decode("utf-8"))
            manifest = normalize_agent_grounding_manifest(raw_payload)
            if manifest["producer_stage"] != "profile_builder":
                raise ValueError(
                    "Memory/Pathway requires a Profile Builder grounding manifest"
                )
            profiles = [
                {
                    "id": agent["source_profile_id"],
                    "element_id": agent["element_id"],
                    "agent_type": agent["agent_type"],
                    **copy.deepcopy(agent["profile"]),
                }
                for agent in manifest["agents"]
            ]
            return profiles, manifest, None
        if filename.endswith(".csv"):
            frame = pd.read_csv(uploaded_file)
        elif filename.endswith(".xlsx"):
            frame = pd.read_excel(uploaded_file, engine="openpyxl")
        else:
            raise ValueError("Unsupported upload format")
        frame.columns = [str(column).strip() for column in frame.columns]
        profiles = frame.to_dict(orient="records")
        for index, profile in enumerate(profiles):
            profile.setdefault("id", index)
        return profiles, None, None
    except Exception as exc:
        return [], None, str(exc)
    finally:
        try:
            uploaded_file.seek(0)
        except Exception:
            pass


def _largest_depth_candidate_space(variable_count):
    """Return the largest per-depth candidate count for depths 2..N."""
    variable_count = max(0, int(variable_count or 0))
    if variable_count < 2:
        return 1
    return max(comb(variable_count, depth) for depth in range(2, variable_count + 1))


def _clamp_int(value, minimum, maximum):
    """Clamp an integer-like value into inclusive bounds."""
    minimum = int(minimum)
    maximum = max(minimum, int(maximum))
    try:
        clean_value = int(value)
    except (TypeError, ValueError):
        clean_value = minimum
    return min(max(clean_value, minimum), maximum)


def _sync_pathway_depth_setting(
    state, *, source_fingerprint, catalog_entry, schema_ready,
):
    """Default a new composer context to its schema depth, preserving edits."""
    entry = catalog_entry or {}
    variables = tuple(entry.get("variable_names") or [])
    maximum = max(2, maximum_supported_depth(len(variables)))
    if not schema_ready or len(variables) < 2:
        state.pop("pathway_depth_context", None)
        state.pop("max_depth_ceiling", None)
        return maximum

    context = (
        str(source_fingerprint or ""),
        str(entry.get("agent_type") or ""),
        str(entry.get("type_schema_fingerprint") or ""),
        variables,
    )
    restored = state.pop("pathway_depth_restore", None)
    restore_matches = (
        isinstance(restored, dict)
        and restored.get("agent_type") == context[1]
        and (
            not restored.get("source_manifest_fingerprint")
            or restored["source_manifest_fingerprint"] == context[0]
        )
        and (
            not restored.get("type_schema_fingerprint")
            or restored["type_schema_fingerprint"] == context[2]
        )
    )
    if restore_matches:
        value = restored["value"]
    elif state.get("pathway_depth_context") != context:
        value = maximum
    else:
        value = state.get("max_depth_ceiling", maximum)
    state["max_depth_ceiling"] = _clamp_int(value, 2, maximum)
    state["pathway_depth_context"] = context
    return maximum


ALGORITHM_CONTROL_HELP = {
    "sample_budget": (
        "Number of variable groups selected at each pathway depth. The same "
        "limit is used for every depth in the run."
    ),
    "max_depth_ceiling": (
        "Highest pathway depth the run may reach. Depth 2 is the required "
        "baseline. The default and maximum equal the selected agent type's "
        "profile variable count; calibration may stop at an earlier depth."
    ),
    "max_reasonings_per_group": (
        "Maximum number of distinct pathways generated for each selected "
        "variable group."
    ),
    "pathway_combination_batch_size": (
        "Legacy saved-order metadata. Generation now sends one complete "
        "agent-depth request and merges consecutive agents only while their "
        "combined Exact groups text remains within the fixed token cap."
    ),
    "theta_mu": (
        "Active semantic scores from this value through the automatic-removal "
        "threshold (inclusive) are sent to the classifier."
    ),
    "theta_mu_upper": (
        "Pairs are removed automatically only when the active semantic score "
        "is strictly greater than this value. A score exactly equal to the "
        "threshold is still sent to the classifier."
    ),
    "theta_x": (
        "Share of pathways at this depth that repeat pathways retained at "
        "lower depths. This threshold is a chart reference and does not stop "
        "calibration."
    ),
    "theta_k": (
        "Share of pathways at this depth retained after redundancy removal. "
        "This threshold is a chart reference and does not stop calibration."
    ),
    "theta_delta": (
        "Change in retained yield compared with the previous depth. A value "
        "at or below this threshold records one low-gain depth."
    ),
    "use_llm_adjudicator": (
        "When enabled, the active semantic score only gates likely duplicate "
        "pairs and the configured LLM makes the final include/exclude decision."
    ),
    "bi_encoder_batch_size": (
        "Maximum texts per embedding request. Local embeddings default to 200 "
        "and OpenRouter defaults to 400. Each profile keeps its own audit records."
    ),
    "bi_encoder_model_name": (
        "Algorithm 2, Profile Chat and Survey use the selected embedding model."
    ),
    "bi_encoder_normalize_embeddings": (
        "Normalize embeddings before cosine-style scoring. This is the default "
        "for stable pair similarity."
    ),
    "bi_encoder_prompt_name": (
        "Optional saved SentenceTransformer prompt name. Leave blank for "
        "symmetric pair similarity."
    ),
    "bi_encoder_prompt": (
        "Optional custom prompt prepended by SentenceTransformer. Leave blank "
        "unless calibrating a specific task."
    ),
    "bi_encoder_attention": (
        "Optional attention implementation for the bi-encoder model. "
        "flash_attention_2 can reduce memory use when the environment supports it."
    ),
    "llm_prompt_batch_size": (
        "How many capped comparison sets are placed in one sparse final-audit "
        "classifier request. Each set contains at most 20 pathways."
    ),
    "depth_patience": (
        "Stop after this many consecutive depths below the minimum novelty yield, "
        "starting at depth 3. A depth at or above the threshold resets the count."
    ),
    "lambda_degree": (
        "Penalty applied when choosing one representative from a same-depth "
        "redundant cluster. Higher values prefer less-connected paths and "
        "reduce dominance by repeated mechanisms."
    ),
    "comparison_mode": (
        "New runs are fixed to full audit: every structurally eligible pair is "
        "scored before elimination, with no class-level inference. "
        "Aggressive-pruning remains visible only as a legacy compatibility value."
    ),
    "encoder_device": (
        "Where encoder models should run. Auto lets the library choose; CPU is "
        "safest; MPS can use Apple Silicon acceleration; CUDA is for NVIDIA "
        "GPUs."
    ),
}


LLM_TASK_LABELS_MEMORY_PATHWAY = {
    "pathway_builder": "Pathway Builder",
    "redundancy_adjudicator": "Redundancy Adjudicator",
    "planner": "Planner Agent",
    "decomposition": "Decomposition Agent",
    "chat": "Chat",
}


def _frozen_embedding_settings_memory_pathway():
    """Read an active worker's settings for its locked controls."""
    batch = st.session_state.get("pathway_order_batch") or {}
    if batch.get("status") in {"planned", "running"}:
        shared = (batch.get("shared_runtime") or {}).get("shared_algo2_settings")
        if isinstance(shared, dict):
            return shared
    if st.session_state.get("infusion_run_in_progress"):
        controller = st.session_state.get("infusion_active_controller") or {}
        frozen = controller.get("algo2_settings")
        if isinstance(frozen, RedundancySettings):
            return vars(frozen)
        if isinstance(frozen, dict):
            return frozen
    return {}


def _shared_embedding_provider_memory_pathway():
    frozen_provider = _frozen_embedding_settings_memory_pathway().get("bi_encoder_provider")
    if frozen_provider:
        return normalise_embedding_provider(frozen_provider)
    if SHARED_EMBEDDING_PROVIDER_KEY in st.session_state:
        return normalise_embedding_provider(st.session_state[SHARED_EMBEDDING_PROVIDER_KEY])
    # The previous provider widget stored a boolean and defaulted to OpenRouter.
    if not st.session_state.get("shared_qwen_use_openrouter", True):
        return LOCAL_EMBEDDING_PROVIDER
    return OPENROUTER_EMBEDDING_PROVIDER


def _shared_embedding_backend_state_memory_pathway():
    """Resolve the shared embedding backend before its advanced UI renders."""
    provider = _shared_embedding_provider_memory_pathway()
    key_available = bool(
        str(read_openrouter_config().get("apikey", "") or "").strip()
    )
    return provider, (
        provider == LOCAL_EMBEDDING_PROVIDER or key_available
    )


def _render_shared_embedding_backend_memory_pathway(*, provider_disabled=False):
    """Render the embedding backend shared by Algorithm 2 and ChatRAG."""
    selected = _shared_embedding_provider_memory_pathway()
    if st.session_state.get(SHARED_EMBEDDING_PROVIDER_KEY) != selected:
        st.session_state[SHARED_EMBEDDING_PROVIDER_KEY] = selected
    provider = st.selectbox(
        "Embedding backend",
        options=[OPENROUTER_EMBEDDING_PROVIDER, LOCAL_EMBEDDING_PROVIDER],
        format_func={OPENROUTER_EMBEDDING_PROVIDER: "OpenRouter", LOCAL_EMBEDDING_PROVIDER: "Local"}.get,
        key=SHARED_EMBEDDING_PROVIDER_KEY,
        disabled=bool(provider_disabled),
    )
    config = read_openrouter_config()
    key_available = bool(str(config.get("apikey", "") or "").strip())
    if provider == OPENROUTER_EMBEDDING_PROVIDER:
        new_key = st.text_input(
            "OpenRouter API key for embeddings",
            value="",
            type="password",
            placeholder=(
                "A key is already available"
                if key_available
                else "Enter OpenRouter API key"
            ),
            key=SHARED_EMBEDDING_API_KEY_WIDGET_KEY,
            help=(
                "Stored in the same local openrouter.json used by the "
                "existing OpenRouter LLM fields."
            ),
        )
        clean_key = str(new_key or "").strip()
        if clean_key and clean_key != str(config.get("apikey", "") or "").strip():
            try:
                config = write_openrouter_api_key(clean_key)
                key_available = bool(
                    str(config.get("apikey", "") or "").strip()
                )
                show_success_toast(
                    "OpenRouter key saved to the shared configuration."
                )
            except OSError as exc:
                key_available = False
                st.error(f"Could not save the OpenRouter API key: {exc}")
        if key_available:
            render_status_badge(
                PathwayStatus(
                    "Ready",
                    "green",
                    ":material/key:",
                    "A shared OpenRouter API key is available.",
                    ready=True,
                )
            )
        else:
            render_status_badge(
                PathwayStatus(
                    "Required",
                    "orange",
                    ":material/key:",
                    "Add an OpenRouter API key to use hosted embeddings.",
                )
            )
    else:
        st.caption(
            "Pathway comparison and chat evidence search use the local "
            "Qwen3-Embedding-4B model."
        )
    return provider, (
        provider == LOCAL_EMBEDDING_PROVIDER or key_available
    )


def _llm_task_descriptor_label_memory_pathway(descriptor):
    """Return a compact provider/model label for a locked descriptor."""
    descriptor = dict(descriptor or {})
    provider = str(descriptor.get("provider") or "").strip()
    model = str(descriptor.get("model") or "").strip()
    if not provider or not model:
        return "Not locked"
    return f"{provider} / {model}"


def _render_llm_task_status_memory_pathway(
    label,
    descriptor,
    *,
    required=True,
    required_reason="",
):
    """Render one compact LLM readiness status cell."""
    locked = descriptor is not None
    with st.container(border=True):
        st.markdown(f"**{label}**")
        if locked:
            render_status_badge(
                PathwayStatus(
                    "Locked",
                    "green",
                    ":material/lock:",
                    _llm_task_descriptor_label_memory_pathway(descriptor),
                    ready=True,
                )
            )
        elif required:
            render_status_badge(
                PathwayStatus(
                    "Missing",
                    "orange",
                    ":material/warning:",
                    required_reason,
                )
            )
        else:
            render_status_badge(
                PathwayStatus(
                    "Optional",
                    "gray",
                    ":material/info:",
                    "Not required for the current controls.",
                    ready=True,
                )
            )


def _render_memory_pathway_llm_task_tabs():
    """Render task-specific LLM config tabs and return locked descriptors."""
    if _BITA_LOGO_PATH.is_file():
        st.image(str(_BITA_LOGO_PATH), width=170)
    st.title("Pathway Builder")
    st.subheader("Large language model (LLM) settings")
    redundancy_required = True
    batch = st.session_state.get("pathway_order_batch")
    llm_controls_disabled = bool(
        isinstance(batch, dict)
        and batch.get("status") in {"planned", "running"}
    )

    status_cols = st.columns(5)
    placeholders = {}
    for col, task_key in zip(status_cols, LLM_TASK_LABELS_MEMORY_PATHWAY):
        with col:
            placeholders[task_key] = st.empty()

    (
        builder_tab,
        redundancy_tab,
        planner_tab,
        decomposition_tab,
        chat_tab,
    ) = st.tabs(
        [
            "Pathway generation",
            "Pathway similarity review",
            "Question planning",
            "Evidence search",
            "Chat",
        ]
    )
    with builder_tab:
        builder_descriptor = render_llm_config_panel_memory_pathway(
            title="Pathway generation model",
            namespace="memory_pathway",
            description=(
                "Used to generate memory pathways from uploaded profile rows."
            ),
            show_concurrency=True,
            concurrent_requests_default=15,
            default_provider="openrouter",
            default_model="nousresearch/hermes-4-405b",
            default_request_kwargs={
                "temperature": 0.6,
                "top_p": 0.95,
                "max_tokens": 13000,
            },
            default_reasoning_effort="on",
            controls_disabled=llm_controls_disabled,
            concurrency_help=(
                "Maximum profile agents in flight at the same depth. The "
                "pathway-combination batch size separately controls how many "
                "variable groups are included inside each agent request."
            ),
        )
    with redundancy_tab:
        redundancy_descriptor = render_llm_config_panel_memory_pathway(
            title="Pathway similarity review model",
            namespace="memory_pathway_redundancy",
            description=(
                "Used only when Algorithm 2 asks an LLM to adjudicate "
                "threshold-crossing pathway pairs."
            ),
            show_concurrency=True,
            concurrent_requests_default=15,
            default_provider="openrouter",
            default_model="deepseek/deepseek-v4-pro",
            default_request_kwargs={
                "temperature": 0.3,
                "top_p": 0.95,
                "max_tokens": 4096,
            },
            default_reasoning_effort="high",
            controls_disabled=llm_controls_disabled,
            concurrency_help=(
                "Maximum classifier batch requests in flight at once. This is "
                "one global cap across pooled agents."
            ),
        )
    with planner_tab:
        planner_descriptor = render_llm_config_panel_memory_pathway(
            title="Question planning",
            namespace="memory_pathway_planner",
            description=(
                "Creates one shared survey plan before any agents begin "
                "answering questions."
            ),
            show_concurrency=False,
            default_provider="openrouter",
            default_model="z-ai/glm-5",
            default_request_kwargs={
                "temperature": 0.1,
                "top_p": 0.95,
                "max_tokens": 8192,
            },
            default_reasoning_effort="off",
            controls_disabled=llm_controls_disabled,
        )
    with decomposition_tab:
        decomposition_descriptor = render_llm_config_panel_memory_pathway(
            title="Evidence search",
            namespace="memory_pathway_decomposition",
            description=(
                "Turns each survey question into neutral, domain-aware retrieval "
                "questions before pathway selection."
            ),
            show_concurrency=False,
            default_provider="openrouter",
            default_model="nousresearch/hermes-4-405b",
            default_request_kwargs={
                "temperature": 0.1,
                "top_p": 0.95,
                "max_tokens": 6000,
            },
            default_reasoning_effort="off",
            controls_disabled=llm_controls_disabled,
        )
    with chat_tab:
        chat_descriptor = render_llm_config_panel_memory_pathway(
            title="Survey responder model",
            namespace="memory_pathway_chat",
            description=(
                "Returns structured survey answers grounded in each agent's profile and pathways."
            ),
            show_concurrency=False,
            default_provider="openrouter",
            default_model="nousresearch/hermes-4-405b",
            default_request_kwargs={
                "temperature": 0.6,
                "top_p": 0.95,
                "max_tokens": 4096,
            },
            default_reasoning_effort="on",
            controls_disabled=llm_controls_disabled,
        )

    with placeholders["pathway_builder"].container():
        _render_llm_task_status_memory_pathway(
            "Pathway generation",
            builder_descriptor,
            required=True,
            required_reason="Required before upload and run controls are enabled.",
        )
    with placeholders["redundancy_adjudicator"].container():
        _render_llm_task_status_memory_pathway(
            "Pathway similarity review",
            redundancy_descriptor,
            required=redundancy_required,
            required_reason="Required because LLM adjudication is enabled.",
        )
    with placeholders["planner"].container():
        _render_llm_task_status_memory_pathway(
            "Question planning",
            planner_descriptor,
            required=False,
            required_reason="Required only when submitting profile-chat tasks.",
        )
    with placeholders["decomposition"].container():
        _render_llm_task_status_memory_pathway(
            "Evidence search",
            decomposition_descriptor,
            required=False,
            required_reason="Required only when submitting profile-chat tasks.",
        )
    with placeholders["chat"].container():
        _render_llm_task_status_memory_pathway(
            "Chat",
            chat_descriptor,
            required=False,
            required_reason="Required only when submitting profile-chat tasks.",
        )

    return {
        "pathway_builder": builder_descriptor,
        "redundancy_adjudicator": redundancy_descriptor,
        "planner": planner_descriptor,
        "decomposition": decomposition_descriptor,
        "chat": chat_descriptor,
    }


(
    shared_embedding_provider_memory_pathway,
    shared_embedding_ready_memory_pathway,
) = _shared_embedding_backend_state_memory_pathway()
llm_task_descriptors_memory_pathway = _render_memory_pathway_llm_task_tabs()
if shared_embedding_provider_memory_pathway == OPENROUTER_EMBEDDING_PROVIDER:
    shared_embedding_ready_memory_pathway = bool(
        str(read_openrouter_config().get("apikey", "") or "").strip()
    )
pathway_builder_llm_descriptor_memory_pathway = (
    llm_task_descriptors_memory_pathway.get("pathway_builder")
)
algo2_llm_descriptor_memory_pathway = (
    llm_task_descriptors_memory_pathway.get("redundancy_adjudicator")
)
planner_llm_descriptor_memory_pathway = (
    llm_task_descriptors_memory_pathway.get("planner")
)
decomposition_llm_descriptor_memory_pathway = (
    llm_task_descriptors_memory_pathway.get("decomposition")
)
chat_llm_descriptor_memory_pathway = llm_task_descriptors_memory_pathway.get("chat")
pathway_builder_llm_ready_memory_pathway = (
    pathway_builder_llm_descriptor_memory_pathway is not None
)
chat_llm_ready_memory_pathway = (
    planner_llm_descriptor_memory_pathway is not None
    and decomposition_llm_descriptor_memory_pathway is not None
    and chat_llm_descriptor_memory_pathway is not None
    and shared_embedding_ready_memory_pathway
)
st.divider()

with st.container(border=True):
    upload_col, algo1_col, algo2_col = st.columns([0.34, 0.24, 0.42])
    active_pathway_order_batch = st.session_state.get("pathway_order_batch")
    pathway_order_batch_running = bool(
        isinstance(active_pathway_order_batch, dict)
        and active_pathway_order_batch.get("status") in {"planned", "running"}
    )

    with upload_col:
        st.markdown("**Profile population**")
        if not pathway_builder_llm_ready_memory_pathway:
            render_status_badge(
                PathwayStatus(
                    "Unavailable",
                    "orange",
                    ":material/lock:",
                    "Lock the Pathway Builder LLM tab before using the profile uploader.",
                )
            )

        project_source = None
        try:
            available_profile_source = (
                pre_simulation_project_store.resolve_pathway_source(
                    pre_simulation_active_project.project_id
                )
            )
        except (OSError, TypeError, ValueError, RuntimeError):
            available_profile_source = None
        if available_profile_source is not None:
            render_status_badge(
                PathwayStatus(
                    "Available",
                    "blue",
                    ":material/database:",
                    ready=True,
                )
            )
            if st.button(
                f"Import from {pre_simulation_active_project.name}",
                key="pathway_import_active_project",
                width="stretch",
                disabled=(
                    pathway_order_batch_running
                    or bool(pre_simulation_active_project.execution_lock)
                ),
            ):
                project_source = (
                    _load_current_profile_publication_into_pathway_state()
                )
        if project_source is None:
            project_source = _current_pathway_project_upload()
        source_warning = st.session_state.pop(
            "pathway_project_source_warning", None
        )
        if source_warning:
            render_status_badge(
                PathwayStatus(
                    "Source note",
                    "orange",
                    ":material/info:",
                    str(source_warning),
                )
            )

        manual_upload_file = st.file_uploader(
            "Upload profile population manually",
            type=["json", "csv", "xlsx"],
            disabled=(
                not pathway_builder_llm_ready_memory_pathway
                or pathway_order_batch_running
                or bool(pre_simulation_active_project.execution_lock)
            ),
        )
        if manual_upload_file is not None:
            st.session_state["pathway_input_source_kind"] = "manual"
        upload_file = manual_upload_file or project_source

        if upload_file is not None and pathway_builder_llm_ready_memory_pathway:
            render_status_badge(
                PathwayStatus(
                    "Loaded",
                    "green",
                    ":material/upload_file:",
                    ready=True,
                )
            )

    (
        pathway_order_profiles_preview,
        pathway_order_manifest_preview,
        pathway_order_upload_error,
    ) = _read_uploaded_profiles_for_order_catalog(upload_file)
    pathway_order_catalog = None
    if pathway_order_upload_error:
        with upload_col:
            st.error(f"Could not inspect uploaded population: {pathway_order_upload_error}")
    elif pathway_order_profiles_preview:
        try:
            pathway_order_catalog = detect_agent_type_catalog(
                pathway_order_profiles_preview,
                manifest_fingerprint=(
                    pathway_order_manifest_preview.get("manifest_fingerprint")
                    if pathway_order_manifest_preview
                    else None
                ),
                source_manifest=pathway_order_manifest_preview,
            )
        except PathwayOrderError as exc:
            with upload_col:
                st.error(str(exc))

    current_source_signature = (
        pathway_order_catalog.get("source_manifest_fingerprint")
        if pathway_order_catalog
        else None
    )
    previous_source_signature = st.session_state.get(
        "pathway_order_source_signature"
    )
    if (
        upload_file is not None
        and current_source_signature != previous_source_signature
    ):
        st.session_state["pathway_orders"] = []
        st.session_state["pathway_order_next_number"] = 1
        st.session_state["pathway_order_editing_id"] = None
        st.session_state["pathway_order_selected_type"] = None
        st.session_state["pathway_order_batch"] = None
        st.session_state["pathway_order_batch_result"] = None
        st.session_state["pathway_order_source_signature"] = current_source_signature
    if upload_file is not None:
        st.session_state["pathway_order_catalog"] = copy.deepcopy(
            pathway_order_catalog
        )
        st.session_state["pathway_order_profiles"] = copy.deepcopy(
            pathway_order_profiles_preview
        )
    elif pathway_order_catalog is None:
        pathway_order_catalog = copy.deepcopy(
            st.session_state.get("pathway_order_catalog")
        )
        pathway_order_profiles_preview = copy.deepcopy(
            st.session_state.get("pathway_order_profiles") or []
        )

    catalog_types = list(
        (pathway_order_catalog or {}).get("types") or []
    )
    catalog_type_names = [entry["agent_type"] for entry in catalog_types]
    if catalog_type_names:
        selected_type = st.session_state.get("pathway_order_selected_type")
        if selected_type not in catalog_type_names:
            selected_type = catalog_type_names[0]
            st.session_state["pathway_order_selected_type"] = selected_type
        with upload_col:
            st.markdown("**Imported population**")
            saved_by_type = {
                order["agent_type"].casefold(): order["order_id"]
                for order in st.session_state.get("pathway_orders", [])
            }
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Agent type": entry["agent_type"],
                            "Agents": entry["agent_count"],
                            "Variables": entry["variable_count"],
                            "Order": saved_by_type.get(
                                entry["agent_type"].casefold(),
                                "Not configured",
                            ),
                        }
                        for entry in catalog_types
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            st.selectbox(
                "Agent type for this pathway configuration",
                options=catalog_type_names,
                key="pathway_order_selected_type",
                disabled=bool(
                    st.session_state.get("infusion_run_in_progress", False)
                ),
                help=(
                    "Every detected Agent type requires exactly one saved "
                    "Pathway order."
                ),
            )

    selected_type = st.session_state.get("pathway_order_selected_type")
    selected_catalog_entry = next(
        (
            entry
            for entry in catalog_types
            if entry["agent_type"] == selected_type
        ),
        None,
    )
    uploaded_profile_variables = list(
        (selected_catalog_entry or {}).get("variable_names") or []
    )
    uploaded_profile_count = int(
        (selected_catalog_entry or {}).get("agent_count", 0) or 0
    )
    profile_variable_count = len(uploaded_profile_variables)
    schema_limits_ready = bool(
        upload_file is not None
        and selected_catalog_entry is not None
        and profile_variable_count >= 2
    )
    max_depth_limit = _sync_pathway_depth_setting(
        st.session_state,
        source_fingerprint=(pathway_order_catalog or {}).get(
            "source_manifest_fingerprint"
        ),
        catalog_entry=selected_catalog_entry,
        schema_ready=schema_limits_ready,
    )
    largest_candidate_space = min(
        MAX_SAMPLE_BUDGET,
        _largest_depth_candidate_space(profile_variable_count),
    )
    sampler_controls_locked = (not pathway_builder_llm_ready_memory_pathway) or bool(
        st.session_state.get("infusion_run_in_progress", False)
    ) or pathway_order_batch_running or not schema_limits_ready

    with upload_col:
        if upload_file is None:
            render_status_badge(
                PathwayStatus(
                    "Required",
                    "orange",
                    ":material/upload_file:",
                    "Upload a raw profile file before pathway controls can use schema-derived limits.",
                )
            )
        elif profile_variable_count < 2:
            render_status_badge(
                PathwayStatus(
                    "Missing",
                    "orange",
                    ":material/warning:",
                    "Upload must contain at least two searchable profile variables.",
                )
            )

    if schema_limits_ready and "sample_budget" in st.session_state:
        st.session_state["sample_budget"] = _clamp_int(
            st.session_state["sample_budget"],
            1,
            largest_candidate_space,
        )

    with algo1_col:
        st.markdown("**Variable groups**")
        sample_budget = int(
            st.number_input(
                "Variable groups per pathway depth",
                min_value=1,
                max_value=int(largest_candidate_space),
                value=_clamp_int(12, 1, largest_candidate_space),
                step=1,
                key="sample_budget",
                width="stretch",
                disabled=sampler_controls_locked,
                help=ALGORITHM_CONTROL_HELP["sample_budget"],
            )
        )
        max_depth_ceiling = int(
            st.number_input(
                "Maximum pathway depth",
                min_value=2,
                max_value=int(max_depth_limit),
                value=int(max_depth_limit),
                step=1,
                key="max_depth_ceiling",
                width="stretch",
                disabled=sampler_controls_locked,
                help=ALGORITHM_CONTROL_HELP["max_depth_ceiling"],
            )
        )
        calibration_percentage = float(
            st.number_input(
                "Calibration sample (%)",
                min_value=1.0,
                max_value=100.0,
                value=5.0,
                step=1.0,
                key="calibration_percentage",
                width="stretch",
                disabled=sampler_controls_locked,
                help=(
                    "Percentage of profiles used to learn pathway depth. Enter "
                    "1%-100%; the resulting cohort is bounded to 1-100 "
                    "profiles."
                ),
            )
        )
        preview_calibration_count = calibration_profile_count(
            uploaded_profile_count,
            CalibrationSettings(fraction=calibration_percentage / 100.0),
        )
        st.caption(
            f"Calibration cohort: {preview_calibration_count} / "
            f"{uploaded_profile_count} agents · deterministic diversity · "
            "minimum 1, maximum 100"
        )
    with algo2_col:
        st.markdown("**Pathway generation and similarity review**")
        core_left, core_right = st.columns(2)
        with core_left:
            max_reasonings_per_group = int(
                st.number_input(
                    "Pathways per variable group",
                    min_value=1,
                    max_value=20,
                    value=1,
                    step=1,
                    key="algo2_max_reasonings_per_group",
                    width="stretch",
                    disabled=sampler_controls_locked,
                    help=ALGORITHM_CONTROL_HELP["max_reasonings_per_group"],
                )
            )
            theta_mu = float(
                st.number_input(
                    "Similarity threshold for LLM review",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.70,
                    step=0.01,
                    key="algo2_theta_mu",
                    width="stretch",
                    disabled=sampler_controls_locked,
                    help=ALGORITHM_CONTROL_HELP["theta_mu"],
                )
            )
            theta_mu_upper = float(
                st.number_input(
                    "Automatic duplicate-removal threshold",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.90,
                    step=0.01,
                    key="algo2_theta_mu_upper",
                    width="stretch",
                    disabled=sampler_controls_locked,
                    help=ALGORITHM_CONTROL_HELP["theta_mu_upper"],
                )
            )
        with core_right:
            theta_x = float(
                st.number_input(
                    "Cross-depth repetition reference (XRed)",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.55,
                    step=0.01,
                    key="algo2_theta_x",
                    width="stretch",
                    disabled=sampler_controls_locked,
                    help=ALGORITHM_CONTROL_HELP["theta_x"],
                )
            )
            novelty_yield_percent = float(
                st.number_input(
                    "Minimum novelty yield (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=30.0,
                    step=1.0,
                    key="algo2_novelty_yield_percent",
                    width="stretch",
                    disabled=sampler_controls_locked,
                    help=(
                        "Stop when fewer than this percentage of pathways are retained "
                        "after duplicate removal. Higher values stop sooner; lower values explore further."
                    ),
                )
            )
        # Legacy diagnostics are preserved but no longer exposed as new-run controls.
        theta_k = 0.35
        theta_delta = 0.05

        with st.expander("Advanced similarity review settings"):
            llm_col, bi_encoder_col = st.columns(2)

            with llm_col:
                st.markdown("**LLM review requests**")
                use_llm_adjudicator = True
                population_qwen_only = st.toggle(
                    "Use embeddings alone for population elimination",
                    value=True,
                    key="algo2_population_qwen_only",
                    disabled=sampler_controls_locked,
                    help=(
                        "Skip the final population redundancy LLM review and use "
                        "embedding similarity above the upper threshold for elimination. "
                        "Pathway generation and calibration LLM review still run. "
                        "Turn off to send borderline pairs for LLM review."
                    ),
                )
                pathway_combination_batch_size = int(
                    st.session_state.get(
                        "pathway_combination_batch_size",
                        DEFAULT_PATHWAY_COMBINATION_BATCH_SIZE,
                    )
                )
                st.caption(
                    "Whole-agent pathway requests are merged sequentially when "
                    "their combined Exact groups text is at most "
                    f"{PATHWAY_TEXT_MERGE_TOKEN_CAP:,} tokens. Instructions and "
                    "other prompt text are excluded. An individual request over "
                    "the cap is sent alone."
                )
                if algo2_llm_descriptor_memory_pathway is None:
                    render_status_badge(
                        PathwayStatus(
                            "Required",
                            "orange",
                            ":material/lock:",
                            "Lock the Redundancy Adjudicator LLM tab before starting a pathway run.",
                        )
                    )
                llm_prompt_batch_size = int(
                    st.number_input(
                        "Comparison sets per LLM review request",
                        min_value=1,
                        max_value=100,
                        value=40,
                        step=1,
                        key="algo2_llm_prompt_batch_size",
                        width="stretch",
                        disabled=sampler_controls_locked,
                        help=ALGORITHM_CONTROL_HELP["llm_prompt_batch_size"],
                    )
                )
                depth_patience = int(
                    st.number_input(
                        "Consecutive low-yield depths before stopping",
                        min_value=1,
                        max_value=10,
                        value=1,
                        step=1,
                        key="algo2_depth_patience",
                        width="stretch",
                        disabled=sampler_controls_locked,
                        help=ALGORITHM_CONTROL_HELP["depth_patience"],
                    )
                )
                lambda_degree = float(
                    st.number_input(
                        "Same-depth representative penalty",
                        min_value=0.0,
                        max_value=10.0,
                        value=0.0,
                        step=0.05,
                        key="algo2_lambda_degree",
                        width="stretch",
                        disabled=sampler_controls_locked,
                        help=ALGORITHM_CONTROL_HELP["lambda_degree"],
                    )
                )
                comparison_mode = "full_audit"
                analyze_within_group = bool(
                    st.toggle(
                        "Analyze redundancy within exact variable groups",
                        value=False,
                        key="algo2_analyze_within_group",
                        disabled=sampler_controls_locked,
                        help=(
                            "When off, every reasoning generated for the same exact "
                            "variable group is retained. Cross-depth and overlapping "
                            "same-depth redundancy analysis remains active."
                        ),
                    )
                )

            with bi_encoder_col:
                st.markdown(
                    "**Embedding settings**",
                    help=(
                        "These settings control both Algorithm 2 semantic "
                        "scoring and decomposition pathway retrieval. Retrieval "
                        f"returns the top {DEFAULT_CHAT_RAG_TOP_K} pathways for "
                        "each of at most "
                        f"{MAX_DECOMPOSITION_QUERIES} decomposition questions."
                    ),
                )
                bi_encoder_normalize_embeddings = bool(
                    st.toggle(
                        "Normalise embeddings",
                        value=True,
                        key="algo2_bi_encoder_normalize_embeddings",
                        disabled=sampler_controls_locked,
                        help=ALGORITHM_CONTROL_HELP[
                            "bi_encoder_normalize_embeddings"
                        ],
                    )
                )
                embedding_controls_locked = bool(
                    st.session_state.get("infusion_run_in_progress")
                    or pathway_order_batch_running
                )
                frozen_embeddings = _frozen_embedding_settings_memory_pathway()
                (
                    shared_embedding_provider_memory_pathway,
                    shared_embedding_ready_memory_pathway,
                ) = _render_shared_embedding_backend_memory_pathway(
                    provider_disabled=embedding_controls_locked
                )
                bi_encoder_uses_openrouter = (
                    shared_embedding_provider_memory_pathway
                    == OPENROUTER_EMBEDDING_PROVIDER
                )
                if bi_encoder_uses_openrouter:
                    hosted_models = [OPENROUTER_EMBEDDING_MODEL, OPENROUTER_OPENAI_EMBEDDING_MODEL]
                    hosted_model_key = "algo2_bi_encoder_model_name_openrouter"
                    if frozen_embeddings:
                        st.session_state[hosted_model_key] = normalise_openrouter_model(
                            frozen_embeddings.get("bi_encoder_model_name")
                        )
                    bi_encoder_model_name = st.selectbox(
                        "Embedding model",
                        options=hosted_models,
                        format_func={
                            OPENROUTER_EMBEDDING_MODEL: "Qwen · Qwen3 Embedding 8B",
                            OPENROUTER_OPENAI_EMBEDDING_MODEL: "OpenAI · Text Embedding 3 Large",
                        }.get,
                        key=hosted_model_key,
                        disabled=embedding_controls_locked,
                        help=ALGORITHM_CONTROL_HELP["bi_encoder_model_name"],
                    )
                else:
                    bi_encoder_model_name = st.text_input(
                        "Local embedding model",
                        value=frozen_embeddings.get("bi_encoder_model_name") or DEFAULT_BI_ENCODER_MODEL,
                        key="algo2_bi_encoder_model_name",
                        disabled=sampler_controls_locked,
                        help=ALGORITHM_CONTROL_HELP["bi_encoder_model_name"],
                    )
                uses_openai_embeddings = (
                    bi_encoder_uses_openrouter and bi_encoder_model_name == OPENROUTER_OPENAI_EMBEDDING_MODEL
                )
                bi_encoder_batch_default = (
                    DEFAULT_OPENROUTER_BI_ENCODER_BATCH_SIZE
                    if bi_encoder_uses_openrouter
                    else DEFAULT_LOCAL_BI_ENCODER_BATCH_SIZE
                )
                bi_encoder_batch_maximum = 512
                batch_widget_key = (
                    "algo2_openai_embedding_batch_size" if uses_openai_embeddings
                    else "algo2_bi_encoder_batch_size"
                )
                if "bi_encoder_batch_size" in frozen_embeddings:
                    st.session_state[batch_widget_key] = frozen_embeddings["bi_encoder_batch_size"]
                batch_provider_key = "algo2_bi_encoder_batch_provider"
                previous_provider = st.session_state.get(batch_provider_key)
                if not uses_openai_embeddings:
                    # Keep a manually chosen Qwen batch size when switching between local and hosted.
                    prior_default = (
                        DEFAULT_OPENROUTER_BI_ENCODER_BATCH_SIZE
                        if previous_provider == OPENROUTER_EMBEDDING_PROVIDER
                        else DEFAULT_LOCAL_BI_ENCODER_BATCH_SIZE
                    )
                    if (
                        not frozen_embeddings and previous_provider
                        and previous_provider != shared_embedding_provider_memory_pathway
                        and st.session_state.get(batch_widget_key) == prior_default
                    ):
                        st.session_state[batch_widget_key] = bi_encoder_batch_default
                    st.session_state[batch_provider_key] = shared_embedding_provider_memory_pathway
                try:
                    bi_encoder_widget_value = int(st.session_state.get(batch_widget_key, bi_encoder_batch_default))
                except (TypeError, ValueError):
                    bi_encoder_widget_value = bi_encoder_batch_default
                if not 1 <= bi_encoder_widget_value <= bi_encoder_batch_maximum:
                    bi_encoder_widget_value = bi_encoder_batch_default
                if st.session_state.get(batch_widget_key) != bi_encoder_widget_value:
                    st.session_state[batch_widget_key] = bi_encoder_widget_value
                batch_input = st
                if uses_openai_embeddings:
                    batch_input, parallel_input = st.columns(2)
                bi_encoder_batch_size = int(
                    batch_input.number_input(
                        "Maximum texts per request" if uses_openai_embeddings else "Pathways per embedding batch",
                        min_value=1,
                        max_value=bi_encoder_batch_maximum,
                        step=1,
                        key=batch_widget_key,
                        width="stretch",
                        disabled=embedding_controls_locked if uses_openai_embeddings else sampler_controls_locked,
                        help=ALGORITHM_CONTROL_HELP["bi_encoder_batch_size"],
                    )
                )
                bi_encoder_parallel_requests = 1
                if uses_openai_embeddings:
                    parallel_widget_key = "algo2_openai_parallel_requests"
                    parallel_default = normalise_parallel_requests(
                        frozen_embeddings.get("bi_encoder_parallel_requests"), model=bi_encoder_model_name
                    )
                    if frozen_embeddings or parallel_widget_key not in st.session_state:
                        st.session_state[parallel_widget_key] = parallel_default
                    bi_encoder_parallel_requests = int(parallel_input.number_input(
                        "Parallel requests",
                        min_value=1,
                        max_value=16,
                        key=parallel_widget_key,
                        disabled=embedding_controls_locked,
                        help="Maximum simultaneous OpenRouter embedding requests for this worker.",
                    ))
                # Width is implicit on new runs. Only a frozen run can supply a legacy width.
                bi_encoder_truncate_dim = int(frozen_embeddings.get("bi_encoder_truncate_dim") or 0)
                if uses_openai_embeddings:
                    bi_encoder_prompt_name = ""
                    bi_encoder_prompt = ""
                    bi_encoder_attention = "default"
                    encoder_device = "auto"
                else:
                    bi_encoder_prompt_name = st.text_input(
                        "Embedding prompt preset",
                        value="",
                        key="algo2_bi_encoder_prompt_name",
                        disabled=sampler_controls_locked,
                        help=ALGORITHM_CONTROL_HELP["bi_encoder_prompt_name"],
                    )
                    bi_encoder_prompt = st.text_input(
                        "Embedding instruction",
                        value="",
                        key="algo2_bi_encoder_prompt",
                        disabled=sampler_controls_locked,
                        help=ALGORITHM_CONTROL_HELP["bi_encoder_prompt"],
                    )
                    bi_encoder_attention = st.selectbox(
                        "Attention method",
                        options=["default", "sdpa", "flash_attention_2"],
                        format_func=lambda option: {
                            "default": "Default",
                            "sdpa": "SDPA",
                            "flash_attention_2": "FlashAttention 2",
                        }[option],
                        index=0,
                        key="algo2_bi_encoder_attention",
                        width="stretch",
                        disabled=sampler_controls_locked or bi_encoder_uses_openrouter,
                        help=ALGORITHM_CONTROL_HELP["bi_encoder_attention"],
                    )

                    encoder_device = st.selectbox(
                        "Processing device",
                        options=["mps", "auto", "cpu", "cuda"],
                        index=0,
                        key="algo2_encoder_device",
                        width="stretch",
                        disabled=sampler_controls_locked,
                        help=ALGORITHM_CONTROL_HELP["encoder_device"],
                    )
chat_llm_ready_memory_pathway = (
    planner_llm_descriptor_memory_pathway is not None
    and decomposition_llm_descriptor_memory_pathway is not None
    and chat_llm_descriptor_memory_pathway is not None
    and shared_embedding_ready_memory_pathway
)
algo2_threshold_error = None
if theta_mu > theta_mu_upper:
    algo2_threshold_error = (
        "Similarity thresholds must satisfy 0 <= classifier review threshold "
        "<= automatic removal threshold <= 1."
    )
    st.error(algo2_threshold_error)

algo2_settings = RedundancySettings(
    max_reasonings_per_group=max_reasonings_per_group,
    analyze_within_group=analyze_within_group,
    theta_mu=theta_mu,
    theta_mu_upper=max(theta_mu, theta_mu_upper),
    theta_x=theta_x,
    theta_k=theta_k,
    theta_delta=theta_delta,
    depth_patience=depth_patience,
    depth_stop_rule=NOVELTY_DEPTH_STOP_RULE,
    novelty_yield_threshold=novelty_yield_percent / 100.0,
    batch_size=64,
    lambda_degree=lambda_degree,
    comparison_mode=comparison_mode,
    sts_model_name=DEFAULT_STS_MODEL,
    device=encoder_device,
    encoder_backend="bi_encoder",
    use_sts=False,
    bi_encoder_provider=shared_embedding_provider_memory_pathway,
    bi_encoder_model_name=bi_encoder_model_name,
    bi_encoder_threshold=0.30,
    bi_encoder_batch_size=bi_encoder_batch_size,
    bi_encoder_parallel_requests=bi_encoder_parallel_requests,
    bi_encoder_normalize_embeddings=bi_encoder_normalize_embeddings,
    bi_encoder_truncate_dim=bi_encoder_truncate_dim,
    bi_encoder_prompt_name=bi_encoder_prompt_name,
    bi_encoder_prompt=bi_encoder_prompt,
    bi_encoder_attention=bi_encoder_attention,
    use_llm_adjudicator=use_llm_adjudicator,
    population_qwen_only=population_qwen_only,
    llm_prompt_batch_size=llm_prompt_batch_size,
    llm_adjudicator_fail_policy="include",
)
pathway_run_llm_ready_memory_pathway = (
    pathway_builder_llm_ready_memory_pathway
    and shared_embedding_ready_memory_pathway
    and algo2_llm_descriptor_memory_pathway is not None
)
st.divider()

col1, col2 = st.columns([0.6, 0.4], border= True)


def _profile_var_value_payload(profile, variable_names):
    """Return only the canonical var:value payload used for pathway inference."""
    return project_profile_values(profile, variable_names)


def _selection_result_to_payload(result):
    """Return a session-state friendly Algorithm 1 result summary."""
    return {
        "depth": int(result.depth),
        "budget": int(result.budget),
        "candidate_count": int(result.candidate_count),
        "selected_groups": [list(group) for group in result.selected_groups],
        "average_overlap": float(result.average_overlap),
        "selected_count": int(result.selected_count),
        "removed_count": int(result.removed_count),
        "survival_rate": float(result.survival_rate),
        "removal_rate": float(result.removal_rate),
        "initial_average_overlap": float(result.initial_average_overlap),
        "final_average_overlap": float(result.final_average_overlap),
        "overlap_reduction": (
            float(result.initial_average_overlap) - float(result.final_average_overlap)
        ),
        "accepted_swap_count": int(result.accepted_swap_count),
        "iteration_trace": list(result.iteration_trace or []),
        "contract_version": result.contract_version,
        "objective_version": result.objective_version,
        "schema_fingerprint": result.schema_fingerprint,
        "mode": result.mode,
        "selected_ranks": list(result.selected_ranks),
        "variable_frequencies": dict(result.variable_frequencies),
        "initial_overlap_units": int(result.initial_overlap_units),
        "overlap_units": int(result.overlap_units),
        "lower_bound_units": int(result.lower_bound_units),
        "optimality_gap_units": int(result.optimality_gap_units),
        "construction_restarts": int(result.construction_restarts),
        "duplicate_repair_count": int(result.duplicate_repair_count),
        "stop_reason": result.stop_reason,
    }


def _optimise_depth_sample_payload(variable_names, depth, sample_budget):
    """Run Algorithm 1 for one depth and return selected groups plus diagnostics."""
    result = optimise_sample_for_depth(
        variable_names,
        int(depth),
        int(sample_budget),
    )
    return (
        [tuple(group) for group in result.selected_groups],
        _selection_result_to_payload(result),
    )


def _normalise_algo2_settings(settings=None):
    from pre_simulation.pathway_builder.orchestration import execution_runtime
    return execution_runtime._normalise_algo2_settings(settings)


def _algo2_settings_to_payload(settings):
    from pre_simulation.pathway_builder.orchestration import execution_runtime
    return execution_runtime._algo2_settings_to_payload(settings)


def _get_algo2_scorer(settings):
    """Return the Algorithm 2 scorer for this runtime."""
    return make_semantic_scorer(
        _normalise_algo2_settings(settings),
        openrouter_config_provider=read_openrouter_config,
    )


def ingest_file(upload_file):
    """Ingest a canonical grounding manifest or exploratory profile table.

    Reads the uploaded file, parses each row into a profile dictionary
    keyed by column headers (e.g. age, gender, occupation).  Returns a
    list of profile dicts and the raw DataFrame so the data can be:
      - fed to an LLM as structured context for each agent,
      - rendered as nodes in a circular network graph.

    Parameters
    ----------
    upload_file : streamlit.runtime.uploaded_file_manager.UploadedFile
        A file uploaded via st.file_uploader (csv or xlsx).

    Returns
    -------
    tuple[list[dict], pd.DataFrame] | tuple[None, None]
        (profiles, df) where *profiles* is a list of dicts (one per row)
        and *df* is the source DataFrame.  Returns (None, None) when no
        file is provided or the format is unsupported.
    """
    if upload_file is None:
        st.session_state["infusion_input_run_id"] = None
        st.session_state["infusion_input_manifest"] = None
        return None, None

    filename = upload_file.name.lower()
    st.session_state["infusion_input_run_id"] = (
        extract_agent_grounding_profile_builder_run_id(upload_file.name)
        or extract_profile_builder_memory_pathway_run_id(upload_file.name)
    )

    try:
        upload_file.seek(0)
    except Exception:
        pass

    if filename.endswith(".json"):
        try:
            raw_payload = json.loads(upload_file.getvalue().decode("utf-8"))
            manifest = normalize_agent_grounding_manifest(raw_payload)
        except Exception as exc:
            st.error(f"Invalid Agent grounding manifest: {exc}")
            st.session_state["infusion_input_manifest"] = None
            return None, None
        if manifest["producer_stage"] != "profile_builder":
            st.error(
                "Pathway Builder requires an agent population from Profile Builder."
            )
            st.session_state["infusion_input_manifest"] = None
            return None, None
        st.session_state["infusion_input_run_id"] = manifest["run_id"]
        st.session_state["infusion_input_manifest"] = manifest
        profiles = [
            {
                "id": agent["source_profile_id"],
                "element_id": agent["element_id"],
                "agent_type": agent["agent_type"],
                **dict(agent["profile"]),
            }
            for agent in manifest["agents"]
        ]
        return profiles, pd.DataFrame(profiles)
    if filename.endswith(".csv"):
        df = pd.read_csv(upload_file)
    elif filename.endswith(".xlsx"):
        df = pd.read_excel(upload_file, engine="openpyxl")
    else:
        st.error("Unsupported file type. Please upload JSON, CSV, or XLSX.")
        return None, None

    st.session_state["infusion_input_manifest"] = None

    df.columns = [col.strip() for col in df.columns]

    profiles = df.to_dict(orient="records")

    # Ensure every profile carries a node id for the network graph
    for idx, profile in enumerate(profiles):
        if "id" not in profile:
            profile["id"] = idx
        raw_agent_type = profile.get("agent_type")
        if not isinstance(raw_agent_type, str) or not raw_agent_type.strip():
            st.error(
                "Every uploaded profile must define a non-empty string "
                f"agent_type; invalid row id={profile.get('id')!r}."
            )
            return None, None
        profile["agent_type"] = raw_agent_type.strip()

    df = pd.DataFrame(profiles)

    return profiles, df




def render_graph(profile):
    """Render a fixed circular network graph from a single agent profile.

    Takes a profile dict (e.g. {"age": 44, "gender": "female", ...})
    and creates an edgeless central variable ring where each node represents
    one attribute displayed as "var : value". No edges are drawn by default —
    connectivity is added later via update_graph. Browser physics is disabled
    so every coordinate supplied here remains deterministic.

    Parameters
    ----------
    profile : dict
        A single profile dictionary of var:value pairs coming from the
        ingested data (routed through main, not directly from ingest_file).

    Returns
    -------
    Network | None
        The pyvis Network object with nodes arranged in a circle,
        or None if the profile is empty / not provided.
    """
    if Network is None:
        render_status_badge(
            PathwayStatus(
                "Unavailable",
                "orange",
                ":material/account_tree:",
                "Interactive pathway graphs require pyvis. Install the project requirements to enable this view.",
            )
        )
        return
    if not profile:
        return None

    variable_facts = enumerate_profile_facts(profile)
    variable_nodes = [
        f"{fact['domain']} : {fact['value']}"
        for fact in variable_facts
    ]

    variable_radius = _ring_radius_for_count(
        VARIABLE_RING_MIN_RADIUS,
        len(variable_nodes),
        VARIABLE_RING_ARC_SPACING,
    )
    variable_positions = _even_ring_positions(
        len(variable_nodes),
        variable_radius,
    )

    net = Network(
        height="730px",
        width="100%",
        bgcolor="#080808",
        font_color="white",
        select_menu=False,
        filter_menu=False,
        cdn_resources="in_line",
    )
    net.set_options(
        """
        const options = {
          "layout": {
            "improvedLayout": false
          },
          "interaction": {
            "dragNodes": false,
            "dragView": true,
            "zoomView": true,
            "selectConnectedEdges": true
          },
          "physics": {
            "enabled": false
          }
        }
        """
    )

    for fact, node, pos in zip(
        variable_facts,
        variable_nodes,
        variable_positions,
    ):
        net.add_node(
            node,
            label=node,
            size=20,
            shape="dot",
            color={"background": "#2563eb", "border": "#1d4ed8"},
            borderWidth=1,
            font={"size": 14},
            fact_id=fact["fact_id"],
            profile_domain=fact["domain"],
            x=float(pos[0]),
            y=float(pos[1]),
            physics=False,
            fixed={"x": True, "y": True},
        )

    return net
 
def _prompt_preview_profile_and_groups():
    """Return a small concrete profile/group sample for prompt preview."""
    preview_profile = st.session_state.get("run_profile")
    preview_variables = list(uploaded_profile_variables or [])[:2]
    if isinstance(preview_profile, dict) and len(preview_variables) == 2:
        try:
            project_profile_values(preview_profile, preview_variables)
        except ValueError:
            pass
        else:
            return preview_profile, [tuple(preview_variables)]

    variables = list(uploaded_profile_variables or [])[:2]
    if len(variables) < 2:
        variables = ["age", "income_bracket"]
    profile = {variable: f"<{variable}_value>" for variable in variables}
    return profile, [tuple(variables)]


def render_task_design(task_disabled=False):
    """Render the pathway prompt design panel."""
    content = infusion_agent_prompt()

    task_value = st.text_area(
        "Focus lens",
        value=st.session_state.get("task_input", content["task"]),
        height=100,
        key="task_input",
        disabled=task_disabled,
    )

    preview_profile, preview_groups = _prompt_preview_profile_and_groups()
    preview_prompt, preview_system_message = build_pathway_builder_prompt(
        preview_profile,
        task_value or content["task"],
        2,
        selected_groups=preview_groups,
        variable_names=[str(value) for value in preview_groups[0]],
        max_reasonings_per_group=max_reasonings_per_group,
    )
    preview_text = (
        "SYSTEM MESSAGE\n"
        f"{preview_system_message}\n\n"
        "USER PROMPT\n"
        f"{preview_prompt}"
    )
    st.text_area(
        "Runtime prompt preview",
        value=preview_text,
        height=420,
        disabled=True,
    )

    return task_value


_PATHWAY_ORDER_WIDGET_MAP = {
    "population_qwen_only": "algo2_population_qwen_only",
    "max_reasonings_per_group": "algo2_max_reasonings_per_group",
    "analyze_within_group": "algo2_analyze_within_group",
    "theta_mu": "algo2_theta_mu",
    "theta_mu_upper": "algo2_theta_mu_upper",
    "theta_x": "algo2_theta_x",
    "theta_k": "algo2_theta_k",
    "theta_delta": "algo2_theta_delta",
    "novelty_yield_threshold": "algo2_novelty_yield_percent",
    "depth_patience": "algo2_depth_patience",
    "lambda_degree": "algo2_lambda_degree",
    "bi_encoder_batch_size": "algo2_bi_encoder_batch_size",
    "bi_encoder_normalize_embeddings": "algo2_bi_encoder_normalize_embeddings",
    "bi_encoder_prompt_name": "algo2_bi_encoder_prompt_name",
    "bi_encoder_prompt": "algo2_bi_encoder_prompt",
    "bi_encoder_attention": "algo2_bi_encoder_attention",
    "llm_prompt_batch_size": "algo2_llm_prompt_batch_size",
    "device": "algo2_encoder_device",
}
_PATHWAY_ORDER_SHARED_ALGO2_KEYS = {
    "bi_encoder_provider",
    "bi_encoder_model_name",
    "bi_encoder_batch_size",
    "bi_encoder_parallel_requests",
    "bi_encoder_normalize_embeddings",
    "bi_encoder_truncate_dim",
    "bi_encoder_effective_dimensions",
    "bi_encoder_prompt_name",
    "bi_encoder_prompt",
    "bi_encoder_attention",
    "sts_model_name",
    "device",
    "encoder_backend",
}


def _next_pathway_order_id():
    next_number = max(
        1, int(st.session_state.get("pathway_order_next_number", 1) or 1)
    )
    used = {
        str(order.get("order_id"))
        for order in st.session_state.get("pathway_orders", [])
    }
    while f"O{next_number}" in used:
        next_number += 1
    return f"O{next_number}"


def _selected_pathway_catalog_entry():
    selected = st.session_state.get("pathway_order_selected_type")
    catalog = st.session_state.get("pathway_order_catalog") or {}
    return next(
        (
            entry
            for entry in catalog.get("types", [])
            if entry.get("agent_type") == selected
        ),
        None,
    )


def _save_pathway_order(requirements):
    catalog = st.session_state.get("pathway_order_catalog") or {}
    entry = _selected_pathway_catalog_entry()
    if entry is None:
        raise PathwayOrderError("Select a detected Agent type first")
    editing_id = st.session_state.get("pathway_order_editing_id")
    order_id = str(editing_id or _next_pathway_order_id())
    candidate = build_pathway_order(
        order_id=order_id,
        agent_type=entry["agent_type"],
        source_manifest_fingerprint=catalog["source_manifest_fingerprint"],
        type_schema_fingerprint=entry["type_schema_fingerprint"],
        agent_count=entry["agent_count"],
        requirements=requirements,
        catalog_entry=entry,
    )
    orders = copy.deepcopy(st.session_state.get("pathway_orders", []))
    duplicate = next(
        (
            order
            for order in orders
            if order["agent_type"].casefold()
            == candidate["agent_type"].casefold()
            and order["order_id"] != order_id
        ),
        None,
    )
    if duplicate is not None:
        raise PathwayOrderError(
            f"Agent type {candidate['agent_type']!r} is already owned by "
            f"{duplicate['order_id']}"
        )
    if editing_id:
        for index, order in enumerate(orders):
            if order["order_id"] == order_id:
                orders[index] = candidate
                break
        else:
            raise PathwayOrderError(f"Saved order {order_id} no longer exists")
    else:
        orders.append(candidate)
        st.session_state["pathway_order_next_number"] = int(order_id[1:]) + 1
    st.session_state["pathway_orders"] = orders
    st.session_state["pathway_order_editing_id"] = None


def _hydrate_pathway_order(order_id):
    order = next(
        (
            copy.deepcopy(order)
            for order in st.session_state.get("pathway_orders", [])
            if order.get("order_id") == order_id
        ),
        None,
    )
    if order is None:
        raise PathwayOrderError(f"Saved order {order_id} was not found")
    requirements = order["requirements"]
    st.session_state["algo2_population_qwen_only"] = requirements["algo2_settings"].get("population_qwen_only", False)
    st.session_state["pathway_order_editing_id"] = order_id
    st.session_state["pathway_order_selected_type"] = order["agent_type"]
    st.session_state["task_input"] = requirements["focus_lens"]
    st.session_state["sample_budget"] = requirements["sample_budget"]
    st.session_state["max_depth_ceiling"] = requirements["max_depth_ceiling"]
    st.session_state["pathway_depth_restore"] = {
        "agent_type": order["agent_type"],
        "source_manifest_fingerprint": order.get("source_manifest_fingerprint"),
        "type_schema_fingerprint": order.get("type_schema_fingerprint"),
        "value": requirements["max_depth_ceiling"],
    }
    st.session_state["calibration_percentage"] = (
        float(requirements["calibration_fraction"]) * 100.0
    )
    st.session_state["pathway_combination_batch_size"] = requirements[
        "pathway_combination_batch_size"
    ]
    for setting, value in fresh_stopping_settings(requirements["algo2_settings"]).items():
        widget_key = _PATHWAY_ORDER_WIDGET_MAP.get(setting)
        if widget_key:
            st.session_state[widget_key] = (float(value) * 100.0 if setting == "novelty_yield_threshold" else copy.deepcopy(value))


def _clear_pathway_order_composer():
    st.session_state["pathway_order_editing_id"] = None
    for key in (
        "task_input",
        "sample_budget",
        "max_depth_ceiling",
        "pathway_depth_context",
        "pathway_depth_restore",
        "calibration_percentage",
        "pathway_combination_batch_size",
        *_PATHWAY_ORDER_WIDGET_MAP.values(),
    ):
        st.session_state.pop(key, None)


def _delete_pathway_order(order_id):
    remaining = [
        copy.deepcopy(order)
        for order in st.session_state.get("pathway_orders", [])
        if order.get("order_id") != order_id
    ]
    for number, order in enumerate(remaining, start=1):
        order["order_id"] = f"O{number}"
    st.session_state["pathway_orders"] = remaining
    st.session_state["pathway_order_next_number"] = len(remaining) + 1
    if st.session_state.get("pathway_order_editing_id") is not None:
        _clear_pathway_order_composer()


def _move_pathway_order(order_id, offset):
    orders = copy.deepcopy(st.session_state.get("pathway_orders", []))
    index = next(
        (
            position
            for position, order in enumerate(orders)
            if order.get("order_id") == order_id
        ),
        None,
    )
    if index is None:
        return
    target = index + int(offset)
    if target < 0 or target >= len(orders):
        return
    orders[index], orders[target] = orders[target], orders[index]
    st.session_state["pathway_orders"] = orders


def _normalise_sampler_results_by_depth(results_by_depth):
    """Return sampler result payloads keyed by int depth."""
    normalized = {}
    for depth, payload in (results_by_depth or {}).items():
        try:
            depth_int = int(depth)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict):
            normalized[depth_int] = payload
    return dict(sorted(normalized.items()))


def _build_sampler_survival_dataframe(results_by_depth):
    """Build the survival/removal dashboard dataframe."""
    rows = []
    for depth, result in _normalise_sampler_results_by_depth(results_by_depth).items():
        rows.append({
            "depth": depth,
            "candidate_count": int(result.get("candidate_count", 0) or 0),
            "selected_count": int(result.get("selected_count", 0) or 0),
            "removed_count": int(result.get("removed_count", 0) or 0),
            "survival_rate": float(result.get("survival_rate", 0.0) or 0.0),
            "removal_rate": float(result.get("removal_rate", 0.0) or 0.0),
            "budget": int(result.get("budget", 0) or 0),
        })
    return pd.DataFrame(rows)


def _build_sampler_trace_dataframe(results_by_depth):
    """Build the optimisation trace dashboard dataframe."""
    rows = []
    for depth, result in _normalise_sampler_results_by_depth(results_by_depth).items():
        for trace in result.get("iteration_trace", []) or []:
            if not isinstance(trace, dict):
                continue
            rows.append({
                "depth": depth,
                "iteration": int(trace.get("iteration", 0) or 0),
                "average_overlap": float(trace.get("average_overlap", 0.0) or 0.0),
                "accepted_swap": bool(trace.get("accepted_swap", False)),
                "delta": float(trace.get("delta", 0.0) or 0.0),
                "event": str(trace.get("event", "")),
            })
    return pd.DataFrame(rows)


def _build_sampled_position_matrix(
    variable_names,
    sampler_result,
    final_surviving_groups=None,
):
    """Build a variable-by-selected-group binary matrix for one depth."""
    variables = extract_profile_variables(variable_names)
    result = sampler_result or {}
    depth = int(result.get("depth", 0) or 0)
    selected_groups = result.get("selected_groups", []) or []
    columns = [
        f"d{depth}_g{group_index}"
        for group_index in range(1, len(selected_groups) + 1)
    ]
    matrix = pd.DataFrame(0, index=variables, columns=columns, dtype=int)
    for group_index, group in enumerate(selected_groups, start=1):
        column = f"d{depth}_g{group_index}"
        for variable in group:
            if variable in matrix.index:
                matrix.loc[variable, column] = 1
    if final_surviving_groups is not None:
        matrix["final_surviving_set"] = 0
        final_variables = {
            str(variable)
            for group in final_surviving_groups or []
            for variable in group
        }
        for variable in final_variables:
            if variable in matrix.index:
                matrix.loc[variable, "final_surviving_set"] = 1
    return matrix


def _resolve_final_sampler_surviving_groups(results_by_depth, permissions_by_depth):
    """Return the selected groups from the final Algorithm 1 survivor depth."""
    results = _normalise_sampler_results_by_depth(results_by_depth)
    if not results:
        return []

    stopped_depths = []
    permissions = permissions_by_depth or {}
    for depth in results:
        permission = permissions.get(depth, permissions.get(str(depth), {}))
        if isinstance(permission, dict) and permission.get("can_continue") is False:
            stopped_depths.append(depth)

    final_depth = max(stopped_depths) if stopped_depths else max(results)
    final_result = results.get(final_depth, {})
    return list(final_result.get("selected_groups", []) or [])


def _build_sampler_latest_result_summary(results_by_depth, permissions_by_depth):
    """Return the latest completed depth summary used by the 3-column UI."""
    results = _normalise_sampler_results_by_depth(results_by_depth)
    if not results:
        return None
    latest_depth = max(results)
    result = dict(results[latest_depth])
    permission = (permissions_by_depth or {}).get(
        latest_depth,
        (permissions_by_depth or {}).get(str(latest_depth), {}),
    )
    result["permission"] = permission if isinstance(permission, dict) else {}
    return result


def _apply_compact_chart_layout(fig, *, height=260):
    """Apply a compact dashboard frame layout to a Plotly figure."""
    fig.update_layout(
        height=int(height),
        margin={"l": 34, "r": 16, "t": 46, "b": 34},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    return fig


def _render_algo_1_sampler_results(projection=None, *, key_suffix="history"):
    """Render Algorithm 1 3-column diagnostics and Plotly dashboard."""
    active_controller = dict(projection or {})
    if not active_controller:
        active_controller = st.session_state.get("infusion_active_controller") or {}
    results_by_depth = (
        active_controller.get("sampler_results_by_depth")
        or st.session_state.get("last_sampler_results_by_depth")
        or {}
    )
    variable_names = (
        active_controller.get("sampler_variable_names")
        or st.session_state.get("last_sampler_variable_names")
        or []
    )
    permissions_by_depth = (
        active_controller.get("depth_permission_by_depth")
        or st.session_state.get("last_depth_permission_by_depth")
        or {}
    )

    if upload_file is None and not results_by_depth:
        render_status_badge(
            PathwayStatus(
                "Unavailable",
                "orange",
                ":material/upload_file:",
                "Load a profile population before sampling variable groups.",
            )
        )
        return

    if not results_by_depth:
        render_status_badge(
            PathwayStatus(
                "Waiting",
                "gray",
                ":material/hourglass_empty:",
                "Sampler diagnostics will appear after a run starts.",
            )
        )
        return

    latest = _build_sampler_latest_result_summary(
        results_by_depth,
        permissions_by_depth,
    )

    survival_fig = None
    survival_df = _build_sampler_survival_dataframe(results_by_depth)
    if not survival_df.empty:
        survival_fig = go.Figure()
        survival_fig.add_bar(
            x=survival_df["depth"],
            y=survival_df["selected_count"],
            name="Selected",
            marker_color="#2ca02c",
            customdata=survival_df[
                ["candidate_count", "budget", "survival_rate"]
            ],
            hovertemplate=(
                "Depth %{x}<br>Selected %{y}<br>Candidates %{customdata[0]}"
                "<br>Budget %{customdata[1]}<br>Survival %{customdata[2]:.1%}"
                "<extra></extra>"
            ),
        )
        survival_fig.add_bar(
            x=survival_df["depth"],
            y=survival_df["removed_count"],
            name="Removed",
            marker_color="#d62728",
            customdata=survival_df[["candidate_count", "removal_rate"]],
            hovertemplate=(
                "Depth %{x}<br>Removed %{y}<br>Candidates %{customdata[0]}"
                "<br>Removal %{customdata[1]:.1%}<extra></extra>"
            ),
        )
        survival_fig.update_layout(
            title="Survival By Depth",
            barmode="stack",
            xaxis_title="Depth",
            yaxis_title="Candidate groups",
            template="plotly_white",
        )
        _apply_compact_chart_layout(survival_fig)

    trace_fig = None
    trace_df = _build_sampler_trace_dataframe(results_by_depth)
    if not trace_df.empty:
        trace_fig = go.Figure()
        for depth, depth_df in trace_df.groupby("depth"):
            trace_fig.add_scatter(
                x=depth_df["iteration"],
                y=depth_df["average_overlap"],
                mode="lines+markers",
                name=f"Depth {depth}",
                customdata=depth_df[["event", "delta", "accepted_swap"]],
                hovertemplate=(
                    "Iteration %{x}<br>Overlap %{y:.4f}<br>"
                    "Event %{customdata[0]}<br>Delta %{customdata[1]:.4f}"
                    "<br>Accepted %{customdata[2]}<extra></extra>"
                ),
            )
        trace_fig.add_hline(
            y=0.0,
            line_dash="dash",
            line_color="#666666",
            annotation_text="ideal overlap",
        )
        trace_fig.update_layout(
            title="Optimisation Trace",
            xaxis_title="Iteration",
            yaxis_title="Average overlap",
            template="plotly_white",
        )
        _apply_compact_chart_layout(trace_fig)

    matrix_fig = None
    result_depths = sorted(_normalise_sampler_results_by_depth(results_by_depth))
    final_surviving_groups = _resolve_final_sampler_surviving_groups(
        results_by_depth,
        permissions_by_depth,
    )
    if result_depths:
        selected_depth = st.selectbox(
            "Pathway depth to inspect",
            options=result_depths,
            key=f"sampler_matrix_depth:{key_suffix}",
            width="stretch",
            help=(
                "Choose which sampled depth to inspect. Group columns show "
                "whether each variable appears in each selected group for "
                "this depth. The Selected for pathway generation column shows variables "
                "present in the final Algorithm 1 survivor set after sampling "
                "stopped."
            ),
        )
        matrix = _build_sampled_position_matrix(
            variable_names,
            _normalise_sampler_results_by_depth(results_by_depth).get(selected_depth),
            final_surviving_groups=final_surviving_groups,
        )
        if not matrix.empty:
            matrix_fig = go.Figure(
                data=go.Heatmap(
                    z=matrix.values,
                    x=[
                        (
                            "Selected for pathway generation"
                            if column == "final_surviving_set"
                            else column
                        )
                        for column in matrix.columns
                    ],
                    y=list(matrix.index),
                    colorscale=[[0.0, "#f5f5f5"], [1.0, "#1f77b4"]],
                    showscale=False,
                    hovertemplate=(
                        "Variable %{y}<br>Sampled group %{x}<br>"
                        "Included %{z}<extra></extra>"
                    ),
                )
            )
            matrix_fig.update_layout(
                title=f"Sampled Position Matrix: Depth {selected_depth}",
                xaxis_title="Selected group",
                yaxis_title="Variable",
                template="plotly_white",
            )
            _apply_compact_chart_layout(matrix_fig)

    top_left, top_right = st.columns(2)
    bottom_left, bottom_right = st.columns(2)
    with top_left:
        with st.container(border=True):
            if latest:
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric(
                        "Candidate groups",
                        int(latest.get("candidate_count", 0) or 0),
                    )
                    st.metric(
                        "Selected groups",
                        int(latest.get("selected_count", 0) or 0),
                    )
                    st.metric(
                        "Removed groups",
                        f"{float(latest.get('removal_rate', 0.0)):.1%}",
                    )
                with col_b:
                    initial = float(latest.get("initial_average_overlap", 0.0) or 0.0)
                    final = float(latest.get("final_average_overlap", 0.0) or 0.0)
                    st.metric("Initial overlap", f"{initial:.3f}")
                    st.metric("Final overlap", f"{final:.3f}")
                    st.metric("Swaps", int(latest.get("accepted_swap_count", 0) or 0))
                with col_c:
                    permission = latest.get("permission", {})
                    permission_status = "pending"
                    if permission:
                        permission_status = (
                            "continue" if permission.get("can_continue") else "stop"
                        )
                    st.metric("Depth", int(latest.get("depth", 0) or 0))
                    st.metric("Budget", int(latest.get("budget", 0) or 0))
                    st.metric("Next depth", permission_status)
    with top_right:
        with st.container(border=True):
            if survival_fig is not None:
                st.plotly_chart(survival_fig, width="stretch")
    with bottom_left:
        with st.container(border=True):
            if trace_fig is not None:
                st.plotly_chart(trace_fig, width="stretch")
    with bottom_right:
        with st.container(border=True):
            if matrix_fig is not None:
                st.plotly_chart(matrix_fig, width="stretch")


def _normalise_algo2_results_by_depth(results_by_depth):
    """Return Algorithm 2 result payloads keyed by int depth."""
    normalized = {}
    for depth, payload in (results_by_depth or {}).items():
        try:
            depth_int = int(depth)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict):
            normalized[depth_int] = payload
    return dict(sorted(normalized.items()))


def _build_algo2_summary_dataframe(results_by_depth):
    """Build the Algorithm 2 depth summary dataframe."""
    rows = []
    for depth, payload in _normalise_algo2_results_by_depth(results_by_depth).items():
        metrics = payload.get("metrics", {}) if isinstance(payload, dict) else {}
        rows.append({
            "depth": depth,
            "raw_count": int(metrics.get("raw_count", 0) or 0),
            "retained_count": int(metrics.get("retained_count", 0) or 0),
            "removed_count": int(metrics.get("removed_count", 0) or 0),
            "same_group_removed": int(metrics.get("same_group_removed", 0) or 0),
            "cross_depth_removed": int(metrics.get("cross_depth_removed", 0) or 0),
            "same_depth_removed": int(metrics.get("same_depth_removed", 0) or 0),
            "xred": float(metrics.get("xred", 0.0) or 0.0),
            "k_rate": float(metrics.get("k_rate", 0.0) or 0.0),
            "efficiency": float(metrics.get("efficiency", 0.0) or 0.0),
            "delta_efficiency": float(metrics.get("delta_efficiency", 0.0) or 0.0),
            "max_similarity_score": float(
                metrics.get("max_similarity_score", 0.0) or 0.0
            ),
            "max_sts_similarity": float(metrics.get("max_sts_similarity", 0.0) or 0.0),
            "max_cross_depth_score": float(
                metrics.get("max_cross_depth_score", 0.0) or 0.0
            ),
            "red_rate_same_group": float(
                metrics.get("red_rate_same_group", 0.0) or 0.0
            ),
            "red_rate_cross_depth": float(
                metrics.get("red_rate_cross_depth", 0.0) or 0.0
            ),
            "red_rate_same_depth": float(
                metrics.get("red_rate_same_depth", 0.0) or 0.0
            ),
        })
    return pd.DataFrame(rows)


def _format_audit_record(
    record,
    fallback_depth=None,
    fallback_group=None,
    fallback_id="",
    fallback_text="",
):
    """Return compact visible text for one Algorithm 2 record."""
    record = record if isinstance(record, dict) else {}
    depth = record.get("depth", fallback_depth)
    group = record.get("group", fallback_group or [])
    if isinstance(group, str):
        group_text = group
    else:
        group_text = ", ".join(str(value) for value in (group or []))
    reasoning = str(
        record.get("mechanism", record.get("reasoning", "")) or ""
    ).strip()
    if not reasoning:
        reasoning = str(fallback_text or "").strip()
    if not reasoning:
        reasoning = str(fallback_id or record.get("record_id", "") or "").strip()
    return f"d{depth} [{group_text}] :: {reasoning}"


def _build_agent_record_maps(results_by_depth):
    """Return global record and final-decision maps keyed by agent id."""
    record_maps = {}
    decision_maps = {}
    for _depth, payload in _normalise_algo2_results_by_depth(results_by_depth).items():
        for agent_payload in payload.get("agents", []) or []:
            if not isinstance(agent_payload, dict):
                continue
            agent_id = str(agent_payload.get("agent_id", ""))
            record_by_id = record_maps.setdefault(agent_id, {})
            decision_by_id = decision_maps.setdefault(agent_id, {})
            for record in (agent_payload or {}).get("raw_records", []) or []:
                if not isinstance(record, dict):
                    continue
                record_id = str(record.get("record_id", "")).strip()
                if record_id:
                    record_by_id[record_id] = record
                    decision_by_id.setdefault(record_id, "included")
            for record in (agent_payload or {}).get("retained_records", []) or []:
                if not isinstance(record, dict):
                    continue
                record_id = str(record.get("record_id", "")).strip()
                if record_id:
                    record_by_id[record_id] = record
                    decision_by_id[record_id] = "included"
            for record in (agent_payload or {}).get("removed_records", []) or []:
                if not isinstance(record, dict):
                    continue
                record_id = str(record.get("record_id", "")).strip()
                if not record_id:
                    continue
                removal_stage = str(record.get("removal_stage", "") or "").strip()
                if not removal_stage or removal_stage == "kept":
                    removal_stage = "removed"
                record_by_id[record_id] = record
                decision_by_id[record_id] = f"excluded:{removal_stage}"
    return record_maps, decision_maps


def _pair_score_pair_result(score):
    """Return the result of the displayed pair comparison only."""
    stage = str(score.get("stage", "") or "comparison").strip()
    result = "redundant" if bool(score.get("is_redundant", False)) else "not_redundant"
    return f"{stage}:{result}"


def _sts_gate_decision(score, settings):
    """Return the compact visible STS gate decision for one pair score."""
    settings = _normalise_algo2_settings(settings)
    comparison_status = str(score.get("comparison_status", "evaluated") or "evaluated")
    if comparison_status == "pruned_after_removal":
        return "not_run:pruned_after_removal"
    if comparison_status.startswith("inferred_"):
        return f"not_run:{comparison_status}"
    if not bool(score.get("sts_evaluated", True)):
        source = str(score.get("similarity_source", "") or "")
        if source == "bi_encoder":
            return "not_run:sts_disabled"
        if source == "lexical_fallback":
            return "not_run:lexical_fallback"
        return "not_run:bi_encoder_gate"
    decision_score = float(
        score.get("similarity_score", score.get("sts_similarity", 0.0)) or 0.0
    )
    if decision_score < float(settings.theta_mu):
        return "below_threshold:keep"
    if (
        bool(score.get("llm_adjudicated", False))
        or str(score.get("llm_decision", "") or "").strip()
        or str(score.get("classifier_request_id", "") or "").strip()
        or int(score.get("classifier_batch_index", 0) or 0) > 0
    ):
        return "classifier_band:stored_execution"
    if (
        bool(settings.use_llm_adjudicator)
        and decision_score > float(settings.theta_mu_upper)
    ):
        return "above_upper:auto_exclude"
    if bool(settings.use_llm_adjudicator):
        return "classifier_band:review"
    return "above_threshold:redundant_without_llm"


def _llm_review_decision(score, settings):
    """Return the compact visible LLM review decision for one pair score."""
    _normalise_algo2_settings(settings)
    if str(score.get("llm_error", "") or "").strip():
        return "error:keep"
    if not bool(score.get("llm_adjudicated", False)):
        return "not_sent"
    decision = str(score.get("llm_decision", "") or "").strip().lower()
    if decision in {"include", "exclude"}:
        return decision
    return "not_sent"


def _bi_encoder_gate_decision(score):
    """Return the visible bi-encoder gate decision for one pair score."""
    decision = str(score.get("bi_encoder_gate_decision", "") or "").strip()
    return decision or "not_run"


def _pathway_outcome(record_id, decision_map):
    """Return the final pathway fate using compact visible labels."""
    decision = str((decision_map or {}).get(record_id, "included") or "included")
    if decision == "included":
        return "kept"
    if decision.startswith("excluded:"):
        removal_stage = decision.split(":", 1)[1] or "removed"
        return f"removed:{removal_stage}"
    if decision.startswith("removed:"):
        return decision
    if decision == "removed":
        return "removed"
    return "kept"


def _pair_decision(score, reviewed_outcome="kept", comparison_outcome="kept"):
    """Return the displayed pair decision, distinct from later pathway fate."""
    if not bool(score.get("is_redundant", False)):
        return "keep_both"
    if str(reviewed_outcome).startswith("removed:"):
        return "remove_reviewed_pathway"
    if str(comparison_outcome).startswith("removed:"):
        return "remove_compared_pathway"
    stage = str(score.get("stage", "") or "")
    if stage == "cross_depth":
        return "remove_reviewed_pathway"
    return "remove_compared_pathway"


def _build_algo2_audit_rows(results_by_depth, settings=None):
    """Build Algorithm 2 comparison audit rows with pair scores and final fate."""
    settings = _normalise_algo2_settings(settings)
    base_settings = settings
    rows = []
    record_maps, decision_maps = _build_agent_record_maps(results_by_depth)
    for _depth, payload in _normalise_algo2_results_by_depth(results_by_depth).items():
        payload_scope = str(payload.get("scope", "") or "")
        pipeline_scope = (
            "final_flat_full_audit"
            if payload_scope == "final_flat_full_audit"
            else "calibration_depth_gate"
        )
        settings = (
            replace(base_settings, use_llm_adjudicator=False)
            if pipeline_scope == "final_flat_full_audit" and base_settings.population_qwen_only
            else base_settings
        )
        for agent_payload in payload.get("agents", []) or []:
            if not isinstance(agent_payload, dict):
                continue
            agent_id = agent_payload.get("agent_id", "")
            agent_key = str(agent_id)
            record_by_id = record_maps.get(agent_key, {})
            decision_by_id = decision_maps.get(agent_key, {})
            classifier_candidate_position = 0
            for score in agent_payload.get("pair_scores", []) or []:
                if not isinstance(score, dict):
                    continue
                left_id = str(score.get("left_id", "") or "")
                right_id = str(score.get("right_id", "") or "")
                left_record = record_by_id.get(left_id, {})
                right_record = record_by_id.get(right_id, {})
                reviewed_outcome = _pathway_outcome(left_id, decision_by_id)
                comparison_outcome = _pathway_outcome(right_id, decision_by_id)
                score_source = str(score.get("similarity_source", "") or "")
                qwen_score = _safe_float(
                    score.get("bi_encoder_similarity", 0.0)
                    if score_source
                    in {"bi_encoder", "bi_encoder_gate", "sts_cross_encoder"}
                    else score.get("similarity_score", 0.0)
                )
                if score_source == "text_duplicate":
                    qwen_score = None
                    qwen_threshold_decision = "not_run:text_duplicate"
                elif not settings.use_llm_adjudicator:
                    qwen_threshold_decision = (
                        "above_upper:redundant_without_llm"
                        if qwen_score > float(settings.theta_mu_upper)
                        else "at_or_below_upper:keep"
                    )
                elif qwen_score < float(settings.theta_mu):
                    qwen_threshold_decision = "below_threshold:keep"
                elif qwen_score > float(settings.theta_mu_upper):
                    qwen_threshold_decision = "above_upper:auto_exclude"
                else:
                    qwen_threshold_decision = "candidate:classifier"
                classifier_batch_index = None
                decision_score = _safe_float(score.get("similarity_score", 0.0))
                stored_classifier_participation = bool(
                    score.get("llm_adjudicated", False)
                    or str(score.get("classifier_request_id", "") or "").strip()
                    or int(score.get("classifier_batch_index", 0) or 0) > 0
                )
                if stored_classifier_participation:
                    qwen_threshold_decision = "candidate:classifier:stored_execution"
                is_current_classifier_candidate = (
                    score_source != "text_duplicate" and bool(settings.use_llm_adjudicator)
                    and float(settings.theta_mu)
                    <= decision_score
                    <= float(settings.theta_mu_upper)
                )
                if stored_classifier_participation or is_current_classifier_candidate:
                    stored_batch_index = int(
                        score.get("classifier_batch_index", 0) or 0
                    )
                    classifier_batch_index = stored_batch_index or (
                        (
                            classifier_candidate_position
                            // max(1, int(settings.llm_prompt_batch_size or 1))
                        )
                        + 1
                    )
                    classifier_candidate_position += 1
                rows.append({
                    "agent_id": agent_id,
                    "pipeline_scope": pipeline_scope,
                    "comparison_stage": str(score.get("stage", "") or ""),
                    "structural_relation": str(
                        score.get("structural_relation", "") or ""
                    ),
                    "shared_variables": ", ".join(
                        str(value)
                        for value in (score.get("shared_variables", []) or [])
                    ),
                    "comparison_status": str(
                        score.get("comparison_status", "evaluated") or "evaluated"
                    ),
                    "skip_reason": str(score.get("skip_reason", "") or ""),
                    "pathway_under_review": _format_audit_record(
                        left_record,
                        fallback_depth=score.get("left_depth"),
                        fallback_group=score.get("left_group", []),
                        fallback_id=left_id,
                        fallback_text=score.get("left_mechanism", ""),
                    ),
                    "compared_against": _format_audit_record(
                        right_record,
                        fallback_depth=score.get("right_depth"),
                        fallback_group=score.get("right_group", []),
                        fallback_id=right_id,
                        fallback_text=score.get("right_mechanism", ""),
                    ),
                    "decision_score": _safe_float(
                        score.get(
                            "similarity_score",
                            score.get("sts_similarity", 0.0),
                        )
                    ),
                    "decision_score_source": str(
                        score.get("similarity_source", "") or ""
                    ),
                    "qwen_score": qwen_score,
                    "qwen_threshold_decision": qwen_threshold_decision,
                    "bi_encoder_score": None if score_source == "text_duplicate" else _safe_float(
                        score.get("bi_encoder_similarity", 0.0)
                    ),
                    "bi_encoder_gate_decision": _bi_encoder_gate_decision(score),
                    "sts_evaluated": bool(score.get("sts_evaluated", True)),
                    "sts_score": float(score.get("sts_similarity", 0.0) or 0.0),
                    "sts_gate_decision": _sts_gate_decision(score, settings),
                    "llm_review_decision": _llm_review_decision(score, settings),
                    "classifier_request_id": str(
                        score.get("classifier_request_id", "") or ""
                    ),
                    "classifier_batch_index": classifier_batch_index,
                    "classifier_batch_position": int(
                        score.get("classifier_batch_position", 0) or 0
                    ) or None,
                    "classifier_batch_size": int(
                        score.get("classifier_batch_size", 0) or 0
                    ) or None,
                    "classifier_attempt_count": int(
                        score.get("classifier_attempt_count", 0) or 0
                    ) or None,
                    "pair_decision": _pair_decision(
                        score,
                        reviewed_outcome,
                        comparison_outcome,
                    ),
                    "reviewed_pathway_outcome": reviewed_outcome,
                    "comparison_pathway_outcome": comparison_outcome,
                    "representative_or_matched_pathway_id": str(
                        left_record.get("matched_record_id", "")
                        or right_record.get("matched_record_id", "")
                        or ""
                    ),
                })
    return rows


def _build_flat_full_audit_rows(final_flat_full_audit, settings=None):
    """Build visible audit rows for the final agent-flat full audit."""
    payload = dict(final_flat_full_audit or {})
    if not payload:
        return []
    return _build_algo2_audit_rows(
        {
            0: {
                "scope": "final_flat_full_audit",
                "agents": list(payload.get("agents", []) or []),
            }
        },
        settings or payload.get("settings", {}),
    )


def _build_algo2_audit_dataframe(results_by_depth, settings=None):
    """Return the visible Algorithm 2 comparison audit dataframe."""
    return pd.DataFrame(
        _build_algo2_audit_rows(results_by_depth, settings),
        columns=AUDIT_TABLE_COLUMNS,
    )


ALGO2_SCORE_COLUMNS = [
    "depth",
    "agent_id",
    "comparison_stage",
    "comparison_status",
    "skip_reason",
    "similarity_score",
    "similarity_source",
    "bi_encoder_similarity",
    "bi_encoder_gate_decision",
    "sts_evaluated",
    "sts_similarity",
    "is_redundant",
    "llm_decision",
    "llm_adjudicated",
    "llm_error",
    "pair_result",
    "left_depth",
    "right_depth",
    "same_depth_weighting_active",
]

ALGO2_SCORE_SUMMARY_COLUMNS = [
    "depth",
    "comparison_stage",
    "pair_count",
    "mean_similarity",
    "median_similarity",
    "p90_similarity",
    "min_similarity",
    "max_similarity",
    "mean_sts",
    "median_sts",
    "p90_sts",
    "min_sts",
    "max_sts",
    "below_threshold_count",
    "classifier_band_count",
    "automatic_exclusion_count",
    "above_threshold_count",
    "redundant_count",
    "llm_adjudicated_count",
    "llm_include_count",
    "llm_exclude_count",
    "llm_error_count",
    "bi_encoder_skipped_count",
    "bi_encoder_passed_count",
    "bi_encoder_primary_count",
    "mean_bi_encoder",
    "max_bi_encoder",
    "same_depth_weighting_active",
]

ALGO2_THRESHOLD_BANDS = [
    "qwen_threshold_automatic_exclusion",
    "inferred_or_pruned",
    "below_threshold",
    "classifier_band_sent_to_llm",
    "above_upper_automatic_exclusion",
    "text_duplicate_automatic_exclusion",
    "llm_include",
    "llm_exclude",
]


def _safe_float(value, default=0.0):
    """Return a float without letting malformed diagnostics break charting."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _build_algo2_score_dataframe(results_by_depth):
    """Flatten Algorithm 2 pair scores into one row per comparison."""
    rows = []
    for depth, payload in _normalise_algo2_results_by_depth(results_by_depth).items():
        for agent_payload in payload.get("agents", []) or []:
            if not isinstance(agent_payload, dict):
                continue
            agent_id = agent_payload.get("agent_id", "")
            for score in agent_payload.get("pair_scores", []) or []:
                if not isinstance(score, dict):
                    continue
                comparison_stage = str(score.get("stage", "") or "")
                rows.append({
                    "depth": depth,
                    "agent_id": agent_id,
                    "comparison_stage": comparison_stage,
                    "comparison_status": str(
                        score.get("comparison_status", "evaluated") or "evaluated"
                    ),
                    "skip_reason": str(score.get("skip_reason", "") or ""),
                    "similarity_score": _safe_float(
                        score.get(
                            "similarity_score",
                            score.get("sts_similarity", 0.0),
                        )
                    ),
                    "similarity_source": str(
                        score.get("similarity_source", "") or ""
                    ),
                    "bi_encoder_similarity": _safe_float(
                        score.get("bi_encoder_similarity", 0.0)
                    ),
                    "bi_encoder_gate_decision": _bi_encoder_gate_decision(score),
                    "sts_evaluated": bool(score.get("sts_evaluated", True)),
                    "sts_similarity": _safe_float(score.get("sts_similarity", 0.0)),
                    "is_redundant": bool(score.get("is_redundant", False)),
                    "llm_decision": str(score.get("llm_decision", "") or ""),
                    "llm_adjudicated": bool(score.get("llm_adjudicated", False)),
                    "llm_error": str(score.get("llm_error", "") or ""),
                    "pair_result": _pair_score_pair_result(score),
                    "left_depth": int(score.get("left_depth", depth) or depth),
                    "right_depth": int(score.get("right_depth", depth) or depth),
                    "same_depth_weighting_active": False,
                })
    return pd.DataFrame(rows, columns=ALGO2_SCORE_COLUMNS)


def _build_algo2_score_summary_dataframe(score_df, settings):
    """Summarize Algorithm 2 score diagnostics by depth and comparison stage."""
    if score_df is None or score_df.empty:
        return pd.DataFrame(columns=ALGO2_SCORE_SUMMARY_COLUMNS)

    working = score_df.copy()
    theta_mu = float(getattr(settings, "theta_mu", 0.0) or 0.0)
    theta_mu_upper = float(getattr(settings, "theta_mu_upper", 0.90) or 0.90)
    lambda_degree = float(getattr(settings, "lambda_degree", 0.0) or 0.0)
    if "sts_evaluated" not in working:
        working["sts_evaluated"] = True
    if "bi_encoder_gate_decision" not in working:
        working["bi_encoder_gate_decision"] = "not_run"
    if "bi_encoder_similarity" not in working:
        working["bi_encoder_similarity"] = 0.0
    if "similarity_score" not in working:
        working["similarity_score"] = working.get("sts_similarity", 0.0)
    if "similarity_source" not in working:
        working["similarity_source"] = ""
    working["similarity_score"] = pd.to_numeric(
        working["similarity_score"],
        errors="coerce",
    ).fillna(0.0)
    working["sts_evaluated"] = working["sts_evaluated"].map(
        lambda value: True if pd.isna(value) else bool(value)
    )
    working["bi_encoder_gate_decision"] = (
        working["bi_encoder_gate_decision"].fillna("not_run").astype(str)
    )
    working["bi_encoder_similarity"] = pd.to_numeric(
        working["bi_encoder_similarity"],
        errors="coerce",
    ).fillna(0.0)
    working["bi_encoder_skipped"] = (
        working["bi_encoder_gate_decision"] == "below_threshold:keep_skip_sts"
    )
    working["bi_encoder_passed"] = (
        working["bi_encoder_gate_decision"] == "at_or_above_threshold:send_to_sts"
    )
    working["bi_encoder_primary"] = (
        working["bi_encoder_gate_decision"] == "primary_score"
    )
    working["above_threshold"] = (
        working["similarity_score"] >= theta_mu
    )
    working["below_threshold"] = (
        working["similarity_score"] < theta_mu
    )
    working["classifier_band"] = (
        (working["similarity_score"] >= theta_mu)
        & (working["similarity_score"] <= theta_mu_upper)
    )
    working["has_llm_error"] = working["llm_error"].astype(str).str.strip() != ""
    qwen_only = (
        working.get("comparison_stage", pd.Series("", index=working.index)).eq("flat_full_audit")
        & bool(getattr(settings, "population_qwen_only", False))
    )
    working["classifier_band"] &= ~qwen_only
    working["automatic_exclusion"] = (
        ((working["similarity_score"] > theta_mu_upper) | (qwen_only & working["above_threshold"]))
        & ~working["llm_adjudicated"].astype(bool)
        & (working["llm_decision"].astype(str).str.strip() == "")
        & ~working["has_llm_error"]
    )
    working["llm_include"] = (
        working["llm_adjudicated"].astype(bool)
        & (working["llm_decision"].astype(str) == "include")
    )
    working["llm_exclude"] = (
        working["llm_adjudicated"].astype(bool)
        & (working["llm_decision"].astype(str) == "exclude")
    )

    rows = []
    for (depth, stage), group in working.groupby(
        ["depth", "comparison_stage"], dropna=False
    ):
        same_depth_weighting_active = (
            str(stage) == "same_depth" and lambda_degree > 0.0
        )
        similarity_values = group["similarity_score"]
        sts_values = group.loc[group["sts_evaluated"], "sts_similarity"]
        bi_values = group.loc[
            group["bi_encoder_primary"]
            | group["bi_encoder_skipped"]
            | group["bi_encoder_passed"],
            "bi_encoder_similarity",
        ]
        rows.append({
            "depth": int(depth),
            "comparison_stage": str(stage),
            "pair_count": int(len(group)),
            "mean_similarity": (
                float(similarity_values.mean()) if not similarity_values.empty else 0.0
            ),
            "median_similarity": (
                float(similarity_values.median()) if not similarity_values.empty else 0.0
            ),
            "p90_similarity": (
                float(similarity_values.quantile(0.9))
                if not similarity_values.empty
                else 0.0
            ),
            "min_similarity": (
                float(similarity_values.min()) if not similarity_values.empty else 0.0
            ),
            "max_similarity": (
                float(similarity_values.max()) if not similarity_values.empty else 0.0
            ),
            "mean_sts": float(sts_values.mean()) if not sts_values.empty else 0.0,
            "median_sts": float(sts_values.median()) if not sts_values.empty else 0.0,
            "p90_sts": float(sts_values.quantile(0.9)) if not sts_values.empty else 0.0,
            "min_sts": float(sts_values.min()) if not sts_values.empty else 0.0,
            "max_sts": float(sts_values.max()) if not sts_values.empty else 0.0,
            "below_threshold_count": int(group["below_threshold"].sum()),
            "classifier_band_count": int(group["classifier_band"].sum()),
            "automatic_exclusion_count": int(
                group["automatic_exclusion"].sum()
            ),
            "above_threshold_count": int(group["above_threshold"].sum()),
            "redundant_count": int(group["is_redundant"].astype(bool).sum()),
            "llm_adjudicated_count": int(
                group["llm_adjudicated"].astype(bool).sum()
            ),
            "llm_include_count": int(group["llm_include"].sum()),
            "llm_exclude_count": int(group["llm_exclude"].sum()),
            "llm_error_count": int(group["has_llm_error"].sum()),
            "bi_encoder_skipped_count": int(group["bi_encoder_skipped"].sum()),
            "bi_encoder_passed_count": int(group["bi_encoder_passed"].sum()),
            "bi_encoder_primary_count": int(group["bi_encoder_primary"].sum()),
            "mean_bi_encoder": float(bi_values.mean()) if not bi_values.empty else 0.0,
            "max_bi_encoder": float(bi_values.max()) if not bi_values.empty else 0.0,
            "same_depth_weighting_active": same_depth_weighting_active,
        })
    return pd.DataFrame(rows, columns=ALGO2_SCORE_SUMMARY_COLUMNS)


def _build_algo2_threshold_band_dataframe(score_df, settings):
    """Build stacked flow rows showing semantic gating and LLM outcomes."""
    columns = ["depth", "band", "count"]
    if score_df is None or score_df.empty:
        return pd.DataFrame(columns=columns)

    theta_mu = float(getattr(settings, "theta_mu", 0.0) or 0.0)
    theta_mu_upper = float(getattr(settings, "theta_mu_upper", 0.90) or 0.90)
    rows = []
    for _idx, row in score_df.iterrows():
        llm_decision = str(row.get("llm_decision", "") or "")
        llm_adjudicated = bool(row.get("llm_adjudicated", False))
        raw_status = row.get("comparison_status", "evaluated")
        comparison_status = (
            "evaluated"
            if pd.isna(raw_status) or not str(raw_status).strip()
            else str(raw_status)
        )
        if comparison_status != "evaluated":
            band = "inferred_or_pruned"
        elif row.get("similarity_source") == "text_duplicate":
            band = "text_duplicate_automatic_exclusion"
        elif llm_decision == "exclude":
            band = "llm_exclude"
        elif llm_decision == "include":
            band = "llm_include"
        elif (getattr(settings, "population_qwen_only", False)
              and row.get("comparison_stage") == "flat_full_audit"
              and _safe_float(row.get("similarity_score", 0.0)) >= theta_mu):
            band = "qwen_threshold_automatic_exclusion"
        elif _safe_float(row.get("similarity_score", 0.0)) > theta_mu_upper:
            band = "above_upper_automatic_exclusion"
        elif _safe_float(row.get("similarity_score", 0.0)) >= theta_mu:
            band = "classifier_band_sent_to_llm"
        else:
            band = "below_threshold"
        rows.append({"depth": int(row.get("depth", 0) or 0), "band": band, "count": 1})

    band_df = pd.DataFrame(rows, columns=columns)
    if band_df.empty:
        return band_df
    return (
        band_df.groupby(["depth", "band"], as_index=False)["count"]
        .sum()
        .sort_values(["depth", "band"])
    )


def _empty_algo2_figure(title):
    """Return an empty compact diagnostics figure."""
    fig = go.Figure()
    fig.update_layout(title=title, template="plotly_white")
    return _apply_compact_chart_layout(fig)


def _build_algo2_sts_trend_figure(score_summary_df, settings):
    """Build active semantic score trendlines by depth and stage."""
    if score_summary_df is None or score_summary_df.empty:
        return _empty_algo2_figure("Semantic Score Trends")

    fig = go.Figure()
    metric_specs = [
        ("mean_similarity", "mean", "solid"),
        ("median_similarity", "median", "dash"),
        ("p90_similarity", "p90", "dot"),
    ]
    for stage in sorted(score_summary_df["comparison_stage"].dropna().unique()):
        stage_df = score_summary_df[score_summary_df["comparison_stage"] == stage]
        for metric, label, dash in metric_specs:
            fig.add_scatter(
                x=stage_df["depth"],
                y=stage_df[metric],
                mode="lines+markers",
                name=f"{stage} {label}",
                line={"dash": dash},
                customdata=stage_df[["above_threshold_count", "pair_count"]],
                hovertemplate=(
                    "Depth %{x}<br>Score %{y:.3f}<br>"
                    "At/above theta %{customdata[0]} of %{customdata[1]}"
                    "<extra></extra>"
                ),
            )
    fig.add_hline(
        y=float(getattr(settings, "theta_mu", 0.0) or 0.0),
        line_dash="dash",
        line_color="#d62728",
        annotation_text="theta_mu",
    )
    fig.add_hline(
        y=float(getattr(settings, "theta_mu_upper", 0.90) or 0.90),
        line_dash="dot",
        line_color="#9467bd",
        annotation_text="theta_mu_upper",
    )
    fig.update_layout(
        title="Semantic Score Trends",
        xaxis_title="Depth",
        yaxis_title="Decision score",
        template="plotly_white",
    )
    return _apply_compact_chart_layout(fig, height=310)


def _build_algo2_sts_distribution_figure(score_df, settings):
    """Build active semantic score distribution boxes by stage and depth."""
    if score_df is None or score_df.empty:
        return _empty_algo2_figure("Semantic Score Distribution")

    fig = go.Figure()
    for stage in sorted(score_df["comparison_stage"].dropna().unique()):
        stage_df = score_df[
            score_df["comparison_stage"] == stage
        ]
        if stage_df.empty:
            continue
        fig.add_box(
            x=stage_df["depth"],
            y=stage_df["similarity_score"],
            name=str(stage),
            boxpoints="outliers",
        )
    fig.add_hline(
        y=float(getattr(settings, "theta_mu", 0.0) or 0.0),
        line_dash="dash",
        line_color="#d62728",
        annotation_text="theta_mu",
    )
    fig.add_hline(
        y=float(getattr(settings, "theta_mu_upper", 0.90) or 0.90),
        line_dash="dot",
        line_color="#9467bd",
        annotation_text="theta_mu_upper",
    )
    if float(getattr(settings, "lambda_degree", 0.0) or 0.0) > 0.0:
        fig.add_annotation(
            text=f"lambda_degree active: {float(settings.lambda_degree):.3f}",
            xref="paper",
            yref="paper",
            x=0,
            y=1.12,
            showarrow=False,
            align="left",
        )
    fig.update_layout(
        title="Semantic Score Distribution",
        xaxis_title="Depth",
        yaxis_title="Decision score",
        template="plotly_white",
    )
    return _apply_compact_chart_layout(fig, height=310)


def _build_algo2_threshold_band_figure(threshold_band_df):
    """Build the threshold/adjudication stacked bar chart."""
    if threshold_band_df is None or threshold_band_df.empty:
        return _empty_algo2_figure("Threshold Band Flow")

    fig = go.Figure()
    labels = {
        "qwen_threshold_automatic_exclusion": "Embedding threshold: automatic exclude",
        "inferred_or_pruned": "Inferred/pruned",
        "below_threshold": "Below theta_mu",
        "classifier_band_sent_to_llm": "Classifier band",
        "above_upper_automatic_exclusion": "Above upper: automatic exclude",
        "text_duplicate_automatic_exclusion": "Text duplicate: automatic exclude",
        "llm_include": "LLM include",
        "llm_exclude": "LLM exclude",
    }
    colors = {
        "qwen_threshold_automatic_exclusion": "#9467bd",
        "inferred_or_pruned": "#bdbdbd",
        "below_threshold": "#8c8c8c",
        "classifier_band_sent_to_llm": "#1f77b4",
        "above_upper_automatic_exclusion": "#9467bd",
        "text_duplicate_automatic_exclusion": "#82d9bd",
        "llm_include": "#2ca02c",
        "llm_exclude": "#d62728",
    }
    for band in ALGO2_THRESHOLD_BANDS:
        band_rows = threshold_band_df[threshold_band_df["band"] == band]
        if band_rows.empty:
            continue
        fig.add_bar(
            x=band_rows["depth"],
            y=band_rows["count"],
            name=labels.get(band, band),
            marker_color=colors.get(band),
        )
    fig.update_layout(
        title="Threshold Band Flow",
        barmode="stack",
        xaxis_title="Depth",
        yaxis_title="Pair comparisons",
        template="plotly_white",
    )
    return _apply_compact_chart_layout(fig, height=300)


def _build_algo2_llm_trend_figure(score_summary_df):
    """Build LLM adjudication count trendlines."""
    if score_summary_df is None or score_summary_df.empty:
        return _empty_algo2_figure("LLM Adjudication Trend")

    depth_df = (
        score_summary_df.groupby("depth", as_index=False)[
            [
                "llm_adjudicated_count",
                "llm_exclude_count",
                "llm_include_count",
                "llm_error_count",
            ]
        ]
        .sum()
        .sort_values("depth")
    )
    fig = go.Figure()
    for column, label in [
        ("llm_adjudicated_count", "Adjudicated"),
        ("llm_exclude_count", "Exclude"),
        ("llm_include_count", "Include"),
        ("llm_error_count", "Error"),
    ]:
        fig.add_scatter(
            x=depth_df["depth"],
            y=depth_df[column],
            mode="lines+markers",
            name=label,
        )
    fig.update_layout(
        title="LLM Adjudication Trend",
        xaxis_title="Depth",
        yaxis_title="Pair comparisons",
        template="plotly_white",
    )
    return _apply_compact_chart_layout(fig, height=300)


def _build_algo2_bi_encoder_diagnostics_figure(score_summary_df):
    """Build bi-encoder score trends by depth and stage."""
    if score_summary_df is None or score_summary_df.empty:
        return _empty_algo2_figure("Bi-Encoder Diagnostics")

    fig = go.Figure()
    metric_specs = [
        ("mean_bi_encoder", "Mean bi-encoder"),
        ("max_bi_encoder", "Max bi-encoder"),
    ]
    for stage in sorted(score_summary_df["comparison_stage"].dropna().unique()):
        stage_df = score_summary_df[score_summary_df["comparison_stage"] == stage]
        for metric, label in metric_specs:
            fig.add_scatter(
                x=stage_df["depth"],
                y=stage_df[metric],
                mode="lines+markers",
                name=f"{stage} {label}",
            )
    fig.update_layout(
        title="Bi-Encoder Diagnostics",
        xaxis_title="Depth",
        yaxis_title="Bi-encoder score",
        template="plotly_white",
    )
    return _apply_compact_chart_layout(fig, height=300)


def _build_algo2_score_outcome_figure(score_df):
    """Build score-vs-outcome scatter diagnostics."""
    if score_df is None or score_df.empty:
        return _empty_algo2_figure("Score Vs Final Outcome")

    fig = go.Figure()
    symbols = {
        "same_group": "circle",
        "cross_depth": "diamond",
        "same_depth": "square",
    }
    for stage in sorted(score_df["comparison_stage"].dropna().unique()):
        stage_df = score_df[score_df["comparison_stage"] == stage]
        for outcome in sorted(stage_df["pair_result"].dropna().unique()):
            outcome_df = stage_df[stage_df["pair_result"] == outcome]
            fig.add_scatter(
                x=outcome_df["depth"],
                y=outcome_df["similarity_score"],
                mode="markers",
                name=str(outcome),
                marker={"symbol": symbols.get(str(stage), "circle"), "size": 9},
                customdata=outcome_df[["llm_decision", "comparison_stage"]],
                hovertemplate=(
                    "Depth %{x}<br>Decision score %{y:.3f}<br>"
                    "Stage %{customdata[1]}<br>LLM %{customdata[0]}"
                    "<extra></extra>"
                ),
            )
    fig.update_layout(
        title="Score Vs Final Outcome",
        xaxis_title="Depth",
        yaxis_title="Decision score",
        template="plotly_white",
    )
    return _apply_compact_chart_layout(fig, height=300)


_ALGO2_CHART_HEIGHT = 260
_BORDERED_BLOCK_CHROME = 32
_ROW_GAP = 16
_DEPTH_SUMMARY_PANEL_HEIGHT = (
    3 * (_ALGO2_CHART_HEIGHT + _BORDERED_BLOCK_CHROME) + 2 * _ROW_GAP
)


def _render_algo_2_redundancy_results(projection=None):
    """Render Algorithm 2 metrics and diagnostic charts."""
    active_controller = dict(projection or {})
    if not active_controller:
        active_controller = st.session_state.get("infusion_active_controller") or {}
    results_by_depth = (
        active_controller.get("algo2_results_by_depth")
        or st.session_state.get("last_algo2_results_by_depth")
        or {}
    )
    settings_payload = (
        active_controller.get("algo2_settings")
        or st.session_state.get("last_algo2_settings")
        or _algo2_settings_to_payload(RedundancySettings())
    )
    settings = _normalise_algo2_settings(settings_payload)
    calibration_payload = (
        _calibration_bundle_payload(active_controller)
        if active_controller
        else st.session_state.get("last_calibration", {}) or {}
    )
    final_flat_full_audit = (
        active_controller.get("final_flat_full_audit")
        or st.session_state.get("last_final_flat_full_audit")
        or {}
    )

    st.subheader("Pathway similarity results")
    if calibration_payload:
        st.caption(
            "Calibration: learned D="
            f"{calibration_payload.get('calibrated_depth') or '-'} · "
            f"{calibration_payload.get('stop_explanation') or _depth_permission_explanation(calibration_payload.get('stop_reason'))}"
        )
    if final_flat_full_audit:
        flat_metrics = dict(
            final_flat_full_audit.get("aggregate_metrics", {}) or {}
        )
        flat_cols = st.columns(5)
        flat_values = [
            ("Raw paths", flat_metrics.get("raw_count", 0)),
            ("Eligible pairs", flat_metrics.get("eligible_pair_count", 0)),
            (
                "Classifier candidates",
                flat_metrics.get("qwen_threshold_candidate_count", 0),
            ),
            ("LLM requests", flat_metrics.get("classifier_request_count", 0)),
            ("Retained", flat_metrics.get("retained_count", 0)),
        ]
        for column, (label, value) in zip(flat_cols, flat_values):
            with column:
                st.metric(label, int(value or 0))
    if upload_file is None and not results_by_depth:
        render_status_badge(
            PathwayStatus(
                "Unavailable",
                "orange",
                ":material/upload_file:",
                "Load a profile population before reviewing pathway similarity.",
            )
        )
        return
    if not results_by_depth:
        render_status_badge(
            PathwayStatus(
                "Waiting",
                "gray",
                ":material/hourglass_empty:",
                "Redundancy diagnostics will appear after a depth completes.",
            )
        )
        return

    summary_df = _build_algo2_summary_dataframe(results_by_depth)
    if summary_df.empty:
        return
    audit_rows = _build_algo2_audit_rows(results_by_depth, settings)
    audit_rows.extend(_build_flat_full_audit_rows(final_flat_full_audit, settings))
    audit_df = pd.DataFrame(audit_rows, columns=AUDIT_TABLE_COLUMNS)

    survival_fig = go.Figure()
    survival_fig.add_bar(
        x=summary_df["depth"],
        y=summary_df["retained_count"],
        name="Retained",
        marker_color="#2ca02c",
    )
    survival_fig.add_bar(
        x=summary_df["depth"],
        y=summary_df["removed_count"],
        name="Removed",
        marker_color="#d62728",
    )
    survival_fig.update_layout(
        title="Retained and removed pathways",
        barmode="stack",
        xaxis_title="Depth",
        yaxis_title="Reasoning paths",
        template="plotly_white",
    )
    _apply_compact_chart_layout(survival_fig)

    stage_fig = go.Figure()
    for column, label, color in [
        ("red_rate_same_group", "Same group", "#9467bd"),
        ("red_rate_cross_depth", "Cross depth", "#ff7f0e"),
        ("red_rate_same_depth", "Same depth", "#1f77b4"),
    ]:
        stage_fig.add_scatter(
            x=summary_df["depth"],
            y=summary_df[column],
            mode="lines+markers",
            name=label,
            line={"color": color},
        )
    stage_fig.update_layout(
        title="Pathway removal rates by stage",
        xaxis_title="Depth",
        yaxis_title="Removal rate",
        yaxis_tickformat=".0%",
        template="plotly_white",
    )
    _apply_compact_chart_layout(stage_fig)

    gate_fig = go.Figure()
    gate_fig.add_scatter(
        x=summary_df["depth"],
        y=summary_df["xred"],
        mode="lines+markers",
        name="XRed",
        line={"color": "#ff7f0e"},
    )
    gate_fig.add_scatter(
        x=summary_df["depth"],
        y=summary_df["k_rate"],
        mode="lines+markers",
        name="KRate",
        line={"color": "#2ca02c"},
    )
    if settings.depth_stop_rule == NOVELTY_DEPTH_STOP_RULE:
        gate_fig.data[1].name = "Retained yield"
        gate_fig.add_hline(
            y=float(settings.theta_x),
            line_dash="dash",
            line_color="#ff7f0e",
            annotation_text=f"XRed reference ({settings.theta_x:.0%})",
            annotation_position="bottom left",
        )
        gate_fig.add_hline(
            y=float(settings.novelty_yield_threshold),
            line_dash="dash",
            line_color="#2ca02c",
            annotation_text=f"Minimum novelty yield ({settings.novelty_yield_threshold:.0%})",
        )
        gate_fig.update_yaxes(tickformat=".0%", range=[0, 1])
        gate_fig.update_xaxes(tickmode="linear", dtick=1)
    else:
        gate_fig.add_scatter(
            x=summary_df["depth"],
            y=summary_df["delta_efficiency"],
            mode="lines+markers",
            name="DeltaEff",
            line={"color": "#1f77b4"},
        )
        gate_fig.add_hline(
            y=float(settings.theta_x),
            line_dash="dash",
            line_color="#ff7f0e",
            annotation_text=f"XRed threshold ({float(settings.theta_x):.0%})",
        )
        gate_fig.add_hline(
            y=float(settings.theta_k),
            line_dash="dash",
            line_color="#2ca02c",
            annotation_text=f"KRate threshold ({float(settings.theta_k):.0%})",
        )
        gate_fig.add_hline(
            y=float(settings.theta_delta),
            line_dash="dash",
            line_color="#1f77b4",
            annotation_text=(
                f"DeltaEff stopping threshold ({float(settings.theta_delta):.0%})"
            ),
        )
    gate_fig.update_layout(
        title="Depth Calibration Metrics",
        xaxis_title="Depth",
        yaxis_title="Metric value",
        template="plotly_white",
    )
    _apply_compact_chart_layout(gate_fig)

    st.subheader("Pathway depth summary")
    summary_col, charts_col = st.columns(2)
    with summary_col:
        with st.container(
            border=True,
            height=_DEPTH_SUMMARY_PANEL_HEIGHT,
            key="pathway_depth_summary_scroll",
        ):
            for depth_row in summary_df.sort_values("depth").to_dict("records"):
                st.markdown(f"**Depth {int(depth_row['depth'])}**")
                raw_col, retained_col, removed_col = st.columns(3)
                with raw_col:
                    st.metric(
                        "Total responses",
                        int(depth_row.get("raw_count", 0) or 0),
                    )
                with retained_col:
                    st.metric(
                        "Retained",
                        int(depth_row.get("retained_count", 0) or 0),
                    )
                with removed_col:
                    st.metric(
                        "Removed",
                        int(depth_row.get("removed_count", 0) or 0),
                    )
    with charts_col:
        with st.container(border=True):
            st.plotly_chart(survival_fig, width="stretch")
        with st.container(border=True):
            st.plotly_chart(stage_fig, width="stretch")
        with st.container(border=True):
            st.plotly_chart(gate_fig, width="stretch")

    if not audit_df.empty:
        st.subheader("Pathway similarity review")
        st.dataframe(
            audit_df[[column for column in AUDIT_TABLE_COLUMNS
                      if column not in {"sts_evaluated", "sts_score", "sts_gate_decision"}]],
            width="stretch",
            hide_index=True,
        )


def _normalize_reasoning_text(text):
    """Return a canonical form used for reasoning-level deduplication."""
    normalized = re.sub(r"\s+", " ", str(text or "").strip().lower())
    normalized = normalized.rstrip(" .;,:!?")
    return normalized


def _pathway_mechanism_text(item, fallback=""):
    """Return the operational pathway mechanism from an item or entry."""
    if not isinstance(item, dict):
        return str(fallback or "").strip()
    return str(
        item.get(
            "mechanism",
            item.get("reasoning", fallback),
        )
        or fallback
        or ""
    ).strip()


def _pathway_explanation_text(item):
    """Return the private explanatory derivation for a pathway item or entry."""
    if not isinstance(item, dict):
        return ""
    return str(item.get("explanation", "") or "").strip()


def _pathway_entries(pathway):
    """Return normalized mechanism/explanation entries for a pathway item."""
    if not isinstance(pathway, dict):
        return []
    entries = pathway.get("entries", [])
    clean_entries = []
    if isinstance(entries, list) and entries:
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            mechanism = _pathway_mechanism_text(entry)
            if not mechanism:
                continue
            clean_entries.append({
                "mechanism": mechanism,
                "explanation": _pathway_explanation_text(entry),
                "reasoning": mechanism,
            })
    if clean_entries:
        return clean_entries

    reasonings = pathway.get("reasonings", [])
    if isinstance(reasonings, str):
        reasonings = [reasonings]
    if not isinstance(reasonings, list):
        return []
    for reasoning in reasonings:
        mechanism = str(reasoning or "").strip()
        if mechanism:
            clean_entries.append({
                "mechanism": mechanism,
                "explanation": "",
                "reasoning": mechanism,
            })
    return clean_entries


def _resolve_var_node(var, existing_nodes):
    """Return the graph node id whose label starts with `{var} :`, or None."""
    for node_id in existing_nodes:
        if node_id.startswith(f"{var} :"):
            return node_id
    return None


def _node_lookup(net):
    """Return the current pyvis node list as an id-keyed mapping."""
    return {
        node.get("id"): node
        for node in getattr(net, "nodes", [])
        if node.get("id") is not None
    }


def _node_position(node):
    """Return a node's x/y position as floats with safe fallbacks."""
    if not isinstance(node, dict):
        return 0.0, 0.0
    try:
        x = float(node.get("x", 0.0) or 0.0)
    except (TypeError, ValueError):
        x = 0.0
    try:
        y = float(node.get("y", 0.0) or 0.0)
    except (TypeError, ValueError):
        y = 0.0
    return x, y


def _ring_radius_for_count(minimum_radius, node_count, arc_spacing):
    """Return a radius that preserves a minimum arc length between nodes."""
    node_count = max(0, int(node_count or 0))
    density_radius = (node_count * float(arc_spacing)) / (2.0 * pi)
    return max(float(minimum_radius), density_radius)


def _even_ring_positions(node_count, radius, start_angle=RING_START_ANGLE):
    """Return equally spaced coordinates around one circle."""
    node_count = max(0, int(node_count or 0))
    if node_count == 0:
        return []
    return [
        (
            float(radius) * cos(start_angle + ((2.0 * pi * index) / node_count)),
            float(radius) * sin(start_angle + ((2.0 * pi * index) / node_count)),
        )
        for index in range(node_count)
    ]


def _wrapped_angle_distance(left_angle, right_angle):
    """Return the smallest absolute angular distance between two angles."""
    difference = (float(left_angle) - float(right_angle) + pi) % (2.0 * pi) - pi
    return abs(difference)


def _preferred_pathway_angle(member_node_ids, node_lookup, fallback_angle):
    """Return the circular mean angle of pathway members with a stable fallback."""
    x_sum = 0.0
    y_sum = 0.0
    member_count = 0
    for member_node_id in member_node_ids or []:
        x, y = _node_position(node_lookup.get(member_node_id))
        magnitude = hypot(x, y)
        if magnitude <= 1e-9:
            continue
        x_sum += x / magnitude
        y_sum += y / magnitude
        member_count += 1
    if member_count == 0 or hypot(x_sum, y_sum) <= 1e-9:
        return float(fallback_angle)
    return atan2(y_sum, x_sum)


def _connection_aware_ring_positions(
    pathway_descriptors,
    node_lookup,
    radius,
    start_angle=RING_START_ANGLE,
):
    """Assign descriptors to even ring slots using member-aware cyclic ordering."""
    descriptors = list(pathway_descriptors or [])
    descriptor_count = len(descriptors)
    if descriptor_count == 0:
        return {}

    prepared = []
    for ordinal, descriptor in enumerate(descriptors):
        fallback_angle = start_angle + ((2.0 * pi * ordinal) / descriptor_count)
        preferred_angle = _preferred_pathway_angle(
            descriptor.get("member_node_ids", []),
            node_lookup,
            fallback_angle,
        )
        prepared.append((
            descriptor,
            preferred_angle,
            (preferred_angle - start_angle) % (2.0 * pi),
        ))
    prepared.sort(
        key=lambda item: (
            item[2],
            int(item[0].get("item_pid", 0) or 0),
            int(item[0].get("reasoning_index", 0) or 0),
            str(item[0].get("node_id", "")),
        )
    )

    slot_angles = [
        start_angle + ((2.0 * pi * index) / descriptor_count)
        for index in range(descriptor_count)
    ]
    best_offset = min(
        range(descriptor_count),
        key=lambda offset: (
            sum(
                _wrapped_angle_distance(
                    preferred_angle,
                    slot_angles[(index + offset) % descriptor_count],
                ) ** 2
                for index, (_, preferred_angle, _) in enumerate(prepared)
            ),
            offset,
        ),
    )

    positions = {}
    for index, (descriptor, _, _) in enumerate(prepared):
        slot_angle = slot_angles[(index + best_offset) % descriptor_count]
        positions[descriptor["node_id"]] = (
            float(radius) * cos(slot_angle),
            float(radius) * sin(slot_angle),
        )
    return positions


def _format_identifier_list(values):
    """Render identifier lists compactly for hover titles."""
    values = [str(value) for value in values or [] if str(value).strip()]
    if not values:
        return "(none)"
    return ", ".join(values)


def _format_pathway_chain(values):
    """Render a broad-to-narrow pathway id chain compactly."""
    cleaned = []
    for value in values or []:
        try:
            pid = int(value)
        except (TypeError, ValueError):
            continue
        if pid not in cleaned:
            cleaned.append(pid)
    if not cleaned:
        return "(none)"
    return " -> ".join(str(pid) for pid in cleaned)


def _clean_pathway_pid_chain(values):
    """Return an ordered, de-duplicated list of integer pathway ids."""
    cleaned = []
    for value in values or []:
        try:
            pid = int(value)
        except (TypeError, ValueError):
            continue
        if pid not in cleaned:
            cleaned.append(pid)
    return cleaned


def _interaction_pathway_chain(interaction):
    """Return an interaction's chain, falling back to activated pid order."""
    if not isinstance(interaction, dict):
        return []
    pathway_chain = _clean_pathway_pid_chain(interaction.get("pathway_chain", []))
    if pathway_chain:
        return pathway_chain
    return _clean_pathway_pid_chain(interaction.get("activated_pathway_ids", []))


def _interaction_evidence_chain(interaction):
    """Return a V/P/L route, translating legacy pathway-only records."""
    if not isinstance(interaction, dict):
        return []
    cleaned = []
    for raw_evidence_id in interaction.get("evidence_chain", []) or []:
        evidence_id = str(raw_evidence_id or "").strip().upper()
        if not re.fullmatch(r"[VPL][1-9][0-9]*", evidence_id):
            continue
        if evidence_id not in cleaned:
            cleaned.append(evidence_id)
    if cleaned:
        return cleaned
    return [f"P{pid}" for pid in _interaction_pathway_chain(interaction)]


def _clean_interaction_points(values):
    """Return a de-duplicated list of non-empty interaction point strings."""
    cleaned = []
    for value in values or []:
        clean_value = str(value).strip()
        if not clean_value or clean_value in cleaned:
            continue
        cleaned.append(clean_value)
    return cleaned


def _normalize_context_interactions(context_interactions):
    """Return normalized context interactions with merged reused points."""
    merged = {}
    for item in context_interactions or []:
        if not isinstance(item, dict):
            continue
        interaction_id = str(item.get("interaction_id", "")).strip()
        reused_points = _clean_interaction_points(item.get("reused_points", []))
        if not interaction_id or not reused_points:
            continue
        bucket = merged.setdefault(
            interaction_id,
            {"interaction_id": interaction_id, "reused_points": []},
        )
        for reused_point in reused_points:
            if reused_point not in bucket["reused_points"]:
                bucket["reused_points"].append(reused_point)
    return list(merged.values())


def _context_interaction_ids(context_interactions):
    """Return the ordered source interaction ids from normalized context entries."""
    return [
        item["interaction_id"]
        for item in _normalize_context_interactions(context_interactions)
    ]


def _format_point_block(values):
    """Render a list of point strings for hover titles."""
    cleaned = _clean_interaction_points(values)
    if not cleaned:
        return "(none)"
    return "\n".join(f"- {value}" for value in cleaned)


def _format_context_interactions(context_interactions):
    """Render normalized context interactions for hover titles."""
    normalized = _normalize_context_interactions(context_interactions)
    if not normalized:
        return "(none)"
    chunks = []
    for item in normalized:
        chunks.append(
            f"{item['interaction_id']}\n"
            f"{_format_point_block(item.get('reused_points', []))}"
        )
    return "\n\n".join(chunks)


def _build_interaction_title(interaction):
    """Return the hover text for one temporary interaction node."""
    return (
        f"Interaction: {interaction.get('interaction_id', '')}\n"
        f"Question: {interaction.get('question_text', '')}\n\n"
        f"Response: {interaction.get('response_text', '')}\n\n"
        "Activated pathways: "
        f"{_format_identifier_list(interaction.get('activated_pathway_ids', []))}\n"
        "Pathway chain: "
        f"{_format_pathway_chain(_interaction_pathway_chain(interaction))}\n"
        "Evidence chain: "
        f"{' -> '.join(_interaction_evidence_chain(interaction)) or '(none)'}\n"
        "Interaction points:\n"
        f"{_format_point_block(interaction.get('interaction_points', []))}\n\n"
        "Context interactions:\n"
        f"{_format_context_interactions(interaction.get('context_interactions', []))}"
    )


def update_graph(
    net,
    edges,
    activated_ids=None,
    interaction_nodes=None,
    visible_pathway_ids=None,
    retrieved_pathway_ids=None,
    used_pathway_ids=None,
    selected_profile_fact_ids=None,
    used_profile_fact_ids=None,
    show_complete_used_edges=False,
):
    """Add reasoning-pathway edges to an existing pyvis Network.

    All pathways render as bipartite marker nodes connected to their member
    variables. Every pathway depth uses a fixed concentric ring outside the
    central variable ring, with connection-aware angular ordering. When chat
    interaction records are provided, the graph also renders a temporary
    outer interaction ring with directed pathway-chain traversal edges,
    terminal response-grounding edges, and question-to-question context edges.

    Parameters
    ----------
    net : Network
        The pyvis Network (with nodes already placed by render_graph).
    edges : list[dict]
        Normalized pathway items stamped by execute_agent. Pairwise items
        use kind=edge; higher-order items use kind=pathway.
    activated_ids : set[int] | None
        Deprecated compatibility argument. Activation is now rendered from
        each interaction's ordered ``pathway_chain``.
    interaction_nodes : list[dict] | None
        Optional temporary interaction-node records for the active chat
        session. Each record should carry ``interaction_id``,
        ``question_text``, ``response_text``, ``activated_pathway_ids``,
        ``pathway_chain``, ``interaction_points``, and
        ``context_interactions``.
    visible_pathway_ids : set[int] | None
        Optional original pathway PIDs to render. The complete pathway list is
        still enumerated before filtering so node IDs and interaction chains
        retain their stable, unfiltered PIDs. ``None`` renders every pathway.
    retrieved_pathway_ids : set[int] | None
        Stable PIDs supplied to the Chat LLM. These pathways render blue.
    used_pathway_ids : set[int] | None
        Stable PIDs in validated response chains. These render blue with a
        thick green border and are always treated as retrieved.
    selected_profile_fact_ids : set[str] | None
        Stable V IDs whose values were supplied to the Chat LLM.
    used_profile_fact_ids : set[str] | None
        Stable V IDs present in validated evidence chains.
    show_complete_used_edges : bool
        When true, render every visible interaction's validated evidence-chain
        traversal as a solid green/teal used-content edge. The latest
        interaction remains brighter and thicker. When false, earlier visible
        interaction chains retain their subdued gray styling.

    Returns
    -------
    Network
        The updated network with aggregated edges (and hub nodes) added.
    """
    if net is None:
        return net
    if not edges and not interaction_nodes:
        return net

    interaction_nodes = list(interaction_nodes or [])
    retrieved_pathway_ids = {
        int(pid)
        for pid in retrieved_pathway_ids or []
        if str(pid).strip().isdigit()
    }
    used_pathway_ids = {
        int(pid)
        for pid in used_pathway_ids or []
        if str(pid).strip().isdigit()
    }
    retrieved_pathway_ids.update(used_pathway_ids)
    selected_profile_fact_ids = {
        str(fact_id or "").strip().upper()
        for fact_id in selected_profile_fact_ids or []
        if re.fullmatch(r"V[1-9][0-9]*", str(fact_id or "").strip().upper())
    }
    used_profile_fact_ids = {
        str(fact_id or "").strip().upper()
        for fact_id in used_profile_fact_ids or []
        if re.fullmatch(r"V[1-9][0-9]*", str(fact_id or "").strip().upper())
    }
    selected_profile_fact_ids.update(used_profile_fact_ids)
    if visible_pathway_ids is not None:
        visible_pathway_ids = {
            int(pid)
            for pid in visible_pathway_ids
            if str(pid).strip().lstrip("-").isdigit()
        }
    existing_nodes = {n["id"] for n in net.nodes}
    node_lookup = _node_lookup(net)
    _ = activated_ids
    chain_endpoint_by_pid = {}
    fact_endpoint_by_id = {}
    for node in net.nodes:
        fact_id = str(node.get("fact_id", "")).strip().upper()
        if not fact_id:
            continue
        fact_endpoint_by_id[fact_id] = node["id"]
        if fact_id in used_profile_fact_ids:
            node["color"] = {
                "background": "#2563eb",
                "border": "#22c55e",
            }
            node["borderWidth"] = 4
            node["size"] = 24
            node["font"] = {"size": 14, "color": "white"}
        elif fact_id in selected_profile_fact_ids:
            node["color"] = {
                "background": "#2563eb",
                "border": "#22d3ee",
            }
            node["borderWidth"] = 3
            node["font"] = {"size": 14, "color": "white"}

    # Mirror enumerate_pathways: every distinct mechanism receives one pid.
    pathway_descriptors_by_depth = {}
    pathway_label_counter_by_depth = {}
    for pathway_entry in enumerate_pathways(edges or []):
        item_pid = pathway_entry["pid"]
        if (
            visible_pathway_ids is not None
            and item_pid not in visible_pathway_ids
        ):
            continue
        item = edges[pathway_entry["source_item_index"]]
        kind = pathway_entry["kind"]
        depth = int(pathway_entry.get("group_size", 0) or 0)
        if kind == "edge":
            source_node = _resolve_var_node(item.get("source_var"), existing_nodes)
            target_node = _resolve_var_node(item.get("target_var"), existing_nodes)
            if source_node is None or target_node is None:
                continue
            pathway_label_counter_by_depth[depth] = (
                pathway_label_counter_by_depth.get(depth, 0) + 1
            )
            pathway_descriptors_by_depth.setdefault(depth, []).append({
                "node_id": f"p_2_{item_pid}",
                "label": f"p2_{pathway_label_counter_by_depth[depth]}",
                "item_pid": item_pid,
                "reasoning_index": 0,
                "member_node_ids": [source_node, target_node],
                "title": (
                    f"PID: {item_pid}\n"
                    f"Variables: {item.get('source_var', '')}, "
                    f"{item.get('target_var', '')}\n\n"
                    f"{pathway_entry['reasoning']}"
                ),
            })
            continue

        if kind != "pathway":
            continue
        member_node_ids = []
        for variable in pathway_entry.get("variables", []):
            variable_node = _resolve_var_node(variable, existing_nodes)
            if variable_node is not None:
                member_node_ids.append(variable_node)
        if len(member_node_ids) < 2:
            continue

        members_text = ", ".join(pathway_entry.get("variables", []))
        reasoning_index = pathway_entry["mechanism_index"]
        pathway_label_counter_by_depth[depth] = (
            pathway_label_counter_by_depth.get(depth, 0) + 1
        )
        pathway_descriptors_by_depth.setdefault(depth, []).append({
            "node_id": (
                f"p_{depth}_{item.get('iteration', 0)}_"
                f"{item.get('pathway_index', 0)}_{reasoning_index}"
            ),
            "label": f"p{depth}_{pathway_label_counter_by_depth[depth]}",
            "item_pid": item_pid,
            "reasoning_index": reasoning_index,
            "member_node_ids": list(member_node_ids),
            "title": (
                f"PID: {item_pid}\nVariables: {members_text}\n\n"
                f"{pathway_entry['reasoning']}"
            ),
        })

    variable_ring_radius = max(
        (hypot(*_node_position(node)) for node in node_lookup.values()),
        default=0.0,
    )
    previous_ring_radius = variable_ring_radius
    pathway_positions = {}
    for depth in sorted(pathway_descriptors_by_depth):
        descriptors = pathway_descriptors_by_depth[depth]
        ring_radius = _ring_radius_for_count(
            previous_ring_radius + PATHWAY_RING_GAP,
            len(descriptors),
            PATHWAY_RING_ARC_SPACING,
        )
        pathway_positions.update(
            _connection_aware_ring_positions(
                descriptors,
                node_lookup,
                ring_radius,
            )
        )
        previous_ring_radius = ring_radius

    for depth in sorted(pathway_descriptors_by_depth):
        for descriptor in pathway_descriptors_by_depth[depth]:
            pathway_id = descriptor["node_id"]
            pathway_pid = descriptor["item_pid"]
            is_used = pathway_pid in used_pathway_ids
            is_retrieved = pathway_pid in retrieved_pathway_ids
            pathway_x, pathway_y = pathway_positions[pathway_id]
            if is_used:
                pathway_color = {
                    "background": "#2563eb",
                    "border": "#22c55e",
                }
                pathway_size = 18
                pathway_border_width = 4
                pathway_font = {"size": 11, "color": "white"}
            elif is_retrieved:
                pathway_color = {
                    "background": "#2563eb",
                    "border": "#1d4ed8",
                }
                pathway_size = 14
                pathway_border_width = 2
                pathway_font = {"size": 11, "color": "white"}
            else:
                pathway_color = {
                    "background": "#f4b183",
                    "border": "#d08a3c",
                }
                pathway_size = 14
                pathway_border_width = 1
                pathway_font = {"size": 11}
            net.add_node(
                pathway_id,
                label=descriptor["label"],
                size=pathway_size,
                shape="diamond",
                color=pathway_color,
                borderWidth=pathway_border_width,
                font=pathway_font,
                title=descriptor["title"],
                x=pathway_x,
                y=pathway_y,
                physics=False,
                fixed={"x": True, "y": True},
            )
            existing_nodes.add(pathway_id)
            node_lookup[pathway_id] = {
                "id": pathway_id,
                "x": pathway_x,
                "y": pathway_y,
            }
            chain_endpoint_by_pid.setdefault(
                descriptor["item_pid"],
                pathway_id,
            )
            for variable_node in descriptor["member_node_ids"]:
                net.add_edge(
                    pathway_id,
                    variable_node,
                    width=1.5,
                    color="#3b82f6" if is_retrieved else "#d08a3c",
                )

    if interaction_nodes:
        valid_interactions = [
            (
                str(interaction.get("interaction_id", "")).strip(),
                interaction,
            )
            for interaction in interaction_nodes
            if isinstance(interaction, dict)
            and str(interaction.get("interaction_id", "")).strip()
        ]
        interaction_ids = {
            interaction_id for interaction_id, _ in valid_interactions
        }
        interaction_ring_radius = _ring_radius_for_count(
            previous_ring_radius + PATHWAY_RING_GAP,
            len(valid_interactions),
            VARIABLE_RING_ARC_SPACING,
        )
        interaction_positions = _even_ring_positions(
            len(valid_interactions),
            interaction_ring_radius,
        )
        latest_interaction_id = (
            valid_interactions[-1][0] if valid_interactions else None
        )

        for (interaction_id, interaction), (interaction_x, interaction_y) in zip(
            valid_interactions,
            interaction_positions,
        ):
            is_latest_interaction = interaction_id == latest_interaction_id
            net.add_node(
                interaction_id,
                label=interaction_id,
                size=24 if is_latest_interaction else 20,
                shape="triangle",
                color="#ff5b5b" if is_latest_interaction else "#d94848",
                font={"size": 13, "color": "white"},
                title=_build_interaction_title(interaction),
                x=interaction_x,
                y=interaction_y,
                physics=False,
                fixed={"x": True, "y": True},
            )
            node_lookup[interaction_id] = {
                "id": interaction_id,
                "x": interaction_x,
                "y": interaction_y,
            }

        for index, interaction in enumerate(interaction_nodes):
            interaction_id = str(interaction.get("interaction_id", "")).strip()
            if not interaction_id:
                continue

            is_latest_interaction = interaction_id == latest_interaction_id
            show_used_chain = bool(
                is_latest_interaction or show_complete_used_edges
            )
            chain_color = "#38f2cf" if show_used_chain else "#6b7280"
            chain_width = 4.0 if is_latest_interaction else (
                2.5 if show_complete_used_edges else 2.0
            )
            chain_dashes = False if show_used_chain else True
            evidence_chain = _interaction_evidence_chain(interaction)

            def _evidence_endpoint(evidence_id):
                if evidence_id.startswith("P"):
                    return chain_endpoint_by_pid.get(int(evidence_id[1:]))
                if evidence_id.startswith("L"):
                    return evidence_id if evidence_id in node_lookup else None
                return fact_endpoint_by_id.get(evidence_id)

            if len(evidence_chain) > 1:
                for step, (source_id, target_id) in enumerate(
                    zip(evidence_chain, evidence_chain[1:]),
                    start=1,
                ):
                    source_endpoint_id = _evidence_endpoint(source_id)
                    target_endpoint_id = _evidence_endpoint(target_id)
                    if not source_endpoint_id or not target_endpoint_id:
                        continue
                    net.add_edge(
                        source_endpoint_id,
                        target_endpoint_id,
                        arrows="to",
                        width=chain_width,
                        color=chain_color,
                        dashes=chain_dashes,
                        smooth={"type": "curvedCW", "roundness": 0.18},
                        title=(
                            f"{interaction_id} traversal step {step}\n"
                            f"Evidence {source_id} -> evidence {target_id}"
                        ),
                    )

            if evidence_chain:
                final_evidence_id = evidence_chain[-1]
                final_endpoint_id = _evidence_endpoint(final_evidence_id)
                if final_endpoint_id:
                    net.add_edge(
                        final_endpoint_id,
                        interaction_id,
                        arrows="to",
                        width=3.5 if is_latest_interaction else 1.8,
                        color="#ff7b72" if is_latest_interaction else "#9ca3af",
                        dashes=False if is_latest_interaction else True,
                        smooth={"type": "curvedCCW", "roundness": 0.16},
                        title=(
                            f"{interaction_id} response grounding\n"
                            f"Evidence {final_evidence_id} -> response "
                            f"{interaction_id}"
                        ),
                    )

            for context_item in _normalize_context_interactions(
                interaction.get("context_interactions", [])
            ):
                clean_source_id = context_item.get("interaction_id", "")
                if (
                    not clean_source_id
                    or clean_source_id == interaction_id
                    or clean_source_id not in interaction_ids
                ):
                    continue
                reused_points_title = _format_point_block(
                    context_item.get("reused_points", [])
                )
                net.add_edge(
                    clean_source_id,
                    interaction_id,
                    arrows="to",
                    width=2.0,
                    color="#ffb3b3",
                    dashes=True,
                    title=(
                        f"{clean_source_id} materially shaped "
                        f"{interaction_id}\n\n"
                        "Reused points:\n"
                        f"{reused_points_title}"
                    ),
                )

    return net


def _group_items_by_depth(items):
    """Group normalized pathway items by their depth/group size."""
    grouped = {}
    for item in items or []:
        depth = int(item.get("group_size", 0) or 0)
        if depth <= 0:
            continue
        grouped.setdefault(depth, []).append(item)
    return dict(sorted(grouped.items()))


def _build_pathway_dataframe(items):
    """Return one merged dataframe across all depths for one agent."""
    rows = []
    for item in items:
        depth = int(item.get("group_size", 0) or 0)
        if item.get("kind") == "edge":
            mechanism = _pathway_mechanism_text(item)
            rows.append({
                "depth": depth,
                "type": "edge",
                "source_var": item.get("source_var", ""),
                "target_var": item.get("target_var", ""),
                "mechanism": mechanism,
                "explanation": _pathway_explanation_text(item),
                "reasoning": mechanism,
            })
            continue

        if item.get("kind") != "pathway":
            continue

        variables_text = ", ".join(item.get("variables", []))
        for reasoning_index, entry in enumerate(_pathway_entries(item), start=1):
            mechanism = _pathway_mechanism_text(entry)
            rows.append({
                "depth": depth,
                "type": "pathway",
                "variables": variables_text,
                "reasoning_index": reasoning_index,
                "mechanism": mechanism,
                "explanation": _pathway_explanation_text(entry),
                "reasoning": mechanism,
            })

    return pd.DataFrame(rows)


def _build_chat_activity_dataframe(chat_pathways, interaction_nodes):
    """Return one unified dataframe for temporary chat nodes and edges."""
    enumerated = {
        entry["pid"]: entry
        for entry in enumerate_pathways(chat_pathways or [])
    }
    rows = []

    def _pathway_ref(pid):
        pathway_entry = enumerated.get(pid, {})
        return (
            pathway_entry.get("kind", "pathway"),
            pathway_entry.get("label", ""),
        )

    for interaction in interaction_nodes or []:
        interaction_id = str(interaction.get("interaction_id", "")).strip()
        if not interaction_id:
            continue
        pathway_chain = _interaction_pathway_chain(interaction)
        formatted_chain = _format_pathway_chain(pathway_chain)

        rows.append({
            "record_type": "temp_node",
            "interaction_id": interaction_id,
            "source_id": "",
            "source_kind": "",
            "target_id": "",
            "target_kind": "",
            "question_text": interaction.get("question_text", ""),
            "response_text": interaction.get("response_text", ""),
            "interaction_point_text": "",
            "reused_point_text": "",
            "pathway_pid": "",
            "pathway_label": "",
            "pathway_chain": formatted_chain,
            "pathway_chain_position": "",
            "source_pathway_pid": "",
            "target_pathway_pid": "",
            "traversal_step": "",
            "created_at": interaction.get("created_at", ""),
        })

        for interaction_point in _clean_interaction_points(
            interaction.get("interaction_points", [])
        ):
            rows.append({
                "record_type": "interaction_point",
                "interaction_id": interaction_id,
                "source_id": interaction_id,
                "source_kind": "temp_node",
                "target_id": "",
                "target_kind": "",
                "question_text": interaction.get("question_text", ""),
                "response_text": interaction.get("response_text", ""),
                "interaction_point_text": interaction_point,
                "reused_point_text": "",
                "pathway_pid": "",
                "pathway_label": "",
                "pathway_chain": formatted_chain,
                "pathway_chain_position": "",
                "source_pathway_pid": "",
                "target_pathway_pid": "",
                "traversal_step": "",
                "created_at": interaction.get("created_at", ""),
            })

        if len(pathway_chain) > 1:
            for step, (source_pid, target_pid) in enumerate(
                zip(pathway_chain, pathway_chain[1:]),
                start=1,
            ):
                source_kind, source_label = _pathway_ref(source_pid)
                target_kind, target_label = _pathway_ref(target_pid)
                pathway_label = " -> ".join(
                    label for label in (source_label, target_label) if label
                )
                rows.append({
                    "record_type": "traversal_edge",
                    "interaction_id": interaction_id,
                    "source_id": f"p{source_pid}",
                    "source_kind": source_kind,
                    "target_id": f"p{target_pid}",
                    "target_kind": target_kind,
                    "question_text": interaction.get("question_text", ""),
                    "response_text": interaction.get("response_text", ""),
                    "interaction_point_text": "",
                    "reused_point_text": "",
                    "pathway_pid": "",
                    "pathway_label": pathway_label,
                    "pathway_chain": formatted_chain,
                    "pathway_chain_position": step,
                    "source_pathway_pid": source_pid,
                    "target_pathway_pid": target_pid,
                    "traversal_step": step,
                    "created_at": interaction.get("created_at", ""),
                })

        if pathway_chain:
            final_pid = pathway_chain[-1]
            final_kind, final_label = _pathway_ref(final_pid)
            rows.append({
                "record_type": "response_edge",
                "interaction_id": interaction_id,
                "source_id": f"p{final_pid}",
                "source_kind": final_kind,
                "target_id": interaction_id,
                "target_kind": "temp_node",
                "question_text": interaction.get("question_text", ""),
                "response_text": interaction.get("response_text", ""),
                "interaction_point_text": "",
                "reused_point_text": "",
                "pathway_pid": "",
                "pathway_label": final_label,
                "pathway_chain": formatted_chain,
                "pathway_chain_position": len(pathway_chain),
                "source_pathway_pid": final_pid,
                "target_pathway_pid": "",
                "traversal_step": len(pathway_chain),
                "created_at": interaction.get("created_at", ""),
            })

        for context_item in _normalize_context_interactions(
            interaction.get("context_interactions", [])
        ):
            clean_source_id = context_item.get("interaction_id", "")
            for reused_point in context_item.get("reused_points", []):
                rows.append({
                    "record_type": "context_edge",
                    "interaction_id": interaction_id,
                    "source_id": clean_source_id,
                    "source_kind": "temp_node",
                    "target_id": interaction_id,
                    "target_kind": "temp_node",
                    "question_text": interaction.get("question_text", ""),
                    "response_text": interaction.get("response_text", ""),
                    "interaction_point_text": "",
                    "reused_point_text": reused_point,
                    "pathway_pid": "",
                    "pathway_label": "",
                    "pathway_chain": formatted_chain,
                    "pathway_chain_position": "",
                    "source_pathway_pid": "",
                    "target_pathway_pid": "",
                    "traversal_step": "",
                    "created_at": interaction.get("created_at", ""),
                })

    return pd.DataFrame(rows)


def _build_pathway_route_dataframe(chat_pathways, interaction_nodes):
    """Return exact fact/pathway transitions ending at the solution."""
    enumerated = {
        entry["pid"]: entry
        for entry in enumerate_pathways(chat_pathways or [])
    }
    rows = []

    for interaction in interaction_nodes or []:
        if not isinstance(interaction, dict):
            continue
        interaction_id = str(interaction.get("interaction_id", "")).strip()
        if not interaction_id:
            continue
        evidence_chain = _interaction_evidence_chain(interaction)
        if not evidence_chain:
            continue

        facts_by_id = {
            str(fact.get("fact_id", "")).strip().upper(): fact
            for fact in interaction.get("selected_profile_facts", []) or []
            if isinstance(fact, dict)
        }

        def _evidence_endpoint(evidence_id):
            if evidence_id.startswith("L"):
                source = interaction.get("ledger_sources", {}).get(evidence_id, {})
                visible = source.get("visible", {})
                from pre_simulation.pathway_builder.survey.read_model import display_answer
                text = display_answer(visible.get("answer", visible.get("summary", visible.get("excerpt", ""))))
                return f"{evidence_id} — Previous answer ({source.get('question_id', '')}): {text}"
            if evidence_id.startswith("P"):
                pid = int(evidence_id[1:])
                pathway = enumerated.get(pid, {})
                mechanism = str(pathway.get("reasoning", "")).strip()
                if not mechanism:
                    mechanism = "pathway content unavailable"
                return f"{evidence_id} — {mechanism}"
            fact = facts_by_id.get(evidence_id, {})
            domain = str(fact.get("domain", "profile fact")).strip()
            value = fact.get("value", "value unavailable")
            if isinstance(value, str):
                value_text = value
            else:
                value_text = json.dumps(value, ensure_ascii=False, sort_keys=True)
            return f"{evidence_id} — {domain}: {value_text}"

        step = 1
        for source_id, target_id in zip(
            evidence_chain,
            evidence_chain[1:],
        ):
            rows.append({
                "Interaction": interaction_id,
                "Step": step,
                "From": _evidence_endpoint(source_id),
                "To": _evidence_endpoint(target_id),
            })
            step += 1

        conclusion = str(interaction.get("conclusion", "")).strip()
        if not conclusion:
            conclusion = str(interaction.get("response_text", "")).strip()
        rows.append({
            "Interaction": interaction_id,
            "Step": step,
            "From": _evidence_endpoint(evidence_chain[-1]),
            "To": f"Solution — {conclusion}",
        })

    return pd.DataFrame(
        rows,
        columns=["Interaction", "Step", "From", "To"],
    )


def _resolve_batch_selected_agent_id(previous_selected_id, run_profile_id, batch_rows):
    """Return the best batch-selected profile id after a batch update."""
    agent_ids = [row.get("id") for row in batch_rows or []]
    if not agent_ids:
        return None
    if previous_selected_id in agent_ids:
        return previous_selected_id
    if run_profile_id in agent_ids:
        return run_profile_id
    return agent_ids[0]


def _parse_batch_row(row):
    """Parse one saved batch row back into profile and pathway items."""
    profile = json.loads(row.get("vars_and_values", "{}"))
    variable_names = flattened_profile_variable_names(profile)
    profile = project_profile_values(profile, variable_names)
    pathways = json.loads(row.get("pathways", "[]"))
    profile["id"] = row.get("id")
    return {
        "id": row.get("id"),
        "profile": profile,
        "variable_names": variable_names,
        "pathways": pathways,
    }


def _normalise_chat_batch_rows(records, *, source_label):
    """Return validated detailed chat rows from CSV or bundle records."""
    rows = []
    for row_number, row in enumerate(records or [], start=1):
        if not isinstance(row, dict):
            raise ValueError(f"{source_label} row {row_number} is not an object")
        raw_row = {
            "id": row.get("id"),
            "vars_and_values": _normalize_batch_cell(
                row.get("vars_and_values"), "{}"
            ),
            "pathways": _normalize_batch_cell(row.get("pathways"), "[]"),
        }
        try:
            _parse_batch_row(raw_row)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{source_label} row {row_number} could not be parsed: {exc}"
            ) from exc
        rows.append(raw_row)
    return rows


def _clear_chat_upload_state():
    """Reset the uploaded chat-source state."""
    st.session_state["chat_uploaded_rows"] = None
    st.session_state["chat_uploaded_source_name"] = None
    st.session_state["chat_uploaded_source_kind"] = None


def _normalize_batch_cell(value, fallback):
    """Return a JSON-loadable string for one batch CSV cell."""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    if value is None:
        return fallback
    try:
        if pd.isna(value):
            return fallback
    except TypeError:
        pass
    return str(value)


def _read_upload_text(uploaded_file):
    """Return uploaded content as text while preserving the file pointer."""
    try:
        uploaded_file.seek(0)
    except Exception:
        pass
    raw_content = uploaded_file.read()
    if isinstance(raw_content, bytes):
        raw_content = raw_content.decode("utf-8")
    try:
        uploaded_file.seek(0)
    except Exception:
        pass
    return raw_content


def _load_json_upload(uploaded_file):
    """Return a JSON object from a Streamlit upload."""
    return json.loads(_read_upload_text(uploaded_file))


def _skip_json_whitespace(text, index):
    """Return the next non-whitespace index in a JSON string."""
    while index < len(text) and text[index] in " \t\r\n":
        index += 1
    return index


def _extract_top_level_json_value(text, field_name):
    """Decode one top-level field from a JSON object without reading the rest."""
    decoder = json.JSONDecoder()
    index = _skip_json_whitespace(text, 0)
    if index >= len(text) or text[index] != "{":
        raise ValueError(
            "Memory-pathway bundle JSON must contain one top-level object."
        )
    index += 1

    while True:
        index = _skip_json_whitespace(text, index)
        if index >= len(text):
            raise ValueError(
                "Memory-pathway bundle JSON ended before the object closed."
            )
        if text[index] == "}":
            break

        key, index = decoder.raw_decode(text, index)
        if not isinstance(key, str):
            raise ValueError("Memory-pathway bundle JSON contains a non-string key.")
        index = _skip_json_whitespace(text, index)
        if index >= len(text) or text[index] != ":":
            raise ValueError("Memory-pathway bundle JSON has a malformed object field.")
        index = _skip_json_whitespace(text, index + 1)

        value, value_end = decoder.raw_decode(text, index)
        if key == field_name:
            return value

        index = _skip_json_whitespace(text, value_end)
        if index >= len(text):
            raise ValueError(
                "Memory-pathway bundle JSON ended before the object closed."
            )
        if text[index] == ",":
            index += 1
            continue
        if text[index] == "}":
            break
        raise ValueError("Memory-pathway bundle JSON has a malformed object separator.")

    raise KeyError(field_name)


def _load_bundle_chat_rows_upload(uploaded_file):
    """Return the bundle chat_rows field without restoring heavy diagnostics."""
    raw_content = _read_upload_text(uploaded_file)
    return _extract_top_level_json_value(raw_content, "chat_rows")


def _format_project_run_history_label(summary):
    """Return a descriptive label for one completed project run."""
    try:
        completed_datetime = datetime.fromisoformat(str(summary.completed_at))
    except (TypeError, ValueError):
        completed_text = "completion time unavailable"
    else:
        date_text = completed_datetime.strftime("%d %B %Y").lstrip("0")
        time_text = completed_datetime.strftime("%I:%M %p").lstrip("0")
        completed_text = f"completed {date_text} at {time_text}"

    profile_word = "profile" if int(summary.profile_count) == 1 else "profiles"
    pathway_word = "pathway" if int(summary.pathway_count) == 1 else "pathways"
    return (
        f"{int(summary.profile_count)} {profile_word} · "
        f"{int(summary.pathway_count)} {pathway_word} · {completed_text} · "
        f"run {summary.run_id}"
    )


def _set_chat_bundle_rows_state(rows, source_name):
    """Populate chat session state from bundle chat rows only."""
    st.session_state["chat_uploaded_rows"] = rows
    st.session_state["chat_uploaded_source_name"] = source_name
    st.session_state["chat_uploaded_source_kind"] = "bundle"
    st.session_state["batch_rows"] = rows
    st.session_state["batch_output_path"] = source_name
    if rows:
        agent_centrality_df, aggregate_centrality_df = _build_batch_centrality_tables(
            rows
        )
        st.session_state["batch_agent_centrality_df"] = agent_centrality_df
        st.session_state["batch_aggregate_centrality_df"] = aggregate_centrality_df


def _restore_bundle_diagnostics(payload, rows, source_name):
    """Populate chat and diagnostic session state from a bundle payload."""
    _set_chat_bundle_rows_state(rows, source_name)

    sampler_results = payload.get("sampler_results_by_depth", {}) or {}
    algo2_results = payload.get("algo2_results_by_depth", {}) or {}
    depth_permissions = payload.get("depth_permission_by_depth", {}) or {}
    st.session_state["last_sampler_results_by_depth"] = dict(sampler_results)
    st.session_state["last_sampler_variable_names"] = list(
        payload.get("sampler_variable_names", []) or []
    )
    st.session_state["last_depth_permission_by_depth"] = dict(depth_permissions)
    st.session_state["last_algo2_results_by_depth"] = dict(algo2_results)
    st.session_state["last_algo2_settings"] = dict(
        payload.get("algo2_settings", {}) or {}
    )
    st.session_state["last_calibration"] = dict(payload.get("calibration", {}) or {})
    final_flat_full_audit = dict(payload.get("final_flat_full_audit", {}) or {})
    st.session_state["last_final_flat_full_audit"] = final_flat_full_audit
    rebuilt_audit_rows = (
        _build_algo2_audit_rows(
            algo2_results,
            payload.get("algo2_settings", {}) or {},
        )
        if algo2_results
        else list(payload.get("audit_table_rows", []) or [])
    )
    if final_flat_full_audit:
        rebuilt_audit_rows.extend(
            _build_flat_full_audit_rows(
                final_flat_full_audit,
                payload.get("algo2_settings", {}) or {},
            )
        )
    st.session_state["last_algo2_audit_table_rows"] = rebuilt_audit_rows

def _ingest_chat_bundle_file(uploaded_file, *, restore_diagnostics=False):
    """Load a memory-pathway bundle JSON used by chat and diagnostics."""
    if uploaded_file is None:
        _clear_chat_upload_state()
        return None, False

    try:
        if restore_diagnostics:
            payload = _load_json_upload(uploaded_file)
            if not isinstance(payload, dict):
                st.error(
                    "Memory-pathway bundle JSON must contain one top-level object."
                )
                _clear_chat_upload_state()
                return None, True
            chat_rows = payload.get("chat_rows")
        else:
            payload = None
            chat_rows = _load_bundle_chat_rows_upload(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read the memory-pathway bundle JSON: {exc}")
        _clear_chat_upload_state()
        return None, True

    if not isinstance(chat_rows, list):
        st.error("The selected result package does not contain profile chat data.")
        _clear_chat_upload_state()
        return None, True

    try:
        rows = _normalise_chat_batch_rows(chat_rows, source_label="bundle")
    except ValueError as exc:
        st.error(str(exc))
        _clear_chat_upload_state()
        return None, True

    if not rows:
        st.error("The selected result package contains no profile chat history.")
        _clear_chat_upload_state()
        return None, True

    if restore_diagnostics:
        _restore_bundle_diagnostics(payload, rows, uploaded_file.name)
    else:
        _set_chat_bundle_rows_state(rows, uploaded_file.name)
    return rows, False


def _ingest_chat_csv_file(uploaded_file):
    """Load the detailed pathway batch CSV used by the chat UI."""
    filename = uploaded_file.name.lower()
    try:
        uploaded_file.seek(0)
    except Exception:
        pass

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read the chat CSV: {exc}")
        _clear_chat_upload_state()
        return None, True

    df.columns = [str(col).strip() for col in df.columns]
    columns = set(df.columns)
    required_columns = {"id", "vars_and_values", "pathways"}
    normalized_columns = {"profile_id", "profile_var_value", "profile"}

    if filename.endswith("ready_for_simulation_engine.csv") or (
        normalized_columns.issubset(columns)
        and not required_columns.issubset(columns)
    ):
        st.error(
            "Upload a detailed pathway results CSV, not a Simulation Engine export."
        )
        _clear_chat_upload_state()
        return None, True

    missing_columns = sorted(required_columns - columns)
    if missing_columns:
        st.error(
            "Chat needs the detailed `outputs/pathways.csv` file. Missing columns: "
            f"{', '.join(missing_columns)}."
        )
        _clear_chat_upload_state()
        return None, True

    try:
        rows = _normalise_chat_batch_rows(
            df.to_dict(orient="records"),
            source_label="CSV",
        )
    except ValueError as exc:
        st.error(
            "Could not parse the uploaded chat CSV. Upload the detailed "
            f"`run_*.csv` pathway file. Error: {exc}"
        )
        _clear_chat_upload_state()
        return None, True

    if not rows:
        st.error("The uploaded pathway results CSV is empty.")
        _clear_chat_upload_state()
        return None, True

    st.session_state["chat_uploaded_rows"] = rows
    st.session_state["chat_uploaded_source_name"] = uploaded_file.name
    st.session_state["chat_uploaded_source_kind"] = "csv"
    return rows, False


def _ingest_chat_batch_file(uploaded_file, *, restore_bundle_diagnostics=False):
    """Load a detailed pathway CSV or memory-pathway bundle JSON."""
    if uploaded_file is None:
        _clear_chat_upload_state()
        return None, False

    filename = uploaded_file.name.lower()
    if filename.endswith(".json"):
        return _ingest_chat_bundle_file(
            uploaded_file,
            restore_diagnostics=restore_bundle_diagnostics,
        )
    if filename.endswith(".csv"):
        return _ingest_chat_csv_file(uploaded_file)

    st.error(
        "Upload a detailed pathway results CSV or a Pathway Builder result package."
    )
    _clear_chat_upload_state()
    return None, True


def _profile_chat_embedding_settings():
    """Freeze normalized, credential-free retrieval settings for a worker."""
    settings = _normalise_algo2_settings(algo2_settings)
    return {
        "embedding_provider": settings.bi_encoder_provider,
        "model_name": settings.bi_encoder_model_name,
        "device": settings.device,
        "batch_size": settings.bi_encoder_batch_size,
        "parallel_requests": settings.bi_encoder_parallel_requests,
        "normalize_embeddings": settings.bi_encoder_normalize_embeddings,
        "truncate_dim": settings.bi_encoder_truncate_dim,
        "prompt_name": settings.bi_encoder_prompt_name,
        "prompt": settings.bi_encoder_prompt,
        "attention": settings.bi_encoder_attention,
        "top_k": DEFAULT_CHAT_RAG_TOP_K,
    }


def _chat_turn_display_markdown(turn):
    """Return detailed planned-task display without expanding stored memory."""
    compact_content = str((turn or {}).get("content") or "")
    planned_tasks = (turn or {}).get("planned_tasks")
    if not isinstance(planned_tasks, list) or not planned_tasks:
        return compact_content
    if not all(
        isinstance(task, dict) and isinstance(task.get("result"), dict)
        for task in planned_tasks
    ):
        return compact_content
    detailed_content = render_completed_tasks_markdown(
        planned_tasks,
        include_reasoning=True,
        include_cancellation=(
            str((turn or {}).get("plan_status") or "").strip().lower()
            == "cancelled"
        ),
    )
    return detailed_content or compact_content


def _chat_activity_counts(agent_history, chat_state):
    """Return committed summarization and retrieval counts for one chat."""
    chat_state = chat_state if isinstance(chat_state, dict) else {}
    memory_state = (
        chat_state.get("memory_state")
        if isinstance(chat_state.get("memory_state"), dict)
        else {}
    )
    try:
        summarization_count = int(memory_state.get("compaction_count", 0) or 0)
    except (TypeError, ValueError):
        summarization_count = 0

    retrieval_count = 0
    for turn in agent_history or []:
        if not isinstance(turn, dict):
            continue
        if turn.get("role") != "assistant" or turn.get("ui_only", False):
            continue
        planned_tasks = turn.get("planned_tasks")
        if isinstance(planned_tasks, list):
            for task in planned_tasks:
                if not isinstance(task, dict):
                    continue
                if str(task.get("status") or "").strip().lower() != "completed":
                    continue
                result = task.get("result")
                if not isinstance(result, dict):
                    continue
                diagnostics = result.get("retrieval_diagnostics")
                if isinstance(diagnostics, dict) and diagnostics:
                    retrieval_count += 1
            continue
        diagnostics = turn.get("retrieval_diagnostics")
        if isinstance(diagnostics, dict) and diagnostics:
            retrieval_count += 1

    return {
        "summarizations": max(0, summarization_count),
        "retrievals": retrieval_count,
    }


def _render_runtime_plan_status(plan):
    """Render compact, user-actionable progress for the active master plan."""
    tasks = list(plan.get("tasks") or [])
    completed_count = sum(task.get("status") == "completed" for task in tasks)
    with st.container(border=True):
        st.markdown(f"**Plan — {plan.get('plan_title', 'Untitled')}**")
        st.progress(
            completed_count / max(1, len(tasks)),
            text=f"{completed_count} of {len(tasks)} tasks completed",
        )
        st.dataframe(
            pd.DataFrame([
                {
                    "ID": task.get("task_id"),
                    "Type": str(task.get("kind") or "").title(),
                    "Title": task.get("title"),
                    "Status": task.get("status"),
                }
                for task in tasks
            ]),
            width="stretch",
            hide_index=True,
        )


def _render_chat_retrieval_diagnostics(
    diagnostics,
    *,
    label="Decomposition and retrieval",
):
    """Render pathway-retrieval audit evidence without profile values."""
    diagnostics = dict(diagnostics or {})
    if not diagnostics:
        return
    queries = [
        dict(query)
        for query in diagnostics.get("queries", []) or []
        if isinstance(query, dict)
    ]
    question_by_id = {
        str(query.get("query_id", "")): str(query.get("question", ""))
        for query in queries
    }
    with st.expander(str(label), expanded=False):
        pathspace_count = int(diagnostics.get("pathspace_count", 0) or 0)
        retrieved_count = int(diagnostics.get("retrieved_count", 0) or 0)
        st.caption(
            f"Pathspace: {pathspace_count} · Retrieved: {retrieved_count} · "
            f"Pathways embedded this turn: "
            f"{int(diagnostics.get('pathways_embedded', 0) or 0)}"
        )
        st.caption(
            "Index cache hit: "
            f"{bool(diagnostics.get('index_cache_hit', False))} · "
            "Model cache hit: "
            f"{bool(diagnostics.get('model_cache_hit', False))} · "
            "Full-pathspace fallback: "
            f"{bool(diagnostics.get('used_full_pathspace', False))}"
        )
        selected_profile_facts = [
            dict(fact)
            for fact in diagnostics.get("selected_profile_facts", []) or []
            if isinstance(fact, dict)
        ]
        if selected_profile_facts:
            st.markdown("**Profile facts sent to the Chat LLM**")
            st.dataframe(
                pd.DataFrame([
                    {
                        "fact_id": fact.get("fact_id"),
                        "field": fact.get("domain"),
                        "role": fact.get("role"),
                        "value": fact.get("value"),
                        "fact_content": fact.get("llm_input", ""),
                    }
                    for fact in selected_profile_facts
                ]),
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No profile values were supplied to the Chat LLM.")
        if queries:
            st.markdown("**Retrieval questions**")
            st.dataframe(
                pd.DataFrame([
                    {
                        "query_id": query.get("query_id"),
                        "domains": ", ".join(query.get("domains", []) or []),
                        "question": query.get("question"),
                    }
                    for query in queries
                ]),
                width="stretch",
                hide_index=True,
            )
        else:
            if selected_profile_facts and not diagnostics.get(
                "used_full_pathspace", False
            ):
                st.caption(
                    "The selected profile facts were sufficient for this "
                    "question, so no pathways were supplied to chat."
                )
            elif diagnostics.get("used_full_pathspace", False):
                st.caption(
                    "The decomposition agent returned no targeted evidence, "
                    "so the complete pathspace was supplied to chat."
                )
            else:
                st.caption("No pathway retrieval questions were required.")
        hits = [
            dict(hit)
            for hit in diagnostics.get("hits", []) or []
            if isinstance(hit, dict)
        ]
        retrieved_pathways = [
            dict(pathway)
            for pathway in diagnostics.get("retrieved_pathways", []) or []
            if isinstance(pathway, dict)
        ]
        pathway_by_pid = {
            int(pathway.get("pid")): pathway
            for pathway in retrieved_pathways
            if str(pathway.get("pid", "")).isdigit()
        }
        evidence_rows = []
        for hit in hits:
            try:
                pid = int(hit.get("pid"))
            except (TypeError, ValueError):
                continue
            pathway = pathway_by_pid.get(pid, {})
            evidence_rows.append({
                "pid": pid,
                "query_id": hit.get("query_id"),
                "query": question_by_id.get(
                    str(hit.get("query_id", "")),
                    "",
                ),
                "rank": hit.get("rank"),
                "similarity": round(
                    float(hit.get("similarity", 0.0) or 0.0),
                    6,
                ),
                "pathway_content": pathway.get("llm_input", ""),
            })
        if not hits:
            for pathway in retrieved_pathways:
                evidence_rows.append({
                    "pid": pathway.get("pid"),
                    "query_id": "",
                    "query": "",
                    "rank": "",
                    "similarity": "",
                    "pathway_content": pathway.get("llm_input", ""),
                })
        if evidence_rows:
            st.markdown("**Pathways sent to the Chat LLM**")
            st.dataframe(
                pd.DataFrame(evidence_rows),
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No pathways were supplied to the Chat LLM.")


def _latest_chat_interaction(chat_state):
    """Return the most recent temporary interaction record, if any."""
    interaction_nodes = chat_state.get("interaction_nodes", [])
    if not interaction_nodes:
        return None
    return interaction_nodes[-1]


def _chat_graph_question_widget_key(chat_session_key):
    """Return the Streamlit widget key for one chat's graph selector."""
    return f"chat_graph_question::{chat_session_key}"


def _chat_question_option_ids(interaction_nodes):
    """Return ALL followed by valid interaction ids in newest-first order."""
    option_ids = [CHAT_GRAPH_ALL_OPTION_ID]
    seen_ids = set()
    for interaction in reversed(list(interaction_nodes or [])):
        if not isinstance(interaction, dict):
            continue
        interaction_id = str(interaction.get("interaction_id", "")).strip()
        if not interaction_id or interaction_id in seen_ids:
            continue
        option_ids.append(interaction_id)
        seen_ids.add(interaction_id)
    if len(option_ids) == 1:
        return []
    return option_ids


def _chat_question_label(interaction, max_question_chars=72):
    """Return a compact single-line label for a question dropdown option."""
    interaction = interaction if isinstance(interaction, dict) else {}
    interaction_id = str(interaction.get("interaction_id", "")).strip() or "Question"
    question_text = " ".join(
        str(interaction.get("question_text", "") or "").split()
    )
    if not question_text:
        question_text = "(question unavailable)"
    task_id = str(interaction.get("task_id", "") or "").strip()
    task_title = " ".join(
        str(interaction.get("task_title", "") or "").split()
    )
    if task_id:
        task_prefix = f"{task_id}"
        if task_title:
            task_prefix += f" {task_title}"
        question_text = f"{task_prefix}: {question_text}"
    max_question_chars = max(1, int(max_question_chars))
    if len(question_text) > max_question_chars:
        question_text = question_text[: max_question_chars - 1].rstrip() + "…"
    return f"{interaction_id} — {question_text}"


def _chat_graph_option_label(option_id, interaction_by_id):
    """Return the display label for an ALL or individual-question option."""
    if option_id == CHAT_GRAPH_ALL_OPTION_ID:
        return CHAT_GRAPH_ALL_OPTION_LABEL
    return _chat_question_label(interaction_by_id.get(option_id, {}))


def _resolve_chat_graph_interaction_id(
    chat_state,
    widget_interaction_id=None,
    *,
    selection_locked=False,
):
    """Resolve a valid graph selection, defaulting safely to the total graph."""
    option_ids = _chat_question_option_ids(chat_state.get("interaction_nodes", []))
    chat_state["pending_graph_interaction_id"] = None
    if not option_ids:
        chat_state["selected_interaction_id"] = CHAT_GRAPH_ALL_OPTION_ID
        return None
    widget_id = str(widget_interaction_id or "").strip()
    selected_id = str(chat_state.get("selected_interaction_id") or "").strip()

    if not selection_locked and widget_id in option_ids:
        selected_id = widget_id
    elif selected_id not in option_ids:
        selected_id = CHAT_GRAPH_ALL_OPTION_ID

    resolved_id = selected_id or CHAT_GRAPH_ALL_OPTION_ID
    chat_state["selected_interaction_id"] = resolved_id
    return resolved_id


def _selected_chat_interactions(interaction_nodes, selected_interaction_id):
    """Return every interaction for ALL or one selected interaction."""
    selected_interaction_id = str(selected_interaction_id or "").strip()
    if not selected_interaction_id:
        return []
    if selected_interaction_id == CHAT_GRAPH_ALL_OPTION_ID:
        return [
            interaction
            for interaction in interaction_nodes or []
            if isinstance(interaction, dict)
        ]
    for interaction in interaction_nodes or []:
        if not isinstance(interaction, dict):
            continue
        interaction_id = str(interaction.get("interaction_id", "")).strip()
        if interaction_id == selected_interaction_id:
            return [interaction]
    return []


def _chat_graph_pathway_status(interaction_nodes):
    """Return retrieved and used stable PIDs for selected interactions."""
    retrieved_pathway_ids = set()
    used_pathway_ids = set()
    for interaction in interaction_nodes or []:
        if not isinstance(interaction, dict):
            continue
        used_pathway_ids.update(_interaction_pathway_chain(interaction))
        used_pathway_ids.update(
            int(evidence_id[1:])
            for evidence_id in _interaction_evidence_chain(interaction)
            if evidence_id.startswith("P")
        )
        diagnostics = interaction.get("retrieval_diagnostics", {})
        if not isinstance(diagnostics, dict):
            continue
        for pathway in diagnostics.get("retrieved_pathways", []) or []:
            if not isinstance(pathway, dict):
                continue
            try:
                pid = int(pathway.get("pid"))
            except (TypeError, ValueError):
                continue
            if pid > 0:
                retrieved_pathway_ids.add(pid)

    # Legacy records did not retain expanded retrieval diagnostics. A pathway
    # validated into the answer chain was necessarily available to the model.
    retrieved_pathway_ids.update(used_pathway_ids)
    return retrieved_pathway_ids, used_pathway_ids


def _chat_graph_profile_fact_status(interaction_nodes):
    """Return selected and used V IDs for the visible interactions."""
    selected_fact_ids = set()
    used_fact_ids = set()
    for interaction in interaction_nodes or []:
        if not isinstance(interaction, dict):
            continue
        used_fact_ids.update(
            evidence_id
            for evidence_id in _interaction_evidence_chain(interaction)
            if evidence_id.startswith("V")
        )
        facts = interaction.get("selected_profile_facts", []) or []
        if not facts:
            diagnostics = interaction.get("retrieval_diagnostics", {})
            if isinstance(diagnostics, dict):
                facts = diagnostics.get("selected_profile_facts", []) or []
        for fact in facts:
            if not isinstance(fact, dict):
                continue
            fact_id = str(fact.get("fact_id", "")).strip().upper()
            if re.fullmatch(r"V[1-9][0-9]*", fact_id):
                selected_fact_ids.add(fact_id)
    selected_fact_ids.update(used_fact_ids)
    return selected_fact_ids, used_fact_ids


def _build_variable_projection(items, variable_names):
    """Project pathways using the same connectivity contract as reports."""
    from pre_simulation.pathway_builder.algorithms.variable_graph import build_variable_projection
    return build_variable_projection(items, variable_names)


def _build_batch_centrality_tables(batch_rows):
    """Compute per-agent and aggregate variable centrality tables."""
    agent_rows = []
    for row in batch_rows or []:
        parsed = _parse_batch_row(row)
        items = parsed["pathways"]
        graph = _build_variable_projection(items, parsed["variable_names"])
        degree = nx.degree_centrality(graph)
        betweenness = nx.betweenness_centrality(graph)

        for variable in sorted(graph.nodes):
            agent_rows.append({
                "agent_id": parsed["id"],
                "variable": variable,
                "degree_centrality": float(degree.get(variable, 0.0)),
                "betweenness_centrality": float(betweenness.get(variable, 0.0)),
            })

    agent_df = pd.DataFrame(agent_rows)
    if agent_df.empty:
        return agent_df, pd.DataFrame()

    aggregate_df = (
        agent_df.groupby("variable", as_index=False)
        .agg(
            mean_degree_centrality=("degree_centrality", "mean"),
            mean_betweenness_centrality=("betweenness_centrality", "mean"),
        )
    )
    aggregate_df["degree_rank"] = aggregate_df["mean_degree_centrality"].rank(
        ascending=False, method="min"
    )
    aggregate_df["betweenness_rank"] = aggregate_df["mean_betweenness_centrality"].rank(
        ascending=False, method="min"
    )
    aggregate_df["combined_rank"] = (
        aggregate_df["degree_rank"] + aggregate_df["betweenness_rank"]
    ) / 2.0
    aggregate_df = aggregate_df.sort_values(
        ["combined_rank", "mean_betweenness_centrality", "mean_degree_centrality", "variable"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)
    return agent_df, aggregate_df


def _render_pathway_graph(
    profile,
    items,
    activated_ids=None,
    interaction_nodes=None,
    visible_pathway_ids=None,
    retrieved_pathway_ids=None,
    used_pathway_ids=None,
    selected_profile_fact_ids=None,
    used_profile_fact_ids=None,
    show_complete_used_edges=False,
    graph_cache=None,
    graph_key=None,
    graph_signature=None,
):
    """Render one graph instance for the provided pathway items.

    Durable pathways are rendered as diamond markers connected to their
    member variables. When ``interaction_nodes`` is provided, the temporary
    chat layer adds ordered traversal arrows from each interaction's
    ``pathway_chain``, terminal response-grounding arrows, and the existing
    interaction-context edges.
    """
    cached = graph_cache is not None and "html" in graph_cache and graph_cache.get("signature") == graph_signature
    if not cached:
        net = render_graph(profile)
        if net is None:
            return
        if items or interaction_nodes:
            net = update_graph(
                net,
                items or [],
                activated_ids=activated_ids,
                interaction_nodes=interaction_nodes,
                visible_pathway_ids=visible_pathway_ids,
                retrieved_pathway_ids=retrieved_pathway_ids,
                used_pathway_ids=used_pathway_ids,
                selected_profile_fact_ids=selected_profile_fact_ids,
                used_profile_fact_ids=used_profile_fact_ids,
                show_complete_used_edges=show_complete_used_edges,
            )
    html = graph_cache["html"] if cached else net.generate_html(notebook=False)
    if graph_cache is not None:
        from shared_ui.survey_evidence_graph import render_evidence_graph
        graph_cache.update(signature=graph_signature, html=html)
        render_evidence_graph(html, key=graph_key, signature=graph_signature)
    else:
        components.html(html, height=750, scrolling=False)


def _flatten_pathways_to_profile_string(edges):
    """Render the pathway list as one ``<combo> : <mechanism>`` line per entry.

    Edges (group_size=2) emit a single line. Pathways (group_size>=3) emit one
    line per mechanism entry, repeating the combo so each
    line is independently parseable downstream.
    """
    lines = []
    for item in edges or []:
        kind = item.get("kind")
        if kind == "edge":
            combo = f"{item.get('source_var')}, {item.get('target_var')}"
            mechanism = _pathway_mechanism_text(item)
            lines.append(f"{combo} : {mechanism}")
        elif kind == "pathway":
            combo = ", ".join(item.get("variables", []))
            entries = _pathway_entries(item) or [{"mechanism": ""}]
            for entry in entries:
                mechanism = _pathway_mechanism_text(entry)
                lines.append(f"{combo} : {mechanism}")
    return "\n".join(lines)


def _build_batch_rows_for_profile(profile, edges, variable_names):
    """Return the detailed and normalized batch rows for one profile."""
    var_values_json = json.dumps(
        _profile_var_value_payload(profile, variable_names)
    )
    row = {
        "id": profile.get("id"),
        "element_id": profile.get("element_id", f"agent-{profile.get('id')}"),
        "agent_type": profile.get("agent_type"),
        "vars_and_values": var_values_json,
        "pathways": json.dumps(edges),
    }
    normalized_row = {
        "profile_id": profile.get("id"),
        "element_id": profile.get("element_id", f"agent-{profile.get('id')}"),
        "agent_type": profile.get("agent_type"),
        "profile_var_value": var_values_json,
        "profile": _flatten_pathways_to_profile_string(edges),
    }
    return row, normalized_row


def _jsonable_payload(value):
    """Return a JSON-serializable copy of a nested payload."""
    if isinstance(value, dict):
        return {str(key): _jsonable_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable_payload(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def _dataframe_records(df):
    """Return JSON-friendly records for a dataframe-like value."""
    if df is None or getattr(df, "empty", True):
        return []
    return _jsonable_payload(df.to_dict(orient="records"))


def _build_memory_pathway_bundle_payload(
    rows,
    *,
    source_run_id=None,
    sampler_results_by_depth=None,
    sampler_variable_names=None,
    algo2_results_by_depth=None,
    depth_permission_by_depth=None,
    algo2_settings=None,
    llm_task_descriptors_memory_pathway=None,
    calibration=None,
    calibration_algo2_results_by_depth=None,
    final_flat_full_audit=None,
    pathway_order=None,
):
    """Build the memory-pathway chat and diagnostics JSON bundle."""
    sampler_results_by_depth = sampler_results_by_depth or {}
    algo2_results_by_depth = algo2_results_by_depth or {}
    audit_rows = _build_algo2_audit_rows(
        algo2_results_by_depth,
        algo2_settings or {},
    )
    audit_rows.extend(
        _build_flat_full_audit_rows(
            final_flat_full_audit,
            algo2_settings or {},
        )
    )
    return _jsonable_payload({
        "schema_version": MEMORY_PATHWAY_BUNDLE_SCHEMA_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_run_id": source_run_id,
        "chat_rows": list(rows or []),
        "sampler_variable_names": list(sampler_variable_names or []),
        "sampler_results_by_depth": dict(sampler_results_by_depth),
        "algo2_results_by_depth": dict(algo2_results_by_depth),
        "calibration": dict(calibration or {}),
        "calibration_algo2_results_by_depth": dict(
            calibration_algo2_results_by_depth or {}
        ),
        "final_flat_full_audit": dict(final_flat_full_audit or {}),
        "depth_permission_by_depth": dict(depth_permission_by_depth or {}),
        "algo2_settings": dict(algo2_settings or {}),
        "llm_task_descriptors_memory_pathway": dict(
            llm_task_descriptors_memory_pathway or {}
        ),
        "pathway_order": dict(pathway_order or {}),
        "audit_table_rows": audit_rows,
        "display_summaries": {
            "sampler_survival_rows": _dataframe_records(
                _build_sampler_survival_dataframe(sampler_results_by_depth)
            ),
            "sampler_trace_rows": _dataframe_records(
                _build_sampler_trace_dataframe(sampler_results_by_depth)
            ),
            "algo2_summary_rows": _dataframe_records(
                _build_algo2_summary_dataframe(algo2_results_by_depth)
            ),
        },
    })


def _build_enriched_grounding_manifest(controller, rows):
    """Attach completed pathways without allowing identity/profile drift."""
    if controller.get("suppress_canonical_publish"):
        return None
    source_payload = controller.get("source_grounding_manifest")
    if source_payload is None:
        return None
    source = normalize_agent_grounding_manifest(source_payload)
    if source["producer_stage"] != "profile_builder":
        raise ValueError("Canonical enrichment requires a Profile Builder manifest")
    rows_by_id = {}
    for row in rows or []:
        try:
            profile_id = int(row.get("id"))
        except (TypeError, ValueError) as exc:
            raise ValueError("Pathway output contains an invalid profile id") from exc
        if profile_id in rows_by_id:
            raise ValueError(f"Duplicate pathway output for profile id {profile_id}")
        rows_by_id[profile_id] = row
    source_ids = {agent["source_profile_id"] for agent in source["agents"]}
    if set(rows_by_id) != source_ids:
        missing = sorted(source_ids - set(rows_by_id))
        extra = sorted(set(rows_by_id) - source_ids)
        raise ValueError(
            f"Pathway enrichment population mismatch; missing={missing}, extra={extra}"
        )

    agents = []
    for source_agent in source["agents"]:
        row = rows_by_id[source_agent["source_profile_id"]]
        try:
            profile = json.loads(str(row.get("vars_and_values") or ""))
            pathways = json.loads(str(row.get("pathways") or "[]"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid structured pathway output for {source_agent['element_id']}"
            ) from exc
        if profile != source_agent["profile"]:
            raise ValueError(
                f"Profile changed during pathway enrichment for {source_agent['element_id']}"
            )
        if str(row.get("element_id")) != source_agent["element_id"]:
            raise ValueError(
                f"element_id changed during pathway enrichment for {source_agent['element_id']}"
            )
        if str(row.get("agent_type")) != source_agent["agent_type"]:
            raise ValueError(
                f"agent_type changed during pathway enrichment for {source_agent['element_id']}"
            )
        agents.append(
            {
                **source_agent,
                "pathways": pathways or None,
            }
        )
    return build_agent_grounding_manifest(
        run_id=source["run_id"],
        producer_stage="memory_pathway",
        source_manifest_fingerprint=source["manifest_fingerprint"],
        agents=agents,
    )


_DURABLE_CONTROLLER_EXCLUDED_KEYS = {
    "profiles",
    "raw_items_by_profile_index",
    "items_by_profile_index",
    "retained_records_by_profile_index",
    "algo2_results_by_depth",
    "calibration_algo2_results_by_depth",
    "flat_results_by_profile_index",
    "final_flat_full_audit",
    "rows",
    "normalized_rows",
    "event_log",
    "_algo2_scorer",
    "_algo2_scorer_lock",
    "_durable_builder_batch_results",
    "_durable_builder_batch_results_by_profile",
    "_durable_audit_runtime_cache",
    "_audit_input_manifest_runtime_cache",
    "_audit_qwen_selection_runtime_cache",
    "_legacy_classifier_manifest_runtime_cache",
}


def _durable_controller_enabled(controller):
    return bool(
        isinstance(controller, dict)
        and controller.get("durable_project_id")
        and controller.get("durable_run_id")
    )


def _durable_repository():
    repository = st.session_state.get("memory_pathway_run_repository")
    if isinstance(repository, MemoryPathwayRunRepository):
        return repository
    store = st.session_state.get("memory_pathway_project_store")
    if not isinstance(store, MemoryPathwayProjectStore):
        store = memory_pathway_project_sidebar.get_project_store()
        st.session_state["memory_pathway_project_store"] = store
    repository = MemoryPathwayRunRepository(store)
    st.session_state["memory_pathway_run_repository"] = repository
    return repository


def _durable_cursor_payload(controller):
    keys = (
        "run_phase",
        "group_size",
        "profile_index",
        "generation_cursor",
        "builder_batch_index",
        "pending_reduction_depth",
        "audit_agent_index",
        "audit_pair_cursor",
        "audit_qwen_batch_index",
        "audit_classifier_cursor",
        "audit_classifier_batch_index",
        "audit_global_classifier_batch_index",
        "audit_classifier_set_cursor",
        "classifier_workload_confirmed",
        "classifier_contract_version",
        "saving_stage",
    )
    return {
        key: _jsonable_payload(controller.get(key))
        for key in keys
        if controller.get(key) is not None
    }


def _serialise_durable_controller(controller):
    return _jsonable_payload({
        key: value
        for key, value in dict(controller or {}).items()
        if key not in _DURABLE_CONTROLLER_EXCLUDED_KEYS
    })


def _normalise_restored_depth_maps(controller):
    for key in (
        "selected_groups_by_depth",
        "sampler_results_by_depth",
        "algo2_metrics_by_depth",
        "depth_permission_by_depth",
    ):
        payload = controller.get(key)
        if isinstance(payload, dict):
            controller[key] = {
                int(depth): value
                for depth, value in payload.items()
            }


def _artifact_references_by_type(restored, artifact_type):
    matches = []
    for key, raw_reference in (restored.state.get("artifacts") or {}).items():
        try:
            reference = ArtifactReference.from_dict(dict(raw_reference or {}))
        except (TypeError, ValueError):
            continue
        if reference.artifact_type == artifact_type:
            matches.append((str(key), reference))
    return sorted(matches, key=lambda item: item[0])






def _ensure_infusion_session_state():
    """Ensure the infusion controller state keys exist."""
    st.session_state.setdefault("infusion_active_controller", None)
    st.session_state.setdefault("infusion_run_in_progress", False)
    st.session_state.setdefault("infusion_cancel_requested", False)
    st.session_state.setdefault("infusion_progress_snapshot", None)
    st.session_state.setdefault("infusion_progress_ui_state", {})
    st.session_state.setdefault("infusion_run_error", None)
    st.session_state.setdefault("infusion_run_failure_kind", None)
    st.session_state.setdefault("infusion_input_run_id", None)
    st.session_state.setdefault("infusion_input_manifest", None)
    st.session_state.setdefault("simulation_ready_output_path", None)
    st.session_state.setdefault("memory_pathway_bundle_output_path", None)
    st.session_state.setdefault("last_algo2_audit_table_rows", [])
    st.session_state.setdefault("last_calibration", {})
    st.session_state.setdefault("last_final_flat_full_audit", {})
    st.session_state.setdefault("dense_diagnostics_deferred", False)
    st.session_state.setdefault("last_unparsed_response_count", 0)
    st.session_state.setdefault("pathway_orders", [])
    st.session_state.setdefault("pathway_order_next_number", 1)
    st.session_state.setdefault("pathway_order_editing_id", None)
    st.session_state.setdefault("pathway_order_selected_type", None)
    st.session_state.setdefault("pathway_order_catalog", None)
    st.session_state.setdefault("pathway_order_source_signature", None)
    st.session_state.setdefault("pathway_order_profiles", [])
    st.session_state.setdefault("pathway_order_batch", None)
    st.session_state.setdefault("pathway_order_batch_error", None)
    st.session_state.setdefault("pathway_order_batch_result", None)
    st.session_state.setdefault("pathway_order_batch_result_path", None)


def _clear_infusion_run_state(*, clear_progress=False):
    """Reset the active infusion controller state."""
    st.session_state["infusion_active_controller"] = None
    st.session_state["infusion_run_in_progress"] = False
    st.session_state["infusion_cancel_requested"] = False
    if clear_progress:
        st.session_state["infusion_progress_snapshot"] = None
        st.session_state["infusion_progress_ui_state"] = {}


def _current_infusion_profile(controller):
    """Return the current profile for the active controller."""
    profile_index = int(controller.get("profile_index", 0) or 0)
    profiles = controller.get("profiles", []) or []
    if profile_index < 0 or profile_index >= len(profiles):
        return None
    return profiles[profile_index]


def _generation_profile_indices(controller):
    """Return source-row indices scheduled in the active generation phase."""
    return [
        int(index)
        for index in controller.get("generation_profile_indices", []) or []
    ]


def _reset_generation_cursor(controller, *, depth=None):
    """Queue the first profile in the active generation cohort."""
    indices = _generation_profile_indices(controller)
    controller["generation_cursor"] = 0
    if depth is not None:
        controller["group_size"] = int(depth)
    controller["profile_index"] = indices[0] if indices else 0
    if controller.get("mode") == "single":
        retained_buckets = _ensure_controller_profile_buckets(controller)
        controller["current_items"] = list(
            retained_buckets[0] if retained_buckets else []
        )
    else:
        controller["current_items"] = []


def _advance_generation_cursor(controller, increment=1):
    """Advance within the active cohort and return whether work remains."""
    indices = _generation_profile_indices(controller)
    cursor = int(controller.get("generation_cursor", 0) or 0) + int(increment)
    controller["generation_cursor"] = cursor
    if cursor >= len(indices):
        return False
    controller["profile_index"] = indices[cursor]
    return True


def _append_infusion_log(controller, message, phase, **metadata):
    """Append one user-facing run event to the active controller."""
    event_log = controller.setdefault("event_log", [])
    entry = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "phase": str(phase),
        "message": str(message),
    }
    for key, value in metadata.items():
        if value is not None:
            entry[key] = value
    event_log.append(entry)
    if len(event_log) > 100:
        del event_log[:-100]
    return entry


_INFUSION_PROGRESS_HOST = None
_INFUSION_PROGRESS_LAST_RENDER_AT = 0.0
_INFUSION_PROGRESS_LAST_SEMANTIC_SIGNATURE = None
_INFUSION_PROGRESS_DETAIL_THROTTLE_SECONDS = 0.20


def _has_streamlit_script_context():
    """Return whether the caller may safely use Streamlit rendering APIs."""
    return get_script_run_ctx(suppress_warning=True) is not None


def _set_infusion_progress_snapshot(
    controller,
    status_text,
    phase="Queued",
    error_text="",
    **metadata,
):
    """Publish the current infusion progress snapshot into session state."""
    current_profile = _current_infusion_profile(controller)
    snapshot = {
        "mode": controller.get("mode", "single"),
        "phase": phase,
        "status_text": status_text,
        "error_text": error_text,
        "completed_steps": int(controller.get("completed_steps", 0) or 0),
        "total_steps": int(controller.get("total_steps", 0) or 0),
        "profile_index": int(controller.get("profile_index", 0) or 0),
        "total_profiles": len(controller.get("profiles", []) or []),
        "current_profile_id": current_profile.get("id") if current_profile else None,
        "current_group_size": controller.get("group_size"),
        "var_depth": int(controller.get("var_depth", 2) or 2),
        "event_log": list(controller.get("event_log", []) or [])[-100:],
    }
    snapshot.update({key: value for key, value in metadata.items() if value is not None})
    if snapshot.get("step_label") in ("", None):
        snapshot["step_label"] = phase
    st.session_state["infusion_progress_snapshot"] = snapshot
    _refresh_infusion_progress_host()


def _format_progress_count(value, fallback=""):
    """Return a compact integer-ish string for progress panel values."""
    if value in ("", None):
        return fallback
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value)


def _format_progress_agent_label(snapshot):
    """Return the visible current agent or agent-batch label."""
    explicit_label = snapshot.get("agent_label")
    if explicit_label not in ("", None):
        return str(explicit_label)

    agent_ids = snapshot.get("agent_ids")
    if isinstance(agent_ids, (list, tuple)) and agent_ids:
        clean_ids = ", ".join(str(agent_id) for agent_id in agent_ids)
        total_profiles = int(snapshot.get("total_profiles", 0) or 0)
        start_index = snapshot.get("agent_start_index")
        end_index = snapshot.get("agent_end_index")
        if start_index is not None and end_index is not None and total_profiles:
            return (
                f"agents {int(start_index) + 1}-{int(end_index) + 1} / "
                f"{total_profiles}: {clean_ids}"
            )
        return f"agents: {clean_ids}"

    agent_id = snapshot.get("agent_id", snapshot.get("current_profile_id", ""))
    total_profiles = int(snapshot.get("total_profiles", 0) or 0)
    agent_index = int(
        snapshot.get("agent_index", snapshot.get("profile_index", 0)) or 0
    )
    if agent_id not in ("", None):
        if total_profiles:
            return f"agent {agent_id} ({agent_index + 1} / {total_profiles})"
        return f"agent {agent_id}"

    if total_profiles:
        return f"agent {agent_index + 1} / {total_profiles}"
    return "-"


def _format_progress_depth_label(snapshot):
    current_depth = snapshot.get("depth", snapshot.get("current_group_size", ""))
    depth_text = _format_progress_count(current_depth, fallback="-")
    max_depth = snapshot.get("var_depth")
    if max_depth in ("", None) or depth_text == "-":
        return depth_text
    return (
        f"depth {depth_text} / "
        f"{_format_progress_count(max_depth, fallback='-')}"
    )


def _format_progress_processing_line(snapshot):
    """Return the one-line processing status shown in the progress panel."""
    step_label = str(
        snapshot.get("step_label")
        or (
            "Preparing LLM generation"
            if str(snapshot.get("phase") or "") == "Queued"
            else snapshot.get("phase")
        )
        or "-"
    )
    agent_label = _format_progress_agent_label(snapshot)
    total_rows = snapshot.get("comparison_rows_total")
    processed_rows = snapshot.get("processed_comparison_rows")
    row_unit = str(snapshot.get("comparison_row_unit") or "pair rows")

    if total_rows not in ("", None):
        processed_text = _format_progress_count(processed_rows, fallback="0")
        total_text = _format_progress_count(total_rows, fallback="0")
        if agent_label != "-":
            return (
                f"{step_label}: {agent_label} : "
                f"{processed_text}/{total_text} {row_unit}"
            )
        return f"{step_label}: {processed_text}/{total_text} {row_unit}"

    if agent_label != "-":
        return f"{step_label}: {agent_label}"
    return step_label


_INFUSION_PROGRESS_PHASES = {
    "calibration": {
        "label": "Calibrating pathway depth",
        "description": "Learning the usable pathway depth from calibration agents.",
        "steps": (
            MinorStep("calibration.sampling", "Sample variable groups"),
            MinorStep("calibration.builder", "Generate calibration pathways"),
            MinorStep("calibration.reduction", "Reduce redundant pathways"),
            MinorStep("calibration.depth_gate", "Evaluate the depth gate"),
        ),
    },
    "population": {
        "label": "Generating population pathways",
        "description": "Applying the calibrated depth across the remaining profiles.",
        "steps": (
            MinorStep("population.sampling", "Reuse the calibrated sampling plan"),
            MinorStep("population.builder", "Run concurrent provider waves"),
            MinorStep("population.commit", "Commit generated pathways"),
        ),
    },
    "final_audit": {
        "label": "Running final inclusion audit",
        "description": "Validating retained pathways across every profile.",
        "steps": (
            MinorStep("audit.prepare", "Prepare audit inputs"),
            MinorStep("audit.qwen", "Complete embedding scoring"),
            MinorStep("audit.classifier", "Run classifier adjudication"),
            MinorStep("audit.elimination", "Apply agent-level elimination"),
            MinorStep("audit.aggregate", "Commit aggregate audit"),
        ),
    },
    "saving": {
        "label": "Saving memory-pathway outputs",
        "description": "Publishing durable results and simulation handoff files.",
        "steps": (
            MinorStep("saving.pathways", "Write pathway CSV"),
            MinorStep("saving.simulation", "Write simulation-ready CSV"),
            MinorStep("saving.bundle", "Write memory-pathway bundle"),
            MinorStep("saving.checkpoint", "Commit durable checkpoint"),
        ),
    },
}


def _infusion_progress_major_key(controller, snapshot):
    run_phase = str((controller or {}).get("run_phase") or "").strip()
    snapshot_phase = str((snapshot or {}).get("phase") or "").strip().lower()
    if run_phase.startswith("calibration_"):
        return "calibration"
    if run_phase == "population_generation":
        return "population"
    if run_phase.startswith("flat_full_audit"):
        return "final_audit"
    if run_phase == "saving":
        return "saving"
    if "saving" in snapshot_phase:
        return "saving"
    if any(token in snapshot_phase for token in ("audit", "qwen", "classifier")):
        return "final_audit"
    if "population" in snapshot_phase:
        return "population"
    return "calibration"


def _infusion_progress_active_minor(major_key, controller, snapshot):
    explicit_key = str((snapshot or {}).get("progress_minor_key") or "").strip()
    valid_keys = {
        step.key for step in _INFUSION_PROGRESS_PHASES[major_key]["steps"]
    }
    if explicit_key in valid_keys:
        return explicit_key

    phase = str((snapshot or {}).get("phase") or "").strip().lower()
    step_label = str((snapshot or {}).get("step_label") or "").strip().lower()
    run_phase = str((controller or {}).get("run_phase") or "").strip()
    combined = f"{phase} {step_label}"

    if major_key == "calibration":
        if "depth gate" in combined:
            return "calibration.depth_gate"
        if "algorithm 2" in combined or run_phase == "calibration_depth_reduction":
            return "calibration.reduction"
        if "algorithm 1" in combined:
            return "calibration.sampling"
        return "calibration.builder"

    if major_key == "population":
        if "algorithm 1" in combined:
            return "population.sampling"
        if "committed" in combined:
            return "population.commit"
        return "population.builder"

    if major_key == "final_audit":
        if "aggregate" in run_phase or "aggregate" in combined:
            return "audit.aggregate"
        if "elimination" in run_phase or "elimination" in combined:
            return "audit.elimination"
        if "classifier" in run_phase and "prepare" not in run_phase:
            return "audit.classifier"
        if "classifier adjudication" in combined or "classifier requests" in combined:
            return "audit.classifier"
        if "qwen" in run_phase or "qwen" in combined:
            return "audit.qwen"
        if run_phase == "flat_full_audit_prepare":
            profile_index = int((controller or {}).get("audit_agent_index", 0) or 0)
            total_profiles = len((controller or {}).get("profiles", []) or [])
            if 0 < profile_index < total_profiles:
                return "audit.qwen"
        return "audit.prepare"

    if "checkpoint" in combined or "committed" in combined:
        return "saving.checkpoint"
    if "bundle" in combined:
        return "saving.bundle"
    if "simulation" in combined or "ready" in combined:
        return "saving.simulation"
    return "saving.pathways"


def _infusion_progress_detail(snapshot):
    if not snapshot:
        return ""
    depth_text = _format_progress_depth_label(snapshot)
    processing_text = _format_progress_processing_line(snapshot)
    parts = []
    if depth_text not in ("", "-"):
        parts.append(depth_text)
    if processing_text not in ("", "-"):
        parts.append(processing_text)
    return " · ".join(parts)


def _build_infusion_run_progress_view(
    controller,
    snapshot,
    *,
    run_in_progress,
    run_error,
    failure_kind,
    cancel_requested,
    previous_ui_state,
):
    """Build the spinner view and its serializable cross-rerun UI state."""
    controller = dict(controller or {})
    snapshot = dict(snapshot or {})
    previous_ui_state = dict(previous_ui_state or {})
    snapshot_phase = str(snapshot.get("phase") or "").strip().lower()
    run_phase = str(controller.get("run_phase") or "").strip()
    error_text = str(run_error or snapshot.get("error_text") or "").strip()

    if not controller and not snapshot and not error_text:
        return None, {}

    terminal = pathway_terminal_copy(
        has_error=bool(error_text),
        failure_kind=failure_kind,
        cancelled="cancel" in snapshot_phase,
        complete=run_phase == "complete" or snapshot_phase == "complete",
        status_text=str(snapshot.get("status_text") or ""),
    )

    if terminal is not None:
        view = RunProgressView(
            major_key=terminal.state,
            major_label=terminal.label,
            major_description=terminal.description,
            minor_steps=(),
            active_minor_key=None,
            detail="",
            state=terminal.state,
            transition=(
                "enter"
                if previous_ui_state.get("major_key") != terminal.state
                else "steady"
            ),
        )
        return view, {
            "major_key": terminal.state,
            "cycle_key": terminal.state,
            "active_minor_key": None,
            "completed_minor_keys": [],
            "state": terminal.state,
        }

    major_key = _infusion_progress_major_key(controller, snapshot)
    phase_definition = _INFUSION_PROGRESS_PHASES[major_key]
    steps = tuple(phase_definition["steps"])
    if major_key == "final_audit" and (controller.get("algo2_settings") or {}).get("population_qwen_only", False):
        steps = tuple(step for step in steps if step.key != "audit.classifier")
    active_minor_key = _infusion_progress_active_minor(
        major_key, controller, snapshot
    )
    depth = snapshot.get("depth", snapshot.get("current_group_size"))
    cycle_key = (
        f"{major_key}:{depth}"
        if major_key in {"calibration", "population"} and depth not in (None, "")
        else major_key
    )
    same_cycle = (
        previous_ui_state.get("major_key") == major_key
        and previous_ui_state.get("cycle_key") == cycle_key
    )
    completed = set(
        previous_ui_state.get("completed_minor_keys", []) if same_cycle else []
    )
    step_keys = [step.key for step in steps]
    if active_minor_key in step_keys:
        active_index = step_keys.index(active_minor_key)
        completed.update(step_keys[:active_index])
        previous_active = previous_ui_state.get("active_minor_key")
        if same_cycle and previous_active in step_keys:
            previous_index = step_keys.index(previous_active)
            if previous_index < active_index:
                completed.add(previous_active)
        completed.discard(active_minor_key)

    waiting = run_phase == "flat_full_audit_confirmation"
    safely_stopped = bool(controller) and not run_in_progress and not waiting
    if cancel_requested and run_in_progress:
        waiting = True
    state = "waiting" if waiting or safely_stopped else "running"
    label = str(phase_definition["label"])
    description = str(phase_definition["description"])
    if run_phase == "flat_full_audit_confirmation":
        label = "Final audit awaiting confirmation"
        description = "Review the exact classifier workload before continuing."
        active_minor_key = None
    elif cancel_requested and run_in_progress:
        label = "Stopping after the current provider batch"
        description = "The latest durable checkpoint will remain resumable."
        active_minor_key = None
    elif safely_stopped:
        label = "Memory-pathway run safely stopped"
        description = "Continue from the latest committed checkpoint when ready."
        active_minor_key = None

    view = RunProgressView(
        major_key=major_key,
        major_label=label,
        major_description=description,
        minor_steps=steps,
        active_minor_key=active_minor_key,
        detail=_infusion_progress_detail(snapshot),
        state=state,
        completed_minor_keys=tuple(
            key for key in step_keys if key in completed
        ),
        transition=("steady" if same_cycle else "enter"),
    )
    ui_state = {
        "major_key": major_key,
        "cycle_key": cycle_key,
        "active_minor_key": active_minor_key,
        "completed_minor_keys": list(view.completed_minor_keys),
        "state": state,
    }
    return view, ui_state


def _render_infusion_run_progress(host, view):
    """Render the shared run-progress card in one stable host."""
    render_run_progress(host, view)


def _refresh_infusion_progress_host(*, force=False):
    """Refresh the stable host in Streamlit's script context."""
    global _INFUSION_PROGRESS_LAST_RENDER_AT
    global _INFUSION_PROGRESS_LAST_SEMANTIC_SIGNATURE

    if _INFUSION_PROGRESS_HOST is None:
        return
    if not _has_streamlit_script_context():
        return

    view, ui_state = _build_infusion_run_progress_view(
        st.session_state.get("infusion_active_controller") or {},
        st.session_state.get("infusion_progress_snapshot") or {},
        run_in_progress=bool(st.session_state.get("infusion_run_in_progress")),
        run_error=st.session_state.get("infusion_run_error"),
        failure_kind=st.session_state.get("infusion_run_failure_kind"),
        cancel_requested=bool(st.session_state.get("infusion_cancel_requested")),
        previous_ui_state=st.session_state.get("infusion_progress_ui_state") or {},
    )
    st.session_state["infusion_progress_ui_state"] = ui_state
    if view is None:
        return

    semantic_signature = (
        view.major_key,
        view.active_minor_key,
        view.state,
        view.completed_minor_keys,
    )
    now = time.monotonic()
    same_semantics = semantic_signature == _INFUSION_PROGRESS_LAST_SEMANTIC_SIGNATURE
    if (
        not force
        and same_semantics
        and now - _INFUSION_PROGRESS_LAST_RENDER_AT
        < _INFUSION_PROGRESS_DETAIL_THROTTLE_SECONDS
    ):
        return
    _render_infusion_run_progress(_INFUSION_PROGRESS_HOST, view)
    _INFUSION_PROGRESS_LAST_RENDER_AT = now
    _INFUSION_PROGRESS_LAST_SEMANTIC_SIGNATURE = semantic_signature














@dataclass(frozen=True)
class _Algo2ProfileJob:
    """Immutable input for one profile-local Algorithm 2 evaluation."""

    profile_index: int
    profile_id: object
    raw_items_for_depth: tuple
    lower_records: tuple
    comparison_rows_total: int


class _LockedAlgo2Scorer:
    """Serialize access to the model and caches shared by Algorithm 2 agents."""

    def __init__(self, scorer, lock):
        self._scorer = scorer
        self._lock = lock

    def warm_embeddings(self, texts, *, settings):
        warm_embeddings = getattr(self._scorer, "warm_embeddings", None)
        if not callable(warm_embeddings):
            return None
        with self._lock:
            return warm_embeddings(texts, settings=settings)

    def score_pairs(self, pairs, *, stage, settings):
        with self._lock:
            return self._scorer.score_pairs(
                pairs,
                stage=stage,
                settings=settings,
            )

    def cache_metrics(self):
        cache_metrics = getattr(self._scorer, "cache_metrics", None)
        if not callable(cache_metrics):
            return {}
        with self._lock:
            return dict(cache_metrics() or {})












def _normalise_pathway_builder_llm_descriptor_memory_pathway(
    descriptor,
    *,
    concurrent_requests_default=1,
):
    """Keep task router settings compact and controller-safe."""
    descriptor = dict(descriptor or {})
    try:
        timeout = int(descriptor.get("timeout", 120))
    except (TypeError, ValueError):
        timeout = 120

    request_kwargs = descriptor.get("request_kwargs")
    if not isinstance(request_kwargs, dict):
        request_kwargs = {}

    provider = str(descriptor.get("provider") or "").strip().lower()
    requested_concurrent_requests = _clamp_int(
        descriptor.get("concurrent_requests", concurrent_requests_default),
        1,
        30,
    )
    concurrent_requests = requested_concurrent_requests
    if provider not in ASYNC_PROVIDERS:
        concurrent_requests = 1

    return {
        "provider": descriptor.get("provider"),
        "model": descriptor.get("model"),
        "timeout": timeout,
        "request_kwargs": dict(request_kwargs),
        "concurrent_requests": concurrent_requests,
    }
























def _pathway_order_batch_store():
    store = st.session_state.get("memory_pathway_project_store")
    if not isinstance(store, MemoryPathwayProjectStore):
        store = memory_pathway_project_sidebar.get_project_store()
        st.session_state["memory_pathway_project_store"] = store
    return PathwayOrderBatchStore(store)












def _calibration_bundle_payload(controller):
    settings = dict(controller.get("calibration_settings", {}) or {})
    return {
        "strategy": settings.get("strategy", "deterministic_diverse"),
        "requested_fraction": float(settings.get("fraction", 0.05) or 0.05),
        "minimum_profiles": int(settings.get("minimum_profiles", 1) or 1),
        "maximum_profiles": int(settings.get("maximum_profiles", 100) or 100),
        "population_count": len(controller.get("profiles", []) or []),
        "selected_count": len(
            controller.get("calibration_profile_indices", []) or []
        ),
        "selected_profile_indices": list(
            controller.get("calibration_profile_indices", []) or []
        ),
        "selected_agent_ids": list(controller.get("calibration_agent_ids", []) or []),
        "calibrated_depth": controller.get("calibrated_depth"),
        "stop_reason": str(controller.get("calibration_stop_reason", "") or ""),
        "stop_explanation": calibration_stop_explanation(controller),
    }








































































































def _profile_chat_source_fingerprint(profile, variable_names, pathways):
    return json_fingerprint({
        "profile": profile,
        "variable_names": list(variable_names),
        "pathways": list(pathways),
    })


def _render_profile_chat_transcript(messages):
    if not messages:
        st.caption(
            "Ask a question about this agent. The detached chat worker will "
            "plan it, retrieve evidence, and commit the completed exchange here."
        )
        return
    for turn in messages:
        if not isinstance(turn, dict):
            continue
        if turn.get("ui_only", False):
            with st.chat_message("assistant", avatar="🧠"):
                st.caption(turn.get("content", ""))
            continue
        role = str(turn.get("role") or "assistant")
        with st.chat_message(role):
            if role == "assistant":
                pathway_ids = turn.get("activated_ids") or []
                fact_ids = turn.get("used_profile_fact_ids") or []
                grounding = []
                if fact_ids:
                    grounding.append(
                        f"{len(fact_ids)} profile "
                        f"{'fact' if len(fact_ids) == 1 else 'facts'}"
                    )
                if pathway_ids:
                    grounding.append(
                        f"{len(pathway_ids)} "
                        f"{'pathway' if len(pathway_ids) == 1 else 'pathways'}"
                    )
                if grounding:
                    st.caption(f"Grounded in {' and '.join(grounding)}.")
            st.markdown(_chat_turn_display_markdown(turn))
            if role == "assistant":
                _render_chat_retrieval_diagnostics(
                    turn.get("retrieval_diagnostics")
                )
                for planned_task in turn.get("planned_tasks", []) or []:
                    result = (
                        planned_task.get("result")
                        if isinstance(planned_task, dict)
                        else None
                    )
                    if not isinstance(result, dict):
                        continue
                    _render_chat_retrieval_diagnostics(
                        result.get("retrieval_diagnostics"),
                        label=(
                            f"{planned_task.get('task_id') or 'Task'} — "
                            f"{planned_task.get('title') or 'Untitled'}: "
                            "Decomposition and retrieval"
                        ),
                    )


def _profile_chat_refresh_marker(view):
    state = view.state
    return (
        state.attempt_id,
        state.checkpoint_fingerprint,
        state.status if state.is_terminal else "",
    )


def _render_profile_chat_live_fragment(
    *,
    project_store,
    project_id,
    conversation_id,
    operation_id,
    attempt_id,
    run_is_nonterminal,
):
    @st.fragment(run_every=2.0 if run_is_nonterminal else None)
    def _live_profile_chat():
        active = read_active_profile_chat_attempt(project_store, project_id)
        if active is None:
            return
        active_conversation_id, active_operation_id, active_attempt_id = active
        if (
            active_conversation_id != conversation_id
            or active_operation_id != operation_id
            or active_attempt_id != attempt_id
        ):
            st.rerun(scope="app")
            return
        try:
            view = read_profile_chat_run_view(
                project_store,
                project_id,
                operation_id,
                attempt_id,
            )
            snapshot = load_profile_chat_conversation(
                project_store, project_id, conversation_id
            )
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            st.error(f"Could not read the profile-chat worker: {exc}")
            return

        state = view.state
        st.markdown("#### Chat worker")
        health_color = {
            "alive": "green",
            "unknown": "orange",
            "completed": "green",
            "failed": "red",
            "cancelled": "gray",
        }.get(view.health, "blue")
        render_status_badge(
            PathwayStatus(
                ({"paused": "Paused", "pausing": "Pausing"}.get(view.pause_status)
                 or ("Running" if view.health == "alive" else f"Worker {view.health}")),
                "blue" if view.pause_status else health_color,
                ":material/monitor_heart:",
                view.health_reason.replace("_", " "),
                ready=view.health in {"alive", "completed"},
            )
        )
        if view.heartbeat:
            st.caption(
                "Heartbeat: "
                + str(view.heartbeat.get("heartbeat_at") or "pending")
            )
        plan = snapshot.conversation.get("active_plan")
        if isinstance(plan, dict):
            _render_runtime_plan_status(plan)
        elif not state.is_terminal:
            st.caption(f"Phase: {state.phase.replace('_', ' ')}")
        if view.progress:
            latest = view.progress[-1]
            detail = dict(latest.get("detail") or {})
            task_title = str(
                (state.current_task or {}).get("title")
                or detail.get("title")
                or ""
            )
            progress_text = str(latest.get("event") or state.phase).replace(
                "_", " "
            )
            st.caption(
                f"Current activity: {progress_text}"
                + (f" — {task_title}" if task_title else "")
            )

        if not state.is_terminal:
            if st.button(
                "Cancel plan",
                key=f"profile_chat_cancel:{attempt_id}",
                disabled=view.cancel_submitted,
                width="stretch",
            ):
                try:
                    request_profile_chat_cancel(
                        project_store,
                        project_id,
                        operation_id,
                        attempt_id,
                    )
                    st.rerun(scope="fragment")
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    st.error(f"Could not request cancellation: {exc}")
        elif state.status == "failed":
            error_message = str((state.error or {}).get("message") or "")
            st.error(
                "The chat attempt failed. Committed tasks were preserved."
                + (f" {error_message}" if error_message else "")
            )
            retry_col, cancel_col = st.columns(2)
            with retry_col:
                if st.button(
                    "Retry task",
                    key=f"profile_chat_retry:{attempt_id}",
                    disabled=not state.resumable,
                    width="stretch",
                ):
                    try:
                        retry_profile_chat_turn(
                            project_store,
                            project_id,
                            operation_id,
                            attempt_id,
                        )
                        st.rerun(scope="app")
                    except (OSError, TypeError, ValueError, RuntimeError) as exc:
                        st.error(f"Could not retry the chat attempt: {exc}")
            with cancel_col:
                if st.button(
                    (
                        "Cancel plan"
                        if snapshot.conversation.get("active_plan") is not None
                        else "Dismiss request"
                    ),
                    key=f"profile_chat_finalize_cancel:{attempt_id}",
                    width="stretch",
                ):
                    try:
                        finalize_failed_profile_chat_cancel(
                            project_store,
                            project_id,
                            operation_id,
                            attempt_id,
                        )
                        st.rerun(scope="app")
                    except (OSError, TypeError, ValueError, RuntimeError) as exc:
                        st.error(f"Could not cancel the failed attempt: {exc}")

        marker_key = f"profile_chat_observed_checkpoint:{project_id}"
        marker = _profile_chat_refresh_marker(view)
        if st.session_state.get(marker_key) != marker:
            st.session_state[marker_key] = marker
            st.rerun(scope="app")

    _live_profile_chat()


def _render_profile_chat_composer_fragment(
    *,
    project_store,
    project_id,
    conversation,
    frozen_profile,
    variable_names,
    pathways,
    source_profile_fingerprint,
    memory_enabled,
    disabled,
):
    @st.fragment
    def _profile_chat_composer():
        submission_error_key = (
            f"profile_chat_submission_error:{conversation['conversation_id']}"
        )
        submission_error = st.session_state.pop(submission_error_key, None)
        if submission_error:
            st.error(str(submission_error))
        user_message = st.chat_input(
            "Ask about this agent",
            key=f"profile_chat_input:{conversation['conversation_id']}",
            disabled=disabled,
        )
        if not user_message:
            return
        try:
            request = ProfileChatRunRequest(
                project_id=str(project_id),
                conversation_id=conversation["conversation_id"],
                completed_run_id=conversation["completed_run_id"],
                agent_id=conversation["agent_id"],
                source_profile_fingerprint=source_profile_fingerprint,
                conversation_snapshot=copy.deepcopy(conversation),
                source_conversation_fingerprint=json_fingerprint(conversation),
                frozen_profile=copy.deepcopy(frozen_profile),
                variable_names=list(variable_names),
                pathways=copy.deepcopy(list(pathways)),
                prompt=str(user_message).strip(),
                memory_enabled=bool(memory_enabled),
                planner_descriptor=(
                    _normalise_pathway_builder_llm_descriptor_memory_pathway(
                        planner_llm_descriptor_memory_pathway
                    )
                ),
                decomposition_descriptor=(
                    _normalise_pathway_builder_llm_descriptor_memory_pathway(
                        decomposition_llm_descriptor_memory_pathway
                    )
                ),
                chat_descriptor=(
                    _normalise_pathway_builder_llm_descriptor_memory_pathway(
                        chat_llm_descriptor_memory_pathway
                    )
                ),
                embedding_settings=_profile_chat_embedding_settings(),
            )
            start_profile_chat_turn(project_store, request)
            graph_key = _chat_graph_question_widget_key(
                conversation["conversation_id"]
            )
            st.session_state[graph_key] = CHAT_GRAPH_ALL_OPTION_ID
            st.rerun(scope="app")
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            st.session_state[submission_error_key] = (
                f"Could not start the chat worker: {exc}"
            )
            st.rerun(scope="fragment")

    _profile_chat_composer()


def _render_chat_with_profile(active_project, repository):
    """Render committed profile-chat state and send immutable worker commands."""
    st.subheader("Profile chat")
    if active_project is None:
        render_status_badge(
            PathwayStatus(
                "Unavailable",
                "orange",
                ":material/folder_open:",
                "Open a project to view its completed runs.",
            )
        )
        return
    project_id = str(active_project.project_id)
    st.caption(f"Active project: {active_project.name}")
    try:
        completed_runs = repository.list_completed_chat_runs(project_id)
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        st.error(f"Could not read completed runs for this project: {exc}")
        return
    if not completed_runs:
        render_status_badge(
            PathwayStatus(
                "No results",
                "gray",
                ":material/history:",
                "Complete a Pathway run to create a chatbot history entry.",
            )
        )
        return

    active_attempt = read_active_profile_chat_attempt(
        pre_simulation_project_store, project_id
    )
    initial_view = None
    locked_snapshot = None
    if active_attempt is not None:
        active_conversation_id, active_operation_id, active_attempt_id = (
            active_attempt
        )
        try:
            initial_view = read_profile_chat_run_view(
                pre_simulation_project_store,
                project_id,
                active_operation_id,
                active_attempt_id,
            )
            locked_snapshot = load_profile_chat_conversation(
                pre_simulation_project_store,
                project_id,
                active_conversation_id,
            )
        except (OSError, TypeError, ValueError, RuntimeError):
            initial_view = None
            locked_snapshot = None
    chat_context_locked = bool(
        initial_view is not None
        and (
            not initial_view.state.is_terminal
            or (
                initial_view.state.status == "failed"
                and (
                    initial_view.state.resumable
                    or (
                        locked_snapshot is not None
                        and locked_snapshot.conversation.get("active_plan")
                        is not None
                    )
                )
            )
        )
    )

    summary_by_run_id = {summary.run_id: summary for summary in completed_runs}
    run_ids = list(summary_by_run_id)
    history_selector_key = f"chat_history_selected_run:{project_id}"
    locked_run_id = (
        locked_snapshot.conversation["completed_run_id"]
        if chat_context_locked and locked_snapshot is not None
        else None
    )
    if locked_run_id in run_ids:
        st.session_state[history_selector_key] = locked_run_id
    elif st.session_state.get(history_selector_key) not in run_ids:
        st.session_state[history_selector_key] = run_ids[0]
    selected_run_id = st.selectbox(
        "Completed run",
        options=run_ids,
        key=history_selector_key,
        format_func=lambda run_id: _format_project_run_history_label(
            summary_by_run_id[run_id]
        ),
        disabled=chat_context_locked,
        help=(
            "Choose a completed project-level Pathway run. Chat reads its frozen "
            "profile but never changes its publication artifacts."
        ),
        width="stretch",
    )
    try:
        selected_run = repository.load_completed_run(project_id, selected_run_id)
        profile_summaries = repository.list_completed_chat_profiles(
            project_id, selected_run_id
        )
        agent_ids = [summary.agent_id for summary in profile_summaries]
        summary_by_agent = {summary.agent_id: summary for summary in profile_summaries}
        chat_rows = (
            None
            if selected_run.manifest_backed
            else _normalise_chat_batch_rows(
                list((selected_run.bundle or {}).get("chat_rows", []) or []),
                source_label="completed project run",
            )
        )
    except (OSError, TypeError, ValueError, RuntimeError, KeyError) as exc:
        st.error(f"Could not load the selected run history: {exc}")
        return
    if not agent_ids:
        st.error("The selected completed run has no chat profiles.")
        return

    chat_source_key = f"project:{project_id}:run:{selected_run_id}"
    agent_selector_key = f"chat_selected_agent_id:{chat_source_key}"
    locked_agent_id = (
        locked_snapshot.conversation["agent_id"]
        if chat_context_locked and locked_snapshot is not None
        else None
    )
    if locked_agent_id in agent_ids:
        st.session_state[agent_selector_key] = locked_agent_id
    elif st.session_state.get(agent_selector_key) not in agent_ids:
        st.session_state[agent_selector_key] = agent_ids[0]

    chat_col, graph_col = st.columns([0.6, 0.4], border=True)
    with graph_col:
        selected_agent_id = st.selectbox(
            "Agent profile",
            options=agent_ids,
            key=agent_selector_key,
            format_func=lambda agent_id: summary_by_agent[agent_id].label,
            disabled=chat_context_locked,
            width="stretch",
        )
        try:
            if selected_run.manifest_backed:
                parsed_chat = repository.load_completed_chat_profile(
                    project_id, selected_run_id, selected_agent_id
                )
                chat_profile = parsed_chat["profile"]
                variable_names = parsed_chat["variable_names"]
                pathways = parsed_chat["pathways"]
            else:
                row_by_id = {str(row.get("id")): row for row in chat_rows}
                parsed_chat = _parse_batch_row(row_by_id[str(selected_agent_id)])
                chat_profile = parsed_chat["profile"]
                chat_profile["id"] = str(selected_agent_id)
                variable_names = parsed_chat["variable_names"]
                pathways = parsed_chat["pathways"]
            frozen_profile = project_profile_values(
                chat_profile, variable_names
            )
            source_profile_fingerprint = _profile_chat_source_fingerprint(
                frozen_profile, variable_names, pathways
            )
            active_conversation = (
                get_or_create_active_profile_chat_conversation(
                    pre_simulation_project_store,
                    project_id=project_id,
                    completed_run_id=selected_run_id,
                    agent_id=selected_agent_id,
                    source_profile_fingerprint=source_profile_fingerprint,
                )
            )
            conversation_summaries, conversation_errors = (
                list_profile_chat_conversations(
                    pre_simulation_project_store,
                    project_id=project_id,
                    completed_run_id=selected_run_id,
                    agent_id=selected_agent_id,
                )
            )
        except (OSError, TypeError, ValueError, RuntimeError, KeyError) as exc:
            st.error(f"Could not load durable chat data: {exc}")
            return
        if conversation_errors:
            st.caption(
                "Some saved conversations could not be read: "
                + "; ".join(conversation_errors[:3])
            )
        summary_by_conversation = {
            item["conversation_id"]: item for item in conversation_summaries
        }
        conversation_ids = list(summary_by_conversation)
        conversation_selector_key = (
            f"profile_chat_selected_conversation:{chat_source_key}:"
            f"{selected_agent_id}"
        )
        pending_conversation_selector_key = (
            f"profile_chat_pending_conversation:{chat_source_key}:"
            f"{selected_agent_id}"
        )
        pending_conversation_id = st.session_state.pop(
            pending_conversation_selector_key,
            None,
        )
        locked_conversation_id = (
            locked_snapshot.conversation["conversation_id"]
            if chat_context_locked and locked_snapshot is not None
            else None
        )
        if locked_conversation_id in conversation_ids:
            st.session_state[conversation_selector_key] = locked_conversation_id
        elif pending_conversation_id in conversation_ids:
            st.session_state[conversation_selector_key] = pending_conversation_id
        elif (
            st.session_state.get(conversation_selector_key)
            not in conversation_ids
        ):
            st.session_state[conversation_selector_key] = (
                active_conversation.conversation["conversation_id"]
            )
        selected_conversation_id = st.selectbox(
            "Conversation",
            options=conversation_ids,
            key=conversation_selector_key,
            disabled=chat_context_locked,
            format_func=lambda conversation_id: (
                summary_by_conversation[conversation_id]["label"]
                + " · "
                + str(summary_by_conversation[conversation_id]["updated_at"])
            ),
            width="stretch",
        )
        if (
            selected_conversation_id
            != active_conversation.conversation["conversation_id"]
        ):
            try:
                select_profile_chat_conversation(
                    pre_simulation_project_store,
                    selected_conversation_id,
                    project_id=project_id,
                    completed_run_id=selected_run_id,
                    agent_id=selected_agent_id,
                )
                st.rerun()
            except (OSError, TypeError, ValueError, RuntimeError) as exc:
                st.error(f"Could not select that conversation: {exc}")
                return
        conversation_snapshot = load_profile_chat_conversation(
            pre_simulation_project_store,
            project_id,
            selected_conversation_id,
        )
        conversation = conversation_snapshot.conversation
        interactions = conversation["interaction_nodes"]

        selector_key = _chat_graph_question_widget_key(
            selected_conversation_id
        )
        option_ids = _chat_question_option_ids(interactions)
        if st.session_state.get(selector_key) not in option_ids:
            st.session_state[selector_key] = CHAT_GRAPH_ALL_OPTION_ID
        selected_interaction_id = st.session_state[selector_key]
        if option_ids:
            by_id = {
                str(item.get("interaction_id")): item
                for item in interactions
                if isinstance(item, dict)
            }
            selected_interaction_id = st.selectbox(
                "Evidence shown in graph",
                options=option_ids,
                key=selector_key,
                format_func=lambda interaction_id: _chat_graph_option_label(
                    interaction_id, by_id
                ),
                width="stretch",
            )
        selected_interactions = _selected_chat_interactions(
            interactions, selected_interaction_id
        )
        retrieved_ids, used_ids = _chat_graph_pathway_status(
            selected_interactions
        )
        selected_fact_ids, used_fact_ids = _chat_graph_profile_fact_status(
            selected_interactions
        )
        _render_pathway_graph(
            frozen_profile,
            pathways,
            interaction_nodes=selected_interactions,
            retrieved_pathway_ids=retrieved_ids,
            used_pathway_ids=used_ids,
            selected_profile_fact_ids=selected_fact_ids,
            used_profile_fact_ids=used_fact_ids,
            show_complete_used_edges=(
                selected_interaction_id == CHAT_GRAPH_ALL_OPTION_ID
            ),
        )
        route_df = _build_pathway_route_dataframe(
            pathways, selected_interactions
        )
        st.subheader("Evidence used for this answer")
        if not route_df.empty:
            st.dataframe(route_df, width="stretch", hide_index=True)
        elif selected_interactions:
            st.caption("No pathway route was used for this answer.")
        counts = _chat_activity_counts(
            conversation["messages"],
            {"memory_state": conversation["memory_state"]},
        )
        if counts["retrievals"] > 0:
            summary_col, retrieval_col = st.columns(2)
            summary_col.metric("Memory summaries", counts["summarizations"])
            retrieval_col.metric("Evidence searches", counts["retrievals"])

    with chat_col:
        control_col, new_col = st.columns([0.65, 0.35])
        with control_col:
            memory_key = f"profile_chat_memory:{selected_conversation_id}"
            memory_enabled = st.toggle(
                "Use conversation memory",
                key=memory_key,
                value=st.session_state.get(memory_key, True),
                help=(
                    f"When ON, memory is retained up to about "
                    f"{CHAT_MEMORY_TOKEN_LIMIT:,} tokens and older content is "
                    "summarized by the worker."
                ),
            )
        with new_col:
            if st.button(
                "New conversation",
                key=f"profile_chat_new:{selected_run_id}:{selected_agent_id}",
                disabled=chat_context_locked,
                width="stretch",
            ):
                try:
                    created = create_profile_chat_conversation(
                        pre_simulation_project_store,
                        project_id=project_id,
                        completed_run_id=selected_run_id,
                        agent_id=selected_agent_id,
                        source_profile_fingerprint=source_profile_fingerprint,
                    )
                    st.session_state[pending_conversation_selector_key] = (
                        created.conversation["conversation_id"]
                    )
                    st.rerun()
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    st.error(f"Could not create a new conversation: {exc}")

        # The key gives the container a stable .st-key-profile_chat_history
        # class that PROFILE_CHAT_HISTORY_CSS bounds with a scroll area.
        # autoscroll requires Streamlit 1.56+; skip it on older installs.
        transcript_container_kwargs = (
            {"autoscroll": True}
            if "autoscroll" in inspect.signature(st.container).parameters
            else {}
        )
        with st.container(
            height="stretch", key="profile_chat_history", **transcript_container_kwargs
        ):
            _render_profile_chat_transcript(conversation["messages"])

        if not chat_llm_ready_memory_pathway and not chat_context_locked:
            st.caption(
                "Lock the Planner, Decomposition, embedding, and Chat "
                "configurations to submit a new question."
            )

        current_attempt = read_active_profile_chat_attempt(
            pre_simulation_project_store, project_id
        )
        matching_attempt = (
            current_attempt is not None
            and current_attempt[0] == selected_conversation_id
        )
        if matching_attempt:
            current_conversation_id, operation_id, attempt_id = current_attempt
            view = initial_view
            if (
                view is None
                or view.state.attempt_id != attempt_id
                or view.state.conversation_id != current_conversation_id
            ):
                try:
                    view = read_profile_chat_run_view(
                        pre_simulation_project_store,
                        project_id,
                        operation_id,
                        attempt_id,
                    )
                except (OSError, TypeError, ValueError, RuntimeError):
                    view = None
            if view is not None:
                marker_key = f"profile_chat_observed_checkpoint:{project_id}"
                st.session_state.setdefault(
                    marker_key, _profile_chat_refresh_marker(view)
                )
                _render_profile_chat_live_fragment(
                    project_store=pre_simulation_project_store,
                    project_id=project_id,
                    conversation_id=current_conversation_id,
                    operation_id=operation_id,
                    attempt_id=attempt_id,
                    run_is_nonterminal=not view.state.is_terminal,
                )

        _render_profile_chat_composer_fragment(
            project_store=pre_simulation_project_store,
            project_id=project_id,
            conversation=conversation,
            frozen_profile=frozen_profile,
            variable_names=variable_names,
            pathways=pathways,
            source_profile_fingerprint=source_profile_fingerprint,
            memory_enabled=memory_enabled,
            disabled=(
                chat_context_locked
                or not chat_llm_ready_memory_pathway
                or conversation.get("active_plan") is not None
            ),
        )
def _render_survey_with_profiles(active_project, repository):
    """Retain an in-flight legacy monitor, otherwise show the survey command UI."""
    if active_project is None:
        st.caption("Open a project to run a profile survey.")
        return
    try:
        project_id = str(active_project.project_id)
        legacy = read_active_profile_chat_attempt(pre_simulation_project_store, project_id)
        if legacy:
            view = read_profile_chat_run_view(pre_simulation_project_store, project_id, legacy[1], legacy[2])
            if not view.state.is_terminal:
                _render_chat_with_profile(active_project, repository)
                return
        from pre_simulation.pathway_builder.survey.ui import render_survey
        render_survey(
            project_store=pre_simulation_project_store, project_id=project_id, repository=repository,
            descriptors={"planner": planner_llm_descriptor_memory_pathway,
                         "decomposition": decomposition_llm_descriptor_memory_pathway,
                         "chat": chat_llm_descriptor_memory_pathway},
            embedding_settings=_profile_chat_embedding_settings(), models_ready=chat_llm_ready_memory_pathway,
            parse_batch_row=_parse_batch_row, normalise_rows=_normalise_chat_batch_rows,
            run_label=_format_project_run_history_label, render_graph=_render_pathway_graph,
            route_dataframe=_build_pathway_route_dataframe, pathway_status=_chat_graph_pathway_status,
            fact_status=_chat_graph_profile_fact_status,
        )
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        st.error(f"Could not load profile surveys: {exc}")


def _clear_memory_pathway_project_view():
    """Clear only project-bound results while preserving LLM configuration."""
    _clear_project_bound_session_state()


def _load_completed_project_outputs(restored, repository):
    artifacts = dict(restored.state.get("artifacts") or {})
    manifest_reference = dict(
        artifacts.get(CHAT_PROFILE_MANIFEST_ARTIFACT_KEY) or {}
    )
    bundle_reference = ArtifactReference.from_dict(
        dict(artifacts.get("output.bundle_json") or {})
    )
    csv_reference = ArtifactReference.from_dict(
        dict(artifacts.get("output.pathways_csv") or {})
    )
    paths = repository.store.run_paths(
        restored.checkpoint.project_id,
        restored.checkpoint.run_id,
    )
    bundle_path = paths.run_dir / bundle_reference.path
    csv_path = paths.run_dir / csv_reference.path
    if manifest_reference:
        completed = repository.load_completed_run(
            restored.checkpoint.project_id,
            restored.checkpoint.run_id,
        )
        if not completed.manifest_backed:
            raise ValueError("Completed project chat manifest was not restored.")
        st.session_state["batch_rows"] = []
        st.session_state["dense_diagnostics_deferred"] = True
    else:
        if sha256_path(csv_path) != csv_reference.sha256:
            raise ValueError("Completed project CSV checksum mismatch.")
        bundle = load_json(
            bundle_path,
            expected_sha256=bundle_reference.sha256,
            expected_type=dict,
        )
        rows = _normalise_chat_batch_rows(
            list(bundle.get("chat_rows", []) or []),
            source_label="project bundle",
        )
        _restore_bundle_diagnostics(bundle, rows, str(bundle_path))
        st.session_state["dense_diagnostics_deferred"] = False
    st.session_state["batch_output_path"] = str(csv_path)
    st.session_state["memory_pathway_bundle_output_path"] = str(bundle_path)
    simulation_reference_data = dict(
        artifacts.get("output.simulation_ready_csv") or {}
    )
    if simulation_reference_data:
        simulation_reference = ArtifactReference.from_dict(
            simulation_reference_data
        )
        simulation_path = paths.run_dir / simulation_reference.path
        if sha256_path(simulation_path) != simulation_reference.sha256:
            raise ValueError("Completed simulation-ready CSV checksum mismatch.")
    else:
        simulation_path = paths.simulation_ready_csv_for_read()
    st.session_state["simulation_ready_output_path"] = (
        str(simulation_path) if simulation_path.is_file() else None
    )


def _sync_open_memory_pathway_project(active_project, repository):
    """Hydrate the opened project and convert abandoned running state safely."""
    loaded_id = st.session_state.get("memory_pathway_loaded_project_id")
    project_changed = bool(
        st.session_state.pop(memory_pathway_project_sidebar.PROJECT_CHANGED_KEY, False)
    )
    active_id = active_project.project_id if active_project is not None else None
    if not project_changed and loaded_id == active_id:
        return

    _clear_memory_pathway_project_view()
    for key, default in (
        ("pathway_orders", []),
        ("pathway_order_next_number", 1),
        ("pathway_order_editing_id", None),
        ("pathway_order_selected_type", None),
        ("pathway_order_catalog", None),
        ("pathway_order_source_signature", None),
        ("pathway_order_profiles", []),
        ("pathway_order_batch", None),
        ("pathway_order_batch_error", None),
        ("pathway_order_batch_result", None),
        ("pathway_order_batch_result_path", None),
    ):
        st.session_state[key] = copy.deepcopy(default)
    st.session_state["memory_pathway_loaded_project_id"] = active_id
    if active_project is None:
        return
    try:
        stored_batch = _pathway_order_batch_store().load_active(active_id)
    except (OSError, TypeError, ValueError, RuntimeError):
        stored_batch = None
    if isinstance(stored_batch, dict):
        st.session_state["pathway_order_batch"] = stored_batch
        st.session_state["pathway_orders"] = [
            copy.deepcopy(runtime["order"])
            for runtime in stored_batch.get("orders", [])
        ]
        shared_runtime = stored_batch.get("shared_runtime") or {}
        restored_catalog = shared_runtime.get("catalog")
        if isinstance(restored_catalog, dict):
            st.session_state["pathway_order_catalog"] = copy.deepcopy(
                restored_catalog
            )
            st.session_state["pathway_order_source_signature"] = (
                restored_catalog.get("source_manifest_fingerprint")
            )
        st.session_state["pathway_order_profiles"] = copy.deepcopy(
            shared_runtime.get("source_profiles") or []
        )
    active_attempt_id = read_active_pathway_run_id(
        pre_simulation_project_store, active_id
    )
    if active_attempt_id:
        try:
            headless_state = reconcile_pathway_run(
                pre_simulation_project_store,
                active_id,
                active_attempt_id,
            )
        except (OSError, TypeError, ValueError, RuntimeError):
            headless_state = None
        if headless_state is not None and not headless_state.is_terminal:
            st.session_state["infusion_run_in_progress"] = True
            st.session_state["infusion_active_controller"] = None
            return
    if not active_project.has_checkpoint:
        return
    try:
        restored = repository.restore(
            active_id,
            validate_artifacts=(
                active_project.status != ProjectStatus.COMPLETED
            ),
        )
        runner_id = st.session_state.get(
            memory_pathway_project_sidebar.RUNNER_RUN_ID_KEY
        )
        if (
            not active_attempt_id
            and restored.checkpoint.status == ProjectStatus.RUNNING.value
            and runner_id != restored.checkpoint.run_id
        ):
            restored = repository.interrupt(
                active_id,
                "Streamlit session ended before the legacy run reached a terminal state.",
            )
        if restored.checkpoint.status == ProjectStatus.COMPLETED.value:
            _load_completed_project_outputs(restored, repository)
            st.session_state["infusion_progress_snapshot"] = dict(
                restored.state.get("progress") or {}
            )
            return
        projection = copy.deepcopy(dict(restored.state.get("controller") or {}))
        projection.update(copy.deepcopy(dict(restored.state.get("cursor") or {})))
        projection["profiles"] = copy.deepcopy(
            list((restored.frozen_input or {}).get("profiles") or [])
        )
        st.session_state["infusion_active_controller"] = projection
        st.session_state["infusion_progress_snapshot"] = dict(
            restored.state.get("progress") or {}
        )
        st.session_state["infusion_run_error"] = restored.checkpoint.last_error
        st.session_state["infusion_run_failure_kind"] = (
            "execution" if restored.checkpoint.last_error else None
        )
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        st.session_state["infusion_run_error"] = (
            f"Could not restore the active project checkpoint: {exc}"
        )
        st.session_state["infusion_run_failure_kind"] = "execution"






def _render_classifier_workload_confirmation(controller):
    workload = dict(controller.get("classifier_workload_summary") or {})
    with st.container(border=True):
        st.markdown("**Confirm large LLM review workload**")
        render_status_badge(
            PathwayStatus(
                "Confirmation required",
                "orange",
                ":material/warning:",
                "This run is expected to require more than 100 LLM requests. Review the estimates before continuing.",
            )
        )
        columns = st.columns(4)
        columns[0].metric(
            "Pathway records", int(workload.get("record_count", 0) or 0)
        )
        columns[1].metric(
            "Potential comparisons",
            int(workload.get("structural_pair_count", 0) or 0),
        )
        columns[2].metric(
            "Comparisons requiring LLM review",
            int(workload.get("threshold_candidate_count", 0) or 0),
        )
        columns[3].metric(
            "LLM request batches",
            int(workload.get("classifier_set_count", 0) or 0),
        )
        columns = st.columns(4)
        columns[0].metric(
            "Estimated LLM requests",
            int(workload.get("projected_classifier_requests", 0) or 0),
        )
        columns[1].metric(
            "Estimated request rounds",
            int(workload.get("projected_concurrent_waves", 0) or 0),
        )
        columns[2].metric(
            "Largest batch",
            int(workload.get("classifier_set_max_items", 0) or 0),
        )
        columns[3].metric(
            "Average batch",
            f"{float(workload.get('classifier_set_mean_items', 0.0) or 0.0):.2f}",
        )


def _read_pathway_chart_projection(repository, project_id):
    """Read chart inputs from committed domain state without hydrating a controller."""
    restored = repository.restore(project_id)
    projection = copy.deepcopy(dict(restored.state.get("controller") or {}))
    projection.update(copy.deepcopy(dict(restored.state.get("cursor") or {})))
    projection["profiles"] = copy.deepcopy(
        list((restored.frozen_input or {}).get("profiles") or [])
    )
    projection["task"] = str(
        (restored.frozen_input or {}).get("task", projection.get("task", ""))
        or ""
    )
    projection["algo2_results_by_depth"] = {}
    projection["calibration_algo2_results_by_depth"] = {}
    for _key, reference in _artifact_references_by_type(
        restored, "depth_reduction"
    ):
        payload = dict(
            repository.load_artifact_data(
                project_id,
                restored.checkpoint.run_id,
                reference,
                expected_type="depth_reduction",
            )
            or {}
        )
        depth = int(payload.get("depth", 0) or 0)
        algo2_payload = dict(payload.get("algo2_payload") or {})
        if depth and algo2_payload:
            projection["algo2_results_by_depth"][depth] = algo2_payload
            projection["calibration_algo2_results_by_depth"][depth] = (
                algo2_payload
            )
    aggregate_references = _artifact_references_by_type(
        restored, "audit_aggregate"
    )
    if aggregate_references:
        _key, reference = aggregate_references[-1]
        projection["final_flat_full_audit"] = dict(
            repository.load_artifact_data(
                project_id,
                restored.checkpoint.run_id,
                reference,
                expected_type="audit_aggregate",
            )
            or {}
        )
    return projection


def _pathway_request_slot_view(slot):
    """Adapt one reusable provider slot to the shared compact progress card."""
    metadata = dict(slot.get("metadata") or {})
    role = str(metadata.get("role") or "Subagent")
    status = str(slot.get("status") or "idle")
    details = []
    if metadata.get("depth") not in (None, ""):
        details.append(f"Depth {metadata['depth']}")
    profiles = list(metadata.get("profiles") or [])
    if profiles:
        details.append("Profiles " + ", ".join(map(str, profiles)))
    if metadata.get("batch") not in (None, ""):
        details.append(f"Batch {metadata['batch']}")
    if status == "idle":
        label = f"Subagent slot {int(slot.get('slot', 0)) + 1}"
        description = "Waiting for model work."
        state = "waiting"
        active_minor = None
        completed = ()
    else:
        label = role
        description = " · ".join(details) or "Processing a model request."
        state = {
            "running": "running",
            "failed": "error",
            "cancelled": "cancelled",
        }.get(status, "success")
        active_minor = "request.respond" if state == "running" else None
        completed = ("request.respond",) if state == "success" else ()
    return replace(
        RunProgressView(
            major_key=f"request-slot-{slot.get('slot', 0)}",
            major_label=label,
            major_description=description,
            minor_steps=(MinorStep("request.respond", "Generate response"),),
            active_minor_key=active_minor,
            completed_minor_keys=completed,
            detail="",
            state=state,
        ),
        compact_header=True,
    )


_PATHWAY_PREVIEW_SETTLE_SECONDS = 1.0


def _render_pathway_request_cards(
    project_store,
    active_project,
    attempt_id,
    *,
    run_state=None,
):
    """Render fixed reusable concurrency slots from disposable worker previews."""
    if active_project is None or not attempt_id:
        st.caption("Subagent logs will appear when a Pathway run starts.")
        return
    cache_key = f"pathway_preview_cache:{active_project.project_id}:{attempt_id}"
    for stale_key in list(st.session_state):
        if stale_key.startswith("pathway_preview_cache:") and stale_key != cache_key:
            del st.session_state[stale_key]
    cache = st.session_state.get(cache_key)
    if cache is None:
        cache = {"revisions": {}, "entries": {}}
        st.session_state[cache_key] = cache
    read = read_pathway_request_previews(
        project_store,
        active_project.project_id,
        attempt_id,
        known_revisions=cache["revisions"],
    )
    index_slots = (read.get("index") or {}).get("slots") or []
    terminal = run_state is not None and run_state.is_terminal
    slots = []
    for original_slot in index_slots:
        slot = dict(original_slot)
        slot_index = int(slot.get("slot", 0) or 0)
        body = (read.get("bodies") or {}).get(slot_index)
        if body is not None:
            cache["entries"][slot_index] = list(body.get("entries") or [])
            cache["revisions"][slot_index] = max(
                int(slot.get("revision", 0) or 0),
                int(body.get("revision", 0) or 0),
            )
        else:
            cache["revisions"].setdefault(
                slot_index, int(slot.get("revision", 0) or 0)
            )
        if slot.get("status") == "running" and terminal:
            slot["status"] = {
                "failed": "failed",
                "cancelled": "cancelled",
            }.get(run_state.status, "completed")
        progress_view = _pathway_request_slot_view(slot)
        slots.append({
            "key": f"{attempt_id}:request-slot:{slot_index}",
            "progress_signature": json.dumps({
                "status": slot.get("status"),
                "metadata": slot.get("metadata") or {},
            }, sort_keys=True),
            "progress_html": run_progress_view_html(progress_view),
            "preview": {
                "attempt_id": attempt_id,
                "revision": cache["revisions"].get(slot_index, 0),
                "retry_generation": 0,
                "live": slot.get("status") == "running",
                "unavailable": bool(read.get("unavailable")),
                "dropped_updates": int(slot.get("dropped_updates", 0) or 0),
                "entries": list(cache["entries"].get(slot_index) or []),
                "preview_notice": "Live model output is a preview of the current run.",
                "aria_label": f"Pathway subagent slot {slot_index + 1}",
            },
        })
    if not slots:
        message = (
            "Subagent previews are unavailable for this run."
            if read.get("unavailable")
            else "Waiting for the Pathway worker to create subagent slots."
        )
        st.caption(message)
        return
    with st.container(height=520, key=f"pathway_subagent_cards_{attempt_id}"):
        render_survey_progress_grid(
            key=f"pathway_subagent_grid:{attempt_id}",
            slots=slots,
        )


def render_pathway_live_run_fragment(
    *,
    project_store,
    active_project,
    repository,
    left_column,
    right_column,
    attempt_id,
    initial_state,
    initial_pause,
):
    """Give each timed fragment sole ownership of its Streamlit elements."""
    run_is_nonterminal = bool(
        initial_state is not None and (not initial_state.is_terminal
                                       or initial_pause in {"pausing", "unverified"})
    )

    def live_projection():
        view = None
        projection = {}
        if active_project is not None and attempt_id:
            cache = st.session_state.setdefault(
                "pathway_live_progress_cache", {}
            )
            cached_attempt = cache.get(attempt_id, {})
            after_sequence = int(cached_attempt.get("sequence", 0) or 0)
            try:
                stamp = time.monotonic()
                if (
                    not hasattr(cached_attempt.get("view"), "pause_status")
                    or stamp - float(cached_attempt.get("read_at", 0.0)) >= 2.0
                ):
                    view = read_pathway_run_view(
                        project_store,
                        active_project.project_id,
                        attempt_id,
                        after_sequence=after_sequence,
                    )
                    cached_rows = list(cached_attempt.get("rows") or [])
                    cached_rows.extend(view.progress)
                    try:
                        projection = _read_pathway_chart_projection(
                            repository, active_project.project_id
                        )
                    except (OSError, TypeError, ValueError, RuntimeError):
                        projection = dict(cached_attempt.get("projection") or {})
                    cache.clear()
                    cache[attempt_id] = {
                        "sequence": view.state.committed_sequence,
                        "rows": cached_rows[-300:],
                        "view": view,
                        "projection": projection,
                        "read_at": stamp,
                    }
                else:
                    view = cached_attempt.get("view")
                    projection = dict(cached_attempt.get("projection") or {})
            except (OSError, TypeError, ValueError, RuntimeError) as exc:
                st.error(f"Could not read the Pathway worker: {exc}")

        key_suffix = (
            f"{attempt_id}:{view.state.active_order_id or 'batch'}"
            if view is not None
            else "history"
        )
        return view, projection, key_suffix

    preview_active_key = f"pathway_preview_active_seen:{attempt_id}"
    preview_stamp_key = f"pathway_preview_terminal_stamp:{attempt_id}"
    preview_settled_key = f"pathway_preview_settled:{attempt_id}"
    for stale_key in list(st.session_state):
        if stale_key.startswith((
            "pathway_preview_active_seen:",
            "pathway_preview_terminal_stamp:",
            "pathway_preview_settled:",
        )) and not stale_key.endswith(f":{attempt_id}"):
            del st.session_state[stale_key]
    if initial_state is not None and not initial_state.is_terminal:
        st.session_state[preview_active_key] = True
    elif (
        st.session_state.get(preview_active_key)
        and initial_state is not None
        and initial_state.is_terminal
        and st.session_state.get(preview_stamp_key) is None
    ):
        st.session_state[preview_stamp_key] = time.monotonic()
    preview_settling = (
        st.session_state.get(preview_stamp_key) is not None
        and not st.session_state.get(preview_settled_key)
        and (
            time.monotonic()
            - float(st.session_state[preview_stamp_key])
            < _PATHWAY_PREVIEW_SETTLE_SECONDS
        )
    )

    @st.fragment(run_every=2.0 if run_is_nonterminal else None)
    def sampler_results():
        _, projection, key_suffix = live_projection()
        _render_algo_1_sampler_results(projection, key_suffix=key_suffix)

    @st.fragment(run_every=2.0 if run_is_nonterminal else None)
    def redundancy_results():
        _, projection, _ = live_projection()
        _render_algo_2_redundancy_results(projection)

    @st.fragment(run_every=0.5 if (run_is_nonterminal or preview_settling) else None)
    def _subagents_preview():
        _render_pathway_request_cards(
            project_store,
            active_project,
            attempt_id,
            run_state=initial_state,
        )
        stamp = st.session_state.get(preview_stamp_key)
        if (
            stamp is not None
            and not run_is_nonterminal
            and not st.session_state.get(preview_settled_key)
            and (
                time.monotonic() - float(stamp)
                >= _PATHWAY_PREVIEW_SETTLE_SECONDS
            )
        ):
            # One final settling read has landed; retire the fast
            # cadence by letting the app redefine the fragments.
            st.session_state[preview_settled_key] = True
            st.rerun()

    @st.fragment(run_every=2.0 if run_is_nonterminal else None)
    def _live_pathway_run():
        view, projection, key_suffix = live_projection()
        if view is None:
            return
        state = view.state
        st.markdown("### Live Pathway run")
        health_color = {
            "alive": "green",
            "starting": "blue",
            "unknown": "orange",
            "completed": "green",
            "failed": "red",
            "cancelled": "gray",
        }.get(view.health, "gray")
        render_status_badge(
            PathwayStatus(
                ({"paused": "Paused", "pausing": "Pausing"}.get(view.pause_status)
                 or ("Running" if view.health == "alive" else f"Worker {view.health}")),
                "blue" if view.pause_status else health_color,
                ":material/monitor_heart:",
                view.health_reason.replace("_", " "),
                ready=view.health in {"alive", "completed"},
            )
        )
        progress_controller = dict(projection)
        progress_controller.setdefault("run_phase", state.phase)
        snapshot = dict(state.latest_snapshot or {})
        error_message = str((state.error or {}).get("message") or "")
        progress_state_key = (
            f"pathway_progress_ui:{attempt_id}:"
            f"{state.active_order_id or 'batch'}"
        )
        progress_view, progress_ui_state = _build_infusion_run_progress_view(
            progress_controller,
            snapshot,
            run_in_progress=not state.is_terminal,
            run_error=error_message,
            failure_kind=(
                "publication"
                if (state.error or {}).get("type") == "publication_failure"
                else "execution"
            ),
            cancel_requested=state.cancellation_requested,
            previous_ui_state=st.session_state.get(progress_state_key, {}),
        )
        pause_labels = {
            "pausing": ("Pausing", "The worker finishes its current step and saves its checkpoint. This may take several minutes."),
            "paused": ("Paused", "Resume from the last saved checkpoint."),
            "retry": ("Pause delivery unconfirmed", "Retry Pause to deliver the request to the verified worker."),
            "unverified": ("Verifying pause", "Checking worker identity, exit record and execution lock."),
            "unrecoverable": ("Checkpoint unavailable", "The saved work could not be verified for Resume."),
        }
        if view.pause_status in pause_labels:
            label, description = pause_labels[view.pause_status]
            progress_view = RunProgressView(
                major_key=view.pause_status, major_label=label, major_description=description,
                minor_steps=(), active_minor_key=None, detail="", state="waiting",
            )
        if state.status == "cancelled":
            progress_view = RunProgressView(
                major_key="cancelled",
                major_label="Pathway run cancelled",
                major_description=(
                    "The previous fixed publication remains active."
                ),
                minor_steps=(),
                active_minor_key=None,
                detail="",
                state="cancelled",
            )
            progress_ui_state = {
                "major_key": "cancelled",
                "cycle_key": "cancelled",
                "active_minor_key": None,
                "completed_minor_keys": [],
                "state": "cancelled",
            }
        st.session_state[progress_state_key] = progress_ui_state
        render_run_progress(st.empty(), progress_view)
        st.metric(
            "Responses needing review",
            int(snapshot.get("unparsed_response_count", 0) or 0),
        )
        if state.order_summaries:
            st.markdown("### Pathway generation progress")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Order": item.get("order_id"),
                            "Agent type": item.get("agent_type"),
                            "Requested": item.get("requested_count", 0),
                            "Produced": item.get("produced_count", 0),
                            "Status": item.get("status"),
                            "Error": (
                                (item.get("error") or {}).get("message", "")
                            ),
                        }
                        for item in state.order_summaries
                    ]
                ),
                hide_index=True,
                width="stretch",
                key=f"pathway_order_status:{key_suffix}",
            )
        pending = dict(state.pending_confirmation or {})
        if pending:
            activation = pending.get("kind") == "publication_activation"
            if activation:
                st.caption("The staged batch is ready to replace the current publication.")
            else:
                _render_classifier_workload_confirmation(
                    {"classifier_workload_summary": pending.get("workload") or {}}
                )
            if st.button(
                "Activate publication" if activation else "Confirm classifier workload",
                width="stretch", type="primary", key=f"confirm_pathway:{key_suffix}",
                disabled=bool(view.pause_status or view.confirmation_submitted or view.cancel_submitted),
            ):
                try:
                    args = (project_store, active_project.project_id, attempt_id,
                            str(pending["confirmation_id"]), int(pending["expected_revision"]))
                    if activation:
                        confirm_pathway_publication_activation(*args)
                    else:
                        confirm_pathway_classifier_workload(*args)
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    st.error(str(exc))
                else:
                    st.rerun(scope="fragment")
        if not state.is_terminal:
            if st.button(
                "Retry Pause" if view.pause_status == "retry" else "Pause",
                width="stretch", key=f"pause_pathway:{key_suffix}",
                disabled=(view.pause_status not in {None, "retry"} or view.cancel_submitted
                          or view.confirmation_submitted or view.health != "alive"
                          or state.status not in {"running", "waiting"} or state.phase == "initializing"),
            ):
                try:
                    request_pathway_pause(project_store, active_project.project_id, attempt_id)
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    st.error(str(exc))
                else:
                    st.session_state["pathway_live_progress_cache"][attempt_id]["read_at"] = 0
                    st.rerun()
            if st.button(
                "Cancel Batch",
                width="stretch",
                key=f"cancel_pathway:{key_suffix}",
                disabled=bool(view.pause_status or view.cancel_submitted or view.confirmation_submitted),
            ):
                try:
                    request_pathway_cancel(
                        project_store,
                        active_project.project_id,
                        attempt_id,
                    )
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    st.error(str(exc))
                else:
                    st.rerun(scope="fragment")
        if state.error and view.pause_status not in {"paused", "pausing"}:
            st.error(error_message)

        if state.is_terminal:
            terminal_key = (state.attempt_id, state.revision, view.pause_status)
            if st.session_state.get("pathway_terminal_rerun_key") != terminal_key:
                st.session_state["pathway_terminal_rerun_key"] = terminal_key
                st.session_state["memory_pathway_loaded_project_id"] = None
                st.rerun()

    with left_column:
        sampler_tab, redundancy_tab, subagents_tab = st.tabs([
            "Variable-group sampling", "Similarity and inclusion review", "Subagents",
        ])
    with sampler_tab:
        sampler_results()
    with redundancy_tab:
        redundancy_results()
    with subagents_tab:
        _subagents_preview()
    with right_column:
        _live_pathway_run()


_ensure_infusion_session_state()
_sync_open_memory_pathway_project(
    active_memory_pathway_project,
    memory_pathway_run_repository,
)
batch_rows = st.session_state.get("batch_rows", [])
if batch_rows and (
    "batch_aggregate_centrality_df" not in st.session_state
    or "batch_agent_centrality_df" not in st.session_state
):
    agent_centrality_df, aggregate_centrality_df = _build_batch_centrality_tables(batch_rows)
    st.session_state["batch_agent_centrality_df"] = agent_centrality_df
    st.session_state["batch_aggregate_centrality_df"] = aggregate_centrality_df

active_pathway_attempt_id = (
    read_active_pathway_run_id(
        pre_simulation_project_store,
        active_memory_pathway_project.project_id,
    )
    if active_memory_pathway_project is not None
    else None
)
active_pathway_attempt_state = None
active_pathway_pause = None
if active_pathway_attempt_id and active_memory_pathway_project is not None:
    try:
        active_pathway_attempt_state = reconcile_pathway_run(
            pre_simulation_project_store,
            active_memory_pathway_project.project_id,
            active_pathway_attempt_id,
        )
        active_pathway_pause = read_pathway_pause_status(
            pre_simulation_project_store, active_pathway_attempt_state
        )
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        st.session_state["infusion_run_error"] = str(exc)

render_pathway_live_run_fragment(
    project_store=pre_simulation_project_store,
    active_project=active_memory_pathway_project,
    repository=memory_pathway_run_repository,
    left_column=col1,
    right_column=col2,
    attempt_id=active_pathway_attempt_id,
    initial_state=active_pathway_attempt_state,
    initial_pause=active_pathway_pause,
)

with col2:

    infusion_run_in_progress = bool(
        active_pathway_attempt_state is not None
        and (not active_pathway_attempt_state.is_terminal
             or active_pathway_pause in {"pausing", "unverified"})
    )
    pathway_order_batch = st.session_state.get("pathway_order_batch")
    pathway_order_batch_active = bool(
        infusion_run_in_progress
        or (
            isinstance(pathway_order_batch, dict)
            and pathway_order_batch.get("status") in {"planned", "running"}
            and active_pathway_attempt_state is None
        )
    )
    controls_locked = (
        not pathway_run_llm_ready_memory_pathway
    ) or infusion_run_in_progress or pathway_order_batch_active

    task_value = render_task_design(task_disabled=controls_locked)

    st.markdown("### Pathway configuration")
    selected_entry = _selected_pathway_catalog_entry()
    if selected_entry is None:
        render_status_badge(
            PathwayStatus(
                "Required",
                "orange",
                ":material/upload_file:",
                "Upload a typed Profile Builder population to configure orders.",
            )
        )
    else:
        editing_id = st.session_state.get("pathway_order_editing_id")
        if editing_id:
            render_status_badge(
                PathwayStatus(
                    "Editing",
                    "blue",
                    ":material/edit:",
                    f"Saved Pathway configuration {editing_id}.",
                    ready=True,
                )
            )

    current_requirements = {
        "focus_lens": task_value or infusion_agent_prompt()["task"],
        "sample_budget": int(sample_budget),
        "max_depth_ceiling": int(max_depth_ceiling),
        "calibration_fraction": float(calibration_percentage) / 100.0,
        "pathway_combination_batch_size": int(
            pathway_combination_batch_size
        ),
        "algo2_settings": {
            key: value
            for key, value in _algo2_settings_to_payload(
                algo2_settings
            ).items()
            if key not in _PATHWAY_ORDER_SHARED_ALGO2_KEYS
        },
    }
    composer_buttons = st.columns(2)
    save_label = (
        "Update selected configuration"
        if st.session_state.get("pathway_order_editing_id")
        else "Save new configuration"
    )
    with composer_buttons[0]:
        if st.button(
            save_label,
            width="stretch",
            disabled=controls_locked or selected_entry is None,
        ):
            try:
                _save_pathway_order(current_requirements)
            except (PathwayOrderError, TypeError, ValueError) as exc:
                st.session_state["pathway_order_batch_error"] = str(exc)
            else:
                st.session_state["pathway_order_batch_error"] = None
                st.rerun()
    with composer_buttons[1]:
        st.button(
            "Clear configuration",
            width="stretch",
            disabled=controls_locked,
            on_click=_clear_pathway_order_composer,
        )

    order_error = st.session_state.get("pathway_order_batch_error")
    if order_error:
        st.error(str(order_error))

    orders = list(st.session_state.get("pathway_orders", []))
    st.markdown("### Saved pathway configurations")
    if orders:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Position": position,
                        "Configuration": order["order_id"],
                        "Agent type": order["agent_type"],
                        "Agents": order["agent_count"],
                        "Status": "Ready",
                    }
                    for position, order in enumerate(orders, start=1)
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        for position, order in enumerate(orders):
            action_columns = st.columns([2, 1, 1, 1, 1])
            with action_columns[0]:
                st.markdown(
                    f"**{order['order_id']} · {order['agent_type']}**"
                )
            with action_columns[1]:
                st.button(
                    "Edit",
                    key=f"edit_pathway_order_{order['order_id']}",
                    disabled=controls_locked,
                    on_click=_hydrate_pathway_order,
                    args=(order["order_id"],),
                )
            with action_columns[2]:
                st.button(
                    "↑",
                    key=f"move_up_pathway_order_{order['order_id']}",
                    disabled=controls_locked or position == 0,
                    on_click=_move_pathway_order,
                    args=(order["order_id"], -1),
                )
            with action_columns[3]:
                st.button(
                    "↓",
                    key=f"move_down_pathway_order_{order['order_id']}",
                    disabled=controls_locked or position == len(orders) - 1,
                    on_click=_move_pathway_order,
                    args=(order["order_id"], 1),
                )
            with action_columns[4]:
                st.button(
                    "Delete",
                    key=f"delete_pathway_order_{order['order_id']}",
                    disabled=controls_locked,
                    on_click=_delete_pathway_order,
                    args=(order["order_id"],),
                )
    else:
        render_status_badge(
            PathwayStatus(
                "Missing",
                "orange",
                ":material/list_alt:",
                "Save one pathway configuration for every detected agent type.",
            )
        )

    coverage_ready = False
    catalog = st.session_state.get("pathway_order_catalog") or {}
    if orders and catalog:
        try:
            validate_complete_order_coverage(orders, catalog)
        except PathwayOrderError as exc:
            st.caption(str(exc))
        else:
            coverage_ready = True

    st.session_state.pop("run_notice", None)
    confirmation_pending = bool(
        active_pathway_attempt_state is not None
        and active_pathway_attempt_state.status == "waiting"
    )
    run_readiness = pathway_run_readiness_status(
        project_ready=active_memory_pathway_project is not None,
        generation_model_ready=pathway_builder_llm_ready_memory_pathway,
        embedding_ready=shared_embedding_ready_memory_pathway,
        similarity_model_ready=algo2_llm_descriptor_memory_pathway is not None,
        population_ready=upload_file is not None,
        canonical_manifest_ready=pathway_order_manifest_preview is not None,
        coverage_ready=coverage_ready,
        thresholds_valid=algo2_threshold_error is None,
    )
    if not infusion_run_in_progress and not confirmation_pending:
        render_status_badge(run_readiness)

    can_continue = bool(
        active_pathway_attempt_state is not None
        and active_pathway_attempt_state.status == "failed"
        and (active_pathway_pause == "paused" or
             (active_pathway_pause is None and active_pathway_attempt_state.resumable))
    )
    pending_resume_override = None
    if can_continue:
        try:
            pending_resume_override = read_pathway_resume_override(
                pre_simulation_project_store,
                active_memory_pathway_project.project_id,
                active_pathway_attempt_id,
            )
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            st.session_state["infusion_run_error"] = str(exc)
    if pending_resume_override is not None:
        resume_max_tokens = int(
            pending_resume_override["llm_task_request_kwargs"]
            ["redundancy_adjudicator"]["max_tokens"]
        )
        st.caption(
            "Pending resume override: "
            f"{resume_max_tokens:,} maximum response tokens."
        )

    if not infusion_run_in_progress and not confirmation_pending and st.button(
        "Run All Pathway Orders",
        width="stretch",
        disabled=(
            not pathway_run_llm_ready_memory_pathway
            or active_memory_pathway_project is None
            or algo2_threshold_error is not None
            or not coverage_ready
            or pathway_order_manifest_preview is None
        ),
    ):
        profiles, _ = ingest_file(upload_file)
        if not profiles:
            st.error("Upload a profile file first.")
        else:
            try:
                source_manifest = st.session_state.get(
                    "infusion_input_manifest"
                )
                if not isinstance(source_manifest, dict):
                    raise PathwayOrderError(
                        "A canonical Profile Builder manifest is required"
                    )
                start_pathway_run(
                    pre_simulation_project_store,
                    active_memory_pathway_project.project_id,
                    PathwayRunRequest(
                        orders=copy.deepcopy(orders),
                        catalog=copy.deepcopy(catalog),
                        source_run_id=st.session_state.get(
                            "infusion_input_run_id"
                        ),
                        source_profiles=copy.deepcopy(profiles),
                        source_manifest=copy.deepcopy(source_manifest),
                        pathway_builder_llm_descriptor=copy.deepcopy(
                            pathway_builder_llm_descriptor_memory_pathway
                        ),
                        algo2_llm_descriptor=copy.deepcopy(
                            algo2_llm_descriptor_memory_pathway
                        ),
                        llm_task_descriptors=copy.deepcopy(
                            llm_task_descriptors_memory_pathway
                        ),
                        shared_algo2_settings=_algo2_settings_to_payload(
                            algo2_settings
                        ),
                    ),
                )
            except (PathwayOrderError, TypeError, ValueError, RuntimeError) as exc:
                st.session_state["pathway_order_batch_error"] = str(exc)
            else:
                st.session_state["pathway_order_batch_error"] = None
                st.session_state["memory_pathway_loaded_project_id"] = None
                st.rerun()

    if upload_file is not None and pathway_order_manifest_preview is None:
        render_status_badge(
            PathwayStatus(
                "Inspection only",
                "orange",
                ":material/visibility:",
                "CSV/XLSX uploads can be inspected, but running and publishing requires a canonical Profile Builder grounding manifest.",
            )
        )

    if st.button(
        "Resume" if active_pathway_pause == "paused" else "Continue Pathway run",
        width="stretch",
        disabled=(
            infusion_run_in_progress
            or confirmation_pending
            or not can_continue
        ),
        help=(
            "Resume from the latest checkpoint. Work interrupted before it was saved may repeat."
        ),
    ):
        try:
            continue_pathway_run(
                pre_simulation_project_store,
                active_memory_pathway_project.project_id,
                active_pathway_attempt_id,
            )
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            st.session_state["infusion_run_error"] = str(exc)
            st.error(str(exc))
        else:
            st.session_state["memory_pathway_loaded_project_id"] = None
            st.rerun()

st.divider()
_render_survey_with_profiles(
    active_memory_pathway_project,
    memory_pathway_run_repository,
)
