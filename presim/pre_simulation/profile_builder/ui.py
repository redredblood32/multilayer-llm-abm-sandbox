"""
ui.py — Streamlit User Interface
===================================

Profile-builder workbench with staged locking, run execution, and result review.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
from numbers import Integral
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from pre_simulation.profile_builder.agents.agent import (
    BUILDER_SYSTEM_MESSAGE,
    DEFAULT_BUILDER_TASK,
    DEFAULT_SYSTEM_MESSAGE,
    DEFAULT_VIABILITY_TASK,
    VIABILITY_SYSTEM_MESSAGE,
)
from pre_simulation.profile_builder.agents.pre_step_rule_designer_agent import (
    DEFAULT_RULE_DESIGNER_TASK,
    RULE_DESIGNER_SYSTEM_MESSAGE,
    PreStepRuleDesignerAgent,
)
from pre_simulation.profile_builder.domain.pruning_rule_validation import (
    audit_predefined_pruning_rules,
    parse_predefined_pruning_rules,
    simulate_predefined_pruning_rules,
)
from pre_simulation.profile_builder.llm import (
    llm_config_panel_data_sampler as _data_sampler_llm_panel,
)
from pre_simulation.profile_builder.llm.llm_config_panel_data_sampler import (
    render_llm_config_panel_data_sampler,
    reset_llm_config_panel_data_sampler,
)
from pre_simulation.profile_builder.llm.llm_router_data_sampler import (
    DataSamplerLLMRouter as LLMrouter,
    DataSamplerOllamaProvider as OllamaProvider,
    DataSamplerOpenAIProvider as OpenAIProvider,
    DataSamplerOpenRouterProvider as OpenRouterProvider,
)
from pre_simulation.profile_builder.orchestration.order_scheduler import (
    ProfileOrderError,
    build_profile_order,
    normalize_agent_type as normalize_order_agent_type,
)
from pre_simulation.profile_builder.headless import (
    read_profile_run_view,
    reconcile_profile_run,
    request_profile_cancel,
    start_profile_run,
    submit_profile_decision,
)
from pre_simulation.profile_builder.headless.api import read_active_profile_run_id
from pre_simulation.profile_builder.storage.digestor import (
    DigestorValidationError,
    process,
)
from pre_simulation.profile_builder.storage.result_download import (
    ProfileResultDownload,
    ProfileResultDownloadError,
    ProfileResultNotReadyError,
    build_profile_result_archive,
    prepare_profile_result_download,
    read_stage1_candidate_result,
)
from pre_simulation.profile_builder.storage.stage1_results import candidate_csv_rows
from pre_simulation.profile_builder.storage.final_result_quality_testing_module import (
    build_stage1_mmr_comparison_rows,
    build_stage1_target_fit_rows,
    population_count_log,
)
from pre_simulation.profile_builder.storage.store import (
    FileStore,
    build_parameter_updates_dataframe,
)
from pre_simulation.shared.project_manager.session import (
    ACTIVE_PROJECT_ID_KEY as PRE_SIMULATION_ACTIVE_PROJECT_ID_KEY,
    PROJECT_CHANGED_KEY as PRE_SIMULATION_PROJECT_CHANGED_KEY,
    ensure_active_project as ensure_pre_simulation_active_project,
    get_store as get_pre_simulation_project_store,
)
from pre_simulation.shared.run_progress_panel import (
    MinorStep,
    RunProgressView,
    render_run_progress,
)

# ui.py -> profile_builder -> pre_simulation -> presim -> repo root
_BITA_LOGO_PATH = Path(__file__).resolve().parents[3] / "BITA-main-page.png"

PROFILE_BUILDER_FLAT_DARK_CSS = """
<style>
    .stApp:has(.profile-builder-flat-page-marker) {
        --profile-flat-bg: #000000;
        --profile-flat-surface: #050505;
        --profile-flat-raised: #090909;
        --profile-flat-border: #242424;
        --profile-flat-border-strong: #343434;
        --profile-flat-text: #f5f5f5;
        --profile-flat-soft: #c8c8c8;
        --profile-flat-muted: #8d8d8d;
        --profile-flat-accent: #8fb7ff;
        --profile-flat-success: #82d9bd;
        --profile-flat-warning: #e2bd72;
        --profile-flat-error: #ff9898;
        background: var(--profile-flat-bg);
        color: var(--profile-flat-text);
        color-scheme: dark;
    }
    .profile-builder-flat-page-marker {
        display: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stElementContainer"]:has(.profile-builder-flat-page-marker),
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stMarkdownContainer"]:has(> .profile-builder-flat-page-marker) {
        display: none;
    }
    .stApp:has(.profile-builder-flat-page-marker),
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stAppViewContainer"],
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stMain"],
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stMainBlockContainer"] {
        background: var(--profile-flat-bg);
    }
    .stApp:has(.profile-builder-flat-page-marker) header[data-testid="stHeader"],
    .stApp:has(.profile-builder-flat-page-marker) section[data-testid="stSidebar"],
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stSidebarContent"] {
        background: var(--profile-flat-bg);
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker) section[data-testid="stSidebar"] {
        border-right: 1px solid var(--profile-flat-border);
    }
    .stApp:has(.profile-builder-flat-page-marker) h1,
    .stApp:has(.profile-builder-flat-page-marker) h2,
    .stApp:has(.profile-builder-flat-page-marker) h3,
    .stApp:has(.profile-builder-flat-page-marker) h4,
    .stApp:has(.profile-builder-flat-page-marker) h5,
    .stApp:has(.profile-builder-flat-page-marker) h6,
    .stApp:has(.profile-builder-flat-page-marker) p,
    .stApp:has(.profile-builder-flat-page-marker) li,
    .stApp:has(.profile-builder-flat-page-marker) label,
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stMarkdownContainer"] {
        color: var(--profile-flat-text);
    }
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stCaptionContainer"],
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stCaptionContainer"] p,
    .stApp:has(.profile-builder-flat-page-marker) small {
        color: var(--profile-flat-muted);
    }
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stTextInput"] label p,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stTextArea"] label p,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stSelectbox"] label p,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stMultiSelect"] label p,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stNumberInput"] label p,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stSlider"] label p,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stFileUploader"] label p,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stCheckbox"] label p,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stToggle"] label p {
        color: var(--profile-flat-muted);
        font-weight: 750;
        letter-spacing: .05em;
        text-transform: uppercase;
    }
    .stApp:has(.profile-builder-flat-page-marker) hr {
        border-color: var(--profile-flat-border);
    }
    .stApp:has(.profile-builder-flat-page-marker)
    header[data-testid="stHeader"] button {
        border-radius: 2px;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stVerticalBlockBorderWrapper"],
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"] {
        border-color: var(--profile-flat-border);
        border-radius: 2px;
        background: #020202;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker) div[data-baseweb="input"],
    .stApp:has(.profile-builder-flat-page-marker) div[data-baseweb="textarea"],
    .stApp:has(.profile-builder-flat-page-marker) div[data-baseweb="select"] > div,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stTextInputRootElement"],
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stTextAreaRootElement"],
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stNumberInputContainer"],
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stSelectbox"] div.react-aria-ComboBox > div,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stMultiSelect"] div.react-aria-ComboBox > div,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stNumberInput"] > div > div,
    .stApp:has(.profile-builder-flat-page-marker) input,
    .stApp:has(.profile-builder-flat-page-marker) textarea {
        border-color: var(--profile-flat-border-strong);
        border-radius: 2px;
        background: var(--profile-flat-raised);
        color: var(--profile-flat-text);
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker) div[data-baseweb="input"]:hover,
    .stApp:has(.profile-builder-flat-page-marker) div[data-baseweb="textarea"]:hover,
    .stApp:has(.profile-builder-flat-page-marker) div[data-baseweb="select"] > div:hover,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stTextInputRootElement"]:hover,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stTextAreaRootElement"]:hover,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stNumberInputContainer"]:hover,
    .stApp:has(.profile-builder-flat-page-marker)
    div.react-aria-ComboBox > div:hover {
        border-color: #505050;
    }
    .stApp:has(.profile-builder-flat-page-marker) div[data-baseweb="input"]:focus-within,
    .stApp:has(.profile-builder-flat-page-marker) div[data-baseweb="textarea"]:focus-within,
    .stApp:has(.profile-builder-flat-page-marker) div[data-baseweb="select"] > div:focus-within,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stTextInputRootElement"]:focus-within,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stTextAreaRootElement"]:focus-within,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stNumberInputContainer"]:focus-within,
    .stApp:has(.profile-builder-flat-page-marker)
    div.react-aria-ComboBox > div:focus-within {
        border-color: var(--profile-flat-accent);
    }
    .stApp:has(.profile-builder-flat-page-marker) input::placeholder,
    .stApp:has(.profile-builder-flat-page-marker) textarea::placeholder {
        color: #676767;
        opacity: 1;
    }
    .stApp:has(.profile-builder-flat-page-marker) input:disabled,
    .stApp:has(.profile-builder-flat-page-marker) textarea:disabled,
    .stApp:has(.profile-builder-flat-page-marker) [aria-disabled="true"] {
        color: #606060;
    }
    .stApp:has(.profile-builder-flat-page-marker) span[data-baseweb="tag"] {
        border: 1px solid #d8d8d8;
        border-radius: 2px;
        background: var(--profile-flat-text);
        color: #000000;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker) span[data-baseweb="tag"] span,
    .stApp:has(.profile-builder-flat-page-marker) span[data-baseweb="tag"] svg {
        color: #000000;
        fill: #000000;
    }
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stButton"] button,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stDownloadButton"] button,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stFileUploaderDropzone"] button {
        border: 1px solid var(--profile-flat-text);
        border-radius: 2px;
        background: var(--profile-flat-text);
        color: #000000;
        box-shadow: none;
        font-weight: 780;
    }
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stDownloadButton"] button {
        min-height: 2.35rem;
        font-size: .74rem;
    }
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stButton"] button p,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stButton"] button span,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stButton"] button svg,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stDownloadButton"] button p,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stDownloadButton"] button span,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stDownloadButton"] button svg,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stFileUploaderDropzone"] button p,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stFileUploaderDropzone"] button span,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stFileUploaderDropzone"] button svg {
        color: #000000 !important;
        fill: #000000 !important;
    }
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stButton"] button:hover,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stDownloadButton"] button:hover,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stFileUploaderDropzone"] button:hover {
        border-color: #ffffff;
        background: #ffffff;
        color: #000000;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stButton"] button:disabled,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stDownloadButton"] button:disabled,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stFileUploaderDropzone"] button:disabled {
        border-color: #303030;
        background: #141414;
        color: #606060;
        box-shadow: none;
        cursor: not-allowed;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stButton"] button:disabled p,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stButton"] button:disabled span,
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stButton"] button:disabled svg,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stDownloadButton"] button:disabled p,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stDownloadButton"] button:disabled span,
    .stApp:has(.profile-builder-flat-page-marker) div[data-testid="stDownloadButton"] button:disabled svg {
        color: #606060 !important;
        fill: #606060 !important;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-edit_profile_order_"] button,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-move_up_profile_order_"] button,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-move_down_profile_order_"] button {
        border-color: transparent;
        background: transparent;
        color: var(--profile-flat-soft);
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-edit_profile_order_"] button p,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-edit_profile_order_"] button span,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-edit_profile_order_"] button svg,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-move_up_profile_order_"] button p,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-move_up_profile_order_"] button span,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-move_up_profile_order_"] button svg,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-move_down_profile_order_"] button p,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-move_down_profile_order_"] button span,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-move_down_profile_order_"] button svg {
        color: var(--profile-flat-soft) !important;
        fill: var(--profile-flat-soft) !important;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-edit_profile_order_"] button:hover,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-move_up_profile_order_"] button:hover,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-move_down_profile_order_"] button:hover {
        border-color: transparent;
        background: #171717;
        color: var(--profile-flat-text);
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-edit_profile_order_"] button:hover p,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-move_up_profile_order_"] button:hover p,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-move_down_profile_order_"] button:hover p {
        color: var(--profile-flat-text) !important;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-delete_profile_order_"] button,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-profile_decision_reject"] button,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-profile_cancel"] button {
        border-color: #5a3535;
        background: var(--profile-flat-surface);
        color: var(--profile-flat-error);
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-delete_profile_order_"] button p,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-delete_profile_order_"] button span,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-delete_profile_order_"] button svg,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-profile_decision_reject"] button p,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-profile_decision_reject"] button span,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-profile_decision_reject"] button svg,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-profile_cancel"] button p,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-profile_cancel"] button span,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-profile_cancel"] button svg {
        color: var(--profile-flat-error) !important;
        fill: var(--profile-flat-error) !important;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-delete_profile_order_"] button:hover,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-profile_decision_reject"] button:hover,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-profile_cancel"] button:hover {
        border-color: var(--profile-flat-error);
        background: #120909;
        color: #ffb0b0;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-delete_profile_order_"] button:hover p,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-profile_decision_reject"] button:hover p,
    .stApp:has(.profile-builder-flat-page-marker)
    [class*="st-key-profile_cancel"] button:hover p {
        color: #ffb0b0 !important;
    }
    .stApp:has(.profile-builder-flat-page-marker) button:focus-visible,
    .stApp:has(.profile-builder-flat-page-marker) a:focus-visible,
    .stApp:has(.profile-builder-flat-page-marker) input:focus-visible,
    .stApp:has(.profile-builder-flat-page-marker) textarea:focus-visible,
    .stApp:has(.profile-builder-flat-page-marker) [role="slider"]:focus-visible,
    .stApp:has(.profile-builder-flat-page-marker) [role="tab"]:focus-visible,
    .stApp:has(.profile-builder-flat-page-marker) [role="switch"]:focus-visible {
        outline: 2px solid var(--profile-flat-accent);
        outline-offset: 2px;
    }
    .stApp:has(.profile-builder-flat-page-marker) button[role="switch"] {
        border: 1px solid var(--profile-flat-border-strong);
        border-radius: 2px;
        background: #141414;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    button[role="switch"][aria-checked="true"] {
        border-color: var(--profile-flat-accent);
        background: var(--profile-flat-accent);
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stCheckbox"] label > span:first-child + div {
        border: 1px solid var(--profile-flat-border-strong);
        border-radius: 2px;
        background: #141414;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stCheckbox"] label > span:first-child + div > div {
        border-radius: 1px;
        background: var(--profile-flat-text);
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stCheckbox"] label:has(input[role="switch"]:checked)
    > span:first-child + div {
        border-color: var(--profile-flat-accent);
        background: var(--profile-flat-accent);
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stCheckbox"] label:has(input[role="switch"]:focus-visible)
    > span:first-child + div {
        outline: 2px solid var(--profile-flat-accent);
        outline-offset: 2px;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-baseweb="slider"] [role="slider"] {
        border: 1px solid #ffffff;
        background: var(--profile-flat-text);
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stSlider"] [role="group"] > div > div:first-child {
        border-radius: 2px;
        background: var(--profile-flat-border-strong) !important;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stSlider"] [role="group"]
    > div > div[style*="transform: translate"] {
        border: 1px solid #ffffff;
        border-radius: 2px;
        background: var(--profile-flat-accent) !important;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stSliderThumbValue"] {
        border-radius: 2px;
        color: var(--profile-flat-soft) !important;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker) [data-baseweb="tab-list"] {
        border-bottom: 1px solid var(--profile-flat-border);
    }
    .stApp:has(.profile-builder-flat-page-marker) button[role="tab"] {
        border-radius: 2px 2px 0 0;
        background: transparent;
        color: var(--profile-flat-muted);
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker) button[role="tab"]:hover {
        background: #101010;
        color: var(--profile-flat-soft);
    }
    .stApp:has(.profile-builder-flat-page-marker)
    button[role="tab"][aria-selected="true"] {
        border-bottom-color: var(--profile-flat-accent);
        color: var(--profile-flat-text);
    }
    .stApp:has(.profile-builder-flat-page-marker)
    div[data-testid="stFileUploaderDropzone"],
    .stApp:has(.profile-builder-flat-page-marker)
    section[data-testid="stFileUploaderDropzone"] {
        border: 1px solid var(--profile-flat-border-strong);
        border-radius: 2px;
        background: var(--profile-flat-raised) !important;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    section[data-testid="stFileUploaderDropzone"] button {
        border: 1px solid var(--profile-flat-text);
        border-radius: 2px;
        background: var(--profile-flat-text);
        color: #000000;
        box-shadow: none;
        font-weight: 780;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    section[data-testid="stFileUploaderDropzone"] button p,
    .stApp:has(.profile-builder-flat-page-marker)
    section[data-testid="stFileUploaderDropzone"] button span,
    .stApp:has(.profile-builder-flat-page-marker)
    section[data-testid="stFileUploaderDropzone"] button svg {
        color: #000000 !important;
        fill: #000000 !important;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    section[data-testid="stFileUploaderDropzone"] button:hover {
        border-color: #ffffff;
        background: #ffffff;
        color: #000000;
    }
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stDataFrame"],
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stDataEditor"] {
        border: 1px solid var(--profile-flat-border);
        border-radius: 2px;
        background: #080808;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stDataFrameResizable"] {
        border-color: var(--profile-flat-border) !important;
        border-radius: 2px !important;
        background: #080808 !important;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stDataFrame"] [data-testid="stElementToolbarButtonContainer"],
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stDataEditor"] [data-testid="stElementToolbarButtonContainer"] {
        border: 1px solid var(--profile-flat-border);
        border-radius: 2px;
        background: #080808;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stDataFrame"] [data-testid="stBaseButton-elementToolbar"],
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stDataEditor"] [data-testid="stBaseButton-elementToolbar"] {
        border-radius: 2px;
        background: transparent;
        color: var(--profile-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stDataFrame"] [data-testid="stBaseButton-elementToolbar"]:hover,
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stDataEditor"] [data-testid="stBaseButton-elementToolbar"]:hover {
        background: #171717;
        color: var(--profile-flat-text);
    }
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stMetric"] {
        border: 1px solid var(--profile-flat-border);
        border-radius: 2px;
        background: #080808;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stMetricLabel"] p {
        color: var(--profile-flat-muted);
        font-weight: 750;
        letter-spacing: .05em;
        text-transform: uppercase;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stMetricValue"] {
        color: var(--profile-flat-text);
        font-variant-numeric: tabular-nums;
    }
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stBadge"],
    .stApp:has(.profile-builder-flat-page-marker) .stMarkdownBadge {
        border: 1px solid var(--profile-flat-border-strong);
        border-radius: 2px;
        background: #080808 !important;
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stAlert"],
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stAlertContainer"],
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stToast"] {
        border-color: var(--profile-flat-border-strong);
        border-radius: 2px;
        background: #080808;
        color: var(--profile-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stExpander"] {
        border-color: var(--profile-flat-border);
        border-radius: 2px;
        background: var(--profile-flat-surface);
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    .st-key-profile_stage1_pool_view {
        container-type: inline-size;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    .st-key-profile_stage1_pool_view [data-testid="stMultiSelect"] input,
    .stApp:has(.profile-builder-flat-page-marker)
    .st-key-profile_stage1_pool_view [data-testid="stSelectbox"] input {
        /* Native select search inputs overlap values when unfocused. */
        background: transparent;
        box-shadow: none;
    }
    @container (max-width: 600px) {
        .stApp:has(.profile-builder-flat-page-marker)
        .st-key-profile_stage1_pool_view [data-testid="stHorizontalBlock"] {
            flex-direction: column;
            align-items: stretch;
        }
        .stApp:has(.profile-builder-flat-page-marker)
        .st-key-profile_stage1_pool_view [data-testid="stColumn"] {
            width: 100%;
            flex: 1 1 auto;
        }
    }
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stSidebarNav"] a {
        border: 1px solid transparent;
        border-radius: 2px;
        background: transparent;
        color: var(--profile-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker) [data-testid="stSidebarNav"] a:hover {
        border-color: var(--profile-flat-border);
        background: var(--profile-flat-raised);
        color: var(--profile-flat-text);
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a[aria-current="page"] {
        border-color: var(--profile-flat-text);
        background: var(--profile-flat-text);
        color: #000000;
    }
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a[aria-current="page"] p,
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a[aria-current="page"] span,
    .stApp:has(.profile-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a[aria-current="page"] svg {
        color: #000000 !important;
        fill: #000000 !important;
    }
    .stApp:has(.profile-builder-flat-page-marker) .mp-run-card,
    .stApp:has(.profile-builder-flat-page-marker) .mp-run-activity {
        border: 1px solid var(--profile-flat-border-strong);
        border-radius: 2px;
        background: var(--profile-flat-surface);
        box-shadow: none;
    }
    .stApp:has(.profile-builder-flat-page-marker) .mp-spinner {
        border-color: var(--profile-flat-border-strong);
        border-top-color: var(--profile-flat-accent);
    }
    .stApp:has(.profile-builder-flat-page-marker) .mp-description,
    .stApp:has(.profile-builder-flat-page-marker) .mp-detail {
        color: var(--profile-flat-muted);
    }
    .stApp:has(.profile-builder-flat-page-marker) * {
        scrollbar-color: #555555 #111111;
    }
</style>
"""

CONFIG_DIR: Path = Path(LLMrouter.DEFAULT_CONFIG_DIR)
PROVIDER_DISPLAY_MAP: dict[str, str] = {
    "Ollama": "ollama",
    "OpenAI": "openai",
    "OpenRouter": "openrouter",
}
PROVIDER_DISPLAY_NAME_BY_ID: dict[str, str] = {
    provider_id: display_name
    for display_name, provider_id in PROVIDER_DISPLAY_MAP.items()
}
_REQUEST_PARAM_ORDER: list[str] = [
    "temperature",
    "max_tokens",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "stop",
]
PROVIDER_MODELS: dict[str, list[str]] = {
    provider_name: list(dict.fromkeys(alias_map.values()))
    for provider_name, alias_map in dict(LLMrouter.MODEL_ALIASES_BASE).items()
}
OPENAI_OPENROUTER_PARAMS: list[str] = [
    param_name
    for param_name in _REQUEST_PARAM_ORDER
    if param_name in OpenAIProvider.ALLOWED_REQUEST_KWARGS
]
OLLAMA_OPTION_MAP: dict[str, str] = dict(OllamaProvider.GENERIC_OPTION_MAP)
OLLAMA_MODEL_ALLOWLIST: dict[str, set[str]] = {
    model_name: set(option_names)
    for model_name, option_names in dict(OllamaProvider.MODEL_OPTION_ALLOWLIST).items()
}
_ARROW_INT64_MIN = -(1 << 63)
_ARROW_INT64_MAX = (1 << 63) - 1
_LLM_FAILURE_SENTINEL = "llm_call_or_parse_failure"
_LLM_FAILURE_FALLBACK = (
    f"{_LLM_FAILURE_SENTINEL} (no retrieved content captured)"
)
_PROFILE_PROGRESS_MAJOR_ORDER = {
    "preparing": 0,
    "generating": 1,
    "saving": 2,
}
_PROFILE_PROGRESS_PHASES = {
    "preparing": {
        "label": "Preparing population build",
        "description": "Load the saved configurations and shared model settings.",
        "steps": (
            MinorStep("preparing.load", "Load saved configurations"),
            MinorStep("preparing.settings", "Prepare shared LLM settings"),
        ),
    },
    "generating": {
        "label": "Generating agent populations",
        "description": "Build each configured agent type and combine the profiles.",
        "steps": (
            MinorStep("generating.process", "Process saved configurations"),
            MinorStep("generating.combine", "Combine generated profiles"),
        ),
    },
    "saving": {
        "label": "Saving combined population",
        "description": "Package the completed population and publish it to the project.",
        "steps": (
            MinorStep("saving.package", "Create output package"),
            MinorStep("saving.publish", "Publish population to project"),
        ),
    },
}

DEFAULT_PROFILE_TASK_TEXT = (
    "Assess whether this candidate is plausible. If it is plausible, generate a "
    "realistic structured profile fully consistent with the candidate path. If it "
    "is implausible, reject it and identify the minimal conflicting attributes."
)
RUNTIME_CANDIDATE_PATH_PLACEHOLDER = "{{CANDIDATE_PATH_JSON}}"
RUNTIME_MARGINALS_CSV_PLACEHOLDER = "{{MARGINALS_CSV}}"
DEFAULT_OPTIMIZER_ROWS = [
    {"variable": "age", "value": "18-24", "proportion": 0.25},
    {"variable": "age", "value": "25-34", "proportion": 0.35},
    {"variable": "age", "value": "35-44", "proportion": 0.40},
]
OPTIMIZER_MARGINAL_COLUMNS = ["variable", "value", "proportion"]
DEFAULT_SECTION_PARAMS = {
    "mode": "proportion_first",
    "value_defaults": {
        "steering_tolerance": 0.03,
        "final_count_tolerance": 1,
    },
    "steering": {
        "eta": 5.0,
        "kappa": 6.8,
        "alpha": 30.0,
        "beta": 1.0,
    },
    "termination": {
        "epsilon_inf": 0.07,
        "epsilon_1": 0.03,
        "delta_inf": 1,
        "lookback_L": 25,
        "epsilon_stall": 0.002,
        "epsilon_S": 1.0,
        "T_max": 100,
    },
    "degeneracy": {
        "rho_min": 0.08,
        "L_deg": 3,
        "L_reset": 15,
    },
    "mmr": {
        "lambda_mmr": 0.20,
        "gamma_mmr": 0.50,
        "log_epsilon": 1e-8,
    },
}

_SESSION_DEFAULTS: dict[str, object] = {
    "optimizer_locked": False,
    "optimizer_locked_payload": None,
    "optimizer_locked_config": None,
    "optimizer_validation_errors": [],
    "optimizer_marginals_rows": None,
    "optimizer_marginals_upload_signature": None,
    "optimizer_marginals_upload_status": None,
    "optimizer_marginals_upload_error": None,
    "optimizer_marginals_ignored_columns": [],
    "viability_contract_validation_error": None,
    "viability_contract_locked": False,
    "viability_contract_locked_payload": None,
    "builder_contract_validation_error": None,
    "builder_contract_locked": False,
    "builder_contract_locked_payload": None,
    "rule_review_contract_validation_error": None,
    "rule_review_contract_locked": False,
    "rule_review_contract_locked_payload": None,
    "provider_locked": False,
    "locked_provider": None,
    "rule_designer_llm_locked": False,
    "rule_designer_llm_config_locked": None,
    "viability_llm_locked": False,
    "viability_llm_payload_descriptor": {},
    "viability_llm_config_locked": None,
    "builder_llm_same_as_viability": False,
    "builder_llm_locked": False,
    "builder_llm_payload_descriptor": {},
    "builder_llm_config_locked": None,
    "ollama_connection_ok": None,
    "ollama_connection_msg": "",
    "rule_designer_draft_rules": [],
    "rule_designer_confirmed_rules": None,
    "rule_designer_analyzed": False,
    "rule_designer_confirmed": False,
    "rule_designer_error": None,
    "rule_designer_last_raw_response": None,
    "rule_designer_zero_support_values": [],
    "profile_order_agent_type": "",
    "profile_orders": [],
    "profile_order_next_number": 1,
    "profile_order_editing_id": None,
    "profile_order_error": None,
    "batch_order_diagnostics": {},
    "batch_result_paths": None,
    "batch_definition_path": None,
    "profile_active_run_id": None,
    "profile_terminal_rerun_marker": None,
    "profile_progress_envelopes": {},
    "profile_progress_cache_run_id": None,
    "run_in_progress": False,
    "run_live_agent_type": None,
    "run_progress_history": [],
    "run_progress_snapshot": None,
    "run_stage2_progress_history": [],
    "run_stage2_progress_snapshot": None,
    "run_builder_progress_history": [],
    "run_builder_progress_snapshot": None,
    "run_result_summary": None,
    "run_result_payload": None,
    "run_result_state": None,
    "run_error": None,
    "profile_run_status": "idle",
    "profile_run_progress_context": {},
    "profile_run_progress_snapshot": {},
    "profile_run_progress_ui_state": {},
    "profile_pending_toast": None,
    "saved_result_bundle_paths": None,
    "failure_raw_response_lookup_cache": {},
}


def _session_value_widget_kwargs(key: str, default_value: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"key": key}
    if key not in st.session_state:
        kwargs["value"] = default_value
    return kwargs


def _session_selectbox_kwargs(key: str, default_index: int) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"key": key}
    if key not in st.session_state:
        kwargs["index"] = default_index
    return kwargs


def _render_profile_builder_flat_dark_theme() -> None:
    st.markdown(
        "<div class='profile-builder-flat-page-marker' aria-hidden='true'></div>"
        + PROFILE_BUILDER_FLAT_DARK_CSS,
        unsafe_allow_html=True,
    )


def ensure_profile_ui_session_state() -> None:
    for key, default_value in _SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default_value


def _queue_profile_toast(
    message: str,
    icon: str = ":material/check_circle:",
) -> None:
    st.session_state.profile_pending_toast = {
        "message": str(message),
        "icon": str(icon),
    }


def _render_pending_profile_toast() -> None:
    payload = st.session_state.pop("profile_pending_toast", None)
    if not isinstance(payload, dict):
        return
    message = str(payload.get("message") or "").strip()
    if message:
        st.toast(
            message,
            icon=str(payload.get("icon") or ":material/check_circle:"),
            duration=2,
        )


def _render_section_header(
    title: str,
    *,
    badge: str | None = None,
    badge_color: str = "green",
    badge_icon: str = ":material/lock:",
) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.header(title)
        if badge:
            st.badge(badge, color=badge_color, icon=badge_icon)


def _render_unavailable(message: str) -> None:
    st.badge("Unavailable", color="orange", icon=":material/lock:")
    st.caption(message)


def _profile_project_context():
    """Return the shared project and clear only Profile project-bound state."""
    project = ensure_pre_simulation_active_project(st.session_state)
    loaded_key = "pre_simulation:profile_builder:loaded_project_id"
    if st.session_state.get(loaded_key) != project.project_id:
        project_prefixes = (
            "optimizer_",
            "viability_contract_",
            "builder_contract_",
            "rule_review_contract_",
            "rule_designer_",
            "profile_order_",
            "profile_run_",
            "profile_active_",
            "profile_progress_",
            "profile_terminal_",
            "profile_pending_",
            "active_batch_",
            "batch_order_",
            "batch_result_",
            "batch_definition_",
            "last_batch_",
            "active_run_",
            "run_",
            "saved_result_",
            "failure_raw_",
        )
        shared_llm_keys = {
            "rule_designer_llm_locked",
            "rule_designer_llm_config_locked",
        }
        for key in list(st.session_state.keys()):
            if key.startswith(project_prefixes) and key not in shared_llm_keys:
                st.session_state.pop(key, None)
        st.session_state[loaded_key] = project.project_id
        st.session_state[PRE_SIMULATION_PROJECT_CHANGED_KEY] = False
        ensure_profile_ui_session_state()
    return get_pre_simulation_project_store(st.session_state), project


def _read_provider_config(provider: str) -> dict[str, Any]:
    config_path = CONFIG_DIR / f"{provider}.json"
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as config_file:
        return json.load(config_file)


def _write_provider_config(provider: str, config: dict[str, Any]) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_path = CONFIG_DIR / f"{provider}.json"
    with config_path.open("w", encoding="utf-8") as config_file:
        json.dump(config, config_file, indent=2)


def _test_ollama_connection(host: str) -> tuple[bool, str]:
    try:
        response = requests.get(host.rstrip("/"), timeout=5)
        if response.status_code < 400:
            return True, f"Connection successful (HTTP {response.status_code})"
        return False, f"Host responded with HTTP {response.status_code}"
    except requests.RequestException as exc:
        return False, f"Connection failed: {exc}"


def _get_ollama_params_for_model(model: str) -> list[str]:
    allowlist = OLLAMA_MODEL_ALLOWLIST.get(model, set())
    return [
        user_key
        for user_key, native_key in OLLAMA_OPTION_MAP.items()
        if native_key in allowlist
    ]


def _render_param_widget(
    param_name: str,
    widget_key_prefix: str,
    *,
    disabled: bool,
) -> tuple[str, object] | None:
    key = f"{widget_key_prefix}_{param_name}"

    if param_name == "temperature":
        return (
            "temperature",
            st.slider("temperature", 0.0, 2.0, 1.0, 0.05, key=key, disabled=disabled),
        )

    if param_name == "max_tokens":
        return (
            "max_tokens",
            int(
                st.number_input(
                    "max_tokens",
                    min_value=1,
                    max_value=131072,
                    value=1024,
                    step=256,
                    key=key,
                    disabled=disabled,
                )
            ),
        )

    if param_name == "top_p":
        return (
            "top_p",
            st.slider("top_p", 0.0, 1.0, 1.0, 0.01, key=key, disabled=disabled),
        )

    if param_name == "presence_penalty":
        return (
            "presence_penalty",
            st.slider("presence_penalty", -2.0, 2.0, 0.0, 0.1, key=key, disabled=disabled),
        )

    if param_name == "frequency_penalty":
        return (
            "frequency_penalty",
            st.slider("frequency_penalty", -2.0, 2.0, 0.0, 0.1, key=key, disabled=disabled),
        )

    if param_name == "seed":
        value = int(
            st.number_input(
                "seed (0 = unset)",
                min_value=0,
                value=0,
                step=1,
                key=key,
                disabled=disabled,
            )
        )
        return ("seed", value) if value > 0 else None

    if param_name == "stop":
        value = st.text_input("stop (comma-separated tokens)", value="", key=key, disabled=disabled)
        tokens = [token.strip() for token in value.split(",") if token.strip()]
        return ("stop", tokens) if tokens else None

    return None


def _default_optimizer_rows_df() -> pd.DataFrame:
    return _standardise_optimizer_rows_df(pd.DataFrame(DEFAULT_OPTIMIZER_ROWS))


def _standardise_optimizer_rows_df(rows_df: Any) -> pd.DataFrame:
    if not isinstance(rows_df, pd.DataFrame):
        return pd.DataFrame(columns=OPTIMIZER_MARGINAL_COLUMNS)

    normalised = rows_df.copy()
    for column_name in OPTIMIZER_MARGINAL_COLUMNS:
        if column_name not in normalised.columns:
            normalised[column_name] = pd.NA
    return normalised.loc[:, OPTIMIZER_MARGINAL_COLUMNS].copy()


def _ensure_optimizer_marginals_state() -> None:
    current_rows = st.session_state.get("optimizer_marginals_rows")
    if isinstance(current_rows, pd.DataFrame):
        st.session_state.optimizer_marginals_rows = _standardise_optimizer_rows_df(current_rows)
        return
    st.session_state.optimizer_marginals_rows = _default_optimizer_rows_df()


def _uploaded_file_signature(filename: str, payload_bytes: bytes) -> str:
    digest = hashlib.sha256(payload_bytes).hexdigest()
    return f"{filename}:{digest}"


def _parse_optimizer_marginals_upload(
    filename: str,
    payload_bytes: bytes,
) -> tuple[pd.DataFrame, list[str]]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        uploaded_df = pd.read_csv(io.BytesIO(payload_bytes))
    elif suffix == ".xlsx":
        uploaded_df = pd.read_excel(io.BytesIO(payload_bytes), sheet_name=0)
    else:
        raise ValueError("Unsupported marginals file format. Upload a CSV or .xlsx file.")

    if not isinstance(uploaded_df, pd.DataFrame):
        raise ValueError("Uploaded marginals file could not be parsed into a table.")

    renamed_columns: dict[Any, str] = {}
    seen_columns: set[str] = set()
    for original_column in list(uploaded_df.columns):
        normalised_column = str(original_column).strip().lower()
        if not normalised_column:
            raise ValueError("Uploaded marginals file contains a blank column header.")
        if normalised_column in seen_columns:
            raise ValueError(
                f"Uploaded marginals file contains duplicate column headers after normalization: '{normalised_column}'."
            )
        seen_columns.add(normalised_column)
        renamed_columns[original_column] = normalised_column

    working_df = uploaded_df.rename(columns=renamed_columns).dropna(how="all")
    missing_columns = [
        column_name
        for column_name in OPTIMIZER_MARGINAL_COLUMNS
        if column_name not in working_df.columns
    ]
    if missing_columns:
        raise ValueError(
            "Uploaded marginals file is missing required columns: "
            + ", ".join(missing_columns)
            + "."
        )

    ignored_columns = [
        str(column_name)
        for column_name in list(working_df.columns)
        if column_name not in OPTIMIZER_MARGINAL_COLUMNS
    ]
    cleaned_df = working_df.loc[:, OPTIMIZER_MARGINAL_COLUMNS].copy()
    cleaned_df["variable"] = cleaned_df["variable"].apply(
        lambda value: "" if pd.isna(value) else str(value).strip()
    )
    cleaned_df["value"] = cleaned_df["value"].apply(
        lambda value: "" if pd.isna(value) else str(value).strip()
    )
    cleaned_df = cleaned_df[
        ~(
            cleaned_df["variable"].eq("")
            & cleaned_df["value"].eq("")
            & cleaned_df["proportion"].isna()
        )
    ].reset_index(drop=True)
    if cleaned_df.empty:
        raise ValueError("Uploaded marginals file does not contain any usable rows.")

    return cleaned_df, ignored_columns


def _handle_optimizer_marginals_upload(uploaded_file: Any) -> None:
    if uploaded_file is None:
        st.session_state.optimizer_marginals_upload_signature = None
        return

    filename = str(getattr(uploaded_file, "name", "") or "").strip()
    if not filename:
        st.session_state.optimizer_marginals_upload_error = (
            "Uploaded marginals file is missing a filename."
        )
        st.session_state.optimizer_marginals_upload_status = None
        st.session_state.optimizer_marginals_ignored_columns = []
        return

    payload_bytes = uploaded_file.getvalue()
    if not isinstance(payload_bytes, (bytes, bytearray)):
        st.session_state.optimizer_marginals_upload_error = (
            "Uploaded marginals file could not be read."
        )
        st.session_state.optimizer_marginals_upload_status = None
        st.session_state.optimizer_marginals_ignored_columns = []
        return

    signature = _uploaded_file_signature(filename, bytes(payload_bytes))
    if signature == st.session_state.optimizer_marginals_upload_signature:
        return

    try:
        rows_df, ignored_columns = _parse_optimizer_marginals_upload(
            filename,
            bytes(payload_bytes),
        )
    except Exception as exc:
        st.session_state.optimizer_marginals_upload_signature = signature
        st.session_state.optimizer_marginals_upload_status = None
        st.session_state.optimizer_marginals_upload_error = str(exc)
        st.session_state.optimizer_marginals_ignored_columns = []
        return

    st.session_state.optimizer_marginals_rows = rows_df
    st.session_state.optimizer_marginals_upload_signature = signature
    st.session_state.optimizer_marginals_upload_status = (
        f"Imported {len(rows_df)} marginals rows from {filename}."
    )
    st.session_state.optimizer_marginals_upload_error = None
    st.session_state.optimizer_marginals_ignored_columns = ignored_columns


def _clear_run_state() -> None:
    st.session_state.batch_order_diagnostics = {}
    st.session_state.batch_result_paths = None
    st.session_state.batch_definition_path = None
    st.session_state.profile_active_run_id = None
    st.session_state.profile_progress_envelopes = {}
    st.session_state.profile_progress_cache_run_id = None
    st.session_state.run_in_progress = False
    st.session_state.run_live_agent_type = None
    st.session_state.run_progress_history = []
    st.session_state.run_progress_snapshot = None
    st.session_state.run_stage2_progress_history = []
    st.session_state.run_stage2_progress_snapshot = None
    st.session_state.run_builder_progress_history = []
    st.session_state.run_builder_progress_snapshot = None
    st.session_state.run_result_summary = None
    st.session_state.run_result_payload = None
    st.session_state.run_result_state = None
    st.session_state.run_error = None
    st.session_state.profile_run_status = "idle"
    st.session_state.profile_run_progress_context = {}
    st.session_state.profile_run_progress_snapshot = {}
    st.session_state.profile_run_progress_ui_state = {}
    st.session_state.saved_result_bundle_paths = None
    st.session_state.failure_raw_response_lookup_cache = {}


def _reset_rule_designer_analysis_state() -> None:
    """Clear derived Rule Designer/run state while preserving locked inputs."""
    st.session_state.rule_designer_draft_rules = []
    st.session_state.rule_designer_confirmed_rules = None
    st.session_state.rule_designer_analyzed = False
    st.session_state.rule_designer_confirmed = False
    st.session_state.rule_designer_error = None
    st.session_state.rule_designer_last_raw_response = None
    st.session_state.rule_designer_zero_support_values = []
    _clear_run_state()


def _reset_rule_designer_state() -> None:
    _reset_rule_designer_analysis_state()


def _reset_llm_state() -> None:
    for namespace in (
        "data_sampler_rule_designer",
        "data_sampler_viability",
        "data_sampler_builder",
    ):
        reset_llm_config_panel_data_sampler(namespace)
    st.session_state.rule_designer_llm_locked = False
    st.session_state.rule_designer_llm_config_locked = None
    st.session_state.viability_llm_locked = False
    st.session_state.viability_llm_payload_descriptor = {}
    st.session_state.viability_llm_config_locked = None
    st.session_state.builder_llm_same_as_viability = False
    st.session_state.builder_llm_locked = False
    st.session_state.builder_llm_payload_descriptor = {}
    st.session_state.builder_llm_config_locked = None
    _reset_rule_designer_state()


def _reset_provider_and_llm_state() -> None:
    st.session_state.provider_locked = False
    st.session_state.locked_provider = None
    st.session_state.ollama_connection_ok = None
    st.session_state.ollama_connection_msg = ""
    _reset_llm_state()


def _lock_viability_contract(
    task_text: str,
    compiled_markdown: str,
    runtime_preview_markdown: str,
) -> None:
    normalized_task = str(task_text or "").strip()
    if not normalized_task:
        st.session_state.viability_contract_validation_error = (
            "Viability task is required before the contract can be locked."
        )
        return
    st.session_state.viability_contract_validation_error = None
    st.session_state.viability_contract_locked = True
    st.session_state.viability_contract_locked_payload = {
        "template_id": "viability_checker_v1",
        "draft": {"task": normalized_task},
        "compiled_markdown": compiled_markdown,
        "runtime_preview_markdown": runtime_preview_markdown,
    }
    _queue_profile_toast("Viability instructions locked", ":material/lock:")


def _unlock_viability_contract() -> None:
    st.session_state.viability_contract_locked = False
    st.session_state.viability_contract_locked_payload = None
    st.session_state.viability_contract_validation_error = None
    _reset_rule_designer_analysis_state()


def _lock_builder_contract(
    task_text: str,
    compiled_markdown: str,
    runtime_preview_markdown: str,
) -> None:
    normalized_task = str(task_text or "").strip()
    if not normalized_task:
        st.session_state.builder_contract_validation_error = (
            "Builder task is required before the contract can be locked."
        )
        return
    st.session_state.builder_contract_validation_error = None
    st.session_state.builder_contract_locked = True
    st.session_state.builder_contract_locked_payload = {
        "template_id": "profile_builder_v1",
        "draft": {"task": normalized_task},
        "compiled_markdown": compiled_markdown,
        "runtime_preview_markdown": runtime_preview_markdown,
    }
    _queue_profile_toast("Profile generation instructions locked", ":material/lock:")


def _unlock_builder_contract() -> None:
    st.session_state.builder_contract_locked = False
    st.session_state.builder_contract_locked_payload = None
    st.session_state.builder_contract_validation_error = None
    _reset_rule_designer_analysis_state()


def _lock_rule_review_contract(
    task_text: str,
    compiled_markdown: str,
    runtime_preview_markdown: str,
) -> None:
    normalized_task = str(task_text or "").strip()
    if not normalized_task:
        st.session_state.rule_review_contract_validation_error = (
            "Rule-review task is required before the contract can be locked."
        )
        return
    st.session_state.rule_review_contract_validation_error = None
    st.session_state.rule_review_contract_locked = True
    st.session_state.rule_review_contract_locked_payload = {
        "template_id": "rule_reviewer_v1",
        "draft": {"task": normalized_task},
        "compiled_markdown": compiled_markdown,
        "runtime_preview_markdown": runtime_preview_markdown,
    }
    _queue_profile_toast("Rule-review instructions locked", ":material/lock:")


def _unlock_rule_review_contract() -> None:
    st.session_state.rule_review_contract_locked = False
    st.session_state.rule_review_contract_locked_payload = None
    st.session_state.rule_review_contract_validation_error = None
    _reset_rule_designer_analysis_state()


def _unlock_optimizer_setup() -> None:
    st.session_state.optimizer_locked = False
    st.session_state.optimizer_locked_payload = None
    st.session_state.optimizer_locked_config = None
    st.session_state.optimizer_validation_errors = []
    st.session_state.viability_contract_locked = False
    st.session_state.viability_contract_locked_payload = None
    st.session_state.rule_review_contract_locked = False
    st.session_state.rule_review_contract_locked_payload = None
    _unlock_builder_contract()
    _reset_rule_designer_analysis_state()


def _build_profile_contract_markdown(task_text: str) -> str:
    return (
        "# Task\n"
        f"{str(task_text or '').strip()}"
    ).strip()


def _build_profile_contract_runtime_preview(task_text: str) -> str:
    return (
        f"{_build_profile_contract_markdown(task_text)}\n\n"
        "# Candidate Path\n"
        f"{RUNTIME_CANDIDATE_PATH_PLACEHOLDER}"
    ).strip()


def _build_viability_contract_markdown(task_text: str) -> str:
    return (
        "# Viability Task\n"
        f"{str(task_text or '').strip()}"
    ).strip()


def _build_viability_contract_runtime_preview(task_text: str) -> str:
    return (
        f"{_build_viability_contract_markdown(task_text)}\n\n"
        "# Candidate Path\n"
        f"{RUNTIME_CANDIDATE_PATH_PLACEHOLDER}"
    ).strip()


def _build_builder_contract_markdown(task_text: str) -> str:
    return (
        "# Builder Task\n"
        f"{str(task_text or '').strip()}"
    ).strip()


def _build_builder_contract_runtime_preview(task_text: str) -> str:
    return (
        f"{_build_builder_contract_markdown(task_text)}\n\n"
        "# Approved Path\n"
        f"{RUNTIME_CANDIDATE_PATH_PLACEHOLDER}\n\n"
        "# Count\n"
        "Generate exactly {{count}} profile objects for this approved path.\n\n"
        "# Output Rules\n"
        '- Return exactly one JSON object with a single top-level key: "profiles".\n'
        "- Each profile object must use exactly the Approved Path keys.\n"
        "- Use concrete numeric values only for clear numeric ranges or bands.\n"
        "- Otherwise copy Approved Path values exactly.\n"
        "- Do not narrate or enrich."
    ).strip()


def _build_rule_review_contract_markdown(task_text: str) -> str:
    return (
        "# Rule Review Task\n"
        f"{str(task_text or '').strip()}"
    ).strip()


def _build_rule_review_contract_runtime_preview(task_text: str) -> str:
    return (
        f"{_build_rule_review_contract_markdown(task_text)}\n\n"
        "# Marginals CSV\n```csv\n"
        f"{RUNTIME_MARGINALS_CSV_PLACEHOLDER}\n```"
    ).strip()


def _parse_canonical_profile_contract(contract_text: str) -> dict[str, str] | None:
    text = str(contract_text or "").strip()
    if not text:
        return None

    sections = _extract_top_level_sections(text)
    if list(sections.keys()) != ["Task"]:
        return None

    return {
        "task": sections["Task"].strip(),
    }


def _extract_top_level_sections(text: str) -> dict[str, str]:
    lines = text.splitlines()
    sections: dict[str, list[str]] = {}
    current_section: str | None = None

    for line in lines:
        if line.startswith("# ") and not line.startswith("## "):
            current_section = line[2:].strip()
            sections.setdefault(current_section, [])
            continue
        if current_section is not None:
            sections[current_section].append(line)

    return {
        section_name: "\n".join(lines).strip()
        for section_name, lines in sections.items()
    }


def _build_optimizer_raw_input(
    N: int,
    rows_df: pd.DataFrame,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    variables: list[dict[str, Any]] = []
    by_variable: dict[str, list[dict[str, Any]]] = {}
    variable_order: list[str] = []

    for record in rows_df.to_dict("records"):
        variable_name = str(record.get("variable", "") or "").strip()
        value_name = str(record.get("value", "") or "").strip()
        proportion = record.get("proportion")

        if not variable_name and not value_name and (proportion is None or str(proportion).strip() == ""):
            continue

        value_payload: dict[str, Any] = {
            "value": value_name,
            "proportion": proportion,
        }

        if variable_name not in by_variable:
            by_variable[variable_name] = []
            variable_order.append(variable_name)
        by_variable[variable_name].append(value_payload)

    for variable_name in variable_order:
        variables.append(
            {
                "variable": variable_name,
                "values": by_variable[variable_name],
            }
        )

    return {
        "population": {
            "N": int(N),
            "variables": variables,
        },
        "parameters": parameters,
    }


def _render_optimizer_mode_section(*, disabled: bool) -> str:
    st.markdown("**Population matching mode**")
    mode = str(
        st.selectbox(
            "Matching method",
            ["proportion_first", "strict_counts"],
            format_func=lambda option: {
                "proportion_first": "Match proportions",
                "strict_counts": "Match proportions and exact counts",
            }[option],
            disabled=disabled,
            **_session_selectbox_kwargs(
                "optimizer_mode",
                0 if DEFAULT_SECTION_PARAMS["mode"] == "proportion_first" else 1,
            ),
            help=(
                "Controls whether the optimiser judges success by proportions alone or also enforces "
                "exact integer counts. In proportion_first (default), stage 1 focuses purely on matching "
                "target shares and defers count checks — this keeps the stage-2 recovery path reachable "
                "for small-N or skewed problems. In strict_counts, count gates are active throughout and "
                "the optimiser can terminate early if exact counts become provably unreachable."
            ),
        )
    )
    count_gate_inputs_enabled = mode == "strict_counts"
    if mode == "proportion_first":
        st.caption(
            "In proportion_first mode the count gates are reported as diagnostics "
            "but do not block stage-1 success. The stage-2 recovery path stays reachable whenever "
            "viable paths exist."
        )
    else:
        st.caption(
            "In strict_counts mode the count gates actively gate stage-1 success "
            "and trigger early infeasibility termination when count targets become provably unreachable."
        )
    return mode


def _build_parameter_payload(*, disabled: bool, mode: str) -> dict[str, Any]:
    count_gate_inputs_enabled = mode == "strict_counts"

    # ── Tolerance Defaults ──────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("**Default tolerances**")
    if not count_gate_inputs_enabled:
        st.caption("Count-gate defaults are inactive in proportion_first mode and will be stored as null.")
    _td_col1, _td_col2 = st.columns(2)
    with _td_col1:
        steering_tolerance = float(
            st.slider(
                "Steering tolerance (δ)",
                min_value=0.0,
                max_value=0.5,
                step=0.01,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_default_steering_tolerance",
                    float(DEFAULT_SECTION_PARAMS["value_defaults"]["steering_tolerance"]),
                ),
                help=(
                    "Sets the per-value proportion cushion δ(v) before steering activates. "
                    "The optimiser only begins correcting a value when its realised share exceeds the "
                    "target by more than δ(v). A larger tolerance lets the population drift further before "
                    "intervention, preserving exploration early on. A smaller tolerance triggers steering "
                    "sooner, tightening control but risking premature correction when few profiles have "
                    "been accepted."
                ),
            )
        )
    with _td_col2:
        final_count_tolerance = int(
            st.slider(
                "Final count tolerance (δfinal)",
                min_value=0,
                max_value=20,
                step=1,
                disabled=disabled or not count_gate_inputs_enabled,
                **_session_value_widget_kwargs(
                    "optimizer_default_final_count_tolerance",
                    int(DEFAULT_SECTION_PARAMS["value_defaults"]["final_count_tolerance"]),
                ),
                help=(
                    "Sets the per-value count tolerance δ_final(v) used in the infeasibility check. "
                    "In strict_counts mode, the optimiser declares a value infeasible when its count "
                    "deficit exceeds δ_final(v) and no alive paths remain for it, or when the total "
                    "excess deficit across a variable exceeds the remaining slots. A higher value delays "
                    "that declaration, giving the optimiser more room. In proportion_first mode this "
                    "parameter is inactive — infeasibility is checked only when the entire alive set "
                    "is empty."
                ),
            )
        )

    # ── Steering ────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("**Sampling adjustments**")
    _s_col1, _s_col2, _s_col3, _s_col4 = st.columns(4)
    with _s_col1:
        eta = float(
            st.slider(
                "Under-representation boost (η)",
                min_value=0.1,
                max_value=10.0,
                step=0.1,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_eta",
                    float(DEFAULT_SECTION_PARAMS["steering"]["eta"]),
                ),
                help=(
                    "Controls how aggressively the optimiser boosts under-represented values. "
                    "Each value's sampling weight is exp(η * underfill − κ * overfill). Raising η "
                    "amplifies paths that contain values below their target share, making the optimiser "
                    "pursue shortages more forcefully. Too high causes the sampler to over-commit to "
                    "scarce values at the expense of overall diversity."
                ),
            )
        )
    with _s_col2:
        kappa = float(
            st.slider(
                "Over-representation penalty (κ)",
                min_value=0.1,
                max_value=10.0,
                step=0.1,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_kappa",
                    float(DEFAULT_SECTION_PARAMS["steering"]["kappa"]),
                ),
                help=(
                    "Controls how strongly the optimiser suppresses over-represented values. "
                    "Works alongside η in the weight formula exp(η * underfill − κ * overfill). "
                    "Raising κ makes paths containing values that already exceed their target share "
                    "much less likely to be sampled. The formulation recommends κ >= η so that "
                    "overshooting is penalised at least as hard as shortage is rewarded."
                ),
            )
        )
    with _s_col3:
        beta = float(
            st.slider(
                "Exploration bias (β)",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_beta",
                    float(DEFAULT_SECTION_PARAMS["steering"]["beta"]),
                ),
                help=(
                    "Shapes the exploration term before steering takes over. At β = 0, exploration is "
                    "uniform over alive paths. As β increases toward 1, exploration is pulled toward "
                    "paths composed of high-target-mass values while still remaining confined to the "
                    "alive set. This does not control when steering activates; it only changes how the "
                    "exploration share is distributed."
                ),
            )
        )
    with _s_col4:
        alpha = float(
            st.slider(
                "Steering sensitivity (α)",
                min_value=1.0,
                max_value=100.0,
                step=1.0,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_alpha",
                    float(DEFAULT_SECTION_PARAMS["steering"]["alpha"]),
                ),
                help=(
                    "Controls how quickly steering intensity ramps up with aggregate imbalance. "
                    "The steering intensity λ_t = 1 − exp(−α * R_t) determines the mix between "
                    "tempered target-prior exploration and weighted steering. A large α means even a "
                    "small aggregate overfill excess R_t pushes the sampler toward full steering. A "
                    "small α keeps the system in exploration mode longer, only engaging steering when "
                    "proportional drift is substantial."
                ),
            )
        )

    # ── Termination ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("**Completion criteria**")
    if not count_gate_inputs_enabled:
        st.caption("Count-gate termination inputs are inactive in proportion_first mode and will be stored as null.")
    _t_col1, _t_col2 = st.columns(2)
    with _t_col1:
        epsilon_inf = float(
            st.slider(
                "Maximum proportion error (ε∞)",
                min_value=0.001,
                max_value=0.5,
                step=0.001,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_epsilon_inf",
                    float(DEFAULT_SECTION_PARAMS["termination"]["epsilon_inf"]),
                ),
                help=(
                    "Sets the worst-case proportional error the optimiser must achieve to declare "
                    "success. At M_t = N, success requires that no single value's realised share "
                    "deviates from its target by more than ε∞. Tightening this demands near-perfect "
                    "marginal fit for every value. Loosening it lets the run succeed with larger "
                    "per-value deviations, reducing the chance of falling through to stage 2."
                ),
            )
        )
    with _t_col2:
        epsilon_1 = float(
            st.slider(
                "Average proportion error (ε₁)",
                min_value=0.001,
                max_value=0.5,
                step=0.001,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_epsilon_1",
                    float(DEFAULT_SECTION_PARAMS["termination"]["epsilon_1"]),
                ),
                help=(
                    "Sets the average proportional error the optimiser must achieve to declare "
                    "success. At M_t = N, success requires that the mean absolute deviation across "
                    "all values stays below ε₁. This catches scenarios where many values are slightly "
                    "off even though no single value breaches ε∞. Tightening it raises the quality "
                    "bar for the overall population fit."
                ),
            )
        )
    delta_inf = int(
        st.session_state.get(
            "optimizer_delta_inf", DEFAULT_SECTION_PARAMS["termination"]["delta_inf"]
        )
    )
    _t_col4, _t_col5, _t_col6, _t_col7 = st.columns(4)
    with _t_col4:
        lookback_L = int(
            st.slider(
                "Stall-detection window (L)",
                min_value=1,
                max_value=200,
                step=1,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_lookback_L",
                    int(DEFAULT_SECTION_PARAMS["termination"]["lookback_L"]),
                ),
                help=(
                    "Sets the window size (in steps) for stall detection. The optimiser checks "
                    "whether the best-so-far worst-case error B_t has improved over the last L steps. "
                    "A larger window makes the detector more patient — useful for runs that converge "
                    "slowly. A smaller window declares stalls faster, potentially saving time but "
                    "risking premature termination during temporary plateaus."
                ),
            )
        )
    with _t_col5:
        epsilon_stall = float(
            st.number_input(
                "Minimum fit improvement (εstall)",
                min_value=0.0,
                step=0.0001,
                format="%.6f",
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_epsilon_stall",
                    float(DEFAULT_SECTION_PARAMS["termination"]["epsilon_stall"]),
                ),
                help=(
                    "Sets the minimum improvement in worst-case error required to avoid a stall "
                    "declaration. Over the lookback window L, if B_{t-L} − B_t < εstall and the "
                    "population is still outside the ε∞ target, the run is flagged as stalled. A "
                    "larger value demands faster convergence to avoid early termination. A near-zero "
                    "value keeps the run going even with marginal progress."
                ),
            )
        )
    with _t_col6:
        epsilon_S = float(
            st.slider(
                "Minimum shortage improvement (εS)",
                min_value=0.0,
                max_value=5.0,
                step=0.1,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_epsilon_S",
                    float(DEFAULT_SECTION_PARAMS["termination"]["epsilon_S"]),
                ),
                help=(
                    "Sets the secondary stall threshold based on shortage progress. Used in the "
                    "hybrid stall rule: the run stalls only when both the worst-case error improvement "
                    "and the total shortage improvement fall below their respective thresholds. Raising "
                    "εS makes the shortage check stricter, so both conditions must show meaningful "
                    "progress to keep the run alive."
                ),
            )
        )
    with _t_col7:
        T_max = int(
            st.slider(
                "Maximum sampling steps (Tmax)",
                min_value=100,
                max_value=20000,
                step=100,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_T_max",
                    int(DEFAULT_SECTION_PARAMS["termination"]["T_max"]),
                ),
                help=(
                    "Sets the maximum number of optimiser steps before a forced stop. This is the "
                    "hard budget for the entire stage-1 loop (both the initial N-fill phase and any "
                    "continued generation beyond N). If the optimiser hasn't converged or stalled by "
                    "step T_max, it terminates and hands whatever surplus exists to stage 2. Must be "
                    "at least N."
                ),
            )
        )

    # ── Degeneracy ──────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("**Sampling-weight stability**")
    _d_col1, _d_col2, _d_col3 = st.columns(3)
    with _d_col1:
        rho_min = float(
            st.slider(
                "Minimum effective-sample ratio (ρmin)",
                min_value=0.01,
                max_value=1.0,
                step=0.01,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_rho_min",
                    float(DEFAULT_SECTION_PARAMS["degeneracy"]["rho_min"]),
                ),
                help=(
                    "Sets the normalised effective-sample-size floor for detecting weight degeneracy. "
                    "The ESS ratio ρ_t = ESS_t / |A_t| measures how spread the sampling weights are "
                    "across alive paths. When ρ_t drops below ρ_min for L_deg consecutive steps, the "
                    "optimiser enters recovery mode. A lower threshold tolerates more weight "
                    "concentration before triggering a reset; a higher threshold intervenes sooner."
                ),
            )
        )
    with _d_col2:
        L_deg = int(
            st.slider(
                "Low-ratio detection window (Ldeg)",
                min_value=1,
                max_value=20,
                step=1,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_L_deg",
                    int(DEFAULT_SECTION_PARAMS["degeneracy"]["L_deg"]),
                ),
                help=(
                    "Sets how many consecutive low-ESS steps trigger degeneracy recovery. The "
                    "optimiser flags weight collapse only after ρ_t < ρ_min persists for L_deg steps "
                    "in a row. A higher value avoids false alarms from transient dips. A value of 1 "
                    "triggers recovery at the first sign of collapse."
                ),
            )
        )
    with _d_col3:
        L_reset = int(
            st.slider(
                "Recovery duration (Lreset)",
                min_value=1,
                max_value=50,
                step=1,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_L_reset",
                    int(DEFAULT_SECTION_PARAMS["degeneracy"]["L_reset"]),
                ),
                help=(
                    "Sets the duration (in steps) of the degeneracy recovery phase. During recovery, "
                    "steering is suppressed (λ_t forced to 0) so the sampler reverts to tempered "
                    "target-prior exploration over alive paths. Recovery is uniform only when β = 0. "
                    "A longer reset gives weights more time to re-diversify but delays the return to "
                    "targeted steering. A shorter reset resumes correction sooner at the risk of "
                    "immediate re-collapse."
                ),
            )
        )

    # ── MMR (Stage 2) ────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("**Final profile selection (MMR)**")
    _m_col1, _m_col2, _m_col3 = st.columns(3)
    with _m_col1:
        lambda_mmr = float(
            st.slider(
                "Relevance–diversity balance (λMMR)",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_lambda_mmr",
                    float(DEFAULT_SECTION_PARAMS["mmr"]["lambda_mmr"]),
                ),
                help=(
                    "Controls the relevance-vs-diversity trade-off in stage-2 MMR selection. At each "
                    "greedy step, the selector scores candidates as λMMR * Relevance − (1−λMMR) * "
                    "Redundancy − γMMR * ΔL². λ=1 picks profiles that best match the dominant target "
                    "composition. λ=0 maximises diversity relative to already-selected profiles. Only "
                    "used when stage 1 fails to meet tolerances at N and a surplus pool exists."
                ),
            )
        )
    with _m_col2:
        gamma_mmr = float(
            st.slider(
                "Population-balance penalty (γMMR)",
                min_value=0.1,
                max_value=10.0,
                step=0.1,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_gamma_mmr",
                    float(DEFAULT_SECTION_PARAMS["mmr"]["gamma_mmr"]),
                ),
                help=(
                    "Controls how strongly stage-2 selection penalises marginal count imbalance. "
                    "The ΔL² term measures the incremental squared-error increase from adding a "
                    "candidate to the selected set. A higher γMMR forces the selector to prioritise "
                    "marginal repair — choosing profiles that fill count deficits — over relevance "
                    "and diversity. A lower value relaxes count pressure, letting relevance and "
                    "diversity dominate."
                ),
            )
        )
    with _m_col3:
        log_epsilon = float(
            st.number_input(
                "Log safety constant (ε)",
                min_value=0.0,
                format="%.10f",
                step=1e-8,
                disabled=disabled,
                **_session_value_widget_kwargs(
                    "optimizer_log_epsilon",
                    float(DEFAULT_SECTION_PARAMS["mmr"]["log_epsilon"]),
                ),
                help=(
                    "A small constant added inside the log in the stage-2 relevance score to prevent "
                    "log(0). The relevance score sums log(τ(v) + ε) across all variables in a profile. "
                    "Leave at the default unless you observe NaN or -inf values in the stage-2 scoring "
                    "trace."
                ),
            )
        )

    return {
        "mode": mode,
        "value_defaults": {
            "steering_tolerance": steering_tolerance,
            "final_count_tolerance": (
                final_count_tolerance if count_gate_inputs_enabled else None
            ),
        },
        "steering": {
            "eta": eta,
            "kappa": kappa,
            "alpha": alpha,
            "beta": beta,
        },
        "termination": {
            "epsilon_inf": epsilon_inf,
            "epsilon_1": epsilon_1,
            "delta_inf": delta_inf if count_gate_inputs_enabled else None,
            "lookback_L": lookback_L,
            "epsilon_stall": epsilon_stall,
            "epsilon_S": epsilon_S,
            "T_max": T_max,
        },
        "degeneracy": {
            "rho_min": rho_min,
            "L_deg": L_deg,
            "L_reset": L_reset,
        },
        "mmr": {
            "lambda_mmr": lambda_mmr,
            "gamma_mmr": gamma_mmr,
            "log_epsilon": log_epsilon,
        },
    }


def _optimizer_widget_defaults() -> dict[str, Any]:
    """Return the complete widget state required by the stage settings panel."""
    return {
        "optimizer_mode": DEFAULT_SECTION_PARAMS["mode"],
        "optimizer_default_steering_tolerance": DEFAULT_SECTION_PARAMS["value_defaults"]["steering_tolerance"],
        "optimizer_default_final_count_tolerance": DEFAULT_SECTION_PARAMS["value_defaults"]["final_count_tolerance"],
        "optimizer_eta": DEFAULT_SECTION_PARAMS["steering"]["eta"],
        "optimizer_kappa": DEFAULT_SECTION_PARAMS["steering"]["kappa"],
        "optimizer_alpha": DEFAULT_SECTION_PARAMS["steering"]["alpha"],
        "optimizer_beta": DEFAULT_SECTION_PARAMS["steering"]["beta"],
        "optimizer_epsilon_inf": DEFAULT_SECTION_PARAMS["termination"]["epsilon_inf"],
        "optimizer_epsilon_1": DEFAULT_SECTION_PARAMS["termination"]["epsilon_1"],
        "optimizer_delta_inf": DEFAULT_SECTION_PARAMS["termination"]["delta_inf"],
        "optimizer_lookback_L": DEFAULT_SECTION_PARAMS["termination"]["lookback_L"],
        "optimizer_epsilon_stall": DEFAULT_SECTION_PARAMS["termination"]["epsilon_stall"],
        "optimizer_epsilon_S": DEFAULT_SECTION_PARAMS["termination"]["epsilon_S"],
        "optimizer_T_max": DEFAULT_SECTION_PARAMS["termination"]["T_max"],
        "optimizer_rho_min": DEFAULT_SECTION_PARAMS["degeneracy"]["rho_min"],
        "optimizer_L_deg": DEFAULT_SECTION_PARAMS["degeneracy"]["L_deg"],
        "optimizer_L_reset": DEFAULT_SECTION_PARAMS["degeneracy"]["L_reset"],
        "optimizer_lambda_mmr": DEFAULT_SECTION_PARAMS["mmr"]["lambda_mmr"],
        "optimizer_gamma_mmr": DEFAULT_SECTION_PARAMS["mmr"]["gamma_mmr"],
        "optimizer_log_epsilon": DEFAULT_SECTION_PARAMS["mmr"]["log_epsilon"],
    }


def _ensure_optimizer_parameter_widget_state() -> None:
    for key, default_value in _optimizer_widget_defaults().items():
        if key not in st.session_state:
            st.session_state[key] = copy.deepcopy(default_value)
        else:
            # Copying durable values interrupts Streamlit's widget-cleanup pass
            # when the corresponding control is not rendered on another page.
            st.session_state[key] = copy.deepcopy(st.session_state[key])


def _optimizer_slider(
    label: str,
    *,
    key: str,
    min_value: Any,
    max_value: Any,
    step: Any,
    disabled: bool,
    help_text: str,
    format: str | None = None,
    persist_when_hidden: bool = False,
) -> Any:
    widget_key = key
    if persist_when_hidden:
        widget_key = f"optimizer_advanced_widget_{key}"
        if widget_key not in st.session_state:
            st.session_state[widget_key] = copy.deepcopy(st.session_state[key])
    kwargs: dict[str, Any] = {
        "min_value": min_value,
        "max_value": max_value,
        "step": step,
        "disabled": disabled,
        "key": widget_key,
        "help": help_text,
    }
    if format is not None:
        kwargs["format"] = format
    value = st.slider(label, **kwargs)
    if persist_when_hidden:
        st.session_state[key] = copy.deepcopy(value)
    return value


def _optimizer_persistent_number_input(
    label: str,
    *,
    key: str,
    disabled: bool,
    **kwargs: Any,
) -> Any:
    return st.number_input(
        label,
        key=key,
        disabled=disabled,
        **kwargs,
    )


def _hidden_optimizer_mode() -> str:
    """Preserve the legacy mode contract without exposing its selector."""
    _ensure_optimizer_parameter_widget_state()
    mode = str(st.session_state.get("optimizer_mode") or DEFAULT_SECTION_PARAMS["mode"])
    if mode not in {"proportion_first", "strict_counts"}:
        mode = str(DEFAULT_SECTION_PARAMS["mode"])
        st.session_state.optimizer_mode = mode
    return mode


def _build_parameter_payload_panel(*, disabled: bool, mode: str) -> dict[str, Any]:
    """Render every active optimizer setting under its execution stage."""
    _ensure_optimizer_parameter_widget_state()
    count_gate_inputs_enabled = mode == "strict_counts"
    # Retain the hidden legacy threshold for imported strict-count settings.
    delta_inf = int(st.session_state.optimizer_delta_inf)

    st.markdown("**Optimizer settings**")
    st.markdown("**Stage 1 — Candidate generation**")
    st.caption("Generate viable candidates and match the target population proportions.")
    st.markdown("**Sampling adjustments**")
    sampling_col1, sampling_col2, sampling_col3 = st.columns(3)
    with sampling_col1:
        eta = float(
            _optimizer_slider(
                "Under-representation boost (η)",
                key="optimizer_eta",
                min_value=0.1,
                max_value=10.0,
                step=0.1,
                format="%.1f",
                disabled=disabled,
                help_text="Controls how aggressively under-represented values are boosted.",
            )
        )
    with sampling_col2:
        kappa = float(
            _optimizer_slider(
                "Over-representation penalty (κ)",
                key="optimizer_kappa",
                min_value=0.1,
                max_value=10.0,
                step=0.1,
                format="%.2f",
                disabled=disabled,
                help_text="Controls how strongly over-represented values are suppressed.",
            )
        )
    with sampling_col3:
        steering_tolerance = float(
            _optimizer_slider(
                "Steering tolerance (δ)",
                key="optimizer_default_steering_tolerance",
                min_value=0.0,
                max_value=0.5,
                step=0.01,
                disabled=disabled,
                help_text="Proportion cushion before corrective steering activates.",
            )
        )

    exploration_col1, exploration_col2 = st.columns(2)
    with exploration_col1:
        beta = float(
            _optimizer_slider(
                "Exploration bias (β)",
                key="optimizer_beta",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                disabled=disabled,
                help_text="Shapes target-prior exploration before steering dominates.",
            )
        )
    with exploration_col2:
        alpha = float(
            _optimizer_slider(
                "Steering sensitivity (α)",
                key="optimizer_alpha",
                min_value=1.0,
                max_value=100.0,
                step=1.0,
                disabled=disabled,
                help_text="Controls how quickly steering responds to aggregate imbalance.",
            )
        )

    st.divider()
    st.markdown("**Completion criteria**")
    completion_col1, completion_col2 = st.columns(2)
    with completion_col1:
        epsilon_inf = float(
            _optimizer_slider(
                "Maximum proportion error (ε∞)",
                key="optimizer_epsilon_inf",
                min_value=0.001,
                max_value=0.5,
                step=0.001,
                disabled=disabled,
                help_text="Worst per-value proportional error allowed for success.",
            )
        )
    with completion_col2:
        epsilon_1 = float(
            _optimizer_slider(
                "Average proportion error (ε₁)",
                key="optimizer_epsilon_1",
                min_value=0.001,
                max_value=0.5,
                step=0.001,
                disabled=disabled,
                help_text="Average proportional error allowed across all values.",
            )
        )

    st.divider()
    st.markdown("**Budget and stall detection**")
    budget_col1, budget_col2 = st.columns(2)
    with budget_col1:
        T_max = int(
            _optimizer_slider(
                "Maximum sampling steps (Tmax)",
                key="optimizer_T_max",
                min_value=100,
                max_value=20000,
                step=100,
                disabled=disabled,
                help_text="Hard step budget for Stage 1; it must be at least the population size.",
            )
        )
    with budget_col2:
        lookback_L = int(
            _optimizer_slider(
                "Stall-detection window (L)",
                key="optimizer_lookback_L",
                min_value=1,
                max_value=200,
                step=1,
                disabled=disabled,
                help_text="Number of steps used to detect stalled fit improvement.",
            )
        )

    stall_col1, stall_col2 = st.columns(2)
    with stall_col1:
        epsilon_stall = float(
            _optimizer_persistent_number_input(
                "Minimum fit improvement (εstall)",
                key="optimizer_epsilon_stall",
                min_value=0.0,
                step=0.0001,
                format="%.6f",
                disabled=disabled,
                help="Minimum worst-case fit improvement required over the stall window.",
            )
        )
    with stall_col2:
        epsilon_S = float(
            _optimizer_slider(
                "Minimum shortage improvement (εS)",
                key="optimizer_epsilon_S",
                min_value=0.0,
                max_value=5.0,
                step=0.1,
                disabled=disabled,
                help_text="Secondary stall threshold for shortage reduction.",
            )
        )

    st.divider()
    st.markdown("**Sampling-weight stability**")
    stability_col1, stability_col2, stability_col3 = st.columns(3)
    with stability_col1:
        rho_min = float(
            _optimizer_slider(
                "Minimum effective-sample ratio (ρmin)",
                key="optimizer_rho_min",
                min_value=0.01,
                max_value=1.0,
                step=0.01,
                disabled=disabled,
                help_text="Effective-sample-size floor used to detect weight collapse.",
            )
        )
    with stability_col2:
        L_deg = int(
            _optimizer_slider(
                "Low-ratio detection window (Ldeg)",
                key="optimizer_L_deg",
                min_value=1,
                max_value=20,
                step=1,
                disabled=disabled,
                help_text="Consecutive low-ratio steps required before recovery starts.",
            )
        )
    with stability_col3:
        L_reset = int(
            _optimizer_slider(
                "Recovery duration (Lreset)",
                key="optimizer_L_reset",
                min_value=1,
                max_value=50,
                step=1,
                disabled=disabled,
                help_text="Number of steps for which steering is suppressed during recovery.",
            )
        )

    st.divider()
    st.markdown("**Stage 2 — Final profile selection (MMR)**")
    st.caption(
        "Select the final population from the Stage 1 surplus pool. This stage runs only "
        "when Stage 1 needs MMR recovery. Lower λMMR favours categorical variety."
    )
    mmr_col1, mmr_col2 = st.columns(2)
    with mmr_col1:
        lambda_mmr = float(
            _optimizer_slider(
                "Relevance–diversity balance (λMMR)",
                key="optimizer_lambda_mmr",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                disabled=disabled,
                help_text=(
                    "Lower values favour different categorical profiles; higher values favour "
                    "categories with larger target population shares. MMR compares profile "
                    "categories, not narrative text, and selects from existing candidates."
                ),
            )
        )
    with mmr_col2:
        gamma_mmr = float(
            _optimizer_slider(
                "Population-balance penalty (γMMR)",
                key="optimizer_gamma_mmr",
                min_value=0.1,
                max_value=10.0,
                step=0.1,
                format="%.1f",
                disabled=disabled,
                help_text="Controls how strongly final selection repairs marginal imbalance.",
            )
        )

    log_epsilon = float(
        _optimizer_persistent_number_input(
            "Log safety constant (ε)",
            key="optimizer_log_epsilon",
            min_value=0.0,
            format="%.10f",
            step=1e-8,
            disabled=disabled,
            help="Small constant preventing log(0) in the MMR relevance score.",
        )
    )

    final_count_tolerance = int(
        st.session_state.optimizer_default_final_count_tolerance
    )
    return {
        "mode": mode,
        "value_defaults": {
            "steering_tolerance": steering_tolerance,
            "final_count_tolerance": (
                final_count_tolerance if count_gate_inputs_enabled else None
            ),
        },
        "steering": {
            "eta": eta,
            "kappa": kappa,
            "alpha": alpha,
            "beta": beta,
        },
        "termination": {
            "epsilon_inf": epsilon_inf,
            "epsilon_1": epsilon_1,
            "delta_inf": delta_inf if count_gate_inputs_enabled else None,
            "lookback_L": lookback_L,
            "epsilon_stall": epsilon_stall,
            "epsilon_S": epsilon_S,
            "T_max": T_max,
        },
        "degeneracy": {
            "rho_min": rho_min,
            "L_deg": L_deg,
            "L_reset": L_reset,
        },
        "mmr": {
            "lambda_mmr": lambda_mmr,
            "gamma_mmr": gamma_mmr,
            "log_epsilon": log_epsilon,
        },
    }


def _config_summary_dataframe(config: Any) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for variable_cfg in config.population.variables:
        for value_cfg in variable_cfg.values:
            rows.append(
                {
                    "variable": variable_cfg.variable,
                    "value": value_cfg.value,
                    "target_proportion": value_cfg.target_proportion,
                    "target_count": value_cfg.target_count,
                    "steering_tolerance": value_cfg.steering_tolerance,
                }
            )
    return pd.DataFrame(rows)


def _is_missing_dataframe_value(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def _session_run_id() -> str | None:
    run_payload = st.session_state.get("run_result_payload")
    if isinstance(run_payload, dict):
        run_id = run_payload.get("run_id")
        if run_id:
            return str(run_id)

    run_summary = st.session_state.get("run_result_summary")
    if isinstance(run_summary, dict):
        run_id = run_summary.get("run_id")
        if run_id:
            return str(run_id)

    run_state = st.session_state.get("run_result_state")
    run_id = getattr(run_state, "run_id", None)
    return str(run_id) if run_id else None


def _current_run_variable_names() -> list[str]:
    run_payload = st.session_state.get("run_result_payload")
    if isinstance(run_payload, dict):
        variable_rows = (
            run_payload.get("config", {})
            .get("population", {})
            .get("variables", [])
        )
        variable_names = [
            str(item.get("variable", f"path_{index}"))
            for index, item in enumerate(variable_rows)
            if isinstance(item, dict)
        ]
        if variable_names:
            return variable_names

    run_state = st.session_state.get("run_result_state")
    config = getattr(run_state, "config", None)
    population = getattr(config, "population", None)
    variables = list(getattr(population, "variables", ()) or ())
    return [
        str(getattr(variable, "variable", f"path_{index}"))
        for index, variable in enumerate(variables)
    ]


def _get_field_or_attr(value: Any, field_name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(field_name, default)
    return getattr(value, field_name, default)


def _coerce_path_tuple(raw_path: Any) -> tuple[str, ...] | None:
    if isinstance(raw_path, (list, tuple)):
        parts = [str(part).strip() for part in raw_path]
    elif isinstance(raw_path, str):
        text = raw_path.strip()
        if not text:
            return None
        parts = [part.strip() for part in text.split(" / ")]
    else:
        return None

    if not parts or any(part == "" for part in parts):
        return None
    return tuple(parts)


def _build_failure_raw_response_lookup_from_cache(
    cache_payload: Any,
) -> dict[tuple[str, ...], str]:
    if not isinstance(cache_payload, dict):
        return {}

    lookup: dict[tuple[str, ...], str] = {}
    for raw_path, raw_result in cache_payload.items():
        path = _coerce_path_tuple(raw_path)
        if path is None:
            continue

        if bool(_get_field_or_attr(raw_result, "accepted", default=False)):
            continue

        rule = _get_field_or_attr(raw_result, "rule", default=None)
        reason = _get_field_or_attr(rule, "reason", default=None)
        if str(reason or "") != _LLM_FAILURE_SENTINEL:
            continue

        raw_response = _get_field_or_attr(raw_result, "raw_response", default=None)
        if raw_response is None:
            continue

        raw_response_text = str(raw_response)
        if not raw_response_text.strip():
            continue
        lookup[path] = raw_response_text

    return lookup


def _load_failure_raw_response_lookup(run_id: str | None) -> dict[tuple[str, ...], str]:
    if not run_id:
        return {}

    store = FileStore()
    lookup: dict[tuple[str, ...], str] = {}

    try:
        checkpoint_payload = store.load_checkpoint(run_id)
    except Exception:
        checkpoint_payload = None

    if (
        isinstance(checkpoint_payload, tuple)
        and len(checkpoint_payload) == 2
    ):
        _, agent_cache = checkpoint_payload
        lookup.update(_build_failure_raw_response_lookup_from_cache(agent_cache))

    try:
        global_cache = store.load_cache()
    except Exception:
        global_cache = {}

    for path, raw_response in _build_failure_raw_response_lookup_from_cache(global_cache).items():
        lookup.setdefault(path, raw_response)

    return lookup


def _get_failure_raw_response_lookup(
    run_id: str | None,
) -> dict[tuple[str, ...], str]:
    if not run_id:
        return {}

    cached_lookups = st.session_state.get("failure_raw_response_lookup_cache")
    if not isinstance(cached_lookups, dict):
        cached_lookups = {}

    if run_id not in cached_lookups:
        cached_lookups[run_id] = _load_failure_raw_response_lookup(run_id)
        st.session_state.failure_raw_response_lookup_cache = cached_lookups

    cached_lookup = cached_lookups.get(run_id, {})
    return cached_lookup if isinstance(cached_lookup, dict) else {}


def _is_llm_failure_sentinel(value: Any) -> bool:
    return str(value or "").strip() == _LLM_FAILURE_SENTINEL


def _row_contains_llm_failure_sentinel(row: pd.Series) -> bool:
    return any(_is_llm_failure_sentinel(value) for value in row.tolist())


def _resolve_row_path(
    row: pd.Series,
    variable_names: list[str],
) -> tuple[str, ...] | None:
    source_path = _coerce_path_tuple(row.get("source_path"))
    if source_path is not None:
        return source_path

    if not variable_names:
        return None

    path_parts: list[str] = []
    for variable_name in variable_names:
        if variable_name not in row.index:
            return None
        raw_value = row[variable_name]
        if _is_missing_dataframe_value(raw_value):
            return None
        value = str(raw_value).strip()
        if not value:
            return None
        path_parts.append(value)

    return tuple(path_parts) if path_parts else None


def _resolve_failure_content_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    if dataframe.empty:
        return dataframe

    if not any(_row_contains_llm_failure_sentinel(row) for _, row in dataframe.iterrows()):
        return dataframe

    run_id = _session_run_id()
    failure_lookup = _get_failure_raw_response_lookup(run_id)
    variable_names = _current_run_variable_names()
    resolved_df = dataframe.copy()

    for row_index, row in resolved_df.iterrows():
        if not _row_contains_llm_failure_sentinel(row):
            continue

        path = _resolve_row_path(row, variable_names)
        replacement = failure_lookup.get(path) if path is not None else None
        if replacement is None or not str(replacement).strip():
            replacement = _LLM_FAILURE_FALLBACK

        for column_name in resolved_df.columns:
            if _is_llm_failure_sentinel(resolved_df.at[row_index, column_name]):
                resolved_df.at[row_index, column_name] = replacement

    return resolved_df


def _streamlit_safe_dataframe(data: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
    dataframe = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if dataframe.empty:
        return dataframe

    safe_df = dataframe.copy()
    for column_name in safe_df.columns:
        series = safe_df[column_name]
        needs_stringify = False
        for value in series.tolist():
            if _is_missing_dataframe_value(value) or isinstance(value, bool):
                continue
            if isinstance(value, Integral) and not (_ARROW_INT64_MIN <= int(value) <= _ARROW_INT64_MAX):
                needs_stringify = True
                break
        if needs_stringify:
            safe_df[column_name] = series.map(
                lambda value: None if _is_missing_dataframe_value(value) else str(value)
            )
    return safe_df


def _render_dataframe(data: pd.DataFrame | list[dict[str, Any]], **kwargs: Any) -> None:
    dataframe = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    st.dataframe(
        _streamlit_safe_dataframe(_resolve_failure_content_dataframe(dataframe)),
        **kwargs,
    )


def _profiles_dataframe(run_payload: dict[str, Any]) -> pd.DataFrame:
    profiles = list(run_payload.get("profiles", []) or [])
    variable_rows = run_payload.get("config", {}).get("population", {}).get("variables", [])
    variable_names = [
        str(item.get("variable", f"path_{index}"))
        for index, item in enumerate(variable_rows)
    ]

    rows: list[dict[str, Any]] = []
    for index, profile in enumerate(profiles):
        row: dict[str, Any] = {
            "profile_index": index,
            "step_accepted": profile.get("step_accepted"),
            "raw_response": profile.get("raw_response"),
            "narrative_json": json.dumps(profile.get("narrative", {}), ensure_ascii=False),
        }
        for value_index, value in enumerate(list(profile.get("path", []) or [])):
            column_name = variable_names[value_index] if value_index < len(variable_names) else f"path_{value_index}"
            row[column_name] = value
        rows.append(row)
    return pd.DataFrame(rows)


def _pruning_log_dataframe(run_payload: dict[str, Any]) -> pd.DataFrame:
    pruning_log = list(run_payload.get("pruning_log", []) or [])
    variable_rows = run_payload.get("config", {}).get("population", {}).get("variables", [])
    variable_names = [
        str(item.get("variable", f"var_{index}"))
        for index, item in enumerate(variable_rows)
    ]

    rows: list[dict[str, Any]] = []
    for index, rule in enumerate(pruning_log):
        assignments = list(rule.get("assignments", []) or [])
        assignment_map = {str(pair[0]): str(pair[1]) for pair in assignments if isinstance(pair, list) and len(pair) == 2}

        killed_combo = ", ".join(
            f"{var}={val}" for var, val in (
                (str(pair[0]), str(pair[1]))
                for pair in assignments
                if isinstance(pair, list) and len(pair) == 2
            )
        )

        source_path_raw = rule.get("source_path")
        if source_path_raw is not None and isinstance(source_path_raw, list):
            source_path = " / ".join(str(v) for v in source_path_raw)
        else:
            source_path = ""

        row: dict[str, Any] = {
            "rule_index": index,
            "step_found": rule.get("step_found"),
            "reason": rule.get("reason") or "",
            "n_constraints": len(assignment_map),
            "killed_combo": killed_combo,
            "source_path": source_path,
        }
        for var_name in variable_names:
            row[var_name] = assignment_map.get(var_name, "")
        rows.append(row)

    return pd.DataFrame(rows)


def _lock_optimizer_setup(raw_input: dict[str, Any]) -> None:
    try:
        config = process(raw_input)
    except DigestorValidationError as exc:
        st.session_state.optimizer_validation_errors = list(exc.errors)
    else:
        st.session_state.optimizer_validation_errors = []
        st.session_state.optimizer_locked = True
        st.session_state.optimizer_locked_payload = raw_input
        st.session_state.optimizer_locked_config = config
        _queue_profile_toast("Population sampling setup locked", ":material/lock:")


def _on_profile_order_agent_type_change() -> None:
    if st.session_state.get("rule_designer_analyzed") or st.session_state.get(
        "rule_designer_confirmed"
    ):
        _reset_rule_designer_analysis_state()


def render_profile_order_identity_section() -> None:
    ensure_profile_ui_session_state()
    editing_id = st.session_state.get("profile_order_editing_id")
    _render_section_header(
        "Agent population configuration",
        badge=f"Editing {editing_id}" if editing_id else None,
        badge_color="blue",
        badge_icon=":material/edit:",
    )
    with st.container(border=True):
        st.text_input(
            "Agent type",
            key="profile_order_agent_type",
            disabled=bool(st.session_state.run_in_progress),
            on_change=_on_profile_order_agent_type_change,
            help=(
                "Assigns an agent type to every profile generated from this "
                "configuration. Agent type is not included as a sampled "
                "profile variable."
            ),
        )


def _profile_order_population(order: dict[str, Any]) -> int:
    try:
        return int(
            order["requirements"]["optimizer_input"]["population"]["N"]
        )
    except (KeyError, TypeError, ValueError):
        return 0


def _next_profile_order_id() -> str:
    next_number = max(1, int(st.session_state.profile_order_next_number or 1))
    used = {
        str(order.get("order_id"))
        for order in list(st.session_state.profile_orders or [])
    }
    while f"O{next_number}" in used:
        next_number += 1
    return f"O{next_number}"


def _current_profile_order(*, order_id: str) -> dict[str, Any]:
    if not st.session_state.optimizer_locked:
        raise ProfileOrderError("Lock Optimizer Setup before saving an order")
    if not st.session_state.viability_contract_locked:
        raise ProfileOrderError("Lock the Viability contract before saving an order")
    if not st.session_state.rule_review_contract_locked:
        raise ProfileOrderError("Lock the Rule-review contract before saving an order")
    if not st.session_state.builder_contract_locked:
        raise ProfileOrderError("Lock the Builder contract before saving an order")
    if not st.session_state.rule_designer_confirmed:
        raise ProfileOrderError("Confirm the pre-run rules before saving an order")
    # Revalidate the raw input and confirmed rules at the atomic save boundary.
    config = process(copy.deepcopy(st.session_state.optimizer_locked_payload))
    rules = parse_predefined_pruning_rules(
        list(st.session_state.rule_designer_confirmed_rules or []), config
    )
    simulate_predefined_pruning_rules(rules, config)
    return build_profile_order(
        order_id=order_id,
        agent_type=normalize_order_agent_type(
            st.session_state.get("profile_order_agent_type")
        ),
        optimizer_input=copy.deepcopy(st.session_state.optimizer_locked_payload),
        viability_contract=copy.deepcopy(
            st.session_state.viability_contract_locked_payload
        ),
        rule_review_contract=copy.deepcopy(
            st.session_state.rule_review_contract_locked_payload
        ),
        builder_contract=copy.deepcopy(
            st.session_state.builder_contract_locked_payload
        ),
        confirmed_pruning_rules=_canonical_rule_payloads(rules),
    )


def _clear_profile_order_composer() -> None:
    st.session_state.profile_order_editing_id = None
    st.session_state.profile_order_agent_type = ""
    st.session_state.optimizer_locked = False
    st.session_state.optimizer_locked_payload = None
    st.session_state.optimizer_locked_config = None
    st.session_state.optimizer_validation_errors = []
    st.session_state.viability_contract_locked = False
    st.session_state.viability_contract_locked_payload = None
    st.session_state.viability_contract_validation_error = None
    st.session_state.rule_review_contract_locked = False
    st.session_state.rule_review_contract_locked_payload = None
    st.session_state.rule_review_contract_validation_error = None
    st.session_state.builder_contract_locked = False
    st.session_state.builder_contract_locked_payload = None
    st.session_state.builder_contract_validation_error = None
    _reset_rule_designer_analysis_state()


def _save_profile_order() -> None:
    try:
        editing_id = st.session_state.get("profile_order_editing_id")
        order_id = str(editing_id or _next_profile_order_id())
        candidate = _current_profile_order(order_id=order_id)
        current_orders = copy.deepcopy(list(st.session_state.profile_orders or []))
        duplicate = next(
            (
                order
                for order in current_orders
                if order["agent_type"].casefold() == candidate["agent_type"].casefold()
                and order["order_id"] != order_id
            ),
            None,
        )
        if duplicate is not None:
            raise ProfileOrderError(
                f"agent_type {candidate['agent_type']!r} is already owned by "
                f"{duplicate['order_id']}"
            )
        if editing_id:
            replaced = False
            for index, existing in enumerate(current_orders):
                if existing["order_id"] == order_id:
                    current_orders[index] = candidate
                    replaced = True
                    break
            if not replaced:
                raise ProfileOrderError(f"Saved order {order_id} no longer exists")
        else:
            current_orders.append(candidate)
            st.session_state.profile_order_next_number = int(order_id[1:]) + 1
        st.session_state.profile_orders = current_orders
        st.session_state.profile_order_error = None
        _queue_profile_toast(
            "Population configuration updated"
            if editing_id
            else "Population configuration saved"
        )
        _clear_profile_order_composer()
    except Exception as exc:
        st.session_state.profile_order_error = str(exc)


def _hydrate_profile_order(order_id: str) -> None:
    order = next(
        (
            copy.deepcopy(item)
            for item in list(st.session_state.profile_orders or [])
            if item.get("order_id") == order_id
        ),
        None,
    )
    if order is None:
        st.session_state.profile_order_error = f"Saved order {order_id} was not found"
        return
    requirements = order["requirements"]
    optimizer_input = copy.deepcopy(requirements["optimizer_input"])
    try:
        config = process(optimizer_input)
        rules = parse_predefined_pruning_rules(
            requirements["confirmed_pruning_rules"], config
        )
        simulate_predefined_pruning_rules(rules, config)
    except Exception as exc:
        st.session_state.profile_order_error = str(exc)
        return
    st.session_state.profile_order_editing_id = order_id
    st.session_state.profile_order_agent_type = order["agent_type"]
    st.session_state.optimizer_locked_payload = optimizer_input
    st.session_state.optimizer_locked_config = config
    st.session_state.optimizer_locked = True
    st.session_state.optimizer_population_size = int(config.population.N)
    st.session_state.optimizer_marginals_rows = pd.DataFrame(
        [
            {
                "variable": variable.variable,
                "value": value.value,
                "proportion": value.target_proportion,
            }
            for variable in config.population.variables
            for value in variable.values
        ],
        columns=OPTIMIZER_MARGINAL_COLUMNS,
    )
    parameters = optimizer_input.get("parameters", {})
    value_defaults = parameters.get("value_defaults", {})
    steering = parameters.get("steering", {})
    termination = parameters.get("termination", {})
    degeneracy = parameters.get("degeneracy", {})
    mmr = parameters.get("mmr", {})
    widget_values = {
        "optimizer_mode": parameters.get("mode", "proportion_first"),
        "optimizer_default_steering_tolerance": value_defaults.get(
            "steering_tolerance"
        ),
        "optimizer_default_final_count_tolerance": value_defaults.get(
            "final_count_tolerance"
        ),
        "optimizer_eta": steering.get("eta"),
        "optimizer_kappa": steering.get("kappa"),
        "optimizer_alpha": steering.get("alpha"),
        "optimizer_beta": steering.get("beta"),
        "optimizer_epsilon_inf": termination.get("epsilon_inf"),
        "optimizer_epsilon_1": termination.get("epsilon_1"),
        "optimizer_delta_inf": termination.get("delta_inf"),
        "optimizer_lookback_L": termination.get("lookback_L"),
        "optimizer_epsilon_stall": termination.get("epsilon_stall"),
        "optimizer_epsilon_S": termination.get("epsilon_S"),
        "optimizer_T_max": termination.get("T_max"),
        "optimizer_rho_min": degeneracy.get("rho_min"),
        "optimizer_L_deg": degeneracy.get("L_deg"),
        "optimizer_L_reset": degeneracy.get("L_reset"),
        "optimizer_lambda_mmr": mmr.get("lambda_mmr"),
        "optimizer_gamma_mmr": mmr.get("gamma_mmr"),
        "optimizer_log_epsilon": mmr.get("log_epsilon"),
    }
    for key, value in widget_values.items():
        if value is not None:
            st.session_state[key] = copy.deepcopy(value)
    st.session_state.viability_contract_locked_payload = copy.deepcopy(
        requirements["viability_contract"]
    )
    _vc = requirements["viability_contract"] or {}
    st.session_state.viability_contract_task = str(
        ((_vc.get("draft") or {}).get("task", "")) or _vc.get("task", "")
    )
    st.session_state.viability_contract_locked = True
    st.session_state.rule_review_contract_locked_payload = copy.deepcopy(
        requirements["rule_review_contract"]
    )
    _rc = requirements["rule_review_contract"] or {}
    st.session_state.rule_review_contract_task = str(
        ((_rc.get("draft") or {}).get("task", "")) or _rc.get("task", "")
    )
    st.session_state.rule_review_contract_locked = True
    st.session_state.builder_contract_locked_payload = copy.deepcopy(
        requirements["builder_contract"]
    )
    _bc = requirements["builder_contract"] or {}
    st.session_state.builder_contract_task = str(
        ((_bc.get("draft") or {}).get("task", "")) or _bc.get("task", "")
    )
    st.session_state.builder_contract_locked = True
    st.session_state.rule_designer_draft_rules = _canonical_rule_payloads(rules)
    st.session_state.rule_designer_confirmed_rules = _canonical_rule_payloads(rules)
    st.session_state.rule_designer_analyzed = True
    st.session_state.rule_designer_confirmed = True
    st.session_state.profile_order_error = None


def _delete_profile_order(order_id: str) -> None:
    st.session_state.profile_orders = [
        copy.deepcopy(order)
        for order in list(st.session_state.profile_orders or [])
        if order.get("order_id") != order_id
    ]
    if st.session_state.get("profile_order_editing_id") == order_id:
        _clear_profile_order_composer()


def _move_profile_order(order_id: str, offset: int) -> None:
    orders = copy.deepcopy(list(st.session_state.profile_orders or []))
    index = next(
        (position for position, order in enumerate(orders) if order.get("order_id") == order_id),
        None,
    )
    if index is None:
        return
    target = index + int(offset)
    if target < 0 or target >= len(orders):
        return
    orders[index], orders[target] = orders[target], orders[index]
    st.session_state.profile_orders = orders


def render_profile_orders_section() -> None:
    ensure_profile_ui_session_state()
    orders = list(st.session_state.profile_orders or [])
    _render_section_header(
        "Saved population configurations",
        badge="Ready" if orders else "Unavailable",
        badge_color="green" if orders else "orange",
        badge_icon=":material/check_circle:" if orders else ":material/lock:",
    )
    running = bool(st.session_state.run_in_progress)
    with st.container(border=True):
        editing = bool(st.session_state.get("profile_order_editing_id"))
        button_cols = st.columns(3)
        button_cols[0].button(
            "Update selected configuration" if editing else "Save new configuration",
            key="save_profile_order_btn",
            disabled=running,
            on_click=_save_profile_order,
            width="stretch",
        )
        button_cols[1].button(
            "Clear configuration",
            key="clear_profile_order_composer_btn",
            disabled=running,
            on_click=_clear_profile_order_composer,
            width="stretch",
        )
        if st.session_state.profile_order_error:
            st.error(st.session_state.profile_order_error)

        if not orders:
            st.caption(
                "Save at least one complete configuration before running the Profile Builder."
            )
            return
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Position": position,
                        "Configuration": order["order_id"],
                        "Agent type": order["agent_type"],
                        "Population size": _profile_order_population(order),
                        "Status": "Ready",
                    }
                    for position, order in enumerate(orders, start=1)
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"{len(orders)} configurations · "
            f"{sum(_profile_order_population(order) for order in orders)} total agents"
        )
        for position, order in enumerate(orders):
            cols = st.columns([2, 1, 1, 1, 1])
            cols[0].markdown(
                f"**{order['order_id']} · {order['agent_type']}**"
            )
            cols[1].button(
                "Edit",
                key=f"edit_profile_order_{order['order_id']}",
                disabled=running,
                on_click=_hydrate_profile_order,
                args=(order["order_id"],),
            )
            cols[2].button(
                "↑",
                key=f"move_up_profile_order_{order['order_id']}",
                disabled=running or position == 0,
                on_click=_move_profile_order,
                args=(order["order_id"], -1),
            )
            cols[3].button(
                "↓",
                key=f"move_down_profile_order_{order['order_id']}",
                disabled=running or position == len(orders) - 1,
                on_click=_move_profile_order,
                args=(order["order_id"], 1),
            )
            cols[4].button(
                "Delete",
                key=f"delete_profile_order_{order['order_id']}",
                disabled=running,
                on_click=_delete_profile_order,
                args=(order["order_id"],),
            )


def render_optimizer_setup_section() -> Any | None:
    ensure_profile_ui_session_state()
    _ensure_optimizer_marginals_state()

    locked = bool(st.session_state.optimizer_locked)
    _render_section_header(
        "Population sampling setup",
        badge="Locked" if locked else None,
    )
    with st.container(border=True):
        N = int(
            st.number_input(
                "Population Size (N)",
                min_value=1,
                value=100,
                step=1,
                disabled=locked,
                key="optimizer_population_size",
            )
        )

        st.caption("Target population proportions")
        st.caption(
            "Upload a CSV or XLSX file containing the columns variable, value, "
            "and proportion."
        )
        uploaded_marginals = st.file_uploader(
            "Upload target proportions",
            type=["csv", "xlsx"],
            disabled=locked,
            key="optimizer_marginals_uploader",
        )
        if not locked:
            _handle_optimizer_marginals_upload(uploaded_marginals)

        if st.session_state.optimizer_marginals_upload_error:
            st.error(st.session_state.optimizer_marginals_upload_error)
        elif st.session_state.optimizer_marginals_upload_status:
            st.badge("Imported", color="green", icon=":material/upload_file:")
            st.caption(st.session_state.optimizer_marginals_upload_status)

        if st.session_state.optimizer_marginals_ignored_columns:
            st.caption(
                "Ignored uploaded columns: "
                + ", ".join(str(column_name) for column_name in st.session_state.optimizer_marginals_ignored_columns)
            )

        rows_df = st.data_editor(
            st.session_state.optimizer_marginals_rows,
            num_rows="dynamic",
            disabled=locked,
            key="optimizer_marginals_editor",
            width='stretch',
        )
        rows_df = _standardise_optimizer_rows_df(rows_df)
        st.session_state.optimizer_marginals_rows = rows_df.copy()

        mode = _hidden_optimizer_mode()
        parameters = _build_parameter_payload_panel(disabled=locked, mode=mode)
        raw_input = _build_optimizer_raw_input(N, rows_df, parameters)

        if st.session_state.optimizer_validation_errors:
            for error_text in list(st.session_state.optimizer_validation_errors):
                st.error(error_text)

        if not locked:
            st.button(
                "Lock Optimizer Setup",
                key="lock_optimizer_setup_btn",
                on_click=_lock_optimizer_setup,
                args=(raw_input,),
                width='stretch',
            )
        else:
            st.button(
                "Unlock Optimizer Setup",
                key="unlock_optimizer_setup_btn",
                on_click=_unlock_optimizer_setup,
                width='stretch',
                disabled=bool(st.session_state.run_in_progress),
            )
            _render_dataframe(
                _config_summary_dataframe(st.session_state.optimizer_locked_config),
                width='stretch',
            )

    return st.session_state.optimizer_locked_config


def _render_viability_contract_editor() -> dict[str, Any] | None:
    ensure_profile_ui_session_state()

    if not st.session_state.optimizer_locked:
        _render_unavailable(
            "Lock Population sampling setup before authoring viability instructions."
        )
        return None

    locked = bool(st.session_state.viability_contract_locked)

    with st.container(border=True):
        uploaded_contract = st.file_uploader(
            "Import existing instructions",
            type=["md", "txt"],
            disabled=locked,
            key="viability_contract_uploader",
        )
        if uploaded_contract is not None and not locked:
            parsed = _parse_canonical_profile_contract(uploaded_contract.getvalue().decode("utf-8"))
            if parsed is None:
                st.error("Imported contract is not in the canonical viability-contract format.")
            else:
                st.session_state.viability_contract_task = parsed["task"]
                st.badge("Imported", color="green", icon=":material/upload_file:")

        st.text_area(
            "System instructions and response format (read-only)",
            value=VIABILITY_SYSTEM_MESSAGE.strip(),
            height=210,
            disabled=True,
            key="viability_contract_system_text",
        )

        task_text = st.text_area(
            "Task instructions",
            value=str(st.session_state.get("viability_contract_task", "") or DEFAULT_VIABILITY_TASK),
            height=160,
            disabled=locked,
            key="viability_contract_task",
        )

        compiled_markdown = _build_viability_contract_markdown(task_text)
        runtime_preview_markdown = _build_viability_contract_runtime_preview(task_text)
        st.text_area(
            "Instructions preview (read-only)",
            value=compiled_markdown,
            height=180,
            disabled=True,
            key="viability_contract_preview",
        )
        st.text_area(
            "Complete prompt preview (read-only)",
            value=runtime_preview_markdown,
            height=220,
            disabled=True,
            key="viability_contract_runtime_preview",
        )

        if not locked:
            if st.session_state.viability_contract_validation_error:
                st.error(st.session_state.viability_contract_validation_error)
            st.button(
                "Lock viability instructions",
                key="lock_viability_contract_btn",
                on_click=_lock_viability_contract,
                args=(task_text, compiled_markdown, runtime_preview_markdown),
                width='stretch',
            )
            if st.session_state.viability_contract_validation_error:
                st.error(st.session_state.viability_contract_validation_error)
        else:
            st.button(
                "Edit viability instructions",
                key="unlock_viability_contract_btn",
                on_click=_unlock_viability_contract,
                width='stretch',
                disabled=bool(st.session_state.run_in_progress),
            )
            st.badge("Locked", color="green", icon=":material/lock:")

    return st.session_state.viability_contract_locked_payload


def _render_rule_review_contract_editor() -> dict[str, Any] | None:
    ensure_profile_ui_session_state()

    if not st.session_state.optimizer_locked:
        _render_unavailable(
            "Lock Population sampling setup before authoring rule-review instructions."
        )
        return None

    locked = bool(st.session_state.rule_review_contract_locked)

    with st.container(border=True):
        uploaded_contract = st.file_uploader(
            "Import existing instructions",
            type=["md", "txt"],
            disabled=locked,
            key="rule_review_contract_uploader",
        )
        if uploaded_contract is not None and not locked:
            parsed = _parse_canonical_profile_contract(uploaded_contract.getvalue().decode("utf-8"))
            if parsed is None:
                st.error("Imported contract is not in the canonical rule-review-contract format.")
            else:
                st.session_state.rule_review_contract_task = parsed["task"]
                st.badge("Imported", color="green", icon=":material/upload_file:")

        st.text_area(
            "System instructions and response format (read-only)",
            value=RULE_DESIGNER_SYSTEM_MESSAGE.strip(),
            height=210,
            disabled=True,
            key="rule_review_contract_system_text",
        )

        task_text = st.text_area(
            "Task instructions",
            value=str(st.session_state.get("rule_review_contract_task", "") or DEFAULT_RULE_DESIGNER_TASK),
            height=160,
            disabled=locked,
            key="rule_review_contract_task",
        )

        compiled_markdown = _build_rule_review_contract_markdown(task_text)
        runtime_preview_markdown = _build_rule_review_contract_runtime_preview(task_text)
        st.text_area(
            "Instructions preview (read-only)",
            value=compiled_markdown,
            height=180,
            disabled=True,
            key="rule_review_contract_preview",
        )
        st.text_area(
            "Complete prompt preview (read-only)",
            value=runtime_preview_markdown,
            height=220,
            disabled=True,
            key="rule_review_contract_runtime_preview",
        )

        if not locked:
            if st.session_state.rule_review_contract_validation_error:
                st.error(st.session_state.rule_review_contract_validation_error)
            st.button(
                "Lock rule-review instructions",
                key="lock_rule_review_contract_btn",
                on_click=_lock_rule_review_contract,
                args=(task_text, compiled_markdown, runtime_preview_markdown),
                width='stretch',
            )
            if st.session_state.rule_review_contract_validation_error:
                st.error(st.session_state.rule_review_contract_validation_error)
        else:
            st.button(
                "Edit rule-review instructions",
                key="unlock_rule_review_contract_btn",
                on_click=_unlock_rule_review_contract,
                width='stretch',
                disabled=bool(st.session_state.run_in_progress),
            )
            st.badge("Locked", color="green", icon=":material/lock:")

    return st.session_state.rule_review_contract_locked_payload


def _canonical_rule_payloads(rules: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "assignments": [
                {"variable": str(variable), "value": str(value)}
                for variable, value in rule.assignments
            ],
            "reason": str(rule.reason or ""),
        }
        for rule in rules or []
    ]


def _rule_designer_marginals_csv(config: Any | None = None) -> str:
    config = config or st.session_state.optimizer_locked_config
    rows = [
        {
            "variable": str(variable.variable),
            "value": str(value.value),
            "proportion": float(value.target_proportion),
        }
        for variable in config.population.variables
        for value in variable.values
    ]
    return pd.DataFrame(rows, columns=["variable", "value", "proportion"]).to_csv(index=False)


def _make_rule_designer_agent(
    descriptor: dict[str, Any] | None = None,
) -> PreStepRuleDesignerAgent:
    descriptor = copy.deepcopy(
        descriptor
        if descriptor is not None
        else (st.session_state.rule_designer_llm_config_locked or {})
    )
    return PreStepRuleDesignerAgent(
        descriptor["provider"],
        descriptor["model"],
        request_timeout=int(descriptor.get("timeout", 120)),
        request_kwargs=dict(descriptor.get("request_kwargs", {}) or {}),
        agent_type=normalize_order_agent_type(
            st.session_state.get("profile_order_agent_type")
        ),
        max_parse_retries=1,
    )


def _run_rule_designer_analysis() -> None:
    """Run one fresh, complete rule analysis with no conversation history."""
    if not st.session_state.optimizer_locked:
        _reset_rule_designer_analysis_state()
        st.session_state.rule_designer_error = "Lock Optimizer Setup before analyzing rules."
        return
    if not st.session_state.rule_designer_llm_locked:
        _reset_rule_designer_analysis_state()
        st.session_state.rule_designer_error = "Lock the Rule Designer LLM before analyzing rules."
        return
    if not st.session_state.rule_review_contract_locked:
        _reset_rule_designer_analysis_state()
        st.session_state.rule_designer_error = (
            "Lock the Rule-review contract before analyzing rules."
        )
        return

    config_snapshot = copy.deepcopy(st.session_state.optimizer_locked_config)
    descriptor_snapshot = copy.deepcopy(
        st.session_state.rule_designer_llm_config_locked or {}
    )
    marginals_csv = _rule_designer_marginals_csv(config_snapshot)
    _reset_rule_designer_analysis_state()

    try:
        agent = _make_rule_designer_agent(descriptor_snapshot)
        rule_review_contract_md = str(
            (st.session_state.rule_review_contract_locked_payload or {}).get(
                "compiled_markdown", ""
            )
            or ""
        )
        result = agent.analyze_rules(
            marginals_csv=marginals_csv,
            rule_review_contract=rule_review_contract_md,
        )
        parsed_rules = parse_predefined_pruning_rules(
            result.rules, config_snapshot
        )
        _audit_rows, unsupported = audit_predefined_pruning_rules(
            parsed_rules, config_snapshot
        )
    except Exception as exc:
        st.session_state.rule_designer_error = str(exc)
        return

    st.session_state.rule_designer_draft_rules = _canonical_rule_payloads(parsed_rules)
    st.session_state.rule_designer_zero_support_values = list(unsupported)
    st.session_state.rule_designer_analyzed = True
    st.session_state.rule_designer_last_raw_response = result.raw_response


def _confirm_rule_designer_rules() -> None:
    try:
        rules = parse_predefined_pruning_rules(
            list(st.session_state.rule_designer_draft_rules or []),
            st.session_state.optimizer_locked_config,
        )
        _audit_rows, unsupported = audit_predefined_pruning_rules(
            rules, st.session_state.optimizer_locked_config
        )
    except Exception as exc:
        st.session_state.rule_designer_error = str(exc)
        return
    st.session_state.rule_designer_error = None
    st.session_state.rule_designer_confirmed_rules = _canonical_rule_payloads(rules)
    st.session_state.rule_designer_zero_support_values = list(unsupported)
    st.session_state.rule_designer_confirmed = True
    _queue_profile_toast("Viability rules locked", ":material/lock:")
    _clear_run_state()


def _unlock_rule_designer_rules() -> None:
    st.session_state.rule_designer_confirmed = False
    st.session_state.rule_designer_confirmed_rules = None
    _clear_run_state()


def _render_rule_designer_analysis_block() -> None:
    ready = bool(
        st.session_state.optimizer_locked
        and st.session_state.rule_designer_llm_locked
        and st.session_state.rule_review_contract_locked
    )
    confirmed = bool(st.session_state.rule_designer_confirmed)

    if not ready:
        _render_unavailable(
            "Lock the rule-review instructions and Rule Designer LLM to analyze rules."
        )

    if st.button(
        "Review viability rules",
        key="rule_designer_analyze_btn",
        disabled=(not ready) or confirmed or bool(st.session_state.run_in_progress),
        width="stretch",
    ):
        with st.spinner("Detecting impossible logic…"):
            _run_rule_designer_analysis()

    analyzed = bool(st.session_state.rule_designer_analyzed)

    if st.session_state.rule_designer_error:
        st.error(st.session_state.rule_designer_error)

    unsupported = list(
        st.session_state.rule_designer_zero_support_values or []
    )
    if unsupported:
        st.badge(
            "Marginal conflict",
            color="orange",
            icon=":material/warning:",
        )
        st.caption(
            "These rules remove all support for positive-target values: "
            + ", ".join(unsupported)
            + ". Confirmation is allowed, but the requested marginals may be infeasible."
        )

    audit_rows: list[dict[str, Any]] = []
    if analyzed and st.session_state.optimizer_locked:
        try:
            draft_rules = parse_predefined_pruning_rules(
                list(st.session_state.rule_designer_draft_rules or []),
                st.session_state.optimizer_locked_config,
            )
            audit_rows, _unsupported = audit_predefined_pruning_rules(
                draft_rules, st.session_state.optimizer_locked_config
            )
        except Exception as exc:
            st.session_state.rule_designer_error = str(exc)
            audit_rows = []

    _render_dataframe(pd.DataFrame(audit_rows, columns=[
        "rule_number", "rule_expression", "n_constraints", "reason",
        "paths_removed", "paths_remaining",
    ]), width="stretch")

    if not confirmed:
        st.button(
            "Confirm viability rules",
            key="rule_designer_confirm_btn",
            disabled=(not analyzed) or bool(st.session_state.run_in_progress),
            on_click=_confirm_rule_designer_rules,
            width="stretch",
        )
    else:
        st.button(
            "Edit viability rules",
            key="rule_designer_unlock_btn",
            disabled=bool(st.session_state.run_in_progress),
            on_click=_unlock_rule_designer_rules,
            width="stretch",
        )
        st.badge("Locked", color="green", icon=":material/lock:")


def render_viability_contract_section() -> None:
    ensure_profile_ui_session_state()
    if not st.session_state.optimizer_locked:
        _render_section_header(
            "Viability rules and instructions",
            badge="Unavailable",
            badge_color="orange",
            badge_icon=":material/lock:",
        )
        st.caption(
            "Lock Population sampling setup before authoring viability rules and instructions."
        )
        return None
    all_locked = bool(
        st.session_state.viability_contract_locked
        and st.session_state.rule_review_contract_locked
        and st.session_state.builder_contract_locked
        and st.session_state.rule_designer_confirmed
    )
    _render_section_header(
        "Viability rules and instructions",
        badge="Locked" if all_locked else None,
    )
    review_col, viability_col, builder_col = st.columns(3)
    with review_col:
        st.subheader("Viability rule review")
        _render_rule_review_contract_editor()
    with viability_col:
        st.subheader("Viability instructions")
        _render_viability_contract_editor()
    with builder_col:
        st.subheader("Profile generation")
        _render_builder_contract_editor()
    _render_rule_designer_analysis_block()


def _render_builder_contract_editor() -> dict[str, Any] | None:
    ensure_profile_ui_session_state()

    locked = bool(st.session_state.builder_contract_locked)

    with st.container(border=True):
        uploaded_contract = st.file_uploader(
            "Import existing instructions",
            type=["md", "txt"],
            disabled=locked,
            key="builder_contract_uploader",
        )
        if uploaded_contract is not None and not locked:
            parsed = _parse_canonical_profile_contract(uploaded_contract.getvalue().decode("utf-8"))
            if parsed is None:
                st.error("Imported contract is not in the canonical builder-contract format.")
            else:
                st.session_state.builder_contract_task = parsed["task"]
                st.badge("Imported", color="green", icon=":material/upload_file:")

        st.text_area(
            "System instructions (read-only)",
            value=BUILDER_SYSTEM_MESSAGE.strip(),
            height=210,
            disabled=True,
            key="builder_contract_system_text",
        )

        task_text = st.text_area(
            "Task instructions",
            value=str(st.session_state.get("builder_contract_task", "") or DEFAULT_BUILDER_TASK),
            height=160,
            disabled=locked,
            key="builder_contract_task",
        )

        compiled_markdown = _build_builder_contract_markdown(task_text)
        runtime_preview_markdown = _build_builder_contract_runtime_preview(task_text)
        st.text_area(
            "Instructions preview (read-only)",
            value=compiled_markdown,
            height=180,
            disabled=True,
            key="builder_contract_preview",
        )
        st.text_area(
            "Complete prompt preview (read-only)",
            value=runtime_preview_markdown,
            height=220,
            disabled=True,
            key="builder_contract_runtime_preview",
        )

        if not locked:
            if st.session_state.builder_contract_validation_error:
                st.error(st.session_state.builder_contract_validation_error)
            st.button(
                "Lock generation instructions",
                key="lock_builder_contract_btn",
                on_click=_lock_builder_contract,
                args=(task_text, compiled_markdown, runtime_preview_markdown),
                width='stretch',
            )
            if st.session_state.builder_contract_validation_error:
                st.error(st.session_state.builder_contract_validation_error)
        else:
            st.button(
                "Edit generation instructions",
                key="unlock_builder_contract_btn",
                on_click=_unlock_builder_contract,
                width='stretch',
                disabled=bool(st.session_state.run_in_progress),
            )
            st.badge("Locked", color="green", icon=":material/lock:")

    return st.session_state.builder_contract_locked_payload


def _llm_task_descriptor_label(descriptor: dict[str, Any]) -> str:
    provider = str(descriptor.get("provider") or "Unknown provider").strip()
    model = str(descriptor.get("model") or "Unknown model").strip()
    return f"{provider} / {model}"


def _render_llm_task_status(
    label: str,
    descriptor: dict[str, Any] | None,
    *,
    missing_reason: str,
) -> None:
    with st.container(border=True):
        st.markdown(f"**{label}**")
        if descriptor is not None:
            st.badge("Locked", color="green", icon=":material/lock:")
            st.caption(_llm_task_descriptor_label(descriptor))
        else:
            st.badge("Missing", color="orange", icon=":material/warning:")
            st.caption(missing_reason)


def render_llm_provider_section() -> dict[str, Any] | None:
    """Render three independent, task-scoped data-sampler LLM contracts."""
    ensure_profile_ui_session_state()
    # Test harnesses and embedded Streamlit entry points can install their own
    # Streamlit module after import; keep the reusable panel on this UI's state.
    _data_sampler_llm_panel.st = st
    _data_sampler_llm_panel.CONFIG_DIR = CONFIG_DIR

    if not st.session_state.optimizer_locked:
        _render_section_header(
            "Large language model (LLM) settings",
            badge="Unavailable",
            badge_color="orange",
            badge_icon=":material/lock:",
        )
        st.caption("Lock Population sampling setup before configuring LLM settings.")
        return None

    all_llms_locked = bool(
        st.session_state.rule_designer_llm_locked
        and st.session_state.viability_llm_locked
        and st.session_state.builder_llm_locked
    )
    _render_section_header(
        "Large language model (LLM) settings",
        badge="Locked" if all_llms_locked else None,
    )
    st.caption(
        "Configure each task separately. Rule review and viability checks run "
        "sequentially; profile generation can run concurrently."
    )
    disabled = bool(st.session_state.run_in_progress)

    status_columns = st.columns(3)
    status_placeholders = []
    for column in status_columns:
        with column:
            status_placeholders.append(st.empty())

    rule_tab, viability_tab, builder_tab = st.tabs(
        ["Viability rule review", "Viability checks", "Profile generation"]
    )

    previous_rule_locked = bool(st.session_state.rule_designer_llm_locked)
    with rule_tab:
        rule_descriptor = render_llm_config_panel_data_sampler(
            "Viability rule review model",
            namespace="data_sampler_rule_designer",
            description=(
                "Used for one-pass pre-run rule analysis. Concurrency is "
                "fixed at one."
            ),
            show_concurrency=False,
            disabled=disabled,
        )
    st.session_state.rule_designer_llm_config_locked = (
        dict(rule_descriptor) if rule_descriptor is not None else None
    )
    st.session_state.rule_designer_llm_locked = rule_descriptor is not None
    if previous_rule_locked and rule_descriptor is None:
        _reset_rule_designer_state()

    previous_viability_locked = bool(st.session_state.viability_llm_locked)
    with viability_tab:
        viability_descriptor = render_llm_config_panel_data_sampler(
            "Viability check model",
            namespace="data_sampler_viability",
            description=(
                "Used by Stage 1 for sequential viability decisions. "
                "Concurrency is fixed at one."
            ),
            show_concurrency=False,
            disabled=disabled,
        )
    st.session_state.viability_llm_config_locked = (
        dict(viability_descriptor) if viability_descriptor is not None else None
    )
    st.session_state.viability_llm_payload_descriptor = dict(
        viability_descriptor or {}
    )
    st.session_state.viability_llm_locked = viability_descriptor is not None
    if previous_viability_locked and viability_descriptor is None:
        _clear_run_state()

    previous_builder_locked = bool(st.session_state.builder_llm_locked)
    with builder_tab:
        builder_descriptor = render_llm_config_panel_data_sampler(
            "Profile generation model",
            namespace="data_sampler_builder",
            description=(
                "Builds packed requests of up to 10 profiles. OpenAI and OpenRouter "
                "may run 1–30 requests concurrently (15 by default); Ollama remains at one."
            ),
            show_concurrency=True,
            disabled=disabled,
        )
    st.session_state.builder_llm_config_locked = (
        dict(builder_descriptor) if builder_descriptor is not None else None
    )
    st.session_state.builder_llm_payload_descriptor = dict(builder_descriptor or {})
    st.session_state.builder_llm_locked = builder_descriptor is not None
    st.session_state.builder_llm_same_as_viability = False
    if previous_builder_locked and builder_descriptor is None:
        _clear_run_state()

    status_specs = (
        (
            "Viability rule review",
            rule_descriptor,
            "Required before rules can be analyzed and confirmed.",
        ),
        (
            "Viability checks",
            viability_descriptor,
            "Required for Stage 1 viability decisions.",
        ),
        (
            "Profile generation",
            builder_descriptor,
            "Required to build final approved profiles.",
        ),
    )
    for placeholder, (label, descriptor, missing_reason) in zip(
        status_placeholders, status_specs
    ):
        with placeholder.container():
            _render_llm_task_status(
                label,
                descriptor,
                missing_reason=missing_reason,
            )

    return st.session_state.viability_llm_config_locked


def _profile_progress_context_from_orders(
    orders: list[dict[str, Any]],
    *,
    project_name: str = "",
) -> dict[str, Any]:
    normalized_orders = []
    for index, order in enumerate(orders, start=1):
        normalized_orders.append(
            {
                "order_id": str(order.get("order_id") or f"O{index}"),
                "agent_type": str(order.get("agent_type") or "Agent type"),
                "requested_count": _profile_order_population(order),
                "index": index,
            }
        )
    return {
        "orders": normalized_orders,
        "order_count": len(normalized_orders),
        "requested_total": sum(
            int(order["requested_count"]) for order in normalized_orders
        ),
        "project_name": str(project_name or "active project"),
    }


def _initial_profile_progress_snapshot(
    context: dict[str, Any],
) -> dict[str, Any]:
    return {
        "major_key": "preparing",
        "active_minor_key": "preparing.load",
        "completed_minor_keys": [],
        "detail": (
            f"{int(context.get('order_count', 0) or 0)} configurations · "
            f"{int(context.get('requested_total', 0) or 0)} requested agents"
        ),
        "state": "running",
        "terminal_label": "",
        "terminal_description": "",
    }


def _advance_profile_progress(
    snapshot: dict[str, Any] | None,
    *,
    major_key: str,
    active_minor_key: str | None,
    detail: str = "",
    complete_major: bool = False,
    state: str = "running",
) -> dict[str, Any]:
    current = dict(snapshot or {})
    current_state = str(current.get("state") or "running")
    if current_state in {"success", "error", "cancelled"}:
        return current
    if major_key not in _PROFILE_PROGRESS_MAJOR_ORDER:
        return current

    current_major = str(current.get("major_key") or "")
    if (
        current_major in _PROFILE_PROGRESS_MAJOR_ORDER
        and _PROFILE_PROGRESS_MAJOR_ORDER[major_key]
        < _PROFILE_PROGRESS_MAJOR_ORDER[current_major]
    ):
        return current

    steps = tuple(_PROFILE_PROGRESS_PHASES[major_key]["steps"])
    step_keys = [step.key for step in steps]
    if active_minor_key is not None and active_minor_key not in step_keys:
        return current

    same_major = current_major == major_key
    completed = set(current.get("completed_minor_keys", []) if same_major else [])
    current_active = str(current.get("active_minor_key") or "")
    if same_major and current_active in step_keys and active_minor_key in step_keys:
        if step_keys.index(active_minor_key) < step_keys.index(current_active):
            return current

    if complete_major:
        completed.update(step_keys)
        next_active = None
    else:
        next_active = active_minor_key
        if active_minor_key in step_keys:
            completed.update(step_keys[: step_keys.index(active_minor_key)])
            completed.discard(active_minor_key)

    return {
        "major_key": major_key,
        "active_minor_key": next_active,
        "completed_minor_keys": [key for key in step_keys if key in completed],
        "detail": str(detail or current.get("detail") or ""),
        "state": "waiting" if state == "waiting" else "running",
        "terminal_label": "",
        "terminal_description": "",
    }


def _terminal_profile_progress_snapshot(
    snapshot: dict[str, Any] | None,
    *,
    state: str,
    label: str,
    description: str,
) -> dict[str, Any]:
    current = dict(snapshot or {})
    if state not in {"success", "error", "cancelled"}:
        return current
    return {
        "major_key": state,
        "active_minor_key": None,
        "completed_minor_keys": list(current.get("completed_minor_keys", []) or []),
        "detail": "",
        "state": state,
        "terminal_label": str(label),
        "terminal_description": str(description),
    }


def _profile_progress_order(
    context: dict[str, Any],
    order_id: str | None,
) -> dict[str, Any]:
    orders = list(context.get("orders", []) or [])
    match = next(
        (
            dict(order)
            for order in orders
            if str(order.get("order_id")) == str(order_id or "")
        ),
        {},
    )
    if match:
        return match
    return dict(orders[0]) if orders else {
        "order_id": "",
        "agent_type": "Agent type",
        "requested_count": 0,
        "index": 1,
    }


def _profile_progress_order_prefix(
    context: dict[str, Any],
    order_id: str | None,
) -> str:
    order = _profile_progress_order(context, order_id)
    return (
        f"Configuration {int(order.get('index', 1) or 1)}/"
        f"{max(1, int(context.get('order_count', 1) or 1))}: "
        f"{str(order.get('agent_type') or 'Agent type')}"
    )


def _profile_progress_after_child_snapshot(
    snapshot: dict[str, Any],
    context: dict[str, Any],
    child_snapshot: dict[str, Any],
    *,
    order_id: str | None,
    event_kind: str = "",
    controller_phase: str = "",
) -> dict[str, Any]:
    prefix = _profile_progress_order_prefix(context, order_id)
    phase = str(child_snapshot.get("phase") or "")
    if event_kind == "stage1_extension_required" or controller_phase == "awaiting_stage1_extension":
        step = int(child_snapshot.get("step", 0) or 0)
        return _advance_profile_progress(
            snapshot,
            major_key="generating",
            active_minor_key="generating.process",
            detail=f"{prefix} · Decision needed after step {step}",
            state="waiting",
        )
    if phase == "stage2_mmr":
        selected = int(child_snapshot.get("selected_count", 0) or 0)
        target = int(child_snapshot.get("target_size", 0) or 0)
        return _advance_profile_progress(
            snapshot,
            major_key="generating",
            active_minor_key="generating.process",
            detail=f"{prefix} · Selecting final profiles · {selected}/{target} selected",
        )
    if phase == "builder_progress":
        built = int(child_snapshot.get("profiles_built", 0) or 0)
        total = int(child_snapshot.get("total_profiles", 0) or 0)
        paths = int(child_snapshot.get("paths_completed", 0) or 0)
        unique_paths = int(child_snapshot.get("unique_paths", 0) or 0)
        return _advance_profile_progress(
            snapshot,
            major_key="generating",
            active_minor_key="generating.process",
            detail=(
                f"{prefix} · Generating profiles · {built}/{total} profiles · "
                f"{paths}/{unique_paths} paths"
            ),
        )

    accepted = int(child_snapshot.get("accepted_count", 0) or 0)
    target = int(child_snapshot.get("target_size", 0) or 0)
    step = int(child_snapshot.get("step", 0) or 0)
    return _advance_profile_progress(
        snapshot,
        major_key="generating",
        active_minor_key="generating.process",
        detail=(
            f"{prefix} · Matching target proportions · Step {step} · "
            f"{accepted}/{target} accepted"
        ),
    )


def _profile_run_failure_description(
    error: Exception | str,
    *,
    publication: bool = False,
) -> str:
    if publication:
        return "The population was built, but it could not be saved to the active project."
    message = str(error or "").lower()
    if "order" in message or "configuration" in message:
        return "A saved population configuration could not be processed. Review the configurations and try again."
    if "llm" in message or "model" in message or "provider" in message:
        return "A selected model could not complete the population build. Review the LLM settings and try again."
    if "project" in message or "execution" in message:
        return "The active project could not start the population build. Reopen the project and try again."
    return "The population build could not finish. Review the locked settings and try again."


def _build_profile_run_progress_view(
    snapshot: dict[str, Any] | None,
    context: dict[str, Any] | None,
    previous_ui_state: dict[str, Any] | None,
) -> tuple[RunProgressView | None, dict[str, Any]]:
    snapshot = dict(snapshot or {})
    previous_ui_state = dict(previous_ui_state or {})
    if not snapshot:
        return None, {}

    state = str(snapshot.get("state") or "running")
    major_key = str(snapshot.get("major_key") or "preparing")
    if state in {"success", "error", "cancelled"}:
        view = RunProgressView(
            major_key=major_key,
            major_label=str(snapshot.get("terminal_label") or "Population build"),
            major_description=str(snapshot.get("terminal_description") or ""),
            minor_steps=(),
            active_minor_key=None,
            detail="",
            state=state,
            transition=(
                "enter"
                if previous_ui_state.get("major_key") != major_key
                or previous_ui_state.get("state") != state
                else "steady"
            ),
        )
    else:
        definition = _PROFILE_PROGRESS_PHASES.get(major_key)
        if definition is None:
            return None, {}
        steps = tuple(definition["steps"])
        valid_keys = {step.key for step in steps}
        waiting = state == "waiting"
        view = RunProgressView(
            major_key=major_key,
            major_label=(
                "Population build needs a decision"
                if waiting
                else str(definition["label"])
            ),
            major_description=(
                "Choose whether to extend population matching or continue with the current result."
                if waiting
                else str(definition["description"])
            ),
            minor_steps=steps,
            active_minor_key=(
                None
                if waiting
                else str(snapshot.get("active_minor_key"))
                if snapshot.get("active_minor_key") in valid_keys
                else None
            ),
            detail=str(snapshot.get("detail") or ""),
            state="waiting" if waiting else "running",
            completed_minor_keys=tuple(
                step.key
                for step in steps
                if step.key in set(snapshot.get("completed_minor_keys", []) or [])
            ),
            transition=(
                "enter"
                if previous_ui_state.get("major_key") != major_key
                or previous_ui_state.get("state") != state
                else "steady"
            ),
        )

    ui_state = {
        "major_key": view.major_key,
        "active_minor_key": view.active_minor_key,
        "completed_minor_keys": list(view.completed_minor_keys),
        "state": view.state,
    }
    return view, ui_state


def _render_profile_run_progress_card(host: Any) -> None:
    view, ui_state = _build_profile_run_progress_view(
        st.session_state.get("profile_run_progress_snapshot") or {},
        st.session_state.get("profile_run_progress_context") or {},
        st.session_state.get("profile_run_progress_ui_state") or {},
    )
    if view is None:
        render_run_progress(host, None)
        return
    render_run_progress(host, view)
    st.session_state.profile_run_progress_ui_state = ui_state

def _format_run_progress_trace_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return repr(value)


def _trace_run_progress(
    event: str,
    *,
    snapshot: dict[str, Any] | None = None,
    **fields: Any,
) -> None:
    trace_fields: dict[str, Any] = {
        "event": event,
        "run_in_progress": bool(st.session_state.get("run_in_progress")),
        "run_id": st.session_state.get("profile_active_run_id"),
        "stage1_history_len": len(list(st.session_state.get("run_progress_history", []) or [])),
        "stage2_history_len": len(list(st.session_state.get("run_stage2_progress_history", []) or [])),
    }

    if snapshot is not None:
        trace_fields["snapshot_phase"] = (
            snapshot.get("phase")
            or ("stage2_mmr" if snapshot.get("event") is not None else "stage1")
        )
        for key in (
            "step",
            "selection_step",
            "accepted_count",
            "selected_count",
            "target_size",
            "alive_count",
            "event",
            "termination_reason",
        ):
            if key in snapshot:
                trace_fields[key] = snapshot.get(key)
        fit_metrics = dict(snapshot.get("fit_metrics", {}) or {})
        if "e_inf" in fit_metrics:
            trace_fields["e_inf"] = fit_metrics.get("e_inf")

    for key, value in fields.items():
        if value is not None:
            trace_fields[key] = value

    formatted_trace = " ".join(
        f"{key}={_format_run_progress_trace_value(value)}"
        for key, value in trace_fields.items()
    )
    print(f"[RUN_PROGRESS_TRACE] {formatted_trace}", flush=True)


def _record_run_snapshot(snapshot: dict[str, Any]) -> None:
    snapshot_copy = dict(snapshot)
    if snapshot_copy.get("phase") == "stage2_mmr":
        history = list(st.session_state.get("run_stage2_progress_history", []) or [])
        history.append(snapshot_copy)
        st.session_state.run_stage2_progress_history = history
        st.session_state.run_stage2_progress_snapshot = snapshot_copy
        _trace_run_progress(
            "snapshot_recorded",
            snapshot=snapshot_copy,
            storage="stage2",
            history_len=len(history),
        )
        return

    if snapshot_copy.get("phase") == "builder_progress":
        history = list(st.session_state.get("run_builder_progress_history", []) or [])
        history.append(snapshot_copy)
        st.session_state.run_builder_progress_history = history
        st.session_state.run_builder_progress_snapshot = snapshot_copy
        _trace_run_progress(
            "snapshot_recorded",
            snapshot=snapshot_copy,
            storage="builder",
            history_len=len(history),
        )
        return

    history = list(st.session_state.get("run_progress_history", []) or [])
    history.append(snapshot_copy)
    st.session_state.run_progress_history = history
    st.session_state.run_progress_snapshot = snapshot_copy
    _trace_run_progress(
        "snapshot_recorded",
        snapshot=snapshot_copy,
        storage="stage1",
        history_len=len(history),
    )


def render_run_profile_builder_section() -> None:
    """Render only configuration-time launch; live controls belong to the fragment."""
    ensure_profile_ui_session_state()
    ready_to_run = (
        bool(st.session_state.profile_orders)
        and st.session_state.rule_designer_llm_locked
        and st.session_state.viability_llm_locked
        and st.session_state.builder_llm_locked
    )
    run_status = str(st.session_state.get("profile_run_status") or "idle")
    if run_status == "running":
        badge, badge_color, badge_icon = "Running", "blue", ":material/progress_activity:"
    elif run_status == "complete":
        badge, badge_color, badge_icon = "Complete", "green", ":material/check_circle:"
    elif run_status == "failed":
        badge, badge_color, badge_icon = "Failed", "red", ":material/error:"
    elif run_status == "cancelled":
        badge, badge_color, badge_icon = "Cancelled", "gray", ":material/stop_circle:"
    elif ready_to_run:
        badge, badge_color, badge_icon = "Ready", "green", ":material/check_circle:"
    else:
        badge, badge_color, badge_icon = "Unavailable", "orange", ":material/lock:"
    _render_section_header(
        "Generate agent profiles",
        badge=badge,
        badge_color=badge_color,
        badge_icon=badge_icon,
    )

    with st.container(border=True):
        if not ready_to_run:
            st.caption(
                "Save at least one complete Profile order and lock all three shared "
                "LLM configurations before running."
            )
            return

        def _on_click_run() -> None:
            _clear_run_state()
            orders = copy.deepcopy(list(st.session_state.profile_orders or []))
            descriptors = {
                "rule_designer": copy.deepcopy(
                    st.session_state.rule_designer_llm_config_locked or {}
                ),
                "viability": copy.deepcopy(
                    st.session_state.viability_llm_config_locked or {}
                ),
                "builder": copy.deepcopy(
                    st.session_state.builder_llm_config_locked or {}
                ),
            }
            project_store, active_project = _profile_project_context()
            context = _profile_progress_context_from_orders(
                orders,
                project_name=str(active_project.name),
            )
            st.session_state.profile_run_progress_context = context
            st.session_state.profile_run_progress_snapshot = (
                _advance_profile_progress(
                    _initial_profile_progress_snapshot(context),
                    major_key="preparing",
                    active_minor_key="preparing.settings",
                    detail="Preparing shared model settings",
                )
            )
            try:
                run_id = start_profile_run(
                    project_store,
                    active_project.project_id,
                    orders,
                    descriptors,
                )
            except Exception as exc:
                st.session_state.run_error = str(exc)
                st.session_state.profile_run_status = "failed"
                st.session_state.profile_run_progress_snapshot = (
                    _terminal_profile_progress_snapshot(
                        st.session_state.profile_run_progress_snapshot,
                        state="error",
                        label="Population build stopped",
                        description=_profile_run_failure_description(exc),
                    )
                )
                return
            st.session_state.profile_active_run_id = run_id
            st.session_state.run_in_progress = True
            st.session_state.profile_run_status = "running"

        st.button(
            "Generate all profiles",
            key="profile_run_btn",
            disabled=bool(st.session_state.run_in_progress),
            width="stretch",
            on_click=_on_click_run,
        )

class ChartType:
    """Plotly chart factory for optimizer progress and result visualisation."""

    _LAYOUT_DEFAULTS: dict[str, Any] = {
        "template": "plotly_white",
        "margin": {"l": 40, "r": 20, "t": 40, "b": 40},
        "height": 320,
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
        },
    }

    # ── internal helpers ────────────────────────────────────────────

    @staticmethod
    def _extract_series(
        history: list[dict[str, Any]],
        x_key: str,
        y_keys: list[str],
        *,
        nested_path: str | None = None,
    ) -> dict[str, list]:
        result: dict[str, list] = {x_key: []}
        for key in y_keys:
            result[key] = []
        for snapshot in history:
            x_val = snapshot.get(x_key)
            if x_val is None:
                continue
            result[x_key].append(x_val)
            source = snapshot if nested_path is None else (snapshot.get(nested_path) or {})
            for key in y_keys:
                result[key].append(float(source.get(key, 0.0) or 0.0))
        return result

    @staticmethod
    def _build_trend_figure(
        series: dict[str, list],
        x_key: str,
        y_configs: list[dict[str, str]],
        *,
        title: str,
        x_title: str,
        y_title: str,
    ) -> go.Figure:
        fig = go.Figure()
        x_values = series[x_key]
        for cfg in y_configs:
            fig.add_trace(
                go.Scatter(
                    x=x_values,
                    y=series[cfg["key"]],
                    mode="lines+markers",
                    name=cfg["name"],
                    line={"color": cfg.get("color"), "dash": cfg.get("dash", "solid")},
                    marker={"size": 4},
                )
            )
        fig.update_layout(
            title={"text": title, "font": {"size": 14}},
            xaxis_title=x_title,
            yaxis_title=y_title,
            **ChartType._LAYOUT_DEFAULTS,
        )
        return fig

    @staticmethod
    def _build_fit_figure(
        series: dict[str, list],
        *,
        x_key: str,
        title: str,
        x_title: str,
        include_best: bool,
    ) -> go.Figure:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        trace_configs = [
            (
                "e_inf",
                "Maximum proportion error (E∞)",
                "#636EFA",
                "solid",
            ),
            (
                "e_1",
                "Average proportion error (E₁)",
                "#EF553B",
                "solid",
            ),
        ]
        if include_best:
            trace_configs.append(
                (
                    "best_e_inf",
                    "Best maximum error (best E∞)",
                    "#00CC96",
                    "dash",
                )
            )
        for key, name, color, dash in trace_configs:
            fig.add_trace(
                go.Scatter(
                    x=series[x_key],
                    y=series[key],
                    mode="lines+markers",
                    name=name,
                    line={"color": color, "dash": dash},
                    marker={"size": 4},
                    hovertemplate=(
                        f"{x_title} %{{x}}<br>{name}: %{{y:.4f}}<extra></extra>"
                    ),
                ),
                secondary_y=False,
            )
        fig.add_trace(
            go.Scatter(
                x=series[x_key],
                y=series["e_count"],
                mode="lines+markers",
                name="Maximum count error (E_count)",
                line={"color": "#FFA15A", "dash": "dot"},
                marker={"size": 4},
                visible="legendonly",
                hovertemplate=(
                    f"{x_title} %{{x}}<br>Maximum count error: %{{y:.0f}}"
                    "<extra></extra>"
                ),
            ),
            secondary_y=True,
        )
        fig.update_layout(
            title={"text": title, "font": {"size": 14}},
            xaxis_title=x_title,
            **ChartType._LAYOUT_DEFAULTS,
        )
        fig.update_yaxes(title_text="Proportion error", secondary_y=False)
        fig.update_yaxes(title_text="Count error", secondary_y=True)
        return fig

    @staticmethod
    def _empty_figure(message: str) -> go.Figure:
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 14, "color": "gray"},
        )
        fig.update_layout(
            xaxis={"visible": False},
            yaxis={"visible": False},
            **ChartType._LAYOUT_DEFAULTS,
        )
        return fig

    # ── Stage 1 trend charts ───────────────────────────────────────

    @staticmethod
    def stage1_fit_trend(history: list[dict[str, Any]]) -> go.Figure:
        if not history:
            return ChartType._empty_figure("No Stage 1 data yet")
        series = ChartType._extract_series(
            history, x_key="step", y_keys=["e_inf", "e_1", "e_count"], nested_path="fit_metrics",
        )
        best_series = ChartType._extract_series(history, x_key="step", y_keys=["best_e_inf"])
        series["best_e_inf"] = best_series["best_e_inf"]
        return ChartType._build_fit_figure(
            series,
            x_key="step",
            title="Fit Convergence",
            x_title="Step",
            include_best=True,
        )

    @staticmethod
    def stage1_steering_trend(history: list[dict[str, Any]]) -> go.Figure:
        if not history:
            return ChartType._empty_figure("No Stage 1 data yet")
        series = ChartType._extract_series(
            history, x_key="step", y_keys=["lambda_t", "R_t"],
        )
        return ChartType._build_trend_figure(
            series,
            x_key="step",
            y_configs=[
                {"key": "lambda_t", "name": "\u03bbt", "color": "#636EFA"},
                {"key": "R_t", "name": "R\u209c", "color": "#EF553B"},
            ],
            title="Steering Dynamics",
            x_title="Step",
            y_title="Intensity / Rate",
        )

    @staticmethod
    def stage1_population_trend(history: list[dict[str, Any]]) -> go.Figure:
        if not history:
            return ChartType._empty_figure("No Stage 1 data yet")
        series = ChartType._extract_series(
            history, x_key="step", y_keys=["accepted_count", "alive_count"],
        )
        series["accepted_count_log"] = [
            population_count_log(value) for value in series["accepted_count"]
        ]
        series["alive_count_log"] = [
            population_count_log(value) for value in series["alive_count"]
        ]
        return ChartType._build_trend_figure(
            series,
            x_key="step",
            y_configs=[
                {
                    "key": "accepted_count_log",
                    "name": "ln(Accepted profiles)",
                    "color": "#636EFA",
                },
                {
                    "key": "alive_count_log",
                    "name": "ln(Alive paths)",
                    "color": "#EF553B",
                },
            ],
            title="Population Health",
            x_title="Step",
            y_title="Natural log of count",
        )

    @staticmethod
    def stage1_degeneracy_trend(history: list[dict[str, Any]]) -> go.Figure:
        if not history:
            return ChartType._empty_figure("No Stage 1 data yet")
        series = ChartType._extract_series(
            history, x_key="step", y_keys=["ess", "rho"],
        )
        return ChartType._build_trend_figure(
            series,
            x_key="step",
            y_configs=[
                {"key": "ess", "name": "ESS", "color": "#636EFA"},
                {"key": "rho", "name": "\u03c1 (ESS ratio)", "color": "#EF553B"},
            ],
            title="Weight Degeneracy",
            x_title="Step",
            y_title="ESS / Ratio",
        )

    # ── Stage 2 trend charts ───────────────────────────────────────

    @staticmethod
    def stage2_fit_trend(history: list[dict[str, Any]]) -> go.Figure:
        if not history:
            return ChartType._empty_figure("No Stage 2 data yet")
        series = ChartType._extract_series(
            history, x_key="selection_step", y_keys=["e_inf", "e_1", "e_count"], nested_path="fit_metrics",
        )
        return ChartType._build_fit_figure(
            series,
            x_key="selection_step",
            title="Fit Convergence (MMR)",
            x_title="Selection Step",
            include_best=False,
        )

    @staticmethod
    def stage2_scoring_trend(history: list[dict[str, Any]]) -> go.Figure:
        selection_history = [s for s in history if s.get("event") == "selection"]
        if not selection_history:
            return ChartType._empty_figure("No Stage 2 selection data yet")
        series = ChartType._extract_series(
            selection_history,
            x_key="selection_step",
            y_keys=["last_score", "last_relevance", "last_redundancy", "last_delta_l2"],
        )
        return ChartType._build_trend_figure(
            series,
            x_key="selection_step",
            y_configs=[
                {"key": "last_score", "name": "Score", "color": "#636EFA"},
                {"key": "last_relevance", "name": "Relevance", "color": "#00CC96"},
                {"key": "last_redundancy", "name": "Redundancy", "color": "#EF553B"},
                {"key": "last_delta_l2", "name": "\u0394L\u00b2", "color": "#AB63FA"},
            ],
            title="MMR Scoring Components",
            x_title="Selection Step",
            y_title="Score",
        )

    @staticmethod
    def stage2_pool_trend(history: list[dict[str, Any]]) -> go.Figure:
        if not history:
            return ChartType._empty_figure("No Stage 2 data yet")
        series = ChartType._extract_series(
            history, x_key="selection_step", y_keys=["selected_count", "remaining_candidates"],
        )
        return ChartType._build_trend_figure(
            series,
            x_key="selection_step",
            y_configs=[
                {"key": "selected_count", "name": "Selected", "color": "#636EFA"},
                {"key": "remaining_candidates", "name": "Remaining", "color": "#EF553B"},
            ],
            title="Pool Consumption",
            x_title="Selection Step",
            y_title="Count",
        )

def _render_stage1_progress_snapshot(snapshot: dict[str, Any]) -> None:
    fit_metrics = dict(snapshot.get("fit_metrics", {}) or {})
    status_cols = st.columns(6)
    status_cols[0].metric("Sampling step", int(snapshot.get("step", 0)))
    status_cols[1].metric(
        "Profiles accepted",
        f"{int(snapshot.get('accepted_count', 0))}/{int(snapshot.get('target_size', 0))}",
    )
    status_cols[2].metric(
        "Available profile combinations", int(snapshot.get("alive_count", 0))
    )
    status_cols[3].metric(
        "Maximum proportion error (E∞)",
        f"{float(fit_metrics.get('e_inf', 0.0)):.4f}",
    )
    status_cols[4].metric(
        "Steering intensity (λt)", f"{float(snapshot.get('lambda_t', 0.0)):.4f}"
    )
    status_cols[5].metric(
        "Effective-sample ratio (ρ)", f"{float(snapshot.get('rho', 0.0)):.4f}"
    )


def _render_stage1_until_solve_panel(config: Any, snapshot: dict[str, Any]) -> None:
    if config is None or not snapshot:
        return

    population_cfg = getattr(config, "population", None)
    termination_cfg = getattr(config, "termination", None)
    if population_cfg is None or termination_cfg is None:
        return

    target_size = int(snapshot.get("target_size") or getattr(population_cfg, "N", 0) or 0)
    if target_size <= 0:
        return

    mode = str(getattr(config, "mode", "proportion_first") or "proportion_first")
    fit_metrics = dict(snapshot.get("fit_metrics", {}) or {})
    accepted_count = int(snapshot.get("accepted_count", 0))
    e_inf = float(fit_metrics.get("e_inf", 0.0))
    e_1 = float(fit_metrics.get("e_1", 0.0))
    e_count = int(fit_metrics.get("e_count", 0))
    at_exact_size = accepted_count == target_size
    before_exact_size = accepted_count < target_size

    def _status(*, met: bool, diagnostic_only: bool = False) -> str:
        if diagnostic_only:
            return "diagnostic only"
        if before_exact_size:
            return "blocked until N"
        return "met" if met else "pending"

    rule_summary = "Stage 1 only solves at exact size: M_t = N, E∞ ≤ ε∞, E₁ ≤ ε₁"
    if mode == "strict_counts":
        delta_inf = int(getattr(termination_cfg, "delta_inf", 0) or 0)
        count_target_text = f"≤ {delta_inf}"
        count_status = _status(met=at_exact_size and e_count <= delta_inf)
    else:
        count_target_text = "diagnostic only"
        count_status = "diagnostic only"

    card_specs = (
        {
            "title": "Size Gate",
            "current": f"{accepted_count}/{target_size}",
            "target": f"must equal {target_size}",
            "status": "met" if at_exact_size else "pending",
        },
        {
            "title": "E∞ Gate",
            "current": f"{e_inf:.4f}",
            "target": f"≤ {float(getattr(termination_cfg, 'epsilon_inf', 0.0)):.4f}",
            "status": _status(
                met=at_exact_size and e_inf <= float(getattr(termination_cfg, "epsilon_inf", 0.0))
            ),
        },
        {
            "title": "E₁ Gate",
            "current": f"{e_1:.4f}",
            "target": f"≤ {float(getattr(termination_cfg, 'epsilon_1', 0.0)):.4f}",
            "status": _status(
                met=at_exact_size and e_1 <= float(getattr(termination_cfg, "epsilon_1", 0.0))
            ),
        },
        {
            "title": "E_count Gate",
            "current": str(e_count),
            "target": count_target_text,
            "status": count_status,
        },
    )

    with st.container(border=True):
        st.markdown("**Completion criteria**")
        st.caption(rule_summary)
        gate_cols = st.columns(4)
        for idx, card in enumerate(card_specs):
            with gate_cols[idx]:
                st.markdown(f"**{card['title']}**")
                st.metric("current", str(card["current"]))
                st.caption(f"target {card['target']}")
                st.caption(f"status {card['status']}")

        if before_exact_size:
            st.caption("Success is not evaluated yet because Stage 1 must first reach N accepted profiles.")
        else:
            st.caption("All active gates must be satisfied at the same time for Stage 1 success.")


def _render_stage2_progress_snapshot(snapshot: dict[str, Any]) -> None:
    fit_metrics = dict(snapshot.get("fit_metrics", {}) or {})
    selected_count = int(snapshot.get("selected_count", 0))
    unique_selected_paths = int(snapshot.get("unique_selected_paths", 0))
    status_cols = st.columns(7)
    status_cols[0].metric(
        "Profiles selected",
        f"{selected_count}/{int(snapshot.get('target_size', 0))}",
    )
    status_cols[1].metric("Unique paths", f"{unique_selected_paths}/{selected_count}")
    status_cols[2].metric("Candidate pool", int(snapshot.get("pool_size", 0)))
    status_cols[3].metric(
        "Candidates remaining", int(snapshot.get("remaining_candidates", 0))
    )
    status_cols[4].metric(
        "Selection status", str(snapshot.get("event") or "unknown")
    )
    status_cols[5].metric("E∞", f"{float(fit_metrics.get('e_inf', 0.0)):.4f}")
    status_cols[6].metric("LLM calls", int(snapshot.get("total_llm_calls", 0)))

    if str(snapshot.get("event") or "") == "completed":
        repeated_count = max(selected_count - unique_selected_paths, 0)
        if repeated_count:
            st.caption(f"{repeated_count} selected profiles repeat an existing categorical path.")


def _count_unique_profile_paths(profiles: list[dict[str, Any]]) -> int:
    paths = {
        tuple(profile.get("path", []) or [])
        for profile in profiles
        if list(profile.get("path", []) or [])
    }
    return len(paths)


def _fit_table_display_dataframe(
    rows: list[dict[str, Any]],
) -> pd.DataFrame:
    dataframe = pd.DataFrame(rows)
    if dataframe.empty:
        return dataframe
    labels = {
        "agent_type": "Agent type",
        "var_name": "Variable",
        "value": "Value",
        "target": "Target",
        "stage_1_achieved": "Stage 1 achieved",
        "stage_2_achieved": "Stage 2 achieved",
        "improvement": "Improvement (pp; + is better)",
        "stage_1_tvd": "Stage 1 TVD",
        "stage_2_tvd": "Stage 2 TVD",
    }
    for column in (
        "target",
        "stage_1_achieved",
        "stage_2_achieved",
        "stage_1_tvd",
        "stage_2_tvd",
    ):
        if column in dataframe:
            dataframe[column] = dataframe[column].map(
                lambda value: "" if pd.isna(value) else f"{float(value):.2%}"
            )
    if "improvement" in dataframe:
        dataframe["improvement"] = dataframe["improvement"].map(
            lambda value: "" if pd.isna(value) else f"{float(value) * 100:+.2f} pp"
        )
    return dataframe.rename(columns=labels)


def _render_live_fit_table(
    stage1_history: list[dict[str, Any]],
    stage2_history: list[dict[str, Any]],
    *,
    agent_type: str,
) -> None:
    if not stage1_history:
        return
    stage1_marginals = list(stage1_history[-1].get("marginals", []) or [])
    if not stage1_marginals:
        return
    if stage2_history:
        stage2_marginals = list(stage2_history[-1].get("marginals", []) or [])
        if not stage2_marginals:
            return
        rows = build_stage1_mmr_comparison_rows(
            agent_type,
            stage1_marginals,
            stage2_marginals,
        )
        st.markdown("**Live Stage 1 versus MMR fit**")
    else:
        rows = build_stage1_target_fit_rows(agent_type, stage1_marginals)
        st.markdown("**Live Stage 1 target fit**")
    _render_dataframe(
        _fit_table_display_dataframe(rows),
        hide_index=True,
        width="stretch",
    )


def _persisted_batch_fit_table_rows(
    progress: dict[str, list[dict[str, Any]]],
    context: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    order_types = {
        str(order.get("order_id")): str(order.get("agent_type") or "Agent type")
        for order in list(context.get("orders", []) or [])
    }
    stage1_by_order: dict[str, dict[str, Any]] = {}
    stage2_by_order: dict[str, dict[str, Any]] = {}
    for envelope in progress.get("stage1", []):
        stage1_by_order[str(envelope.get("order_id") or "")] = dict(
            envelope.get("snapshot") or {}
        )
    for envelope in progress.get("stage2", []):
        stage2_by_order[str(envelope.get("order_id") or "")] = dict(
            envelope.get("snapshot") or {}
        )

    stage1_rows: list[dict[str, Any]] = []
    mmr_rows: list[dict[str, Any]] = []
    for order_id, stage1_snapshot in stage1_by_order.items():
        stage1_marginals = list(stage1_snapshot.get("marginals", []) or [])
        if not stage1_marginals:
            continue
        agent_type = order_types.get(order_id, "Agent type")
        stage1_rows.extend(build_stage1_target_fit_rows(agent_type, stage1_marginals))
        stage2_marginals = list(
            stage2_by_order.get(order_id, {}).get("marginals", []) or []
        )
        if stage2_marginals:
            mmr_rows.extend(
                build_stage1_mmr_comparison_rows(
                    agent_type,
                    stage1_marginals,
                    stage2_marginals,
                )
            )
    return stage1_rows, mmr_rows


def _durable_profile_progress_snapshot(
    view: Any,
    context: dict[str, Any],
) -> dict[str, Any]:
    state = view.state
    base = _initial_profile_progress_snapshot(context)
    if state.status == "completed":
        produced = sum(
            int(order.get("produced_count", 0) or 0)
            for order in state.order_summaries
        )
        return _terminal_profile_progress_snapshot(
            base,
            state="success",
            label="Population build complete",
            description=(
                f"{produced} agents across {len(state.order_summaries)} configurations "
                "were created and saved to the active project."
            ),
        )
    if state.status == "cancelled":
        return _terminal_profile_progress_snapshot(
            base,
            state="cancelled",
            label="Population build cancelled",
            description="The run stopped before a combined population was published.",
        )
    if state.status == "failed":
        return _terminal_profile_progress_snapshot(
            base,
            state="error",
            label=(
                "Population built but could not be saved"
                if state.phase in {"packaging", "publishing", "finalizing"}
                else "Population build stopped"
            ),
            description=_profile_run_failure_description(
                (state.error or {}).get("message", "Profile worker failed"),
                publication=state.phase in {"packaging", "publishing", "finalizing"},
            ),
        )
    if state.phase in {"launching", "initializing"}:
        return _advance_profile_progress(
            base,
            major_key="preparing",
            active_minor_key="preparing.settings",
            detail="Preparing shared model settings",
        )
    if state.phase == "packaging":
        return _advance_profile_progress(
            base,
            major_key="saving",
            active_minor_key="saving.package",
            detail="Creating the combined population package",
        )
    if state.phase in {"publishing", "finalizing"}:
        return _advance_profile_progress(
            base,
            major_key="saving",
            active_minor_key="saving.publish",
            detail=f"Publishing to {context.get('project_name', 'the active project')}",
        )

    generating = _advance_profile_progress(
        base,
        major_key="generating",
        active_minor_key="generating.process",
        detail="Starting population build",
    )
    latest = dict(state.latest_snapshot or {})
    if not latest:
        return generating
    return _profile_progress_after_child_snapshot(
        generating,
        context,
        latest,
        order_id=state.active_order_id,
        event_kind=(
            "stage1_extension_required" if state.status == "waiting" else ""
        ),
        controller_phase=(
            "awaiting_stage1_extension" if state.status == "waiting" else state.phase
        ),
    )


def _apply_headless_view_to_session(view: Any, *, project_name: str) -> None:
    state = view.state
    context = _profile_progress_context_from_orders(
        list(view.input_payload.get("orders", []) or []),
        project_name=project_name,
    )
    st.session_state.profile_active_run_id = state.run_id
    st.session_state.run_in_progress = not state.is_terminal
    st.session_state.profile_run_status = {
        "completed": "complete",
        "failed": "failed",
        "cancelled": "cancelled",
    }.get(state.status, "running")
    st.session_state.profile_run_progress_context = context
    st.session_state.profile_run_progress_snapshot = (
        _durable_profile_progress_snapshot(view, context)
    )
    st.session_state.profile_progress_envelopes = view.progress
    st.session_state.profile_progress_cache_run_id = state.run_id

    active_order_id = state.active_order_id
    order = next(
        (
            item
            for item in context.get("orders", [])
            if str(item.get("order_id")) == str(active_order_id or "")
        ),
        {},
    )
    st.session_state.run_live_agent_type = str(
        order.get("agent_type") or "Agent type"
    )
    for phase, history_key, snapshot_key in (
        ("stage1", "run_progress_history", "run_progress_snapshot"),
        ("stage2", "run_stage2_progress_history", "run_stage2_progress_snapshot"),
        ("builder", "run_builder_progress_history", "run_builder_progress_snapshot"),
    ):
        envelopes = list(view.progress.get(phase, []) or [])
        active_envelopes = [
            envelope
            for envelope in envelopes
            if not active_order_id
            or str(envelope.get("order_id")) == str(active_order_id)
        ]
        snapshots = [
            dict(envelope.get("snapshot") or {}) for envelope in active_envelopes
        ]
        st.session_state[history_key] = snapshots
        st.session_state[snapshot_key] = snapshots[-1] if snapshots else None

    st.session_state.run_result_payload = view.result
    st.session_state.batch_result_paths = (
        dict((view.result or {}).get("paths", {}) or {})
        if (view.result or {}).get("status") == "completed"
        else None
    )
    st.session_state.run_error = (state.error or {}).get("message")


def _read_incremental_profile_run_view(
    project_store: Any,
    project_id: str,
    run_id: str,
) -> Any:
    cached = (
        dict(st.session_state.get("profile_progress_envelopes") or {})
        if st.session_state.get("profile_progress_cache_run_id") == run_id
        else {}
    )
    after_sequences = {
        phase: max(
            (
                int(envelope.get("sequence", 0) or 0)
                for envelope in list(cached.get(phase, []) or [])
            ),
            default=0,
        )
        for phase in ("stage1", "stage2", "builder")
    }
    delta_view = read_profile_run_view(
        project_store,
        project_id,
        run_id,
        after_sequences=after_sequences,
    )
    merged = {
        phase: [
            *list(cached.get(phase, []) or []),
            *list(delta_view.progress.get(phase, []) or []),
        ]
        for phase in ("stage1", "stage2", "builder")
    }
    return replace(delta_view, progress=merged)


def _sync_active_profile_run(project_store: Any, project: Any) -> Any | None:
    run_id = read_active_profile_run_id(project_store, project.project_id)
    if not run_id:
        st.session_state.run_in_progress = False
        return None
    try:
        reconcile_profile_run(project_store, project.project_id, run_id)
        view = _read_incremental_profile_run_view(
            project_store, project.project_id, run_id
        )
    except Exception as exc:
        st.session_state.run_error = str(exc)
        return None
    _apply_headless_view_to_session(view, project_name=str(project.name))
    return view


def _render_headless_stage1_decision(
    *,
    project_store: Any,
    project_id: str,
    run_id: str,
    view: Any,
) -> None:
    pending = dict(view.state.pending_decision or {})
    if view.state.status != "waiting" or not pending:
        return
    criteria = (
        (
            "Population",
            f"{int(pending.get('accepted_count', 0))}/{int(pending.get('target_size', 0))}",
            f"≥ {int(pending.get('target_size', 0))}",
            int(pending.get("accepted_count", 0)) >= int(pending.get("target_size", 0)),
        ),
        (
            "E∞",
            f"{float(pending.get('e_inf', 0.0)):.4f}",
            f"≤ {float(pending.get('epsilon_inf', 0.0)):.4f}",
            float(pending.get("e_inf", 0.0)) <= float(pending.get("epsilon_inf", 0.0)),
        ),
        (
            "E₁",
            f"{float(pending.get('e_1', 0.0)):.4f}",
            f"≤ {float(pending.get('epsilon_1', 0.0)):.4f}",
            float(pending.get("e_1", 0.0)) <= float(pending.get("epsilon_1", 0.0)),
        ),
    )
    with st.container(border=True):
        st.badge("Action required", color="orange", icon=":material/pending_actions:")
        st.caption(
            f"Population matching reached its current maximum of "
            f"{int(pending.get('current_t_max', 0))} iterations."
        )
        criterion_columns = st.columns(3)
        for column, (label, current, target, met) in zip(criterion_columns, criteria):
            with column:
                st.markdown(f"**{label}**")
                st.metric("current", current)
                st.caption(f"target {target}")
                st.badge(
                    "Met" if met else "Pending",
                    color="green" if met else "orange",
                    icon=":material/check_circle:" if met else ":material/schedule:",
                )
        st.markdown(
            f"Would you like to extend the maximum iteration limit to "
            f"**{int(pending.get('proposed_t_max', 0))}**?"
        )
        decision_id = str(pending["decision_id"])
        disabled = bool(view.decision_submitted or view.cancel_submitted)
        accept_column, reject_column = st.columns(2)
        if accept_column.button(
            "Accept",
            key=f"profile_decision_accept:{run_id}:{decision_id}",
            type="primary",
            width="stretch",
            disabled=disabled,
        ):
            submit_profile_decision(
                project_store,
                project_id,
                run_id,
                decision_id,
                True,
                int(pending["expected_revision"]),
            )
            st.rerun(scope="fragment")
        if reject_column.button(
            "Reject",
            key=f"profile_decision_reject:{run_id}:{decision_id}",
            width="stretch",
            disabled=disabled,
        ):
            submit_profile_decision(
                project_store,
                project_id,
                run_id,
                decision_id,
                False,
                int(pending["expected_revision"]),
            )
            st.rerun(scope="fragment")
        if view.decision_submitted:
            st.caption("Decision submitted. The worker will continue shortly.")


def render_profile_live_run_fragment(
    project_store: Any,
    project: Any,
    run_id: str,
    *,
    current_run_is_nonterminal: bool,
) -> None:
    """Own every live element so timed fragment reruns cannot accumulate UI."""

    @st.fragment(run_every=2.0 if current_run_is_nonterminal else None)
    def _live_run_fragment() -> None:
        reconcile_profile_run(project_store, project.project_id, run_id)
        view = _read_incremental_profile_run_view(
            project_store, project.project_id, run_id
        )
        _apply_headless_view_to_session(view, project_name=str(project.name))
        state = view.state
        context = dict(st.session_state.profile_run_progress_context or {})
        active_order_id = state.active_order_id
        order = _profile_progress_order(context, active_order_id)
        agent_type = str(order.get("agent_type") or "Agent type")
        stage1_history = [
            dict(envelope.get("snapshot") or {})
            for envelope in view.progress.get("stage1", [])
            if not active_order_id
            or str(envelope.get("order_id")) == str(active_order_id)
        ]
        stage2_history = [
            dict(envelope.get("snapshot") or {})
            for envelope in view.progress.get("stage2", [])
            if not active_order_id
            or str(envelope.get("order_id")) == str(active_order_id)
        ]

        progress_column, diagnostics_column = st.columns(
            [0.3, 0.7],
            vertical_alignment="top",
        )
        with progress_column:
            status_row = st.container(horizontal=True, vertical_alignment="center")
            with status_row:
                st.badge(
                    state.status.title(),
                    color=(
                        "green" if state.status == "completed"
                        else "red" if state.status == "failed"
                        else "gray" if state.status == "cancelled"
                        else "blue"
                    ),
                    icon=":material/progress_activity:",
                )
                st.caption(f"Worker health: {view.health} · {view.health_reason}")
            progress_host = st.empty()
            _render_profile_run_progress_card(progress_host)
            if state.status in {"queued", "starting", "running", "waiting"}:
                if st.button(
                    "Cancel generation",
                    key=f"profile_cancel:{run_id}",
                    width="stretch",
                    disabled=view.cancel_submitted,
                ):
                    request_profile_cancel(
                        project_store,
                        project.project_id,
                        run_id,
                    )
                    st.rerun(scope="fragment")
                if view.cancel_submitted:
                    st.caption("Cancellation requested. Waiting for a safe boundary.")

        with diagnostics_column:
            if stage2_history:
                st.plotly_chart(
                    ChartType.stage2_fit_trend(stage2_history),
                    width="stretch",
                    key=f"live_s2_fit:{run_id}:{active_order_id}",
                )
                st.plotly_chart(
                    ChartType.stage2_scoring_trend(stage2_history),
                    width="stretch",
                    key=f"live_s2_scoring:{run_id}:{active_order_id}",
                )
                st.plotly_chart(
                    ChartType.stage2_pool_trend(stage2_history),
                    width="stretch",
                    key=f"live_s2_pool:{run_id}:{active_order_id}",
                )
            elif stage1_history:
                st.plotly_chart(
                    ChartType.stage1_fit_trend(stage1_history),
                    width="stretch",
                    key=f"live_s1_fit:{run_id}:{active_order_id}",
                )
                st.plotly_chart(
                    ChartType.stage1_population_trend(stage1_history),
                    width="stretch",
                    key=f"live_s1_population:{run_id}:{active_order_id}",
                )
            _render_live_fit_table(
                stage1_history,
                stage2_history,
                agent_type=agent_type,
            )

        _render_headless_stage1_decision(
            project_store=project_store,
            project_id=project.project_id,
            run_id=run_id,
            view=view,
        )

        if state.is_terminal:
            terminal_marker = (run_id, state.revision)
            if st.session_state.get("profile_terminal_rerun_marker") != terminal_marker:
                st.session_state.profile_terminal_rerun_marker = terminal_marker
                st.rerun()

    _live_run_fragment()


def render_live_progress_section() -> None:
    ensure_profile_ui_session_state()
    project_store, project = _profile_project_context()
    run_id = str(st.session_state.get("profile_active_run_id") or "")
    if not run_id:
        return
    render_profile_live_run_fragment(
        project_store,
        project,
        run_id,
        current_run_is_nonterminal=bool(st.session_state.run_in_progress),
    )

def _profile_result_download() -> tuple[ProfileResultDownload | None, str | None]:
    """Resolve only completed results for the active project and run."""
    if st.session_state.get("run_in_progress") or st.session_state.get("profile_run_status") in {
        "running", "waiting", "queued", "starting", "failed", "cancelled",
    }:
        return None, None
    payload = st.session_state.get("run_result_payload") or {}
    if payload.get("status") in {"running", "waiting", "failed", "cancelled"}:
        return None, None
    project_id = st.session_state.get(PRE_SIMULATION_ACTIVE_PROJECT_ID_KEY)
    if not project_id:
        return None, None
    store = get_pre_simulation_project_store(st.session_state)
    run_id = payload.get("run_id") or payload.get("batch_run_id") or st.session_state.get("profile_active_run_id")
    fingerprint = (payload.get("publication") or {}).get("fingerprint")
    try:
        return prepare_profile_result_download(
            store, str(project_id), run_id=str(run_id) if run_id else None,
            publication_fingerprint=fingerprint,
        ), None
    except ProfileResultNotReadyError:
        return None, None
    except ProfileResultDownloadError as exc:
        return None, str(exc)


def _render_stage1_candidate_pool(result: ProfileResultDownload) -> None:
    try:
        payload = read_stage1_candidate_result(result)
    except ProfileResultDownloadError as exc:
        st.error(str(exc))
        return
    if payload is None:
        return
    candidates = payload["candidates"]
    prefix = f"profile_stage1_pool:{result.project_id}:{result.run_id}:{result.publication_fingerprint}:{result.analysis_fingerprint}"
    with st.container(key="profile_stage1_pool_view"):
        st.subheader("Stage 1 candidate pool")
        if not candidates:
            return
        filters = st.columns(3)
        orders = filters[0].multiselect("Order", sorted({str(row.get("order_id") or "") for row in candidates}), key=prefix + ":orders")
        types = filters[1].multiselect("Agent type", sorted({row["agent_type"] for row in candidates}), key=prefix + ":types")
        selection = filters[2].selectbox("Final selection", ["All candidates", "Selected for final", "Not selected"], key=prefix + ":selection")
        filtered = [row for row in candidates
                    if (not orders or str(row.get("order_id") or "") in orders)
                    and (not types or row["agent_type"] in types)
                    and (selection == "All candidates" or row["selected_for_final"] == (selection == "Selected for final"))]
        rows = [{key: value for key, value in row.items() if key not in {"raw_response", "narrative_json"}}
                for row in candidate_csv_rows(candidates)]
        columns = list(dict.fromkeys(key for row in rows for key in row))
        leading = ["acceptance_position", "order_id", "agent_type", "selected_for_final", "final_profile_id"]
        trailing = ["acceptance_step", "step_accepted", "narrative_available", "raw_response_available", "candidate_id", "batch_run_id", "child_run_id", "provenance_method"]
        columns = leading + [key for key in columns if key not in leading + trailing] + trailing
        visible_ids = {row["candidate_id"] for row in filtered}
        rows = [row for row in rows if row["candidate_id"] in visible_ids]
        table = pd.DataFrame(rows, columns=columns)
        table["final_profile_id"] = pd.array(table["final_profile_id"], dtype="Int64")
        st.dataframe(table, width="stretch", hide_index=True, column_config={
            "acceptance_position": "Candidate", "order_id": "Order", "agent_type": "Agent type",
            "selected_for_final": "Selected", "final_profile_id": "Final profile ID",
        })


def _render_profile_result_download(result: ProfileResultDownload | None, error: str | None) -> None:
    if error:
        st.error(f"Result download unavailable: {error}")
    if result is None:
        return
    _render_stage1_candidate_pool(result)
    store = get_pre_simulation_project_store(st.session_state)

    def download_bytes() -> bytes:
        # Deferred downloads run outside the script context: use frozen project
        # and publication identities, never session state or Streamlit commands.
        return build_profile_result_archive(
            store, result.project_id, result.run_id,
            result.publication_fingerprint, result.analysis_fingerprint,
        )[1]

    st.download_button(
        "Download result", data=download_bytes, file_name=result.file_name,
        mime="application/zip", on_click="ignore", width="stretch",
        icon=":material/download:",
        key=f"profile_result_download:{result.project_id}:{result.run_id}:{result.publication_fingerprint}:{result.analysis_fingerprint}",
    )


def render_final_result_section() -> None:
    ensure_profile_ui_session_state()
    download_result, download_error = _profile_result_download()
    durable_result = st.session_state.get("run_result_payload")
    run_payload = (
        dict(durable_result.get("batch", {}) or {})
        if isinstance(durable_result, dict)
        and durable_result.get("schema_version") == "profile_headless_result.v1"
        else durable_result
    )
    if not run_payload and download_result is not None:
        _render_section_header(
            "Results and export", badge="Published", badge_color="green",
            badge_icon=":material/check_circle:",
        )
    elif not run_payload:
        _render_section_header(
            "Results and export",
            badge="Not available",
            badge_color="gray",
            badge_icon=":material/hourglass_empty:",
        )
    elif st.session_state.get("batch_result_paths"):
        _render_section_header(
            "Results and export",
            badge="Published",
            badge_color="green",
            badge_icon=":material/check_circle:",
        )
    elif (
        run_payload.get("schema_version") == "profile_sampler_batch_result.v1"
        and run_payload.get("canonical_ready")
    ):
        _render_section_header(
            "Results and export",
            badge="Failed",
            badge_color="red",
            badge_icon=":material/error:",
        )
    elif run_payload.get("schema_version") == "profile_sampler_batch_result.v1":
        _render_section_header(
            "Results and export",
            badge="Blocked",
            badge_color="orange",
            badge_icon=":material/block:",
        )
    else:
        _render_section_header(
            "Results and export",
            badge="Complete",
            badge_color="green",
            badge_icon=":material/check_circle:",
        )
    with st.container(border=True):
        run_summary = dict(st.session_state.get("run_result_summary", {}) or {})

        if not run_payload:
            st.caption(
                "Completed results are available for download."
                if download_result is not None
                else "Final results will appear here after a run completes."
            )
            _render_profile_result_download(download_result, download_error)
            return

        if run_payload.get("schema_version") == "profile_sampler_batch_result.v1":
            orders = list(run_payload.get("orders", []) or [])
            completed_count = sum(
                1 for order in orders if order.get("status") == "completed"
            )
            requested_total = sum(
                int(order.get("requested_count", 0) or 0) for order in orders
            )
            produced_total = sum(
                int(order.get("produced_count", 0) or 0) for order in orders
            )
            summary_cols = st.columns(4)
            summary_cols[0].metric("Batch status", str(run_payload.get("status")))
            summary_cols[1].metric(
                "Completed orders", f"{completed_count}/{len(orders)}"
            )
            summary_cols[2].metric(
                "Profiles", f"{produced_total}/{requested_total}"
            )
            summary_cols[3].metric(
                "Combined output",
                "Ready" if run_payload.get("canonical_ready") else "Blocked",
            )
            st.subheader("Order Results")
            st.dataframe(pd.DataFrame(orders), hide_index=True, width="stretch")
            stage1_rows, mmr_rows = _persisted_batch_fit_table_rows(
                dict(st.session_state.get("profile_progress_envelopes") or {}),
                dict(st.session_state.get("profile_run_progress_context") or {}),
            )
            if stage1_rows:
                st.subheader("Stage 1 target fit")
                _render_dataframe(
                    _fit_table_display_dataframe(stage1_rows),
                    hide_index=True,
                    width="stretch",
                )
            if mmr_rows:
                st.subheader("Stage 1 versus MMR fit")
                _render_dataframe(
                    _fit_table_display_dataframe(mmr_rows),
                    hide_index=True,
                    width="stretch",
                )
            for order in orders:
                order_id = str(order.get("order_id"))
                if order.get("status") == "failed":
                    error = order.get("error") or {}
                    st.badge(
                        f"{order_id} failed",
                        color="red",
                        icon=":material/error:",
                    )
                    st.caption(
                        f"{order_id} · {order.get('agent_type')}: "
                        f"{error.get('stage', 'runtime')} — "
                        f"{error.get('message', 'Unknown failure')}"
                    )
            if st.session_state.get("batch_result_paths"):
                st.badge(
                    "Published",
                    color="green",
                    icon=":material/check_circle:",
                )
                st.caption("The combined agent population is ready.")
            elif run_payload.get("canonical_ready"):
                st.badge(
                    "Publication failed",
                    color="red",
                    icon=":material/error:",
                )
                st.caption(
                    st.session_state.run_error
                    or "Canonical publication failed after batch completion."
                )
            else:
                st.badge(
                    "Publication blocked",
                    color="orange",
                    icon=":material/block:",
                )
                st.caption(
                    "Canonical publication is blocked because every order did not complete."
                )
            _render_profile_result_download(download_result, download_error)
            return

        summary_cols = st.columns(4)
        summary_cols[0].metric("Result source", str(run_summary.get("source") or run_payload.get("source") or "unknown"))
        fit_metrics = dict(run_payload.get("fit_metrics", {}) or {})
        summary_cols[1].metric(
            "Population fit",
            f"E∞={float(fit_metrics.get('e_inf', 0.0)):.4f}, E1={float(fit_metrics.get('e_1', 0.0)):.4f}",
        )
        summary_cols[2].metric("Termination", str(run_summary.get("termination_reason") or run_payload.get("termination_reason") or "unknown"))
        summary_cols[3].metric("Total LLM requests", int(run_summary.get("total_llm_calls") or run_payload.get("metadata", {}).get("total_llm_calls", 0)))

        stage2_history = list(
            run_payload.get("stage2_progress_history")
            or st.session_state.get("run_stage2_progress_history", [])
            or []
        )

        # ── Stage 1 — Full Convergence History ─────────────────────
        stage1_history = list(st.session_state.get("run_progress_history", []) or [])
        result_agent_type = str(
            run_payload.get("agent_type")
            or getattr(st.session_state.get("run_result_state"), "agent_type", "")
            or "Agent type"
        )
        final_s1_marginals: list[dict[str, Any]] = []
        if stage1_history:
            st.subheader("Population matching history")
            r1c1, r1c2 = st.columns(2)
            r1c1.plotly_chart(ChartType.stage1_fit_trend(stage1_history), width='stretch', key="final_s1_fit")
            r1c2.plotly_chart(ChartType.stage1_steering_trend(stage1_history), width='stretch', key="final_s1_steering")
            r2c1, r2c2 = st.columns(2)
            r2c1.plotly_chart(ChartType.stage1_population_trend(stage1_history), width='stretch', key="final_s1_population")
            r2c2.plotly_chart(ChartType.stage1_degeneracy_trend(stage1_history), width='stretch', key="final_s1_degeneracy")

            final_s1_marginals = list(
                stage1_history[-1].get("marginals", []) or []
            )
            if final_s1_marginals:
                st.subheader("Stage 1 target fit")
                _render_dataframe(
                    _fit_table_display_dataframe(
                        build_stage1_target_fit_rows(
                            result_agent_type,
                            final_s1_marginals,
                        )
                    ),
                    hide_index=True,
                    width="stretch",
                )

        # ── Stage 2 — Full Selection History ───────────────────────
        if stage2_history:
            st.subheader("Final profile selection history")
            s2c1, s2c2, s2c3 = st.columns(3)
            s2c1.plotly_chart(ChartType.stage2_fit_trend(stage2_history), width='stretch', key="final_s2_fit")
            s2c2.plotly_chart(ChartType.stage2_scoring_trend(stage2_history), width='stretch', key="final_s2_scoring")
            s2c3.plotly_chart(ChartType.stage2_pool_trend(stage2_history), width='stretch', key="final_s2_pool")

            final_s2_marginals = list(
                stage2_history[-1].get("marginals", []) or []
            )
            if final_s1_marginals and final_s2_marginals:
                st.subheader("Stage 1 versus MMR fit")
                _render_dataframe(
                    _fit_table_display_dataframe(
                        build_stage1_mmr_comparison_rows(
                            result_agent_type,
                            final_s1_marginals,
                            final_s2_marginals,
                        )
                    ),
                    hide_index=True,
                    width="stretch",
                )

            completed_s2 = dict(stage2_history[-1])
            selected_count = int(
                completed_s2.get("selected_count")
                or completed_s2.get("target_size")
                or len(list(run_payload.get("profiles", []) or []))
            )
            if "unique_selected_paths" in completed_s2:
                unique_selected_paths = int(completed_s2["unique_selected_paths"])
            else:
                unique_selected_paths = _count_unique_profile_paths(
                    list(run_payload.get("profiles", []) or [])
                )
            st.metric("Unique paths", f"{unique_selected_paths}/{selected_count}")
            repeated_count = max(selected_count - unique_selected_paths, 0)
            if repeated_count:
                st.caption(
                    f"{repeated_count} selected profiles repeat an existing categorical path."
                )

        st.subheader("Final Profile Table")
        _render_dataframe(_profiles_dataframe(run_payload), width='stretch')

        pruning_log = list(run_payload.get("pruning_log", []) or [])
        if pruning_log:
            st.subheader("Excluded profile combinations")
            st.caption(
                f"{len(pruning_log)} infeasible combinations applied before or "
                "discovered during Stage 1."
            )
            _render_dataframe(_pruning_log_dataframe(run_payload), width='stretch')

        # ── Parameter Updates ──────────────────────────────────────
        if stage1_history:
            st.subheader("Sampling parameter history")
            param_rows = build_parameter_updates_dataframe(stage1_history)
            if param_rows:
                _render_dataframe(pd.DataFrame(param_rows), width='stretch')

        _render_profile_result_download(download_result, download_error)


def render_app() -> None:
    ensure_profile_ui_session_state()
    project_store, project = _profile_project_context()
    _sync_active_profile_run(project_store, project)
    if not bool(st.session_state.get("pre_simulation:hosted", False)):
        st.set_page_config(page_title="Profile Builder", layout="wide")
    _render_profile_builder_flat_dark_theme()
    if _BITA_LOGO_PATH.is_file():
        st.image(str(_BITA_LOGO_PATH), width=170)
    st.title("Profile Builder")
    _render_pending_profile_toast()
    st.caption(
        "Define agent populations, generate their profiles, and review the "
        "combined population."
    )

    render_profile_order_identity_section()
    render_optimizer_setup_section()
    render_llm_provider_section()
    render_viability_contract_section()
    render_profile_orders_section()
    render_run_profile_builder_section()
    render_live_progress_section()
    render_final_result_section()


__all__ = [
    "CONFIG_DIR",
    "ChartType",
    "DEFAULT_SYSTEM_MESSAGE",
    "PROVIDER_DISPLAY_MAP",
    "ensure_profile_ui_session_state",
    "render_app",
    "render_final_result_section",
    "render_live_progress_section",
    "render_profile_live_run_fragment",
    "render_llm_provider_section",
    "render_optimizer_setup_section",
    "render_profile_order_identity_section",
    "render_profile_orders_section",
    "render_run_profile_builder_section",
    "render_viability_contract_section",
]


if __name__ == "__main__":
    render_app()
