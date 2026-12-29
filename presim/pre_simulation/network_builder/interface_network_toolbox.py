from __future__ import annotations

import asyncio
import copy
import html
import importlib.util
import io
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import networkx as nx
import pandas as pd
import streamlit as st
from shared_json_io import atomic_write_json_gzip, load_json

CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parents[1]

from pre_simulation.network_builder.llm import (
    llm_config_panel_network_engine as LLM_CONFIG_PANEL,
)
from pre_simulation.network_builder.llm import (
    llm_router_network_engine as LLM_ROUTER,
)
from pre_simulation.network_builder.contracts import registry as CONTRACT_REGISTRY
from pre_simulation.network_builder.headless import (
    NetworkRunRequest,
    load_network_review_result,
    read_active_network_run_id,
    read_network_run_view,
    reconcile_network_run,
    request_network_cancel,
    retry_network_run,
    start_network_run,
)
from pre_simulation.network_builder.headless.api import commit_network_export, read_network_export
from pre_simulation.network_builder.runtime import progress_projection as NETWORK_PROGRESS
from pre_simulation.network_builder.runtime.execution_runtime import (
    active_network_scopes, default_movement_config, run_network_request,
)
from pre_simulation.shared.contracts.agent_grounding_contract import (
    normalize_agent_grounding_manifest,
)
from pre_simulation.shared.project_manager import ArtifactInput
from pre_simulation.shared.project_manager.models import sha256_path
from pre_simulation.shared.project_manager.session import (
    EXECUTION_TOKEN_KEY as PRE_SIMULATION_EXECUTION_TOKEN_KEY,
    PROJECT_CHANGED_KEY as PRE_SIMULATION_PROJECT_CHANGED_KEY,
    ensure_active_project as ensure_pre_simulation_active_project,
    get_store as get_pre_simulation_project_store,
)
from pre_simulation.shared.run_progress_panel import (
    MinorStep,
    RunProgressView,
    render_run_progress,
)

NETWORK_SANDBOX_MODULE_PATH = (
    CURRENT_DIR / "runtime" / "network_sandbox_v0_0001.py"
)
HANDOFF_EXPORT_MODULE_PATH = CURRENT_DIR / "handoff_export.py"
MOVEMENT_REGISTRY_MODULE_PATH = (
    CURRENT_DIR / "movement" / "movement_registry.py"
)
LOGIC_REGISTRY_MODULE_PATH = (
    CURRENT_DIR / "logic" / "logic_registry.py"
)
MOVEMENT_GIF_GENERATOR_MODULE_PATH = (
    CURRENT_DIR / "movement" / "movement_gif_generator.py"
)
NETWORK_RESULT_DIR: Path = REPO_ROOT / "network_result"
CONTRACT_MODULE_PATH = (
    REPO_ROOT
    / "pre_simulation"
    / "shared"
    / "contracts"
    / "end_to_end_contract.py"
)


# interface_network_toolbox.py -> network_builder -> pre_simulation -> presim -> repo root
_BITA_LOGO_PATH = Path(__file__).resolve().parents[3] / "BITA-main-page.png"

NETWORK_BUILDER_FLAT_DARK_CSS = """
<style>
    .stApp:has(.network-builder-flat-page-marker),
    body:has(.network-builder-flat-page-marker) {
        --network-flat-bg: #000000;
        --network-flat-well: #020202;
        --network-flat-inset: #030303;
        --network-flat-surface: #050505;
        --network-flat-metric: #080808;
        --network-flat-raised: #090909;
        --network-flat-border: #242424;
        --network-flat-border-strong: #343434;
        --network-flat-text: #f5f5f5;
        --network-flat-soft: #c8c8c8;
        --network-flat-muted: #8d8d8d;
        --network-flat-accent: #8fb7ff;
        background: var(--network-flat-bg);
        color: var(--network-flat-text);
    }
    .network-builder-flat-page-marker {
        display: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stMarkdownContainer"]:has(
        > .network-builder-flat-page-marker
    ) {
        display: none;
    }
    .stApp:has(.network-builder-flat-page-marker),
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stAppViewContainer"],
    .stApp:has(.network-builder-flat-page-marker) [data-testid="stMain"],
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stMainBlockContainer"] {
        background: var(--network-flat-bg);
        color: var(--network-flat-text);
    }
    .stApp:has(.network-builder-flat-page-marker)
    header[data-testid="stHeader"],
    .stApp:has(.network-builder-flat-page-marker)
    section[data-testid="stSidebar"] {
        background: var(--network-flat-bg);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    section[data-testid="stSidebar"] {
        border-right: 1px solid var(--network-flat-border);
    }
    .stApp:has(.network-builder-flat-page-marker) h1,
    .stApp:has(.network-builder-flat-page-marker) h2,
    .stApp:has(.network-builder-flat-page-marker) h3,
    .stApp:has(.network-builder-flat-page-marker) h4,
    .stApp:has(.network-builder-flat-page-marker) h5,
    .stApp:has(.network-builder-flat-page-marker) h6,
    .stApp:has(.network-builder-flat-page-marker) p,
    .stApp:has(.network-builder-flat-page-marker) li,
    .stApp:has(.network-builder-flat-page-marker) label,
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stMarkdownContainer"] {
        color: var(--network-flat-text);
    }
    .stApp:has(.network-builder-flat-page-marker) h1 {
        color: #ffffff;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stCaptionContainer"],
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stCaptionContainer"] p {
        color: var(--network-flat-muted);
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stWidgetLabel"],
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stWidgetLabel"] p {
        color: var(--network-flat-muted);
        font-size: .66rem;
        font-weight: 750;
        letter-spacing: .06em;
        text-transform: uppercase;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stVerticalBlockBorderWrapper"],
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stVerticalBlock"][data-test-scroll-behavior],
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stForm"] {
        border-color: var(--network-flat-border);
        border-radius: 2px;
        background: var(--network-flat-surface);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stExpander"] {
        border: 1px solid var(--network-flat-border);
        border-radius: 2px;
        background: var(--network-flat-well);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stExpander"] details,
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stExpander"] summary {
        border-radius: 2px;
        background: transparent;
        color: var(--network-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stExpander"] summary:hover {
        background: #171717;
        color: #ffffff;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-baseweb="tab-list"] {
        border-bottom: 1px solid var(--network-flat-border);
        background: transparent;
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    button[data-baseweb="tab"],
    .stApp:has(.network-builder-flat-page-marker) button[role="tab"] {
        border-radius: 2px 2px 0 0;
        background: transparent;
        color: var(--network-flat-muted);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    button[data-baseweb="tab"]:hover,
    .stApp:has(.network-builder-flat-page-marker) button[role="tab"]:hover {
        background: #171717;
        color: var(--network-flat-soft);
    }
    .stApp:has(.network-builder-flat-page-marker)
    button[data-baseweb="tab"][aria-selected="true"],
    .stApp:has(.network-builder-flat-page-marker)
    button[role="tab"][aria-selected="true"] {
        border-bottom-color: var(--network-flat-accent);
        background: var(--network-flat-inset);
        color: #ffffff;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stButton"] button,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stDownloadButton"] button,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stLinkButton"] a,
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stFileUploaderDropzone"] button {
        min-height: 2.35rem;
        border: 1px solid #f5f5f5;
        border-radius: 2px;
        background: #f5f5f5;
        color: #000000;
        box-shadow: none;
        font-size: .74rem;
        font-weight: 780;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stButton"] button p,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button p,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stDownloadButton"] button p,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stLinkButton"] a p,
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stFileUploaderDropzone"] button p {
        color: #000000;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stButton"] button:hover,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button:hover,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stDownloadButton"] button:hover,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stLinkButton"] a:hover,
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stFileUploaderDropzone"] button:hover {
        border-color: #ffffff;
        background: #ffffff;
        color: #000000;
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stButton"] button:disabled,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button:disabled,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stDownloadButton"] button:disabled,
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stFileUploaderDropzone"] button:disabled {
        border-color: #303030;
        background: #141414;
        color: #606060;
        box-shadow: none;
        cursor: not-allowed;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stButton"] button:disabled p,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button:disabled p,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stDownloadButton"] button:disabled p,
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stFileUploaderDropzone"] button:disabled p {
        color: #606060;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stButton"] button:focus-visible,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stFormSubmitButton"] button:focus-visible,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stDownloadButton"] button:focus-visible,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stLinkButton"] a:focus-visible,
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stFileUploaderDropzone"] button:focus-visible,
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a:focus-visible,
    .stApp:has(.network-builder-flat-page-marker)
    button[data-baseweb="tab"]:focus-visible,
    .stApp:has(.network-builder-flat-page-marker)
    button[role="tab"]:focus-visible,
    .stApp:has(.network-builder-flat-page-marker) input:focus-visible,
    .stApp:has(.network-builder-flat-page-marker) textarea:focus-visible,
    .stApp:has(.network-builder-flat-page-marker) [role="slider"]:focus-visible,
    body:has(.network-builder-flat-page-marker)
    [role="option"]:focus-visible {
        outline: 2px solid var(--network-flat-accent);
        outline-offset: 2px;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-baseweb="select"] > div,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-baseweb="input"],
    .stApp:has(.network-builder-flat-page-marker)
    div[data-baseweb="textarea"],
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stNumberInput"] > div > div,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stTextInputRootElement"] {
        border-color: var(--network-flat-border-strong);
        border-radius: 2px;
        background: var(--network-flat-raised);
        color: var(--network-flat-text);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-baseweb="select"] > div:hover,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-baseweb="input"]:hover,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-baseweb="textarea"]:hover {
        border-color: #505050;
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-baseweb="select"] > div:focus-within,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-baseweb="input"]:focus-within,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-baseweb="textarea"]:focus-within,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stNumberInput"] > div > div:focus-within,
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stTextInputRootElement"]:focus-within {
        border-color: var(--network-flat-accent);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker) input,
    .stApp:has(.network-builder-flat-page-marker) textarea {
        background: transparent;
        color: var(--network-flat-text);
    }
    .stApp:has(.network-builder-flat-page-marker) input::placeholder,
    .stApp:has(.network-builder-flat-page-marker) textarea::placeholder {
        color: #606060;
        opacity: 1;
    }
    .stApp:has(.network-builder-flat-page-marker) input:disabled,
    .stApp:has(.network-builder-flat-page-marker) textarea:disabled {
        color: #606060;
        -webkit-text-fill-color: #606060;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stNumberInput"] button {
        border-color: var(--network-flat-border-strong);
        border-radius: 2px;
        background: transparent;
        color: var(--network-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stNumberInput"] button:hover {
        background: #171717;
        color: #ffffff;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stFileUploaderDropzone"] {
        border: 1px solid var(--network-flat-border-strong);
        border-radius: 2px;
        background: var(--network-flat-raised);
        color: var(--network-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stFileUploaderFile"] {
        border: 1px solid var(--network-flat-border);
        border-radius: 2px;
        background: var(--network-flat-metric);
        color: var(--network-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    span[data-baseweb="tag"] {
        border: 1px solid #d8d8d8;
        border-radius: 2px;
        background: #f5f5f5;
        color: #000000;
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    span[data-baseweb="tag"] span {
        color: #000000;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stCheckbox"] label > div:first-child {
        border: 1px solid var(--network-flat-border-strong);
        border-radius: 2px;
        background: var(--network-flat-raised);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stCheckbox"] label:hover > div:first-child {
        border-color: #505050;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stCheckbox"]
    label:has(input[aria-checked="true"]) > div:first-child {
        border-color: #f5f5f5;
        background: #f5f5f5;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stCheckbox"]
    label:has(input:focus-visible) > div:first-child {
        outline: 2px solid var(--network-flat-accent);
        outline-offset: 2px;
    }
    .stApp:has(.network-builder-flat-page-marker)
    button[role="switch"] {
        border: 1px solid var(--network-flat-border-strong);
        background: #141414;
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    button[role="switch"][aria-checked="true"] {
        border-color: #f5f5f5;
        background: #f5f5f5;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-baseweb="slider"] [role="slider"] {
        border-color: #f5f5f5;
        background: #f5f5f5;
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-baseweb="slider"] [role="progressbar"] {
        background: var(--network-flat-soft);
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stDataFrame"],
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stMetric"] {
        border: 1px solid var(--network-flat-border);
        border-radius: 2px;
        background: var(--network-flat-metric);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stDataFrame"] button {
        border: 0;
        border-radius: 2px;
        background: transparent;
        color: var(--network-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    div[data-testid="stDataFrame"] button:hover {
        background: #171717;
        color: #ffffff;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stAlert"],
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stAlertContainer"] {
        border: 1px solid var(--network-flat-border-strong);
        border-radius: 2px;
        background: var(--network-flat-metric);
        color: var(--network-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stBadge"],
    .stApp:has(.network-builder-flat-page-marker)
    .stMarkdownBadge {
        border: 1px solid var(--network-flat-border-strong);
        border-radius: 2px;
        background: #0b0b0b;
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stCode"],
    .stApp:has(.network-builder-flat-page-marker) pre {
        border-color: var(--network-flat-border);
        border-radius: 2px;
        background: var(--network-flat-metric);
        color: var(--network-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stMarkdownContainer"] code {
        border: 1px solid var(--network-flat-border-strong);
        border-radius: 2px;
        background: var(--network-flat-raised);
        color: var(--network-flat-accent);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stCode"] button {
        border: 1px solid var(--network-flat-border-strong);
        border-radius: 2px;
        background: transparent;
        color: var(--network-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stCode"] button:hover {
        background: #171717;
        color: #ffffff;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stSpinner"] {
        color: var(--network-flat-muted);
    }
    .stApp:has(.network-builder-flat-page-marker) hr {
        border-color: var(--network-flat-border);
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a {
        border-radius: 2px;
        background: transparent;
        color: var(--network-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a:hover {
        background: #171717;
        color: #ffffff;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a[aria-current="page"] {
        background: #f5f5f5;
        color: #000000;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a[aria-current="page"] p,
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stSidebarNav"] a[aria-current="page"] span {
        color: #000000;
    }
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stMainBlockContainer"],
    .stApp:has(.network-builder-flat-page-marker)
    [data-testid="stSidebarContent"],
    .stApp:has(.network-builder-flat-page-marker) textarea {
        scrollbar-color: #555555 #111111;
    }
    body:has(.network-builder-flat-page-marker)
    [data-baseweb="popover"] > div,
    body:has(.network-builder-flat-page-marker)
    [data-baseweb="menu"],
    body:has(.network-builder-flat-page-marker)
    [role="listbox"] {
        border: 1px solid var(--network-flat-border-strong);
        border-radius: 2px;
        background: var(--network-flat-raised);
        color: var(--network-flat-text);
        box-shadow: none;
        scrollbar-color: #555555 #111111;
    }
    body:has(.network-builder-flat-page-marker) [role="option"] {
        border-radius: 2px;
        background: transparent;
        color: var(--network-flat-soft);
    }
    body:has(.network-builder-flat-page-marker) [role="option"]:hover,
    body:has(.network-builder-flat-page-marker)
    [role="option"][aria-selected="true"] {
        background: #171717;
        color: #ffffff;
    }
    body:has(.network-builder-flat-page-marker)
    [data-baseweb="tooltip"] {
        border: 1px solid var(--network-flat-border-strong);
        border-radius: 2px;
        background: #171717;
        color: var(--network-flat-text);
        box-shadow: none;
    }
    body:has(.network-builder-flat-page-marker)
    [data-testid="stDialog"] [role="dialog"],
    body:has(.network-builder-flat-page-marker)
    [data-baseweb="modal"] [role="dialog"] {
        border: 1px solid var(--network-flat-border-strong);
        border-radius: 2px;
        background: var(--network-flat-surface);
        color: var(--network-flat-text);
        box-shadow: none;
    }
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] [data-testid="stWidgetLabel"],
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] [data-testid="stWidgetLabel"] p {
        color: var(--network-flat-muted);
        font-size: .66rem;
        font-weight: 750;
        letter-spacing: .06em;
        text-transform: uppercase;
    }
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-baseweb="select"] > div,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-baseweb="input"],
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-baseweb="textarea"],
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stNumberInput"] > div > div,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stTextInputRootElement"] {
        border-color: var(--network-flat-border-strong);
        border-radius: 2px;
        background: var(--network-flat-raised);
        color: var(--network-flat-text);
        box-shadow: none;
    }
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-baseweb="select"] > div:focus-within,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-baseweb="input"]:focus-within,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-baseweb="textarea"]:focus-within,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stNumberInput"] > div > div:focus-within,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stTextInputRootElement"]:focus-within {
        border-color: var(--network-flat-accent);
        box-shadow: none;
    }
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] input,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] textarea {
        background: transparent;
        color: var(--network-flat-text);
    }
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] input::placeholder,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] textarea::placeholder {
        color: #606060;
        opacity: 1;
    }
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stButton"] button,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stFormSubmitButton"] button,
    body:has(.network-builder-flat-page-marker)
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
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stButton"] button p,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stFormSubmitButton"] button p,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stDownloadButton"] button p {
        color: #000000;
    }
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stButton"] button:hover,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stFormSubmitButton"] button:hover,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stDownloadButton"] button:hover {
        border-color: #ffffff;
        background: #ffffff;
        color: #000000;
        box-shadow: none;
    }
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stButton"] button:disabled,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stFormSubmitButton"] button:disabled,
    body:has(.network-builder-flat-page-marker)
    [role="dialog"] div[data-testid="stDownloadButton"] button:disabled {
        border-color: #303030;
        background: #141414;
        color: #606060;
        box-shadow: none;
        cursor: not-allowed;
    }
    body:has(.network-builder-flat-page-marker)
    [data-testid="stToast"] {
        border: 1px solid var(--network-flat-border-strong);
        border-radius: 2px;
        background: var(--network-flat-metric);
        color: var(--network-flat-soft);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker) .mp-run-card,
    .stApp:has(.network-builder-flat-page-marker) .mp-run-activity {
        border: 1px solid var(--network-flat-border-strong);
        border-radius: 2px;
        background: var(--network-flat-surface);
        box-shadow: none;
    }
    .stApp:has(.network-builder-flat-page-marker) .mp-spinner {
        border-color: var(--network-flat-border-strong);
        border-top-color: var(--network-flat-accent);
    }
    .stApp:has(.network-builder-flat-page-marker) .mp-description,
    .stApp:has(.network-builder-flat-page-marker) .mp-detail {
        color: var(--network-flat-muted);
    }
    .stApp:has(.network-builder-flat-page-marker) .mp-minor-list {
        border-left-color: var(--network-flat-border-strong);
    }
    .stApp:has(.network-builder-flat-page-marker) .mp-success,
    .stApp:has(.network-builder-flat-page-marker) .mp-check {
        background: #82d9bd;
        color: #000000;
    }
    .stApp:has(.network-builder-flat-page-marker) .mp-waiting {
        background: #e2bd72;
        color: #000000;
    }
    .stApp:has(.network-builder-flat-page-marker) .mp-error {
        background: #ff9898;
        color: #000000;
    }
    .stApp:has(.network-builder-flat-page-marker) .mp-cancelled {
        background: var(--network-flat-muted);
        color: #000000;
    }
</style>
"""


def _network_project_context():
    project = ensure_pre_simulation_active_project(st.session_state)
    store = get_pre_simulation_project_store(st.session_state)
    loaded_key = "pre_simulation:network_builder:loaded_project_id"
    if st.session_state.get(loaded_key) != project.project_id:
        for key, default in _SESSION_DEFAULTS.items():
            st.session_state[key] = copy.deepcopy(default)
        for key in list(st.session_state.keys()):
            if str(key).startswith("network_project_source_"):
                st.session_state.pop(key, None)
        st.session_state[loaded_key] = project.project_id
        st.session_state[PRE_SIMULATION_PROJECT_CHANGED_KEY] = False
    return store, project


class _ProjectGroundingUpload(io.BytesIO):
    def __init__(self, content: bytes, name: str):
        super().__init__(content)
        self.name = str(name)


def _load_network_project_source(*, announce_change: bool = False):
    store, project = _network_project_context()
    resolution = store.resolve_network_source(project.project_id)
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
    previous = str(
        st.session_state.get("network_project_source_fingerprint") or ""
    )
    current = resolution.publication.publication_fingerprint
    upload = _ProjectGroundingUpload(
        content, "agent_grounding_manifest.json"
    )
    validation = eval_uploaded_grounding_manifest(upload)
    if not validation.get("valid"):
        raise ValueError(
            "; ".join(validation.get("errors") or ["Invalid project grounding"])
        )
    st.session_state.network_csv_validation = validation
    st.session_state.pop("network_project_source_bytes", None)
    st.session_state["network_project_source_fingerprint"] = current
    st.session_state["network_project_source_subsystem"] = resolution.subsystem
    st.session_state["network_project_source_pathways"] = (
        resolution.pathways_included
    )
    st.session_state["network_project_source_warning"] = (
        (
            "The project grounding publication changed after it was previewed. "
            "Network input was refreshed to the current project content."
        )
        if announce_change and previous and previous != current
        else resolution.warning
    )
    st.session_state["network_input_source_kind"] = "project"
    return validation, resolution


def _refresh_network_project_source_if_needed():
    if st.session_state.get("network_input_source_kind") != "project":
        return None
    store, project = _network_project_context()
    resolution = store.resolve_network_source(project.project_id)
    loaded = str(
        st.session_state.get("network_project_source_fingerprint") or ""
    )
    if loaded != resolution.publication.publication_fingerprint:
        return _load_network_project_source(announce_change=True)
    return st.session_state.get("network_csv_validation"), resolution




CONNECTION_CONTRACT_OPTIONS: list[str] = list(CONTRACT_REGISTRY.CONTRACT_NAMES)
CONNECTION_CONTRACT_LABELS: dict[str, str] = {
    "homophily": "Similarity (homophily)",
    "heterophily": "Difference (heterophily)",
    "custom": "Custom connection rule",
    "no_llm": "No LLM — connections in both directions",
    "no_network": "No network",
}
BETWEEN_TYPE_CONTRACT_LABELS = {
    **CONNECTION_CONTRACT_LABELS,
    "no_llm": "No LLM — source → target",
}
PROMPT_MODE_LABELS: dict[str, str] = {
    **CONNECTION_CONTRACT_LABELS,
    "None": CONNECTION_CONTRACT_LABELS["no_llm"],
    "manual": CONNECTION_CONTRACT_LABELS["custom"],
    "mixed": "Mixed rules",
}
APPLY_ALL_AGENT_TYPES = "Apply to all"

LOGIC_UI_LABELS: dict[str, str] = {
    "density": "Share of pairs met",
    "average_degree": "Average encounters per agent",
    "average_path_length": "Average separation",
    "degree_centrality": "Most-connected agent",
    "giant_component": "Largest connected group",
}
LOGIC_UI_HELP: dict[str, str] = {
    "density": "Stop when the selected share of possible pairs has encountered one another.",
    "average_degree": "Stop when agents have reached the selected average number of unique encounters.",
    "average_path_length": "Stop when the encounter network reaches the selected average shortest-path length.",
    "degree_centrality": "Stop when the most-connected agent reaches the selected centrality.",
    "giant_component": "Stop when the largest connected group reaches the selected share of agents.",
}

def _normalize_connection_contract_payload(
    payload: dict[str, Any] | None,
    *,
    default_name: str = "homophily",
) -> dict[str, Any]:
    normalized_payload = dict(payload or {})
    nested = normalized_payload.get("connection_contract")
    if isinstance(nested, dict):
        normalized_payload = {**normalized_payload, **dict(nested)}
    if "name" in normalized_payload:
        raw_name_value = normalized_payload.get("name")
    elif "contract_name" in normalized_payload:
        raw_name_value = normalized_payload.get("contract_name")
    elif "prompt_mode" in normalized_payload:
        raw_name_value = normalized_payload.get("prompt_mode")
        if raw_name_value is None:
            raw_name_value = "None"
    else:
        raw_name_value = default_name
    raw_name = str(raw_name_value or default_name).strip()
    name = {
        "None": "no_llm",
        "none": "no_llm",
        "manual": "custom",
    }.get(raw_name, raw_name.lower())
    if name not in CONNECTION_CONTRACT_OPTIONS:
        name = default_name
    editable_content = str(
        normalized_payload.get(
            "editable_content",
            normalized_payload.get("additional_criteria", ""),
        )
        or ""
    ).strip()
    if name == "custom" and not editable_content:
        legacy_parts = [
            str(normalized_payload.get(key, "") or "").strip()
            for key in ("prompt_profile", "prompt_task")
        ]
        editable_content = "\n\n".join(part for part in legacy_parts if part)
    return {
        "name": name,
        "include_profiles": (
            bool(normalized_payload.get("include_profiles", True))
            if name not in {"no_llm", "no_network"}
            else False
        ),
        "editable_content": editable_content,
    }


def _current_network_design() -> dict[str, Any]:
    return {
        "schema_version": "pre_simulation_network_design.v2",
        "contract_assignments": copy.deepcopy(dict(st.session_state.get("network_contract_assignments") or {})),
        "movement": copy.deepcopy(dict(st.session_state.get("network_movement_config") or {})),
        "inter_layer_orders": copy.deepcopy(dict(st.session_state.get("network_inter_layer_orders_config") or {})),
    }


def _active_within_network_types() -> list[str]:
    validation = dict(st.session_state.get("network_csv_validation") or {})
    types = list(dict(validation.get("type_summary") or {}))
    return active_network_scopes(_current_network_design(), types)[0]


def _network_export_only() -> bool:
    validation = dict(st.session_state.get("network_csv_validation") or {})
    types = list(dict(validation.get("type_summary") or {}))
    assignments = dict(st.session_state.get("network_contract_assignments") or {})
    return bool(types and all(name in assignments for name in types)
                and not any(active_network_scopes(_current_network_design(), types)))


def _connection_contract_requires_llm(payload: dict[str, Any] | None) -> bool:
    return (
        _normalize_connection_contract_payload(payload)["name"]
        not in {"no_llm", "no_network"}
    )


def _inter_layer_orders_require_llm(order_payloads: list[dict[str, Any]]) -> bool:
    return any(
        _connection_contract_requires_llm(order_payload)
        for order_payload in list(order_payloads or [])
    )


def _build_inter_layer_order_spec(
    order_payload: dict[str, Any],
    movement_config: dict[str, Any],
) -> Any:
    normalized_order = _normalize_inter_layer_order_payload(order_payload, movement_config)
    return NETWORK_SANDBOX.InterLayerOrderSpec(
        order_id=str(normalized_order["order_id"]),
        bottom_layer_id=str(normalized_order["bottom_layer_id"]),
        top_layer_id=str(normalized_order["top_layer_id"]),
        bottom_movement=NETWORK_SANDBOX.MovementAssignmentSpec(
            module_id=str(normalized_order["bottom_movement"]["module_id"]),
            params=dict(normalized_order["bottom_movement"].get("params", {}) or {}),
        ),
        top_movement=NETWORK_SANDBOX.MovementAssignmentSpec(
            module_id=str(normalized_order["top_movement"]["module_id"]),
            params=dict(normalized_order["top_movement"].get("params", {}) or {}),
        ),
        logic_config=dict(normalized_order["logic_config"]),
        connection_contract=NETWORK_SANDBOX.ConnectionContractSpec(
            **dict(normalized_order["connection_contract"])
        ),
    )


GRID_SUBGRID_PAIRS: list[tuple[int, int]] = [
    (20, 20), (20, 10), (20, 5), (20, 4), (20, 2), (20, 1),
    (18, 18), (18, 9), (18, 6), (18, 3), (18, 2), (18, 1),
    (16, 16), (16, 8), (16, 4), (16, 2), (16, 1),
    (15, 15), (15, 5), (15, 3), (15, 1),
    (14, 14), (14, 7), (14, 2), (14, 1),
    (12, 12), (12, 6), (12, 4), (12, 3), (12, 2), (12, 1),
    (10, 10), (10, 5), (10, 4), (10, 2), (10, 1),
    (9, 9), (9, 3), (9, 1),
    (8, 8), (8, 4), (8, 2), (8, 1),
]


def _grid_pair_label(grid: int, sub: int) -> str:
    zones = (grid // sub) ** 2
    if grid == sub:
        return f"{grid}\u00d7{grid} grid, no subgrids (1 zone)"
    return f"{grid}\u00d7{grid} grid, {sub}\u00d7{sub} subgrids ({zones} zones)"


def _load_local_module(module_name: str, module_path: Path):
    module_spec = importlib.util.spec_from_file_location(module_name, module_path)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"Unable to load local module from {module_path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    return module


HANDOFF_EXPORT = _load_local_module(
    "simulation_engine_reimagined_handoff_export",
    HANDOFF_EXPORT_MODULE_PATH,
)
MOVEMENT_REGISTRY = _load_local_module(
    "simulation_engine_reimagined_network_movement_registry",
    MOVEMENT_REGISTRY_MODULE_PATH,
)
LOGIC_REGISTRY = _load_local_module(
    "simulation_engine_reimagined_network_logic_registry",
    LOGIC_REGISTRY_MODULE_PATH,
)
MOVEMENT_GIF_GENERATOR = _load_local_module(
    "simulation_engine_reimagined_network_movement_gif_generator",
    MOVEMENT_GIF_GENERATOR_MODULE_PATH,
)
END_TO_END_CONTRACT = _load_local_module(
    "simulation_engine_reimagined_end_to_end_contract",
    CONTRACT_MODULE_PATH,
)
NETWORK_SANDBOX = _load_local_module(
    "simulation_engine_reimagined_network_sandbox",
    NETWORK_SANDBOX_MODULE_PATH,
)
LOGIC_HANDLER = NETWORK_SANDBOX.LOGIC_HANDLER
CONFIG_DIR: Path = Path(LLM_CONFIG_PANEL.CONFIG_DIR)

PROVIDER_DISPLAY_MAP: dict[str, str] = dict(
    LLM_CONFIG_PANEL.PROVIDER_DISPLAY_MAP
)
PROVIDER_DISPLAY_NAME_BY_ID: dict[str, str] = {
    provider_id: display_name
    for display_name, provider_id in PROVIDER_DISPLAY_MAP.items()
}
MOVEMENT_MODULE_SPECS: dict[str, Any] = MOVEMENT_REGISTRY.get_movement_module_specs()
MOVEMENT_MODULE_OPTIONS: list[Any] = MOVEMENT_REGISTRY.list_movement_module_specs()
DEFAULT_MOVEMENT_MODULE_ID: str = str(MOVEMENT_REGISTRY.DEFAULT_MOVEMENT_MODULE_ID)
MOVEMENT_GIF_FALLBACK_TEXT: str = "GIF unavailable"
NETWORK_REPLAY_STREAM_INTERVAL_SECONDS: float = 0.3
NETWORK_REPLAY_COMPACT_MARKER_SIZE: float = 10.0
NETWORK_REPLAY_COMPACT_LABEL_FONT_SIZE: float = 4.5
NETWORK_REPLAY_EDGE_COLOR: str = "#2F6DB3"
NETWORK_REPLAY_EDGE_ALPHA: float = 0.65
NETWORK_REPLAY_EDGE_WIDTH: float = 1.8
NETWORK_REPLAY_MEETING_EDGE_COLOR: str = "#888888"
NETWORK_REPLAY_MEETING_EDGE_ALPHA: float = 0.50
NETWORK_REPLAY_MEETING_EDGE_WIDTH: float = 1.2
NETWORK_REPLAY_MEETING_EDGE_LINESTYLE: str = "--"
NETWORK_REPLAY_REJECTED_EDGE_COLOR: str = "#CC3333"
NETWORK_REPLAY_REJECTED_EDGE_ALPHA: float = 0.55
NETWORK_REPLAY_REJECTED_EDGE_WIDTH: float = 1.2
NETWORK_REPLAY_REJECTED_EDGE_LINESTYLE: str = "--"
NETWORK_REPLAY_ACCEPTED_EDGE_COLOR: str = "#2D8E3C"
NETWORK_REPLAY_ACCEPTED_EDGE_ALPHA: float = 0.65
NETWORK_REPLAY_ACCEPTED_EDGE_WIDTH: float = 1.8
NETWORK_REPLAY_ACCEPTED_EDGE_LINESTYLE: str = "-"
NETWORK_REPLAY_STEP_KEY_PREFIX: str = "network_replay_step_index__"
NETWORK_REPLAY_SELECTED_STEP_KEY_PREFIX: str = "network_replay_selected_step__"
NETWORK_REVIEW_ACTIVE_ITEM_KEY: str = "network_review_active_item_id"
NETWORK_FINAL_LAYER_GRAPH_HEIGHT: int = 360
NETWORK_FINAL_NODE_TABLE_HEIGHT: int = 280
NETWORK_RUN_PROGRESS_DETAIL_THROTTLE_SECONDS: float = 0.20

_SESSION_DEFAULTS: dict[str, object] = {
    "sim_loop_locked": False,
    "sim_loop_ordered_tags": [],
    "sim_loop_tags_input": [],
    "locked_execution_plan": None,
    "locked_decision_point_hooks": {},
    "network_csv_validation": None,
    "network_csv_locked": False,
    "network_contract_assignments": {},
    "network_contract_baseline": {},
    "network_prompts_locked": False,
    "network_prompt_validation_errors": [],
    "network_movement_config": {},
    "network_movement_locked": False,
    "network_inter_layer_orders_config": {},
    "network_inter_layer_orders_locked": False,
    "network_inter_layer_preview_payload": None,
    "network_preview_seed": None,
    "network_preview_payload": None,
    "network_run_result": None,
    "network_run_metadata": None,
    "network_project_publication": None,
    "network_headless_attempt_id": None,
    "network_headless_ignored_attempt_id": None,
    "network_export_projection_loaded": False,
    "network_inter_layer_editor_open": False,
    "network_headless_active": False,
    "network_headless_progress_cache": {},
    "network_headless_terminal_rerun_key": None,
    "network_headless_hydrated_attempt_id": None,
    "network_headless_committed_unified_path": None,
    "network_run_error": None,
    "network_run_status": "idle",
    "network_run_progress_context": {},
    "network_run_progress_snapshot": {},
    "network_run_progress_ui_state": {},
    "network_replay_step_index": 0,
    "movement_gif_generation_attempted": {},
    "movement_gif_asset_status": {},
    "network_pending_toast": None,
}


def ensure_llm_session_state() -> None:
    for key, default_value in _SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default_value
    LLM_CONFIG_PANEL.ensure_llm_config_panel_state_network_engine(
        concurrent_requests_default=15,
    )


def _queue_network_toast(
    message: str,
    icon: str = ":material/check_circle:",
) -> None:
    """Queue one transient, UI-only confirmation for the next rerun."""
    st.session_state["network_pending_toast"] = {
        "message": str(message),
        "icon": str(icon),
    }


def _consume_network_toast_payload(state: Any) -> dict[str, str] | None:
    payload = state.pop("network_pending_toast", None)
    if not isinstance(payload, dict) or not str(payload.get("message") or "").strip():
        return None
    return {
        "message": str(payload["message"]),
        "icon": str(payload.get("icon") or ":material/check_circle:"),
    }


def _render_pending_network_toast() -> None:
    payload = _consume_network_toast_payload(st.session_state)
    if payload is not None:
        st.toast(payload["message"], icon=payload["icon"], duration=2)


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


def _render_compact_summary(rows: list[tuple[str, Any]]) -> None:
    if not rows:
        return
    columns = st.columns(len(rows))
    for column, (label, value) in zip(columns, rows):
        column.caption(str(label))
        column.markdown(f"**{value if value not in (None, '') else '—'}**")


def _population_summary_rows(
    validation: dict[str, Any],
    *,
    source_label: str,
) -> list[tuple[str, Any]]:
    pathways = "Yes" if bool(
        validation.get("is_grounding_manifest")
        or validation.get("normalized_export_ready")
    ) else "No"
    return [
        ("Source", source_label),
        ("Agents", int(validation.get("agent_count", 0) or 0)),
        ("Agent types", len(dict(validation.get("type_summary", {}) or {}))),
        ("Pathways", pathways),
    ]


def _connection_assignment_rows(
    assignments: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for agent_type, raw_payload in dict(assignments or {}).items():
        payload = _normalize_connection_contract_payload(raw_payload)
        rows.append(
            {
                "Agent type": str(agent_type),
                "Connection rule": CONNECTION_CONTRACT_LABELS[payload["name"]],
                "Profiles": (
                    "N/A"
                    if payload["name"] in {"no_llm", "no_network"}
                    else "Yes" if payload["include_profiles"] else "No"
                ),
            }
        )
    return rows


def _result_diagnostic_counts(metadata: dict[str, Any] | None) -> dict[str, int]:
    payload = dict(metadata or {})
    return {
        "attempts": int(payload.get("llm_attempt_count", 0) or 0),
        "retries": int(payload.get("llm_retry_count", 0) or 0),
        "repaired": int(payload.get("llm_repaired_response_count", 0) or 0),
        "exhausted": int(payload.get("llm_failed_request_count", 0) or 0),
    }


def _locked_network_llm_descriptor() -> dict[str, Any] | None:
    descriptor = st.session_state.get(LLM_CONFIG_PANEL.LLM_CONFIG_LOCKED_KEY)
    return dict(descriptor) if isinstance(descriptor, dict) and descriptor else None


def _ensure_network_result_dir() -> Path:
    NETWORK_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    return NETWORK_RESULT_DIR


def _repo_root_path() -> Path:
    return CURRENT_DIR.parent


def _normalized_runtime_contract_context(
    runtime_contract_filename: str | Path | None,
) -> dict[str, Any]:
    contract_filename = Path(str(runtime_contract_filename or "")).name
    source_run_id = None
    if contract_filename:
        source_run_id = END_TO_END_CONTRACT.extract_profile_builder_network_builder_run_id(
            contract_filename
        )
    is_canonical_runtime_csv = source_run_id is not None
    resolved_path = None
    normalized_export_ready = False
    normalized_export_error = ""

    if not is_canonical_runtime_csv:
        normalized_export_error = (
            "Normalized simulation-engine export requires the canonical Phase 1 "
            "runtime CSV named "
            f"{END_TO_END_CONTRACT.AGENTS_PROFILE_BUILDER_TO_NETWORK_BUILDER_PREFIX}"
            "{run_id}.csv."
        )
    else:
        resolved_path = END_TO_END_CONTRACT.pathway_profile_memory_pathway_to_network_builder_path(
            _repo_root_path(),
            str(source_run_id),
        )
        if resolved_path.exists():
            normalized_export_ready = True
        else:
            normalized_export_error = (
                f"Missing canonical pathway handoff for run_id '{source_run_id}': "
                f"{resolved_path}"
            )

    return {
        "source_run_id": str(source_run_id) if source_run_id is not None else None,
        "is_canonical_runtime_csv": bool(is_canonical_runtime_csv),
        "runtime_contract_filename": contract_filename or None,
        "resolved_pathway_contract_path": (
            str(resolved_path.resolve()) if resolved_path is not None else None
        ),
        "normalized_export_ready": bool(normalized_export_ready),
        "normalized_export_error": str(normalized_export_error),
    }


def _apply_normalized_runtime_contract_context(
    validation: dict[str, Any],
    *,
    runtime_contract_filename: str | Path | None,
) -> dict[str, Any]:
    payload = dict(validation)
    payload.update(
        _normalized_runtime_contract_context(runtime_contract_filename)
    )
    return payload


def _refresh_network_csv_validation_context(
    validation: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if validation is None:
        return None
    if validation.get("is_grounding_manifest"):
        return dict(validation)
    return _apply_normalized_runtime_contract_context(
        validation,
        runtime_contract_filename=validation.get("runtime_contract_filename"),
    )


def _normalize_agent_id_value(
    value: Any,
    *,
    field_name: str,
    source_label: str,
    row_num: int,
) -> int:
    try:
        if pd.isna(value):
            raise ValueError
    except TypeError:
        pass
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid {field_name} in {source_label} at row {row_num}: {value!r}"
        ) from exc


def _parse_json_contract_value(
    raw_value: Any,
    *,
    field_name: str,
    source_label: str,
    row_num: int,
    agent_id: int,
) -> Any:
    text = str(raw_value or "").strip()
    if not text or text.lower() == "nan":
        raise ValueError(
            f"Empty {field_name} in {source_label} for agent_id {agent_id} at row {row_num}"
        )
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in {field_name} in {source_label} for agent_id {agent_id} "
            f"at row {row_num}: {exc}"
        ) from exc


_EXPORT_AUDIT_INT_STRING_FIELDS: set[str] = {"transport_access_household"}


def _normalize_export_audit_payload(payload: Any) -> Any:
    if isinstance(payload, dict):
        normalized_payload: dict[Any, Any] = {}
        for key, value in payload.items():
            if isinstance(value, (dict, list)):
                normalized_payload[key] = _normalize_export_audit_payload(value)
            elif (
                str(key) in _EXPORT_AUDIT_INT_STRING_FIELDS
                and isinstance(value, str)
                and value.isdigit()
            ):
                normalized_payload[key] = int(value)
            else:
                normalized_payload[key] = value
        return normalized_payload
    if isinstance(payload, list):
        return [_normalize_export_audit_payload(item) for item in payload]
    return payload


def _build_normalized_export_context(
    validation: dict[str, Any] | None,
) -> dict[str, Any]:
    if validation is None or not validation.get("valid"):
        raise ValueError("Locked agent data is required before exporting the simulation-engine JSON.")

    if validation.get("is_grounding_manifest"):
        manifest = normalize_agent_grounding_manifest(
            validation.get("grounding_manifest")
        )
        if validation.get("grounding_manifest_fingerprint") != manifest.get(
            "manifest_fingerprint"
        ):
            raise ValueError(
                "The locked Agent grounding manifest changed after network setup."
            )
        return {
            "validation": dict(validation),
            "source_run_id": manifest["run_id"],
            "pathway_contract_path": None,
            "profile_override_by_agent_id": None,
            "grounding_by_agent_id": {
                int(agent["source_profile_id"]): dict(agent)
                for agent in manifest["agents"]
            },
            "grounding_manifest": manifest,
        }

    refreshed_validation = _refresh_network_csv_validation_context(validation)
    if refreshed_validation is None:
        raise ValueError("Locked agent data is required before exporting the simulation-engine JSON.")

    if not refreshed_validation.get("is_canonical_runtime_csv"):
        raise ValueError(str(refreshed_validation.get("normalized_export_error") or "").strip())

    source_run_id = str(refreshed_validation.get("source_run_id") or "").strip()
    if not source_run_id:
        raise ValueError("Canonical runtime CSV is missing a resolvable run_id.")

    pathway_contract_path = refreshed_validation.get("resolved_pathway_contract_path")
    if not pathway_contract_path:
        raise ValueError(str(refreshed_validation.get("normalized_export_error") or "").strip())

    pathway_path = Path(pathway_contract_path)
    if not pathway_path.exists():
        raise ValueError(
            f"Missing canonical pathway handoff for run_id '{source_run_id}': {pathway_path}"
        )

    runtime_df = refreshed_validation.get("dataframe")
    if runtime_df is None:
        raise ValueError("Locked runtime CSV data is not available for export.")

    runtime_profile_payloads: dict[int, Any] = {}
    runtime_ids: set[int] = set()
    runtime_rows = runtime_df.loc[:, ["agent_id", "profile"]].to_dict(orient="records")
    for row_num, row in enumerate(runtime_rows, start=2):
        agent_id = _normalize_agent_id_value(
            row.get("agent_id"),
            field_name="agent_id",
            source_label="runtime CSV",
            row_num=row_num,
        )
        if agent_id in runtime_ids:
            raise ValueError(f"Duplicate agent_id {agent_id} detected in runtime CSV.")
        runtime_ids.add(agent_id)
        runtime_profile_payloads[agent_id] = _parse_json_contract_value(
            row.get("profile"),
            field_name="profile",
            source_label="runtime CSV",
            row_num=row_num,
            agent_id=agent_id,
        )

    try:
        pathway_df = pd.read_csv(pathway_path)
    except Exception as exc:
        raise ValueError(f"Failed to read canonical pathway handoff: {exc}") from exc

    pathway_df.columns = [str(column).strip() for column in pathway_df.columns]
    required_columns = {"profile_id", "profile_var_value_json", "pathway_profile"}
    missing_columns = sorted(required_columns - set(pathway_df.columns))
    if missing_columns:
        raise ValueError(
            "Canonical pathway handoff is missing required columns: "
            f"{', '.join(missing_columns)}"
        )

    pathway_ids: set[int] = set()
    audit_payloads_by_agent_id: dict[int, Any] = {}
    profile_override_by_agent_id: dict[int, str] = {}
    pathway_rows = pathway_df.loc[
        :, ["profile_id", "profile_var_value_json", "pathway_profile"]
    ].to_dict(orient="records")
    for row_num, row in enumerate(pathway_rows, start=2):
        agent_id = _normalize_agent_id_value(
            row.get("profile_id"),
            field_name="profile_id",
            source_label=f"canonical pathway handoff '{pathway_path.name}'",
            row_num=row_num,
        )
        if agent_id in pathway_ids:
            raise ValueError(
                f"Duplicate profile_id {agent_id} in canonical pathway handoff '{pathway_path.name}'."
            )
        pathway_ids.add(agent_id)

        pathway_profile = str(row.get("pathway_profile") or "")
        if not pathway_profile.strip():
            raise ValueError(
                f"Empty pathway_profile for profile_id {agent_id} at row {row_num} in "
                f"'{pathway_path.name}'."
            )
        profile_override_by_agent_id[agent_id] = pathway_profile.strip()
        audit_payloads_by_agent_id[agent_id] = _parse_json_contract_value(
            row.get("profile_var_value_json"),
            field_name="profile_var_value_json",
            source_label=f"canonical pathway handoff '{pathway_path.name}'",
            row_num=row_num,
            agent_id=agent_id,
        )

    missing_ids = sorted(runtime_ids - pathway_ids)
    extra_ids = sorted(pathway_ids - runtime_ids)
    if missing_ids or extra_ids:
        problems: list[str] = []
        if missing_ids:
            problems.append(f"missing pathway rows for runtime agent_id(s): {missing_ids}")
        if extra_ids:
            problems.append(f"extra pathway rows not present in runtime CSV: {extra_ids}")
        raise ValueError(
            "Canonical pathway handoff id mismatch: " + "; ".join(problems)
        )

    for agent_id in sorted(runtime_ids):
        runtime_payload = _normalize_export_audit_payload(runtime_profile_payloads[agent_id])
        audit_payload = _normalize_export_audit_payload(audit_payloads_by_agent_id[agent_id])
        if runtime_payload != audit_payload:
            raise ValueError(
                f"Runtime/profile audit mismatch for agent_id {agent_id} between the "
                "Phase 1 runtime CSV and Phase 2 canonical pathway handoff."
            )

    return {
        "validation": refreshed_validation,
        "source_run_id": source_run_id,
        "pathway_contract_path": pathway_path,
        "profile_override_by_agent_id": profile_override_by_agent_id,
        "grounding_by_agent_id": None,
    }


def _build_sim_engine_unified_payload_and_context() -> tuple[dict[str, Any], dict[str, Any]]:
    result = st.session_state.get("network_run_result")
    metadata = dict(st.session_state.get("network_run_metadata", {}) or {})
    if result is None:
        raise ValueError("Network run result is not available.")

    grid_size = int(metadata.get("grid_size", 0) or 0)
    if grid_size <= 0:
        raise ValueError("Network run metadata is missing grid_size.")

    export_context = _build_normalized_export_context(
        st.session_state.get("network_csv_validation")
    )
    st.session_state.network_csv_validation = export_context["validation"]
    payload = HANDOFF_EXPORT.export_sequential_network_result(
        result,
        grid_size=grid_size,
        canvas_width=1400,
        canvas_height=800,
        profile_override_by_agent_id=export_context["profile_override_by_agent_id"],
        grounding_by_agent_id=export_context.get("grounding_by_agent_id"),
    )
    manifest = export_context.get("grounding_manifest")
    if manifest is not None:
        payload["meta"].update(
            {
                "schema_version": "simulation_network_handoff.v2",
                "run_id": manifest["run_id"],
                "grounding_producer_stage": manifest["producer_stage"],
                "population_fingerprint": manifest["population_fingerprint"],
                "grounding_manifest_fingerprint": manifest[
                    "manifest_fingerprint"
                ],
            }
        )
    return payload, export_context


def _build_sim_engine_unified_payload() -> dict[str, Any]:
    payload, _ = _build_sim_engine_unified_payload_and_context()
    return payload


def _save_sim_engine_unified_payload() -> dict[str, str]:
    committed_path = st.session_state.get(
        "network_headless_committed_unified_path"
    )
    if committed_path and Path(str(committed_path)).is_file():
        payload = load_json(Path(str(committed_path)), expected_type=dict)
        export_context = _build_normalized_export_context(
            st.session_state.get("network_csv_validation")
        )
    else:
        # Compatibility for historical in-session results created before the
        # durable worker migration.
        payload, export_context = _build_sim_engine_unified_payload_and_context()
    repo_root = _repo_root_path()
    source_run_id = str(export_context["source_run_id"])
    END_TO_END_CONTRACT.ensure_run_layout(repo_root, source_run_id)
    stage = END_TO_END_CONTRACT.network_builder_stage_paths(repo_root, source_run_id)
    output_dir = _ensure_network_result_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    canonical_output_path = END_TO_END_CONTRACT.network_network_builder_to_simulation_engine_path(
        repo_root,
        source_run_id,
    )
    raw_output_path = stage.raw_dir / f"unified_network_{timestamp}.json"
    legacy_output_path = output_dir / f"unified_network_{timestamp}.json"

    def write_export(path: Path) -> Path:
        stored = atomic_write_json_gzip(path, payload)
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                stored.path.unlink(missing_ok=True)
                raise
        return stored.path

    canonical_stored = write_export(canonical_output_path)
    raw_stored = write_export(raw_output_path)
    legacy_stored = write_export(legacy_output_path)

    return {
        "canonical_output_path": str(canonical_stored.resolve()),
        "run_scoped_raw_output_path": str(raw_stored.resolve()),
        "legacy_raw_output_path": str(legacy_stored.resolve()),
    }


def _network_project_input_and_design() -> tuple[Path, dict[str, Any]]:
    """Freeze the exact current grounding and credential-free design."""
    store, project = _network_project_context()
    validation = st.session_state.get("network_csv_validation")
    if validation is None or not validation.get("valid"):
        raise ValueError("Valid locked Agent grounding is required")

    if st.session_state.get("network_input_source_kind") == "project":
        refreshed = _refresh_network_project_source_if_needed()
        if refreshed is None:
            raise ValueError("Project grounding source is unavailable")
        validation, _resolution = refreshed
        manifest = normalize_agent_grounding_manifest(
            validation.get("grounding_manifest")
        )
        source_bytes = (
            json.dumps(
                manifest,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    elif validation.get("is_grounding_manifest"):
        manifest = normalize_agent_grounding_manifest(
            validation.get("grounding_manifest")
        )
        source_bytes = (
            json.dumps(
                manifest,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    else:
        raise ValueError(
            "Canonical project publication requires a grounding manifest"
        )

    source_path = store.write_input_bytes(
        project.project_id,
        "network_builder",
        "source_manifest.json",
        source_bytes,
    )
    design = {
        "schema_version": "pre_simulation_network_design.v2",
        "movement": copy.deepcopy(
            dict(st.session_state.get("network_movement_config", {}) or {})
        ),
        "inter_layer_orders": copy.deepcopy(
            dict(
                st.session_state.get(
                    "network_inter_layer_orders_config", {}
                )
                or {}
            )
        ),
        "contract_assignments": copy.deepcopy(
            dict(st.session_state.get("network_contract_assignments", {}) or {})
        ),
    }
    store.write_input_json(
        project.project_id,
        "network_builder",
        "network_design.json",
        design,
    )
    return source_path, design


def _network_headless_request_from_locked_state() -> NetworkRunRequest:
    """Freeze the current manifest-only UI state for detached execution."""
    store, project = _network_project_context()
    source_path, design = _network_project_input_and_design()
    manifest = normalize_agent_grounding_manifest(
        load_json(source_path, expected_type=dict)
    )
    validation = dict(st.session_state.get("network_csv_validation") or {})
    if st.session_state.get("network_input_source_kind") == "project":
        resolution = store.resolve_network_source(project.project_id)
        source = {
            "subsystem": resolution.subsystem,
            "publication_fingerprint": resolution.publication.publication_fingerprint,
        }
    elif validation.get("is_grounding_manifest"):
        source = {
            "subsystem": "external",
            "manifest_fingerprint": manifest["manifest_fingerprint"],
        }
    else:
        raise ValueError(
            "Network builds require a project or uploaded Agent grounding manifest."
        )
    summary = _network_run_preflight_summary()
    descriptor = _locked_network_llm_descriptor() if summary["llm_required"] else None
    return NetworkRunRequest(
        source_manifest=manifest,
        design=design,
        source=source,
        llm_descriptor=descriptor,
    )


def _acquire_network_project_execution() -> str:
    store, project = _network_project_context()
    validation = dict(st.session_state.get("network_csv_validation") or {})
    token = store.acquire_execution(
        project.project_id,
        "network_builder",
        input_fingerprint=validation.get("grounding_manifest_fingerprint"),
    )
    st.session_state[
        "pre_simulation:network_builder:execution_token"
    ] = token
    st.session_state[PRE_SIMULATION_EXECUTION_TOKEN_KEY] = token
    return token


def _release_network_project_execution(
    status: str,
    phase: str,
    error: str | None = None,
) -> None:
    token = st.session_state.get(
        "pre_simulation:network_builder:execution_token"
    )
    if not token:
        return
    store, project = _network_project_context()
    try:
        store.release_execution(
            project.project_id,
            str(token),
            status=status,
            phase=phase,
            last_error=error,
            resumable=False,
        )
    finally:
        st.session_state.pop(
            "pre_simulation:network_builder:execution_token", None
        )
        if st.session_state.get(PRE_SIMULATION_EXECUTION_TOKEN_KEY) == token:
            st.session_state.pop(PRE_SIMULATION_EXECUTION_TOKEN_KEY, None)


def _publish_network_project_result() -> dict[str, Any]:
    store, project = _network_project_context()
    payload, export_context = _build_sim_engine_unified_payload_and_context()
    validation = export_context["validation"]
    source = {
        "subsystem": "external",
        "manifest_fingerprint": str(
            validation.get("grounding_manifest_fingerprint") or ""
        ),
    }
    pathways_included = False
    if st.session_state.get("network_input_source_kind") == "project":
        resolution = store.resolve_network_source(project.project_id)
        source = {
            "subsystem": resolution.subsystem,
            "publication_fingerprint": (
                resolution.publication.publication_fingerprint
            ),
        }
        pathways_included = resolution.pathways_included
    elif validation.get("is_grounding_manifest"):
        pathways_included = any(
            bool(agent.get("pathways"))
            for agent in list(
                (validation.get("grounding_manifest") or {}).get("agents")
                or []
            )
        )

    metadata = copy.deepcopy(
        dict(st.session_state.get("network_run_metadata", {}) or {})
    )
    run_report = {
        "schema_version": "pre_simulation_network_run_report.v1",
        "status": "completed",
        "agent_count": int(validation.get("agent_count", 0) or 0),
        "type_summary": copy.deepcopy(
            dict(validation.get("type_summary", {}) or {})
        ),
        "steps_taken": int(metadata.get("steps_taken", 0) or 0),
        "met_pair_count": int(metadata.get("met_pair_count", 0) or 0),
        "connection_edge_count": int(
            metadata.get("connection_edge_count", 0) or 0
        ),
        "connection_mode": str(
            metadata.get("connection_mode", "not_applicable") or "not_applicable"
        ),
        "total_decisions": int(metadata.get("total_decisions", 0) or 0),
        "total_accepted": int(metadata.get("total_accepted", 0) or 0),
        "acceptance_rate": metadata.get("acceptance_rate"),
        "llm_request_count": int(metadata.get("llm_request_count", 0) or 0),
        "llm_attempt_count": int(metadata.get("llm_attempt_count", 0) or 0),
        "llm_retry_count": int(metadata.get("llm_retry_count", 0) or 0),
        "llm_repaired_response_count": int(
            metadata.get("llm_repaired_response_count", 0) or 0
        ),
        "llm_failed_request_count": int(
            metadata.get("llm_failed_request_count", 0) or 0
        ),
    }
    builder_dir = store.builder_paths(
        project.project_id, "network_builder"
    ).builder_dir
    builder_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        dir=builder_dir, prefix=".network-publication-source-"
    ) as temporary_dir:
        temporary_root = Path(temporary_dir)
        unified_source = atomic_write_json_gzip(
            temporary_root / "unified_network.json", payload
        ).path
        report_source = atomic_write_json_gzip(
            temporary_root / "run_report.json", run_report
        ).path
        publication = store.publish(
            project.project_id,
            "network_builder",
            {
                "unified_network": ArtifactInput.file(
                    "output/unified_network.json.gz",
                    unified_source,
                    artifact_type="simulation_network_handoff",
                ),
                "run_report": ArtifactInput.file(
                    "output/run_report.json.gz",
                    report_source,
                    artifact_type="network_run_report",
                ),
            },
            source=source,
            summary={
                "agent_count": run_report["agent_count"],
                "agent_type_count": len(run_report["type_summary"]),
                "pathways_included": pathways_included,
            },
        )
    return {
        "project_id": project.project_id,
        "publication_revision": publication.revision,
        "publication_fingerprint": publication.publication_fingerprint,
        "unified_network_json": str(
            store.publication_artifact_path(
                project.project_id,
                "network_builder",
                "unified_network",
            )
        ),
    }


def _movement_module_label(module_id: str) -> str:
    module_id = str(module_id)
    module_spec = MOVEMENT_MODULE_SPECS.get(module_id)
    if module_spec is not None:
        return str(module_spec.display_name)
    return module_id or "movement"


def _movement_status_module_label(module_id: Any, display_name: Any) -> str:
    normalized_module_id = str(module_id).strip() if module_id is not None else ""
    if normalized_module_id and normalized_module_id in MOVEMENT_MODULE_SPECS:
        return _movement_module_label(normalized_module_id)
    normalized_display_name = str(display_name).strip() if display_name is not None else ""
    if normalized_display_name:
        return normalized_display_name
    if normalized_module_id:
        return normalized_module_id
    return "movement"


def _movement_module_asset_path(module_id: str) -> Path:
    normalized_module_id = str(module_id).strip()
    if hasattr(MOVEMENT_REGISTRY, "get_module_gif_asset_path"):
        try:
            resolved = MOVEMENT_REGISTRY.get_module_gif_asset_path(
                normalized_module_id,
                create_dir=False,
            )
            return Path(str(resolved))
        except Exception:
            pass
    return MOVEMENT_REGISTRY_MODULE_PATH.parent / "assets" / "movement_gifs" / f"{normalized_module_id}.gif"


def _set_movement_gif_status(
    module_id: str,
    *,
    status: str,
    path: Path,
    error: str | None = None,
) -> None:
    status_map = dict(st.session_state.get("movement_gif_asset_status", {}))
    status_map[str(module_id)] = {
        "status": str(status),
        "path": str(path),
        "error": str(error) if error else "",
    }
    st.session_state.movement_gif_asset_status = status_map


def _generate_movement_module_gif(module_id: str, *, overwrite: bool) -> dict[str, Any]:
    normalized_module_id = str(module_id).strip()
    output_path = _movement_module_asset_path(normalized_module_id)
    if hasattr(output_path.parent, "mkdir"):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        result = dict(
            MOVEMENT_GIF_GENERATOR.generate_module_gif(
                normalized_module_id,
                output_path=str(output_path),
                overwrite=overwrite,
            )
        )
    except Exception as exc:
        result = {
            "created": False,
            "path": str(output_path),
            "error": str(exc),
            "status": "failed",
        }

    if result.get("error"):
        _set_movement_gif_status(
            normalized_module_id,
            status="failed",
            path=output_path,
            error=str(result.get("error")),
        )
    else:
        status_label = str(result.get("status", "generated" if result.get("created") else "available"))
        _set_movement_gif_status(
            normalized_module_id,
            status=status_label,
            path=output_path,
            error=None,
        )
        if bool(result.get("created")):
            _load_movement_gif_bytes.clear()

    attempted = dict(st.session_state.get("movement_gif_generation_attempted", {}))
    attempted[normalized_module_id] = True
    st.session_state.movement_gif_generation_attempted = attempted
    return result


def _ensure_module_gif_available(module_id: str) -> None:
    normalized_module_id = str(module_id).strip()
    if not normalized_module_id:
        return
    output_path = _movement_module_asset_path(normalized_module_id)
    if output_path.exists():
        return

    attempted = dict(st.session_state.get("movement_gif_generation_attempted", {}))
    if attempted.get(normalized_module_id):
        return
    _generate_movement_module_gif(normalized_module_id, overwrite=False)


def _resolve_movement_gif_path(module_id: str, *, allow_generate: bool = True) -> Path | None:
    normalized_module_id = str(module_id).strip()
    if allow_generate and normalized_module_id:
        _ensure_module_gif_available(normalized_module_id)

    if hasattr(MOVEMENT_REGISTRY, "resolve_movement_gif_path"):
        try:
            resolved_path = MOVEMENT_REGISTRY.resolve_movement_gif_path(normalized_module_id)
        except Exception:
            resolved_path = None
        if resolved_path:
            path = Path(str(resolved_path))
            if path.exists():
                return path

    asset_dir = MOVEMENT_REGISTRY_MODULE_PATH.parent / "assets" / "movement_gifs"
    if normalized_module_id:
        module_asset = asset_dir / f"{normalized_module_id}.gif"
        if module_asset.exists():
            return module_asset
    fallback_asset = asset_dir / "default.gif"
    if fallback_asset.exists():
        return fallback_asset
    return None


@st.cache_data(show_spinner=False)
def _load_movement_gif_bytes(path_str: str, _mtime: float = 0.0) -> bytes | None:
    path = Path(path_str)
    try:
        if not path.exists():
            return None
        return path.read_bytes()
    except OSError:
        return None


def _read_gif_bytes(path: Path) -> bytes | None:
    if not path.exists():
        return None
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    return _load_movement_gif_bytes(str(path), _mtime=mtime)


def _render_movement_module_media_row(
    *,
    module_id: str,
    primary_text: str,
    secondary_text: str | None = None,
    widget_key: str,
) -> None:
    media_col, text_col = st.columns([1, 5])
    gif_path = _resolve_movement_gif_path(module_id, allow_generate=True)
    gif_bytes = _read_gif_bytes(gif_path) if gif_path is not None else None

    with media_col:
        if gif_bytes is not None:
            st.image(gif_bytes, width="content")
        else:
            st.caption(MOVEMENT_GIF_FALLBACK_TEXT)

    with text_col:
        if primary_text:
            st.caption(primary_text)
        if secondary_text:
            st.caption(secondary_text)


def _render_movement_param_widget_with_key(
    param_spec: Any,
    *,
    widget_key: str,
    disabled: bool,
    initial_value: Any = None,
    label_override: str | None = None,
    help_override: str | None = None,
):
    help_text = str(help_override or getattr(param_spec, "help_text", "") or "")
    label = str(label_override or param_spec.label)
    kind = str(param_spec.kind)
    widget_value = param_spec.default if initial_value is None else initial_value

    if kind == "float":
        min_value = float(param_spec.min_value if param_spec.min_value is not None else 0.0)
        max_value = float(param_spec.max_value if param_spec.max_value is not None else 1.0)
        step = float(param_spec.step if param_spec.step is not None else 0.01)
        return float(
            st.slider(
                label,
                min_value=min_value,
                max_value=max_value,
                value=float(widget_value),
                step=step,
                help=help_text or None,
                disabled=disabled,
                key=widget_key,
            )
        )

    if kind == "int":
        min_value = int(param_spec.min_value if param_spec.min_value is not None else 0)
        max_value = int(param_spec.max_value if param_spec.max_value is not None else 100)
        step = int(param_spec.step if param_spec.step is not None else 1)
        return int(
            st.number_input(
                label,
                min_value=min_value,
                max_value=max_value,
                value=int(widget_value),
                step=step,
                help=help_text or None,
                disabled=disabled,
                key=widget_key,
            )
        )

    if kind == "bool":
        return bool(
            st.checkbox(
                label,
                value=bool(widget_value),
                help=help_text or None,
                disabled=disabled,
                key=widget_key,
            )
        )

    if kind == "select":
        options = [str(option) for option in getattr(param_spec, "options", ())]
        default_value = str(widget_value)
        default_index = options.index(default_value) if default_value in options else 0
        return str(
            st.selectbox(
                label,
                options,
                index=default_index,
                help=help_text or None,
                disabled=disabled,
                key=widget_key,
                format_func=(
                    (lambda value: {">=": "At least", "<=": "At most"}.get(str(value), str(value)))
                    if str(param_spec.key) == "comparison"
                    else str
                ),
            )
        )

    return st.text_input(
        label,
        value=str(widget_value or ""),
        help=help_text or None,
        disabled=disabled,
        key=widget_key,
    )


def _render_movement_param_widget(
    param_spec: Any,
    *,
    agent_type: str,
    module_id: str,
    disabled: bool,
):
    widget_key = f"movement_param_{agent_type}_{module_id}_{param_spec.key}"
    return _render_movement_param_widget_with_key(
        param_spec,
        widget_key=widget_key,
        disabled=disabled,
        initial_value=param_spec.default,
    )


def _render_inter_layer_movement_param_widget(
    param_spec: Any,
    *,
    order_context: str,
    role: str,
    layer_id: str,
    module_id: str,
    disabled: bool,
    initial_value: Any,
):
    widget_key = (
        f"inter_layer_movement_param_{order_context}_{role}_{layer_id}_{module_id}_{param_spec.key}"
    )
    return _render_movement_param_widget_with_key(
        param_spec,
        widget_key=widget_key,
        disabled=disabled,
        initial_value=initial_value,
    )


def _default_logic_config() -> dict[str, Any]:
    return LOGIC_HANDLER.build_default_logic_config()


def _normalize_logic_assignment_payload(
    payload: dict[str, Any] | None,
    *,
    topology: str,
) -> dict[str, Any]:
    return LOGIC_HANDLER.normalize_logic_config(
        payload,
        topology=topology,
    )


def _build_isolated_logic_assignments(
    movement_config: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    logic_assignments = {
        str(layer_id): _normalize_logic_assignment_payload(
            layer_logic_config,
            topology="isolated",
        )
        for layer_id, layer_logic_config in dict(
            movement_config.get("logic_assignments", {}) or {}
        ).items()
    }
    for layer_id in dict(movement_config.get("movement_assignments", {}) or {}):
        logic_assignments.setdefault(str(layer_id), _default_logic_config())
    return logic_assignments


def _render_logic_editor(
    *,
    title: str,
    context_key: str,
    topology: str,
    logic_config: dict[str, Any] | None,
    disabled: bool,
) -> dict[str, Any]:
    normalized = _normalize_logic_assignment_payload(
        logic_config,
        topology=topology,
    )
    selected_entry = dict(normalized["enabled_modules"][0])
    saved_module_id = str(selected_entry["module_id"])
    saved_params = dict(selected_entry.get("params", {}) or {})
    select_key = f"logic_module__{context_key}"
    logic_specs = LOGIC_REGISTRY.list_logic_module_specs_for_topology(topology)
    option_ids = [str(spec.module_id) for spec in logic_specs]
    if not option_ids:
        raise ValueError(f"No logic modules are available for topology '{topology}'.")
    if select_key not in st.session_state:
        st.session_state[select_key] = (
            saved_module_id if saved_module_id in option_ids else option_ids[0]
        )
    elif str(st.session_state.get(select_key, "")) not in option_ids:
        st.session_state[select_key] = option_ids[0]

    with st.container(border=True):
        st.markdown(f"**{title}**")
        selected_module_id = str(
            st.selectbox(
                "Stopping rule",
                option_ids,
                key=select_key,
                format_func=lambda module_id: LOGIC_UI_LABELS.get(
                    str(module_id),
                    str(LOGIC_REGISTRY.get_logic_module_spec(str(module_id)).display_name),
                ),
                disabled=disabled,
                help=(
                    "Choose the network condition that ends movement. "
                    + LOGIC_UI_HELP.get(str(st.session_state.get(select_key) or saved_module_id), "")
                ).strip(),
            )
        )
        logic_spec = LOGIC_REGISTRY.get_logic_module_spec(selected_module_id)

        initial_params = (
            saved_params
            if selected_module_id == saved_module_id
            else LOGIC_REGISTRY.default_params_for_module(selected_module_id)
        )
        params: dict[str, Any] = {}
        for param_spec in logic_spec.parameter_schema:
            params[str(param_spec.key)] = _render_movement_param_widget_with_key(
                param_spec,
                widget_key=f"logic_param_{context_key}_{selected_module_id}_{param_spec.key}",
                disabled=disabled,
                initial_value=initial_params.get(param_spec.key, param_spec.default),
                label_override=(
                    "Target"
                    if str(param_spec.key) in {"target", "target_value", "ideal_density"}
                    else "Comparison"
                    if str(param_spec.key) == "comparison"
                    else None
                ),
                help_override=(
                    "The value this stopping rule must reach before movement ends."
                    if str(param_spec.key) in {"target", "target_value", "ideal_density"}
                    else "Choose whether the measured value must be at least or at most the target."
                    if str(param_spec.key) == "comparison"
                    else None
                ),
            )

    return {
        "enabled_modules": [
            {
                "module_id": selected_module_id,
                "params": params,
            }
        ],
        "operators": [],
    }


def _normalize_inter_layer_assignment_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    normalized_payload = dict(payload or {})
    module_id = str(normalized_payload.get("module_id", DEFAULT_MOVEMENT_MODULE_ID) or DEFAULT_MOVEMENT_MODULE_ID)
    params = MOVEMENT_REGISTRY.normalize_module_params(
        module_id,
        dict(normalized_payload.get("params", {}) or {}),
    )
    return {
        "module_id": module_id,
        "params": params,
    }


def _logic_target_density(logic_config: dict[str, Any] | None, *, topology: str) -> float | None:
    normalized = _normalize_logic_assignment_payload(
        logic_config,
        topology=topology,
    )
    module_entry = dict(normalized["enabled_modules"][0])
    if str(module_entry.get("module_id", "")) != "density":
        return None
    return float(dict(module_entry.get("params", {}) or {}).get("ideal_density", 0.3))


def _logic_module_display_name(logic_config: dict[str, Any] | None, *, topology: str) -> str:
    normalized = _normalize_logic_assignment_payload(
        logic_config,
        topology=topology,
    )
    module_id = str(normalized["enabled_modules"][0]["module_id"])
    return LOGIC_UI_LABELS.get(
        module_id,
        str(LOGIC_REGISTRY.get_logic_module_spec(module_id).display_name),
    )


def _normalize_inter_layer_order_payload(
    order_payload: dict[str, Any],
    movement_config: dict[str, Any],
) -> dict[str, Any]:
    normalized_contract = _normalize_connection_contract_payload(
        dict(order_payload),
        default_name="homophily",
    )
    bottom_layer_id = str(order_payload.get("bottom_layer_id", "") or "")
    top_layer_id = str(order_payload.get("top_layer_id", "") or "")
    return {
        "order_id": str(order_payload.get("order_id", "") or ""),
        "bottom_layer_id": bottom_layer_id,
        "top_layer_id": top_layer_id,
        "bottom_movement": _normalize_inter_layer_assignment_payload(
            dict(order_payload.get("bottom_movement", {}) or {})
            or _default_inter_layer_assignment(movement_config, bottom_layer_id)
        ),
        "top_movement": _normalize_inter_layer_assignment_payload(
            dict(order_payload.get("top_movement", {}) or {})
            or _default_inter_layer_assignment(movement_config, top_layer_id)
        ),
        "logic_config": _normalize_logic_assignment_payload(
            dict(order_payload.get("logic_config", {}) or {})
            if "logic_config" in dict(order_payload)
            else None,
            topology="bipartite",
        ),
        "connection_contract": normalized_contract,
    }


def _default_inter_layer_assignment(
    movement_config: dict[str, Any],
    layer_id: str,
) -> dict[str, Any]:
    movement_assignments = dict(movement_config.get("movement_assignments", {}) or {})
    base_assignment = movement_assignments.get(
        str(layer_id),
        {
            "module_id": DEFAULT_MOVEMENT_MODULE_ID,
            "params": MOVEMENT_REGISTRY.default_params_for_module(DEFAULT_MOVEMENT_MODULE_ID),
        },
    )
    return _normalize_inter_layer_assignment_payload(dict(base_assignment))


def _render_inter_layer_movement_assignment_editor(
    *,
    title: str,
    order_context: str,
    role: str,
    layer_id: str,
    movement_config: dict[str, Any],
    disabled: bool,
    initial_assignment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_assignment = _normalize_inter_layer_assignment_payload(
        initial_assignment
        if initial_assignment is not None
        else _default_inter_layer_assignment(movement_config, layer_id)
    )
    module_ids = [str(spec.module_id) for spec in MOVEMENT_MODULE_OPTIONS]
    selected_module_id = base_assignment["module_id"]
    if selected_module_id not in module_ids:
        selected_module_id = DEFAULT_MOVEMENT_MODULE_ID
    default_index = module_ids.index(selected_module_id)
    module_key = f"inter_layer_movement_module_{order_context}_{role}_{layer_id}"

    with st.container(border=True):
        st.markdown(f"**{title}**")
        selected_module_id = str(
            st.selectbox(
                "Movement",
                module_ids,
                index=default_index,
                format_func=lambda module_id: _movement_module_label(str(module_id)),
                disabled=disabled,
                key=module_key,
                help=f"Choose how the {title.lower()} group moves during this connection run.",
            )
        )
        module_spec = MOVEMENT_MODULE_SPECS[selected_module_id]
        _render_movement_module_media_row(
            module_id=selected_module_id,
            primary_text="",
            widget_key=f"inter_layer_{order_context}_{role}_{layer_id}",
        )

        selected_assignment = _normalize_inter_layer_assignment_payload(
            {
                "module_id": selected_module_id,
                "params": base_assignment["params"] if selected_module_id == base_assignment["module_id"] else {},
            }
        )
        params: dict[str, Any] = {}
        for param_spec in module_spec.parameter_schema:
            param_initial_value = selected_assignment["params"].get(
                str(param_spec.key),
                param_spec.default,
            )
            params[str(param_spec.key)] = _render_inter_layer_movement_param_widget(
                param_spec,
                order_context=order_context,
                role=role,
                layer_id=str(layer_id),
                module_id=selected_module_id,
                disabled=disabled,
                initial_value=param_initial_value,
            )

        return {
            "module_id": selected_module_id,
            "params": params if params else dict(selected_assignment["params"]),
        }


def _render_inter_layer_prompt_editor(
    *,
    order_context: str,
    bottom_layer_id: str,
    top_layer_id: str,
    disabled: bool,
    initial_prompt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_contract = _normalize_connection_contract_payload(
        initial_prompt,
        default_name="homophily",
    )
    mode_key = f"network_inter_layer_contract_name__{order_context}"
    contract_name = str(
        st.selectbox(
            "Connection rule",
            CONNECTION_CONTRACT_OPTIONS,
            format_func=lambda option: BETWEEN_TYPE_CONTRACT_LABELS[option],
            index=CONNECTION_CONTRACT_OPTIONS.index(base_contract["name"]),
            disabled=disabled,
            key=mode_key,
            help=(
                f"This rule applies only to {bottom_layer_id} → {top_layer_id}. "
                "No LLM creates one source → target connection per unique pair that meets. "
                "To allow reverse connections, save a separate rule with source and target swapped. "
                "No network creates no connections at all."
            ),
        )
    )

    if contract_name == "no_network":
        st.caption(
            "No network will be generated for this between-type connection — "
            "the layers are exported with no edges between them."
        )
        return {
            "name": "no_network",
            "include_profiles": False,
            "editable_content": "",
        }

    if contract_name == "no_llm":
        return {
            "name": "no_llm",
            "include_profiles": False,
            "editable_content": "",
        }

    include_profiles = bool(
        st.checkbox(
            "Include agent profiles",
            value=bool(base_contract["include_profiles"]),
            disabled=disabled,
            key=f"network_inter_layer_include_profiles__{order_context}__{contract_name}",
            help=(
                "Include both source and target profiles in the LLM decision. "
                "IDs and candidate counts remain included either way."
            ),
        )
    )
    criteria_label = (
        "Required connection criteria"
        if contract_name == "custom"
        else "Extra criteria (optional)"
    )
    criteria_value = st.text_area(
        criteria_label,
        value=(
            str(base_contract["editable_content"])
            if base_contract["name"] == contract_name
            else ""
        ),
        height=150,
        disabled=disabled,
        key=f"network_inter_layer_editable_content__{order_context}__{contract_name}",
        help=(
            "Added to the fixed researcher-criteria section. Profiles, runtime context, "
            "response format, and output rules cannot be edited."
        ),
    )
    with st.expander("View locked prompt", expanded=False):
        fixed_contract = CONTRACT_REGISTRY.get_contract("cross", contract_name)
        st.markdown("**System message**")
        st.code(fixed_contract["system"], language=None)
        st.markdown("**Prompt template**")
        st.code(fixed_contract["prompt"], language=None)
    return {
        "name": contract_name,
        "include_profiles": include_profiles,
        "editable_content": str(criteria_value or "").strip(),
    }


def _invalidate_downstream_state_after_provider_unlock() -> None:
    st.session_state[LLM_CONFIG_PANEL.LLM_PAYLOAD_DESCRIPTOR_KEY] = {}
    st.session_state.sim_loop_locked = False
    st.session_state.sim_loop_ordered_tags = []
    st.session_state.sim_loop_tags_input = []
    st.session_state.locked_execution_plan = None
    st.session_state.locked_decision_point_hooks = {}
    _reset_network_pipeline_after_llm_unlock()


def _clear_network_preview_state() -> None:
    st.session_state.network_preview_seed = None
    st.session_state.network_preview_payload = None
    st.session_state.network_inter_layer_preview_payload = None


def _clear_network_run_state() -> None:
    # Editing a hydrated design must not bring its previous result back on rerun.
    st.session_state.network_headless_ignored_attempt_id = st.session_state.get("network_headless_attempt_id")
    st.session_state.network_export_projection_loaded = True
    st.session_state.network_run_result = None
    st.session_state.network_run_metadata = None
    st.session_state.network_project_publication = None
    st.session_state.network_headless_committed_unified_path = None
    st.session_state.network_run_error = None
    st.session_state.network_run_status = "idle"
    st.session_state.network_run_progress_context = {}
    st.session_state.network_run_progress_snapshot = {}
    st.session_state.network_run_progress_ui_state = {}
    st.session_state.network_replay_step_index = 0
    for key in list(st.session_state.keys()):
        normalized_key = str(key)
        if (
            normalized_key.startswith(NETWORK_REPLAY_STEP_KEY_PREFIX)
            or normalized_key.startswith(NETWORK_REPLAY_SELECTED_STEP_KEY_PREFIX)
            or normalized_key.startswith("network_replay_running__")
            or normalized_key.startswith("network_replay_wait_for_tick__")
        ):
            del st.session_state[key]


def _clear_network_preview_and_run_state() -> None:
    _clear_network_preview_state()
    _clear_network_run_state()


def _clear_dynamic_movement_widget_state() -> None:
    keys_to_delete = [
        key
        for key in st.session_state.keys()
        if key.startswith("movement_module_select_")
        or key.startswith("movement_param_")
        or key.startswith("inter_layer_movement_module_")
        or key.startswith("inter_layer_movement_param_")
        or key.startswith("network_inter_layer_prompt_")
        or key.startswith("network_inter_layer_contract_")
        or key.startswith("network_inter_layer_include_profiles_")
        or key.startswith("network_inter_layer_editable_content_")
    ]
    for key in keys_to_delete:
        del st.session_state[key]


def _clear_network_contract_widget_state() -> None:
    widget_prefixes = (
        "network_contract_name_select__",
        "network_contract_include_profiles__",
        "network_contract_editable_content__",
    )
    for key in list(st.session_state.keys()):
        if key == "network_contract_scope_select" or key.startswith(widget_prefixes):
            st.session_state.pop(key, None)


def _reset_network_movement_state() -> None:
    st.session_state.network_movement_locked = False
    st.session_state.network_movement_config = {}
    _clear_dynamic_movement_widget_state()
    _reset_network_inter_layer_state()


def _reset_network_inter_layer_state() -> None:
    st.session_state.network_inter_layer_editor_open = False
    for key in ("network_cross_world_size", "network_cross_max_steps", "network_cross_seed"):
        st.session_state.pop(key, None)
    st.session_state.network_inter_layer_orders_config = {}
    st.session_state.network_inter_layer_orders_locked = False
    st.session_state.network_inter_layer_preview_payload = None
    _clear_network_preview_and_run_state()


def _reset_network_prompt_and_movement_state() -> None:
    st.session_state.network_contract_assignments = {}
    st.session_state.network_contract_baseline = {}
    st.session_state.network_prompts_locked = False
    st.session_state.network_prompt_validation_errors = []
    _clear_network_contract_widget_state()
    _reset_network_movement_state()


def _reset_network_pipeline_after_llm_unlock() -> None:
    # Provider/model changes invalidate executed output only. Population,
    # per-scope contracts, movement, and cross-type orders are provider-agnostic
    # and remain locked so no-LLM configuration is never coupled to LLM state.
    _clear_network_run_state()


def _ordered_participating_types(dataframe: pd.DataFrame) -> list[str]:
    type_column = "agent_type" if "agent_type" in dataframe.columns else "type"
    return [
        agent_type
        for agent_type in dataframe[type_column].map(_canonicalize_agent_type).drop_duplicates().tolist()
        if agent_type
    ]


def _build_type_color_map(type_names: list[str]) -> dict[str, str]:
    palette = [
        "#0B6E4F",
        "#C44D34",
        "#3B5BA9",
        "#DAA520",
        "#7A3B69",
        "#4A4A4A",
        "#008B8B",
        "#A14A76",
    ]
    return {
        str(type_name): palette[index % len(palette)]
        for index, type_name in enumerate(sorted(type_names))
    }


_NETWORK_PROGRESS_MAJOR_ORDER = {
    "preparing": 0,
    "within": 1,
    "between": 2,
    "saving": 3,
}

_NETWORK_PROGRESS_PHASES = {
    "preparing": {
        "label": "Preparing network build",
        "description": "Loading the locked population and preparing the network settings.",
        "steps": (
            MinorStep("preparing.load", "Load agent population"),
            MinorStep("preparing.settings", "Apply network settings"),
        ),
    },
    "within": {
        "label": "Building within-type networks",
        "description": "Collecting encounters and creating connections within each agent type.",
    },
    "between": {
        "label": "Building between-type connections",
        "description": "Collecting encounters and creating connections between agent types.",
    },
    "saving": {
        "label": "Saving network",
        "description": "Packaging the completed network and saving it to the active project.",
        "steps": (
            MinorStep("saving.package", "Package network results"),
            MinorStep("saving.publish", "Publish network to project"),
        ),
    },
}

_NETWORK_RUN_PROGRESS_HOST = None
_NETWORK_RUN_PROGRESS_LAST_RENDER_AT = 0.0
_NETWORK_RUN_PROGRESS_LAST_SEMANTIC_SIGNATURE = None


def _network_progress_steps(
    major_key: str,
    context: dict[str, Any],
) -> tuple[MinorStep, ...]:
    if major_key in {"preparing", "saving"}:
        return tuple(_NETWORK_PROGRESS_PHASES[major_key]["steps"])
    if major_key == "within":
        steps = [MinorStep("within.collect", "Collect within-type encounters")]
        if bool(context.get("within_llm_required")):
            steps.append(
                MinorStep("within.evaluate", "Evaluate connection rules")
            )
        steps.append(MinorStep("within.create", "Create within-type connections"))
        return tuple(steps)
    if major_key == "between":
        steps = [MinorStep("between.collect", "Collect between-type encounters")]
        if bool(context.get("between_llm_required")):
            steps.append(
                MinorStep("between.evaluate", "Evaluate connection rules")
            )
        steps.append(MinorStep("between.create", "Create between-type connections"))
        return tuple(steps)
    return ()


def _network_progress_context_from_locked_state() -> dict[str, Any]:
    validation = dict(st.session_state.get("network_csv_validation") or {})
    dataframe = validation.get("dataframe")
    type_names = (
        _ordered_participating_types(dataframe)
        if isinstance(dataframe, pd.DataFrame)
        else []
    )
    contract_assignments = {
        str(agent_type): _normalize_connection_contract_payload(payload)
        for agent_type, payload in dict(
            st.session_state.get("network_contract_assignments", {}) or {}
        ).items()
    }
    order_payloads = list(
        dict(
            st.session_state.get("network_inter_layer_orders_config", {}) or {}
        ).get("orders", [])
        or []
    )
    orders = []
    for index, payload in enumerate(order_payloads, start=1):
        order = dict(payload or {})
        orders.append(
            {
                "order_id": str(order.get("order_id") or f"order_{index}"),
                "bottom_layer_id": str(order.get("bottom_layer_id") or ""),
                "top_layer_id": str(order.get("top_layer_id") or ""),
                "index": index,
            }
        )
    within_llm_scopes = sum(
        1
        for payload in contract_assignments.values()
        if _connection_contract_requires_llm(payload)
    )
    between_llm_scopes = sum(
        1
        for payload in order_payloads
        if _connection_contract_requires_llm(dict(payload or {}))
    )
    return {
        "agent_count": int(len(dataframe)) if isinstance(dataframe, pd.DataFrame) else 0,
        "type_names": type_names,
        "type_count": len(type_names),
        "orders": orders,
        "order_count": len(orders),
        "within_llm_required": within_llm_scopes > 0,
        "within_llm_scope_count": within_llm_scopes,
        "between_llm_required": between_llm_scopes > 0,
        "between_llm_scope_count": between_llm_scopes,
    }


def _initial_network_progress_snapshot(context: dict[str, Any]) -> dict[str, Any]:
    agent_count = int(context.get("agent_count", 0) or 0)
    type_count = int(context.get("type_count", 0) or 0)
    return {
        "major_key": "preparing",
        "active_minor_key": "preparing.load",
        "completed_minor_keys": [],
        "detail": f"{agent_count} agents · {type_count} agent types",
        "state": "running",
        "terminal_label": "",
        "terminal_description": "",
    }


def _advance_network_progress(
    snapshot: dict[str, Any] | None,
    context: dict[str, Any],
    *,
    major_key: str,
    active_minor_key: str | None,
    detail: str = "",
    complete_major: bool = False,
) -> dict[str, Any]:
    current = dict(snapshot or {})
    if str(current.get("state") or "running") != "running":
        return current
    if major_key not in _NETWORK_PROGRESS_MAJOR_ORDER:
        return current

    current_major = str(current.get("major_key") or "")
    if current_major in _NETWORK_PROGRESS_MAJOR_ORDER:
        if (
            _NETWORK_PROGRESS_MAJOR_ORDER[major_key]
            < _NETWORK_PROGRESS_MAJOR_ORDER[current_major]
        ):
            return current

    steps = _network_progress_steps(major_key, context)
    step_keys = [step.key for step in steps]
    if active_minor_key is not None and active_minor_key not in step_keys:
        return current

    same_major = current_major == major_key
    if same_major and current.get("active_minor_key") is None:
        if complete_major and detail:
            current["detail"] = str(detail)
        return current

    completed = set(
        current.get("completed_minor_keys", []) if same_major else []
    )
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
        "state": "running",
        "terminal_label": "",
        "terminal_description": "",
    }


def _terminal_network_progress_snapshot(
    snapshot: dict[str, Any] | None,
    *,
    state: str,
    label: str,
    description: str,
) -> dict[str, Any]:
    current = dict(snapshot or {})
    return {
        "major_key": state,
        "active_minor_key": None,
        "completed_minor_keys": list(current.get("completed_minor_keys", []) or []),
        "detail": "",
        "state": state,
        "terminal_label": str(label),
        "terminal_description": str(description),
    }


def _network_run_failure_description(
    error: Exception | str,
    *,
    publication: bool = False,
) -> str:
    if publication:
        return "The network was built, but it could not be saved to the active project."
    message = str(error or "").lower()
    if "agent data" in message or "population" in message:
        return "The locked agent population is no longer available. Reopen the population step and try again."
    if "movement configuration" in message:
        return "The locked movement settings are no longer available. Reopen the movement step and try again."
    if "llm" in message or "model" in message or "provider" in message:
        return "The selected model could not complete the connection checks. Review the LLM settings and try again."
    if "connection contract" in message or "connection rule" in message:
        return "One or more connection rules could not be applied. Review the locked rules and try again."
    return "The build could not finish. Review the locked settings and try again."


def _network_progress_after_phase(
    snapshot: dict[str, Any],
    context: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    normalized = str(label or "").strip()
    if normalized in {"Load sandbox inputs", "Load agent population"}:
        return _advance_network_progress(
            snapshot,
            context,
            major_key="preparing",
            active_minor_key="preparing.load",
        )
    if normalized == "Apply network settings":
        return _advance_network_progress(
            snapshot,
            context,
            major_key="preparing",
            active_minor_key="preparing.settings",
        )
    if normalized in {
        "Isolated layer execution",
        "Isolated and between-type execution",
    }:
        type_count = int(context.get("type_count", 0) or 0)
        return _advance_network_progress(
            snapshot,
            context,
            major_key="within",
            active_minor_key="within.collect",
            detail=f"Preparing {type_count} agent types",
        )
    if normalized == "Build result package":
        return _advance_network_progress(
            snapshot,
            context,
            major_key="saving",
            active_minor_key="saving.package",
            detail="Combining completed network results",
        )
    return dict(snapshot)


def _network_progress_connection_minor(
    major_key: str,
    context: dict[str, Any],
    *,
    evaluation: bool,
) -> str:
    if evaluation and bool(context.get(f"{major_key}_llm_required")):
        return f"{major_key}.evaluate"
    return f"{major_key}.create"


def _network_progress_order_context(
    context: dict[str, Any],
    event: dict[str, Any],
) -> tuple[int, int, str]:
    order_id = str(event.get("order_id") or "")
    orders = list(context.get("orders", []) or [])
    match = next(
        (dict(order) for order in orders if str(order.get("order_id")) == order_id),
        {},
    )
    index = int(
        event.get("order_index") or match.get("index") or 1
    )
    total = int(event.get("order_total") or len(orders) or 1)
    bottom = str(
        event.get("bottom_layer_id") or match.get("bottom_layer_id") or "Source"
    )
    top = str(
        event.get("top_layer_id") or match.get("top_layer_id") or "Target"
    )
    return index, total, f"{bottom} → {top}"


def _network_progress_after_sequence_event(
    snapshot: dict[str, Any],
    context: dict[str, Any],
    event: dict[str, Any],
) -> dict[str, Any]:
    kind = str(event.get("kind") or "")
    current_major = str(snapshot.get("major_key") or "")
    if kind == "sequence_started":
        return _advance_network_progress(
            snapshot,
            context,
            major_key="within",
            active_minor_key="within.collect",
            detail=f"Preparing {int(context.get('type_count', 0) or 0)} agent types",
        )
    if kind == "layer_run_started":
        index = int(event.get("layer_index", 1) or 1)
        total = int(event.get("layer_total", context.get("type_count", 1)) or 1)
        layer_id = str(event.get("layer_id") or "Agent type")
        return _advance_network_progress(
            snapshot,
            context,
            major_key="within",
            active_minor_key="within.collect",
            detail=f"Type {index}/{total}: {layer_id}",
        )
    if kind == "layer_movement_prepared":
        index = int(event.get("layer_index", 1) or 1)
        total = int(event.get("layer_total", context.get("type_count", 1)) or 1)
        if index < total:
            return dict(snapshot)
        next_minor = _network_progress_connection_minor(
            "within", context, evaluation=True
        )
        scope_count = int(context.get("within_llm_scope_count", 0) or 0)
        detail = (
            f"Checking connections across {scope_count} agent types"
            if next_minor == "within.evaluate"
            else "Creating within-type connections"
        )
        return _advance_network_progress(
            snapshot,
            context,
            major_key="within",
            active_minor_key=next_minor,
            detail=detail,
        )
    if kind == "inter_layer_started":
        return _advance_network_progress(
            snapshot,
            context,
            major_key="between",
            active_minor_key="between.collect",
            detail=f"Preparing {int(context.get('order_count', 0) or 0)} connections",
        )
    if kind == "inter_layer_order_started":
        index, total, label = _network_progress_order_context(context, event)
        return _advance_network_progress(
            snapshot,
            context,
            major_key="between",
            active_minor_key="between.collect",
            detail=f"Connection {index}/{total}: {label}",
        )
    if kind == "inter_layer_order_movement_prepared":
        index, total, _label = _network_progress_order_context(context, event)
        if index < total:
            return dict(snapshot)
        next_minor = _network_progress_connection_minor(
            "between", context, evaluation=True
        )
        scope_count = int(context.get("between_llm_scope_count", 0) or 0)
        detail = (
            f"Checking connections across {scope_count} between-type rules"
            if next_minor == "between.evaluate"
            else "Creating between-type connections"
        )
        return _advance_network_progress(
            snapshot,
            context,
            major_key="between",
            active_minor_key=next_minor,
            detail=detail,
        )
    if kind in {"isolated_llm_pool_started", "inter_layer_llm_pool_started"}:
        major_key = "within" if kind.startswith("isolated_") else "between"
        request_count = int(event.get("llm_request_count", 0) or 0)
        return _advance_network_progress(
            snapshot,
            context,
            major_key=major_key,
            active_minor_key=f"{major_key}.evaluate",
            detail=f"Checking {request_count} connection groups",
        )
    if kind in {"isolated_llm_pool_completed", "inter_layer_llm_pool_completed"}:
        major_key = "within" if kind.startswith("isolated_") else "between"
        return _advance_network_progress(
            snapshot,
            context,
            major_key=major_key,
            active_minor_key=f"{major_key}.create",
            detail="Connection checks complete",
        )
    if kind == "homophily_started":
        major_key = "between" if event.get("order_id") else "within"
        request_count = int(event.get("llm_request_count", 0) or 0)
        return _advance_network_progress(
            snapshot,
            context,
            major_key=major_key,
            active_minor_key=f"{major_key}.evaluate",
            detail=f"Checking {request_count} connection groups",
        )
    if kind == "result_assembly_started" and current_major in {"within", "between"}:
        return _advance_network_progress(
            snapshot,
            context,
            major_key=current_major,
            active_minor_key=f"{current_major}.create",
            detail=f"Creating {current_major}-type connections",
        )
    if kind == "layer_run_completed":
        layer_id = str(event.get("layer_id") or "agent type")
        edge_count = int(event.get("connection_edge_count", 0) or 0)
        return _advance_network_progress(
            snapshot,
            context,
            major_key="within",
            active_minor_key="within.create",
            detail=f"{edge_count} connections created for {layer_id}",
        )
    if kind == "inter_layer_order_completed":
        edge_count = int(event.get("connection_edge_count", 0) or 0)
        return _advance_network_progress(
            snapshot,
            context,
            major_key="between",
            active_minor_key="between.create",
            detail=f"{edge_count} connections created",
        )
    if kind in {"result_assembly_completed", "sequence_completed"}:
        if current_major != "within":
            return dict(snapshot)
        edge_count = int(event.get("connection_edge_count", 0) or 0)
        return _advance_network_progress(
            snapshot,
            context,
            major_key="within",
            active_minor_key=None,
            detail=f"{edge_count} within-type connections created",
            complete_major=True,
        )
    if kind == "inter_layer_completed":
        edge_count = int(event.get("connection_edge_count", 0) or 0)
        return _advance_network_progress(
            snapshot,
            context,
            major_key="between",
            active_minor_key=None,
            detail=f"{edge_count} between-type connections created",
            complete_major=True,
        )
    return dict(snapshot)


def _network_progress_after_movement_event(
    snapshot: dict[str, Any],
    context: dict[str, Any],
    event: dict[str, Any],
) -> dict[str, Any]:
    step_index = int(event.get("step_index", 0) or 0)
    met_pairs = int(event.get("met_pair_count", 0) or 0)
    order_id = str(event.get("order_id") or "").strip()
    if order_id:
        index, total, label = _network_progress_order_context(context, event)
        detail = (
            f"Connection {index}/{total}: {label} · "
            f"Step {step_index} · {met_pairs} encounters"
        )
        return _advance_network_progress(
            snapshot,
            context,
            major_key="between",
            active_minor_key="between.collect",
            detail=detail,
        )

    layer_id = str(
        event.get("active_layer_id") or event.get("layer_id") or "Agent type"
    )
    layer_index = int(
        event.get("active_layer_index") or event.get("layer_index") or 1
    )
    layer_total = int(
        event.get("active_layer_total")
        or event.get("layer_total")
        or context.get("type_count")
        or 1
    )
    detail = (
        f"Type {layer_index}/{layer_total}: {layer_id} · "
        f"Step {step_index} · {met_pairs} encounters"
    )
    return _advance_network_progress(
        snapshot,
        context,
        major_key="within",
        active_minor_key="within.collect",
        detail=detail,
    )


def _build_network_run_progress_view(
    snapshot: dict[str, Any] | None,
    context: dict[str, Any] | None,
    previous_ui_state: dict[str, Any] | None,
) -> tuple[RunProgressView | None, dict[str, Any]]:
    snapshot = dict(snapshot or {})
    context = dict(context or {})
    previous_ui_state = dict(previous_ui_state or {})
    if not snapshot:
        return None, {}

    state = str(snapshot.get("state") or "running")
    major_key = str(snapshot.get("major_key") or "preparing")
    if state in {"success", "error", "cancelled"}:
        view = RunProgressView(
            major_key=major_key,
            major_label=str(snapshot.get("terminal_label") or "Network build"),
            major_description=str(snapshot.get("terminal_description") or ""),
            minor_steps=(),
            active_minor_key=None,
            detail="",
            state=state,
            transition=(
                "enter"
                if previous_ui_state.get("major_key") != major_key
                else "steady"
            ),
        )
    else:
        definition = _NETWORK_PROGRESS_PHASES[major_key]
        steps = _network_progress_steps(major_key, context)
        valid_keys = {step.key for step in steps}
        view = RunProgressView(
            major_key=major_key,
            major_label=str(definition["label"]),
            major_description=str(definition["description"]),
            minor_steps=steps,
            active_minor_key=(
                str(snapshot.get("active_minor_key"))
                if snapshot.get("active_minor_key") in valid_keys
                else None
            ),
            detail=str(snapshot.get("detail") or ""),
            state="running",
            completed_minor_keys=tuple(
                step.key
                for step in steps
                if step.key in set(snapshot.get("completed_minor_keys", []) or [])
            ),
            transition=(
                "enter"
                if previous_ui_state.get("major_key") != major_key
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


def _refresh_network_run_progress(*, force: bool = False) -> None:
    global _NETWORK_RUN_PROGRESS_LAST_RENDER_AT
    global _NETWORK_RUN_PROGRESS_LAST_SEMANTIC_SIGNATURE

    if _NETWORK_RUN_PROGRESS_HOST is None:
        return
    view, ui_state = _build_network_run_progress_view(
        st.session_state.get("network_run_progress_snapshot") or {},
        st.session_state.get("network_run_progress_context") or {},
        st.session_state.get("network_run_progress_ui_state") or {},
    )
    if view is None:
        return
    semantic_signature = (
        view.major_key,
        view.active_minor_key,
        view.state,
        view.completed_minor_keys,
    )
    now = time.monotonic()
    same_semantics = (
        semantic_signature == _NETWORK_RUN_PROGRESS_LAST_SEMANTIC_SIGNATURE
    )
    if (
        not force
        and same_semantics
        and now - _NETWORK_RUN_PROGRESS_LAST_RENDER_AT
        < NETWORK_RUN_PROGRESS_DETAIL_THROTTLE_SECONDS
    ):
        return
    render_run_progress(_NETWORK_RUN_PROGRESS_HOST, view)
    st.session_state.network_run_progress_ui_state = ui_state
    _NETWORK_RUN_PROGRESS_LAST_RENDER_AT = now
    _NETWORK_RUN_PROGRESS_LAST_SEMANTIC_SIGNATURE = semantic_signature


def _handle_network_phase_progress(
    phase_index: int,
    phase_total: int,
    label: str,
) -> None:
    del phase_index, phase_total
    context = dict(st.session_state.get("network_run_progress_context", {}) or {})
    snapshot = dict(st.session_state.get("network_run_progress_snapshot", {}) or {})
    st.session_state.network_run_status = "running"
    st.session_state.network_run_progress_snapshot = _network_progress_after_phase(
        snapshot,
        context,
        label,
    )


def _handle_network_sequence_progress(event: dict[str, Any]) -> None:
    context = dict(st.session_state.get("network_run_progress_context", {}) or {})
    snapshot = dict(st.session_state.get("network_run_progress_snapshot", {}) or {})
    st.session_state.network_run_progress_snapshot = (
        _network_progress_after_sequence_event(snapshot, context, dict(event))
    )


def _handle_network_movement_progress(event: dict[str, Any]) -> None:
    context = dict(st.session_state.get("network_run_progress_context", {}) or {})
    snapshot = dict(st.session_state.get("network_run_progress_snapshot", {}) or {})
    st.session_state.network_run_progress_snapshot = (
        _network_progress_after_movement_event(snapshot, context, dict(event))
    )


def _stable_preview_seed(selected_seed: int | None) -> int:
    if selected_seed is not None:
        return int(selected_seed)

    existing_seed = st.session_state.get("network_preview_seed")
    if isinstance(existing_seed, int) and existing_seed > 0:
        return existing_seed

    preview_seed = random.randint(1, 2_147_483_647)
    st.session_state.network_preview_seed = preview_seed
    return preview_seed


def _agent_ids_by_layer(agent_metadata: dict[int, dict[str, str]]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = {}
    for agent_id, meta in sorted(agent_metadata.items()):
        layer_id = str(meta.get("movement_layer") or meta.get("type") or "layer")
        grouped.setdefault(layer_id, []).append(int(agent_id))
    return grouped


def _ordered_layer_ids(
    agent_metadata: dict[int, dict[str, str]],
    layer_summary: dict[str, Any] | None = None,
) -> list[str]:
    if layer_summary:
        return [str(layer_id) for layer_id in layer_summary.keys()]
    return sorted(_agent_ids_by_layer(agent_metadata))


def _ordered_isolated_layer_results(result: Any) -> list[Any]:
    layer_results = list(getattr(result, "isolated_layer_results", []) or [])
    if not layer_results:
        return []

    layer_order = [
        str(layer_id)
        for layer_id in dict(getattr(result, "metadata", {}) or {}).get("layer_order", [])
    ]
    layer_result_by_id = {
        str(getattr(layer_result, "layer_id", "")): layer_result
        for layer_result in layer_results
    }
    ordered_results: list[Any] = []
    seen: set[str] = set()
    for layer_id in layer_order:
        layer_result = layer_result_by_id.get(layer_id)
        if layer_result is None:
            continue
        ordered_results.append(layer_result)
        seen.add(layer_id)
    for layer_result in layer_results:
        layer_id = str(getattr(layer_result, "layer_id", ""))
        if layer_id in seen:
            continue
        ordered_results.append(layer_result)
    return ordered_results


def _ordered_inter_layer_results(result: Any) -> list[Any]:
    inter_layer_results = list(getattr(result, "inter_layer_results", []) or [])
    if not inter_layer_results:
        return []

    inter_layer_summary = dict(
        dict(getattr(result, "metadata", {}) or {}).get("inter_layer_summary", {}) or {}
    )
    ordered_ids = [str(order_id) for order_id in inter_layer_summary.keys()]
    result_by_id = {
        str(getattr(order_result, "order_id", "")): order_result
        for order_result in inter_layer_results
    }
    ordered_results: list[Any] = []
    seen: set[str] = set()
    for order_id in ordered_ids:
        order_result = result_by_id.get(order_id)
        if order_result is None:
            continue
        ordered_results.append(order_result)
        seen.add(order_id)
    for order_result in inter_layer_results:
        order_id = str(getattr(order_result, "order_id", ""))
        if order_id in seen:
            continue
        ordered_results.append(order_result)
    return ordered_results


def _result_layer_summary(result: Any) -> dict[str, dict[str, Any]]:
    metadata = dict(getattr(result, "metadata", {}) or {})
    stored_summary = dict(metadata.get("layer_summary", {}) or {})
    if stored_summary:
        return stored_summary
    return {
        str(getattr(layer_result, "layer_id", "")): dict(getattr(layer_result, "metadata", {}) or {})
        for layer_result in _ordered_isolated_layer_results(result)
    }


def _merged_agent_metadata(result: Any) -> dict[int, dict[str, str]]:
    merged: dict[int, dict[str, str]] = {}
    for layer_result in _ordered_isolated_layer_results(result):
        merged.update(
            {
                int(agent_id): dict(meta or {})
                for agent_id, meta in dict(getattr(layer_result, "agent_metadata", {}) or {}).items()
            }
        )
    return merged


def _layer_spawn_snapshot(layer_result: Any) -> dict[int, tuple[int, int]]:
    movement_history = list(getattr(layer_result, "movement_history", []) or [])
    if movement_history:
        return {
            int(agent_id): tuple(position)
            for agent_id, position in dict(movement_history[0]).items()
        }
    return {
        int(agent_id): tuple(position)
        for agent_id, position in dict(getattr(layer_result, "final_positions", {}) or {}).items()
    }


def _layer_final_snapshot(layer_result: Any) -> dict[int, tuple[int, int]]:
    movement_history = list(getattr(layer_result, "movement_history", []) or [])
    if movement_history:
        return {
            int(agent_id): tuple(position)
            for agent_id, position in dict(movement_history[-1]).items()
        }
    return {
        int(agent_id): tuple(position)
        for agent_id, position in dict(getattr(layer_result, "final_positions", {}) or {}).items()
    }


def _layer_initial_status(layer_result: Any) -> dict[str, Any]:
    status_history = list(getattr(layer_result, "movement_status_history", []) or [])
    if not status_history:
        return {}
    return dict(status_history[0] or {})


def _layer_final_status(layer_result: Any) -> dict[str, Any]:
    status_history = list(getattr(layer_result, "movement_status_history", []) or [])
    if not status_history:
        return {}
    return dict(status_history[-1] or {})


def _build_sequential_replay_timeline(
    result: Any,
) -> tuple[list[dict[int, tuple[int, int]]], list[dict[str, dict[str, Any]]]]:
    layer_results = _ordered_isolated_layer_results(result)
    if not layer_results:
        return ([{}], [{}])

    spawn_positions_by_layer = {
        str(layer_result.layer_id): _layer_spawn_snapshot(layer_result)
        for layer_result in layer_results
    }
    final_positions_by_layer = {
        str(layer_result.layer_id): _layer_final_snapshot(layer_result)
        for layer_result in layer_results
    }
    initial_status_by_layer = {
        str(layer_result.layer_id): _layer_initial_status(layer_result)
        for layer_result in layer_results
    }
    final_status_by_layer = {
        str(layer_result.layer_id): _layer_final_status(layer_result)
        for layer_result in layer_results
    }

    frames: list[dict[int, tuple[int, int]]] = []
    status_frames: list[dict[str, dict[str, Any]]] = []

    initial_frame: dict[int, tuple[int, int]] = {}
    initial_status_frame: dict[str, dict[str, Any]] = {}
    for layer_result in layer_results:
        layer_id = str(layer_result.layer_id)
        initial_frame.update(spawn_positions_by_layer[layer_id])
        initial_status_frame[layer_id] = dict(initial_status_by_layer[layer_id])
    frames.append(initial_frame)
    status_frames.append(initial_status_frame)

    for active_index, active_layer_result in enumerate(layer_results):
        active_layer_id = str(active_layer_result.layer_id)
        active_history = [
            {
                int(agent_id): tuple(position)
                for agent_id, position in dict(snapshot).items()
            }
            for snapshot in list(getattr(active_layer_result, "movement_history", []) or [])
        ]
        active_status_history = [
            dict(snapshot or {})
            for snapshot in list(getattr(active_layer_result, "movement_status_history", []) or [])
        ]
        local_step_count = max(0, len(active_history) - 1)
        for local_step in range(1, local_step_count + 1):
            combined_frame: dict[int, tuple[int, int]] = {}
            combined_status: dict[str, dict[str, Any]] = {}
            for completed_layer_result in layer_results[:active_index]:
                completed_layer_id = str(completed_layer_result.layer_id)
                combined_frame.update(final_positions_by_layer[completed_layer_id])
                combined_status[completed_layer_id] = dict(final_status_by_layer[completed_layer_id])

            combined_frame.update(active_history[local_step])
            if local_step < len(active_status_history):
                combined_status[active_layer_id] = dict(active_status_history[local_step])
            else:
                combined_status[active_layer_id] = dict(final_status_by_layer[active_layer_id])

            for pending_layer_result in layer_results[active_index + 1 :]:
                pending_layer_id = str(pending_layer_result.layer_id)
                combined_frame.update(spawn_positions_by_layer[pending_layer_id])
                combined_status[pending_layer_id] = dict(initial_status_by_layer[pending_layer_id])

            frames.append(combined_frame)
            status_frames.append(combined_status)

    return frames, status_frames


def _layer_label(layer_id: str, layer_summary_entry: dict[str, Any] | None = None) -> str:
    summary = dict(layer_summary_entry or {})
    agent_type = str(summary.get("agent_type") or "").strip()
    if agent_type and agent_type != str(layer_id):
        return f"{layer_id} ({agent_type})"
    return str(layer_id)


def _layer_positions_from_snapshot(
    snapshot: dict[int, tuple[int, int]],
    agent_metadata: dict[int, dict[str, str]],
    layer_id: str,
) -> dict[int, tuple[int, int]]:
    return {
        int(agent_id): tuple(snapshot[int(agent_id)])
        for agent_id, meta in agent_metadata.items()
        if str(meta.get("movement_layer") or meta.get("type") or "") == str(layer_id)
        and int(agent_id) in snapshot
    }


def _build_layer_preview_overlays(
    *,
    layer_id: str,
    layer_summary_entry: dict[str, Any],
    movement_assignments: dict[str, dict[str, Any]],
    agent_ids: list[int],
    anchor_positions: dict[int, tuple[int, int]],
    grid_size: int,
    subgrid_size: int,
    type_colors: dict[str, str],
) -> list[dict[str, Any]]:
    agent_type = str(layer_summary_entry.get("agent_type") or layer_id)
    assignment = movement_assignments.get(agent_type)
    if assignment is None:
        return []
    return MOVEMENT_REGISTRY.build_preview_overlays(
        {agent_type: dict(assignment)},
        {agent_type: list(agent_ids)},
        dict(anchor_positions),
        int(grid_size),
        int(subgrid_size),
        {agent_type: str(type_colors.get(agent_type, "#444444"))},
    )


def _build_network_preview_payload(
    validation: dict[str, Any],
    config: dict[str, Any],
    preview_seed: int,
) -> dict[str, Any]:
    dataframe = validation["dataframe"]
    type_column = "agent_type" if "agent_type" in dataframe.columns else "type"
    dataframe = dataframe[dataframe[type_column].isin(config["movement_assignments"])]
    sandbox = NETWORK_SANDBOX.NetworkSandbox(verbose=False)
    summary = sandbox.load_agents_dataframe(dataframe)
    participating_types = _ordered_participating_types(dataframe)
    logic_assignments = _build_isolated_logic_assignments(config)
    type_colors = _build_type_color_map(participating_types)
    result = sandbox.run_layer_sequence(
        participating_types=participating_types,
        grid_size=int(config["grid_size"]),
        max_steps=0,
        seed=preview_seed,
        subgrid_size=int(config["subgrid_size"]),
        movement_assignments=dict(config["movement_assignments"]),
        logic_assignments=logic_assignments,
    )
    layer_summary = _result_layer_summary(result)
    layers: dict[str, dict[str, Any]] = {}
    layer_order = [
        str(layer_result.layer_id)
        for layer_result in _ordered_isolated_layer_results(result)
    ]
    spawn_snapshot: dict[int, tuple[int, int]] = {}
    step_zero_status: dict[str, dict[str, Any]] = {}
    for layer_result in _ordered_isolated_layer_results(result):
        layer_id = str(layer_result.layer_id)
        summary_entry = dict(layer_summary.get(layer_id, {}) or dict(layer_result.metadata))
        agent_ids = sorted(dict(layer_result.agent_metadata).keys())
        layer_positions = _layer_spawn_snapshot(layer_result)
        spawn_snapshot.update(layer_positions)
        step_zero_status[layer_id] = _layer_initial_status(layer_result)
        layers[layer_id] = {
            "layer_id": layer_id,
            "label": _layer_label(layer_id, summary_entry),
            "agent_type": str(summary_entry.get("agent_type") or layer_id),
            "agent_count": len(agent_ids),
            "module_id": str(summary_entry.get("module_id") or ""),
            "agent_positions": layer_positions,
            "preview_overlays": _build_layer_preview_overlays(
                layer_id=layer_id,
                layer_summary_entry=summary_entry,
                movement_assignments=dict(config["movement_assignments"]),
                agent_ids=agent_ids,
                anchor_positions=layer_positions,
                grid_size=int(config["grid_size"]),
                subgrid_size=int(config["subgrid_size"]),
                type_colors=type_colors,
            ),
            "movement_status": dict(step_zero_status[layer_id]),
        }
    return {
        "seed": preview_seed,
        "grid_size": int(config["grid_size"]),
        "subgrid_size": int(config["subgrid_size"]),
        "agent_count": int(dict(result.metadata).get("agent_count", 0) or 0),
        "type_summary": summary,
        "layer_summary": layer_summary,
        "layer_order": layer_order,
        "layer_count": len(layers),
        "layers": layers,
        "movement_status": step_zero_status,
        "agent_positions": spawn_snapshot,
    }


def _build_inter_layer_order_preview_payload(
    validation: dict[str, Any],
    movement_config: dict[str, Any],
    order_spec: Any,
    preview_seed: int,
) -> dict[str, Any]:
    sandbox = NETWORK_SANDBOX.NetworkSandbox(verbose=False)
    sandbox.load_agents_dataframe(validation["dataframe"])
    bottom_layer_id = str(getattr(order_spec, "bottom_layer_id", ""))
    top_layer_id = str(getattr(order_spec, "top_layer_id", ""))
    bottom_movement = _normalize_inter_layer_assignment_payload(
        {
            "module_id": str(
                getattr(
                    getattr(order_spec, "bottom_movement", None),
                    "module_id",
                    _default_inter_layer_assignment(movement_config, bottom_layer_id)["module_id"],
                )
            ),
            "params": dict(
                getattr(
                    getattr(order_spec, "bottom_movement", None),
                    "params",
                    _default_inter_layer_assignment(movement_config, bottom_layer_id)["params"],
                )
                or {}
            ),
        }
    )
    top_movement = _normalize_inter_layer_assignment_payload(
        {
            "module_id": str(
                getattr(
                    getattr(order_spec, "top_movement", None),
                    "module_id",
                    _default_inter_layer_assignment(movement_config, top_layer_id)["module_id"],
                )
            ),
            "params": dict(
                getattr(
                    getattr(order_spec, "top_movement", None),
                    "params",
                    _default_inter_layer_assignment(movement_config, top_layer_id)["params"],
                )
                or {}
            ),
        }
    )
    result = sandbox.run_inter_layer_order(
        spec=_build_inter_layer_order_spec(
            {
                "order_id": str(getattr(order_spec, "order_id", "")),
                "bottom_layer_id": bottom_layer_id,
                "top_layer_id": top_layer_id,
                "bottom_movement": bottom_movement,
                "top_movement": top_movement,
                "logic_config": dict(getattr(order_spec, "logic_config", {}) or {}),
                # Previews exercise movement only and must never require an LLM.
                "connection_contract": {
                    "name": "no_llm",
                    "include_profiles": False,
                    "editable_content": "",
                },
            },
            movement_config,
        ),
        grid_size=int(movement_config["grid_size"]),
        max_steps=0,
        seed=preview_seed,
        subgrid_size=int(movement_config["subgrid_size"]),
        llm_callable=None,
        batch_size=20,
    )
    type_colors = _build_type_color_map(
        [str(result.bottom_layer_id), str(result.top_layer_id)]
    )
    agent_metadata = {
        int(agent_id): dict(meta or {})
        for agent_id, meta in dict(result.agent_metadata).items()
    }
    initial_positions = (
        {
            int(agent_id): tuple(position)
            for agent_id, position in dict(result.movement_history[0]).items()
        }
        if list(getattr(result, "movement_history", []) or [])
        else {
            int(agent_id): tuple(position)
            for agent_id, position in dict(getattr(result, "final_positions", {}) or {}).items()
        }
    )
    initial_status = (
        {
            str(layer_id): dict(status or {})
            for layer_id, status in dict(result.movement_status_history[0]).items()
        }
        if list(getattr(result, "movement_status_history", []) or [])
        else {}
    )
    agent_colors = {
        int(agent_id): str(type_colors.get(str(meta.get("type", "")), "#444444"))
        for agent_id, meta in agent_metadata.items()
    }
    return {
        "order_id": str(result.order_id),
        "bottom_layer_id": str(result.bottom_layer_id),
        "top_layer_id": str(result.top_layer_id),
        "grid_size": int(movement_config["grid_size"]),
        "subgrid_size": int(movement_config["subgrid_size"]),
        "agent_metadata": agent_metadata,
        "agent_positions": initial_positions,
        "movement_status": initial_status,
        "agent_colors": agent_colors,
        "type_colors": type_colors,
    }


def _render_shared_order_preview(preview_payload: dict[str, Any]) -> None:
    type_colors = dict(preview_payload.get("type_colors", {}))
    st.caption(
        f"{preview_payload.get('bottom_layer_id')} → {preview_payload.get('top_layer_id')} · "
        f"source {type_colors.get(preview_payload.get('bottom_layer_id'), '#444444')} · "
        f"target {type_colors.get(preview_payload.get('top_layer_id'), '#444444')}"
    )
    figure = _render_network_layer_figure(
        dict(preview_payload.get("agent_positions", {})),
        grid_size=int(preview_payload["grid_size"]),
        subgrid_size=int(preview_payload["subgrid_size"]),
        overlays=[],
        agent_colors=dict(preview_payload.get("agent_colors", {})),
    )
    st.pyplot(figure)
    plt.close(figure)


def _build_network_edge_pairs(graph: Any) -> list[tuple[int, int]]:
    if graph is None or not hasattr(graph, "edges"):
        return []

    edge_pairs: set[tuple[int, int]] = set()
    for source_id, target_id in graph.edges():
        source = int(source_id)
        target = int(target_id)
        if source == target:
            continue
        edge_pairs.add((min(source, target), max(source, target)))
    return sorted(edge_pairs)


def _build_dynamic_edge_timeline(
    *,
    meetings: list[Any],
    decisions: dict[int, list[Any]],
    movement_frame_count: int,
    has_evaluation: bool,
    encounters_form_network: bool = False,
    ordered_pairs: bool = False,
) -> list[list[dict[str, Any]]]:
    """Build per-frame styled edge overlays for the replay grid.

    Returns a list of length ``movement_frame_count``, plus one final network
    frame for no-LLM encounters or two evaluation/final frames for LLM-backed
    scopes. Each element is a styled-edge list for the replay renderer.
    """
    # -- Collect meeting pairs keyed by *frame index* (0-based). ---------------
    # MeetingRecord uses .agent_a / .agent_b; InterLayerEncounterRecord uses
    # .source_agent_id / .target_agent_id. The sandbox records initial
    # encounters at step/frame 0 and post-movement encounters at the matching
    # positive step/frame index.
    meeting_pairs_by_frame: dict[int, set[tuple[int, int]]] = {}
    for record in meetings:
        agent_a = int(
            getattr(record, "agent_a", 0)
            or getattr(record, "source_agent_id", 0)
        )
        agent_b = int(
            getattr(record, "agent_b", 0)
            or getattr(record, "target_agent_id", 0)
        )
        step = int(getattr(record, "step", 1))
        if agent_a == agent_b:
            continue
        pair = (agent_a, agent_b) if ordered_pairs else (min(agent_a, agent_b), max(agent_a, agent_b))
        frame_idx = max(step, 0)
        meeting_pairs_by_frame.setdefault(frame_idx, set()).add(pair)

    # -- Build accepted / rejected sets from decisions. ------------------------
    accepted_pairs: set[tuple[int, int]] = set()
    for agent_decisions in (decisions or {}).values():
        for decision in agent_decisions:
            if not getattr(decision, "accepted", False):
                continue
            src = int(getattr(decision, "source_agent_id", 0))
            tgt = int(getattr(decision, "target_agent_id", 0))
            if src == tgt:
                continue
            accepted_pairs.add((src, tgt) if ordered_pairs else (min(src, tgt), max(src, tgt)))

    # -- Phase 1: movement frames — cumulative gray dashed meetings. -----------
    cumulative: set[tuple[int, int]] = set()
    timeline: list[list[dict[str, Any]]] = []
    for frame_idx in range(movement_frame_count):
        cumulative |= meeting_pairs_by_frame.get(frame_idx, set())
        timeline.append([
            {
                "source_id": pair[0],
                "target_id": pair[1],
                "color": NETWORK_REPLAY_MEETING_EDGE_COLOR,
                "alpha": NETWORK_REPLAY_MEETING_EDGE_ALPHA,
                "linewidth": NETWORK_REPLAY_MEETING_EDGE_WIDTH,
                "linestyle": NETWORK_REPLAY_MEETING_EDGE_LINESTYLE,
            }
            for pair in sorted(cumulative)
        ])

    if not has_evaluation and not encounters_form_network:
        return timeline

    if encounters_form_network:
        timeline.append([
            {
                "source_id": pair[0],
                "target_id": pair[1],
                "color": NETWORK_REPLAY_EDGE_COLOR,
                "alpha": NETWORK_REPLAY_EDGE_ALPHA,
                "linewidth": NETWORK_REPLAY_EDGE_WIDTH,
                "linestyle": "-",
            }
            for pair in sorted(cumulative)
        ])
        return timeline

    # -- Phase 2: evaluation frame — accepted green, rejected red. -------------
    all_meeting_pairs = sorted(cumulative)
    evaluation_edges: list[dict[str, Any]] = []
    for pair in all_meeting_pairs:
        if pair in accepted_pairs:
            evaluation_edges.append({
                "source_id": pair[0],
                "target_id": pair[1],
                "color": NETWORK_REPLAY_ACCEPTED_EDGE_COLOR,
                "alpha": NETWORK_REPLAY_ACCEPTED_EDGE_ALPHA,
                "linewidth": NETWORK_REPLAY_ACCEPTED_EDGE_WIDTH,
                "linestyle": NETWORK_REPLAY_ACCEPTED_EDGE_LINESTYLE,
            })
        else:
            evaluation_edges.append({
                "source_id": pair[0],
                "target_id": pair[1],
                "color": NETWORK_REPLAY_REJECTED_EDGE_COLOR,
                "alpha": NETWORK_REPLAY_REJECTED_EDGE_ALPHA,
                "linewidth": NETWORK_REPLAY_REJECTED_EDGE_WIDTH,
                "linestyle": NETWORK_REPLAY_REJECTED_EDGE_LINESTYLE,
            })
    timeline.append(evaluation_edges)

    # -- Phase 3: final frame — only accepted in blue. -------------------------
    timeline.append([
        {
            "source_id": pair[0],
            "target_id": pair[1],
            "color": NETWORK_REPLAY_EDGE_COLOR,
            "alpha": NETWORK_REPLAY_EDGE_ALPHA,
            "linewidth": NETWORK_REPLAY_EDGE_WIDTH,
            "linestyle": "-",
        }
        for pair in sorted(accepted_pairs)
    ])

    return timeline


def _render_grid_positions_figure(
    positions: dict[int, tuple[int, int]],
    *,
    grid_size: int,
    subgrid_size: int,
    overlays: list[dict[str, Any]] | None = None,
    network_edge_pairs: list[tuple[int, int]] | None = None,
    styled_edge_list: list[dict[str, Any]] | None = None,
    agent_colors: dict[int, str] | None = None,
    figure_size: tuple[float, float] = (6.0, 6.0),
    show_agent_labels: bool = True,
    marker_size: float = 18.0,
    label_font_size: float = 6.0,
    tight_pad: float = 0.4,
):
    fig, ax = plt.subplots(figsize=figure_size)

    for i in range(grid_size + 1):
        line_width = 1.6 if (subgrid_size > 0 and i % subgrid_size == 0) else 0.35
        line_color = "#555555" if line_width > 1.0 else "#CCCCCC"
        ax.axhline(y=i, color=line_color, linewidth=line_width, zorder=0)
        ax.axvline(x=i, color=line_color, linewidth=line_width, zorder=0)

    if subgrid_size < grid_size:
        zone_count = grid_size // subgrid_size
        for row in range(zone_count):
            for col in range(zone_count):
                ax.add_patch(
                    patches.Rectangle(
                        (col * subgrid_size, row * subgrid_size),
                        subgrid_size,
                        subgrid_size,
                        fill=False,
                        edgecolor="#666666",
                        linewidth=1.3,
                        zorder=1,
                    )
                )

    overlay_labels: list[tuple[Any, str]] = []
    for overlay in overlays or []:
        kind = str(overlay.get("kind", ""))
        if kind == "circle":
            circle = patches.Circle(
                (float(overlay["center_x"]), float(overlay["center_y"])),
                radius=float(overlay["radius"]),
                fill=False,
                edgecolor=str(overlay.get("edgecolor", "#333333")),
                linestyle=str(overlay.get("linestyle", "--")),
                linewidth=float(overlay.get("linewidth", 1.0)),
                zorder=2,
            )
            ax.add_patch(circle)
            if overlay.get("label"):
                overlay_labels.append((circle, str(overlay["label"])))

    x_coords: list[float] = []
    y_coords: list[float] = []
    point_colors: list[str] = []
    labels: list[tuple[float, float, str]] = []
    xy_positions: dict[int, tuple[float, float]] = {}
    for agent_id, (row_idx, col_idx) in sorted(positions.items()):
        x_pos = col_idx + 0.5
        y_pos = grid_size - row_idx - 0.5
        xy_positions[int(agent_id)] = (x_pos, y_pos)
        x_coords.append(x_pos)
        y_coords.append(y_pos)
        point_colors.append(str((agent_colors or {}).get(int(agent_id), "black")))
        labels.append((x_pos + 0.12, y_pos + 0.12, str(agent_id)))

    if styled_edge_list:
        for styled_edge in styled_edge_list:
            start = xy_positions.get(int(styled_edge["source_id"]))
            end = xy_positions.get(int(styled_edge["target_id"]))
            if start is None or end is None or start == end:
                continue
            ax.plot(
                [start[0], end[0]],
                [start[1], end[1]],
                color=str(styled_edge["color"]),
                alpha=float(styled_edge["alpha"]),
                linewidth=float(styled_edge["linewidth"]),
                linestyle=str(styled_edge.get("linestyle", "-")),
                solid_capstyle="round",
                zorder=2.4,
            )
    else:
        for source_id, target_id in list(network_edge_pairs or []):
            start = xy_positions.get(int(source_id))
            end = xy_positions.get(int(target_id))
            if start is None or end is None or start == end:
                continue
            ax.plot(
                [start[0], end[0]],
                [start[1], end[1]],
                color=NETWORK_REPLAY_EDGE_COLOR,
                alpha=NETWORK_REPLAY_EDGE_ALPHA,
                linewidth=NETWORK_REPLAY_EDGE_WIDTH,
                solid_capstyle="round",
                zorder=2.4,
            )

    if x_coords:
        ax.scatter(x_coords, y_coords, s=marker_size, color=point_colors, zorder=3)
        if show_agent_labels:
            for x_pos, y_pos, label in labels:
                ax.text(
                    x_pos,
                    y_pos,
                    label,
                    fontsize=label_font_size,
                    ha="left",
                    va="bottom",
                    color="black",
                    zorder=4,
                )

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_aspect("equal")
    ax.axis("off")
    if overlay_labels:
        handles, labels = zip(*overlay_labels)
        ax.legend(handles, labels, loc="upper right", fontsize=7, frameon=False)
    fig.tight_layout(pad=tight_pad)
    return fig


def _render_network_preview_figure(preview_payload: dict[str, Any]):
    layer_order = list(preview_payload.get("layer_order", []))
    layers = dict(preview_payload.get("layers", {}))
    if layer_order and layer_order[0] in layers:
        first_layer = dict(layers[layer_order[0]])
        return _render_network_layer_figure(
            dict(first_layer.get("agent_positions", {})),
            grid_size=int(preview_payload["grid_size"]),
            subgrid_size=int(preview_payload["subgrid_size"]),
            overlays=list(first_layer.get("preview_overlays", [])),
        )
    return _render_network_layer_figure(
        dict(preview_payload.get("agent_positions", {})),
        grid_size=int(preview_payload["grid_size"]),
        subgrid_size=int(preview_payload["subgrid_size"]),
        overlays=[],
    )


def _render_network_layer_figure(
    positions: dict[int, tuple[int, int]],
    *,
    grid_size: int,
    subgrid_size: int,
    overlays: list[dict[str, Any]] | None = None,
    network_edge_pairs: list[tuple[int, int]] | None = None,
    styled_edge_list: list[dict[str, Any]] | None = None,
    agent_colors: dict[int, str] | None = None,
    figure_size: tuple[float, float] = (6.0, 6.0),
    show_agent_labels: bool = True,
    marker_size: float = 18.0,
    label_font_size: float = 6.0,
    tight_pad: float = 0.4,
):
    return _render_grid_positions_figure(
        dict(positions),
        grid_size=int(grid_size),
        subgrid_size=int(subgrid_size),
        overlays=list(overlays or []),
        network_edge_pairs=list(network_edge_pairs or []),
        styled_edge_list=styled_edge_list,
        agent_colors=dict(agent_colors or {}),
        figure_size=figure_size,
        show_agent_labels=show_agent_labels,
        marker_size=marker_size,
        label_font_size=label_font_size,
        tight_pad=tight_pad,
    )


def _load_plotly_graph_objects():
    try:
        import plotly.graph_objects as go  # type: ignore
    except ImportError as exc:
        return None, str(exc)
    return go, None


def _normalize_hover_text(value: str, *, max_length: int = 220) -> str:
    collapsed = " ".join(str(value or "").split())
    if len(collapsed) > max_length:
        collapsed = f"{collapsed[: max_length - 3]}..."
    return html.escape(collapsed)


def _agent_type_colors(agent_metadata: dict[int, dict[str, str]]) -> dict[str, str]:
    return _build_type_color_map(
        [str(meta.get("type", "unknown")) for meta in agent_metadata.values()]
    )


def _build_node_detail_row(
    directed_graph: nx.DiGraph,
    agent_metadata: dict[int, dict[str, str]],
    agent_id: int,
) -> dict[str, Any]:
    meta = dict(agent_metadata.get(int(agent_id), {}) or {})
    return {
        "agent_id": int(agent_id),
        "type": str(meta.get("type", "unknown")),
        "profile": str(meta.get("profile", "")),
        "in_degree": int(directed_graph.in_degree(agent_id)),
        "out_degree": int(directed_graph.out_degree(agent_id)),
        "directed_connections": int(directed_graph.degree(agent_id)),
    }


def _build_layer_node_details_dataframe(
    directed_graph: nx.DiGraph,
    agent_metadata: dict[int, dict[str, str]],
    layer_agent_ids: list[int],
) -> pd.DataFrame:
    rows = [
        _build_node_detail_row(directed_graph, agent_metadata, int(agent_id))
        for agent_id in sorted(layer_agent_ids)
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "agent_id",
            "type",
            "profile",
            "in_degree",
            "out_degree",
            "directed_connections",
        ],
    )


def _build_llm_interaction_log_dataframe(interaction_logs: list[Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for log_entry in list(interaction_logs or []):
        if isinstance(log_entry, dict):
            payload = dict(log_entry)
        else:
            payload = {
                field_name: getattr(log_entry, field_name, default_value)
                for field_name, default_value in (
                    ("agent_id", ""),
                    ("input_prompt", ""),
                    ("output_prompt", ""),
                    ("normalized_output_prompt", ""),
                    ("attempt_count", 1),
                    ("retry_count", 0),
                    ("json_repaired", False),
                    ("failed", False),
                    ("exhausted", False),
                    ("error", ""),
                )
            }
        agent_id = payload.get("agent_id", "")
        rows.append(
            {
                "agent_id": int(agent_id) if str(agent_id).strip() else "",
                "attempt_count": int(payload.get("attempt_count", 1) or 1),
                "retry_count": int(payload.get("retry_count", 0) or 0),
                "json_repaired": bool(payload.get("json_repaired", False)),
                "exhausted": bool(
                    payload.get("exhausted", payload.get("failed", False))
                ),
                "input_prompt": str(payload.get("input_prompt", "") or ""),
                "output_prompt": str(payload.get("output_prompt", "") or ""),
                "normalized_output_prompt": str(
                    payload.get("normalized_output_prompt", "") or ""
                ),
                "final_error": str(payload.get("error", "") or ""),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "agent_id",
            "attempt_count",
            "retry_count",
            "json_repaired",
            "exhausted",
            "input_prompt",
            "output_prompt",
            "normalized_output_prompt",
            "final_error",
        ],
    )


def _build_layer_network_plotly_figure(
    *,
    directed_graph: nx.DiGraph,
    agent_metadata: dict[int, dict[str, str]],
    color_by_type: dict[str, str],
):
    go, import_error = _load_plotly_graph_objects()
    if go is None:
        raise RuntimeError(
            f"Plotly is not installed in the current environment: {import_error}"
        )

    if directed_graph.number_of_nodes() == 0:
        raise ValueError("The final directed network layer has no nodes to render.")

    layout_graph = directed_graph.to_undirected()
    positions = nx.spring_layout(layout_graph, seed=42)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    edge_mid_x: list[float] = []
    edge_mid_y: list[float] = []
    edge_text: list[str] = []
    marker_size = 16 if directed_graph.number_of_nodes() <= 20 else 13

    for source_id, target_id in directed_graph.edges():
        x0, y0 = positions[source_id]
        x1, y1 = positions[target_id]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

        source_meta = agent_metadata.get(source_id, {})
        target_meta = agent_metadata.get(target_id, {})
        reasoning = _normalize_hover_text(str(directed_graph.edges[source_id, target_id].get("reasoning", "")))
        edge_mid_x.append((x0 + x1) / 2)
        edge_mid_y.append((y0 + y1) / 2)
        edge_text.append(
            "<br>".join(
                [
                    f"{source_id} -> {target_id}",
                    f"Source type: {_normalize_hover_text(source_meta.get('type', 'unknown'))}",
                    f"Target type: {_normalize_hover_text(target_meta.get('type', 'unknown'))}",
                    f"Reasoning: {reasoning or 'No reasoning supplied.'}",
                ]
            )
        )

    node_x: list[float] = []
    node_y: list[float] = []
    node_text: list[str] = []
    node_colors: list[str] = []

    for agent_id in directed_graph.nodes():
        x_pos, y_pos = positions[agent_id]
        meta = agent_metadata.get(agent_id, {})
        agent_type = meta.get("type", "unknown")
        profile = _normalize_hover_text(str(meta.get("profile", "")), max_length=400)
        node_x.append(x_pos)
        node_y.append(y_pos)
        node_colors.append(color_by_type.get(agent_type, "#0B6E4F"))
        node_text.append(
            "<br>".join(
                [
                    f"agent_id: {agent_id}",
                    f"type: {_normalize_hover_text(agent_type)}",
                    f"profile: {profile}",
                    f"in-degree: {directed_graph.in_degree(agent_id)}",
                    f"out-degree: {directed_graph.out_degree(agent_id)}",
                    f"directed connections: {directed_graph.degree(agent_id)}",
                ]
            )
        )

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line={"width": 1.4, "color": "rgba(70, 70, 70, 0.45)"},
        hoverinfo="skip",
        mode="lines",
        name="Connection edges",
        showlegend=False,
    )
    edge_hover_trace = go.Scatter(
        x=edge_mid_x,
        y=edge_mid_y,
        mode="markers",
        hovertemplate="%{text}<extra></extra>",
        marker={
            "size": 10,
            "color": "rgba(0, 0, 0, 0.01)",
            "line": {"width": 0},
        },
        text=edge_text,
        name="Edge details",
        showlegend=False,
    )
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers",
        hovertemplate="%{text}<extra></extra>",
        marker={
            "size": marker_size,
            "color": node_colors,
            "line": {"width": 0.9, "color": "#F5F5F5"},
        },
        text=node_text,
        name="Agents",
        showlegend=False,
    )
    node_trace.hovertext = node_text
    node_trace.hovertemplate = "%{hovertext}<extra></extra>"

    figure = go.Figure(
        data=[edge_trace, edge_hover_trace, node_trace],
        layout=go.Layout(
            hovermode="closest",
            margin={"b": 10, "l": 10, "r": 10, "t": 10},
            height=NETWORK_FINAL_LAYER_GRAPH_HEIGHT,
            paper_bgcolor="white",
            plot_bgcolor="#FAFAFA",
            xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
            yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        ),
    )
    return figure


def _build_inter_layer_node_details_dataframe(
    directed_graph: nx.DiGraph,
    agent_metadata: dict[int, dict[str, str]],
    bottom_ids: list[int],
    top_ids: list[int],
) -> pd.DataFrame:
    def _roll_up_reasoning(agent_id: int) -> str:
        reasoning_parts: list[str] = []
        for target_id in sorted(int(target) for target in directed_graph.successors(agent_id)):
            reasoning_text = str(
                directed_graph.edges[int(agent_id), int(target_id)].get("reasoning", "") or ""
            ).strip()
            if reasoning_text:
                reasoning_parts.append(f"{int(target_id)}: {reasoning_text}")
            else:
                reasoning_parts.append(f"{int(target_id)}:")
        return "\n".join(reasoning_parts)

    rows: list[dict[str, Any]] = []
    bottom_set = set(int(agent_id) for agent_id in bottom_ids)
    top_set = set(int(agent_id) for agent_id in top_ids)
    for agent_id in sorted(bottom_set | top_set):
        meta = dict(agent_metadata.get(int(agent_id), {}) or {})
        rows.append(
            {
                "agent_id": int(agent_id),
                "role": "bottom" if int(agent_id) in bottom_set else "top",
                "type": str(meta.get("type", "unknown")),
                "profile": str(meta.get("profile", "")),
                "in_degree": int(directed_graph.in_degree(agent_id)),
                "out_degree": int(directed_graph.out_degree(agent_id)),
                "directed_connections": int(directed_graph.degree(agent_id)),
                "reasoning": _roll_up_reasoning(int(agent_id)),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "agent_id",
            "role",
            "type",
            "profile",
            "in_degree",
            "out_degree",
            "directed_connections",
            "reasoning",
        ],
    )


def _build_inter_layer_edge_details_dataframe(
    directed_graph: nx.DiGraph,
    agent_metadata: dict[int, dict[str, str]],
) -> pd.DataFrame:
    rows = []
    for source_id, target_id in directed_graph.edges():
        source_meta = dict(agent_metadata.get(int(source_id), {}) or {})
        target_meta = dict(agent_metadata.get(int(target_id), {}) or {})
        rows.append(
            {
                "source_agent_id": int(source_id),
                "source_type": str(source_meta.get("type", "unknown")),
                "target_agent_id": int(target_id),
                "target_type": str(target_meta.get("type", "unknown")),
                "reasoning": str(
                    directed_graph.edges[source_id, target_id].get("reasoning", "")
                ),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "source_agent_id",
            "source_type",
            "target_agent_id",
            "target_type",
            "reasoning",
        ],
    )


def _build_inter_layer_network_plotly_figure(
    *,
    directed_graph: nx.DiGraph,
    agent_metadata: dict[int, dict[str, str]],
    bottom_ids: list[int],
    top_ids: list[int],
    color_by_type: dict[str, str],
):
    go, import_error = _load_plotly_graph_objects()
    if go is None:
        raise RuntimeError(
            f"Plotly is not installed in the current environment: {import_error}"
        )

    ordered_bottom_ids = sorted(int(agent_id) for agent_id in bottom_ids)
    ordered_top_ids = sorted(int(agent_id) for agent_id in top_ids)
    if not ordered_bottom_ids and not ordered_top_ids:
        raise ValueError("The inter-layer directed graph has no nodes to render.")

    def _partition_positions(agent_ids: list[int], x_pos: float) -> dict[int, tuple[float, float]]:
        count = len(agent_ids)
        if count <= 1:
            return {
                int(agent_id): (float(x_pos), 0.5)
                for agent_id in agent_ids
            }
        return {
            int(agent_id): (
                float(x_pos),
                1.0 - (index / max(count - 1, 1)),
            )
            for index, agent_id in enumerate(agent_ids)
        }

    positions = {}
    positions.update(_partition_positions(ordered_bottom_ids, 0.0))
    positions.update(_partition_positions(ordered_top_ids, 1.0))

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    edge_mid_x: list[float] = []
    edge_mid_y: list[float] = []
    edge_text: list[str] = []
    for source_id, target_id in directed_graph.edges():
        if source_id not in positions or target_id not in positions:
            continue
        x0, y0 = positions[source_id]
        x1, y1 = positions[target_id]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        source_meta = dict(agent_metadata.get(int(source_id), {}) or {})
        target_meta = dict(agent_metadata.get(int(target_id), {}) or {})
        reasoning = _normalize_hover_text(
            str(directed_graph.edges[source_id, target_id].get("reasoning", ""))
        )
        edge_mid_x.append((x0 + x1) / 2.0)
        edge_mid_y.append((y0 + y1) / 2.0)
        edge_text.append(
            "<br>".join(
                [
                    f"{source_id} -> {target_id}",
                    f"Source type: {_normalize_hover_text(source_meta.get('type', 'unknown'))}",
                    f"Target type: {_normalize_hover_text(target_meta.get('type', 'unknown'))}",
                    f"Reasoning: {reasoning or 'No reasoning supplied.'}",
                ]
            )
        )

    node_x: list[float] = []
    node_y: list[float] = []
    node_text: list[str] = []
    node_colors: list[str] = []
    for agent_id in ordered_bottom_ids + ordered_top_ids:
        if agent_id not in positions:
            continue
        x_pos, y_pos = positions[agent_id]
        meta = dict(agent_metadata.get(int(agent_id), {}) or {})
        agent_type = str(meta.get("type", "unknown"))
        role = str(meta.get("inter_layer_role", ""))
        profile = _normalize_hover_text(str(meta.get("profile", "")), max_length=400)
        node_x.append(x_pos)
        node_y.append(y_pos)
        node_colors.append(color_by_type.get(agent_type, "#0B6E4F"))
        node_text.append(
            "<br>".join(
                [
                    f"agent_id: {agent_id}",
                    f"role: {_normalize_hover_text(role)}",
                    f"type: {_normalize_hover_text(agent_type)}",
                    f"profile: {profile}",
                    f"in-degree: {directed_graph.in_degree(agent_id)}",
                    f"out-degree: {directed_graph.out_degree(agent_id)}",
                ]
            )
        )

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line={"width": 1.5, "color": "rgba(70, 70, 70, 0.45)"},
        hoverinfo="skip",
        mode="lines",
        showlegend=False,
    )
    edge_hover_trace = go.Scatter(
        x=edge_mid_x,
        y=edge_mid_y,
        mode="markers",
        hovertemplate="%{text}<extra></extra>",
        marker={"size": 10, "color": "rgba(0, 0, 0, 0.01)", "line": {"width": 0}},
        text=edge_text,
        showlegend=False,
    )
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=[str(agent_id) for agent_id in ordered_bottom_ids + ordered_top_ids if agent_id in positions],
        textposition="middle right",
        hovertemplate="%{hovertext}<extra></extra>",
        hovertext=node_text,
        marker={
            "size": 16,
            "color": node_colors,
            "line": {"width": 0.9, "color": "#F5F5F5"},
        },
        showlegend=False,
    )

    return go.Figure(
        data=[edge_trace, edge_hover_trace, node_trace],
        layout=go.Layout(
            hovermode="closest",
            margin={"b": 20, "l": 20, "r": 20, "t": 20},
            height=NETWORK_FINAL_LAYER_GRAPH_HEIGHT,
            paper_bgcolor="white",
            plot_bgcolor="#FAFAFA",
            xaxis={
                "showgrid": False,
                "zeroline": False,
                "showticklabels": True,
                "tickvals": [0.0, 1.0],
                "ticktext": ["Bottom Layer", "Top Layer"],
                "range": [-0.2, 1.2],
            },
            yaxis={
                "showgrid": False,
                "zeroline": False,
                "showticklabels": False,
                "range": [-0.1, 1.1],
            },
        ),
    )


def _inter_layer_order_label(order_result: Any) -> str:
    order_id = str(getattr(order_result, "order_id", "")).strip()
    bottom_layer_id = str(getattr(order_result, "bottom_layer_id", "")).strip()
    top_layer_id = str(getattr(order_result, "top_layer_id", "")).strip()
    base_label = f"{bottom_layer_id} -> {top_layer_id}".strip()
    if order_id:
        return f"{order_id} | {base_label}"
    return base_label


def _inter_layer_order_view_model(order_result: Any) -> dict[str, Any]:
    order_id = str(getattr(order_result, "order_id", ""))
    bottom_layer_id = str(getattr(order_result, "bottom_layer_id", ""))
    top_layer_id = str(getattr(order_result, "top_layer_id", ""))
    metadata = dict(getattr(order_result, "metadata", {}) or {})
    movement_history = [
        {
            int(agent_id): tuple(position)
            for agent_id, position in dict(snapshot).items()
        }
        for snapshot in list(getattr(order_result, "movement_history", []) or [])
    ]
    if not movement_history:
        movement_history = [
            {
                int(agent_id): tuple(position)
                for agent_id, position in dict(getattr(order_result, "final_positions", {}) or {}).items()
            }
        ]
    status_history = [
        {
            str(layer_id): dict(layer_status or {})
            for layer_id, layer_status in dict(snapshot).items()
        }
        for snapshot in list(getattr(order_result, "movement_status_history", []) or [])
    ]
    if not status_history:
        status_history = [{} for _ in movement_history]

    type_colors = _build_type_color_map([bottom_layer_id, top_layer_id])
    agent_metadata = {
        int(agent_id): dict(meta or {})
        for agent_id, meta in dict(getattr(order_result, "agent_metadata", {}) or {}).items()
    }
    agent_colors = {
        int(agent_id): str(type_colors.get(str(meta.get("type", "")), "#444444"))
        for agent_id, meta in agent_metadata.items()
    }

    bottom_ids = [
        int(agent_id)
        for agent_id, meta in agent_metadata.items()
        if str(meta.get("movement_layer") or "") == bottom_layer_id
    ]
    top_ids = [
        int(agent_id)
        for agent_id, meta in agent_metadata.items()
        if str(meta.get("movement_layer") or "") == top_layer_id
    ]
    node_details = _build_inter_layer_node_details_dataframe(
        getattr(order_result, "directed_graph"),
        agent_metadata,
        bottom_ids,
        top_ids,
    )
    edge_details = _build_inter_layer_edge_details_dataframe(
        getattr(order_result, "directed_graph"),
        agent_metadata,
    )
    directed_graph = getattr(order_result, "directed_graph")
    network_edge_pairs = sorted(directed_graph.edges())
    color_by_type = _agent_type_colors(agent_metadata)
    has_evaluation = bool(
        str(metadata.get("prompt_mode", "None") or "None") != "None"
        and getattr(order_result, "decisions", {})
    )
    dynamic_edge_timeline = _build_dynamic_edge_timeline(
        meetings=list(getattr(order_result, "encounters", []) or []),
        decisions=dict(getattr(order_result, "decisions", {}) or {}),
        movement_frame_count=len(movement_history),
        has_evaluation=has_evaluation,
        ordered_pairs=True,
        encounters_form_network=metadata.get("connection_mode") in {
            "encounter_directed", "encounter_bidirectional"
        },
    )

    return {
        "order_id": order_id,
        "label": _inter_layer_order_label(order_result),
        "bottom_layer_id": bottom_layer_id,
        "top_layer_id": top_layer_id,
        "metadata": metadata,
        "movement_history": movement_history,
        "status_history": status_history,
        "agent_metadata": agent_metadata,
        "agent_colors": agent_colors,
        "type_colors": type_colors,
        "bottom_ids": bottom_ids,
        "top_ids": top_ids,
        "node_details": node_details,
        "edge_details": edge_details,
        "directed_graph": directed_graph,
        "network_edge_pairs": network_edge_pairs,
        "dynamic_edge_timeline": dynamic_edge_timeline,
        "has_evaluation": has_evaluation,
        "color_by_type": color_by_type,
        "slider_key": f"network_inter_layer_replay_step__{order_id}",
        "max_step": max(0, len(dynamic_edge_timeline) - 1),
    }


def _effective_network_llm_concurrency(descriptor: dict[str, Any] | None) -> int:
    descriptor = dict(descriptor or {})
    if str(descriptor.get("provider", "")).strip().lower() != "openrouter":
        return 1
    try:
        configured = int(descriptor.get("concurrent_requests", 1))
    except (TypeError, ValueError):
        configured = 1
    return max(1, min(30, configured))


class NetworkSandboxLLMCallable:
    """Bound network LLM client with compatible sync and async entry points."""

    def __init__(
        self,
        *,
        provider_client: Any,
        provider_name: str,
        model_name: str,
        request_kwargs: dict[str, Any],
        concurrent_requests: int,
    ) -> None:
        self._provider_client = provider_client
        self.provider = str(provider_name)
        self.model = str(model_name)
        self.provider_name = self.provider
        self.model_name = self.model
        self.concurrent_requests = int(concurrent_requests)
        self._request_kwargs = dict(request_kwargs)

    def _raise_contextual_error(self, exc: Exception) -> RuntimeError:
        return RuntimeError(
            f"LLM call failed for provider '{self.provider}' "
            f"model '{self.model}': {exc}"
        )

    @staticmethod
    def _is_boundary_failure(exc: Exception) -> bool:
        # Final-answer boundary failures are content failures; the wrapper must
        # not reclassify them as contextual provider errors.
        return getattr(exc, "category", None) == "final_answer_boundary"

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        try:
            return self._provider_client.generate(
                str(user_prompt),
                system_message=str(system_prompt or ""),
                request_kwargs=dict(self._request_kwargs),
            )
        except Exception as exc:
            if self._is_boundary_failure(exc):
                raise
            raise self._raise_contextual_error(exc) from exc

    async def async_call(self, system_prompt: str, user_prompt: str) -> str:
        try:
            async_generate = getattr(self._provider_client, "async_generate", None)
            if callable(async_generate):
                return await async_generate(
                    str(user_prompt),
                    system_message=str(system_prompt or ""),
                    request_kwargs=dict(self._request_kwargs),
                )
            return await asyncio.to_thread(self, system_prompt, user_prompt)
        except Exception as exc:
            if self._is_boundary_failure(exc):
                raise
            if isinstance(exc, RuntimeError) and str(exc).startswith("LLM call failed"):
                raise
            raise self._raise_contextual_error(exc) from exc


def build_network_sandbox_llm_callable(
    descriptor: dict[str, Any] | None = None,
) -> Any:
    llm_descriptor = descriptor or _locked_network_llm_descriptor()
    if not llm_descriptor:
        raise ValueError("No locked LLM configuration is available.")

    provider_name = str(llm_descriptor["provider"])
    model_name = str(llm_descriptor["model"])
    request_timeout = int(llm_descriptor.get("timeout", 120))
    request_kwargs = dict(llm_descriptor.get("request_kwargs", {}) or {})

    llm_router = LLM_ROUTER.LLMrouter(
        config_dir=CONFIG_DIR,
        request_timeout=request_timeout,
    )
    provider_client = llm_router.bind_provider(provider_name, model_name)

    return NetworkSandboxLLMCallable(
        provider_client=provider_client,
        provider_name=provider_name,
        model_name=model_name,
        request_kwargs=request_kwargs,
        concurrent_requests=_effective_network_llm_concurrency(llm_descriptor),
    )


def _run_network_engine_from_locked_state(
    progress_callback: Callable[[int, int, str], None] | None = None,
    movement_progress_callback: Callable[[dict[str, Any]], None] | None = None,
    sequence_progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    validation = st.session_state.get("network_csv_validation")
    movement_config = dict(st.session_state.get("network_movement_config", {}))
    inter_layer_config = dict(st.session_state.get("network_inter_layer_orders_config", {}))
    if validation is None or not validation.get("valid"):
        raise ValueError("Locked agent data is required before running the engine.")
    if not movement_config:
        raise ValueError("Locked movement configuration is required before running the engine.")

    phase_total = 4
    phase_index = 0

    def _start_phase(label: str) -> None:
        nonlocal phase_index
        phase_index += 1
        st.session_state.network_run_status = "running"
        if progress_callback is not None:
            progress_callback(phase_index, phase_total, label)

    dataframe = validation["dataframe"]
    sandbox = NETWORK_SANDBOX.NetworkSandbox(verbose=False)
    _start_phase("Load agent population")
    summary = sandbox.load_agents_dataframe(dataframe)
    participating_types = _ordered_participating_types(dataframe)

    _start_phase("Apply network settings")
    contract_assignments = {
        str(agent_type): _normalize_connection_contract_payload(payload)
        for agent_type, payload in dict(
            st.session_state.get("network_contract_assignments", {}) or {}
        ).items()
    }
    missing_assignments = [
        agent_type
        for agent_type in participating_types
        if agent_type not in contract_assignments
    ]
    if missing_assignments:
        raise ValueError(
            "Missing locked connection contract assignments for: "
            + ", ".join(missing_assignments)
        )
    logic_assignments = _build_isolated_logic_assignments(movement_config)
    inter_layer_specs = [
        _build_inter_layer_order_spec(dict(order_payload), movement_config)
        for order_payload in list(inter_layer_config.get("orders", []) or [])
    ]
    register_contract_assignments(sandbox, contract_assignments)

    llm_callable = None
    llm_required = bool(
        _contract_assignments_require_llm(contract_assignments)
        or _inter_layer_orders_require_llm(
            list(inter_layer_config.get("orders", []) or [])
        )
    )
    if llm_required:
        llm_descriptor = _locked_network_llm_descriptor()
        if not llm_descriptor:
            raise ValueError(
                "A locked LLM configuration is required by one or more connection contracts."
            )
        llm_callable = build_network_sandbox_llm_callable(
            llm_descriptor
        )

    _start_phase(
        "Isolated and between-type execution"
        if inter_layer_specs
        else "Isolated layer execution"
    )
    if inter_layer_specs:
        result = sandbox.run_execution_plan(
            participating_types=participating_types,
            inter_layer_specs=inter_layer_specs,
            grid_size=int(movement_config["grid_size"]),
            llm_callable=llm_callable,
            batch_size=20,
            max_steps=int(movement_config["max_steps"]),
            seed=movement_config.get("seed"),
            subgrid_size=int(movement_config["subgrid_size"]),
            movement_assignments=dict(movement_config["movement_assignments"]),
            logic_assignments=logic_assignments,
            movement_progress_callback=movement_progress_callback,
            sequence_progress_callback=sequence_progress_callback,
        )
    else:
        result = sandbox.run_layer_sequence(
            participating_types=participating_types,
            grid_size=int(movement_config["grid_size"]),
            llm_callable=llm_callable,
            batch_size=20,
            max_steps=int(movement_config["max_steps"]),
            seed=movement_config.get("seed"),
            subgrid_size=int(movement_config["subgrid_size"]),
            movement_assignments=dict(movement_config["movement_assignments"]),
            logic_assignments=logic_assignments,
            movement_progress_callback=movement_progress_callback,
            sequence_progress_callback=sequence_progress_callback,
        )

    _start_phase("Build result package")
    metadata = dict(result.metadata)
    isolated_contract_names = [
        contract_assignments[agent_type]["name"]
        for agent_type in participating_types
    ]
    distinct_contract_names = list(dict.fromkeys(isolated_contract_names))
    metadata["prompt_mode"] = (
        "None"
        if distinct_contract_names
        and all(
            name in {"no_llm", "no_network"} for name in distinct_contract_names
        )
        else distinct_contract_names[0]
        if len(distinct_contract_names) == 1
        else "mixed"
    )
    metadata["contract_assignments"] = copy.deepcopy(contract_assignments)
    metadata["inter_layer_contract_assignments"] = {
        str(spec.order_id): {
            "name": str(spec.connection_contract.name),
            "include_profiles": bool(spec.connection_contract.include_profiles),
            "editable_content": str(spec.connection_contract.editable_content or ""),
        }
        for spec in inter_layer_specs
        if spec.connection_contract is not None
    }
    metadata["inter_layer_order_prompt_modes"] = {
        str(spec.order_id): (
            "None"
            if spec.connection_contract is not None
            and spec.connection_contract.name in {"no_llm", "no_network"}
            else str(spec.connection_contract.name)
            if spec.connection_contract is not None
            else "None"
        )
        for spec in inter_layer_specs
    }
    metadata["inter_layer_prompt_modes"] = [
        (
            "None"
            if spec.connection_contract is not None
            and spec.connection_contract.name in {"no_llm", "no_network"}
            else str(spec.connection_contract.name)
            if spec.connection_contract is not None
            else "None"
        )
        for spec in inter_layer_specs
    ]
    metadata["agent_type_summary"] = summary
    return {
        "result": result,
        "metadata": metadata,
    }


def _format_movement_status_caption(
    layer_id: str,
    status: dict[str, Any],
    *,
    include_layer: bool,
) -> str:
    module_id = str(status.get("module_id") or "")
    module_label = _movement_status_module_label(
        module_id,
        status.get("display_name"),
    )
    layer_display = _layer_label(
        str(status.get("layer_id") or layer_id),
        {"agent_type": status.get("agent_type")},
    )
    details: list[str] = []
    if "phase" in status:
        details.append(f"phase={status['phase']}")
    if "center_density" in status:
        details.append(f"density={float(status['center_density']):.2f}")
    if status.get("trigger_step") is not None:
        details.append(f"trigger_step={status['trigger_step']}")
    if "inbound_count" in status:
        details.append(f"inbound={int(status['inbound_count'])}")
    if "outbound_count" in status:
        details.append(f"outbound={int(status['outbound_count'])}")
    if "avg_center_dwell" in status:
        details.append(f"avg_dwell={float(status['avg_center_dwell']):.2f}")
    if "avg_return_probability" in status:
        details.append(f"avg_return_p={float(status['avg_return_probability']):.2f}")

    caption_parts = [f"{layer_display}: {module_label}" if include_layer else module_label]
    if details:
        caption_parts.append(" | ".join(details))
    return " | ".join(part for part in caption_parts if part)


def _render_movement_status_snapshot(
    status_snapshot: dict[str, dict[str, Any]],
    *,
    compact: bool = False,
) -> None:
    if not status_snapshot:
        return

    if compact:
        for layer_id in sorted(status_snapshot):
            status = dict(status_snapshot[layer_id])
            st.caption(
                _format_movement_status_caption(
                    layer_id,
                    status,
                    include_layer=False,
                )
            )
        return

    with st.container(border=True):
        st.caption("Movement status")
        for layer_id in sorted(status_snapshot):
            status = dict(status_snapshot[layer_id])
            st.caption(
                _format_movement_status_caption(
                    layer_id,
                    status,
                    include_layer=True,
                )
            )


def _review_item_step_key(item_id: str) -> str:
    return f"{NETWORK_REPLAY_STEP_KEY_PREFIX}{str(item_id)}"


def _review_item_selected_step_key(item_id: str) -> str:
    return f"{NETWORK_REPLAY_SELECTED_STEP_KEY_PREFIX}{str(item_id)}"


def _review_item_running_key(item_id: str) -> str:
    return f"network_replay_running__{str(item_id)}"


def _review_item_wait_key(item_id: str) -> str:
    return f"network_replay_wait_for_tick__{str(item_id)}"


def _normalize_review_item_step(step_value: Any, max_step: int) -> int:
    normalized_max_step = max(0, int(max_step))
    normalized_step = int(step_value or 0)
    return max(0, min(normalized_max_step, normalized_step))


def _get_review_item_step(item_id: str, max_step: int) -> int:
    selected_step_key = _review_item_selected_step_key(item_id)
    clamped_value = _normalize_review_item_step(
        st.session_state.get(selected_step_key, 0),
        max_step,
    )
    st.session_state[selected_step_key] = clamped_value
    return clamped_value


def _set_review_item_step(item_id: str, step_value: Any, max_step: int) -> int:
    selected_step_key = _review_item_selected_step_key(item_id)
    clamped_value = _normalize_review_item_step(step_value, max_step)
    st.session_state[selected_step_key] = clamped_value
    return clamped_value


def _sync_review_item_widget_state(item_id: str, max_step: int) -> int:
    clamped_value = _get_review_item_step(item_id, max_step)
    st.session_state[_review_item_step_key(item_id)] = clamped_value
    return clamped_value


def _handle_review_item_slider_change(item_id: str, max_step: int) -> None:
    previous_step = _get_review_item_step(item_id, max_step)
    current_step = _set_review_item_step(
        item_id,
        st.session_state.get(_review_item_step_key(item_id), previous_step),
        max_step,
    )
    if current_step != previous_step and _is_review_item_running(item_id):
        _set_review_item_running(item_id, False)


def _is_review_item_running(item_id: str) -> bool:
    return bool(st.session_state.get(_review_item_running_key(item_id), False))


def _set_review_item_running(item_id: str, is_running: bool) -> None:
    st.session_state[_review_item_running_key(item_id)] = bool(is_running)
    if not is_running:
        st.session_state[_review_item_wait_key(item_id)] = False


def _toggle_review_item_stream(item_id: str, max_step: int) -> None:
    if _is_review_item_running(item_id):
        _set_review_item_running(item_id, False)
        return

    current_step = _get_review_item_step(item_id, int(max_step))
    if current_step >= int(max_step):
        _set_review_item_step(item_id, 0, int(max_step))
    _set_review_item_running(item_id, True)
    st.session_state[_review_item_wait_key(item_id)] = True


def _advance_review_item_stream(item_id: str, max_step: int) -> None:
    current_step = _get_review_item_step(item_id, int(max_step))
    if current_step < int(max_step):
        next_step = current_step + 1
        _set_review_item_step(item_id, next_step, int(max_step))
        if next_step >= int(max_step):
            _set_review_item_running(item_id, False)
        return
    _set_review_item_step(item_id, int(max_step), int(max_step))
    _set_review_item_running(item_id, False)


def _any_review_item_running(item_ids: list[str]) -> bool:
    return any(_is_review_item_running(str(item_id)) for item_id in item_ids)


def _advance_active_review_items(
    item_ids: list[str],
    max_steps_by_item: dict[str, int],
) -> bool:
    scheduling_changed = False
    for item_id in item_ids:
        normalized_item_id = str(item_id)
        if not _is_review_item_running(normalized_item_id):
            continue
        wait_key = _review_item_wait_key(normalized_item_id)
        if bool(st.session_state.get(wait_key, False)):
            st.session_state[wait_key] = False
            continue
        was_running = _is_review_item_running(normalized_item_id)
        _advance_review_item_stream(
            normalized_item_id,
            int(max_steps_by_item.get(normalized_item_id, 0) or 0),
        )
        if was_running and not _is_review_item_running(normalized_item_id):
            scheduling_changed = True
    return scheduling_changed


def _build_layer_replay_frames(
    layer_result: Any,
) -> tuple[list[dict[int, tuple[int, int]]], list[dict[str, Any]]]:
    movement_history = [
        {
            int(agent_id): tuple(position)
            for agent_id, position in dict(snapshot).items()
        }
        for snapshot in list(getattr(layer_result, "movement_history", []) or [])
    ]
    if not movement_history:
        movement_history = [
            {
                int(agent_id): tuple(position)
                for agent_id, position in dict(getattr(layer_result, "final_positions", {}) or {}).items()
            }
        ]

    status_history = [
        dict(snapshot or {})
        for snapshot in list(getattr(layer_result, "movement_status_history", []) or [])
    ]
    if not status_history:
        status_history = [{} for _ in movement_history]
    elif len(status_history) < len(movement_history):
        final_status = dict(status_history[-1] or {})
        status_history.extend(
            dict(final_status) for _ in range(len(movement_history) - len(status_history))
        )
    elif len(status_history) > len(movement_history):
        status_history = status_history[: len(movement_history)]

    return movement_history, status_history


def _build_isolated_review_item(
    *,
    layer_result: Any,
    sequence_index: int,
    summary_entry: dict[str, Any],
    movement_config: dict[str, Any],
    merged_color_by_type: dict[str, str],
    overlay_type_colors: dict[str, str],
) -> dict[str, Any]:
    layer_id = str(layer_result.layer_id)
    layer_frames, layer_status_frames = _build_layer_replay_frames(layer_result)
    anchor_positions = dict(layer_frames[0] if layer_frames else {})
    agent_metadata = {
        int(agent_id): dict(meta or {})
        for agent_id, meta in dict(getattr(layer_result, "agent_metadata", {}) or {}).items()
    }
    layer_agent_ids = sorted(agent_metadata.keys())
    layer_graph = layer_result.directed_graph.copy()
    agent_count = len(layer_agent_ids)
    accepted_edge_count = int(layer_graph.number_of_edges())
    total_decisions = int(summary_entry.get("total_decisions", 0) or 0)
    acceptance_rate = float(summary_entry.get("acceptance_rate", 0.0) or 0.0)
    connection_mode = str(summary_entry.get("connection_mode", "") or "")
    is_no_network = connection_mode == "none"
    is_no_llm = connection_mode in {"encounter_bidirectional", "none"}
    contract_name = str(summary_entry.get("contract_name", "legacy") or "legacy")
    task_design = CONNECTION_CONTRACT_LABELS.get(contract_name, contract_name)
    detail_lines = [
        f"Type: {str(summary_entry.get('agent_type') or layer_id)}",
        f"Connection rule: {task_design}",
        f"Unique encounters: {int(summary_entry.get('met_pair_count', 0) or 0)}",
        f"Connections: {accepted_edge_count}",
    ]
    if not is_no_llm:
        detail_lines.extend(
            [
                f"Decisions: {total_decisions}",
                f"Acceptance rate: {acceptance_rate * 100:.1f}%",
            ]
        )
    technical_detail_lines = [
        (
            "Movement: "
            f"{_movement_module_label(str(summary_entry.get('module_id', '') or ''))}"
            if str(summary_entry.get("module_id", "") or "")
            else "Movement: not recorded"
        ),
        f"Steps: {int(summary_entry.get('steps_taken', getattr(layer_result, 'steps_taken', 0)) or 0)}",
    ]
    if summary_entry.get("meeting_density") is not None:
        technical_detail_lines.append(
            f"Encounter density: {float(summary_entry.get('meeting_density', 0.0) or 0.0):.4f}"
        )
    diagnostics = _result_diagnostic_counts(summary_entry)

    overlays = _build_layer_preview_overlays(
        layer_id=layer_id,
        layer_summary_entry=summary_entry,
        movement_assignments=dict(movement_config.get("movement_assignments", {})),
        agent_ids=layer_agent_ids,
        anchor_positions=anchor_positions,
        grid_size=int(movement_config["grid_size"]),
        subgrid_size=int(movement_config["subgrid_size"]),
        type_colors=overlay_type_colors,
    )
    network_edge_pairs = _build_network_edge_pairs(layer_graph)
    has_evaluation = bool(
        not is_no_llm and getattr(layer_result, "decisions", {})
    )
    dynamic_edge_timeline = _build_dynamic_edge_timeline(
        meetings=list(getattr(layer_result, "meetings", []) or []),
        decisions=dict(getattr(layer_result, "decisions", {}) or {}),
        movement_frame_count=len(layer_frames),
        has_evaluation=has_evaluation,
        encounters_form_network=(
            str(summary_entry.get("connection_mode", "") or "")
            == "encounter_bidirectional"
        ),
    )

    return {
        "item_id": f"review_item__isolated__{layer_id}",
        "kind": "isolated",
        "kind_label": "within-type",
        "sequence_index": int(sequence_index),
        "title": _layer_label(layer_id, summary_entry),
        "subtitle": f"{agent_count} agents",
        "metric_chips": [
            f"{int(summary_entry.get('steps_taken', getattr(layer_result, 'steps_taken', 0)) or 0)} steps",
            f"{accepted_edge_count} connections",
            "No network"
            if is_no_network
            else "No LLM"
            if is_no_llm
            else f"{acceptance_rate * 100:.1f}% acceptance",
        ],
        "layer_id": layer_id,
        "movement_history": layer_frames,
        "status_history": layer_status_frames,
        "max_step": max(0, len(dynamic_edge_timeline) - 1),
        "agent_colors": {},
        "overlays": overlays,
        "network_edge_pairs": network_edge_pairs,
        "dynamic_edge_timeline": dynamic_edge_timeline,
        "has_evaluation": has_evaluation,
        "detail_lines": detail_lines,
        "technical_detail_lines": technical_detail_lines,
        "uses_llm": not is_no_llm,
        "connection_badge": (
            "No connections"
            if is_no_network
            else "Connections in both directions"
            if is_no_llm
            else "Directed decisions"
        ),
        "diagnostics": diagnostics,
        "technical_metrics": {
            "Unique encounters": int(summary_entry.get("met_pair_count", 0) or 0),
            "Encounter density": float(summary_entry.get("meeting_density", 0.0) or 0.0),
            **(
                {
                    "Retries": diagnostics["retries"],
                    "Repaired": diagnostics["repaired"],
                    "Exhausted jobs": diagnostics["exhausted"],
                }
                if not is_no_llm
                else {}
            ),
        },
        "node_details": _build_layer_node_details_dataframe(
            layer_graph,
            agent_metadata,
            layer_agent_ids,
        ),
        "interaction_log_details": _build_llm_interaction_log_dataframe(
            list(getattr(layer_result, "interaction_logs", []) or [])
        ),
        "edge_details": pd.DataFrame(),
        "graph_kind": "isolated",
        "graph_empty_message": (
            "No connections were created because this layer uses the no-network rule."
            if is_no_network and accepted_edge_count == 0
            else "No connections were created because no unique encounters occurred."
            if is_no_llm and accepted_edge_count == 0
            else "No connections were accepted for this network."
            if accepted_edge_count == 0
            else ""
        ),
        "directed_graph": layer_graph,
        "graph_agent_metadata": agent_metadata,
        "graph_color_by_type": dict(merged_color_by_type),
    }


def _build_cross_layer_review_item(
    *,
    order_result: Any,
    sequence_index: int,
) -> dict[str, Any]:
    order_view = _inter_layer_order_view_model(order_result)
    metadata = dict(order_view["metadata"])
    accepted_edge_count = int(order_view["directed_graph"].number_of_edges())
    order_connection_mode = str(metadata.get("connection_mode", "") or "")
    is_no_network = order_connection_mode == "none"
    # Saved runs from before directional No LLM still contain reciprocal links.
    legacy_reciprocal = order_connection_mode == "encounter_bidirectional"
    is_no_llm = is_no_network or legacy_reciprocal or order_connection_mode == "encounter_directed"
    labels = CONNECTION_CONTRACT_LABELS if legacy_reciprocal else BETWEEN_TYPE_CONTRACT_LABELS
    contract_name = str(metadata.get("contract_name") or "no_llm")
    detail_lines = [
        f"Connection rule: {labels.get(contract_name, contract_name)}",
        f"Unique encounters: {int(metadata.get('met_pair_count', 0) or 0)}",
        f"Connections: {accepted_edge_count}",
    ]
    technical_detail_lines = [
        f"Source agents: {int(metadata.get('bottom_agent_count', 0) or 0)}",
        f"Target agents: {int(metadata.get('top_agent_count', 0) or 0)}",
        f"Steps: {int(metadata.get('steps_taken', 0) or 0)}",
        (
            "Movement: "
            f"{_movement_module_label(str(metadata.get('bottom_module_id', '') or ''))} / "
            f"{_movement_module_label(str(metadata.get('top_module_id', '') or ''))}"
        ),
        f"Possible encounters: {int(metadata.get('reachable_pair_capacity', 0) or 0)}",
        f"Density basis: {str(metadata.get('density_basis', '')) or 'not recorded'}",
    ]
    diagnostics = _result_diagnostic_counts(metadata)

    prompt_mode = str(metadata.get("prompt_mode", "None") or "None")
    if is_no_network:
        graph_empty_message = (
            "No connections were created because this between-type rule is set to no network."
            if accepted_edge_count == 0
            else ""
        )
    elif prompt_mode == "None":
        graph_empty_message = (
            "No connections were created because no source/target encounters occurred."
            if accepted_edge_count == 0
            else ""
        )
    elif accepted_edge_count == 0:
        graph_empty_message = "No source-to-target connections were accepted."
    else:
        graph_empty_message = ""

    return {
        "item_id": f"review_item__cross__{order_view['order_id'] or sequence_index}",
        "kind": "cross_layer",
        "kind_label": "between-type",
        "sequence_index": int(sequence_index),
        "title": f"{order_view['bottom_layer_id']} → {order_view['top_layer_id']}",
        "subtitle": f"{int(metadata.get('met_pair_count', 0) or 0)} encounters",
        "metric_chips": [
            f"{int(metadata.get('steps_taken', 0) or 0)} steps",
            f"{accepted_edge_count} connections",
            f"{float(metadata.get('meeting_density', 0.0) or 0.0):.4f} density",
        ],
        "layer_id": "",
        "movement_history": list(order_view["movement_history"]),
        "status_history": list(order_view["status_history"]),
        "max_step": int(order_view["max_step"]),
        "agent_colors": dict(order_view["agent_colors"]),
        "overlays": [],
        "network_edge_pairs": list(order_view["network_edge_pairs"]),
        "dynamic_edge_timeline": list(order_view["dynamic_edge_timeline"]),
        "has_evaluation": bool(order_view["has_evaluation"]),
        "detail_lines": detail_lines,
        "technical_detail_lines": technical_detail_lines,
        "uses_llm": not is_no_llm,
        "connection_badge": (
            "No connections"
            if is_no_network
            else "Connections in both directions"
            if legacy_reciprocal
            else "Source → target"
        ),
        "diagnostics": diagnostics,
        "technical_metrics": {
            "Unique encounters": int(metadata.get("met_pair_count", 0) or 0),
            "Encounter density": float(metadata.get("meeting_density", 0.0) or 0.0),
            **(
                {
                    "Retries": diagnostics["retries"],
                    "Repaired": diagnostics["repaired"],
                    "Exhausted jobs": diagnostics["exhausted"],
                }
                if not is_no_llm
                else {}
            ),
        },
        "node_details": order_view["node_details"],
        "interaction_log_details": _build_llm_interaction_log_dataframe(
            list(getattr(order_result, "interaction_logs", []) or [])
        ),
        "edge_details": order_view["edge_details"],
        "graph_kind": "cross_layer",
        "graph_empty_message": graph_empty_message,
        "directed_graph": order_view["directed_graph"],
        "graph_agent_metadata": dict(order_view["agent_metadata"]),
        "graph_color_by_type": dict(order_view["color_by_type"]),
        "bottom_ids": list(order_view["bottom_ids"]),
        "top_ids": list(order_view["top_ids"]),
    }


def _build_review_results_items(
    result: Any,
    movement_config: dict[str, Any],
) -> list[dict[str, Any]]:
    layer_summary = _result_layer_summary(result)
    merged_agent_metadata = _merged_agent_metadata(result)
    merged_color_by_type = _agent_type_colors(merged_agent_metadata)
    overlay_type_colors = _build_type_color_map(
        [
            str(dict(getattr(layer_result, "metadata", {}) or {}).get("agent_type", layer_result.layer_id))
            for layer_result in _ordered_isolated_layer_results(result)
        ]
    )
    review_items: list[dict[str, Any]] = []
    sequence_index = 1

    for layer_result in _ordered_isolated_layer_results(result):
        layer_id = str(layer_result.layer_id)
        summary_entry = dict(layer_summary.get(layer_id, {}) or {"agent_type": layer_id})
        review_items.append(
            _build_isolated_review_item(
                layer_result=layer_result,
                sequence_index=sequence_index,
                summary_entry=summary_entry,
                movement_config=movement_config,
                merged_color_by_type=merged_color_by_type,
                overlay_type_colors=overlay_type_colors,
            )
        )
        sequence_index += 1

    for order_result in _ordered_inter_layer_results(result):
        review_items.append(
            _build_cross_layer_review_item(
                order_result=order_result,
                sequence_index=sequence_index,
            )
        )
        sequence_index += 1

    return review_items


def _ensure_active_review_item_id(review_items: list[dict[str, Any]]) -> str:
    if not review_items:
        st.session_state.pop(NETWORK_REVIEW_ACTIVE_ITEM_KEY, None)
        return ""

    item_ids = [str(item["item_id"]) for item in review_items]
    active_item_id = str(
        st.session_state.get(NETWORK_REVIEW_ACTIVE_ITEM_KEY, item_ids[0]) or item_ids[0]
    )
    if active_item_id not in item_ids:
        active_item_id = item_ids[0]
        st.session_state[NETWORK_REVIEW_ACTIVE_ITEM_KEY] = active_item_id
    return active_item_id


def _activate_review_item(item_id: str, review_items: list[dict[str, Any]]) -> None:
    st.session_state[NETWORK_REVIEW_ACTIVE_ITEM_KEY] = str(item_id)
    for review_item in review_items:
        normalized_item_id = str(review_item["item_id"])
        if normalized_item_id == str(item_id):
            continue
        _set_review_item_running(normalized_item_id, False)


def _review_item_status_snapshot(item: dict[str, Any], selected_step: int) -> dict[str, dict[str, Any]]:
    if selected_step >= len(item["status_history"]):
        return {}

    if item["kind"] == "isolated":
        layer_status = dict(item["status_history"][selected_step] or {})
        if not layer_status:
            return {}
        return {str(item["layer_id"]): layer_status}

    return {
        str(layer_id): dict(layer_status or {})
        for layer_id, layer_status in dict(item["status_history"][selected_step] or {}).items()
    }


def _build_review_item_graph_figure(item: dict[str, Any]) -> Any:
    if item["graph_kind"] == "cross_layer":
        return _build_inter_layer_network_plotly_figure(
            directed_graph=item["directed_graph"],
            agent_metadata=dict(item["graph_agent_metadata"]),
            bottom_ids=list(item["bottom_ids"]),
            top_ids=list(item["top_ids"]),
            color_by_type=dict(item["graph_color_by_type"]),
        )
    return _build_layer_network_plotly_figure(
        directed_graph=item["directed_graph"],
        agent_metadata=dict(item["graph_agent_metadata"]),
        color_by_type=dict(item["graph_color_by_type"]),
    )



def _render_review_item_card(
    review_item: dict[str, Any],
    active_item_id: str,
    review_items: list[dict[str, Any]],
) -> None:
    is_active = str(review_item["item_id"]) == str(active_item_id)
    with st.container(border=True):
        summary_col, action_col = st.columns([6, 1])
        with summary_col:
            st.markdown(
                f"**{int(review_item['sequence_index'])}. {str(review_item['title'])}**"
            )
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(str(review_item["kind_label"]), color="gray")
                st.badge(str(review_item.get("connection_badge", "Connections")), color="blue")
                for part in list(review_item.get("metric_chips", [])):
                    st.badge(str(part), color="gray")
                diagnostics = dict(review_item.get("diagnostics", {}) or {})
                if int(diagnostics.get("exhausted", 0) or 0) > 0:
                    st.badge("Diagnostics", icon=":material/error:", color="red")
                elif int(diagnostics.get("retries", 0) or 0) > 0:
                    st.badge("Diagnostics", icon=":material/replay:", color="orange")
        with action_col:
            button_label = "Viewing" if is_active else "View"
            if is_active:
                st.button(
                    button_label,
                    key=f"network_review_activate_btn__{review_item['item_id']}",
                    disabled=True,
                    width="stretch",
                )
            else:
                if st.button(
                    button_label,
                    key=f"network_review_activate_btn__{review_item['item_id']}",
                    width="stretch",
                ):
                    _activate_review_item(str(review_item["item_id"]), review_items)
                    st.rerun()


def _render_review_item_index(
    review_items: list[dict[str, Any]],
    active_item_id: str,
) -> None:
    isolated_items = [item for item in review_items if item["kind"] == "isolated"]
    between_layer_items = [item for item in review_items if item["kind"] == "cross_layer"]

    if isolated_items:
        st.markdown("#### Within-type networks")
        for review_item in isolated_items:
            _render_review_item_card(review_item, active_item_id, review_items)

    if between_layer_items:
        st.divider()
        st.markdown("#### Between-type connections")
        for review_item in between_layer_items:
            _render_review_item_card(review_item, active_item_id, review_items)


def _render_review_item_replay_panel(
    item: dict[str, Any],
    movement_config: dict[str, Any],
) -> tuple[int, dict[str, dict[str, Any]]]:
    item_id = str(item["item_id"])
    max_step = int(item["max_step"])
    slider_key = _review_item_step_key(item_id)
    _sync_review_item_widget_state(item_id, max_step)

    dynamic_timeline = item.get("dynamic_edge_timeline")
    movement_history = item["movement_history"]
    movement_frame_count = len(movement_history)
    has_evaluation = bool(item.get("has_evaluation", False))

    with st.container(border=True):
        control_col, slider_col = st.columns([1, 5])
        with control_col:
            button_label = "Pause" if _is_review_item_running(item_id) else "Play"
            if st.button(
                button_label,
                key=f"network_review_toggle_btn__{item_id}",
                width="stretch",
            ):
                _toggle_review_item_stream(item_id, max_step)
                st.rerun()
        with slider_col:
            st.slider(
                "Simulation step",
                min_value=0,
                max_value=max_step,
                key=slider_key,
                on_change=_handle_review_item_slider_change,
                args=(item_id, max_step),
                label_visibility="collapsed",
            )
        selected_step = _get_review_item_step(item_id, max_step)

        if selected_step < movement_frame_count:
            phase_caption = (
                "Movement · initial layout" if selected_step == 0
                else f"Movement · step {selected_step}"
            )
        elif has_evaluation and selected_step == movement_frame_count:
            phase_caption = "LLM evaluation"
        else:
            phase_caption = "Final network"
        st.caption(phase_caption)

        position_idx = min(selected_step, movement_frame_count - 1)

        styled_edges = None
        if dynamic_timeline and selected_step < len(dynamic_timeline):
            styled_edges = dynamic_timeline[selected_step]

        figure = _render_network_layer_figure(
            dict(movement_history[position_idx]),
            grid_size=int(movement_config["grid_size"]),
            subgrid_size=int(movement_config["subgrid_size"]),
            overlays=list(item.get("overlays", [])),
            network_edge_pairs=(
                list(item.get("network_edge_pairs", []))
                if styled_edges is None else []
            ),
            styled_edge_list=styled_edges,
            agent_colors=dict(item.get("agent_colors", {})),
            figure_size=(4.2, 4.2),
            show_agent_labels=False,
            marker_size=NETWORK_REPLAY_COMPACT_MARKER_SIZE,
            label_font_size=NETWORK_REPLAY_COMPACT_LABEL_FONT_SIZE,
            tight_pad=0.2,
        )
        st.pyplot(figure)
        plt.close(figure)

    return selected_step, _review_item_status_snapshot(item, selected_step)


def _render_review_item_graph_panel(item: dict[str, Any]) -> None:
    with st.container(border=True):
        if item.get("graph_empty_message"):
            st.caption(str(item["graph_empty_message"]))
        try:
            graph_figure = _build_review_item_graph_figure(item)
        except Exception as exc:
            st.error(f"Unable to render graph: {exc}")
        else:
            st.plotly_chart(graph_figure, width="stretch")


def _render_review_item_details_panel(
    item: dict[str, Any],
    status_snapshot: dict[str, dict[str, Any]],
) -> None:
    for detail_line in list(item.get("detail_lines", [])):
        st.caption(str(detail_line))


def _render_review_item_interaction_logs(item: dict[str, Any]) -> None:
    with st.expander("LLM diagnostics", expanded=False):
        diagnostics = dict(item.get("diagnostics", {}) or {})
        _render_compact_summary(
            [
                ("Attempts", diagnostics.get("attempts", 0)),
                ("Retries", diagnostics.get("retries", 0)),
                ("Repaired", diagnostics.get("repaired", 0)),
                ("Exhausted", diagnostics.get("exhausted", 0)),
            ]
        )
        interaction_log_details = item.get("interaction_log_details")
        if interaction_log_details is None or interaction_log_details.empty:
            st.caption("LLM log unavailable.")
            return
        st.dataframe(
            interaction_log_details,
            width="stretch",
            height=NETWORK_FINAL_NODE_TABLE_HEIGHT,
            hide_index=True,
            column_config={
                "attempt_count": st.column_config.NumberColumn(
                    "Attempts", help="Provider calls made for this logical prompt job."
                ),
                "retry_count": st.column_config.NumberColumn(
                    "Retries", help="Additional provider calls after the first attempt."
                ),
                "json_repaired": st.column_config.CheckboxColumn(
                    "Repaired", help="The response was normalized by the JSON repair module."
                ),
                "exhausted": st.column_config.CheckboxColumn(
                    "Exhausted", help="All attempts failed and the batch was rejected closed."
                ),
                "normalized_output_prompt": st.column_config.TextColumn(
                    "Normalized output", help="Canonical output accepted by the decision parser."
                ),
                "final_error": st.column_config.TextColumn(
                    "Final error", help="Sanitized final error for an exhausted job."
                ),
            },
        )


def _render_review_item_detail_panel(
    item: dict[str, Any],
    movement_config: dict[str, Any],
) -> None:
    with st.container(border=True):
        st.markdown(f"### {item['title']}")
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(str(item.get("connection_badge", "Connections")), color="blue")
            for part in list(item.get("metric_chips", [])):
                st.badge(str(part), color="gray")

        left_col, right_col = st.columns([1.05, 1.35])
        with left_col:
            selected_step, status_snapshot = _render_review_item_replay_panel(
                item,
                movement_config,
            )
        with right_col:
            _render_review_item_graph_panel(item)
            _render_review_item_details_panel(item, status_snapshot)
        with st.expander("Agent details", expanded=False):
            edge_details = item.get("edge_details")
            if isinstance(edge_details, pd.DataFrame) and not edge_details.empty:
                agents_tab, connections_tab = st.tabs(["Agents", "Connections"])
                with agents_tab:
                    st.dataframe(
                        item["node_details"], width="stretch",
                        height=NETWORK_FINAL_NODE_TABLE_HEIGHT, hide_index=True,
                    )
                with connections_tab:
                    st.dataframe(
                        edge_details, width="stretch",
                        height=NETWORK_FINAL_NODE_TABLE_HEIGHT, hide_index=True,
                    )
            else:
                st.dataframe(
                    item["node_details"], width="stretch",
                    height=NETWORK_FINAL_NODE_TABLE_HEIGHT, hide_index=True,
                )
        with st.expander("Technical metrics", expanded=False):
            technical_metrics = dict(item.get("technical_metrics", {}) or {})
            st.dataframe(
                pd.DataFrame([technical_metrics]),
                hide_index=True,
                width="stretch",
                column_config={
                    "Unique encounters": st.column_config.NumberColumn(
                        help="Distinct agent pairs that occupied the same encounter context."
                    ),
                    "Encounter density": st.column_config.NumberColumn(
                        help="Unique encounters divided by the reachable pair capacity.",
                        format="%.4f",
                    ),
                    "Retries": st.column_config.NumberColumn(
                        help="Additional LLM calls made after first attempts failed validation."
                    ),
                    "Repaired": st.column_config.NumberColumn(
                        help="Responses recovered by the JSON repair module."
                    ),
                    "Exhausted jobs": st.column_config.NumberColumn(
                        help="Logical jobs rejected after all retry attempts were used."
                    ),
                },
            )
            for detail_line in list(item.get("technical_detail_lines", [])):
                st.caption(str(detail_line))
            if status_snapshot:
                _render_movement_status_snapshot(status_snapshot, compact=True)
        if bool(item.get("uses_llm", False)):
            _render_review_item_interaction_logs(item)


def _network_export_unavailable_reason(
    validation: dict[str, Any] | None,
) -> str:
    if not validation:
        return "A valid agent population is required before export."
    if validation.get("normalized_export_ready"):
        return ""
    explicit_error = str(validation.get("normalized_export_error") or "").strip()
    if explicit_error:
        return explicit_error
    return (
        "Simulation Engine export requires a grounding manifest published by "
        "Profile Builder or Pathway Builder."
    )


def render_network_results_review() -> None:
    result = st.session_state.get("network_run_result")
    metadata = st.session_state.get("network_run_metadata")
    movement_config = dict(st.session_state.get("network_movement_config", {}))
    if result is None or metadata is None or not movement_config:
        return

    review_items = _build_review_results_items(result, movement_config)
    if not review_items:
        return

    project_publication = st.session_state.get(
        "network_project_publication"
    )
    validation = _refresh_network_csv_validation_context(
        st.session_state.get("network_csv_validation")
    )
    if validation is not None:
        st.session_state.network_csv_validation = validation
    export_ready = bool(validation and validation.get("normalized_export_ready"))
    export_reason = _network_export_unavailable_reason(validation)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Network results")
        st.badge("Build complete", icon=":material/check_circle:", color="green")
        if isinstance(project_publication, dict):
            st.badge(
                f"Project revision {project_publication.get('publication_revision')}",
                icon=":material/history:",
                color="gray",
            )
        st.badge(
            "Export ready" if export_ready else "Export unavailable",
            icon=":material/download:" if export_ready else ":material/block:",
            color="green" if export_ready else "orange",
        )
    if st.button(
        "Export to Simulation Engine",
        key="build_sim_engine_json_btn",
        width="stretch",
        disabled=not export_ready,
        help=(
            "Write the unified Simulation Engine population and directed-edge payload."
            if export_ready
            else export_reason
        ),
    ):
        try:
            saved_paths = _save_sim_engine_unified_payload()
        except Exception as exc:
            st.error(f"Could not export the network: {exc}")
        else:
            _queue_network_toast("Simulation Engine export saved", ":material/download:")
            st.rerun()

    item_ids = [str(review_item["item_id"]) for review_item in review_items]
    item_max_steps = {
        str(review_item["item_id"]): int(review_item.get("max_step", 0) or 0)
        for review_item in review_items
    }

    @st.fragment(
        run_every=(
            NETWORK_REPLAY_STREAM_INTERVAL_SECONDS
            if _any_review_item_running(item_ids)
            else None
        )
    )
    def _render_results_fragment() -> None:
        if _advance_active_review_items(item_ids, item_max_steps):
            st.rerun()

        active_item_id = _ensure_active_review_item_id(review_items)
        active_item = next(
            (
                review_item
                for review_item in review_items
                if str(review_item["item_id"]) == str(active_item_id)
            ),
            review_items[0],
        )

        _render_review_item_index(review_items, active_item_id)
        _render_review_item_detail_panel(active_item, movement_config)

    _render_results_fragment()

def _network_run_preflight_summary() -> dict[str, Any]:
    inter_layer_config = dict(st.session_state.get("network_inter_layer_orders_config", {}) or {})
    order_payloads = list(inter_layer_config.get("orders", []) or [])
    contract_assignments = {
        str(agent_type): _normalize_connection_contract_payload(payload)
        for agent_type, payload in dict(
            st.session_state.get("network_contract_assignments", {}) or {}
        ).items()
    }
    contract_names = [payload["name"] for payload in contract_assignments.values()]
    distinct_names = list(dict.fromkeys(contract_names))
    prompt_mode = (
        distinct_names[0]
        if len(distinct_names) == 1
        else "mixed"
        if distinct_names
        else "unconfigured"
    )
    llm_required = bool(
        _contract_assignments_require_llm(contract_assignments)
        or _inter_layer_orders_require_llm(order_payloads)
    )
    llm_config = dict(_locked_network_llm_descriptor() or {})
    provider_id = str(
        llm_config.get("provider", "")
        or st.session_state.get(LLM_CONFIG_PANEL.LOCKED_PROVIDER_KEY)
        or ""
    )
    model_name = str(llm_config.get("model", "") or "")
    llm_required_by = [
        str(agent_type)
        for agent_type, payload in contract_assignments.items()
        if _connection_contract_requires_llm(payload)
    ]
    llm_required_by.extend(
        f"{str(order.get('bottom_layer_id', ''))} → {str(order.get('top_layer_id', ''))}"
        for order in order_payloads
        if _connection_contract_requires_llm(dict(order or {}))
    )
    return {
        "prompt_mode": prompt_mode,
        "order_count": len(order_payloads),
        "llm_required": llm_required,
        "provider_id": provider_id,
        "provider_label": (
            PROVIDER_DISPLAY_NAME_BY_ID.get(provider_id, provider_id or "Not configured")
            if llm_required
            else "Not used"
        ),
        "model_name": model_name or ("Not configured" if llm_required else "Not used"),
        "concurrent_requests": (
            _effective_network_llm_concurrency(llm_config) if llm_required else 0
        ),
        "llm_config_ready": bool(llm_config) if llm_required else True,
        "llm_request_count": None if llm_required else 0,
        "llm_request_count_label": (
            "calculated after movement" if llm_required else "0"
        ),
        "execution_path": "isolated + inter-layer" if order_payloads else "isolated-only",
        "llm_required_by": llm_required_by,
    }


def _render_network_run_preflight_summary() -> None:
    summary = _network_run_preflight_summary()
    with st.container(border=True):
        prompt_mode = str(summary["prompt_mode"])
        rows: list[tuple[str, Any]] = [
            ("Within-type rules", PROMPT_MODE_LABELS.get(prompt_mode, prompt_mode)),
            ("Between-type", int(summary["order_count"])),
            ("Uses LLM", "Yes" if summary["llm_required"] else "No"),
        ]
        if summary["llm_required"]:
            rows.extend(
                [
                    ("Model", f"{summary['provider_label']} / {summary['model_name']}"),
                    ("Concurrency", int(summary["concurrent_requests"])),
                ]
            )
        _render_compact_summary(rows)


def _restore_network_request_configuration(request: dict[str, Any]) -> None:
    design = dict(request.get("design") or {})
    manifest = normalize_agent_grounding_manifest(request.get("source_manifest"))
    validation = eval_uploaded_grounding_manifest(
        _ProjectGroundingUpload(
            (json.dumps(manifest, ensure_ascii=False, allow_nan=False) + "\n").encode(
                "utf-8"
            ),
            "agent_grounding_manifest.json",
        )
    )
    if not validation.get("valid"):
        raise ValueError("The worker input contains an invalid grounding manifest")
    st.session_state.network_csv_validation = validation
    st.session_state.network_csv_locked = True
    st.session_state.network_contract_assignments = copy.deepcopy(
        dict(design.get("contract_assignments") or {})
    )
    st.session_state.network_prompts_locked = True
    st.session_state.network_movement_config = copy.deepcopy(
        dict(design.get("movement") or {})
    )
    st.session_state.network_movement_locked = True
    st.session_state.network_inter_layer_orders_config = copy.deepcopy(
        dict(design.get("inter_layer_orders") or {})
    )
    st.session_state.network_inter_layer_orders_locked = True
    source = dict(request.get("source") or {})
    if str(source.get("subsystem") or "") == "external":
        st.session_state["network_input_source_kind"] = "manual"
    else:
        st.session_state["network_input_source_kind"] = "project"
        st.session_state.pop("network_project_source_bytes", None)
        st.session_state["network_project_source_fingerprint"] = str(
            source.get("publication_fingerprint") or ""
        )
        st.session_state["network_project_source_subsystem"] = str(
            source.get("subsystem") or ""
        )
        st.session_state["network_project_source_pathways"] = any(
            bool(agent.get("pathways")) for agent in manifest["agents"]
        )


def _restore_network_request_projection(
    view: Any,
    *,
    hydrate_result: bool,
) -> None:
    request = dict(view.input_payload.get("request") or {})
    _restore_network_request_configuration(request)
    st.session_state.network_run_progress_context = NETWORK_PROGRESS.progress_context(
        request
    )
    st.session_state.network_run_progress_snapshot = dict(
        view.state.latest_snapshot or {}
    )
    st.session_state.network_headless_attempt_id = view.state.attempt_id
    st.session_state.network_headless_active = not view.state.is_terminal
    st.session_state.network_run_status = (
        "complete" if view.state.status == "completed" else view.state.status
    )
    st.session_state.network_run_error = str(
        (view.state.error or {}).get("message") or ""
    ) or None
    if not hydrate_result or view.state.status != "completed":
        return
    store, project = _network_project_context()
    hydrated = load_network_review_result(
        store, project.project_id, view.state.attempt_id
    )
    st.session_state.network_run_result = hydrated["result"]
    st.session_state.network_run_metadata = hydrated["metadata"]
    publication = dict((view.result or {}).get("publication") or {})
    st.session_state.network_project_publication = {
        "project_id": project.project_id,
        "publication_revision": publication.get("revision"),
        "publication_fingerprint": publication.get("publication_fingerprint"),
        "unified_network_json": publication.get("unified_network_json"),
    }
    paths = dict((view.result or {}).get("paths") or {})
    st.session_state.network_headless_committed_unified_path = paths.get(
        "unified_network"
    )
    st.session_state.network_headless_hydrated_attempt_id = view.state.attempt_id


def _render_network_live_run_fragment(
    store: Any,
    project: Any,
    attempt_id: str,
) -> None:
    try:
        initial_state = reconcile_network_run(store, project.project_id, attempt_id)
    except (OSError, TypeError, ValueError, RuntimeError):
        initial_state = None
    run_is_nonterminal = bool(initial_state is not None and not initial_state.is_terminal)

    @st.fragment(run_every=2.0 if run_is_nonterminal else None)
    def _live_network_run() -> None:
        cache = st.session_state.setdefault("network_headless_progress_cache", {})
        cached = dict(cache.get(attempt_id) or {})
        try:
            view = read_network_run_view(
                store,
                project.project_id,
                attempt_id,
                after_sequence=int(cached.get("sequence", 0) or 0),
            )
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            st.error(f"Could not read the Network worker: {exc}")
            return
        rows = list(cached.get("rows") or [])
        rows.extend(view.progress)
        cache.clear()
        cache[attempt_id] = {
            "sequence": view.state.committed_sequence,
            "rows": rows[-300:],
        }
        st.session_state.network_run_progress_snapshot = dict(
            view.state.latest_snapshot or {}
        )
        st.session_state.network_run_status = (
            "complete" if view.state.status == "completed" else view.state.status
        )
        st.session_state.network_headless_active = not view.state.is_terminal

        status_row = st.container(horizontal=True, vertical_alignment="center")
        with status_row:
            st.badge(
                view.state.status.title(),
                color=(
                    "green" if view.state.status == "completed"
                    else "red" if view.state.status == "failed"
                    else "gray" if view.state.status == "cancelled"
                    else "blue"
                ),
                icon=":material/progress_activity:",
            )
            st.caption(
                f"Worker {view.health} · {view.health_reason.replace('_', ' ')}"
            )
        progress_view, ui_state = _build_network_run_progress_view(
            view.state.latest_snapshot or {},
            st.session_state.get("network_run_progress_context") or {},
            st.session_state.get("network_run_progress_ui_state") or {},
        )
        if progress_view is not None:
            render_run_progress(st.empty(), progress_view)
            st.session_state.network_run_progress_ui_state = ui_state
        if view.heartbeat and not view.state.is_terminal:
            st.caption(f"Heartbeat: {view.heartbeat.get('heartbeat_at', 'pending')}")

        if not view.state.is_terminal:
            if st.button(
                "Cancel build",
                key=f"cancel_network:{attempt_id}",
                width="stretch",
                disabled=view.cancel_submitted or view.state.phase == "publishing",
            ):
                try:
                    request_network_cancel(store, project.project_id, attempt_id)
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    st.error(str(exc))
                else:
                    st.rerun(scope="fragment")
            if view.cancel_submitted:
                st.caption("Cancellation requested. Waiting for a safe boundary.")
        elif view.state.status in {"failed", "cancelled"}:
            if view.state.error:
                st.error(str(view.state.error.get("message") or "Network build failed"))
            if st.button(
                "Retry build",
                key=f"retry_network:{attempt_id}",
                width="stretch",
            ):
                try:
                    new_attempt = retry_network_run(
                        store, project.project_id, attempt_id
                    )
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    st.error(str(exc))
                else:
                    st.session_state.network_headless_attempt_id = new_attempt
                    st.session_state.network_headless_active = True
                    st.session_state.network_headless_hydrated_attempt_id = None
                    st.rerun()

        if view.state.is_terminal:
            if (
                view.state.status == "completed"
                and st.session_state.get("network_headless_hydrated_attempt_id")
                != attempt_id
            ):
                _restore_network_request_projection(view, hydrate_result=True)
                _queue_network_toast("Network build complete")
            terminal_key = (view.state.attempt_id, view.state.revision)
            if (
                st.session_state.get("network_headless_terminal_rerun_key")
                != terminal_key
            ):
                st.session_state.network_headless_terminal_rerun_key = terminal_key
                st.rerun()

    _live_network_run()


def _export_standalone_population() -> dict[str, str]:
    if not _network_export_only():
        raise ValueError("Active connection rules require a network build")
    token = _acquire_network_project_execution()
    try:
        request = _network_headless_request_from_locked_state()
        types = list(dict.fromkeys(agent["agent_type"] for agent in request.source_manifest["agents"]))
        if any(active_network_scopes(request.design, types)):
            raise ValueError("The population or connection rules changed; review the setup before export")
        computed = run_network_request(request.to_dict())
        st.session_state.network_run_result = computed["result"]
        st.session_state.network_run_metadata = computed["metadata"]
        st.session_state.network_headless_committed_unified_path = None
        publication = _publish_network_project_result()
        store, project = _network_project_context()
        commit_network_export(store, project.project_id, request=request,
                              publication=publication, token=token)
        st.session_state.network_project_publication = publication
        st.session_state.network_headless_attempt_id = None
        st.session_state.network_headless_active = False
        st.session_state.network_export_projection_loaded = True
        saved_paths = _save_sim_engine_unified_payload()
    except Exception as exc:
        _release_network_project_execution("failed", "exporting", str(exc))
        raise
    else:
        _release_network_project_execution("completed", "exported")
        return saved_paths


def _render_network_export_only_interface() -> None:
    st.divider()
    st.subheader("Export to Simulation Engine")
    st.caption("Agents will be exported as standalone nodes with no connections.")
    validation = _refresh_network_csv_validation_context(st.session_state.get("network_csv_validation"))
    if validation is not None:
        st.session_state.network_csv_validation = validation
    reason = _network_export_unavailable_reason(validation)
    if st.button(
        "Export to Simulation Engine", key="build_sim_engine_json_btn",
        width="stretch", disabled=bool(reason) or bool(st.session_state.get("network_headless_active")),
        help=reason or "Write the unified Simulation Engine population and directed-edge payload.",
    ):
        try:
            _export_standalone_population()
        except Exception as exc:
            st.error(f"Could not export the network: {exc}")
        else:
            _queue_network_toast("Simulation Engine export saved", ":material/download:")
            st.rerun()
    if reason:
        st.caption(f":red[{reason}]")


def _render_network_run_interface() -> None:
    if _network_export_only():
        _render_network_export_only_interface()
        return
    st.divider()
    st.subheader("Build network")
    _render_network_run_preflight_summary()
    store, project = _network_project_context()
    attempt_id = read_active_network_run_id(store, project.project_id)
    active_state = None
    if attempt_id:
        try:
            active_state = reconcile_network_run(store, project.project_id, attempt_id)
        except (OSError, TypeError, ValueError, RuntimeError):
            active_state = None
    active = bool(active_state is not None and not active_state.is_terminal)
    st.session_state.network_headless_active = active

    summary = _network_run_preflight_summary()
    blocker = ""
    validation = dict(st.session_state.get("network_csv_validation") or {})
    if not validation.get("is_grounding_manifest"):
        blocker = (
            "Use a project population or upload an Agent grounding manifest before building."
        )
    elif not bool(summary["llm_config_ready"]):
        required_scopes = ", ".join(summary.get("llm_required_by", []))
        blocker = (
            f"Lock LLM settings for {required_scopes}."
            if required_scopes
            else "Lock LLM settings before building."
        )
    if st.button(
        "Build network",
        key="run_network_engine_btn",
        width="stretch",
        disabled=bool(blocker) or active,
        help=(
            "A Network build is already running."
            if active
            else blocker or "Build the locked within-type and between-type networks."
        ),
    ):
        try:
            request = _network_headless_request_from_locked_state()
            new_attempt = start_network_run(store, project.project_id, request)
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            st.error(f"Could not start the Network worker: {exc}")
        else:
            _clear_network_run_state()
            st.session_state.network_headless_attempt_id = new_attempt
            st.session_state.network_headless_active = True
            st.session_state.network_headless_hydrated_attempt_id = None
            st.session_state.network_run_progress_context = (
                NETWORK_PROGRESS.progress_context(request.to_dict())
            )
            st.session_state.network_run_progress_snapshot = (
                NETWORK_PROGRESS.initial_snapshot(
                    st.session_state.network_run_progress_context
                )
            )
            st.rerun()
    if blocker:
        st.caption(f":red[{blocker}]")
    if attempt_id and (active or attempt_id != st.session_state.get("network_headless_ignored_attempt_id")):
        _render_network_live_run_fragment(store, project, attempt_id)
    render_network_results_review()




def render_project_workspace() -> None:
    st.markdown(NETWORK_BUILDER_FLAT_DARK_CSS, unsafe_allow_html=True)
    st.markdown(
        "<div class='network-builder-flat-page-marker'></div>",
        unsafe_allow_html=True,
    )
    ensure_llm_session_state()
    store, project = _network_project_context()
    active_attempt = read_active_network_run_id(store, project.project_id)
    if (
        active_attempt
        and active_attempt != st.session_state.get("network_headless_ignored_attempt_id")
        and st.session_state.get("network_headless_hydrated_attempt_id")
        != active_attempt
    ):
        try:
            active_view = read_network_run_view(
                store, project.project_id, active_attempt
            )
            _restore_network_request_projection(
                active_view,
                hydrate_result=active_view.state.status == "completed",
            )
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            st.session_state.network_run_error = str(exc)
    if not active_attempt and not st.session_state.get("network_export_projection_loaded"):
        try:
            exported = read_network_export(store, project.project_id)
            if exported:
                _restore_network_request_configuration(exported["export_only_request"])
                st.session_state.network_project_publication = dict(exported["publication"])
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            st.session_state.network_run_error = str(exc)
        st.session_state.network_export_projection_loaded = True
    _ensure_network_result_dir()
    if _BITA_LOGO_PATH.is_file():
        st.image(str(_BITA_LOGO_PATH), width=170)
    st.title("Network Builder")
    _render_pending_network_toast()
    render_upload_network_data()
    render_network_prompt_workbench()
    if bool(st.session_state.get("network_prompts_locked", False)):
        contract_assignments = dict(
            st.session_state.get("network_contract_assignments", {}) or {}
        )
        order_payloads = list(
            dict(
                st.session_state.get("network_inter_layer_orders_config", {}) or {}
            ).get("orders", [])
            or []
        )
        llm_required_by = [
            str(agent_type)
            for agent_type, assignment in contract_assignments.items()
            if _connection_contract_requires_llm(dict(assignment or {}))
        ]
        llm_required_by.extend(
            f"{str(order.get('bottom_layer_id', ''))} → {str(order.get('top_layer_id', ''))}"
            for order in order_payloads
            if _connection_contract_requires_llm(dict(order or {}))
        )
        if llm_required_by:
            render_llm_provider_section(required_by=llm_required_by)
    render_network_movement_config()
    render_network_inter_layer_orders_config()


def render_llm_provider_section(
    *,
    abm_design_locked: bool = True,
    required_by: list[str] | None = None,
) -> dict[str, Any] | None:
    ensure_llm_session_state()

    if not abm_design_locked:
        st.badge("Unavailable", icon=":material/lock:", color="orange")
        st.caption("Lock connection rules before configuring LLM settings.")
        return None

    return LLM_CONFIG_PANEL.render_llm_config_panel_network_engine(
        title="LLM settings",
        namespace=LLM_CONFIG_PANEL.STATE_SUFFIX,
        description=(
            "Used by: "
            + ", ".join(str(scope) for scope in list(required_by or []))
            + "."
        ),
        show_concurrency=True,
        concurrent_requests_default=15,
        concurrency_help=(
            "Maximum connection-decision requests sent at once (1–30)."
        ),
        default_provider="openrouter",
        default_model="nousresearch/hermes-4-405b",
        default_request_kwargs={
            "temperature": 0.6,
            "top_p": 0.95,
            "max_tokens": 13000,
        },
        default_reasoning_effort="on",
        provider_unlock_callback=(
            _invalidate_downstream_state_after_provider_unlock
        ),
        llm_unlock_callback=_reset_network_pipeline_after_llm_unlock,
        llm_unlock_disabled=bool(st.session_state.sim_loop_locked),
        llm_unlock_disabled_reason=(
            "Reset the current simulation-loop configuration before editing LLM settings."
        ),
        feedback_callback=_queue_network_toast,
    )


# Network agent CSV validation


_REQUIRED_CSV_COLUMNS: set[str] = {"agent_id", "profile"}


def _canonicalize_agent_type(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    if isinstance(value, str):
        return value.strip()
    if hasattr(value, "item"):
        try:
            scalar_value = value.item()
        except Exception:
            scalar_value = value
        if scalar_value is not value:
            return _canonicalize_agent_type(scalar_value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _validate_agent_dataframe(
    df: pd.DataFrame,
    *,
    source_filename: str | Path | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    actual_cols = set(df.columns)
    missing = _REQUIRED_CSV_COLUMNS - actual_cols
    for col in sorted(missing):
        errors.append(
            f'Column "{col}" does not match. Use "agent_id", "agent_type", "profile".'
        )
    if "agent_type" not in actual_cols and "type" not in actual_cols:
        errors.append('Column "agent_type" is required.')

    if errors:
        return {
            "valid": False,
            "agent_count": 0,
            "type_summary": {},
            "errors": errors,
            "dataframe": None,
            **_normalized_runtime_contract_context(source_filename),
        }

    normalized_df = df.copy()
    if "agent_type" not in normalized_df.columns:
        # Compatibility-only bridge for pre-manifest CSVs. New canonical
        # Profile Builder output always supplies ``agent_type`` explicitly.
        normalized_df["agent_type"] = normalized_df["type"]
    normalized_df["agent_type"] = normalized_df["agent_type"].map(
        _canonicalize_agent_type
    )
    # The sandbox currently calls this internal field ``type``. Canonical
    # ingestion and export remain owned by ``agent_type``.
    normalized_df["type"] = normalized_df["agent_type"]

    dup_ids = normalized_df[normalized_df["agent_id"].duplicated(keep=False)]
    if not dup_ids.empty:
        dup_values = sorted(dup_ids["agent_id"].unique())
        errors.append(f"Duplicate agent_id values: {dup_values}")

    empty_types = normalized_df[normalized_df["agent_type"] == ""]
    if not empty_types.empty:
        errors.append(
            f"Empty agent_type for agent_id(s): {empty_types['agent_id'].tolist()}"
        )

    empty_profiles = normalized_df[normalized_df["profile"].astype(str).str.strip() == ""]
    if not empty_profiles.empty:
        bad_ids = empty_profiles["agent_id"].tolist()
        errors.append(f"Empty profile for agent_id(s): {bad_ids}")

    if errors:
        return {
            "valid": False,
            "agent_count": len(normalized_df),
            "type_summary": {},
            "errors": errors,
            "dataframe": None,
            **_normalized_runtime_contract_context(source_filename),
        }

    type_summary = normalized_df["agent_type"].value_counts().to_dict()
    return {
        "valid": True,
        "agent_count": len(normalized_df),
        "type_summary": type_summary,
        "errors": [],
        "dataframe": normalized_df,
        **_normalized_runtime_contract_context(source_filename),
    }


def eval_uploaded_csv(file) -> dict[str, Any]:
    """Validate an uploaded CSV file for network agent data."""
    try:
        raw = file.getvalue().decode("utf-8")
        df = pd.read_csv(io.StringIO(raw))
    except Exception as exc:
        return {
            "valid": False,
            "agent_count": 0,
            "type_summary": {},
            "errors": [f"Failed to read CSV: {exc}"],
            "dataframe": None,
            **_normalized_runtime_contract_context(getattr(file, "name", None)),
        }
    return _validate_agent_dataframe(
        df,
        source_filename=getattr(file, "name", None),
    )


def eval_uploaded_grounding_manifest(file) -> dict[str, Any]:
    """Validate one structured Profile Builder or Memory/Pathway handoff."""
    try:
        payload = json.loads(file.getvalue().decode("utf-8"))
        manifest = normalize_agent_grounding_manifest(payload)
        rows = [
            {
                "agent_id": agent["source_profile_id"],
                "agent_type": agent["agent_type"],
                "type": agent["agent_type"],
                "profile": json.dumps(agent["profile"], ensure_ascii=False),
            }
            for agent in manifest["agents"]
        ]
        validation = _validate_agent_dataframe(
            pd.DataFrame(rows), source_filename=getattr(file, "name", None)
        )
        if not validation.get("valid"):
            return validation
        validation.update(
            {
                "source_run_id": manifest["run_id"],
                "is_canonical_runtime_csv": False,
                "is_grounding_manifest": True,
                "grounding_manifest": manifest,
                "grounding_manifest_fingerprint": manifest[
                    "manifest_fingerprint"
                ],
                "normalized_export_ready": True,
                "normalized_export_error": "",
                "runtime_contract_filename": getattr(file, "name", None),
                "resolved_pathway_contract_path": None,
            }
        )
        return validation
    except Exception as exc:
        return {
            "valid": False,
            "agent_count": 0,
            "type_summary": {},
            "errors": [f"Failed to read Agent grounding manifest: {exc}"],
            "dataframe": None,
            "is_grounding_manifest": True,
            "grounding_manifest": None,
            "normalized_export_ready": False,
            "normalized_export_error": str(exc),
        }


def eval_csv_from_path(filepath: Path) -> dict[str, Any]:
    try:
        df = pd.read_csv(filepath)
    except Exception as exc:
        return {
            "valid": False,
            "agent_count": 0,
            "type_summary": {},
            "errors": [f"Failed to read CSV: {exc}"],
            "dataframe": None,
            **_normalized_runtime_contract_context(filepath.name),
        }
    return _validate_agent_dataframe(df, source_filename=filepath.name)


def render_upload_network_data() -> dict[str, Any] | None:
    """Render structured manifest or exploratory CSV ingestion."""
    ensure_llm_session_state()
    csv_locked = bool(st.session_state.get("network_csv_locked", False))

    try:
        _store, active_project = _network_project_context()
        project_resolution = _store.resolve_network_source(
            active_project.project_id
        )
    except (OSError, TypeError, ValueError, RuntimeError):
        project_resolution = None
        active_project = ensure_pre_simulation_active_project(st.session_state)

    if st.session_state.get("network_input_source_kind") == "project":
        try:
            _refresh_network_project_source_if_needed()
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            st.error(f"Project grounding refresh failed: {exc}")
        source_warning = st.session_state.pop(
            "network_project_source_warning", None
        )
        if source_warning:
            st.session_state["network_population_notice"] = str(source_warning)

    validation = _refresh_network_csv_validation_context(
        st.session_state.get("network_csv_validation")
    )
    if validation is not None:
        st.session_state.network_csv_validation = validation

    if csv_locked and validation is not None and validation.get("valid"):
        _render_section_header("Agent population", badge="Locked")
        source_kind = str(st.session_state.get("network_input_source_kind") or "manual")
        source_label = active_project.name if source_kind == "project" else "Uploaded file"
        _render_compact_summary(
            _population_summary_rows(validation, source_label=source_label)
        )
        with st.expander("Preview agents", expanded=False):
            st.dataframe(validation["dataframe"].head(10), width="stretch")

        def _unlock_csv() -> None:
            st.session_state.network_csv_locked = False
            st.session_state.network_csv_validation = None
            _reset_network_prompt_and_movement_state()

        st.button(
            "Change population",
            key="unlock_csv_btn",
            on_click=_unlock_csv,
            width="stretch",
            disabled=bool(st.session_state.get("network_headless_active", False)),
            help=(
                "Changing the population resets connection rules, LLM settings, "
                "movement, between-type connections, and current results."
            ),
        )
        return validation

    _render_section_header("Agent population")

    if project_resolution is not None:
        summary = dict(project_resolution.publication.summary or {})
        with st.container(border=True):
            _render_compact_summary(
                [
                    ("Project source", active_project.name),
                    ("Agents", summary.get("agent_count", "—")),
                    ("Pathways", "Yes" if project_resolution.pathways_included else "No"),
                ]
            )
            if project_resolution.warning:
                st.badge("Source note", icon=":material/info:", color="orange")
                st.caption(str(project_resolution.warning))
            if st.button(
                f"Use data from {active_project.name}",
                key="network_import_active_project",
                width="stretch",
                disabled=bool(active_project.execution_lock),
                help="Import the latest published agent population from the active project.",
            ):
                try:
                    _load_network_project_source()
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    st.error(str(exc))
                else:
                    _queue_network_toast("Agent population imported")
                    st.rerun()

    source_notice = str(st.session_state.pop("network_population_notice", "") or "")
    if source_notice:
        st.badge("Source updated", icon=":material/sync:", color="orange")
        st.caption(source_notice)

    file = st.file_uploader(
        "Or upload a JSON or CSV file",
        type=["json", "csv"],
        disabled=bool(active_project.execution_lock),
        key="network_csv_uploader",
        help=(
            "JSON handoffs support Simulation Engine export. A manual CSV can build "
            "and inspect a network but cannot be exported."
        ),
    )

    if file is not None:
        st.session_state["network_input_source_kind"] = "manual"
        validation = (
            eval_uploaded_grounding_manifest(file)
            if str(file.name).lower().endswith(".json")
            else eval_uploaded_csv(file)
        )
        st.session_state.network_csv_validation = validation

    if validation is not None:
        if not validation["valid"]:
            for err in validation["errors"]:
                st.caption(f":red[{err}]")
        else:
            source_kind = str(st.session_state.get("network_input_source_kind") or "manual")
            source_label = active_project.name if source_kind == "project" else "Uploaded file"
            st.badge("Ready", icon=":material/check_circle:", color="green")
            _render_compact_summary(
                _population_summary_rows(validation, source_label=source_label)
            )
            with st.expander("Preview agents", expanded=False):
                st.dataframe(validation["dataframe"].head(10), width="stretch")

            def _lock_csv() -> None:
                st.session_state.network_csv_locked = True
                _clear_network_run_state()
                _queue_network_toast("Agent population locked", ":material/lock:")

            st.button(
                "Lock population",
                key="lock_csv_btn",
                on_click=_lock_csv,
                width="stretch",
                help="Keep this population fixed while configuring its networks.",
            )

    
        

    return None


def _migrate_or_default_contract_assignments(
    agent_types: list[str],
) -> dict[str, dict[str, Any]]:
    existing = dict(st.session_state.get("network_contract_assignments", {}) or {})
    if existing:
        return {
            agent_type: _normalize_connection_contract_payload(
                dict(existing.get(agent_type, {}) or {}),
                default_name="homophily",
            )
            for agent_type in agent_types
            if agent_type in existing
        }

    legacy_mode_present = "network_prompt_mode" in st.session_state
    legacy_mode = st.session_state.get("network_prompt_mode")
    legacy_payloads = dict(st.session_state.get("network_prompt_payloads", {}) or {})
    if legacy_mode_present or legacy_payloads:
        assignments: dict[str, dict[str, Any]] = {}
        for agent_type in agent_types:
            legacy_payload = dict(legacy_payloads.get(agent_type, {}) or {})
            legacy_payload["prompt_mode"] = (
                "None" if legacy_mode is None else str(legacy_mode)
            )
            legacy_payload["prompt_profile"] = legacy_payload.get("profile", "")
            legacy_payload["prompt_task"] = legacy_payload.get("task", "")
            assignments[agent_type] = _normalize_connection_contract_payload(
                legacy_payload,
                default_name="homophily",
            )
        return assignments

    return {
        agent_type: {
            "name": "homophily",
            "include_profiles": True,
            "editable_content": "",
        }
        for agent_type in agent_types
    }


def _validate_contract_assignment(
    agent_type: str,
    payload: dict[str, Any],
) -> list[str]:
    normalized = _normalize_connection_contract_payload(payload)
    if normalized["name"] == "custom" and not normalized["editable_content"]:
        return [f"{agent_type}: custom connection criteria must not be empty."]
    return []


def _contract_assignments_require_llm(
    assignments: dict[str, dict[str, Any]],
) -> bool:
    return any(
        _connection_contract_requires_llm(payload)
        for payload in dict(assignments or {}).values()
    )


def _apply_connection_contract_assignment(
    assignments: dict[str, dict[str, Any]],
    agent_types: list[str],
    scope: str,
    payload: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Apply one normalized baseline or per-type override."""
    normalized = _normalize_connection_contract_payload(payload)
    validation_errors = _validate_contract_assignment(scope, normalized)
    if validation_errors:
        raise ValueError(validation_errors[0])
    if scope != APPLY_ALL_AGENT_TYPES and scope not in agent_types:
        raise ValueError(f"Unknown agent type scope: {scope}")
    targets = agent_types if scope == APPLY_ALL_AGENT_TYPES else [scope]
    updated = copy.deepcopy(dict(assignments or {}))
    for target in targets:
        updated[str(target)] = copy.deepcopy(normalized)
    return updated


def render_network_prompt_workbench() -> dict[str, dict[str, Any]] | None:
    """Render structured, fixed-template connection contract assignments."""
    ensure_llm_session_state()

    validation = st.session_state.get("network_csv_validation")
    csv_locked = bool(st.session_state.get("network_csv_locked", False))
    if not csv_locked or validation is None or not validation.get("valid"):
        return None

    prompts_locked = bool(st.session_state.get("network_prompts_locked", False))
    agent_types = list(validation["type_summary"].keys())
    assignments = _migrate_or_default_contract_assignments(agent_types)
    for agent_type in agent_types:
        assignments.setdefault(
            agent_type,
            {
                "name": "homophily",
                "include_profiles": True,
                "editable_content": "",
            },
        )
    st.session_state.network_contract_assignments = copy.deepcopy(assignments)
    baseline = _normalize_connection_contract_payload(
        dict(st.session_state.get("network_contract_baseline", {}) or {})
        or dict(assignments[agent_types[0]]),
        default_name="homophily",
    )
    st.session_state.network_contract_baseline = copy.deepcopy(baseline)

    if prompts_locked:
        _render_section_header("Within-type connection rules", badge="Locked")
        st.dataframe(
            pd.DataFrame(_connection_assignment_rows(assignments)),
            hide_index=True,
            width="stretch",
            column_config={
                "Connection rule": st.column_config.TextColumn(
                    help="The rule used to turn unique encounters into connections."
                ),
                "Profiles": st.column_config.TextColumn(
                    help="Whether agent profiles are included in LLM decisions."
                ),
            },
        )
        llm_types = [
            agent_type
            for agent_type, payload in assignments.items()
            if _connection_contract_requires_llm(payload)
        ]
        if llm_types:
            st.badge(
                f"LLM required · {len(llm_types)} type{'s' if len(llm_types) != 1 else ''}",
                icon=":material/smart_toy:",
                color="blue",
            )
        else:
            st.badge("LLM: Not required", icon=":material/check_circle:", color="gray")
        if st.button(
            "Edit connection rules",
            key="unlock_prompts_btn",
            width="stretch",
            disabled=bool(st.session_state.get("network_headless_active", False)),
            help=(
                "Editing connection rules resets LLM settings, movement, "
                "between-type connections, and current results."
            ),
        ):
            st.session_state.network_prompts_locked = False
            st.session_state.network_prompt_validation_errors = []
            _reset_network_movement_state()
            st.rerun()
        return copy.deepcopy(assignments)

    _render_section_header("Within-type connection rules")

    scope = str(
        st.selectbox(
            "Configure",
            [APPLY_ALL_AGENT_TYPES, *agent_types],
            key="network_contract_scope_select",
            help=(
                "Choose all agent types to set the default, or choose one type to override it."
            ),
        )
    )
    seed_assignment = (
        baseline
        if scope == APPLY_ALL_AGENT_TYPES
        else assignments.get(scope, assignments[agent_types[0]])
    )
    scope_widget_suffix = str(scope).replace(" ", "_")
    contract_name = str(
        st.selectbox(
            "Connection rule",
            CONNECTION_CONTRACT_OPTIONS,
            format_func=lambda option: CONNECTION_CONTRACT_LABELS[option],
            index=CONNECTION_CONTRACT_OPTIONS.index(seed_assignment["name"]),
            key=f"network_contract_name_select__{scope_widget_suffix}",
            help=(
                "Similarity favours similar profiles; Difference favours dissimilar "
                "profiles; Custom uses your criteria; No LLM connects every encounter "
                "in both directions; No network creates no connections at all."
            ),
        )
    )

    include_profiles = False
    editable_content = ""
    if contract_name == "no_network":
        st.caption(
            "No network will be generated for this layer — agents are exported "
            "as standalone nodes with no connections."
        )
    elif contract_name != "no_llm":
        include_profiles = bool(
            st.checkbox(
                "Include agent profiles",
                value=bool(seed_assignment.get("include_profiles", True)),
                key=(
                    f"network_contract_include_profiles__{scope_widget_suffix}__"
                    f"{contract_name}"
                ),
                help=(
                    "Allow the model to use both agents' profile data. Agent IDs are always included."
                ),
            )
        )
        criteria_label = (
            "Required connection criteria"
            if contract_name == "custom"
            else "Extra criteria (optional)"
        )
        editable_content = str(
            st.text_area(
                criteria_label,
                value=(
                    str(seed_assignment.get("editable_content", "") or "")
                    if seed_assignment.get("name") == contract_name
                    else ""
                ),
                height=150,
                key=(
                    f"network_contract_editable_content__{scope_widget_suffix}__"
                    f"{contract_name}"
                ),
                help=(
                    "Add criteria for this rule. Core instructions and the JSON response "
                    "format cannot be changed."
                ),
            )
            or ""
        ).strip()
        with st.expander("View locked prompt", expanded=False):
            fixed_contract = CONTRACT_REGISTRY.get_contract("isolated", contract_name)
            st.markdown("**System message**")
            st.code(fixed_contract["system"], language=None)
            st.markdown("**Prompt template**")
            st.code(fixed_contract["prompt"], language=None)

    proposed_assignment = {
        "name": contract_name,
        "include_profiles": include_profiles,
        "editable_content": editable_content,
    }
    apply_clicked = st.button(
        "Apply to all types" if scope == APPLY_ALL_AGENT_TYPES else f"Apply to {scope}",
        key="network_apply_contract_assignment_btn",
        width="stretch",
        help="Save this connection rule to the selected scope.",
    )
    if apply_clicked:
        errors = _validate_contract_assignment(scope, proposed_assignment)
        if errors:
            for error in errors:
                st.caption(f":red[{error}]")
        else:
            assignments = _apply_connection_contract_assignment(
                assignments,
                agent_types,
                scope,
                proposed_assignment,
            )
            if scope == APPLY_ALL_AGENT_TYPES:
                st.session_state.network_contract_baseline = copy.deepcopy(
                    proposed_assignment
                )
            st.session_state.network_contract_assignments = assignments
            _reset_network_movement_state()
            _queue_network_toast("Connection rule applied")
            st.rerun()

    st.markdown("**Assigned connection rules**")
    st.dataframe(
        pd.DataFrame(_connection_assignment_rows(assignments)),
        hide_index=True,
        width="stretch",
    )

    st.divider()
    lock_clicked = st.button(
        "Lock connection rules",
        key="lock_prompts_btn",
        width="stretch",
        help="Lock one connection rule for every detected agent type.",
    )
    if lock_clicked:
        errors: list[str] = []
        missing_types = [agent_type for agent_type in agent_types if agent_type not in assignments]
        if missing_types:
            errors.append(
                "Missing connection rules for: " + ", ".join(missing_types)
            )
        for agent_type in agent_types:
            if agent_type in assignments:
                errors.extend(
                    _validate_contract_assignment(agent_type, assignments[agent_type])
                )
        st.session_state.network_prompt_validation_errors = errors
        if not errors:
            st.session_state.network_contract_assignments = copy.deepcopy(assignments)
            st.session_state.network_prompts_locked = True
            _clear_network_run_state()
            _queue_network_toast("Connection rules locked", ":material/lock:")
            st.rerun()
    for err in st.session_state.get("network_prompt_validation_errors", []):
        st.caption(f":red[{err}]")

    return None


def register_contract_assignments(
    sandbox: Any,
    assignments: dict[str, dict[str, Any]],
) -> None:
    for agent_type, payload in dict(assignments or {}).items():
        normalized = _normalize_connection_contract_payload(payload)
        sandbox.register_connection_contract(
            str(agent_type),
            NETWORK_SANDBOX.ConnectionContractSpec(**normalized),
        )


def _render_network_movement_preview(preview_payload: dict[str, Any]) -> None:
    st.caption(
        f"{int(preview_payload.get('agent_count', 0))} agents · "
        f"{int(preview_payload.get('layer_count', 0))} type networks · "
        f"seed {preview_payload.get('seed', '—')}"
    )
    layer_order = list(preview_payload.get("layer_order", []))
    layers = dict(preview_payload.get("layers", {}))
    if not layer_order:
        return
    tabs = st.tabs(
        [
            f"{layers[layer_id].get('label', layer_id)} ({int(layers[layer_id].get('agent_count', 0))})"
            for layer_id in layer_order
            if layer_id in layers
        ]
    )
    for tab, layer_id in zip(tabs, layer_order):
        if layer_id not in layers:
            continue
        with tab:
            layer_payload = dict(layers[layer_id])
            fig = _render_network_layer_figure(
                dict(layer_payload.get("agent_positions", {})),
                grid_size=int(preview_payload["grid_size"]),
                subgrid_size=int(preview_payload["subgrid_size"]),
                overlays=list(layer_payload.get("preview_overlays", [])),
            )
            st.pyplot(fig)
            plt.close(fig)


def _movement_assignment_rows(config: dict[str, Any]) -> list[dict[str, str]]:
    movement = dict(config.get("movement_assignments", {}) or {})
    logic = dict(config.get("logic_assignments", {}) or {})
    return [
        {
            "Agent type": str(agent_type),
            "Movement": _movement_module_label(str(assignment.get("module_id", ""))),
            "Stop when": _logic_module_display_name(
                logic.get(agent_type), topology="isolated"
            ),
        }
        for agent_type, assignment in sorted(movement.items())
    ]


def render_network_movement_config() -> dict[str, Any] | None:
    """Render grid and movement configuration. Returns locked config or None."""
    ensure_llm_session_state()
    if not st.session_state.get("network_prompts_locked", False):
        return None

    active_types = _active_within_network_types()
    if not active_types:
        if not st.session_state.get("network_movement_config"):
            st.session_state.network_movement_config = default_movement_config()
        st.session_state.network_movement_locked = True
        return dict(st.session_state.network_movement_config)

    movement_locked = bool(st.session_state.get("network_movement_locked", False))
    validation = st.session_state.get("network_csv_validation")
    locked_config = copy.deepcopy(dict(st.session_state.get("network_movement_config", {}) or {}))
    for key in ("movement_assignments", "logic_assignments"):
        if key in locked_config:
            locked_config[key] = {name: value for name, value in locked_config[key].items()
                                  if name in active_types}

    if movement_locked and locked_config:
        _render_section_header("Within-type movement", badge="Locked")
        _render_compact_summary(
            [
                (
                    "World and zones",
                    _grid_pair_label(
                        int(locked_config.get("grid_size", 0) or 0),
                        int(locked_config.get("subgrid_size", 0) or 0),
                    ),
                ),
                ("Maximum steps", int(locked_config.get("max_steps", 0) or 0)),
                ("Seed", locked_config.get("seed") or "Random"),
            ]
        )
        st.dataframe(
            pd.DataFrame(_movement_assignment_rows(locked_config)),
            hide_index=True,
            width="stretch",
            column_config={
                "Movement": st.column_config.TextColumn(
                    help="How agents of this type move through the world."
                ),
                "Stop when": st.column_config.TextColumn(
                    help="The network condition that ends movement for this type."
                ),
            },
        )
        preview_payload = st.session_state.get("network_preview_payload")
        if isinstance(preview_payload, dict):
            with st.expander("View preview", expanded=False):
                _render_network_movement_preview(preview_payload)
        if st.button(
            "Edit movement",
            key="unlock_movement_btn",
            width="stretch",
            disabled=bool(st.session_state.get("network_headless_active", False)),
            help="Editing movement resets between-type connections and current results.",
        ):
            _reset_network_movement_state()
            st.rerun()
        return locked_config

    _render_section_header("Within-type movement")
    pair_labels = [_grid_pair_label(g, s) for g, s in GRID_SUBGRID_PAIRS]
    selected_label = st.selectbox(
        "World and zone size",
        pair_labels,
        key="grid_subgrid_select",
        help="The world is divided into equal zones used by zone-based movement patterns.",
    )
    grid_size, subgrid_size = GRID_SUBGRID_PAIRS[pair_labels.index(selected_label)]

    col1, col2 = st.columns(2)
    with col1:
        max_steps = int(
            st.number_input(
                "Maximum steps",
                min_value=100,
                max_value=100_000,
                value=10_000,
                step=500,
                key="movement_max_steps",
                help="Safety limit for movement when a stopping rule is not reached sooner.",
            )
        )
    with col2:
        seed_val = int(
            st.number_input(
                "Random seed",
                min_value=0,
                value=0,
                step=1,
                key="movement_seed_input",
                help="Use 0 for a new random layout each run, or enter a value to reproduce a layout.",
            )
        )

    agent_types = (
        _ordered_participating_types(validation["dataframe"])
        if validation is not None and validation.get("valid")
        else []
    )
    module_ids = [str(spec.module_id) for spec in MOVEMENT_MODULE_OPTIONS]
    movement_assignments: dict[str, dict[str, Any]] = {}
    logic_assignments: dict[str, dict[str, Any]] = {}
    for agent_type in agent_types:
        if agent_type not in active_types:
            continue
        with st.container(border=True):
            st.markdown(f"**{agent_type}**")
            selected_module_id = str(
                st.selectbox(
                    "Movement",
                    module_ids,
                    index=module_ids.index(DEFAULT_MOVEMENT_MODULE_ID),
                    format_func=lambda module_id: _movement_module_label(str(module_id)),
                    key=f"movement_module_select_{agent_type}",
                    help="Controls how this agent type moves while encounters are collected.",
                )
            )
            module_spec = MOVEMENT_MODULE_SPECS[selected_module_id]
            _render_movement_module_media_row(
                module_id=selected_module_id,
                primary_text="",
                widget_key=str(agent_type),
            )
            params: dict[str, Any] = {}
            for param_spec in module_spec.parameter_schema:
                params[str(param_spec.key)] = _render_movement_param_widget(
                    param_spec,
                    agent_type=str(agent_type),
                    module_id=selected_module_id,
                    disabled=False,
                )
            movement_assignments[str(agent_type)] = {
                "module_id": selected_module_id,
                "params": params,
            }
            logic_assignments[str(agent_type)] = _render_logic_editor(
                title="Stopping rule",
                context_key=f"isolated_{agent_type}",
                topology="isolated",
                logic_config=None,
                disabled=False,
            )

    config = {
        "grid_size": grid_size,
        "subgrid_size": subgrid_size,
        "max_steps": max_steps,
        "seed": seed_val if seed_val > 0 else None,
        "movement_assignments": movement_assignments,
        "logic_assignments": logic_assignments,
    }

    if validation is not None and validation.get("valid"):
        try:
            preview_seed = _stable_preview_seed(config["seed"])
            preview_payload = _build_network_preview_payload(validation, config, preview_seed)
        except Exception as exc:
            st.session_state.network_preview_payload = None
            st.error(f"Unable to render movement preview: {exc}")
        else:
            st.session_state.network_preview_payload = preview_payload
            with st.expander("Preview movement", expanded=False):
                _render_network_movement_preview(preview_payload)

    def _lock_movement() -> None:
        st.session_state.network_movement_locked = True
        st.session_state.network_movement_config = config
        _clear_network_run_state()
        _queue_network_toast("Movement locked", ":material/lock:")

    st.button(
        "Lock movement",
        key="lock_movement_btn",
        on_click=_lock_movement,
        width="stretch",
        help="Lock the world, movement, and stopping rule for every agent type.",
    )
    return None


def _next_inter_layer_order_id(existing_orders: list[dict[str, Any]]) -> str:
    used_numbers = []
    for order in existing_orders:
        order_id = str(order.get("order_id", "")).strip()
        if order_id.startswith("order_"):
            suffix = order_id.split("_", 1)[1]
            if suffix.isdigit():
                used_numbers.append(int(suffix))
    next_number = max(used_numbers, default=0) + 1
    return f"order_{next_number}"


def _between_type_order_rows(orders: list[dict[str, Any]]) -> list[dict[str, str]]:
    rows = []
    for order in list(orders or []):
        contract_name = _normalize_connection_contract_payload(order)["name"]
        no_network = contract_name == "no_network"
        rows.append({
            "Connection": f"{order.get('bottom_layer_id', '')} → {order.get('top_layer_id', '')}",
            "Connection rule": BETWEEN_TYPE_CONTRACT_LABELS[contract_name],
            "Source movement": (
                "N/A" if no_network else _movement_module_label(
                    str(dict(order.get("bottom_movement", {}) or {}).get("module_id", ""))
                )
            ),
            "Target movement": (
                "N/A" if no_network else _movement_module_label(
                    str(dict(order.get("top_movement", {}) or {}).get("module_id", ""))
                )
            ),
            "Stop when": (
                "N/A" if no_network else _logic_module_display_name(
                    order.get("logic_config"), topology="bipartite"
                )
            ),
        })
    return rows


def _render_cross_only_world_settings(config: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(config)
    labels = [_grid_pair_label(g, z) for g, z in GRID_SUBGRID_PAIRS]
    pair = (int(config["grid_size"]), int(config["subgrid_size"]))
    selected = st.selectbox(
        "World and zone size", labels,
        index=GRID_SUBGRID_PAIRS.index(pair) if pair in GRID_SUBGRID_PAIRS else 0,
        key="network_cross_world_size",
    )
    config["grid_size"], config["subgrid_size"] = GRID_SUBGRID_PAIRS[labels.index(selected)]
    config["max_steps"] = int(st.number_input(
        "Maximum steps", min_value=100, max_value=100_000,
        value=max(100, int(config["max_steps"])), step=500, key="network_cross_max_steps",
    ))
    seed = int(st.number_input(
        "Random seed", min_value=0, value=int(config.get("seed") or 0),
        step=1, key="network_cross_seed",
    ))
    config["seed"] = seed or None
    return config


def _render_inter_layer_order_editor(
    validation: dict[str, Any], movement_config: dict[str, Any],
    existing_orders: list[dict[str, Any]], agent_types: list[str],
) -> None:
    if "network_inter_layer_bottom_select" not in st.session_state:
        st.session_state.network_inter_layer_bottom_select = agent_types[0]
    source_value = str(st.session_state.get("network_inter_layer_bottom_select") or agent_types[0])
    if source_value not in agent_types:
        source_value = agent_types[0]
        st.session_state.network_inter_layer_bottom_select = source_value
    target_options = [agent_type for agent_type in agent_types if agent_type != source_value]
    if str(st.session_state.get("network_inter_layer_top_select") or "") not in target_options:
        st.session_state.network_inter_layer_top_select = target_options[0]

    selector_cols = st.columns(2)
    with selector_cols[0]:
        bottom_layer_id = str(
            st.selectbox(
                "Source",
                agent_types,
                key="network_inter_layer_bottom_select",
                help="For LLM rules, this type evaluates the target and creates source-to-target connections.",
            )
        )
    target_options = [agent_type for agent_type in agent_types if agent_type != bottom_layer_id]
    if str(st.session_state.get("network_inter_layer_top_select") or "") not in target_options:
        st.session_state.network_inter_layer_top_select = target_options[0]
    with selector_cols[1]:
        top_layer_id = str(
            st.selectbox(
                "Target",
                target_options,
                key="network_inter_layer_top_select",
                help=(
                    "Agents this source type can connect to."
                ),
            )
        )

    builder_context = f"{bottom_layer_id}__{top_layer_id}"
    selected_builder_order = next(
        (
            order
            for order in existing_orders
            if str(order.get("bottom_layer_id", "")) == bottom_layer_id
            and str(order.get("top_layer_id", "")) == top_layer_id
        ),
        None,
    )
    with st.container(border=True):
        st.markdown("**Connection rule**")
        inter_layer_prompt = _render_inter_layer_prompt_editor(
            order_context=builder_context,
            bottom_layer_id=bottom_layer_id,
            top_layer_id=top_layer_id,
            disabled=False,
            initial_prompt=(
                dict(selected_builder_order.get("connection_contract", {}) or {})
                if selected_builder_order is not None
                else None
            ),
        )

    if inter_layer_prompt["name"] == "no_network":
        bottom_movement = _default_inter_layer_assignment(movement_config, bottom_layer_id)
        top_movement = _default_inter_layer_assignment(movement_config, top_layer_id)
        inter_layer_logic_config = _normalize_logic_assignment_payload(None, topology="bipartite")
    else:
        if not _active_within_network_types():
            movement_config = _render_cross_only_world_settings(movement_config)
            st.session_state.network_movement_config = movement_config
        movement_cols = st.columns(2)
        with movement_cols[0]:
            bottom_movement = _render_inter_layer_movement_assignment_editor(
                title="Source movement",
                order_context=builder_context,
                role="bottom",
                layer_id=bottom_layer_id,
                movement_config=movement_config,
                disabled=False,
                initial_assignment=(
                    dict(selected_builder_order.get("bottom_movement", {}) or {})
                    if selected_builder_order is not None
                    else None
                ),
            )
        with movement_cols[1]:
            top_movement = _render_inter_layer_movement_assignment_editor(
                title="Target movement",
                order_context=builder_context,
                role="top",
                layer_id=top_layer_id,
                movement_config=movement_config,
                disabled=False,
                initial_assignment=(
                    dict(selected_builder_order.get("top_movement", {}) or {})
                    if selected_builder_order is not None
                    else None
                ),
            )
        with st.container(border=True):
            inter_layer_logic_config = _render_logic_editor(
                title="Stopping rule",
                context_key=f"inter_layer_{builder_context}",
                topology="bipartite",
                logic_config=(
                    dict(selected_builder_order.get("logic_config", {}) or {})
                    if selected_builder_order is not None
                    else None
                ),
                disabled=False,
            )
    def _save_connection() -> None:
        if (
            inter_layer_prompt["name"] == "custom"
            and not str(inter_layer_prompt["editable_content"] or "").strip()
        ):
            st.caption(
                f":red[{bottom_layer_id} → {top_layer_id}: required connection criteria cannot be empty.]"
            )
        else:
            existing_orders.append(
                {
                    "order_id": _next_inter_layer_order_id(existing_orders),
                    "bottom_layer_id": bottom_layer_id,
                    "top_layer_id": top_layer_id,
                    "bottom_movement": _normalize_inter_layer_assignment_payload(bottom_movement),
                    "top_movement": _normalize_inter_layer_assignment_payload(top_movement),
                    "logic_config": _normalize_logic_assignment_payload(
                        inter_layer_logic_config,
                        topology="bipartite",
                    ),
                    "connection_contract": _normalize_connection_contract_payload(
                        inter_layer_prompt
                    ),
                }
            )
            st.session_state.network_inter_layer_orders_config = {
                "orders": existing_orders,
                "order_count": len(existing_orders),
            }
            _clear_network_run_state()
            st.session_state.network_inter_layer_editor_open = False
            _queue_network_toast("Between-type connection saved")

    st.button(
        "Save connection",
        key="network_add_inter_layer_order_btn",
        on_click=_save_connection,
        width="stretch",
        help="Save this source/target connection independently of the within-type rules.",
    )

    preview_payload = None
    selected_preview_order = None
    if (inter_layer_prompt["name"] != "no_network"
            and bottom_layer_id and top_layer_id and bottom_layer_id != top_layer_id):
        selected_preview_order = NETWORK_SANDBOX.InterLayerOrderSpec(
            order_id="preview_order",
            bottom_layer_id=bottom_layer_id,
            top_layer_id=top_layer_id,
            bottom_movement=NETWORK_SANDBOX.MovementAssignmentSpec(
                module_id=str(bottom_movement["module_id"]),
                params=dict(bottom_movement.get("params", {}) or {}),
            ),
            top_movement=NETWORK_SANDBOX.MovementAssignmentSpec(
                module_id=str(top_movement["module_id"]),
                params=dict(top_movement.get("params", {}) or {}),
            ),
            logic_config=_normalize_logic_assignment_payload(
                inter_layer_logic_config,
                topology="bipartite",
            ),
            connection_contract=NETWORK_SANDBOX.ConnectionContractSpec(
                **_normalize_connection_contract_payload(inter_layer_prompt)
            ),
        )
    if selected_preview_order is not None:
        try:
            preview_seed = _stable_preview_seed(movement_config.get("seed"))
            preview_payload = _build_inter_layer_order_preview_payload(
                validation,
                movement_config,
                selected_preview_order,
                preview_seed,
            )
        except Exception as exc:
            st.session_state.network_inter_layer_preview_payload = None
            st.error(f"Unable to render shared-order preview: {exc}")
        else:
            st.session_state.network_inter_layer_preview_payload = preview_payload
            with st.expander("Preview shared movement", expanded=False):
                _render_shared_order_preview(preview_payload)



def render_network_inter_layer_orders_config() -> dict[str, Any] | None:
    ensure_llm_session_state()
    if not bool(st.session_state.get("network_movement_locked", False)):
        return None

    movement_config = dict(st.session_state.get("network_movement_config", {}))
    validation = st.session_state.get("network_csv_validation")
    if not movement_config or validation is None or not validation.get("valid"):
        return None

    orders_locked = bool(st.session_state.get("network_inter_layer_orders_locked", False))
    working_config = dict(st.session_state.get("network_inter_layer_orders_config", {}) or {})
    existing_orders = [
        _normalize_inter_layer_order_payload(dict(order), movement_config)
        for order in list(working_config.get("orders", []) or [])
    ]
    agent_types = list(dict.fromkeys(_ordered_participating_types(validation["dataframe"])))

    if orders_locked:
        _render_section_header("Between-type connections", badge="Locked")
        if existing_orders:
            st.badge(
                f"{len(existing_orders)} saved connection{'s' if len(existing_orders) != 1 else ''}",
                icon=":material/lan:",
                color="green",
            )
            st.dataframe(
                pd.DataFrame(_between_type_order_rows(existing_orders)),
                hide_index=True,
                width="stretch",
                column_config={
                    "Connection": st.column_config.TextColumn(
                        help="The source agent type and target agent type for this connection."
                    ),
                    "Connection rule": st.column_config.TextColumn(
                        help="How source/target encounters become connections."
                    ),
                    "Stop when": st.column_config.TextColumn(
                        help="The network condition that ends this shared movement run."
                    ),
                },
            )
        else:
            st.markdown("**Between-type connections: None**")

        if st.button(
            "Edit between-type connections",
            key="unlock_inter_layer_orders_btn",
            width="stretch",
            disabled=bool(st.session_state.get("network_headless_active", False)),
            help="Editing between-type connections clears current Network Builder results.",
        ):
            _reset_network_inter_layer_state()
            st.rerun()
        _render_network_run_interface()
        return copy.deepcopy(working_config)

    _render_section_header("Between-type connections")

    if len(agent_types) < 2:
        st.badge("Not applicable", icon=":material/block:", color="gray")
        st.caption("At least two agent types are needed for a between-type connection.")

        def _lock_empty_inter_layer_orders() -> None:
            st.session_state.network_inter_layer_orders_locked = True
            st.session_state.network_inter_layer_orders_config = {
                "orders": [],
                "order_count": 0,
            }
            _clear_network_run_state()
            _queue_network_toast("Between-type connections locked", ":material/lock:")

        st.button(
            "Continue without between-type connections",
            key="lock_empty_inter_layer_orders_btn",
            on_click=_lock_empty_inter_layer_orders,
            width="stretch",
            help="Continue with the saved within-type rules.",
        )
        return None

    if not existing_orders and st.button(
        "Continue without between-type connections",
        key="continue_without_inter_layer_orders_btn", width="stretch",
    ):
        st.session_state.network_inter_layer_orders_config = {"orders": [], "order_count": 0}
        st.session_state.network_inter_layer_orders_locked = True
        _clear_network_run_state()
        st.rerun()

    if st.button("Add connection", key="network_open_inter_layer_editor_btn", width="stretch"):
        st.session_state.network_inter_layer_editor_open = True
        st.rerun()
    if st.session_state.get("network_inter_layer_editor_open", False):
        _render_inter_layer_order_editor(validation, movement_config, existing_orders, agent_types)

    if existing_orders:
        st.markdown("**Saved connections**")
        st.dataframe(
            pd.DataFrame(_between_type_order_rows(existing_orders)),
            hide_index=True,
            width="stretch",
        )
        removal_options = [str(order["order_id"]) for order in existing_orders]
        remove_cols = st.columns([4, 1])
        with remove_cols[0]:
            removal_id = str(
                st.selectbox(
                    "Remove a saved connection",
                    removal_options,
                    format_func=lambda order_id: next(
                        (
                            f"{index + 1}. {order['bottom_layer_id']} → {order['top_layer_id']}"
                            for index, order in enumerate(existing_orders)
                            if str(order["order_id"]) == str(order_id)
                        ),
                        str(order_id),
                    ),
                    help="Select a saved source/target connection to remove.",
                )
            )
        with remove_cols[1]:
            if st.button(
                "Remove",
                key="network_delete_inter_layer_order_btn",
                width="stretch",
            ):
                updated_orders = [
                    order for order in existing_orders
                    if str(order["order_id"]) != removal_id
                ]
                st.session_state.network_inter_layer_orders_config = {
                    "orders": updated_orders,
                    "order_count": len(updated_orders),
                }
                _clear_network_run_state()
                st.rerun()

    lock_payload = {
        "orders": existing_orders,
        "order_count": len(existing_orders),
    }

    def _lock_inter_layer_orders() -> None:
        st.session_state.network_inter_layer_orders_locked = True
        st.session_state.network_inter_layer_orders_config = lock_payload
        _clear_network_run_state()
        _queue_network_toast("Between-type connections locked", ":material/lock:")

    st.button(
        "Lock between-type connections",
        key="lock_inter_layer_orders_btn",
        on_click=_lock_inter_layer_orders,
        width="stretch",
        help="Lock the saved list. An empty list builds only within-type networks.",
    )
    return None



 




if __name__ == "__main__":
    if not bool(st.session_state.get("pre_simulation:hosted", False)):
        st.set_page_config(layout="wide")

    ensure_llm_session_state()
    render_project_workspace()




 
