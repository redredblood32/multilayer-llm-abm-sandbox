"""Unified Streamlit entry point for the pre-simulation builders."""

from __future__ import annotations

import streamlit as st

from pathlib import Path

from pre_simulation.shared.project_manager.sidebar import render_project_sidebar


# pre_simulation_system.py -> presim -> repo root
_LOGO_PATH = Path(__file__).resolve().parents[1] / "logo.jpeg"
_page_config: dict[str, object] = {
    "page_title": "Pre-Simulation System",
    "layout": "wide",
}
if _LOGO_PATH.is_file():
    _page_config["page_icon"] = str(_LOGO_PATH)
st.set_page_config(**_page_config)
st.session_state["pre_simulation:hosted"] = True

_store, active_project = render_project_sidebar()

APP_ROOT = Path(__file__).resolve().parent

all_pages = {
    "profile_builder": st.Page(
        str(APP_ROOT / "pre_simulation" / "profile_builder" / "ui.py"),
        title="Profile Builder",

        default=True,
    ),
    "pathway_builder": st.Page(
        str(
            APP_ROOT
            / "pre_simulation"
            / "pathway_builder"
            / "memory_pathway_ui.py"
        ),
        title="Pathway Builder",

    ),
    "network_builder": st.Page(
        str(
            APP_ROOT
            / "pre_simulation"
            / "network_builder"
            / "interface_network_toolbox.py"
        ),
        title="Network Builder",

    ),
}

execution_lock = active_project.execution_lock or {}
locked_subsystem = str(execution_lock.get("subsystem") or "")
if locked_subsystem in all_pages:
    pages = [all_pages[locked_subsystem]]
else:
    pages = list(all_pages.values())

navigation = st.navigation(pages, position="sidebar")
navigation.run()
