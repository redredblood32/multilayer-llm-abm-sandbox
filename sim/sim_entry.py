"""Open Simulation Engine with its project controls in the sidebar."""

from pathlib import Path

import streamlit as st

from simulation_engine.interface_designs import project_popup

APP_ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Simulation Engine", layout="wide")
engine = st.Page(
    str(APP_ROOT / "simulation_engine" / "interface_designs" / "interface_v0.0004_1.py"),
    title="Simulation Engine",
    url_path="simulation-engine",
    default=True,
)
page = st.navigation([engine], position="hidden")
with st.sidebar:
    project_popup.render_sidebar()
st.session_state["_simulation_entry_sidebar"] = True
page.run()
