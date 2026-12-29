"""Read-only dashboard for the measurement already open in Reflection."""
from pathlib import Path
import sys

import streamlit as st

repo_root = str(Path(__file__).resolve().parents[3])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from reflection_engine.Reflection_engine_UI.navigation import register_cold_route

register_cold_route()

from reflection_engine.emergence_mock.dashboard.prepared import ui
from reflection_engine.emergence_mock.dashboard.theme import apply_theme


def main():
    st.set_page_config(page_title="Reflection Dashboard", layout="wide")
    apply_theme()
    ui.render()
    if st.session_state.get("reflection_output_run") or st.session_state.get("reflection_output_launch"):
        st.page_link("pages/3_report.py", label="Export", icon=":material/download:")
    else:
        st.page_link("reflection_landing.py", label="Start Reflection")


main()
