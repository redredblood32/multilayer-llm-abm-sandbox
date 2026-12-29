"""Synthetic production Preview page for the design-window Close checks.

Runs the unmodified production interface (or the file named by
DESIGN_CLOSE_INTERFACE) with the deterministic
cluster-visibility fixture: five layers, twenty agents per cluster.
DESIGN_CLOSE_AGENTS (AppTest) or the ``agents`` query parameter (browser)
chooses the size. The page itself adds nothing but the fixture load; the
browser run adds a status marker only when DESIGN_CLOSE_BROWSER=1.
"""
import os
from pathlib import Path
import runpy
import sys

import streamlit as st

HARNESS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(HARNESS_DIR))
from cluster_visibility_benchmark import INTERFACE, synthetic_state  # noqa: E402

interface = Path(os.environ.get("DESIGN_CLOSE_INTERFACE", INTERFACE))
count = int(st.query_params.get("agents", os.environ.get("DESIGN_CLOSE_AGENTS", "40")))
if "design_close_fixture_loaded" not in st.session_state:
    st.session_state["simulation_dashboard_layout"] = "Preview"
    # The existing Close benchmark exercises interactive HTML reuse. Static
    # image reuse has a separate benchmark and can be selected explicitly.
    st.session_state.setdefault("simulation_preview_static_chart", os.environ.get("DESIGN_CLOSE_STATIC", "0") == "1")
st.session_state["design_close_full_runs"] = st.session_state.get("design_close_full_runs", 0) + 1
namespace = runpy.run_path(str(interface), run_name="__main__")
if "design_close_fixture_loaded" not in st.session_state:
    state = synthetic_state(count)
    state.selected_element_id = "agent-00001"
    namespace["_commit_plotly_topology_to_interface_state"](state, allow_empty_default=True)
    st.session_state["design_close_fixture_loaded"] = True
    st.rerun()
if os.environ.get("DESIGN_CLOSE_BROWSER") == "1":
    # Completion marker for the browser harness: present once this full run
    # reached its end, with the run counter it belongs to.
    st.markdown(
        f'<div id="design-close-run" data-run="{st.session_state["design_close_full_runs"]}"></div>',
        unsafe_allow_html=True,
    )
