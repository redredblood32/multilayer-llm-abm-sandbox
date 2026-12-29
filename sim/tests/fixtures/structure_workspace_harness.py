"""Mounted execution workspace over fixture content for structure tests.

``STRUCTURE_HARNESS_FIXTURE`` selects ``walkthrough`` (E1-E8 Generators) or
``mixed`` (Generators, Agents A1-A4 and cluster C1). Only navigation and
synchronization are stubs.
"""
from __future__ import annotations

import os

import streamlit as st

from simulation_engine.interface_designs import execution_workspace_view as workspace
from simulation_engine.interface_designs.sim_loop_config import (
    SimLoopAgentContent,
    SimLoopBlockContent,
    SimLoopContent,
)

for key in ("is_network_locked", "abm_design_locked", "llm_locked",
            "provider_locked", "exposure_locked", "lifecycle_locked"):
    st.session_state.setdefault(key, True)
# The network lock writes its route batch; the fixture network has no routes.
st.session_state.setdefault("signaling_payload_batch", [])
st.session_state.setdefault("simulation_dashboard_layout", "Preview")
st.session_state.setdefault("active_simulation_project_id", "fixture")
st.session_state.setdefault("active_run_id", "run-1")

fixture = os.environ.get("STRUCTURE_HARNESS_FIXTURE", "walkthrough")
generators = [SimLoopBlockContent(f"E{i}", "generator", ()) for i in range(1, 9)]
if fixture == "mixed":
    blocks = (
        *generators[:2],
        SimLoopBlockContent("C1", "cluster", ("A1", "A2")),
        SimLoopBlockContent("A3", "agent", ("A3",)),
        SimLoopBlockContent("A4", "agent", ("A4",)),
    )
    agents = (
        SimLoopAgentContent("A1", (1,), "citizen"),
        SimLoopAgentContent("A2", (1,), "citizen"),
        SimLoopAgentContent("A3", (2,), "analyst"),
        SimLoopAgentContent("A4", (2,), "citizen"),
    )
else:
    blocks, agents = tuple(generators), ()
content = SimLoopContent(
    blocks=blocks, agents=agents, lifecycle_colors=("red", "blue"),
    execution_options=tuple(block.block_id for block in blocks),
)

workspace.render_execution_workspace(
    content, navigation=lambda: None, synchronize=lambda: None,
    configuration_fragment_key=None,
)
