"""Mounted Preview execution workspace for the three-column split tests.

Stubs replace only the injected navigation/synchronize callbacks; the
workspace fragment itself runs with its native owners, gates and guards.
"""
from __future__ import annotations

import streamlit as st

from simulation_engine.interface_designs import execution_workspace_view as workspace
from simulation_engine.interface_designs.sim_loop_config import (
    SimLoopAgentContent,
    SimLoopBlockContent,
    SimLoopContent,
)

st.session_state["execution_split_harness_runs"] = int(
    st.session_state.get("execution_split_harness_runs", 0)
) + 1

for key in ("is_network_locked", "abm_design_locked", "llm_locked",
            "provider_locked", "exposure_locked", "lifecycle_locked"):
    st.session_state.setdefault(key, True)
st.session_state.setdefault("simulation_dashboard_layout", "Preview")

content = SimLoopContent(
    blocks=(
        SimLoopBlockContent("agent-1", "agent", ("agent-1",)),
        SimLoopBlockContent("cluster-1", "cluster", ("agent-2", "agent-3")),
        SimLoopBlockContent("generator-1", "generator", ()),
        SimLoopBlockContent("generator-2", "generator", ()),
    ),
    agents=(
        SimLoopAgentContent("agent-1", (1,), "citizen"),
        SimLoopAgentContent("agent-2", (1,), "citizen"),
        SimLoopAgentContent("agent-3", (2,), "analyst"),
    ),
    lifecycle_colors=("red", "blue"),
    execution_options=("agent-1", "cluster-1", "generator-1", "generator-2"),
)

workspace.render_execution_workspace(
    content,
    navigation=lambda: None,
    synchronize=lambda: None,
    configuration_fragment_key=None,
)
