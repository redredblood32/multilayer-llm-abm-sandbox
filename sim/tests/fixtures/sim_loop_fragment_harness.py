from __future__ import annotations

import streamlit as st

from simulation_engine.interface_designs.sim_loop_config import (
    SimLoopAgentContent,
    SimLoopBlockContent,
    SimLoopContent,
    render_sim_loop_config,
)


st.session_state["sim_loop_fragment_harness_full_runs"] = int(
    st.session_state.get("sim_loop_fragment_harness_full_runs", 0)
) + 1

st.session_state.setdefault("is_network_locked", True)
st.session_state.setdefault("abm_design_locked", True)
st.session_state.setdefault("lifecycle_locked", True)
st.session_state.setdefault("exposure_locked", True)
st.session_state.setdefault("llm_locked", True)
st.session_state.setdefault("provider_locked", True)

content = SimLoopContent(
    blocks=(
        SimLoopBlockContent(
            "cluster-1",
            "cluster",
            ("agent-1", "agent-2", "agent-3"),
        ),
        SimLoopBlockContent("generator-1", "generator"),
        SimLoopBlockContent("generator-2", "generator"),
    ),
    agents=(
        SimLoopAgentContent("agent-1", (1,), "citizen"),
        SimLoopAgentContent("agent-2", (2,), "analyst"),
        SimLoopAgentContent("agent-3", (1, 2), "citizen"),
    ),
    lifecycle_colors=("red", "blue"),
    execution_options=("cluster-1", "generator-1", "generator-2"),
)

st.caption(
    "Full application runs: "
    f"{st.session_state['sim_loop_fragment_harness_full_runs']}"
)
render_sim_loop_config(
    content,
    llm_locked=bool(st.session_state.llm_locked),
    provider_locked=bool(st.session_state.provider_locked),
)

if st.session_state.llm_locked and st.session_state.sim_loop_locked:
    st.success("Run section available")
