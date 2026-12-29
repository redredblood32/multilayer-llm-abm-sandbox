from __future__ import annotations

import streamlit as st

from simulation_engine.interface_designs.lock_flow import llm_unlock_is_blocked
from simulation_engine.llm.llm_config_panel_sim_engine import (
    render_sim_engine_llm_configuration,
)
from simulation_engine.llm.llm_model_capabilities_sim_engine import (
    SIM_ENGINE_AGENT_LLM_ROLES,
    SIM_ENGINE_GENERATOR_LLM_ROLES,
    SIM_ENGINE_LLM_SCHEMA_VERSION,
)


st.session_state["llm_fragment_harness_full_runs"] = int(
    st.session_state.get("llm_fragment_harness_full_runs", 0)
) + 1
st.session_state.setdefault(
    "sim_engine_llm_configuration",
    {
        "schema_version": SIM_ENGINE_LLM_SCHEMA_VERSION,
        "generator": {
            role: None for role in SIM_ENGINE_GENERATOR_LLM_ROLES
        },
        "agent": {role: None for role in SIM_ENGINE_AGENT_LLM_ROLES},
        "all_locked": False,
    },
)
st.session_state.setdefault("llm_locked", False)
st.session_state.setdefault("provider_locked", False)
st.session_state.setdefault("is_network_locked", True)
st.session_state.setdefault("simulation_dashboard_layout", "Original")
st.session_state.setdefault("generator_descriptors", {"fixture-generator": {}})
st.session_state.setdefault("grid_lock", False)
st.session_state.setdefault("abm_design_locked", False)
st.session_state.setdefault("lifecycle_locked", False)
st.session_state.setdefault("lifecycle_locked_payload", None)
st.session_state.setdefault("exposure_locked", False)
st.session_state.setdefault("sim_loop_locked", False)

st.caption(
    f"Full application runs: {st.session_state['llm_fragment_harness_full_runs']}"
)
st.header("LLM Configuration")
render_sim_engine_llm_configuration(
    downstream_locked=llm_unlock_is_blocked(st.session_state),
)
