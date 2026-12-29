from __future__ import annotations

import streamlit as st

from simulation_engine.interface_designs.exposure_ui import (
    ensure_exposure_design_state,
    render_exposure_design_section,
)
from simulation_engine.interface_designs.lifecycle_config_section import (
    render_lifecycle_configuration_section,
)


st.session_state["lifecycle_exposure_harness_full_runs"] = int(
    st.session_state.get("lifecycle_exposure_harness_full_runs", 0)
) + 1
st.session_state.setdefault("abm_design_locked", True)
st.session_state.setdefault("is_network_locked", True)
st.session_state.setdefault(
    "locked_abm_payload",
    {"dp_colors": {"dp-1": {"subgrid-1": "red"}}},
)
st.session_state.setdefault(
    "agent_descriptors",
    {
        "resident-1": {
            "id": "resident-1",
            "agent_type": "resident",
            "profile": {"age": 72, "district": "north"},
        },
        "responder-1": {
            "id": "responder-1",
            "agent_type": "responder",
            "profile": {"age": 35, "rank": "captain"},
        },
    },
)
st.session_state.setdefault(
    "generator_descriptors",
    {"generator-1": {"id": "generator-1"}},
)
st.session_state.setdefault(
    "signaling_payload_batch",
    [
        {
            "layer_id": 1,
            "element_id": "responder-1",
            "element": "responder-1",
            "element_type": "Agent",
            "task_type": "ADD",
            "element_connections": [
                {
                    "element_id": "resident-1",
                    "element": "resident-1",
                    "element_type": "Agent",
                }
            ],
        },
        {
            "layer_id": 1,
            "element_id": "generator-1",
            "element": "generator-1",
            "element_type": "Generator",
            "task_type": "ADD",
            "element_connections": [
                {
                    "element_id": "resident-1",
                    "element": "resident-1",
                    "element_type": "Agent",
                }
            ],
        },
    ],
)
st.session_state.setdefault("lifecycle_locked", False)
st.session_state.setdefault("lifecycle_locked_payload", None)
st.session_state.setdefault("lifecycle_rule_rows", [])
st.session_state.setdefault("lifecycle_rule_source_signature", None)
st.session_state.setdefault("lifecycle_lock_error", None)
st.session_state.setdefault("sim_loop_locked", False)
ensure_exposure_design_state()

st.caption(
    "Full application runs: "
    f"{st.session_state['lifecycle_exposure_harness_full_runs']}"
)
with st.container(key="lifecycle_exposure_workspace"):
    lifecycle_column, exposure_column = st.columns([1, 1], gap="large")
    with lifecycle_column:
        render_lifecycle_configuration_section()
    with exposure_column:
        render_exposure_design_section()

if st.session_state.lifecycle_locked and st.session_state.exposure_locked:
    st.success("Simulation Loop available")
