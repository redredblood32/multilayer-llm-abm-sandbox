from __future__ import annotations

import streamlit as st

from simulation_engine.interface_designs.abm_grid_design_section import (
    MANUAL_ABM_MODE,
    render_abm_design_section,
)
from simulation_engine.interface_designs.cross_layer_plotly_editor import (
    StreamlitFlowNode,
    layer_container,
)


st.session_state["abm_fragment_harness_full_runs"] = int(
    st.session_state.get("abm_fragment_harness_full_runs", 0)
) + 1

st.session_state.setdefault(
    "layer_",
    [
        layer_container(
            layer_id=1,
            layer_key="layer-1",
            layer_label="Layer 1",
            nodes=[StreamlitFlowNode(id="agent-1")],
        )
    ],
)
st.session_state.setdefault(
    "agent_descriptors",
    {
        "agent-1": {
            "id": "agent-1",
            "type": "agent",
            "agent_type": "Resident",
        }
    },
)
st.session_state.setdefault("generator_descriptors", {})
st.session_state.setdefault("grid_subgrid_size", (8, 4))
st.session_state.setdefault("simulation_type", "Bushfires")
st.session_state.setdefault("grid_lock", False)
st.session_state.setdefault("locked_grid_size", None)
st.session_state.setdefault("locked_subgrid_size", None)
st.session_state.setdefault("locked_simulation_type", None)
st.session_state.setdefault("abm_authoring_mode", MANUAL_ABM_MODE)
st.session_state.setdefault("abm_design_locked", False)
st.session_state.setdefault("locked_abm_payload", None)
st.session_state.setdefault("abm_lock_error", None)
st.session_state.setdefault("decision_points", [{"id": "dp-1", "name": "Decision point 1"}])
st.session_state.setdefault("dp_colors", {})
st.session_state.setdefault("dp_is_saved", {})
st.session_state.setdefault("lifecycle_locked", False)
st.session_state.setdefault("lifecycle_locked_payload", None)
st.session_state.setdefault("lifecycle_rule_rows", [])
st.session_state.setdefault("lifecycle_rule_source_signature", None)
st.session_state.setdefault("exposure_locked", False)
st.session_state.setdefault("exposure_locked_payload", None)
st.session_state.setdefault("llm_locked", False)
st.session_state.setdefault("provider_locked", False)
st.session_state.setdefault("sim_loop_locked", False)
st.session_state.setdefault(
    "sim_engine_llm_configuration",
    {"generator": {}, "agent": {}, "all_locked": False},
)

render_abm_design_section()
