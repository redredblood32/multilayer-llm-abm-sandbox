from __future__ import annotations

import streamlit as st

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte


STATE_KEY = "fragment_scope_topology_state"


def _increment(key: str) -> None:
    st.session_state[key] = int(st.session_state.get(key, 0)) + 1


if STATE_KEY not in st.session_state:
    topology = pte.build_empty_topology_state()
    source = pte.add_node(topology, kind=pte.NODE_AGENT)
    target = pte.add_node(topology, kind=pte.NODE_AGENT)
    pte.add_directed_edge(topology, source.id, target.id)
    pte.add_layer(topology)
    st.session_state[STATE_KEY] = topology

_increment("fragment_scope_full_runs")
state = st.session_state[STATE_KEY]


def _commit() -> None:
    _increment("fragment_scope_commits")


@st.fragment
def _visibility_fragment() -> None:
    _increment("fragment_scope_visibility_runs")
    pte.render_layer_visibility_controls(
        st,
        state,
        key_prefix="fragment_scope",
        before_rerun=_commit,
    )


@st.fragment
def _edge_fragment() -> None:
    _increment("fragment_scope_edge_runs")
    pte.render_edge_action_controls(
        st,
        state,
        key_prefix="fragment_scope",
        before_rerun=_commit,
    )


@st.fragment
def _removal_fragment() -> None:
    _increment("fragment_scope_removal_runs")
    pte.render_removal_action_controls(
        st,
        state,
        key_prefix="fragment_scope",
        before_rerun=_commit,
    )


_visibility_fragment()
_edge_fragment()
_removal_fragment()
