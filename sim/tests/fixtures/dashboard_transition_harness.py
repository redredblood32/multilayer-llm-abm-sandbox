"""Minimal delayed-render harness for the dashboard waiting surface.

Delays and injected failures live only here. The harness drives the real
dashboard_transition_view with a fragment shaped like the Preview shell: a
visible tab row above the shared workspace wrapper.
"""
import os
import time

import streamlit as st

from simulation_engine.interface_designs import dashboard_transition_view as transition

DELAY = float(os.environ.get('DASHBOARD_TRANSITION_DELAY', '3'))
ROUTES = (('Fast', None), ('Slow', None), ('Broken', None))
st.session_state.setdefault('harness_route', ROUTES[0])
st.session_state.setdefault('harness_renders', {})


def _select(destination, previous=None, force=False):
    source = st.session_state['harness_route']
    st.session_state['harness_route'] = destination
    transition.request(st.session_state, previous or source, destination, force=force)
    st.rerun('dashboard_transition_harness')


def _open_route(target, previous):
    _select(target, previous, True)


def _destination():
    name = st.session_state['harness_route'][0]
    counts = st.session_state['harness_renders']
    counts[name] = counts.get(name, 0) + 1
    # Lets tests see whether this render ran beneath the cover.
    pending = st.session_state.get(transition.STATE_KEY) or {}
    st.session_state.setdefault('harness_phases', []).append((name, pending.get('phase')))
    st.subheader(f'{name} destination')
    st.text_input('Destination field', key=f'harness_field_{name}')
    if name in ('Slow', 'Broken'):
        for step in range(3):
            st.button(f'{name} control {step}', key=f'harness_{name}_{step}')
            time.sleep(DELAY / 3)
    if name == 'Broken':
        raise ValueError('Injected harness failure')
    st.caption(f'Rendered {counts[name]} time(s).')


@st.fragment(key='dashboard_transition_harness')
def workspace():
    st.markdown(transition.WORKSPACE_CSS, unsafe_allow_html=True)
    with st.container(horizontal=True, key='harness_navigation'):
        for route in ROUTES:
            st.button(route[0], key='harness_tab_' + route[0],
                      type='primary' if route == st.session_state['harness_route'] else 'secondary',
                      on_click=_select, args=(route,))
    transition.render_workspace(st.session_state, st.session_state['harness_route'], _destination,
                                label=lambda route: route[0], open_route=_open_route)


st.markdown('<style>.stApp{background:#000;color:#f5f5f5}</style>', unsafe_allow_html=True)
st.title('Transition harness')
workspace()
