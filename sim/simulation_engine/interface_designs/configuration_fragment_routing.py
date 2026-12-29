"""Route configuration commits without changing independent editor reruns.

Named reruns belong to widget callbacks. Inline transactions reconcile their
widgets first, then ask the enclosing owner for one final synchronization pass.
Standalone panels and unexpected independent invalidations retain an app barrier.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterator

import streamlit as st
from simulation_engine.interface_designs.lock_flow import runtime_authoring_context
from streamlit.runtime.scriptrunner import get_script_run_ctx


CONFIGURATION_FRAGMENT_KEY = "simulation_configuration"
_OWNER: ContextVar[str | None] = ContextVar("configuration_render_owner", default=None)
_REFRESH_KEY = "_simulation_configuration_refresh_requested"
_ACTION_KEY = "_simulation_configuration_action"


def route_configuration_event(
    fragment_key: str, action_key: str | None = None, *, rerun_target: str | None = None,
) -> None:
    """Widget callback: replay the interaction in the named parent."""
    if action_key is not None:
        st.session_state[_ACTION_KEY] = (fragment_key, action_key)
    st.rerun(rerun_target or fragment_key)


def configuration_event_kwargs(fragment_key: str | None, action_key: str) -> dict:
    """Preserve callback-free standalone buttons when no owner was supplied."""
    if fragment_key is None:
        return {}
    return {"on_click": route_configuration_event, "args": (fragment_key, action_key)}


def configuration_action_triggered(clicked: bool, action_key: str, *, allowed: bool = True) -> bool:
    """Consume the callback intent after the editor reconciles current inputs.

    Streamlit's named callback rerun resets button trigger values. Carry only
    the action identity, never an old draft; recheck availability at consumption.
    """
    pending = st.session_state.get(_ACTION_KEY)
    if pending == (_OWNER.get(), action_key) and _OWNER.get() is not None:
        del st.session_state[_ACTION_KEY]
        return allowed
    return bool(clicked and allowed)


@contextmanager
def configuration_render_context(fragment_key: str, *, check_idle=None) -> Iterator[None]:
    token = _OWNER.set(fragment_key)
    try:
        if check_idle is None:
            yield
        else:
            with runtime_authoring_context(check_idle):
                yield
    finally:
        pending = st.session_state.get(_ACTION_KEY)
        if pending and pending[0] == fragment_key:
            # A hidden/invalidated panel must never replay this action later.
            del st.session_state[_ACTION_KEY]
        _OWNER.reset(token)


def request_configuration_refresh(
    fragment_key: str | None, *, parent_fragment_key: str | None = None,
) -> None:
    """Called after an inline commit, never from a widget callback."""
    if parent_fragment_key is not None:
        # A callback deliberately reran that parent, which will consume this
        # after the nested role workspace returns. The child is not itself in
        # the rerun queue and cannot use a fragment-scoped rerun here.
        st.session_state[_REFRESH_KEY] = parent_fragment_key
        return
    if fragment_key is not None and _OWNER.get() == fragment_key:
        st.session_state[_REFRESH_KEY] = fragment_key
    else:
        st.rerun()


def flush_configuration_refresh() -> None:
    """Call in the owner after a child returns, so the scope is the parent."""
    if not _OWNER.get():
        raise RuntimeError("Configuration refresh must be consumed by its owner")
    if st.session_state.get(_REFRESH_KEY) != _OWNER.get():
        return
    del st.session_state[_REFRESH_KEY]
    context = get_script_run_ctx(suppress_warning=True)
    fragment_run = bool(context and context.fragment_ids_this_run)
    st.rerun(scope="fragment" if fragment_run else "app")
