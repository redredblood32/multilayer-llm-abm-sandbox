"""Shared topic, hierarchy and timeline selection."""
from .state import key


def _step(value, count):
    return value if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < count else None


def _event_value(event, payload, scope):
    if not isinstance(event, dict) or event.get('payload_id') != payload['payload_id']:
        return None
    step = _step(event.get('t'), len(scope.steps))
    if step is None:
        return None
    selected, path = event.get('selected'), event.get('path') or []
    series = payload.get('series') or {}
    known = series.keys() if series else getattr(scope, 'by_node', {}).keys()
    if selected is not None and (not isinstance(selected, str) or selected not in known):
        return None
    if not isinstance(path, list) or any(not isinstance(node, str) or node not in known for node in path):
        return None
    if selected is not None and series and not series[selected]['n'][step]:
        selected = None
    return selected, step, path[-1] if path else None


def current(event, p, scope, previous=None):
    """Ignore late/malformed events and preserve durable selection on inactive tabs."""
    value = _event_value(event, p, scope)
    return value if value is not None else previous or (None, len(scope.steps)-1, None)


def shared(event, payload, scope, request=None):
    """Commit each component event once, including requests from an inactive tab."""
    import streamlit as st

    identity = payload["payload_id"]
    previous = st.session_state.get(key("selection"))
    same_payload = previous is not None and previous.get('id') == identity
    value = previous['value'] if same_payload else (None, len(scope.steps)-1, None)
    accepted = _event_value(event, payload, scope)
    if accepted is not None and event != st.session_state.get(key('plane_event')):
        value = accepted
        st.session_state[key('plane_event')] = event
    selected, step, parent = value
    if isinstance(request, dict) and request.get('payload_id') == identity:
        sequence = (identity, request.get('seq'))
        requested_step = _step(request.get('step'), len(scope.steps))
        if requested_step is not None and request.get('seq') is not None and sequence != st.session_state.get(key('time_request')):
            step = requested_step
            st.session_state[key('time_request')] = sequence
    st.session_state[key("selection")] = dict(id=identity, value=(selected, step, parent))
    return selected, step, parent
