"""Dashboard-owned session keys; embedding never resets host state."""
PREFIX = "emergence_dashboard:"

def key(name):
    return name if name.startswith(PREFIX) else PREFIX + name

def reset_owned(state):
    for name in list(state):
        if isinstance(name, str) and name.startswith(PREFIX):
            del state[name]


def reduce_reader(previous, event, scope, graphs):
    """Commit graph-scoped zoom independently of temporary flag focus.

    A flag may also commit an interrupted zoom when it carries a full snapshot. Empty history is a committed
    reset, and late events from any former population are ignored.
    """
    from .emergence.flow import constraints
    previous = previous if isinstance(previous, dict) and previous.get('scope') == scope else {
        'scope': scope, 'zoom': None, 'flag': None, 'seen': None, 'compare': False}
    result = dict(previous, compare=False)
    if not isinstance(event, dict) or event.get('scope') != scope or event.get('id') not in graphs:
        return result
    event_sequence = event.get('seq')
    last_sequence = previous.get('last_sequence')
    if event_sequence is not None:
        from math import isfinite
        if isinstance(event_sequence, bool) or not isinstance(event_sequence, (int, float)) or not isfinite(event_sequence):
            return result
        if last_sequence is not None and event_sequence <= last_sequence:
            return result
    sequence = (event['id'], event.get('seq', event.get('nonce')), repr(event))
    if previous.get('seen') == sequence:
        return result
    if event_sequence is not None:
        result['last_sequence'] = event_sequence
    result['seen'] = sequence
    if event.get('flag') is not None:
        result['flag'] = dict(id=event['id'], key=event['flag'], event=sequence)
    elif event.get('compare'):
        result['compare'] = True
    if not event.get('compare') and isinstance(event.get('zoom'), list) and event.get('view') in ('source', 'theme'):
        try:
            constraints(event['zoom'])
        except (TypeError, ValueError, KeyError):
            return result
        result['zoom'] = {name: event[name] for name in ('id', 'scope', 'view', 'zoom')}
    return result
