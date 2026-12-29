"""Shared short evidence labels for row chips and the flow's detail ladder."""
import json
import hashlib
from .identity import semantic_item_key, typed_identity_token, display_identity

from .cohorts import _question

SEPARATOR = '\u001f'
MESSAGES = {'Agent message', 'Announcement', 'Message', 'Message history'}


def short(text, limit=46):
    text = ' '.join(str(text).split()).replace(SEPARATOR, ' ')
    return text if len(text) <= limit else text[:limit - 1].rstrip(' ,;:') + '…'


def state_label(step, limit=46):
    text = step.get('text', '')
    try:
        state = json.loads(text.split(': ', 1)[1])
        if step['family'] == 'Network':
            return f"linked to {state.get('id')}" if state.get('id') else short(text, limit)
        return short(', '.join(f"{k.replace('_', ' ')}: {v}" for k, v in
                              (state.get('attributes') or {}).items()) or text, limit)
    except (IndexError, ValueError, AttributeError):
        return short(text, limit)


def evidence(step):
    """Keep the existing chip labels, including their historical length limits."""
    family, text = step['family'], step.get('text', '')
    if family in {'Earlier decision', 'Decision just made'}:
        return family
    if family in {'Surroundings', 'Network'}:
        return state_label(step)
    if family in MESSAGES and step.get('sender') is not None:
        return short(f"{step['sender']}: {text}")
    return short(text, 96 if family == 'Profile' else 46)


def _segment(value, label):
    # Compact wire identity encodes the full recorded item, never its display prefix.
    value = str(value)
    return value if value == label and SEPARATOR not in value else '__item__:' + hashlib.sha256(value.encode()).hexdigest()


def source_nodes(step):
    """Semantic hierarchy paired with independently shortened display labels."""
    family, text = step['family'], step.get('text', '')
    nodes = [(family, family)]
    item = semantic_item_key(step)
    if family == 'Profile':
        name, sep, value = text.partition(': ')
        if sep and name and value:
            nodes += [(name, name), (_segment(text, evidence(step)), evidence(step))]
        else:
            nodes.append((_segment(item, short(text, 60)), short(text, 60)))
    elif family == 'Earlier decision':
        title = _question(text)
        nodes.append((_segment(item, short(title, 60)), short(title, 60)))
    elif family in {'Surroundings', 'Network'}:
        nodes.append((_segment(item, state_label(step, 60)), state_label(step, 60)))
    elif family in MESSAGES and step.get('sender') is not None:
        sender = typed_identity_token(step['sender'])
        nodes += [(sender, 'from ' + short(display_identity(step['sender']), 60)),
                  (_segment(item, short(text, 60)), short(text, 60))]
    elif family not in {'Decision just made', 'Other'}:
        nodes.append((_segment(item, short(text, 60)), short(text, 60)))
    return tuple(nodes)


def source_path(step):
    """Coarse-to-fine semantic keys, shared with item selection and citations."""
    return tuple(key for key, _ in source_nodes(step))
