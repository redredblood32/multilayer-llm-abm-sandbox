"""Stable identity for JSON scalar agents and recorded evidence items.

Tokens intentionally match the production measurement view. Raw values and human
labels remain available, but must never be used as dictionary identity keys.
"""
import json
from collections import Counter
from collections.abc import Mapping


def typed_identity_token(value):
    if isinstance(value, (Mapping, list, tuple)) or value is None:
        raise ValueError('Agent IDs must be non-null JSON scalars')
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError('Agent IDs must be finite JSON scalars') from exc
    return f'{type(value).__name__}:{encoded}'


def display_identity(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def agent_token(value):
    if isinstance(value, Mapping):
        return value.get('agent_token') or typed_identity_token(value['agent'])
    return typed_identity_token(value)


def same_identity(a, b):
    return typed_identity_token(a) == typed_identity_token(b)


def is_identity_token(value):
    if not isinstance(value, str) or ':' not in value:
        return False
    try:
        return typed_identity_token(json.loads(value.partition(':')[2])) == value
    except (ValueError, TypeError):
        return False


def sorted_agents(values):
    """Distinct raw agents ordered by display label, then by typed token."""
    by_token = {typed_identity_token(v): v for v in values}
    return sorted(by_token.values(), key=lambda v: (display_identity(v), typed_identity_token(v)))


def picker_labels(values):
    values = sorted_agents(values)
    counts = Counter(display_identity(v) for v in values)
    return {typed_identity_token(v): display_identity(v) +
            (f' [{type(v).__name__}]' if counts[display_identity(v)] > 1 else '')
            for v in values}


def semantic_item_key(step):
    """Full item identity; compact display labels must never enter this key."""
    text = step.get('text') or ''
    if step.get('family') == 'Profile' and ': ' in text:
        return text.partition(': ')[0]
    sender = step.get('sender')
    if sender is not None:
        return json.dumps([typed_identity_token(sender), text], ensure_ascii=False,
                          separators=(',', ':'))
    return text or step.get('ref') or 'Unlabelled item'
