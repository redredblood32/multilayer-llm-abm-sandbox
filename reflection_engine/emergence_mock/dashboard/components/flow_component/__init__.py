"""Offline evidence flow. UI modes stay in the browser; selections alone rerun Python."""
from pathlib import Path

from streamlit.components.v1 import declare_component

from ...emergence.labels import short, state_label
from ...state import key as state_key

_component = declare_component('evidence_flow', path=str(Path(__file__).parent / 'frontend'))


def evidence_flow(payload: dict, *, compare: bool = False, key: str = 'evidence_flow', focus=None, flags=None) -> dict | None:
    # A single JSON record avoids Streamlit's per-argument dataframe detection.
    record = dict(payload=payload, compare=compare, focus=focus, flags=flags)
    return _component(records=(record,), key=state_key(key), default=None)


def excerpts_for(paths):
    """One short excerpt per recorded item, in source-strand order. Keep full narratives in the reader."""
    result = {}
    for path in paths:
        stages = {'framing': [], 'narrowing': [], 'decision': []}
        for step in path['steps']:
            if step.get('stage') not in stages:
                continue
            text = (state_label(step, 160) if step.get('family') in ('Network', 'Surroundings')
                    else short(step.get('text') or step.get('why') or '', 160))
            if text.endswith('…') and ' ' in text:
                text = text.rsplit(' ', 1)[0].rstrip(' ,;:') + '…'
            stages[step['stage']].append(text)
        result[path['id']] = list(stages.values())
    return result
