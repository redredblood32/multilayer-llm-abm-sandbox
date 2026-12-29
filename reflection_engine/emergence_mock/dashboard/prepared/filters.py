"""Prepared option menus. The client can request a field and offset, never a file."""
from pathlib import Path

import streamlit as st

from ..state import key
from . import jobs
from .store import Reader, encode, require

POPULATION = ('phase', 'task', 'contacted', 'agent_token')
GROUPING = ('context', 'themes', 'evidence')
PAGE = 25
_component = st.components.v2.component(
    'prepared_filter_row', html='<div class="f45"></div>', isolate_styles=False,
    css=Path(__file__).with_suffix('.css').read_text(encoding='utf-8'),
    js=Path(__file__).with_suffix('.js').read_text(encoding='utf-8'))


def _rows(reader, ref, collection, type_id):
    page = reader.read(ref, 'page', type_id=type_id) if ref else None
    while page:
        require(page['collection'] == collection, 'Wrong filter directory')
        yield from page['items']
        page = reader.next(page)


def _choices(reader, summary, field, stage=None, source=None):
    defaults = summary['defaults']
    controls, tid = defaults['controls'], defaults['type_id']
    if field in POPULATION:
        for row in _rows(reader, summary['filters'], 'filters', tid):
            if row['field'] == field:
                yield row['value'], row['label']
    elif field == 'context':
        yield from controls['context'].items()
    elif field == 'themes':
        for row in _rows(reader, controls['themes'], 'themes', tid):
            yield row['id'], row['label']
    elif field in ('source', 'item'):
        for row in _rows(reader, controls['evidence'], 'evidence', tid):
            if row['stage'] != stage:
                continue
            if field == 'source':
                yield row['source'], row['source']
            elif row['source'] == source:
                for item in _rows(reader, row['items'], 'items', tid):
                    yield item['id'], item['label']
                return


def _menu(reader, summary, request):
    """Stop after one matching page and a lookahead, even on large publications."""
    offset = request.get('offset', 0)
    term = request.get('term', '')
    require(type(offset) is int and offset >= 0 and isinstance(term, str) and len(term) <= 500)
    options = _choices(reader, summary, request['field'], request.get('stage'), request.get('source'))
    needle = term.strip().casefold()
    matches = ((value, label) for value, label in options if needle in label.casefold())
    rows = []
    for i, entry in enumerate(matches):
        if i >= offset:
            rows.append(entry)
            if len(rows) > PAGE:
                break
    return dict(id=request['id'], rows=rows[:PAGE], more=len(rows) > PAGE, offset=offset)


def _labels(reader, summary, selected):
    """Resolve only selected labels on a remount, keeping typed IDs out of visible text."""
    labels = {}
    for field, values in selected.items():
        if field == 'evidence':
            for stage, source, item in values:
                if item:
                    labels[item] = next((label for v, label in _choices(reader, summary, 'item', stage, source)
                                         if v == item), item)
        elif field in ('agent_token', 'context', 'themes'):
            missing = set(values)
            for value, label in _choices(reader, summary, field):
                if value in missing:
                    labels[value] = label
                    missing.remove(value)
                    if not missing:
                        break
    return labels


def _changes(values, tab, controls):
    require(isinstance(values, dict) and len(encode(values)) <= jobs.SELECTION_LIMIT)
    allowed = POPULATION + (GROUPING if tab == 'cohorts' else ())
    require(values.keys() <= set(allowed))
    for field, rows in values.items():
        require(isinstance(rows, list))
        if field == 'evidence':
            require(all(isinstance(v, list) and len(v) == 3 and
                        isinstance(v[0], str) and v[0] in controls['stages'] and
                        isinstance(v[1], str) and v[1] and (v[2] is None or isinstance(v[2], str) and v[2])
                        for v in rows), 'Incomplete evidence criterion')
        else:
            require(all(isinstance(v, str) and v for v in rows))
    changes = dict(population={k: values[k] for k in POPULATION if values.get(k)})
    if tab == 'cohorts':
        changes['group_by'] = {k: values[k] for k in GROUPING if values.get(k)}
    return changes


@st.fragment
def render_filters(reader, summary, tab, desired, state):
    """Menu lookups rerun only this fragment. A committed edit reruns the host."""
    # Streamlit retains fragment arguments between searches. A fresh reader
    # keeps its per-read audit paths and continuation checks local to this page.
    reader = Reader(reader.root, reader.revision)
    scope = state['epoch']
    widget = key('toolbar_' + scope)
    controls = summary['defaults']['controls']
    selected = dict(desired['population'])
    if tab == 'cohorts':
        selected.update(desired['group_by'])
    event = st.session_state.get(widget, {}) or {}
    edit = event.get('edit')
    if edit and edit.get('scope') == scope and edit.get('seq', 0) > state.get('seq', 0):
        state['seq'] = edit['seq']
        changes = _changes(edit['values'], tab, controls)
        if any(desired[k] != v for k, v in changes.items()):
            state['edit'] = dict(scope=scope, changes=changes)
            st.rerun()
    request = event.get('browse')
    page = None
    if request and request.get('scope') == scope:
        page = _menu(reader, summary, request)
    # One JSON record. A top-level mapping makes Streamlit probe each nested
    # dictionary for dataframe support and import pandas on the first paint.
    _component(data=[dict(scope=scope, selected=selected, labels=_labels(reader, summary, selected),
                         stages=controls['stages'], populationOnly=tab != 'cohorts', page=page,
                         seq=state.get('seq', 0), pageSize=PAGE)],
               key=widget, on_browse_change=lambda: None, on_edit_change=lambda: None)
