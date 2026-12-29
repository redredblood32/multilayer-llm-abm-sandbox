"""Prepared decision-rule board. Only the worker opens full fitted results."""
from collections import Counter

from .sections import encoded, fingerprint, indexed_pages, page_at


def _export(writer, result, selection, index, view_key):
    from ..views.rules import export_response
    from .store import StoreError
    if (set(selection) != {'action', 'publication', 'agent_type', 'design_digest'}
            or selection['action'] != 'export'
            or selection['publication'] != index['publication']
            or selection['design_digest'] != index['design_digest']):
        raise StoreError('The export does not match the active rules publication.')
    family = selection['agent_type']
    if family is not None and (index['confirmed'] or family not in index['credited']):
        raise StoreError('The selected rule family is outside this publication scope.')
    download = export_response(result, dict(action='export', run_id=result['run_id'], agent_type=family))
    if not download:
        raise StoreError('No complete credited input functions are available for this selection.')
    # Bound each complete JSON document, including escapes and multibyte text.
    text = download['text']
    chunks = []
    start = 0
    while start < len(text):
        length = min(48000, len(text) - start)
        while len(encoded(text[start:start + length])) > 58 * 1024:
            length //= 2
        chunks.append(text[start:start + length])
        start += length
    following = None
    for part in reversed(range(len(chunks))):
        following = writer.write('export', dict(name=download['name'], part=part, parts=len(chunks),
            text=chunks[part], next=following, publication=index['publication'],
            design_digest=index['design_digest'], agent_type=family), view_key=view_key)
    return following


def build(writer, result, publication=None, query=None):
    """Freeze ordinary and independently fitted world variants through the same presenter."""
    from ..views.rules import payload
    from .store import StoreError
    model = payload(result)
    cards = model.pop('cards')
    design = result.get('provenance', {}).get('cohort_design') or {}
    confirmed = bool(design) or any('world_rules' in card for card in result['cards'])
    design_digest = design.get('design_sha256') or (fingerprint(design) if design else None)
    view_key = fingerprint([writer.revision, publication, design_digest, result['run_id']])
    credited = Counter()
    for parent in result['cards']:
        for child in parent.get('world_rules', [parent]):
            if child.get('evidence', {}).get('input_rule') == 'credited':
                decision = child['decision']
                world = ' · ' + decision['world'] if decision.get('world') else ''
                credited[decision['agent_type'] + world] += 1
    summaries, seen = [], set()
    for card in cards:
        if not card['id'] or card['id'] in seen:
            raise StoreError('Rule cards need unique cohort IDs.')
        seen.add(card['id'])
        ref = writer.write('card', card, view_key=view_key)
        keys = ('id', 'family', 'row', 'sub', 'title', 'status', 'options', 'world_badge', 'faded')
        summaries.append({k: card[k] for k in keys if k in card} | {'detail': ref})
    pages = indexed_pages(writer, 'rule_cards', summaries, view_key=view_key)
    defaults = {}
    for i, card in enumerate(cards):
        page = next(n for n, entry in enumerate(pages) if entry['offset'] + entry['count'] > i)
        if card['family'] not in defaults or card['id'] == model['selected']:
            defaults[card['family']] = dict(page=page, id=card['id'])
        if card['id'] == model['selected']:
            model['selected_page'] = page
    index = dict(model, cards=pages[0]['ref'], pages=pages, publication=publication, confirmed=confirmed,
                 design_digest=design_digest, credited=dict(credited), defaults=defaults, view_key=view_key,
                 download=None)
    selection = (query or {}).get('selection', query or {})
    if selection:
        index['download'] = _export(writer, result, selection, index, view_key)
        index['download_scope'] = selection['agent_type']
    return writer.write('rules_index', index, view_key=view_key)


def _download(reader, index):
    from .store import StoreError
    ref, part, total, name = index['download'], 0, None, None
    content = bytearray()
    while ref:
        row = reader.read(ref, 'export', view_key=index['view_key'])
        if part == 0:
            name, total = row['name'], row['parts']
        if (row['publication'] != index['publication'] or row['design_digest'] != index['design_digest']
                or row['agent_type'] != index.get('download_scope') or row['part'] != part
                or row['parts'] != total or row['name'] != name
                or part >= total or bool(row['next']) != (part + 1 < total)):
            raise StoreError('The rule export is incomplete or belongs to another publication.')
        content.extend(row['text'].encode())
        ref = row['next']
        part += 1
    return name, bytes(content)


def render(reader, ref, *, type_id=None, type_label=None, submit=None):
    import streamlit as st
    from ..components.rules_component import rules_component
    from ..state import key
    from .store import StoreError
    index = reader.read(ref, 'rules_index')
    if not index['selected']:
        st.info('No saved decision rules are available.')
        return
    scope = None if index['confirmed'] or type_label not in index['defaults'] else type_label
    default = index['defaults'].get(scope, dict(page=index['selected_page'], id=index['selected']))
    prefix = key('prepared_rules_' + fingerprint([index['view_key'], scope])[:20])
    from html import escape
    st.html(f'<h3 class="ep-distribution">{escape(index["headline"])}</h3>')
    st.caption(index['summary'] + (' · Confirmed design across all included types' if index['confirmed'] else ''))
    pages = index['pages']
    position = default['page']
    if len(pages) > 1:
        def page_name(i):
            entry = pages[i]
            return f"Menus {entry['offset'] + 1}–{entry['offset'] + entry['count']}"
        position = st.selectbox('Decision menus', range(len(pages)), index=position, format_func=page_name,
                                key=prefix + '_page')
    items = page_at(reader, pages, position, 'rule_cards', view_key=index['view_key'])
    event_key = prefix + '_board'
    event = st.session_state.get(event_key) or {}
    identity = fingerprint([index['view_key'], scope, position])
    if event.get('identity') != identity:
        event = {}
    choices = {card['id']: card for card in items}
    selected_key = prefix + '_selected'
    if event.get('action') == 'select' and event.get('id') in choices:
        st.session_state[selected_key] = event['id']
    selected = st.session_state.get(selected_key, default['id'])
    if selected not in choices:
        selected = items[0]['id']
    detail = reader.read(choices[selected]['detail'], 'card', view_key=index['view_key'])
    if detail['id'] != selected:
        raise StoreError('The selected rule card does not match its index.')
    rows = {c['row'] for c in items}
    families = {c['family'] for c in items}
    model = dict(run_id=index['run_id'], selected=selected, identity=identity,
                 export=index['export'], rows=[row for row in index['rows'] if row['key'] in rows],
                 families=[f for f in index['families'] if f['key'] in families],
                 cards=[detail if c['id'] == selected else {k: v for k, v in c.items() if k != 'detail'} for c in items])
    if scope is not None:
        count = index['credited'].get(scope, 0)
        model['export'] = dict(count=count, tip=f'Credited input functions for {scope}.')
    if index['download'] and index.get('download_scope') == scope:
        name, content = _download(reader, index)
        st.download_button('Download decision functions', content, file_name=name, mime='application/json',
                           on_click='ignore', key=prefix + '_download')
    if (event.get('action') == 'export' and event.get('nonce') != st.session_state.get(prefix + '_request')
            and model['export']['count'] and submit):
        st.session_state[prefix + '_request'] = event['nonce']
        submit('rules', dict(action='export', publication=index['publication'], agent_type=scope,
                             design_digest=index['design_digest']))
    rules_component(model=model, key=event_key, default=None)
