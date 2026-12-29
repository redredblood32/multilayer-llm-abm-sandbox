"""Worker projection and bounded, rectangular matrix viewport for label correlations."""
from .sections import encoded, fingerprint, indexed_pages, page_at
from .store import StoreError, require


def _tile(model, r0, r1, c0, c1, label_digest):
    return dict(r0=r0, r1=r1, c0=c0, c1=c1, label_digest=label_digest,
                **{key: [row[c0:c1] for row in model[key][r0:r1]] for key in ('both', 'phi')})


def _tiles(writer, model, size, label_digest, type_id, view_key):
    """Keep a common row/column partition, shrinking until every document fits."""
    for key in ('both', 'phi'):
        matrix = model[key]
        require(len(matrix) == size and all(len(row) == size for row in matrix), 'Invalid correlation dimensions.')
        require(all(matrix[i][j] == matrix[j][i] for i in range(size) for j in range(i)),
                'Correlation matrix is not symmetric.')
    width = 64
    while width:
        bands = [(i, min(i + width, size)) for i in range(0, size, width)]
        if all(len(encoded(_tile(model, *r, *c, label_digest))) <= 254 * 1024 for r in bands for c in bands):
            break
        width //= 2
    require(width > 0, 'A correlation cell is too large to display.')
    tiles = []
    for r in bands:
        for c in bands:
            data = _tile(model, *r, *c, label_digest)
            ref = writer.write('tile', data, type_id=type_id, view_key=view_key)
            tiles.append(dict(r0=r[0], r1=r[1], c0=c[0], c1=c[1], ref=ref))
    return tiles


def publish(writer, model, *, type_id, parent, step, time_mode, times, parents, view_key):
    """Serialize one exact analytical scope. Labels and both matrices share the same order."""
    labels = model['labels']
    size = len(labels)
    require(len({v['id'] for v in labels}) == size, 'Duplicate correlation label.')
    label_digest = fingerprint(labels)
    label_pages = indexed_pages(writer, 'correlation_labels', labels, type_id=type_id, view_key=view_key)
    parent_pages = indexed_pages(writer, 'correlation_parents', parents, type_id=type_id, view_key=view_key)
    tiles = _tiles(writer, model, size, label_digest, type_id, view_key)
    selected_parent = next((i for i, item in enumerate(parents) if item['id'] == parent), 0)
    index = dict(type_id=type_id, parent=parent, step=step, time_mode=time_mode, times=times,
                 parents=parent_pages[0]['ref'], parent_pages=parent_pages, selected_parent=selected_parent,
                 n=model['n'], agents=model['agents'], coverage=model['coverage'], labels=label_pages[0]['ref'],
                 label_pages=label_pages, tiles=tiles, size=size, label_digest=label_digest, view_key=view_key)
    return writer.write('correlation_index', index, type_id=type_id, view_key=view_key)


def build(writer, signature, type_id, filters=None, origin_rules=None, query=None):
    from .. import data
    from ..emergence import correlations
    filters, origin_rules = filters or {}, origin_rules or {}
    query = query or {}
    selection = query.get('selection', query)
    require(query.get('type_id', type_id) == type_id, 'Correlation request belongs to a different type.')
    require(set(selection) <= {'parent', 'step', 'time_mode'}, 'Unknown correlation setting.')
    scope = data.scoped(signature, type_id, filters, origin_rules)
    ladder = data.ladder_for(signature, type_id)
    mode = selection.get('time_mode', 'cumulative')
    require(mode in ('cumulative', 'instant'), 'Unknown time mode.')
    step = selection.get('step', max(0, len(scope.steps) - 1))
    require(type(step) is int and 0 <= step < max(1, len(scope.steps)), 'Invalid decision point.')
    parent = selection.get('parent')
    parents = [dict(id=key, label=node['label']) for key, node in ladder.nodes.items()
               if len(node['children']) > 1]
    parents.sort(key=lambda p: (p['label'].casefold(), p['id']))
    require(parent is None or any(p['id'] == parent for p in parents), 'Unknown parent topic.')
    model = correlations.build(scope, ladder, parent, step, mode == 'cumulative')
    timeline = data.timeline_for(signature, type_id, filters, origin_rules, {'time_mode': mode})
    view_key = fingerprint([writer.revision, type_id, filters, origin_rules, mode, parent, step])
    return publish(writer, model, type_id=type_id, parent=parent, step=step, time_mode=mode,
                   times=timeline['time']['labels'], parents=parents, view_key=view_key)


def viewport(reader, index, row, column):
    """Read only the selected matrix rectangle and its row and column labels."""
    rect = next((tile for tile in index['tiles'] if tile['r0'] == row and tile['c0'] == column), None)
    require(rect is not None, 'Missing correlation tile.')
    scope = dict(type_id=index['type_id'], view_key=index['view_key'])
    tile = reader.read(rect['ref'], 'tile', **scope)
    require(all(tile[key] == rect[key] for key in ('r0', 'r1', 'c0', 'c1'))
            and tile['label_digest'] == index['label_digest']
            and tile['r1'] <= index['size'] and tile['c1'] <= index['size'], 'Mismatched correlation tile.')
    labels = {}
    for position, page in enumerate(index['label_pages']):
        start, end = page['offset'], page['offset'] + page['count']
        if (start < tile['r1'] and end > row) or (start < tile['c1'] and end > column):
            items = page_at(reader, index['label_pages'], position, 'correlation_labels', **scope)
            labels.update(enumerate(items, start))
    try:
        rows = [labels[i] for i in range(row, tile['r1'])]
        columns = [labels[i] for i in range(column, tile['c1'])]
    except KeyError as exc:
        raise StoreError('Incomplete correlation label index.') from exc
    return dict(labels=rows, columns=columns, n=index['n'], agents=index['agents'], coverage=index['coverage'],
                both=tile['both'], phi=tile['phi'], size=index['size'])


def render(reader, ref, *, type_id=None, type_label=None, submit=None):
    import streamlit as st
    from ..components.correlation_component import correlations as correlation_view
    from ..state import key
    index = reader.read(ref, 'correlation_index', type_id=type_id)
    require(type_id is None or type_id == index['type_id'], 'Correlations belong to another agent type.')
    prefix = key('correlations_' + index['view_key'][:20])
    if not index['times']:
        st.info('No answers match this population.')
        return
    pages = index['parent_pages']
    position = next((i for i, p in enumerate(pages) if p['offset'] <= index['selected_parent']
                     < p['offset'] + p['count']), 0)
    if len(pages) > 1:
        position = st.selectbox('Topic groups', range(len(pages)), index=position,
                                format_func=lambda i: f"Topics {pages[i]['offset']+1}–{pages[i]['offset']+pages[i]['count']}",
                                key=prefix + '_topics')
    parents = page_at(reader, pages, position, 'correlation_parents', type_id=index['type_id'], view_key=index['view_key'])
    names = {None: 'All topics', **{item['id']: item['label'] for item in parents}}
    if submit:
        with st.form(prefix + '_scope', border=False):
            left, middle, right = st.columns([2, 1, 1])
            parent = left.selectbox('Compare labels within', list(names),
                                    index=list(names).index(index['parent']) if index['parent'] in names else 0,
                                    format_func=names.get, key=prefix + '_parent')
            step = middle.selectbox('Decision point', range(len(index['times'])), index=index['step'],
                                    format_func=lambda i: index['times'][i], key=prefix + '_step')
            mode = right.selectbox('Time window', ['cumulative', 'instant'], index=int(index['time_mode'] == 'instant'),
                                   format_func=lambda v: 'Up to this point' if v == 'cumulative' else 'This point only',
                                   key=prefix + '_mode')
            apply = st.form_submit_button('Apply time and topic')
        if apply and (parent, step, mode) != (index['parent'], index['step'], index['time_mode']):
            submit('correlations', dict(parent=parent, step=step, time_mode=mode))
    if index['size'] < 2:
        st.info('At least two labels are needed to compare correlations.')
        return
    bands = {tile['r0']: tile['r1'] for tile in index['tiles']}
    row = column = 0
    if len(bands) > 1:
        left, right = st.columns(2)
        def band(i):
            return f"Labels {i + 1}–{bands[i]} of {index['size']}"
        row = left.selectbox('Rows', list(bands), format_func=band, key=prefix + '_rows')
        column = right.selectbox('Columns', list(bands), format_func=band, key=prefix + '_columns')
        st.caption('Related labels are ranked within the selected columns.')
    model = viewport(reader, index, row, column)
    correlation_view(model, plane_selection=None, times=[], step=index['step'],
                     cumulative=index['time_mode'] == 'cumulative', level=names.get(index['parent']),
                     payload_id=fingerprint([index['view_key'], row, column]),
                     context=[reader.revision, index['type_id'], index['parent'], row, column])
