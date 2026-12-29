"""One flag page, one response index page and at most one narrative part."""
from html import escape
from itertools import groupby
from pathlib import Path

import streamlit as st

from ..views.evidence import ACTION_COLOURS, _path, _stage_table
from .store import StoreError

_component = st.components.v2.component(
    'prepared_evidence_reader', html='<div class="ep-reader"></div>',
    js=Path(__file__).with_name('reader.js').read_text(encoding='utf-8'), isolate_styles=False)


def _read_page(reader, ref, offset=0):
    page = reader.read(ref,'page')
    while page['next'] and page['offset'] + len(page['items']) <= offset:
        page = reader.next(page)
    return page


def _response_page(reader, decision, *, oid=None, offset=0):
    if oid is None and offset == 0:
        return reader.read(decision['responses'], 'page')
    directory = decision['response_index']
    while True:
        if oid is not None:
            entry = next((e for e in directory if e.get('last','') >= oid), None)
        else:
            entry = next((e for e in reversed(directory) if e['offset'] <= offset), None)
        if not entry:
            return None
        if 'branch' not in entry:
            page = reader.read(entry['ref'], 'page')
            if page['collection'] != 'responses' or page['offset'] != entry['offset']:
                raise StoreError('Invalid observation directory')
            return page
        directory = reader.read(entry['branch'], 'page')['items']


def _flag_html(groups, decision, selected):
    count = decision['flag_counts']['agents']
    out = [f'<h3 class="ep-reader-title">Flagged agents <span>({count})</span></h3>']
    if not count:
        out.append('<p>No alternative patterns were flagged for this selection.</p>')
        return ''.join(out)
    out.append('<p>These agents cited different evidence from most others who chose the same outcome, '
               'at the stage shown or across the whole argument.</p>')
    options = {o['key']:(i,o) for i,o in enumerate(decision['outcomes'])}
    for outcome, rows in groupby(groups, key=lambda row:row['outcome_key']):
        i, option = options[outcome]
        out.append(f'<div class="ep-flag-group" style="--outcome:{ACTION_COLOURS[i%len(ACTION_COLOURS)]}">'
                   f'<h4>{escape(option["label"])} <span>{option["count"]} answers</span></h4>')
        for n,(stage, items) in enumerate(groupby(rows, key=lambda row:row['stage'])):
            items = list(items)
            entries = []
            def tags(value):
                return tuple(frozenset(t) for t in value) if stage=='whole argument' else frozenset(value)
            for key,route in groupby(items, key=lambda r:r['flag_id']):
                route = list(route)
                first = route[0]
                entries.append((key,dict(comparison=stage,usual=tags(first['usual_tags']),used=tags(first['used_tags']),
                    n=first['eligible'], usual_count=first['usual_count'], recurring=first['used_count']>1,
                    population='complete arguments', answers=[r['observation_id'] for r in route],
                    agents=[r['agent_label'] for r in route])))
            table = _stage_table(dict(n=option['count']),entries,selected)
            for row in items:
                needle = 'data-answer="'+escape(row['observation_id'])+'"'
                table = table.replace(needle, 'data-origin="'+escape(row['return_key'])+'" '+needle, 1)
            if n:
                attr = ' open' if any(key==selected for key,_ in entries) else ''
                table = (f'<details data-section="{escape(outcome)}-{escape(stage)}"{attr}>'
                         f'<summary>{escape(stage.capitalize())} · {len(items)} flagged</summary>{table}</details>')
            out.append(table)
        out.append('</div>')
    return ''.join(out)


def _tags(tags):
    return ' / '.join(' + '.join(g) for g in tags) if tags and isinstance(tags[0], list) else ' + '.join(tags)


def _patterns(reader, decision, nav):
    if not decision['patterns']:
        return ''
    if not nav.get('compare'):
        return '<button data-action="compare">▸ Compare all stages</button>'
    page = _read_page(reader,decision['patterns'],nav.get('pattern_offset',0))
    rows = page['items']
    groups = {r['outcome_key'] for r in rows}
    columns = [o for o in decision['outcomes'] if o['key'] in groups]
    out = ['<button data-action="compare">▾ Compare all stages</button>',
           '<div class="ep-comparison" tabindex="0"><table><thead><tr><th>Outcome</th>']
    out.extend(f'<th>{escape(o["label"])}</th>' for o in columns)
    out.append('</tr></thead><tbody>')
    for name in ('opening','supporting','closing','whole argument'):
        out.append(f'<tr><th>{name.capitalize()}</th>')
        for col in columns:
            pos = next((i for i,r in enumerate(rows) if r['stage']==name and r['outcome_key']==col['key']),None)
            if pos is None:
                out.append('<td>On another page</td>')
                continue
            if not rows[pos]['eligible']:
                out.append('<td>No classifiable answers</td>')
                continue
            row = rows[pos]
            title = 'Tied patterns' if row['tied'] else _tags(row['top_tags'])
            out.append(f'<td><button data-action="pattern" data-id="{pos}">{escape(title)} '
                       f'{row["top_count"]} of {row["eligible"]}</button><small>{escape(row["status"].capitalize())}</small>')
            if nav.get('pattern')==str(pos):
                detail = _read_page(reader,row['alternatives'],nav.get('alternative_offset',0))
                for alt in detail['items']:
                    label = alt['item'] if 'item' in alt else _tags(alt['tags'])
                    out.append(f'<p>{escape(label)} · {alt["count"]}</p>')
                out.append(_pager(detail,'alternative'))
                out.append(f'<small>At 50% · {escape(row["at_50"])}<br>At 70% · {escape(row["at_70"])}</small>')
            out.append('</td>')
        out.append('</tr>')
    return ''.join(out)+'</tbody></table></div>'+_pager(page,'pattern')


def _pager(page,kind):
    start, end, total = page['offset'], page['offset']+len(page['items']), page['total']
    if start==0 and end==total:
        return ''
    prior = f'<button data-action="{kind}_offset" data-id="{start-1}">← Previous</button>' if start else ''
    after = f'<button data-action="{kind}_offset" data-id="{end}">Next →</button>' if end<total else ''
    return f'<div class="ep-pages">{prior} <span>{start+1}–{end} of {total}</span> {after}</div>'


def _record(reader, row, nav, labels):
    answer = reader.read(row['answer'], 'answer')
    for _ in range(nav.get('part',0)):
        if not answer['next']:
            break
        answer=reader.next(answer)
    if answer['observation_id']!=row['observation_id'] or answer['agent_token']!=row['agent_token']:
        raise StoreError('Observation and answer identities disagree')
    path = dict(id=row['observation_id'], agent=row['agent_label'], agent_label=row['agent_label'],
                agent_token=row['agent_token'], action_label=labels.get(row['outcome_key']),
                steps=[dict(s, why=s['contribution']) for s in answer['steps']],
                story=answer['story'], story_status=answer['story_status'], answer=answer['answer'])
    markup = _path(path).replace('<details class="ep-path"', '<details open class="ep-path ep-current"',1)
    if not markup.startswith('<details'):
        markup = ('<details open class="ep-path ep-current"><summary>'+escape(row['agent_label'])+'</summary>'
                  '<p>No answer or evidence was recorded.</p></details>')
    part = answer['part']
    prior = f'<button data-action="part" data-id="{part-1}">← Earlier part</button>' if part else ''
    more = f'<button data-action="part" data-id="{part+1}">Next part →</button>' if answer['next'] else ''
    origin = nav.get('origin', '')
    title = 'Back to graph' if origin == 'graph' else (
        'Back to responses' if origin == 'list' or origin.startswith('list-') else 'Back to table')
    markup = markup.replace('<button type="button" class="ep-return" hidden>↑ Back to table</button>','')
    return markup.replace('</summary>',f'</summary><button class="ep-return" data-action="back">↑ {title}</button>')+prior+more


def _action(nav, event, scope):
    if not event or event.get('scope') != scope:
        return
    action, value = event.get('action'),event.get('id')
    nav['target']=''
    if action=='read':
        nav.update(oid=value,origin=event.get('origin') or 'list',target='record',part=0,revealed=False)
    elif action=='back':
        nav.update(oid=None,target=nav.pop('origin','list'))
    elif action=='reveal':
        nav.update(revealed=True,target='record')
    elif action=='compare':
        nav['compare']=not nav.get('compare')
    elif action=='pattern':
        nav.update(pattern=None if nav.get('pattern')==value else value,alternative_offset=0)
    elif action in ('part','flag_offset','response_offset','pattern_offset','alternative_offset'):
        nav[action]=max(0,int(value))
        if action=='pattern_offset':
            nav.pop('pattern',None)
        if action in ('flag_offset','response_offset'):
            nav.pop('oid',None)


def render_reader(reader, decision, graph, state, key, scope):
    nav=state.setdefault('nav',{})
    selected=state.get('flag')
    flags=_read_page(reader,decision['flags'],nav.get('flag_offset',0)) if decision['flags'] else None
    flag_rows=flags['items'] if flags else []
    markup=_flag_html(flag_rows,decision,selected)
    if flags:
        markup+=_pager(flags,'flag')
    markup+=_patterns(reader,decision,nav)
    markup+='<h3 class="ep-reader-title">Agent responses</h3>'
    labels={o['key']:o['label'] for o in decision['outcomes']}
    offset=nav.get('response_offset',0)
    indices=state.get('indices') if graph else None
    filtered=None
    if indices is not None:
        payload=graph['payload']
        records=next(iter(payload['views'].values()))['strands']['answers']
        filtered=[records[i] for i in indices if type(i) is int and 0<=i<len(records)]
        offset=(offset//25)*25
        def item(r):
            return dict(observation_id=r['id'],agent_token=payload['agent_tokens'][r['agent']],
                        agent_label=payload['detail_labels'][r['agent']],outcome_key=r['outcome'])
        page=dict(offset=offset,total=len(filtered),items=[item(r) for r in filtered[offset:offset+25]])
    else:
        page=_response_page(reader,decision,offset=offset)
    target=nav.get('oid')
    if target:
        row=next((f for f in flag_rows if f['observation_id']==target and f['return_key']==nav.get('origin')),None)
        if not row:
            found=_response_page(reader,decision,oid=target)
            row=next((r for r in (found or {}).get('items',[]) if r['observation_id']==target),None)
        if row:
            outside=filtered is not None and not any(r['id']==target for r in filtered)
            if outside and not nav.get('revealed'):
                markup+='<div class="ep-reveal">This response is outside the current filter. <button data-action="reveal">Reveal response</button></div>'
                nav['target']='outside'
            else:
                markup+=_record(reader,row,nav,labels)
    for r in page['items']:
        oid=escape(r['observation_id'])
        if r['observation_id']==target:
            continue
        markup+=(f'<div class="ep-path" data-observation-id="{oid}"><button data-action="read" data-id="{oid}" '
                 f'data-origin="list-{oid}">▸ {escape(r["agent_label"])}</button> '
                 f'<small>{escape(labels.get(r["outcome_key"],"Open answer"))}</small></div>')
    markup+=_pager(page,'response')
    action_key=key+'_actions'
    def apply():
        event=st.session_state.get(action_key,{})
        _action(nav,event.get('action'),scope)
    _component(data=dict(html=markup,scope=scope,target=nav.get('target','')),key=action_key,on_action_change=apply)
