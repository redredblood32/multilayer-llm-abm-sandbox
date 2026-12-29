"""Worker-side cohort publications. Never imported to render a decision."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import re

from ..emergence import cohort_builder as builder, cohorts, flow, strategy
from ..emergence.identity import agent_token, picker_labels
from ..emergence.labels import short
from .sections import indexed_pages

# Leave room for the document envelope and the revision/type/view identifiers.
GRAPH_LIMIT = 250 * 1024


def _key(value):
    return sha256(builder.identity(value).encode()).hexdigest()


def _size(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode())


def _natural(text):
    return tuple(int(s) if s.isdigit() else s for s in re.split(r'(\d+)', text))


def _tags(pattern):
    if pattern is None:
        return []
    return sorted(pattern) if isinstance(pattern, frozenset) else [sorted(tags) for tags in pattern]


def _all(reader, ref):
    page = reader.read(ref, 'page') if ref else None
    while page:
        yield from page['items']
        page = reader.next(page)


def validate_selection(reader, summary, selection):
    """Reject foreign IDs before queueing a request against an existing scope."""
    if not selection:
        return
    group_id = selection.get('cohort_id') or summary.get('selection', {}).get('cohort_id')
    group = next((g for g in _all(reader, summary['cohorts']) if g['cohort_id'] == group_id), None)
    if not group:
        raise ValueError('Unknown cohort')
    token = selection.get('agent_token')
    if token and not any(m['agent_token'] == token for m in _all(reader, group['members'])):
        raise ValueError('Agent not in this cohort')
    did = selection.get('decision_id')
    if did:
        entry = next((d for d in _all(reader, group['decisions']) if d['decision_id'] == did), None)
        if not entry:
            raise ValueError('Unknown decision')
        if selection.get('outcome_key'):
            decision = reader.read(entry['decision'], 'decision')
            if not any(o['key'] == selection['outcome_key'] and o['count'] for o in decision['outcomes']):
                raise ValueError('Unknown outcome')


def _answer(path):
    return dict(observation_id=path['id'], agent_token=agent_token(path),
                story_status=path.get('story_status'), story=path.get('story') or None,
                answer=path.get('answer') or None, steps=[
                    dict(position=s.get('position', i), stage=s['stage'], family=s['family'],
                         evidence_ref=s.get('ref'), source=s.get('source'), text=s.get('text') or '',
                         contribution=s.get('why') or '') for i, s in enumerate(path['steps'])])


def _patterns(groups, pages):
    for group in groups:
        for stage, assessment in [*group['stages'].items(), ('whole argument', group['whole'])]:
            def alternatives():
                for pattern, count in assessment['counts'].items():
                    yield dict(tags=_tags(pattern), count=count)
                    items = group['behind'].get(stage, {}).get(pattern, {})
                    for key, number in sorted(items.items(), key=lambda pair: (-pair[1], pair[0])):
                        yield dict(item=short(group['item_labels'].get(key, key), 400), count=number)
            yield dict(outcome_key=group['outcome'], stage=stage, eligible=assessment['n'],
                       status=assessment['status'], top_tags=_tags(assessment['top']),
                       tied=sum(n == assessment['top_count'] for n in assessment['counts'].values()) > 1,
                       top_count=assessment['top_count'], at_50=assessment['at_50'], at_70=assessment['at_70'],
                       alternatives=pages('alternatives', list(alternatives())) if assessment['n'] else None)


def _flags(groups, answers):
    for group in groups:
        for n, flag in enumerate(group['flags']):
            route = f'{group["outcome"]}:{n}'
            for oid, token, name in zip(flag['answers'], flag['agent_tokens'], flag['agents']):
                yield dict(flag_id=route, observation_id=oid, agent_token=token, agent_label=name,
                           outcome_key=group['outcome'], stage=flag['comparison'], used_tags=_tags(flag['used']),
                           used_count=flag['used_count'], usual_tags=_tags(flag['usual']),
                           usual_count=flag['usual_count'], eligible=flag['n'], answer=answers[oid],
                           return_key=_key([route, flag['comparison'], oid]))


def _totals(rows):
    return dict(agents=len({f['agent_token'] for f in rows}),
                observations=len({f['observation_id'] for f in rows}), comparisons=len(rows),
                routes=len({f['flag_id'] for f in rows}))


def _controls(inputs, type_id, index, pages):
    themes = inputs.themes.get(type_id, {})
    sources = defaultdict(list)
    item_map = {}
    for stage, source, item in index['matches']:
        choices = sources[stage, source]
        if item is not None:
            key = _key([stage, source, item])
            item_map[key] = (stage, source, item)
            choices.append(dict(id=key, label=short(str(item), 180)))
    menu = [dict(stage=stage, source=source,
                 items=pages('items', sorted(items, key=lambda r: (r['label'], r['id']))) if items else None)
            for (stage, source), items in sorted(sources.items())]
    return dict(context=builder.CONTEXT, stages=builder.STAGES, evidence=pages('evidence', menu),
                themes=pages('themes', [dict(id=k, label=themes[k]) for k in sorted(themes, key=themes.get)])), item_map


def _graph_data(graph, revision):
    public = flow.public(graph)
    # Source revisions may include a local database path. Expose the bound digest only.
    public['measurement']['revision'] = [revision]
    return public


def _aggregate(graph, mode, history, key):
    """Compute an exact conditional frame. Only stable mark IDs cross the wire."""
    private = graph['_private']
    paths, trail = [], []
    constraints = {}
    model = flow.zoom(private, mode, constraints)
    for click in history:
        column = click.get('c')
        if type(column) is not int or column not in range(4):
            raise ValueError('Invalid frame column')
        nodes = {_key(n['id']): n for n in model['columns'][column]['nodes']}
        a = nodes.get(click.get('a'))
        b = None
        if click.get('b') is not None:
            if column == 3:
                raise ValueError('Invalid frame link')
            b = next((n for n in model['columns'][column + 1]['nodes'] if _key(n['id']) == click['b']), None)
        if not a or (click.get('b') is not None and not b):
            raise ValueError('Unknown frame mark')
        paths.append(dict(c=column, a=a['path'], b=b['path'] if b else None))
        constraints = flow.constraints(paths)
        model = flow.zoom(private, mode, constraints)
        if not model['answers']:
            raise ValueError('Empty frame route')
        trail.append(dict(label=a['label'] + (' → ' + b['label'] if b else ''), count=len(model['answers'])))
    ids = set(model['answers'])
    columns = [dict(title=col['title'], nodes=[{k: v for k, v in n.items() if k not in ('members','outcomes')}
                                             for n in col['nodes']]) for col in model['columns']]
    links = [[{k: v for k, v in row.items() if k not in ('members', 'outcomes', 'group')} for row in band]
             for band in model['links']]
    # A folded Other can encode thousands of descendants. Keep it on the
    # worker and issue a bounded token for the whole mark, path or link.
    for col in columns:
        for node in col['nodes']:
            node['id'] = _key(node['id'])
            node['path'] = [_key(part) for part in node['path']]
    for row in links:
        for link in row:
            link['a'], link['b'] = _key(link['a']), _key(link['b'])
    payload = dict(id=graph['id'], n=graph['n'], skipped=graph['skipped'], outcomes=graph['outcomes'],
                   has_themes=graph['has_themes'], attributes=[], groups=None,
                   frame=dict(key=key, mode=mode, history=history, trail=trail, count=len(ids), mass=model['mass']),
                   views={mode: dict(columns=columns, links=links, measures=graph['views'][mode]['measures'])})
    return payload, ids, constraints


def _publish_graph(graph, paths, groups, display, writer, scope):
    from ..components.flow_component import excerpts_for
    from ..views.evidence import _flow_flags
    if not graph['n']:
        return None, None
    def write(mode, payload, flags=None):
        return writer.write('flow', dict(contract=flow.CONTRACT_VERSION, mode=mode,
                                         payload=payload, flags=flags or {}), **scope)
    mode, history = display.get('mode', 'source'), display.get('zoom') or []
    if mode not in ('source', 'theme') or (mode == 'theme' and not graph['has_themes']):
        raise ValueError('Unavailable evidence view')
    if not history or isinstance(history[0].get('a'), list) or 'observation' in history[0]:
        public = _graph_data(graph, writer.revision)
        marks = _flow_flags(groups, {graph['id']: graph})
        size = _size(public) + _size(marks)
        if size < GRAPH_LIMIT:
            excerpts = excerpts_for(paths)
            if size + _size(excerpts) < GRAPH_LIMIT:
                public['excerpts'] = excerpts
            return write('full', public, marks), None
        # A single mode keeps local zoom and the full evidence hierarchy.
        if mode in public['views']:
            selected = dict(public, views={mode: public['views'][mode]}, active_view=mode,
                            available_modes=['source','theme'] if graph['has_themes'] else ['source'])
            if _size(selected) + _size(marks) < GRAPH_LIMIT:
                return write('view', selected, marks), None
    frame, ids, constraints = _aggregate(graph, mode, history, scope['view_key'])
    if len(ids) == 1:
        chosen = next(p for p in paths if p['id'] in ids)
        frame['individual'] = dict(name=picker_labels([chosen['agent']])[agent_token(chosen)],
                                   observation_id=chosen['id'], outcome=chosen['action_label'],
                                   stages=[sorted(tags or []) for tags in strategy.signature(chosen)],
                                   excerpts=excerpts_for([chosen])[chosen['id']])
    return write('aggregate', frame), ids



def _comparison(writer, scope, inputs, related, rules, context, display):
    requested = display.get('compare') or []
    if not requested:
        return None
    by_id = {d['id']:d for d in related}
    if len(requested)<2 or len(set(requested))!=len(requested) or not set(requested)<=by_id.keys():
        raise ValueError('Unknown comparison decision')
    graphs = flow.compare(inputs, [by_id[key] for key in requested], rules=rules, context=context)
    mode = display.get('mode','source')
    if mode=='theme' and not all(g['has_themes'] for g in graphs):
        mode = 'source'
    identity = _key([g['id'] for g in graphs])
    public = [_graph_data(g,writer.revision) for g in graphs]
    kind = 'full'
    if _size(public) > GRAPH_LIMIT:
        public = []
        kind = 'aggregate'
        for graph in graphs:
            frame, _, _ = _aggregate(graph,mode,[],scope['view_key'])
            public.append(dict(frame,title=graph['title'],question=graph['question']))
    return writer.write('flow',dict(contract=flow.CONTRACT_VERSION,mode=kind,flags={},
                                   payload=dict(id=identity,flows=public)),**scope)


def _export(writer, scope, graph, groups, display):
    requested = display.get('export')
    if not requested:
        return None
    if not isinstance(requested,dict) or set(requested)-{'kind','flag'} or requested.get('kind') not in ('nodes','links'):
        raise ValueError('Unknown flow export')
    history, mode = display.get('zoom') or [], display.get('mode','source')
    if history and isinstance(history[0].get('a'),str):
        _, _, constraints = _aggregate(graph,mode,history,scope['view_key'])
    else:
        constraints = flow.constraints(history,{wire:full for full,wire in flow.wire_keys(graph).items()})
    subset = None
    if requested.get('flag'):
        flags = {f'{g["outcome"]}:{i}':f for g in groups for i,f in enumerate(g['flags'])}
        if requested['flag'] not in flags:
            raise ValueError('Unknown flag route')
        oids = set(flags[requested['flag']]['answers'])
        subset = [i for i,r in enumerate(graph['_private'][mode]['strands']) if r['id'] in oids]
        constraints = {}
    graph['measurement']['revision'] = [writer.revision]
    csv = flow.csv_files(graph,mode,prefixes=constraints,subset=subset)[requested['kind']=='links']
    name = 'evidence-flow-'+requested['kind']+'.csv'
    ref = None
    for part in reversed(range((len(csv)+7999)//8000)):
        ref = writer.write('export', dict(name=name,part=part,text=csv[part*8000:(part+1)*8000],
                           next=ref,publication=writer.revision,design_digest=graph['id']),**scope)
    return ref


def _decision(writer, inputs, decision, group, rules, scope, selection, display, context, related, answer_text=None):
    ids = decision['cohorts'][0]['answers']
    did = decision['id']
    scope = dict(scope, view_key=_key([scope['view_key'], group['id'], did]))
    pages = lambda name, rows, **attrs: writer.pages(name, rows, **scope, **attrs)
    paths = cohorts.paths(inputs, ids, rules)
    names = picker_labels(p['agent'] for p in paths)
    refs = {}
    for path in paths:
        detail = _answer(path)
        if answer_text:
            detail.update(answer_text(path['id']))
        refs[path['id']] = writer.answer(detail, **scope)
    counts = Counter(p['action'] for p in paths)
    outcomes = [dict(key=k, label=label, count=counts[k]) for k, label in decision['options']]
    selected = selection.get('outcome_key') if selection.get('decision_id') == did else None
    if selected and not any(o['key'] == selected and o['count'] for o in outcomes):
        raise ValueError('Unknown outcome')
    def project(action):
        active = [p for p in paths if not action or p['action'] == action]
        active_ids = [p['id'] for p in active]
        groups = strategy.groups(inputs, active_ids, rules, paths=active)
        flags = list(_flags(groups, refs))
        graph = flow.build(inputs, active_ids, rules=rules, context=context)
        frame = display if selection.get('decision_id') == did and (selected == action or
                    (action is None and selected and counts[selected] == len(ids))) else {}
        graph_ref, visible = _publish_graph(graph, active, groups, frame, writer, scope)
        rows = [dict(observation_id=p['id'], agent_token=agent_token(p), agent_label=names[agent_token(p)],
                     outcome_key=p['action'] or None, answer=refs[p['id']])
                for p in active if visible is None or p['id'] in visible]
        rows.sort(key=lambda r:r['observation_id'])
        directory = indexed_pages(writer, 'responses', rows, **scope)
        for entry in directory:
            if entry['count']:
                entry['last'] = rows[entry['offset'] + entry['count'] - 1]['observation_id']
        first = directory[0]['ref']
        # Random observation lookup requires only one branch per level. A large
        # population must not turn the decision menu into a second answer index.
        while len(directory) > 25:
            directory = [dict(last=directory[i:i+25][-1]['last'], offset=directory[i]['offset'],
                              branch=pages('graph-selections', directory[i:i+25]))
                         for i in range(0,len(directory),25)]
        return dict(flag_counts=_totals(flags), flags=pages('flags', flags) if flags else None,
                    patterns=pages('patterns', list(_patterns(groups, pages))) if groups else None,
                    responses=first, response_index=directory, flow=graph_ref,
                    response_count=len(rows), outcome_key=action, export=_export(writer,scope,graph,groups,frame),
                    comparison=_comparison(writer,scope,inputs,related,rules,context,frame))
    data = dict(decision_id=did, task_id=str(decision['task']), action_space_id=str(decision['space']),
                cohort_id=group['id'], question=decision['question'] or decision['title'],
                total=len(ids), open_count=decision['cohorts'][0]['uncoded'], outcomes=outcomes,
                points=decision.get('points', []), siblings=[d['id'] for d in related], **project(None))
    # The initial decision needs only one reference per outcome, never another graph's contents.
    for outcome in outcomes:
        if outcome['count'] and outcome['count'] < len(ids):
            outcome['selection'] = writer.write('decision', dict(data, outcomes=[dict(key=o['key'],label=o['label'],count=o['count']) for o in outcomes],
                                                                **project(outcome['key'])), **scope)
    return writer.write('decision', data, **scope)


def build_cohorts(signature, inputs, type_id, writer, filters=None, rules=None, query=None, *, answer_text=None):
    """Prepare one type at a time, releasing each private graph after publication."""
    filters, rules, query = filters or {}, rules or {}, query or {}
    config, selection, display = (query.get(k) or {} for k in ('group_by','selection','display'))
    if set(config) - {'context','themes','evidence'} or set(selection) - {'agent_token','decision_id','cohort_id','outcome_key'}:
        raise ValueError('Invalid cohort query')
    if set(display) - {'mode','zoom','compare','export'}:
        raise ValueError('Invalid graph query')
    all_ids = [i for i, a in inputs.answers.items() if a['type'] == type_id]
    if filters and signature:
        from ..data import scoped
        ids = [i for i in scoped(signature, type_id, filters, rules).obs if i in inputs.answers]
    else:
        ids = [i for i in all_ids if all(not values or inputs.answers[i].get(k) in values for k, values in filters.items())]
    scope = dict(type_id=type_id, view_key=_key([writer.revision, type_id, filters, rules, config]))
    pages = lambda name, rows, **attrs: writer.pages(name, rows, **scope, **attrs)
    index = builder.evidence_index(inputs, all_ids, rules)
    controls, items = _controls(inputs, type_id, index, pages)
    evidence = []
    for stage, source, item in config.get('evidence', []):
        if item and item in items:
            if items[item][:2] != (stage,source):
                raise ValueError('Evidence item belongs to another stage or source')
            item = items[item][2]
        if (stage, source, item) not in index['matches']:
            raise ValueError('Unknown evidence criterion')
        evidence.append((stage,source,item))
    result = builder.build(inputs, ids, config.get('context', []), config.get('themes', []),
                           evidence, index, selected_type=type_id)
    if result['errors']:
        raise ValueError('; '.join(result['errors']))
    del index, items
    group_id = selection.get('cohort_id')
    if group_id and not any(g['id'] == group_id for g in result['cohorts']):
        raise ValueError('Unknown cohort')
    if not group_id and result['cohorts']:
        group_id = result['cohorts'][0]['id']
    token = selection.get('agent_token')
    initial, rows, selected_id = None, [], selection.get('decision_id')
    for group in result['cohorts']:
        counts = Counter(agent_token(inputs.answers[i]) for i in group['answers'])
        labels = picker_labels(inputs.answers[i]['agent'] for i in group['answers'])
        members = [dict(agent_token=k, agent_label=labels[k], answers=counts[k])
                   for k in sorted(counts, key=lambda k: (_natural(labels[k]), k))]
        active = group
        if group['id'] == group_id and token:
            if token not in counts:
                raise ValueError('Agent not in this cohort')
            active = dict(group, answers=[i for i in group['answers'] if agent_token(inputs.answers[i]) == token])
        decisions = builder.decisions(inputs, active)
        if group['id'] == group_id:
            if not selected_id and decisions:
                selected_id = decisions[0]['id']
            if selected_id and not any(d['id'] == selected_id for d in decisions):
                raise ValueError('Unknown decision')
        entries = []
        for d in decisions:
            chosen = group['id'] == group_id and d['id'] == selected_id
            ref = _decision(writer, inputs, d, active, rules, scope,
                            dict(selection,decision_id=selected_id) if chosen else {}, display if chosen else {},
                            [signature,type_id], flow.siblings(decisions,d),answer_text)
            if chosen:
                initial = ref
            entries.append(dict(decision_id=d['id'], label=d['question'] or d['title'],
                                points=d['points'], total=d['n'], decision=ref))
        rows.append(dict(cohort_id=group['id'], label=short(group['label'], 650),
                         criteria=[list(c) for c in group['criteria'] if c[0]!='evidence']+
                                  [['evidence',*c] for c in config.get('evidence',[])],
                         answers=group['n'], agents=group['agents'], members=pages('members',members),
                         decisions=pages('decisions',entries)))
    return dict(cohorts=pages('cohorts',rows,coverage=result['coverage'], excluded=result['excluded']),
                initial_decision=initial, controls=controls, group_by=config,
                selection=dict(selection,cohort_id=group_id,decision_id=selected_id), display=display,
                type_id=type_id, view_key=scope['view_key'])
