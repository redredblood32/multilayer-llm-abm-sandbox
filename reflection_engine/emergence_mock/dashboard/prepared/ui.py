"""Dashboard host. Reads bounded documents and submits requests, never opens a dataset."""
from html import escape
import time
from uuid import uuid4

import streamlit as st

from ..state import key, reset_owned
from ..shell import type_picker, _view_containers
from . import jobs, routing, rules, correlations
from .store import Reader, StoreError, digest, require

TITLES = {'cohorts':'Cohorts','rules':'Decision rules','correlations':'Label correlations'}


def _rows(reader, ref, collection, type_id=None):
    if not ref:
        return
    page = reader.read(ref,'page',type_id=type_id)
    while page:
        require(page['collection']==collection,'Unexpected index page')
        yield from page['items']
        page = reader.next(page)


def _pending(root, state, caption):
    """Only the small status fragment polls. A completed attempt refreshes the current UI."""
    token = state['attempt_id']
    @st.fragment(run_every=.5)
    def watch():
        now = time.monotonic()
        cursor = key('poll_'+('query' if state.get('query_key') else 'default'))
        attempt,due,interval = st.session_state.get(cursor,(token,0,.5))
        if token!=attempt:
            due,interval = 0,.5
        if now>=due:
            status = jobs.status(root,state['job_id'])
            if status['attempt_id']!=token or status['state'] not in jobs.ACTIVE:
                st.session_state.pop(cursor,None)
                st.rerun()
            st.session_state[cursor]=(token,now+interval,min(2.,interval*2))
        st.caption(caption)
    watch()


def _status(root, source, state, query=None, context_ref=None):
    if state['state'] in jobs.ACTIVE:
        _pending(root,state,'Preparing the selected view…' if query else 'Preparing the dashboard…')
    elif state['state']!='ready':
        st.warning((state.get('error') or {}).get('message','This view needs to be refreshed.'))
        if st.button('Retry',key=key('retry_'+state['job_id'])):
            jobs.submit(root,source,query=query,retry=True,context_ref=context_ref)
            st.rerun()


def _settings(reader, query):
    expanded = jobs.expand(reader.root, query)
    return {name: {k: v for k, v in expanded.get(name, {}).items() if v}
            for name in ('population', 'group_by')}


def _scope_caption(settings):
    labels = dict(phase='phases', task='tasks', contacted='contact choices', agent_token='agents',
                  context='contexts', themes='themes', evidence='evidence criteria')
    parts = []
    for field, values in (settings['population'] | settings['group_by']).items():
        if field in ('phase', 'task', 'contacted') and len(values) == 1:
            parts.append(f'{field} = {values[0]}')
        elif len(values) == 1:
            parts.append(dict(agent_token='one agent', context='one context', themes='one theme',
                              evidence='one evidence criterion')[field])
        else:
            parts.append(f'{len(values)} {labels[field]}')
    return ', '.join(parts) or 'all agents, no grouping'


def _query(reader, source, type_id, tab, tabs):
    """Keep the requested population across tabs, and a displayed result per view.

    Only the foreground request is polled. Leaving a view never cancels shared work.
    An edit callback is consumed before inspecting a possibly stale completion.
    """
    session = st.session_state
    slot = key('query_state')
    state = session.get(slot, {})
    identity = [reader.revision, type_id]
    if state.get('identity') != identity:
        # Pre-toolbar sessions may contain manual origin mappings. Never reuse their
        # results or pending jobs. Keep compatible population and grouping choices.
        previous = {}
        if 'identity' not in state:
            old = state.get('results', {}).get('cohorts', {}).get('query') or state.get('applied', {})
            if old.get('revision') == reader.revision and old.get('type_id') == type_id:
                previous = _settings(reader, old)
        state = session[slot] = dict(identity=identity, desired=previous, results={}, pending=None,
                                     correlation={}, epoch=uuid4().hex)
    if state.get('tab') != tab:
        state.update(tab=tab, pending=None, epoch=uuid4().hex, seq=0)
    results = state['results']
    prior = results.get(tab, {})
    desired = _settings(reader, state['desired'])
    displayed = _settings(reader, prior.get('query', {}))
    context = prior.get('ref') if tab == 'cohorts' else None

    def wanted():
        return dict(population=desired['population'], group_by=desired['group_by'] if tab == 'cohorts' else {})

    def submit(changes):
        editing = 'population' in changes or ('group_by' in changes and 'selection' not in changes)
        if editing:
            for name in ('population', 'group_by'):
                if name in changes:
                    desired[name] = {k: v for k, v in changes[name].items() if v}
            state['desired'] = jobs.compact(reader.root, dict(
                schema=jobs.QUERY, request_id=uuid4().hex, revision=reader.revision,
                type_id=type_id, view='cohorts', **desired))
        elif tab == 'cohorts' and displayed != wanted():
            # A click in the old graph cannot reintroduce its member or zoom.
            return
        if tab == 'rules':
            base = dict(selection=changes['selection'])
        elif tab == 'correlations':
            if 'selection' in changes:
                state['correlation'] = changes['selection']
            base = dict(population=desired['population'], selection=state['correlation'])
        else:
            base = dict(**wanted(), selection=changes.get('selection', {}), display=changes.get('display', {}))
        query = dict(schema=jobs.QUERY, request_id=uuid4().hex, revision=reader.revision,
                     type_id=type_id, view=tab, **base)
        if tab != 'rules' and not any(base.values()):
            state['pending'] = None
            results.pop(tab, None)
            st.rerun()
        query = jobs.compact(reader.root, query)
        same = jobs.query_key(query)
        if prior and jobs.query_key(prior['query']) == same:
            state['pending'] = None
            st.rerun()
        pending = state['pending']
        if not pending or jobs.query_key(pending['query']) != same:
            job = jobs.submit(reader.root, source, query=query, context_ref=context)
            state['pending'] = dict(query=query, job=job['job_id'], attempt=job['attempt_id'])
        st.rerun()

    edit = state.pop('edit', None)
    if edit and edit['scope'] == state['epoch'] and tab != 'rules':
        submit(edit['changes'])
    pending = state['pending']
    if pending:
        q = pending['query']
        require((q['revision'], q['type_id'], q['view']) == (reader.revision, type_id, tab))
        status = jobs.status(reader.root, pending['job'])
        require(status['revision'] == reader.revision and status['query_key'] == jobs.query_key(q))
        if status['state'] == 'ready':
            results[tab] = dict(query=q, ref=status['result'])
            state['pending'] = None
        else:
            if status['state'] in jobs.ACTIVE and tab != 'rules':
                _pending(reader.root, status, 'Updating · Showing ' + _scope_caption(displayed))
            else:
                _status(reader.root, source, status, q, context)
                if status['state'] not in jobs.ACTIVE and st.button('Keep previous settings'):
                    state.update(pending=None, epoch=uuid4().hex)
                    if tab != 'rules':
                        if tab == 'correlations':
                            displayed['group_by'] = desired['group_by']
                            state['correlation'] = prior.get('query', {}).get('selection', {})
                        state['desired'] = displayed
                    st.rerun()
    elif tab != 'rules' and (displayed != wanted() or
            (tab == 'correlations' and state['correlation'] != prior.get('query', {}).get('selection', {}))):
        submit(wanted() if tab == 'cohorts' else dict(population=desired['population']))
    return results.get(tab, {}).get('ref', tabs[tab]), desired, submit


def _render(reader, source, manifest):
    if st.session_state.get(key("dashboard_run")) != reader.revision:
        reset_owned(st.session_state)
        st.session_state[key("dashboard_run")] = reader.revision
    entries = manifest['types'] + list(_rows(reader,manifest['more_types'],'types'))
    types = {item['type_id']:item['label'] for item in entries}
    run = escape(str(manifest['run_id'] or manifest['launch_id']))
    st.html(f'<div class="ep-head"><h1>Reflection Dashboard</h1><p>Run · {run}</p></div>')
    for branch in manifest['branches']:
        if branch['name']=='rules' and branch['state']=='ready' and not manifest['rules_index']:
            st.caption('Decision rules · Generation completed. No decisions were eligible for rule cards.')
        elif branch['state']!='ready':
            st.caption(('Decision rules' if branch['name']=='rules' else 'Thematic analysis')+' · '+str(branch['reason']))
    if not types:
        if manifest['rules_index']:
            type_id, summary = None, {}
            tabs = {'rules':manifest['rules_index']}
        else:
            if not manifest['branches'] or any(b['state']=='pending' for b in manifest['branches']):
                st.info('No published dashboard results are available yet.')
            elif any(b['state']=='ready' for b in manifest['branches']):
                return
            if st.button('Check publication'):
                st.session_state[key('rebuild_'+source['stamp'])] = jobs.submit(reader.root,source,retry=True)['job_id']
                st.rerun()
            return
    else:
        type_id = type_picker(types,reader.revision,manifest['measurement_sha256'],manifest['default_type_id'])
        ref = next(item['summary'] for item in entries if item['type_id']==type_id)
        summary = reader.read(ref,'type',type_id=type_id)
        tabs = {t['key']:t['entry'] for t in summary['tabs'] if t['enabled']}
    names = [TITLES[k] for k in tabs]
    if st.session_state.get(key('dashboard_view')) not in names:
        st.session_state[key('dashboard_view')] = names[0]
    containers = _view_containers(names)
    tab = next((k for k in tabs if containers[TITLES[k]].open),next(iter(tabs)))
    with containers[TITLES[tab]]:
        current = summary.get('defaults')
        with st.container(gap=None):
            ref, desired, submit = _query(reader,source,type_id,tab,tabs)
        if tab!='rules':
            from .filters import render_filters
            render_filters(reader, summary, tab, desired, st.session_state[key('query_state')])
            for name,warning in summary.get('warnings',{}).items():
                if tab=='cohorts' and name!='hierarchy' or tab=='correlations' and name in ('hierarchy','labels'):
                    st.caption(warning)
        if ref is None:
            return
        if tab=='cohorts':
            from .cohort_view import render_cohorts
            if ref and ref['kind']=='type':
                current=reader.read(ref,'type',type_id=type_id)['defaults']
            render_cohorts(reader,current,key=key('prepared_'+digest([reader.revision,type_id])[:12]),submit=submit)
        else:
            target = correlations if tab=='correlations' else rules
            target.render(reader,ref,type_id=type_id,type_label=types.get(type_id),
                          submit=lambda view,selection:submit(dict(selection=selection)))


def render(base=None):
    try:
        route = routing.selected(st.session_state,st.query_params,base or routing.BASE)
    except (StoreError,OSError):
        st.warning('This saved dashboard link is invalid or unavailable.')
        return
    if not route:
        st.title('Reflection Dashboard')
        st.info('Open a saved result in Start Reflection to view its dashboard.')
        return
    root,source = route
    reader = Reader(root)
    rebuild = key('rebuild_'+source['stamp'])
    try:
        if rebuild in st.session_state:
            state = jobs.status(root,st.session_state[rebuild])
            if state['state'] != 'ready':
                _status(root,source,state)
                return
            del st.session_state[rebuild]
        manifest = reader.manifest() if (root/'current.json').is_file() else None
        if not manifest or manifest.get('stamp')!=source['stamp']:
            state = jobs.submit(root,source)
            _status(root,source,state)
            if not manifest:
                if state['state']=='ready':
                    st.rerun()
                return
            st.caption('Showing the previous saved revision while the new dashboard is prepared.')
        _render(reader,source,manifest)
    except (StoreError,OSError) as exc:
        st.warning(f'This dashboard view could not be verified. {exc}')
        if st.button('Rebuild dashboard'):
            st.session_state.pop(key('query_state'),None)
            st.session_state[rebuild] = jobs.submit(root,source,retry=True)['job_id']
            st.rerun()
