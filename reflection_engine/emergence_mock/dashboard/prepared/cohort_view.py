"""Prepared Cohorts tab. Only verified JSON references and browser events enter here."""
import streamlit as st

from ..components.flow_component import evidence_flow
from ..components.cohort_component import cohort_list
from ..state import key as state_key
from ..views.cohorts import _outcome_controls
from .reader import render_reader
from .store import require

PANEL_HEIGHT = 650


def _page(reader, ref, key, *, label, show=True):
    """Keep only the current and previous cursor on screen."""
    cursor = st.session_state.get(key)
    if not cursor or 'current' not in cursor or cursor.get('root') != ref['sha256']:
        cursor = st.session_state[key] = dict(root=ref['sha256'], current=ref)
    page = reader.read(cursor['current'],'page')
    if show and (page['offset'] or page['next']):
        def advance():
            cursor.update(previous=cursor['current'],current=page['next'])
        def previous():
            prior=cursor.pop('previous',None)
            if prior is None:
                # Only a forward link can carry a checksum. A long backwards
                # walk replays the directory instead of accumulating session refs.
                prior=ref
                candidate=reader.read(prior,'page')
                while candidate['next'] and candidate['next']!=cursor['current']:
                    prior=candidate['next']
                    candidate=reader.next(candidate)
                require(candidate['next']==cursor['current'],'Invalid page cursor')
            cursor['current']=prior
        with st.container(horizontal=True, vertical_alignment='center', gap='small'):
            st.button('←', key=key+'_prev', help='Previous '+label,
                      disabled=not page['offset'], on_click=previous)
            end = page['offset'] + len(page['items'])
            st.caption(f'{page["offset"]+1}–{end} of {page["total"]}', width='content')
            st.button('→', key=key+'_next', help='Next '+label,
                      disabled=not page['next'], on_click=advance)
    return page


def _graph(reader, summary, decision, key, submit, current):
    ref=decision['flow']
    comparison=decision.get('comparison')
    if comparison and st.session_state.get(key+'_closed') != comparison['sha256']:
        if st.button('← Back to decisions',key=key+'_compare_back'):
            st.session_state[key+'_closed'] = comparison['sha256']
        else:
            model=reader.read(comparison,'flow',type_id=summary['type_id'])
            evidence_flow(model['payload'],compare=True,key=key+'_compare')
            return
    graph=reader.read(ref,'flow',type_id=summary['type_id']) if ref else None
    scope=(ref or decision['responses'])['sha256']
    slot=key+'_state'
    if st.session_state.get(slot,{}).get('scope')!=scope:
        st.session_state[slot]=dict(scope=scope)
    state=st.session_state[slot]
    if graph:
        payload=graph['payload']
        payload.update(scope=scope,prepared=True,question=decision['question'])
        siblings = decision.get('siblings', [])
        payload['compare_count'] = len(siblings) if len(siblings) > 1 else 0
        routes=graph['flags'].get(payload['id'],[])
        component_key = state_key(key+'_flow')
        event=st.session_state.get(component_key)
        if (isinstance(event,dict) and event.get('scope')==scope and event.get('id')==payload['id']
                and type(event.get('seq')) is int and event['seq']>state.get('seq',-1)):
            state['seq']=event['seq']
            if event.get('compare') and len(siblings) > 1:
                if comparison:
                    st.session_state.pop(key+'_closed', None)
                    st.rerun()
                submit(dict(group_by=summary['group_by'], selection=current, display=dict(compare=siblings)))
            elif event.get('export') in ('nodes', 'links') and payload.get('frame'):
                frame = payload['frame']
                submit(dict(group_by=summary['group_by'], selection=current,
                            display=dict(mode=frame['mode'], zoom=frame['history'],
                                         export=dict(kind=event['export'], flag=state.get('flag')))))
            elif event.get('frame'):
                submit(dict(group_by=summary['group_by'],selection=current,
                            display=dict(mode=event['view'],zoom=event['zoom'])))
            elif 'view' in event and 'zoom' in event:
                state['zoom']={k:event[k] for k in ('scope','id','view','zoom')}
                state['base_indices']=event.get('indices') if event['zoom'] else None
                state['flag']=event.get('flag') if any(r['key']==event.get('flag') for r in routes) else None
                state.pop('nav',None)
        active=next((r for r in routes if r['key']==state.get('flag')),None)
        state['indices']=active['members'] if active else state.get('base_indices')
        focus={payload['id']:active['members']} if active else None
        payload['zoom']=state.get('zoom')
        if graph['mode']=='view' and len(payload.get('available_modes',[]))>1:
            mode=st.radio('Evidence view',payload['available_modes'],index=payload['available_modes'].index(payload['active_view']),
                          horizontal=True,key=key+'_mode')
            if mode!=payload['active_view'] and state.get('submitted_mode')!=mode:
                state['submitted_mode']=mode
                submit(dict(group_by=summary['group_by'],selection=current,display=dict(mode=mode)))
        evidence_flow(payload,focus=focus,flags=graph['flags'],key=component_key)
        if decision.get('export'):
            export=reader.read(decision['export'],'export',type_id=summary['type_id'])
            require(export['publication']==reader.revision and export['design_digest']==payload['id'],
                    'Flow export scope changed')
            def download():
                content=bytearray()
                part=export
                while part:
                    content.extend(part['text'].encode())
                    part=reader.next(part)
                return bytes(content)
            st.download_button('Download prepared CSV',data=download,file_name=export['name'],
                               mime='text/csv',key=key+'_export')
        if active:
            st.caption(f'Showing {len(active["members"])} flagged responses. Use Back to restore the previous selection.')
    else:
        st.info('No reasoning steps were recorded for these answers.')
    render_reader(reader,decision,graph,state,state_key('prepared_active'),scope)


def render_cohorts(reader, summary, *, key, submit):
    """Read only the active cohort, decision, graph and visible list pages."""
    key=state_key(key)
    applied=summary['selection']
    left, right = st.columns([1, 3])
    with left.container(height=PANEL_HEIGHT, border=True):
        page=_page(reader,summary['cohorts'],key+'_groups',label='cohorts')
        for kind in ('excluded','coverage'):
            if page.get(kind):
                st.caption(kind.capitalize()+' · '+', '.join(f'{reason} ({count})' for reason,count in page[kind].items()))
        groups={r['cohort_id']:r for r in page['items']}
        if not groups:
            st.info('No classifiable answers match these criteria.')
            return
        preferred=applied.get('cohort_id')
        group_id = next(iter(groups))
        if page['total'] > 1:
            group_id = st.selectbox('Cohort', list(groups),
                                    index=list(groups).index(preferred) if preferred in groups else 0,
                                    format_func=lambda g: groups[g]['label'],
                                    key=key+'_group_'+summary['view_key'][:12], label_visibility='collapsed')
        group=groups[group_id]
        members=_page(reader,group['members'],key+'_members',label='agents')
        token=applied.get('agent_token') if preferred==group_id else None
        card=dict(id=group_id,name='All agents',label=group['label'] if page['total']==1 else '',n=group['answers'],agents=group['agents'],
                  members=[dict(agent=r['agent_token'],label=r['agent_label'],n=r['answers']) for r in members['items']])
        stamp=group['members']['sha256']
        event = cohort_list([], dict(group=group_id, agent=token), [], height=None, groups=[card],
                            key=key+'_people', scope=stamp)
        if (event.get('scope')==stamp and event.get('group')==group_id and
                event.get('nonce')!=st.session_state.get(key+'_person_event')):
            st.session_state[key+'_person_event']=event['nonce']
            choice=event.get('agent')
            if choice!=token and (choice is None or any(m['agent']==choice for m in card['members'])):
                submit(dict(group_by=summary['group_by'],selection=dict(cohort_id=group_id,agent_token=choice),display={}))
    with right.container(height=PANEL_HEIGHT, border=True):
        page=_page(reader,group['decisions'],key+'_decisions',label='decisions')
        options={r['decision_id']:r for r in page['items']}
        if not options:
            st.info('No decisions available.')
            return
        preferred=st.session_state.get(key+'_preferred_decision', applied.get('decision_id'))
        chosen=st.selectbox('Decisions in this cohort',list(options),key=key+'_decision_'+group['decisions']['sha256'][:12],
                            index=list(options).index(preferred) if preferred in options else 0,
                            format_func=lambda d:options[d]['label'])
        st.session_state[key+'_preferred_decision']=chosen
        decision=reader.read(options[chosen]['decision'],'decision',type_id=summary['type_id'])
        require(decision['cohort_id']==group_id and decision['decision_id']==chosen,'Wrong decision scope')
        controls=dict(options=[(o['key'],o['label']) for o in decision['outcomes']],
                      cohorts=[dict(n=decision['total'],counts=[o['count'] for o in decision['outcomes']])])
        prefix=key+'_'+options[chosen]['decision']['sha256'][:10]
        if applied.get('outcome_key') and applied.get('decision_id')==chosen and applied.get('cohort_id')==group_id:
            st.session_state.setdefault(prefix+'_outcome',applied['outcome_key'])
        outcome=_outcome_controls(prefix,controls)
        ref=next((o.get('selection') for o in decision['outcomes'] if o['key']==outcome),None)
        if ref:
            decision=reader.read(ref,'decision',type_id=summary['type_id'])
        current=dict(cohort_id=group_id,decision_id=chosen,agent_token=token,outcome_key=outcome)
        _graph(reader,summary,decision,key,submit,current)
