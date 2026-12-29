"""Build population-wide cohorts and read the decisions within each cohort."""
from ..state import key as state_key
import hashlib
from collections import Counter
from html import escape

import streamlit as st

from ..data import inputs_for, evidence_index_for
from ..components.cohort_component import cohort_list
from ..emergence import cohort_builder as builder, flow
from ..emergence.identity import agent_token, picker_labels
from .evidence import flow_panel, compare_panel, ACTION_COLOURS, _natural

HEIGHT = 650


def _reconcile(key, options):
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]


def _evidence_controls(prefix, index):
    rows_key = prefix + '_evidence_rows'
    rows = st.session_state.setdefault(rows_key, [])
    configurations = st.session_state.setdefault(prefix + '_evidence_values', {})
    st.markdown('**Evidence used**')
    if st.button('+ Evidence criterion', key=prefix + '_add_evidence'):
        serial_key = prefix + '_evidence_serial'
        serial = st.session_state.get(serial_key, 0) + 1
        st.session_state[serial_key] = serial
        rows.append(serial)
    selected = []
    for row in list(rows):
        row_key = f'{prefix}_evidence_{row}'
        saved = configurations.get(row, {})
        if row_key + '_stage' not in st.session_state:
            st.session_state[row_key + '_stage'] = saved.get('stage', 'framing')
        stage_col, source_col, item_col, remove_col = st.columns([1, 1.4, 3, .5])
        with stage_col:
            stage_options = list(builder.STAGES)
            if st.session_state[row_key + '_stage'] not in stage_options:
                stage_options.append(st.session_state[row_key + '_stage'])
            stage = st.selectbox('Stage', stage_options, format_func=lambda v: builder.STAGES.get(v, f'{v} (unavailable)'),
                                 key=row_key + '_stage')
        sources = sorted({key[1] for key in index['matches'] if key[0] == stage})
        with remove_col:
            if st.button('×', key=row_key + '_remove', help='Remove this evidence criterion'):
                rows.remove(row)
                configurations.pop(row, None)
                st.rerun()
        saved_source = st.session_state.get(row_key + '_source', saved.get('source'))
        if saved_source is not None and saved_source not in sources:
            sources.append(saved_source)
        if not sources:
            source_col.caption('No evidence recorded at this stage.')
            continue
        with source_col:
            source_key = row_key + '_source'
            if source_key not in st.session_state:
                st.session_state[source_key] = saved.get('source')
            if st.session_state.get(source_key) is None:
                st.session_state[source_key] = 'Profile' if 'Profile' in sources else sources[0]
            source = st.selectbox('Source', sources, key=source_key)
        items = [None] + sorted({key[2] for key in index['matches']
                                 if key[:2] == (stage, source) and key[2] is not None})
        with item_col:
            item_key = row_key + '_item'
            if item_key not in st.session_state:
                st.session_state[item_key] = saved.get('item')
            if st.session_state.get(item_key) not in items:
                items.append(st.session_state[item_key])
            item = st.selectbox('Item cited', items, key=item_key,
                                format_func=lambda value: (value + (' (unavailable)' if (stage, source, value) not in index['matches'] else '')) if value is not None else 'Any item from this source')
        selected.append((stage, source, item))
        configurations[row] = dict(stage=stage, source=source, item=item)
    return tuple(dict.fromkeys(selected))


def _outcome_controls(prefix, decision):
    group = decision['cohorts'][0]
    counts = dict(zip((key for key, _ in decision['options']), group['counts']))
    labels = dict(decision['options'])
    options = ['__all_answers__'] + [key for key in labels if counts[key]]
    action_key = prefix + '_outcome'
    _reconcile(action_key, options)
    outcome_labels = {key: f'{labels[key]} · {counts[key]}' for key in labels}
    noun = 'answer' if group['n'] == 1 else 'answers'
    outcome_labels['__all_answers__'] = f'All {group["n"]} {noun}'
    st.html('<h3 class="ep-distribution">Response distribution</h3>')
    selected = st.pills('Outcome', options, key=action_key, format_func=outcome_labels.get, label_visibility='collapsed')
    bars = []
    for position, (key, label) in enumerate(decision['options']):
        count = counts[key]
        if count:
            colour = ACTION_COLOURS[position % len(ACTION_COLOURS)]
            share = 100 * count / group["n"]
            text = f'{share:.0f}%' if share >= 15 else ''
            bars.append(f'<span style="width:{share}%;background:{colour}" '
                        f'title="{escape(label, quote=True)}: {count} of {group["n"]}">{text}</span>')
    open_count = group['n'] - sum(counts.values())
    if open_count:
        share = 100 * open_count / group['n']
        text = f'{share:.0f}%' if share >= 15 else ''
        bars.append(f'<span style="width:{share}%;background:#8e939b" '
                    f'title="Open answers: {open_count}">{text}</span>')
    st.html('<div class="ep-outcome-bar" role="img" aria-label="Outcome shares">' + ''.join(bars) + '</div>')
    if open_count:
        st.caption(f'{open_count} answers have no coded outcome.')
    return None if selected in (None, '__all_answers__') else selected


def cohort_tab(signature, cohort_type, scope, rules):
    inputs = inputs_for(signature)
    ids = [oid for oid in scope.obs if oid in inputs.answers]
    prefix = state_key('builder_') + hashlib.sha256(builder.identity([signature, cohort_type]).encode()).hexdigest()[:16]
    index = evidence_index_for(signature, cohort_type, rules)
    context_col, theme_col = st.columns(2)
    saved = st.session_state.setdefault(prefix + '_criteria', {})
    labels = inputs.themes.get(cohort_type, {})
    for suffix, available in [('context', builder.CONTEXT), ('themes', labels)]:
        if prefix + '_' + suffix not in st.session_state:
            st.session_state[prefix + '_' + suffix] = list(saved.get(suffix, []))
    with context_col:
        context_options = list(dict.fromkeys([*builder.CONTEXT, *st.session_state[prefix + '_context']]))
        context = st.multiselect('Group by context', context_options,
                                 format_func=lambda v: builder.CONTEXT.get(v, f'{v} (unavailable)'), key=prefix + '_context')
    with theme_col:
        theme_options = list(dict.fromkeys([*sorted(labels, key=labels.get), *st.session_state[prefix + '_themes']]))
        themes = st.multiselect('Themes present', theme_options,
                                format_func=lambda v: labels.get(v, f'{v} (unavailable)'), key=prefix + '_themes')
    st.session_state[prefix + '_criteria'] = dict(context=context, themes=themes)
    evidence = _evidence_controls(prefix, index)
    result = builder.build(inputs, ids, context, themes, evidence, index, selected_type=cohort_type)
    for error in result.get('errors', []):
        st.error(error)
    groups = {group['id']: group for group in result['cohorts']}
    if not groups:
        st.info('No classifiable answers match these criteria.')
        return
    cohort_key, agent_key = prefix + '_cohort', prefix + '_agent'
    if st.session_state.get(cohort_key) not in groups:
        st.session_state[cohort_key] = next(iter(groups))
        st.session_state[agent_key] = None
    list_key = prefix + '_agents'
    list_scope = builder.identity([signature, cohort_type, result['criteria'], [(g['id'], g['answers']) for g in groups.values()]])
    event = st.session_state.get(list_key)
    if event and event != st.session_state.get(prefix + '_agent_event'):
        if event.get('scope') == list_scope and event.get('group') in groups:
            st.session_state[cohort_key] = event['group']
            st.session_state[agent_key] = event.get('agent')
        st.session_state[prefix + '_agent_event'] = event
    selected = st.session_state[cohort_key]
    cohort = groups[selected]
    agent = st.session_state.get(agent_key)
    if agent not in {agent_token(inputs.answers[i]) for i in cohort['answers']}:
        agent = None
        st.session_state[agent_key] = None
    cards = []
    agent_labels = picker_labels(inputs.answers[i]['agent'] for i in ids)
    for number, group in enumerate(groups.values(), 1):
        counts = Counter(agent_token(inputs.answers[i]) for i in group['answers'])
        cards.append(dict(id=group['id'], name=f'G{number}', label=group['label'],
                          n=group['n'], agents=group['agents'],
                          members=[dict(agent=name, label=agent_labels[name], n=counts[name]) for name in sorted(counts, key=lambda token: _natural(agent_labels[token]))]))
    left, right = st.columns([4, 7])
    with left:
        cohort_list([], dict(group=selected, agent=agent), ACTION_COLOURS, HEIGHT,
                    groups=cards, key=list_key, scope=list_scope)
    if agent is not None:
        members = [i for i in cohort['answers'] if agent_token(inputs.answers[i]) == agent]
        cohort = dict(cohort, answers=members, n=len(members), agents=1,
                      label=cohort['label'] + ' · ' + agent_labels[agent], parts=[*cohort['parts'], ('Agent', agent)])
    decisions = builder.decisions(inputs, cohort)
    by_id = {decision['id']: decision for decision in decisions}
    if not by_id:
        st.info('No recorded decisions are available for this selection.')
        return
    with right.container(height=HEIGHT, border=True):
        decision_key = prefix + '_decision'
        _reconcile(decision_key, list(by_id))
        task_counts = {decision['title']: sum(d['title'] == decision['title'] for d in decisions) for decision in decisions}

        def decision_label(key):
            decision = by_id[key]
            label = decision['question'] or decision['title']
            if task_counts[decision['title']] > 1:
                label += ' · ' + builder.context_label(inputs, 'action_space_id', decision['space'])
            return label

        chosen = st.selectbox('Decisions in this cohort', list(by_id), key=decision_key, format_func=decision_label)
        decision = by_id[chosen]
        action = _outcome_controls(prefix, decision)
        reader_identity = builder.identity([signature, cohort_type, result['criteria'], cohort['id'], cohort['answers'], chosen, action, rules])
        if st.session_state.get(state_key('cohort_reader_identity')) != reader_identity:
            for key in ['evidence_flow', 'evidence_flow_payload', 'strategy_focus', 'flow_compare', 'flow_reader', 'strategy_flag_event']:
                st.session_state[state_key(key)] = None
            st.session_state[state_key('cohort_reader_identity')] = reader_identity
        comparing = st.session_state.get(state_key('flow_compare'))
        if comparing in by_id and st.session_state.get(state_key('flow_compare_context')) == (signature, cohort_type):
            compare_panel(signature, cohort_type, flow.siblings(decisions, by_id[comparing]), rules)
        else:
            flow_panel(signature, cohort_type, decision, decision['cohorts'][0], action, inputs, rules,
                       flow.siblings(decisions, decision), evidence, index)
