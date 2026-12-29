"""Evidence flow fragment, comparison and expandable agent records."""
from ..state import key as state_key, reduce_reader
import re
from pathlib import Path
import streamlit as st
from html import escape
from ..emergence import cohorts, flow, strategy, cohort_builder
from ..emergence.identity import display_identity, agent_token, picker_labels
from ..components.flow_component import evidence_flow, excerpts_for
from ..data import flow_for, comparison_for, read

ACTION_COLOURS = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#9085e9"]
FAMILY_ORDER = cohorts.FAMILY_ORDER

def _natural(text):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


def _asked(d):
    """The question is the name of a decision; the task title only stands in when no question was recorded."""
    return d["question"] or d["title"]


def narrative_sections(path):
    """One response when texts agree; two labelled texts only when distinct."""
    story = str(path.get('story') or '').strip()
    answer = str(path.get('answer') or '').strip()
    if path.get('story_status') == 'ambiguous':
        story = ''
    if story == answer:
        return [('Answer', answer)] if answer else []
    return [(label, text) for label, text in [('Story', story), ('Answer', answer)] if text]


def _path(p, matches=(), *, outside=False):
    items = []
    stage_names = {"framing": "opening", "narrowing": "supporting", "decision": "closing"}
    for step in p["steps"]:
        heading = "".join(f"<{tag}>{escape(stage_names.get(str(step[key]), str(step[key])))}</{tag}>"
                          for key, tag in [("family", "b"), ("stage", "span")] if step.get(key) and (key != "family" or step.get("source")))
        body = f"<div>{heading}</div>" if heading else ""
        if str(step.get("text") or "").strip():
            body += f'<code>{escape(step["text"])}</code>'
        if str(step.get("why") or "").strip():
            body += f'<p>{escape(step["why"])}</p>'
        if body:
            items.append(f"<li>{body}</li>")
    sections = f"<ol>{''.join(items)}</ol>" if items else ""
    for title, text in narrative_sections(p):
        sections += f'<div class="ans"><span>{title}</span>{escape(text)}</div>'
    agent = f'<span class="who">{escape(p.get("agent_label") or display_identity(p["agent"]))}</span>'
    identity_attrs = (f' data-observation-id="{escape(str(p.get("id", "")), quote=True)}"'
                      f' data-agent-token="{escape(agent_token(p), quote=True)}"')
    if not sections and not outside and not p.get("steps"):
        return f'<div class="ep-path"{identity_attrs}>{agent}</div>'
    if not sections:
        sections = '<p class="ep-note">No response text or evidence was recorded.</p>'
    excerpts = ''.join(f'<div class="ep-match"><b>{escape(label)}</b><p>{escape(step["text"])}</p>'
                       f'<p>{escape(step.get("why") or "")}</p></div>' for label, step in matches)
    kind = 'class="ep-outside" hidden' if outside else 'class="ep-path"'
    outcome = escape(str(p.get("action_label") or "Open answer"))
    return (excerpts + f'<details {kind}{identity_attrs}><summary>{agent}</summary>'
            f'<div class="ep-answer-outcome">{outcome}</div>'
            f'<button type="button" class="ep-return" hidden>↑ Back to table</button>{sections}</details>')


def _matching_evidence(path, criteria, index):
    excerpts = []
    for key in criteria:
        stage, source, item = key
        label = f'{path["agent"]} · {cohort_builder.STAGES[stage]} · {source}'
        if item:
            label += f' · {item}'
        steps = (index or {}).get('matches', {}).get(tuple(key), {}).get(path['id'], [])
        excerpts.extend((label, step) for step in steps)
    return excerpts


def paths_panel(decision, cohort, action, inputs, rules, ids=None, found=None, evidence_criteria=(), evidence_index=None):
    order = [key for key, _ in decision["options"]]
    labels = dict(decision["options"])
    colours = {key: ACTION_COLOURS[n] if n < len(ACTION_COLOURS) else "#8e939b" for n, key in enumerate(order)}
    members = ids if ids is not None else [i for i in cohort["answers"] if not action or inputs.answers[i]["action"] == action]
    member_ids = set(members)
    found = cohorts.paths(inputs, members, rules) if found is None else found
    agent_labels = picker_labels(p['agent'] for p in found)
    found = [dict(p, agent_label=agent_labels[agent_token(p)]) for p in found if p['id'] in member_ids]
    groups = []
    for key in [*order, None]:  # None collects open answers, which have no coded outcome
        mine = sorted((p for p in found if (p["action"] in labels and p["action"] == key)
                       or (key is None and p["action"] not in labels)),
                      key=lambda p: (FAMILY_ORDER.index(p["rests_on"]) if p["rests_on"] in FAMILY_ORDER else 99, _natural(p["agent"])))
        if not mine:
            continue
        colour = colours.get(key, "#8e939b")
        label = labels[key] if key else "Open answer"
        groups.append(f'<h3 class="ep-group"><i style="background:{colour}"></i>{escape(label)}'
                      '</h3>'
                      + "".join(_path(p, _matching_evidence(p, evidence_criteria, evidence_index))
                                for p in mine))
    return "".join(groups) or '<p class="ep-note">No answers in this cohort match the flow filter.</p>'


def _pattern(pattern):
    if isinstance(pattern, frozenset):
        return ' + '.join(sorted(pattern))
    return ' / '.join(_pattern(stage) for stage in pattern)


def _comparison_cell(assessment, behind=None, item_labels=None):
    """Keep each eligible denominator with its baseline, including ties and missing stages."""
    a = assessment
    if not a['n']:
        return '<td>No classifiable answers</td>'
    leaders = [p for p, n in a['counts'].items() if n == a['top_count']]
    pattern = _pattern(leaders[0]) if len(leaders) == 1 else f'{len(leaders)} patterns tied'
    status = {'mixed': 'No dominant pattern', 'too few': f'Fewer than {strategy.MIN_ANSWERS} answers',
              'dominant': 'Dominant', 'fully convergent': 'Fully convergent'}[a['status']]
    summary = (f'{escape(pattern)} <b>{a["top_count"]} of {a["n"]}</b>'
               f'<small>{status}</small>')
    details = []
    for pattern, count in a['counts'].items():
        details.append(f'<p>{escape(_pattern(pattern))} · {count} of {a["n"]}</p>')
        items = sorted((behind or {}).get(pattern, {}).items(), key=lambda pair: (-pair[1], pair[0]))
        for item, number in items:
            details.append(f'<small>{escape((item_labels or {}).get(item, item))} · {number}</small>')
    if a['depends_on_cutoff']:
        details.append(f'<p>At 50% · {a["at_50"]}<br>At 70% · {a["at_70"]}</p>')
    return ('<td><details><summary>' + summary + '</summary>' + ''.join(details) + '</details></td>')


def _comparison(groups):
    headers = ''.join(f'<th scope="col">{escape(g["label"])} <small>{g["n"]} answers</small></th>'
                      for g in groups)
    rows = []
    for stage in (*strategy.STAGES, 'whole argument'):
        cells = ''.join(_comparison_cell(g['whole']) if stage == 'whole argument' else
                        _comparison_cell(g['stages'][stage], g['behind'][stage], g['item_labels']) for g in groups)
        rows.append(f'<tr><th scope="row">{stage.capitalize()}</th>{cells}</tr>')
    return ('<details class="ep-patterns"><summary>Compare all stages</summary>'
            '<p>Counts use answers with recorded evidence for that stage. Whole arguments need all three stages, '
            'in opening, supporting and closing order. Select a pattern to see the alternatives and underlying items.</p>'
            '<div class="ep-comparison" tabindex="0"><table><thead><tr><th scope="col">Outcome</th>'
            + headers + '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div></details>')


def _flag_lines(flag, group):
    agents = list(dict.fromkeys(flag['agents']))
    who = agents[0] if len(agents) == 1 else ', '.join(agents[:-1]) + ' and ' + agents[-1]
    stage = flag['comparison']
    if stage == 'whole argument':
        used, usual = flag['used'], flag['usual']
        stage = next((name for i, name in enumerate(strategy.STAGES) if used[i] != usual[i]), 'opening')
        column = strategy.STAGES.index(stage)
        used, usual = used[column], usual[column]
    else:
        column = strategy.STAGES.index(stage)
        used, usual = flag['used'], flag['usual']
    nodes = sorted(used - usual) or sorted(used)
    verb = {'opening': 'opened with', 'supporting': 'supported with', 'closing': 'closed on'}[stage]
    description = _pattern(used)
    if description == 'Agent message':
        description = 'an Agent message'
    elif description == 'Pathway':
        description = 'a Pathway'
    line1 = f'{who} {verb} {description}'
    if flag['comparison'] == 'whole argument':
        line2 = (f'{flag["usual_count"]} of {flag["n"]} complete arguments for "{group["label"]}" '
                 f'used {_pattern(flag["usual"])}')
    else:
        line2 = (f'{flag["usual_count"]} of {flag["n"]} classifiable {stage} answers for "{group["label"]}" '
                 f'{verb} {_pattern(usual)}')
    return column, nodes, [line1, line2]


def _flow_flags(assessments, candidates):
    result = {}
    for p in candidates.values():
        strands = p['_private']['source']['strands']
        index = {record['id']: n for n, record in enumerate(strands)}
        entries = []
        for group in assessments:
            for n, flag in enumerate(group['flags']):
                members = [index[i] for i in flag['answers'] if i in index]
                if not members:
                    continue
                column, nodes, lines = _flag_lines(flag, group)
                entries.append(dict(key=f'{group["outcome"]}:{n}', column=column, nodes=nodes,
                                    members=members, lines=lines, recurring=flag['recurring']))
        result[p['id']] = entries
    return result


def _set_focus(value):
    st.session_state[state_key('strategy_focus')] = value


def _stage_table(group, entries, selected):
    first = entries[0][1]
    stage = first['comparison']
    usual = escape(_pattern(first['usual']))
    population = 'answers'
    if stage == 'whole argument':
        population = first['population']
    elif first['n'] != group['n']:
        population = f'answers with {stage} evidence'
    description = {'opening': f'began with {usual}', 'closing': f'ended with {usual}',
                   'supporting': f'used {usual} as supporting evidence', 'whole argument': f'followed {usual}'}[stage]
    if first['n'] != group['n'] and stage != 'whole argument':
        description = f'cited {usual}'
    baseline = f'{first["usual_count"]} of {first["n"]} {population} {description}.'
    share = 100 * first['usual_count'] / first['n']
    rows = []
    for key, flag in entries:
        active = key == selected
        label = 'Selected' if active else (f'Show {len(flag["answers"])} in flow' if flag['recurring'] else 'Show in flow')
        control = (f'<button type="button" data-flag="{escape(key)}"'
                   f'{" disabled" if active else ""}>{label}</button>')
        for i, (oid, agent) in enumerate(zip(flag['answers'], flag['agents'])):
            rows.append(f'<tr class="{"ep-selected" if active else ""}"><td>'
                        f'<button type="button" data-answer="{escape(str(oid))}">{escape(agent)} ↓</button>'
                        f'</td><td><div>{escape(_pattern(flag["used"]))}{control if i == 0 else ""}</div></td></tr>')
    return (f'<p class="ep-baseline">{baseline}</p><div class="ep-share"><i style="width:{share:.4f}%"></i></div>'
            f'<table class="ep-flags"><thead><tr><th scope="col">Agent ID</th>'
            f'<th scope="col">Evidence tags used</th></tr></thead><tbody>{"".join(rows)}</tbody></table>')


def _flagged_agents(assessments, decision, selected=None):
    colours = {key: ACTION_COLOURS[n % len(ACTION_COLOURS)] for n, (key, _) in enumerate(decision['options'])}
    agents = {token for g in assessments for f in g['flags'] for token in f['agent_tokens']}
    blocks = [f'<h3 class="ep-reader-title">Flagged agents <span>({len(agents)})</span></h3>']
    if not agents:
        blocks.append('<p>No alternative patterns were flagged for this selection.</p>')
    else:
        blocks.append('<p>These agents cited different evidence from most others who chose the same outcome, '
                      'at the stage shown or across the whole argument.</p>')
    for group in assessments:
        stages = {}
        for index, flag in enumerate(group['flags']):
            stages.setdefault(flag['comparison'], []).append((f'{group["outcome"]}:{index}', flag))
        if not stages:
            continue
        blocks.append(f'<div class="ep-flag-group" style="--outcome:{colours[group["outcome"]]}">'
                      f'<h4>{escape(group["label"])}<span>{group["n"]} answers</span></h4>')
        for position, (stage, entries) in enumerate(stages.items()):
            table = _stage_table(group, entries, selected)
            if position:
                count = sum(len(f['answers']) for _, f in entries)
                opened = ' open' if any(key == selected for key, _ in entries) else ''
                name = stage.capitalize() + (' evidence' if stage != 'whole argument' else '')
                table = (f'<details{opened}><summary>{name} · {count} flagged '
                         f'{"answer" if count == 1 else "answers"}</summary>{table}</details>')
            blocks.append(table)
        blocks.append('</div>')
    if assessments:
        blocks.append(_comparison(assessments))
    return ''.join(blocks)


# Only this fixed, local script runs with JavaScript enabled. The records are
# escaped and independently sanitised by Streamlit's ordinary HTML renderer.
_NAVIGATION = Path(__file__).with_name('evidence_navigation.js').read_text(encoding='utf-8')


def _reader(assessments, decision, cohort, action, inputs, rules, filtered, found,
            evidence_criteria, evidence_index, scope='', focused=None, other_paths=(), individual=None):
    visible = set(filtered)
    linked = {oid for g in assessments for f in g['flags'] for oid in f['answers']}
    extras = [p for p in found if p['id'] in linked and p['id'] not in visible]
    extras.extend(other_paths)
    records = paths_panel(decision, cohort, action, inputs, rules, filtered, found, evidence_criteria, evidence_index)
    target = escape(str(individual)) if individual is not None else ''
    html = (f'<div class="ep-reader" data-scope="{escape(scope)}" data-individual="{target}">'
            + _flagged_agents(assessments, decision, (focused or {}).get('key'))
            + '<h3 class="ep-reader-title">Agent responses</h3>'
            + '<div class="ep-reveal" hidden><span role="status">This response is outside the current filter.</span> '
              '<button type="button">Reveal response</button></div>'
            + ''.join(_path(p, outside=True) for p in extras) + records + '</div>')
    st.html(html)
    st.html(f'<script>{_NAVIGATION}</script>', unsafe_allow_javascript=True)


@st.fragment
def flow_panel(signature, cohort_type, decision, cohort, action, inputs, rules, related, evidence_criteria=(), evidence_index=None):
    ids = [i for i in cohort['answers'] if not action or inputs.answers[i]['action'] == action]
    found = cohorts.paths(inputs, ids, rules)
    assessments = strategy.groups(inputs, ids, rules, paths=found)
    has_chain = any(step.get("stage") in flow.STAGES
                    for answer_id in ids for step in inputs.chains.get(answer_id, []))
    if not has_chain:
        st.session_state[state_key("evidence_flow")] = None
        st.session_state[state_key("evidence_flow_payload")] = None
        st.session_state[state_key('strategy_focus')] = None
        _reader(assessments, decision, cohort, action, inputs, rules, ids, found, evidence_criteria, evidence_index)
        return
    if len(related) > 1 and decision.get('comparison_identity_status') == 'inferred':
        st.caption('Repeated-decision comparison uses inferred legacy option identity; no recorded action-space contract is available.')
    split = len(decision['cohorts']) > 1
    groups = decision['cohorts'] if split else None
    base = flow_for(signature, cohort_type, ids, rules, groups)
    all_groups = flow_for(signature, cohort_type, [i for c in groups for i in c['answers']], rules, groups) if split and 2 <= len(groups) <= 3 else None
    reader_scope = cohort_builder.identity([signature, cohort_type, decision['id'], cohort['id'],
                                            cohort['parts'], ids, action, rules])
    candidates = {p['id']: p for p in (base, all_groups) if p is not None}
    state = reduce_reader(st.session_state.get(state_key('flow_reader')),
                          st.session_state.get(state_key('evidence_flow')), reader_scope, candidates)
    st.session_state[state_key('flow_reader')] = state
    focused = st.session_state.get(state_key('strategy_focus'))
    if focused and focused.get('id') != base['id']:
        focused = None
        st.session_state[state_key('strategy_focus')] = None
    flag_event = state.get('flag')
    if flag_event and st.session_state.get(state_key('strategy_flag_event')) != flag_event['event']:
        match = next((f for g in assessments for n, f in enumerate(g['flags'])
                      if f'{g["outcome"]}:{n}' == flag_event['key']), None)
        if flag_event['key'] == '__clear__':
            focused = None
            _set_focus(None)
        elif match:
            focused = dict(id=base['id'], key=flag_event['key'], answers=match['answers'], agents=match['agents'])
            _set_focus(focused)
        st.session_state[state_key('strategy_flag_event')] = flag_event['event']
    if state.get('compare'):
        st.session_state[state_key('flow_compare')] = decision['id']
        st.session_state[state_key('flow_compare_context')] = (signature, cohort_type)
        st.session_state[state_key('flow_return_selection')] = dict(cohort=cohort['id'], action=action)
        st.rerun()
    payload = flow.public(base)
    payload.update(agent_type=read(signature).types.get(cohort_type, cohort_type), run_id=read(signature).id, question=_asked(decision), group_label=cohort['label'] if split else '',
                   compare_count=len(related) if len(related)>1 else 0, zoom=state.get('zoom'), scope=reader_scope)
    payload['excerpts'] = excerpts_for(found)
    other_paths = []
    if all_groups is not None:
        current = set(ids)
        other_paths = cohorts.paths(inputs, [i for c in groups for i in c['answers'] if i not in current], rules)
        all_keys = flow.wire_keys(all_groups)
        payload['item_to_all'] = {wire: all_keys[full] for full, wire in flow.wire_keys(base).items() if full in all_keys}
        payload['all_groups'] = flow.public(all_groups)
        payload['all_groups']['excerpts'] = {**payload['excerpts'], **excerpts_for(other_paths)}
    # Indexes refer to each graph's strands, including the optional all-groups graph.
    focus = {p['id']: [n for n, record in enumerate(p['_private']['source']['strands'])
                       if record['id'] in focused['answers']] for p in candidates.values()} if focused else None
    chosen = evidence_flow(payload, focus=focus, flags=_flow_flags(assessments, candidates)) if base["n"] else None
    # The widget's latest envelope can be a flag. Read authoritative zoom from
    # the reducer so clearing focus restores the exact previous observation IDs.
    state = reduce_reader(state, chosen, reader_scope, candidates)
    st.session_state[state_key('flow_reader')] = state
    committed = state.get('zoom')
    filtered = ids
    outside_target = []
    individual = base['_private']['source']['strands'][0]['id'] if base['n'] == 1 else None
    if committed and committed['id'] in candidates:
        source = candidates[committed['id']]
        prefixes = flow.constraints(committed['zoom'], {wire: full for full, wire in flow.wire_keys(source).items()})
        matched = set(flow.zoom_members(source['_private'], committed['view'], prefixes))
        filtered = [i for i in ids if i in matched]
        individual = next(iter(matched)) if len(matched) == 1 else None
        if not focused and individual is not None and not filtered:
            outside_target = [p for p in other_paths if p['id'] in matched]
    if focused:
        with st.container(key=state_key('strategy_focus_chip')):
            text, clear = st.columns([6, 1.2], vertical_alignment='center', gap='small')
            agents = sorted(set(focused['agents']), key=_natural)
            with text:
                st.html('<p class="ep-focus-label">Showing ' + escape(', '.join(agents)) + '</p>')
            with clear:
                st.button('Clear ×', on_click=_set_focus, args=(None,), key=state_key('clear_strategy_focus'))
        filtered = [i for i in ids if i in focused['answers']]
        individual = filtered[0] if len(filtered) == 1 else None
    _reader(assessments, decision, cohort, action, inputs, rules, filtered, found,
            evidence_criteria, evidence_index, reader_scope, focused, outside_target, individual)


def compare_panel(signature, cohort_type, related, rules):
    if st.button('← Back to decisions', key=state_key('flow_back')):
        st.session_state[state_key('flow_compare')] = None
        st.session_state[state_key('cohort_list')] = st.session_state.get(state_key('flow_return_selection')) or {}
        st.session_state[state_key('evidence_flow')] = None
        st.rerun()
    flows = comparison_for(signature, cohort_type, related, rules)
    identity = '|'.join(p['id'] for p in flows)
    evidence_flow(dict(id=identity, agent_type=read(signature).types.get(cohort_type, cohort_type), run_id=read(signature).id, flows=[flow.public(p) for p in flows]), compare=True, key=state_key('evidence_compare'))


