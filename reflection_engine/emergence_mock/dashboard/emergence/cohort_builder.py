"""Population-wide exact cohorts and recorded evidence membership."""
import hashlib
import json
from collections import Counter, defaultdict

from . import cohorts
from .eligibility import eligibility
from .identity import agent_token, semantic_item_key

CONTEXT = {
    'decision_point': 'Decision point',
    'abm_colour': 'Phase',
    'contacted_before_decision': 'Contact before decision',
    'routed_task_id': 'Routed task',
    'action_space_id': 'Outcome options',
}
STAGES = {'framing': 'Opening', 'narrowing': 'Supporting', 'decision': 'Closing'}


def identity(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def observed(value):
    return value is not None and (bool(value.strip()) if isinstance(value, str)
                                  else bool(value) if isinstance(value, (list, dict)) else True)


def item_identity(step):
    return semantic_item_key(step)


def evidence_index(inputs, ids, rules=None):
    paths = {p['id']: p for p in cohorts.paths(inputs, ids, rules)}
    recorded = {stage: set() for stage in STAGES}
    matches = defaultdict(dict)
    for oid, path in paths.items():
        for step in path['steps']:
            stage = step['stage']
            if stage not in STAGES:
                continue
            recorded[stage].add(oid)
            source, item = step['family'], item_identity(step)
            for key in [(stage, source, None), (stage, source, item)]:
                matches[key].setdefault(oid, []).append(step)
    return dict(paths=paths, recorded=recorded, matches=dict(matches))


def context_label(inputs, field, value):
    if field == 'contacted_before_decision':
        return cohorts._yes_no(value)
    if field == 'routed_task_id':
        return next((a['question'] or a['title'] for a in inputs.answers.values()
                     if a.get('context', {}).get(field) == value), str(value))
    if field == 'action_space_id':
        return ' / '.join(label for _, label in inputs.options.get(value, [])) or str(value)
    return str(value)


def _criteria_errors(inputs, ids, context, themes, evidence, index, selected_type):
    errors = []
    kinds = {inputs.answers[oid]['type'] for oid in ids}
    if selected_type is not None and kinds - {selected_type}:
        errors.append('The population contains observations outside the selected agent type')
    if selected_type is None and len(kinds) == 1:
        selected_type = next(iter(kinds))
    if (themes or evidence) and selected_type is None:
        errors.append('Select one agent type before applying semantic criteria')
    unknown = set(context) - CONTEXT.keys()
    if unknown:
        errors.append(f'Unknown context criteria: {sorted(unknown)}')
    catalogue = inputs.themes.get(selected_type, {})
    for theme in themes:
        if theme not in catalogue:
            errors.append(f'Theme {theme!r} is not in the selected agent type catalogue')
    available = getattr(inputs, 'available_tables', None)
    if themes and available is not None:
        for table in ('high_level_category_table', 'category_presence_table'):
            if table not in available:
                errors.append(f'Selected themes unavailable: {table} was not recorded or loaded')
    if evidence and available is not None and 'chain_step_table' not in available:
        errors.append('Selected evidence unavailable: chain_step_table was not recorded or loaded')
    projection_error = getattr(inputs, 'projection_errors', {}).get('chains')
    if evidence and projection_error:
        errors.append(f'Selected evidence unavailable: {projection_error}')
    # Validate against the type catalogue, rather than the filtered membership:
    # filtering out an occurrence must not turn a valid saved item into an error.
    catalogue_index = index
    if evidence and selected_type is not None:
        type_ids = [oid for oid, answer in inputs.answers.items() if answer['type'] == selected_type]
        if not set(type_ids).issubset(index['paths']):
            catalogue_index = evidence_index(inputs, type_ids)
    families = set(cohorts.FAMILY_ORDER) | set(cohorts.FAMILIES.values())
    for criterion in evidence:
        if len(criterion) != 3:
            errors.append(f'Invalid evidence criterion: {criterion!r}')
            continue
        stage, source, item = criterion
        if (source in ('Agent message', 'Announcement') and available is not None
                and 'evidence_catalog_table' not in available):
            errors.append('Selected message origin unavailable: evidence_catalog_table was not recorded or loaded')
        if stage not in STAGES:
            errors.append(f'Unknown reasoning stage: {stage!r}')
        if source not in families:
            errors.append(f'Unknown evidence source: {source!r}')
        if item is not None and criterion not in catalogue_index['matches']:
            errors.append(f'Evidence item {item!r} is not recorded for the selected agent type and stage')
    return errors, selected_type


def build(inputs, ids, context=(), themes=(), evidence=(), index=None, selected_type=None):
    """Partition observations by typed criterion values and report excluded records."""
    ids = sorted(set(ids))
    context, themes = sorted(set(context)), sorted(set(themes))
    evidence = sorted(set(tuple(e) for e in evidence), key=identity)
    unknown_ids = set(ids) - inputs.answers.keys()
    if unknown_ids:
        raise ValueError(f'Unknown observation IDs: {sorted(unknown_ids)}')
    index = index if index is not None else evidence_index(inputs, ids)
    definitions = ([['context', key] for key in context] + [['theme', key] for key in themes]
                   + [['evidence', *key] for key in evidence])
    errors, selected_type = _criteria_errors(inputs, ids, context, themes, evidence, index, selected_type)
    if errors:
        return dict(cohorts=[], excluded={'Invalid criteria': len(ids)},
                    excluded_members={'Invalid criteria': ids}, coverage={}, coverage_members={},
                    total=len(ids), valid=False, errors=errors, criteria=definitions,
                    selected_type=selected_type)
    grouped, values_by_key, excluded = defaultdict(list), {}, defaultdict(list)
    coverage = Counter()
    coverage_members = defaultdict(list)
    for oid in ids:
        answer = inputs.answers[oid]
        available = getattr(inputs, 'available_tables', None)
        status_available = ('observation_profile_table' in available if available is not None
                            else bool(inputs.profile_status))
        state = eligibility(dict(semantic_status=inputs.profile_status.get(oid),
                                 status_available=status_available))
        if not state['eligible']:
            excluded[state['reason']].append(oid)
            continue
        if state['reason']:
            coverage[state['reason']] += 1
            coverage_members[state['reason']].append(oid)
        raw = answer.get('context', {})
        if any(not observed(raw.get(key)) for key in context):
            excluded['Selected context value missing'].append(oid)
            continue
        values = [raw[key] for key in context]
        values += [theme in inputs.present.get(oid, ()) for theme in themes]
        for key in evidence:
            value = ('stage unrecorded' if oid not in index['recorded'][key[0]] else
                     'used' if oid in index['matches'].get(key, {}) else 'did not use')
            values.append(value)
            if value == 'stage unrecorded':
                reason = f'{STAGES[key[0]]} stage unrecorded'
                if oid not in coverage_members[reason]:
                    coverage[reason] += 1
                    coverage_members[reason].append(oid)
        token = identity([definitions, values])
        values_by_key[token] = values
        grouped[token].append(oid)
    result = []
    for token, members in grouped.items():
        values = values_by_key[token]
        parts = []
        for definition, value in zip(definitions, values):
            kind, key, *rest = definition
            if kind == 'context':
                parts.append((CONTEXT[key], context_label(inputs, key, value)))
            elif kind == 'theme':
                label = inputs.themes.get(inputs.answers[members[0]]['type'], {}).get(key, key)
                parts.append((label, 'present' if value else 'absent'))
            else:
                source, item = rest
                parts.append((f'{STAGES[key]} · {source}' + (f' · {item}' if item else ''), value))
        result.append(dict(id=hashlib.sha256(token.encode()).hexdigest(), parts=parts,
                           defining_values=values, criteria=definitions,
                           label=' · '.join(f'{name}: {value}' for name, value in parts) or 'All answers',
                           answers=members, n=len(members),
                           agents=len({agent_token(inputs.answers[i]) for i in members}),
                           agent_tokens=sorted({agent_token(inputs.answers[i]) for i in members})))
    return dict(cohorts=sorted(result, key=lambda c: (-c['n'], c['id'])),
                excluded={reason: len(members) for reason, members in excluded.items()},
                excluded_members=dict(excluded), coverage=dict(coverage),
                coverage_members=dict(coverage_members), total=len(ids), valid=True, errors=[],
                criteria=definitions, selected_type=selected_type)


def decisions(inputs, cohort):
    """Project membership into separate task/action-space outcome denominators."""
    partitions = defaultdict(list)
    for oid in cohort['answers']:
        answer = inputs.answers[oid]
        partitions[answer['task'], answer['space']].append(oid)
    result = []
    for (task, space), members in partitions.items():
        decision = cohorts.build(inputs, members)[0]
        decision['id'] = identity([task, space])
        decision['space'] = space
        group = decision['cohorts'][0]
        group.update(id=cohort['id'], label=cohort['label'], parts=cohort['parts'])
        result.append(decision)
    return sorted(result, key=lambda d: d['order'])
