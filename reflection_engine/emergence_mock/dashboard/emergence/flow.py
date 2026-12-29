"""Fractional evidence flows. Saved reasoning is descriptive, not a causal attribution.

No UI or run-folder writes. The local component receives per-answer weights and agent
ids for zooming, plus short evidence labels. Answer text and full evidence stay in Python.
"""
import csv
import hashlib
import io
import json
import math
import random
from collections import Counter, defaultdict

import numpy as np

from . import cohorts
from .labels import SEPARATOR, source_path, source_nodes
from .identity import agent_token, display_identity, picker_labels

FAMILY_ORDER = cohorts.FAMILY_ORDER
TITLES = ['Opening evidence', 'Supporting evidence', 'Closing evidence', 'Outcome']
STAGES = ['framing', 'narrowing', 'decision']
COLOURS = ['#3987e5', '#d95926', '#199e70']
GROUP_COLOURS = ['#c98500', '#d55181', '#9085e9']
OTHER, OPEN = '__other__', '__open__'
OTHER_PREFIX = '\u001eother:'
CONTRACT_VERSION = 'evidence-flow-v4'


def leaves(path, view, inputs):
    """Three unit-mass columns of (label path, weight), before any folding."""
    if view not in ('source', 'theme'):
        raise ValueError('Unknown flow view')
    result = []
    for stage in STAGES:
        steps = [s for s in path['steps'] if s['stage'] == stage]
        column = []
        for step in steps:
            base = source_path(step)
            themes = inputs.step_themes.get((path['id'], step.get('ref'))) or ['__unlabelled__']
            paths = [base] if view == 'source' else [(t, *base) for t in themes]
            column.extend((p, 1 / len(steps) / len(paths)) for p in paths)
        result.append(column or [(('No step recorded',), 1.0)])
    return result


def constraints(clicks, wire_keys=None):
    """Replay browser history, replacing each column's previous prefix."""
    result = {}
    if clicks is not None and not isinstance(clicks, (list, tuple)):
        raise ValueError('Invalid zoom history')
    for index, click in enumerate(clicks or []):
        if not isinstance(click, dict):
            raise ValueError('Invalid zoom click')
        if 'observation' in click:
            if (index != len(clicks) - 1 or len(click) != 1
                    or not isinstance(click['observation'], str) or not click['observation']):
                raise ValueError('Invalid observation selection')
            result['observation'] = click['observation']
            continue
        c = click.get('c')
        if type(c) is not int or c not in range(4):
            raise ValueError('Invalid zoom column')
        for col, path in [(c, click.get('a')), (c + 1, click.get('b'))]:
            if path is None:
                continue
            if col > 3 or not isinstance(path, (tuple, list)) or not path or not all(isinstance(s, str) for s in path):
                raise ValueError('Invalid zoom path')
            def decode(part):
                if part.startswith(OTHER_PREFIX):
                    return OTHER_PREFIX + json.dumps([wire_keys.get(v, v) for v in json.loads(part[len(OTHER_PREFIX):])], ensure_ascii=False, separators=(',', ':')) if wire_keys else part
                return wire_keys.get(part, part) if wire_keys else part
            result[col] = tuple(decode(part) for part in path)
    return result


def _prefix(path, prefix):
    if prefix and prefix[-1].startswith(OTHER_PREFIX):
        parent, allowed = prefix[:-1], json.loads(prefix[-1][len(OTHER_PREFIX):])
        return path[:len(parent)] == parent and len(path) > len(parent) and path[len(parent)] in allowed
    return path[:len(prefix)] == prefix


def _child(path, prefix):
    depth = len(prefix) - (bool(prefix) and prefix[-1].startswith(OTHER_PREFIX))
    return path[:min(len(path), depth + 1)]


def zoom(private, view, constraints, subset=None):
    """Reference zoom mathematics. Exact weights stay here; rounding is a wire concern.

    A folded Other carries its omitted next labels in a reserved final path token.
    Opening it reveals those siblings at the same depth, without skipping a level.
    """
    data = private[view]
    if subset is not None:
        model = zoom(private, view, constraints)
        return _head_counts(data, model, constraints, subset)
    observation = constraints.get('observation')
    prefixes = {int(c): tuple(p) for c, p in constraints.items() if c != 'observation'}
    if observation is None and not prefixes and 'top_model' in data:
        return _head_counts(data, dict(mass=len(data['strands']), answers=[r['id'] for r in data['strands']], **data['top_model']), prefixes)
    totals, records = [Counter() for _ in range(4)], []
    expandable = [set() for _ in range(4)]
    for record in data['strands']:
        if observation is not None and record['id'] != observation:
            continue
        cols = [list(col) for col in record['cols']] + [[((record['outcome'],), 1.0)]]
        matched, weights, z = [], [], 1.0
        for c, column in enumerate(cols):
            matching = [(path, w) for path, w in column if c not in prefixes or _prefix(path, prefixes[c])]
            wc = sum(w for _, w in matching)
            if c in prefixes:
                z *= wc
            matched.append(matching); weights.append(wc)
        if z <= 0:
            continue
        distributions = []
        for c, column in enumerate(matched):
            distribution = Counter()
            for path, w in column:
                child = _child(path, prefixes.get(c, ()))
                if len(child) < len(path):
                    expandable[c].add(child)
                distribution[child] += w / weights[c]
            distributions.append(distribution)
            totals[c].update({p: z * w for p, w in distribution.items()})
        records.append((record, z, distributions))
    folds, columns, orders = [], [], []
    labels = data['labels']
    for c, total in enumerate(totals):
        prefix = prefixes.get(c, ())
        opened_other = bool(prefix) and prefix[-1].startswith(OTHER_PREFIX)
        limit = 12 if prefix else data['top']
        ranked = sorted(total, key=lambda p: (-total[p], labels.get(p[-1], p[-1])))
        keep = ranked if (c == 3 and not prefix) or opened_other else ranked[:limit]
        # At the top use the original retained set, including compare's shared folding.
        if observation is None and not prefixes and c < 3:
            keep = [p for p in ranked if p[0] in data['retained'][c]]
        omitted = [p for p in ranked if p not in keep]
        parent = prefix[:-1] if opened_other else prefix
        other_path = (*parent, OTHER_PREFIX + json.dumps([p[-1] for p in omitted], ensure_ascii=False, separators=(',', ':')))
        fold = {p: p if p in keep else other_path for p in total}
        folded = Counter()
        for p, w in total.items():
            folded[fold[p]] += w
        def order(p):
            if p == other_path:
                return (data['orders'][c].index(OTHER) if not prefix and OTHER in data['orders'][c] else 999, 0, '')
            if not prefix:
                if c < 3 and (prefixes or observation is not None):
                    if view == 'source':
                        return (FAMILY_ORDER.index(p[0]) if p[0] in FAMILY_ORDER else 998, 0, p[0])
                    return (0, -folded[p], labels.get(p[0], p[0]))
                original = data['orders'][c]
                return (original.index(p[0]) if p[0] in original else 998, 0, '')
            return (0, -folded[p], labels.get(p[-1], p[-1]))
        paths = sorted(folded, key=order)
        orders.append(paths); folds.append(fold)
        columns.append(dict(title=TITLES[c], nodes=[dict(
            id=OTHER if not prefix and p == other_path else SEPARATOR.join(p), path=list(p),
            label=('Other' if not prefix else f'Other ({len(omitted)} more)') if p == other_path else labels.get(p[-1], p[-1]),
            w=folded[p], terminal=p != other_path and p not in expandable[c]
        ) for p in paths]))
    node_ids = [{tuple(n['path']): n['id'] for n in col['nodes']} for col in columns]
    links = [dict() for _ in range(3)]
    for record, z, ds in records:
        fc = []
        for c, distribution in enumerate(ds):
            column = Counter()
            for p, w in distribution.items():
                column[node_ids[c][folds[c][p]]] += w
            fc.append(column)
        for c in range(3):
            for a, wa in fc[c].items():
                for b, wb in fc[c + 1].items():
                    row = links[c].setdefault((a, b), dict(a=a, b=b, w=0.0, outcome=Counter(), group=Counter()))
                    w = z * wa * wb
                    row['w'] += w; row['outcome'][record['outcome']] += w
                    if record['group'] is not None:
                        row['group'][record['group']] += w
    positions = [{n['id']: i for i, n in enumerate(col['nodes'])} for col in columns]
    model = dict(mass=sum(z for _, z, _ in records), answers=[r['id'] for r, _, _ in records],
                columns=columns, links=[sorted(rows.values(), key=lambda r: (positions[c][r['a']], positions[c+1][r['b']])) for c, rows in enumerate(links)])

    return _head_counts(data, model, constraints)


def _head_counts(data, model, constraints, subset=None):
    """Attach distinct-answer counts; subset weights use the full model's folding."""
    import copy
    if subset is not None:
        model = copy.deepcopy(model)
    observation = constraints.get('observation')
    prefixes = {int(c): tuple(path) for c, path in constraints.items() if c != 'observation'}
    allowed = None if subset is None else set(subset)
    nodes = model["columns"]
    for column in nodes:
        for node in column["nodes"]:
            node.update(answers=0, outcomes=Counter(), members=[])
            if allowed is not None:
                node["w"] = 0.0
    link_index = []
    for rows in model["links"]:
        link_index.append({(row["a"], row["b"]): row for row in rows})
        for row in rows:
            row.update(answers=0, outcomes=Counter(), members=[])
            if allowed is not None:
                row.update(w=0.0, outcome=Counter(), group=Counter())
    included, mass = [], 0.0
    for index, record in enumerate(data["strands"]):
        if observation is not None and record['id'] != observation:
            continue
        if allowed is not None and index not in allowed:
            continue
        columns = [list(col) for col in record["cols"]] + [[((record["outcome"],), 1.0)]]
        matching, z = [], 1.0
        for c, column in enumerate(columns):
            found = [(path, w) for path, w in column if c not in prefixes or _prefix(path, prefixes[c])]
            total = sum(w for _, w in found)
            if c in prefixes:
                z *= total
            matching.append((found, total))
        if z <= 0:
            continue
        included.append(record["id"])
        mass += z
        shares = []
        for c, (column, total) in enumerate(matching):
            weights = {}
            for node in nodes[c]["nodes"]:
                share = sum(w for path, w in column if _prefix(path, tuple(node["path"]))) / total
                if share <= 0:
                    continue
                weights[node["id"]] = share
                node["answers"] += 1
                node["members"].append(record["id"])
                node["outcomes"][record["outcome"]] += 1
                if allowed is not None:
                    node["w"] += z * share
            shares.append(weights)
        for c in range(3):
            for a, wa in shares[c].items():
                for b, wb in shares[c + 1].items():
                    row = link_index[c][a, b]
                    row["answers"] += 1
                    row["members"].append(record["id"])
                    row["outcomes"][record["outcome"]] += 1
                    if allowed is not None:
                        w = z * wa * wb
                        row["w"] += w
                        row["outcome"][record["outcome"]] += w
                        if record["group"] is not None:
                            row["group"][record["group"]] += w
    model.update(mass=mass if allowed is not None else model["mass"], answers=included)
    return model


def zoom_members(private, view, constraints):
    if view not in private:
        return []
    return zoom(private, view, constraints)['answers']


def answer_columns(path, view, inputs):
    """Four unit-mass distributions, or None for an answer with no steps."""
    if not path['steps']:
        return None
    if view not in ('source', 'theme'):
        raise ValueError('Unknown flow view')
    columns = []
    for stage in STAGES:
        steps = [s for s in path['steps'] if s['stage'] == stage]
        weights = defaultdict(float)
        for step in steps:
            nodes = ([step['family']] if view == 'source' else
                     inputs.step_themes.get((path['id'], step.get('ref'))) or ['__unlabelled__'])
            for node in nodes:
                weights[node] += 1 / len(steps) / len(nodes)
        columns.append(dict(weights) or {'No step recorded': 1.0})
    columns.append({path['action'] or OPEN: 1.0})
    return columns


def _entropy(weights):
    total = sum(weights)
    return -sum(w / total * math.log2(w / total) for w in weights if w > 0) if total else 0.0


def _routes(records, groups):
    labels = [groups[r[0]] for r in records]
    counts = Counter(labels)
    if len(counts) < 2 or min(counts.values()) < 5:
        return None
    keys = sorted({k for _, cols in records for k in cols[2]})
    rest = np.array([[cols[2].get(k, 0) for k in keys] for _, cols in records], dtype=float)
    n = len(labels)
    hg, hr = _entropy(counts.values()), _entropy(rest.sum(axis=0))
    denominator = min(hg, hr)
    # A constant rest node cannot separate groups; define its descriptive score as zero.
    if denominator <= 1e-12:
        return dict(value=0.0, chance95=0.0, verdict='within what chance gives')
    names = sorted(counts)
    label_ids = [names.index(k) for k in labels]
    rng = random.Random(20261111)
    permutations = [label_ids[:]]
    shuffled = label_ids[:]
    for _ in range(1000):
        rng.shuffle(shuffled)
        permutations.append(shuffled[:])
    permutation = np.asarray(permutations)
    # These small count contractions do not need a platform BLAS backend.
    joint = np.stack([np.einsum('pa,ar->pr', permutation == g, rest, optimize=False) / n
                      for g in range(len(names))], axis=1)
    expected = np.array([counts[g] / n for g in names])[:, None] * rest.sum(axis=0)[None, :] / n
    with np.errstate(divide='ignore', invalid='ignore'):
        terms = np.where(joint > 0, joint * np.log2(np.divide(joint, expected, out=np.ones_like(joint), where=expected > 0)), 0)
    scores = np.clip(terms.sum(axis=(1, 2)) / denominator, 0, 1)
    threshold = float(np.percentile(scores[1:], 95))
    value = float(scores[0])
    return dict(value=value, chance95=threshold,
                verdict='within what chance gives' if value <= threshold + 1e-12 else 'more than chance gives')


def _labels(inputs, ids):
    labels = {'__unlabelled__': 'Unlabelled', OTHER: 'Other', OPEN: 'Open answer'}
    for oid in ids:
        labels.update(inputs.themes.get(inputs.answers[oid]['type'], {}))
    return labels


def measures(records, labels, groups=None):
    n = len(records)
    totals = [Counter() for _ in range(4)]
    for _, cols in records:
        for total, weights in zip(totals, cols):
            total.update(weights)
    def top(column):
        return sorted(column, key=lambda k: (-column[k], labels.get(k, k)))[0] if column else None
    outcome = top(totals[3])
    result = dict(top_outcome=[totals[3][outcome] / n, labels.get(outcome, outcome)] if n else None)
    for key, index in [('rest', 2), ('narrow', 1)]:
        node = top(totals[index])
        result[key] = [2 ** _entropy(totals[index].values()), labels.get(node, node), totals[index][node] / n] if n >= 5 else None
    route_groups = groups if groups and len(set(groups.values())) > 1 else {oid: next(iter(cols[3])) for oid, cols in records}
    result['routes'] = _routes(records, route_groups) if records else None
    return result


def _folding(records, view, labels, top):
    keep = []
    for c in range(3):
        total = Counter()
        for _, cols in records:
            total.update(cols[c])
        keep.append(sorted(total, key=lambda k: (-total[k], labels.get(k, k)))[:top])
    return keep


def profile_attributes(inputs, ids):
    """Attributes with 2–3 recorded values and four distinct agents per value.

    Missing facts stay explicit as a neutral band; no profile value is inferred.
    """
    agents = sorted({(inputs.answers[i]['type'], agent_token(inputs.answers[i])) for i in ids})
    names = set.union(*(set(inputs.profiles.get(a, {})) for a in agents)) if agents else set()
    result = []
    for name in sorted(names):
        counts = Counter(inputs.profiles.get(a, {}).get(name) for a in agents)
        missing = counts.pop(None, 0)
        if 2 <= len(counts) <= 3 and min(counts.values()) >= 4:
            result.append(dict(name=name, values=sorted(counts), counts=dict(counts),
                               missing=missing, assignments=[inputs.profiles.get((inputs.answers[i]['type'], agent_token(inputs.answers[i])), {}).get(name) for i in ids]))
    return result


def build(inputs, ids, *, rules=None, groups=None, top=6, context=None, keep=None, node_order=None):
    ids = sorted(set(ids))
    paths = cohorts.paths(inputs, ids, rules)
    included = [p for p in paths if p['steps']]
    used = [p['id'] for p in included]
    options = []
    for oid in ids:
        for key, label in inputs.options.get(inputs.answers[oid]['space'], []):
            if key not in dict(options):
                options.append((key, label))
    if any(not p['action'] for p in included):
        options.append((OPEN, 'Open answer'))
    labels = _labels(inputs, ids) | dict(options)
    agent_labels = picker_labels(path['agent'] for path in included)
    for path in included:
        labels[agent_token(path)] = agent_labels[agent_token(path)]
        for step in path['steps']:
            labels.update(source_nodes(step))
    group_map = {oid: g['id'] for g in (groups or []) for oid in g['answers']}
    if groups is not None and any(i not in group_map for i in used):
        raise ValueError('Each answer needs a group')
    identity = [CONTRACT_VERSION, context, ids, rules or {}, [(g['id'], g['answers']) for g in groups or []], top, keep, node_order]
    payload = dict(id=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(), n=len(used),
                   skipped=len(ids)-len(used), outcomes=[dict(key=k, label=l, colour=COLOURS[i] if i<3 else '#8e939b') for i,(k,l) in enumerate(options)],
                   groups=[dict(key=g['id'], label=g['label'], colour=GROUP_COLOURS[i % 3]) for i,g in enumerate(groups)] if groups is not None else None,
                   measurement=dict(revision=list(getattr(inputs, 'revision', ())),
                       measurement_digest=(getattr(inputs, 'reference', {}).get('measurement_sha256') or getattr(inputs, 'reference', {}).get('legacy_artifact_sha256')),
                       parent_dataset_digest=getattr(inputs, 'reference', {}).get('parent_dataset_sha256'),
                       run_id=getattr(inputs, 'reference', {}).get('run_id')),
                   views={}, selected=None, attributes=profile_attributes(inputs, used), _private={})
    for view in ('source', 'theme'):
        records = [(p['id'], answer_columns(p, view, inputs)) for p in included]
        retained = keep[view] if keep else _folding(records, view, labels, top)
        folded, totals = [], [Counter() for _ in range(4)]
        for oid, cols in records:
            fc = []
            for c, weights in enumerate(cols):
                f = Counter()
                for k,w in weights.items():
                    f[k if c == 3 or k in retained[c] else OTHER] += w
                fc.append(dict(f)); totals[c].update(f)
            folded.append((oid, fc))
        columns = []
        orders = []
        for c,total in enumerate(totals):
            if c == 3:
                order = [k for k,_ in options if k in total]
            elif node_order:
                order = [k for k in node_order[view][c] if k in total]
            elif view == 'source':
                rank = {k:i for i,k in enumerate(FAMILY_ORDER)}
                order = sorted(total, key=lambda k: (rank.get('Other' if k == OTHER else k, 99), labels.get(k,k)))
            else:
                order = sorted(total, key=lambda k: (k == OTHER, -total[k], labels.get(k,k)))
            orders.append(order)
            columns.append(dict(title=TITLES[c], nodes=[dict(id=k,label=labels.get(k,k),w=total[k]) for k in order]))
        links = []
        for c in range(3):
            aggregate = {}
            for oid, cols in folded:
                outcome = next(iter(cols[3]))
                for a,wa in cols[c].items():
                    for b,wb in cols[c+1].items():
                        row = aggregate.setdefault((a,b), dict(a=a,b=b,w=0.0,outcome=Counter(),group=Counter()))
                        w = wa*wb
                        row['w'] += w; row['outcome'][outcome] += w
                        if groups is not None:
                            row['group'][group_map[oid]] += w
            links.append(sorted(aggregate.values(), key=lambda r: (orders[c].index(r['a']), orders[c+1].index(r['b']))))
        payload['views'][view] = dict(noun='sources' if view=='source' else 'themes', columns=columns, links=links,
                                      measures=measures(records, labels, group_map if groups is not None else None),
                                      contributions=[[[[orders[c].index(k), w] for k, w in col.items()]
                                                      for c, col in enumerate(cols)] for _, cols in folded] if payload['attributes'] else [])
        strands = [dict(id=p['id'], agent=agent_token(p), outcome=p['action'] or OPEN,
                        group=group_map.get(p['id']), cols=leaves(p, view, inputs),
                        occurrences=[dict(ref=s.get('ref'), position=s.get('position'), stage=s['stage'], path=source_path(s)) for s in p['steps']]) for p in included]
        payload['_private'][view] = dict(folded=folded, raw=records, labels=labels, strands=strands,
                                         retained=retained, orders=orders, top=top)
        detail = zoom(payload['_private'], view, {})
        for col, zoom_col in zip(columns, detail['columns']):
            by_id = {n['id']: n for n in zoom_col['nodes']}
            for node in col['nodes']:
                node.update({k: by_id[node['id']][k] for k in ('path', 'terminal')})
        pool, indices, answers = [], {}, []
        for record in strands:
            cols = []
            for column in record['cols']:
                encoded = []
                for path, w in column:
                    if path not in indices:
                        indices[path] = len(pool); pool.append(path)
                    encoded.append([indices[path], w])
                cols.append(encoded)
            answers.append({k: record[k] for k in ('id', 'agent', 'outcome', 'group')} | dict(cols=cols))
        payload['views'][view]['strands'] = dict(paths=pool, answers=answers, retained=retained,
                                               labels=labels)
        payload['_private'][view]['top_model'] = dict(columns=columns, links=links)
        zoom(payload['_private'], view, {})
    payload["has_themes"] = any(inputs.step_themes.get((p["id"], s.get("ref"))) for p in included for s in p["steps"])
    return payload


def wire_keys(payload):
    """Stable compact event tokens; full semantic identities remain in Python."""
    keys = {record['agent'] for data in payload['_private'].values() if isinstance(data, dict)
            for record in data.get('strands', [])}
    keys.update(part for data in payload['_private'].values() if isinstance(data, dict)
                for record in data.get('strands', []) for col in record['cols'] for path, _ in col
                for part in path if part.startswith('__item__:'))
    return {full: '~' + str(n) for n, full in enumerate(sorted(keys))}


def public(payload):
    """Round only at the wire boundary; keep exact fractions for measures and membership."""
    def walk(x):
        if isinstance(x, float):
            return round(x, 4)
        if isinstance(x, dict):
            return {k:walk(v) for k,v in x.items() if not k.startswith('_private')}
        if isinstance(x, (list,tuple)):
            return [walk(v) for v in x]
        return x
    result = walk(payload)
    tokens = wire_keys(payload)
    # Repeated theme/source/fact labels dominate a larger selection. Intern only
    # the path labels on the wire; the component restores the documented paths
    # synchronously, before rendering. No numerical precision is lost here.
    for model in result.get('views', {}).values():
        # Counts are derived from strands in the browser, avoiding duplicate wire data.
        for column in model.get("columns", []):
            for node in column["nodes"]:
                node.pop("answers", None)
                node.pop("outcomes", None)
                node.pop("members", None)
        for links in model.get("links", []):
            for link in links:
                link.pop("answers", None)
                link.pop("outcomes", None)
                link.pop("members", None)
        strands = model.get('strands')
        if strands is None:
            continue
        used = {part for path in strands['paths'] for part in path} | {r['agent'] for r in strands['answers']} | {o['key'] for o in payload['outcomes']} | {OTHER, '__unlabelled__'}
        strands['labels'] = {tokens.get(k, k): v for k, v in strands['labels'].items() if k in used}
        for record in strands['answers']:
            record['agent'] = tokens.get(record['agent'], record['agent'])
        vocabulary, index, codes = [], {}, []
        for path in strands.pop('paths'):
            coded = []
            for label in path:
                label = tokens.get(label, label)
                if label not in index:
                    index[label] = len(vocabulary); vocabulary.append(label)
                coded.append(index[label])
            codes.append(coded)
        strands.update(path_labels=vocabulary, path_codes=codes)
    for attribute in result.get('attributes', []):
        values = attribute['values']
        attribute['assignment_codes'] = [values.index(value) if value in values else None
                                         for value in attribute.pop('assignments')]
    agents = {record['agent'] for data in payload['_private'].values() for record in data.get('strands', [])}
    result['agent_tokens'] = {wire: full for full, wire in tokens.items() if full in agents}
    result['detail_labels'] = {}
    for model in result.get('views', {}).values():
        result['detail_labels'].update(model.get('strands', {}).pop('labels', {}))
    return result


def members(payload, view, column, node, other=None):
    if view not in payload['_private'] or not isinstance(column, int) or column not in range(4):
        return []
    if other is not None and column == 3:
        return []
    return [oid for oid, cols in payload['_private'][view]['folded'] if cols[column].get(node,0)>0
            and (other is None or cols[column+1].get(other,0)>0)]


def _comparison_identity(decision):
    if decision.get('action_space_identity') is not None:
        return decision['action_space_identity']
    if decision.get('space') not in (None, ''):
        return ('recorded', decision['space'])
    return ('inferred', tuple(tuple(option) for option in decision['options']))


def siblings(decisions, selected):
    matches = [d for d in decisions if _comparison_identity(d) == _comparison_identity(selected)]
    index = next((i for i, d in enumerate(matches) if d['id'] == selected['id']), 0)
    start = max(0, index - 3)
    return matches[start:start + 4]


def compare(inputs, decisions, *, rules=None, context=None):
    ids = [i for d in decisions for c in d['cohorts'] for i in c['answers']]
    joint = build(inputs, ids, rules=rules, context=context)
    keep, order = {}, {}
    for view in ('source','theme'):
        keep[view] = _folding(joint['_private'][view]['raw'], view, joint['_private'][view]['labels'], 6)
        order[view] = [[n['id'] for n in col['nodes']] for col in joint['views'][view]['columns'][:3]]
    result = []
    for d in decisions:
        ids = [i for c in d['cohorts'] for i in c['answers']]
        split = len(d['cohorts']) > 1
        p = build(inputs, ids, rules=rules, groups=d['cohorts'] if split else None, context=[context,d['id']], keep=keep,node_order=order)
        p['title'] = 'Decision point ' + ', '.join(map(str,d['points']))
        p['question'] = d['question'] or d['title']
        p['comparison_identity_status'] = d.get('comparison_identity_status', 'recorded' if d.get('space') not in (None, '') else 'inferred')
        result.append(p)
    return result


def csv_files(payload, view, *, prefixes=None, subset=None):
    """Export the current depth/subset with exact observation and typed-agent IDs."""
    model = zoom(payload['_private'], view, prefixes or {}, subset)
    nodes, links = io.StringIO(), io.StringIO()
    records = {r['id']: r for r in payload['_private'][view]['strands']}
    metadata = payload.get('measurement', {})
    fields = ['observation_ids', 'agent_tokens', 'selected_answers', 'fractional_mass', 'denominator',
              'graph_id', 'measurement_revision', 'measurement_digest', 'parent_dataset_digest']

    def details(ids):
        return [json.dumps(ids, ensure_ascii=False),
                json.dumps(sorted({records[i]['agent'] for i in ids}), ensure_ascii=False),
                len(model['answers']), model['mass'], payload['n'], payload['id'],
                json.dumps(metadata.get('revision', []), ensure_ascii=False),
                metadata.get('measurement_digest'), metadata.get('parent_dataset_digest')]

    w = csv.writer(nodes)
    w.writerow(['view', 'column', 'node', 'label', 'weight', 'share', 'answers', *fields])
    for col in model['columns']:
        for node in col['nodes']:
            if not node['w']:
                continue
            w.writerow([view, col['title'], node['id'], node['label'], node['w'],
                        node['w'] / model['mass'] if model['mass'] else 0, node.get('answers', 0),
                        *details(node.get('members', []))])
    keys = [o['key'] for o in payload['outcomes']]
    w = csv.writer(links)
    w.writerow(['view', 'from column', 'from', 'to', 'weight', *keys, 'answers',
                *[k + ' answers' for k in keys], *fields])
    for c, rows in enumerate(model['links']):
        for row in rows:
            if not row['w']:
                continue
            w.writerow([view, TITLES[c], row['a'], row['b'], row['w'],
                        *[row['outcome'].get(k, 0) for k in keys], row.get('answers', 0),
                        *[row.get('outcomes', {}).get(k, 0) for k in keys],
                        *details(row.get('members', []))])
    return nodes.getvalue(), links.getvalue()
