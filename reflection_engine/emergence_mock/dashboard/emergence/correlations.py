"""Label prevalence and phi on an explicit eligible answer population.

The normal wire model contains aggregates only. Answer records are opt-in
 diagnostics; selected response text is obtained through ``answer_detail``.
"""
from collections import Counter

import numpy as np

from .eligibility import eligibility
from .identity import agent_token
from .loader import DataError

MAX_LABELS = 512


def sibling_keys(ladder, parent, scope):
    if parent is not None and parent not in ladder.nodes:
        raise DataError('Selected label is unavailable in the current measurement.')
    children = (ladder.nodes[parent]["children"] if parent else
                [key for key, node in ladder.nodes.items() if node["parent"] is None])
    keys = []
    for key in children:
        if ladder.nodes[key]["level"] == 2:
            visible = [k for k in ladder.nodes[key]["children"] if k in scope.by_node]
            if len(visible) == 1:
                key = visible[0]
        keys.append(key)
    return sorted(keys, key=lambda k: (ladder.nodes[k]["label"].casefold(), k))


def _population(scope, step, cumulative):
    if not scope.steps:
        return {}
    if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step < len(scope.steps):
        raise DataError('Selected time step is unavailable in the current population.')
    end = scope.steps[step]
    return {key: row for key, row in scope.obs.items()
            if row["step"] == end or (cumulative and row["step"] < end)}


def coverage(observations):
    assessments = {key: eligibility(row) for key, row in observations.items()}
    reasons = Counter(a["reason"] for a in assessments.values() if not a["eligible"])
    frozen = sum(a["status"] == "frozen" for a in assessments.values())
    unknown = sum(a["status"] == "unknown" for a in assessments.values())
    return dict(scoped=len(observations), eligible=sum(a["eligible"] for a in assessments.values()),
                frozen=frozen, unknown=unknown,
                excluded=sum(not a["eligible"] for a in assessments.values()),
                reasons=dict(reasons), complete=bool(assessments) and frozen == len(assessments))


def answer_detail(scope, observation_id):
    """Hydrate exactly one selected observation, with its typed agent identity."""
    row = scope.obs.get(observation_id)
    if row is None:
        return None
    return dict(id=observation_id, agent=row["agent"], agent_token=agent_token(row),
                point=row["step"][0], tick=row["step"][1], task=row["task"], text=row["answer"])


def build(scope, ladder, parent, step, cumulative, *, include_answers=False):
    population = _population(scope, step, cumulative)
    eligible = {key: row for key, row in population.items() if eligibility(row)["eligible"]}
    keys = sibling_keys(ladder, parent, scope)
    if len(keys) > MAX_LABELS:
        raise DataError(f"This level has {len(keys)} labels; select a narrower level to compare at most {MAX_LABELS}.")
    frequencies = Counter(ladder.nodes[k]["label"] for k in keys)
    labels, supports, words = [], [], {}
    for j, key in enumerate(keys):
        members, agents = set(), set()
        for idx in scope.by_node.get(key, ()):
            mention = scope.rows[idx]
            observation_id = mention["obs"]
            if observation_id not in eligible:
                continue
            members.add(observation_id)
            agents.add(agent_token(eligible[observation_id]))
            if include_answers:
                words.setdefault(observation_id, {}).setdefault(j, set()).add(mention["wording"])
        node = ladder.nodes[key]
        name = node["label"]
        if frequencies[name] > 1:
            name += f" ({node['sublabel'] or key})"
        labels.append(dict(id=key, name=name, agents=len(agents), answers=len(members)))
        supports.append(members)
    n = len(eligible)
    both = np.array([[len(a & b) for b in supports] for a in supports], dtype=np.int64).reshape(len(keys), len(keys))
    counts = np.array([len(s) for s in supports], dtype=float)
    variances = counts * (n - counts)
    denominator = np.sqrt(np.outer(variances, variances))
    phi = np.divide(n * both - np.outer(counts, counts), denominator, where=denominator > 0,
                    out=np.full_like(denominator, np.nan))
    model = dict(labels=labels, n=n, coverage=coverage(population), both=both.tolist(),
                 phi=np.where(np.isfinite(phi), phi.round(8).astype(object), None).tolist(),
                 agents=len({agent_token(row) for row in eligible.values()}))
    if include_answers:
        model["answers"] = [answer_detail(scope, key) | {
            "labels": {j: sorted(values) for j, values in words.get(key, {}).items()}}
            for key in sorted(eligible, key=lambda k: (eligible[k]["step"], agent_token(eligible[k]), k))]
    return model
