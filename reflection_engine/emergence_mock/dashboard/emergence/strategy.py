"""Exact source-tag convergence within an outcome; flags are candidates for reading."""
from collections import Counter, defaultdict
import re

from . import cohorts, labels
from .identity import display_identity, agent_token, picker_labels

MIN_ANSWERS = 5
THRESHOLD = 0.60
STAGES = ("opening", "supporting", "closing")
RECORDED_STAGES = ("framing", "narrowing", "decision")


def signature(path):
    """Each stage is a distinct tag set; an unrecorded stage is unclassifiable."""
    return tuple(frozenset(s["family"] for s in path["steps"] if s["stage"] == stage) or None
                 for stage in RECORDED_STAGES)


def _key(pattern):
    if isinstance(pattern, frozenset):
        return " + ".join(sorted(pattern))
    return " / ".join(_key(stage) for stage in pattern)


def assess(patterns, threshold=THRESHOLD):
    """Count each classifiable answer once; ties never supply a baseline."""
    counts = Counter(p for p in patterns if p is not None and
                     (not isinstance(p, tuple) or all(s is not None for s in p)))
    counts = dict(sorted(counts.items(), key=lambda item: (-item[1], _key(item[0]))))
    n = sum(counts.values())
    top = next(iter(counts), None)
    k = counts.get(top, 0)
    unique = sum(value == k for value in counts.values()) == 1

    def status(cutoff):
        if n < MIN_ANSWERS:
            return "too few"
        if k == n:
            return "fully convergent"
        return "dominant" if unique and k / n >= cutoff else "mixed"

    usual, at_50, at_70 = status(threshold), status(.50), status(.70)
    return dict(n=n, status=usual, top=top, top_count=k, counts=counts,
                depends_on_cutoff=at_50 != usual or at_70 != usual, at_50=at_50, at_70=at_70)


def groups(inputs, ids, rules=None, *, paths=None):
    """One block per coded outcome, in catalogue order, for a single decision's answers.

    Optional precomputed paths let the panel and the underlying answer rows share one read.
    Behind-tag counts are distinct-answer counts, independent of tag comparison.
    """
    ids = list(dict.fromkeys(ids))
    found = cohorts.paths(inputs, ids, rules) if paths is None else paths
    eligible_ids = set(ids)
    found = {p['id']: p for p in found if p['id'] in eligible_ids}.values()
    agent_labels = picker_labels(p['agent'] for p in found)
    by_outcome = defaultdict(list)
    for path in found:
        if path["action"]:
            by_outcome[path["action"]].append(path)
    options = {}
    for i in ids:
        options.update(inputs.options.get(inputs.answers[i]["space"], ()))
    out = []
    for outcome, label in options.items():
        members = by_outcome.get(outcome, [])
        if not members:
            continue
        signatures = {p["id"]: signature(p) for p in members}
        stages = {stage: assess(sig[c] for sig in signatures.values()) for c, stage in enumerate(STAGES)}
        whole = assess(signatures.values())
        behind = {stage: defaultdict(Counter) for stage in STAGES}
        item_labels, occurrences = {}, defaultdict(list)
        for p in members:
            for c, stage in enumerate(STAGES):
                pattern = signatures[p["id"]][c]
                if pattern is None:
                    continue
                kinds = set()
                for step in p["steps"]:
                    if step["stage"] == RECORDED_STAGES[c]:
                        ladder = labels.source_path(step)
                        item_labels.update(labels.source_nodes(step))
                        item = (ladder[-1] if step['family'] in labels.MESSAGES else
                                ladder[1] if len(ladder) > 1 else ladder[0])
                        kinds.add(item)
                        occurrences[p['id']].append(dict(stage=stage, item=item, ref=step.get('ref'), position=step.get('position')))
                behind[stage][pattern].update(kinds)
        flags = []
        for c, (comparison, assessment) in enumerate([*stages.items(), ("whole argument", whole)]):
            if assessment["status"] != "dominant":
                continue
            alternatives = defaultdict(list)
            for p in members:
                sig = signatures[p["id"]]
                used = sig[c] if c < 3 else sig if all(s is not None for s in sig) else None
                if used is None or used == assessment["top"]:
                    continue
                if c == 3:
                    differences = [i for i in range(3) if used[i] != assessment["top"][i]]
                    # Omit only when stage flags already describe every same difference.
                    if all(stages[STAGES[i]]["status"] == "dominant" and
                           stages[STAGES[i]]["top"] == assessment["top"][i] for i in differences):
                        continue
                alternatives[used].append(p)
            for used, routes in sorted(alternatives.items(), key=lambda item: (-len(item[1]), _key(item[0]))):
                routes.sort(key=lambda p: tuple(int(t) if t.isdigit() else t
                                               for t in re.split(r"(\d+)", display_identity(p["agent"]))))
                flags.append(dict(comparison=comparison, usual=assessment["top"], usual_count=assessment["top_count"],
                                  used=used, used_count=assessment["counts"][used], n=assessment["n"],
                                  population='complete arguments' if comparison == 'whole argument' else 'classifiable ' + comparison + ' answers',
                                  agents=[agent_labels[agent_token(p)] for p in routes], agent_tokens=[agent_token(p) for p in routes], answers=[p["id"] for p in routes],
                                  recurring=len(routes) >= 2))
        out.append(dict(outcome=outcome, label=label, n=len(members), stages=stages, whole=whole,
                        flags=flags, item_labels=item_labels, occurrences=dict(occurrences), behind={stage: dict(patterns) for stage, patterns in behind.items()}))
    return out
