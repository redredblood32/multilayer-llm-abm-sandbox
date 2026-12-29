"""Parallel worlds: the same persons observed under several declared conditions (layout within_person).

World order is the order in which arms first appear in `Study.assignments`. The Start Reflection
builder writes the control world first, so `world_order(study)[0]` is the control. Everything here is
descriptive or a pre-fit identity check; the inferential design test stays in `inference.permutations`.
"""
from collections import Counter, defaultdict
from itertools import combinations
from copy import deepcopy
import math

from .contracts import Decision, digest

EXTERNAL_SENDER_KIND = "external_message"


def local_decisions(decision):
    """Independent menu samples, with identities stable under changes in another world."""
    from .cohorts import missing_stats
    result = []
    for world in decision.meta["worlds"]["order"]:
        rows = [r for r in decision.rows if r.arm == world]
        missing = [r for r in decision.missing if r.get("arm") == world]
        meta = deepcopy(decision.meta)
        meta.pop("worlds")
        meta.pop("world_fits", None)
        meta.pop("fit", None)
        signature = digest(["world_menu.v1", meta["signature_sha256"], world])
        identity = "COH_" + signature[:24]
        counts = {o: sum(r.choice == o for r in rows) for o in meta["options"]}
        support = {o: len({r.person for r in rows if r.choice == o and r.person}) for o in meta["options"]}
        persons = len({r.person for r in rows if r.person})
        threshold = max(5, math.ceil(.1 * persons))
        stats = missing_stats(rows, missing, meta["missing"]["roster_known"], independent=False) if rows or missing else dict(by_arm=[], observed_rate=0., roster_known=False, p=None, selection=False)
        meta.update(cohort_id=identity, signature_sha256=signature, world=world,
                    source_menu_card_id=decision.meta["cohort_id"], analysis_scope="world.v1",
                    answers=len(rows), persons=persons, option_counts=counts, gate_threshold=threshold,
                    gate_passed=sum(n >= threshold for n in support.values()) >= 2,
                    missing=stats, arms=stats["by_arm"], identity_check=decision.meta["worlds"]["identity"]["local"][world])
        if "menu_card_id" in meta:
            meta["menu_card_id"] = identity
            meta["observation_context"] = {r.id: meta["observation_context"][r.id] for r in rows}
        meta["coverage"] = dict(person=sum(bool(r.person) for r in rows), profile=sum(r.profile is not None for r in rows),
                                parsed_chain=sum(r.parsed for r in rows), catalogue=sum(bool(r.shown) for r in rows))
        meta["copy_counts"] = {world: len({r.agent for r in rows})}
        result.append(Decision(meta, rows, missing))
    return result


def world_types(study):
    """Source agent types that share one decision: the control type and its declared copies."""
    return set(study.type_groups) | set(study.type_groups.values())


def world_order(study, roster=None):
    """Declared worlds in assignment order. With a roster, only arms of the control and its declared
    copies count; groups left out of the worlds keep their own one-world arm and are not worlds."""
    order = list(dict.fromkeys(a["arm"] for a in study.assignments))
    if roster is None:
        return order
    types = world_types(study)
    declared = {a.get("arm") for a in roster if a["agent_type"] in types}
    return [w for w in order if w in declared]


def roster_counts(study):
    """Agents declared in each world. Per-decision assignments count each agent once per world."""
    agents = defaultdict(set)
    for a in study.assignments:
        agents[a["arm"]].add((type(a["agent_id"]).__name__, str(a["agent_id"])))
    return {arm: len(ids) for arm, ids in agents.items()}


def matching(agents, worlds):
    """Match persons (stored profile fingerprints) across the declared worlds.

    `agents` are records with agent_id, agent_type, person, arm and optional task_persons. Flags a
    person seen in only some worlds, two agents of one world sharing a person, agents without a
    fingerprint and task-level fingerprints that differ from the agent's."""
    worlds = list(worlds)
    members = [a for a in agents if a.get("arm") in worlds]
    by_world = {w: defaultdict(list) for w in worlds}
    missing = []
    for a in members:
        if not a.get("person"):
            missing.append(a["agent_id"])
            continue
        by_world[a["arm"]][a["person"]].append(a["agent_id"])
    persons = set().union(*(set(v) for v in by_world.values())) if worlds else set()
    complete = {p for p in persons if all(len(by_world[w].get(p, [])) == 1 for w in worlds)}
    partial = [dict(person=p, worlds=[w for w in worlds if p in by_world[w]])
               for p in sorted(persons) if any(p not in by_world[w] for w in worlds)]
    duplicates = [dict(world=w, person=p, agents=sorted(ids, key=str))
                  for w in worlds for p, ids in sorted(by_world[w].items()) if len(ids) > 1]
    conflicts = [dict(agent_id=a["agent_id"], person=a.get("person"), task_persons=sorted(a["task_persons"]))
                 for a in members if a.get("task_persons")]
    return dict(worlds=worlds, agents={w: sum(a["arm"] == w for a in members) for w in worlds},
                persons=len(persons), matched_all=len(complete), partial=partial, duplicates=duplicates,
                missing_person=sorted(missing, key=str), person_conflicts=conflicts,
                ok=bool(persons) and all(by_world.values()) and not (partial or duplicates or missing or conflicts))


def design_checks(roster, study):
    """Pre-fit checks recorded with the preview and the result; problems are reported, not dropped."""
    worlds = world_order(study, roster)
    checks = matching(roster, worlds)
    merged = world_types(study)
    unassigned = sorted((a["agent_id"] for a in roster if a["agent_type"] in merged and not a["assigned"]), key=str)
    common = set(study.type_groups.values())
    control_types = sorted({a["agent_type"] for a in roster if worlds and a.get("arm") == worlds[0]})
    counts = roster_counts(study)
    checks.update(layout=study.layout, control=worlds[0] if worlds else None, control_types=control_types,
                  merged_types=sorted(merged), unassigned_agents=unassigned,
                  roster={w: counts[w] for w in worlds})
    checks["control_is_common_type"] = not common or set(control_types) <= common
    checks["ok"] = checks["ok"] and not unassigned and checks["control_is_common_type"]
    if study.type_groups and study.assignments and not study.colour_is_design:
        checks["local"] = {world: matching(roster, [world]) for world in worlds}
        checks["paired_available"] = bool(checks["ok"] and len(worlds) >= 2)
        checks["reason"] = None if checks["paired_available"] else "Citizen rosters do not match exactly once across all declared worlds"
    return checks


def world_summary(rows, missing, options, order, roster):
    """Per world: reached, answered and option counts; per pair of worlds: matched persons and switches.

    Only the declared worlds in `order` are reported. A person is matched between two worlds at the same
    decision context (decision point and task). Duplicated (person, world, context) answers are counted
    and left out of the matching."""
    arms = list(order)
    worlds = []
    for w in arms:
        answered = [r for r in rows if r.arm == w]
        unanswered = [m for m in missing if m.get("arm") == w]
        worlds.append(dict(world=w, roster=roster.get(w), reached=len(answered) + len(unanswered),
                           answered=len(answered), persons=len({r.person for r in answered if r.person}),
                           option_counts={o: sum(r.choice == o for r in answered) for o in options},
                           option_persons={o: len({r.person for r in answered if r.choice == o and r.person})
                                           for o in options}))
    keyed = defaultdict(list)
    for r in rows:
        if r.person and r.arm in arms:
            keyed[(r.person, r.arm, tuple(r.context))].append(r.choice)
    duplicates = sorted(([p, w, list(c), len(v)] for (p, w, c), v in keyed.items() if len(v) > 1), key=str)
    single = {k: v[0] for k, v in keyed.items() if len(v) == 1}
    by_world = defaultdict(dict)
    for (person, world, context), choice in single.items():
        by_world[world][(person, context)] = choice
    pairs = []
    for a, b in combinations(arms, 2):
        common = sorted(by_world[a].keys() & by_world[b].keys())
        matrix = [[sum(by_world[a][k] == oi and by_world[b][k] == oj for k in common) for oj in options]
                  for oi in options]
        same = sum(matrix[i][i] for i in range(len(options)))
        pairs.append(dict(worlds=[a, b], matched=len(common), same=same, switched=len(common) - same,
                          transitions=matrix,
                          moves=[{"from": oi, "to": oj, "n": matrix[i][j]} for i, oi in enumerate(options)
                                 for j, oj in enumerate(options) if i != j and matrix[i][j]]))
    everyone = set.intersection(*({k[0] for k in by_world[w]} for w in arms)) if arms else set()
    return dict(order=arms, worlds=worlds, persons=len({r.person for r in rows if r.person}),
                answers=len(rows), in_all_worlds=len(everyone),
                option_persons={o: len({r.person for r in rows if r.choice == o and r.person}) for o in options},
                option_counts={o: sum(r.choice == o for r in rows) for o in options},
                pairs=pairs, duplicates=duplicates)


def cue_table(rows, tokens, options, order):
    """For each cited item: per world, how many were shown it, cited it and what citers and others chose."""
    out = []
    for token in tokens:
        by_world = []
        for w in order:
            mine = [r for r in rows if r.arm == w]
            shown = [r for r in mine if token in set(r.shown.values())]
            cited = [r for r in mine if token in r.tokens]
            others = [r for r in shown if token not in r.tokens]
            by_world.append(dict(world=w, answers=len(mine), shown=len(shown), cited=len(cited),
                                 citation_rate=len(cited)/len(mine) if mine else None,
                                 cited_persons=len({r.person for r in cited if r.person}),
                                 cited_choices={o: sum(r.choice == o for r in cited) for o in options},
                                 other_choices={o: sum(r.choice == o for r in others) for o in options}))
        rates = [x["citation_rate"] for x in by_world]
        exposure = [x["shown"] > 0 if x["answers"] else None for x in by_world]
        tracks_world = None not in exposure and len(set(exposure)) > 1
        citation_separates = all(v is not None and v in (0., 1.) for v in rates) and len(set(rates)) > 1
        out.append(dict(token=token, tracks_world=tracks_world, cited=sum(x["cited"] for x in by_world),
                        exposure_varies_by_world=tracks_world, citation_separates_worlds=citation_separates,
                        cited_persons=len({r.person for r in rows if token in r.tokens and r.person}),
                        by_world=by_world))
    return out


# ---------------------------------------------------------------- source scan for Start Reflection
def scan(source):
    """Agents, person identities and message senders, read once from a handoff for the world builder.

    `source` is a handoff mapping, a JSON path or an open DatasetReader (see handoff.reader)."""
    from .handoff.reader import read_handoff
    _, agents, _, _ = read_handoff(source)
    roster, senders = [], defaultdict(Counter)
    for agent in agents:
        entry = dict(agent_id=agent["agent_id"], agent_type=agent["agent_type"],
                     person=agent.get("profile_fingerprint"), task_persons=set())
        roster.append(entry)
        for decision in agent.get("decisions") or []:
            for task in decision.get("tasks") or []:
                fp = task.get("profile_fingerprint")
                if fp is not None and fp != entry["person"]:
                    entry["task_persons"].add(fp)
            for item in decision.get("memory_view") or []:
                if item.get("event_type") == "inbound_message" and item.get("source_agent_id") is not None:
                    senders[str(item["source_agent_id"])][agent["agent_type"]] += 1
    known = {str(a["agent_id"]) for a in roster}
    external = {s: dict(by_type) for s, by_type in sorted(senders.items()) if s not in known}
    groups = defaultdict(lambda: dict(agents=0, persons=set()))
    for a in roster:
        g = groups[a["agent_type"]]
        g["agents"] += 1
        if a["person"]:
            g["persons"].add(a["person"])
    for a in roster:
        a["task_persons"] = sorted(a["task_persons"])
    return dict(agents=roster, external_senders=external,
                groups=[dict(agent_type=t, agents=g["agents"], persons=len(g["persons"]))
                        for t, g in sorted(groups.items())])


def build_study(agents, control, worlds, *, external_senders=()):
    """Study mapping for parallel worlds.

    `worlds` maps each world's source agent type to its display name, control included. Agents of
    other source types keep their own type as a one-world arm, so they are analysed separately."""
    if control not in worlds:
        raise ValueError("Choose the control world among the selected worlds")
    if len(worlds) < 2:
        raise ValueError("Select at least two worlds")
    names = [str(n).strip() for n in worlds.values()]
    if any(not n for n in names):
        raise ValueError("Every world needs a name")
    others = sorted({a["agent_type"] for a in agents} - set(worlds))
    taken = names + others
    if len(set(taken)) != len(taken):
        raise ValueError("World names must be distinct and differ from the other source groups")
    order = [control] + [t for t in worlds if t != control] + others
    arm = {t: str(worlds[t]).strip() for t in worlds}
    arm.update({t: t for t in others})
    assignments = [dict(agent_id=a["agent_id"], arm=arm[t]) for t in order for a in agents if a["agent_type"] == t]
    return dict(layout="within_person", assignments=assignments,
                type_groups={t: control for t in worlds if t != control},
                sender_kinds={s: EXTERNAL_SENDER_KIND for s in external_senders})


def reached_test(rows, missing, roster, order, settings, identity):
    """Paired omnibus reach test: permute each matched citizen's binary world labels.

    The family is `selection_reached`, BH-adjusted over every declared-world menu
    (including counts-only menus); it is separate from tests of the observed choices.
    An unrecorded task is not reached; a recorded unanswered task is reached.
    """
    import hashlib
    import numpy as np
    if len(order) < 2:
        return dict(family="selection_reached", p=None, unavailable="Fewer than two declared worlds")
    people = defaultdict(lambda: defaultdict(set))
    for a in roster:
        if a.get("person") and a.get("arm") in order:
            people[a["person"]][a["arm"]].add((type(a["agent_id"]).__name__, str(a["agent_id"])))
    complete = [p for p in sorted(people) if all(len(people[p][w]) == 1 for w in order)]
    observed = {(type(r.agent).__name__, str(r.agent)) for r in rows}
    # Missing records from collect contain the agent identity; an explicit expected
    # roster slot without an agent cannot establish that a task was reached.
    observed.update((type(m["agent_id"]).__name__, str(m["agent_id"])) for m in missing if m.get("agent_id") is not None)
    values = np.asarray([[int(next(iter(people[p][w])) in observed) for w in order] for p in complete], dtype=int)
    if len(complete) < 2:
        return dict(family="selection_reached", p=None, unavailable="Fewer than two citizens matched across worlds")
    counts = values.sum(0)
    statistic = float(np.square(counts - counts.mean()).sum())
    rng = np.random.default_rng([settings.seed, int.from_bytes(hashlib.sha256((identity+'|reach').encode()).digest()[:8], 'big')])
    hits = 0
    if statistic:
        for _ in range(settings.permutations):
            shuffled = np.take_along_axis(values, np.argsort(rng.random(values.shape), axis=1), axis=1).sum(0)
            hits += float(np.square(shuffled - shuffled.mean()).sum()) >= statistic - 1e-12
    else:
        hits = settings.permutations
    return dict(family="selection_reached", p=(1+hits)/(1+settings.permutations),
                method="within_citizen_world_label_permutation", statistic=statistic,
                matched_citizens=len(complete), excluded_citizens=len(people)-len(complete),
                reached=dict(zip(order, counts.tolist())), permutations=settings.permutations,
                interpretation="Worlds differ in whether the same citizen reached this decision; choice comparisons condition on reaching it")


def adjust_reached(decisions):
    tests = [d.meta['worlds']['reached_test'] for d in decisions if 'worlds' in d.meta
             and d.meta['worlds']['reached_test'].get('p') is not None]
    q = 1.
    for rank, test in reversed(list(enumerate(sorted(tests, key=lambda x:x['p']), 1))):
        q = min(q, test['p'] * len(tests)/rank)
        test.update(q=q, family_size=len(tests))
    for decision in decisions:
        worlds = decision.meta.get('worlds')
        if worlds and worlds['reached_test'].get('q', 1) <= .05:
            worlds['selected_by_treatment'] = True
            decision.meta['flags'].append('selected_by_treatment')
            if 'selection' not in decision.meta['flags']:
                decision.meta['flags'].append('selection')
