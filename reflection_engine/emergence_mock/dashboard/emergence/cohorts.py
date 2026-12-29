"""Cohorts: the answers to one decision, optionally split by context or by whether a theme is present.

This mirrors the production rule (one group per exact combination of the enabled fields) but always keeps
answers to different decisions apart, because an outcome share only means something within one decision.
Reads saved runs read-only and imports nothing from the production engine.
"""
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

from .origin import classify
from .identity import typed_identity_token, display_identity, agent_token

SPLITS = {"phase": "Phase", "contacted": "Contacted before deciding", "point": "Decision point"}
FAMILIES = {"abm_state": "Surroundings", "network_state": "Network", "other_agent_report": "Message",
            "communication_history": "Message history", "prior_self_decision": "Earlier decision",
            "current_decision_answer": "Decision just made", "profile_fact": "Profile",
            "behavioral_pathway": "Pathway"}
MIN_COMPARE = 5  # smallest group for which a share difference is reported
FAMILY_ORDER = ["Surroundings", "Announcement", "Agent message", "Message", "Message history", "Network",
                "Earlier decision", "Decision just made", "Profile", "Pathway", "Other", "No step recorded"]
_QUESTION = re.compile(r'Respond now to:\s*"?(.*?)\s*Choose exactly one authorized outcome', re.S)


@dataclass
class Inputs:
    answers: dict   # observation id -> answer facts
    options: dict   # action space id -> [(key, label)]
    present: dict   # observation id -> set of theme ids present
    themes: dict    # agent type id -> {theme id: label}
    chains: dict    # observation id -> ordered reasoning steps
    agents: frozenset
    step_themes: dict = field(default_factory=dict)
    profiles: dict = field(default_factory=dict)  # (agent type, agent) -> {attribute: value}
    profile_status: dict = field(default_factory=dict)
    available_tables: frozenset | None = None
    projection_errors: dict = field(default_factory=dict)
    revision: tuple = ()
    reference: dict = field(default_factory=dict)
    action_spaces: dict = field(default_factory=dict)


def _yes_no(value):
    return {"true": "Yes", "false": "No", "1": "Yes", "0": "No"}.get(str(value).lower(), "Unspecified")


def _question(instruction):
    text = str(instruction or "")
    found = _QUESTION.search(text)
    return (found.group(1) if found else text).strip().strip('"')


def _assemble(observations, steps, presence, categories, catalogues, senders, mappings=(), evidence=(), observation_profiles=()):
    answers = {}
    for o in observations:
        c, act = o.get("context") or {}, o.get("realised_action") or {}
        answers[o["observation_id"]] = dict(
            agent=o["agent_id"], agent_token=typed_identity_token(o["agent_id"]),
            agent_label=display_identity(o["agent_id"]), type=o["agent_type_id"], point=int(c.get("decision_point") or 0), tick=int(c.get("tick") or 0),
            phase=c.get("abm_colour") or "unspecified", contacted=_yes_no(c.get("contacted_before_decision")),
            task=c.get("routed_task_id") or c.get("task_id") or c.get("task_title") or "Decision", order=str(c.get("task_id") or ""),
            title=c.get("task_title") or "Decision", question=_question(c.get("task_instruction")),
            context=dict(c, **({"answer_slot_id": o["answer_slot_id"]} if "answer_slot_id" in o else {})), space=c.get("action_space_id") or act.get("action_space_id") or "", action=act.get("key") or "",
            action_label=act.get("label") or act.get("key") or "Unknown", answer=o.get("surfaced_response") or "",
            story=(o.get("responder") or {}).get("story") or o.get("responder_story") or "")
    chains = defaultdict(list)
    for s in steps:
        chains[s["answer_unit_id"]].append(dict(
            position=int(s.get("chain_position") or 0), stage=s.get("reasoning_stage") or "",
            source=s.get("source_type"), ref=s.get("evidence_ref_id"), sender=senders.get(s.get("evidence_ref_id")),
            text=s.get("rendered_segment_text") or "", why=s.get("reasoning_contribution") or ""))
    for chain in chains.values():
        chain.sort(key=lambda s: s["position"])
    present = defaultdict(set)
    for r in presence:
        if str(r.get("category_present")).lower() == "true":
            present[r["observation_id"]].add(r["highlevel_id"])
    themes = defaultdict(dict)
    for r in categories:
        themes[r["agent_type_id"]][r["highlevel_id"]] = r.get("highlevel_label") or r["highlevel_id"]
    options = {space: [(o["key"], o.get("label") or o["key"]) for o in row.get("options") or []]
               for space, row in (catalogues.get("action_space_catalog") or {}).items()}
    for a in answers.values():  # an outcome the catalogue does not list still needs a place
        known = options.setdefault(a["space"], [])
        if a["action"] and a["action"] not in {k for k, _ in known}:
            known.append((a["action"], a["action_label"]))
    step_themes = defaultdict(set)
    for r in mappings:
        if r.get("evidence_ref_id") and r.get("highlevel_id"):
            step_themes[r["observation_id"], r["evidence_ref_id"]].add(r["highlevel_id"])
    profiles = defaultdict(dict)
    for e in evidence:
        if e.get("source_type") != "profile_fact":
            continue
        answer = answers.get(e.get("answer_unit_id"))
        if not answer:
            continue
        name, sep, value = (e.get("canonical_reflection_text") or "").partition(": ")
        if sep and name and value:
            profiles[answer["type"], answer["agent_token"]][name] = value
    return Inputs(answers, options, dict(present), dict(themes), dict(chains),
                  frozenset(a["agent_token"] for a in answers.values()),
                  {k: tuple(sorted(v)) for k, v in step_themes.items()}, dict(profiles),
                  {r['observation_id']: r.get('profile_status') for r in observation_profiles})


def from_snapshot(saved, *, responder_records=()):
    """Derive decisions from the same verified revision as the label projection."""
    rows = lambda name: saved.tables.get(name, [])
    evidence = rows("evidence_catalog_table")
    senders = {e["evidence_ref_id"]: e.get("source_agent_id") for e in evidence
               if e.get("source_type") == "other_agent_report"}
    result = _assemble(saved.observations,
                       [] if "chains" in saved.projection_errors else rows("chain_step_table"),
                       rows("category_presence_table"), rows("high_level_category_table"),
                       saved.catalogues, senders, rows("low_to_high_mapping_table"), evidence,
                       rows("observation_profile_table"))
    result.available_tables = saved.available_tables
    if saved.population_agents is not None:
        result.agents = saved.population_agents
    result.projection_errors = dict(saved.projection_errors)
    result.revision = saved.revision
    result.reference = dict(saved.reference)
    result.action_spaces = saved.catalogues.get("action_space_catalog") or {}
    for answer in result.answers.values():
        answer["story_status"] = ("equal" if answer["story"] == answer["answer"] and answer["story"] else
                                  "distinct" if answer["story"] else "missing")
        answer["story_source"] = "observation" if answer["story"] else "unavailable"
    return hydrate_stories(result, responder_records) if responder_records else result


def hydrate_stories(inputs, responder_records):
    """Attach a bounded host-supplied responder projection by recorded identity.

    The host owns source/report hydration. A public narrative is never joined
    by agent alone; ambiguous matches remain unavailable. Return detached answer
    dictionaries so a selected-detail read cannot mutate cached memberships.
    """
    answers = {oid: dict(answer) for oid, answer in inputs.answers.items()}
    records = list(responder_records)
    for oid, answer in answers.items():
        matches = []
        context = answer.get("context") or {}
        for record in records:
            if not isinstance(record, dict):
                continue
            direct = record.get("observation_id") or record.get("answer_unit_id")
            raw_context = record.get("context") or {}
            if "agent_id" in record and typed_identity_token(record["agent_id"]) != answer["agent_token"]:
                continue
            if direct is not None:
                matched = direct == oid
            else:
                recorded_context = record.get("decision_context_id") or raw_context.get("decision_context_id")
                task = record.get("task_id") or raw_context.get("task_id")
                slot = record.get("answer_slot_id") or raw_context.get("answer_slot_id")
                matched = bool("agent_id" in record and recorded_context and
                               recorded_context == context.get("decision_context_id") and
                               ((slot == context.get("answer_slot_id")) if slot else
                                (task and task == context.get("task_id"))))
            if matched:
                story = (record.get("responder") or {}).get("story") or record.get("story") or ""
                matches.append(str(story))
        if len(matches) > 1:
            answer.update(story="", story_status="ambiguous", story_source="host responder projection")
        elif matches:
            story = matches[0]
            answer.update(story=story, story_status=("equal" if story and story == answer["answer"] else
                          "distinct" if story else "missing"), story_source="host responder projection")
    return replace(inputs, answers=answers)


def load(source):
    from .loader import snapshot
    return from_snapshot(snapshot(source))


def _divided(counts):
    """0 when everyone chose the same outcome, 1 when the outcomes are evenly split."""
    total, used = sum(counts), [c for c in counts if c]
    if total < MIN_COMPARE or len(counts) < 2:
        return 0.0
    return -sum(c / total * math.log2(c / total) for c in used) / math.log2(len(counts))


def _contrast(options, cohorts):
    """The largest difference in outcome share between exactly two groups."""
    if len(cohorts) != 2 or not options:
        return None
    a, b = cohorts
    if min(a["n"], b["n"]) < MIN_COMPARE:
        return dict(few=True)
    gaps = [(abs(a["counts"][i] / a["n"] - b["counts"][i] / b["n"]), i) for i in range(len(options))]
    gap, i = max(gaps)
    return dict(few=False, option=options[i][1], a=a["counts"][i] / a["n"], b=b["counts"][i] / b["n"],
                a_label=a["label"], b_label=b["label"], gap=gap)


def build(inputs, ids, splits=(), themes=(), theme_labels=None):
    """Decisions in time order; each holds one cohort per combination of the chosen splits."""
    theme_labels = theme_labels or {}
    by_task = defaultdict(list)
    for i in ids:
        row = inputs.answers[i]
        by_task[row['task'], row['space']].append(i)
    decisions = []
    for (task, space), members in by_task.items():
        decision_identity = task if sum(t == task for t, _ in by_task) == 1 else json.dumps([task, space])
        rows = [inputs.answers[i] for i in members]
        options = list(inputs.options.get(space) or [])
        contract = inputs.action_spaces.get(space) or {}
        recorded_identity = space is not None and space != ''
        action_space_identity = json.dumps(
            [space, contract.get('mode', contract.get('contract_mode'))] if recorded_identity else ['inferred', options],
            sort_keys=True, ensure_ascii=False, separators=(',', ':'))
        index = {key: n for n, (key, _) in enumerate(options)}
        groups = defaultdict(list)
        for i in members:
            a = inputs.answers[i]
            groups[tuple(a[f] for f in splits) + tuple(t in inputs.present.get(i, ()) for t in themes)].append(i)
        cohorts = []
        for key, group in sorted(groups.items(), key=lambda kv: tuple((not v) if isinstance(v, bool) else str(v) for v in kv[0])):
            parts = [(SPLITS[f], str(v)) for f, v in zip(splits, key)]
            parts += [(theme_labels.get(t, t), "present" if v else "not present") for t, v in zip(themes, key[len(splits):])]
            counts = [0] * len(options)
            for i in group:
                if inputs.answers[i]["action"] in index:
                    counts[index[inputs.answers[i]["action"]]] += 1
            cohorts.append(dict(id="|".join([decision_identity, *map(str, key)]), parts=parts,
                label=" · ".join(f"{name}: {value}" for name, value in parts) or "All answers",
                n=len(group), agents=len({agent_token(inputs.answers[i]) for i in group}), counts=counts,
                uncoded=len(group)-sum(counts),
                divided=_divided(counts), answers=sorted(group)))
        decisions.append(dict(
            id=decision_identity,
            task=task, space=space, action_space=inputs.action_spaces.get(space),
            action_space_identity=action_space_identity,
            comparison_identity_status='recorded' if recorded_identity else 'inferred',
            title=Counter(r["title"] for r in rows).most_common(1)[0][0],
            question=Counter(r["question"] for r in rows).most_common(1)[0][0],
            points=sorted({r["point"] for r in rows}), phases=sorted({r["phase"] for r in rows}),
            n=len(rows), agents=len({agent_token(r) for r in rows}), options=options, cohorts=cohorts,
            uncoded=sum(c['uncoded'] for c in cohorts),
            contrast=_contrast(options, cohorts),
            order=min((inputs.answers[i]['point'], inputs.answers[i]['tick'],
                       inputs.answers[i]['order'], task, space, i) for i in members)))
    return sorted(decisions, key=lambda d: d["order"])


def paths(inputs, ids, rules=None):
    """One reasoning path per answer: its steps, a short signature and what the final step rests on."""
    out = []
    for i in ids:
        a, steps = inputs.answers[i], []
        for s in inputs.chains.get(i, ()):
            origin = classify(s["source"], s["sender"], a["agent"], inputs.agents, rules)
            family = FAMILIES.get(s["source"], "Other")
            if s["source"] == "other_agent_report":
                family = {"peer": "Agent message", "broadcast": "Announcement"}.get(origin, "Message")
            steps.append(dict(s, family=family, origin=origin))
        signature = []
        for s in steps:  # collapse runs: Profile, Profile, Profile -> Profile ×3
            if signature and signature[-1][0] == s["family"]:
                signature[-1][1] += 1
            else:
                signature.append([s["family"], 1])
        deciding = [s for s in steps if s["stage"] == "decision"] or steps[-1:]
        out.append(dict(id=i, agent=a["agent"], point=a["point"], action=a["action"], action_label=a["action_label"],
                        answer=a["answer"], story=a.get("story", ""), story_status=a.get("story_status"),
                        story_source=a.get("story_source"), steps=steps, signature=tuple((f, n) for f, n in signature),
                        rests_on=deciding[-1]["family"] if deciding else "No recorded steps"))
    return out
