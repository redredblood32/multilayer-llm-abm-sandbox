"""Project stored rule cards for the three-step Decision rules view and serve credited decision functions.

The page answers three questions in order: which menu (step 1), what rule predicts the choice (step 2)
and whether it holds up (step 3). Every value the browser shows is decided in `payload()`; the
frontend never parses identifiers or picks values.
"""
from collections import Counter
import json

import streamlit as st

from ..components.rules_component import rules_component
from ..state import key
from .rule_card_display import (
    GLYPHS, MODEL_NAMES, RULE_NAMES, RULE_TIPS, SHUFFLED, T007, TEST_NAMES, VERDICT_RANK, _reason, canonical, deciding_test,
    e2, family_names, fit_details, fit_view, headline, input_tests, item_name, learning_points, plain_item, options_of, p3,
    person_se, plain_conditions, reason_words, sentence, short, shuffle_status,
)

CHIPS = {"design": "Design", "profile": "Profile", "history": "History", "chain_beyond_length": "Length",
         "chain_beyond_inputs": "Inputs"}
TESTS = ("design", "profile", "history", "chain_beyond_length", "chain_beyond_inputs")
STATUSES = {  # key: (label, short label, order for the default selection)
    "robust": ("Robust", "Robust", 0), "tentative": ("Tentative", "Tentative", 1), "no_rule": ("No rule", "No rule", 2),
    "cant_tell": ("Can't tell", "Can't tell", 3), "too_few": ("Too few per choice", "Too few", 4),
    "not_fitted": ("Not fitted", "Not fitted", 5)}
TONES = {"credited": "robust", "candidate": "tentative"}
SOURCES = {"input_rule": "from profile, design and history", "chain_rule": "from the reasons agents gave"}
RULE_STATUS = {"credited": ("robust", "Robust"), "candidate": ("tentative", "Tentative"),
               "not_supported": ("not_robust", "Not robust"), "not_testable": ("cant_tell", "Can't tell")}
# Each check as a plain question about the rule on the card it sits in.
CHECK_LABELS = {"predicts": "Predicts agents it wasn't fitted on", "chance": "Beats shuffled answers",
                "design": "Design arms choose differently", "length": "More than giving longer reasons",
                "inputs": "More than the agent's profile", "stable": "Same rule when refitted",
                "enough": "Enough agents", "before": "Reasons written before the choice"}


def _round(value, places=4):
    if isinstance(value, float):
        return round(value, places)
    if isinstance(value, list):
        return [_round(v, places) for v in value]
    if isinstance(value, dict):
        return {k: _round(v, places) for k, v in value.items()}
    return value


def _points(decision):
    points = decision.get("decision_points") or [decision.get("decision_point")]
    return [p for p in points if p is not None]


def _dp(points):
    return ("DP " if len(points) == 1 else "DPs ") + ", ".join(map(str, points)) if points else "DP —"


def _fit_status(card):
    decision = card["decision"]
    fit = (decision.get("fit") or {}).get("status")
    if fit:
        return fit
    return "counts only" if decision.get("gate_passed") is False else "eligible"


def _extras(decision):
    values = decision.get("enabled_values") or {}
    parts = []
    if "abm_colour" in values:
        parts.append(str(values["abm_colour"]))
    if "contacted_before_decision" in values:
        parts.append("Contacted" if values["contacted_before_decision"] else "No prior contact")
    return parts


def _tasks(decision):
    return [t for t in (decision.get("tasks") or [decision.get("title") or decision.get("label")]) if t]


def _status(card):
    fit = _fit_status(card)
    if fit == "counts only":
        return "too_few", None
    if fit == "unavailable":
        return "not_fitted", None
    evidence = card.get("evidence") or {}
    a, b = evidence.get("input_rule"), evidence.get("chain_beyond_length")
    ra, rb = VERDICT_RANK.get(a, 0), VERDICT_RANK.get(b, 0)
    size = lambda role: (card.get(role) or {}).get("size") or 0
    # The stronger verdict wins; ties go to the input rule, which is the one that can be exported,
    # unless only the output rule has a split to describe.
    winner = "chain_rule" if rb > ra or (rb == ra and not size("input_rule") and size("chain_rule")) else "input_rule"
    best = max(ra, rb)
    status = {3: "robust", 2: "tentative", 1: "no_rule"}.get(best, "cant_tell")
    return status, winner


def _too_few_text(options, threshold, unit="answers"):
    reached = [o for o in options if o["count"] >= threshold]
    counts = [str(o["count"]) for o in options]
    listed = counts[0] if len(counts) == 1 else ", ".join(counts[:-1]) + " and " + counts[-1]
    if reached:
        names = " and ".join(f"“{o['short']}”" for o in reached)
        head = f"Only {names} reached {threshold} {unit} ({listed})."
    else:
        head = f"No choice reached {threshold} {unit} ({listed})."
    return f"Not fitted. {head} A rule needs at least two choices with {threshold} or more."


def _grid(cards):
    """Rows by decision point; pooled menus fall back to one row per parent cohort definition."""
    parents = Counter(c["decision"].get("parent_cohort_id") for c in cards if c["decision"].get("parent_cohort_id"))
    # Values that split one parent into sibling menus belong to the cell, not the row.
    values_by_parent = {}
    for card in cards:
        d = card["decision"]
        for k, v in (d.get("enabled_values") or {}).items():
            values_by_parent.setdefault(d.get("parent_cohort_id"), {}).setdefault(k, set()).add(json.dumps(v, default=str))
    splits = {pid: {k for k, seen in values.items() if len(seen) > 1} for pid, values in values_by_parent.items()}
    rows, keys = {}, {}
    for card in cards:
        d = card["decision"]
        points = _points(d)
        pooled = len(points) != 1 or parents.get(d.get("parent_cohort_id"), 0) > 1
        if pooled:
            skip = {"agent_type", "decision_point", "action_space_id", "routed_task_id"} | splits.get(d.get("parent_cohort_id"), set())
            criteria = {k: v for k, v in (d.get("enabled_values") or {}).items() if k not in skip}
            row_key = "parent:" + json.dumps(criteria, sort_keys=True, default=str)
        else:
            row_key = f"dp:{points[0]}"
        keys[d["cohort"]["cohort_id"]] = row_key
        row = rows.setdefault(row_key, dict(key=row_key, pooled=pooled, points=set(), tasks=[], extras=set(), cards=[]))
        row["points"].update(points)
        row["tasks"].extend(_tasks(d))
        row["extras"].add(" · ".join(_extras(d)))
        row["cards"].append(card)
    out = []
    for row in rows.values():
        points = sorted(row["points"])
        task = canonical(row["tasks"])
        variants = sorted(set(row["tasks"]), key=lambda t: (-row["tasks"].count(t), t))
        extras = sorted(e for e in row["extras"] if e)
        tip = "Task titles: " + " / ".join(variants)
        if extras:
            tip += "\nCohort values: " + "; ".join(extras)
        if row["pooled"]:
            tip += "\nPooled design: menus of one parent cohort share this row."
        out.append(dict(key=row["key"], label=_dp(points) + (" · " + task if task else ""), dp=_dp(points), task=task,
                        tip=tip, pooled=row["pooled"], sort=(min(points) if points else 0, task)))
    out.sort(key=lambda r: r.pop("sort"))
    return out, keys


def _sub_labels(cards, siblings):
    """Small label telling sibling menus in one cell apart: extra split values, then task, then options."""
    labels = {}
    for group in siblings.values():
        if len(group) < 2:
            continue
        extras = {id(c): " · ".join(_extras(c["decision"])) for c in group}
        tasks = {id(c): canonical(_tasks(c["decision"])) for c in group}
        for c in group:
            parts = []
            if len(set(extras.values())) > 1 and extras[id(c)]:
                parts.append(extras[id(c)])
            if len(set(tasks.values())) > 1:
                parts.append(tasks[id(c)])
            if not parts:
                opts = c["decision"].get("offered_options") or []
                parts.append(" / ".join(short(o["label"], 14) for o in opts) or f"Menu {group.index(c) + 1}")
            labels[c["decision"]["cohort"]["cohort_id"]] = " · ".join(parts)
    return labels


def _leaves(card, role, options):
    rule = card.get(role)
    if not rule:
        return None
    keys = [o["key"] for o in options]
    rows = [dict(text=plain_conditions(leaf["if"]), n=leaf["n"], counts=[leaf["counts"].get(k, 0) for k in keys])
            for leaf in rule["leaves"]]
    return dict(rows=rows, featured=(rule.get("headline") or {}).get("leaf"))


def _check_test(card, role, check):
    """The shuffle test whose histogram a check row shows in the Shuffle test tile."""
    if check == "chance":
        return deciding_test(card, role)[0]
    return {"design": "design", "length": "chain_beyond_length", "inputs": "chain_beyond_inputs"}.get(check)


def _none_text(card, role):
    tests = card.get("tests") or {}
    if role == "input_rule" and (card.get("evidence") or {}).get("design") == "credited":
        rest = [f"{TEST_NAMES[n].lower()} q {p3(t.get('q'))}" for n, t in input_tests(card) if n != "design"]
        return (f"Only the world predicted this choice (design q {p3(tests['design'].get('q'))}); "
                "nothing about who the agents are added to it" + (" (" + "; ".join(rest) + ")" if rest else "") + ".")
    if role == "input_rule":
        parts = [f"{TEST_NAMES[n].lower()} q {p3(t.get('q'))}" for n, t in input_tests(card)]
        if (tests.get("design") or {}).get("p") is None:
            parts.append("design not tested: " + _reason(card, "design"))
        head = "Nothing about who the agents are predicted this choice"
    else:
        t = tests.get("chain_beyond_length") or {}
        parts = [f"p {p3(t['p'])}, q {p3(t.get('q'))}"] if t.get("p") is not None else [_reason(card, "chain_beyond_length")]
        head = "Nothing in the reasons agents gave predicted this choice"
    return head + (" (" + "; ".join(parts) + ")" if parts else "") + "."


def _card_verdict(key, card, role, checks):
    name, test = deciding_test(card, role)
    test = test or {}
    after = f"{test.get('family_size')} tests" if test.get("family_size") else "every test"
    if key == "robust":
        return f"Robust. It beats shuffled answers after correcting for {after} (q {p3(test.get('q'))})."
    if key == "tentative":
        if test.get("p") is not None and test["p"] > .05:
            return (f"Tentative. Its gain interval is above 0, but it does not beat shuffled answers "
                    f"(p {p3(test['p'])}, q {p3(test.get('q'))}).")
        if test.get("q") is not None and test["q"] > .05:
            return (f"Tentative. It beats shuffled answers at p {p3(test.get('p'))}, but not after correcting for "
                    f"{after} (q {p3(test.get('q'))}).")
        weak = next((c["label"].lower() for c in checks if c["status"] in ("part", "fail")), None)
        return f"Tentative. It beats shuffled answers (q {p3(test.get('q'))}), but “{weak or 'one check'}” is weak."
    if key == "not_robust":
        if test.get("p") is not None:
            return f"Not robust. It does not beat shuffled answers (p {p3(test.get('p'))}, q {p3(test.get('q'))})."
        return "Not robust."
    return "Can't tell. The tests could not run: " + _reason(card, "chain_beyond_length" if role == "chain_rule" else "profile") + "."


def _rule_card(card, role, rows, options, labels):
    """One rule with its own checks underneath: the rule is the heading of its evidence."""
    side = "input" if role == "input_rule" else "output"
    rule = card.get(role) or {}
    base = dict(role=side, name=RULE_NAMES[role], source=SOURCES[role], tip=RULE_TIPS[role])
    if not rule.get("size"):
        return dict(base, status="none", status_label="None found", text=_none_text(card, role))
    verdict = (card.get("evidence") or {}).get("input_rule" if role == "input_rule" else "chain_beyond_length")
    key, label = RULE_STATUS.get(verdict, ("cant_tell", "Can't tell"))
    checks = []
    for row in rows:
        cell = row[side]
        if cell["status"] == "na":
            continue
        checks.append(dict(id=row["id"], label=CHECK_LABELS[row["id"]], tip=row["tip"] + ("\n" + cell["tip"] if cell.get("tip") else ""),
                           status=cell["status"], glyph=cell["glyph"], text=cell["text"],
                           deciding=row["id"] == "chance" and cell["status"] in ("part", "fail"),
                           test=_check_test(card, role, row["id"])))
    said = sentence(rule, labels)
    return dict(base, status=key, status_label=label, sentence=said["text"] if said else None,
                leaves=_leaves(card, role, options), checks=checks, verdict=_card_verdict(key, card, role, checks))


def _statistics(card, fits, options, tone):
    tests = card.get("tests") or {}
    input_model = card.get("input_model") or "P"
    shuffles = []
    for name in TESTS:
        t = tests.get(name) if isinstance(tests.get(name), dict) else {}
        rule = "output" if name.startswith("chain") else "input"
        marker = T007 if name == "chain_beyond_inputs" else ""
        if t.get("p") is None:
            reason = card.get("reasons", {}).get(name) if isinstance(card.get("reasons"), dict) else None
            reason = "; ".join(reason) if isinstance(reason, list) else reason
            shuffles.append(dict(id=name, rule=rule, label=TEST_NAMES[name] + marker, ran=False,
                                 text=f"{TEST_NAMES[name]}: not run, {reason_words(reason) or 'not recorded'}"))
            continue
        hist = t.get("null_hist") or {}
        size = t.get("family_size")
        perms = t.get("permutations")
        scored = t.get("model_brier")
        note = (f"\nThe gain uses the chosen-size error {e2(scored)}; which size this test should score is "
                "question 7 of T007." if isinstance(scored, (int, float)) and isinstance(t.get("observed"), (int, float))
                and abs(scored - t["observed"]) > 1e-9 else "")
        text = (f"{TEST_NAMES[name]}{marker}: p {p3(t['p'])}, q {p3(t.get('q'))}"
                + (f" after {size} tests" if size else "") + (f" · {perms} shuffles" if perms else ""))
        shuffles.append(dict(id=name, rule=rule, label=TEST_NAMES[name] + marker, chip=CHIPS[name], ran=True, text=text,
                             status=shuffle_status(t), observed=t.get("observed"),
                             hist=dict(edges=hist["edges"], counts=hist["counts"]) if hist.get("counts") else None,
                             tip=f"Shuffled: {SHUFFLED[name]}. Lower error is better, so a real rule sits in the "
                                 f"left tail.\nObserved error {e2(t.get('observed'))}." + note))
    gains = []
    for name in ("chain_beyond_length", "chain_beyond_inputs"):
        t = tests.get(name) or {}
        interval = t.get("interval")
        if not (isinstance(interval, list) and len(interval) == 2 and isinstance(t.get("gain"), (int, float))):
            continue
        ok = interval[0] > 0 and (name == "chain_beyond_length" or (t.get("q") is not None and t["q"] <= .05))
        marker = T007 if name == "chain_beyond_inputs" else ""
        gains.append(dict(id=name, label={"chain_beyond_length": "Over reason count",
                                          "chain_beyond_inputs": "Over profile" + marker}[name], point=t["gain"], interval=interval,
                          status="pass" if ok else "fail",
                          text=f"{e2(t['gain'])} ({e2(interval[0])} to {e2(interval[1])})",
                          tip=f"{TEST_NAMES[name]}{marker}\nGain {e2(t['gain'])}, interval {e2(interval[0])} to "
                              f"{e2(interval[1])} ({str(t.get('interval_method', 'recorded')).replace('_', '-')})"
                              + (f"\nq {p3(t.get('q'))}" if t.get("q") is not None else "")))
    base = fit_view(fits, card, "0")
    baseline = base["brier_by_size"][0] if base else None
    sizes, curve = [], []
    for role, model in (("input_rule", input_model), ("chain_rule", "C")):
        fit = fit_view(fits, card, model)
        if not fit:
            continue
        side = "input" if role == "input_rule" else "output"
        label = f"{RULE_NAMES[role]} · {MODEL_NAMES.get(model, (model,))[0]}"
        sizes.append(dict(rule=side, label=label, values=fit["brier_by_size"], chosen=fit["chosen_size"], se=person_se(fit)))
        points = learning_points(fit, card, model)
        if points:
            curve.append(dict(rule=side, label=label, points=points))
    models = []
    names = dict(MODEL_NAMES)
    if card["decision"].get("arm_layout", "none") != "none":
        # In a designed study the world alone sets the first drop; show it before Profile.
        world = ("World only", "The world each answer came from, and nothing else.") if card.get("worlds") else (
            "Design arm", "The design arm, and nothing else.")
        names = {"0": MODEL_NAMES["0"], "D": world, **{k: v for k, v in MODEL_NAMES.items() if k != "0"}}
    for model, (name, tip) in names.items():
        fit = fit_view(fits, card, model)
        if fit and fit.get("brier_by_size"):
            value = fit["brier_by_size"][min(fit["chosen_size"], len(fit["brier_by_size"]) - 1)]
            models.append(dict(key=model, name=name, tip=f"{tip} Held-out error at tree size {fit['chosen_size']}.",
                               value=value, text=e2(value)))
    labels = {o["key"]: o for o in options}
    items, tested = [], set()
    for entry in tests.get("activation") or []:
        token = f"{entry['origin']}:{entry['item']}"
        name = item_name(token)
        tested.add(name)
        valued = [(option, t) for option, t in (entry.get("by_option") or {}).items()
                  if isinstance(t.get("effect_pp"), (int, float))]
        if not valued:
            continue
        # One row per item: the choice that citing it moves agents towards.
        option, t = max(valued, key=lambda ot: ot[1]["effect_pp"])
        status = {"credited": "pass", "pass": "pass", "candidate": "part"}.get(t.get("status"), "fail")
        o = labels.get(option, dict(short=option, label=option, color="#8d8d8d"))
        interval = t.get("interval_pp")
        items.append(dict(item=name, color=o["color"], point=t["effect_pp"], interval=interval, q=t.get("q"), status=status,
                          value=f"q {p3(t.get('q'))}",
                          tip=f"Agents who cite {plain_item(token)} chose “{o['label']}” {t['effect_pp']:+.0f} pp more often"
                              + (f" ({interval[0]:+.0f} to {interval[1]:+.0f})" if interval else "")
                              + f", q {p3(t.get('q'))}\nCited by {entry.get('cited')} of {entry.get('shown')} agents shown it"))
        if card["decision"].get("analysis_scope") == "world.v1":
            items[-1]["tip"] += f"\nRaw p {p3(t.get('p', t.get('cmh_p')))}; {t.get('comparable_persons')} comparable citizens"
            if "citizen_guard_p" in t:
                items[-1]["tip"] += f"\nConditional p {p3(t.get('conditional_p'))}; whole-citizen p {p3(t.get('citizen_guard_p'))}"
            if t.get("status") == "not_testable":
                items[-1]["status"] = "na"
                items[-1]["tip"] += "\n" + (t.get("unavailable") or "Insufficient exchangeable citizen support")
    passed = sum(i["status"] == "pass" for i in items)
    untested = [dict(item=item_name(token), reason=reason_words(reason))
                for token, reason in ((card.get("activation") or {}).get("untested_reasons") or {}).items()]
    count = len(untested) or int(tests.get("activation_untested") or 0)
    deciding = deciding_test(card, "chain_rule")[0] or next((t["id"] for t in shuffles if t.get("hist")), None)
    return _round(dict(
        tone=tone, options=[dict(short=o["short"], label=o["label"], color=o["color"]) for o in options],
        shuffles=shuffles, shuffle=deciding, gains=gains,
        sizes=dict(baseline=baseline, series=sizes), curve=dict(series=curve),
        models=dict(baseline=baseline, rows=models),
        items=dict(summary=f"{passed} of {len(tested)} pass · {count} untested",
                   rows=sorted(items, key=lambda i: (i["q"] if i["q"] is not None else 1, i["item"])),
                   untested_tip="Not tested:\n" + "\n".join(f"{u['item']}: {u['reason']}" for u in untested) if untested else None)))


# Parallel worlds (layout within_person): the same citizens copied into declared conditions.
WORLD_VERDICTS = {"credited": ("pass", "Choices differ"), "candidate": ("part", "May differ"),
                  "not_supported": ("fail", "No difference shown"), "not_testable": ("na", "Not tested")}
PREDICT_VERDICTS = {"credited": ("pass", "Credited"), "candidate": ("part", "Candidate"),
                    "not_supported": ("fail", "Not credited"), "not_testable": ("na", "Not testable")}
# Each held-out comparison: the test, what it asks, and the two models whose errors it compares.
COMPARISONS = (
    ("profile", "Profile beyond world", ("World only", "+ profile"),
     "Does the citizen's profile predict choices better than knowing the world alone? Profiles are shuffled "
     "within each world."),
    ("history", "History beyond profile", ("Profile", "+ history"),
     "Do earlier answers and messages add to the profile? History rows are shuffled within each world."),
    ("chain_beyond_length", "Reasons beyond length", ("Reason count", "Reasons"),
     "Do the cited reasons predict the choice better than how many reasons were given? Choices are shuffled "
     "within length bands."),
    ("chain_beyond_inputs", "Reasons beyond inputs", ("Inputs", "+ reasons"),
     "Do the cited reasons add to everything known before the choice? Reasons are shuffled within input-rule "
     "leaves."),
)


def _world_opts(options, counts):
    return [dict(short=o["short"], label=o["label"], color=o["color"], count=int(counts.get(o["key"], 0)))
            for o in options]


def _worlds_view(card, options, skipped):
    """Did choices differ across worlds? Counts per world, matched switches per pair and the design test."""
    w = card["worlds"]
    by_key = {o["key"]: o for o in options}
    rows = []
    for i, world in enumerate(w["worlds"]):
        roster, answered, reached = world.get("roster"), world["answered"], world["reached"]
        lines = [f"{world['world']}{' (control)' if i == 0 else ''}",
                 f"{answered} answered of {reached} reached" + (f"; {roster} citizens in this world" if roster else "")]
        lines += [f"{o['label']}: {world['option_counts'].get(o['key'], 0)} answers, "
                  f"{world['option_persons'].get(o['key'], 0)} citizens" for o in options]
        rows.append(dict(world=world["world"], control=i == 0,
                         text=f"{answered} of {roster}" if roster else str(answered),
                         counts=_world_opts(options, world["option_counts"]), tip="\n".join(lines)))
    pairs = []
    for pair in w["pairs"]:
        a, b = pair["worlds"]
        moves = [dict(text=f"{m['n']} {by_key.get(m['from'], dict(short=m['from']))['short']} → "
                           f"{by_key.get(m['to'], dict(short=m['to']))['short']}",
                      color=by_key.get(m["to"], dict(color="#8d8d8d"))["color"], n=m["n"])
                 for m in sorted(pair["moves"], key=lambda m: -m["n"])]
        pairs.append(dict(label=f"{a} → {b}", text=f"{pair['switched']} of {pair['matched']} switched",
                          switched=pair["switched"], matched=pair["matched"], moves=moves,
                          tip=f"{pair['matched']} citizens answered this decision in both {a} and {b}; "
                              f"{pair['same']} chose the same, {pair['switched']} switched. Descriptive counts."))
    count_word = lambda n, word: f"{n} {word}" + ("" if n == 1 else "s")
    persons = [dict(short=o["short"], label=o["label"], color=o["color"],
                    text=count_word(w['option_persons'].get(o['key'], 0), "citizen") + " · "
                         + count_word(w['option_counts'].get(o['key'], 0), "answer"))
               for o in options]
    view = dict(summary=f"{w['persons']} distinct citizens · {len(w['order'])} worlds · {w['answers']} answers",
                tip=f"{w['in_all_worlds']} citizens answered in every world. Citizens are matched by their stored "
                    "profile fingerprint.", rows=rows, pairs=pairs, persons=persons)
    test = (card.get("tests") or {}).get("design")
    verdict = (card.get("evidence") or {}).get("design")
    if skipped:
        view["test"] = dict(status="na", glyph=GLYPHS["na"], label="Not tested", text="Design test not run: " + skipped)
    elif isinstance(test, dict) and test.get("p") is not None:
        status, label = WORLD_VERDICTS.get(verdict, ("na", "Not tested"))
        size = test.get("family_size")
        view["test"] = dict(status=status, glyph=GLYPHS[status], label=label,
                            text=f"Design test p {p3(test['p'])}, q {p3(test.get('q'))}"
                                 + (f" after {size} tests" if size else ""),
                            tip="Shuffles which world each answer came from, within each citizen, and refits. "
                                f"Held-out error {e2(test.get('baseline_brier'))} without the world, "
                                f"{e2(test.get('model_brier'))} with it." + (f"\n{test.get('permutations')} shuffles"
                                                                          if test.get("permutations") else ""))
    else:
        view["test"] = dict(status="na", glyph=GLYPHS["na"], label="Not tested", text="Design test not run: " + _reason(card, "design"))
    reach = (card.get("tests") or {}).get("selection_reached")
    if reach:
        q = reach.get("q")
        view["reach_test"] = dict(status="candidate" if q is not None and q <= .05 else "none", glyph="·",
            label="Reached this decision", text=f"Paired reach test p {p3(reach.get('p'))}, q {p3(q)}",
            tip=f"World labels are shuffled within each citizen, comparing whether they reached this decision. "
                f"BH family: reach tests across {reach.get('family_size', 0)} menus, including counts-only menus.")
    if w.get("selected_by_treatment"):
        view["selection_badge"] = dict(label="Selected by treatment", tip="The same citizens reached this decision at different rates across worlds. Choice comparisons describe those who reached it; they do not identify a total treatment effect.")
    return view


def _predict_view(card, options):
    """What helped predict individual choices? The four held-out comparisons and the cited items per world."""
    tests, evidence = card.get("tests") or {}, card.get("evidence") or {}
    rows = []
    for name, label, (before, after), tip in COMPARISONS:
        t = tests.get(name) if isinstance(tests.get(name), dict) else {}
        status, verdict = PREDICT_VERDICTS.get(evidence.get(name), ("na", "Not testable"))
        if t.get("p") is None:
            rows.append(dict(id=name, label=label, status="na", glyph=GLYPHS["na"], verdict="Not testable",
                             text=reason_words(_reason(card, name)) or "not recorded", tip=tip + (f"\nSmallest reachable p {t['minimum_p']:.5g}" if t.get("minimum_p") is not None else "")))
            continue
        interval = t.get("interval")
        gain = f"gain {e2(t.get('gain'))}" + (f" ({e2(interval[0])} to {e2(interval[1])})"
                                              if isinstance(interval, list) and len(interval) == 2 else "")
        rows.append(dict(id=name, label=label, status=status, glyph=GLYPHS[status], verdict=verdict,
                         errors=f"{before} {e2(t.get('baseline_brier'))} → {after} {e2(t.get('model_brier'))}",
                         text=f"{gain} · q {p3(t.get('q'))}",
                         tip=tip + f"\nHeld-out error, lower is better. p {p3(t.get('p'))}, q {p3(t.get('q'))}"
                             + (f" after {t['family_size']} tests" if t.get("family_size") else "")
                             + (f"\n{t['answers']} answers from {t['persons']} citizens" if t.get("answers") else "")
                             + (f"\nSmallest reachable p {t['minimum_p']:.5g}; Monte Carlo floor {t.get('monte_carlo_minimum_p', 0):.5g}. Confirmatory p is the maximum of the conditional and whole-citizen shuffles." if t.get("minimum_p") is not None else "")))
    order = card["worlds"]["order"]
    cues = []
    for cue in card["worlds"].get("cues") or []:
        cells = []
        for world in cue["by_world"]:
            lines = [f"{world['world']}: {world['cited']} of {world['shown']} shown cited it "
                     f"({world['cited_persons']} citizens)"]
            if card["decision"].get("analysis_scope") == "world.v1":
                lines.append(f"{world['shown']} of {world['answers']} eligible answers were shown this item")
            lines += [f"Citers chose {o['label']}: {world['cited_choices'].get(o['key'], 0)}; others shown it: "
                      f"{world['other_choices'].get(o['key'], 0)}" for o in options]
            cells.append(dict(text=f"{world['cited']}/{world['shown']}", counts=_world_opts(options, world["cited_choices"]),
                              tip="\n".join(lines)))
        cues.append(dict(item=item_name(cue["token"]), cells=cells,
                         tip=f"{plain_item(cue['token'], capital=True)}: cited {cue['cited']} times by "
                             f"{cue['cited_persons']} citizens"))
    return _round(dict(rows=rows, worlds=order, cues=cues,
                       cue_head=dict(label="Cited items by world · cited / had it",
                                     tip="Each cell: answers in this world that cited the item, out of answers in this "
                                         "world that had it in their evidence. The bar splits the citing answers by "
                                         "choice.")))


def _card_view(card, fits, family, row, row_label, sub, run_id):
    d = card["decision"]
    sample = card.get("sample") or {}
    counts = sample.get("option_counts") or d.get("option_counts") or {}
    options = options_of(d, counts)
    labels = {o["key"]: o["label"] for o in options}
    for role in ("input_rule", "chain_rule"):
        if card.get(role):
            card = dict(card, **{role: headline(card[role], d)})
    status, winner = _status(card)
    label, short_label, _ = STATUSES[status]
    answers = sample.get("answers", d.get("answers", sum(counts.values())))
    persons = sample.get("persons", d.get("persons", answers))
    points = _points(d)
    task = row_label["task"] if not row_label["pooled"] else canonical(_tasks(d))
    title = " · ".join(x for x in (_dp(points), task, family[1]) if x)
    view = dict(
        id=d["cohort"]["cohort_id"], row=row, family=family[0], sub=sub,
        status=dict(key=status, label=label, short=short_label),
        title=dict(text=title, family=family[1], family_tip="Agent type: " + family[0],
                   task_tip="Task titles: " + " / ".join(sorted(set(_tasks(d)))),
                   count=f"{answers} answers" + (f" · Persons {persons}" if persons != answers else "")),
        options=options, answers=answers, faded=status in ("too_few", "not_fitted"))
    within = len((card.get("worlds") or {}).get("order") or []) >= 2
    if within:
        skipped = (f"fewer than two choices have {d.get('gate_threshold') or 5} {'distinct citizens' if d.get('arm_layout') == 'within_person' else 'answers'}" if status == "too_few" else
                   "this menu was not fitted" if status == "not_fitted" else None)
        view["worlds"] = _worlds_view(card, options, skipped)
        if (card.get("evidence") or {}).get("design") == "credited":
            q = ((card.get("tests") or {}).get("design") or {}).get("q")
            view["world_badge"] = dict(label="Worlds differ",
                                       tip=f"Worlds differ (design q {p3(q)}): the same citizens chose differently "
                                           "across worlds.")
    evidence = card.get("evidence") or {}
    if status == "too_few":
        gate_options = [dict(o, count=card["worlds"]["option_persons"].get(o["key"], 0)) for o in options] if within else options
        text = _too_few_text(gate_options, d.get("gate_threshold") or 5, "distinct citizens" if within else "answers")
        view["status"]["tip"] = text
        view["rule"] = dict(kind="too_few", text=text)
        return view, None
    if status == "not_fitted":
        text = "Not fitted. " + reason_words((d.get("fit") or {}).get("reason") or "the menu could not be fitted") + "."
        view["status"]["tip"] = text
        view["rule"] = dict(kind="not_fitted", text=text)
        return view, None
    other = "chain_rule" if winner == "input_rule" else "input_rule"
    rows = fit_details(card, view, fits)
    view.pop("checks", None)
    view["rules"] = [_rule_card(card, role, rows, options, labels) for role in (winner, other)]
    if within and card["worlds"].get("tracks_world"):
        for rule in view["rules"]:
            if rule.get("role") == "output":
                rule["world_badge"] = dict(label="Tracks the world", tip="A cue in this rule is constant within each world and differs across worlds. This candidate can describe the world difference through stated reasons; it does not isolate an individual mechanism.")
    lead = view["rules"][0]
    view["status"]["tip"] = lead.get("sentence") or lead.get("text") or label
    view["rule"] = dict(kind="rules")
    tone = TONES.get(evidence.get("chain_beyond_length"), "none")
    view["stats"] = _statistics(card, fits, options, tone)
    if within:
        view["predict"] = _predict_view(card, options)
    sig = d["cohort"].get("signature_sha256", "")
    view["title"]["ids"] = " · ".join(x for x in (
        f"run {run_id}", f"cohort {d['cohort']['cohort_id']}",
        f"parent {d['parent_cohort_id']}" if d.get("parent_cohort_id") else "",
        f"signature {sig[:16]}" if sig else "",
        f"action space {', '.join(d.get('action_space_ids') or [])}" if d.get("action_space_ids") else "",
        f"routed task {', '.join(d.get('routed_task_ids') or [])}" if d.get("routed_task_ids") else "") if x)
    test = deciding_test(card, winner)[1] or {}
    return view, test.get("q")


def payload(result):
    if any("world_rules" in card for card in result["cards"]):
        return _world_payload(result)
    cards = result["cards"]
    fits_by = result.get("analysis_by_cohort") or {}
    families = family_names([c["decision"]["agent_type"] for c in cards])
    family = dict(families)
    rows, row_of = _grid(cards)
    row_info = {r["key"]: r for r in rows}
    cells = {}
    for c in cards:
        cells.setdefault((row_of[c["decision"]["cohort"]["cohort_id"]], c["decision"]["agent_type"]), []).append(c)
    subs = _sub_labels(cards, cells)
    views, order = [], {}
    for c in cards:
        d = c["decision"]
        cid = d["cohort"]["cohort_id"]
        fits = (fits_by.get(cid) or {}).get("models") or {}
        view, q = _card_view(c, fits, (d["agent_type"], family[d["agent_type"]]), row_of[cid],
                             row_info[row_of[cid]], subs.get(cid), result["run_id"])
        views.append(view)
        order[cid] = (STATUSES[view["status"]["key"]][2], q if q is not None else 2.0,
                      min(_points(d) or [0]), [t for t, _ in families].index(d["agent_type"]))
    row_rank = {r["key"]: i for i, r in enumerate(rows)}
    fam_rank = {t: i for i, (t, _) in enumerate(families)}
    views.sort(key=lambda v: (row_rank[v["row"]], fam_rank[v["family"]], v["sub"] or ""))
    tally = Counter(v["status"]["key"] for v in views)
    fitted = sum(_fit_status(c) == "eligible" for c in cards)
    unavailable = sum(_fit_status(c) == "unavailable" for c in cards)
    menus = len(cards)
    plural = lambda n, word: f"{n} {word}" + ("" if n == 1 else "s")
    if tally["robust"]:
        head = f"{plural(tally['robust'], 'robust rule')} across {menus} menus"
    elif tally["tentative"]:
        head = f"{plural(tally['tentative'], 'tentative rule')} across {menus} menus"
    else:
        head = f"No rules found across {menus} menus"
    line = f"{fitted} fitted · {menus - fitted - unavailable} too few per choice · {tally['robust']} robust"
    if unavailable:
        line += f" · {unavailable} not fitted"
    worlds = sum(bool(v.get("world_badge")) for v in views)
    if worlds:
        head = f"{plural(worlds, 'world difference')} · {head[:1].lower() + head[1:] if head.startswith('No ') else head}"
    credited = sum((c.get("evidence") or {}).get("input_rule") == "credited" for c in cards)
    return dict(
        run_id=result["run_id"], illustrative=result.get("provenance", {}).get("illustrative", False),
        headline=head, summary=line,
        export=dict(count=credited, tip="Download the stored decision functions for every robust input rule."
                    if credited else "No input rule is robust, so there is no decision function to export."),
        families=[dict(key=t, label=name, tip="Agent type: " + t) for t, name in families
                  if any(v["family"] == t for v in views)],
        rows=rows, selected=min(order, key=order.get) if order else None, cards=views)


def export_response(result, event):
    """Credited input-rule functions for the whole run, or for one agent type when the event names one."""
    if not isinstance(event, dict) or event.get("run_id") != result["run_id"] or event.get("action") != "export":
        return None
    agent_type = event.get("agent_type")
    cards = [child for c in result["cards"] for child in c.get("world_rules", [c])]
    credited = {c["decision"]["cohort"]["cohort_id"] for c in cards
                if (agent_type is None or c["decision"]["agent_type"] == agent_type
                    or (c["decision"].get("world") and c["decision"]["agent_type"] + " · " + c["decision"]["world"] == agent_type))
                and c["evidence"]["input_rule"] == "credited"}
    functions = [f for f in result["decision_functions"] if f["schema"] == "reflection_decision_function.v1"
                 and f["source"]["card"] in credited and f["source"]["run_id"] == result["run_id"]
                 and f["source"]["evidence"] == "credited"]
    if functions and len(functions) == len(credited) == len({f["source"]["card"] for f in functions}):
        name = f"{result['run_id']}-{agent_type}-functions.json" if agent_type else f"{result['run_id']}-functions.json"
        return dict(nonce=event.get("nonce"), name=name,
                    text=json.dumps(functions, indent=2, ensure_ascii=False, allow_nan=False))


def _world_payload(result):
    """One independently fitted cell per world; paired evidence stays attached to its menu."""
    from copy import deepcopy
    expanded = []
    parents = {}
    for parent in result["cards"]:
        for child in parent.get("world_rules", [parent]):
            card = deepcopy(child)
            d = card["decision"]
            if "world" in d:
                d["agent_type"] += " · " + d["world"]
                parents[d["cohort"]["cohort_id"]] = parent
            expanded.append(card)
    model = payload(dict(result, cards=expanded))
    by_id = {c["decision"]["cohort"]["cohort_id"]: c for c in expanded}
    for view in model["cards"]:
        card = by_id[view["id"]]
        parent = parents.get(view["id"])
        if parent is None:
            continue
        world = card["decision"]["world"]
        view["title"]["count"] = f"{card['decision']['persons']} citizens · {card['decision']['answers']} answers"
        view["worlds"] = _worlds_view(parent, view["options"], None)
        identity = parent["worlds"].get("identity", {})
        local = card["decision"].get("identity_check", {})
        view["worlds"]["identity_text"] = (f"{identity.get('matched_all', 0)} citizens matched exactly once across all worlds"
            if identity.get("paired_available") else identity.get("reason", "Roster verification unavailable"))
        if not local.get("ok", True):
            view["worlds"]["identity_text"] += f". Identity check failed in {world}"
        if (parent.get("evidence") or {}).get("design") == "credited":
            view["world_badge"] = dict(label="Worlds differ", tip="The matched choice comparison differs across these observed worlds. Peer interaction can induce dependence within a world.")
        if "stats" in view:
            for item in view["stats"]["items"]["rows"]:
                item["tip"] += "\nAssociation between citation and choice, conditional on exposure and length band in this world."
            view["predict"] = _predict_view(dict(card, worlds=parent["worlds"]), view["options"])
            for rule in view.get("rules", []):
                if rule.get("role") == "output" and card.get("exposure_cues"):
                    rule["world_badge"] = dict(label="Exposure varies by world", tip="This rule uses a cue observed in some worlds only. Exposure and citation counts are shown per world.")
        if parent["worlds"].get("selected_by_treatment"):
            view["worlds"]["selection_badge"] = dict(label="Reach differs across worlds", tip="Choice comparisons condition on reaching this menu. Peer interaction can induce dependence within a world.")
        view["worlds"]["test"]["tip"] = view["worlds"]["test"].get("tip", "") + " World-label exchanges assume independent citizen blocks. Peer interactions can violate this assumption."
    count = sum((c.get("evidence") or {}).get("design") == "credited" for c in result["cards"] if "world_rules" in c)
    if count:
        model["headline"] = f"{count} world difference{'s' if count != 1 else ''} · " + model["headline"]
    menu_word = "menu" if len(result["cards"]) == 1 else "menus"
    model["headline"] = model["headline"].replace(f"across {len(expanded)} menus", f"across {len(result['cards'])} {menu_word} · {len(expanded)} world results")
    return model


def render(result, cohort_id, cohort_label, *, publication=None):
    # The confirmed cohort design was reviewed on Start Reflection; the view itself is the record of it here.
    if publication and result.get("provenance", {}).get("cohort_design"):
        cohort_id = cohort_label = None
    widget_key = key(f"rules_{publication}" if publication else "rules")
    rules_component(model=payload(result), initial_type=cohort_label, initial_id=cohort_id,
                    download=export_response(result, st.session_state.get(widget_key)), key=widget_key)
