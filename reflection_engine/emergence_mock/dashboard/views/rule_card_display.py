"""Adapt stored numerical cards to the Decision rules view without running inference.

Everything the browser shows is decided here: plain-word conditions, observed-count sentences,
check rows and their glyph status. The frontend never parses identifiers or picks values.
"""
from collections import Counter
from math import floor, sqrt
import re

# Same series colours as the Start Reflection cohort preview (rule_cohort_setup._SERIES).
SERIES = ("#8fb7ff", "#e2bd72", "#82d9bd", "#d4a5e6", "#ff9898", "#c8c8c8", "#8d8d8d", "#5e5e5e")
GLYPHS = {"pass": "✓", "part": "◐", "fail": "✗", "warn": "!", "na": "—"}
VERDICT_RANK = {"credited": 3, "candidate": 2, "not_supported": 1, "not_testable": 0}
RULE_NAMES = {"input_rule": "Input rule", "chain_rule": "Output rule"}
RULE_TIPS = {"input_rule": "Input rule: predicts the choice from the profile, the design arm and earlier "
                           "history, all known before the choice.",
             "chain_rule": "Output rule: predicts the choice from the reasons the agent cited."}
MODEL_NAMES = {"0": ("Baseline", "Guessing the commonest choice for every agent."),
               "P": ("Profile", "Design arm and profile facts."),
               "H": ("+ history", "Profile plus earlier answers and messages."),
               "L": ("Length", "Only the number of cited items."),
               "C": ("Reasoning", "The cited reasons (the output rule's model)."),
               "PC": ("Both", "Profile, history and cited reasons together.")}
TEST_NAMES = {"design": "Design", "profile": "Profile", "history": "History",
              "chain_beyond_length": "Beyond length", "chain_beyond_inputs": "Beyond input rule"}
SHUFFLED = {"design": "design arm labels", "profile": "profiles within each arm",
            "history": "history rows within each arm", "chain_beyond_length": "choices within length bands",
            "chain_beyond_inputs": "reasons within input-rule leaves"}
REASON_WORDS = {"fewer than two observed design arms": "only one design arm",
                "insufficient comparable observations": "too few comparable answers",
                "insufficient distinct citing answers": "too few distinct agents cited it",
                "insufficient comparable shown users and nonusers": "too few agents shown it who did and did not cite it"}
T007 = " (T007)"


# ---------------------------------------------------------------- names
def family_names(agent_types):
    """Display names per raw agent type: Citizen__copy__6 → "Copy 6" when one base type is copied."""
    types = list(dict.fromkeys(agent_types))
    bases = {t.split("__copy__", 1)[0] for t in types}
    names = {}
    for t in types:
        base, _, copy = t.partition("__copy__")
        if not copy:
            names[t] = base.replace("_", " ")
        else:
            names[t] = f"Copy {copy}" if len(bases) == 1 else f"{base.replace('_', ' ')} copy {copy}"
    order = sorted(types, key=lambda t: (t.split("__copy__", 1)[0], "__copy__" in t,
                                         int(t.rsplit("__", 1)[-1]) if t.rsplit("__", 1)[-1].isdigit() else 0, t))
    return [(t, names[t]) for t in order]


def canonical(titles):
    """The most common title, then the shortest, then alphabetical."""
    counts = Counter(t for t in titles if t)
    if not counts:
        return ""
    return min(counts, key=lambda t: (-counts[t], len(t), t))


def short(label, limit=28):
    label = str(label)
    if len(label) <= limit:
        return label
    cut = label[:limit - 1].rsplit(" ", 1)[0].rstrip(",;:.")
    return (cut or label[:limit - 1]) + "…"


def option_label(key):
    """Fallback label for a menu without stored labels: never the upper-snake key itself."""
    text = str(key).replace("_", " ").strip().lower()
    return text[:1].upper() + text[1:]


def options_of(decision, counts):
    stored = decision.get("offered_options") or [dict(key=k, label=option_label(k)) for k in decision["option_keys"]]
    return [dict(key=o["key"], label=o["label"] or option_label(o["key"]), short=short(o["label"] or option_label(o["key"])),
                 count=int(counts.get(o["key"], 0)), color=SERIES[i % len(SERIES)]) for i, o in enumerate(stored)]


# ---------------------------------------------------------------- plain conditions
def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value):
    x = _num(value)
    return f"{x:g}" if x is not None else str(value)


def plain_item(token, *, capital=False):
    """SURR:colour=blue → "a blue surrounding"; unknown tokens lose their prefix, never the raw string."""
    origin, sep, item = str(token).partition(":")
    if not sep:
        text = origin.replace("_", " ")
    elif item == "other":
        text = {"SURR": "another surrounding", "M": "another memory", "P": "another pathway item",
                "V": "another profile fact"}.get(origin, "another item")
    elif origin == "SURR":
        key, eq, value = item.partition("=")
        text = (f"a {value} surrounding" if eq and key == "colour" else
                f"a surrounding with {key.replace('_', ' ')} {value}" if eq else f"the {item.replace('_', ' ')} surrounding")
    elif origin == "M":
        text = {"self_decision": "their own earlier decision", "peer_message": "a message from another agent",
                "outbound_delivery": "a message they sent"}.get(item, item.replace("_", " "))
    elif origin == "P":
        text = "their pathway" if item == "pathway" else item.replace("_", " ")
    elif origin == "V":
        trait, eq, value = item.rpartition("=")
        text = f"their {trait} ({value})" if eq else f"their {item}"
    else:
        text = item.replace("_", " ")
    return text[:1].upper() + text[1:] if capital else text


def item_name(token):
    """Short noun for a cited item: "Blue surrounding", "Own earlier decision"."""
    text = plain_item(token)
    for article in ("a ", "the ", "their ", "another "):
        if text.startswith(article) and article != "another ":
            text = text[len(article):]
            break
    return text[:1].upper() + text[1:]


def _positive(op, value):
    x = _num(value)
    if op in (">", ">="):
        return True
    if op in ("<", "<="):
        return False
    return x == 1 if x is not None else str(value).lower() in ("yes", "true")


CHAIN_VERBS = {"presence": ("cite {}", "do not cite {}"), "opening": ("open their reasoning with {}", "do not open with {}"),
               "closing": ("end their reasoning with {}", "do not end with {}")}


def plain_condition(condition):
    field, op, value = (list(condition) + [None, None])[:3]
    field = str(field)
    role, dot, rest = field.partition(".")
    if dot and role in CHAIN_VERBS:
        yes, no = CHAIN_VERBS[role]
        return (yes if _positive(op, value) else no).format(plain_item(rest))
    if field == "length":
        n = floor(_num(value) or 0)
        return f"give more than {n} reasons" if op in (">", ">=") else f"give {n} or fewer reasons"
    if field == "arm":
        return f"are in the {value} arm" if op in ("=", "==") else f"are not in the {value} arm"
    name = rest if dot and role in ("profile", "history") else field
    name, eq, level = name.partition("=")
    name = name.replace("_", " ")
    if eq:  # one-hot level of a nominal trait
        return (f"report {name}: {level}" if _positive(op, value) else f"do not report {name}: {level}")
    if op in ("=", "=="):
        return f"have {name}: {value}"
    if op in ("!=",):
        return f"do not have {name}: {value}"
    return f"have {name} above {_fmt(value)}" if op in (">", ">=") else f"have {name} at most {_fmt(value)}"


def plain_conditions(conditions):
    return " and ".join(plain_condition(c) for c in conditions) if conditions else "all agents"


def plain_feature(field):
    role, dot, rest = str(field).partition(".")
    if dot and role in CHAIN_VERBS:
        return {"presence": "Cites ", "opening": "Opens with ", "closing": "Ends with "}[role] + plain_item(rest)
    if field == "length":
        return "Number of reasons"
    if field == "arm":
        return "Design arm"
    name = rest if dot and role in ("profile", "history") else str(field)
    return name.split("=", 1)[0].replace("_", " ").capitalize()


EDGE = re.compile(r"^\s*(<=|>=|!=|==|<|>|=|≤|≥)\s*(.+?)\s*$")


def plain_edge(split, edge):
    match = EDGE.match(str(edge))
    op, value = (match.group(1), match.group(2)) if match else ("=", str(edge))
    op = {"≤": "<=", "≥": ">=", "==": "="}.get(op, op)
    text = plain_condition([split, op, value])
    return text[:1].upper() + text[1:]


def display_tree(branch):
    if branch is None:
        return None
    if "kids" not in branch:
        return dict(leaf=branch.get("leaf"))
    return dict(split=plain_feature(branch["split"]),
                kids=[dict(display_tree(k), edge=plain_edge(branch["split"], k.get("edge", ""))) for k in branch["kids"]])


# ---------------------------------------------------------------- rules
def headline(rule, decision):
    """Feature the leaf with the largest observed lift; size-0 rules carry an explicit no_rule marker."""
    if not rule:
        return rule
    if not rule.get("size"):
        return dict(rule, headline=None, no_rule=True)
    leaves = rule["leaves"]
    options = decision["option_keys"]
    totals = Counter()
    for leaf in leaves:
        totals.update(leaf["counts"])
    answers = sum(totals.values())

    def top(leaf):
        return max(options, key=lambda o: (leaf["counts"].get(o, 0), -options.index(o)))

    def lift(leaf):
        if not leaf["n"]:
            return float("-inf")
        option = top(leaf)
        return leaf["counts"].get(option, 0) / leaf["n"] - totals[option] / answers

    idx = max(range(len(leaves)), key=lambda i: (lift(leaves[i]), -i))
    leaf, option = leaves[idx], top(leaves[idx])
    others = [other for i, other in enumerate(leaves) if i != idx]
    n = sum(other["n"] for other in others)
    if not n or not leaf["n"]:
        return dict(rule, headline=None, no_rule=False)
    count = leaf["counts"].get(option, 0)
    other = sum(o["counts"].get(option, 0) for o in others)
    return dict(rule, no_rule=False, headline=dict(leaf=idx, option=option, n=leaf["n"], count=count, share=count / leaf["n"],
                                                   others_n=n, others_count=other, others_share=other / n))


def sentence(rule, labels):
    """Observed counts only; never leaf.p and never rule.sentence."""
    h = rule.get("headline")
    if not h:
        return None
    conditions = plain_conditions(rule["leaves"][h["leaf"]]["if"])
    label = labels.get(h["option"], option_label(h["option"]))
    text = (f"Agents who {conditions} chose “{label}”: {h['count']} of {h['n']}, "
            f"against {h['others_count']} of {h['others_n']} otherwise.")
    return dict(text=text, conditions=conditions, option=label, option_key=h["option"],
                leaf_count=h["count"], leaf_n=h["n"], other_count=h["others_count"], other_n=h["others_n"])


# ---------------------------------------------------------------- tests and checks
def shuffle_status(test):
    if not test or test.get("q") is None or test.get("p") is None:
        return None
    if test["q"] <= .05:
        return "pass"
    return "part" if test["p"] <= .05 else "fail"


def p3(value):
    return f"{value:.3f}" if isinstance(value, (int, float)) else "—"


def e2(value):
    return f"{value:.2f}" if isinstance(value, (int, float)) else "—"


def reason_words(text):
    text = str(text or "").strip()
    return REASON_WORDS.get(text, text)


def _row(status, text, tip=None):
    return dict(status=status, glyph=GLYPHS[status], text=text, **({"tip": tip} if tip else {}))


def _na():
    return _row("na", "", "Does not apply to this rule")


def fit_view(fits, card, model):
    """One model's stored fit: from analysis_by_cohort when present, else the card's chosen-size summary."""
    if model in fits:
        return fits[model]
    models = card.get("models") or {}
    values = models.get(model)
    if not isinstance(values, list):
        return None
    return dict(brier_by_size=values, chosen_size=(models.get("chosen_size") or {}).get(model, 0), diagnostics={},
                predictions=[], legacy_se=(card.get("models_se") or {}).get(model))


def person_se(fit):
    """Per-person clustered SE of held-out error at the chosen size, from recorded predictions."""
    rows = fit.get("predictions") or []
    if rows:
        mean = sum(r["brier"] for r in rows) / len(rows)
        errors = Counter()
        for row in rows:
            errors[row["person"]] += row["brier"] - mean
        g = len(errors)
        if g > 1:
            return sqrt(g / (g - 1) * sum(v * v for v in errors.values())) / len(rows)
        return None
    legacy = fit.get("legacy_se")
    if isinstance(legacy, list) and len(legacy) > fit["chosen_size"]:
        return legacy[fit["chosen_size"]]
    return None


def learning_points(fit, card, model):
    curve = (fit.get("diagnostics") or {}).get("learning_curve")
    if isinstance(curve, list):
        return [dict(x=p["fraction"], persons=p.get("persons"), mean=p["mean"], band=p.get("quantiles_10_90"))
                for p in curve if isinstance(p.get("mean"), (int, float))]
    stored = (card.get("stability") or {}).get("learning_curve") or {}
    return [dict(x=x, persons=None, mean=y, band=None) for x, y in zip(stored.get("share", []), stored.get(model, []))
            if isinstance(y, (int, float))]


def input_tests(card):
    tests = card.get("tests") or {}
    names = ["profile", "history"] + (["design"] if (tests.get("design") or {}).get("p") is not None else [])
    return [(n, tests[n]) for n in names if isinstance(tests.get(n), dict) and tests[n].get("p") is not None]


def deciding_test(card, role):
    tests = card.get("tests") or {}
    if role == "chain_rule":
        test = tests.get("chain_beyond_length")
        return ("chain_beyond_length", test) if isinstance(test, dict) and test.get("p") is not None else (None, None)
    ran = input_tests(card)
    preferred = {"H": "history", "P": "profile"}.get(card.get("input_model"))
    for name, test in ran:
        if name == preferred:
            return name, test
    return min(ran, key=lambda nt: (nt[1].get("q", 1), nt[1].get("p", 1)), default=(None, None))


def _reason(card, family):
    reasons = card.get("reasons") or {}
    value = reasons.get(family)
    if isinstance(value, list):
        value = "; ".join(map(str, value))
    if value:
        return reason_words(value)
    for line in (card.get("evidence") or {}).get("reasons", []):
        if isinstance(line, str) and line.startswith(family + ":"):
            return reason_words(line.split(":", 1)[1])
    return "not recorded"


def _after(test):
    size = test.get("family_size")
    return f" after {size} tests" if size else ""


def fit_details(card, view, fits):
    """Step 3 rows: one per check, an Input rule and an Output rule cell each.

    Uses only recorded predictions, diagnostics and tests. A rule of size 0 keeps only the rows that
    explain why there is no rule (Predicts new agents, Beats chance, and Design effect for the input)."""
    evidence = card.get("evidence") or {}
    tests = card.get("tests") or {}
    input_model = card.get("input_model") or "P"
    view["input_model"] = input_model
    base = fit_view(fits, card, "0")
    baseline = base["brier_by_size"][0] if base and base.get("brier_by_size") else None
    roles = (("input_rule", input_model), ("chain_rule", "C"))
    cells = {}
    for role, model in roles:
        fit = fit_view(fits, card, model)
        rule = card.get(role)
        sized = bool(fit and fit.get("chosen_size"))
        c = cells[role] = {}
        # Predicts new agents
        if not fit:
            c["predicts"] = _row("warn", "Not run: " + _reason(card, "chain_beyond_length" if role == "chain_rule" else "profile"))
        elif sized:
            c["predicts"] = _row("pass", f"Error {e2(fit['brier_by_size'][fit['chosen_size']])}, against {e2(baseline)} by guessing")
        else:
            c["predicts"] = _row("fail", f"No rule: guessing the commonest choice did as well ({e2(baseline)})")
        # Beats chance
        if role == "input_rule":
            ran = input_tests(card)
            if ran:
                best = max((shuffle_status(t) or "fail" for _, t in ran), key=["fail", "part", "pass"].index)
                text = " · ".join(f"{TEST_NAMES[n]} p {p3(t['p'])}, q {p3(t.get('q'))}" for n, t in ran)
                c["chance"] = _row(best, text + _after(ran[0][1]))
            else:
                c["chance"] = _row("warn", "Not run: " + _reason(card, "profile"))
        else:
            test = tests.get("chain_beyond_length") or {}
            status = shuffle_status(test)
            if status is None:
                c["chance"] = _row("warn", "Not run: " + _reason(card, "chain_beyond_length"))
            elif status == "part":
                c["chance"] = _row(status, f"p {p3(test['p'])}, but q {p3(test['q'])}{_after(test)}")
            else:
                c["chance"] = _row(status, f"p {p3(test['p'])}, q {p3(test['q'])}{_after(test)}")
        # Design effect (input only)
        if role == "input_rule":
            design = tests.get("design") or {}
            if evidence.get("design") == "not_testable" or design.get("p") is None:
                c["design"] = _row("warn", "Not run: " + _reason(card, "design"))
            else:
                status = shuffle_status(design)
                c["design"] = _row(status, f"p {p3(design['p'])}, q {p3(design['q'])}{_after(design)}")
        else:
            c["design"] = None
        follow = sized and rule is not None
        # Beyond length / beyond input rule (output only)
        if role == "chain_rule" and follow:
            t = tests.get("chain_beyond_length") or {}
            interval = t.get("interval")
            if isinstance(interval, list) and len(interval) == 2:
                c["length"] = _row("pass" if interval[0] > 0 else "fail",
                                   f"Gain {e2(t.get('gain'))} ({e2(interval[0])} to {e2(interval[1])})")
            else:
                c["length"] = _row("warn", "Not run: " + _reason(card, "chain_beyond_length"))
            t = tests.get("chain_beyond_inputs") or {}
            interval = t.get("interval")
            if isinstance(interval, list) and len(interval) == 2:
                ok = t.get("q") is not None and t["q"] <= .05 and interval[0] > 0
                c["inputs"] = _row("pass" if ok else "fail",
                                   f"Gain {e2(t.get('gain'))} ({e2(interval[0])} to {e2(interval[1])}) · in review{T007}")
            else:
                c["inputs"] = _row("warn", "Not run: " + _reason(card, "chain_beyond_inputs") + T007)
        else:
            c["length"] = c["inputs"] = None
        # Stable and Enough agents (size > 0 only)
        diag = (fit or {}).get("diagnostics") or {}
        if follow:
            if "stable" in diag:
                c["stable"] = _row("pass" if diag["stable"] else "fail",
                                   f"Same first split in {diag.get('first_split_matches')} of {diag.get('folds')} folds")
            else:
                c["stable"] = _row("warn", "Not recorded for this result")
            curve = learning_points(fit, card, model)
            se = person_se(fit)
            if len(curve) >= 2 and se is not None:
                step = abs(curve[-1]["mean"] - curve[-2]["mean"])
                share = round((curve[-1]["x"] - curve[-2]["x"]) * 100)
                c["enough"] = (_row("pass", f"Flat: the last {share}% moved it {e2(step)}, SE {e2(se)}")
                               if step < se else
                               _row("part", f"Still falling: the last step moved it {e2(step)}, SE {e2(se)}"))
            else:
                c["enough"] = _row("warn", "Not recorded for this result")
        else:
            c["stable"] = c["enough"] = None
        # Reasons before choice (output only)
        if role == "chain_rule" and follow:
            reask = card.get("reask") or {}
            if reask.get("status", "not run") == "not run":
                c["before"] = _row("warn", "Not checked: may be written after the choice")
            else:
                supported = any(i.get("evidence_level") == 2 for i in reask.get("interventions", []))
                agreement = reask.get("agreement")
                detail = f" (repeat agreement {e2(agreement)})" if isinstance(agreement, (int, float)) else ""
                c["before"] = _row("pass" if supported else "fail",
                                   ("A changed-input re-ask moved the choice" if supported else
                                    "A changed-input re-ask did not move the choice") + detail)
        else:
            c["before"] = None
    checks = [("predicts", "Predicts new agents", "Held-out error of the rule on agents it was not fitted on, "
               "against guessing the commonest choice. Lower is better."),
              ("chance", "Beats chance", "Shuffle tests. Pass when q ≤ 0.05 after correcting for every test in the "
               "run; partial when only p ≤ 0.05."),
              ("design", "Design effect", "Whether the design arms differ in what they choose."),
              ("length", "Beyond length", "Gain of the output rule over a model that only counts cited items. "
               "Pass when the interval is above zero."),
              ("inputs", "Beyond input rule", "Gain of profile plus reasons over profile and history alone. "
               "Pass when q ≤ 0.05 and the interval is above zero. Marked (T007) until T007 closes."),
              ("stable", "Stable", "Whether the first split recurs across held-out folds."),
              ("enough", "Enough agents", "Whether held-out error stopped falling as agents were added: the last "
               "step is smaller than one standard error."),
              ("before", "Reasons before choice", "Whether the cited reasons could have been written after the choice.")]
    rows = []
    for key, label, tip in checks:
        a, b = cells["input_rule"].get(key), cells["chain_rule"].get(key)
        if a is None and b is None:
            continue
        rows.append(dict(id=key, label=label, tip=tip, input=a or _na(), output=b or _na()))
    view["checks"] = rows
    return rows


def verdict_line(status, card, winner, rows=()):
    rule = RULE_NAMES[winner].lower()
    side = "input" if winner == "input_rule" else "output"
    weak = next((r["label"].lower() for r in rows if r[side]["status"] in ("part", "fail")), None)
    name, test = deciding_test(card, winner)
    if status == "robust" and test:
        return f"Robust. The {rule} beats chance after correcting for {test.get('family_size', 'all')} tests (q {p3(test.get('q'))})."
    if status == "tentative" and test:
        if test.get("q") is not None and test["q"] > .05:
            return (f"Tentative. The {rule} beats chance at p {p3(test.get('p'))} but not after correcting for "
                    f"{test.get('family_size', 'all')} tests (q {p3(test.get('q'))}).")
        return (f"Tentative. The {rule} beats chance after correcting for {test.get('family_size', 'all')} tests "
                f"(q {p3(test.get('q'))}), but {'the ' + weak + ' check' if weak else 'one check'} is weak.")
    if status == "cant_tell":
        return "Can't tell. The tests could not run: " + _reason(card, "chain_beyond_length") + "."
    return "No rule. Neither rule beat chance."
