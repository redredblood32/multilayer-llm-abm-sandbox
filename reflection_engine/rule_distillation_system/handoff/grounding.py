"""Resolve aliases only against the catalogue visible at this answer."""
from collections import Counter


def value_text(value):
    return " ".join(str(value).strip().lower().split())


def trait_token(name, value):
    return f"V:{name}={value_text(value)}"


def profile_table(traces, supplied):
    from ..contracts import digest
    profiles = dict(supplied)
    for trace in traces:
        record = trace.get("input")
        if isinstance(record, dict) and isinstance(record.get("profile"), dict):
            fp = record.get("profile_fingerprint")
            if fp and profiles.setdefault(fp, record["profile"]) != record["profile"]:
                raise ValueError(f"Conflicting full profiles for fingerprint {fp}")
    for fp, profile in profiles.items():
        if not isinstance(profile, dict):
            raise ValueError("Full profile must be an object")
        if len(fp)==64 and all(c in "0123456789abcdef" for c in fp) and digest(profile)!=fp:
            raise ValueError(f"Full profile content differs from recorded fingerprint {fp}")
    return profiles


def sender_kind(item, study):
    return study.sender_kinds.get(str(item.get("source_agent_id")), "peer_message")


def ground(task, decision, profile, study):
    items, expansions = {}, {}
    def add(alias, token, expanded=()):
        if not isinstance(alias, str) or alias in items:
            raise ValueError(f"Invalid or duplicate local evidence alias {alias!r}")
        items[alias] = token
        expansions[alias] = list(expanded) or [token]
    for fact in task.get("profile_facts", []):
        if task.get("profile_fingerprint") and fact.get("profile_fingerprint",task["profile_fingerprint"]) != task["profile_fingerprint"]:
            raise ValueError("Shown fact belongs to a different profile")
        add(fact["fact_id"], trait_token(fact["domain"], fact["value"]))
    for path in task.get("pathways", []):
        tokens = [trait_token(k, profile[k]) for k in (path.get("variables") or [v for v in (path.get("source_var"),path.get("target_var")) if v]) if profile and k in profile]
        add(path.get("evidence_id", f"P{path.get('pid')}"), "P:pathway", tokens)
    for item in task.get("answer_ledger", []):
        add(item.get("ledger_id", item.get("evidence_id")), "L:" + str(item.get("answer_key")))
    for item in decision.get("memory_view", []):
        kind = item["event_type"]
        if kind == "inbound_message":
            kind = sender_kind(item, study)
        add(item["memory_id"], "M:" + kind)
    for item in decision.get("surroundings", []):
        val = item.get("value")
        attrs = val.get("attributes", {}) if isinstance(val, dict) else {}
        colour = attrs.get("subgrid_colour")
        add(item["surrounding_id"], "SURR:network" if colour is None else "SURR:colour=" + str(colour))
    responder = task.get("responder")
    responder = responder if isinstance(responder, dict) else {}
    aliases = responder.get("evidence_chain")
    steps = responder.get("reasoning_steps")
    aliases = aliases if isinstance(aliases, list) else []
    well_typed = all(isinstance(a, str) for a in aliases)
    if not well_typed:
        return items, [], [], [], {}, False, len(aliases)
    n = len(aliases)
    stages = ["decision"] if n == 1 else ["framing"] + ["narrowing"] * (n - 2) + ["decision"]
    parsed = (n > 0 and len(set(aliases)) == n and isinstance(steps, list) and len(steps) == n
              and all(isinstance(s, dict) and s.get("evidence_id") == a and s.get("stage") == stage
                      for s, a, stage in zip(steps, aliases, stages)))
    unmapped = sum(a not in items for a in aliases)
    pol = {s["evidence_id"]: s["polarity"] for s in (steps or []) if isinstance(s, dict)
           and isinstance(s.get("evidence_id"), str) and s.get("polarity") in ("for", "against")} if isinstance(steps, list) else {}
    tokens = [items.get(a, "unknown:unmapped") for a in aliases]
    expanded = [expansions.get(a, ["unknown:unmapped"]) for a in aliases]
    return items, aliases, tokens, expanded, pol, parsed and not unmapped, unmapped


def landed_before(item, decision):
    dp, tick = item.get("decision_point"), item.get("tick")
    return (item.get("direction") == "inbound" and item.get("status") == "landed"
            and type(dp) is int and type(tick) is int
            and (dp, tick) <= (decision["decision_point"], decision["tick"]))


def prior_state(decision, task, previous, completed, study):
    history = dict(previous)
    for item in task.get("answer_ledger", []):
        source = completed.get(item.get("source_task_id"))
        if (source is None or source["task_ordinal"] >= task["task_ordinal"]
                or source["answer_slot_id"] != item.get("source_answer_slot_id")
                or source["answer"]["key"] != item.get("answer_key")
                or item.get("source_answer_unit_id") != decision["decision_context_id"] + "::" + source["task_id"]):
            raise ValueError("Ledger entry must resolve to an earlier completed answer in this decision")
        if item.get("answer_key") is not None:
            history[f"answer@DP{decision['decision_point']}:{source['answer_slot_basis']['authored_item_id']}"] = item["answer_key"]
    messages = Counter()
    for item in decision.get("memory_view", []):
        if landed_before(item, decision):
            sender = sender_kind(item, study)
            choice = item.get("source_answer_key") or item.get("stated_choice") or "received"
            messages[f"message:{sender}:{choice}"] += 1
    history.update(messages)
    return history
