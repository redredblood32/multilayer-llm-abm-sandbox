"""Decide after every run-wide adjusted value is available."""
def finalize(card):
    evidence, reasons = {}, {}
    tests = card["tests"]
    raw_credit = {}
    for family, model in [("design","D"),("profile","P"),("history","H"),
                          ("chain_beyond_length","C"),("chain_beyond_inputs","PC")]:
        t = tests.get(family)
        if not t or t.get("q") is None:
            evidence[family] = "not_testable"
            reasons[family] = card["unavailable"].get(family,"insufficient comparable observations")
            continue
        hurdles = [t["q"]<=.05]
        if family != "design":
            hurdles.append(t["interval"][0]>0 if "interval" in t else t["gain"]>0)
        verdict = "credited" if all(hurdles) else "candidate" if any(hurdles) else "not_supported"
        if family=="chain_beyond_inputs" and verdict=="credited" and not raw_credit.get("chain_beyond_length"):
            verdict = "candidate"
        raw_credit[family] = verdict=="credited" and card["models"][model]["diagnostics"]["stable"]
        notes = [f"family q = {t['q']:.5g}"]
        if "interval" in t: notes.append(f"paired gain interval {t['interval']}")
        if family=="chain_beyond_inputs": notes.append("beyond length "+evidence["chain_beyond_length"])
        if "selection" in card["decision"]["flags"]:
            verdict = {"credited":"candidate","candidate":"not_supported"}.get(verdict,verdict)
            notes.append("selection flag")
        if not card["models"][model]["diagnostics"]["stable"]:
            if "unstable_rule" not in card["decision"]["flags"]:
                card["decision"]["flags"].append("unstable_rule")
            if verdict == "credited":
                verdict = "candidate"
            notes.append("unstable first split")
        evidence[family], reasons[family] = verdict,notes
    for test in card["activation"].get("tests",[]):
        guarded = (test.get("method") == "conditional_world_stratum_permutation_with_citizen_guard"
                   and test.get("conditional_p") is not None and test.get("citizen_guard_p") is not None)
        test["status"] = "not_testable" if test.get("q") is None else (
            "not_supported" if test["q"]>.05 else "credited" if (card["activation"]["distinct_persons"] or guarded)
            and "selection" not in card["decision"]["flags"] else "candidate")
    card["evidence"] = evidence
    card["reasons"] = reasons
    card["input_model"] = next((m for family,m in (("history","H"),("profile","P"))
                                if evidence[family]=="credited"),None)
    card["evidence_level"] = 1
    for intervention in card["reask"]["interventions"]:
        controlled = intervention["filler_comparison"]
        paired = intervention["paired"]
        supported = paired["p"]<=.05 and controlled["p"]<=.05 and (
            (paired["into"]-paired["out_of"])*(controlled["into"]-controlled["out_of"])>0)
        if card["noise_agreement"] is not None:
            flip = 1-card["noise_agreement"]
            intervention["baseline_flip_rate"] = flip
            supported = supported and intervention["switch_rate"]>flip and intervention["filler_switch_rate"]>flip
        else:
            intervention["baseline_flip_rate"] = None
        intervention["evidence_level"] = 2 if supported else 1
        if supported: card["evidence_level"] = 2
    card["chain_interpretation"] = "post_choice_possible"
    card["next_test"] = "Paired changed-input re-ask with neutral filler for a selected claim."
    if not card["decision"]["gate_passed"]:
        card["status"] = "counts_only"
    else:
        card["status"] = "analysed" if card["models"] else "not_testable"
