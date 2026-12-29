"""Project fitted records into the documented dashboard contract after run-wide inference."""
from ..contracts import digest
from ..features.inputs import mpool_for


def rule_tree(leaves, indices, depth=0):
    path = leaves[indices[0]]["conditions"]
    if len(path) == depth:
        return {"leaf": indices[0]}
    field = path[depth][0]
    branches = {}
    for index in indices:
        _, op, value = leaves[index]["conditions"][depth]
        branches.setdefault((op, value), []).append(index)
    return {"split": field, "kids": [
        {"edge": str(value) if op == "=" else f"{op} {value}", **rule_tree(leaves, group, depth+1)}
        for (op, value), group in branches.items()]}


def rule_view(fit, decision):
    if fit is None:
        return None
    options = decision["options"]
    leaves = fit["rule"]
    shown = [{"if": leaf["conditions"], "n": leaf["n"], "counts": dict(zip(options, leaf["counts"])),
              "p": dict(zip(options, leaf["p"]))} for leaf in leaves]
    def lift(leaf):
        target = max(options, key=leaf["p"].get)
        return leaf["p"][target] - decision["option_counts"][target]/decision["answers"]
    exemplar = max(shown, key=lift)
    target = max(options, key=exemplar["p"].get)
    conditions = " and ".join(f"{field} {op} {value}" for field, op, value in exemplar["if"])
    return dict(size=fit["chosen_size"], leaves=shown, tree=rule_tree(leaves, list(range(len(leaves)))),
                uses=sorted({c for leaf in leaves for c in leaf["concepts"]}),
                sentence=f"{conditions or 'All eligible answers'}: {target} ({exemplar['p'][target]:.0%}).")


def activation_view(activation, options):
    groups = {}
    for test in activation.get("tests", []):
        token = test["token"]
        origin, name = token.split(":", 1)
        item = groups.setdefault(token, dict(origin=origin, item=name, shown=test["shown"],
                                             cited=test["cited"], by_option={}))
        effect, interval = test["effect_pp"], test["interval_pp"]
        stat = dict(effect_pp=effect, interval_pp=interval, cmh_p=test["p"], q=test.get("q"),
                    status=test["status"], family_size=test.get("family_size"))
        if "comparable_persons" in test:
            stat["comparable_persons"] = test["comparable_persons"]
        if "method" in test:
            stat.update(method=test["method"], p=test["p"], unavailable=test.get("reason"))
            if "minimum_p" in test:
                stat.update({k:test[k] for k in ("minimum_p", "log_permutation_space", "exchangeable_blocks", "exchangeable_rows")})
            for field in ("conditional_p", "citizen_guard_p", "conditional_minimum_p", "citizen_guard_minimum_p", "citizen_guard_permutations", "validity"):
                if field in test:
                    stat[field] = test[field]
            stat.pop("cmh_p")
        item["by_option"][test["option"]] = stat
        if len(options) == 2:
            item["by_option"][options[1]] = dict(stat, effect_pp=-effect,
                interval_pp=[-interval[1], -interval[0]] if interval else None)
    return list(groups.values())


def card_v1(card, rows, study):
    fits = card["models"]
    dec = card["decision"]
    options = dec["options"]
    selected = card["input_model"] or ("P" if "P" in fits else None)
    input_fit, chain_fit = fits.get(selected), fits.get("C")
    miss = dec["missing"]
    counts = miss["by_arm"]
    sample = dict(answers=dec["answers"], persons=dec["persons"], arm_layout=dec["arm_layout"],
                  arms={x["arm"]:x["completed"] for x in counts if x["arm"] is not None},
                  option_counts=dec["option_counts"], option_set_share=dec["option_set_share"],
                  missing=dict(rate=miss["observed_rate"], by_arm={
                      x["arm"]:x["missing"]/(x["missing"]+x["completed"]) for x in counts if x["arm"] is not None},
                      p=miss["p"], roster_known=miss["roster_known"]),
                  noise_floor_r=card["noise_agreement"],
                  noise_ceiling_brier=1-card["noise_agreement"] if card["noise_agreement"] is not None else None)
    decision = dict(dec, label=dec["title"], option_keys=options, action_space_ids=[dec["action_space_id"]],
                    cohort=dict(cohort_id=dec["cohort_id"], signature_sha256=dec["signature_sha256"],
                                controls=dec["controls"], controls_revision=digest(dec["controls"])))
    decision.pop("worlds", None)  # published once, as card["worlds"]
    models = {k:v["brier_by_size"] if k not in ("0","D") else v["brier_by_size"][:1] for k,v in fits.items()}
    models.update(chosen_size={k:v["chosen_size"] for k,v in fits.items()},
                  lowest_size={k:v["lowest_size"] for k,v in fits.items()})
    flags = list(dec["flags"])
    if chain_fit:
        flags.append("post_choice_possible")
    input_coding = card["coding"].get("inputs", {})
    chain_coding = card["coding"].get("chains", {})
    coding = dict(coder="rd_coder.v1", profile_columns=len(input_coding.get("profile_encoder", [])),
                  dropped_traits=input_coding.get("profile_dropped", {}), focus_list=study.focus_traits,
                  chain_columns=len(chain_coding.get("chain_columns", [])), m_pool=mpool_for(len({r.person for r in rows if r.parsed}) if study.layout == "within_person" else len(chain_fit["predictions"])) if chain_fit else None,
                  parse_rate=card["quality"]["chain_parse_rate"], unmapped_share=card["quality"]["unmapped_share"])
    answers = {r.id:dict(answer_id=r.id, agent_id=r.agent, person_id=r.person, arm=r.arm, choice=r.choice,
                         input_leaf=None, chain_leaf=None, v_input=None, p_choice_input=None) for r in rows}
    if "menu_card_id" in dec:
        for oid, answer in answers.items():
            answer.update(dec["observation_context"][oid])
    for role, model in (("input",input_fit), ("chain",chain_fit)):
        for pred in model["predictions"] if model else []:
            answer = answers[pred["observation_id"]]
            answer[role+"_leaf"] = pred["leaf"]
            answer["v_"+role] = pred["brier"]
            answer["p_choice_"+role] = pred["probabilities"][options.index(pred["choice"])]
    comparison = card["comparison"]
    alignment = None if comparison is None else dict(A=comparison["agreement"], kappa=comparison["kappa"],
        models=["P","C"], p=comparison["p_alignment"], rho=comparison["rho"], J_chosen=comparison["chosen"]["jaccard"],
        J_lowest=comparison["lowest"]["jaccard"], shared_concepts=comparison["chosen"]["shared"],
        unavailable=comparison["alignment_unavailable"], strata=comparison["alignment_strata"])
    tests = {k:{field:v for field,v in test.items() if field!="null_scores"} for k,test in card["tests"].items()}
    tests.update(alignment=alignment, activation=activation_view(card["activation"], options),
                 activation_untested=card["activation"].get("untested",0))
    diagnostics = input_fit["diagnostics"] if input_fit else {}
    curve = {k:[v["mean"] for v in fit["diagnostics"]["learning_curve"]] for k,fit in fits.items()}
    curve["share"] = [.5,.75,1.] if fits else []
    verdict = card["evidence"]["history" if selected=="H" else "profile"]
    reasons = []
    for family, notes in card["reasons"].items():
        if isinstance(notes, dict):
            notes = notes["reason"]
        reasons.append(f"{family}: " + ("; ".join(notes) if isinstance(notes,list) else notes))
    return dict(card, decision=decision, flags=flags, sample=sample, coding=coding, models=models, tests=tests,
                evidence=dict(card["evidence"], input_rule=verdict, reasons=reasons),
                input_rule=rule_view(input_fit,dec), chain_rule=rule_view(chain_fit,dec), answers=list(answers.values()),
                stability=dict(first_split_folds=diagnostics.get("first_split_matches"),
                               size_by_seed=[v["size"] for v in diagnostics.get("seed_results",[])], learning_curve=curve),
                reask=dict(card["reask"],status="completed" if card["reask"]["interventions"] else "not run"))
