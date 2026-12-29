"""JSON-ready rule and observation reporting."""
def model_record(model, rows, fold, baseline, noise, diagnostics, options):
    leaves = model.rules[model.chosen]
    features = {f for leaf in leaves for f,_,_ in leaf["conditions"]}
    encoder = {m["name"]:m for m,_ in model.block.candidates if m["name"] in features and "namespace" in m}
    ref = float(baseline.score.mean())
    brier = float(model.score.mean())
    floor = 1-noise if noise is not None else None
    return dict(brier_by_size=model.means.tolist(), chosen_size=model.chosen, lowest_size=model.best,
                rule=leaves, lowest_rule=model.rules[model.best], encoder=encoder,
                accuracy=sum(r.choice==options[k] for r,k in zip(rows,model.predicted))/len(rows),
                skill=1-brier/ref if ref else None, brier=brier, noise_floor_brier=floor,
                captured=(ref-brier)/(ref-floor) if floor is not None and ref>floor else None,
                diagnostics=diagnostics,
                predictions=[dict(observation_id=r.id, person=r.person, agent=r.agent, arm=r.arm,
                    choice=r.choice, fold=int(f), probabilities=p.tolist(), brier=float(v), leaf=int(l))
                    for r,f,p,v,l in zip(rows,fold,model.forecast,model.score,model.leaf)])

def policy_hypothesis(card, rows):
    """Find an observed one-input contrast supported by the exported rule's leaves."""
    model = card["input_model"]
    if model is None:
        return dict(status="unavailable", reason="no credited input rule")
    fitted = card["models"][model]
    by_id = {r.id:r for r in rows}
    # Group by observed values of the variables actually used by the rule.
    records = {}
    for pred in fitted["predictions"]:
        row = by_id[pred["observation_id"]]
        values = {}
        if any(op=="=" and f=="arm" for leaf in fitted["rule"] for f,op,_ in leaf["conditions"]):
            values["arm"] = row.arm
        for spec in fitted["encoder"].values():
            source = row.profile if spec["namespace"]=="profile" else row.history
            values[spec["namespace"]+"."+spec["source"]] = source.get(spec["source"],spec.get("default"))
        records.setdefault(tuple((k,str(v)) for k,v in sorted(values.items())), (values,pred))
    best = None
    for old,a in records.values():
        for new,b in records.values():
            changed = [key for key in old if old[key]!=new[key]]
            if len(changed)!=1 or a["leaf"]==b["leaf"]:
                continue
            left,right = fitted["rule"][a["leaf"]],fitted["rule"][b["leaf"]]
            for j,(low,high) in enumerate(zip(left["p"],right["p"])):
                if high<=low or (best is not None and high-low<=best[0]):
                    continue
                best = high-low, changed[0], old, new, j, b
    if best is None:
        return dict(status="unavailable",reason="no observed contrast differing in one rule input")
    gain,key,old,new,j,b = best
    option = card["decision"]["options"][j]
    chain = card["models"].get("C")
    argument = None
    if chain and card["evidence"]["chain_beyond_length"]=="credited":
        case = next((v for v in chain["predictions"] if v["observation_id"]==b["observation_id"]),None)
        if case:
            leaf = chain["rule"][case["leaf"]]
            if leaf["p"][j] == max(leaf["p"]):
                argument = leaf["conditions"]
    return dict(status="hypothesis",group={k:v for k,v in old.items() if k!=key},
                change=dict(field=key,before=old[key],after=new[key]),target=option,
                predicted_probability_gain=gain,argument_conditions=argument,
                within_observed_domain=True,interpretation="within-run predictive contrast")

