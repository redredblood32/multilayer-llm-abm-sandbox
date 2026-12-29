"""Serializable if/then leaves and a predictor consuming raw input values."""


def export_function(run_id, card, model):
    fit = card["models"][model]
    leaves = [dict(leaf, **{"if":leaf["conditions"]}) for leaf in fit["rule"]]
    arms = sorted({value for leaf in leaves for field, op, value in leaf["if"] if field == "arm"})
    inputs = ([dict(name="arm", values=arms)] if arms else []) + list(fit["encoder"].values())
    cid = card["decision"]["cohort_id"]
    function = dict(schema="reflection_decision_function.v1", source=dict(run_id=run_id, card=cid,
        cohort_id=cid, model=model, evidence="credited"), inputs=inputs,
        valid_range="Recorded arm and encoded input domains; other values are extrapolations.",
        options=card["decision"]["options"], leaves=leaves, encoder=fit["encoder"])
    if "world" in card["decision"]:
        function["source"].update(world=card["decision"]["world"], source_menu_card_id=card["decision"]["source_menu_card_id"],
                                  analysis_scope="world.v1")
    return function


def predict_decision_function(function, profile, *, arm=None, history=None):
    if function["source"].get("world") is not None and arm != function["source"]["world"]:
        raise ValueError("Decision function requires its recorded world")
    from ..features.inputs import encode_value
    inputs = {"profile": profile, "history": history or {}}
    encoded = {}
    for name, spec in function["encoder"].items():
        encoded[name] = encode_value(inputs[spec["namespace"]].get(spec["source"],spec.get("default")), spec, strict=True)
    for leaf in function["leaves"]:
        match = True
        for field, op, threshold in (leaf["if"] if "if" in leaf else leaf["conditions"]):
            if op == "=":
                match = match and arm == threshold
            else:
                value = encoded[field]
                match = match and (value <= threshold if op == "<=" else value > threshold)
        if match:
            return dict(zip(function["options"], leaf["p"]))
    raise ValueError("Input outside the supported decision function")
