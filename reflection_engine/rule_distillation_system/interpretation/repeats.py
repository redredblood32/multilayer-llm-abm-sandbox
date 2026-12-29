"""Score independent repeats supplied with an original observation and protocol provenance."""
from collections import defaultdict
from collections.abc import Mapping
from scipy.stats import binomtest


def evaluate(decision, records, response_registry=None):
    original = {r.id:r for r in decision.rows}
    noise, interventions = [], defaultdict(list)
    seen = set()
    registry = {} if response_registry is None else response_registry
    targets, audit = {}, []
    for item in records:
        row = original.get(item["observation_id"])
        if row is None or item["person_id"] != row.person:
            raise ValueError("Repeat does not match an observed person and decision")
        if item["kind"] == "unchanged" and item.get("intervention") is not None:
            raise ValueError("An unchanged repeat cannot declare an intervention")
        key = item["kind"], item.get("intervention"), row.person
        if key in seen: raise ValueError("Repeated person in one paired experiment")
        seen.add(key)
        after = item["choice"]
        protocol = item.get("provenance")
        if not isinstance(protocol, Mapping) or protocol.get("mode") not in {"fresh_request", "pre_message_duplicate"}:
            raise ValueError("Repeat requires independently generated response provenance")
        if protocol.get("mode") == "pre_message_duplicate" and (
            item["kind"] != "unchanged" or protocol.get("before_messaging") is not True):
            raise ValueError("Duplicate-profile calibration requires a pre-message decision")
        fields = ["original_response_id", "repeat_response_id"]
        if item["kind"] == "intervention":
            fields.append("filler_response_id")
        ids = [protocol.get(k) for k in fields]
        if (any(not isinstance(x,str) or not x.strip() for x in ids) or len(set(ids)) != len(ids)
                or any(x in registry for x in ids[1:])):
            raise ValueError("Repeat and control must identify distinct, independent observations")
        original_key = ("original", row.id)
        if registry.setdefault(ids[0], original_key) != original_key:
            raise ValueError("Original response identity is already bound to a different observation")
        reverse_key = ("observation", row.id)
        if registry.setdefault(reverse_key, ids[0]) != ids[0]:
            raise ValueError("Original observation already has another response identity")
        registry.update({x: ("repeat",row.id) for x in ids[1:]})
        audit.append(dict(observation_id=row.id,person_id=row.person,kind=item["kind"],provenance=dict(protocol)))
        if after not in decision.meta["options"]:
            raise ValueError("Repeat requires a valid choice and independent observation provenance")
        if item["kind"] == "unchanged":
            noise.append(row.choice == after)
        elif item["kind"] == "intervention":
            target = item["target"]
            control = item["filler_choice"]
            if targets.setdefault(item["intervention"],target) != target:
                raise ValueError("Paired intervention requires a single prespecified target")
            if target not in decision.meta["options"] or control not in decision.meta["options"]:
                raise ValueError("Invalid intervention target or filler control")
            if type(item["cited_with_input"]) is not bool or not item["intervention"]:
                raise ValueError("Intervention requires a named change and observed citation flag")
            interventions[item["intervention"],target].append((row,after,control,item["cited_with_input"]))
        else:
            raise ValueError("Unknown repeat protocol")
    result = []
    for (change,target), pairs in interventions.items():
        def contrast(before):
            b = sum(old != target and new == target for old,new in before)
            c = sum(old == target and new != target for old,new in before)
            return dict(into=b,out_of=c,p=float(binomtest(b,b+c).pvalue) if b+c else 1.)
        switches = [cited for row,new,control,cited in pairs if row.choice != new]
        result.append(dict(intervention=change,target=target,n=len(pairs),
            paired=contrast([(r.choice,new) for r,new,_,_ in pairs]),
            filler_comparison=contrast([(r.choice,filler) for r,_,filler,_ in pairs]),
            removal_vs_filler=contrast([(filler,new) for _,new,filler,_ in pairs]),
            switch_rate=len(switches)/len(pairs),
            filler_switch_rate=sum(r.choice!=f for r,_,f,_ in pairs)/len(pairs),
            verbalisation=sum(switches)/len(switches) if switches else None))
    return dict(n=len(noise),audit=audit, agreement=sum(noise)/len(noise) if noise else None, interventions=result)
