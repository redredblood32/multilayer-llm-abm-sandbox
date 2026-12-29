"""Agreement on held-out answers and cross-tabulation of the displayed rule leaves."""
from collections import Counter
import numpy as np
from ..progress import iterations
from ..inference.permutations import permutation_groups, shuffle_groups, matched_blocks, exchange, can_exchange


def compare(p, c, y, rows, mapping, draws, rng, *, observe=None):
    groups = ("unexplained", "argued_deviation", "atypical_reasons", "conventional")
    a, b = p.predicted, c.predicted
    agreement = float(np.mean(a == b))
    expected = sum(np.mean(a == k)*np.mean(b == k) for k in range(p.forecast.shape[1]))
    counts = Counter()
    deviations, table = [], {}
    for i, row in enumerate(rows):
        name = groups[2*int(a[i] == y[i]) + int(b[i] == y[i])]
        counts[name] += 1
        if name == "argued_deviation":
            deviations.append(row.id)
        key = (int(p.leaf[i]), int(c.leaf[i]))
        table.setdefault(key, Counter())[row.choice] += 1
    palign = None
    if not np.array_equal(p.fold, c.fold):
        raise ValueError("Alignment requires the same held-out folds")
    labels = np.unique(np.column_stack((y, p.fold)), axis=0, return_inverse=True)[1].ravel()
    strata = permutation_groups(labels)
    blocked = bool(rows[0].context)
    blocks = matched_blocks(rows, labels) if blocked else []
    reason = None
    if min(p.chosen, c.chosen) == 0:
        reason = "one or both rules have no fitted condition"
    elif blocked and not any(can_exchange([group], a) and can_exchange([group], b) for group in blocks):
        reason = "No exchangeable person blocks within outcome, fold and decision context"
    elif not any(len(set(a[ix])) > 1 and len(set(b[ix])) > 1 for ix in strata):
        reason = "no outcome-by-fold stratum can change agreement"
    else:
        hits = sum(np.mean(a == b[exchange(blocks, len(y), rng) if blocked else shuffle_groups(strata, len(y), rng)]) >= agreement for _ in iterations("alignment shuffles", draws, observe))
        palign = float((1 + hits) / (1 + draws))
    def overlap(i,j):
        def concepts(model,size):
            return {mapping.get(v,v) for leaf in model.rules[size] for v in leaf["concepts"]}
        left,right = concepts(p,i),concepts(c,j)
        return dict(jaccard=len(left & right)/len(left | right) if left | right else None,
                    shared=sorted(left & right), chain_only=sorted(right-left))
    def correlation(prob1,prob2):
        values = [np.corrcoef(x,z)[0,1] for x,z in zip(prob1.T,prob2.T) if np.ptp(x)>0 and np.ptp(z)>0]
        return float(np.mean(values)) if values else None
    chosen = overlap(p.chosen,c.chosen)
    split = any(len({j for i,j in table if i == leaf})>1 and
                len({tuple(v.get(r,0)/sum(v.values()) for r in sorted({x.choice for x in rows}))
                     for (i,j),v in table.items() if i==leaf})>1 for leaf in set(p.leaf))
    pattern = "zoom_in" if split else "echo"
    if any(t.startswith(("M:", "L:","SURR:")) or t=="length" for t in chosen["chain_only"]):
        pattern = "new_source"
    if c.chosen == 0: pattern = "no_chain_split"
    return dict(agreement=agreement, kappa=(agreement-expected)/(1-expected) if expected < 1 else None,
                p_alignment=palign, alignment_unavailable=reason, alignment_strata="matched_person_schedules_by_outcome_and_fold" if blocked else "outcome_by_fold", rho=correlation(p.forecast,c.forecast), chosen=chosen,
                lowest=overlap(p.best,c.best), rho_lowest=correlation(p.prob[p.best],c.prob[c.best]),
                groups={k:counts[k] for k in groups}, argued_deviations=deviations, pattern=pattern,
                cross_table=[dict(input_leaf=i,chain_leaf=j,counts=dict(v)) for (i,j),v in table.items()])
