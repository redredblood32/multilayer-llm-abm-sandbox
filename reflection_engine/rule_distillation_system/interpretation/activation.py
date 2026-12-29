"""Catalogue-wide activation tests. Eligibility uses only exposure and citation counts."""
from collections import Counter

import numpy as np
from ..inference.permutations import matched_blocks, world_blocks, exchange_space, exchange, can_exchange
from ..progress import iterations
from scipy.stats import chi2

from ..features.chains import concept
from ..features.inputs import mpool_for
from ..handoff.grounding import trait_token


def cmh(rungs, outcomes, strata):
    difference = variance = numerator = denominator = 0.
    tables = []
    for key in sorted(set(strata)):
        member = np.array([s == key for s in strata])
        cited, unused = rungs == "used", rungs == "shown_unused"
        a, b, c, d = (int(np.sum(member & group & outcome)) for group, outcome in
                      [(cited, outcomes), (cited, ~outcomes), (unused, outcomes), (unused, ~outcomes)])
        n = a + b + c + d
        if n < 2:
            continue
        tables.append([*key, a, b, c, d])
        numerator += a * d / n
        denominator += b * c / n
        difference += a - (a+b)*(a+c)/n
        variance += (a+b)*(c+d)*(a+c)*(b+d)/(n*n*(n-1))
    return dict(p=float(chi2.sf(difference**2/variance, 1)) if variance else None,
                odds_ratio=numerator/denominator if denominator else None,
                infinite_odds=bool(numerator and not denominator), strata=tables)


def adjusted_effect(group_indices, used, unused, outcome, weights):
    """Mantel-Haenszel risk difference with weights n_used*n_unused/n in each stratum."""
    numerator = np.zeros(len(weights))
    denominator = np.zeros(len(weights))
    for ix in group_indices:
        w = weights[:, ix]
        u, v = used[ix], unused[ix]
        nu, nv = w @ u, w @ v
        total = nu + nv
        inv = np.divide(1., total, out=np.zeros(len(total)), where=total > 0)
        numerator += ((w @ (u & outcome[ix]))*nv - (w @ (v & outcome[ix]))*nu)*inv
        denominator += nu*nv*inv
    return np.divide(numerator, denominator, out=np.full(len(weights), np.nan), where=denominator > 0)


def analyse(rows, options, bands, layout, bootstrap, rng, *, observe=None, permutation_draws=None):
    expected, observed, support = Counter(), Counter(), Counter()
    exposed = set()
    shown = [set(r.shown.values()) for r in rows]
    used = [set(r.tokens) for r in rows]
    against = [{t for t in tokens if all(r.polarity.get(a) == "against" for a in r.aliases if r.shown[a] == t)}
               for r, tokens in zip(rows, used)]
    for r, visible, cited in zip(rows, shown, used):
        exposed.update(visible)
        support.update(cited)
        observed.update(concept(r.shown[a]) for a in r.aliases)
        for token in r.shown.values():
            expected[concept(token)] += len(r.aliases)/len(r.shown)

    strata = list(zip(bands.tolist(), [r.arm or "" for r in rows]))
    groups = [np.asarray([i for i, s in enumerate(strata) if s == group]) for group in sorted(set(strata))]
    persons, inverse = np.unique([r.person for r in rows], return_inverse=True)
    # Row zero is the point estimate. Remaining rows resample whole persons.
    weights = np.empty((bootstrap + 1, len(rows)))
    weights[0] = 1
    probabilities = np.full(len(persons), 1/len(persons))
    for start in range(0, bootstrap, 64):
        if observe:
            observe("activation bootstrap", start, bootstrap)
        stop = min(start + 64, bootstrap)
        weights[start+1:stop+1] = rng.multinomial(len(persons), probabilities, size=stop-start)[:, inverse]
    blocked = permutation_draws is not None and len(persons) < len(rows)
    blocks = (world_blocks(rows, bands) if layout == "within_person" else matched_blocks(rows, bands)) if blocked else []
    guard = matched_blocks(rows, bands) if blocked and layout == "within_person" else None
    tests, ladders, skipped = [], {}, {}
    tokens = sorted(exposed)
    for index in iterations("activation items", len(tokens), observe):
        tok = tokens[index]
        if (len({r.person for r in rows if tok in r.tokens}) if layout == "within_person" else support[tok]) < mpool_for(len(persons) if layout == "within_person" else len(rows)):
            skipped[tok] = "insufficient distinct citing citizens" if layout == "within_person" else "insufficient citing answers"
            continue
        rungs = []
        for r, visible, cited, opposed in zip(rows, shown, used, against):
            if tok in cited:
                rung = "against" if tok in opposed else "used"
            elif tok in visible:
                rung = "shown_unused"
            elif tok.startswith("V:") and r.profile is not None:
                rung = "has_unshown" if tok in {trait_token(k,v) for k,v in r.profile.items()} else "lacks"
            else:
                rung = "possession_unknown"
            rungs.append(rung)
        levels = np.asarray(rungs)
        ladders[tok] = {s:dict(Counter(r.choice for r,u in zip(rows,rungs) if u==s)) for s in sorted(set(rungs))}
        users, nonusers = levels == "used", levels == "shown_unused"
        comparable_persons = len({r.person for r, eligible in zip(rows, users | nonusers) if eligible})
        if comparable_persons < 10 or not any(users[ix].any() and nonusers[ix].any() for ix in groups):
            skipped[tok] = "insufficient comparable shown users and nonusers"
            continue
        for option in options[:1] if len(options) == 2 else options:
            outcome = np.array([r.choice == option for r in rows])
            result = cmh(levels, outcome, strata)
            estimates = adjusted_effect(groups, users, nonusers, outcome, weights)
            draws = estimates[1:][np.isfinite(estimates[1:])]
            # A constant conditional outcome contributes a conservative p to the prespecified family.
            if blocked:
                result.update(method="conditional_world_stratum_permutation" if layout == "within_person" else "matched_person_permutation", p=None)
                resolution = exchange_space(blocks, outcome)
                result.update(resolution)
                if layout == "within_person":
                    guard_space = exchange_space(guard, outcome)
                    result.update(conditional_minimum_p=result['minimum_p'], citizen_guard_minimum_p=guard_space['minimum_p'],
                                  minimum_p=max(result['minimum_p'], guard_space['minimum_p']),
                                  method="conditional_world_stratum_permutation_with_citizen_guard",
                                  validity="confirmatory p is max of per-world conditional p and dependency-preserving whole-citizen p")
                if result["minimum_p"] > .05 + 1e-12:
                    result["reason"] = "Not testable: too few exchangeable citizens"
                elif can_exchange(blocks, outcome):
                    observed_effect = abs(estimates[0])
                    hits = 0
                    for _ in iterations("activation shuffles", permutation_draws, observe):
                        order = exchange(blocks, len(rows), rng)
                        effect = adjusted_effect(groups, users, nonusers, outcome[order], weights[:1])[0]
                        hits += abs(effect) >= observed_effect - 1e-12
                    result["p"] = float((1 + hits) / (1 + permutation_draws))
                    if guard is not None:
                        guard_hits = 0
                        for _ in iterations("activation citizen guard shuffles", permutation_draws, observe):
                            order = exchange(guard, len(rows), rng)
                            effect = adjusted_effect(groups, users, nonusers, outcome[order], weights[:1])[0]
                            guard_hits += abs(effect) >= observed_effect - 1e-12
                        guard_p = float((1 + guard_hits) / (1 + permutation_draws))
                        result.update(conditional_p=result['p'], citizen_guard_p=guard_p,
                                      p=max(result['p'], guard_p), citizen_guard_permutations=permutation_draws)
                else:
                    result["reason"] = "No exchangeable person blocks with distinct outcomes"
            elif result["p"] is None:
                result.update(p=1., reason="zero conditional outcome variance")
            tests.append(dict(family="activation", token=tok, option=option, **result,
                              shown=int(sum(tok in visible for visible in shown)), cited=int(support[tok]),
                              comparable_persons=comparable_persons,
                              difference=float(estimates[0]), effect_pp=float(100*estimates[0]),
                              interval_pp=np.percentile(100*draws,[2.5,97.5]).tolist() if len(draws) else None))
    return dict(lift={k:dict(observed=observed[k],expected=v,lift=observed[k]/v if v else None)
                      for k,v in expected.items()}, ladders=ladders, tests=tests, untested=len(skipped),
                untested_reasons=skipped, distinct_persons=len(persons)==len(rows), layout=layout)
