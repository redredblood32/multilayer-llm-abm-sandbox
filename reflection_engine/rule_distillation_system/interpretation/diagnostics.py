"""Diagnostics use held-out probabilities and sample whole persons."""
import numpy as np
from ..progress import iterations
from ..models.validation import folds_for, heldout, one_se, first_split
from ..models.tree import fit
from ..inference.permutations import profile_blocks


def diagnostics(model,y,k,arm,person,fold,rows,settings,rng, *, observe=None):
    b = model.block
    def score(ix, folds):
        v,_ = heldout(b.matrix[ix],y[ix],k,arm[ix],b.forced,folds, None if b.persons is None else b.persons[ix])
        means, size, _ = one_se(v,person[ix])
        return dict(brier=float(means[size]), size=size)
    ix = np.arange(len(y))
    seeds = [dict(brier=float(model.score.mean()),size=model.chosen)]
    for _ in iterations("stability fits", settings.stability_seeds-1, observe):
        seeds.append(score(ix,folds_for(person,rng)))
    matches = 0
    for f in np.unique(fold):
        tree = fit(b.matrix,np.eye(k)[y],arm,fold!=f,b.forced,b.persons)
        matches += first_split(tree) == model.first
    calibration = []
    for j,prob in enumerate(model.forecast.T):
        truth = y == j
        groups = np.unique(prob, return_inverse=True)[1]
        if groups.max() >= 10:
            groups = np.searchsorted(np.unique(np.quantile(prob,np.arange(.1,1,.1))),prob,side="left")
        rel = res = 0.
        for g in set(groups):
            m = groups==g
            rel += m.mean()*(prob[m].mean()-truth[m].mean())**2
            res += m.mean()*(truth[m].mean()-truth.mean())**2
        calibration.append(dict(reliability=float(rel),resolution=float(res),
                                uncertainty=float(truth.mean()*(1-truth.mean()))))
    people = np.unique(person)
    curve = []
    # Stratify whole persons by their observed arm pattern (including copies).
    strata = [np.array([person[indices[0]] for indices in group])
              for group in profile_blocks(person,arm)]
    for share in (.5,.75):
        n = max(2,round(share*len(people)))
        quotas = np.array([len(group)*n/len(people) for group in strata])
        sizes = np.floor(quotas).astype(int)
        for j in np.argsort(-(quotas-sizes),kind="stable")[:n-sizes.sum()]:
            sizes[j] += 1
        values = []
        for _ in iterations("learning curve", settings.learning_draws, observe):
            chosen = np.concatenate([rng.choice(group,size,replace=False) for group,size in zip(strata,sizes)])
            subset = np.flatnonzero(np.isin(person,chosen))
            values.append(score(subset,folds_for(person[subset],rng))["brier"])
        curve.append(dict(fraction=share,persons=n,mean=float(np.mean(values)),
                          quantiles_10_90=np.percentile(values,[10,90]).tolist()))
    curve.append(dict(fraction=1.,persons=len(people),mean=float(model.score.mean()),quantiles_10_90=None))
    return dict(folds=len(set(fold)), first_split_matches=int(matches), seed_results=seeds,
                stable=bool(model.chosen==0 or matches/len(set(fold))>=.8),
                learning_curve=curve,calibration=calibration,
                large_errors=[r.id for r,v in zip(rows,model.score) if v>1])
