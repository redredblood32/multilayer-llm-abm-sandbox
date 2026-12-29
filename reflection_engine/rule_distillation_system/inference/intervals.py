"""Person-block bootstrap of the gain on paired held-out observations."""
import numpy as np
from ..progress import iterations
from ..models.validation import folds_for, tmin

def boot_fixed(dv, person, rng, reps=2000, observe=None):
    """Fixed-score person bootstrap of a mean per-answer score difference (no refitting)."""
    u, inv = np.unique(person, return_inverse=True)
    S = np.bincount(inv, weights=dv); N = np.bincount(inv)
    means = np.empty(reps)
    for start in range(0, reps, 64):
        if observe:
            observe("fixed-score bootstrap", start, reps)
        stop = min(start + 64, reps)
        pick = rng.integers(0, len(u), (stop - start, len(u)))
        means[start:stop] = S[pick].sum(1) / N[pick].sum(1)
    return np.percentile(means, [2.5, 97.5])

def gains(base, model, y, k, arm, person, settings, rng, *, observe=None):
    delta = base.score-model.score
    intervals = [boot_fixed(delta, person, rng, settings.bootstrap, observe) for _ in range(settings.stability_seeds)]
    reps = settings.bootstrap
    ci = intervals[0]
    if np.ptp(intervals, axis=0).max() >= .01:
        reps = settings.topup_bootstrap
        ci = boot_fixed(delta, person, rng, reps, observe)
    groups = [np.flatnonzero(person == p) for p in np.unique(person)]
    def refit_distribution(count):
        values = []
        for _ in iterations("refit bootstrap", count, observe):
            selected = rng.integers(len(groups), size=len(groups))
            if len(set(selected)) < 2:
                continue
            ix = np.concatenate([groups[i] for i in selected])
            fold = folds_for(person[ix], rng)
            scores = [tmin(a.block.matrix[ix], y[ix], k, arm[ix], a.block.forced, fold, None if a.block.persons is None else a.block.persons[ix])
                      for a in (base,model)]
            values.append(scores[0]-scores[1])
        return values

    refit_reps = settings.refit_bootstrap
    draws = refit_distribution(refit_reps)
    refit_interval = np.percentile(draws, [2.5, 97.5]).tolist() if draws else None
    return dict(gain=float(delta.mean()), interval=ci.tolist(), interval_method="fixed_score",
                bootstrap_reps=reps, seed_intervals=np.asarray(intervals).tolist(),
                refit_interval=refit_interval, refit_reps=refit_reps,
                refit_valid=len(draws))
