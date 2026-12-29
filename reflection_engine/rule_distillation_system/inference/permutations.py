"""Conditional randomization of the specific association under test."""
from collections import defaultdict
import math
import numpy as np
from ..progress import iterations
from ..models.validation import tmin

def make_bands(lengths, bmin):
    vals = sorted(set(lengths)); bands = []; cur = []
    for v in vals:
        cur.append(v)
        if np.isin(lengths, cur).sum() >= bmin:
            bands.append(cur); cur = []
    if cur:
        if bands:
            bands[-1] += cur
        else:
            bands.append(cur)
    return np.array([next(k for k, b in enumerate(bands) if l in b) for l in lengths])


def null_histogram(null, bins=30):
    """Histogram of null scores. Scores that differ only by floating-point noise get one bin, because
    numpy refuses 30 bins over a range below its resolution."""
    values = np.asarray(null, dtype=float)
    return np.histogram(values, bins=bins if np.ptp(values) > 1e-9 else 1)


def perm_p(obs, null):
    return (1 + sum(t <= obs + 1e-12 for t in null)) / (len(null) + 1)


def permutation_groups(labels):
    return [np.flatnonzero(labels == label) for label in np.unique(labels)]


def shuffle_groups(groups, n, rng):
    order = np.arange(n)
    for indices in groups:
        order[indices] = rng.permutation(indices)
    return order


def profile_blocks(person, arm):
    groups = defaultdict(list)
    for p in np.unique(person):
        rows = np.flatnonzero(person == p)
        rows = rows[np.argsort(arm[rows], kind="stable")]
        groups[tuple(arm[rows])].append(rows)
    return list(groups.values())


def matched_blocks(rows, strata=None, *, design=False, within=False):
    """Align complete person blocks by copy schedule, decision, task and conditioning strata.

    Within-person assignment contrasts exchange entire matched arm trajectories of the
    same person. For other contrasts the exchangeable unit is the whole person.
    """
    people = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        context = (*row.context, "" if design else row.arm or "", strata[i] if strata is not None else "")
        people[row.person][row.agent].append((context, i))
    groups = defaultdict(list)
    for person, copies in people.items():
        timelines = []
        for trajectory in copies.values():
            trajectory.sort()
            schedule, indices = zip(*trajectory)
            if within:
                groups[(person, schedule)].append(list(indices))
            else:
                timelines.append((schedule, indices))
        if not within:
            timelines.sort()
            signature = tuple(schedule for schedule, _ in timelines)
            groups[signature].append([i for _, indices in timelines for i in indices])
    return [np.asarray(group) for group in groups.values() if len(group) > 1]


def world_blocks(rows, strata=None):
    """Exchange rows of different citizens inside the same context, world and stratum.

    This conditional per-world approximation breaks cross-world reason dependence;
    it is not an exact whole-citizen randomisation test.
    """
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        value = strata[i] if strata is not None else ""
        groups[(*row.context, row.arm or "", value)].append([i])
    return [np.asarray(group) for group in groups.values() if len(group) > 1]


def exchange_space(groups, values):
    """Distinct conditional arrangements, accounting for tied exchanged values.

    1/M is the exact-support floor; Monte Carlo resolution is separately 1/(B+1).
    """
    log_m = 0.
    for group in groups:
        counts = defaultdict(int)
        for ix in group:
            item = np.asarray(values[ix])
            counts[(item.shape, item.dtype.str, item.tobytes())] += 1
        log_m += math.lgamma(len(group) + 1) - sum(math.lgamma(n + 1) for n in counts.values())
    floor = math.exp(-log_m)
    return dict(minimum_p=floor, log_permutation_space=log_m,
                exchangeable_blocks=len(groups), exchangeable_rows=sum(g.size for g in groups))


def can_exchange(groups, values):
    return any(any(not np.array_equal(values[ix], values[group[0]]) for ix in group[1:]) for group in groups)


def exchange(groups, n, rng):
    order = np.arange(n)
    for group in groups:
        order[group.ravel()] = group[rng.permutation(len(group))].ravel()
    return order


def test(family, model, y, k, arm, person, folds, settings, rng, *, layout, base=None, strata=None, observe=None, rows=None):
    matrix = model.block.matrix
    if family == "profile":
        blocks = profile_blocks(person, arm)
    if family == "design" and layout == "between_person":
        people, first, inverse = np.unique(person, return_index=True, return_inverse=True)
        if not np.all(arm[first][inverse] == arm):
            raise ValueError("Between-person design has conflicting assignments")
    labels = person if family == "design" and layout == "within_person" else strata
    groups = permutation_groups(labels) if labels is not None else []

    matched = None
    resolution = {}
    guard = None
    conditional = rows is not None and layout == "within_person" and family in {"chain_beyond_length", "chain_beyond_inputs"}
    if rows is not None:
        design = family == "design"
        matched = world_blocks(rows, strata) if conditional else matched_blocks(rows, strata, design=design, within=design and layout == "within_person")
        if design:
            varied = arm
        elif family == "chain_beyond_length":
            varied = matrix if conditional else y
        elif family == "profile":
            varied = matrix
        else:
            varied = matrix[:, base.block.matrix.shape[1]:]
        if conditional:
            resolution = exchange_space(matched, varied)
            guard = matched_blocks(rows, strata)
            guard_space = exchange_space(guard, varied)
            resolution.update(conditional_minimum_p=resolution['minimum_p'], citizen_guard_minimum_p=guard_space['minimum_p'],
                              minimum_p=max(resolution['minimum_p'], guard_space['minimum_p']),
                              citizen_guard_blocks=guard_space['exchangeable_blocks'],
                              method="conditional_world_stratum_permutation_with_citizen_guard",
                              validity="confirmatory p is max of per-world conditional p and dependency-preserving whole-citizen p")
            if resolution["minimum_p"] > .05 + 1e-12:
                return dict(unavailable="Not testable: too few exchangeable citizens", **resolution)
        if not can_exchange(matched, varied):
            return dict(unavailable="No exchangeable blocks with distinct values in the matched person schedules", **resolution)

    def draw(exchange_blocks=None):
        x, outcome, assignment = matrix, y, arm
        if matched is not None:
            order = exchange(matched if exchange_blocks is None else exchange_blocks, len(y), rng)
            if family == "design":
                assignment = arm[order]
            elif family == "chain_beyond_length":
                if conditional:
                    x = matrix[order]
                else:
                    outcome = y[order]
            elif family == "profile":
                x = matrix[order]
            else:
                keep = base.block.matrix.shape[1]
                x = np.column_stack([matrix[:, :keep], matrix[order, keep:]])
        elif family == "design":
            if layout == "between_person":
                assignment = rng.permutation(arm[first])[inverse]
            else:
                assignment = arm[shuffle_groups(groups, len(y), rng)]
        elif family == "profile":
            order = np.arange(len(y))
            for group in blocks:
                for dest, src in zip(group, rng.permutation(len(group))):
                    order[dest] = group[src]
            x = matrix[order]
        elif family == "chain_beyond_length":
            outcome = y[shuffle_groups(groups, len(y), rng)]
        else:
            keep = base.block.matrix.shape[1]
            order = shuffle_groups(groups, len(y), rng)
            x = np.column_stack([matrix[:, :keep], matrix[order, keep:]])
        return float(tmin(x, outcome, k, assignment, model.block.forced, folds, model.block.persons))
    observed = float(model.means.min())
    null = [draw() for _ in iterations(family + " shuffles", settings.permutations, observe)]
    primary_p = perm_p(observed, null)
    guarded = [draw(guard) for _ in iterations(family + " citizen guard shuffles", settings.permutations, observe)] if guard is not None else None
    guard_p = perm_p(observed, guarded) if guarded is not None else None
    near = lambda value, n: abs(value-.05) < 2 * math.sqrt(value*(1-value)/n)
    if near(primary_p, len(null)) or (guard_p is not None and near(guard_p, len(guarded))):
        null.extend(draw() for _ in iterations(family + " shuffles", settings.topup_permutations, observe, start=len(null)))
        primary_p = perm_p(observed, null)
        if guarded is not None:
            guarded.extend(draw(guard) for _ in iterations(family + " citizen guard shuffles", settings.topup_permutations, observe, start=len(guarded)))
            guard_p = perm_p(observed, guarded)
    p = max(primary_p, guard_p) if guard_p is not None else primary_p
    if guard_p is not None:
        gc, ge = null_histogram(guarded)
        resolution.update(conditional_p=primary_p, citizen_guard_p=guard_p, citizen_guard_permutations=len(guarded),
                          citizen_guard_null_hist=dict(edges=ge.tolist(), counts=gc.tolist()))
    counts, edges = null_histogram(null)
    return dict(family=family, p=p, observed=observed, permutations=len(null),
                mc_se=math.sqrt(p*(1-p)/len(null)), null_scores=null,
                null_hist=dict(edges=edges.tolist(), counts=counts.tolist()),
                monte_carlo_minimum_p=1/(len(null)+1), **resolution)
