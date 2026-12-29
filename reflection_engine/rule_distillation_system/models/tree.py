"""Nested best-first multiclass tree, adapted from the validated rd_core reference."""
import numpy as np

KMAX, MIN_LEAF = 3, 3

def candidates(X, mpool=None):
    out = []
    for j in range(X.shape[1]):
        for t in np.unique(X[:, j])[:-1]:
            if mpool is None or mpool <= (X[:, j] <= t).sum() <= len(X) - mpool:
                out.append((j, float(t)))
    return out


def prep(X, mpool=None):
    """Precompute the split matrix B (rows x candidate splits). Permuting rows of X = permuting rows of B."""
    cands = candidates(X, mpool) if X.shape[1] else []
    if not cands:
        return np.zeros((len(X), 0), bool), []
    J = np.array([c[0] for c in cands]); T = np.array([c[1] for c in cands])
    return X[:, J] <= T, cands


def _gini(counts, n):
    p = np.divide(counts, n[:, None], out=np.zeros(counts.shape), where=n[:, None] > 0)
    return 1 - (p ** 2).sum(1)


def _best_split(B, Y, m, train, ntr, persons=None):
    tm = m & train
    nl = int(tm.sum())
    if nl < 2 * MIN_LEAF or B.shape[1] == 0:
        return None
    LM = B[tm].astype(np.float64); Yl = Y[tm]
    with np.errstate(all="ignore"):  # macOS Accelerate raises spurious FP flags on 0/1 matmuls
        cL = LM.T @ Yl
    tot = Yl.sum(0); cR = tot - cL
    nL = LM.sum(0); nR = nl - nL
    g0 = 1 - ((tot / nl) ** 2).sum()
    d = nl / ntr * (g0 - nL / nl * _gini(cL, nL) - nR / nl * _gini(cR, nR))
    if persons is not None:
        members = persons[tm]
        unique, inverse = np.unique(members, return_inverse=True)
        if len(unique) == nl:
            left_units, right_units = nL, nR
        else:
            order = np.argsort(inverse, kind="stable")
            starts = np.flatnonzero(np.r_[True, np.diff(inverse[order]) != 0])
            split = B[tm][order]
            left_units = np.logical_or.reduceat(split, starts, axis=0).sum(0)
            right_units = np.logical_or.reduceat(~split, starts, axis=0).sum(0)
    else:
        left_units, right_units = nL, nR
    ok = (left_units >= MIN_LEAF) & (right_units >= MIN_LEAF) & (d > 1e-12)
    if not ok.any():
        return None
    d = np.where(ok, d, -np.inf)
    i = int(np.argmax(d >= d.max() - 1e-12))  # first candidate in fixed column order among the best
    return (float(d[i]), i)


def fit(B, Y, arm, train, use_arms, persons=None):
    """Nested best-first tree on training rows. Returns, for sizes 0..KMAX, a list of
    (leaf mask over all rows, conditions); a condition is (candidate index, '<=' or '>')."""
    n = len(Y); ntr = int(train.sum())
    if use_arms:
        leaves = [(arm == v, [("arm", v)]) for v in np.unique(arm[train])]
    else:
        leaves = [(np.ones(n, bool), [])]
    cache = [_best_split(B, Y, m, train, ntr, persons) for m, _ in leaves]
    out = [list(leaves)]
    for _ in range(KMAX):
        best = None
        for li, b in enumerate(cache):
            if b is not None and (best is None or b[0] > best[0][0] + 1e-12):
                best = (b, li)
        if best is not None:
            (d, i), li = best
            m, c = leaves[li]
            new = [(m & B[:, i], c + [(i, "<=")]), (m & ~B[:, i], c + [(i, ">")])]
            leaves = leaves[:li] + new + leaves[li + 1:]
            cache = cache[:li] + [_best_split(B, Y, nm, train, ntr, persons) for nm, _ in new] + cache[li + 1:]
        out.append(list(leaves))
    return out

def leaf_ids(B, y, K, arm, use_arms, size):
    """Leaf membership of the full-data tree at a given size (used as strata in Step 5e)."""
    leaves = fit(B, np.eye(K)[y], arm, np.ones(len(y), bool), use_arms)[size]
    s = np.zeros(len(y), int)
    for i, (m, _) in enumerate(leaves):
        s[m] = i
    return s, leaves
