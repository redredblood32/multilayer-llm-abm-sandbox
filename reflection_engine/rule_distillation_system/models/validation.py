"""Held-out person-block predictions and clustered size selection."""
import math
import numpy as np
from .tree import fit, KMAX

def heldout(B, y, K, arm, use_arms, fold, persons=None):
    """Held-out multi-class Brier per answer and size (KMAX+1 x n) and held-out probabilities
    (KMAX+1 x n x K), with add-one smoothing (n_c + 1) / (n + K)."""
    n = len(y); Y = np.eye(K)[y]
    P = np.zeros((KMAX + 1, n, K))
    for f in np.unique(fold):
        train = fold != f; test = ~train
        P[:, test] = (Y[train].sum(0) + 1) / (train.sum() + K)  # fallback for an unseen arm
        for k, leaves in enumerate(fit(B, Y, arm, train, use_arms, persons)):
            for m, _ in leaves:
                tm = m & train; te = m & test
                if te.any():
                    P[k, te] = (Y[tm].sum(0) + 1) / (tm.sum() + K)
    V = ((P - Y[None]) ** 2).sum(-1)
    return V, P


def tmin(B, y, K, arm, use_arms, fold, persons=None):
    """Permutation statistic: the lowest held-out mean Brier over sizes 0..KMAX."""
    return heldout(B, y, K, arm, use_arms, fold, persons)[0].mean(1).min()


def one_se(V, person=None):
    """Mean held-out Brier per size, the one-SE size and the lowest-score size. SE clustered by person."""
    means = V.mean(1); n = V.shape[1]
    inv = np.arange(n) if person is None else np.unique(person, return_inverse=True)[1]
    G = inv.max() + 1
    ses = np.array([math.sqrt(G / (G - 1) * (np.bincount(inv, weights=v - v.mean(), minlength=G) ** 2).sum()) / n
                    for v in V])
    kb = int(np.argmin(means))
    ks = min(k for k in range(len(means)) if means[k] <= means[kb] + ses[kb] + 1e-12)
    return means, ks, kb


def folds_for(person, rng):
    """Folds by person: K = G if G <= 20 else 10."""
    u, inv = np.unique(person, return_inverse=True)
    G = len(u); K = G if G <= 20 else 10
    return rng.permutation(np.arange(G) % K)[inv]

def describe_leaves(leaves, candidates, y, n_options):
    result = []
    for mask, path in leaves:
        conditions, concepts = [], []
        for idx, op in path:
            if idx == "arm":
                conditions.append(["arm", "=", str(op)])
                concepts.append("arm")
            else:
                spec, threshold = candidates[idx]
                conditions.append([spec["name"], op, threshold])
                concepts.append(spec["concept"])
        counts = np.bincount(y[mask], minlength=n_options)
        result.append(dict(conditions=conditions, concepts=concepts, n=int(mask.sum()),
                           counts=counts.tolist(), p=((counts+1)/(len(counts)+mask.sum())).tolist()))
    return result


class Assessment:
    def __init__(self, block, y, k, arm, person, fold):
        self.fold = fold
        self.block = block
        self.v, self.prob = heldout(block.matrix, y, k, arm, block.forced, fold, block.persons)
        self.means, self.chosen, self.best = one_se(self.v, person)
        trees = fit(block.matrix, np.eye(k)[y], arm, np.ones(len(y),bool), block.forced, block.persons)
        self.first = first_split(trees)
        self.rules = [describe_leaves(leaves, block.candidates, y, k) for leaves in trees]
        self.leaf = np.empty(len(y), int)
        for j,(mask, _) in enumerate(trees[self.chosen]):
            self.leaf[mask] = j
        self.score = self.v[self.chosen]
        self.forecast = self.prob[self.chosen]
        # Use only training frequencies to break a held-out probability tie.
        self.predicted = np.empty(len(y), int)
        for f in np.unique(fold):
            freq = np.bincount(y[fold != f], minlength=k)
            tied = self.forecast[fold == f] == self.forecast[fold == f].max(1, keepdims=True)
            self.predicted[fold == f] = np.where(tied, freq, -1).argmax(1)


def first_split(trees):
    for _, conditions in trees[1]:
        if conditions and conditions[-1][0] != "arm":
            return tuple(tuple(c) for c in conditions[:-1]), conditions[-1][0]
    return None
