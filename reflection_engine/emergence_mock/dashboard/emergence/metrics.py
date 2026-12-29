import numpy as np
from .identity import typed_identity_token, agent_token, sorted_agents


def entropy(counts):
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=-1, keepdims=True)
    p = counts / np.maximum(total, 1)
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=-1)


def feeling_split(counts):
    """Rows are agents, columns are directions."""
    counts = np.asarray(counts)
    whole = entropy(counts.sum(axis=0))
    if not whole:
        return None
    within = float(np.average(entropy(counts), weights=counts.sum(axis=1)) / whole)
    return 1-within, within


def spread(counts, k):
    counts = np.asarray(counts)
    if not counts.sum():
        return None
    return float(entropy(counts)/np.log2(k)) if k > 1 else 0.0


def agent_band(rows, agents, x_mode, y_mode):
    agents = sorted_agents(agents)
    if not agents:
        return None
    indices = {typed_identity_token(name):i for i,name in enumerate(agents)}
    ns = np.zeros(len(agents), dtype=int)
    xs = ns.copy()
    origins = {"peer", "self"} if x_mode == "made" else {"peer"}
    for r in rows:
        i = indices[agent_token(r)]
        ns[i] += 1
        xs[i] += r["origin"] in origins
    picks = np.random.default_rng(20261111).integers(len(agents), size=(300,len(agents)))
    sample = ns[picks]
    total = sample.sum(axis=1)
    valid = total > 0
    if not valid.any():
        return None
    x = 100 * xs[picks].sum(axis=1)[valid]/total[valid]
    y = (sample[valid] > 0).sum(axis=1) if y_mode == "share" else 2**entropy(sample[valid])
    return [*np.percentile(x, [5,95]).tolist(), *np.percentile(100*y/len(agents), [5,95]).tolist()]

