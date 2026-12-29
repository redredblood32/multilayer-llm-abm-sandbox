"""Opening, closing and distinct-presence features with independent source-specific pooling."""
from collections import Counter
import numpy as np
from .inputs import mpool_for


def concept(token):
    family, value = token.split(":", 1)
    return value.rsplit("=", 1)[0] if family == "V" else token


def chain_columns(rows, *, expand=False, persons=None):
    paths = [r.expanded if expand else [[t] for t in r.tokens] for r in rows]
    n = len(paths)
    cols, metadata = [], []
    roles = {"presence":[{v for step in p for v in step} for p in paths],
             "opening":[set(p[0]) for p in paths],
             "closing":[set(p[-1]) for p in paths]}
    for role, values in roles.items():
        counts = Counter(t for row in values for t in row) if persons is None else Counter({t: len({p for p, v in zip(persons, values) if t in v}) for t in set().union(*values)})
        pooled = [{t if counts[t] >= mpool_for(n if persons is None else len(set(persons))) else t.split(":",1)[0]+":other"
                   for t in row} for row in values]
        support = Counter(t for row in pooled for t in row)
        tokens = sorted(support, key=lambda t: (-support[t], t)) if role == "presence" else sorted(support)
        for t in tokens:
            if support[t] < n:
                cols.append([int(t in row) for row in pooled])
                metadata.append(dict(name=role+"."+t, role=role, token=t, concept=concept(t)))
    lengths = np.array([len(path) for path in paths])
    cols.append(lengths)
    metadata.append(dict(name="length", concept="length", role="length"))
    return np.column_stack(cols), metadata, lengths
