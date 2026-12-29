"""Outcome-blind, replayable encoders for heterogeneous profiles and histories."""
from collections import Counter
import math
import re
import numpy as np

def mpool_for(n):
    """Pooling and minimum-group size, using citizens when identities are supplied."""
    return max(5, math.ceil(0.03 * n))


# ------------------------------------------------------------------ generic trait coder
MISSING = {"", "nan", "null", "not stated", "not specified", "unknown", "n/a", "na", "prefer not to say",
           "missing", "-", "not known"}
SCALES = [
    {"very low": 0, "low": 1, "moderate": 2, "medium": 2, "mid": 2, "high": 3, "very high": 4},
    {"zero": 0, "none": 0, "one": 1, "two": 2, "three": 3, "three or more": 3, "four": 4, "four or more": 4,
     "five or more": 5},
    {"never": 0, "rarely": 1, "sometimes": 2, "often": 3, "always": 4},
    {"strongly disagree": 0, "disagree": 1, "neutral": 2, "neither agree nor disagree": 2, "agree": 3,
     "strongly agree": 4},
]
TRUE_WORDS = {"yes", "true", "y", "1"}
# bookkeeping columns written by the profile builder: never predictors
EXCLUDE_RE = re.compile(r"(^|[\s_])(id|index|uuid|fingerprint|seed)($|[\s_])|json|^raw_|step_accepted|"
                        r"^agent_type$|^name$", re.I)
NUM_RE = re.compile(r"^(less than|under|below|fewer than|up to|more than|over|above|at least)?\s*\$?\s*"
                    r"([+-]?(?:\d[\d,]*\.?\d*|\.\d+))\s*(\+)?")
LOWER = ("less than", "under", "below", "fewer than", "up to")
UPPER = ("more than", "over", "above", "at least")


def norm_value(v):
    s = "" if v is None else str(v)
    s = re.sub(r"\s+", " ", s.strip().lower())
    return "" if s in MISSING else s


def _num(s):
    m = NUM_RE.match(s)
    if not m:
        return None
    x = float(m.group(2).replace(",", ""))
    if m.group(1) in LOWER:
        x -= 0.5
    if m.group(1) in UPPER or m.group(3):
        x += 0.5
    return x

def encode_value(value, spec, *, strict=False):
    v = norm_value(value)
    numeric = _num(v) if spec["kind"] == "numeric" and v else None
    within = numeric is not None and spec["minimum"] <= numeric <= spec["maximum"]
    if strict and v not in spec["domain"] and not within:
        raise ValueError(f"Value outside observed domain for {spec['source']}: {value!r}")
    kind = spec["kind"]
    if kind == "nominal":
        return float(v == spec["level"])
    if not v:
        return spec["missing"]
    if kind == "numeric":
        x = _num(v)
        return float(np.searchsorted(spec["edges"], x, side="right")) if spec["edges"] else x
    return spec["codes"][v]


def input_columns(records, prefix, order=(), *, persons=None):
    n = len(records)
    units = np.arange(n) if persons is None else np.asarray(persons)
    size = len(set(units))
    threshold = mpool_for(size)
    def supported(mask):
        return len(set(units[mask])) >= threshold and len(set(units[~mask])) >= threshold
    columns, metadata, dropped = [], [], {}
    names = {k for record in records for k in record}
    for name in [k for k in dict.fromkeys(order) if k in names] + sorted(names-set(order)):
        if prefix == "profile" and EXCLUDE_RE.search(name):
            dropped[name] = "bookkeeping"
            continue
        # A frozen memory view with no matching message has a count of zero.
        default = 0 if prefix == "history" and name.startswith("message:") else None
        vals = [norm_value(record.get(name, default)) for record in records]
        domain = sorted(set(vals))
        levels = [v for v in domain if v]
        counts = Counter(vals) if persons is None else Counter({v: len({p for p, x in zip(units, vals) if x == v}) for v in domain})
        scale = next((s for s in SCALES if set(levels) <= s.keys()), None)
        params = []
        if len(domain) <= 1:
            dropped[name] = "constant"
            continue
        if len(levels) == 2 and not scale and not all(_num(v) is not None for v in levels):
            one = next((v for v in levels if v in TRUE_WORDS), levels[-1])
            params = [dict(kind="binary", codes={v:int(v == one) for v in levels})]
        elif scale:
            params = [dict(kind="ordinal", codes={v:scale[v] for v in levels})]
        elif all(_num(v) is not None for v in levels):
            numeric_vals = vals
            if prefix == "profile" and persons is not None:
                by_person = {}
                for person, value in zip(units, vals):
                    if person in by_person and by_person[person] != value:
                        raise ValueError(f"Conflicting profile values for {name} within citizen {person}")
                    by_person[person] = value
                numeric_vals = list(by_person.values())
            nums = [_num(v) for v in numeric_vals if v]
            edges = np.unique(np.quantile(nums, [.2,.4,.6,.8])).tolist() if len(set(nums)) > 5 else []
            params = [dict(kind="numeric", edges=edges, minimum=min(nums), maximum=max(nums))]
        elif prefix != "profile" and len(levels) > 20 and len(levels) > n/2:
            dropped[name] = "free text or identifier"
            continue
        else:
            keep = sorted((v for v in levels if counts[v] >= threshold and len({p for p, x in zip(units, vals) if x != v}) >= threshold),
                          key=lambda v: (-counts[v], v))
            if prefix != "profile":
                keep = keep[:10]
            if counts[""] >= threshold and len({p for p, x in zip(units, vals) if x != ""}) >= threshold:
                keep.append("")
            params = [dict(kind="nominal", level=v) for v in keep]
        before = len(columns)
        for param in params:
            spec = dict(source=name, namespace=prefix, domain=domain, missing=-1., default=default, concept=name, **param)
            if param["kind"] == "numeric" and not param["edges"]:
                spec["missing"] = min(-1., min(_num(v) for v in levels)-1)
            x = np.array([encode_value(v, spec) for v in vals])
            if not any(supported(x <= t) for t in np.unique(x)[:-1]):
                continue
            spec["name"] = f"{prefix}.{name}" + ("=" + param["level"] if "level" in param else "")
            columns.append(x)
            metadata.append(spec)
        if before == len(columns):
            dropped[name] = "insufficient support"
    return np.column_stack(columns) if columns else np.empty((n,0)), metadata, dropped

