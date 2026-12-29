"""Prepare each model on exactly one specified sample."""
from dataclasses import dataclass
import numpy as np
from .tree import prep
from ..features.inputs import input_columns
from ..features.chains import chain_columns


@dataclass
class Block:
    matrix: np.ndarray
    candidates: list
    forced: bool
    persons: np.ndarray | None = None


def block(x, meta, forced, persons=None):
    b, cuts = prep(x)
    return Block(b, [(meta[j], t) for j,t in cuts], forced, persons)


def combine(left, right):
    return Block(np.column_stack([left.matrix, right.matrix]), left.candidates + right.candidates, left.forced, left.persons)


def make_models(rows, study, *, profiles, chains, expand=False, input_source=None, chain_source=None):
    n = len(rows)
    persons = np.asarray([r.person for r in rows]) if study.layout == "within_person" else None
    empty = np.empty((n,0), bool)
    forced = study.layout != "none"
    models = {"0": Block(empty, [], False, persons), "D": Block(empty, [], forced, persons)}
    coding = {}
    def reuse(source, names):
        indices = [source.row_index[row.id] for row in rows]
        for name in names:
            if name in source.blocks:
                original = source.blocks[name]
                models[name] = Block(original.matrix[indices], original.candidates, original.forced, persons)
        coding.update(source.coding)

    if profiles and input_source is not None:
        reuse(input_source, ("P", "P_full", "H", "H_full"))
    elif profiles:
        x, meta, coding["profile_dropped"] = input_columns([r.profile for r in rows], "profile", study.trait_order, persons=persons)
        full = block(x, meta, forced, persons)
        models["P_full"] = full
        focus = study.focus_traits
        ix = [j for j,m in enumerate(meta) if focus is None or m["source"] in focus]
        models["P"] = full if focus is None else block(x[:,ix], [meta[j] for j in ix], forced, persons)
        hist, hm, coding["history_dropped"] = input_columns([r.history for r in rows], "history", persons=persons)
        if hm:
            history = block(hist, hm, forced, persons)
            models["H"] = combine(models["P"], history)
            models["H_full"] = models["H"] if focus is None else combine(full, history)
        coding["profile_encoder"] = meta
        coding["history_encoder"] = hm
    if chains and chain_source is not None:
        reuse(chain_source, ("C", "L"))
    elif chains:
        x, cm, lengths = chain_columns(rows, expand=expand, persons=persons)
        models["C"] = block(x, cm, False, persons)
        models["L"] = block(lengths[:,None], [cm[-1]], False, persons)
        coding["chain_columns"] = [m["name"] for m in cm]
    if chains:
        base = models.get("H_full", models.get("P_full"))
        if base is not None:
            models["PC"] = combine(base, models["C"])
    return models, coding
