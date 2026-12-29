"""Deterministic, non-merging embedding oracle for Reflection tests."""
from __future__ import annotations

import hashlib
from typing import Sequence


def distinct_label_embeddings(labels: Sequence[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for label in labels:
        digest = hashlib.sha256(str(label).encode("utf-8")).digest()
        first = int.from_bytes(digest[:4], "big") % 4096
        second = int.from_bytes(digest[4:8], "big") % 4096
        if second == first:
            second = (second + 1) % 4096
        vector = [0.0] * 4096
        vector[first] = 1.0
        vector[second] = 1.0
        vectors.append(vector)
    return vectors


__all__ = ["distinct_label_embeddings"]
