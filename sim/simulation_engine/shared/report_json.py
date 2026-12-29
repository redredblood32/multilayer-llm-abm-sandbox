"""One lossless JSON boundary for simulation reports and their verification."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import json
import math
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np


def normalize_report_json(value: Any, *, _path: str = "$", _seen: set[int] | None = None) -> Any:
    """Detach supported runtime values; never silently stringify unknown objects."""
    seen = set() if _seen is None else _seen
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite report number at {_path[:180]}")
        return value
    if isinstance(value, Path):
        return str(value)
    identity = id(value)
    if identity in seen:
        raise ValueError(f"Cyclic report value at {_path[:180]}")
    seen.add(identity)
    try:
        def child(item: Any, suffix: str) -> Any:
            return normalize_report_json(item, _path=(_path + suffix)[:180], _seen=seen)

        if isinstance(value, np.generic):
            return child(value.item(), "")
        if isinstance(value, nx.Graph):
            return child(nx.node_link_data(value), "")
        if is_dataclass(value) and not isinstance(value, type):
            return child(asdict(value), "")
        if isinstance(value, Mapping):
            result = {}
            for index, (key, item) in enumerate(value.items()):
                # Preserve the writer's str(key) representation, but require
                # keys (including paths and tuples) to be supported values.
                child(key, f".<key {index}>")
                name = str(key)
                if name in result:
                    raise ValueError(f"Report key collision at {_path[:180]} (key {index})")
                # Diagnostic paths use field names, never field values.
                result[name] = child(item, f".{name[:60]}")
            return result
        if isinstance(value, (list, tuple, set)):
            items = sorted(value, key=str) if isinstance(value, set) else value
            return [child(item, f"[{index}]") for index, item in enumerate(items)]
        raise TypeError(f"Unsupported report value at {_path[:180]}: {type(value).__name__}")
    finally:
        seen.remove(identity)


def report_json_bytes(normalized: Any) -> bytes:
    return (json.dumps(normalized, ensure_ascii=False, indent=2, sort_keys=True,
                       allow_nan=False) + "\n").encode("utf-8")


def report_mismatch(expected: Any, actual: Any, path: str = "$") -> str:
    """Return only the first differing path/types, not response contents."""
    def difference(left: Any, right: Any, location: str) -> str | None:
        location = location[:180]
        if type(left) is not type(right):
            return f"{location} ({type(left).__name__} != {type(right).__name__})"
        if isinstance(left, dict):
            if left.keys() != right.keys():
                return f"{location} (object keys differ)"
            for key in left:
                found = difference(left[key], right[key], f"{location}.{key[:60]}")
                if found:
                    return found
        elif isinstance(left, list):
            if len(left) != len(right):
                return f"{location} (array lengths differ)"
            for index, item in enumerate(left):
                found = difference(item, right[index], f"{location}[{index}]")
                if found:
                    return found
        elif left != right or (isinstance(left, float) and repr(left) != repr(right)):
            return f"{location} ({type(left).__name__} values differ)"
        return None

    return difference(expected, actual, path) or f"{path[:180]} (serialized values differ)"
