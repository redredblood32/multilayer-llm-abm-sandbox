"""Process-local render counters for the Conditional Execution workspace.

Test and harness instrumentation only: production code increments named
counters at its refresh boundaries (application runs are counted by the
harness, workspace and editor fragment runs and geometry builds here) and
nothing reads them back except tests and the browser harness.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from threading import Lock

_COUNTS: Counter = Counter()
_LOCK = Lock()


_TARGET_ENV = "STRUCTURE_BROWSER_COUNTERS"


def bump(name: str) -> None:
    with _LOCK:
        _COUNTS[name] += 1
        target = os.environ.get(_TARGET_ENV)
        if target:  # browser harness only: fragment runs never reach the app's end
            Path(target).write_text(json.dumps(dict(_COUNTS), sort_keys=True))


def snapshot() -> dict[str, int]:
    with _LOCK:
        return dict(_COUNTS)


def reset() -> None:
    with _LOCK:
        _COUNTS.clear()
