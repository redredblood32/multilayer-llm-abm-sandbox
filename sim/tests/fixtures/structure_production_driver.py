"""Queue of production calls run inside the real interface's script run.

The test process appends ``(label, fn)``; :mod:`structure_production_app`
runs them after the interface defines its functions and before the
bootstrap renders, which is where Streamlit runs widget callbacks.
"""
from __future__ import annotations

from typing import Any, Callable

QUEUE: list[tuple[str, Callable[[dict[str, Any]], Any]]] = []
RESULTS: dict[str, Any] = {}
ERRORS: dict[str, BaseException] = {}
GLOBALS: dict[str, Any] = {}


def queue(label: str, fn: Callable[[dict[str, Any]], Any]) -> None:
    QUEUE.append((label, fn))


def reset() -> None:
    QUEUE.clear()
    RESULTS.clear()
    ERRORS.clear()
    GLOBALS.clear()


def before_render(namespace: dict[str, Any]) -> None:
    GLOBALS.clear()
    GLOBALS.update(namespace)
    while QUEUE:
        label, fn = QUEUE.pop(0)
        try:
            RESULTS[label] = fn(namespace)
        except Exception as exc:  # recorded for the test to assert on
            ERRORS[label] = exc
        except BaseException:
            # A production rerun request (st.rerun) keeps its native meaning.
            RESULTS[label] = "rerun"
            raise
