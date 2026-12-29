"""Control-plane exceptions and protocols for durable Reflection execution."""

from __future__ import annotations


class ReflectionCancellationRequested(RuntimeError):
    """Stop one execution at its latest durable work boundary."""


class ReflectionWorkerRuntimeError(RuntimeError):
    """The supplemental worker runtime could not durably record progress."""


__all__ = ["ReflectionCancellationRequested", "ReflectionWorkerRuntimeError"]
