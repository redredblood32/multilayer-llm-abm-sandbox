"""Shared Generator activation settings; one validator for UI and runtime."""
from typing import Any

DEFAULT_GENERATOR_MAX_TOOL_TASKS = 50


def validate_generator_task_limit(value: Any, *, generator_id: Any) -> int:
    """Return ``value`` only when it is a positive integer task limit.

    An absent key must resolve to the shared default before reaching this
    helper; an explicitly supplied null, boolean, fraction, string, zero or
    negative integer is rejected so typed boundaries fail loudly.
    """
    if type(value) is not int or value < 1:
        raise ValueError(
            f"Generator {generator_id!r}: max_tool_tasks must be a whole number of 1 or greater"
        )
    return value
