"""Pathway Builder (memory pathway)-owned final-answer boundary for OpenRouter Hermes 4 405B.

Application-level separation of deliberation from the final answer: the model
may reason before per-request markers, and only the marked body is returned to
callers. This module is owned by Pathway Builder (memory pathway) and must not be imported from
another project; sibling projects carry their own identical copy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from uuid import uuid4


POLICY = "hermes_final_answer.v1"
OPTION_KEY = "final_answer_boundary"
BOUNDARY_MODEL = "nousresearch/hermes-4-405b"
BOUNDARY_PROVIDER = "openrouter"


class FinalAnswerBoundaryError(ValueError):
    """A content-format failure, not a transport failure."""

    category = "final_answer_boundary"

    def __init__(self, code: str):
        self.code = code
        super().__init__(f"Invalid final-answer boundary: {code}")


@dataclass(frozen=True)
class Boundary:
    start: str
    end: str

    @classmethod
    def create(cls) -> "Boundary":
        nonce = uuid4().hex
        return cls(
            start=f"BEGIN_FINAL_ANSWER_{nonce}",
            end=f"END_FINAL_ANSWER_{nonce}",
        )

    def instruction(self) -> str:
        return f"""
OUTPUT BOUNDARY FOR THIS REQUEST

You may reason and write drafts before the final answer.

The task's final-answer formatting instructions apply to the
content BETWEEN the two marker lines below. This instruction
controls only the outer framing, not the task requirements.

Emit each marker exactly once, on its own line.
Put only your definitive final answer between them.
Do not quote or discuss the markers elsewhere.
Do not write anything after the closing marker.
If the task requires JSON, put only that JSON inside the markers,
without Markdown fences, drafts, or commentary.

{self.start}
<final answer in the task's required format>
{self.end}
""".strip()


@dataclass(frozen=True)
class SeparatedAnswer:
    raw_content: str
    pre_answer_content: str
    final_content: str


def prepare_boundary(
    *,
    provider: str,
    model: str,
    system_message: str,
    request_kwargs: dict[str, Any] | None,
) -> tuple[str, dict[str, Any], Boundary | None]:
    options = dict(request_kwargs or {})
    policy = options.pop(OPTION_KEY, None)

    if policy is None:
        return system_message, options, None
    if policy != POLICY:
        raise ValueError(f"Unsupported final-answer policy: {policy!r}")
    if provider != BOUNDARY_PROVIDER or model != BOUNDARY_MODEL:
        raise ValueError("This boundary policy requires OpenRouter Hermes 4 405B")

    incompatible = {
        "tools", "tool_choice", "parallel_tool_calls",
        "functions", "function_call",
    }
    if incompatible.intersection(options):
        raise ValueError("Boundary mode cannot be combined with tool options")

    response_format = options.pop("response_format", None)
    if response_format not in (None, {"type": "json_object"}):
        raise ValueError("Boundary mode cannot use this response_format")

    if "reasoning" in options and "reasoning_effort" in options:
        raise ValueError("Supply only one reasoning configuration")

    native_reasoning = options.get("reasoning")
    if native_reasoning is not None:
        if not isinstance(native_reasoning, dict):
            raise ValueError("reasoning must be a dictionary")
        if native_reasoning.get("enabled") is False:
            raise ValueError("Boundary mode must preserve enabled reasoning")

    effort = options.get("reasoning_effort")
    if effort is not None and effort != "on":
        raise ValueError("Hermes boundary mode requires reasoning_effort='on'")

    # Ensure reasoning stays enabled without introducing both representations.
    if native_reasoning is not None:
        options["reasoning"] = {**native_reasoning, "enabled": True}
    else:
        options["reasoning_effort"] = "on"

    boundary = Boundary.create()
    augmented_system = (
        system_message.rstrip() + "\n\n" + boundary.instruction()
    ).strip()
    return augmented_system, options, boundary


def extract_final_answer(
    raw_content: str,
    boundary: Boundary,
    *,
    finish_reason: str | None,
) -> SeparatedAnswer:
    if finish_reason != "stop":
        raise FinalAnswerBoundaryError("incomplete_or_unexpected_finish")

    if raw_content.count(boundary.start) != 1:
        raise FinalAnswerBoundaryError("missing_or_duplicate_start")
    if raw_content.count(boundary.end) != 1:
        raise FinalAnswerBoundaryError("missing_or_duplicate_end")

    def marker_span(marker: str) -> tuple[int, int]:
        offset = 0
        for line in raw_content.splitlines(keepends=True):
            if line.rstrip("\r\n") == marker:
                return offset, offset + len(line)
            offset += len(line)
        raise FinalAnswerBoundaryError("marker_not_on_its_own_line")

    start_begin, start_end = marker_span(boundary.start)
    end_begin, end_end = marker_span(boundary.end)

    if end_begin < start_end:
        raise FinalAnswerBoundaryError("reversed_markers")
    if raw_content[end_end:].strip():
        raise FinalAnswerBoundaryError("trailing_content")

    final = raw_content[start_end:end_begin].strip()
    if not final:
        raise FinalAnswerBoundaryError("empty_final_answer")

    return SeparatedAnswer(
        raw_content=raw_content,
        pre_answer_content=raw_content[:start_begin],
        final_content=final,
    )


def strict_json_loads(text: str):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    return json.loads(
        text,
        object_pairs_hook=unique_object,
        parse_constant=reject_constant,
    )


__all__ = [
    "BOUNDARY_MODEL",
    "BOUNDARY_PROVIDER",
    "OPTION_KEY",
    "POLICY",
    "Boundary",
    "FinalAnswerBoundaryError",
    "SeparatedAnswer",
    "extract_final_answer",
    "prepare_boundary",
    "strict_json_loads",
]
