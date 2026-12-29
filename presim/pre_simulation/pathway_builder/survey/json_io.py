"""Survey JSON boundary: local repair, bounded correction, and safe diagnostics."""
from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from pre_simulation.pathway_builder.llm.final_answer_boundary import FinalAnswerBoundaryError
from pre_simulation.shared.json_repair import repair_json_object, repair_json_value, JsonRepairError

_diagnostic_sink = ContextVar("survey_diagnostic_sink", default=None)
OUTPUT_OPTIONS = {"response_format", "tools", "tool_choice", "parallel_tool_calls", "functions", "function_call"}


def prompt_only_kwargs(options=None):
    return {k: v for k, v in (options or {}).items() if k not in OUTPUT_OPTIONS}


@contextmanager
def diagnostic_scope(sink):
    token = _diagnostic_sink.set(sink)
    try:
        yield
    finally:
        _diagnostic_sink.reset(token)


def report(**event):
    sink = _diagnostic_sink.get()
    if sink is not None:
        sink(event)


def parse_json(raw, *, array=False, label="Survey JSON"):
    outcomes = []
    parser = repair_json_value if array else repair_json_object
    try:
        value = parser(raw, strict=True, on_repair=outcomes.append)
    except ValueError as exc:
        report(event="json_validation", category="malformed_json", repair_outcome="rejected", detail=str(exc))
        raise
    if value is None or (array and not isinstance(value, list)):
        category = "empty_output" if raw is None or (isinstance(raw, str) and not raw.strip()) else "malformed_json"
        report(event="json_validation", category=category, repair_outcome="unrepairable")
        raise ValueError(f"{label}: {category}; expected a JSON {'array' if array else 'object'}.")
    report(event="json_validation", category="parsed", repair_outcome=outcomes[-1] if outcomes else "direct")
    return value


def read_json_object(path):
    return parse_json(Path(path).read_text(encoding="utf-8"), label=str(path))


def _transient(exc):
    # Cancellation, validation and authentication errors must never be retried here.
    if "cancel" in type(exc).__name__.lower():
        return False
    message = str(exc).lower()
    return any(word in message for word in ("timeout", "timed out", "429", "502", "503", "504", "connection reset", "connection aborted"))


def _publish_validated(client, raw):
    publish = getattr(client, "publish_validated", None)
    if callable(publish):
        publish(raw)


def _discard_unvalidated(client):
    discard = getattr(client, "discard_unvalidated", None)
    if callable(discard):
        discard()


def call_json(client, prompt, *, system_message, request_kwargs, validate, stage, on_attempt=None):
    """At most three calls, one content correction, and no call-level output schema."""
    correction = None
    last_error = None
    for call_number in range(1, 4):
        if on_attempt is not None:
            on_attempt(call_number)
        current = prompt + ("\n\nRequired correction: " + correction +
                            "\nReturn a new complete JSON object satisfying the schema above." if correction else "")
        try:
            raw = client.generate(current, system_message=system_message,
                                  request_kwargs=prompt_only_kwargs(request_kwargs))
        except FinalAnswerBoundaryError as exc:
            # Boundary failures are content failures: use the bounded correction
            # budget with fresh markers, never the transport-retry budget.
            report(event="provider_call", stage=stage, call_number=call_number,
                   category="boundary_failure", boundary_code=exc.code)
            if correction is not None or call_number == 3:
                raise
            correction = (
                f"final-answer markers were misused ({exc.code}); restate the "
                "complete JSON object between the newly issued marker lines"
            )
            continue
        except Exception as exc:
            last_error = exc
            report(event="provider_call", stage=stage, call_number=call_number,
                   category="timeout" if "time" in str(exc).lower() else "provider_failure",
                   exception_type=type(exc).__name__)
            if not _transient(exc) or call_number == 3:
                raise
            time.sleep(0.25 * 2 ** (call_number - 1))
            continue
        package = getattr(client, "last_response_package", {}) or {}
        finish = package.get("finish_reason")
        report(event="provider_call", stage=stage, call_number=call_number, category="received",
               finish_reason=finish, response_id=package.get("response_id"), output_mode="prompt_json",
               output_length=len(raw) if isinstance(raw, str) else None,
               tool_call_error=package.get("tool_call_error"))
        try:
            if finish in {"length", "max_tokens"}:
                raise ValueError("truncation: provider reached the configured output limit.")
            data = parse_json(raw, label=stage)
            result = validate(data)
            _publish_validated(client, raw)
            report(event="stage_validated", stage=stage, call_number=call_number, category="validated")
            return result
        except ValueError as exc:
            _discard_unvalidated(client)
            last_error = exc
            detail = str(exc)[:1200]
            category = ("truncation" if detail.startswith("truncation:") else
                        "empty_output" if "empty_output" in detail else
                        "malformed_json" if isinstance(exc, JsonRepairError) or "malformed_json" in detail else "schema_violation")
            report(event="stage_validation_failed", stage=stage, call_number=call_number, category=category, detail=detail)
            if correction is not None or call_number == 3 or category == "truncation":
                raise
            correction = detail
    raise ValueError(f"{stage}: provider call budget exhausted") from last_error
