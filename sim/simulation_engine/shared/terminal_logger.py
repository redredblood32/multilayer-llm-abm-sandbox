"""Redacting terminal logger for the simulation engine.

Emits structured ``[SIM] <SEV> event=<ev> key=value ...`` lines to a stream
(default ``sys.stdout``), filtered by a level mode, with secret redaction
applied to every field value. Intended for engine diagnostics only — output
stays on the server terminal and is never surfaced inside the Streamlit UI.

Level modes:
    ``debug``    (default) — DEBUG + INFO + WARN + ERROR
    ``standard``           — INFO + WARN + ERROR
    ``errors``             — WARN + ERROR only

Secret redaction mirrors :func:`llm_router_sim_engine._sanitize_error_text`
(strip ``Authorization`` / ``api_key`` / ``bearer`` assignments and ``sk-…``
tokens) and truncates every field value to ``_VALUE_LIMIT`` characters so a
malformed-response excerpt never floods the terminal.
"""

from __future__ import annotations

import re
import shlex
import sys
from typing import Any

__all__ = [
    "TerminalLogger",
    "level_from_legacy_trace",
    "classify_rejection",
    "VALID_LEVELS",
]

# --- Severity ranks (higher == more severe) -------------------------------
_DEBUG = 10
_INFO = 20
_WARN = 30
_ERROR = 40

_SEVERITY_LABEL = {
    _DEBUG: "DEBUG",
    _INFO: "INFO",
    _WARN: "WARN",
    _ERROR: "ERROR",
}

# Mode -> minimum severity emitted.
_MODE_MIN_SEVERITY = {
    "debug": _DEBUG,
    "standard": _INFO,
    "errors": _WARN,
}

VALID_LEVELS = frozenset(_MODE_MIN_SEVERITY)

# Cap for redacted field values (the malformed-response excerpt limit).
_VALUE_LIMIT = 300

_SECRET_ASSIGNMENT = re.compile(
    r"(?i)(authorization|api[-_ ]?key)\s*[:=]\s*(?:bearer\s+)?[^\s,;]+"
)
_API_KEY_TOKEN = re.compile(r"\bsk-[A-Za-z0-9._-]+")


def _redact(value: Any, *, limit: int = _VALUE_LIMIT) -> str:
    """Collapse newlines, strip credential-shaped substrings, truncate.

    Only ``None`` maps to an empty string; legitimate falsy values such as
    integer ``0`` or ``False`` are preserved so counters render correctly.
    """
    if value is None:
        return ""
    text = str(value).replace("\n", " ").replace("\r", " ")
    text = _SECRET_ASSIGNMENT.sub(r"\1=[REDACTED]", text)
    text = _API_KEY_TOKEN.sub("[REDACTED]", text)
    return text[:limit]


def _quote(value: Any) -> str:
    """Render a value as a single shlex-quoted token (whitespace-collapsed)."""
    rendered = re.sub(r"\s+", " ", str(value)).strip()
    if rendered == "":
        rendered = "''"
    return shlex.quote(rendered)


class TerminalLogger:
    """Leveled, redacting terminal logger emitting ``[SIM]`` structured lines."""

    def __init__(self, level: str = "debug", *, stream: Any = None) -> None:
        if level not in _MODE_MIN_SEVERITY:
            raise ValueError(
                "terminal_log_level must be one of "
                f"{sorted(_MODE_MIN_SEVERITY)}, got {level!r}"
            )
        self._level = level
        self._min_severity = _MODE_MIN_SEVERITY[level]
        self._stream = stream if stream is not None else sys.stdout

    @property
    def level(self) -> str:
        return self._level

    @property
    def stream(self) -> Any:
        return self._stream

    def _emit(self, severity: int, event: str, fields: dict[str, Any]) -> None:
        if severity < self._min_severity:
            return
        parts = ["[SIM]", f"{_SEVERITY_LABEL[severity]:<5}", f"event={_quote(event)}"]
        for key, value in fields.items():
            if value is None or value == "":
                continue
            parts.append(f"{key}={_quote(_redact(value))}")
        print(" ".join(parts), file=self._stream, flush=True)

    def debug(self, event: str, **fields: Any) -> None:
        self._emit(_DEBUG, event, fields)

    def info(self, event: str, **fields: Any) -> None:
        self._emit(_INFO, event, fields)

    def warn(self, event: str, **fields: Any) -> None:
        self._emit(_WARN, event, fields)

    def error(self, event: str, **fields: Any) -> None:
        self._emit(_ERROR, event, fields)


def level_from_legacy_trace(terminal_trace: Any) -> str:
    """Map the legacy ``terminal_trace`` flag onto a level mode.

    ``True``  -> ``debug``   (the old "show everything" intent; previously dead).
    ``False`` -> ``errors``  (explicit opt-out: quiet unless something fails).
    ``None``  -> ``debug``   (not specified: fall back to the engine default).
    """
    if terminal_trace is True:
        return "debug"
    if terminal_trace is False:
        return "errors"
    return "debug"


# Known agent/generator pipeline stages — used to attribute failures.
_PIPELINE_STAGES = (
    "task_planner",
    "decomposition",
    "responder",
    "tool_execution",
    "tool_planner",
    "summary",
    "generator",
)
# Compact (alphanumeric-only) variants for substring matching against exception
# class names such as ``AgentTaskPlannerError`` as well as stage messages.
_STAGE_COMPACT = {stage.replace("_", ""): stage for stage in _PIPELINE_STAGES}


def classify_rejection(
    error: Any, *, stage: str | None = None
) -> tuple[str, str | None, str]:
    """Classify an error (string or exception) into ``(category, stage, reason)``.

    The ``reason`` is a stable, aggregation-friendly token (no dynamic detail),
    suitable for the ``rejection_reasons`` summary in ``cycle_complete``.
    """
    if isinstance(error, BaseException):
        text = f"{error.__class__.__name__}: {error}"
    else:
        text = str(error or "")
    low = text.lower()
    compact = re.sub(r"[^a-z0-9]", "", low)

    # Element-level control-flow outcomes reported as rejections.
    if "element_not_found" in low:
        return "runtime", stage, "element_not_found"
    if "element_inactive" in low:
        return "lifecycle", stage, "element_inactive"
    if "missing_action" in low:
        return "runtime", stage, "missing_action"

    # Agent/generator pipeline stage failures — attribute to the stage first so a
    # task_planner exhaustion (even when the inner cause is unrepairable JSON) is
    # reported as ``pipeline_stage_failed:task_planner`` rather than json_repair.
    detected_stage = stage
    for compact_name, full_name in _STAGE_COMPACT.items():
        if compact_name in compact:
            detected_stage = full_name
            break
    if detected_stage:
        return "pipeline", detected_stage, f"pipeline_stage_failed:{detected_stage}"

    # Provider / transport errors.
    if (
        " http " in f" {low} "
        or "httperror" in low
        or "request failed" in low
        or "timeout" in low
        or "timed out" in low
    ):
        return "provider", stage, "provider_error"

    # JSON repair / malformed output (outside an attributable pipeline stage).
    if "repairable json" in low or "not valid json" in low or "malformed" in low:
        return "json_repair", stage, "json_repair_failed"

    # Docking rejections.
    if "receiver_not_allowed" in low:
        return "docking", stage, "receiver_not_allowed_by_snapshot"
    if "docking_failed" in low or ("dock_and_send" in low and "failed" in low):
        return "docking", stage, "docking_failed"

    return "runtime", stage, "element_cycle_failed"
