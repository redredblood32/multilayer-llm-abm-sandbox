"""Structured, redacting terminal diagnostics for the Reflection Engine.

The logger is intentionally operational only.  It writes one line per event to
the server terminal and never changes Reflection artifacts or UI state.
Synchronous/local work uses ``[REFLECT]`` while asynchronous execution uses
``[REFLECT-ASYNC]``.  Both channels share one process-wide sequence.
"""

from __future__ import annotations

import itertools
import os
import re
import shlex
import sys
import threading
from typing import Any


VALID_LEVELS = frozenset({"debug", "standard", "errors", "off"})
ENV_LEVEL = "REFLECTION_TERMINAL_LOG_LEVEL"

_DEBUG = 10
_INFO = 20
_WARN = 30
_ERROR = 40
_OFF = 100

_SEVERITY_LABEL = {
    _DEBUG: "DEBUG",
    _INFO: "INFO",
    _WARN: "WARN",
    _ERROR: "ERROR",
}
_LEVEL_THRESHOLD = {
    "debug": _DEBUG,
    "standard": _INFO,
    "errors": _WARN,
    "off": _OFF,
}

_VALUE_LIMIT = 300
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)(authorization|api[-_ ]?key|token|secret|password)\s*[:=]\s*"
    r"(?:bearer\s+)?[^\s,;]+"
)
_BEARER_TOKEN = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")
_API_KEY_TOKEN = re.compile(r"\bsk-[A-Za-z0-9._-]+")

_SEQUENCE = itertools.count(1)
_REQUEST_SEQUENCE = itertools.count(1)
_SEQUENCE_LOCK = threading.Lock()
_EMIT_LOCK = threading.Lock()


def _next(counter: itertools.count) -> int:
    with _SEQUENCE_LOCK:
        return next(counter)


def _redact(value: Any, *, limit: int = _VALUE_LIMIT) -> str:
    if value is None:
        return ""
    text = str(value).replace("\n", " ").replace("\r", " ")
    text = _SECRET_ASSIGNMENT.sub(r"\1=[REDACTED]", text)
    text = _BEARER_TOKEN.sub("Bearer [REDACTED]", text)
    text = _API_KEY_TOKEN.sub("[REDACTED]", text)
    return re.sub(r"\s+", " ", text).strip()[:limit]


def _quote(value: Any) -> str:
    rendered = _redact(value)
    if rendered == "":
        rendered = "''"
    return shlex.quote(rendered)


def classify_error(error: BaseException | Any) -> str:
    """Return a stable, non-sensitive operational error category."""

    cause = getattr(error, "cause", error)
    name = cause.__class__.__name__.casefold() if isinstance(cause, BaseException) else ""
    text = str(cause or "").casefold()
    status_code = getattr(cause, "status_code", None)
    if isinstance(status_code, int):
        return "provider_http"
    if "timeout" in name or "timed out" in text or "timeout" in text:
        return "timeout"
    if any(token in text for token in ("json", "parse", "decode")):
        return "response_parse"
    if any(
        token in text
        for token in ("invalid", "requires", "must ", "missing", "unknown signal")
    ):
        return "response_validation"
    if isinstance(cause, (OSError, IOError)):
        return "storage"
    if isinstance(cause, (TypeError, ValueError)):
        return "contract_validation"
    return "unexpected"


def error_fields(error: BaseException | Any) -> dict[str, Any]:
    cause = getattr(error, "cause", error)
    category = classify_error(cause)
    fields: dict[str, Any] = {
        "error_type": category,
        "exception_type": cause.__class__.__name__ if isinstance(cause, BaseException) else "",
        # Never forward arbitrary exception text: injected providers can place
        # prompts, response bodies, or evidence inside exception messages.
        "error": category,
    }
    status_code = getattr(cause, "status_code", None)
    retry_after = getattr(cause, "retry_after_seconds", None)
    if status_code is not None:
        fields["status_code"] = status_code
    if retry_after is not None:
        fields["retry_in_s"] = retry_after
    return fields


class ReflectionTerminalChannel:
    """One fixed-tag view of a :class:`ReflectionTerminalLogger`."""

    def __init__(self, owner: "ReflectionTerminalLogger", tag: str) -> None:
        self._owner = owner
        self.tag = tag

    def debug(self, event: str, **fields: Any) -> None:
        self._owner._emit(self.tag, _DEBUG, event, fields)

    def info(self, event: str, **fields: Any) -> None:
        self._owner._emit(self.tag, _INFO, event, fields)

    def warn(self, event: str, **fields: Any) -> None:
        self._owner._emit(self.tag, _WARN, event, fields)

    def error(self, event: str, **fields: Any) -> None:
        self._owner._emit(self.tag, _ERROR, event, fields)


class ReflectionTerminalLogger:
    """Best-effort structured logger with sync and async terminal channels."""

    def __init__(self, level: str | None = None, *, stream: Any = None) -> None:
        selected = str(level or os.getenv(ENV_LEVEL, "debug")).strip().casefold()
        if selected not in VALID_LEVELS:
            raise ValueError(
                f"{ENV_LEVEL} must be one of {sorted(VALID_LEVELS)}, got {selected!r}"
            )
        self.level = selected
        self._threshold = _LEVEL_THRESHOLD[selected]
        self.stream = stream if stream is not None else sys.stdout
        self.sync = ReflectionTerminalChannel(self, "REFLECT")
        self.async_channel = ReflectionTerminalChannel(self, "REFLECT-ASYNC")

    def next_request_id(self) -> str:
        return f"req-{_next(_REQUEST_SEQUENCE):06d}"

    def _emit(
        self,
        tag: str,
        severity: int,
        event: str,
        fields: dict[str, Any],
    ) -> None:
        if severity < self._threshold:
            return
        try:
            with _EMIT_LOCK:
                sequence = _next(_SEQUENCE)
                parts = [
                    f"[{tag}]",
                    f"{_SEVERITY_LABEL[severity]:<5}",
                    f"seq={sequence:06d}",
                    f"event={_quote(event)}",
                ]
                for key, value in fields.items():
                    if value is None or value == "":
                        continue
                    parts.append(f"{key}={_quote(value)}")
                print(" ".join(parts), file=self.stream, flush=True)
        except Exception:
            # Operational diagnostics must never alter Reflection execution.
            return


def coerce_terminal_logger(
    logger: ReflectionTerminalLogger | None = None,
) -> ReflectionTerminalLogger:
    return logger if isinstance(logger, ReflectionTerminalLogger) else ReflectionTerminalLogger()


__all__ = [
    "ENV_LEVEL",
    "ReflectionTerminalChannel",
    "ReflectionTerminalLogger",
    "VALID_LEVELS",
    "classify_error",
    "coerce_terminal_logger",
    "error_fields",
]
