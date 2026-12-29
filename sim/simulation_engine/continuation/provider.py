"""Typed provider outcomes and control-flow suspension for resumable runs.

A provider outage is a control outcome, never a simulated scientific event.
These types are routed through every Agent/Generator/runtime catch by
deriving the suspension family from ``BaseException``: the engine's broad
``except Exception`` handlers (including lifecycle finalizers that consume
execution budget) cannot swallow them, so a suspension can never become
``tools=[]``, a completed partial plan, or an ordinary no-action decision.

Deterministic internal failures (state integrity, unsupported restore
contracts) are deliberately separate classes: they stop as Needs attention
with preserved evidence and never participate in provider retry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


TRANSPORT_RETRIABLE_HTTP_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504, 522, 523, 524})
AUTH_HTTP_STATUSES = frozenset({401, 403})


class ProviderSuspension(BaseException):
    """A provider or control suspension; propagates through all broad catches.

    ``kind`` is one of:
      - ``paused``: a user pause was acknowledged at a restorable boundary.
      - ``waiting_provider``: the transport retry allowance is exhausted or a
        Retry-After extends past the allowance deadline; state is retained and
        Continue (or an explicit retry-unresolved grant) may resume later.
    """

    def __init__(self, kind: str, detail: dict[str, Any] | None = None) -> None:
        if kind not in {"paused", "waiting_provider"}:
            raise ValueError(f"Unsupported provider suspension kind: {kind!r}")
        self.kind = kind
        self.detail: dict[str, Any] = dict(detail or {})
        super().__init__(f"provider suspension: {kind}")


class NeedsAttentionError(BaseException):
    """Deterministic stop requiring operator attention; never auto-retried.

    ``category`` is one of ``auth_error``, ``credit_error``, ``config_error``,
    ``provider_error`` (non-retriable provider response), or ``content_repair``
    (schema/repair revisions exhausted). Accepted answers and progress are
    preserved; credential replacement does not change the experiment.
    """

    def __init__(self, category: str, message: str, detail: dict[str, Any] | None = None) -> None:
        if category not in {
            "auth_error",
            "credit_error",
            "config_error",
            "provider_error",
            "content_repair",
            "summary_policy",
        }:
            raise ValueError(f"Unsupported needs-attention category: {category!r}")
        self.category = category
        self.message = str(message)[:2000]
        self.detail: dict[str, Any] = dict(detail or {})
        super().__init__(f"{category}: {self.message}")


class StateIntegrityError(BaseException):
    """Internal deterministic integrity failure; stop, preserve evidence."""

    def __init__(self, message: str, detail: dict[str, Any] | None = None) -> None:
        self.message = str(message)[:2000]
        self.detail: dict[str, Any] = dict(detail or {})
        super().__init__(f"state_integrity_error: {self.message}")


class UnsupportedRestoreContractError(BaseException):
    """Required state lacks a supported restore contract; fail closed."""


class SimulationComplete(BaseException):
    """Internal signal that committed evidence shows the run already finished.

    Raised by the continuation controller when a restored run's durable
    evidence shows full computation completed (e.g. resuming after the final
    DP committed), letting the caller skip straight to verified finalization
    with zero provider calls.
    """


@dataclass(frozen=True, slots=True)
class TransportFailure:
    """Classified single transport attempt outcome (no retry policy here)."""

    category: str  # retriable | auth | credit | provider | malformed
    message: str
    status_code: int | None = None
    retry_after_seconds: float | None = None
    provider_detail: dict[str, Any] = field(default_factory=dict)

    @property
    def is_retriable(self) -> bool:
        return self.category == "retriable"


def classify_transport_failure(
    exc: BaseException,
    *,
    status_code: int | None = None,
    retry_after_seconds: float | None = None,
    openrouter_in_flight_402: bool = False,
    body_text: str | None = None,
) -> TransportFailure:
    """Classify one provider error into a typed transport outcome.

    Retriable: network/timeout/stream failures and the HTTP statuses in
    ``TRANSPORT_RETRIABLE_HTTP_STATUSES`` (429/503 carry Retry-After).
    Needs attention: 401/403 (auth), ordinary 402 (credit). OpenRouter's
    special in-flight-budget 402 (detected by the caller from the response
    body) is retained as retriable with its provider metadata so callers can
    distinguish the two 402 meanings, matching OpenRouter's documented error
    behavior. Malformed provider bodies (non-JSON, non-object) are content
    failures: never retried as transport, they become repair revisions.
    """
    del body_text  # retained for caller-side evidence; classification uses status/type
    message = " ".join(str(exc or type(exc).__name__).split())[:500]
    detail: dict[str, Any] = {}
    if status_code is not None:
        detail["status_code"] = int(status_code)
    if retry_after_seconds is not None:
        detail["retry_after_seconds"] = float(retry_after_seconds)
    if status_code is not None:
        if status_code in AUTH_HTTP_STATUSES:
            return TransportFailure("auth", message, status_code, None, detail)
        if status_code == 402:
            if openrouter_in_flight_402:
                detail["openrouter_402_in_flight"] = True
                return TransportFailure(
                    "retriable", message, status_code, retry_after_seconds, detail
                )
            return TransportFailure("credit", message, status_code, None, detail)
        if status_code in TRANSPORT_RETRIABLE_HTTP_STATUSES:
            return TransportFailure("retriable", message, status_code, retry_after_seconds, detail)
        return TransportFailure("provider", message, status_code, None, detail)
    lowered = message.lower()
    if "timeout" in lowered or "timed out" in lowered:
        return TransportFailure("retriable", message, None, None, detail)
    # Transport-scoped no-status failures (connection reset, DNS, stream
    # drop) are retriable; arbitrary programming or configuration errors
    # never reach this function — the ledger only classifies
    # ``ProviderTransportError`` instances raised by the HTTP layer.
    return TransportFailure("retriable", message, None, None, detail)


@dataclass(frozen=True, slots=True)
class TransportRetryPolicy:
    """Frozen transport allowance: 1 dispatch + 5 retries, delays 2..60s.

    The allowance deadline is absolute (``time.time`` based) so it survives
    process restarts; backoff waits inside a live process use monotonic time.
    ``allowance_deadline_seconds`` is a floor: a longer request timeout widens
    the allowance so every attempt still fits. An operator Continue from a
    paused or interrupted run renews the deadline but never the attempt count.
    Jitter draws from a caller-provided deterministic source so retry timing
    never consumes scientific RNG streams.
    """

    max_attempts: int = 6
    delays_seconds: tuple[float, ...] = (2.0, 5.0, 15.0, 30.0, 60.0)
    jitter_seconds: float = 0.5
    allowance_deadline_seconds: float = 900.0  # 15 minutes per allowance

    def allowance_seconds_for(self, timeout: float) -> float:
        """Allowance long enough for every attempt at this request timeout."""
        return max(
            self.allowance_deadline_seconds,
            self.max_attempts * float(timeout)
            + sum(self.delays_seconds)
            + self.max_attempts * self.jitter_seconds,
        )

    def delay_for_retry(self, retry_index: int, jitter_source: Any = None) -> float:
        base = self.delays_seconds[min(retry_index, len(self.delays_seconds) - 1)]
        if self.jitter_seconds <= 0:
            return base
        draw = jitter_source.random() if jitter_source is not None else 0.5
        return base + (draw * 2.0 - 1.0) * self.jitter_seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_attempts": self.max_attempts,
            "delays_seconds": list(self.delays_seconds),
            "jitter_seconds": self.jitter_seconds,
            "allowance_deadline_seconds": self.allowance_deadline_seconds,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TransportRetryPolicy":
        return cls(
            max_attempts=int(payload["max_attempts"]),
            delays_seconds=tuple(float(v) for v in payload["delays_seconds"]),
            jitter_seconds=float(payload["jitter_seconds"]),
            allowance_deadline_seconds=float(payload["allowance_deadline_seconds"]),
        )


CONTENT_REPAIR_MAX_REVISIONS = 2  # initial generation + two repairs per logical stage


__all__ = [
    "AUTH_HTTP_STATUSES",
    "CONTENT_REPAIR_MAX_REVISIONS",
    "NeedsAttentionError",
    "ProviderSuspension",
    "SimulationComplete",
    "StateIntegrityError",
    "TransportFailure",
    "TransportRetryPolicy",
    "TRANSPORT_RETRIABLE_HTTP_STATUSES",
    "UnsupportedRestoreContractError",
    "classify_transport_failure",
]


def halt_content_exhausted(llm: Any, stage: str, message: str) -> None:
    """Keep exhausted schema repairs out of the simulated failure/no-action path."""
    if getattr(llm, "continuation_wrapped", False):
        raise NeedsAttentionError("content_repair", message,
                                  {"stage": stage, "max_revisions": CONTENT_REPAIR_MAX_REVISIONS})
