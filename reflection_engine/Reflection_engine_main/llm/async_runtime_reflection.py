"""Bounded async execution primitives for reflection LLM requests."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
import inspect
import time

from .provider_recovery import ProviderPaused, classify_provider_failure, provider_gate
from typing import Any, Awaitable, Callable

from reflection_engine.Reflection_engine_main.terminal_logger import (
    ReflectionTerminalLogger,
    coerce_terminal_logger,
    error_fields,
)


@dataclass(frozen=True)
class AsyncRequestMetrics:
    queue_wait_ms: float
    request_duration_ms: float
    active_requests: int
    request_id: str = ""
    requests_submitted: int = 0
    requests_returned: int = 0
    requests_succeeded: int = 0
    request_attempts_failed: int = 0
    queued_requests: int = 0
    max_active_requests: int = 0


class AsyncInvocationError(RuntimeError):
    """Attach bounded-execution timing to a failed provider invocation."""

    def __init__(self, cause: Exception, metrics: AsyncRequestMetrics):
        self.cause = cause
        self.metrics = metrics
        super().__init__(str(cause))


class AsyncRequestLimiter:
    """One fair semaphore shared by every request in one reflection stage."""

    def __init__(
        self,
        limit: int,
        *,
        terminal_logger: ReflectionTerminalLogger | None = None,
    ):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("Async request limit must be a positive integer")
        self.provider_gate = provider_gate()
        self.limit = limit
        self._semaphore = asyncio.Semaphore(limit)
        self._active_requests = 0
        self._queued_requests = 0
        self.max_active_requests = 0
        self.requests_enqueued = 0
        self.requests_submitted = 0
        self.requests_returned = 0
        self.requests_succeeded = 0
        self.request_attempts_failed = 0
        self.retries = 0
        self.terminal_logger = coerce_terminal_logger(terminal_logger)

    async def invoke(self, operation, *, request_context=None):
        stage = str((request_context or {}).get("stage") or "consolidation")
        for attempt in range(3):
            self.provider_gate.check()
            try:
                return await self._invoke_once(operation, request_context=request_context)
            except ProviderPaused:
                raise
            except Exception as error:
                reason = classify_provider_failure(error)
                if reason is None:
                    raise
                if not reason.transient or attempt == 2:
                    self.provider_gate.pause(reason, stage)
                self.record_retry()
                await asyncio.sleep(max(attempt + 1, reason.retry_after or 0))

    async def _invoke_once(
        self,
        operation: Callable[[], Awaitable[Any] | Any],
        *,
        request_context: dict[str, Any] | None = None,
    ) -> tuple[Any, AsyncRequestMetrics]:
        context = dict(request_context or {})
        request_id = str(context.pop("request_id", "") or self.terminal_logger.next_request_id())
        self.requests_enqueued += 1
        self._queued_requests += 1
        queued_at = time.perf_counter()
        self.terminal_logger.async_channel.debug(
            "request_enqueued",
            request_id=request_id,
            enqueued=self.requests_enqueued,
            queued=self._queued_requests,
            active=self._active_requests,
            **context,
        )
        async with self._semaphore:
            started_at = time.perf_counter()
            self._queued_requests -= 1
            self.provider_gate.check()
            self._active_requests += 1
            self.requests_submitted += 1
            self.max_active_requests = max(
                self.max_active_requests,
                self._active_requests,
            )
            active = self._active_requests
            self.terminal_logger.async_channel.debug(
                "request_started",
                request_id=request_id,
                submitted=self.requests_submitted,
                queued=self._queued_requests,
                active=f"{active}/{self.limit}",
                **context,
            )
            try:
                value = operation()
                if inspect.isawaitable(value):
                    value = await value
            except Exception as exc:
                finished_at = time.perf_counter()
                self.request_attempts_failed += 1
                metrics = AsyncRequestMetrics(
                    queue_wait_ms=max(0.0, (started_at - queued_at) * 1000.0),
                    request_duration_ms=max(
                        0.0, (finished_at - started_at) * 1000.0
                    ),
                    active_requests=active,
                    request_id=request_id,
                    requests_submitted=self.requests_submitted,
                    requests_returned=self.requests_returned,
                    requests_succeeded=self.requests_succeeded,
                    request_attempts_failed=self.request_attempts_failed,
                    queued_requests=self._queued_requests,
                    max_active_requests=self.max_active_requests,
                )
                self.terminal_logger.async_channel.warn(
                    "request_transport_failed",
                    request_id=request_id,
                    result="failure",
                    submitted=self.requests_submitted,
                    failed_attempts=self.request_attempts_failed,
                    queued=self._queued_requests,
                    active=active,
                    queue_wait_ms=round(metrics.queue_wait_ms, 3),
                    duration_ms=round(metrics.request_duration_ms, 3),
                    **context,
                    **error_fields(exc),
                )
                raise AsyncInvocationError(exc, metrics) from exc
            finally:
                self._active_requests -= 1
            finished_at = time.perf_counter()
            self.requests_returned += 1
            metrics = AsyncRequestMetrics(
                queue_wait_ms=max(0.0, (started_at - queued_at) * 1000.0),
                request_duration_ms=max(
                    0.0, (finished_at - started_at) * 1000.0
                ),
                active_requests=active,
                request_id=request_id,
                requests_submitted=self.requests_submitted,
                requests_returned=self.requests_returned,
                requests_succeeded=self.requests_succeeded,
                request_attempts_failed=self.request_attempts_failed,
                queued_requests=self._queued_requests,
                max_active_requests=self.max_active_requests,
            )
            self.terminal_logger.async_channel.debug(
                "request_returned",
                request_id=request_id,
                result="received",
                submitted=self.requests_submitted,
                returned=self.requests_returned,
                failed_attempts=self.request_attempts_failed,
                queued=self._queued_requests,
                active=self._active_requests,
                max_active=self.max_active_requests,
                queue_wait_ms=round(metrics.queue_wait_ms, 3),
                duration_ms=round(metrics.request_duration_ms, 3),
                **context,
            )
            return value, metrics

    def record_result(self, *, success: bool) -> None:
        """Record caller-side response validation for one returned attempt."""

        if success:
            self.requests_succeeded += 1
        else:
            self.request_attempts_failed += 1

    def record_retry(self) -> None:
        self.retries += 1

    def snapshot(self) -> dict[str, int]:
        return {
            "requests_enqueued": self.requests_enqueued,
            "requests_submitted": self.requests_submitted,
            "requests_returned": self.requests_returned,
            "requests_succeeded": self.requests_succeeded,
            "request_attempts_failed": self.request_attempts_failed,
            "retries": self.retries,
            "queued": self._queued_requests,
            "active": self._active_requests,
            "max_active": self.max_active_requests,
        }


def reflection_role_descriptor(
    options: dict[str, Any],
    role: str,
) -> dict[str, Any] | None:
    """Return one role's descriptor from orchestrator options, if present."""

    configuration = options.get("llm_configuration")
    if not isinstance(configuration, dict):
        return None
    descriptor = configuration.get(role)
    return descriptor if isinstance(descriptor, dict) else None


def reflection_async_execution_enabled(options: dict[str, Any]) -> bool:
    """Return whether one Reflection run should use its async boundary."""

    from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
        REFLECTION_LLM_ROLES,
    )

    if any(
        (reflection_role_descriptor(options, role) or {}).get("provider")
        == "openrouter"
        for role in REFLECTION_LLM_ROLES
    ):
        return True
    consolidation = reflection_role_descriptor(options, "consolidation") or {}
    if (
        consolidation.get("provider") == "ollama"
        and not callable(options.get("semantic_embedding_callable"))
    ):
        # Ollama chat remains single-request, but the mandatory embedding
        # boundary uses the async batch transport.
        return True
    return any(
        _is_async_callable(options.get(name))
        for name in (
            "atomic_batch_labeler",
            "atomic_labeler",
            "hierarchical_llm",
        )
    )


def reflection_role_concurrency(options: dict[str, Any], role: str) -> int:
    """Resolve the validated request ceiling for one reflection stage."""

    descriptor = reflection_role_descriptor(options, role)
    if (
        isinstance(descriptor, dict)
        and descriptor.get("provider") == "openrouter"
    ):
        return int(descriptor["concurrent_requests"])
    return 1


def _is_async_callable(value: Any) -> bool:
    if inspect.iscoroutinefunction(value):
        return True
    call = getattr(value, "__call__", None)
    return inspect.iscoroutinefunction(call)


@asynccontextmanager
async def open_reflection_async_sessions(options: dict[str, Any]):
    """Open one pooled OpenRouter session per network-bound reflection role.

    Yields role chat sessions plus ``semantic_embedding``. Chat roles get a
    pooled session only for OpenRouter; the hidden embedding stage gets a
    provider-matched OpenRouter or Ollama session unless it is injected.
    """

    from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
        REFLECTION_LLM_ROLES,
    )
    from reflection_engine.Reflection_engine_main.llm.llm_router_reflection import (
        AsyncOpenRouterReflectionSession,
    )

    overridden = {
        "signal_decomposition": callable(
            options.get("atomic_batch_labeler")
        )
        or callable(options.get("atomic_labeler")),
        "consolidation": callable(options.get("hierarchical_llm")),
    }
    sessions: dict[str, Any] = {role: None for role in REFLECTION_LLM_ROLES}
    sessions["semantic_embedding"] = None
    stack = AsyncExitStack()
    try:
        for role in ("signal_decomposition", "consolidation"):
            descriptor = reflection_role_descriptor(options, role)
            if overridden[role] or not isinstance(descriptor, dict):
                continue
            if descriptor.get("provider") != "openrouter":
                continue
            sessions[role] = await stack.enter_async_context(
                AsyncOpenRouterReflectionSession(
                    descriptor,
                    config_dir=options.get("config_dir"),
                    transport=options.get("_async_transport"),
                )
            )
        if not callable(options.get("semantic_embedding_callable")):
            descriptor = reflection_role_descriptor(options, "consolidation")
            if (
                isinstance(descriptor, dict)
                and descriptor.get("provider") in {"openrouter", "ollama"}
            ):
                from reflection_engine.Reflection_engine_main.processing.semantic_similarity_merge import (
                    open_qwen_embedding_session,
                )

                sessions["semantic_embedding"] = await stack.enter_async_context(
                    open_qwen_embedding_session(options)
                )
        yield sessions
    finally:
        await stack.aclose()


async def notify_progress(
    callback: Callable[[dict[str, Any]], Any] | None,
    event: dict[str, Any],
) -> None:
    if callback is None:
        return
    result = callback(dict(event))
    if inspect.isawaitable(result):
        await result


def async_retry_delays(
    options: dict[str, Any] | None,
) -> tuple[float, float, float]:
    """Return delays before attempts one through three."""

    value = (
        options.get("async_retry_delays_seconds")
        if isinstance(options, dict)
        else None
    )
    if value is None:
        return (0.0, 1.0, 2.0)
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(
            "async_retry_delays_seconds must contain exactly three delays"
        )
    delays = tuple(float(item) for item in value)
    if any(item < 0 for item in delays):
        raise ValueError("async retry delays cannot be negative")
    return delays  # type: ignore[return-value]


def provider_retry_after_seconds(error: Exception) -> float | None:
    cause = error.cause if isinstance(error, AsyncInvocationError) else error
    value = getattr(cause, "retry_after_seconds", None)
    if value is None:
        return None
    try:
        return max(0.0, min(300.0, float(value)))
    except (TypeError, ValueError):
        return None


def merged_limiter_snapshots(*snapshots: dict[str, Any]) -> dict[str, int]:
    """Combine per-stage limiter snapshots into one run-level view."""

    merged: dict[str, int] = {}
    for snapshot in snapshots:
        for key, value in snapshot.items():
            if key == "max_active":
                merged[key] = max(merged.get(key, 0), int(value))
            else:
                merged[key] = merged.get(key, 0) + int(value)
    return merged


def invocation_metrics(error: Exception) -> AsyncRequestMetrics:
    if isinstance(error, AsyncInvocationError):
        return error.metrics
    return AsyncRequestMetrics(0.0, 0.0, 0)


__all__ = [
    "AsyncInvocationError",
    "AsyncRequestLimiter",
    "AsyncRequestMetrics",
    "async_retry_delays",
    "invocation_metrics",
    "merged_limiter_snapshots",
    "notify_progress",
    "open_reflection_async_sessions",
    "provider_retry_after_seconds",
    "reflection_async_execution_enabled",
    "reflection_role_concurrency",
    "reflection_role_descriptor",
]
