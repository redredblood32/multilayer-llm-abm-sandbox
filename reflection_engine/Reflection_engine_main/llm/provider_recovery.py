"""Attempt-scoped provider policy, independent of semantic repair budgets."""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import inspect
import time
from typing import Callable, Any

import httpx
import requests

from reflection_engine.Reflection_engine_main.reflection_failure import ReflectionFailure, ReflectionFailureError


@dataclass(frozen=True)
class ProviderFailure:
    code: str
    transient: bool
    recoverable: bool
    status: int | None = None
    retry_after: float | None = None


class ProviderPaused(ReflectionFailureError):
    """No more requests may start in this attempt; validated work is retained."""


def classify_provider_failure(error: BaseException) -> ProviderFailure | None:
    from .llm_router_reflection import ReflectionProviderTransportError
    cause = error
    seen = set()
    while getattr(cause, 'cause', None) is not None and id(cause) not in seen:
        seen.add(id(cause))
        cause = cause.cause
    if isinstance(cause, ReflectionFailureError):
        raise cause
    response = getattr(cause, 'response', None)
    status = getattr(cause, 'status_code', None) or getattr(response, 'status_code', None)
    retry_after = getattr(cause, 'retry_after_seconds', None)
    if retry_after is None and response is not None:
        retry_after = response.headers.get('Retry-After')
    try:
        retry_after = max(0.0, min(300.0, float(retry_after))) if retry_after is not None else None
    except (TypeError, ValueError):
        retry_after = None
    if status is not None:
        status = int(status)
        if status == 402:
            return ProviderFailure('provider_credit_limit', False, True, status, retry_after)
        if status in {401, 403}:
            return ProviderFailure('provider_access_denied', False, True, status, retry_after)
        if status in {408, 429} or status >= 500:
            return ProviderFailure('provider_unavailable', True, True, status, retry_after)
        # Context overflow retains the consolidator's existing replan path.
        if status == 400 and getattr(cause, 'context_length_exceeded', False):
            return None
        return ProviderFailure('provider_request_invalid', False, False, status, retry_after)
    if isinstance(cause, (TimeoutError, ConnectionError, httpx.TransportError,
                          requests.Timeout, requests.ConnectionError, ReflectionProviderTransportError)):
        return ProviderFailure('provider_unavailable', True, True)
    return None


class ProviderGate:
    def __init__(self):
        self.failure: ReflectionFailure | None = None

    def check(self):
        if self.failure is not None:
            raise ProviderPaused(self.failure)

    def pause(self, reason: ProviderFailure, stage: str):
        if self.failure is None:
            from reflection_engine.Reflection_engine_main.reflection_failure import failure_ui_copy
            self.failure = ReflectionFailure(
                code=reason.code,
                phase='decomposition' if stage == 'atomic' else 'consolidation',
                recoverable=reason.recoverable,
                user_message=failure_ui_copy(reason.code)[1],
                technical_detail=f'provider_status={reason.status}' if reason.status else reason.code,
            )
        self.check()


_current_gate: ContextVar[ProviderGate | None] = ContextVar('reflection_provider_gate', default=None)


def provider_gate() -> ProviderGate:
    return _current_gate.get() or ProviderGate()


def provider_attempt(function):
    """Share one gate across tasks/threads, but never across execution attempts."""
    if inspect.iscoroutinefunction(function):
        @wraps(function)
        async def asynchronous(*args, **kwargs):
            token = _current_gate.set(_current_gate.get() or ProviderGate())
            try:
                return await function(*args, **kwargs)
            finally:
                _current_gate.reset(token)
        return asynchronous
    @wraps(function)
    def synchronous(*args, **kwargs):
        token = _current_gate.set(_current_gate.get() or ProviderGate())
        try:
            return function(*args, **kwargs)
        finally:
            _current_gate.reset(token)
    return synchronous


def call_provider(operation: Callable[[], Any], *, stage: str):
    gate = provider_gate()
    for attempt in range(3):
        gate.check()
        try:
            return operation()
        except Exception as error:
            reason = classify_provider_failure(error)
            if reason is None:
                raise
            if not reason.transient or attempt == 2:
                gate.pause(reason, stage)
            time.sleep(max(attempt + 1, reason.retry_after or 0))


async def gather_settled(*operations):
    """Do not close sessions or the execution lease while sibling work is writing."""
    results = await asyncio.gather(*operations, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results
