"""Prepared-request transport: exact-byte dispatch with typed outcomes.

Resumable runs journal the final adapter-prepared request bytes and parse the
stored raw response with the original boundary markers. This module splits
one provider call into three durable stages:

    prepare(prompt, ...)  -> PreparedRequest   (exact payload bytes + parser context)
    dispatch(prepared)    -> raw response data (typed transport errors)
    parse(prepared, data) -> response package  (boundary extraction, forced tool)

The legacy ``generate()`` path in :mod:`simulation_engine.llm.llm_router_sim_engine`
is untouched; only continuation-mode runs use this transport. Non-secret
request artifacts are persisted; Authorization headers are rebuilt at
dispatch time and never journaled.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

import requests

from simulation_engine.llm import final_answer_boundary as sim_engine_boundary
from simulation_engine.llm.final_answer_boundary import Boundary
from simulation_engine.llm.llm_router_sim_engine import (
    SimulationEngineOpenAIProvider,
    SimulationEngineOllamaProvider,
    SimulationEngineOpenRouterProvider,
    _checked_json_response,
    _enforce_forced_tool,
    _extract_response_package,
    _forced_tool_name,
    _sanitize_error_text,
    _stream_payload,
)


class ProviderTransportError(RuntimeError):
    """One failed provider transport attempt with classification metadata.

    Deliberately a ``RuntimeError`` so legacy catch sites behave exactly as
    before; continuation code reads the typed fields instead of parsing text.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
        body_text: str | None = None,
        openrouter_in_flight_402: bool = False,
        origin: str = "transport",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        self.body_text = body_text[:4000] if body_text is not None else None
        self.openrouter_in_flight_402 = openrouter_in_flight_402
        # ``transport`` errors originate from the HTTP/network layer and are
        # the only family eligible for transport retry. Any other origin
        # (e.g. a recorded-transport contract error) is deterministic and
        # must never enter a transport retry loop.
        self.origin = str(origin)


@dataclass(frozen=True, slots=True)
class PreparedRequest:
    """One final adapter-prepared request with its parser context."""

    provider: str
    url: str
    payload: dict[str, Any]
    payload_bytes: bytes
    model: str
    system_message: str
    request_kwargs: dict[str, Any]
    timeout: int
    forced_tool: str
    boundary_context: dict[str, Any] | None = None

    @property
    def payload_sha256(self) -> str:
        import hashlib

        return hashlib.sha256(self.payload_bytes).hexdigest()

    def boundary(self) -> Boundary | None:
        context = self.boundary_context
        if not context:
            return None
        if context.get("policy") != sim_engine_boundary.POLICY:
            raise ValueError(f"Unsupported boundary policy: {context.get('policy')!r}")
        return Boundary(start=str(context["start"]), end=str(context["end"]))


@dataclass(slots=True)
class DispatchResult:
    data: dict[str, Any]
    status_code: int = 200
    raw_bytes: bytes | None = None


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    text = value.strip()
    try:
        return float(int(text))
    except ValueError:
        pass
    try:
        when = datetime.strptime(text, "%a, %d %b %Y %H:%M:%S %Z").replace(tzinfo=timezone.utc)
        delta = when - datetime.now(timezone.utc)
        return max(0.0, float(delta.total_seconds()))
    except (ValueError, TypeError):
        return None


def _detect_in_flight_402(body_text: str | None) -> bool:
    if not body_text:
        return False
    lowered = body_text.lower()
    return "in-flight" in lowered or "inflight" in lowered or "in flight" in lowered


def _post_exact_bytes(
    url: str,
    headers: dict[str, str],
    payload_bytes: bytes,
    timeout: int,
    provider_label: str,
) -> DispatchResult:
    secrets = tuple(
        value.removeprefix("Bearer ")
        for key, value in headers.items()
        if key.casefold() == "authorization"
    )
    try:
        response = requests.post(
            url,
            headers=headers,
            data=payload_bytes,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise ProviderTransportError(
            f"{provider_label} request failed: {_sanitize_error_text(exc, secrets)}"
        ) from exc
    if response.status_code >= 400:
        snippet = _sanitize_error_text(response.text, secrets)
        raise ProviderTransportError(
            f"{provider_label} HTTP {response.status_code}: {snippet}",
            status_code=int(response.status_code),
            retry_after_seconds=_parse_retry_after(response.headers.get("Retry-After")),
            body_text=snippet,
            openrouter_in_flight_402=(
                response.status_code == 402
                and _detect_in_flight_402(response.text)
            ),
        )
    # Complete HTTP bodies cross the journal boundary before content parsing,
    # including malformed JSON. Parsing/repair belongs to the durable ledger.
    raw_bytes = response.content
    try:
        body = json.loads(raw_bytes)
    except (ValueError, UnicodeDecodeError):
        body = {}
    return DispatchResult(data=body if isinstance(body, dict) else {},
                          status_code=int(response.status_code), raw_bytes=raw_bytes)


def canonical_payload_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


class RouterPreparedTransport:
    """Prepared transport bound to one concrete provider client."""

    def __init__(self, client: Any, provider_name: str) -> None:
        self.client = client
        self.provider_name = provider_name
        self._supports_boundary = isinstance(client, SimulationEngineOpenRouterProvider)

    def prepare(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> PreparedRequest:
        client = self.client
        boundary = None
        if self._supports_boundary:
            system, options, boundary = client.BOUNDARY_MODULE.prepare_boundary(
                provider="openrouter",
                model=client.model,
                system_message=system_message,
                request_kwargs=request_kwargs,
            )
        else:
            system = system_message
            options = dict(request_kwargs or {})
        prepare_options = {"system_message": system, "request_kwargs": options}
        if self._supports_boundary:
            prepare_options["suppress_default_response_format"] = boundary is not None
        payload, timeout = client._payload(prompt, **prepare_options)
        payload = dict(payload)
        payload["stream"] = False
        if isinstance(client, SimulationEngineOllamaProvider):
            payload["stream"] = False
        if isinstance(client, SimulationEngineOpenAIProvider):
            payload["stream"] = False
        return PreparedRequest(
            provider=self.provider_name,
            url=client.url,
            payload=payload,
            payload_bytes=canonical_payload_bytes(payload),
            model=client.model,
            system_message=system,
            request_kwargs=dict(options),
            timeout=int(timeout),
            forced_tool=_forced_tool_name(payload),
            boundary_context=(
                {
                    "policy": sim_engine_boundary.POLICY,
                    "start": boundary.start,
                    "end": boundary.end,
                }
                if boundary is not None
                else None
            ),
        )

    def dispatch(self, prepared: PreparedRequest) -> DispatchResult:
        headers = self.client._headers()
        return _post_exact_bytes(
            prepared.url,
            headers,
            prepared.payload_bytes,
            prepared.timeout,
            self.provider_name,
        )

    def parse(self, prepared: PreparedRequest, data: Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(self.client, SimulationEngineOllamaProvider):
            return {"content": self.client._content(dict(data))}
        package = _extract_response_package(dict(data))
        _enforce_forced_tool(package, prepared.forced_tool)
        boundary = prepared.boundary()
        if boundary is not None:
            package.update(
                raw_content=str(package.get("content", "")),
                boundary_policy=sim_engine_boundary.POLICY,
                boundary_status="invalid",
                content="",
            )
            separated = sim_engine_boundary.extract_final_answer(
                package.get("raw_content", ""),
                boundary,
                finish_reason=package.get("finish_reason"),
            )
            package.update(
                content=separated.final_content,
                final_content=separated.final_content,
                pre_answer_content=separated.pre_answer_content,
                boundary_status="valid",
            )
        return package


class StaticPreparedTransport:
    """Deterministic recorded transport for tests and rehearsals.

    ``responses`` maps the prepared payload bytes to either a raw response
    body (``str``/``bytes``), an already-built data dict, or a
    ``ProviderTransportError`` to raise. An empty sequence marks the request
    unresolved so continuation tests can kill before the answer exists.
    """

    def __init__(
        self,
        *,
        provider_name: str = "recorded",
        model: str = "recorded-model",
        responses: Mapping[bytes, Any] | None = None,
        default_response: Any = None,
        system_message: str = "",
    ) -> None:
        self.provider_name = provider_name
        self.model = model
        self.responses: dict[bytes, Any] = dict(responses or {})
        self.default_response = default_response
        self.dispatched: list[bytes] = []
        self.system_message = system_message

    def prepare(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> PreparedRequest:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_message or self.system_message},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            **dict(request_kwargs or {}),
        }
        return PreparedRequest(
            provider=self.provider_name,
            url="recorded://localhost",
            payload=payload,
            payload_bytes=canonical_payload_bytes(payload),
            model=self.model,
            system_message=system_message or self.system_message,
            request_kwargs=dict(request_kwargs or {}),
            timeout=120,
            forced_tool="",
            boundary_context=None,
        )

    def dispatch(self, prepared: PreparedRequest) -> DispatchResult:
        self.dispatched.append(prepared.payload_bytes)
        scripted = self.responses.get(prepared.payload_bytes, self.default_response)
        if scripted is None:
            raise ProviderTransportError(
                "recorded transport: no scripted response", origin="recorded_unresolved"
            )
        if isinstance(scripted, ProviderTransportError):
            raise scripted
        if isinstance(scripted, BaseException):
            raise ProviderTransportError(
                str(scripted), origin=type(scripted).__name__
            ) from scripted
        if isinstance(scripted, (str, bytes)):
            body = scripted.encode("utf-8") if isinstance(scripted, str) else scripted
            data = json.loads(body.decode("utf-8"))
            return DispatchResult(data=data, status_code=200)
        return DispatchResult(data=dict(scripted), status_code=200)

    def parse(self, prepared: PreparedRequest, data: Mapping[str, Any]) -> dict[str, Any]:
        package = _extract_response_package(dict(data))
        _enforce_forced_tool(package, prepared.forced_tool)
        return package


__all__ = [
    "DispatchResult",
    "PreparedRequest",
    "ProviderTransportError",
    "RouterPreparedTransport",
    "StaticPreparedTransport",
    "canonical_payload_bytes",
]
