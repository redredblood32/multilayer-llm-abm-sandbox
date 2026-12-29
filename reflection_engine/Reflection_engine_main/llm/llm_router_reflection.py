"""Reflection-owned provider router with the simulation catalogue semantics."""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import sys
from typing import Any, Callable

import httpx
import requests

try:
    import simulation_engine  # noqa: F401
except ModuleNotFoundError:  # Repository-root execution exposes it as sim.simulation_engine.
    from sim import simulation_engine as _simulation_engine

    sys.modules.setdefault("simulation_engine", _simulation_engine)

from simulation_engine.llm.llm_router_sim_engine import (
    SimulationEngineLLMRouter,
    SimulationEngineOllamaProvider,
    SimulationEngineOpenAIProvider,
    SimulationEngineOpenRouterProvider,
)
from simulation_engine.llm import llm_router_sim_engine as _sim_llm_router

from . import final_answer_boundary as reflection_boundary
from .llm_model_capabilities_reflection import (
    coerce_reflection_llm_descriptor,
    validate_reflection_llm_descriptor,
)


REFLECTION_PROVIDER_CONFIG_DIR = Path(__file__).resolve().parents[2] / "llm API"


class ReflectionProviderHTTPError(RuntimeError):
    """Sanitized provider failure with structured retry metadata."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        retry_after_seconds: float | None = None,
        context_length_exceeded: bool = False,
    ) -> None:
        self.context_length_exceeded = bool(context_length_exceeded)
        self.status_code = int(status_code)
        self.retry_after_seconds = retry_after_seconds
        self.retryable = self.status_code in {408, 429} or self.status_code >= 500
        super().__init__(message)


class ReflectionProviderTransportError(RuntimeError):
    """Retryable timeout or network transport failure."""

    retryable = True


def _retry_after_seconds(value: str | None) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return max(0.0, min(300.0, float(text)))
    except ValueError:
        pass
    try:
        target = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if target.tzinfo is None:
        target = target.replace(tzinfo=timezone.utc)
    return max(
        0.0,
        min(
            300.0,
            (target - datetime.now(timezone.utc)).total_seconds(),
        ),
    )


def provider_http_error(provider: str, response: Any) -> ReflectionProviderHTTPError:
    """Retain only safe structured metadata, never the provider's raw error body."""
    context_rejected = False
    configuration_error = False
    if response.status_code == 400:
        try:
            body = response.json()
            error = body.get("error", {}) if isinstance(body, dict) else {}
            if isinstance(error, dict):
                description = f"{error.get('code', '')} {error.get('message', '')}".lower()
                configuration_error = any(marker in description for marker in (
                    "invalid model", "invalid_model", "model not found", "unsupported model",
                    "unknown model", "invalid parameter", "unsupported parameter", "encoding_format",
                    "invalid dimensions", "no endpoints", "not a valid model",
                ))
                context_rejected = any(marker in description for marker in (
                    "context length", "context_length", "maximum context", "max context",
                    "too many tokens", "prompt is too long", "request too large",
                ))
        except (ValueError, TypeError):
            pass
    failure = ReflectionProviderHTTPError(
        f"{provider} HTTP {response.status_code}", status_code=response.status_code,
        retry_after_seconds=_retry_after_seconds(response.headers.get("Retry-After")),
        context_length_exceeded=context_rejected,
    )
    failure.configuration_error = configuration_error
    return failure


def _provider_config(config_dir: Path, provider: str) -> dict[str, Any]:
    path = config_dir / f"{provider}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing provider config file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid JSON object in {path}")
    return value


class AsyncOpenRouterReflectionSession:
    """One pooled OpenRouter HTTP session for a complete reflection run."""

    def __init__(
        self,
        configuration: Any,
        *,
        config_dir: str | Path | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        descriptor = coerce_reflection_llm_descriptor(
            configuration,
            label="Async OpenRouter session descriptor",
        )
        if descriptor["provider"] != "openrouter":
            raise ValueError(
                "Async OpenRouter session requires provider='openrouter'"
            )
        self.descriptor = descriptor
        self.config_dir = (
            Path(config_dir)
            if config_dir is not None
            else REFLECTION_PROVIDER_CONFIG_DIR
        )
        self.provider = ReflectionOpenRouterProvider(
            model=descriptor["model"],
            config=_provider_config(self.config_dir, "openrouter"),
            request_timeout=int(descriptor["timeout"]),
        )
        self.transport = transport
        self._client: httpx.AsyncClient | None = None
        self.last_response_package: dict[str, Any] = {}
        self.closed = False

    async def __aenter__(self) -> "AsyncOpenRouterReflectionSession":
        concurrency = int(self.descriptor["concurrent_requests"])
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(float(self.descriptor["timeout"])),
            limits=httpx.Limits(
                max_connections=concurrency,
                max_keepalive_connections=concurrency,
            ),
            transport=self.transport,
        )
        self.closed = False
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        if self._client is not None:
            await self._client.aclose()
        self._client = None
        self.closed = True

    async def generate(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> str:
        if self._client is None:
            raise RuntimeError("Async OpenRouter session is not open")
        options = copy_request_kwargs(
            self.descriptor["request_kwargs"],
            request_kwargs,
        )
        payload, timeout, boundary = self.provider._prepare_call(
            prompt,
            system_message=system_message,
            request_kwargs=options,
        )
        try:
            response = await self._client.post(
                self.provider.url,
                headers=self.provider._headers(),
                json=payload,
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            sanitized = _sim_llm_router._sanitize_error_text(
                exc,
                (self.provider.api_key,),
            )
            raise ReflectionProviderTransportError(
                f"OpenRouter request failed: {sanitized}"
            ) from exc

        if response.status_code >= 400:
            raise provider_http_error("OpenRouter", response)
        try:
            body = response.json()
        except ValueError as exc:
            raise ReflectionProviderTransportError(
                "OpenRouter returned a non-JSON response"
            ) from exc
        if not isinstance(body, dict):
            raise ReflectionProviderTransportError(
                "OpenRouter returned JSON that is not an object"
            )
        try:
            package = self.provider._finish_package(body, payload, boundary)
        except reflection_boundary.FinalAnswerBoundaryError:
            # The provider records the rejected raw response before raising.
            # Preserve that package on the pooled session so callers can inspect
            # the failure without exposing the raw deliberation as task output.
            self.last_response_package = dict(self.provider.last_response_package)
            raise
        self.last_response_package = dict(package)
        return str(package.get("content", ""))


class ReflectionLLMRouter(SimulationEngineLLMRouter):
    """Route reflection calls using credentials owned by reflection.

    The provider adapters are shared with the simulation stack so reasoning
    translation and structured-output handling cannot drift. Only the
    credential directory and configuration contract are reflection-owned.
    """

    DEFAULT_CONFIG_DIR = REFLECTION_PROVIDER_CONFIG_DIR
    # Copied mapping: reflection routes OpenRouter through its boundary-owning
    # subclass without mutating the simulation provider mapping.
    PROVIDER_CLASSES = {
        **SimulationEngineLLMRouter.PROVIDER_CLASSES,
        "openrouter": None,  # replaced below once ReflectionOpenRouterProvider exists
    }

    def bind_descriptor(self, descriptor: Any) -> Any:
        normalized = validate_reflection_llm_descriptor(descriptor)
        self.request_timeout = int(normalized["timeout"])
        return self.bind_provider(normalized["provider"], normalized["model"])

    def route_configuration(
        self,
        configuration: Any,
        *,
        system_message: str = "",
    ):
        descriptor = coerce_reflection_llm_descriptor(
            configuration,
            label="Reflection routed descriptor",
        )
        self.request_timeout = int(descriptor["timeout"])
        return self.route(
            descriptor["provider"],
            descriptor["model"],
            system_message=system_message,
            request_kwargs=descriptor["request_kwargs"],
        )

    def route_configuration_async(
        self,
        configuration: Any,
        *,
        system_message: str = "",
    ):
        descriptor = coerce_reflection_llm_descriptor(
            configuration,
            label="Reflection routed descriptor",
        )
        self.request_timeout = int(descriptor["timeout"])
        return self.route_async(
            descriptor["provider"],
            descriptor["model"],
            system_message=system_message,
            request_kwargs=descriptor["request_kwargs"],
        )


class LockedReflectionLLMClient:
    """Compatibility client bound to one validated reflection descriptor."""

    def __init__(
        self,
        configuration: Any,
        *,
        config_dir: str | Path | None = None,
        request_timeout: int | None = None,
    ) -> None:
        self.descriptor = coerce_reflection_llm_descriptor(configuration)
        self.router = ReflectionLLMRouter(
            config_dir=config_dir,
            request_timeout=int(request_timeout or self.descriptor["timeout"]),
        )
        self.provider_client = self.router.bind_descriptor(self.descriptor)

    @property
    def last_request_package(self) -> dict[str, Any]:
        return getattr(self.provider_client, "last_request_package", {})

    @property
    def last_response_package(self) -> dict[str, Any]:
        return getattr(self.provider_client, "last_response_package", {})

    def generate(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> str:
        options = copy_request_kwargs(
            self.descriptor["request_kwargs"],
            request_kwargs,
        )
        return self.provider_client.generate(
            prompt,
            system_message=system_message,
            request_kwargs=options,
        )

    def route(
        self,
        provider: str = "",
        model: str = "",
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> Callable[[Any], str]:
        if provider and str(provider).strip().lower() != self.descriptor["provider"]:
            raise ValueError("Locked reflection provider cannot be overridden")
        if model and str(model).strip() != self.descriptor["model"]:
            raise ValueError("Locked reflection model cannot be overridden")
        options = copy_request_kwargs(
            self.descriptor["request_kwargs"],
            request_kwargs,
        )
        return self.router.route(
            self.descriptor["provider"],
            self.descriptor["model"],
            system_message=system_message,
            request_kwargs=options,
        )

    def route_async(
        self,
        provider: str = "",
        model: str = "",
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ):
        if provider and str(provider).strip().lower() != self.descriptor["provider"]:
            raise ValueError("Locked reflection provider cannot be overridden")
        if model and str(model).strip() != self.descriptor["model"]:
            raise ValueError("Locked reflection model cannot be overridden")
        options = copy_request_kwargs(
            self.descriptor["request_kwargs"],
            request_kwargs,
        )
        return self.router.route_async(
            self.descriptor["provider"],
            self.descriptor["model"],
            system_message=system_message,
            request_kwargs=options,
        )

    def open_async_session(
        self,
        *,
        config_dir: str | Path | None = None,
    ) -> AsyncOpenRouterReflectionSession:
        return AsyncOpenRouterReflectionSession(
            self.descriptor,
            config_dir=config_dir,
        )


def copy_request_kwargs(
    defaults: dict[str, Any],
    overrides: dict[str, Any] | None,
) -> dict[str, Any]:
    merged = dict(defaults)
    merged.update(dict(overrides or {}))
    return merged


def _post_reflection_json(provider, url, headers, payload, timeout):
    """Retain HTTP metadata without changing the shared simulation adapters."""
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise ReflectionProviderTransportError(f"{provider} transport failed") from exc
    if response.status_code >= 400:
        raise provider_http_error(provider, response)
    try:
        body = response.json()
    except ValueError as exc:
        raise ReflectionProviderTransportError(f"{provider} returned non-JSON data") from exc
    if not isinstance(body, dict):
        raise ReflectionProviderTransportError(f"{provider} returned a non-object response")
    return body


class ReflectionOpenAIProvider(SimulationEngineOpenAIProvider):
    def generate(self, prompt, *, system_message="", request_kwargs=None, on_text_delta=None):
        if on_text_delta is not None:
            return super().generate(prompt, system_message=system_message, request_kwargs=request_kwargs, on_text_delta=on_text_delta)
        payload, timeout = self._payload(prompt, system_message=system_message, request_kwargs=request_kwargs)
        return _sim_llm_router._extract_content(_post_reflection_json("OpenAI", self.url, self._headers(), payload, timeout))


class ReflectionOllamaProvider(SimulationEngineOllamaProvider):
    def generate(self, prompt, *, system_message="", request_kwargs=None, on_text_delta=None):
        if on_text_delta is not None:
            return super().generate(prompt, system_message=system_message, request_kwargs=request_kwargs, on_text_delta=on_text_delta)
        payload, timeout = self._payload(prompt, system_message=system_message, request_kwargs=request_kwargs)
        return self._content(_post_reflection_json("Ollama", self.url, self._headers(), payload, timeout))


class ReflectionOpenRouterProvider(SimulationEngineOpenRouterProvider):
    """OpenRouter adapter selecting the reflection-owned boundary module."""

    BOUNDARY_MODULE = reflection_boundary

    def generate(self, prompt, *, system_message="", request_kwargs=None, on_text_delta=None):
        if on_text_delta is not None:
            return super().generate(prompt, system_message=system_message, request_kwargs=request_kwargs, on_text_delta=on_text_delta)
        payload, timeout, boundary = self._prepare_call(prompt, system_message=system_message, request_kwargs=request_kwargs)
        self.last_response_package = {}
        self._record_request(payload)
        return self._finish(_post_reflection_json("OpenRouter", self.url, self._headers(), payload, timeout), payload, boundary)


ReflectionLLMRouter.PROVIDER_CLASSES.update({
    "openrouter": ReflectionOpenRouterProvider,
    "openai": ReflectionOpenAIProvider,
    "ollama": ReflectionOllamaProvider,
})
LLMrouter = ReflectionLLMRouter


__all__ = [
    "AsyncOpenRouterReflectionSession",
    "LLMrouter",
    "LockedReflectionLLMClient",
    "REFLECTION_PROVIDER_CONFIG_DIR",
    "ReflectionLLMRouter",
    "ReflectionOllamaProvider",
    "ReflectionOpenAIProvider",
    "ReflectionOpenRouterProvider",
    "ReflectionProviderHTTPError",
    "ReflectionProviderTransportError",
]
