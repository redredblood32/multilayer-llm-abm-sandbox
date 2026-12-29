"""Central provider-selecting client for Reflection Engine LLM calls."""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import requests

try:
    from simulation_engine.mistral_openrouter import MISTRAL_OUTPUT_LIMITS, prepare_mistral_options
except ModuleNotFoundError:  # Legacy clients may start with only reflection_engine on sys.path.
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from sim.simulation_engine.mistral_openrouter import MISTRAL_OUTPUT_LIMITS, prepare_mistral_options

try:
    from .llm import final_answer_boundary as _boundary
except ImportError:  # direct script/module execution without package context
    from Reflection_engine_main.llm import final_answer_boundary as _boundary


DEFAULT_CONFIG_PATH = Path(__file__).with_name("llm_client_config.json")

DEFAULT_MODEL = "z-ai/glm-5.1"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_PROVIDER_ROUTING = {
    "only": ["gmicloud/fp8"],
    "order": ["gmicloud/fp8"],
    "allow_fallbacks": False,
    "require_parameters": True,
    "quantizations": ["fp8"],
}
DEFAULT_REASONING = {
    "enabled": True,
}

DEFAULT_OLLAMA_MODEL = "gpt-oss:120b-cloud"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_OLLAMA_REASONING_EFFORT = "medium"
MAX_TOKENS = 10000


@dataclass
class OpenRouterReflectionConfig:
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    timeout: int = 240
    max_tokens: int = MAX_TOKENS
    temperature: float = 0.0
    provider: dict[str, Any] | None = None
    reasoning: dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    http_referer: str = ""
    app_title: str = "Reflection Engine"
    provider_name: str = "openrouter"

    def __post_init__(self) -> None:
        mistral = self.model in MISTRAL_OUTPUT_LIMITS
        self.provider = _dict_config(
            self.provider, {} if mistral else DEFAULT_PROVIDER_ROUTING, "provider",
        )
        self.reasoning = _dict_config(
            self.reasoning, {} if mistral else DEFAULT_REASONING, "reasoning",
        )


@dataclass
class OllamaReflectionConfig:
    model: str = DEFAULT_OLLAMA_MODEL
    base_url: str = DEFAULT_OLLAMA_BASE_URL
    api_key: str = "ollama"
    timeout: int = 240
    max_tokens: int = MAX_TOKENS
    temperature: float = 0.0
    reasoning_effort: str = DEFAULT_OLLAMA_REASONING_EFFORT
    response_format: dict[str, Any] | None = None
    provider_name: str = "ollama"


def _load_openrouter_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as config_file:
        data = json.load(config_file)

    if not isinstance(data, dict):
        raise ValueError(f"LLM config must be a JSON object: {path}")

    return data


def _active_provider(raw_config: dict[str, Any]) -> str:
    return str(raw_config.get("active_provider") or "openrouter").strip().lower()


def _provider_config(raw_config: dict[str, Any], provider_name: str) -> dict[str, Any]:
    provider = str(provider_name).strip().lower()
    active_provider = raw_config.get("active_provider")
    if active_provider is None:
        if provider == "openrouter":
            return dict(raw_config)
        nested = raw_config.get(provider)
        return dict(nested) if isinstance(nested, dict) else {}

    nested = raw_config.get(provider)
    if not isinstance(nested, dict):
        raise ValueError(
            f"LLM config active_provider is set, but '{provider}' must be a JSON object."
        )
    return dict(nested)


def _normalize_base_url(value: Any, default: str = DEFAULT_BASE_URL) -> str:
    base_url = str(value or default).strip().rstrip("/")
    suffix = "/chat/completions"
    if base_url.endswith(suffix):
        base_url = base_url[: -len(suffix)]
    return base_url or default


def _dict_config(value: Any, default: dict[str, Any], field_name: str) -> dict[str, Any]:
    if value is None:
        return dict(default)
    if not isinstance(value, dict):
        raise ValueError(f"Config field '{field_name}' must be a JSON object.")
    return dict(value)


def _resolve_openrouter_api_key(config: dict[str, Any]) -> str:
    api_key = (
        os.getenv("OPENROUTER_API_KEY")
        or str(config.get("api_key", "")).strip()
        or str(config.get("apikey", "")).strip()
    )
    if not api_key:
        raise ValueError(
            "Missing OpenRouter API key. Set OPENROUTER_API_KEY or add api_key/apikey "
            f"to {DEFAULT_CONFIG_PATH}."
        )
    return api_key


def _resolve_ollama_api_key(config: dict[str, Any]) -> str:
    return (
        os.getenv("OLLAMA_API_KEY")
        or str(config.get("api_key", "")).strip()
        or str(config.get("apikey", "")).strip()
        or "ollama"
    )


def _resolve_max_tokens(
    config: dict[str, Any],
    override: int | None,
    *,
    provider_name: str,
) -> int:
    if override is not None:
        return int(override)
    if "max_tokens" not in config:
        raise ValueError(f"{provider_name} config field 'max_tokens' is required.")
    return int(config["max_tokens"])


def _extract_message_content(message: Any) -> str:
    tool_calls = (
        message.get("tool_calls")
        if isinstance(message, dict)
        else getattr(message, "tool_calls", None)
    )
    if isinstance(tool_calls, list) and tool_calls:
        first_call = tool_calls[0]
        if isinstance(first_call, dict):
            function = first_call.get("function") or {}
            arguments = (
                function.get("arguments")
                if isinstance(function, dict)
                else getattr(function, "arguments", None)
            )
        else:
            function = getattr(first_call, "function", None)
            arguments = getattr(function, "arguments", None)
        if arguments is not None:
            return str(arguments)

    content = (
        message.get("content", "")
        if isinstance(message, dict)
        else getattr(message, "content", "")
    )

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                text_parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
            elif hasattr(part, "text"):
                text_parts.append(str(part.text))
        return "".join(text_parts)

    return str(content or "")


FENCED_JSON_RESPONSE = re.compile(
    r"^\s*```(?:json)?[\t \r\n]*(?P<body>.*?)[\t \r\n]*```\s*$",
    re.IGNORECASE | re.DOTALL,
)


def _normalize_message_content(content: str) -> str:
    if not isinstance(content, str):
        return str(content or "")

    match = FENCED_JSON_RESPONSE.match(content)
    if not match:
        return content

    body = match.group("body").strip()
    if not body:
        return content

    try:
        json.loads(body)
    except json.JSONDecodeError:
        return content

    return body


class OpenRouterReflectionClient:
    """OpenRouter-backed LLM client for the Reflection Engine pipeline."""

    def __init__(self, config: OpenRouterReflectionConfig):
        self.config = config
        self.last_request_package: dict[str, Any] = {}
        self.last_response_package: dict[str, Any] = {}

    @classmethod
    def from_config(
        cls,
        *,
        config_path: str | Path | None = None,
        timeout: int | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> "OpenRouterReflectionClient":
        raw_config = _provider_config(_load_openrouter_config(config_path), "openrouter")

        config = OpenRouterReflectionConfig(
            model=str(raw_config.get("model") or DEFAULT_MODEL).strip(),
            api_key=_resolve_openrouter_api_key(raw_config),
            base_url=_normalize_base_url(raw_config.get("base_url"), DEFAULT_BASE_URL),
            timeout=int(timeout or raw_config.get("timeout") or 120),
            max_tokens=_resolve_max_tokens(
                raw_config,
                max_tokens,
                provider_name="OpenRouter",
            ),
            temperature=float(raw_config.get("temperature", 0.0) or 0.0),
            provider=raw_config.get("provider"),
            reasoning=raw_config.get("reasoning"),
            response_format=(
                response_format
                if response_format is not None
                else raw_config.get("response_format")
            ),
            http_referer=str(raw_config.get("http_referer", "")).strip(),
            app_title=str(raw_config.get("app_title", "Reflection Engine")).strip(),
        )
        return cls(config)

    def _default_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.config.http_referer:
            headers["HTTP-Referer"] = self.config.http_referer
        if self.config.app_title:
            headers["X-Title"] = self.config.app_title
            headers["X-OpenRouter-Title"] = self.config.app_title
        return headers

    def _chat_completions_url(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/chat/completions"

    def _request_headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        headers.update(self._default_headers())
        return headers

    def _boundary_messages(
        self,
        messages: list[dict[str, Any]],
        boundary: Any,
    ) -> list[dict[str, Any]]:
        """Copied message list with the boundary framing added to the system message."""
        request_messages = _copy_messages(messages)
        instruction = boundary.instruction()
        for index, message in enumerate(request_messages):
            if str(message.get("role") or "") == "system":
                copied = dict(message)
                copied["content"] = (
                    str(copied.get("content") or "").rstrip()
                    + "\n\n"
                    + instruction
                ).strip()
                request_messages[index] = copied
                return request_messages
        return [{"role": "system", "content": instruction}, *request_messages]

    def _build_request_body(
        self,
        messages: list[dict[str, Any]],
        *,
        request_kwargs: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], Any]:
        request_options = dict(request_kwargs or {})
        # Consume the local boundary option before unknown-option validation.
        boundary_policy = request_options.pop("final_answer_boundary", None)
        boundary = None
        if boundary_policy is not None:
            if boundary_policy != _boundary.POLICY:
                raise ValueError(
                    f"Unsupported final-answer policy: {boundary_policy!r}"
                )
            if self.config.model != _boundary.BOUNDARY_MODEL:
                raise ValueError(
                    "This boundary policy requires OpenRouter Hermes 4 405B"
                )
            boundary = _boundary.Boundary.create()
            messages = self._boundary_messages(messages, boundary)

        locked_keys = {"model", "provider", "stream"}
        requested_locked_keys = sorted(locked_keys.intersection(request_options))
        if requested_locked_keys:
            joined = ", ".join(requested_locked_keys)
            raise ValueError(f"Locked OpenRouter request kwargs cannot be overridden: {joined}")

        if self.config.model in MISTRAL_OUTPUT_LIMITS:
            request_options.setdefault("max_tokens", self.config.max_tokens)
            request_options.setdefault("temperature", self.config.temperature)
            request_options["provider"] = self.config.provider
            if self.config.reasoning and "reasoning_effort" not in request_options:
                request_options.setdefault("reasoning", self.config.reasoning)
            response_format = request_options.pop("response_format", self.config.response_format)
            if response_format is not None:
                request_options["response_format"] = response_format
            options = prepare_mistral_options(self.config.model, request_options)
            return {"model": self.config.model, "messages": messages, "stream": False, **options}, None

        max_tokens = int(request_options.pop("max_tokens", self.config.max_tokens))
        temperature = float(request_options.pop("temperature", self.config.temperature))
        response_format = request_options.pop(
            "response_format",
            self.config.response_format,
        )
        reasoning = request_options.pop("reasoning", self.config.reasoning)
        if reasoning is not None and not isinstance(reasoning, dict):
            raise ValueError("OpenRouter request kwarg 'reasoning' must be a dictionary.")
        if boundary is not None:
            incompatible = {
                "tools",
                "tool_choice",
                "parallel_tool_calls",
                "functions",
                "function_call",
            }
            if incompatible.intersection(request_options):
                raise ValueError("Boundary mode cannot be combined with tool options")
            if response_format not in (
                None,
                {"type": "json_object"},
            ):
                raise ValueError("Boundary mode cannot use this response_format")
            if "reasoning_effort" in request_options:
                if request_options.pop("reasoning_effort") != "on":
                    raise ValueError(
                        "Hermes boundary mode requires reasoning_effort='on'"
                    )
                reasoning = {"enabled": True}
            if reasoning is not None and reasoning.get("enabled") is False:
                raise ValueError("Boundary mode must preserve enabled reasoning")
            reasoning = {**dict(reasoning or {}), "enabled": True}
            # A JSON-object response format inherited from legacy configuration
            # is suppressed in boundary mode; the schema stays in the prompt.
            response_format = None

        request_body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "provider": dict(self.config.provider),
            "reasoning": dict(reasoning or {}),
            "stream": False,
        }
        if response_format:
            request_body["response_format"] = response_format
        _copy_supported_request_options(request_body, request_options)
        if request_options:
            unknown = ", ".join(sorted(request_options))
            raise ValueError(f"Unsupported OpenRouter request kwargs: {unknown}")
        return request_body, boundary

    def _request_audit_package(self, request_body: dict[str, Any]) -> dict[str, Any]:
        return {
            "provider_name": self.config.provider_name,
            "model": request_body["model"],
            "base_url": self.config.base_url,
            "url": self._chat_completions_url(),
            "provider": request_body["provider"],
            "reasoning": request_body["reasoning"],
            "has_reasoning": "reasoning" in request_body,
            "max_tokens": request_body.get("max_tokens"),
            "temperature": request_body.get("temperature"),
            "response_format": request_body.get("response_format"),
            "has_response_format": bool(request_body.get("response_format")),
            "tools": request_body.get("tools"),
            "tool_choice": request_body.get("tool_choice"),
            "parallel_tool_calls": request_body.get("parallel_tool_calls"),
            "has_tools": bool(request_body.get("tools")),
        }

    def _send_chat_completion(self, request_body: dict[str, Any], boundary: Any = None) -> str:
        self.last_request_package = self._request_audit_package(request_body)
        self.last_request_package["boundary_policy"] = (
            _boundary.POLICY if boundary is not None else None
        )
        self.last_response_package = {}

        response = requests.post(
            url=self._chat_completions_url(),
            headers=self._request_headers(),
            data=json.dumps(request_body),
            timeout=self.config.timeout,
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            response_text = str(getattr(response, "text", "") or "")
            detail = response_text[:1000]
            message = str(exc)
            if detail:
                message = f"{message}; OpenRouter response body: {detail}"
            raise requests.HTTPError(message, response=response) from exc
        response_payload = response.json()
        content = _response_payload_content(
            response_payload=response_payload,
            provider_name="OpenRouter",
            last_response_package=self.last_response_package,
        )
        if boundary is None:
            return content
        # Boundary extraction runs on the un-normalized content; diagnostics in
        # last_response_package are recorded before extraction so they survive
        # malformed boundaries.
        choices = (
            response_payload.get("choices")
            if isinstance(response_payload, dict)
            else None
        )
        finish_reason = (
            choices[0].get("finish_reason")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict)
            else None
        )
        raw = str(self.last_response_package.get("raw_content", ""))
        self.last_response_package.update(
            finish_reason=finish_reason,
            raw_content=raw,
            boundary_policy=_boundary.POLICY,
            boundary_status="invalid",
            content="",
        )
        separated = _boundary.extract_final_answer(
            raw,
            boundary,
            finish_reason=finish_reason,
        )
        self.last_response_package.update(
            content=separated.final_content,
            final_content=separated.final_content,
            pre_answer_content=separated.pre_answer_content,
            boundary_status="valid",
        )
        return separated.final_content

    def generate_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        request_kwargs: dict[str, Any] | None = None,
    ) -> str:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list of message dictionaries.")
        request_messages = _copy_messages(messages)
        request_body, boundary = self._build_request_body(
            request_messages,
            request_kwargs=request_kwargs,
        )
        return self._send_chat_completion(request_body, boundary)

    def generate(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> str:
        return self.generate_messages(
            [
                {"role": "system", "content": system_message or ""},
                {"role": "user", "content": prompt},
            ],
            request_kwargs=request_kwargs,
        )

    def generate_payload(self, payload: dict[str, Any]) -> str:
        prompt = payload.get("prompt", "")
        system_message = str(payload.get("system_message") or "")
        if not isinstance(prompt, str):
            prompt = json.dumps(prompt, ensure_ascii=False)
        request_kwargs = payload.get("request_kwargs")
        if request_kwargs is not None and not isinstance(request_kwargs, dict):
            raise ValueError("payload['request_kwargs'] must be a dictionary.")
        return self.generate(
            prompt,
            system_message=system_message,
            request_kwargs=request_kwargs,
        )

    def route(
        self,
        provider: str = "openrouter",
        model: str = DEFAULT_MODEL,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> Callable[[Any], str]:
        if str(provider).strip().lower() != "openrouter":
            raise ValueError("OpenRouter client only supports provider='openrouter'.")
        allowed_models = {"", DEFAULT_MODEL, self.config.model, "glm-5.1", "glm5.1"}
        if str(model).strip() not in allowed_models:
            raise ValueError(f"OpenRouter client is locked to {self.config.model}.")
        return _route_callable(
            client=self,
            provider_name="openrouter",
            model_name=self.config.model,
            system_message=system_message,
            request_kwargs=request_kwargs,
        )


class OllamaReflectionClient:
    """Ollama OpenAI-compatible LLM client for the Reflection Engine pipeline."""

    def __init__(self, config: OllamaReflectionConfig):
        self.config = config
        self.last_request_package: dict[str, Any] = {}
        self.last_response_package: dict[str, Any] = {}

    @classmethod
    def from_config(
        cls,
        *,
        config_path: str | Path | None = None,
        timeout: int | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> "OllamaReflectionClient":
        raw_config = _provider_config(_load_openrouter_config(config_path), "ollama")
        config = OllamaReflectionConfig(
            model=str(raw_config.get("model") or DEFAULT_OLLAMA_MODEL).strip(),
            api_key=_resolve_ollama_api_key(raw_config),
            base_url=_normalize_base_url(
                raw_config.get("base_url"),
                DEFAULT_OLLAMA_BASE_URL,
            ),
            timeout=int(timeout or raw_config.get("timeout") or 120),
            max_tokens=_resolve_max_tokens(
                raw_config,
                max_tokens,
                provider_name="Ollama",
            ),
            temperature=float(raw_config.get("temperature", 0.0) or 0.0),
            reasoning_effort=str(
                raw_config.get("reasoning_effort") or DEFAULT_OLLAMA_REASONING_EFFORT
            ).strip(),
            response_format=(
                response_format
                if response_format is not None
                else raw_config.get("response_format")
            ),
        )
        return cls(config)

    def _chat_completions_url(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/chat/completions"

    def _request_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }

    def _build_request_body(
        self,
        messages: list[dict[str, Any]],
        *,
        request_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        request_options = dict(request_kwargs or {})
        max_tokens = int(request_options.pop("max_tokens", self.config.max_tokens))
        temperature = float(request_options.pop("temperature", self.config.temperature))
        response_format = request_options.pop(
            "response_format",
            self.config.response_format,
        )
        reasoning_effort = str(
            request_options.pop("reasoning_effort", self.config.reasoning_effort)
            or self.config.reasoning_effort
        ).strip()
        reasoning = request_options.pop("reasoning", None)
        if reasoning is not None:
            if not isinstance(reasoning, dict):
                raise ValueError("Ollama request kwarg 'reasoning' must be a dictionary.")
            if reasoning.get("enabled") is False:
                reasoning_effort = "none"
            elif str(reasoning.get("effort") or "").strip():
                reasoning_effort = str(reasoning["effort"]).strip()

        locked_keys = {"model", "provider", "stream"}
        requested_locked_keys = sorted(locked_keys.intersection(request_options))
        if requested_locked_keys:
            joined = ", ".join(requested_locked_keys)
            raise ValueError(f"Locked Ollama request kwargs cannot be overridden: {joined}")

        request_body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "reasoning_effort": reasoning_effort,
            "stream": False,
        }
        if response_format:
            request_body["response_format"] = response_format
        _copy_supported_request_options(request_body, request_options)
        if request_options:
            unknown = ", ".join(sorted(request_options))
            raise ValueError(f"Unsupported Ollama request kwargs: {unknown}")
        return request_body

    def _request_audit_package(self, request_body: dict[str, Any]) -> dict[str, Any]:
        return {
            "provider_name": self.config.provider_name,
            "model": request_body["model"],
            "base_url": self.config.base_url,
            "url": self._chat_completions_url(),
            "provider": {"name": "ollama"},
            "reasoning": {"effort": request_body.get("reasoning_effort")},
            "reasoning_effort": request_body.get("reasoning_effort"),
            "has_reasoning": "reasoning_effort" in request_body,
            "max_tokens": request_body.get("max_tokens"),
            "temperature": request_body.get("temperature"),
            "response_format": request_body.get("response_format"),
            "has_response_format": bool(request_body.get("response_format")),
            "tools": request_body.get("tools"),
            "tool_choice": request_body.get("tool_choice"),
            "parallel_tool_calls": request_body.get("parallel_tool_calls"),
            "has_tools": bool(request_body.get("tools")),
        }

    def _send_chat_completion(self, request_body: dict[str, Any]) -> str:
        self.last_request_package = self._request_audit_package(request_body)
        self.last_response_package = {}
        response = requests.post(
            url=self._chat_completions_url(),
            headers=self._request_headers(),
            data=json.dumps(request_body),
            timeout=self.config.timeout,
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            response_text = str(getattr(response, "text", "") or "")
            detail = response_text[:1000]
            message = str(exc)
            if detail:
                message = f"{message}; Ollama response body: {detail}"
            raise requests.HTTPError(message, response=response) from exc
        response_payload = response.json()
        return _response_payload_content(
            response_payload=response_payload,
            provider_name="Ollama",
            last_response_package=self.last_response_package,
        )

    def generate_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        request_kwargs: dict[str, Any] | None = None,
    ) -> str:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list of message dictionaries.")
        request_messages = _copy_messages(messages)
        request_body = self._build_request_body(
            request_messages,
            request_kwargs=request_kwargs,
        )
        return self._send_chat_completion(request_body)

    def generate(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> str:
        return self.generate_messages(
            [
                {"role": "system", "content": system_message or ""},
                {"role": "user", "content": prompt},
            ],
            request_kwargs=request_kwargs,
        )

    def generate_payload(self, payload: dict[str, Any]) -> str:
        prompt = payload.get("prompt", "")
        system_message = str(payload.get("system_message") or "")
        if not isinstance(prompt, str):
            prompt = json.dumps(prompt, ensure_ascii=False)
        request_kwargs = payload.get("request_kwargs")
        if request_kwargs is not None and not isinstance(request_kwargs, dict):
            raise ValueError("payload['request_kwargs'] must be a dictionary.")
        return self.generate(
            prompt,
            system_message=system_message,
            request_kwargs=request_kwargs,
        )

    def route(
        self,
        provider: str = "ollama",
        model: str = DEFAULT_OLLAMA_MODEL,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> Callable[[Any], str]:
        provider_name = str(provider or "").strip().lower()
        if provider_name not in {"", "ollama", "openrouter"}:
            raise ValueError("Ollama client only supports provider='ollama'.")
        allowed_models = {"", DEFAULT_MODEL, DEFAULT_OLLAMA_MODEL, self.config.model}
        if str(model).strip() not in allowed_models:
            raise ValueError(f"Ollama client is locked to {self.config.model}.")
        return _route_callable(
            client=self,
            provider_name="ollama",
            model_name=self.config.model,
            system_message=system_message,
            request_kwargs=request_kwargs,
        )


class ReflectionLLMClient:
    """Factory that selects the configured Reflection Engine LLM provider."""

    @classmethod
    def from_config(
        cls,
        *,
        config_path: str | Path | None = None,
        timeout: int | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        llm_configuration: dict[str, Any] | None = None,
    ) -> Any:
        if llm_configuration is not None:
            from reflection_engine.Reflection_engine_main.llm.llm_router_reflection import (
                LockedReflectionLLMClient,
            )

            return LockedReflectionLLMClient(
                llm_configuration,
                request_timeout=timeout,
            )

        raw_config = _load_openrouter_config(config_path)
        provider = _active_provider(raw_config)
        if provider == "openrouter":
            return OpenRouterReflectionClient.from_config(
                config_path=config_path,
                timeout=timeout,
                max_tokens=max_tokens,
                response_format=response_format,
            )
        if provider == "ollama":
            return OllamaReflectionClient.from_config(
                config_path=config_path,
                timeout=timeout,
                max_tokens=max_tokens,
                response_format=response_format,
            )
        raise ValueError(
            "Unsupported llm_client_config active_provider "
            f"{provider!r}; expected 'openrouter' or 'ollama'."
        )


def _copy_supported_request_options(
    request_body: dict[str, Any],
    request_options: dict[str, Any],
) -> None:
    for key in (
        "top_p",
        "seed",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
    ):
        if key in request_options:
            request_body[key] = request_options.pop(key)


def _copy_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    request_messages: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("messages must contain only dictionaries.")
        request_messages.append(dict(message))
    return request_messages


def _response_payload_content(
    *,
    response_payload: Any,
    provider_name: str,
    last_response_package: dict[str, Any],
) -> str:
    choices = response_payload.get("choices") if isinstance(response_payload, dict) else None
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"{provider_name} response must contain at least one choice.")

    first_choice = choices[0]
    message = first_choice.get("message") if isinstance(first_choice, dict) else None
    if not isinstance(message, dict):
        raise ValueError(f"{provider_name} response choice must contain a message object.")

    raw_content = _extract_message_content(message)
    content = _normalize_message_content(raw_content)
    last_response_package.update({
        "content": content,
        "raw_content": raw_content,
        "model": response_payload.get("model") if isinstance(response_payload, dict) else None,
        "id": response_payload.get("id") if isinstance(response_payload, dict) else None,
        "usage": response_payload.get("usage") if isinstance(response_payload, dict) else None,
        "reasoning": message.get("reasoning"),
        "reasoning_details": message.get("reasoning_details"),
    })
    return content


def _route_callable(
    *,
    client: Any,
    provider_name: str,
    model_name: str,
    system_message: str,
    request_kwargs: dict[str, Any] | None,
) -> Callable[[Any], str]:
    default_system_message = str(system_message or "")
    default_request_kwargs = dict(request_kwargs or {})

    def llm_callable(prompt: Any) -> str:
        call_system_message = default_system_message
        call_prompt = prompt
        if isinstance(prompt, dict):
            call_prompt = prompt.get("prompt", "")
            call_system_message = str(
                prompt.get("system_message", call_system_message) or ""
            )
        if not isinstance(call_prompt, str):
            call_prompt = json.dumps(call_prompt, ensure_ascii=False)
        return client.generate(
            call_prompt,
            system_message=call_system_message,
            request_kwargs=dict(default_request_kwargs),
        )

    setattr(llm_callable, "provider_client", client)
    setattr(llm_callable, "provider_name", provider_name)
    setattr(llm_callable, "model_name", model_name)
    return llm_callable


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_MODEL",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OLLAMA_REASONING_EFFORT",
    "DEFAULT_PROVIDER_ROUTING",
    "DEFAULT_REASONING",
    "MAX_TOKENS",
    "OllamaReflectionClient",
    "OllamaReflectionConfig",
    "OpenRouterReflectionClient",
    "OpenRouterReflectionConfig",
    "ReflectionLLMClient",
]
