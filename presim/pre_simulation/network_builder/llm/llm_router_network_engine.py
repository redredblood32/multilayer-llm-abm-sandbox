"""Network-engine-owned LLM providers and router.

The implementation mirrors the memory-pathway router contract without
importing the shared router or any memory-pathway module.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Callable

import httpx
import requests

from pre_simulation.shared import mistral_openrouter

from pre_simulation.network_builder.llm.llm_model_capabilities_network_engine import (
    uses_model_specific_controls,
    validate_model_request_kwargs,
    validate_ollama_thinking_metadata,
    get_model_capability,
    model_aliases_by_provider,
    request_fields_for_model,
)
from pre_simulation.network_builder.llm import final_answer_boundary as network_boundary
from pre_simulation.shared.json_repair import repair_json_object


_GPT6_TEXT_MODELS = {
    ("openai", "gpt-6-luna"),
    ("openai", "gpt-6.1-terra"),
    ("openrouter", "openai/gpt-6-luna"),
    ("openrouter", "openai/gpt-6.1-terra"),
}


def _validate_gpt6_text_request(provider: str, model: str, options: dict[str, Any]) -> None:
    """Fail before HTTP when a new reasoning model receives unsupported fields."""
    if (provider, model) not in _GPT6_TEXT_MODELS:
        return
    tool_fields = {"tools", "tool_choice", "parallel_tool_calls"} & options.keys()
    if tool_fields:
        raise ValueError(
            f"Tool calls are not supported by this Pre-Simulation Chat Completions route: {sorted(tool_fields)}"
        )
    if "reasoning" in options:
        raise ValueError("Use reasoning_effort for GPT-6 models, not native reasoning")
    if provider == "openai" and "response_format" in options:
        raise ValueError("response_format is not supported by this direct OpenAI route")
    transport = {"provider", "response_format", "timeout"}
    canonical = {key: value for key, value in options.items() if key not in transport}
    validate_model_request_kwargs(provider, model, canonical)


PROVIDER_ROUTING_KEYS = {
    "only",
    "order",
    "allow_fallbacks",
    "require_parameters",
    "quantizations",
    "ignore",
    "sort",
}


def _pop_provider_routing(request_options: dict[str, Any]) -> dict[str, Any] | None:
    """Consume validated OpenRouter endpoint routing; never a generation field."""
    routing = request_options.pop("provider", None)
    if routing is None:
        return None
    if not isinstance(routing, dict):
        raise ValueError("OpenRouter provider routing must be a dictionary")
    unknown = set(routing) - PROVIDER_ROUTING_KEYS
    if unknown:
        raise ValueError(
            f"Unsupported OpenRouter provider routing fields: {sorted(unknown)}"
        )
    return routing


def _prepare_model_specific_request(provider: str, model: str, request_options: dict[str, Any]) -> dict[str, Any]:
    if not uses_model_specific_controls(provider, model):
        return request_options
    options = dict(request_options)
    capability = get_model_capability(provider, model)
    if model in {mistral_openrouter.LARGE, mistral_openrouter.SMALL}:
        return mistral_openrouter.prepare_request(options, capability, validate_model_request_kwargs)
    if capability.reasoning_mandatory and "reasoning" in options and not isinstance(options["reasoning"], dict):
        raise ValueError("Native reasoning must be an OpenRouter dictionary")
    native = options.pop("reasoning", None)
    if native is not None:
        if provider != "openrouter" or not isinstance(native, dict):
            raise ValueError("Native reasoning must be an OpenRouter dictionary")
        if capability.reasoning_mandatory:
            if set(native) - {"effort", "enabled", "exclude"}:
                raise ValueError(f"{model} supports reasoning.effort and output filtering, without a token budget")
            if "enabled" in native and native["enabled"] is not True:
                raise ValueError(f"{model} reasoning is mandatory and cannot be disabled")
            if "exclude" in native and type(native["exclude"]) is not bool:
                raise ValueError("reasoning.exclude must be boolean")
            if "effort" in native:
                if "reasoning_effort" in options:
                    raise ValueError("Use canonical or native reasoning effort, not both")
                options["reasoning_effort"] = native["effort"]
        else:
            if "reasoning_effort" in options or "reasoning_max_tokens" in options:
                raise ValueError("Use canonical or native reasoning controls, not both")
            if model.endswith("-flash"):
                if set(native) - {"enabled", "max_tokens", "exclude"} or ("enabled" in native and type(native["enabled"]) is not bool):
                    raise ValueError("Qwen3.8 Flash supports reasoning.enabled and optional reasoning.max_tokens, not effort")
                options["reasoning_effort"] = "off" if native.get("enabled") is False else "on"
                if native.get("max_tokens") is not None:
                    options["reasoning_max_tokens"] = native["max_tokens"]
            else:
                if set(native) - {"effort", "exclude"}:
                    raise ValueError("Qwen3.8 27B supports reasoning.effort")
                effort = native.get("effort", "xhigh")
                if effort not in {"none", "low", "medium", "xhigh"}:
                    raise ValueError("Qwen3.8 27B native reasoning.effort must be none, low, medium, or xhigh")
                options["reasoning_effort"] = "off" if effort == "none" else effort
    selection = options.get("reasoning_effort", capability.reasoning.default)
    # Task response contracts and endpoint preferences are application-owned.
    transport = {key: options.pop(key) for key in tuple(options) if key in {
        "timeout", "provider", "response_format", "tools", "tool_choice", "parallel_tool_calls",
    }}
    if capability.reasoning_budget and (options.get("reasoning_max_tokens") is None or selection == "off"):
        options.pop("reasoning_max_tokens", None)
    validated = validate_model_request_kwargs(provider, model, options)
    validated.update(transport)
    if native is not None and "exclude" in native:
        validated["_qwen_reasoning_exclude"] = native["exclude"]
    return validated


class NetworkEngineProviderError(RuntimeError):
    """Provider failure annotated for bounded request retry decisions."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        retryable: bool,
        status_code: int | None = None,
    ) -> None:
        super().__init__(str(message))
        self.provider = str(provider)
        self.retryable = bool(retryable)
        self.status_code = int(status_code) if status_code is not None else None


def _http_status_is_retryable(status_code: int) -> bool:
    return int(status_code) in {408, 409, 425, 429} or int(status_code) >= 500


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def _load_provider_config(config_dir: Path, provider_name: str) -> dict[str, Any]:
    config_path = config_dir / f"{provider_name}.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing provider config file: {config_path}")
    with config_path.open("r", encoding="utf-8") as config_file:
        data = json.load(config_file)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid JSON object in {config_path}")
    return data


def _require_api_key(
    config: dict[str, Any],
    provider_name: str,
    config_name: str,
) -> str:
    api_key = str(config.get("apikey", "")).strip()
    if not api_key:
        raise ValueError(f"{provider_name} API key is empty in {config_name}")
    return api_key


def _extract_chat_message(data: dict[str, Any]) -> dict[str, Any]:
    choices = data.get("choices", [])
    if not isinstance(choices, list) or not choices:
        return {}
    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return {}
    message = first_choice.get("message", {})
    return message if isinstance(message, dict) else {}


def _extract_chat_content(data: dict[str, Any]) -> str:
    message = _extract_chat_message(data)
    tool_calls = message.get("tool_calls", [])
    if isinstance(tool_calls, list) and tool_calls:
        first_call = tool_calls[0]
        function = first_call.get("function", {}) if isinstance(first_call, dict) else {}
        arguments = function.get("arguments", "") if isinstance(function, dict) else ""
        if isinstance(arguments, str):
            return arguments

    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
            elif isinstance(part, str):
                text_parts.append(part)
        return "".join(text_parts)
    return str(content or "")


def _extract_chat_response_package(data: dict[str, Any]) -> dict[str, Any]:
    message = _extract_chat_message(data)
    package: dict[str, Any] = {"content": _extract_chat_content(data)}
    choices = data.get("choices", [])
    if choices and isinstance(choices[0], dict):
        package["finish_reason"] = choices[0].get("finish_reason")

    tool_calls = message.get("tool_calls", [])
    if isinstance(tool_calls, list) and tool_calls:
        package["tool_calls"] = tool_calls
    if "reasoning" in message:
        package["reasoning"] = message.get("reasoning")
    if "reasoning_details" in message:
        package["reasoning_details"] = message.get("reasoning_details")

    usage = data.get("usage", {})
    if isinstance(usage, dict):
        package["usage"] = usage
        completion_details = usage.get("completion_tokens_details", {})
        if (
            isinstance(completion_details, dict)
            and "reasoning_tokens" in completion_details
        ):
            package["reasoning_tokens"] = completion_details.get("reasoning_tokens")
    if isinstance(data.get("id"), str):
        package["response_id"] = data["id"]
    if isinstance(data.get("model"), str):
        package["response_model"] = data["model"]
    return package


def _forced_tool_name(payload: dict[str, Any]) -> str:
    tool_choice = payload.get("tool_choice")
    if not isinstance(tool_choice, dict):
        return ""
    function = tool_choice.get("function", {})
    if not isinstance(function, dict):
        return ""
    return str(function.get("name", "") or "").strip()


def _enforce_forced_tool_response(
    package: dict[str, Any],
    expected_tool_name: str,
) -> None:
    if not expected_tool_name:
        return
    tool_calls = package.get("tool_calls", [])
    if not isinstance(tool_calls, list) or len(tool_calls) != 1:
        package["content"] = ""
        package["tool_call_error"] = (
            f"Expected exactly one {expected_tool_name!r} tool call."
        )
        return
    tool_call = tool_calls[0]
    function = tool_call.get("function", {}) if isinstance(tool_call, dict) else {}
    actual_name = (
        str(function.get("name", "") or "").strip()
        if isinstance(function, dict)
        else ""
    )
    arguments = function.get("arguments", "") if isinstance(function, dict) else ""
    if actual_name != expected_tool_name:
        package["content"] = ""
        package["tool_call_error"] = (
            f"Expected tool {expected_tool_name!r}, received {actual_name!r}."
        )
        return
    if not isinstance(arguments, str) or not arguments.strip():
        package["content"] = ""
        package["tool_call_error"] = "Forced tool arguments were missing."
        return
    package["content"] = arguments
    package["tool_call_name"] = actual_name


def _validate_response(provider_name: str, response: Any) -> dict[str, Any]:
    if response.status_code >= 400:
        response_snippet = str(getattr(response, "text", "")).replace("\n", " ")[:320]
        raise NetworkEngineProviderError(
            f"{provider_name} HTTP {response.status_code}: {response_snippet}",
            provider=provider_name,
            retryable=_http_status_is_retryable(int(response.status_code)),
            status_code=int(response.status_code),
        )
    try:
        body = response.json()
    except ValueError:
        body = repair_json_object(getattr(response, "text", ""))
        if body is None:
            raise NetworkEngineProviderError(
                f"{provider_name} returned a non-JSON response that could not be repaired",
                provider=provider_name,
                retryable=True,
                status_code=int(response.status_code),
            )
    if not isinstance(body, dict):
        raise NetworkEngineProviderError(
            f"{provider_name} returned JSON that is not an object",
            provider=provider_name,
            retryable=True,
            status_code=int(response.status_code),
        )
    provider_error = body.get("error")
    if provider_error:
        if isinstance(provider_error, dict):
            message = str(
                provider_error.get("message")
                or provider_error.get("detail")
                or provider_error
            )
            raw_status = (
                provider_error.get("status")
                or provider_error.get("status_code")
                or provider_error.get("code")
            )
        else:
            message = str(provider_error)
            raw_status = None
        try:
            error_status = int(raw_status)
        except (TypeError, ValueError):
            error_status = int(response.status_code) if response.status_code >= 400 else 400
        raise NetworkEngineProviderError(
            f"{provider_name} provider error: {message[:320]}",
            provider=provider_name,
            retryable=_http_status_is_retryable(error_status),
            status_code=error_status,
        )
    return body


def _post_json(
    provider_name: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: int,
) -> dict[str, Any]:
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise NetworkEngineProviderError(
            f"{provider_name} request failed: {exc}",
            provider=provider_name,
            retryable=True,
        ) from exc
    return _validate_response(provider_name, response)


async def _post_json_async(
    provider_name: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: int,
) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        raise NetworkEngineProviderError(
            f"{provider_name} request failed: {exc}",
            provider=provider_name,
            retryable=True,
        ) from exc
    return _validate_response(provider_name, response)


def _pop_reasoning_native_value(
    request_options: dict[str, Any],
    *,
    provider: str,
    model: str,
) -> tuple[str, Any] | None:
    capability = get_model_capability(provider, model)
    reasoning = capability.reasoning if capability is not None else None
    has_selection = "reasoning_effort" in request_options
    if reasoning is None:
        if has_selection:
            request_options.pop("reasoning_effort", None)
            raise ValueError(
                f"Model {model!r} for provider {provider!r} does not support "
                "reasoning_effort"
            )
        return None

    selection = str(
        request_options.pop("reasoning_effort", reasoning.default) or ""
    ).strip().lower()
    try:
        native_value = reasoning.native_value(selection)
    except ValueError as exc:
        raise ValueError(
            f"Invalid reasoning_effort for {provider}/{model}: {exc}"
        ) from exc
    return reasoning.mode, native_value


class NetworkEngineOpenAIProvider:
    ENDPOINT = "https://api.openai.com/v1/chat/completions"
    ALLOWED_REQUEST_KWARGS = {
        "temperature",
        "max_tokens",
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "seed",
    }

    def __init__(self, model: str, config: dict[str, Any], request_timeout: int = 120):
        self.model = model
        self.request_timeout = int(request_timeout)
        self.url = str(config.get("base_url") or self.ENDPOINT).strip()
        self.api_key = _require_api_key(config, "OpenAI", "openai.json")

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _payload(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int]:
        request_options = dict(request_kwargs or {})
        timeout = int(request_options.pop("timeout", self.request_timeout))
        _validate_gpt6_text_request("openai", self.model, request_options)
        reasoning_value = _pop_reasoning_native_value(
            request_options,
            provider="openai",
            model=self.model,
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_message or ""},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
        }
        allowed_fields = request_fields_for_model(
            "openai", self.model, self.ALLOWED_REQUEST_KWARGS
        )
        for key in allowed_fields:
            if key in request_options:
                payload_key = (
                    "max_completion_tokens"
                    if self.model in {"gpt-5.6-luna", "gpt-6-luna", "gpt-6.1-terra"} and key == "max_tokens"
                    else key
                )
                payload[payload_key] = request_options[key]
        if reasoning_value is not None:
            _mode, native_value = reasoning_value
            payload["reasoning_effort"] = native_value
        return payload, timeout

    def generate(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> str:
        payload, timeout = self._payload(
            prompt,
            system_message=system_message,
            request_kwargs=request_kwargs,
        )
        data = _post_json("OpenAI", self.url, self._headers(), payload, timeout)
        return _extract_chat_content(data)

    async def async_generate(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> str:
        payload, timeout = self._payload(
            prompt,
            system_message=system_message,
            request_kwargs=request_kwargs,
        )
        data = await _post_json_async(
            "OpenAI", self.url, self._headers(), payload, timeout
        )
        return _extract_chat_content(data)


class NetworkEngineOllamaProvider:
    DEFAULT_HOST = "http://localhost:11434"
    GENERATE_PATH = "/api/generate"
    GENERIC_OPTION_MAP = {
        "top_k": "top_k",
        "min_p": "min_p",
        "presence_penalty": "presence_penalty",
        "repetition_penalty": "repeat_penalty",
        "stop": "stop",
        "max_tokens": "num_predict",
        "temperature": "temperature",
        "top_p": "top_p",
        "seed": "seed",
    }
    MODEL_OPTION_ALLOWLIST = {
        "qwen3.8:27b": {"num_predict", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty", "seed", "stop"},
        "hermes-4:405b": {"num_predict", "temperature", "top_p", "seed"},
        "hermes-4:70b": {"num_predict", "temperature", "top_p", "seed"},
        "gpt-oss:20b-cloud": {"num_predict", "temperature", "top_p", "seed"},
        "gpt-oss:120b-cloud": {"num_predict", "temperature", "top_p", "seed"},
        "deepseek-v4-pro:cloud": {"num_predict", "temperature", "top_p", "seed"},
        "gemma4:cloud": {"num_predict", "temperature", "top_p", "seed"},
        "gemma4:31b": {"num_predict", "temperature", "top_p", "seed"},
        "glm-5.3-flash:cloud": {"num_predict", "temperature", "top_p", "seed"},
    }

    def __init__(self, model: str, config: dict[str, Any], request_timeout: int = 120):
        self.model = model
        self.request_timeout = int(request_timeout)
        host = str(config.get("host") or self.DEFAULT_HOST).strip()
        if host.endswith(self.GENERATE_PATH):
            self.url = host
        else:
            if not host.startswith(("http://", "https://")):
                host = f"http://{host}"
            self.url = f"{host.rstrip('/')}{self.GENERATE_PATH}"
        self.api_key = str(config.get("apikey", "")).strip()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _route_options(self, request_options: dict[str, Any]) -> dict[str, Any]:
        mapped: dict[str, Any] = {}
        for source_key, target_key in self.GENERIC_OPTION_MAP.items():
            if source_key in request_options:
                mapped[target_key] = request_options[source_key]
        if "num_predict" in request_options:
            mapped["num_predict"] = request_options["num_predict"]
        allowlist = self.MODEL_OPTION_ALLOWLIST.get(self.model, set())
        return {key: value for key, value in mapped.items() if key in allowlist}

    def _payload(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int]:
        request_options = _prepare_model_specific_request("ollama", self.model, dict(request_kwargs or {}))
        timeout = int(request_options.pop("timeout", self.request_timeout))
        reasoning_value = _pop_reasoning_native_value(
            request_options,
            provider="ollama",
            model=self.model,
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "system": system_message or "",
            "prompt": prompt,
            "stream": False,
            "options": self._route_options(request_options),
        }
        if reasoning_value is not None:
            _mode, native_value = reasoning_value
            payload["think"] = native_value
        return payload, timeout

    @staticmethod
    def _response_content(data: dict[str, Any]) -> str:
        response_text = data.get("response", "")
        return response_text if isinstance(response_text, str) else str(response_text or "")

    def verify_model(self, reasoning_effort: str = "xhigh") -> None:
        if self.model != "qwen3.8:27b":
            return
        metadata = getattr(self, "_thinking_metadata", None)
        if metadata is None:
            metadata = _post_json("Ollama", self.url.removesuffix(self.GENERATE_PATH) + "/api/show", self._headers(), {"model": self.model}, self.request_timeout)
            self._thinking_metadata = metadata
        validate_ollama_thinking_metadata(self.model, metadata, reasoning_effort)

    def generate(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> str:
        self.verify_model((request_kwargs or {}).get("reasoning_effort", "xhigh"))
        payload, timeout = self._payload(
            prompt,
            system_message=system_message,
            request_kwargs=request_kwargs,
        )
        data = _post_json("Ollama", self.url, self._headers(), payload, timeout)
        return self._response_content(data)

    async def async_generate(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> str:
        payload, timeout = self._payload(
            prompt,
            system_message=system_message,
            request_kwargs=request_kwargs,
        )
        data = await _post_json_async(
            "Ollama", self.url, self._headers(), payload, timeout
        )
        return self._response_content(data)


class NetworkEngineOpenRouterProvider:
    ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
    BOUNDARY_MODULE = network_boundary
    ALLOWED_REQUEST_KWARGS = {
        "top_k", "min_p", "repetition_penalty",
        "temperature",
        "max_tokens",
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "seed",
        "reasoning",
        "response_format",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
    }

    def __init__(self, model: str, config: dict[str, Any], request_timeout: int = 120):
        self.model = model
        self.request_timeout = int(request_timeout)
        self.url = str(config.get("base_url") or self.ENDPOINT).strip()
        self.api_key = _require_api_key(config, "OpenRouter", "openrouter.json")
        self.http_referer = str(config.get("http_referer", "")).strip()
        self.x_openrouter_title = str(
            config.get("x_openrouter_title")
            or config.get("app_title")
            or config.get("x_title")
            or ""
        ).strip()
        self.last_request_package: dict[str, Any] = {}
        self.last_response_package: dict[str, Any] = {}

    @property
    def structured_output_mode(self) -> str:
        capability = get_model_capability("openrouter", self.model)
        return capability.structured_output_mode if capability else "prompt_json"

    def _apply_reasoning(self, request_options: dict[str, Any]) -> None:
        budget = request_options.pop("reasoning_max_tokens", None)
        exclude = request_options.pop("_qwen_reasoning_exclude", None)
        has_native = "reasoning" in request_options
        has_canonical = "reasoning_effort" in request_options
        if has_native and has_canonical:
            raise ValueError(
                "OpenRouter request kwargs cannot contain both 'reasoning' and "
                "'reasoning_effort'"
            )
        if has_native:
            if not isinstance(request_options["reasoning"], dict):
                raise ValueError(
                    "OpenRouter request kwarg 'reasoning' must be a dictionary"
                )
            return

        reasoning_value = _pop_reasoning_native_value(
            request_options,
            provider="openrouter",
            model=self.model,
        )
        if reasoning_value is None:
            return
        mode, native_value = reasoning_value
        request_options["reasoning"] = (
            {"enabled": bool(native_value)}
            if mode == "toggle"
            else {"effort": str(native_value)}
        )

        if self.model == "qwen/qwen3.8-flash" and native_value and budget is not None:
            request_options["reasoning"]["max_tokens"] = budget
        if exclude is not None:
            request_options["reasoning"]["exclude"] = exclude

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.http_referer:
            headers["HTTP-Referer"] = self.http_referer
        if self.x_openrouter_title:
            headers["X-OpenRouter-Title"] = self.x_openrouter_title
        return headers

    def _payload(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int]:
        request_options = _prepare_model_specific_request("openrouter", self.model, dict(request_kwargs or {}))
        timeout = int(request_options.pop("timeout", self.request_timeout))
        _validate_gpt6_text_request("openrouter", self.model, request_options)
        self._apply_reasoning(request_options)
        provider_routing = _pop_provider_routing(request_options)
        if uses_model_specific_controls("openrouter", self.model):
            provider_routing = {**(provider_routing or {}), "require_parameters": True}
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_message or ""},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
        }
        if provider_routing is not None:
            payload["provider"] = provider_routing
        allowed_fields = request_fields_for_model(
            "openrouter", self.model, (self.ALLOWED_REQUEST_KWARGS if uses_model_specific_controls("openrouter", self.model) else self.ALLOWED_REQUEST_KWARGS - {"top_k", "min_p", "repetition_penalty"})
        )
        for key in allowed_fields:
            if key in request_options:
                payload_key = (
                    "max_completion_tokens"
                    if ("openrouter", self.model) in _GPT6_TEXT_MODELS and key == "max_tokens"
                    else key
                )
                payload[payload_key] = request_options[key]
        return payload, timeout

    def _prepare_call(
        self,
        prompt: str,
        *,
        system_message: str,
        request_kwargs: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], int, Any]:
        """Build the per-call payload, timeout, and optional answer boundary."""
        system, options, boundary = self.BOUNDARY_MODULE.prepare_boundary(
            provider="openrouter",
            model=self.model,
            system_message=system_message,
            request_kwargs=request_kwargs,
        )
        payload, timeout = self._payload(
            prompt,
            system_message=system,
            request_kwargs=options,
        )
        return payload, timeout, boundary

    def _record_request_package(self, payload: dict[str, Any]) -> None:
        self.last_request_package = {
            "model": self.model,
            "has_reasoning": "reasoning" in payload,
            "reasoning": payload.get("reasoning"),
            "has_response_format": "response_format" in payload,
            "response_format": payload.get("response_format"),
            "has_tools": "tools" in payload,
            "tools": payload.get("tools"),
            "tool_choice": payload.get("tool_choice"),
            "parallel_tool_calls": payload.get("parallel_tool_calls"),
            "stream": payload.get("stream"),
        }

    def _complete(
        self,
        data: dict[str, Any],
        payload: dict[str, Any],
        boundary: Any = None,
    ) -> str:
        package = _extract_chat_response_package(data)
        _enforce_forced_tool_response(
            package,
            _forced_tool_name(payload),
        )
        if boundary is not None:
            # Raw diagnostics are recorded before extraction so they survive failure.
            raw = str(package.get("content", ""))
            package.update(
                raw_content=raw,
                boundary_policy=self.BOUNDARY_MODULE.POLICY,
                boundary_status="invalid",
                content="",
            )
            self.last_response_package = package
            separated = self.BOUNDARY_MODULE.extract_final_answer(
                raw,
                boundary,
                finish_reason=package.get("finish_reason"),
            )
            package.update(
                content=separated.final_content,
                final_content=separated.final_content,
                pre_answer_content=separated.pre_answer_content,
                boundary_status="valid",
            )
        else:
            self.last_response_package = package
        return str(package.get("content", ""))

    def generate(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> str:
        payload, timeout, boundary = self._prepare_call(
            prompt,
            system_message=system_message,
            request_kwargs=request_kwargs,
        )
        self.last_response_package = {}
        self._record_request_package(payload)
        data = _post_json("OpenRouter", self.url, self._headers(), payload, timeout)
        return self._complete(data, payload, boundary)

    async def async_generate(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> str:
        payload, timeout, boundary = self._prepare_call(
            prompt,
            system_message=system_message,
            request_kwargs=request_kwargs,
        )
        self.last_response_package = {}
        self._record_request_package(payload)
        data = await _post_json_async(
            "OpenRouter", self.url, self._headers(), payload, timeout
        )
        return self._complete(data, payload, boundary)


class NetworkEngineLLMRouter:
    DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[3] / "llm API"
    PROVIDER_ALIASES = {
        "openai": "openai",
        "gpt": "openai",
        "ollama": "ollama",
        "openrouter": "openrouter",
        "openroute": "openrouter",
    }
    MODEL_ALIASES_BASE = model_aliases_by_provider()
    PROVIDER_CLASSES = {
        "openai": NetworkEngineOpenAIProvider,
        "ollama": NetworkEngineOllamaProvider,
        "openrouter": NetworkEngineOpenRouterProvider,
    }

    def __init__(self, config_dir: str | Path | None = None, request_timeout: int = 120):
        self.config_dir = Path(config_dir) if config_dir else self.DEFAULT_CONFIG_DIR
        self.request_timeout = int(request_timeout)
        self._provider_cache: dict[tuple[str, str], Any] = {}
        self.model_aliases: dict[str, dict[str, str]] = {
            provider: {_slug(alias): model for alias, model in aliases.items()}
            for provider, aliases in self.MODEL_ALIASES_BASE.items()
        }
        for alias_map in self.model_aliases.values():
            for canonical_model in list(alias_map.values()):
                alias_map[_slug(canonical_model)] = canonical_model

    def _normalize_provider(self, provider: str) -> str:
        normalized = self.PROVIDER_ALIASES.get(_slug(provider))
        if normalized:
            return normalized
        supported = ", ".join(sorted(self.PROVIDER_CLASSES))
        raise ValueError(
            f"Unknown provider '{provider}'. Supported providers: {supported}"
        )

    def _canonical_model(self, provider: str, model: str) -> str:
        normalized = self.model_aliases[provider].get(_slug(model))
        if normalized:
            return normalized
        supported = ", ".join(sorted(set(self.model_aliases[provider].values())))
        raise ValueError(
            f"Unknown model '{model}' for provider '{provider}'. "
            f"Supported models: {supported}"
        )

    def _create_provider(self, provider: str, model: str) -> Any:
        config = _load_provider_config(self.config_dir, provider)
        return self.PROVIDER_CLASSES[provider](
            model=model,
            config=config,
            request_timeout=self.request_timeout,
        )

    def _provider(self, provider: str, model: str) -> Any:
        cache_key = (provider, model)
        if cache_key not in self._provider_cache:
            self._provider_cache[cache_key] = self._create_provider(provider, model)
        return self._provider_cache[cache_key]

    def bind_provider(self, provider: str, model: str) -> Any:
        provider_name = self._normalize_provider(provider)
        model_name = self._canonical_model(provider_name, model)
        return self._provider(provider_name, model_name)

    @staticmethod
    def _resolve_prompt(
        prompt: Any,
        default_system_message: str,
    ) -> tuple[str, str]:
        request_system_message = default_system_message
        request_prompt = prompt
        if isinstance(prompt, dict):
            request_prompt = prompt.get("prompt", "")
            if "system_message" in prompt:
                request_system_message = str(prompt.get("system_message") or "")
            elif not isinstance(request_prompt, str):
                request_prompt = json.dumps(prompt, ensure_ascii=False)
        return str(request_prompt), request_system_message

    def route(
        self,
        provider: str,
        model: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> Callable[[Any], str]:
        provider_name = self._normalize_provider(provider)
        model_name = self._canonical_model(provider_name, model)
        provider_client = self._provider(provider_name, model_name)
        default_request_kwargs = dict(request_kwargs or {})
        default_system_message = str(system_message or "")

        def llm_callable(prompt: Any) -> str:
            request_prompt, request_system_message = self._resolve_prompt(
                prompt,
                default_system_message,
            )
            return provider_client.generate(
                request_prompt,
                system_message=request_system_message,
                request_kwargs=dict(default_request_kwargs),
            )

        setattr(llm_callable, "provider_client", provider_client)
        setattr(llm_callable, "provider_name", provider_name)
        setattr(llm_callable, "model_name", model_name)
        return llm_callable

    def route_async(
        self,
        provider: str,
        model: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> Callable[[Any], Any]:
        provider_name = self._normalize_provider(provider)
        model_name = self._canonical_model(provider_name, model)
        provider_client = self._provider(provider_name, model_name)
        default_request_kwargs = dict(request_kwargs or {})
        default_system_message = str(system_message or "")

        async def llm_callable(prompt: Any) -> str:
            request_prompt, request_system_message = self._resolve_prompt(
                prompt,
                default_system_message,
            )
            request_payload = {
                "system_message": request_system_message,
                "request_kwargs": dict(default_request_kwargs),
            }
            if hasattr(provider_client, "async_generate"):
                return await provider_client.async_generate(
                    request_prompt,
                    **request_payload,
                )
            return await asyncio.to_thread(
                provider_client.generate,
                request_prompt,
                **request_payload,
            )

        setattr(llm_callable, "provider_client", provider_client)
        setattr(llm_callable, "provider_name", provider_name)
        setattr(llm_callable, "model_name", model_name)
        return llm_callable


LLMrouter = NetworkEngineLLMRouter


__all__ = [
    "LLMrouter",
    "NetworkEngineLLMRouter",
    "NetworkEngineProviderError",
    "NetworkEngineOllamaProvider",
    "NetworkEngineOpenAIProvider",
    "NetworkEngineOpenRouterProvider",
]
