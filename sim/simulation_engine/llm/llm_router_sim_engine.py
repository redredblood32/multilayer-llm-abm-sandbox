"""Simulation-owned provider adapters and synchronous/asynchronous LLM router."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Callable

import httpx
import requests

from simulation_engine import gemini_openrouter
from simulation_engine.mistral_openrouter import MISTRAL_OUTPUT_LIMITS, prepare_mistral_options

from simulation_engine.llm import final_answer_boundary as sim_engine_boundary
from simulation_engine.llm.response_preview_context import emit_input_preview, text_delta_callback
from simulation_engine.llm.streaming import ResponseStream

from simulation_engine.llm.llm_model_capabilities_sim_engine import (
    get_model_capability,
    is_qwen38_model, uses_model_specific_controls,
    validate_model_request_kwargs, validate_ollama_thinking_metadata,
    model_aliases_by_provider,
    request_fields_for_model,
)


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def _load_provider_config(config_dir: Path, provider: str) -> dict[str, Any]:
    path = config_dir / f"{provider}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing provider config file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid JSON object in {path}")
    return value


def _require_api_key(config: dict[str, Any], provider: str, filename: str) -> str:
    key = str(config.get("apikey", "")).strip()
    if not key:
        raise ValueError(f"{provider} API key is empty in {filename}")
    return key


def _extract_message(data: dict[str, Any]) -> dict[str, Any]:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return {}
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    return message if isinstance(message, dict) else {}


def _extract_content(data: dict[str, Any]) -> str:
    message = _extract_message(data)
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        first = tool_calls[0]
        function = first.get("function") if isinstance(first, dict) else None
        arguments = function.get("arguments") if isinstance(function, dict) else None
        if isinstance(arguments, str):
            return arguments
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content or "")


PROVIDER_ROUTING_KEYS = {
    "only",
    "order",
    "allow_fallbacks",
    "require_parameters",
    "quantizations",
    "ignore",
    "sort",
}


def _pop_provider_routing(options: dict[str, Any]) -> dict[str, Any] | None:
    """Consume validated OpenRouter endpoint routing; never a generation field."""
    routing = options.pop("provider", None)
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


def _extract_response_package(data: dict[str, Any]) -> dict[str, Any]:
    message = _extract_message(data)
    package: dict[str, Any] = {"content": _extract_content(data)}
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        package["finish_reason"] = choices[0].get("finish_reason")
    for key in ("tool_calls", "reasoning", "reasoning_details"):
        if key in message:
            package[key] = message.get(key)
    usage = data.get("usage")
    if isinstance(usage, dict):
        package["usage"] = dict(usage)
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict) and "reasoning_tokens" in details:
            package["reasoning_tokens"] = details.get("reasoning_tokens")
    if isinstance(data.get("id"), str):
        package["response_id"] = data["id"]
    if isinstance(data.get("model"), str):
        package["response_model"] = data["model"]
    return package


def _forced_tool_name(payload: dict[str, Any]) -> str:
    choice = payload.get("tool_choice")
    function = choice.get("function") if isinstance(choice, dict) else None
    return str(function.get("name") or "").strip() if isinstance(function, dict) else ""


def _enforce_forced_tool(package: dict[str, Any], expected_name: str) -> None:
    if not expected_name:
        return
    calls = package.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1:
        package["content"] = ""
        package["tool_call_error"] = (
            f"Expected exactly one {expected_name!r} tool call."
        )
        return
    call = calls[0]
    function = call.get("function") if isinstance(call, dict) else None
    actual = str(function.get("name") or "").strip() if isinstance(function, dict) else ""
    arguments = function.get("arguments") if isinstance(function, dict) else None
    if actual != expected_name:
        package["content"] = ""
        package["tool_call_error"] = (
            f"Expected tool {expected_name!r}, received {actual!r}."
        )
    elif not isinstance(arguments, str) or not arguments.strip():
        package["content"] = ""
        package["tool_call_error"] = "Forced tool arguments were missing."
    else:
        package["content"] = arguments
        package["tool_call_name"] = actual


def _sanitize_error_text(text: Any, secrets: tuple[str, ...] = ()) -> str:
    """Bound provider errors and remove credentials or credential-shaped values."""
    sanitized = str(text or "").replace("\n", " ")
    for secret in secrets:
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    sanitized = re.sub(
        r"(?i)(authorization|api[-_ ]?key)\s*[:=]\s*(?:bearer\s+)?[^\s,;]+",
        r"\1=[REDACTED]",
        sanitized,
    )
    sanitized = re.sub(r"\bsk-[A-Za-z0-9._-]+", "[REDACTED]", sanitized)
    return sanitized[:320]


def _authorization_secrets(headers: dict[str, str]) -> tuple[str, ...]:
    return tuple(
        value.removeprefix("Bearer ")
        for key, value in headers.items()
        if key.casefold() == "authorization"
    )


def _checked_json_response(
    provider: str,
    response: Any,
    *,
    secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    if response.status_code >= 400:
        snippet = _sanitize_error_text(response.text, secrets)
        raise RuntimeError(f"{provider} HTTP {response.status_code}: {snippet}")
    try:
        body = response.json()
    except ValueError as exc:
        raise RuntimeError(f"{provider} returned non-JSON response") from exc
    if not isinstance(body, dict):
        raise RuntimeError(f"{provider} returned JSON that is not an object")
    return body


def _post_json(
    provider: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: int,
) -> dict[str, Any]:
    secrets = _authorization_secrets(headers)
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError(
            f"{provider} request failed: {_sanitize_error_text(exc, secrets)}"
        ) from exc
    return _checked_json_response(provider, response, secrets=secrets)


async def _post_json_async(
    provider: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: int,
) -> dict[str, Any]:
    secrets = _authorization_secrets(headers)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"{provider} request failed: {_sanitize_error_text(exc, secrets)}"
        ) from exc
    return _checked_json_response(provider, response, secrets=secrets)


def _stream_payload(provider: str, payload: dict[str, Any]) -> dict[str, Any]:
    result = {**payload, "stream": True}
    if provider == "OpenAI":
        result["stream_options"] = {"include_usage": True}
    return result


def _post_stream(provider, url, headers, payload, timeout, on_text_delta) -> dict:
    decoder = ResponseStream(ollama=provider == "Ollama", on_text_delta=on_text_delta)
    secrets = _authorization_secrets(headers)
    try:
        with requests.post(url, headers=headers, json=payload, timeout=timeout, stream=True) as response:
            if response.status_code >= 400:
                _checked_json_response(provider, response, secrets=secrets)
            response.encoding = "utf-8"
            for line in response.iter_lines(chunk_size=64, decode_unicode=True):
                decoder.line(line)
                if decoder.done:
                    break
            return decoder.result()
    except Exception as exc:
        raise RuntimeError(f"{provider} stream failed: {_sanitize_error_text(exc, secrets)}") from exc


async def _post_stream_async(provider, url, headers, payload, timeout, on_text_delta) -> dict:
    decoder = ResponseStream(ollama=provider == "Ollama", on_text_delta=on_text_delta)
    secrets = _authorization_secrets(headers)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                if response.status_code >= 400:
                    await response.aread()
                    _checked_json_response(provider, response, secrets=secrets)
                response.encoding = "utf-8"
                async for line in response.aiter_lines():
                    decoder.line(line)
                    if decoder.done:
                        break
                return decoder.result()
    except Exception as exc:
        raise RuntimeError(f"{provider} stream failed: {_sanitize_error_text(exc, secrets)}") from exc


def _reject_unsupported_new_settings(provider: str, model: str, options: dict[str, Any]) -> None:
    capability = get_model_capability(provider, model)
    limit = capability.max_output_tokens if capability else None
    if limit is not None and "max_tokens" in options:
        value = options["max_tokens"]
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= limit:
            raise ValueError(f"max_tokens must be an integer from 1 through {limit} for {provider}/{model}")
    new_fields = {"top_k", "min_p", "repetition_penalty", "reasoning_max_tokens"}
    if not uses_model_specific_controls(provider, model) and new_fields.intersection(options):
        raise ValueError(f"Unsupported request settings for {provider}/{model}: {sorted(new_fields.intersection(options))}")


def _pop_reasoning(
    options: dict[str, Any],
    *,
    provider: str,
    model: str,
) -> tuple[str, Any] | None:
    capability = get_model_capability(provider, model)
    reasoning = capability.reasoning if capability is not None else None
    supplied = "reasoning_effort" in options
    if reasoning is None:
        if supplied:
            options.pop("reasoning_effort", None)
            raise ValueError(
                f"Model {model!r} for provider {provider!r} does not support "
                "reasoning_effort"
            )
        return None
    selection = str(options.pop("reasoning_effort", reasoning.default) or "").strip().lower()
    try:
        return reasoning.mode, reasoning.native_value(selection)
    except ValueError as exc:
        raise ValueError(f"Invalid reasoning_effort for {provider}/{model}: {exc}") from exc


class SimulationEngineOpenAIProvider:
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
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _payload(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int]:
        options = dict(request_kwargs or {})
        timeout = int(options.pop("timeout", self.request_timeout))
        _reject_unsupported_new_settings("openai", self.model, options)
        reasoning = _pop_reasoning(options, provider="openai", model=self.model)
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
            if key in options:
                payload_key = (
                    "max_completion_tokens"
                    if self.model in {"gpt-5.6-luna", "gpt-6-luna"} and key == "max_tokens"
                    else key
                )
                payload[payload_key] = options[key]
        if reasoning is not None:
            _mode, native = reasoning
            payload["reasoning_effort"] = native
        return payload, timeout

    def generate(self, prompt: str, *, system_message: str = "", request_kwargs: dict[str, Any] | None = None, on_text_delta: Callable[[str], None] | None = None) -> str:
        payload, timeout = self._payload(prompt, system_message=system_message, request_kwargs=request_kwargs)
        if on_text_delta is not None:
            payload = _stream_payload("OpenAI", payload)
            return _extract_content(_post_stream("OpenAI", self.url, self._headers(), payload, timeout, on_text_delta))
        return _extract_content(_post_json("OpenAI", self.url, self._headers(), payload, timeout))

    async def async_generate(self, prompt: str, *, system_message: str = "", request_kwargs: dict[str, Any] | None = None, on_text_delta: Callable[[str], None] | None = None) -> str:
        payload, timeout = self._payload(prompt, system_message=system_message, request_kwargs=request_kwargs)
        if on_text_delta is not None:
            payload = _stream_payload("OpenAI", payload)
            return _extract_content(await _post_stream_async("OpenAI", self.url, self._headers(), payload, timeout, on_text_delta))
        return _extract_content(await _post_json_async("OpenAI", self.url, self._headers(), payload, timeout))


class SimulationEngineOllamaProvider:
    DEFAULT_HOST = "http://localhost:11434"
    GENERATE_PATH = "/api/generate"
    GENERIC_OPTION_MAP = {
        "max_tokens": "num_predict",
        "temperature": "temperature",
        "top_p": "top_p",
        "seed": "seed",
        "top_k": "top_k", "min_p": "min_p",
        "presence_penalty": "presence_penalty", "repetition_penalty": "repeat_penalty",
    }
    MODEL_OPTION_ALLOWLIST = {
        model: {"num_predict", "temperature", "top_p", "seed"}
        for model in (
            "hermes-4:405b",
            "hermes-4:70b",
            "gpt-oss:20b-cloud",
            "gpt-oss:120b-cloud",
            "deepseek-v4-pro:cloud",
            "gemma4:cloud",
            "gemma4:31b",
            "glm-5.3-flash:cloud",
            "qwen3.5:9b",
            "qwen3.6:35b-a3b",
        )
    }

    MODEL_OPTION_ALLOWLIST["qwen3.8:27b"] = {
        "num_predict", "temperature", "top_p", "seed", "top_k", "min_p",
        "presence_penalty", "repeat_penalty",
    }

    def verify_thinking_controls(self, reasoning_effort: str = "xhigh") -> dict[str, Any]:
        show_url = self.url.removesuffix(self.GENERATE_PATH) + "/api/show"
        metadata = _post_json("Ollama", show_url, self._headers(), {"model": self.model}, self.request_timeout)
        validate_ollama_thinking_metadata(self.model, metadata, reasoning_effort)
        return metadata

    def __init__(self, model: str, config: dict[str, Any], request_timeout: int = 120):
        self.model = model
        self.request_timeout = int(request_timeout)
        host = str(config.get("host") or self.DEFAULT_HOST).strip()
        if not host.startswith(("http://", "https://")):
            host = f"http://{host}"
        self.url = host if host.endswith(self.GENERATE_PATH) else f"{host.rstrip('/')}{self.GENERATE_PATH}"
        self.api_key = str(config.get("apikey", "")).strip()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _payload(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int]:
        request_options = dict(request_kwargs or {})
        timeout = int(request_options.pop("timeout", self.request_timeout))
        _reject_unsupported_new_settings("ollama", self.model, request_options)
        task_format = request_options.pop("format", None)
        if is_qwen38_model("ollama", self.model):
            validate_model_request_kwargs("ollama", self.model, request_options)
        reasoning = _pop_reasoning(request_options, provider="ollama", model=self.model)
        mapped = {
            target: request_options[source]
            for source, target in self.GENERIC_OPTION_MAP.items()
            if source in request_options
        }
        if "num_predict" in request_options:
            mapped["num_predict"] = request_options["num_predict"]
        allowed = self.MODEL_OPTION_ALLOWLIST.get(self.model, set())
        payload: dict[str, Any] = {
            "model": self.model,
            "system": system_message or "",
            "prompt": prompt,
            "stream": False,
            "options": {key: value for key, value in mapped.items() if key in allowed},
        }
        if task_format is not None:
            payload["format"] = task_format
        if reasoning is not None:
            _mode, native = reasoning
            payload["think"] = native
        capability = get_model_capability("ollama", self.model)
        if (
            capability is not None
            and capability.structured_output_mode == "json_object"
            and "format" not in payload
        ):
            payload["format"] = "json"
        return payload, timeout

    @staticmethod
    def _content(data: dict[str, Any]) -> str:
        value = data.get("response", "")
        return value if isinstance(value, str) else str(value or "")

    def generate(self, prompt: str, *, system_message: str = "", request_kwargs: dict[str, Any] | None = None, on_text_delta: Callable[[str], None] | None = None) -> str:
        payload, timeout = self._payload(prompt, system_message=system_message, request_kwargs=request_kwargs)
        if on_text_delta is not None:
            payload = _stream_payload("Ollama", payload)
            return self._content(_post_stream("Ollama", self.url, self._headers(), payload, timeout, on_text_delta))
        return self._content(_post_json("Ollama", self.url, self._headers(), payload, timeout))

    async def async_generate(self, prompt: str, *, system_message: str = "", request_kwargs: dict[str, Any] | None = None, on_text_delta: Callable[[str], None] | None = None) -> str:
        payload, timeout = self._payload(prompt, system_message=system_message, request_kwargs=request_kwargs)
        if on_text_delta is not None:
            payload = _stream_payload("Ollama", payload)
            return self._content(await _post_stream_async("Ollama", self.url, self._headers(), payload, timeout, on_text_delta))
        return self._content(await _post_json_async("Ollama", self.url, self._headers(), payload, timeout))


class SimulationEngineOpenRouterProvider:
    ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
    BOUNDARY_MODULE = sim_engine_boundary
    ALLOWED_REQUEST_KWARGS = {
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
        "top_k", "min_p", "repetition_penalty",
    }

    def __init__(self, model: str, config: dict[str, Any], request_timeout: int = 120):
        self.model = model
        self.request_timeout = int(request_timeout)
        self.url = str(config.get("base_url") or self.ENDPOINT).strip()
        self.api_key = _require_api_key(config, "OpenRouter", "openrouter.json")
        self.http_referer = str(config.get("http_referer", "")).strip()
        self.x_title = str(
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

    def _headers(self) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        if self.http_referer:
            headers["HTTP-Referer"] = self.http_referer
        if self.x_title:
            headers["X-OpenRouter-Title"] = self.x_title
        return headers

    def _payload(
        self,
        prompt: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
        suppress_default_response_format: bool = False,
    ) -> tuple[dict[str, Any], int]:
        options = dict(request_kwargs or {})
        timeout = int(options.pop("timeout", self.request_timeout))
        if self.model in MISTRAL_OUTPUT_LIMITS:
            options = prepare_mistral_options(self.model, options)
        _reject_unsupported_new_settings("openrouter", self.model, options)
        if self.model == gemini_openrouter.GEMINI_38_FLASH:
            reasoning = get_model_capability("openrouter", self.model).reasoning
            options = gemini_openrouter.prepare_gemini_flash_options(options, reasoning)
        if self.model == "z-ai/glm-5.3":
            transport_fields = {"reasoning", "provider", "response_format", "tools", "tool_choice", "parallel_tool_calls"}
            canonical = {key: value for key, value in options.items() if key not in transport_fields}
            if "reasoning" in options:
                native = options["reasoning"]
                if not isinstance(native, dict):
                    raise ValueError("GLM-5.3 reasoning must be a dictionary")
                if set(native) - {"effort", "enabled", "exclude"}:
                    raise ValueError("GLM-5.3 reasoning supports effort, enabled and exclude only; no token budget")
                if "enabled" in native and (not isinstance(native["enabled"], bool) or not native["enabled"]):
                    raise ValueError("GLM-5.3 reasoning is mandatory and cannot be disabled")
                if "exclude" in native and not isinstance(native["exclude"], bool):
                    raise ValueError("GLM-5.3 reasoning.exclude must be a boolean")
                if "effort" in native and "reasoning_effort" in canonical:
                    raise ValueError("Use either canonical reasoning_effort or native reasoning.effort")
                canonical.setdefault("reasoning_effort", native.get("effort", "max"))
                validate_model_request_kwargs("openrouter", self.model, canonical)
                effort = get_model_capability("openrouter", self.model).reasoning.native_value(canonical["reasoning_effort"])
                options["reasoning"] = {**native, "effort": effort}
                options.pop("reasoning_effort", None)
            else:
                validate_model_request_kwargs("openrouter", self.model, canonical)
        if is_qwen38_model("openrouter", self.model):
            transport_fields = {"reasoning", "provider", "response_format", "tools", "tool_choice", "parallel_tool_calls"}
            canonical = {key: value for key, value in options.items() if key not in transport_fields}
            native = options.get("reasoning")
            if native is not None:
                if not isinstance(native, dict):
                    raise ValueError("OpenRouter reasoning must be a dictionary")
                if self.model == "qwen/qwen3.8-27b":
                    if set(native) != {"effort"} or native["effort"] not in {"none", "low", "medium", "xhigh"}:
                        raise ValueError("Qwen3.8 27B reasoning requires effort none/low/medium/xhigh")
                    canonical.setdefault("reasoning_effort", "off" if native["effort"] == "none" else native["effort"])
                else:
                    if set(native) - {"enabled", "max_tokens"} or not isinstance(native.get("enabled", True), bool):
                        raise ValueError("Qwen3.8 Flash reasoning supports enabled and optional max_tokens only")
                    canonical.setdefault("reasoning_effort", "on" if native.get("enabled", True) else "off")
                    if "max_tokens" in native:
                        canonical.setdefault("reasoning_max_tokens", native["max_tokens"])
            mode = str(canonical.get("reasoning_effort", get_model_capability("openrouter", self.model).reasoning.default)).strip().lower()
            if self.model == "qwen/qwen3.8-flash" and mode == "off":
                canonical.pop("reasoning_max_tokens", None)
            validate_model_request_kwargs("openrouter", self.model, canonical)
            budget = canonical.get("reasoning_max_tokens")
            options.pop("reasoning_max_tokens", None)
            if native is not None and self.model == "qwen/qwen3.8-flash":
                options["reasoning"] = {"enabled": mode != "off"}
                if budget is not None and mode != "off":
                    options["reasoning"]["max_tokens"] = budget
        else:
            budget = None
        if "reasoning" in options and "reasoning_effort" in options:
            raise ValueError("OpenRouter request kwargs cannot contain both 'reasoning' and 'reasoning_effort'")
        if "reasoning" in options:
            if not isinstance(options["reasoning"], dict):
                raise ValueError("OpenRouter request kwarg 'reasoning' must be a dictionary")
        else:
            reasoning = _pop_reasoning(options, provider="openrouter", model=self.model)
            if reasoning is not None:
                mode, native = reasoning
                options["reasoning"] = {"enabled": bool(native)} if mode == "toggle" else {"effort": str(native)}
        if self.model == "qwen/qwen3.8-flash" and budget is not None and options.get("reasoning", {}).get("enabled", True):
            options["reasoning"]["max_tokens"] = budget
        provider_routing = _pop_provider_routing(options)
        if uses_model_specific_controls("openrouter", self.model):
            provider_routing = {**(provider_routing or {}), "require_parameters": True}
        capability = get_model_capability("openrouter", self.model)
        if (
            not suppress_default_response_format
            and capability is not None
            and capability.structured_output_mode == "json_object"
            and "response_format" not in options
            and "tools" not in options
        ):
            options["response_format"] = {"type": "json_object"}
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
            "openrouter", self.model, self.ALLOWED_REQUEST_KWARGS
        )
        for key in allowed_fields:
            if key in options:
                payload[key] = options[key]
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
            suppress_default_response_format=boundary is not None,
        )
        return payload, timeout, boundary

    def _record_request(self, payload: dict[str, Any]) -> None:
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

    def _apply_boundary(self, package: dict[str, Any], boundary: Any) -> None:
        separated = self.BOUNDARY_MODULE.extract_final_answer(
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

    def _finish_package(
        self,
        data: dict[str, Any],
        payload: dict[str, Any],
        boundary: Any = None,
    ) -> dict[str, Any]:
        package = _extract_response_package(data)
        _enforce_forced_tool(package, _forced_tool_name(payload))
        if boundary is not None:
            # Raw diagnostics are recorded before extraction so they survive failure.
            package.update(
                raw_content=str(package.get("content", "")),
                boundary_policy=self.BOUNDARY_MODULE.POLICY,
                boundary_status="invalid",
                content="",
            )
            self.last_response_package = package
            self._apply_boundary(package, boundary)
        else:
            self.last_response_package = package
        return package

    def _finish(self, data: dict[str, Any], payload: dict[str, Any], boundary: Any = None) -> str:
        return str(self._finish_package(data, payload, boundary).get("content", ""))

    @staticmethod
    def _boundary_delta_sink(on_text_delta: Callable[[str], None] | None, boundary: Any) -> Callable[[str], None] | None:
        if boundary is None or on_text_delta is None:
            return on_text_delta
        # Withhold raw streamed deltas from previews; the separated final answer
        # is published only after extraction succeeds. Streamed text is retained
        # in the response package diagnostics.
        buffered: list[str] = []
        return buffered.append

    def generate(self, prompt: str, *, system_message: str = "", request_kwargs: dict[str, Any] | None = None, on_text_delta: Callable[[str], None] | None = None) -> str:
        payload, timeout, boundary = self._prepare_call(prompt, system_message=system_message, request_kwargs=request_kwargs)
        on_text_delta = self._boundary_delta_sink(on_text_delta, boundary)
        self.last_response_package = {}
        if on_text_delta is not None:
            payload = _stream_payload("OpenRouter", payload)
        self._record_request(payload)
        if on_text_delta is not None:
            return self._finish(_post_stream("OpenRouter", self.url, self._headers(), payload, timeout, on_text_delta), payload, boundary)
        return self._finish(_post_json("OpenRouter", self.url, self._headers(), payload, timeout), payload, boundary)

    async def async_generate(self, prompt: str, *, system_message: str = "", request_kwargs: dict[str, Any] | None = None, on_text_delta: Callable[[str], None] | None = None) -> str:
        payload, timeout, boundary = self._prepare_call(prompt, system_message=system_message, request_kwargs=request_kwargs)
        on_text_delta = self._boundary_delta_sink(on_text_delta, boundary)
        self.last_response_package = {}
        if on_text_delta is not None:
            payload = _stream_payload("OpenRouter", payload)
        self._record_request(payload)
        if on_text_delta is not None:
            return self._finish(await _post_stream_async("OpenRouter", self.url, self._headers(), payload, timeout, on_text_delta), payload, boundary)
        return self._finish(await _post_json_async("OpenRouter", self.url, self._headers(), payload, timeout), payload, boundary)


class SimulationEngineLLMRouter:
    DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "llm API"
    PROVIDER_ALIASES = {
        "openai": "openai",
        "gpt": "openai",
        "ollama": "ollama",
        "openrouter": "openrouter",
        "openroute": "openrouter",
    }
    MODEL_ALIASES_BASE = model_aliases_by_provider()
    PROVIDER_CLASSES = {
        "openai": SimulationEngineOpenAIProvider,
        "ollama": SimulationEngineOllamaProvider,
        "openrouter": SimulationEngineOpenRouterProvider,
    }

    def __init__(self, config_dir: str | Path | None = None, request_timeout: int = 120):
        self.config_dir = Path(config_dir) if config_dir else self.DEFAULT_CONFIG_DIR
        self.request_timeout = int(request_timeout)
        self._provider_cache: dict[tuple[str, str], Any] = {}
        self.model_aliases = {
            provider: {_slug(alias): model for alias, model in aliases.items()}
            for provider, aliases in self.MODEL_ALIASES_BASE.items()
        }
        for aliases in self.model_aliases.values():
            for canonical in list(aliases.values()):
                aliases[_slug(canonical)] = canonical

    def _normalize_provider(self, provider: str) -> str:
        normalized = self.PROVIDER_ALIASES.get(_slug(provider))
        if normalized:
            return normalized
        raise ValueError(
            f"Unknown provider {provider!r}. Supported providers: "
            + ", ".join(sorted(self.PROVIDER_CLASSES))
        )

    def _canonical_model(self, provider: str, model: str) -> str:
        canonical = self.model_aliases[provider].get(_slug(model))
        if canonical:
            return canonical
        raise ValueError(
            f"Unknown model {model!r} for provider {provider!r}. Supported models: "
            + ", ".join(sorted(set(self.model_aliases[provider].values())))
        )

    def _provider(self, provider: str, model: str) -> Any:
        key = (provider, model)
        if key not in self._provider_cache:
            config = _load_provider_config(self.config_dir, provider)
            self._provider_cache[key] = self.PROVIDER_CLASSES[provider](
                model=model,
                config=config,
                request_timeout=self.request_timeout,
            )
        return self._provider_cache[key]

    def bind_provider(self, provider: str, model: str) -> Any:
        provider_name = self._normalize_provider(provider)
        model_name = self._canonical_model(provider_name, model)
        return self._provider(provider_name, model_name)

    @staticmethod
    def _resolve_prompt(prompt: Any, default_system: str) -> tuple[str, str]:
        request_prompt = prompt
        request_system = default_system
        if isinstance(prompt, dict):
            request_prompt = prompt.get("prompt", "")
            if "system_message" in prompt:
                request_system = str(prompt.get("system_message") or "")
            if not isinstance(request_prompt, str):
                request_prompt = json.dumps(request_prompt, ensure_ascii=False)
        return str(request_prompt), request_system

    def route(
        self,
        provider: str,
        model: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> Callable[[Any], str]:
        provider_name = self._normalize_provider(provider)
        model_name = self._canonical_model(provider_name, model)
        client = self._provider(provider_name, model_name)
        defaults = dict(request_kwargs or {})
        default_system = str(system_message or "")

        def llm_callable(prompt: Any) -> str:
            request_prompt, request_system = self._resolve_prompt(prompt, default_system)
            emit_input_preview(request_system, request_prompt)
            callback = on_text_delta if on_text_delta is not None else text_delta_callback.get()
            kwargs = {"system_message": request_system, "request_kwargs": dict(defaults)}
            if callback is not None:
                kwargs["on_text_delta"] = callback
            return client.generate(request_prompt, **kwargs)

        setattr(llm_callable, "provider_client", client)
        setattr(llm_callable, "provider_name", provider_name)
        setattr(llm_callable, "model_name", model_name)
        setattr(llm_callable, "request_defaults", dict(defaults))
        setattr(llm_callable, "system_default", default_system)
        return llm_callable

    def route_async(
        self,
        provider: str,
        model: str,
        *,
        system_message: str = "",
        request_kwargs: dict[str, Any] | None = None,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> Callable[[Any], Any]:
        provider_name = self._normalize_provider(provider)
        model_name = self._canonical_model(provider_name, model)
        client = self._provider(provider_name, model_name)
        defaults = dict(request_kwargs or {})
        default_system = str(system_message or "")

        async def llm_callable(prompt: Any) -> str:
            request_prompt, request_system = self._resolve_prompt(prompt, default_system)
            emit_input_preview(request_system, request_prompt)
            kwargs = {
                "system_message": request_system,
                "request_kwargs": dict(defaults),
            }
            callback = on_text_delta if on_text_delta is not None else text_delta_callback.get()
            if callback is not None:
                kwargs["on_text_delta"] = callback
            if hasattr(client, "async_generate"):
                return await client.async_generate(request_prompt, **kwargs)
            return await asyncio.to_thread(client.generate, request_prompt, **kwargs)

        setattr(llm_callable, "provider_client", client)
        setattr(llm_callable, "provider_name", provider_name)
        setattr(llm_callable, "model_name", model_name)
        return llm_callable


LLMrouter = SimulationEngineLLMRouter


__all__ = [
    "LLMrouter",
    "SimulationEngineLLMRouter",
    "SimulationEngineOllamaProvider",
    "SimulationEngineOpenAIProvider",
    "SimulationEngineOpenRouterProvider",
]
