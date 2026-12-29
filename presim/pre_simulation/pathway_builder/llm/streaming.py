"""Streaming wire decoding, independent of the optional response preview."""

from __future__ import annotations

import json
from typing import Any, Callable


class ResponseStream:
    """Reconstruct the existing JSON response contract from SSE or Ollama NDJSON."""

    def __init__(self, *, ollama: bool, on_text_delta: Callable[[str], None]):
        self.ollama = ollama
        self.callback = on_text_delta
        self.done = False
        self._event: list[str] = []
        self._content: list[str] = []
        self._reasoning: list[str] = []
        self._tools: dict[int, dict] = {}
        self._reasoning_details: dict[int, dict] = {}
        self._metadata: dict[str, Any] = {}
        self._finished = False
        self._finish_reason = None

    def _emit(self, text: str) -> None:
        if text:
            try:
                self.callback(text)
            except Exception:
                pass

    def line(self, line: str) -> None:
        if self.done:
            return
        if self.ollama:
            if line.strip():
                self._chunk(json.loads(line))
            return
        if not line:
            if self._event:
                event = "\n".join(self._event)
                self._event.clear()
                if event.strip() == "[DONE]":
                    if not self._finished:
                        raise RuntimeError("Provider stream ended without a finish reason")
                    self.done = True
                else:
                    self._chunk(json.loads(event))
        elif line.startswith("data:"):
            value = line[5:].removeprefix(" ")
            self._event.append(value)
        # SSE comments, event names, ids and retry hints carry no model output.

    def _chunk(self, data: dict) -> None:
        if not isinstance(data, dict):
            raise RuntimeError("Provider stream chunk is not an object")
        if data.get("error"):
            raise RuntimeError(f"Provider stream failed: {data['error']}")
        if self.ollama:
            content = data.get("response", "")
            if isinstance(content, str):
                self._content.append(content)
                self._emit(content)
            self.done = data.get("done") is True
            return

        for key in ("id", "model", "usage"):
            if data.get(key) is not None:
                self._metadata[key] = data[key]
        for choice in data.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue  # Existing non-streamed contract selects the first choice.
            finish = choice.get("finish_reason")
            if finish == "error":
                raise RuntimeError("Provider stream failed during generation")
            if finish is not None:
                self._finished = True
                self._finish_reason = finish
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, list):
                content = "".join(item if isinstance(item, str) else item.get("text", "")
                                  for item in content)
            if isinstance(content, str):
                self._content.append(content)
                self._emit(content)
            if isinstance(delta.get("reasoning"), str):
                self._reasoning.append(delta["reasoning"])
            for detail in delta.get("reasoning_details") or []:
                index = detail.get("index", 0)
                target = self._reasoning_details.setdefault(index, {})
                for key, value in detail.items():
                    if key in {"text", "summary", "data", "signature"} and isinstance(value, str):
                        target[key] = target.get(key, "") + value
                    else:
                        target[key] = value
            for tool in delta.get("tool_calls") or []:
                index = tool.get("index", 0)
                target = self._tools.setdefault(index, {"function": {}})
                for key in ("id", "type"):
                    if tool.get(key):
                        target[key] = tool[key]
                for key, value in (tool.get("function") or {}).items():
                    if isinstance(value, str):
                        target["function"][key] = target["function"].get(key, "") + value
                        if key == "arguments":
                            self._emit(value)

    def result(self) -> dict:
        if not self.done:
            raise RuntimeError("Provider stream ended before completion")
        if self.ollama:
            return {"response": "".join(self._content)}
        message: dict[str, Any] = {"content": "".join(self._content)}
        if self._tools:
            message["tool_calls"] = [self._tools[k] for k in sorted(self._tools)]
        if self._reasoning:
            message["reasoning"] = "".join(self._reasoning)
        if self._reasoning_details:
            message["reasoning_details"] = [self._reasoning_details[k] for k in sorted(self._reasoning_details)]
        return {**self._metadata, "choices": [{"message": message, "finish_reason": self._finish_reason}]}

    def partial_content(self) -> str:
        """Return model text received before a transport or stream failure."""
        return "".join(self._content)



def stream_payload(provider_name, payload):
    result = {**payload, "stream": True}
    if provider_name == "OpenAI":
        result["stream_options"] = {"include_usage": True}
    return result


def post_stream(provider_name, url, headers, payload, timeout, on_text_delta):
    import requests
    decoder = ResponseStream(ollama=provider_name == "Ollama", on_text_delta=on_text_delta)
    try:
        with requests.post(url, headers=headers, json=payload, timeout=timeout, stream=True) as response:
            response.raise_for_status()
            response.encoding = "utf-8"
            for line in response.iter_lines(chunk_size=64, decode_unicode=True):
                decoder.line(line)
                if decoder.done:
                    break
            return decoder.result()
    except Exception as exc:
        error = RuntimeError(
            f"{provider_name} response stream failed: {str(exc) or type(exc).__name__}"
        )
        error.partial_content = decoder.partial_content()
        raise error from exc


async def post_stream_async(provider_name, url, headers, payload, timeout, on_text_delta):
    import httpx
    decoder = ResponseStream(ollama=provider_name == "Ollama", on_text_delta=on_text_delta)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", url, headers=headers, json=payload, timeout=timeout) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    decoder.line(line)
                    if decoder.done:
                        break
                return decoder.result()
    except Exception as exc:
        error = RuntimeError(
            f"{provider_name} response stream failed: {str(exc) or type(exc).__name__}"
        )
        error.partial_content = decoder.partial_content()
        raise error from exc
