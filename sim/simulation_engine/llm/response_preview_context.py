"""Task-local, optional observation of element LLM calls; no UI or file I/O."""

from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
import inspect
from typing import Any, Callable
from uuid import uuid4


preview_sink: ContextVar[Callable[[dict], None] | None] = ContextVar("simulation_preview_sink", default=None)
text_delta_callback: ContextVar[Callable[[str], None] | None] = ContextVar("simulation_text_delta", default=None)
input_preview_callback: ContextVar[Callable[[str, str], None] | None] = ContextVar(
    "simulation_input_preview", default=None)

# Display-only bound applied on the model-call thread before queue insertion.
# Generous for the 2,000-token pane budget; tokenization happens off-thread.
INPUT_CHAR_LIMIT = 24_000


def bounded_input_text(system_message: str, prompt: str, limit: int = INPUT_CHAR_LIMIT) -> tuple[str, bool]:
    """Latest ``limit`` characters of the system + prompt text, without
    copying a full oversized prompt. Never touches the request itself."""
    text = "Prompt\n" + prompt[-limit:]
    if system_message:
        text = "System\n" + system_message[-limit:] + "\n\n" + text
    truncated = len(prompt) > limit or len(system_message) > limit or len(text) > limit
    return text[-limit:], truncated


def emit_input_preview(system_message: Any, prompt: Any) -> None:
    """Publish the text sent to the model at call start; best-effort only."""
    callback = input_preview_callback.get()
    if callback is None:
        return
    try:
        callback(str(system_message or ""), str(prompt or ""))
    except Exception:
        pass  # Observation must never change the computation outcome.


def bind_preview_role(llm: Any, *, element_type: str, element_id: Any, role: str) -> Any:
    """Keep provider attributes intact, and isolate labels across concurrent calls."""
    sink = preview_sink.get()
    if sink is None or not callable(llm):
        return llm

    def begin():
        identity = dict(element_type=element_type, element_id=element_id, role=role,
                        call_id=uuid4().hex)

        def emit(text: str = "", status: str = "streaming") -> None:
            try:
                sink({**identity, "text": text, "status": status})
            except Exception:
                pass  # Observation must never change the computation outcome.

        def emit_input(system_message: str, prompt: str) -> None:
            text, truncated = bounded_input_text(system_message, prompt)
            try:
                sink({**identity, "channel": "input", "text": text, "status": "sent",
                      "truncated": truncated})
            except Exception:
                pass

        emit()
        return emit, (text_delta_callback.set(emit), input_preview_callback.set(emit_input))

    def end(tokens) -> None:
        text_delta_callback.reset(tokens[0])
        input_preview_callback.reset(tokens[1])

    if inspect.iscoroutinefunction(llm):
        @wraps(llm)
        async def observed(*args, **kwargs):
            emit, tokens = begin()
            try:
                result = await llm(*args, **kwargs)
                emit(status="completed")
                return result
            except BaseException:
                emit(status="incomplete")
                raise
            finally:
                end(tokens)
    else:
        @wraps(llm)
        def observed(*args, **kwargs):
            emit, tokens = begin()
            try:
                result = llm(*args, **kwargs)
                emit(status="completed")
                return result
            except BaseException:
                emit(status="incomplete")
                raise
            finally:
                end(tokens)
    return observed
