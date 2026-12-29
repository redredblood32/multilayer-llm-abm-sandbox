"""Thread/task-local call labels for optional survey response observation."""
from contextlib import contextmanager
from contextvars import ContextVar
import inspect
import threading
from uuid import uuid4

_scope = ContextVar("pathway_preview_scope", default={})
_role = ContextVar("pathway_preview_role", default=None)


@contextmanager
def preview_scope(**identity):
    token = _scope.set(identity)
    try:
        yield
    finally:
        _scope.reset(token)


@contextmanager
def preview_role(role):
    token = _role.set(role)
    try:
        yield
    finally:
        _role.reset(token)


class ObservedClient:
    """Each respondent owns a wrapper; provider settings/attributes pass through."""
    def __init__(self, client, sink, role):
        self.client, self.sink, self.role = client, sink, role
        self._counts = {}
        self._pending = threading.local()
        try:
            parameters = inspect.signature(client.generate).parameters.values()
        except (AttributeError, TypeError, ValueError):
            parameters = []
        self._streaming = any(p.name == "on_text_delta" or p.kind == p.VAR_KEYWORD for p in parameters)

    def __getattr__(self, name):
        return getattr(self.client, name)

    def publish_validated(self, text):
        """Publish a deferred boundary answer only after task validation."""
        identity = getattr(self._pending, "identity", None)
        self._pending.identity = None
        if identity is None or not isinstance(text, str) or not text:
            return
        try:
            self.sink({**identity, "text": text, "status": "streaming"})
            self.sink({**identity, "text": "", "status": "validated"})
        except Exception:
            pass

    def discard_unvalidated(self):
        """Forget a deferred result that failed the caller's validation."""
        self._pending.identity = None

    def generate(self, *args, **kwargs):
        self.discard_unvalidated()
        scope = dict(_scope.get())
        role = _role.get() or self.role
        key = (scope.get("question_id"), tuple(scope.get("question_ids", ())), role)
        self._counts[key] = self._counts.get(key, 0) + 1
        identity = {**scope, "role": role, "call_id": uuid4().hex, "call_number": self._counts[key]}
        # Boundary-enabled calls defer publication until task validation
        # succeeds; unvalidated final content must not reach the preview.
        deferred = bool(
            (kwargs.get("request_kwargs") or {}).get("final_answer_boundary")
        )
        emitted = False

        def emit(text="", status="streaming"):
            nonlocal emitted
            emitted = emitted or bool(text)
            try:
                self.sink({**identity, "text": text, "status": status})
            except Exception:
                pass

        emit()
        try:
            if self._streaming:
                kwargs["on_text_delta"] = emit
            result = self.client.generate(*args, **kwargs)
            if not emitted and isinstance(result, str) and not deferred:
                emit(result)
            elif deferred and isinstance(result, str):
                self._pending.identity = identity
            emit(status="received")
            return result
        except BaseException:
            self.discard_unvalidated()
            emit(status="incomplete")
            raise
