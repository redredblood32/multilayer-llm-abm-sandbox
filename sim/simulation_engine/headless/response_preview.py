"""Lossy, bounded response/input preview. Only the daemon thread touches disk/tokens."""

from __future__ import annotations

from collections import OrderedDict, deque
from pathlib import Path
import threading
from typing import Any

from .atomic_io import atomic_write_json


TOKEN_LIMIT = 2000
QUEUE_CAPACITY = 256
INPUT_QUEUE_CAPACITY = 32
# Matches response_preview_context.INPUT_CHAR_LIMIT; re-applied defensively.
INPUT_CHAR_LIMIT = 24_000
CHUNK_CHARS = 2048
WRITE_INTERVAL = 0.25
CALL_NUMBER_CAPACITY = 4096
SCHEMA_VERSION = "simulation_response_preview.v2"
# Response-only snapshots written by earlier workers remain readable.
SUPPORTED_SCHEMA_VERSIONS = ("simulation_response_preview.v1", SCHEMA_VERSION)


class ResponsePreviewWriter:
    def __init__(self, run_dir: Path, *, project_id: str, attempt_id: str):
        self.path = Path(run_dir) / "progress" / "response_preview.json"
        self.identity = {"project_id": project_id, "attempt_id": attempt_id}
        self._queue: deque[dict] = deque(maxlen=QUEUE_CAPACITY)
        self._input_queue: deque[dict] = deque(maxlen=INPUT_QUEUE_CAPACITY)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._dropped = 0
        self._input_dropped = 0
        self._published_dropped = (0, 0)
        self._entries: list[dict] = []
        self._input_entries: list[dict] = []
        self._response_trimmed = False
        self._input_trimmed = False
        self._call_numbers: OrderedDict[str, int] = OrderedDict()
        self._call_sequence = 0
        self._revision = 0
        self._encoder: Any = None
        self._dirty = False
        self._fragment_sequence = 0

    def submit(self, event: dict) -> None:
        """Never wait, tokenize, write, or invoke UI code on a model call thread."""
        if self._stop.is_set():
            return
        if not self._lock.acquire(blocking=False):
            if event.get("channel") == "input":
                self._input_dropped += 1
            else:
                self._dropped += 1
            return
        try:
            text = event.get("text", "")
            if event.get("channel") == "input":
                # One bounded event per call; the full prompt is never retained.
                if len(text) > INPUT_CHAR_LIMIT:
                    event = {**event, "text": text[-INPUT_CHAR_LIMIT:], "truncated": True}
                if len(self._input_queue) == INPUT_QUEUE_CAPACITY:
                    self._input_dropped += 1
                self._input_queue.append(event)
                return
            # Bound work even for an unusually large single provider chunk.
            if len(text) > CHUNK_CHARS * 4:
                text = text[-CHUNK_CHARS * 4:]
                self._dropped += 1
            for start in range(0, max(1, len(text)), CHUNK_CHARS):
                if len(self._queue) == QUEUE_CAPACITY:
                    self._dropped += 1
                self._queue.append({**event, "text": text[start:start + CHUNK_CHARS]})
        finally:
            self._lock.release()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="simulation-response-preview", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        # No join or flush: terminal computation/publication never waits on preview I/O.
        self._stop.set()

    def _label(self, event: dict) -> str:
        """Same call number in both panes; unrelated concurrent calls differ."""
        call_id = event["call_id"]
        number = self._call_numbers.get(call_id)
        if number is None:
            self._call_sequence += 1
            number = self._call_numbers[call_id] = self._call_sequence
            while len(self._call_numbers) > CALL_NUMBER_CAPACITY:
                self._call_numbers.popitem(last=False)
        return f"{event.get('element_type')} · {event.get('role')} · {event.get('element_id')} · call {number}"

    def _drain(self) -> None:
        with self._lock:
            events = list(self._queue)
            self._queue.clear()
            inputs = list(self._input_queue)
            self._input_queue.clear()
        for event in inputs:
            self._fragment_sequence += 1
            text = event.get("text", "")
            self._input_entries.append({
                **{key: event[key] for key in ("element_type", "element_id", "role", "call_id")},
                "label": self._label(event), "status": "sent", "text": text,
                "truncated": bool(event.get("truncated")),
                "fragment_id": f"input-{self._fragment_sequence}",
                # Tokenized once here; trimming reuses the cached count.
                "token_count": len(self._encoder.encode(text, disallowed_special=())),
            })
            self._dirty = True
        if inputs:
            self._trim_input()
        for event in events:
            status = event["status"]
            call_id = event["call_id"]
            label = self._label(event)
            if status != "streaming":
                for entry in self._entries:
                    if entry["call_id"] == call_id:
                        entry["status"] = status
                self._dirty = True
                continue
            if not event["text"]:
                continue
            if self._entries and self._entries[-1]["call_id"] == call_id:
                self._entries[-1]["text"] += event["text"]
            else:
                self._fragment_sequence += 1
                self._entries.append({**event, "label": label, "fragment_id": str(self._fragment_sequence)})
            self._trim()
            self._dirty = True

    def _tail_within(self, text: str, budget: int) -> str:
        # A token boundary can bisect a UTF-8 character. Drop that partial
        # character, then re-encode to enforce the actual displayed budget.
        tokens = self._encoder.encode(text, disallowed_special=())
        text = self._encoder.decode(tokens[-budget:], errors="ignore") if budget > 0 else ""
        tokens = self._encoder.encode(text, disallowed_special=())
        while len(tokens) > budget:
            text = text[1:]
            tokens = self._encoder.encode(text, disallowed_special=())
        return text

    def _trim(self) -> None:
        # Count retained text per labelled fragment; labels do not consume the budget.
        remaining = TOKEN_LIMIT
        retained: list[dict] = []
        for entry in reversed(self._entries):
            tokens = self._encoder.encode(entry["text"], disallowed_special=())
            truncated = len(tokens) > remaining
            if truncated:
                self._response_trimmed = True
                entry = {**entry, "text": self._tail_within(entry["text"], remaining)}
                tokens = self._encoder.encode(entry["text"], disallowed_special=())
            if entry["text"]:
                retained.append(entry)
            remaining -= len(tokens)
            if remaining <= 0 or truncated:
                break
        if len(retained) < len(self._entries):
            self._response_trimmed = True
        self._entries = list(reversed(retained))

    def _trim_input(self) -> None:
        remaining = TOKEN_LIMIT
        retained: list[dict] = []
        for entry in reversed(self._input_entries):
            if entry["token_count"] > remaining:
                text = self._tail_within(entry["text"], remaining)
                if text:
                    retained.append({**entry, "text": text, "truncated": True,
                                     "token_count": len(self._encoder.encode(text, disallowed_special=()))})
                self._input_trimmed = True
                break
            retained.append(entry)
            remaining -= entry["token_count"]
        if len(retained) < len(self._input_entries):
            self._input_trimmed = True
        self._input_entries = list(reversed(retained))

    def _publish(self) -> None:
        dropped = (self._dropped, self._input_dropped)
        if not self._dirty and self._published_dropped == dropped:
            return
        self._revision += 1
        atomic_write_json(self.path, {
            "schema_version": SCHEMA_VERSION, **self.identity,
            "revision": self._revision, "entries": self._entries,
            "dropped_updates": self._dropped,
            "token_limit": TOKEN_LIMIT,
            "token_count": sum(len(self._encoder.encode(e["text"], disallowed_special=())) for e in self._entries),
            "truncated": self._response_trimmed,
            "input_entries": self._input_entries,
            "input_dropped_updates": self._input_dropped,
            "input_token_count": sum(e["token_count"] for e in self._input_entries),
            "input_truncated": self._input_trimmed or any(e["truncated"] for e in self._input_entries),
        })
        self._dirty = False
        self._published_dropped = dropped

    def _run(self) -> None:
        try:
            import tiktoken
            self._encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:
            return  # Optional preview cannot prevent simulation startup.
        while not self._stop.is_set():
            try:
                self._drain()
                self._publish()
            except Exception:
                self._dirty = True  # Retry later without failing the worker.
            self._stop.wait(WRITE_INTERVAL)
