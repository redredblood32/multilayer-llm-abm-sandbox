"""Disposable, bounded live previews for Pathway provider requests."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from hashlib import sha256
import inspect
import json
from pathlib import Path
import threading
from tempfile import NamedTemporaryFile
from typing import Any, Mapping
from uuid import uuid4


TOKEN_LIMIT = 2000
QUEUE_CAPACITY = 512
WRITE_INTERVAL = 0.25
SCHEMA_VERSION = "pathway_request_previews.v1"


def preview_dir(run_dir: str | Path) -> Path:
    return Path(run_dir) / "progress" / "request_previews"


def index_path(run_dir: str | Path) -> Path:
    return preview_dir(run_dir) / "index.json"


def slot_path(run_dir: str | Path, slot: int) -> Path:
    return preview_dir(run_dir) / f"slot_{int(slot)}.json"


def _atomic_write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        temporary.replace(path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class _ObservedRequestClient:
    def __init__(self, client: Any, observer: "PathwayRequestPreviewObserver", lease: dict[str, Any]):
        self._client = client
        self._observer = observer
        self._lease = lease
        self._call_number = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def _call_identity(self) -> dict[str, Any]:
        self._call_number += 1
        return {
            "slot": self._lease["slot"],
            "request_id": self._lease["request_id"],
            "call_id": uuid4().hex,
            "call_number": self._call_number,
            "label": _entry_label(
                self._lease.get("metadata") or {},
                self._call_number,
            ),
        }

    def _supports_delta(self, method: Any) -> bool:
        try:
            parameters = inspect.signature(method).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(p.name == "on_text_delta" or p.kind == p.VAR_KEYWORD for p in parameters)

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        identity = self._call_identity()
        emitted = False

        def emit(text: str = "", status: str = "streaming") -> None:
            nonlocal emitted
            emitted = emitted or bool(text)
            self._observer.submit({**identity, "text": str(text or ""), "status": status})

        emit()
        try:
            if self._supports_delta(self._client.generate):
                kwargs["on_text_delta"] = emit
            result = self._client.generate(*args, **kwargs)
            if not emitted and isinstance(result, str):
                emit(result)
            emit(status="received")
            return result
        except BaseException:
            emit(status="incomplete")
            raise

    async def async_generate(self, *args: Any, **kwargs: Any) -> Any:
        identity = self._call_identity()
        emitted = False

        def emit(text: str = "", status: str = "streaming") -> None:
            nonlocal emitted
            emitted = emitted or bool(text)
            self._observer.submit({**identity, "text": str(text or ""), "status": status})

        emit()
        try:
            method = self._client.async_generate
            if self._supports_delta(method):
                kwargs["on_text_delta"] = emit
            result = await method(*args, **kwargs)
            if not emitted and isinstance(result, str):
                emit(result)
            emit(status="received")
            return result
        except BaseException:
            emit(status="incomplete")
            raise


class PathwayRequestPreviewObserver:
    """Lease stable concurrency slots and publish lossy per-slot snapshots.

    Each slot owns one small preview file; a lightweight index publishes every
    slot's identity, lifecycle state, and revision so readers only fetch the
    bodies whose revision changed.
    """

    def __init__(self, run_dir: str | Path, *, attempt_id: str, pool_size: int):
        self.directory = Path(run_dir)
        self.attempt_id = str(attempt_id)
        self.pool_size = max(1, min(30, int(pool_size or 1)))
        self.queue: deque[dict[str, Any]] = deque(maxlen=QUEUE_CAPACITY)
        self.lock = threading.RLock()
        self.stopped = threading.Event()
        self.available = list(range(self.pool_size))
        self.affinities: dict[str, dict[str, Any]] = {}
        self.slots = [self._empty_slot(index) for index in range(self.pool_size)]
        self.entries: dict[int, list[dict[str, Any]]] = {}
        self.revisions: dict[int, int] = {}
        self.dirty = set(range(self.pool_size))
        self.index_dirty = True
        self.retiring: dict[int, str] = {}
        self.activations: set[int] = set()
        self.released: set[int] = set()
        self.dropped: dict[int, int] = {}
        self.published_dropped: dict[int, int] = {}
        self.dropped_updates = 0
        self.encoder = None

    @staticmethod
    def _empty_slot(index: int) -> dict[str, Any]:
        return {"slot": index, "request_id": None, "status": "idle", "metadata": {}}

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name="pathway-request-previews", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stopped.set()

    def wait(self, timeout: float = 0.5) -> None:
        if hasattr(self, "thread"):
            self.thread.join(timeout=max(0.0, min(float(timeout), 0.5)))

    def _count_drop(self, event: Mapping[str, Any]) -> None:
        try:
            index = int(event.get("slot", -1))
        except (TypeError, ValueError):
            index = -1
        if 0 <= index < self.pool_size:
            self.dropped[index] = self.dropped.get(index, 0) + 1
        else:
            self.dropped_updates += 1

    def submit(self, event: Mapping[str, Any]) -> None:
        if self.stopped.is_set() or not self.lock.acquire(blocking=False):
            self.dropped_updates += 1
            return
        try:
            if len(self.queue) == QUEUE_CAPACITY:
                self._count_drop(self.queue[0])
            self.queue.append(dict(event))
        finally:
            self.lock.release()

    def _acquire(self, metadata: Mapping[str, Any], affinity: str | None = None) -> dict[str, Any] | None:
        with self.lock:
            if affinity and affinity in self.affinities:
                lease = self.affinities[affinity]
                lease["metadata"] = dict(metadata or {})
                slot = self.slots[int(lease["slot"])]
                slot.update(status="running", metadata=dict(metadata or {}))
                self.index_dirty = True
                return lease
            if not self.available:
                self.dropped_updates += 1
                return None
            slot_index = self.available.pop(0)
            request_id = uuid4().hex
            slot = self.slots[slot_index]
            slot.update(request_id=request_id, status="running", metadata=dict(metadata or {}))
            if slot_index in self.released:
                self.activations.add(slot_index)
            self.retiring.pop(slot_index, None)
            self.index_dirty = True
            lease = {
                "slot": slot_index,
                "request_id": request_id,
                "metadata": dict(metadata or {}),
            }
            if affinity:
                self.affinities[affinity] = lease
            return lease

    def _release(self, lease: Mapping[str, Any], status: str, *, retain: bool = False) -> None:
        with self.lock:
            index = int(lease["slot"])
            slot = self.slots[index]
            if slot.get("request_id") == lease.get("request_id"):
                slot["status"] = status
                if not retain and index not in self.available:
                    self.available.append(index)
                    self.available.sort()
                    self.retiring[index] = str(lease.get("request_id"))
                self.index_dirty = True

    @contextmanager
    def observe(self, client: Any, metadata: Mapping[str, Any], *, affinity: str | None = None, retain: bool = False):
        lease = self._acquire(metadata, affinity)
        if lease is None:
            yield client
            return
        observed = _ObservedRequestClient(client, self, lease)
        try:
            yield observed
        except BaseException:
            self._release(lease, "failed", retain=retain)
            raise
        else:
            self._release(lease, "completed", retain=retain)

    def finish_affinity(self, affinity: str, status: str = "completed") -> None:
        with self.lock:
            lease = self.affinities.pop(str(affinity), None)
        if lease is not None:
            self._release(lease, status)

    def _trim(self, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self.encoder is None:
            remaining = TOKEN_LIMIT * 4
            retained = []
            for original in reversed(entries):
                entry = dict(original)
                text = str(entry.get("text") or "")
                entry["text"] = text[-remaining:] if remaining else ""
                if entry["text"]:
                    retained.append(entry)
                remaining -= len(entry["text"])
                if remaining <= 0:
                    break
            return list(reversed(retained))
        remaining = TOKEN_LIMIT
        retained = []
        for original in reversed(entries):
            entry = dict(original)
            tokens = self.encoder.encode(entry.get("text", ""), disallowed_special=())
            if len(tokens) > remaining:
                entry["text"] = self.encoder.decode(tokens[-remaining:], errors="ignore") if remaining else ""
                tokens = self.encoder.encode(entry["text"], disallowed_special=())
            if entry["text"]:
                retained.append(entry)
            remaining -= len(tokens)
            if remaining <= 0:
                break
        return list(reversed(retained))

    def _drain(self) -> dict[int, str]:
        """Apply queued events, then join and trim each dirty slot once."""
        with self.lock:
            events = list(self.queue)
            self.queue.clear()
            retire = self.retiring.copy()
            self.retiring.clear()
            activations = self.activations.copy()
            self.activations.clear()
            metadata_view = [dict(slot.get("metadata") or {}) for slot in self.slots]
        for index in sorted(activations):
            # Slot reuse lazily reloads retained history so logs stay per-slot.
            try:
                saved = json.loads(slot_path(self.directory, index).read_text("utf-8"))
                self.entries[index] = list(saved.get("entries") or [])
            except (OSError, ValueError, json.JSONDecodeError):
                self.entries[index] = []
            self.released.discard(index)
            self.dirty.add(index)
        for event in events:
            try:
                index = int(event.get("slot", -1))
            except (TypeError, ValueError):
                continue
            if not 0 <= index < self.pool_size:
                continue
            entries = self.entries.setdefault(index, [])
            if event.get("status") == "streaming":
                if entries and entries[-1].get("call_id") == event.get("call_id"):
                    entry = entries[-1]
                    entry.setdefault("_chunks", [entry["text"]]).append(event.get("text", ""))
                else:
                    entries.append({
                        **dict(event),
                        "fragment_id": sha256(f"{event.get('request_id')}:{event.get('call_id')}".encode()).hexdigest(),
                        "label": event.get("label") or _entry_label(
                            metadata_view[index],
                            int(event.get("call_number", 1) or 1),
                        ),
                    })
                self.dirty.add(index)
            else:
                for entry in reversed(entries):
                    if entry.get("call_id") == event.get("call_id"):
                        entry["status"] = event.get("status")
                        self.dirty.add(index)
                        break
        with self.lock:
            dropped_view = dict(self.dropped)
        for index, count in dropped_view.items():
            if self.published_dropped.get(index, 0) != count:
                self.dirty.add(index)
        # Join and tokenize once per dirty slot per cycle, not once per provider delta.
        for index in sorted(self.dirty):
            entries = self.entries.get(index)
            if entries is None:
                continue  # Nothing retained in memory for this slot yet.
            for entry in entries:
                if "_chunks" in entry:
                    entry["text"] = "".join(entry.pop("_chunks"))
            self.entries[index] = self._trim(entries)
        return retire

    def _publish(self, retire: Mapping[int, str] | None = None) -> None:
        retire = dict(retire or {})
        for index in sorted(self.dirty):
            with self.lock:
                header = self.slots[index]
                payload = {
                    "schema_version": SCHEMA_VERSION,
                    "attempt_id": self.attempt_id,
                    "slot": index,
                    "request_id": header.get("request_id"),
                    "revision": self.revisions.get(index, 0) + 1,
                    "entries": list(self.entries.get(index) or []),
                    "token_limit": TOKEN_LIMIT,
                    "dropped_updates": self.dropped.get(index, 0),
                }
            try:
                _atomic_write(slot_path(self.directory, index), payload)
            except Exception:
                continue  # Retry this slot next cycle without blocking the others.
            self.revisions[index] = int(payload["revision"])
            self.published_dropped[index] = self.dropped.get(index, 0)
            self.dirty.discard(index)
        for index, request_id in retire.items():
            if self.slots[index].get("request_id") != request_id:
                continue  # A newer lease owns the slot; never release under it.
            if index in self.dirty:
                self.retiring[index] = request_id  # Do not lose a failed flush.
                continue
            # The final snapshot is durable; worker memory can let the text go.
            self.entries.pop(index, None)
            self.released.add(index)
            self.dropped.pop(index, None)
            self.published_dropped.pop(index, None)
        if self.dirty or self.index_dirty:
            with self.lock:
                self.index_dirty = False
                payload = {
                    "schema_version": SCHEMA_VERSION,
                    "attempt_id": self.attempt_id,
                    "pool_size": self.pool_size,
                    "dropped_updates": self.dropped_updates,
                    "slots": [
                        {
                            "slot": int(slot["slot"]),
                            "request_id": slot.get("request_id"),
                            "status": slot.get("status"),
                            "metadata": dict(slot.get("metadata") or {}),
                            "revision": self.revisions.get(position, 0),
                            "dropped_updates": self.dropped.get(position, 0),
                        }
                        for position, slot in enumerate(self.slots)
                    ],
                }
            try:
                _atomic_write(index_path(self.directory), payload)
            except Exception:
                self.index_dirty = True

    def _run(self) -> None:
        try:
            import tiktoken
            self.encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self.encoder = None
        while True:
            try:
                self._publish(self._drain())
            except Exception:
                pass
            if self.stopped.is_set():
                with self.lock:
                    if not self.queue and not self.retiring:
                        break
            self.stopped.wait(WRITE_INTERVAL)


def _entry_label(metadata: Mapping[str, Any], call_number: int) -> str:
    parts = [str(metadata.get("role") or "Subagent")]
    if metadata.get("order_id"):
        parts.append(f"Order {metadata['order_id']}")
    if metadata.get("depth") not in (None, ""):
        parts.append(f"Depth {metadata['depth']}")
    profiles = list(metadata.get("profiles") or [])
    if profiles:
        parts.append("Profiles " + ", ".join(map(str, profiles)))
    if metadata.get("batch") not in (None, ""):
        parts.append(f"Batch {metadata['batch']}")
    parts.append(f"Attempt {metadata.get('attempt', call_number)}")
    return " · ".join(parts)


def _read_slot_body(run_dir: str | Path, *, attempt_id: str, slot: int) -> dict[str, Any] | None:
    try:
        raw = slot_path(run_dir, slot).read_bytes()
        if len(raw) > 1024 * 1024:
            raise ValueError("Pathway request preview body exceeds size limit")
        data = json.loads(raw.decode("utf-8"))
        if (
            not isinstance(data, dict)
            or data.get("schema_version") != SCHEMA_VERSION
            or data.get("attempt_id") != str(attempt_id)
            or data.get("slot") != int(slot)
            or not isinstance(data.get("entries"), list)
        ):
            raise ValueError("Invalid Pathway request preview body")
        return data
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def read_request_previews(
    run_dir: str | Path,
    *,
    attempt_id: str,
    known_revisions: Mapping[int, int] | None = None,
) -> dict[str, Any]:
    """Read the slot index plus only the bodies whose revision changed."""
    try:
        raw = index_path(run_dir).read_bytes()
        if len(raw) > 256 * 1024:
            raise ValueError("Pathway request preview index exceeds size limit")
        payload = json.loads(raw.decode("utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != SCHEMA_VERSION
            or payload.get("attempt_id") != str(attempt_id)
            or not isinstance(payload.get("slots"), list)
        ):
            raise ValueError("Invalid Pathway request preview")
        known = {int(slot): int(revision) for slot, revision in dict(known_revisions or {}).items()}
        bodies: dict[int, dict[str, Any]] = {}
        for info in payload["slots"]:
            if not isinstance(info, dict) or not isinstance(info.get("slot"), int):
                continue
            slot = int(info["slot"])
            if known and known.get(slot) == info.get("revision"):
                continue
            body = _read_slot_body(run_dir, attempt_id=attempt_id, slot=slot)
            if body is not None:
                bodies[slot] = body
        return {"index": payload, "bodies": bodies, "unavailable": False}
    except FileNotFoundError:
        return {"index": None, "bodies": {}, "unavailable": False}
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return {"index": None, "bodies": {}, "unavailable": True}
