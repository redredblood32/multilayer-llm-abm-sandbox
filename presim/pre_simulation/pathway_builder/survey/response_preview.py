"""Lossy per-agent previews. A single optional daemon owns only preview files."""
from collections import deque
from hashlib import sha256
from pathlib import Path
import json
import os
from tempfile import NamedTemporaryFile
import threading

from .json_io import parse_json, read_json_object

TOKEN_LIMIT = 2000
QUEUE_CAPACITY = 256
CHUNK_CHARS = 2048
WRITE_INTERVAL = 0.25
SCHEMA_VERSION = "pathway_survey_response_preview.v1"


def atomic_write_json(path, value):
    """Disposable snapshots need atomic visibility, not durable fsyncs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def preview_path(attempt_dir, agent_id=None):
    name = "planner" if agent_id is None else "agent_" + sha256(str(agent_id).encode()).hexdigest()
    return Path(attempt_dir) / "progress" / "response_previews" / (name + ".json")


class ResponsePreviewWriter:
    def __init__(self, attempt_dir, *, project_id, sim_id, attempt_id, agent_ids):
        self.directory = Path(attempt_dir)
        self.identity = dict(project_id=project_id, sim_id=sim_id, attempt_id=attempt_id)
        self.agents = set(agent_ids) | {None}
        self.queue = deque(maxlen=QUEUE_CAPACITY)
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.entries, self.dropped, self.revisions = {}, {}, {}
        self.dirty = set()
        self.published_dropped = {}
        self.encoder = None
        self.sequence = 0
        self.retiring = {}
        self.generations = {}
        self.activations = set()
        self.retired = set()
        self.token_counts = {}

    def submit(self, event):
        if self.stopped.is_set() or event.get("agent_id") not in self.agents or event.get("agent_id") in self.retired:
            return
        aid = event.get("agent_id")
        event = {**event, "retry_generation": event.get("retry_generation", self.generations.get(aid, 0))}
        if not self.lock.acquire(blocking=False):
            self.dropped[aid] = self.dropped.get(aid, 0) + 1
            return
        try:
            text = event.get("text", "")
            if len(text) > CHUNK_CHARS * 4:
                text = text[-CHUNK_CHARS * 4:]
                self.dropped[aid] = self.dropped.get(aid, 0) + 1
            for start in range(0, max(1, len(text)), CHUNK_CHARS):
                if len(self.queue) == QUEUE_CAPACITY:
                    lost = self.queue[0].get("agent_id")
                    self.dropped[lost] = self.dropped.get(lost, 0) + 1
                self.queue.append({**event, "text": text[start:start + CHUNK_CHARS]})
        finally:
            self.lock.release()

    def start(self):
        self.thread = threading.Thread(target=self._run, name="survey-response-preview", daemon=True)
        self.thread.start()

    def stop(self):
        self.stopped.set()  # Never join/flush on the computation path.

    def wait(self, timeout=0.5):
        if hasattr(self, "thread"):
            self.thread.join(timeout=max(0, min(timeout, 0.5)))

    def activate_agent(self, agent_id, generation):
        with self.lock:
            self.generations[agent_id] = generation
            self.activations.add(agent_id)
            self.retiring.pop(agent_id, None)
            self.retired.discard(agent_id)

    def release_agent(self, agent_id):
        with self.lock:
            self.retiring[agent_id] = self.generations.get(agent_id, 0)

    def _trim(self, entries):
        remaining, retained = TOKEN_LIMIT, []
        for entry in reversed(entries):
            tokens = self.encoder.encode(entry["text"], disallowed_special=())
            truncated = len(tokens) > remaining
            if truncated:
                value = self.encoder.decode(tokens[-remaining:], errors="ignore") if remaining else ""
                tokens = self.encoder.encode(value, disallowed_special=())
                while len(tokens) > remaining:
                    value = value[1:]
                    tokens = self.encoder.encode(value, disallowed_special=())
                entry = {**entry, "text": value}
            if entry["text"]:
                retained.append(entry)
            remaining -= len(tokens)
            if remaining <= 0 or truncated:
                break
        return list(reversed(retained))

    def _drain(self):
        with self.lock:
            events = list(self.queue)
            self.queue.clear()
            dropped = dict(self.dropped)
            self._release_after_publish = self.retiring.copy()
            self.retiring.clear()
            activations = self.activations.copy()
            self.activations.clear()
        for aid in activations:
            if aid not in self.entries:
                try:
                    saved = read_json_object(preview_path(self.directory, aid))
                    self.entries[aid] = saved["entries"]
                    self.revisions[aid] = saved["revision"]
                except (OSError, ValueError, KeyError):
                    pass
            self.dirty.add(aid)
        for event in events:
            aid = event.get("agent_id")
            if event.get("retry_generation", 0) != self.generations.get(aid, 0):
                continue
            entries = self.entries.setdefault(aid, [])
            if event["status"] != "streaming":
                for entry in entries:
                    if entry["call_id"] == event["call_id"]:
                        entry["status"] = event["status"]
            elif event["text"]:
                if entries and entries[-1]["call_id"] == event["call_id"]:
                    entry = entries[-1]
                    entry.setdefault("_chunks", [entry["text"]]).append(event["text"])
                else:
                    self.sequence += 1
                    entries.append({**event, "fragment_id": str(self.sequence)})
            self.dirty.add(aid)
        # Join and tokenize once per stream, not once per provider delta.
        for aid in self.dirty:
            entries = self.entries.get(aid, [])
            for entry in entries:
                if "_chunks" in entry:
                    entry["text"] = "".join(entry.pop("_chunks"))
            self.entries[aid] = self._trim(entries)
            self.token_counts[aid] = sum(len(self.encoder.encode(e["text"], disallowed_special=())) for e in self.entries[aid])
        for aid, count in dropped.items():
            if self.published_dropped.get(aid) != count:
                self.dirty.add(aid)
        return dropped

    def _publish(self, dropped):
        for aid in list(self.dirty):
            entries = self.entries.get(aid, [])
            revision = self.revisions.get(aid, 0) + 1
            try:
                atomic_write_json(preview_path(self.directory, aid), {
                    "schema_version": SCHEMA_VERSION, **self.identity, "agent_id": aid,
                    "revision": revision, "entries": entries, "token_limit": TOKEN_LIMIT,
                    "retry_generation": self.generations.get(aid, 0),
                    "token_count": self.token_counts.get(aid, 0),
                    "dropped_updates": dropped.get(aid, 0),
                })
            except Exception:
                continue  # Retry this stream without holding up other streams.
            self.revisions[aid] = revision
            self.published_dropped[aid] = dropped.get(aid, 0)
            self.dirty.discard(aid)
        with self.lock:
            pending = getattr(self, "_release_after_publish", {})
            # Do not retire a newly reactivated generation or lose a failed flush.
            retired = {aid for aid, gen in pending.items()
                       if gen == self.generations.get(aid, 0) and aid not in self.dirty}
            self.retiring.update({aid: gen for aid, gen in pending.items()
                                  if aid not in retired and gen == self.generations.get(aid, 0)})
            self._release_after_publish = {}
            self.retired.update(retired)
            for aid in retired:
                self.dropped.pop(aid, None)
                for mapping in (self.entries, self.revisions, self.published_dropped, self.token_counts):
                    mapping.pop(aid, None)
                self.dirty.discard(aid)

    def _run(self):
        try:
            import tiktoken
            self.encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:
            # Publish only a notice when tokenization is unavailable; never retain
            # unbounded untrimmed text. This still runs solely in the optional daemon.
            for aid in self.agents:
                try:
                    atomic_write_json(preview_path(self.directory, aid), {
                        "schema_version": SCHEMA_VERSION, **self.identity, "agent_id": aid,
                        "revision": 1, "entries": [], "token_limit": TOKEN_LIMIT,
                        "token_count": 0, "dropped_updates": 0, "unavailable": True,
                    })
                except Exception:
                    pass
            return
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


def read_preview(attempt_dir, *, project_id, sim_id, attempt_id, agent_id):
    try:
        with preview_path(attempt_dir, agent_id).open("rb") as handle:
            raw = handle.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise ValueError("Preview exceeds size limit")
        data = parse_json(raw.decode("utf-8"), label="Survey preview")
        identity = dict(project_id=project_id, sim_id=sim_id, attempt_id=attempt_id, agent_id=agent_id)
        if (not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION
                or any(data.get(k) != v for k, v in identity.items())
                or type(data.get("revision")) is not int or not isinstance(data.get("entries"), list)):
            raise ValueError("Invalid preview identity or schema")
        for entry in data["entries"]:
            if (not isinstance(entry, dict) or not isinstance(entry.get("text"), str)
                    or not isinstance(entry.get("call_id"), str)
                    or any(entry.get(k) != v for k, v in identity.items())):
                raise ValueError("Invalid preview entry")
        return {"snapshot": data, "unavailable": bool(data.get("unavailable"))}
    except FileNotFoundError:
        return {"snapshot": None, "unavailable": False}
    except (OSError, ValueError, TypeError):
        return {"snapshot": None, "unavailable": True}
