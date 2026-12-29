"""Read-only, incremental token-usage aggregation for one logical simulation.

Monitoring only: reads response metadata (never raw responses, prompts or
reports) from the lineage's continuation store over a ``mode=ro`` SQLite
connection. It never instantiates :class:`ContinuationStore`, never writes,
and cannot affect provider requests, retries or scientific state.

Accounting rules:
- Each stored response row is one distinct request revision (``#rN``), so
  repairs count once each and continuation replays, which reuse stored rows,
  add nothing.
- Provider ``completion_tokens`` already include reasoning tokens; reasoning
  details are reported as a subset and never added again.
- Rows without usage and attempts whose outcome is unknown make coverage
  partial; they are counted, never estimated or treated as zero usage.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from datetime import datetime
import itertools
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Mapping


POINT_LIMIT = 1000
ROW_BATCH = 2000
MAX_ROWS_PER_REFRESH = 20_000
# A dispatch reservation still "started" after this long is treated as an
# unknown outcome (worker exit mid-call); live calls are bounded far below it.
STALE_ATTEMPT_SECONDS = 15 * 60
ELEMENT_TYPES = ("agent", "generator")
_CACHE_CAPACITY = 8
# Revisions are unique per process, so a rebuilt aggregator never reuses one.
_REVISIONS = itertools.count(1)

# Process-wide instrumentation for verification.
USAGE_METRICS: Counter = Counter()


@dataclass(frozen=True, slots=True)
class UsageSnapshot:
    revision: int
    agent_tokens: int
    generator_tokens: int
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    counted_calls: int
    missing_usage_calls: int
    unknown_outcome_attempts: int
    # (elapsed seconds, cumulative input, cumulative output), chronological.
    points: tuple[tuple[float, int, int], ...]
    catching_up: bool = False
    unavailable: str | None = None
    agent_input_tokens: int = 0
    agent_output_tokens: int = 0
    generator_input_tokens: int = 0
    generator_output_tokens: int = 0

    @property
    def partial(self) -> bool:
        return bool(self.missing_usage_calls or self.unknown_outcome_attempts or self.unavailable)


def normalize_usage(usage: Any) -> tuple[int, int, int] | None:
    """(input, output, reasoning) from a provider usage mapping, or None."""
    if not isinstance(usage, Mapping):
        return None

    def number(*keys: str) -> int | None:
        for key in keys:
            value = usage.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
                return int(value)
        return None

    prompt = number("prompt_tokens", "input_tokens", "prompt_eval_count")
    completion = number("completion_tokens", "output_tokens", "eval_count")
    total = number("total_tokens")
    if completion is None and prompt is not None and total is not None and total >= prompt:
        completion = total - prompt
    if prompt is None and completion is not None and total is not None and total >= completion:
        prompt = total - completion
    if prompt is None or completion is None:
        return None
    reasoning = 0
    for key in ("completion_tokens_details", "output_tokens_details"):
        details = usage.get(key)
        if isinstance(details, Mapping) and isinstance(details.get("reasoning_tokens"), (int, float)):
            reasoning = int(details["reasoning_tokens"])
    # A subset of completion tokens: clamp rather than ever inflating totals.
    return prompt, completion, max(0, min(reasoning, completion))


def downsample(points: list | tuple, limit: int = POINT_LIMIT) -> list:
    """Evenly spaced chronological subset that always keeps first and last."""
    count = len(points)
    if count <= limit:
        return list(points)
    if limit < 2:
        return [points[-1]]
    step = (count - 1) / (limit - 1)
    return [points[round(index * step)] for index in range(limit)]


def _timestamp(value: Any) -> float | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


class UsageAggregator:
    """Bounded aggregates and cursors for one (store path, lineage)."""

    def __init__(self, store_path: str | Path, lineage_id: str):
        self.store_path = Path(store_path)
        self.lineage_id = str(lineage_id)
        self._lock = threading.Lock()
        self._connection: sqlite3.Connection | None = None
        self._reset()

    def _reset(self) -> None:
        self._file_identity: tuple[int, int] | None = None
        self._commit_marker: str | None = None
        self._response_cursor = 0
        self._attempt_cursor = 0
        self._settled_unknown = 0
        self._tail_unknown = 0
        self._oldest_in_flight: float | None = None
        self._origin: float | None = None
        self._totals = Counter()
        self._points: list[tuple[float, int, int]] = []
        self._revision = 0
        self._catching_up = False
        self._snapshot: UsageSnapshot | None = None

    def close(self) -> None:
        with self._lock:
            self._close()

    def _close(self) -> None:
        if self._connection is not None:
            try:
                self._connection.close()
            except sqlite3.Error:
                pass
            self._connection = None

    def _connect(self) -> sqlite3.Connection:
        if self._connection is None:
            uri = self.store_path.resolve().as_uri() + "?mode=ro"
            connection = sqlite3.connect(uri, uri=True, timeout=0.5, check_same_thread=False)
            connection.execute("PRAGMA query_only=1")
            connection.row_factory = sqlite3.Row
            self._connection = connection
        return self._connection

    def refresh(self) -> UsageSnapshot:
        with self._lock:
            USAGE_METRICS["refresh"] += 1
            try:
                return self._refresh()
            except (sqlite3.Error, OSError, ValueError) as exc:
                self._close()
                previous = self._snapshot
                reason = ("Usage store is not available yet." if isinstance(exc, FileNotFoundError)
                          else "Usage store could not be read.")
                if previous is not None:
                    return UsageSnapshot(**{**_fields(previous), "unavailable": reason})
                return _empty(reason)

    def _refresh(self) -> UsageSnapshot:
        stat = self.store_path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if self._file_identity is not None and identity != self._file_identity:
            # Replaced store file: rebuild from the start, never mix series.
            self._close()
            self._reset()
        connection = self._connect()
        if self._file_identity is None:
            lineage = connection.execute("SELECT value FROM meta WHERE key='lineage_id'").fetchone()
            if lineage is None or lineage["value"] != self.lineage_id:
                raise ValueError("Continuation store lineage mismatch")
            self._file_identity = identity
        marker_row = connection.execute(
            "SELECT value FROM meta WHERE key='last_control_commit_sequence'").fetchone()
        marker = marker_row["value"] if marker_row is not None else None
        stale_due = (self._oldest_in_flight is not None
                     and time.time() - self._oldest_in_flight >= STALE_ATTEMPT_SECONDS)
        if (self._snapshot is not None and marker == self._commit_marker
                and not self._catching_up and not stale_due):
            # Responses and attempts change only in control commits.
            return self._snapshot
        USAGE_METRICS["aggregate"] += 1
        changed = self._read_responses(connection)
        changed = self._read_attempts(connection) or changed
        self._commit_marker = marker
        if changed or self._snapshot is None:
            self._revision = next(_REVISIONS)
            self._snapshot = self._build_snapshot()
        return self._snapshot

    def _read_responses(self, connection: sqlite3.Connection) -> bool:
        if self._origin is None:
            first = connection.execute(
                "SELECT created_at FROM invocations ORDER BY rowid LIMIT 1").fetchone()
            self._origin = _timestamp(first["created_at"]) if first is not None else None
        processed = 0
        changed = False
        self._catching_up = False
        while True:
            # Metadata columns only; raw response bytes are never selected.
            rows = connection.execute(
                "SELECT r.rowid AS row_id, r.usage AS usage, r.recorded_at AS recorded_at, "
                "json_extract(i.scope, '$.element_type') AS element_type "
                "FROM responses r LEFT JOIN requests q ON q.request_id = r.request_id "
                "LEFT JOIN invocations i ON i.invocation_id = q.invocation_id "
                "WHERE r.rowid > ? ORDER BY r.rowid LIMIT ?",
                (self._response_cursor, ROW_BATCH),
            ).fetchall()
            for row in rows:
                self._response_cursor = row["row_id"]
                self._count(row)
                changed = True
            processed += len(rows)
            USAGE_METRICS["rows"] += len(rows)
            if len(rows) < ROW_BATCH:
                return changed
            if processed >= MAX_ROWS_PER_REFRESH:
                self._catching_up = True  # Continue on the next refresh.
                return changed

    def _count(self, row: sqlite3.Row) -> None:
        element_type = str(row["element_type"] or "").casefold()
        if element_type not in ELEMENT_TYPES:
            return  # e.g. embedding calls: outside the Agent/Generator counters.
        try:
            usage = normalize_usage(json.loads(row["usage"])) if row["usage"] else None
        except (TypeError, ValueError):
            usage = None
        if usage is None:
            self._totals["missing"] += 1
            return
        prompt, completion, reasoning = usage
        self._totals["calls"] += 1
        self._totals["input"] += prompt
        self._totals["output"] += completion
        self._totals["reasoning"] += reasoning
        self._totals[element_type] += prompt + completion
        self._totals[element_type + "_input"] += prompt
        self._totals[element_type + "_output"] += completion
        stamp = _timestamp(row["recorded_at"])
        if self._origin is None and stamp is not None:
            self._origin = stamp
        elapsed = max(0.0, stamp - self._origin) if stamp is not None and self._origin is not None else 0.0
        if self._points:
            elapsed = max(elapsed, self._points[-1][0])  # Keep the x-axis chronological.
        self._points.append((elapsed, self._totals["input"], self._totals["output"]))
        if len(self._points) >= 2 * POINT_LIMIT:
            self._points = downsample(self._points, POINT_LIMIT)

    def _read_attempts(self, connection: sqlite3.Connection) -> bool:
        """Unknown-outcome attempts: settled rows once, in-flight tail each time."""
        rows = connection.execute(
            "SELECT a.id AS id, a.outcome AS outcome, a.ambiguous_outcome AS ambiguous, "
            "a.started_at AS started_at, json_extract(i.scope, '$.element_type') AS element_type "
            "FROM transport_attempts a LEFT JOIN requests q ON q.request_id = a.request_id "
            "LEFT JOIN invocations i ON i.invocation_id = q.invocation_id "
            "WHERE a.id > ? ORDER BY a.id LIMIT ?",
            (self._attempt_cursor, MAX_ROWS_PER_REFRESH),
        ).fetchall()
        now = time.time()
        before = (self._settled_unknown, self._tail_unknown)
        tail_unknown = 0
        contiguous = True
        self._oldest_in_flight = None
        for row in rows:
            started = _timestamp(row["started_at"])
            in_flight = row["outcome"] == "started" and (
                started is None or now - started < STALE_ATTEMPT_SECONDS)
            if in_flight and self._oldest_in_flight is None:
                self._oldest_in_flight = started if started is not None else now
            unknown = (not in_flight and bool(row["ambiguous"])
                       and str(row["element_type"] or "").casefold() in ELEMENT_TYPES)
            if contiguous and not in_flight:
                self._attempt_cursor = row["id"]
                self._settled_unknown += unknown
            else:
                contiguous = False
                tail_unknown += unknown
        self._tail_unknown = tail_unknown
        return before != (self._settled_unknown, self._tail_unknown)

    def _build_snapshot(self) -> UsageSnapshot:
        totals = self._totals
        return UsageSnapshot(
            revision=self._revision,
            agent_tokens=totals["agent"], generator_tokens=totals["generator"],
            input_tokens=totals["input"], output_tokens=totals["output"],
            reasoning_tokens=totals["reasoning"], counted_calls=totals["calls"],
            missing_usage_calls=totals["missing"],
            unknown_outcome_attempts=self._settled_unknown + self._tail_unknown,
            points=tuple(downsample(self._points, POINT_LIMIT)),
            catching_up=self._catching_up,
            agent_input_tokens=totals["agent_input"],
            agent_output_tokens=totals["agent_output"],
            generator_input_tokens=totals["generator_input"],
            generator_output_tokens=totals["generator_output"],
        )


def _fields(snapshot: UsageSnapshot) -> dict[str, Any]:
    return {name: getattr(snapshot, name) for name in UsageSnapshot.__slots__}


def _empty(reason: str | None) -> UsageSnapshot:
    return UsageSnapshot(0, 0, 0, 0, 0, 0, 0, 0, 0, (), unavailable=reason)


_AGGREGATORS: OrderedDict[tuple[str, str], UsageAggregator] = OrderedDict()
_AGGREGATORS_LOCK = threading.Lock()


def read_simulation_usage(continuation: Mapping[str, Any] | None) -> UsageSnapshot:
    """Usage for the logical simulation named by a run's continuation payload.

    Aggregators are shared across sessions and keyed by lineage, so linked
    continuation attempts accumulate and a new lineage starts a new series.
    """
    if not isinstance(continuation, Mapping) or not continuation.get("store_path") \
            or not continuation.get("lineage_id"):
        return _empty("Usage is not recorded for this run.")
    key = (str(continuation["store_path"]), str(continuation["lineage_id"]))
    with _AGGREGATORS_LOCK:
        aggregator = _AGGREGATORS.get(key)
        if aggregator is None:
            aggregator = _AGGREGATORS[key] = UsageAggregator(*key)
            while len(_AGGREGATORS) > _CACHE_CAPACITY:
                _AGGREGATORS.popitem(last=False)[1].close()
        else:
            _AGGREGATORS.move_to_end(key)
    return aggregator.refresh()


__all__ = [
    "POINT_LIMIT",
    "USAGE_METRICS",
    "UsageAggregator",
    "UsageSnapshot",
    "downsample",
    "normalize_usage",
    "read_simulation_usage",
]
