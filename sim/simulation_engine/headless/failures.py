"""Read-only, incremental semantic failure accounting for a simulation lineage.

One affected Agent/Generator content stage contributes to exactly one category.
Transport failures and embedding stages are outside these counters. A repair
record alone never proves successful recovery: the stage's semantic verdict is
required. No provider payloads or checkpoint objects are read.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
import itertools
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Mapping

ROW_BATCH = 2000
MAX_ROWS_PER_REFRESH = 20_000
_CACHE_CAPACITY = 8
_REVISIONS = itertools.count(1)
_KINDS = frozenset({'content_stage_open', 'content_validation', 'content_local_repair',
                    'content_exhausted'})
FAILURE_METRICS: Counter = Counter()


@dataclass(frozen=True, slots=True)
class FailureSnapshot:
    revision: int = 0
    failures: int = 0
    local_helper: int = 0
    model_retry: int = 0
    unresolved: int = 0
    unavailable: str | None = None
    catching_up: bool = False


@dataclass
class _Stage:
    element_type: str = ''
    failed: bool = False
    valid: tuple[int, int] | None = None
    repairs: set[tuple[int, int]] | None = None

    def category(self) -> str | None:
        if self.element_type not in {'agent', 'generator'} or not self.failed:
            return None
        if self.valid is None:
            return 'unresolved'
        if self.valid == (0, 1) and self.valid in (self.repairs or ()):
            return 'local_helper'
        return 'model_retry'


class FailureAggregator:
    def __init__(self, store_path: str | Path, lineage_id: str):
        self.store_path = Path(store_path)
        self.lineage_id = str(lineage_id)
        self._lock = threading.Lock()
        self._connection: sqlite3.Connection | None = None
        self._reset()

    def _reset(self):
        self._identity = None
        self._marker = None
        self._cursor = 0
        self._stages: dict[str, _Stage] = {}
        self._totals: Counter = Counter()
        self._has_actor_stage = False
        self._malformed = False
        self._snapshot: FailureSnapshot | None = None

    def _close(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def close(self):
        with self._lock:
            self._close()

    def _connect(self):
        if self._connection is None:
            self._connection = sqlite3.connect(self.store_path.resolve().as_uri() + '?mode=ro',
                uri=True, timeout=0.5, check_same_thread=False)
            self._connection.execute('PRAGMA query_only=1')
            self._connection.row_factory = sqlite3.Row
        return self._connection

    def refresh(self) -> FailureSnapshot:
        with self._lock:
            FAILURE_METRICS['refresh'] += 1
            try:
                return self._refresh()
            except (OSError, sqlite3.Error, ValueError, TypeError, KeyError):
                self._close()
                return replace(self._snapshot or FailureSnapshot(),
                               unavailable='Failure outcomes could not be read.')

    def _refresh(self):
        stat = self.store_path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if self._identity is not None and self._identity != identity:
            self._close()
            self._reset()
        connection = self._connect()
        if self._identity is None:
            row = connection.execute("SELECT value FROM meta WHERE key='lineage_id'").fetchone()
            if row is None or row['value'] != self.lineage_id:
                raise ValueError('Failure store lineage differs')
            self._identity = identity
        row = connection.execute("SELECT value FROM meta WHERE key='last_control_commit_sequence'").fetchone()
        marker = row['value'] if row else None
        if self._snapshot is not None and marker == self._marker and not self._snapshot.catching_up:
            return self._snapshot
        FAILURE_METRICS['aggregate'] += 1
        consumed = 0
        catching_up = False
        while consumed < MAX_ROWS_PER_REFRESH:
            limit = min(ROW_BATCH, MAX_ROWS_PER_REFRESH - consumed)
            rows = connection.execute('SELECT id, kind, payload FROM control WHERE id > ? ORDER BY id LIMIT ?',
                                      (self._cursor, limit)).fetchall()
            for row in rows:
                self._cursor = row['id']
                if row['kind'] in _KINDS:
                    self._consume(row['kind'], row['payload'])
            consumed += len(rows)
            FAILURE_METRICS['rows'] += len(rows)
            if len(rows) < limit:
                break
        else:
            catching_up = connection.execute('SELECT 1 FROM control WHERE id > ? LIMIT 1',
                                              (self._cursor,)).fetchone() is not None
        reason = 'Some failure outcomes could not be read.' if self._malformed else None
        if not self._has_actor_stage and not catching_up:
            # A newly-created empty store has genuinely recorded zero stages;
            # a legacy run with actor calls but no semantic journal has unknown coverage.
            legacy = connection.execute("SELECT 1 FROM invocations WHERE lower(json_extract(scope, '$.element_type')) "
                                        "IN ('agent','generator') LIMIT 1").fetchone()
            if legacy:
                reason = 'Failure outcomes were not recorded for this run.'
        totals = self._totals
        values = dict(failures=sum(totals.values()), local_helper=totals['local_helper'],
                      model_retry=totals['model_retry'], unresolved=totals['unresolved'],
                      unavailable=reason, catching_up=catching_up)
        if self._snapshot is None or any(getattr(self._snapshot, key) != value for key, value in values.items()):
            self._snapshot = FailureSnapshot(revision=next(_REVISIONS), **values)
        self._marker = marker
        return self._snapshot

    def _consume(self, kind, encoded):
        try:
            payload = json.loads(encoded)
            stage_id = payload['content_stage_id']
            if not isinstance(stage_id, str):
                raise ValueError('Invalid stage identity')
            stage = self._stages.setdefault(stage_id, _Stage())
            previous = stage.category()
            if kind == 'content_stage_open':
                stage.element_type = str(payload['scope']['element_type']).casefold()
                self._has_actor_stage |= stage.element_type in {'agent', 'generator'}
            elif kind == 'content_exhausted':
                stage.failed = True
                stage.valid = None
            else:
                attempt = (int(payload['episode']), int(payload['attempt']))
                status = payload['status']
                if kind == 'content_local_repair':
                    stage.failed = True
                    if status == 'accepted':
                        if stage.repairs is None:
                            stage.repairs = set()
                        stage.repairs.add(attempt)
                elif status == 'invalid':
                    stage.failed = True
                    stage.valid = None
                elif status == 'valid':
                    stage.valid = attempt
            current = stage.category()
            if previous != current:
                if previous:
                    self._totals[previous] -= 1
                    if self._totals[previous] == 0:
                        del self._totals[previous]
                if current:
                    self._totals[current] += 1
        except (ValueError, TypeError, KeyError, AttributeError):
            self._malformed = True


_AGGREGATORS: OrderedDict[tuple[str, str], FailureAggregator] = OrderedDict()
_AGGREGATORS_LOCK = threading.Lock()


def read_simulation_failures(continuation: Mapping[str, Any] | None) -> FailureSnapshot:
    if not isinstance(continuation, Mapping) or not continuation.get('store_path') or not continuation.get('lineage_id'):
        return FailureSnapshot(unavailable='Failure outcomes are not recorded for this run.')
    key = (str(continuation['store_path']), str(continuation['lineage_id']))
    with _AGGREGATORS_LOCK:
        aggregator = _AGGREGATORS.get(key)
        if aggregator is None:
            aggregator = _AGGREGATORS[key] = FailureAggregator(*key)
            while len(_AGGREGATORS) > _CACHE_CAPACITY:
                _AGGREGATORS.popitem(last=False)[1].close()
        else:
            _AGGREGATORS.move_to_end(key)
    return aggregator.refresh()


__all__ = ['FailureSnapshot', 'FailureAggregator', 'FAILURE_METRICS', 'read_simulation_failures']
