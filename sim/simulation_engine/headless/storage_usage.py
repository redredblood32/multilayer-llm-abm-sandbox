"""Read-only, bounded disk-size reporting for one frozen continuation lineage."""
from __future__ import annotations

from collections import Counter, OrderedDict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Mapping

CACHE_SECONDS = 10.0
_CACHE_CAPACITY = 8
STORAGE_USAGE_METRICS: Counter = Counter()


@dataclass(frozen=True, slots=True)
class StorageUsage:
    checkpoint_bytes: int | None
    backup_bytes: int | None
    run_folder: str | None
    unavailable: str | None = None


_CACHE: OrderedDict[tuple[str, str], tuple[float, StorageUsage]] = OrderedDict()
_LOCK = threading.Lock()


def _key(continuation: Mapping[str, Any] | None) -> tuple[str, str] | None:
    if not isinstance(continuation, Mapping):
        return None
    path, lineage = continuation.get('store_path'), continuation.get('lineage_id')
    if not isinstance(path, str) or not path or not isinstance(lineage, str) or not lineage:
        return None
    return str(Path(path).expanduser().resolve(strict=False)), lineage


def _size(path: Path, *, optional=False) -> int:
    STORAGE_USAGE_METRICS['stat'] += 1
    try:
        return path.stat().st_size
    except FileNotFoundError:
        if optional:
            return 0
        raise


def _read(path: Path, lineage: str) -> StorageUsage:
    STORAGE_USAGE_METRICS['read'] += 1
    folder = str(path.parent)
    try:
        # No ContinuationStore: that class owns writes, pragmas and directory creation.
        checkpoint = _size(path)
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=0.5)) as connection:
            connection.execute('PRAGMA query_only=ON')
            identity = connection.execute("SELECT value FROM meta WHERE key='lineage_id'").fetchone()
            if identity is None or identity[0] != lineage:
                return StorageUsage(None, None, folder, 'Continuation lineage could not be verified.')
            backups = {str(row[0]) for row in connection.execute('SELECT path FROM backups WHERE verified=1')}
        checkpoint += _size(Path(str(path) + '-wal'), optional=True)
        checkpoint += _size(Path(str(path) + '-shm'), optional=True)
    except (OSError, sqlite3.Error, ValueError):
        return StorageUsage(None, None, folder, 'Continuation storage is unavailable.')
    try:
        backup_bytes = sum(_size(Path(value)) for value in backups)
    except OSError:
        return StorageUsage(checkpoint, None, folder, 'Backup storage is unavailable.')
    return StorageUsage(checkpoint, backup_bytes, folder)


def read_storage_usage(continuation: Mapping[str, Any] | None) -> StorageUsage:
    """Stat DB/WAL/SHM and listed verified backups at most once per ten seconds."""
    key = _key(continuation)
    if key is None:
        return StorageUsage(None, None, None, 'Continuation storage is not recorded for this run.')
    with _LOCK:
        now = time.monotonic()
        cached = _CACHE.get(key)
        if cached is not None and now - cached[0] < CACHE_SECONDS:
            STORAGE_USAGE_METRICS['cache_hit'] += 1
            _CACHE.move_to_end(key)
            return cached[1]
        result = _read(Path(key[0]), key[1])
        _CACHE[key] = (now, result)
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_CAPACITY:
            _CACHE.popitem(last=False)
        return result


def invalidate_storage_usage(continuation: Mapping[str, Any] | None = None) -> None:
    with _LOCK:
        if continuation is None:
            _CACHE.clear()
        elif (key := _key(continuation)) is not None:
            _CACHE.pop(key, None)
