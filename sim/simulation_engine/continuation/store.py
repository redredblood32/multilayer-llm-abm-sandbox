"""Durable local continuation store for one logical Simulation run.

One store per logical simulation (lineage). SQLite in WAL mode with
``synchronous=FULL`` gives crash-consistent commits: a committed transaction
survives process kill and power loss on the local disk. The store lives on a
local, non-synchronized root selected by :mod:`simulation_engine.continuation.preflight`.

Commit discipline: every write runs in one ``BEGIN IMMEDIATE`` transaction.
Transactions that change scientific state advance both ``world_revision``
and ``commit_sequence``; raw-response, retry-budget and control-only commits
advance only ``commit_sequence``. No database lock is ever held across an
HTTP call: dispatch happens between transactions.

Fencing: each continuation acquires a fresh epoch. A worker may execute
science only after registering a launch intent (persisted before spawn) and
its own identity against the current epoch; a revoked epoch cannot execute.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping
from uuid import uuid4

from shared_json_io import platform_io

from .codecs import digest_value, encode_state, decode_state, canonical_json_bytes
from .provider import StateIntegrityError

STORE_SCHEMA_VERSION = "simulation_continuation_store.v2"
CHUNK_STORE_SCHEMA_VERSION = "simulation_continuation_store.v3"
EMBEDDING_STORE_SCHEMA_VERSION = "simulation_continuation_store.v4"
STORE_CODEC_VERSION = "simulation_continuation_codec.v1"
BACKUP_GENERATIONS_KEPT = 2

_SAFE_ID = re.compile(r"[A-Za-z0-9._-]+")


class ContinuationStoreError(StateIntegrityError):
    """Store-level refusal (identity, schema, durability); fail closed."""


def _load_json(value: Any) -> Any:
    try:
        return json.loads(value)
    except (ValueError, TypeError, UnicodeError) as exc:
        raise ContinuationStoreError(f"Saved continuation JSON is invalid: {exc}") from exc


def _load_mapping(value: Any) -> dict[str, Any]:
    result = _load_json(value)
    if not isinstance(result, dict):
        raise ContinuationStoreError("Saved continuation object has an invalid structure")
    return result


class StaleEpochError(ContinuationStoreError):
    """This handle's owner epoch was superseded; its writes are rejected."""


class UnboundStoreHandleError(ContinuationStoreError):
    """A worker-scoped write was attempted on a handle with no bound epoch."""


class _CheckedConnection:
    """SQLite read/setup failures are integrity stops too, outside transactions.

    Every statement runs under one re-entrant lock, and a write transaction
    holds that lock from BEGIN to COMMIT. Parallel structure contexts (and
    their provider-wait threads) can therefore share one handle: statements
    from another thread never interleave with an open transaction.
    """
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        self.lock = threading.RLock()

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self.connection, name)
        if not callable(attribute) or name == "close":
            return attribute
        def checked(*args: Any, **kwargs: Any) -> Any:
            with self.lock:
                try:
                    result = attribute(*args, **kwargs)
                    return (_CheckedCursor(result, self.lock)
                            if isinstance(result, sqlite3.Cursor) else result)
                except sqlite3.Error as exc:
                    raise ContinuationStoreError(f"Continuation SQLite {name} failed: {exc}") from exc
        return checked


class _CheckedCursor:
    def __init__(self, cursor: sqlite3.Cursor, lock: Any = None) -> None:
        self.cursor = cursor
        self.lock = lock if lock is not None else threading.RLock()

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self.cursor, name)
        if not callable(attribute):
            return attribute
        def checked(*args: Any, **kwargs: Any) -> Any:
            with self.lock:
                try:
                    return attribute(*args, **kwargs)
                except sqlite3.Error as exc:
                    raise ContinuationStoreError(f"Continuation SQLite cursor {name} failed: {exc}") from exc
        return checked

    def __iter__(self):
        return self

    def __next__(self):
        with self.lock:
            try:
                return next(self.cursor)
            except sqlite3.Error as exc:
                raise ContinuationStoreError(f"Continuation SQLite cursor iteration failed: {exc}") from exc


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def new_lineage_id() -> str:
    return f"simulation_lineage_{uuid4().hex}"


def invocation_id_for(
    *,
    lineage_id: str,
    dp: int,
    tick: int,
    step_index: int,
    step_id: str,
    element_type: str,
    element_id: Any,
    role: str,
    call_ordinal: int,
    ancestry: tuple[str, ...] = (),
) -> str:
    """Stable logical invocation identity.

    Prompts alone are never identity: distinct legitimate operations can have
    identical prompts. The key includes lineage, DP/tick/step ordinal, typed
    actor, role, per-role call ordinal and conditional ancestry.
    """
    element_key = json.dumps(
        [type(element_id).__name__, encode_key(element_id)], ensure_ascii=False
    )
    parts = [
        lineage_id,
        f"dp{int(dp)}",
        f"tick{int(tick)}",
        f"step{int(step_index)}",
        str(step_id),
        str(element_type),
        element_key,
        str(role),
        f"call{int(call_ordinal)}",
    ]
    if ancestry:
        parts.append(">".join(ancestry))
    raw = "|".join(parts)
    # Stable and collision-free without exposing raw ids in filenames.
    return "inv_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:40]


def encode_key(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [encode_key(item) for item in value]
    if isinstance(value, dict):
        return {str(key): encode_key(item) for key, item in value.items()}
    return str(value)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS manifest (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS control (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS invocations (
    invocation_id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    expected_world_revision INTEGER NOT NULL,
    input_commit_sequence INTEGER NOT NULL,
    frozen_request_context TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS requests (
    request_id TEXT PRIMARY KEY,
    invocation_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    prepared_bytes TEXT NOT NULL,
    prepared_sha256 TEXT NOT NULL,
    model TEXT NOT NULL,
    system_message TEXT NOT NULL DEFAULT '',
    request_kwargs TEXT NOT NULL DEFAULT '{}',
    boundary_context TEXT,
    transport_context TEXT NOT NULL DEFAULT '{}',
    forced_tool TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE(invocation_id, revision)
);
CREATE TABLE IF NOT EXISTS transport_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    attempt_index INTEGER NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    outcome TEXT NOT NULL,
    category TEXT,
    status_code INTEGER,
    ambiguous_outcome INTEGER NOT NULL DEFAULT 0,
    retry_after_seconds REAL,
    message TEXT,
    response_sha256 TEXT,
    UNIQUE(request_id, attempt_index)
);
CREATE TABLE IF NOT EXISTS responses (
    request_id TEXT PRIMARY KEY,
    raw_bytes BLOB NOT NULL,
    package_sha256 TEXT NOT NULL,
    complete INTEGER NOT NULL,
    response_id TEXT,
    response_model TEXT,
    usage TEXT,
    recorded_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS stages (
    invocation_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    status TEXT NOT NULL,
    accepted_return TEXT,
    validation TEXT,
    repair_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS effects (
    effect_id TEXT PRIMARY KEY,
    created_seq INTEGER NOT NULL,
    world_revision INTEGER NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS budgets (
    scope TEXT PRIMARY KEY,
    allowance_id TEXT NOT NULL,
    allowance_started_at TEXT NOT NULL,
    allowance_deadline_at TEXT NOT NULL,
    attempts_in_allowance INTEGER NOT NULL,
    cumulative_attempts INTEGER NOT NULL,
    next_eligible_at TEXT,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    world_revision INTEGER NOT NULL,
    commit_sequence INTEGER NOT NULL,
    cursor TEXT NOT NULL,
    state TEXT NOT NULL,
    state_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS work_units (
    work_unit_id TEXT PRIMARY KEY,
    dp INTEGER NOT NULL,
    tick INTEGER NOT NULL,
    step_index INTEGER NOT NULL,
    element_type TEXT,
    element_id TEXT,
    ordinal INTEGER NOT NULL,
    status TEXT NOT NULL,
    commit_sequence INTEGER NOT NULL,
    completed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS backups (
    backup_id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL,
    world_revision INTEGER NOT NULL,
    commit_sequence INTEGER NOT NULL,
    verified INTEGER NOT NULL,
    integrity_check TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS run_progress (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@dataclass(frozen=True, slots=True)
class LedgerHit:
    """A settled stage artifact replayed from the ledger without a new call."""

    invocation_id: str
    request_id: str
    status: str
    accepted_return: Any
    raw_bytes: bytes | None
    boundary_context: Mapping[str, Any] | None
    repair_count: int


class ContinuationStore:
    """Transactional continuation store; single writer per epoch."""

    def __init__(self, path: str | Path, *, create: bool = True,
                 checkpoint_format: str | None = None) -> None:
        if checkpoint_format not in (None, 'full_v2', 'chunked_v1', 'chunked_v2'):
            raise ContinuationStoreError(f'Unsupported checkpoint format: {checkpoint_format!r}')
        self.checkpoint_format = checkpoint_format or 'full_v2'
        self._requested_checkpoint_format = checkpoint_format
        self._checkpoint_staging = None
        self.last_checkpoint_metrics: dict[str, Any] = {}
        self.path = Path(path).resolve()
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        elif not self.path.is_file():
            raise ContinuationStoreError(f"Continuation store is missing: {self.path}")
        existed = self.path.is_file()
        self._conn = sqlite3.connect(
            str(self.path), timeout=60.0, isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn = _CheckedConnection(self._conn)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=60000")
        self._bound_epoch: int | None = None
        self._bound_session_id: str | None = None
        if not existed:
            self._initialize_schema()
            self._sync_directory(self.path.parent)
        else:
            self._validate_schema()
        self.embeddings = None
        if self.checkpoint_format == 'chunked_v2':
            from .embedding_artifacts import ArtifactResolver
            self.embeddings = ArtifactResolver(self._conn)

    # ------------------------------------------------------------------ setup

    @staticmethod
    def _sync_directory(path: Path) -> None:
        platform_io.sync_directory(path)

    def _initialize_schema(self) -> None:
        # executescript manages its own transaction boundaries; run it outside
        # the explicit BEGIN/COMMIT wrapper, then seed meta rows durably.
        self._conn.executescript(_SCHEMA)
        if self.checkpoint_format in ('chunked_v1', 'chunked_v2'):
            self._conn.executescript('''
                CREATE TABLE checkpoint_nodes (
                    hash TEXT PRIMARY KEY, kind TEXT NOT NULL,
                    canonical_payload BLOB NOT NULL, byte_count INTEGER NOT NULL);
                ALTER TABLE snapshots ADD COLUMN root_hash TEXT;
            ''')
        if self.checkpoint_format == 'chunked_v2':
            from .embedding_artifacts import SCHEMA
            self._conn.executescript(SCHEMA)
        with self.transaction(control_only=True) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
                (EMBEDDING_STORE_SCHEMA_VERSION if self.checkpoint_format == 'chunked_v2' else
                 CHUNK_STORE_SCHEMA_VERSION if self.checkpoint_format == 'chunked_v1' else STORE_SCHEMA_VERSION,),
            )
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('codec_version', ?)",
                (STORE_CODEC_VERSION,),
            )
            conn.execute("INSERT INTO meta(key,value) VALUES ('checkpoint_format',?)",(self.checkpoint_format,))
            if self.checkpoint_format in ('chunked_v1', 'chunked_v2'):
                conn.execute("INSERT INTO manifest(key,value) VALUES ('checkpoint_format',?)",
                             (json.dumps(self.checkpoint_format),))

    def _validate_schema(self) -> None:
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key='schema_version'"
        ).fetchone()
        if row is None or row["value"] not in (STORE_SCHEMA_VERSION, CHUNK_STORE_SCHEMA_VERSION, EMBEDDING_STORE_SCHEMA_VERSION):
            observed = row["value"] if row is not None else "missing"
            raise ContinuationStoreError(
                "Continuation store schema version mismatch: "
                f"store={observed} engine={STORE_SCHEMA_VERSION}; "
                "release 1 has no in-place migration"
            )
        expected_format = {STORE_SCHEMA_VERSION:'full_v2', CHUNK_STORE_SCHEMA_VERSION:'chunked_v1',
                           EMBEDDING_STORE_SCHEMA_VERSION:'chunked_v2'}[row['value']]
        format_row = self._conn.execute("SELECT value FROM meta WHERE key='checkpoint_format'").fetchone()
        observed_format = format_row['value'] if format_row is not None else 'full_v2'
        if observed_format != expected_format or (self._requested_checkpoint_format is not None and
                                                 self._requested_checkpoint_format != expected_format):
            raise ContinuationStoreError('Checkpoint format/store version mismatch; no in-place migration')
        self.checkpoint_format = expected_format
        manifest_format = self._conn.execute("SELECT value FROM manifest WHERE key='checkpoint_format'").fetchone()
        if (manifest_format is not None and _load_json(manifest_format['value']) != expected_format) or (
                expected_format in ('chunked_v1', 'chunked_v2') and manifest_format is None):
            raise ContinuationStoreError('Frozen manifest/store checkpoint format mismatch')
        codec_row = self._conn.execute(
            "SELECT value FROM meta WHERE key='codec_version'"
        ).fetchone()
        if codec_row is None or codec_row["value"] != STORE_CODEC_VERSION:
            raise ContinuationStoreError(
                "Continuation store codec version mismatch: "
                f"store={codec_row['value'] if codec_row else 'missing'} engine={STORE_CODEC_VERSION}"
            )

    def close(self) -> None:
        if self.embeddings is not None:
            self.embeddings.clear()
        try:
            self._conn.close()
        except sqlite3.Error:
            pass

    def __enter__(self) -> "ContinuationStore":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    @contextmanager
    def transaction(
        self,
        *,
        control_only: bool = False,
        owner_scoped: bool = False,
        admin: bool = False,
    ) -> Iterator[sqlite3.Connection]:
        """One durable write transaction.

        ``control_only=True`` marks commits that advance only the commit
        sequence (control, budget, raw-response, attempt records). Scientific
        commits additionally advance ``world_revision`` via
        :meth:`next_world_revision`.

        Epoch fencing: ``owner_scoped=True`` requires this handle to be bound
        to a live owner epoch (:meth:`bind_epoch`) and atomically verifies —
        inside the transaction — that the store epoch still equals it. A
        superseded handle therefore can never commit work units, snapshots,
        ledger rows or budgets. ``admin=True`` marks the narrow control
        contract (ownership handover, launch intents, manifest/lineage
        seeding) which is allowed on unbound handles.
        """
        with self._conn.lock:
            yield from self._transaction_locked(
                control_only=control_only, owner_scoped=owner_scoped, admin=admin,
            )

    def _transaction_locked(
        self,
        *,
        control_only: bool,
        owner_scoped: bool,
        admin: bool,
    ) -> Iterator[sqlite3.Connection]:
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            current_epoch = self.epoch()
            if owner_scoped:
                if self._bound_epoch is None:
                    raise UnboundStoreHandleError(
                        "Worker-scoped store write attempted on an unbound handle"
                    )
                if current_epoch != self._bound_epoch:
                    raise StaleEpochError(
                        "Store epoch moved on: bound "
                        f"{self._bound_epoch} < current {current_epoch}; this "
                        "owner session was superseded"
                    )
            elif self._bound_epoch is not None and not admin and current_epoch != self._bound_epoch:
                raise StaleEpochError(
                    "Store epoch moved on: bound "
                    f"{self._bound_epoch} < current {current_epoch}"
                )
            if self._bound_epoch is not None and not admin:
                session = self.owner_session()
                if session is None or session.get("session_id") != self._bound_session_id:
                    raise StaleEpochError("Owner session was released or replaced")
            yield self._conn
            self._bump_commit_sequence(self._conn)
            if control_only:
                self._conn.execute(
                    "INSERT INTO meta(key, value) VALUES ('last_control_commit_sequence', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (str(self._read_commit_sequence(self._conn)),),
                )
            self._conn.execute("COMMIT")
        except BaseException as exc:
            try:
                self._conn.execute("ROLLBACK")
            except (sqlite3.Error, ContinuationStoreError):
                pass
            if isinstance(exc, sqlite3.Error):
                raise ContinuationStoreError(f"Continuation transaction failed: {exc}") from exc
            raise

    def bind_epoch(self, epoch: int) -> None:
        """Bind this handle to one owner epoch; all writes are fenced to it."""
        if self._bound_epoch is not None:
            if self._bound_epoch != int(epoch):
                raise StaleEpochError("A bound handle cannot be rebound; open a new handle")
            return
        session = self.owner_session()
        if session is None or self.epoch() != int(epoch):
            raise StaleEpochError("Cannot bind without the current owner session")
        self._bound_epoch = int(epoch)
        self._bound_session_id = str(session["session_id"])

    @property
    def bound_epoch(self) -> int | None:
        return self._bound_epoch

    # ------------------------------------------------------------------ meta

    def _read_commit_sequence(self, conn: sqlite3.Connection) -> int:
        row = conn.execute(
            "SELECT value FROM meta WHERE key='commit_sequence'"
        ).fetchone()
        return int(row["value"]) if row is not None else 0

    def _bump_commit_sequence(self, conn: sqlite3.Connection) -> int:
        next_sequence = self._read_commit_sequence(conn) + 1
        conn.execute(
            "INSERT INTO meta(key, value) VALUES ('commit_sequence', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(next_sequence),),
        )
        return next_sequence

    def next_world_revision(self, conn: sqlite3.Connection) -> int:
        """Advance (and return) the shared scalar world revision. Call inside
        an open scientific transaction; the value is committed with it."""
        row = conn.execute(
            "SELECT value FROM meta WHERE key='world_revision'"
        ).fetchone()
        next_revision = (int(row["value"]) if row is not None else 0) + 1
        conn.execute(
            "INSERT INTO meta(key, value) VALUES ('world_revision', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(next_revision),),
        )
        return next_revision

    def world_revision(self) -> int:
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key='world_revision'"
        ).fetchone()
        return int(row["value"]) if row is not None else 0

    def commit_sequence(self) -> int:
        return self._read_commit_sequence(self._conn)

    def meta_get(self, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key=?", (key,)
        ).fetchone()
        return row["value"] if row is not None else None

    def meta_set(self, key: str, value: str) -> None:
        with self.transaction(control_only=True, admin=True) as conn:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    def set_manifest(self, entries: Mapping[str, Any]) -> None:
        """Write manifest entries once; later writes must match (immutable)."""
        if entries.get('checkpoint_format', self.checkpoint_format) != self.checkpoint_format:
            raise ContinuationStoreError('Frozen checkpoint format differs from the store')
        with self.transaction(control_only=True, admin=True) as conn:
            for key, value in sorted(entries.items()):
                encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
                row = conn.execute(
                    "SELECT value FROM manifest WHERE key=?", (key,)
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO manifest(key, value) VALUES (?, ?)",
                        (key, encoded),
                    )
                elif row["value"] != encoded:
                    raise ContinuationStoreError(
                        f"Manifest entry {key!r} is immutable and differs on resume"
                    )

    def manifest(self) -> dict[str, Any]:
        rows = self._conn.execute("SELECT key, value FROM manifest").fetchall()
        return {row["key"]: _load_json(row["value"]) for row in rows}

    def initialize_lineage(self, lineage_id: str, run_id: str) -> None:
        with self.transaction(control_only=True, admin=True) as conn:
            row = conn.execute(
                "SELECT value FROM meta WHERE key='lineage_id'"
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO meta(key, value) VALUES ('lineage_id', ?)",
                    (lineage_id,),
                )
                conn.execute(
                    "INSERT INTO meta(key, value) VALUES ('run_id', ?)",
                    (run_id,),
                )
                conn.execute(
                    "INSERT INTO meta(key, value) VALUES ('epoch', '0')"
                )
            elif row["value"] != lineage_id:
                raise ContinuationStoreError(
                    "Continuation store belongs to a different logical run"
                )

    @property
    def lineage_id(self) -> str:
        value = self.meta_get("lineage_id")
        if not value:
            raise ContinuationStoreError("Continuation store has no lineage identity")
        return value

    # ------------------------------------------------------------------ epoch

    def epoch(self) -> int:
        return int(self.meta_get("epoch") or 0)

    def _set_epoch(self, conn: sqlite3.Connection, epoch: int) -> None:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES ('epoch', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(epoch),),
        )

    def record_control(
        self,
        kind: str,
        payload: Mapping[str, Any],
        *,
        epoch: int | None = None,
        admin: bool = False,
    ) -> int:
        with self.transaction(control_only=True, admin=admin) as conn:
            current = self.epoch() if epoch is None else epoch
            cursor = conn.execute(
                "INSERT INTO control(created_at, kind, epoch, payload) VALUES (?, ?, ?, ?)",
                (utc_now_iso(), kind, current, json.dumps(payload, ensure_ascii=False, sort_keys=True)),
            )
            return int(cursor.lastrowid)

    def control_records(self, kind: str | None = None) -> list[dict[str, Any]]:
        if kind is None:
            rows = self._conn.execute(
                "SELECT * FROM control ORDER BY id"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM control WHERE kind=? ORDER BY id", (kind,)
            ).fetchall()
        return [
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "kind": row["kind"],
                "epoch": row["epoch"],
                "payload": _load_mapping(row["payload"]),
            }
            for row in rows
        ]

    # ------------------------------------------------------------- ownership

    def owner_session(self) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT value FROM run_progress WHERE key='owner_session'"
        ).fetchone()
        return _load_mapping(row["value"]) if row is not None else None

    def begin_owner_session(self, session: Mapping[str, Any]) -> None:
        """Atomically claim sole ownership; refuses an existing live session.

        Callers must hold the external domain lock and have verified process
        liveness first (see control.py). This is the store-level CAS. A stale
        bound handle may never re-begin ownership, not even its own session.
        """
        if self._bound_epoch is not None:
            raise StaleEpochError(
                "Stale owner handle may not begin a session: bound "
                f"{self._bound_epoch} != current {self.epoch()}"
            )
        with self.transaction(control_only=True, admin=True) as conn:
            row = conn.execute(
                "SELECT value FROM run_progress WHERE key='owner_session'"
            ).fetchone()
            if row is not None:
                existing = _load_mapping(row["value"])
                if existing.get("session_id") != session.get("session_id"):
                    raise ContinuationStoreError(
                        "Another owner session is still registered in the store: "
                        f"{existing.get('worker_instance_id')}"
                    )
            conn.execute(
                "INSERT INTO run_progress(key, value) VALUES ('owner_session', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (json.dumps(dict(session), ensure_ascii=False, sort_keys=True),),
            )
            self._set_epoch(conn, self.epoch() + 1)
            conn.execute(
                "INSERT INTO control(created_at, kind, epoch, payload) VALUES (?, 'owner_begin', ?, ?)",
                (
                    utc_now_iso(),
                    self.epoch(),
                    json.dumps(dict(session), ensure_ascii=False, sort_keys=True),
                ),
            )

    def end_owner_session(self, session_id: str, *, reason: str) -> None:
        with self.transaction(control_only=True) as conn:
            row = conn.execute(
                "SELECT value FROM run_progress WHERE key='owner_session'"
            ).fetchone()
            if row is not None:
                existing = _load_mapping(row["value"])
                if existing.get("session_id") != session_id:
                    raise ContinuationStoreError(
                        "Owner session identity mismatch on release"
                    )
            conn.execute("DELETE FROM run_progress WHERE key='owner_session'")
            conn.execute(
                "INSERT INTO control(created_at, kind, epoch, payload) VALUES (?, 'owner_end', ?, ?)",
                (utc_now_iso(), self.epoch(), json.dumps({"session_id": session_id, "reason": reason})),
            )

    def clear_owner_session(self, *, evidence: Mapping[str, Any], expected_session_id: str | None = None) -> dict[str, Any] | None:
        """Clear a stale owner session after verified owner death.

        Callers must already hold the domain lock and have OS evidence that
        the recorded worker identity cannot still execute (reconciliation
        verdict ``dead``); the evidence is journaled for audit.
        """
        with self.transaction(control_only=True, admin=True) as conn:
            row = conn.execute(
                "SELECT value FROM run_progress WHERE key='owner_session'"
            ).fetchone()
            session = _load_mapping(row["value"]) if row is not None else None
            if expected_session_id is not None and (
                session is None or session.get("session_id") != expected_session_id
            ):
                raise StaleEpochError("Owner changed while verifying death")
            conn.execute("DELETE FROM run_progress WHERE key='owner_session'")
            conn.execute(
                "INSERT INTO control(created_at, kind, epoch, payload) VALUES (?, 'owner_force_clear', ?, ?)",
                (
                    utc_now_iso(),
                    self.epoch(),
                    json.dumps(
                        {"session": session, "evidence": encode_key(dict(evidence))},
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                ),
            )
        return session

    # ---------------------------------------------------------------- ledger

    def record_invocation(
        self,
        invocation_id: str,
        *,
        scope: Mapping[str, Any],
        expected_world_revision: int,
        frozen_request_context: Mapping[str, Any] | None,
    ) -> None:
        with self.transaction(owner_scoped=True) as conn:
            existing = conn.execute(
                "SELECT invocation_id, frozen_request_context FROM invocations WHERE invocation_id=?",
                (invocation_id,),
            ).fetchone()
            if existing is not None:
                existing_context = (
                    _load_mapping(existing["frozen_request_context"])
                    if existing["frozen_request_context"]
                    else None
                )
                new_context = (
                    _load_json(json.dumps(frozen_request_context, ensure_ascii=False, sort_keys=True))
                    if frozen_request_context is not None
                    else None
                )
                if existing_context != new_context:
                    raise ContinuationStoreError(
                        f"Invocation {invocation_id} frozen context differs on re-record"
                    )
                return
            conn.execute(
                "INSERT INTO invocations(invocation_id, scope, expected_world_revision, "
                "input_commit_sequence, frozen_request_context, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    invocation_id,
                    json.dumps(encode_key(dict(scope)), ensure_ascii=False, sort_keys=True),
                    int(expected_world_revision),
                    self._read_commit_sequence(conn),
                    (
                        json.dumps(frozen_request_context, ensure_ascii=False, sort_keys=True)
                        if frozen_request_context is not None
                        else None
                    ),
                    utc_now_iso(),
                ),
            )

    def invocation(self, invocation_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM invocations WHERE invocation_id=?", (invocation_id,)
        ).fetchone()
        if row is None:
            return None
        return {
            "invocation_id": row["invocation_id"],
            "scope": _load_mapping(row["scope"]),
            "expected_world_revision": row["expected_world_revision"],
            "input_commit_sequence": row["input_commit_sequence"],
            "frozen_request_context": (
                _load_mapping(row["frozen_request_context"])
                if row["frozen_request_context"]
                else None
            ),
            "created_at": row["created_at"],
        }

    def journal_request(
        self,
        *,
        invocation_id: str,
        revision: int,
        prepared_bytes: bytes,
        model: str,
        system_message: str,
        request_kwargs: Mapping[str, Any],
        boundary_context: Mapping[str, Any] | None,
        forced_tool: str,
        transport_context: Mapping[str, Any] | None = None,
    ) -> str:
        """Persist the final adapter-prepared request and parser context."""
        prepared_sha = hashlib.sha256(prepared_bytes).hexdigest()
        request_id = f"{invocation_id}#r{int(revision)}"
        with self.transaction(control_only=True, owner_scoped=True) as conn:
            existing = conn.execute(
                "SELECT prepared_sha256 FROM requests WHERE request_id=?",
                (request_id,),
            ).fetchone()
            if existing is not None:
                if existing["prepared_sha256"] != prepared_sha:
                    raise ContinuationStoreError(
                        "Prepared request bytes differ from the journaled request "
                        f"for {request_id}: the invocation context diverged"
                    )
                return request_id
            conn.execute(
                "INSERT INTO requests(request_id, invocation_id, revision, prepared_bytes, "
                "prepared_sha256, model, system_message, request_kwargs, boundary_context, "
                "forced_tool, transport_context, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    request_id,
                    invocation_id,
                    int(revision),
                    prepared_bytes.decode("utf-8"),
                    prepared_sha,
                    model,
                    system_message,
                    json.dumps(dict(request_kwargs), ensure_ascii=False, sort_keys=True),
                    (
                        json.dumps(dict(boundary_context), ensure_ascii=False, sort_keys=True)
                        if boundary_context is not None
                        else None
                    ),
                    forced_tool,
                    json.dumps(dict(transport_context or {}), sort_keys=True),
                    utc_now_iso(),
                ),
            )
        return request_id

    def request_row(self, request_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM requests WHERE request_id=?", (request_id,)
        ).fetchone()
        if row is None:
            return None
        return {
            "request_id": row["request_id"],
            "invocation_id": row["invocation_id"],
            "revision": row["revision"],
            "prepared_bytes": row["prepared_bytes"].encode("utf-8"),
            "prepared_sha256": row["prepared_sha256"],
            "model": row["model"],
            "system_message": row["system_message"],
            "request_kwargs": _load_mapping(row["request_kwargs"]),
            "boundary_context": (
                _load_mapping(row["boundary_context"]) if row["boundary_context"] else None
            ),
            "forced_tool": row["forced_tool"],
            "transport_context": _load_mapping(row["transport_context"]),
            "created_at": row["created_at"],
        }

    def latest_request_id(self, invocation_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT request_id FROM requests WHERE invocation_id=? "
            "ORDER BY revision DESC LIMIT 1",
            (invocation_id,),
        ).fetchone()
        return row["request_id"] if row is not None else None

    def record_transport_attempt(
        self,
        *,
        request_id: str,
        attempt_index: int,
        outcome: str,
        category: str | None,
        status_code: int | None = None,
        ambiguous_outcome: bool = False,
        retry_after_seconds: float | None = None,
        message: str | None = None,
        response_sha256: str | None = None,
        started_at: str | None = None,
    ) -> None:
        with self.transaction(control_only=True, owner_scoped=True) as conn:
            conn.execute(
                "INSERT INTO transport_attempts(request_id, attempt_index, started_at, finished_at, "
                "outcome, category, status_code, ambiguous_outcome, retry_after_seconds, message, "
                "response_sha256) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(request_id, attempt_index) DO UPDATE SET "
                "finished_at=excluded.finished_at, outcome=excluded.outcome, category=excluded.category, "
                "status_code=excluded.status_code, ambiguous_outcome=excluded.ambiguous_outcome, "
                "retry_after_seconds=excluded.retry_after_seconds, message=excluded.message, "
                "response_sha256=excluded.response_sha256",
                (
                    request_id,
                    int(attempt_index),
                    started_at or utc_now_iso(),
                    utc_now_iso(),
                    outcome,
                    category,
                    status_code,
                    1 if ambiguous_outcome else 0,
                    retry_after_seconds,
                    (message or "")[:500],
                    response_sha256,
                ),
            )

    def transport_attempts(self, request_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM transport_attempts WHERE request_id=? ORDER BY attempt_index",
            (request_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def record_response(
        self,
        *,
        request_id: str,
        raw_bytes: bytes,
        complete: bool,
        response_id: str | None,
        response_model: str | None,
        usage: Mapping[str, Any] | None,
    ) -> None:
        with self.transaction(control_only=True, owner_scoped=True) as conn:
            existing = conn.execute(
                "SELECT raw_bytes, complete FROM responses WHERE request_id=?",
                (request_id,),
            ).fetchone()
            encoded_usage = (
                json.dumps(dict(usage), ensure_ascii=False, sort_keys=True) if usage else None
            )
            if existing is not None:
                if bytes(existing["raw_bytes"]) != raw_bytes:
                    raise ContinuationStoreError(
                        f"Response bytes differ for already-recorded {request_id}"
                    )
                return
            conn.execute(
                "INSERT INTO responses(request_id, raw_bytes, package_sha256, complete, "
                "response_id, response_model, usage, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    request_id,
                    raw_bytes,
                    hashlib.sha256(raw_bytes).hexdigest(),
                    1 if complete else 0,
                    response_id,
                    response_model,
                    encoded_usage,
                    utc_now_iso(),
                ),
            )

    def response_row(self, request_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM responses WHERE request_id=?", (request_id,)
        ).fetchone()
        if row is None:
            return None
        if hashlib.sha256(bytes(row["raw_bytes"])).hexdigest() != row["package_sha256"]:
            raise ContinuationStoreError("Response checksum mismatch")
        return {
            "request_id": row["request_id"],
            "raw_bytes": bytes(row["raw_bytes"]),
            "package_sha256": row["package_sha256"],
            "complete": bool(row["complete"]),
            "response_id": row["response_id"],
            "response_model": row["response_model"],
            "usage": _load_mapping(row["usage"]) if row["usage"] else None,
            "recorded_at": row["recorded_at"],
        }

    def record_stage(
        self,
        *,
        invocation_id: str,
        request_id: str,
        status: str,
        accepted_return: Any,
        validation: Mapping[str, Any] | None = None,
        repair_count: int = 0,
    ) -> None:
        if self.embeddings is not None:
            old = self.stage_row(invocation_id)
            if old is not None and old.get('result_kind') == 'embedding_matrix_ref.v1':
                raise ContinuationStoreError('Accepted embedding stage is immutable')
        validation = {**dict(validation or {}), "accepted_digest": digest_value(accepted_return)}
        with self.transaction(control_only=True, owner_scoped=True) as conn:
            conn.execute(
                "INSERT INTO stages(invocation_id, request_id, status, accepted_return, "
                "validation, repair_count, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(invocation_id) DO UPDATE SET request_id=excluded.request_id, "
                "status=excluded.status, accepted_return=excluded.accepted_return, "
                "validation=excluded.validation, repair_count=excluded.repair_count, "
                "updated_at=excluded.updated_at",
                (
                    invocation_id,
                    request_id,
                    status,
                    json.dumps(accepted_return, ensure_ascii=False, sort_keys=True),
                    (
                        json.dumps(dict(validation), ensure_ascii=False, sort_keys=True)
                        if validation is not None
                        else None
                    ),
                    int(repair_count),
                    utc_now_iso(),
                ),
            )

    def stage_row(self, invocation_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM stages WHERE invocation_id=?", (invocation_id,)
        ).fetchone()
        if row is None:
            return None
        validation = _load_mapping(row["validation"]) if row["validation"] else {}
        accepted = _load_json(row["accepted_return"])
        result_kind = row['result_kind'] if self.embeddings is not None else 'text'
        if result_kind == 'embedding_matrix_ref.v1':
            from .embedding_artifacts import validate_stage
            if not isinstance(accepted, dict):
                raise ContinuationStoreError('Embedding stage descriptor is invalid')
            validate_stage(row, accepted, validation, self.embeddings)
        elif result_kind != 'text' or (self.embeddings is not None and row['embedding_artifact_id'] is not None):
            raise ContinuationStoreError('Invalid accepted result kind')
        elif validation.get("accepted_digest") != digest_value(accepted):
            raise ContinuationStoreError("Accepted stage checksum mismatch")
        return {
            "invocation_id": row["invocation_id"],
            "request_id": row["request_id"],
            "status": row["status"],
            "accepted_return": accepted,
            "result_kind": result_kind,
            "validation": validation,
            "repair_count": row["repair_count"],
            "updated_at": row["updated_at"],
        }

    def record_embedding_stage(self, *, invocation_id, request_id, matrix, contract, repair_count=0):
        from .embedding_artifacts import REF_KIND, stage_digest
        if self.embeddings is None:
            raise ContinuationStoreError('Typed embeddings require chunked_v2')
        ref, immutable, payload_sha = self.embeddings.prepare(matrix)
        validation = {'accepted_digest_version':'embedding_stage.v1', 'embedding_contract':contract,
                      'accepted_digest':stage_digest(invocation_id, request_id, ref, contract)}
        with self.transaction(control_only=True, owner_scoped=True) as conn:
            old = self.stage_row(invocation_id)
            if old is not None and old['status'] == 'accepted':
                if (old.get('result_kind') != REF_KIND or old['request_id'] != request_id or
                        old['accepted_return'] != ref or old['validation'] != validation or
                        old['repair_count'] != repair_count):
                    raise ContinuationStoreError('Accepted embedding stage conflict')
                immutable = self.embeddings.resolve(ref)
            else:
                self.embeddings.publish(conn, ref, immutable, payload_sha, self._read_commit_sequence(conn))
                self._checkpoint_event('embedding_artifact_inserted')
                conn.execute("""INSERT INTO stages
                    (invocation_id,request_id,status,accepted_return,validation,repair_count,updated_at,result_kind,embedding_artifact_id)
                    VALUES (?,?,'accepted',?,?,?,?,?,?) ON CONFLICT(invocation_id) DO UPDATE SET
                    request_id=excluded.request_id,status=excluded.status,accepted_return=excluded.accepted_return,
                    validation=excluded.validation,repair_count=excluded.repair_count,updated_at=excluded.updated_at,
                    result_kind=excluded.result_kind,embedding_artifact_id=excluded.embedding_artifact_id""",
                    (invocation_id,request_id,json.dumps(ref,sort_keys=True),json.dumps(validation,sort_keys=True),
                     repair_count,utc_now_iso(),REF_KIND,ref['artifact_id']))
                self._checkpoint_event('embedding_stage_inserted')
        self.embeddings._remember(ref, immutable)
        self._checkpoint_event('embedding_committed')
        return immutable

    # --------------------------------------------------------------- effects

    def record_effect(self, effect_id: str, payload: Mapping[str, Any], *, conn: sqlite3.Connection | None = None) -> None:
        def _write(target: sqlite3.Connection) -> None:
            target.execute(
                "INSERT OR IGNORE INTO effects(effect_id, created_seq, world_revision, payload) "
                "VALUES (?, ?, ?, ?)",
                (
                    effect_id,
                    self._read_commit_sequence(target),
                    self.world_revision(),
                    json.dumps(encode_key(dict(payload)), ensure_ascii=False, sort_keys=True),
                ),
            )

        if conn is not None:
            _write(conn)
            return
        with self.transaction(owner_scoped=True) as target:
            _write(target)

    def effect_recorded(self, effect_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM effects WHERE effect_id=?", (effect_id,)
        ).fetchone()
        return row is not None

    def effects(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM effects ORDER BY created_seq, effect_id").fetchall()
        return [dict(row) for row in rows]

    # --------------------------------------------------------------- budgets

    def budget(self, scope: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM budgets WHERE scope=?", (scope,)
        ).fetchone()
        if row is None:
            return None
        return dict(row)

    def open_transport_budgets(self) -> list[dict[str, Any]]:
        """Transport budgets of calls that have no accepted result yet."""
        rows = self._conn.execute(
            "SELECT b.* FROM budgets b WHERE b.scope LIKE 'transport::%' AND NOT EXISTS ("
            "SELECT 1 FROM stages s WHERE s.status='accepted' "
            "AND 'transport::' || s.invocation_id = b.scope) ORDER BY b.scope"
        ).fetchall()
        return [dict(row) for row in rows]

    def save_budget(self, scope: str, fields: Mapping[str, Any], *, admin: bool = False) -> None:
        current = self.budget(scope) or {}
        merged = {**current, **dict(fields), "scope": scope, "updated_at": utc_now_iso()}
        for required in ("allowance_id", "allowance_started_at", "allowance_deadline_at"):
            merged.setdefault(required, utc_now_iso())
        with self.transaction(control_only=True, owner_scoped=not admin, admin=admin) as conn:
            conn.execute(
                "INSERT INTO budgets(scope, allowance_id, allowance_started_at, "
                "allowance_deadline_at, attempts_in_allowance, cumulative_attempts, "
                "next_eligible_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(scope) DO UPDATE SET allowance_id=excluded.allowance_id, "
                "allowance_started_at=excluded.allowance_started_at, "
                "allowance_deadline_at=excluded.allowance_deadline_at, "
                "attempts_in_allowance=excluded.attempts_in_allowance, "
                "cumulative_attempts=excluded.cumulative_attempts, "
                "next_eligible_at=excluded.next_eligible_at, "
                "updated_at=excluded.updated_at",
                (
                    scope,
                    str(merged["allowance_id"]),
                    str(merged["allowance_started_at"]),
                    str(merged["allowance_deadline_at"]),
                    int(merged.get("attempts_in_allowance", 0)),
                    int(merged.get("cumulative_attempts", 0)),
                    merged.get("next_eligible_at"),
                    merged["updated_at"],
                ),
            )

    # ------------------------------------------------------------- snapshots

    def reserve_transport_attempt(self, scope: str, request_id: str, attempt_index: int,
                                  *, started_at: str, deadline_at: str, max_attempts: int,
                                  capacity_evidence: Mapping[str, Any] | None = None) -> bool:
        """Count a dispatch before network I/O, atomically with its unknown-outcome record."""
        with self.transaction(control_only=True, owner_scoped=True) as conn:
            budget = self.budget(scope)
            if budget is not None and (int(budget["attempts_in_allowance"]) >= max_attempts
                                       or parse_utc(started_at) >= parse_utc(budget["allowance_deadline_at"])):
                return False
            conn.execute(
                "INSERT INTO budgets VALUES (?, ?, ?, ?, 1, 1, NULL, ?) "
                "ON CONFLICT(scope) DO UPDATE SET attempts_in_allowance=attempts_in_allowance+1, "
                "cumulative_attempts=cumulative_attempts+1, updated_at=excluded.updated_at",
                (scope, f"allowance::{scope}", started_at, deadline_at, started_at),
            )
            conn.execute(
                "INSERT INTO transport_attempts(request_id, attempt_index, started_at, outcome, ambiguous_outcome) "
                "VALUES (?, ?, ?, 'started', 1)", (request_id, attempt_index, started_at),
            )
            if capacity_evidence is not None:
                conn.execute(
                    "INSERT INTO meta(key, value) VALUES ('structure_capacity', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (json.dumps(capacity_evidence),),
                )
            return True

    def recovered_capacity_counters(self, checkpoint: Mapping[str, Any]) -> dict[str, Any]:
        """Combine quiescent checkpoint evidence with all durable dispatch reservations."""
        last_admission = json.loads(self.meta_get("structure_capacity") or "{}")
        counters = dict(checkpoint)
        for key, value in last_admission.items():
            if key == "peak_by_provider":
                peaks = dict(counters.get(key, {}))
                for name, peak in value.items():
                    peaks[name] = max(peaks.get(name, 0), peak)
                counters[key] = peaks
            else:
                counters[key] = max(counters.get(key, 0), value)
        # Older stores recorded reservations but did not record overlap between
        # checkpoints. Recover their actual attempt count without guessing peaks.
        counters["admitted"] = self._conn.execute("SELECT COUNT(*) FROM transport_attempts").fetchone()[0]
        return counters

    def save_snapshot(
        self,
        snapshot_id: str,
        *,
        kind: str,
        cursor: Mapping[str, Any] | None = None,
        state_envelope: Mapping[str, Any] | None = None,
        work_unit: Mapping[str, Any] | None = None,
        state_payload: Mapping[str, Any] | None = None,
    ) -> None:
        if self.checkpoint_format in ('chunked_v1', 'chunked_v2'):
            if state_payload is None:
                state_payload = decode_state(state_envelope)
            if not isinstance(state_payload,dict):
                raise ContinuationStoreError('Checkpoint processor payload must be a mapping')
            if cursor is not None:
                if 'run_cursor' in state_payload and encode_state(state_payload['run_cursor']) != encode_state(dict(cursor)):
                    raise ContinuationStoreError('Checkpoint cursor disagrees with logical state')
                state_payload = {**state_payload,'run_cursor':dict(cursor)}
            self._save_chunked_snapshot(snapshot_id,kind=kind,payload=state_payload,work_unit=work_unit)
            return
        if state_payload is not None:
            raise ContinuationStoreError('Streaming state requires chunked checkpoint storage')
        if state_envelope is None or cursor is None:
            raise ContinuationStoreError('Full checkpoints require state and cursor')
        encoded_bytes = canonical_json_bytes(state_envelope)
        encoded_state = encoded_bytes.decode('utf8')
        state_digest = hashlib.sha256(encoded_bytes).hexdigest()
        with self.transaction(owner_scoped=True) as conn:
            world_revision = self.next_world_revision(conn)
            conn.execute(
                "INSERT INTO snapshots(snapshot_id, kind, world_revision, commit_sequence, "
                "cursor, state, state_sha256, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(snapshot_id) DO UPDATE SET kind=excluded.kind, "
                "world_revision=excluded.world_revision, commit_sequence=excluded.commit_sequence, "
                "cursor=excluded.cursor, state=excluded.state, state_sha256=excluded.state_sha256, "
                "created_at=excluded.created_at",
                (
                    snapshot_id,
                    kind,
                    world_revision,
                    self._read_commit_sequence(conn),
                    json.dumps(encode_state(dict(cursor)), ensure_ascii=False, sort_keys=True),
                    encoded_state,
                    state_digest,
                    utc_now_iso(),
                ),
            )
            if work_unit is not None:
                self.commit_work_unit(conn=conn, **dict(work_unit))
            # Full-state generations are bounded; durable requests and history
            # remain in their journals. Avoid quadratic retained snapshot growth.
            conn.execute(
                "DELETE FROM snapshots WHERE kind=? AND snapshot_id NOT IN "
                "(SELECT snapshot_id FROM snapshots WHERE kind=? ORDER BY commit_sequence DESC LIMIT 2)",
                (kind, kind),
            )

    def _checkpoint_event(self, point: str) -> None:
        """Private fault-test seam; production handles have no callback."""
        callback = getattr(self, '_checkpoint_test_hook', None)
        if callback is not None:
            callback(point)

    def _save_chunked_snapshot(self,snapshot_id,*,kind,payload,work_unit):
        from .chunks import Builder, Staging
        if self._checkpoint_staging is None:
            self._checkpoint_staging = Staging(self._conn)
        staging = self._checkpoint_staging
        started = time.perf_counter()
        try:
            staging.begin()
            builder = Builder(staging, checkpoint_format=self.checkpoint_format)
            root,logical_digest = builder.capture(payload)
            capture_seconds = time.perf_counter()-started
            self._checkpoint_event('staged')
            with self.transaction(owner_scoped=True) as conn:
                if self.embeddings is not None:
                    self.embeddings.publish_capture(conn, self._read_commit_sequence(conn))
                    for ref in builder.embedding_refs.values():
                        self.embeddings.manifest(ref)
                        if ref['artifact_id'] not in self.embeddings.pending and self.embeddings.pool.get(ref['artifact_id']) is None:
                            self.embeddings.resolve(ref, materialize=False)
                inserted,inserted_bytes = staging.publish(conn)
                self._checkpoint_event('nodes_inserted')
                revision = self.next_world_revision(conn)
                # Cursor is authoritative only inside the graph. Empty legacy
                # columns prevent a second history/cursor serialization.
                conn.execute('''INSERT INTO snapshots
                    (snapshot_id,kind,world_revision,commit_sequence,cursor,state,state_sha256,created_at,root_hash)
                    VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(snapshot_id) DO UPDATE SET
                    kind=excluded.kind,world_revision=excluded.world_revision,
                    commit_sequence=excluded.commit_sequence,cursor=excluded.cursor,
                    state=excluded.state,state_sha256=excluded.state_sha256,
                    created_at=excluded.created_at,root_hash=excluded.root_hash''',
                    (snapshot_id,kind,revision,self._read_commit_sequence(conn),'{}','{}',root,utc_now_iso(),root))
                if self.embeddings is not None:
                    conn.execute('DELETE FROM snapshot_embedding_refs WHERE snapshot_id=?', (snapshot_id,))
                    conn.executemany('INSERT INTO snapshot_embedding_refs VALUES (?,?)',
                                     [(snapshot_id, key) for key in builder.embedding_refs])
                if work_unit is not None:self.commit_work_unit(conn=conn,**dict(work_unit))
                conn.execute('DELETE FROM snapshots WHERE kind=? AND snapshot_id NOT IN '
                             '(SELECT snapshot_id FROM snapshots WHERE kind=? ORDER BY commit_sequence DESC LIMIT 2)',(kind,kind))
                self._checkpoint_event('root_inserted')
            if self.embeddings is not None: self.embeddings.finish_capture(True)
            self._checkpoint_event('committed')
            self.last_checkpoint_metrics = {'inserted_nodes':inserted,'inserted_node_bytes':inserted_bytes,
                                            'capture_encode_stage_seconds':capture_seconds,
                                            ('descriptor_state_digest' if self.embeddings is not None else 'logical_state_digest'):logical_digest,'root_hash':root}
            if hasattr(self,'profile_totals'):
                self.profile_totals['chunk_capture_encode_stage_total'] += capture_seconds
                self.profile_counts['chunk_inserted_nodes'] += inserted
                self.profile_counts['chunk_inserted_node_bytes'] += inserted_bytes
            staging.begin()
        except BaseException:
            # A failed publication must not leave cache entries claiming
            # disposable TEMP rows were durably stored.
            if self.embeddings is not None: self.embeddings.finish_capture(False)
            staging.cache.clear(); staging.cache_size=0
            raise

    def restore_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        """Pin the graph, logical checksum and vector dependencies to one read view."""
        if self.checkpoint_format not in ("chunked_v1", "chunked_v2"):
            return self.snapshot(snapshot_id)
        from .restore_reader import RestoreReader
        with self._conn.lock:
            self._conn.execute("BEGIN")
            try:
                row = self._conn.execute(
                    "SELECT root_hash,state_sha256,kind,world_revision FROM snapshots WHERE snapshot_id=?",
                    (snapshot_id,),
                ).fetchone()
                if row is None:
                    return None
                root = row["root_hash"]
                if not root or root != row["state_sha256"]:
                    raise ContinuationStoreError("Checkpoint root metadata checksum mismatch")
                payload = RestoreReader(self._conn, self.checkpoint_format).load_payload(root)
                if not isinstance(payload, dict) or not isinstance(payload.get("run_cursor"), dict):
                    raise ContinuationStoreError("Checkpoint has no authoritative cursor")
                arrays = (self.embeddings.verify_snapshot(snapshot_id, payload, materialize=True)
                          if self.embeddings is not None else {})
                return {"snapshot_id": snapshot_id, "kind": row["kind"], "world_revision": row["world_revision"],
                        "cursor": payload["run_cursor"], "payload": payload, "embedding_arrays": arrays}
            finally:
                self._conn.execute("ROLLBACK")

    def snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM snapshots WHERE snapshot_id=?", (snapshot_id,)
        ).fetchone()
        if row is None:
            return None
        if self.checkpoint_format in ('chunked_v1', 'chunked_v2'):
            from .chunks import Reader
            if not row['root_hash'] or row['root_hash'] != row['state_sha256']:
                raise ContinuationStoreError('Checkpoint root metadata checksum mismatch')
            reader = Reader(self._conn, checkpoint_format=self.checkpoint_format)
            state = reader.load_envelope(row['root_hash'])
            payload = reader.decoded_payload
            if not isinstance(payload,dict) or not isinstance(payload.get('run_cursor'),dict):
                raise ContinuationStoreError('Checkpoint has no authoritative cursor')
            arrays = self.embeddings.verify_snapshot(snapshot_id, payload, materialize=True) if self.embeddings is not None else {}
            return {'embedding_arrays': arrays, 'snapshot_id':row['snapshot_id'],'kind':row['kind'],
                    'world_revision':row['world_revision'],'commit_sequence':row['commit_sequence'],
                    'cursor':payload['run_cursor'],'state':state,'payload':payload,
                    'state_sha256':row['state_sha256'],'created_at':row['created_at']}
        state = _load_mapping(row["state"])
        if digest_value(state) != row["state_sha256"]:
            raise ContinuationStoreError("Snapshot checksum mismatch")
        return {
            "snapshot_id": row["snapshot_id"],
            "kind": row["kind"],
            "world_revision": row["world_revision"],
            "commit_sequence": row["commit_sequence"],
            "cursor": decode_state(_load_json(row["cursor"])),
            "state": state,
            "state_sha256": row["state_sha256"],
            "created_at": row["created_at"],
        }

    def latest_snapshots(self, kind: str | None = None) -> list[dict[str, Any]]:
        if kind is None:
            rows = self._conn.execute(
                "SELECT snapshot_id,kind,world_revision,commit_sequence,created_at FROM snapshots ORDER BY commit_sequence"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT snapshot_id,kind,world_revision,commit_sequence,created_at FROM snapshots WHERE kind=? ORDER BY commit_sequence", (kind,)
            ).fetchall()
        return [
            {
                "snapshot_id": row["snapshot_id"],
                "kind": row["kind"],
                "world_revision": row["world_revision"],
                "commit_sequence": row["commit_sequence"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    # ------------------------------------------------------------ work units

    def commit_work_unit(
        self,
        work_unit_id: str,
        *,
        dp: int,
        tick: int,
        step_index: int,
        element_type: str,
        element_id: Any,
        ordinal: int,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        def _write(target: sqlite3.Connection) -> None:
            target.execute(
                "INSERT OR IGNORE INTO work_units(work_unit_id, dp, tick, step_index, "
                "element_type, element_id, ordinal, status, commit_sequence, completed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'committed', ?, ?)",
                (
                    work_unit_id,
                    int(dp),
                    int(tick),
                    int(step_index),
                    str(element_type),
                    json.dumps(encode_key(element_id), ensure_ascii=False),
                    int(ordinal),
                    self._read_commit_sequence(target),
                    utc_now_iso(),
                ),
            )

        if conn is not None:
            _write(conn)
            return
        with self.transaction(owner_scoped=True) as target:
            _write(target)

    def work_unit_committed(self, work_unit_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM work_units WHERE work_unit_id=? AND status='committed'",
            (work_unit_id,),
        ).fetchone()
        return row is not None

    def committed_work_units(self, dp: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM work_units WHERE dp=? ORDER BY tick, step_index, ordinal",
            (int(dp),),
        ).fetchall()
        return [dict(row) for row in rows]

    # --------------------------------------------------------------- backups

    def create_verified_backup(self, backup_dir: str | Path) -> Path:
        """Independent verified backup via SQLite's online backup API.

        Verifies by reopening the copy and checking integrity plus the
        identity/high-watermark rows, then keeps the latest two generations.
        """
        backup_dir = Path(backup_dir)
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        final_path = backup_dir / f"continuation_backup_{stamp}.db"
        temp_path = backup_dir / f".continuation_backup_{stamp}.tmp"
        temp_path.unlink(missing_ok=True)
        try:
            # ``closing`` (not the connection context manager): the sqlite3
            # ``with`` block only commits; these handles must be closed — on
            # exceptional paths too — before the copy is promoted or removed.
            with closing(sqlite3.connect(str(temp_path))) as target:
                self._conn.backup(target)
            with closing(sqlite3.connect(str(temp_path))) as verify_conn:
                verify_conn.row_factory = sqlite3.Row
                integrity = verify_conn.execute("PRAGMA integrity_check").fetchone()[0]
                if str(integrity).lower() != "ok":
                    raise ContinuationStoreError(
                        f"Backup integrity check failed: {integrity}"
                    )
                meta_rows = {
                    row["key"]: row["value"]
                    for row in verify_conn.execute("SELECT key, value FROM meta").fetchall()
                }
                if meta_rows.get("lineage_id") != self.lineage_id:
                    raise ContinuationStoreError("Backup lineage identity mismatch")
                if int(meta_rows.get("commit_sequence", -1)) != self.commit_sequence():
                    raise ContinuationStoreError("Backup high-watermark mismatch")
                if self.checkpoint_format in ('chunked_v1', 'chunked_v2'):
                    from .backup_verify import BackupVerifier
                    verifier = BackupVerifier(verify_conn, self.checkpoint_format)
                    for root in verify_conn.execute('SELECT snapshot_id,root_hash,state_sha256 FROM snapshots'):
                        if root['root_hash'] != root['state_sha256']:
                            raise ContinuationStoreError('Backup checkpoint root metadata mismatch')
                        verifier.verify(root['snapshot_id'], root['root_hash'])
                    if verifier.artifacts is not None:
                        from .embedding_artifacts import validate_stage, REF_KIND
                        for stage in verify_conn.execute('SELECT * FROM stages'):
                            if stage['result_kind'] == REF_KIND:
                                accepted = _load_mapping(stage['accepted_return'])
                                validate_stage(stage, accepted, _load_mapping(stage['validation']), verifier.artifacts)
                                verifier.check_matrix(accepted)
                            elif stage['result_kind'] != 'text' or stage['embedding_artifact_id'] is not None:
                                raise ContinuationStoreError('Invalid backup stage kind')
        except BaseException as exc:
            temp_path.unlink(missing_ok=True)
            if isinstance(exc, sqlite3.Error):
                raise ContinuationStoreError(f"Continuation backup verification failed: {exc}") from exc
            raise
        temp_path.replace(final_path)
        with final_path.open("rb") as handle:
            os.fsync(handle.fileno())
        self._sync_directory(backup_dir)
        with self.transaction(control_only=True) as conn:
            conn.execute(
                "INSERT INTO backups(path, world_revision, commit_sequence, verified, "
                "integrity_check, created_at) VALUES (?, ?, ?, 1, 'ok', ?)",
                (
                    str(final_path),
                    # A control write can advance the live sequence after the
                    # copy passed verification. Register the copied generation.
                    int(meta_rows.get("world_revision", 0)),
                    int(meta_rows["commit_sequence"]),
                    utc_now_iso(),
                ),
            )
        self._prune_backups(backup_dir)
        return final_path

    def _prune_backups(self, backup_dir: Path) -> None:
        verified = [
            row
            for row in self._conn.execute(
                "SELECT * FROM backups WHERE verified=1 ORDER BY backup_id DESC"
            ).fetchall()
        ]
        for stale in verified[BACKUP_GENERATIONS_KEPT:]:
            stale_path = Path(stale["path"])
            try:
                if stale_path.is_file():
                    stale_path.unlink()
            except OSError:
                pass
            with self.transaction(control_only=True) as conn:
                conn.execute("DELETE FROM backups WHERE backup_id=?", (stale["backup_id"],))
        del backup_dir

    def backup_records(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM backups ORDER BY backup_id DESC"
        ).fetchall()
        return [dict(row) for row in rows]

    # -------------------------------------------------------------- progress

    def progress_get(self, key: str) -> Any:
        row = self._conn.execute(
            "SELECT value FROM run_progress WHERE key=?", (key,)
        ).fetchone()
        return _load_json(row["value"]) if row is not None else None

    def progress_set(self, key: str, value: Any) -> None:
        with self.transaction(control_only=True, owner_scoped=True) as conn:
            conn.execute(
                "INSERT INTO run_progress(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(encode_key(value), ensure_ascii=False, sort_keys=True)),
            )


def valid_store_path_candidate(path: str | Path) -> bool:
    """Cheap structural check before opening a store path."""
    text = str(path)
    return bool(text) and _SAFE_ID.fullmatch(Path(text).name) is not None


__all__ = [
    "BACKUP_GENERATIONS_KEPT",
    "ContinuationStore",
    "ContinuationStoreError",
    "StaleEpochError",
    "UnboundStoreHandleError",
    "LedgerHit",
    "STORE_CODEC_VERSION",
    "STORE_SCHEMA_VERSION",
    "invocation_id_for",
    "new_lineage_id",
    "parse_utc",
    "utc_now_iso",
]
