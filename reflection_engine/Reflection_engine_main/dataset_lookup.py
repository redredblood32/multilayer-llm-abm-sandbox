"""Disposable keyed lookup for frozen Agent Evidence and Harness rows.

The measurement database remains read-only. This sidecar can be rebuilt from
it and is never a source of scientific values.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import sqlite3
import tempfile

from shared_json_io import platform_io

from .dataset_measurement import open_measurement


SCHEMA = 'reflection_evidence_lookup.v1'


class EvidenceLookupError(ValueError):
    """The disposable index is missing, damaged, or points to stale rows."""


@dataclass(frozen=True)
class EvidenceLookupRef:
    path: Path
    measurement_sha256: str


def _sidecar_path(record) -> Path:
    digest = record.measurement['measurement_sha256']
    return record.run_dir / 'dataset_reporting' / f'lookup_{digest[:24]}.sqlite3'


def _open(path: Path):
    db = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    db.execute('PRAGMA query_only=ON')
    return db


def _summary(row, ordinal):
    fields = ('agent_id', 'decision_context_id', 'decision_point', 'tick',
              'task_ids', 'trace_id', 'sequence', 'subagent_name', 'role',
              'model', 'provider', 'status')
    summary = {key: row.get(key) for key in fields}
    summary['_harness_summary'] = True
    summary['_harness_ordinal'] = ordinal
    for source, target in (('input', 'input_bytes'), ('output', 'output_bytes')):
        summary[target] = len(json.dumps(row.get(source), ensure_ascii=False,
                                         separators=(',', ':'), allow_nan=False).encode())
    return summary


def _valid(path: Path, expected_sha: str) -> bool:
    if not path.is_file():
        return False
    try:
        with closing(_open(path)) as db:
            meta = dict(db.execute('SELECT name,value FROM meta'))
            if meta.get('schema') != SCHEMA or meta.get('measurement_sha256') != expected_sha:
                return False
            for name, table in (('evidence_count', 'evidence_lookup'),
                                ('harness_count', 'harness_lookup')):
                if int(meta[name]) != db.execute(f'SELECT count(*) FROM {table}').fetchone()[0]:
                    return False
        return True
    except (KeyError, ValueError, sqlite3.Error, OSError):
        return False


def _build(path: Path, record, reader=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=path.stem + '.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with closing(sqlite3.connect(temporary)) as target:
            target.executescript('''
                CREATE TABLE meta(name TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE evidence_lookup(observation_id TEXT NOT NULL,
                    ordinal INTEGER NOT NULL, PRIMARY KEY(observation_id, ordinal)) WITHOUT ROWID;
                CREATE TABLE harness_lookup(decision_context_id TEXT NOT NULL,
                    ordinal INTEGER NOT NULL, summary TEXT NOT NULL, summary_sha256 TEXT NOT NULL,
                    PRIMARY KEY(decision_context_id, ordinal)) WITHOUT ROWID;
            ''')

            def populate(source):
                evidence_count = harness_count = 0
                for ordinal, payload in source.connection.execute(
                        "SELECT ordinal,payload FROM rows WHERE kind='evidence_catalog_table' ORDER BY ordinal"):
                    row = json.loads(payload)
                    observation_id = row.get('answer_unit_id')
                    if not isinstance(observation_id, str) or not observation_id:
                        raise ValueError('Evidence lookup source has no observation identity')
                    target.execute('INSERT INTO evidence_lookup VALUES(?,?)', (observation_id, ordinal))
                    evidence_count += 1
                for ordinal, payload in source.connection.execute(
                        "SELECT ordinal,payload FROM rows WHERE kind='harness_trace_table' ORDER BY ordinal"):
                    row = json.loads(payload)
                    context_id = row.get('decision_context_id')
                    if not isinstance(context_id, str) or not context_id:
                        raise ValueError('Harness lookup source has no decision identity')
                    summary = json.dumps(_summary(row, ordinal), ensure_ascii=False,
                                         sort_keys=True, separators=(',', ':'), allow_nan=False)
                    target.execute('INSERT INTO harness_lookup VALUES(?,?,?,?)',
                                   (context_id, ordinal, summary,
                                    hashlib.sha256(summary.encode()).hexdigest()))
                    harness_count += 1
                target.executemany('INSERT INTO meta VALUES(?,?)', (
                    ('schema', SCHEMA),
                    ('measurement_sha256', record.measurement['measurement_sha256']),
                    ('evidence_count', str(evidence_count)),
                    ('harness_count', str(harness_count)),
                ))

            if reader is None:
                with open_measurement(record.measurement) as source:
                    populate(source)
            else:
                populate(reader)
            target.commit()
        with temporary.open('rb') as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        platform_io.sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def ensure_evidence_lookup(record, *, already_locked=False, reader=None) -> EvidenceLookupRef:
    """Build once under the report lock, including for older prepared reports."""
    from .dataset_reporting import _report_lock

    path = _sidecar_path(record)

    def ensure():
        if not _valid(path, record.measurement['measurement_sha256']):
            _build(path, record, reader=reader)
        return EvidenceLookupRef(path, record.measurement['measurement_sha256'])

    if already_locked:
        return ensure()
    with _report_lock(path.parent):
        return ensure()


@contextmanager
def open_evidence_lookup(ref: EvidenceLookupRef):
    if not _valid(ref.path, ref.measurement_sha256):
        raise EvidenceLookupError('Evidence lookup is unavailable or changed')
    with closing(_open(ref.path)) as db:
        yield db


def evidence_ordinals(db, observation_id: str) -> tuple[int, ...]:
    try:
        return tuple(row[0] for row in db.execute(
            'SELECT ordinal FROM evidence_lookup WHERE observation_id=? ORDER BY ordinal',
            (observation_id,)))
    except sqlite3.Error as error:
        raise EvidenceLookupError('Evidence lookup is unavailable or changed') from error


def harness_summaries(db, context_id: str) -> tuple[dict, ...]:
    output = []
    try:
        for ordinal, source, digest in db.execute(
                'SELECT ordinal,summary,summary_sha256 FROM harness_lookup '
                'WHERE decision_context_id=? ORDER BY ordinal', (context_id,)):
            if hashlib.sha256(source.encode()).hexdigest() != digest:
                raise EvidenceLookupError('Evidence lookup is unavailable or changed')
            row = json.loads(source)
            if (not isinstance(row, dict)
                    or row.get('decision_context_id') != context_id
                    or row.get('_harness_ordinal') != ordinal):
                raise EvidenceLookupError('Evidence lookup is unavailable or changed')
            output.append(row)
    except EvidenceLookupError:
        raise
    except (sqlite3.Error, ValueError, TypeError) as error:
        raise EvidenceLookupError('Evidence lookup is unavailable or changed') from error
    return tuple(output)
