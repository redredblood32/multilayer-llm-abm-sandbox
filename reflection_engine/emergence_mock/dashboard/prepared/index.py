"""Private SQLite projection. Only the backend ever opens this database."""
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from ..emergence import loader
from ..emergence.identity import typed_identity_token


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def prepare(root, reference):
    """Stream published rows once and index only fields consumed by the dashboard."""
    dataset, _ = loader._engine()
    source = Path(reference['dataset_path'])
    stamp = loader.stamp(source)
    folder = root / 'private'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (reference['measurement_sha256'] + '.sqlite3')
    if target.is_file():
        with closing(sqlite3.connect(target.as_uri()+'?mode=ro', uri=True)) as db:
            if db.execute('SELECT stamp FROM metadata').fetchone()[0] == _json(stamp):
                return target
    temp = folder / (uuid4().hex + '.tmp')
    try:
        with dataset.open_measurement(reference) as source_db, closing(sqlite3.connect(temp)) as db:
            meta = source_db.metadata
            names = set(meta.get('table_names', ())) | set(meta.get('provenance_names', ()))
            if meta['measurement'].get('table_schema') != 'reflection_symbolic_tables':
                raise loader.DataError('Unsupported measurement tables')
            db.executescript("""
            PRAGMA cache_size=-4096;
            PRAGMA temp_store=FILE;
            CREATE TABLE metadata(stamp TEXT, payload TEXT);
            CREATE TABLE facts(kind TEXT, t TEXT, oid TEXT, stage TEXT, label TEXT, payload TEXT);
            CREATE TABLE owner(oid TEXT PRIMARY KEY,t TEXT,agent TEXT,task TEXT,space TEXT);
            CREATE TABLE needed(ref TEXT PRIMARY KEY,oid TEXT);
            CREATE TABLE signal(ref TEXT PRIMARY KEY,oid TEXT);
            """)
            db.execute('INSERT INTO metadata VALUES(?,?)',( _json(stamp), _json(meta)))
            order = ['observations','chain_step_table','low_to_high_mapping_table']
            for kind in order + sorted(loader.PROJECTION_TABLES.difference(order)):
                if kind!='observations' and kind not in names:
                    continue
                for row in source_db.iter_rows(kind):
                    oid = row.get('answer_unit_id') or row.get('observation_id')
                    t = row.get('agent_type_id')
                    if kind == 'observations':
                        row.pop('frozen_profile', None)
                        ctx = row.get('context') or {}
                        db.execute('INSERT INTO owner VALUES(?,?,?,?,?)',(oid,t,typed_identity_token(row['agent_id']),
                                   ctx.get('routed_task_id') or ctx.get('task_id'),ctx.get('action_space_id')))
                    else:
                        row = {k:row[k] for k in loader.PROJECT_FIELDS[kind].split() if k in row}
                        ref = row.get('evidence_ref_id')
                        if kind in ('chain_step_table','low_to_high_mapping_table') and ref:
                            db.execute('INSERT OR IGNORE INTO needed VALUES(?,?)',(ref,oid))
                        if kind == 'low_to_high_mapping_table':
                            db.execute('INSERT OR IGNORE INTO signal VALUES(?,?)',(row['signal_id'],oid))
                        if kind == 'evidence_catalog_table':
                            linked = db.execute('SELECT oid FROM needed WHERE ref=?',(ref,)).fetchone()
                            if not linked and row.get('source_type')!='profile_fact':
                                continue
                            if linked and oid and linked[0]!=oid:
                                raise loader.IdentityError('Evidence crosses observations')
                            oid = oid or (linked and linked[0])
                        if kind == 'low_level_signal_table':
                            linked = db.execute('SELECT oid FROM signal WHERE ref=?',(row['signal_id'],)).fetchone()
                            if linked and oid and linked[0]!=oid:
                                raise loader.IdentityError('Signal crosses observations')
                            oid = oid or (linked and linked[0])
                        if oid:
                            owner = db.execute('SELECT t FROM owner WHERE oid=?',(oid,)).fetchone()
                            if not owner:
                                if kind == 'evidence_catalog_table':
                                    continue
                                raise loader.IdentityError('Unowned dashboard record')
                            if t and t!=owner[0]:
                                raise loader.IdentityError('Observation type mismatch')
                            t = owner[0]
                    db.execute('INSERT INTO facts VALUES(?,?,?,?,?,?)',
                               (kind,t,oid,row.get('reasoning_stage'),row.get('highlevel_id'),_json(row)))
            db.executescript("""
                CREATE INDEX by_type ON facts(t,kind);
                CREATE INDEX by_stage ON facts(oid,stage);
                CREATE INDEX by_label ON facts(t,label,oid);
                CREATE INDEX by_task ON owner(t,task,space);
            """)
            db.commit()
        loader.guard(stamp)
        os.replace(temp,target)
        return target
    finally:
        temp.unlink(missing_ok=True)


def snapshot(path, reference, revision, type_id, *, defer_text=False):
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
        db.execute('PRAGMA cache_size=-4096')
        stamp, raw = db.execute('SELECT stamp,payload FROM metadata').fetchone()
        if _json(loader.stamp(reference['dataset_path'])) != stamp:
            raise loader.SnapshotChangedError('The measurement changed during preparation')
        meta = json.loads(raw)
        m = meta['measurement']
        m['agent_types'] = [a for a in m['agent_types'] if a['agent_type_id']==type_id]
        population = frozenset(v for v, in db.execute('SELECT DISTINCT agent FROM owner'))
        tables = {}
        projection = "payload"
        if defer_text:
            projection = """CASE WHEN kind='observations' THEN
                json_remove(payload,'$.surfaced_response','$.responder_story','$.responder.story')
                ELSE payload END"""
        for kind, payload in db.execute(f'SELECT kind,{projection} FROM facts WHERE t=? ORDER BY kind,rowid',(type_id,)):
            tables.setdefault(kind,[]).append(json.loads(payload))
        names = set(meta.get('table_names', ())) | set(meta.get('provenance_names', ()))
        return loader._validate(loader.Snapshot(m,tables.pop('observations',[]),tables,
            meta.get('identity_catalogues') or {},('memory',revision,type_id),reference,
            frozenset(names),population_agents=population))

@contextmanager
def answer_text(path, type_id):
    """Fetch one observation's original text only as its detail is published."""
    if path is None:
        yield None
        return
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
        db.execute('PRAGMA cache_size=-1024')
        def lookup(oid):
            row = db.execute("""SELECT payload FROM facts INDEXED BY by_stage
                                WHERE oid=? AND t=? AND kind='observations'""",(oid,type_id)).fetchone()
            if row is None:
                raise loader.IdentityError('Unknown answer in the dashboard index')
            obs = json.loads(row[0])
            answer = obs.get('surfaced_response') or ''
            story = (obs.get('responder') or {}).get('story') or obs.get('responder_story') or ''
            status = ('equal' if story==answer else 'distinct') if story else 'missing'
            return dict(answer=answer or None,story=story or None,story_status=status)
        yield lookup
