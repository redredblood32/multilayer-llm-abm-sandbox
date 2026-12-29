"""Bounded adapters from indexed Reflection to the existing reporting engine.

Only the fields consumed by scientific reporting are materialized. The full
provider/harness audit stays in its immutable SQLite dataset and is still
available through the paged dataset viewer. No labels or models are regenerated.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from copy import deepcopy
from contextlib import contextmanager, closing
from dataclasses import dataclass, replace
from pathlib import Path
import json
import sqlite3
import threading

from shared_json_io import platform_io

from . import reflection_measurement as core
from .dataset_measurement import MeasurementCapacityError, _file_identity, open_measurement
from .imported_dataset import open_dataset
from .reflection_execution_store import canonical_sha256, durable_json_replace
from .reflection_run_store import ReflectionRunRecord, ReflectionRunStore

MAX_REPORT_BYTES = 128 * 1024 * 1024
_VERIFIED_REPORT_LOCK = threading.Lock()
_VERIFIED_REPORTS: OrderedDict[tuple, None] = OrderedDict()
_VERIFIED_REPORT_MAX = 64
# These source tables are read by the ordinary outcome, grounding and contact
# exporters. Harness request/reply dumps are audit-only and remain disk-backed.
REPORT_CONTEXT_TABLES = ('grid_state_table', 'agent_placement_table',
                         'docking_protocol_table', 'simulation_tool_call_table')


class _Budget:
    def __init__(self, limit):
        self.limit, self.used = limit, 0

    def accept(self, value):
        self.used += len(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode())
        if self.used > self.limit:
            raise MeasurementCapacityError('The report projection exceeds its explicit working-set budget; the complete dataset remains staged and no partial report was published')
        return value


def _context_presence(reader):
    if "present_context_tables" in reader.metadata:
        return set(reader.metadata["present_context_tables"])
    # Earlier immutable indexes did not retain empty-array presence. Stream the
    # source without building values so historical [] still means measured zero.
    import ijson
    root = "candidate_reflection_payload." if reader.metadata.get("source_schema_version") == "simulation_reflection_capture.v2" else ""
    found = set()
    with Path(reader.ref.source_path).open("rb") as stream:
        for prefix,event,value in ijson.parse(stream,use_float=True):
            canonical = prefix.removeprefix(root)
            if canonical.startswith("simulation_context.") and canonical.count(".") == 1 and event == "start_array":
                found.add(canonical.split(".")[1])
    return found


def reporting_source(reference, *, max_bytes=MAX_REPORT_BYTES, agent_type=None):
    """Reconstruct reporting fields incrementally, never json.load the source."""
    budget = _Budget(max_bytes)
    selected_type = core._normalized_text(agent_type, field="agent_type") if agent_type is not None else None
    with open_dataset(reference) as reader:
        value = {key:deepcopy(reader.metadata[key]) for key in ('schema_version','run_id','contract_revision','producer') if key in reader.metadata}
        budget.accept(value)
        value['agents'] = []
        known_agents = []
        for raw_agent in reader.iter_agents():
            agent = dict(raw_agent); owner = agent.pop('_index_owner')
            known_agents.append(agent['agent_id'])
            if selected_type is not None and core._normalized_text(agent['agent_type'], field="agent_type") != selected_type:
                continue
            agent['decisions'] = []; budget.accept(agent)
            value['agents'].append(agent)
            for raw_decision in reader.iter_records('decision', owner):
                decision = dict(raw_decision); decision_owner = decision.pop('_index_owner')
                budget.accept(decision)
                for field,kind in (('memory_view','memory_view'),('memory_events','memory_event'),('surroundings','surrounding')):
                    decision[field] = [budget.accept(row) for row in reader.iter_records(kind,decision_owner)]
                decision['tasks'] = []
                for raw_task in reader.iter_records('task',decision_owner):
                    task = dict(raw_task); task_owner = task.pop('_index_owner'); budget.accept(task)
                    for field,kind in (('profile_facts','profile_fact'),('pathways','pathway'),('answer_ledger','answer_ledger')):
                        task[field] = [budget.accept(row) for row in reader.iter_records(kind,task_owner)]
                    decision['tasks'].append(task)
                agent['decisions'].append(decision)
        present = _context_presence(reader)
        value['simulation_context'] = {name:[budget.accept(row) for row in reader.iter_records(name)] for name in REPORT_CONTEXT_TABLES if name in present}
        if agent_type is not None:
            value['_report_known_agent_ids'] = budget.accept(known_agents)
    return value, budget.used


def _reuse_accounting(record, reader):
    """Build report-only lineage totals from frozen origin and measured events."""
    from .reflection_execution_store import ReflectionExecutionStore
    import sqlite3
    import tempfile
    store=ReflectionExecutionStore(record.run_dir.parent)
    if not store._input_path(record.run_id).is_file():return None
    loaded=store.load_frozen_input_for_reporting(record.run_id)
    if loaded['uploaded']['execution_json'] != record.uploaded_json:
        raise ReportIntegrityError('Saved execution input differs from the report dataset')
    marker=loaded['frozen'].get('accepted_atomic_source')
    if marker is None:return None
    with tempfile.TemporaryDirectory(prefix='reflection-report-audit-') as scratch:
        db=sqlite3.connect(str(Path(scratch)/'requests.sqlite3'))
        try:
            db.execute('CREATE TABLE requests(origin TEXT,batch TEXT,attempt INTEGER,PRIMARY KEY(origin,batch,attempt))')
            for row in reader.iter_rows('processing_event_table'):
                if row.get('phase')!='atomic_labeling':continue
                origin=row.get('source_execution_id') or record.run_id
                work=row.get('atomic_batch_id') or row.get('chain_step_id') or row.get('answer_unit_id') or 'atomic'
                db.execute('INSERT OR IGNORE INTO requests VALUES(?,?,?)',(origin,work,int(row.get('attempt_index') or 0)))
            new=db.execute('SELECT count(*) FROM requests WHERE origin=?',(record.run_id,)).fetchone()[0]
            reused=db.execute('SELECT count(*) FROM requests WHERE origin<>?',(record.run_id,)).fetchone()[0]
        finally:db.close()
    if reused!=marker['reused_recorded_provider_attempt_count']:
        raise ValueError('Measured reused-request coverage differs from the frozen origin')
    return {'execution_id':record.run_id,'donor_execution_id':marker['donor_execution_id'],
        'new_recorded_atomic_provider_attempts':new,'reused_recorded_atomic_provider_attempts':reused,
        'prior_lineage_recorded_atomic_provider_attempts':marker['donor_lineage_recorded_provider_attempt_count'],
        'total_lineage_recorded_atomic_provider_attempts':marker['donor_lineage_recorded_provider_attempt_count']+new,
        'accepted_atomic_items_reused':marker['accepted_item_count'],
        'reuse_manifest_sha256':marker['manifest_sha256'],
        'accounting_basis':'Unique recorded atomic provider requests. Prior lineage includes failed semantic retries retained in ancestral audit files. Reused requests are included in prior lineage and are not added twice.',
        'token_cost_basis':'Item counts are not token costs. Original provider request logs from every origin execution remain authoritative for tokens, transport retries, and monetary cost.'}


def build_dataset_report(record, *, max_bytes=MAX_REPORT_BYTES):
    """Replay applied controls and expose the ordinary immutable report record.

    The adapter is deliberately bounded. Its measurement hash describes the
    reporting projection; a manifest also binds it to the original complete
    dataset and every applied configuration. The source/audit files stay intact.
    """
    reference = record.uploaded_json
    source, source_size = reporting_source(reference, max_bytes=max_bytes)
    budget = _Budget(max_bytes); budget.used = source_size
    with open_measurement(record.measurement) as reader:
        measurement = deepcopy(reader.metadata['measurement'])
        measurement['schema'] = core.MEASUREMENT_SCHEMA_VERSION
        measurement['observations'] = [budget.accept(row) for row in reader.iter_rows('observations')]
        measurement['tables'] = {name:[budget.accept(row) for row in reader.iter_rows(name)] for name in reader.metadata['table_names']}
        measurement['provenance'] = {name:[] if name == 'harness_trace_table' else [budget.accept(row) for row in reader.iter_rows(name)]
                                     for name in reader.metadata['provenance_names']}
        measurement['identity_catalogues'] = budget.accept(deepcopy(reader.metadata['identity_catalogues']))
        accounting=_reuse_accounting(record,reader)
        if accounting is not None:measurement['atomic_reuse_accounting']=budget.accept(accounting)
    measurement['source_json_sha256'] = canonical_sha256(source)
    measurement['execution_json_sha256'] = measurement['source_json_sha256']
    measurement['measurement_sha256'] = core._measurement_digest(measurement)
    measurement = core.validate_reflection_measurement(measurement)
    results, applied = {}, {}
    for scope in measurement['agent_types']:
        type_id = scope['agent_type_id']
        path = record.run_dir / 'dataset_cohorts' / f'{type_id}-cohorts.json'
        if not path.is_file():
            raise ValueError('Apply cohort controls for every Agent type before opening reports')
        if path.stat().st_size > max_bytes:
            raise MeasurementCapacityError('Saved cohort result exceeds the reporting working-set budget')
        saved = budget.accept(json.loads(path.read_text()))
        if saved.get('measurement_sha256') != record.measurement['measurement_sha256'] or saved.get('agent_type_id') != type_id:
            raise ValueError('Saved cohort result belongs to a different immutable dataset')
        rebuilt = core.build_controlled_cohorts(measurement,agent_type=scope['agent_type'],configuration=saved['configuration'])
        comparison = deepcopy(saved); comparison['measurement_sha256'] = measurement['measurement_sha256']
        if comparison != rebuilt:
            raise ValueError('Saved cohort result failed deterministic reporting replay')
        results[type_id] = rebuilt
        applied[type_id] = canonical_sha256(saved)
    ReflectionRunStore._validate_v3_result_id_collisions(results)
    result = ReflectionRunStore._package_v3_results(measurement,results)
    manifest = {'schema':'reflection_dataset_report.v1','dataset_sha256':record.measurement['measurement_sha256'],
                'source_sha256':reference['raw_sha256'],'report_measurement_sha256':measurement['measurement_sha256'],
                'cohort_result_sha256':applied,'reporting_projection_bytes':budget.used,
                'external_audit_tables':['harness_trace_table']}
    path = record.run_dir / 'dataset_report.json'
    durable_json_replace(path,manifest)
    return ReflectionRunRecord(run_id=record.run_id,run_dir=record.run_dir,artifact_path=path,
        uploaded_content_path=record.uploaded_content_path,created_at_utc=record.created_at_utc,
        uploaded_file_name=record.uploaded_file_name,uploaded_file_hash=record.uploaded_file_hash,
        result=result,uploaded_json=source,source_uploaded_json=source,revision=record.revision,
        measurement=measurement,cohort_results=results)


# v2 keeps report state on disk. v1 above remains available to small legacy callers.
REPORT_POLICY = 'scoped_reports.v2'
EXTERNAL_TABLES = frozenset({'hierarchy_checkpoint_table', 'hierarchy_raw_response_table',
                              'harness_trace_table', 'evidence_catalog_table'})


class ReportIntegrityError(ValueError):
    pass


class MissingReportControls(ValueError):
    pass


@dataclass(frozen=True)
class IndexedReportRecord:
    source_record: object
    artifact_path: Path
    database_path: Path
    manifest: dict

    @property
    def run_id(self): return self.source_record.run_id

    @property
    def run_dir(self): return self.source_record.run_dir

    @property
    def agent_types(self): return self.source_record.measurement['agent_types']

    @property
    def counts(self): return self.manifest['counts']

    @property
    def readiness(self):
        return {s['agent_type_id']: s['agent_type_id'] in self.manifest['scope_checkpoint_sha256']
                for s in self.agent_types}


@contextmanager
def _report_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'prepare.lock').open('a') as lock:
        platform_io.lock(lock)
        try: yield
        finally: platform_io.unlock(lock)


def _cohort_inputs(record, max_bytes):
    applied = {}
    for scope in record.measurement['agent_types']:
        path = record.run_dir / 'dataset_cohorts' / (scope['agent_type_id'] + '-cohorts.json')
        if not path.is_file():
            raise MissingReportControls(f"Apply cohort controls for {scope['agent_type']} before opening reports")
        if path.stat().st_size > max_bytes:
            raise MeasurementCapacityError(f"Saved cohorts for {scope['agent_type']} exceed the reporting working-set budget")
        try:
            saved = json.loads(path.read_text())
            if (saved['measurement_sha256'] != record.measurement['measurement_sha256']
                    or saved['agent_type_id'] != scope['agent_type_id']
                    or saved['configuration']['agent_type'] != scope['agent_type']):
                raise ValueError('dataset or type identity differs')
            applied[scope['agent_type_id']] = canonical_sha256(saved)
        except (ValueError, KeyError, TypeError) as error:
            raise ReportIntegrityError(f"Saved cohorts for {scope['agent_type']} are invalid: {error}") from error
    return applied


def _binding(record):
    return {'policy': REPORT_POLICY, 'run_id': record.run_id,
            'dataset_sha256': record.measurement['measurement_sha256'],
            'source_sha256': record.uploaded_json['raw_sha256'],
            'source_index_sha256': record.uploaded_json['index_sha256']}


def _scope_query(name, scope):
    # Evidence/chain rows are not scoped by type in old datasets. Join through
    # observations, never infer ownership from a missing scope column.
    if name in {'docking_protocol_table', 'simulation_tool_call_table'}:
        return 'kind=?', (name,)
    return ("kind=? AND (scope=? OR json_extract(payload,'$.agent_type_id')=? OR "
            "json_extract(payload,'$.answer_unit_id') IN "
            "(SELECT item_key FROM rows WHERE kind='observations' AND scope=?))",
            (name, scope['normalized_agent_type'], scope['agent_type_id'], scope['normalized_agent_type']))


def _scope_measurement(reader, scope, max_bytes, *, include_evidence=False):
    names = ['observations'] + reader.metadata['table_names'] + reader.metadata['provenance_names']
    external = EXTERNAL_TABLES - ({'evidence_catalog_table'} if include_evidence else set())
    selected = [name for name in names if name not in external]
    estimate = sum(reader.connection.execute('SELECT coalesce(sum(length(cast(payload AS BLOB))),0) FROM rows WHERE ' +
                   _scope_query(name, scope)[0], _scope_query(name, scope)[1]).fetchone()[0] for name in selected)
    estimate += len(json.dumps(reader.metadata['identity_catalogues']).encode())
    if estimate > max_bytes:
        raise MeasurementCapacityError(f"Report view for {scope['agent_type']} requires {estimate:,} serialized bytes; "
                                       f"the working-set budget is {max_bytes:,} bytes")
    budget = _Budget(max_bytes)
    def rows(name):
        if name in external: return []
        where, args = _scope_query(name, scope)
        return [budget.accept(json.loads(row[0])) for row in reader.connection.execute(
            'SELECT payload FROM rows WHERE ' + where + ' ORDER BY ordinal', args)]
    measurement = deepcopy(reader.metadata['measurement'])
    measurement['schema'] = core.MEASUREMENT_SCHEMA_VERSION
    measurement['agent_types'] = [deepcopy(scope)]
    measurement['observations'] = rows('observations')
    profiles = Counter(row['frozen_profile']['profile_status'] for row in measurement['observations'])
    measurement['counts'] = {**measurement['counts'], 'detected_agent_type_count': 1,
                             'realised_observation_count': len(measurement['observations']),
                             'frozen_profile_count': profiles['frozen'],
                             'semantic_failure_count': profiles['semantic_failure']}
    measurement['tables'] = {name:rows(name) for name in reader.metadata['table_names']}
    measurement['provenance'] = {name:rows(name) for name in reader.metadata['provenance_names']}
    measurement['identity_catalogues'] = budget.accept(deepcopy(reader.metadata['identity_catalogues']))
    measurement['parent_dataset_sha256'] = reader.reference['measurement_sha256']
    measurement['reporting_policy'] = REPORT_POLICY
    measurement['reporting_projection_bytes'] = budget.used
    measurement['measurement_sha256'] = core._measurement_digest(measurement)
    return core.validate_reflection_measurement(measurement), budget.used


def _connect_report(path, *, readonly=False):
    db = sqlite3.connect(f'file:{path}?mode=ro', uri=True) if readonly else sqlite3.connect(path)
    db.execute('PRAGMA busy_timeout=30000')
    return db


def _file_sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def clear_verified_reports() -> None:
    """Forget process-local report hashes, for explicit reloads and tests."""
    with _VERIFIED_REPORT_LOCK:
        _VERIFIED_REPORTS.clear()


def _verified_file_sha256(path, expected):
    """Check a frozen report once per file identity in this process."""
    path = Path(path).resolve(strict=True)
    with _VERIFIED_REPORT_LOCK:
        before = _file_identity(path)
        # The published digest covers the main DB file. A live WAL could hold
        # un-hashed report rows, so never accept one as a frozen report.
        if before[-1] is not None and before[-1][2] > 0:
            return False
        key = (before, expected)
        if key in _VERIFIED_REPORTS:
            _VERIFIED_REPORTS.move_to_end(key)
            return True
        matched = _file_sha256(path) == expected
        after = _file_identity(path)
        if matched and before == after:
            _VERIFIED_REPORTS[key] = None
            if len(_VERIFIED_REPORTS) > _VERIFIED_REPORT_MAX:
                _VERIFIED_REPORTS.popitem(last=False)
        return matched


def _checkpoint(db, type_id, signature):
    row = db.execute('SELECT signature,payload,digest FROM scopes WHERE type_id=?', (type_id,)).fetchone()
    if row is None or row[0] != signature: return None
    try:
        payload = json.loads(row[1])
        valid = isinstance(payload, dict) and isinstance(payload.get('cohort_result'), dict)
    except (TypeError, ValueError) as error:
        raise ReportIntegrityError(f'Report checkpoint for {type_id} is damaged') from error
    if not valid or canonical_sha256(payload) != row[2]:
        raise ReportIntegrityError(f'Report checkpoint for {type_id} failed its content hash')
    return payload


def _scope_signature(binding, type_id, applied):
    return canonical_sha256({**binding, 'agent_type_id': type_id, 'cohort_sha256': applied[type_id]})


def prepare_dataset_report(record, *, max_bytes=MAX_REPORT_BYTES, progress=None):
    """Validate one type per transaction; atomically publish only a complete report."""
    binding = _binding(record)
    applied = _cohort_inputs(record, max_bytes)
    directory = record.run_dir / 'dataset_reporting'
    database = directory / ('report_' + canonical_sha256(binding)[:24] + '.sqlite3')
    with _report_lock(directory), open_measurement(record.measurement) as reader:
        # Verify the frozen source without reconstructing a source-sized object.
        with open_dataset(record.uploaded_json): pass
        artifact = record.run_dir / 'dataset_report.json'
        if artifact.is_file():
            try: published = json.loads(artifact.read_text())
            except ValueError as error: raise ReportIntegrityError('Saved report manifest is damaged') from error
            if not isinstance(published, dict): raise ReportIntegrityError('Saved report manifest is invalid')
            if (published.get('schema') == 'reflection_dataset_report.v2'
                    and all(published.get(k) == v for k,v in binding.items())
                    and published.get('cohort_result_sha256') == applied):
                existing = reopen_dataset_report(record, max_bytes=max_bytes)
                from .dataset_lookup import ensure_evidence_lookup
                ensure_evidence_lookup(record, already_locked=True, reader=reader)
                if progress:
                    for scope in existing.agent_types: progress(scope['agent_type_id'], 'reused')
                return existing
        with closing(_connect_report(database)) as db:
            db.executescript('''CREATE TABLE IF NOT EXISTS scopes(type_id TEXT PRIMARY KEY,signature TEXT,payload TEXT,digest TEXT);
                CREATE TABLE IF NOT EXISTS identities(kind TEXT,id TEXT,digest TEXT,type_id TEXT,PRIMARY KEY(kind,id));
                CREATE TABLE IF NOT EXISTS report_rows(type_id TEXT,kind TEXT,ordinal INTEGER,payload TEXT,
                    PRIMARY KEY(type_id,kind,ordinal));''')
            current_ids = {s['agent_type_id'] for s in record.measurement['agent_types']}
            for (old_id,) in db.execute('SELECT type_id FROM scopes').fetchall():
                if old_id not in current_ids:
                    for table in ('scopes', 'identities', 'report_rows'):
                        db.execute(f'DELETE FROM {table} WHERE type_id=?', (old_id,))
            # Remove stale identities before replay, so a changed scope cannot
            # leave phantom collisions in a later valid scope.
            for scope in record.measurement['agent_types']:
                type_id = scope['agent_type_id']
                signature = _scope_signature(binding, type_id, applied)
                if _checkpoint(db, type_id, signature) is None:
                    for table in ('scopes', 'identities', 'report_rows'):
                        db.execute(f'DELETE FROM {table} WHERE type_id=?', (type_id,))
            db.commit()
            for scope in record.measurement['agent_types']:
                type_id = scope['agent_type_id']
                signature = _scope_signature(binding, type_id, applied)
                if _checkpoint(db, type_id, signature) is not None:
                    if progress: progress(type_id, 'reused')
                    continue
                measurement, used = _scope_measurement(reader, scope, max_bytes)
                path = record.run_dir / 'dataset_cohorts' / (type_id + '-cohorts.json')
                saved = json.loads(path.read_text())
                if canonical_sha256(saved) != applied[type_id]:
                    raise ReportIntegrityError(f"Saved cohorts for {scope['agent_type']} changed during preparation")
                rebuilt = core.build_controlled_cohorts(measurement, agent_type=scope['agent_type'], configuration=saved['configuration'])
                comparison = deepcopy(saved); comparison['measurement_sha256'] = measurement['measurement_sha256']
                if comparison != rebuilt:
                    raise ReportIntegrityError(f"Saved cohorts for {scope['agent_type']} failed deterministic reporting replay")
                ReflectionRunStore._validate_v3_result_id_collisions({type_id: rebuilt})
                identities = [('configuration', rebuilt['configuration']['configuration_id'], rebuilt['configuration']['configuration_sha256'])]
                identities += [('cohort', r['cohort_id'], r['cohort_sha256']) for r in rebuilt['cohort_catalog'].values()]
                identities += [('contrast', r['contrast_id'], r['contrast_sha256']) for r in rebuilt['controlled_contrasts']]
                with db:
                    for kind, identity, digest in identities:
                        prior = db.execute('SELECT digest FROM identities WHERE kind=? AND id=?', (kind, identity)).fetchone()
                        if prior and prior[0] != digest: raise ReportIntegrityError(f'Truncated {kind}-ID collision detected')
                        db.execute('INSERT OR IGNORE INTO identities VALUES(?,?,?,?)', (kind, identity, digest, type_id))
                    packaged = ReflectionRunStore._package_v3_results(measurement, {type_id: rebuilt})
                    for name, rows in packaged['tables'].items():
                        db.executemany('INSERT INTO report_rows VALUES(?,?,?,?)',
                            ((type_id, name, i, json.dumps(row, ensure_ascii=False)) for i, row in enumerate(rows)))
                    checkpoint = {'cohort_result': saved, 'projection_bytes': used}
                    db.execute('INSERT INTO scopes VALUES(?,?,?,?)',
                        (type_id, signature, json.dumps(checkpoint, ensure_ascii=False), canonical_sha256(checkpoint)))
                del measurement, rebuilt, comparison, saved, checkpoint, packaged
                if progress: progress(type_id, 'validated')
            if _cohort_inputs(record, max_bytes) != applied:
                raise ReportIntegrityError('Saved cohort choices changed during report preparation; retry to use them')
            counts = {'agent_type_count': len(current_ids), 'cohort_count': 0, 'observation_count': 0,
                      'assigned_observation_count': 0, 'unresolved_observation_count': 0}
            checksums = {}
            for type_id, payload, digest in db.execute('SELECT type_id,payload,digest FROM scopes'):
                saved = json.loads(payload)['cohort_result']; checksums[type_id] = digest
                for key in counts:
                    if key != 'agent_type_count': counts[key] += saved['counts'][key]
            manifest = {'schema': 'reflection_dataset_report.v2', **binding, 'cohort_result_sha256': applied,
                        'scope_checkpoint_sha256': checksums, 'counts': counts,
                        'database_sha256': _file_sha256(database),
                        'external_audit_tables': sorted(EXTERNAL_TABLES)}
            accounting = _reuse_accounting(record, reader)
            if accounting is not None: manifest['atomic_reuse_accounting'] = accounting
            manifest['manifest_sha256'] = canonical_sha256(manifest)
            from .dataset_lookup import ensure_evidence_lookup
            ensure_evidence_lookup(record, already_locked=True, reader=reader)
            artifact = record.run_dir / 'dataset_report.json'
            durable_json_replace(artifact, manifest)
    return IndexedReportRecord(record, artifact, database, manifest)


def reopen_dataset_report(record, *, max_bytes=MAX_REPORT_BYTES):
    """Read-only reconnect: no replay or report publication on page refresh."""
    path = record.run_dir / 'dataset_report.json'
    try: manifest = json.loads(path.read_text())
    except (ValueError, OSError) as error: raise ReportIntegrityError('Saved report manifest is unavailable; prepare reports again') from error
    if not isinstance(manifest, dict): raise ReportIntegrityError('Saved report manifest is invalid; prepare reports again')
    claimed = manifest.pop('manifest_sha256', None)
    if (manifest.get('schema') != 'reflection_dataset_report.v2' or canonical_sha256(manifest) != claimed
            or any(manifest.get(k) != v for k, v in _binding(record).items())
            or manifest.get('cohort_result_sha256') != _cohort_inputs(record, max_bytes)):
        raise ReportIntegrityError('Saved report identity or cohort choices changed; prepare reports again')
    manifest['manifest_sha256'] = claimed
    database = record.run_dir / 'dataset_reporting' / ('report_' + canonical_sha256(_binding(record))[:24] + '.sqlite3')
    if not _verified_file_sha256(database, manifest.get('database_sha256')):
        raise ReportIntegrityError('Saved report database failed its content hash; prepare reports again')
    with closing(_connect_report(database, readonly=True)) as db:
        for scope in record.measurement['agent_types']:
            type_id = scope['agent_type_id']
            checkpoint = _checkpoint(db, type_id, _scope_signature(_binding(record), type_id, manifest['cohort_result_sha256']))
            if checkpoint is None or canonical_sha256(checkpoint) != manifest['scope_checkpoint_sha256'].get(type_id):
                raise ReportIntegrityError(f'Report checkpoint for {type_id} is unavailable or changed')
    return IndexedReportRecord(record, path, database, manifest)


def load_report_scope(report, agent_type_id, *, max_bytes=MAX_REPORT_BYTES, include_source=False, include_evidence=False):
    """Materialize one checked scope, retaining its separate parent dataset hash."""
    report = reopen_dataset_report(report.source_record, max_bytes=max_bytes)
    matches = [s for s in report.agent_types if s['agent_type_id'] == agent_type_id]
    if len(matches) != 1: raise ReportIntegrityError('Choose one recorded report agent type')
    scope = matches[0]
    with open_measurement(report.source_record.measurement) as reader:
        measurement, used = _scope_measurement(reader, scope, max_bytes, include_evidence=include_evidence)
    with closing(_connect_report(report.database_path, readonly=True)) as db:
        saved = _checkpoint(db, agent_type_id, _scope_signature(_binding(report.source_record), agent_type_id, report.manifest['cohort_result_sha256']))['cohort_result']
    saved['measurement_sha256'] = measurement['measurement_sha256']
    result = ReflectionRunStore._package_v3_results(measurement, {agent_type_id:saved})
    _Budget(max_bytes - used).accept(result)
    source = {}
    if include_source:
        source, _ = reporting_source(report.source_record.uploaded_json, agent_type=scope['agent_type'], max_bytes=max_bytes-used-len(json.dumps(result).encode()))
    record = report.source_record
    return ReflectionRunRecord(run_id=record.run_id,run_dir=record.run_dir,artifact_path=report.artifact_path,
        uploaded_content_path=record.uploaded_content_path,created_at_utc=record.created_at_utc,
        uploaded_file_name=record.uploaded_file_name,uploaded_file_hash=record.uploaded_file_hash,
        result=result,uploaded_json=source,source_uploaded_json=source,revision=record.revision,
        measurement=measurement,cohort_results={agent_type_id:saved})


def report_scope_view(report, record):
    from reflection_engine.Reflection_engine_UI.components.measurement_view import ActiveReflectionView
    # load_report_scope has already validated its scoped measurement; the
    # packaged result is fresh and needs identity checks, not a JSON round trip.
    return ActiveReflectionView.build(record.result, record.measurement,
                                      prevalidated_measurement=True, detach_result=False)


def hydrate_report_evidence(report, index, observation_ids, *, max_bytes=MAX_REPORT_BYTES,
                            include_harness_payloads=True):
    """Read only evidence belonging to the selected agent/decision's observations."""
    from collections import defaultdict
    grouped, by_id, harness = defaultdict(list), {}, defaultdict(list)
    allowed = set(index.observations_by_id)
    if not set(observation_ids).issubset(allowed):
        raise ReportIntegrityError('Evidence selection is outside the active report scope')
    budget = _Budget(max_bytes - index.measurement.get('reporting_projection_bytes', 0))
    from .dataset_lookup import (ensure_evidence_lookup, open_evidence_lookup,
                                 evidence_ordinals, harness_summaries, EvidenceLookupError,
                                 _summary)
    lookup = ensure_evidence_lookup(report.source_record)
    try:
        with open_evidence_lookup(lookup) as db, open_measurement(report.source_record.measurement) as reader:
            def source_row(ordinal, kind):
                found = reader.connection.execute(
                    'SELECT kind,payload FROM rows WHERE ordinal=?', (ordinal,)).fetchone()
                if found is None or found[0] != kind:
                    lookup.path.unlink(missing_ok=True)
                    raise ReportIntegrityError('Evidence lookup is unavailable or changed')
                return json.loads(found[1])

            for observation_id in observation_ids:
                for ordinal in evidence_ordinals(db, observation_id):
                    row = source_row(ordinal, 'evidence_catalog_table')
                    if row.get('answer_unit_id') != observation_id:
                        lookup.path.unlink(missing_ok=True)
                        raise ReportIntegrityError('Evidence lookup is unavailable or changed')
                    row = budget.accept(row)
                    key = row['evidence_ref_id']
                    if key in by_id: raise ReportIntegrityError('Duplicate evidence identity')
                    by_id[key] = row
                    grouped[observation_id].append(row)
            contexts = {index.observations_by_id[key]['context']['decision_context_id'] for key in observation_ids}
            for context in contexts:
                for summary in harness_summaries(db, context):
                    if include_harness_payloads:
                        row = source_row(summary['_harness_ordinal'], 'harness_trace_table')
                        if _summary(row, summary['_harness_ordinal']) != summary:
                            lookup.path.unlink(missing_ok=True)
                            raise ReportIntegrityError('Evidence lookup is unavailable or changed')
                        harness[context].append(budget.accept(row))
                    else:
                        harness[context].append(budget.accept(summary))
    except ReportIntegrityError:
        raise
    except EvidenceLookupError as error:
        lookup.path.unlink(missing_ok=True)
        raise ReportIntegrityError('Evidence lookup is unavailable or changed') from error
    return replace(index, evidence_by_id=by_id,
                   evidence_by_observation={k:tuple(v) for k,v in grouped.items()},
                   harness_by_decision_context={k:tuple(v) for k,v in harness.items()})


def harness_payload(report, decision_context_id, ordinal, *, trace_id, sequence):
    """Read exactly one selected processing step from the verified dataset."""
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 1:
        raise ReportIntegrityError('Harness step identity is invalid')
    with open_measurement(report.source_record.measurement) as reader:
        found = reader.connection.execute(
            "SELECT kind,payload FROM rows WHERE ordinal=?", (ordinal,)).fetchone()
    if found is None or found[0] != 'harness_trace_table':
        raise ReportIntegrityError('Harness step is unavailable or changed')
    row = json.loads(found[1])
    if (row.get('decision_context_id') != decision_context_id
            or row.get('trace_id') != trace_id or row.get('sequence') != sequence):
        raise ReportIntegrityError('Harness step is unavailable or changed')
    if not isinstance(row.get('input'), dict):
        raise ValueError('Harness input must be an object')
    if not isinstance(row.get('output'), dict):
        raise ValueError('Harness output must be an object')
    return row


class _ExportRows:
    """Paged sequence for the existing checked XLSX writer."""
    def __init__(self, db, workbook, sheet):
        self.db, self.workbook, self.sheet = db, workbook, sheet
        self.size = db.execute('SELECT count(*) FROM export_rows WHERE workbook=? AND sheet=?', (workbook, sheet)).fetchone()[0]
        self.start, self.page = -1, []

    def __len__(self): return self.size

    def __getitem__(self, position):
        if isinstance(position, slice): return [self[i] for i in range(*position.indices(self.size))]
        if position < 0: position += self.size
        if not 0 <= position < self.size: raise IndexError(position)
        if not self.start <= position < self.start + len(self.page):
            self.start = position
            self.page = [json.loads(r[0]) for r in self.db.execute(
                'SELECT payload FROM export_rows WHERE workbook=? AND sheet=? ORDER BY position LIMIT 128 OFFSET ?',
                (self.workbook, self.sheet, position))]
        return self.page[position-self.start]


@contextmanager
def indexed_export_tables(report, *, grounding_source=None, statistical_results=None, repo_root=None, progress=None):
    """Run canonical exporters one type at a time, merging rows on disk."""
    import tempfile
    from dataclasses import asdict
    from .result_export import build_export_tables
    from .result_export_workbook import ExportTables, ExportSheet, ExportIssue
    report = reopen_dataset_report(report.source_record)
    # Global agent ID ambiguity must be checked across types, before partitioning.
    with open_dataset(report.source_record.uploaded_json) as reader:
        tokens, displayed = set(), set()
        for agent in reader.iter_agents():
            typed = canonical_sha256([type(agent['agent_id']).__name__, agent['agent_id']])
            name = str(agent['agent_id'])
            if typed in tokens or name in displayed:
                raise ReportIntegrityError('Agent identities are duplicated or ambiguous as Excel join keys')
            tokens.add(typed); displayed.add(name)
        from .regression_csv_export import _is_scalar, _STATE_SOURCE_ORDER
        states = {(str(row.get('source') or '').strip().casefold(), str(row.get('path') or '').strip())
                  for row in reader.iter_records('surrounding') if row.get('value') is not None and _is_scalar(row.get('value'))
                  and str(row.get('source') or '').strip().casefold() in _STATE_SOURCE_ORDER and str(row.get('path') or '').strip()}
    with tempfile.TemporaryDirectory(prefix='reflection-export-rows-') as scratch, closing(sqlite3.connect(str(Path(scratch)/'rows.sqlite3'))) as db:
        db.executescript('''CREATE TABLE export_rows(position INTEGER PRIMARY KEY,workbook TEXT,sheet TEXT,identity TEXT,occurrence INTEGER,payload TEXT,
            UNIQUE(workbook,sheet,identity,occurrence)); CREATE INDEX export_order ON export_rows(workbook,sheet,position);''')
        definitions = {}
        with open_measurement(report.source_record.measurement) as reader:
            export_refs = {}
            predictors = {'states': states,
                'signals': {(r['agent_type_id'],r['low_level_label'],r['direction'].casefold()):r['agent_type']
                            for r in reader.iter_rows('low_level_signal_table')},
                'themes': {(r['agent_type_id'],r['highlevel_id']):(r['agent_type'],r['highlevel_label'])
                           for r in reader.iter_rows('high_level_category_table')}}
            for name, table, field, prefix in [('themes','high_level_category_table','highlevel_id','Theme'),
                                               ('signals','low_level_signal_table','signal_id','Signal')]:
                export_refs[name] = {key: f'{prefix} {i}' for i,(key,) in enumerate(reader.connection.execute(
                    f"SELECT DISTINCT json_extract(payload,'$.{field}') FROM rows WHERE kind=? ORDER BY json_extract(payload,'$.{field}')", (table,)),1)}
        export_refs.update(cohort_offset=0, node_offset=0)
        for scope in sorted(report.agent_types, key=lambda s:s['agent_type_id']):
            if progress: progress('Preparing ' + scope['agent_type'])
            record = load_report_scope(report, scope['agent_type_id'], include_source=True)
            matching_fits = {k:v for k,v in (statistical_results or {}).items()
                             if v.get('measurement_sha256') == record.measurement['measurement_sha256']}
            tables = build_export_tables(record=record, grounding_source=grounding_source,
                                          statistical_results=matching_fits, repo_root=repo_root,
                                          predictor_catalogue=predictors, reference_numbers=export_refs)
            export_refs['cohort_offset'] += record.result['counts']['cohort_count']
            export_refs['node_offset'] += sum(len(s.rows) for s in tables.workbooks['chart_data.xlsx'] if s.name=='Hierarchy nodes')
            with db:
                for workbook, sheets in tables.workbooks.items():
                    for sheet in sheets:
                        key = workbook, sheet.name
                        if key not in definitions:
                            definitions[key] = (dict((c.name, c) for c in sheet.columns), sheet.grain, sheet.joins)
                        columns = definitions[key][0]
                        columns.update((c.name, c) for c in sheet.columns)
                        occurrences = {}
                        for row in sheet.rows:
                            identity = canonical_sha256(row)
                            occurrence = occurrences.get(identity, 0); occurrences[identity] = occurrence + 1
                            db.execute('INSERT OR IGNORE INTO export_rows(workbook,sheet,identity,occurrence,payload) VALUES(?,?,?,?,?)',
                                       (workbook, sheet.name, identity, occurrence, json.dumps(row, ensure_ascii=False)))
            del tables, record, matching_fits
        output = ExportTables()
        for (workbook, name), (columns, grain, joins) in definitions.items():
            output.workbooks.setdefault(workbook, []).append(ExportSheet(name, list(columns.values()), _ExportRows(db,workbook,name), grain, joins))
        output.issues = [ExportIssue(**row) for row in _ExportRows(db, 'chart_data.xlsx', 'Data issues')]
        yield output
