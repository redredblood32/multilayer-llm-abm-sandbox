"""Explicit, audited reuse of accepted atomic items in a new execution."""
from __future__ import annotations
from contextlib import contextmanager
from hashlib import sha256
import json
from copy import deepcopy
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

from shared_json_io import platform_io

from .reflection_execution_store import (
    ReflectionExecutionCheckpointSession, ReflectionExecutionIncompatible,
    canonical_json_bytes, canonical_sha256,
)

MARKER = 'accepted_atomic_source'
SCHEMA = 'reflection_accepted_atomic_source.v1'
MANIFEST = 'measurement_execution/accepted_atomic_source.jsonl'
MAX_WORK_BYTES = 32 * 1024 * 1024
BINDING_FIELDS = ('source_json_sha256','execution_json_sha256','llm_configuration_sha256','policy_sha256')


def file_sha256(path):
    digest=sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def _fail(message):
    raise ReflectionExecutionIncompatible('Accepted atomic reuse refused: '+message)


def _seed_output(output, donor_id):
    seeded=deepcopy(output)
    for attempt in seeded['attempts']:
        attempt.setdefault('source_execution_id',donor_id)
        attempt['reused_from_execution_id']=donor_id
    return seeded


@contextmanager
def _ordered_files(directory):
    # SQLite supplies deterministic external sorting without a path-sized list.
    with tempfile.TemporaryDirectory(prefix='reflection-reuse-scan-') as scratch:
        db=sqlite3.connect(str(Path(scratch)/'paths.sqlite3'))
        try:
            db.execute('CREATE TABLE paths(name TEXT PRIMARY KEY,path TEXT)')
            for path in Path(directory).glob('*.json'):
                db.execute('INSERT INTO paths VALUES(?,?)',(path.name,str(path)))
            yield (Path(row[0]) for row in db.execute('SELECT path FROM paths ORDER BY name'))
        finally:db.close()


def _read_work(path):
    if path.stat().st_size>MAX_WORK_BYTES:_fail('work envelope exceeds its bounded validation budget')
    return json.loads(path.read_text())


def _audit_hash(checkpoint):
    digest=sha256();count=0
    with _ordered_files(checkpoint.work_dir/'atomic_attempts') as paths:
        for path in paths:
            envelope=_read_work(path)
            if checkpoint.load_work('atomic_attempts',envelope.get('key'),envelope.get('input_sha256')) is None:
                _fail('donor unresolved-attempt audit is invalid')
            digest.update(canonical_json_bytes([path.name,file_sha256(path)]));count+=1
    return {'relative_path':'measurement_execution/atomic_attempts',
            'envelopes_sha256':digest.hexdigest(),'item_count':count}


def _audit_attempts(db, output, donor_id, *, reused):
    for attempt in output.get('attempts',[]):
        key=canonical_sha256([attempt.get('source_execution_id') or donor_id,
            attempt.get('atomic_batch_id') or attempt.get('chain_step_id') or 'legacy',
            attempt.get('attempt_index')])
        db.execute('INSERT INTO requests(key,reused) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET reused=max(reused,excluded.reused)',
                   (key,int(reused)))


def _item_record(path, checkpoint):
    try: envelope=_read_work(path)
    except (OSError,ValueError) as error:_fail('donor work envelope is unreadable')
    key=envelope.get('key');input_hash=envelope.get('input_sha256')
    if not isinstance(key,str) or not isinstance(input_hash,str):_fail('donor item identity is missing')
    if checkpoint._work_path('atomic_items',key,input_hash).resolve()!=path.resolve():_fail('donor item filename differs from its identity')
    output=checkpoint.load_work('atomic_items',key,input_hash)
    if not isinstance(output,dict) or set(output)!={'atoms','attempts'} or not isinstance(output['atoms'],list) or not isinstance(output['attempts'],list):
        _fail('donor atomic item is not a validated accepted result')
    return key,input_hash,output


@contextmanager
def prepare_reuse(store, donor_id, source, execution, configuration, *, complete=False):
    """Validate a terminal donor and stream a frozen accepted-item manifest."""
    from .reflection_execution_store import reflection_execution_policy_sha256
    from .llm.llm_model_capabilities_reflection import validate_reflection_llm_configuration
    from .imported_dataset import open_dataset
    from . import reflection_measurement as core
    from .processing.answer_signal_processing import _atomic_item_input_sha256
    from .llm_agents.agent_atomic_labeler import _validated_step_atoms
    from .labelling_codebook import codebook_from_options
    book = codebook_from_options(configuration)
    donor=store.load_frozen_input(donor_id)
    if donor['record'].status not in {'interrupted','failed','completed'}:_fail('donor is not terminal')
    if execution.get('schema_version')!='reflection_import.v1':_fail('reuse requires an immutable imported input')
    normalized=validate_reflection_llm_configuration(dict(configuration))
    expected={'source_json_sha256':canonical_sha256(dict(source)),
              'execution_json_sha256':canonical_sha256(dict(execution)),
              'llm_configuration_sha256':canonical_sha256(normalized),
              'policy_sha256':reflection_execution_policy_sha256(normalized)}
    if any(donor['frozen'].get(k)!=v for k,v in expected.items()):_fail('source, model, or processing policy differs')
    checkpoint=ReflectionExecutionCheckpointSession(store,donor_id,expected['policy_sha256'])
    store.base_dir.mkdir(parents=True,exist_ok=True)
    scratch=Path(tempfile.mkdtemp(prefix='.accepted-atomic-reuse-',dir=store.base_dir))
    db=sqlite3.connect(scratch/'items.sqlite3')
    db.execute('CREATE TABLE items(key TEXT PRIMARY KEY,input_hash TEXT,path TEXT,envelope_hash TEXT,output_hash TEXT,used INTEGER DEFAULT 0)')
    db.execute('CREATE TABLE requests(key TEXT PRIMARY KEY,reused INTEGER)')
    manifest=scratch/'manifest.jsonl';count=0
    decisions = set()
    try:
        for path in (checkpoint.work_dir/'atomic_items').glob('*.json'):
            key,input_hash,output=_item_record(path,checkpoint)
            _audit_attempts(db,output,donor_id,reused=True)
            try:db.execute('INSERT INTO items(key,input_hash,path,envelope_hash,output_hash) VALUES(?,?,?,?,?)',
                           (key,input_hash,str(path),file_sha256(path),canonical_sha256(output)))
            except sqlite3.IntegrityError:_fail('duplicate donor item identity')
        failed_audit=_audit_hash(checkpoint)
        for path in (checkpoint.work_dir/'atomic_attempts').glob('*.json'):
            envelope=_read_work(path)
            output=checkpoint.load_work('atomic_attempts',envelope['key'],envelope['input_sha256'])
            _audit_attempts(db,output,donor_id,reused=False)
        with open_dataset(execution) as reader,manifest.open('wb') as stream:
            scopes={row['normalized_agent_type']:f"scope::{row['agent_type_id']}" for row in core._agent_type_records(reader.iter_agents())}
            for context in reader.iter_normalized_contexts():
                if complete:
                    decisions.update(d.decision_context_id for d in context.decisions)
                for unit in context.answer_units:
                    scope=scopes[core._normalized_text(unit.agent_type,field='agent_type')]
                    unit.cohort_id=scope;unit.comparison_group_id=scope
                    for step in unit.chain_steps:
                        row=db.execute('SELECT input_hash,path,envelope_hash,output_hash FROM items WHERE key=?',(step.chain_step_id,)).fetchone()
                        if row is None:
                            if complete:
                                _fail('a required evidence step is missing')
                            continue
                        if db.execute('SELECT used FROM items WHERE key=?', (step.chain_step_id,)).fetchone()[0]:
                            _fail('duplicate evidence step in source')
                        input_hash,path,envelope_hash,output_hash=row
                        if input_hash!=_atomic_item_input_sha256(unit,step):_fail('donor item input no longer matches its frozen source')
                        _,_,output=_item_record(Path(path),checkpoint)
                        try:
                            expected_atoms = book.route(step)[0] if book else None
                            if expected_atoms is not None:
                                validated = expected_atoms
                                if output["attempts"]:
                                    _fail("deterministic item has provider attempts")
                            else:
                                validated = _validated_step_atoms({"atoms": output["atoms"]}, step, book)
                        except (TypeError,ValueError):_fail('donor item content fails current exact-source validation')
                        if validated!=output['atoms']:_fail('donor item payload is not canonical')
                        if file_sha256(path)!=envelope_hash or canonical_sha256(output)!=output_hash:_fail('donor item changed during validation')
                        count+=1
                        entry={'ordinal':count,'key':step.chain_step_id,'input_sha256':input_hash,
                               'donor_envelope_sha256':envelope_hash,'output_sha256':output_hash,
                               'seed_output_sha256':canonical_sha256(_seed_output(output,donor_id))}
                        stream.write(canonical_json_bytes(entry)+b'\n')
                        db.execute('UPDATE items SET used=1 WHERE key=?',(step.chain_step_id,))
            stream.flush();os.fsync(stream.fileno())
        if db.execute('SELECT count(*) FROM items WHERE used=0').fetchone()[0]:_fail('donor contains accepted items outside this input contract')
        immediate_count=db.execute('SELECT count(*) FROM requests').fetchone()[0]
        inherited=donor['frozen'].get(MARKER)
        lineage_count=immediate_count
        if inherited is not None:
            lineage_count+=inherited['donor_lineage_recorded_provider_attempt_count']-inherited['reused_recorded_provider_attempt_count']
        marker={'schema':SCHEMA,'donor_execution_id':donor_id,**expected,
                'donor_frozen_input_sha256':canonical_sha256(donor['frozen']),
                'manifest_path':MANIFEST,'manifest_sha256':file_sha256(manifest),'accepted_item_count':count,
                'donor_attempt_audit':failed_audit,
                'donor_recorded_provider_attempt_count':immediate_count,
                'donor_lineage_recorded_provider_attempt_count':lineage_count,
                'reused_recorded_provider_attempt_count':db.execute('SELECT count(*) FROM requests WHERE reused=1').fetchone()[0]}
        if complete:
            if not count or len(decisions) != execution['counts']['decision']:
                _fail('incomplete decision coverage')
            marker['complete_decision_count'] = len(decisions)
        yield marker,manifest
    finally:
        db.close();shutil.rmtree(scratch,ignore_errors=True)


def seed_reuse(receiver, marker, manifest):
    """Populate the unpublished receiver with verified donor checkpoints."""
    target=receiver.work_dir/Path(MANIFEST).name
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_suffix('.tmp')
    try:
        with Path(manifest).open('rb') as source,temporary.open('wb') as output:
            shutil.copyfileobj(source,output,1024*1024);output.flush();os.fsync(output.fileno())
        os.replace(temporary,target)
        platform_io.sync_directory(target.parent)
        donor=ReflectionExecutionCheckpointSession(receiver.store,marker['donor_execution_id'],marker['policy_sha256'])
        for entry in _entries(target,marker):
            path=donor._work_path('atomic_items',entry['key'],entry['input_sha256'])
            if file_sha256(path)!=entry['donor_envelope_sha256']:_fail('donor envelope changed before seeding')
            output=donor.load_work('atomic_items',entry['key'],entry['input_sha256'])
            if output is None or canonical_sha256(output)!=entry['output_sha256']:_fail('donor payload checksum differs')
            seeded=_seed_output(output,marker['donor_execution_id'])
            if canonical_sha256(seeded)!=entry['seed_output_sha256']:_fail('seed payload checksum differs')
            receiver.save_work('atomic_items',entry['key'],entry['input_sha256'],seeded)
    finally:temporary.unlink(missing_ok=True)


def _entries(path, marker):
    if marker.get('schema')!=SCHEMA or marker.get('manifest_path')!=MANIFEST:_fail('unsupported manifest contract')
    if file_sha256(path)!=marker.get('manifest_sha256'):_fail('manifest checksum differs')
    count=0
    with Path(path).open('rb') as stream:
        for line in stream:
            try:entry=json.loads(line)
            except ValueError:_fail('manifest item is invalid JSON')
            count+=1
            if set(entry)!={'ordinal','key','input_sha256','donor_envelope_sha256','output_sha256','seed_output_sha256'} or entry['ordinal']!=count:_fail('manifest item contract differs')
            yield entry
    if count!=marker.get('accepted_item_count'):_fail('manifest count differs')


def _validate_reuse_link(store, run_id, frozen, record):
    marker=frozen.get(MARKER)
    if marker!=record.progress_context.get(MARKER):_fail('frozen origin and execution origin differ')
    if marker is None:return None
    for field in ('accepted_item_count','donor_recorded_provider_attempt_count','donor_lineage_recorded_provider_attempt_count','reused_recorded_provider_attempt_count'):
        if type(marker.get(field)) is not int or marker[field]<0:_fail('attempt accounting metadata is invalid')
    if not marker['reused_recorded_provider_attempt_count']<=marker['donor_recorded_provider_attempt_count']<=marker['donor_lineage_recorded_provider_attempt_count']:
        _fail('attempt accounting overlap is invalid')
    if marker.get('donor_execution_id')==run_id:_fail('execution cannot reuse itself')
    if any(marker.get(k)!=frozen.get(k) for k in BINDING_FIELDS):_fail('frozen input binding differs')
    # Avoid recursive load_frozen_input for donor chains: each derivation pins
    # the direct donor's immutable frozen input and accepted work envelopes.
    donor_id=marker['donor_execution_id']; donor_frozen=json.loads(store._input_path(donor_id).read_text())
    if canonical_sha256(donor_frozen)!=marker['donor_frozen_input_sha256']:_fail('donor frozen contract differs')
    if any(donor_frozen.get(k)!=marker.get(k) for k in BINDING_FIELDS):_fail('donor input binding differs')
    donor=ReflectionExecutionCheckpointSession(store,donor_id,marker['policy_sha256'])
    receiver=ReflectionExecutionCheckpointSession(store,run_id,marker['policy_sha256'])
    if _audit_hash(donor)!=marker.get('donor_attempt_audit'):_fail('donor unresolved-attempt audit checksum differs')
    for entry in _entries(store.run_dir(run_id)/MANIFEST,marker):
        for checkpoint,check_envelope in ((donor,True),(receiver,False)):
            path=checkpoint._work_path('atomic_items',entry['key'],entry['input_sha256'])
            if path.stat().st_size>MAX_WORK_BYTES:_fail('work envelope exceeds its bounded validation budget')
            if check_envelope and file_sha256(path)!=entry['donor_envelope_sha256']:_fail('donor envelope checksum differs')
            output=checkpoint.load_work('atomic_items',entry['key'],entry['input_sha256'])
            expected=entry['output_sha256'] if check_envelope else entry['seed_output_sha256']
            if output is None or canonical_sha256(output)!=expected:_fail('accepted item payload checksum differs')

    return donor_id,donor_frozen


def validate_reuse(store, run_id, frozen, record):
    seen=set()
    while True:
        if run_id in seen or len(seen)>=64:_fail('origin chain is cyclic or exceeds64 explicit derivations')
        seen.add(run_id)
        parent=_validate_reuse_link(store,run_id,frozen,record)
        if parent is None:return
        run_id,frozen=parent
        record=store.load(run_id)


@contextmanager
def lineage_guard(base_dir):
    """Serialize a new donor reference against deletion of either endpoint."""
    base=Path(base_dir);base.mkdir(parents=True,exist_ok=True)
    with (base/'.accepted_atomic_lineage.lock').open('a+') as handle:
        platform_io.lock(handle)
        try:yield
        finally:platform_io.unlock(handle)


def assert_unreferenced(base_dir, run_id):
    """A referenced donor is immutable until its direct children are deleted."""
    for path in Path(base_dir).glob('run_*/measurement_execution/frozen_input.json'):
        child_id=path.parents[1].name.removeprefix('run_')
        if child_id==run_id:continue
        try:
            payload=_read_work(path)
            marker=payload.get(MARKER)
            if marker is None:continue
            if not isinstance(marker,dict) or not isinstance(marker.get('donor_execution_id'),str):
                _fail('a saved dependency marker cannot be verified')
        except (OSError,ValueError,AttributeError) as error:
            raise ReflectionExecutionIncompatible('Accepted atomic dependencies could not be verified') from error
        if marker['donor_execution_id']==run_id:
            raise ReflectionExecutionIncompatible(
                f'Execution {run_id!r} is an immutable accepted atomic source for {child_id!r}; delete its dependent executions first')

