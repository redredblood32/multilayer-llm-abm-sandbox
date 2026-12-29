"""Versioned, immutable float32 artifacts in the continuation transaction domain.

Only the owning store publishes. This resolver has weak live-array ownership;
it never retains query history. Legacy stores do not instantiate it.
"""
from __future__ import annotations

import hashlib
import sys
import weakref
from functools import wraps

import numpy as np

from .codecs import canonical_json_bytes
from .provider import StateIntegrityError

CHUNK_BYTES = 65536
FORMAT = 'embedding_matrix.v1'
REF_KIND = 'embedding_matrix_ref.v1'
DOMAIN = b'simulation.embedding_matrix.v1\x00'
SCHEMA = '''
CREATE TABLE embedding_artifacts (
    artifact_id TEXT PRIMARY KEY, format TEXT NOT NULL, dtype TEXT NOT NULL,
    rows INTEGER NOT NULL CHECK(rows>=0), columns INTEGER NOT NULL CHECK(columns>=0),
    storage_order TEXT NOT NULL, byte_length INTEGER NOT NULL CHECK(byte_length>=0),
    payload_sha256 TEXT NOT NULL, chunk_count INTEGER NOT NULL CHECK(chunk_count>=0),
    created_commit_sequence INTEGER NOT NULL);
CREATE TABLE embedding_artifact_chunks (
    artifact_id TEXT NOT NULL REFERENCES embedding_artifacts(artifact_id),
    ordinal INTEGER NOT NULL CHECK(ordinal>=0), payload BLOB NOT NULL,
    byte_length INTEGER NOT NULL CHECK(byte_length>0 AND byte_length<=65536),
    chunk_sha256 TEXT NOT NULL, PRIMARY KEY(artifact_id,ordinal),
    CHECK(typeof(payload)='blob' AND length(payload)=byte_length));
ALTER TABLE stages ADD COLUMN result_kind TEXT NOT NULL DEFAULT 'text'
    CHECK(result_kind IN ('text','embedding_matrix_ref.v1'));
ALTER TABLE stages ADD COLUMN embedding_artifact_id TEXT REFERENCES embedding_artifacts(artifact_id)
    CHECK((result_kind='text' AND embedding_artifact_id IS NULL) OR
          (result_kind='embedding_matrix_ref.v1' AND status='accepted' AND embedding_artifact_id IS NOT NULL));
CREATE TABLE snapshot_embedding_refs (
    snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
    artifact_id TEXT NOT NULL REFERENCES embedding_artifacts(artifact_id),
    PRIMARY KEY(snapshot_id,artifact_id));
'''


def fail(message):
    raise StateIntegrityError('Embedding artifact: ' + message)


def integrity_boundary(function):
    """Allocation/shape/SQLite failures must never enter provider repair loops."""
    @wraps(function)
    def checked(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except StateIntegrityError:
            raise
        except Exception as exc:
            raise StateIntegrityError(f'Embedding artifact {function.__name__} failed: {exc}') from exc
    return checked


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def header(shape, length):
    if (not isinstance(shape, list) or len(shape) != 2 or
            any(type(n) is not int or n < 0 for n in shape) or
            type(length) is not int or length < 0 or length > sys.maxsize or
            shape[0] * shape[1] * 4 != length or
            (0 in shape and shape != [0, 0])):
        fail('invalid shape/byte length')
    return dict(format=FORMAT, dtype='<f4', shape=shape, order='C', byte_length=length)


def validate_ref(ref):
    if (not isinstance(ref, dict) or set(ref) != {'kind','artifact_id','dtype','shape','order','byte_length'} or
            ref['kind'] != REF_KIND or ref['dtype'] != '<f4' or ref['order'] != 'C' or not _sha(ref['artifact_id'])):
        fail('invalid descriptor')
    return header(ref['shape'], ref['byte_length'])


def _identity(metadata):
    raw = canonical_json_bytes(metadata)
    return hashlib.sha256(DOMAIN + len(raw).to_bytes(8, 'big') + raw)


def _parts(array):
    view = memoryview(array.reshape(-1)).cast('B')
    for offset in range(0, len(view), CHUNK_BYTES):
        yield view[offset:offset + CHUNK_BYTES]


@integrity_boundary
def freeze(array):
    if sys.byteorder != 'little':
        fail('runtime byte order has not been qualified')
    if type(array) is not np.ndarray or array.ndim != 2 or array.dtype.kind != 'f' or array.dtype.itemsize != 4:
        fail('expected ordinary two-dimensional float32 array')
    metadata = header(list(array.shape), array.size * 4)
    if not np.isfinite(array).all():
        fail('nonfinite matrix')
    # bytes backing, rather than a writeable owner with its flag disabled.
    immutable = np.frombuffer(array.astype('<f4', copy=False).tobytes(order='C'), dtype='<f4').reshape(array.shape)
    identity, payload = _identity(metadata), hashlib.sha256()
    for part in _parts(immutable):
        identity.update(part); payload.update(part)
    ref = dict(kind=REF_KIND, artifact_id=identity.hexdigest(), dtype='<f4',
               shape=list(array.shape), order='C', byte_length=metadata['byte_length'])
    return ref, immutable, payload.hexdigest()


def validate_contract(contract):
    if (not isinstance(contract, dict) or set(contract) != {'parser_version','settings_fingerprint'} or
            contract['parser_version'] != 'embedding_parser.v1' or not _sha(contract['settings_fingerprint'])):
        fail('invalid accepted provenance contract')


def stage_digest(invocation_id, request_id, ref, contract):
    validate_contract(contract)
    return hashlib.sha256(b'simulation.embedding_stage.v1\x00' + canonical_json_bytes({
        'accepted_digest_version': 'embedding_stage.v1', 'invocation_id': invocation_id,
        'request_id': request_id, 'result_kind': REF_KIND, 'embedding_contract': contract,
        'accepted_return': ref})).hexdigest()


def validate_stage(row, accepted, validation, artifacts):
    if row['status'] != 'accepted' or row['embedding_artifact_id'] != accepted.get('artifact_id'):
        fail('stage ownership mismatch')
    contract = validation.get('embedding_contract')
    validate_contract(contract)
    if validation.get('accepted_digest_version') != 'embedding_stage.v1':
        fail('invalid accepted provenance contract')
    if validation.get('accepted_digest') != stage_digest(row['invocation_id'], row['request_id'], accepted, contract):
        fail('accepted stage checksum mismatch')
    artifacts.manifest(accepted)


def element_references(element):
    """References only at elements[*].retrieval_registry.indexes[*].embeddings_ref.

    Memory, Generator output, entries and other scientific data may contain
    identical-looking dictionaries. They have no artifact ownership semantics.
    Save and restore share this validator, including missing/invalid markers.
    """
    if not isinstance(element, dict):
        fail('invalid snapshot element')
    if 'retrieval_registry' not in element:
        return
    registry = element['retrieval_registry']
    if (not isinstance(registry, dict) or
            registry.get('schema_version') != 'pathway_retrieval_registry.v2' or
            not isinstance(registry.get('indexes'), list)):
        fail('invalid retrieval registry')
    for row in registry['indexes']:
        if (not isinstance(row, dict) or
                set(row) != {'index_key', 'entries', 'build_number', 'embeddings_ref'}):
            fail('invalid retrieval registry entry')
        ref = row['embeddings_ref']
        validate_ref(ref)
        yield ref


def references(value):
    """Collect decoded processor references using the same positions as capture."""
    found = {}
    elements = value.get('elements', [])
    if not isinstance(elements, (list, tuple)):
        fail('invalid snapshot elements')
    for element in elements:
        for ref in element_references(element):
            previous = found.setdefault(ref['artifact_id'], ref)
            if previous != ref: fail('conflicting descriptors')
    return found


class ArtifactResolver:
    def __init__(self, connection):
        self.conn = connection
        self.pool = weakref.WeakValueDictionary()
        self.handles = {}  # id -> (weakref, descriptor); no mutable-array identities
        self.pending = {}
        self.capture_refs = {}

    def clear(self):
        self.pool.clear(); self.handles.clear(); self.pending.clear(); self.capture_refs.clear()

    def _remember(self, ref, array):
        self._check_live(ref, array)
        key = id(array)
        def discard(weak):
            if self.handles.get(key, (None,))[0] is weak:
                self.handles.pop(key, None)
        self.handles[key] = (weakref.ref(array, discard), dict(ref, shape=list(ref['shape'])))
        self.pool[ref['artifact_id']] = array
        return array

    @staticmethod
    def _check_live(ref, array):
        # NumPy's bytes backing protects values, but a caller can still assign
        # .shape/.dtype on the ndarray itself. Never trust altered metadata.
        if (list(array.shape) != ref['shape'] or array.dtype.str != ref['dtype'] or
                array.nbytes != ref['byte_length'] or not array.flags.c_contiguous or array.flags.writeable):
            fail('live array metadata changed')

    def manifest(self, ref):
        expected = validate_ref(ref)
        row = self.conn.execute('SELECT * FROM embedding_artifacts WHERE artifact_id=?', (ref['artifact_id'],)).fetchone()
        if row is None: fail('missing manifest')
        observed = header([row['rows'],row['columns']], row['byte_length'])
        if (observed != expected or row['format'] != FORMAT or row['dtype'] != '<f4' or
                row['storage_order'] != 'C' or not _sha(row['payload_sha256']) or
                row['chunk_count'] != (ref['byte_length'] + CHUNK_BYTES - 1)//CHUNK_BYTES):
            fail('manifest/descriptor mismatch')
        return row

    @integrity_boundary
    def prepare(self, array):
        handle = self.handles.get(id(array))
        if handle is not None and handle[0]() is array:
            ref = dict(handle[1], shape=list(handle[1]['shape']))
            self._check_live(ref, array)
            return ref, array, None
        ref, immutable, payload_sha = freeze(array)
        existing = self.pool.get(ref['artifact_id'])
        pending = self.pending.get(ref['artifact_id'])
        if existing is None and pending is not None:
            existing = pending[1]
        if existing is not None:
            self._check_live(ref, existing)
            immutable = existing
        return ref, immutable, payload_sha

    @integrity_boundary
    def publish(self, conn, ref, array, payload_sha, sequence):
        self._check_live(ref, array)
        if conn.execute('SELECT 1 FROM embedding_artifacts WHERE artifact_id=?', (ref['artifact_id'],)).fetchone():
            row = self.manifest(ref)
            if payload_sha is not None and row['payload_sha256'] != payload_sha:
                fail('content identity conflict')
            if self.pool.get(ref['artifact_id']) is None:
                self.resolve(ref)  # Existing cold contents must be verified before reuse.
            return
        if payload_sha is None:
            payload_sha = hashlib.sha256(memoryview(array.reshape(-1)).cast('B')).hexdigest()
        validate_ref(ref)
        conn.execute('INSERT INTO embedding_artifacts VALUES (?,?,?,?,?,?,?,?,?,?)',
                     (ref['artifact_id'],FORMAT,'<f4',*ref['shape'],'C',ref['byte_length'],payload_sha,
                      (ref['byte_length']+CHUNK_BYTES-1)//CHUNK_BYTES,sequence))
        for ordinal, part in enumerate(_parts(array)):
            conn.execute('INSERT INTO embedding_artifact_chunks VALUES (?,?,?,?,?)',
                         (ref['artifact_id'],ordinal,part,len(part),hashlib.sha256(part).hexdigest()))

    @integrity_boundary
    def resolve(self, ref, *, fresh=False, materialize=True):
        if sys.byteorder != 'little':
            fail('runtime byte order has not been qualified')
        row = self.manifest(ref)
        existing = self.pool.get(ref['artifact_id'])
        if existing is not None and materialize:
            self._check_live(ref, existing)
            if not fresh: return existing
        # Check physical extent before allocating an untrusted declared length.
        extent = self.conn.execute('SELECT COUNT(*),COALESCE(SUM(byte_length),0) FROM embedding_artifact_chunks WHERE artifact_id=?',
                                   (ref['artifact_id'],)).fetchone()
        if tuple(extent) != (row['chunk_count'], ref['byte_length']): fail('chunk extent mismatch')
        identity, payload = _identity(validate_ref(ref)), hashlib.sha256()
        buffer = bytearray() if materialize and existing is None else None
        count = total = 0
        for chunk in self.conn.execute('SELECT * FROM embedding_artifact_chunks WHERE artifact_id=? ORDER BY ordinal', (ref['artifact_id'],)):
            data = chunk['payload']
            expected_size = min(CHUNK_BYTES, ref['byte_length'] - total)
            if (not isinstance(data, bytes) or chunk['ordinal'] != count or len(data) != expected_size or
                    chunk['byte_length'] != len(data) or hashlib.sha256(data).hexdigest() != chunk['chunk_sha256']):
                fail('chunk order/length/checksum mismatch')
            if not np.isfinite(np.frombuffer(data, dtype='<f4')).all(): fail('nonfinite stored matrix')
            identity.update(data); payload.update(data)
            if buffer is not None: buffer.extend(data)
            total += len(data); count += 1
        if count != row['chunk_count'] or total != ref['byte_length'] or payload.hexdigest() != row['payload_sha256'] or identity.hexdigest() != ref['artifact_id']:
            fail('aggregate checksum mismatch')
        if not materialize: return None
        if existing is not None: return existing
        array = np.frombuffer(bytes(buffer), dtype='<f4').reshape(ref['shape'])
        return self._remember(ref, array)

    def capture(self, array):
        ref, immutable, payload_sha = self.prepare(array)
        private_ref = dict(ref, shape=list(ref['shape']))
        self.pending[ref['artifact_id']] = (private_ref, immutable, payload_sha)
        self.capture_refs[ref['artifact_id']] = private_ref
        return ref, immutable

    def publish_capture(self, conn, sequence):
        for ref, array, payload_sha in self.pending.values():
            self.publish(conn, ref, array, payload_sha, sequence)

    def finish_capture(self, committed):
        if committed:
            for ref, array, _ in self.pending.values(): self._remember(ref, array)
        self.pending.clear(); self.capture_refs.clear()

    def verify_snapshot(self, snapshot_id, payload, *, materialize=False):
        refs = references(payload)
        owned = {row[0] for row in self.conn.execute('SELECT artifact_id FROM snapshot_embedding_refs WHERE snapshot_id=?', (snapshot_id,))}
        if owned != set(refs): fail('snapshot ownership mismatch')
        # Hold the restored matrices until registry installation; query-only
        # backup verification streams hashes and never fills this mapping.
        return {key: self.resolve(ref, fresh=True, materialize=materialize) for key, ref in refs.items()}
