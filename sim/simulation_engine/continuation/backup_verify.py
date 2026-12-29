"""Logical verification of one closed SQLite backup without reconstructing the world."""
import codecs
from dataclasses import dataclass
import hashlib
import re

from .chunks import BRANCH_REFS, MAX_NODE_BYTES, Reader, _json_load
from .codecs import CODEC_SCHEMA_VERSION, CodecError, canonical_json_bytes
from .embedding_artifacts import ArtifactResolver, fail, validate_ref


@dataclass(frozen=True, slots=True)
class Link:
    digest: str


_JSON_STRING_TOKEN = re.compile(r'[^"\\\x00-\x1f]+|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})')
_UNKNOWN = object()


def string_parts(fragments):
    """Canonical escaped UTF-8, carrying incomplete characters/escapes between pages."""
    decoder = codecs.getincrementaldecoder("utf8")()
    pending = ""
    for fragment in fragments:
        data = pending + decoder.decode(fragment)
        end = 0
        safe = 0
        while end < len(data):
            token = _JSON_STRING_TOKEN.match(data, end)
            if token is None:
                break
            start, end = token.span()
            # A UTF-16 high surrogate can pair with a low surrogate in the next page.
            if not (data.startswith("\\u", start) and data[start+2:start+4].lower() in
                    {"d8", "d9", "da", "db"}):
                safe = end
        pending = data[safe:]
        if len(pending) > 11:
            raise CodecError("Invalid checkpoint node JSON in string")
        if safe:
            value = _json_load('"' + data[:safe] + '"')
            yield canonical_json_bytes(value)[1:-2]
    value = _json_load('"' + pending + decoder.decode(b"", final=True) + '"')
    yield canonical_json_bytes(value)[1:-2]


class StreamingReader(Reader):
    # Reject corrupt oversized cells before sqlite3 allocates their payload in Python.
    node_query = (f"SELECT kind, CASE WHEN typeof(canonical_payload)='blob' AND "
                  f"length(canonical_payload)<={MAX_NODE_BYTES} THEN canonical_payload END "
                  "AS canonical_payload, byte_count FROM checkpoint_nodes WHERE hash=?")

    def stream(self, digest, write, depth=0):
        if depth > 200 or digest in self.active:
            raise CodecError("Cyclic or over-deep checkpoint graph")
        self.active.add(digest)
        try:
            kind, _ = self.node(digest)
            value = self.parsed(digest)
            if kind == "value":
                write(canonical_json_bytes(value)[:-1])
            elif kind == "array":
                write(b"[")
                for i, child in enumerate(self.sequence_refs(value)):
                    if i:
                        write(b",")
                    self.stream(child, write, depth + 1)
                write(b"]")
            elif kind == "string":
                write(b'"')
                fragments = (self.node(child, "fragment")[1] for child in self.sequence_refs(value))
                for part in string_parts(fragments):
                    write(part)
                write(b'"')
            elif kind == "object":
                if not isinstance(value, dict) or set(value) != {"keys", "refs"}:
                    raise CodecError("Invalid checkpoint object")
                keys, refs = value["keys"], value["refs"]
                if not isinstance(keys, list) or not isinstance(refs, list) or len(keys) != len(refs) or len(keys) > BRANCH_REFS:
                    raise CodecError("Invalid checkpoint object fields")
                if any(not isinstance(k, str) for k in keys) or keys != sorted(set(keys)):
                    raise CodecError("Invalid checkpoint object key order")
                write(b"{")
                for i, (key, child) in enumerate(zip(keys, refs)):
                    if i:
                        write(b",")
                    write(canonical_json_bytes(key)[:-1] + b":")
                    self.stream(child, write, depth + 1)
                write(b"}")
            else:
                raise CodecError(f"Unexpected checkpoint node kind: {kind}")
        finally:
            self.active.remove(digest)


class BackupVerifier(StreamingReader):
    def __init__(self, connection, checkpoint_format):
        super().__init__(connection, checkpoint_format)
        self.verified = set()
        self.artifacts = ArtifactResolver(connection) if checkpoint_format == "chunked_v2" else None
        self.matrices = set()

    def _valid_node_bytes(self, digest, kind, payload, byte_count):
        key = bytes.fromhex(digest)
        if key in self.verified:
            return True  # This private, closed copy is immutable throughout verification.
        if not super()._valid_node_bytes(digest, kind, payload, byte_count):
            return False
        self.verified.add(key)
        return True

    # Only used after the complete structural/digest walk. Links refer to stored nodes;
    # inline JSON from a value node travels directly, including whole small registries.
    def _view(self, value):
        if isinstance(value, Link):
            kind, _ = self.node(value.digest)
            body = self.parsed(value.digest)
            if kind == "object":
                return dict(zip(body["keys"], map(Link, body["refs"])))
            if kind == "value":
                return body
        return value

    def _short_scalar(self, value):
        value = self._view(value)
        if isinstance(value, Link) and self.node(value.digest)[0] == "string":
            parts = (self.node(c, "fragment")[1] for c in self.sequence_refs(self.parsed(value.digest)))
            data = bytearray(b'"')
            for piece in string_parts(parts):
                data.extend(piece)
                if len(data) > 512:  # All selected field names and descriptor strings fit.
                    return _UNKNOWN
            return _json_load(bytes(data) + b'"')
        if isinstance(value, dict) and self._short_scalar(value.get("__t")) == "int":
            number = self._view(value.get("v"))
            if type(number) is not int:
                raise CodecError("int tag requires an integer value")
            return number
        return value

    def _items(self, value, error, *, tuple_ok=False):
        value = self._view(value)
        if tuple_ok and isinstance(value, dict) and self._short_scalar(value.get("__t")) == "tuple":
            value = self._view(value["v"])
        if isinstance(value, list):
            return iter(value)
        if isinstance(value, Link) and self.node(value.digest)[0] == "array":
            return map(Link, self.sequence_refs(self.parsed(value.digest)))
        fail(error)

    def _fields(self, value, names, error, *, exact=False):
        obj = self._view(value)
        if not isinstance(obj, dict):
            fail(error)
        tag = self._short_scalar(obj.get("__t"))
        if tag == "dict":
            pairs = zip(self._items(obj["k"], error), self._items(obj["v"], error), strict=True)
        elif tag is None:
            pairs = obj.items()
        else:
            fail(error)
        found = {}
        for key, child in pairs:
            key = self._short_scalar(key)
            if isinstance(key, str) and key in names:
                found[key] = child
            elif exact:
                fail(error)
        if exact and set(found) != names:
            fail(error)
        return found

    def _descriptor(self, value):
        error = "invalid descriptor"
        fields = self._fields(value, {"kind", "artifact_id", "dtype", "shape", "order", "byte_length"},
                              error, exact=True)
        shape = []
        for side in self._items(fields.pop("shape"), error):
            if len(shape) == 2:
                fail(error)
            shape.append(self._short_scalar(side))
        ref = {key: self._short_scalar(item) for key, item in fields.items()}
        ref["shape"] = shape
        validate_ref(ref)
        return ref

    def check_matrix(self, ref):
        key = ref["artifact_id"]
        if key in self.matrices:
            self.artifacts.manifest(ref)
        else:
            self.artifacts.resolve(ref, fresh=True, materialize=False)
            self.matrices.add(key)

    def _check_embeddings(self, snapshot_id, root):
        found = {}
        payload = self._fields(root, {"elements"}, "invalid snapshot payload")
        for element in self._items(payload.get("elements", []), "invalid snapshot elements", tuple_ok=True):
            fields = self._fields(element, {"retrieval_registry"}, "invalid snapshot element")
            if "retrieval_registry" not in fields:
                continue
            error = "invalid retrieval registry"
            registry = self._fields(fields["retrieval_registry"], {"schema_version", "indexes"}, error)
            if self._short_scalar(registry.get("schema_version")) != "pathway_retrieval_registry.v2":
                fail(error)
            for row in self._items(registry.get("indexes"), error):
                fields = self._fields(row, {"index_key", "entries", "build_number", "embeddings_ref"},
                                      "invalid retrieval registry entry", exact=True)
                ref = self._descriptor(fields["embeddings_ref"])
                if found.setdefault(ref["artifact_id"], ref) != ref:
                    fail("conflicting descriptors")
        owned = {r[0] for r in self.conn.execute(
            "SELECT artifact_id FROM snapshot_embedding_refs WHERE snapshot_id=?", (snapshot_id,))}
        if owned != set(found):
            fail("snapshot ownership mismatch")
        for ref in found.values():
            self.check_matrix(ref)

    def verify(self, snapshot_id, root):
        try:
            value = self.parsed(root, "root")
            key = "descriptor_state_digest" if self.artifacts else "logical_state_digest"
            if not isinstance(value, dict) or set(value) != {"format", "codec", "value", key}:
                raise CodecError("Invalid checkpoint root shape")
            if value["format"] != self.format or value["codec"] != CODEC_SCHEMA_VERSION:
                raise CodecError("Unsupported checkpoint graph format")
            digest = hashlib.sha256()
            self.stream(value["value"], digest.update)
            digest.update(b"\n")
            if digest.hexdigest() != value[key]:
                raise CodecError("Checkpoint logical-state checksum mismatch")
            if self.artifacts:
                self._check_embeddings(snapshot_id, Link(value["value"]))
        except Exception as exc:
            raise CodecError(f"Checkpoint backup verification failed: {exc}") from exc
