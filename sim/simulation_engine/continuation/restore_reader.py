"""Read a checked chunk graph into an exclusively owned processor payload."""
from __future__ import annotations

import hashlib
import io
from itertools import zip_longest

from .backup_verify import StreamingReader, string_parts
from .chunks import _json_load
from .codecs import CODEC_SCHEMA_VERSION, CodecError, decode_value


class RestoreReader(StreamingReader):
    def load_payload(self, root):
        try:
            header = self.parsed(root, "root")
            key = "descriptor_state_digest" if self.format == "chunked_v2" else "logical_state_digest"
            if not isinstance(header, dict) or set(header) != {"format", "codec", "value", key}:
                raise CodecError("Invalid checkpoint root shape")
            if header["format"] != self.format or header["codec"] != CODEC_SCHEMA_VERSION:
                raise CodecError("Unsupported checkpoint graph format")
            digest = hashlib.sha256()
            self.stream(header["value"], digest.update)
            digest.update(b"\n")
            if digest.hexdigest() != header[key]:
                raise CodecError("Checkpoint logical-state checksum mismatch")
            # Only the returned scientific strings outlive this decode. An
            # integrity exception may keep these stack frames in a traceback.
            text_pool = {}
            try:
                return self.typed(header["value"], text_pool)
            finally:
                text_pool.clear()
        except CodecError:
            raise
        except Exception as exc:
            raise CodecError(f"Checkpoint graph restore failed: {exc}") from exc

    def items(self, digest, text_pool):
        kind, _ = self.node(digest)
        if kind == "array":
            for child in self.sequence_refs(self.parsed(digest)):
                yield self.typed(child, text_pool)
        else:
            # Inline codec values may contain a whole small sequence.
            for item in self.encoded(digest):
                yield decode_value(item, text_pool)

    def typed(self, digest, text_pool):
        # The canonical walk validated node shapes, depth and reference cycles
        # inside the same SQLite read transaction. Never intern mutable results.
        kind, _ = self.node(digest)
        if kind == "value":
            return decode_value(self.parsed(digest), text_pool)
        if kind == "array":
            return list(self.items(digest, text_pool))
        body = self.parsed(digest)
        if kind == "string":
            fragments = (self.node(child, "fragment")[1] for child in self.sequence_refs(body))
            with io.StringIO() as output:
                for part in string_parts(fragments):
                    output.write(_json_load(b'"' + part + b'"'))
                return decode_value(output.getvalue(), text_pool)
        if kind != "object":
            raise CodecError(f"Unexpected checkpoint node kind: {kind}")
        fields = dict(zip(body["keys"], body["refs"], strict=True))
        tag = self.encoded(fields["__t"]) if "__t" in fields else None
        if tag is None:
            return {decode_value(name, text_pool): self.typed(child, text_pool) for name, child in fields.items()}
        if tag == "dict":
            missing = object()
            result = {}
            for name, item in zip_longest(self.items(fields["k"], text_pool), self.items(fields["v"], text_pool), fillvalue=missing):
                if name is missing or item is missing:
                    raise CodecError("dict tag key/value count mismatch")
                result[name] = item
            return result
        if tag in ("tuple", "set", "frozenset"):
            factory = {"tuple": tuple, "set": set, "frozenset": frozenset}[tag]
            return factory(self.items(fields["v"], text_pool))
        if tag in {"ndarray", "ndarray_object"}:
            import numpy as np
            values = fields["v"]
            if self.node(values)[0] == "array":
                # The digest walk checked count against every reference. Allocate
                # from the stored extent, never an untrusted requested shape.
                count = self.parsed(values)["count"]
                items = self.items(values, text_pool if tag == "ndarray_object" else None)
                shape = tuple(int(n) for n in self.encoded(fields["s"]))
                if tag == "ndarray_object":
                    array = np.empty(count, dtype=object)
                    for index, item in enumerate(items):
                        array[index] = item
                    return array.reshape(shape)
                dtype = np.dtype(self.encoded(fields["d"]))
                if count == 0:
                    return np.empty(0, dtype=dtype).reshape(shape)
                if dtype.kind in "biufc" and dtype.subdtype is None:
                    first = np.asarray(next(items), dtype=dtype)
                    array = np.empty((count, *first.shape), dtype=dtype)
                    array[0] = first
                    for index, item in enumerate(items, 1):
                        row = np.asarray(item, dtype=dtype)
                        if row.shape != first.shape:
                            raise CodecError("Inconsistent array dimensions")
                        array[index] = row
                    return array.reshape(shape)
        # Scalar tags, RNGs and exceptional NumPy dtypes use the codec oracle.
        return decode_value(self.encoded(digest), text_pool)

