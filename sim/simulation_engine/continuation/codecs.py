"""Versioned lossless codecs for Simulation continuation state.

Scientific checkpoint state must round-trip exactly: ``1`` and ``"1"`` stay
distinct, tuple occupancy keys stay tuples, graph attribute dicts keep their
value types, and RNG states (``random.Random`` / ``numpy.random.RandomState``
bit generators) restore to identically-sequenced generators. The report
normalizer is deliberately NOT used here: it is a lossy display codec.

The envelope is a tagged JSON document. Every value that is not natively JSON
carries an explicit type tag so decode fails closed on unknown tags (no
silent best-effort coercion). Digests are computed over canonical bytes so
prepared-request equality checks are stable across processes.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any
from .provider import StateIntegrityError

CODEC_SCHEMA_VERSION = "simulation_continuation_codec.v1"


class CodecError(StateIntegrityError):
    """A typed value could not be encoded or decoded; never coerce silently."""


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def digest_value(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def encode_value(value: Any) -> Any:
    """Encode one typed value into a JSON-safe tagged structure."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return {"__t": "int", "v": value} if _needs_tag(value) else value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return {"__t": "float_special", "v": repr(value)}
        return value
    if isinstance(value, list):
        return [encode_value(item) for item in value]
    if isinstance(value, tuple):
        return {"__t": "tuple", "v": [encode_value(item) for item in value]}
    if isinstance(value, set):
        return {"__t": "set", "v": [encode_value(item) for item in _stable_sorted(value)]}
    if isinstance(value, frozenset):
        return {
            "__t": "frozenset",
            "v": [encode_value(item) for item in _stable_sorted(value)],
        }
    if isinstance(value, dict):
        return {
            "__t": "dict",
            "k": [_encode_key(key) for key in value.keys()],
            "v": [encode_value(item) for item in value.values()],
        }
    if isinstance(value, random.Random):
        # Full ``random.getstate()`` triple: (version, internal state tuple,
        # cached gaussian). Dropping the gaussian cache silently changes the
        # next random() draws after restore.
        version, internal, gauss_next = value.getstate()
        return {
            "__t": "py_random",
            "version": int(version),
            "v": [int(part) for part in internal],
            "gauss_next": gauss_next,
        }
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy is a hard dependency of the engine
        np = None
    if np is not None:
        if isinstance(value, np.random.RandomState):
            # The default state tuple (kind, uint32 key array, pos, has_gauss,
            # cached_gaussian) is stable across numpy 1.x/2.x and preserves
            # the cached gaussian draw; ``internal=`` kwargs are not portable.
            kind, key, pos, has_gauss, cached = value.get_state()
            return {
                "__t": "np_randomstate",
                "kind": str(kind),
                "key": [int(part) for part in key],
                "pos": int(pos),
                "has_gauss": int(has_gauss),
                "cached_gaussian": float(cached),
            }
        if isinstance(value, np.random.Generator):
            state = value.bit_generator.state
            return {"__t": "np_generator", "bt": type(value.bit_generator).__name__, "v": encode_value(state)}
        if isinstance(value, np.integer):
            return {"__t": "int", "v": int(value)}
        if isinstance(value, np.floating):
            return encode_value(float(value))
        if isinstance(value, np.ndarray):
            if value.dtype == object:
                return {
                    "__t": "ndarray_object",
                    "s": list(value.shape),
                    "v": [encode_value(item) for item in value.ravel().tolist()],
                }
            return {
                "__t": "ndarray",
                "s": list(value.shape),
                "d": value.dtype.str,
                "v": encode_value(value.tolist()),
            }
    raise CodecError(f"Unsupported checkpoint value type: {type(value).__name__}")


def decode_value(encoded: Any, text_pool: dict[str, str] | None = None) -> Any:
    """Decode one tagged structure back into the exact typed value."""
    if type(encoded) is str and text_pool is not None:
        return text_pool.setdefault(encoded, encoded)
    if encoded is None or isinstance(encoded, (bool, str, int, float)):
        return encoded
    if isinstance(encoded, list):
        return [decode_value(item, text_pool) for item in encoded]
    if isinstance(encoded, dict):
        tag = encoded.get("__t")
        if tag is None:
            result = {}
            for key, value in encoded.items():
                if text_pool is not None and type(key) is str:
                    key = text_pool.setdefault(key, key)
                result[key] = decode_value(value, text_pool)
            return result
        if tag == "int":
            value = encoded.get("v")
            if isinstance(value, bool) or not isinstance(value, int):
                raise CodecError("int tag requires an integer value")
            return value
        if tag == "float_special":
            return float(encoded["v"])
        if tag == "tuple":
            return tuple(decode_value(item, text_pool) for item in encoded["v"])
        if tag == "set":
            return {decode_value(item, text_pool) for item in encoded["v"]}
        if tag == "frozenset":
            return frozenset(decode_value(item, text_pool) for item in encoded["v"])
        if tag == "dict":
            keys = [decode_value(raw, text_pool) for raw in encoded["k"]]
            values = [decode_value(item, text_pool) for item in encoded["v"]]
            if len(keys) != len(values):
                raise CodecError("dict tag key/value count mismatch")
            return dict(zip(keys, values))
        if tag == "py_random":
            restored = random.Random()
            gauss = encoded.get("gauss_next")
            if gauss is not None and not isinstance(gauss, float):
                gauss = float(gauss)
            restored.setstate(
                (
                    int(encoded.get("version", 3)),
                    tuple(int(part) for part in encoded["v"]),
                    gauss,
                )
            )
            return restored
        if tag in ("np_randomstate", "np_generator", "ndarray", "ndarray_object"):
            import numpy as np

            if tag == "np_randomstate":
                restored = np.random.RandomState()
                restored.set_state(
                    (
                        str(encoded["kind"]),
                        np.array([int(part) for part in encoded["key"]], dtype=np.uint32),
                        int(encoded["pos"]),
                        int(encoded["has_gauss"]),
                        float(encoded["cached_gaussian"]),
                    )
                )
                return restored
            if tag == "np_generator":
                factory = getattr(np.random, encoded["bt"], None)
                if factory is None:
                    raise CodecError(f"Unknown numpy bit generator: {encoded['bt']}")
                bit_generator = factory()
                bit_generator.state = decode_value(encoded["v"])
                return np.random.Generator(bit_generator)
            shape = tuple(int(side) for side in encoded["s"])
            if tag == "ndarray":
                flat = decode_value(encoded["v"])
                return np.array(flat, dtype=np.dtype(encoded["d"])).reshape(shape)
            flat = [decode_value(item, text_pool) for item in encoded["v"]]
            array = np.empty(len(flat), dtype=object)
            for index, item in enumerate(flat):
                array[index] = item
            return array.reshape(shape)
        raise CodecError(f"Unknown codec tag: {tag!r}")
    raise CodecError(f"Unsupported encoded value: {type(encoded).__name__}")


def encode_state(payload: Any) -> dict[str, Any]:
    """Wrap an encoded payload with the codec schema version."""
    encoded = encode_value(payload)
    return {
        "schema_version": CODEC_SCHEMA_VERSION,
        "payload": encoded,
        "digest": digest_value(encoded),
    }


def decode_state(envelope: Any) -> Any:
    """Validate and decode an encoded-state envelope; fail closed on mismatch."""
    try:
        if not isinstance(envelope, dict) or envelope.get("schema_version") != CODEC_SCHEMA_VERSION:
            raise CodecError("Unsupported continuation state codec schema")
        payload = envelope["payload"]
        if digest_value(payload) != envelope.get("digest"):
            raise CodecError("Continuation state digest mismatch")
        return decode_value(payload)
    except CodecError:
        raise
    except Exception as exc:
        raise CodecError(f"Invalid continuation state envelope: {exc}") from exc


def _needs_tag(value: int) -> bool:
    # Python bools are ints; true ints encode as plain JSON numbers. The tag
    # exists for large integers beyond float-safe JSON round-trips in other
    # readers; json round-trips Python ints exactly, so plain is sufficient.
    return False


def _stable_sorted(values: Any) -> list[Any]:
    def sort_key(item: Any) -> tuple[str, str]:
        encoded = encode_value(item)
        try:
            canonical = canonical_json_bytes(encoded)
        except (TypeError, ValueError) as exc:
            raise CodecError(f"Set member is not canonically encodable: {exc}") from exc
        return (type(item).__name__, canonical.decode("utf-8"))

    return sorted(values, key=sort_key)


def _encode_key(key: Any) -> Any:
    # JSON object keys must be strings; non-string keys travel as tagged values.
    if isinstance(key, str):
        return key
    return encode_value(key)


__all__ = [
    "CODEC_SCHEMA_VERSION",
    "CodecError",
    "canonical_json_bytes",
    "decode_state",
    "decode_value",
    "digest_value",
    "encode_state",
    "encode_value",
]
