"""Lossless typed codec tests: exact JSON typing, tuples, sets and RNG."""

from __future__ import annotations

import random

import numpy as np
import pytest

from simulation_engine.continuation.codecs import (
    CodecError,
    decode_state,
    digest_value,
    encode_state,
    encode_value,
    decode_value,
)


def test_int_and_str_ids_stay_distinct() -> None:
    payload = {"ids": [1, "1", True, None, 1.5]}
    envelope = encode_state(payload)
    restored = decode_state(envelope)
    assert restored == payload
    # Exact typing across the boundary: 1 never aliases "1".
    assert [type(item) for item in restored["ids"]] == [
        int,
        str,
        bool,
        type(None),
        float,
    ]


def test_tuple_occupancy_keys_round_trip() -> None:
    payload = {(1, 2): ["agent-a"], (3, 4): []}
    restored = decode_state(encode_state(payload))
    assert restored == payload
    assert all(isinstance(key, tuple) for key in restored)


def test_sets_and_frozensets_round_trip() -> None:
    payload = {"s": {3, 1, 2}, "f": frozenset({"x", "y"})}
    restored = decode_state(encode_state(payload))
    assert restored["s"] == {1, 2, 3}
    assert isinstance(restored["f"], frozenset)


def test_python_random_gaussian_cache_is_preserved() -> None:
    rng = random.Random(1234)
    rng.gauss(0.0, 1.0)  # populate the cached gaussian pair
    restored = decode_value(encode_value(rng))
    assert rng.random() == restored.random()
    assert rng.gauss(0.0, 1.0) == restored.gauss(0.0, 1.0)


def test_numpy_randomstate_full_state_round_trip() -> None:
    state = np.random.RandomState(7)
    state.standard_normal()  # cached gaussian in the MT19937 state
    restored = decode_value(encode_value(state))
    assert state.random() == restored.random()
    assert state.standard_normal() == restored.standard_normal()


def test_numpy_generator_round_trip() -> None:
    generator = np.random.default_rng(11)
    generator.standard_normal(3)
    restored = decode_value(encode_value(generator))
    assert generator.random() == restored.random()


def test_digest_mismatch_fails_closed() -> None:
    envelope = encode_state({"a": 1})
    envelope["payload"]["a"] = 999
    with pytest.raises(CodecError, match="digest"):
        decode_state(envelope)


def test_unknown_tag_fails_closed() -> None:
    with pytest.raises(CodecError, match="Unknown codec tag"):
        decode_value({"__t": "quantum_state", "v": 1})


def test_dict_key_types_are_preserved() -> None:
    payload = {"1": "string-key", 1: "int-key"}
    restored = decode_state(encode_state(payload))
    assert restored["1"] == "string-key"
    assert restored[1] == "int-key"


def test_canonical_digest_is_stable_across_calls() -> None:
    payload = {"b": (1, 2), "a": {"x": [1, "1"]}}
    assert digest_value(payload) == digest_value(payload)
    # Decode is the exact inverse of encode, byte-for-byte canonical.
    restored = decode_value(encode_value(payload))
    assert digest_value(restored) == digest_value(payload)


def test_unsupported_scientific_type_fails_closed() -> None:
    class Opaque:
        pass

    with pytest.raises(CodecError, match="Unsupported checkpoint value type"):
        encode_value(Opaque())


@pytest.mark.parametrize('kind', [np.random.MT19937, np.random.Philox, np.random.SFC64])
def test_nondefault_numpy_generator_preserves_typed_state(kind):
    original = np.random.Generator(kind(13))
    original.standard_normal(3)
    restored = decode_state(encode_state(original))
    assert type(restored.bit_generator) is kind
    assert np.array_equal(original.random(30), restored.random(30))
