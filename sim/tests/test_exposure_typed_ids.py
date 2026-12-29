from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import pytest

from simulation_engine.runtime.exposure_backend import (
    AudienceRef,
    ExposureValidationError,
    build_exposure_source_signature,
    compile_exposure_design,
    exposure_source_signature_matches,
    index_exposure_entries,
    normalize_agent_exposures,
    normalize_exposure_policies,
)


def _combined_agents(*, reverse: bool = False) -> dict[object, dict]:
    rows = [
        (1, {"id": "viewer-int", "agent_type": "public", "profile": {}}),
        (
            "1",
            {
                "id": "viewer-string",
                "agent_type": "privileged",
                "profile": {},
            },
        ),
        (
            2,
            {
                "id": "owner-int",
                "agent_type": "account",
                "profile": {"secret": "INT-OWNER-SECRET"},
            },
        ),
        (
            "2",
            {
                "id": "owner-string",
                "agent_type": "account",
                "profile": {"secret": "STRING-OWNER-SECRET"},
            },
        ),
    ]
    return dict(reversed(rows) if reverse else rows)


def _combined_signaling() -> list[dict]:
    return [
        {
            "element_id": 1,
            "element_type": "Agent",
            "element_connections": [
                {"element_id": 2, "element_type": "Agent"}
            ],
        }
    ]


def _compile_combined(viewer_type: str, *, reverse: bool = False):
    return compile_exposure_design(
        agent_descriptors=_combined_agents(reverse=reverse),
        generator_descriptors={},
        signaling_payload_batch=_combined_signaling(),
        policies=[
            {
                "owner_agent_type": "account",
                "viewer": {"kind": "agent_type", "ref": viewer_type},
                "fields": ["secret"],
            }
        ],
    )


def test_canonical_integer_and_string_agent_ids_remain_distinct() -> None:
    compilation = compile_exposure_design(
        agent_descriptors={
            "integer": {"id": 1, "agent_type": "kind", "profile": {}},
            "string": {"id": "1", "agent_type": "kind", "profile": {}},
        },
        generator_descriptors={},
        signaling_payload_batch=[],
        policies=[],
    )

    assert compilation.exposures_for_agent(1) == {}
    assert compilation.exposures_for_agent("1") == {}
    assert {
        (type(entry["owner_id"]), entry["owner_id"])
        for entry in compilation.serialized_exposure_entries()
    } == {(int, 1), (str, "1")}
    with pytest.raises(ExposureValidationError, match="only when every owner id"):
        compilation.serialized_exposures_by_agent()


def test_exact_alias_collision_is_rejected_instead_of_overwritten() -> None:
    with pytest.raises(ExposureValidationError, match="resolves to multiple"):
        compile_exposure_design(
            agent_descriptors={
                "shared": {
                    "id": "agent-a",
                    "agent_type": "kind",
                    "profile": {},
                },
                "other": {
                    "id": "shared",
                    "agent_type": "kind",
                    "profile": {},
                },
            },
            generator_descriptors={},
            signaling_payload_batch=[],
            policies=[],
        )

    with pytest.raises(ExposureValidationError, match="resolves to multiple"):
        compile_exposure_design(
            agent_descriptors={},
            generator_descriptors={
                "shared": {"id": "generator-a"},
                "other": {"id": "shared"},
            },
            signaling_payload_batch=[],
            policies=[],
        )


def test_combined_wrong_viewer_and_owner_case_exposes_nothing() -> None:
    compilation = _compile_combined("privileged")

    edge = compilation.signaling_payload_batch[0]["element_connections"][0]
    assert edge == {"element_id": 2, "element_type": "Agent"}


def test_exact_public_policy_attaches_integer_alias_owner() -> None:
    compilation = _compile_combined("public")

    exposure = compilation.signaling_payload_batch[0]["element_connections"][0][
        "target_exposure"
    ]
    assert exposure["owner_id"] == "owner-int"
    assert exposure["viewer"] == {"kind": "agent_type", "ref": "public"}
    assert exposure["values"] == {"secret": "INT-OWNER-SECRET"}


def test_typed_resolution_is_independent_of_descriptor_order() -> None:
    for viewer_type in ("privileged", "public"):
        forward = _compile_combined(viewer_type)
        reverse = _compile_combined(viewer_type, reverse=True)
        assert reverse.signaling_payload_batch == forward.signaling_payload_batch


def test_integer_and_string_generator_audiences_are_distinct() -> None:
    with pytest.raises(ExposureValidationError, match="must be a non-empty string"):
        AudienceRef("agent_type", 1)

    compilation = compile_exposure_design(
        agent_descriptors={
            "owner": {
                "id": "owner",
                "agent_type": "account",
                "profile": {"secret": "VALUE"},
            }
        },
        generator_descriptors={
            "integer": {"id": 1},
            "string": {"id": "1"},
        },
        signaling_payload_batch=[
            {
                "element_id": 1,
                "element_type": "Generator",
                "element_connections": [
                    {"element_id": "owner", "element_type": "Agent"}
                ],
            },
            {
                "element_id": "1",
                "element_type": "Generator",
                "element_connections": [
                    {"element_id": "owner", "element_type": "Agent"}
                ],
            },
        ],
        policies=[
            {
                "owner_agent_type": "account",
                "viewer": {"kind": "generator_id", "ref": 1},
                "fields": ["secret"],
            },
            {
                "owner_agent_type": "account",
                "viewer": {"kind": "generator_id", "ref": "1"},
                "fields": ["secret"],
            },
        ],
    )

    int_exposure = compilation.signaling_payload_batch[0]["element_connections"][0][
        "target_exposure"
    ]
    str_exposure = compilation.signaling_payload_batch[1]["element_connections"][0][
        "target_exposure"
    ]
    assert int_exposure["viewer"]["ref"] == 1
    assert type(int_exposure["viewer"]["ref"]) is int
    assert str_exposure["viewer"]["ref"] == "1"
    assert type(str_exposure["viewer"]["ref"]) is str
    assert AudienceRef("generator_id", 1).key != AudienceRef(
        "generator_id", "1"
    ).key
    assert AudienceRef("generator_id", 1) != AudienceRef("generator_id", 1.0)


def test_source_element_type_selects_agent_or_generator_registry() -> None:
    compilation = compile_exposure_design(
        agent_descriptors={
            "agent": {
                "id": 1,
                "agent_type": "agent-viewer",
                "profile": {},
            },
            "owner": {
                "id": 2,
                "agent_type": "owner",
                "profile": {"agent": "A", "generator": "G"},
            },
        },
        generator_descriptors={"generator": {"id": 1}},
        signaling_payload_batch=[
            {
                "element_id": 1,
                "element_type": "Agent",
                "element_connections": [
                    {"element_id": 2, "element_type": "Agent"}
                ],
            },
            {
                "element_id": 1,
                "element_type": "Generator",
                "element_connections": [
                    {"element_id": 2, "element_type": "Agent"}
                ],
            },
        ],
        policies=[
            {
                "owner_agent_type": "owner",
                "viewer": {"kind": "agent_type", "ref": "agent-viewer"},
                "fields": ["agent"],
            },
            {
                "owner_agent_type": "owner",
                "viewer": {"kind": "generator_id", "ref": 1},
                "fields": ["generator"],
            },
        ],
    )

    agent_values = compilation.signaling_payload_batch[0]["element_connections"][0][
        "target_exposure"
    ]["values"]
    generator_values = compilation.signaling_payload_batch[1][
        "element_connections"
    ][0]["target_exposure"]["values"]
    assert agent_values == {"agent": "A"}
    assert generator_values == {"generator": "G"}


def test_missing_source_type_rejects_cross_registry_ambiguity() -> None:
    with pytest.raises(ExposureValidationError, match="ambiguous without element_type"):
        compile_exposure_design(
            agent_descriptors={
                "viewer": {"id": 1, "agent_type": "viewer", "profile": {}},
                "owner": {"id": 2, "agent_type": "owner", "profile": {}},
            },
            generator_descriptors={"generator": {"id": 1}},
            signaling_payload_batch=[
                {
                    "element_id": 1,
                    "element_connections": [
                        {"element_id": 2, "element_type": "Agent"}
                    ],
                }
            ],
            policies=[],
        )


def test_runtime_owner_validation_is_exact_and_type_safe() -> None:
    raw = {
        "agent_type:viewer": {
            "schema_version": "exposure.v1",
            "owner_id": "1",
            "owner_agent_type": "owner",
            "viewer": {"kind": "agent_type", "ref": "viewer"},
            "values": {"secret": "VALUE"},
        }
    }

    with pytest.raises(ExposureValidationError, match="does not match Agent 1"):
        normalize_agent_exposures(raw, expected_owner_id=1)
    assert normalize_agent_exposures(raw, expected_owner_id="1")


def test_source_signature_includes_typed_alias_binding() -> None:
    base = {
        "generator_descriptors": {},
        "signaling_payload_batch": [
            {"element_id": 1, "element_type": "Agent", "element_connections": []}
        ],
    }
    integer_alias = build_exposure_source_signature(
        agent_descriptors={
            1: {"id": "viewer", "agent_type": "viewer", "profile": {}}
        },
        **base,
    )
    string_alias = build_exposure_source_signature(
        agent_descriptors={
            "1": {"id": "viewer", "agent_type": "viewer", "profile": {}}
        },
        **base,
    )

    assert integer_alias != string_alias


def test_legacy_string_only_source_signature_remains_accepted() -> None:
    agents = {
        "viewer": {
            "id": "viewer",
            "agent_type": "viewer",
            "profile": {},
        }
    }
    generators = {"generator": {"id": "generator"}}
    signaling = [
        {
            "element_id": "viewer",
            "element_type": "Agent",
            "element_connections": [],
        }
    ]
    legacy_payload = {
        "agents": [
            {
                "id": "viewer",
                "agent_type": "viewer",
                "profile": {},
            }
        ],
        "generator_ids": ["generator"],
        "signaling_payload_batch": signaling,
    }
    serialized = json.dumps(
        legacy_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    legacy_signature = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    assert exposure_source_signature_matches(
        legacy_signature,
        agent_descriptors=agents,
        generator_descriptors=generators,
        signaling_payload_batch=signaling,
    )


def test_legacy_string_generator_key_normalizes_to_typed_key() -> None:
    raw = {
        "generator_id:government-1": {
            "schema_version": "exposure.v1",
            "owner_id": "owner",
            "owner_agent_type": "owner",
            "viewer": {"kind": "generator_id", "ref": "government-1"},
            "values": {"secret": "VALUE"},
        }
    }

    normalized = normalize_agent_exposures(raw, expected_owner_id="owner")
    assert list(normalized) == [AudienceRef("generator_id", "government-1").key]

    typed_key = AudienceRef("generator_id", 1).key
    policies = normalize_exposure_policies(
        [
            {
                "owner_agent_type": "owner",
                "viewer": typed_key,
                "fields": [],
            }
        ]
    )
    assert policies[0].viewer == AudienceRef("generator_id", 1)


def test_exposure_entry_index_preserves_typed_owner_ids() -> None:
    entries = [
        {"owner_id": 1, "exposures": {}},
        {"owner_id": 1.0, "exposures": {}},
        {"owner_id": "1", "exposures": {}},
    ]
    indexed = index_exposure_entries(deepcopy(entries))

    assert len(indexed) == 3
    assert {key[0] for key in indexed} == {
        "builtins.float",
        "builtins.int",
        "builtins.str",
    }
