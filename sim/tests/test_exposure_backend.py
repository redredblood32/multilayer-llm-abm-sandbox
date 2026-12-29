from __future__ import annotations

from copy import deepcopy

import pytest

from simulation_engine.runtime.exposure_backend import (
    AudienceRef,
    ExposurePolicy,
    ExposureValidationError,
    build_exposure_source_signature,
    common_profile_fields,
    compile_exposure_design,
    discover_exposure_audiences,
    normalize_agent_exposures,
    normalize_exposure_policies,
    project_outgoing_edge_exposure,
    redact_edge_exposure,
)


@pytest.mark.parametrize("field", ["narrative", " \tnarrative\n"])
@pytest.mark.parametrize("as_dataclass", [False, True])
def test_reserved_narrative_rejected_without_mutating_sources(field, as_dataclass):
    policy = {
        "owner_agent_type": "resident",
        "viewer": {"kind": "agent_type", "ref": "responder"},
        "fields": ["age", field],
    }
    if as_dataclass:
        policy = ExposurePolicy(
            owner_agent_type="resident",
            viewer=AudienceRef("agent_type", "responder"),
            fields=("age", field),
        )
    agents = _agent_descriptors()
    for agent in agents.values():
        agent["profile"]["narrative"] = "A private profile field."
    batch = _signaling_batch()
    before = deepcopy((agents, batch, policy))
    message = (
        "‘narrative’ is reserved for the element’s public description. "
        "Remove it from the exposure selection; the public narrative "
        "is already included automatically."
    )
    with pytest.raises(ExposureValidationError) as error:
        normalize_exposure_policies([policy])
    assert str(error.value) == message
    with pytest.raises(ExposureValidationError) as error:
        compile_exposure_design(
            agent_descriptors=agents,
            generator_descriptors=_generator_descriptors(),
            signaling_payload_batch=batch,
            policies=[policy],
        )
    assert str(error.value) == message
    assert (agents, batch, policy) == before
    assert "narrative" in common_profile_fields(agents, "resident")


@pytest.mark.parametrize("field", ["Narrative", "NARRATIVE", "narrative_detail"])
def test_reserved_narrative_guard_is_case_sensitive_and_exact(field):
    agents = _agent_descriptors()
    for agent in agents.values():
        agent["profile"][field] = "Exposable value."
    compilation = compile_exposure_design(
        agent_descriptors=agents,
        generator_descriptors=_generator_descriptors(),
        signaling_payload_batch=_signaling_batch(),
        policies=[{
            "owner_agent_type": "resident",
            "viewer": {"kind": "agent_type", "ref": "responder"},
            "fields": [f" {field} "],
        }],
    )
    edge = compilation.signaling_payload_batch[0]["element_connections"][0]
    assert edge["target_exposure"]["values"] == {field: "Exposable value."}


def _agent_descriptors() -> dict[str, dict]:
    return {
        "agent-1": {
            "id": "agent-1",
            "agent_type": "responder",
            "profile": {"age": 35, "rank": "captain"},
        },
        "agent-2": {
            "id": "agent-2",
            "agent_type": "resident",
            "profile": {
                "age": 72,
                "gender": "woman",
                "mobility": "wheelchair",
            },
        },
        "agent-4": {
            "id": "agent-4",
            "agent_type": "resident",
            "profile": {
                "age": 44,
                "gender": "man",
                "transport": "car",
            },
        },
    }


def _generator_descriptors() -> dict[str, dict]:
    return {
        "government-1": {"id": "government-1"},
        "media-1": {"id": "media-1"},
    }


def _signaling_batch() -> list[dict]:
    return [
        {
            "layer_id": 1,
            "element_id": "agent-1",
            "element": "agent-1",
            "element_type": "Agent",
            "task_type": "ADD",
            "element_connections": [
                {
                    "element_id": "agent-2",
                    "element": "agent-2",
                    "element_type": "Agent",
                    "weight": 0.8,
                },
                {
                    "element_id": "agent-4",
                    "element": "agent-4",
                    "element_type": "Agent",
                },
            ],
        },
        {
            "layer_id": 1,
            "element_id": "government-1",
            "element": "government-1",
            "element_type": "Generator",
            "task_type": "ADD",
            "element_connections": [
                {
                    "element_id": "agent-2",
                    "element": "agent-2",
                    "element_type": "Agent",
                }
            ],
        },
        {
            "layer_id": 1,
            "element_id": "media-1",
            "element": "media-1",
            "element_type": "Generator",
            "task_type": "ADD",
            "element_connections": [],
        },
    ]


def test_common_profile_fields_uses_intersection() -> None:
    assert common_profile_fields(_agent_descriptors(), "resident") == (
        "age",
        "gender",
    )


def test_audience_discovery_follows_source_to_target_direction() -> None:
    viewers = discover_exposure_audiences(
        _agent_descriptors(),
        _generator_descriptors(),
        _signaling_batch(),
        "resident",
    )

    assert viewers == {
        AudienceRef("agent_type", "responder"): 2,
        AudienceRef("generator_id", "government-1"): 1,
    }
    assert AudienceRef("generator_id", "media-1") not in viewers


def test_compile_resolves_per_audience_values_and_enriches_edges() -> None:
    source_batch = _signaling_batch()
    compilation = compile_exposure_design(
        agent_descriptors=_agent_descriptors(),
        generator_descriptors=_generator_descriptors(),
        signaling_payload_batch=source_batch,
        policies=[
            {
                "owner_agent_type": "resident",
                "viewer": {"kind": "agent_type", "ref": "responder"},
                "fields": ["age", "gender"],
            },
            {
                "owner_agent_type": "resident",
                "viewer": {"kind": "generator_id", "ref": "government-1"},
                "fields": ["age"],
            },
        ],
    )

    assert "target_exposure" not in source_batch[0]["element_connections"][0]
    assert compilation.exposures_by_agent["agent-2"][
        "agent_type:responder"
    ].values == {"age": 72, "gender": "woman"}
    assert compilation.exposures_by_agent["agent-4"][
        "agent_type:responder"
    ].values == {"age": 44, "gender": "man"}

    responder_edge = compilation.signaling_payload_batch[0][
        "element_connections"
    ][0]
    government_edge = compilation.signaling_payload_batch[1][
        "element_connections"
    ][0]
    assert responder_edge["weight"] == 0.8
    assert responder_edge["target_exposure"]["values"] == {
        "age": 72,
        "gender": "woman",
    }
    assert government_edge["target_exposure"]["values"] == {"age": 72}


def test_empty_policy_is_valid_and_produces_narrative_only_edge() -> None:
    compilation = compile_exposure_design(
        agent_descriptors=_agent_descriptors(),
        generator_descriptors=_generator_descriptors(),
        signaling_payload_batch=_signaling_batch(),
        policies=[
            {
                "owner_agent_type": "resident",
                "viewer": {"kind": "agent_type", "ref": "responder"},
                "fields": [],
            }
        ],
    )

    assert compilation.exposures_by_agent["agent-2"] == {}
    assert (
        "target_exposure"
        not in compilation.signaling_payload_batch[0]["element_connections"][0]
    )


def test_invalid_field_and_disconnected_viewer_are_rejected() -> None:
    base = {
        "agent_descriptors": _agent_descriptors(),
        "generator_descriptors": _generator_descriptors(),
        "signaling_payload_batch": _signaling_batch(),
    }
    try:
        compile_exposure_design(
            **base,
            policies=[
                {
                    "owner_agent_type": "resident",
                    "viewer": {"kind": "agent_type", "ref": "responder"},
                    "fields": ["mobility"],
                }
            ],
        )
    except ExposureValidationError as exc:
        assert "not common" in str(exc)
    else:
        raise AssertionError("Expected non-common field validation to fail")

    try:
        compile_exposure_design(
            **base,
            policies=[
                {
                    "owner_agent_type": "resident",
                    "viewer": {"kind": "generator_id", "ref": "unknown-1"},
                    "fields": [],
                }
            ],
        )
    except ExposureValidationError as exc:
        assert "not connected" in str(exc)
    else:
        raise AssertionError("Expected disconnected viewer validation to fail")


def test_runtime_normalization_and_snapshot_projection_do_not_leak() -> None:
    compilation = compile_exposure_design(
        agent_descriptors=_agent_descriptors(),
        generator_descriptors=_generator_descriptors(),
        signaling_payload_batch=_signaling_batch(),
        policies=[
            {
                "owner_agent_type": "resident",
                "viewer": {"kind": "agent_type", "ref": "responder"},
                "fields": ["age"],
            }
        ],
    )
    serialized = compilation.serialized_exposures_by_agent()["agent-2"]
    normalized = normalize_agent_exposures(
        serialized,
        expected_owner_id="agent-2",
    )
    assert normalized["agent_type:responder"].values == {"age": 72}

    raw_attrs = {
        "weight": 0.8,
        "target_exposure": normalized["agent_type:responder"].to_dict(),
    }
    attrs, exposure = project_outgoing_edge_exposure(raw_attrs)
    assert attrs == {"weight": 0.8}
    assert exposure is not None
    assert exposure["values"] == {"age": 72}
    assert redact_edge_exposure(raw_attrs) == {"weight": 0.8}
    assert "target_exposure" in raw_attrs


def test_source_signature_changes_with_profile_or_topology() -> None:
    kwargs = {
        "agent_descriptors": _agent_descriptors(),
        "generator_descriptors": _generator_descriptors(),
        "signaling_payload_batch": _signaling_batch(),
    }
    first = build_exposure_source_signature(**kwargs)
    second = build_exposure_source_signature(**kwargs)
    assert first == second

    changed_agents = _agent_descriptors()
    changed_agents["agent-2"]["profile"]["age"] = 73
    assert first != build_exposure_source_signature(
        agent_descriptors=changed_agents,
        generator_descriptors=_generator_descriptors(),
        signaling_payload_batch=_signaling_batch(),
    )

    changed_batch = _signaling_batch()
    changed_batch[0]["element_connections"].pop()
    assert first != build_exposure_source_signature(
        agent_descriptors=_agent_descriptors(),
        generator_descriptors=_generator_descriptors(),
        signaling_payload_batch=changed_batch,
    )


def test_source_signature_remains_strict_for_incomplete_agents() -> None:
    descriptors = _agent_descriptors()
    descriptors["agent-30"] = {
        "id": "agent-30",
        "profile": {"age": 30},
    }

    try:
        build_exposure_source_signature(
            agent_descriptors=descriptors,
            generator_descriptors=_generator_descriptors(),
            signaling_payload_batch=_signaling_batch(),
        )
    except ExposureValidationError as exc:
        assert "agent-30" in str(exc)
        assert "agent_type" in str(exc)
    else:
        raise AssertionError("Expected an incomplete Agent to be rejected")
