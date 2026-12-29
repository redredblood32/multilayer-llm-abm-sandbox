"""Static exposure design and runtime projection helpers.

The exposure subsystem is deliberately independent of Streamlit and NetworkX.
It compiles a locked, type-level policy into per-Agent exposure objects and an
exposure-enriched copy of the signaling payload batch.

For a directed edge ``A -> B``, A is the viewer and B owns the exposure.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Literal


EXPOSURE_SCHEMA_VERSION = "exposure.v1"
AudienceKind = Literal["agent_type", "generator_id"]
ElementIdentityKey = tuple[str, Any]
_AUDIENCE_KINDS = {"agent_type", "generator_id"}


class ExposureValidationError(ValueError):
    """Raised when exposure configuration cannot be safely compiled."""


def _normalize_element_id(value: Any, *, label: str) -> Any:
    if value is None or isinstance(value, bool):
        raise ExposureValidationError(
            f"{label} must be a non-empty, hashable identifier."
        )
    normalized = value.strip() if isinstance(value, str) else value
    if isinstance(normalized, str) and not normalized:
        raise ExposureValidationError(
            f"{label} must be a non-empty, hashable identifier."
        )
    if isinstance(normalized, float) and math.isnan(normalized):
        raise ExposureValidationError(f"{label} cannot be NaN.")
    try:
        hash(normalized)
    except TypeError as exc:
        raise ExposureValidationError(
            f"{label} must be a non-empty, hashable identifier."
        ) from exc
    return normalized


def _element_identity_key(value: Any, *, label: str) -> ElementIdentityKey:
    normalized = _normalize_element_id(value, label=label)
    value_type = type(normalized)
    return (
        f"{value_type.__module__}.{value_type.__qualname__}",
        normalized,
    )


def element_identity_key(value: Any) -> ElementIdentityKey:
    """Return the exposure subsystem's exact, type-aware element key."""

    return _element_identity_key(value, label="Element id")


def _typed_identity_payload(value: Any, *, label: str) -> dict[str, Any]:
    type_tag, normalized = _element_identity_key(value, label=label)
    return {"type": type_tag, "value": deepcopy(normalized)}


def _typed_identity_token(value: Any, *, label: str) -> str:
    type_tag, normalized = _element_identity_key(value, label=label)
    try:
        return json.dumps(
            [type_tag, normalized],
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ExposureValidationError(
            f"{label} must be JSON-compatible."
        ) from exc


@dataclass(frozen=True, eq=False)
class AudienceRef:
    """A viewer category used to select an Agent-owned exposure."""

    kind: AudienceKind
    ref: Any

    def __post_init__(self) -> None:
        normalized_kind = str(self.kind).strip().lower()
        if normalized_kind not in _AUDIENCE_KINDS:
            raise ExposureValidationError(
                "Exposure audience kind must be 'agent_type' or 'generator_id'."
            )
        if normalized_kind == "agent_type":
            if not isinstance(self.ref, str):
                raise ExposureValidationError(
                    "Exposure agent_type audience ref must be a non-empty string."
                )
            normalized_ref: Any = _normalize_identifier(
                self.ref,
                label="Exposure agent_type audience ref",
            )
        else:
            normalized_ref = _normalize_element_id(
                self.ref,
                label="Exposure generator_id audience ref",
            )
        object.__setattr__(self, "kind", normalized_kind)
        object.__setattr__(self, "ref", normalized_ref)

    @property
    def key(self) -> str:
        if self.kind == "agent_type":
            return f"agent_type:{self.ref}"
        return "generator_id:" + _typed_identity_token(
            self.ref,
            label="Exposure generator_id audience ref",
        )

    @property
    def legacy_key(self) -> str:
        return f"{self.kind}:{self.ref}"

    def _identity(self) -> tuple[Any, ...]:
        if self.kind == "agent_type":
            return (self.kind, self.ref)
        return (
            self.kind,
            _element_identity_key(
                self.ref,
                label="Exposure generator_id audience ref",
            ),
        )

    def __hash__(self) -> int:
        return hash(self._identity())

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, AudienceRef)
            and self._identity() == other._identity()
        )

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "ref": self.ref}


@dataclass(frozen=True)
class ExposurePolicy:
    """Fields an owner Agent type exposes to one viewer audience."""

    owner_agent_type: str
    viewer: AudienceRef
    fields: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner_agent_type": self.owner_agent_type,
            "viewer": self.viewer.to_dict(),
            "fields": list(self.fields),
        }


@dataclass(frozen=True)
class Exposure:
    """Resolved profile values exposed by one Agent to one viewer audience."""

    owner_id: Any
    owner_agent_type: str
    viewer: AudienceRef
    values: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": EXPOSURE_SCHEMA_VERSION,
            "owner_id": self.owner_id,
            "owner_agent_type": self.owner_agent_type,
            "viewer": self.viewer.to_dict(),
            "values": deepcopy(self.values),
        }


@dataclass(frozen=True)
class ExposureCompilation:
    """Deterministic output of a static exposure design compilation."""

    locked_payload: dict[str, Any]
    exposures_by_identity: dict[ElementIdentityKey, "_AgentExposureRecord"]
    signaling_payload_batch: list[dict[str, Any]]

    def exposures_for_agent(self, agent_id: Any) -> dict[str, Exposure]:
        identity = _element_identity_key(agent_id, label="Agent id")
        record = self.exposures_by_identity.get(identity)
        return {} if record is None else record.exposures

    @property
    def exposures_by_agent(self) -> dict[str, dict[str, Exposure]]:
        result: dict[str, dict[str, Exposure]] = {}
        for record in self.exposures_by_identity.values():
            if not isinstance(record.owner_id, str):
                raise ExposureValidationError(
                    "exposures_by_agent is available only when every owner id "
                    "is a string; use exposures_for_agent() instead."
                )
            result[record.owner_id] = record.exposures
        return dict(sorted(result.items()))

    def serialized_exposures_by_agent(self) -> dict[str, dict[str, dict[str, Any]]]:
        return {
            agent_id: {
                audience_key: exposure.to_dict()
                for audience_key, exposure in sorted(exposures.items())
            }
            for agent_id, exposures in sorted(self.exposures_by_agent.items())
        }

    def serialized_exposure_entries(self) -> list[dict[str, Any]]:
        records = sorted(
            self.exposures_by_identity.values(),
            key=lambda record: _typed_identity_token(
                record.owner_id,
                label="Exposure owner_id",
            ),
        )
        return [
            {
                "owner_id": deepcopy(record.owner_id),
                "exposures": {
                    audience_key: exposure.to_dict()
                    for audience_key, exposure in sorted(record.exposures.items())
                },
            }
            for record in records
        ]


@dataclass(frozen=True)
class _AgentRecord:
    agent_id: Any
    agent_type: str
    profile: dict[str, Any]


@dataclass(frozen=True)
class _GeneratorRecord:
    generator_id: Any


@dataclass(frozen=True)
class _AgentExposureRecord:
    owner_id: Any
    exposures: dict[str, Exposure]


def _normalize_identifier(value: Any, *, label: str) -> str:
    if isinstance(value, bool) or value is None:
        raise ExposureValidationError(f"{label} must be a non-empty identifier.")
    normalized = str(value).strip()
    if not normalized:
        raise ExposureValidationError(f"{label} must be a non-empty identifier.")
    return normalized


def _normalize_agent_type(value: Any, *, label: str) -> str:
    normalized = _normalize_identifier(value, label=label)
    return normalized


def _agent_records(
    agent_descriptors: Mapping[Any, Any],
) -> tuple[
    dict[ElementIdentityKey, _AgentRecord],
    dict[ElementIdentityKey, _AgentRecord],
]:
    if not isinstance(agent_descriptors, Mapping):
        raise ExposureValidationError("agent_descriptors must be a mapping.")

    canonical: dict[ElementIdentityKey, _AgentRecord] = {}
    aliases: dict[ElementIdentityKey, _AgentRecord] = {}
    for descriptor_key, raw_descriptor in agent_descriptors.items():
        if not isinstance(raw_descriptor, Mapping):
            raise ExposureValidationError(
                f"Agent descriptor {descriptor_key!r} must be a mapping."
            )
        agent_id = _normalize_element_id(
            raw_descriptor.get("id", descriptor_key),
            label=f"Agent descriptor {descriptor_key!r} id",
        )
        agent_type = _normalize_agent_type(
            raw_descriptor.get("agent_type"),
            label=f"Agent {agent_id!r} agent_type",
        )
        raw_profile = raw_descriptor.get("profile")
        if not isinstance(raw_profile, Mapping):
            raise ExposureValidationError(
                f"Agent {agent_id!r} profile must be a mapping."
            )
        profile: dict[str, Any] = {}
        for raw_key, value in raw_profile.items():
            key = _normalize_identifier(
                raw_key,
                label=f"Agent {agent_id!r} profile field",
            )
            if key in profile:
                raise ExposureValidationError(
                    f"Agent {agent_id!r} has duplicate profile field {key!r}."
                )
            profile[key] = deepcopy(value)
        canonical_key = _element_identity_key(
            agent_id,
            label=f"Agent descriptor {descriptor_key!r} id",
        )
        if canonical_key in canonical:
            raise ExposureValidationError(f"Duplicate Agent id {agent_id!r}.")
        record = _AgentRecord(agent_id, agent_type, profile)
        canonical[canonical_key] = record
        _bind_alias(
            aliases,
            descriptor_key,
            record,
            entity_label="Agent",
        )
        _bind_alias(
            aliases,
            agent_id,
            record,
            entity_label="Agent",
        )
    return canonical, aliases


def _bind_alias(
    aliases: dict[ElementIdentityKey, Any],
    alias_id: Any,
    record: Any,
    *,
    entity_label: str,
) -> None:
    alias_key = _element_identity_key(
        alias_id,
        label=f"{entity_label} alias",
    )
    existing = aliases.get(alias_key)
    if existing is not None and existing is not record:
        raise ExposureValidationError(
            f"{entity_label} alias {alias_id!r} resolves to multiple descriptors."
        )
    aliases[alias_key] = record


def _generator_records(
    generator_descriptors: Mapping[Any, Any],
) -> tuple[
    dict[ElementIdentityKey, _GeneratorRecord],
    dict[ElementIdentityKey, _GeneratorRecord],
]:
    if not isinstance(generator_descriptors, Mapping):
        raise ExposureValidationError("generator_descriptors must be a mapping.")
    canonical: dict[ElementIdentityKey, _GeneratorRecord] = {}
    aliases: dict[ElementIdentityKey, _GeneratorRecord] = {}
    for descriptor_key, raw_descriptor in generator_descriptors.items():
        if not isinstance(raw_descriptor, Mapping):
            raise ExposureValidationError(
                f"Generator descriptor {descriptor_key!r} must be a mapping."
            )
        generator_id = _normalize_element_id(
            raw_descriptor.get("id", descriptor_key),
            label=f"Generator descriptor {descriptor_key!r} id",
        )
        canonical_key = _element_identity_key(
            generator_id,
            label=f"Generator descriptor {descriptor_key!r} id",
        )
        if canonical_key in canonical:
            raise ExposureValidationError(f"Duplicate Generator id {generator_id!r}.")
        record = _GeneratorRecord(generator_id)
        canonical[canonical_key] = record
        _bind_alias(
            aliases,
            descriptor_key,
            record,
            entity_label="Generator",
        )
        _bind_alias(
            aliases,
            generator_id,
            record,
            entity_label="Generator",
        )
    return canonical, aliases


def common_profile_fields(
    agent_descriptors: Mapping[Any, Any],
    owner_agent_type: str,
) -> tuple[str, ...]:
    """Return profile keys present on every Agent of ``owner_agent_type``."""

    owner_type = _normalize_agent_type(
        owner_agent_type,
        label="owner_agent_type",
    )
    canonical, _ = _agent_records(agent_descriptors)
    matching = [
        record for record in canonical.values() if record.agent_type == owner_type
    ]
    if not matching:
        raise ExposureValidationError(
            f"Unknown exposure owner Agent type {owner_type!r}."
        )
    shared = set(matching[0].profile)
    for record in matching[1:]:
        shared.intersection_update(record.profile)
    return tuple(sorted(shared, key=lambda value: (value.casefold(), value)))


def _payload_element_type(payload: Mapping[str, Any]) -> str:
    return str(payload.get("element_type", "") or "").strip().lower()


def _source_audience(
    payload: Mapping[str, Any],
    *,
    agent_aliases: Mapping[ElementIdentityKey, _AgentRecord],
    generator_aliases: Mapping[ElementIdentityKey, _GeneratorRecord],
) -> AudienceRef | None:
    raw_source_id = payload.get("element_id")
    if raw_source_id is None:
        return None
    source_id = _normalize_element_id(
        raw_source_id,
        label="Signaling source element_id",
    )
    source_key = _element_identity_key(
        source_id,
        label="Signaling source element_id",
    )
    element_type = _payload_element_type(payload)

    if element_type == "agent":
        agent_record = agent_aliases.get(source_key)
        return (
            None
            if agent_record is None
            else AudienceRef("agent_type", agent_record.agent_type)
        )
    if element_type == "generator":
        generator_record = generator_aliases.get(source_key)
        return AudienceRef(
            "generator_id",
            source_id
            if generator_record is None
            else generator_record.generator_id,
        )

    agent_record = agent_aliases.get(source_key)
    generator_record = generator_aliases.get(source_key)
    if agent_record is not None and generator_record is not None:
        raise ExposureValidationError(
            f"Signaling source {source_id!r} is ambiguous without element_type."
        )
    if agent_record is not None:
        return AudienceRef("agent_type", agent_record.agent_type)
    if generator_record is not None:
        return AudienceRef("generator_id", generator_record.generator_id)
    return None


def _target_agent(
    connection: Mapping[str, Any],
    *,
    agent_aliases: Mapping[ElementIdentityKey, _AgentRecord],
) -> _AgentRecord | None:
    target_id = connection.get("element_id")
    if target_id is None:
        return None
    target_type = _payload_element_type(connection)
    if target_type and target_type != "agent":
        return None
    target_key = _element_identity_key(
        target_id,
        label="Signaling target element_id",
    )
    return agent_aliases.get(target_key)


def discover_exposure_audiences(
    agent_descriptors: Mapping[Any, Any],
    generator_descriptors: Mapping[Any, Any],
    signaling_payload_batch: Sequence[Mapping[str, Any]],
    owner_agent_type: str,
) -> dict[AudienceRef, int]:
    """Return relevant viewers and directed-connection counts for an owner type."""

    owner_type = _normalize_agent_type(
        owner_agent_type,
        label="owner_agent_type",
    )
    _, agent_aliases = _agent_records(agent_descriptors)
    _, generator_aliases = _generator_records(generator_descriptors)
    if not isinstance(signaling_payload_batch, Sequence) or isinstance(
        signaling_payload_batch, (str, bytes)
    ):
        raise ExposureValidationError("signaling_payload_batch must be a sequence.")

    counts: dict[AudienceRef, int] = {}
    for payload in signaling_payload_batch:
        if not isinstance(payload, Mapping):
            raise ExposureValidationError(
                "Each signaling payload entry must be a mapping."
            )
        audience = _source_audience(
            payload,
            agent_aliases=agent_aliases,
            generator_aliases=generator_aliases,
        )
        if audience is None:
            continue
        connections = payload.get("element_connections", [])
        if connections is None:
            connections = []
        if not isinstance(connections, Sequence) or isinstance(
            connections, (str, bytes)
        ):
            raise ExposureValidationError(
                "signaling payload element_connections must be a sequence."
            )
        for connection in connections:
            if not isinstance(connection, Mapping):
                raise ExposureValidationError(
                    "Each signaling connection must be a mapping."
                )
            target = _target_agent(
                connection,
                agent_aliases=agent_aliases,
            )
            if target is None or target.agent_type != owner_type:
                continue
            counts[audience] = counts.get(audience, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: item[0].key))


def _normalize_audience(raw: Any) -> AudienceRef:
    if isinstance(raw, AudienceRef):
        return raw
    if isinstance(raw, Mapping):
        kind = str(raw.get("kind", "") or "").strip().lower()
        return AudienceRef(
            kind=kind,
            ref=raw.get("ref"),
        )
    if isinstance(raw, str) and ":" in raw:
        kind, ref = raw.split(":", 1)
        normalized_kind = kind.strip().lower()
        normalized_ref: Any = ref.strip()
        if normalized_kind == "generator_id" and normalized_ref.startswith("["):
            try:
                decoded = json.loads(normalized_ref)
            except (TypeError, ValueError) as exc:
                raise ExposureValidationError(
                    "Exposure generator_id audience key is invalid."
                ) from exc
            if not isinstance(decoded, list) or len(decoded) != 2:
                raise ExposureValidationError(
                    "Exposure generator_id audience key is invalid."
                )
            expected_type, normalized_ref = decoded
            actual_type, _ = _element_identity_key(
                normalized_ref,
                label="Exposure generator_id audience ref",
            )
            if expected_type != actual_type:
                raise ExposureValidationError(
                    "Exposure generator_id audience key has a mismatched type tag."
                )
        return AudienceRef(kind=normalized_kind, ref=normalized_ref)
    raise ExposureValidationError(
        "Exposure viewer must be an AudienceRef, viewer mapping, or audience key."
    )


def normalize_exposure_policies(raw_policies: Any) -> tuple[ExposurePolicy, ...]:
    """Normalize serialized/UI policies into deterministic dataclasses."""

    if raw_policies is None:
        raw_policies = []
    if not isinstance(raw_policies, Sequence) or isinstance(
        raw_policies, (str, bytes)
    ):
        raise ExposureValidationError("Exposure policies must be a sequence.")

    policies: list[ExposurePolicy] = []
    seen: set[tuple[str, str]] = set()
    for index, raw_policy in enumerate(raw_policies):
        if isinstance(raw_policy, ExposurePolicy):
            owner_type = _normalize_agent_type(
                raw_policy.owner_agent_type,
                label=f"Exposure policy {index} owner_agent_type",
            )
            viewer = raw_policy.viewer
            raw_fields: Any = raw_policy.fields
        elif isinstance(raw_policy, Mapping):
            owner_type = _normalize_agent_type(
                raw_policy.get("owner_agent_type"),
                label=f"Exposure policy {index} owner_agent_type",
            )
            viewer_raw = raw_policy.get("viewer")
            if viewer_raw is None and (
                "viewer_kind" in raw_policy or "viewer_ref" in raw_policy
            ):
                viewer_raw = {
                    "kind": raw_policy.get("viewer_kind"),
                    "ref": raw_policy.get("viewer_ref"),
                }
            viewer = _normalize_audience(viewer_raw)
            raw_fields = raw_policy.get("fields", [])
        else:
            raise ExposureValidationError(
                f"Exposure policy {index} must be a mapping."
            )

        if not isinstance(raw_fields, Sequence) or isinstance(
            raw_fields, (str, bytes)
        ):
            raise ExposureValidationError(
                f"Exposure policy {index} fields must be a sequence."
            )
        normalized_fields: set[str] = set()
        for raw_field in raw_fields:
            normalized_fields.add(
                _normalize_identifier(
                    raw_field,
                    label=f"Exposure policy {index} field",
                )
            )
        if "narrative" in normalized_fields:
            raise ExposureValidationError(
                "‘narrative’ is reserved for the element’s public description. "
                "Remove it from the exposure selection; the public narrative "
                "is already included automatically."
            )
        fields = tuple(
            sorted(normalized_fields, key=lambda value: (value.casefold(), value))
        )
        identity = (owner_type, viewer.key)
        if identity in seen:
            raise ExposureValidationError(
                f"Duplicate exposure policy for {owner_type!r} and {viewer.key!r}."
            )
        seen.add(identity)
        policies.append(ExposurePolicy(owner_type, viewer, fields))

    return tuple(
        sorted(
            policies,
            key=lambda policy: (
                policy.owner_agent_type.casefold(),
                policy.owner_agent_type,
                policy.viewer.key,
            ),
        )
    )


def _validate_policy_semantics(
    policy: ExposurePolicy,
    *,
    agent_descriptors: Mapping[Any, Any],
    generator_descriptors: Mapping[Any, Any],
    signaling_payload_batch: Sequence[Mapping[str, Any]],
) -> None:
    allowed_fields = set(
        common_profile_fields(agent_descriptors, policy.owner_agent_type)
    )
    unavailable = sorted(set(policy.fields) - allowed_fields)
    if unavailable:
        raise ExposureValidationError(
            f"Exposure policy for {policy.owner_agent_type!r} selects fields "
            f"that are not common to the owner type: {', '.join(unavailable)}."
        )
    relevant = discover_exposure_audiences(
        agent_descriptors,
        generator_descriptors,
        signaling_payload_batch,
        policy.owner_agent_type,
    )
    if policy.viewer not in relevant:
        canonical_agents, _ = _agent_records(agent_descriptors)
        canonical_generators, _ = _generator_records(generator_descriptors)
        if policy.viewer.kind == "agent_type":
            viewer_exists = any(
                record.agent_type == policy.viewer.ref
                for record in canonical_agents.values()
            )
        else:
            viewer_identity = _element_identity_key(
                policy.viewer.ref,
                label="Exposure generator_id audience ref",
            )
            viewer_exists = viewer_identity in canonical_generators
        if not viewer_exists:
            raise ExposureValidationError(
                f"Exposure viewer {policy.viewer.key!r} is not connected to an "
                f"Agent of type {policy.owner_agent_type!r}."
            )


def compile_exposure_design(
    *,
    agent_descriptors: Mapping[Any, Any],
    generator_descriptors: Mapping[Any, Any],
    signaling_payload_batch: Sequence[Mapping[str, Any]],
    policies: Any,
) -> ExposureCompilation:
    """Compile policies into Agent-owned values and enriched signaling payloads."""

    build_exposure_source_signature(
        agent_descriptors=agent_descriptors,
        generator_descriptors=generator_descriptors,
        signaling_payload_batch=signaling_payload_batch,
    )
    normalized_policies = normalize_exposure_policies(policies)
    canonical_agents, agent_aliases = _agent_records(agent_descriptors)
    _, generator_aliases = _generator_records(generator_descriptors)
    for policy in normalized_policies:
        _validate_policy_semantics(
            policy,
            agent_descriptors=agent_descriptors,
            generator_descriptors=generator_descriptors,
            signaling_payload_batch=signaling_payload_batch,
        )

    exposure_maps: dict[ElementIdentityKey, dict[str, Exposure]] = {
        identity: {} for identity in canonical_agents
    }
    for policy in normalized_policies:
        if not policy.fields:
            continue
        for identity, record in canonical_agents.items():
            if record.agent_type != policy.owner_agent_type:
                continue
            exposure = Exposure(
                owner_id=record.agent_id,
                owner_agent_type=record.agent_type,
                viewer=policy.viewer,
                values={
                    field: deepcopy(record.profile[field])
                    for field in policy.fields
                },
            )
            exposure_maps[identity][policy.viewer.key] = exposure

    exposures_by_identity = {
        identity: _AgentExposureRecord(
            owner_id=record.agent_id,
            exposures=exposure_maps[identity],
        )
        for identity, record in canonical_agents.items()
    }

    enriched_batch = deepcopy(list(signaling_payload_batch))
    for payload in enriched_batch:
        if not isinstance(payload, dict):
            raise ExposureValidationError(
                "Each signaling payload entry must be a mapping."
            )
        audience = _source_audience(
            payload,
            agent_aliases=agent_aliases,
            generator_aliases=generator_aliases,
        )
        connections = payload.get("element_connections", [])
        if connections is None:
            connections = []
            payload["element_connections"] = connections
        if not isinstance(connections, list):
            raise ExposureValidationError(
                "signaling payload element_connections must be a list."
            )
        for connection in connections:
            if not isinstance(connection, dict):
                raise ExposureValidationError(
                    "Each signaling connection must be a mapping."
                )
            connection.pop("target_exposure", None)
            if audience is None:
                continue
            target = _target_agent(
                connection,
                agent_aliases=agent_aliases,
            )
            if target is None:
                continue
            target_identity = _element_identity_key(
                target.agent_id,
                label="Exposure target Agent id",
            )
            target_exposures = exposures_by_identity[target_identity].exposures
            exposure = target_exposures.get(audience.key)
            if exposure is not None:
                connection["target_exposure"] = exposure.to_dict()

    locked_payload = {
        "schema_version": EXPOSURE_SCHEMA_VERSION,
        "policies": [policy.to_dict() for policy in normalized_policies],
    }
    return ExposureCompilation(
        locked_payload=locked_payload,
        exposures_by_identity=exposures_by_identity,
        signaling_payload_batch=enriched_batch,
    )


def _normalize_exposure(raw: Any) -> Exposure:
    if isinstance(raw, Exposure):
        return Exposure(
            owner_id=raw.owner_id,
            owner_agent_type=raw.owner_agent_type,
            viewer=raw.viewer,
            values=deepcopy(raw.values),
        )
    if not isinstance(raw, Mapping):
        raise ExposureValidationError("Agent exposure must be a mapping.")
    schema_version = str(raw.get("schema_version", "") or "").strip()
    if schema_version and schema_version != EXPOSURE_SCHEMA_VERSION:
        raise ExposureValidationError(
            f"Unsupported exposure schema_version {schema_version!r}."
        )
    values = raw.get("values", {})
    if not isinstance(values, Mapping):
        raise ExposureValidationError("Exposure values must be a mapping.")
    normalized_values: dict[str, Any] = {}
    for raw_key, value in values.items():
        key = _normalize_identifier(raw_key, label="Exposure value key")
        normalized_values[key] = deepcopy(value)
    return Exposure(
        owner_id=_normalize_element_id(
            raw.get("owner_id"),
            label="Exposure owner_id",
        ),
        owner_agent_type=_normalize_agent_type(
            raw.get("owner_agent_type"),
            label="Exposure owner_agent_type",
        ),
        viewer=_normalize_audience(raw.get("viewer")),
        values=normalized_values,
    )


def normalize_agent_exposures(
    raw_exposures: Any,
    *,
    expected_owner_id: Any | None = None,
) -> dict[str, Exposure]:
    """Normalize one Agent's serialized audience-keyed exposure mapping."""

    if raw_exposures is None:
        return {}
    if not isinstance(raw_exposures, Mapping):
        raise ExposureValidationError("Agent exposures must be a mapping.")
    expected_identity = (
        None
        if expected_owner_id is None
        else _element_identity_key(
            expected_owner_id,
            label="expected_owner_id",
        )
    )
    normalized: dict[str, Exposure] = {}
    for raw_key, raw_exposure in raw_exposures.items():
        audience_key = _normalize_identifier(raw_key, label="Exposure audience key")
        exposure = _normalize_exposure(raw_exposure)
        if audience_key not in {exposure.viewer.key, exposure.viewer.legacy_key}:
            raise ExposureValidationError(
                f"Exposure key {audience_key!r} does not match "
                f"viewer {exposure.viewer.key!r}."
            )
        exposure_owner_identity = _element_identity_key(
            exposure.owner_id,
            label="Exposure owner_id",
        )
        if (
            expected_identity is not None
            and exposure_owner_identity != expected_identity
        ):
            raise ExposureValidationError(
                f"Exposure owner {exposure.owner_id!r} does not match "
                f"Agent {expected_owner_id!r}."
            )
        canonical_key = exposure.viewer.key
        if canonical_key in normalized:
            raise ExposureValidationError(
                f"Duplicate exposure audience {canonical_key!r}."
            )
        normalized[canonical_key] = exposure
    return dict(sorted(normalized.items()))


def index_exposure_entries(
    raw_entries: Any,
) -> dict[ElementIdentityKey, dict[str, dict[str, Any]]]:
    """Validate serialized owner records and index them by exact identity."""

    if not isinstance(raw_entries, Sequence) or isinstance(
        raw_entries,
        (str, bytes),
    ):
        raise ExposureValidationError("Exposure entries must be a sequence.")

    indexed: dict[ElementIdentityKey, dict[str, dict[str, Any]]] = {}
    for position, raw_entry in enumerate(raw_entries):
        if not isinstance(raw_entry, Mapping):
            raise ExposureValidationError(
                f"Exposure entry {position} must be a mapping."
            )
        owner_id = _normalize_element_id(
            raw_entry.get("owner_id"),
            label=f"Exposure entry {position} owner_id",
        )
        identity = _element_identity_key(
            owner_id,
            label=f"Exposure entry {position} owner_id",
        )
        if identity in indexed:
            raise ExposureValidationError(
                f"Duplicate exposure entry owner {owner_id!r}."
            )
        normalized = normalize_agent_exposures(
            raw_entry.get("exposures", {}),
            expected_owner_id=owner_id,
        )
        indexed[identity] = {
            audience_key: exposure.to_dict()
            for audience_key, exposure in normalized.items()
        }
    return indexed


def project_outgoing_edge_exposure(
    raw_attrs: Any,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Split private target exposure from public outgoing edge attributes."""

    if not isinstance(raw_attrs, Mapping):
        return {}, None
    attrs = deepcopy(dict(raw_attrs))
    raw_exposure = attrs.pop("target_exposure", None)
    if not isinstance(raw_exposure, Mapping):
        return attrs, None
    values = raw_exposure.get("values")
    if not isinstance(values, Mapping) or not values:
        return attrs, None
    return attrs, deepcopy(dict(raw_exposure))


def redact_edge_exposure(raw_attrs: Any) -> dict[str, Any]:
    """Return edge attributes with private exposure content removed."""

    if not isinstance(raw_attrs, Mapping):
        return {}
    attrs = deepcopy(dict(raw_attrs))
    attrs.pop("target_exposure", None)
    return attrs


def build_exposure_source_signature(
    *,
    agent_descriptors: Mapping[Any, Any],
    generator_descriptors: Mapping[Any, Any],
    signaling_payload_batch: Sequence[Mapping[str, Any]],
) -> str:
    """Hash the static inputs whose changes invalidate an Exposure lock."""

    canonical_agents, _ = _agent_records(agent_descriptors)
    canonical_generators, _ = _generator_records(generator_descriptors)

    agent_rows: list[dict[str, Any]] = []
    for descriptor_key, raw_descriptor in agent_descriptors.items():
        agent_id = _normalize_element_id(
            raw_descriptor.get("id", descriptor_key),
            label=f"Agent descriptor {descriptor_key!r} id",
        )
        record = canonical_agents[
            _element_identity_key(
                agent_id,
                label=f"Agent descriptor {descriptor_key!r} id",
            )
        ]
        agent_rows.append(
            {
                "descriptor_key": _typed_identity_payload(
                    descriptor_key,
                    label="Agent descriptor key",
                ),
                "canonical_id": _typed_identity_payload(
                    record.agent_id,
                    label="Agent id",
                ),
                "agent_type": record.agent_type,
                "profile": deepcopy(record.profile),
            }
        )

    generator_rows: list[dict[str, Any]] = []
    for descriptor_key, raw_descriptor in generator_descriptors.items():
        generator_id = _normalize_element_id(
            raw_descriptor.get("id", descriptor_key),
            label=f"Generator descriptor {descriptor_key!r} id",
        )
        record = canonical_generators[
            _element_identity_key(
                generator_id,
                label=f"Generator descriptor {descriptor_key!r} id",
            )
        ]
        generator_rows.append(
            {
                "descriptor_key": _typed_identity_payload(
                    descriptor_key,
                    label="Generator descriptor key",
                ),
                "canonical_id": _typed_identity_payload(
                    record.generator_id,
                    label="Generator id",
                ),
            }
        )

    def _signature_row_key(row: Mapping[str, Any]) -> str:
        try:
            return json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ExposureValidationError(
                "Exposure source inputs must be JSON-compatible."
            ) from exc

    payload = {
        "agents": sorted(agent_rows, key=_signature_row_key),
        "generators": sorted(generator_rows, key=_signature_row_key),
        "signaling_payload_batch": deepcopy(list(signaling_payload_batch)),
    }
    try:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ExposureValidationError(
            "Exposure source inputs must be JSON-compatible."
        ) from exc
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _legacy_string_only_source_signature(
    *,
    agent_descriptors: Mapping[Any, Any],
    generator_descriptors: Mapping[Any, Any],
    signaling_payload_batch: Sequence[Mapping[str, Any]],
) -> str | None:
    """Rebuild the pre-typed signature only for unambiguous string inputs."""

    if any(not isinstance(key, str) for key in agent_descriptors):
        return None
    if any(not isinstance(key, str) for key in generator_descriptors):
        return None
    for descriptor_key, raw_descriptor in agent_descriptors.items():
        if not isinstance(raw_descriptor, Mapping):
            return None
        if raw_descriptor.get("id", descriptor_key) != descriptor_key:
            return None
    for descriptor_key, raw_descriptor in generator_descriptors.items():
        if not isinstance(raw_descriptor, Mapping):
            return None
        if raw_descriptor.get("id", descriptor_key) != descriptor_key:
            return None
    for payload in signaling_payload_batch:
        if not isinstance(payload, Mapping):
            return None
        source_id = payload.get("element_id")
        if source_id is not None and not isinstance(source_id, str):
            return None
        connections = payload.get("element_connections", []) or []
        if not isinstance(connections, Sequence) or isinstance(
            connections,
            (str, bytes),
        ):
            return None
        for connection in connections:
            if not isinstance(connection, Mapping):
                return None
            target_id = connection.get("element_id")
            if target_id is not None and not isinstance(target_id, str):
                return None

    canonical_agents, _ = _agent_records(agent_descriptors)
    canonical_generators, _ = _generator_records(generator_descriptors)
    if any(
        not isinstance(record.agent_id, str)
        for record in canonical_agents.values()
    ) or any(
        not isinstance(record.generator_id, str)
        for record in canonical_generators.values()
    ):
        return None

    payload = {
        "agents": [
            {
                "id": record.agent_id,
                "agent_type": record.agent_type,
                "profile": deepcopy(record.profile),
            }
            for record in sorted(
                canonical_agents.values(),
                key=lambda record: record.agent_id,
            )
        ],
        "generator_ids": sorted(
            record.generator_id for record in canonical_generators.values()
        ),
        "signaling_payload_batch": deepcopy(list(signaling_payload_batch)),
    }
    try:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def exposure_source_signature_matches(
    candidate: Any,
    *,
    agent_descriptors: Mapping[Any, Any],
    generator_descriptors: Mapping[Any, Any],
    signaling_payload_batch: Sequence[Mapping[str, Any]],
) -> bool:
    """Accept the current signature or a safe legacy string-only signature."""

    normalized_candidate = str(candidate or "").strip()
    if not normalized_candidate:
        return False
    current = build_exposure_source_signature(
        agent_descriptors=agent_descriptors,
        generator_descriptors=generator_descriptors,
        signaling_payload_batch=signaling_payload_batch,
    )
    if normalized_candidate == current:
        return True
    legacy = _legacy_string_only_source_signature(
        agent_descriptors=agent_descriptors,
        generator_descriptors=generator_descriptors,
        signaling_payload_batch=signaling_payload_batch,
    )
    return legacy is not None and normalized_candidate == legacy


__all__ = [
    "EXPOSURE_SCHEMA_VERSION",
    "AudienceRef",
    "Exposure",
    "ExposureCompilation",
    "ExposurePolicy",
    "ExposureValidationError",
    "ElementIdentityKey",
    "build_exposure_source_signature",
    "common_profile_fields",
    "compile_exposure_design",
    "discover_exposure_audiences",
    "element_identity_key",
    "exposure_source_signature_matches",
    "index_exposure_entries",
    "normalize_agent_exposures",
    "normalize_exposure_policies",
    "project_outgoing_edge_exposure",
    "redact_edge_exposure",
]
