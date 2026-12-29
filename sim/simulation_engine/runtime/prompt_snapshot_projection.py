"""Prompt-facing ABM and network snapshot projection contracts.

The simulation engines retain richer internal state for movement, lifecycle,
topology updates, and routing.  This module owns the deliberately small JSON
shapes that may cross the element/LLM prompt boundary.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any


class PromptSnapshotProjectionError(ValueError):
    """Raised when internal state cannot be projected without ambiguity."""


_AGENT_IDS_UNSET = object()


def _json_copy(value: Any, *, label: str) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise PromptSnapshotProjectionError(
            f"{label} must contain finite JSON-compatible values"
        ) from exc


def _identifier_sort_key(value: Any) -> tuple[str, str]:
    return type(value).__name__, json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )


def _validate_identifier(value: Any, *, label: str) -> Any:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise PromptSnapshotProjectionError(
            f"{label} must be a string or integer"
        )
    if isinstance(value, str) and not value.strip():
        raise PromptSnapshotProjectionError(f"{label} must not be empty")
    return value


def _normalize_agent_ids(value: Any, *, label: str) -> list[str | int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise PromptSnapshotProjectionError(f"{label} must be a list")
    normalized: list[str | int] = []
    seen: set[tuple[str, str]] = set()
    for index, raw_agent_id in enumerate(value):
        agent_id = _validate_identifier(
            raw_agent_id,
            label=f"{label}[{index}]",
        )
        identity = _identifier_sort_key(agent_id)
        if identity in seen:
            raise PromptSnapshotProjectionError(
                f"{label} must not contain duplicate agent ids"
            )
        seen.add(identity)
        normalized.append(agent_id)
    normalized.sort(key=_identifier_sort_key)
    return normalized


def build_subgrid_observation(
    subgrid_id: Any,
    colour: Any,
    features: Any = None,
    *,
    agent_ids: Any = _AGENT_IDS_UNSET,
) -> dict[str, Any]:
    """Build one compact prompt-facing ABM subgrid record."""
    if isinstance(subgrid_id, bool) or not isinstance(subgrid_id, int):
        raise PromptSnapshotProjectionError("subgrid_id must be an integer")
    if not isinstance(colour, str) or not colour.strip():
        raise PromptSnapshotProjectionError(
            f"subgrid {subgrid_id} colour must be a non-empty string"
        )
    if features is None:
        features = {}
    if not isinstance(features, Mapping):
        raise PromptSnapshotProjectionError(
            f"subgrid {subgrid_id} features must be an object"
        )
    normalized_features: dict[str, Any] = {}
    for raw_key in sorted(features, key=lambda candidate: str(candidate)):
        key = str(raw_key).strip()
        if not key:
            raise PromptSnapshotProjectionError(
                f"subgrid {subgrid_id} feature names must not be empty"
            )
        if key in {"subgrid_colour", "agent_ids"}:
            raise PromptSnapshotProjectionError(
                f"{key} is reserved and cannot be supplied as a feature"
            )
        normalized_features[key] = _json_copy(
            features[raw_key],
            label=f"subgrid {subgrid_id} feature {key!r}",
        )
    attributes = {
        "subgrid_colour": colour.strip(),
        **normalized_features,
    }
    if agent_ids is not _AGENT_IDS_UNSET:
        attributes["agent_ids"] = _normalize_agent_ids(
            agent_ids,
            label=f"subgrid {subgrid_id} agent_ids",
        )
    return {
        "subgrid_id": subgrid_id,
        "attributes": attributes,
    }


def project_abm_prompt_snapshot(
    raw_snapshot: Any,
    *,
    access_scope: str,
    include_adjacent: bool = False,
) -> dict[str, Any] | None:
    """Project an internal ABM snapshot to an access-scoped prompt schema."""
    scope = str(access_scope or "").strip().lower()
    if scope == "none":
        return None
    if not isinstance(raw_snapshot, Mapping):
        raise PromptSnapshotProjectionError(
            f"ABM {scope!r} access requires an internal snapshot object"
        )

    if scope == "full":
        raw_subgrids = raw_snapshot.get("subgrids")
        if not isinstance(raw_subgrids, Mapping):
            raise PromptSnapshotProjectionError(
                "full ABM snapshot must contain a subgrids object"
            )
        records = []
        for raw_id in sorted(raw_subgrids, key=lambda value: int(value)):
            payload = raw_subgrids[raw_id]
            if not isinstance(payload, Mapping):
                raise PromptSnapshotProjectionError(
                    f"ABM subgrid {raw_id!r} must be an object"
                )
            if "occupants" not in payload:
                raise PromptSnapshotProjectionError(
                    f"ABM subgrid {raw_id!r} must contain occupants for full access"
                )
            records.append(
                build_subgrid_observation(
                    int(raw_id),
                    payload.get("color"),
                    payload.get("features", {}),
                    agent_ids=payload.get("occupants"),
                )
            )
        return validate_abm_prompt_snapshot(
            {"access_scope": "full", "subgrids": records}
        )

    if scope != "personal":
        raise PromptSnapshotProjectionError(
            f"unsupported ABM prompt access scope {access_scope!r}"
        )

    current = build_subgrid_observation(
        raw_snapshot.get("subgrid"),
        raw_snapshot.get("color"),
        raw_snapshot.get("features", {}),
    )
    if not include_adjacent:
        return validate_abm_prompt_snapshot(
            {"access_scope": "personal", "current_subgrid": current}
        )

    raw_adjacent = raw_snapshot.get("adjacent_subgrids", [])
    if not isinstance(raw_adjacent, Sequence) or isinstance(
        raw_adjacent, (str, bytes)
    ):
        raise PromptSnapshotProjectionError(
            "adjacent_subgrids must be a list"
        )
    adjacent: list[dict[str, Any]] = []
    for payload in raw_adjacent:
        if not isinstance(payload, Mapping):
            raise PromptSnapshotProjectionError(
                "each adjacent subgrid must be an object"
            )
        adjacent.append(
            build_subgrid_observation(
                payload.get("subgrid"),
                payload.get("color"),
                payload.get("features", {}),
            )
        )
    adjacent.sort(key=lambda item: item["subgrid_id"])
    return validate_abm_prompt_snapshot(
        {
            "access_scope": "personal_adjacent",
            "current_subgrid": current,
            "adjacent_subgrids": adjacent,
        }
    )


def validate_abm_prompt_snapshot(value: Any) -> dict[str, Any] | None:
    """Validate and detach one canonical prompt-facing ABM snapshot."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise PromptSnapshotProjectionError("ABM prompt snapshot must be an object")
    snapshot = _json_copy(value, label="ABM prompt snapshot")
    scope = snapshot.get("access_scope")
    if scope == "personal":
        expected = {"access_scope", "current_subgrid"}
        records = [snapshot.get("current_subgrid")]
    elif scope == "personal_adjacent":
        expected = {"access_scope", "current_subgrid", "adjacent_subgrids"}
        adjacent = snapshot.get("adjacent_subgrids")
        if not isinstance(adjacent, list):
            raise PromptSnapshotProjectionError(
                "personal_adjacent snapshot requires adjacent_subgrids"
            )
        records = [snapshot.get("current_subgrid"), *adjacent]
    elif scope == "full":
        expected = {"access_scope", "subgrids"}
        subgrids = snapshot.get("subgrids")
        if not isinstance(subgrids, list):
            raise PromptSnapshotProjectionError(
                "full snapshot requires a subgrids list"
            )
        records = list(subgrids)
    else:
        raise PromptSnapshotProjectionError(
            "ABM access_scope must be personal, personal_adjacent, or full"
        )
    if set(snapshot) != expected:
        raise PromptSnapshotProjectionError(
            f"ABM {scope} snapshot must contain exactly {sorted(expected)}"
        )
    seen: set[int] = set()
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {
            "subgrid_id",
            "attributes",
        }:
            raise PromptSnapshotProjectionError(
                "each ABM subgrid record must contain subgrid_id and attributes"
            )
        subgrid_id = record.get("subgrid_id")
        if isinstance(subgrid_id, bool) or not isinstance(subgrid_id, int):
            raise PromptSnapshotProjectionError("subgrid_id must be an integer")
        if subgrid_id in seen:
            raise PromptSnapshotProjectionError(
                f"duplicate ABM subgrid_id {subgrid_id}"
            )
        seen.add(subgrid_id)
        attributes = record.get("attributes")
        if not isinstance(attributes, Mapping):
            raise PromptSnapshotProjectionError("attributes must be an object")
        colour = attributes.get("subgrid_colour")
        if not isinstance(colour, str) or not colour.strip():
            raise PromptSnapshotProjectionError(
                "attributes.subgrid_colour must be a non-empty string"
            )
        if scope == "full":
            if "agent_ids" not in attributes:
                raise PromptSnapshotProjectionError(
                    "full ABM subgrid attributes must contain agent_ids"
                )
            attributes["agent_ids"] = _normalize_agent_ids(
                attributes.get("agent_ids"),
                label=f"subgrid {subgrid_id} attributes.agent_ids",
            )
        elif "agent_ids" in attributes:
            raise PromptSnapshotProjectionError(
                "agent_ids is only available in full ABM snapshots"
            )
    return snapshot


def build_network_prompt_snapshot(
    connected_elements: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate, deduplicate, and sort outgoing connected-element records."""
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    identifiers: dict[tuple[str, str], Any] = {}
    for index, raw in enumerate(connected_elements):
        if not isinstance(raw, Mapping):
            raise PromptSnapshotProjectionError(
                f"connected element {index} must be an object"
            )
        if set(raw) != {"id", "attributes"}:
            raise PromptSnapshotProjectionError(
                "connected element records must contain exactly id and attributes"
            )
        element_id = _validate_identifier(
            raw.get("id"), label=f"connected element {index} id"
        )
        attributes = raw.get("attributes")
        if not isinstance(attributes, Mapping):
            raise PromptSnapshotProjectionError(
                f"connected element {element_id!r} attributes must be an object"
            )
        narrative = attributes.get("narrative")
        if not isinstance(narrative, str):
            raise PromptSnapshotProjectionError(
                f"connected element {element_id!r} narrative must be a string"
            )
        normalized_attributes = _json_copy(
            dict(attributes),
            label=f"connected element {element_id!r} attributes",
        )
        key = _identifier_sort_key(element_id)
        identifiers[key] = element_id
        existing = merged.setdefault(key, {})
        for attribute_name, attribute_value in normalized_attributes.items():
            if attribute_name == "narrative" and existing.get("narrative", "") == "":
                existing[attribute_name] = attribute_value
                continue
            if attribute_name not in existing:
                existing[attribute_name] = attribute_value
            elif existing[attribute_name] != attribute_value and not (
                attribute_name == "narrative" and attribute_value == ""
            ):
                raise PromptSnapshotProjectionError(
                    f"conflicting attribute {attribute_name!r} for connected "
                    f"element {element_id!r}"
                )
    records = [
        {"id": identifiers[key], "attributes": merged[key]}
        for key in sorted(merged)
    ]
    return validate_network_prompt_snapshot({"connected_elements": records})


def validate_network_prompt_snapshot(value: Any) -> dict[str, Any]:
    """Validate and detach the sole prompt-facing network snapshot schema."""
    if not isinstance(value, Mapping) or set(value) != {"connected_elements"}:
        raise PromptSnapshotProjectionError(
            "network prompt snapshot must contain exactly connected_elements"
        )
    connected = value.get("connected_elements")
    if not isinstance(connected, list):
        raise PromptSnapshotProjectionError("connected_elements must be a list")
    snapshot = _json_copy(value, label="network prompt snapshot")
    seen: set[tuple[str, str]] = set()
    previous: tuple[str, str] | None = None
    for index, record in enumerate(snapshot["connected_elements"]):
        if not isinstance(record, Mapping) or set(record) != {"id", "attributes"}:
            raise PromptSnapshotProjectionError(
                "connected element records must contain exactly id and attributes"
            )
        element_id = _validate_identifier(
            record.get("id"), label=f"connected element {index} id"
        )
        key = _identifier_sort_key(element_id)
        if key in seen:
            raise PromptSnapshotProjectionError(
                f"duplicate connected element id {element_id!r}"
            )
        if previous is not None and key < previous:
            raise PromptSnapshotProjectionError(
                "connected_elements must be sorted deterministically"
            )
        previous = key
        seen.add(key)
        attributes = record.get("attributes")
        if not isinstance(attributes, Mapping):
            raise PromptSnapshotProjectionError(
                f"connected element {element_id!r} attributes must be an object"
            )
        if not isinstance(attributes.get("narrative"), str):
            raise PromptSnapshotProjectionError(
                f"connected element {element_id!r} narrative must be a string"
            )
    return snapshot


def connected_element_ids(snapshot: Any) -> list[Any]:
    """Return the IDs authorized by a clean outgoing network snapshot."""
    normalized = validate_network_prompt_snapshot(snapshot)
    return [record["id"] for record in normalized["connected_elements"]]


__all__ = [
    "PromptSnapshotProjectionError",
    "build_network_prompt_snapshot",
    "build_subgrid_observation",
    "connected_element_ids",
    "project_abm_prompt_snapshot",
    "validate_abm_prompt_snapshot",
    "validate_network_prompt_snapshot",
]
