"""Canonical profile-variable and Pathway Builder validation helpers.

The Profile Builder manifest deliberately keeps routing metadata outside the
``profile`` object.  Pathway inference must therefore use an explicit profile
schema instead of rediscovering variables from flattened runtime records.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any


PROFILE_VARIABLE_CONTRACT_VERSION = "profile_variables.v1"
RESERVED_PROFILE_METADATA_FIELDS = frozenset(
    {
        "id",
        "source_profile_id",
        "type",
        "element_id",
        "agent_type",
    }
)


class ProfileVariableContractError(ValueError):
    """Raised when profile variables cross the metadata/data boundary."""


def is_reserved_profile_metadata_field(value: Any) -> bool:
    """Return whether a flattened-record field is routing metadata.

    Canonical profile objects must still be validated with
    :func:`canonical_profile_variables`, which rejects metadata.  This
    predicate exists for the legacy/runtime boundary where profile variables
    and routing fields share one record.
    """
    name = str(value).strip()
    return bool(
        name.startswith("_")
        or name.casefold() in RESERVED_PROFILE_METADATA_FIELDS
    )


def _name(value: Any, *, label: str) -> str:
    name = str(value).strip()
    if not name:
        raise ProfileVariableContractError(f"{label} must be non-empty")
    if is_reserved_profile_metadata_field(name):
        raise ProfileVariableContractError(
            f"{label} {name!r} is reserved metadata"
        )
    return name


def normalize_variable_names(
    values: Iterable[Any],
    *,
    minimum: int = 0,
    sort_names: bool = False,
) -> list[str]:
    """Validate a variable universe and optionally return canonical ordering."""
    if isinstance(values, (str, bytes)):
        values = [values]
    output: list[str] = []
    seen: dict[str, str] = {}
    for position, raw_value in enumerate(values):
        name = _name(raw_value, label=f"Profile variable {position + 1}")
        folded = name.casefold()
        if folded in seen:
            raise ProfileVariableContractError(
                "Duplicate profile variable after case normalization: "
                f"{seen[folded]!r} and {name!r}"
            )
        seen[folded] = name
        output.append(name)
    if len(output) < int(minimum):
        raise ProfileVariableContractError(
            f"Profile schema requires at least {int(minimum)} variables"
        )
    if sort_names:
        output.sort(key=lambda item: (item.casefold(), item))
    return output


def canonical_profile_variables(
    profile: Mapping[str, Any],
    *,
    minimum: int = 0,
    sort_names: bool = False,
) -> list[str]:
    """Return variables from a canonical manifest ``profile`` object.

    Reject routing metadata so misplaced fields such as ``element_id`` and
    ``agent_type`` trigger a validation error instead of disappearing silently.
    """
    if not isinstance(profile, Mapping):
        raise ProfileVariableContractError("Agent profile must be an object")
    return normalize_variable_names(
        profile.keys(), minimum=minimum, sort_names=sort_names
    )


def flattened_profile_variable_names(
    record: Mapping[str, Any],
    *,
    minimum: int = 0,
    sort_names: bool = False,
) -> list[str]:
    """Return validated variable names from a flattened runtime record.

    This is a compatibility helper for records that do not carry an explicit
    schema.  Current runtime flows should prefer catalog/manifest variable
    names and :func:`project_profile_values`.
    """
    if not isinstance(record, Mapping):
        raise ProfileVariableContractError("Runtime agent must be an object")
    return normalize_variable_names(
        (
            str(raw_name).strip()
            for raw_name in record
            if not is_reserved_profile_metadata_field(raw_name)
        ),
        minimum=minimum,
        sort_names=sort_names,
    )


def profile_schema_fingerprint(agent_type: Any, variable_names: Iterable[Any]) -> str:
    """Return the order-independent schema identity used by orders and sampling."""
    variables = normalize_variable_names(variable_names, sort_names=True)
    payload = {
        "contract_version": PROFILE_VARIABLE_CONTRACT_VERSION,
        "agent_type": " ".join(str(agent_type or "").split()),
        "variables": [name.casefold() for name in variables],
    }
    body = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def project_profile_values(
    agent_record: Mapping[str, Any],
    variable_names: Iterable[Any],
    *,
    reject_unknown_variables: bool = True,
) -> dict[str, Any]:
    """Project a flattened runtime agent through an explicit canonical schema."""
    if not isinstance(agent_record, Mapping):
        raise ProfileVariableContractError("Runtime agent must be an object")
    variables = normalize_variable_names(variable_names)
    missing = [name for name in variables if name not in agent_record]
    if missing:
        raise ProfileVariableContractError(
            f"Runtime agent is missing canonical profile variables: {missing}"
        )
    if reject_unknown_variables:
        expected = set(variables)
        unexpected: list[str] = []
        for raw_name in agent_record:
            name = str(raw_name).strip()
            if not name:
                continue
            if is_reserved_profile_metadata_field(name):
                continue
            if name not in expected:
                unexpected.append(name)
        if unexpected:
            raise ProfileVariableContractError(
                "Runtime agent profile schema differs from the canonical manifest; "
                f"unexpected={sorted(unexpected)}"
            )
    return {name: agent_record[name] for name in variables}


def validate_selected_groups(
    groups: Iterable[Iterable[Any]],
    variable_names: Iterable[Any],
    *,
    depth: int | None = None,
    require_nonempty: bool = False,
) -> list[tuple[str, ...]]:
    """Validate exact, unique groups against a canonical variable universe."""
    variables = normalize_variable_names(variable_names)
    known = set(variables)
    output: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for group_index, raw_group in enumerate(groups or [], start=1):
        group = normalize_variable_names(raw_group)
        if depth is not None and len(group) != int(depth):
            raise ProfileVariableContractError(
                f"Selected group {group_index} has depth {len(group)}, expected {depth}"
            )
        unknown = sorted(set(group) - known)
        if unknown:
            raise ProfileVariableContractError(
                f"Selected group {group_index} uses unknown variables: {unknown}"
            )
        key = tuple(sorted(group, key=lambda item: (item.casefold(), item)))
        if key in seen:
            raise ProfileVariableContractError(
                f"Duplicate selected variable group: {list(key)}"
            )
        seen.add(key)
        output.append(key)
    if require_nonempty and not output:
        raise ProfileVariableContractError("At least one selected group is required")
    return output


def _required_pathway_text(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProfileVariableContractError(f"{label} must be non-empty")
    return " ".join(value.split())


def validate_canonical_pathways(
    pathways: Any,
    variable_names: Iterable[Any],
    *,
    require_explanations: bool = False,
    max_reasonings_per_group: int | None = 1,
) -> list[dict[str, Any]] | None:
    """Validate only the current edge/pathway shapes and variable membership."""
    if pathways is None or pathways == []:
        return None
    if not isinstance(pathways, list):
        raise ProfileVariableContractError("Agent pathways must be an array or null")
    variables = normalize_variable_names(variable_names)
    known = set(variables)
    maximum = (
        None
        if max_reasonings_per_group is None
        else max(1, int(max_reasonings_per_group))
    )
    output: list[dict[str, Any]] = []
    group_record_counts: dict[tuple[str, ...], int] = {}
    group_mechanisms: dict[tuple[str, ...], set[str]] = {}
    for record_index, raw_record in enumerate(pathways, start=1):
        if not isinstance(raw_record, Mapping):
            raise ProfileVariableContractError(
                f"Pathway record {record_index} must be an object"
            )
        item = json.loads(
            json.dumps(dict(raw_record), ensure_ascii=False, allow_nan=False)
        )
        reserved_keys = [
            str(key)
            for key in item
            if is_reserved_profile_metadata_field(key)
        ]
        if reserved_keys:
            raise ProfileVariableContractError(
                f"Pathway record {record_index} contains reserved metadata fields: "
                f"{sorted(reserved_keys)}"
            )
        kind = _required_pathway_text(
            item.get("kind"), label=f"Pathway record {record_index} kind"
        ).lower()
        if kind == "edge":
            source = _name(
                item.get("source_var"),
                label=f"Pathway record {record_index} source_var",
            )
            target = _name(
                item.get("target_var"),
                label=f"Pathway record {record_index} target_var",
            )
            if source.casefold() == target.casefold():
                raise ProfileVariableContractError(
                    f"Pathway record {record_index} endpoints must differ"
                )
            unknown = sorted({source, target} - known)
            if unknown:
                raise ProfileVariableContractError(
                    f"Pathway record {record_index} uses unknown variables: {unknown}"
                )
            if item.get("group_size") != 2:
                raise ProfileVariableContractError(
                    f"Pathway record {record_index} group_size must equal 2"
                )
            group_key = tuple(
                sorted((source, target), key=lambda value: (value.casefold(), value))
            )
            group_record_counts[group_key] = group_record_counts.get(group_key, 0) + 1
            if maximum is not None and group_record_counts[group_key] > maximum:
                raise ProfileVariableContractError(
                    f"Pathway record {record_index} exceeds max_reasonings_per_group"
                )
            mechanism = _required_pathway_text(
                item.get("mechanism"),
                label=f"Pathway record {record_index} mechanism",
            )
            mechanism_key = mechanism.casefold()
            seen = group_mechanisms.setdefault(group_key, set())
            if mechanism_key in seen:
                raise ProfileVariableContractError(
                    f"Pathway record {record_index} duplicates a group mechanism"
                )
            seen.add(mechanism_key)
            if "reasoning" in item and _required_pathway_text(
                item.get("reasoning"),
                label=f"Pathway record {record_index} reasoning",
            ) != mechanism:
                raise ProfileVariableContractError(
                    f"Pathway record {record_index} reasoning must match mechanism"
                )
            if require_explanations:
                _required_pathway_text(
                    item.get("explanation"),
                    label=f"Pathway record {record_index} explanation",
                )
            output.append(item)
            continue
        if kind != "pathway":
            raise ProfileVariableContractError(
                f"Pathway record {record_index} kind must be 'edge' or 'pathway'"
            )
        raw_variables = item.get("variables")
        if not isinstance(raw_variables, list):
            raise ProfileVariableContractError(
                f"Pathway record {record_index} variables must be an array"
            )
        group = normalize_variable_names(raw_variables, minimum=3)
        unknown = sorted(set(group) - known)
        if unknown:
            raise ProfileVariableContractError(
                f"Pathway record {record_index} uses unknown variables: {unknown}"
            )
        if item.get("group_size") != len(group):
            raise ProfileVariableContractError(
                f"Pathway record {record_index} group_size must equal {len(group)}"
            )
        group_key = tuple(
            sorted(group, key=lambda value: (value.casefold(), value))
        )
        group_record_counts[group_key] = group_record_counts.get(group_key, 0) + 1
        if group_record_counts[group_key] > 1:
            raise ProfileVariableContractError(
                f"Pathway record {record_index} duplicates a variable group"
            )
        entries = item.get("entries")
        reasonings = item.get("reasonings")
        if entries is not None:
            if not isinstance(entries, list) or not entries:
                raise ProfileVariableContractError(
                    f"Pathway record {record_index} entries must be non-empty"
                )
            if maximum is not None and len(entries) > maximum:
                raise ProfileVariableContractError(
                    f"Pathway record {record_index} exceeds max_reasonings_per_group"
                )
            normalized_mechanisms: list[str] = []
            for entry_index, entry in enumerate(entries, start=1):
                if not isinstance(entry, Mapping):
                    raise ProfileVariableContractError(
                        f"Pathway record {record_index} entry {entry_index} must be an object"
                    )
                reserved_entry_keys = [
                    str(key)
                    for key in entry
                    if is_reserved_profile_metadata_field(key)
                ]
                if reserved_entry_keys:
                    raise ProfileVariableContractError(
                        f"Pathway record {record_index} entry {entry_index} contains "
                        f"reserved metadata fields: {sorted(reserved_entry_keys)}"
                    )
                mechanism = _required_pathway_text(
                    entry.get("mechanism"),
                    label=(
                        f"Pathway record {record_index} entry {entry_index} mechanism"
                    ),
                )
                mechanism_key = mechanism.casefold()
                seen = group_mechanisms.setdefault(group_key, set())
                if mechanism_key in seen:
                    raise ProfileVariableContractError(
                        f"Pathway record {record_index} duplicates a group mechanism"
                    )
                seen.add(mechanism_key)
                normalized_mechanisms.append(mechanism)
                if "reasoning" in entry and _required_pathway_text(
                    entry.get("reasoning"),
                    label=(
                        f"Pathway record {record_index} entry {entry_index} reasoning"
                    ),
                ) != mechanism:
                    raise ProfileVariableContractError(
                        f"Pathway record {record_index} entry {entry_index} reasoning "
                        "must match mechanism"
                    )
                if require_explanations:
                    _required_pathway_text(
                        entry.get("explanation"),
                        label=(
                            f"Pathway record {record_index} entry {entry_index} explanation"
                        ),
                    )
            if reasonings is not None:
                if not isinstance(reasonings, list) or [
                    _required_pathway_text(
                        value,
                        label=f"Pathway record {record_index} reasoning",
                    )
                    for value in reasonings
                ] != normalized_mechanisms:
                    raise ProfileVariableContractError(
                        f"Pathway record {record_index} entries and reasonings disagree"
                    )
        elif reasonings is not None:
            if not isinstance(reasonings, list) or not reasonings:
                raise ProfileVariableContractError(
                    f"Pathway record {record_index} reasonings must be non-empty"
                )
            if maximum is not None and len(reasonings) > maximum:
                raise ProfileVariableContractError(
                    f"Pathway record {record_index} exceeds max_reasonings_per_group"
                )
            for reasoning_index, reasoning in enumerate(reasonings, start=1):
                mechanism = _required_pathway_text(
                    reasoning,
                    label=(
                        f"Pathway record {record_index} reasoning {reasoning_index}"
                    ),
                )
                mechanism_key = mechanism.casefold()
                seen = group_mechanisms.setdefault(group_key, set())
                if mechanism_key in seen:
                    raise ProfileVariableContractError(
                        f"Pathway record {record_index} duplicates a group mechanism"
                    )
                seen.add(mechanism_key)
            if require_explanations:
                raise ProfileVariableContractError(
                    f"Pathway record {record_index} requires entries with explanations"
                )
        else:
            raise ProfileVariableContractError(
                f"Pathway record {record_index} requires entries or reasonings"
            )
        output.append(item)
    return output


__all__ = [
    "PROFILE_VARIABLE_CONTRACT_VERSION",
    "RESERVED_PROFILE_METADATA_FIELDS",
    "ProfileVariableContractError",
    "canonical_profile_variables",
    "flattened_profile_variable_names",
    "is_reserved_profile_metadata_field",
    "normalize_variable_names",
    "profile_schema_fingerprint",
    "project_profile_values",
    "validate_canonical_pathways",
    "validate_selected_groups",
]
