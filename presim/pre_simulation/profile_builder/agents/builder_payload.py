from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import re
from typing import Any

from pre_simulation.profile_builder.domain.category_labels import canonical_category_label
from pre_simulation.shared.json_repair import repair_json_object


BUILDER_INTEGER_RANGE_RE = re.compile(r"^(?P<lower>\d+)[_-](?P<upper>\d+)$")
BUILDER_K_RANGE_RE = re.compile(r"^(?P<lower>\d+)k_(?P<upper>\d+)k$", re.IGNORECASE)
BUILDER_UNDER_K_RE = re.compile(r"^under_(?P<upper>\d+)k$", re.IGNORECASE)
BUILDER_K_PLUS_RE = re.compile(r"^(?P<lower>\d+)k_plus$", re.IGNORECASE)
BUILDER_PLUS_RE = re.compile(r"^(?P<lower>\d+)_plus$", re.IGNORECASE)
BUILDER_TRAILING_PLUS_RE = re.compile(r"^(?P<lower>\d+)\+$")
BUILDER_COUNT_RE = re.compile(
    r"^(?P<count>\d+)_(?P<label>vehicle|vehicles|person|persons)$",
    re.IGNORECASE,
)
BUILDER_COUNT_PLUS_RE = re.compile(
    r"^(?P<lower>\d+)plus_(?P<label>vehicle|vehicles|person|persons)$",
    re.IGNORECASE,
)
BUILDER_INTEGER_STRING_RE = re.compile(r"^[+-]?\d+(?:\.0*)?$")


@dataclass(frozen=True)
class BuilderNumericSpec:
    lower: int
    upper: int | None
    upper_inclusive: bool
    allow_label_literal: bool = False
    literal_value: int | None = None


def decode_builder_response_payload(raw_response: Any) -> dict[str, Any]:
    """Repair and decode a builder response into a JSON object."""
    payload = repair_json_object(raw_response)
    if payload is None:
        raise ValueError("Builder response must decode to a JSON object.")
    return payload


def decode_builder_profiles_array(raw_response: Any) -> list[Any]:
    """Repair and decode the builder response's ``profiles`` array."""
    payload = decode_builder_response_payload(raw_response)
    if set(payload.keys()) != {"profiles"}:
        raise ValueError('Builder response must contain exactly one top-level key: "profiles".')
    profiles_raw = payload.get("profiles")
    if not isinstance(profiles_raw, list):
        raise ValueError("Builder response must include a JSON array in 'profiles'.")
    return profiles_raw


def validate_builder_profile_payload(
    profile_payload: dict[str, Any],
    expected_assignment: dict[str, str],
) -> dict[str, Any]:
    expected_keys = tuple(expected_assignment.keys())
    actual_keys = tuple(str(key) for key in profile_payload.keys())

    missing_keys = [key for key in expected_keys if key not in profile_payload]
    extra_keys = [key for key in actual_keys if key not in expected_assignment]
    if missing_keys or extra_keys:
        messages: list[str] = ["Profile keys must exactly match the Approved Path."]
        if missing_keys:
            messages.append(f"Missing keys: {', '.join(missing_keys)}.")
        if extra_keys:
            messages.append(f"Extra keys: {', '.join(extra_keys)}.")
        raise ValueError(" ".join(messages))

    normalised_payload: dict[str, Any] = {}
    for key in expected_keys:
        actual_value = profile_payload[key]
        approved_value = expected_assignment[key]
        normalised_payload[key] = validate_builder_profile_value(
            key,
            actual_value,
            approved_value,
        )
    return normalised_payload


def validate_builder_profile_value(
    key: str,
    actual_value: Any,
    approved_value: str,
) -> Any:
    numeric_spec = parse_builder_numeric_spec(approved_value)
    if numeric_spec is None:
        if isinstance(actual_value, (dict, list)):
            raise ValueError(
                f"Value for '{key}' must be a scalar sampled from approved category "
                f"{approved_value!r}."
            )
        return actual_value

    # An echoed category label is accepted for every band; spacing, dash and
    # case variants of the label count as the same label.
    if isinstance(actual_value, str) and (
        canonical_category_label(actual_value) == canonical_category_label(approved_value)
    ):
        return numeric_spec.literal_value if numeric_spec.literal_value is not None else approved_value

    integer_value = coerce_builder_integer(actual_value)
    if integer_value is None:
        raise ValueError(
            f"Value for '{key}' must be an integer JSON number satisfying approved band {approved_value!r}."
        )
    if integer_value < numeric_spec.lower:
        raise ValueError(
            f"Value for '{key}' must be within approved band {approved_value!r}; received {integer_value}."
        )
    if numeric_spec.upper is None:
        return integer_value
    if numeric_spec.upper_inclusive and integer_value > numeric_spec.upper:
        raise ValueError(
            f"Value for '{key}' must be within approved band {approved_value!r}; received {integer_value}."
        )
    if not numeric_spec.upper_inclusive and integer_value >= numeric_spec.upper:
        raise ValueError(
            f"Value for '{key}' must be within approved band {approved_value!r}; received {integer_value}."
        )
    return integer_value


def coerce_builder_integer(value: Any) -> int | None:
    if isinstance(value, str):
        text = value.strip()
        if not BUILDER_INTEGER_STRING_RE.fullmatch(text):
            return None
        value = float(text)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric_value = float(value)
    if not isfinite(numeric_value) or not numeric_value.is_integer():
        return None
    return int(numeric_value)


def parse_builder_numeric_spec(approved_value: str) -> BuilderNumericSpec | None:
    text = canonical_category_label(approved_value)
    if not text:
        return None

    match = BUILDER_INTEGER_RANGE_RE.fullmatch(text)
    if match:
        return BuilderNumericSpec(
            lower=int(match.group("lower")),
            upper=int(match.group("upper")),
            upper_inclusive=True,
        )

    match = BUILDER_K_RANGE_RE.fullmatch(text)
    if match:
        return BuilderNumericSpec(
            lower=int(match.group("lower")) * 1000,
            upper=int(match.group("upper")) * 1000,
            upper_inclusive=True,
        )

    match = BUILDER_UNDER_K_RE.fullmatch(text)
    if match:
        return BuilderNumericSpec(
            lower=0,
            upper=int(match.group("upper")) * 1000,
            upper_inclusive=False,
        )

    match = BUILDER_K_PLUS_RE.fullmatch(text)
    if match:
        return BuilderNumericSpec(
            lower=int(match.group("lower")) * 1000,
            upper=None,
            upper_inclusive=True,
        )

    match = BUILDER_PLUS_RE.fullmatch(text)
    if match:
        return BuilderNumericSpec(
            lower=int(match.group("lower")),
            upper=None,
            upper_inclusive=True,
        )

    match = BUILDER_TRAILING_PLUS_RE.fullmatch(text)
    if match:
        lower = int(match.group("lower"))
        return BuilderNumericSpec(
            lower=lower,
            upper=None,
            upper_inclusive=True,
            allow_label_literal=True,
            literal_value=lower,
        )

    match = BUILDER_COUNT_RE.fullmatch(text)
    if match:
        count = int(match.group("count"))
        return BuilderNumericSpec(
            lower=count,
            upper=count,
            upper_inclusive=True,
            allow_label_literal=True,
            literal_value=count,
        )

    match = BUILDER_COUNT_PLUS_RE.fullmatch(text)
    if match:
        lower = int(match.group("lower"))
        return BuilderNumericSpec(
            lower=lower,
            upper=None,
            upper_inclusive=True,
            allow_label_literal=True,
            literal_value=lower,
        )

    return None
