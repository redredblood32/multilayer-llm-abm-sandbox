"""Deterministic profile-cohort selection for pathway-depth calibration."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import math
import re

from pre_simulation.shared.contracts.profile_variable_contract import (
    flattened_profile_variable_names,
    normalize_variable_names,
)


@dataclass(frozen=True)
class CalibrationSettings:
    """Controls the representative cohort used to learn pathway depth."""

    fraction: float = 0.05
    minimum_profiles: int = 1
    maximum_profiles: int = 100
    strategy: str = "deterministic_diverse"


@dataclass(frozen=True)
class CalibrationSelection:
    """Stable calibration selection expressed in source-row coordinates."""

    population_count: int
    selected_count: int
    selected_profile_indices: tuple[int, ...]
    selected_agent_ids: tuple[str, ...]
    settings: CalibrationSettings


def _normalise_settings(settings: CalibrationSettings | None) -> CalibrationSettings:
    settings = settings or CalibrationSettings()
    try:
        fraction = float(settings.fraction)
    except (TypeError, ValueError):
        fraction = 0.05
    if not math.isfinite(fraction):
        fraction = 0.05
    fraction = min(1.0, max(0.01, fraction))
    minimum = max(1, int(settings.minimum_profiles or 1))
    maximum = max(minimum, int(settings.maximum_profiles or minimum))
    strategy = str(settings.strategy or "deterministic_diverse").strip()
    if strategy != "deterministic_diverse":
        strategy = "deterministic_diverse"
    return CalibrationSettings(
        fraction=fraction,
        minimum_profiles=minimum,
        maximum_profiles=maximum,
        strategy=strategy,
    )


def calibration_profile_count(
    population_count: int,
    settings: CalibrationSettings | None = None,
) -> int:
    """Return the bounded calibration-cohort size for a population."""
    settings = _normalise_settings(settings)
    population_count = max(0, int(population_count or 0))
    if population_count < settings.minimum_profiles:
        return population_count
    requested = int(math.ceil(settings.fraction * population_count))
    return min(
        population_count,
        settings.maximum_profiles,
        max(settings.minimum_profiles, requested),
    )


def _profile_keys(
    profiles: list[dict],
    variable_names: Iterable[str] | None = None,
) -> tuple[str, ...]:
    if variable_names is not None:
        return tuple(normalize_variable_names(variable_names))
    keys: list[str] = []
    seen = set()
    for profile in profiles or []:
        for key in flattened_profile_variable_names(dict(profile or {})):
            folded = key.casefold()
            if folded in seen:
                continue
            seen.add(folded)
            keys.append(key)
    return tuple(keys)


def _normalise_value(value) -> str:
    if value is None:
        return "missing:"
    if isinstance(value, bool):
        return f"bool:{int(value)}"
    if isinstance(value, int):
        return f"number:{value}"
    if isinstance(value, float):
        if math.isnan(value):
            return "missing:"
        if math.isinf(value):
            return f"number:{value}"
        try:
            return f"number:{Decimal(str(value)).normalize()}"
        except InvalidOperation:
            return f"number:{value}"
    if isinstance(value, (dict, list, tuple)):
        try:
            return "json:" + json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            )
        except (TypeError, ValueError):
            pass
    text = re.sub(r"\s+", " ", str(value or "").strip().lower())
    return "missing:" if not text else f"text:{text}"


def _profile_tokens(profile: dict, keys: tuple[str, ...]) -> tuple[str, ...]:
    profile = dict(profile or {})
    return tuple(_normalise_value(profile.get(key)) for key in keys)


def _hamming_distance(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    if not left and not right:
        return 0.0
    width = max(1, len(left), len(right))
    differences = sum(
        left[position] != right[position]
        for position in range(min(len(left), len(right)))
    ) + abs(len(left) - len(right))
    return differences / width


def select_calibration_profiles(
    profiles: list[dict],
    settings: CalibrationSettings | None = None,
    *,
    variable_names: Iterable[str] | None = None,
) -> CalibrationSelection:
    """Select a deterministic, value-diverse calibration cohort."""
    settings = _normalise_settings(settings)
    profiles = [dict(profile or {}) for profile in profiles or []]
    population_count = len(profiles)
    selected_count = calibration_profile_count(population_count, settings)
    if selected_count <= 0:
        return CalibrationSelection(
            population_count=population_count,
            selected_count=0,
            selected_profile_indices=(),
            selected_agent_ids=(),
            settings=settings,
        )

    keys = _profile_keys(profiles, variable_names)
    tokens = [_profile_tokens(profile, keys) for profile in profiles]
    frequencies = [
        Counter(row[position] for row in tokens)
        for position in range(len(keys))
    ]
    rarity_scores = [
        sum(
            1.0 / max(1, frequencies[position][token])
            for position, token in enumerate(row)
        )
        for row in tokens
    ]

    first_index = max(
        range(population_count),
        key=lambda index: (rarity_scores[index], -index),
    )
    selected = [first_index]
    selected_set = {first_index}
    while len(selected) < selected_count:
        candidates = [
            index for index in range(population_count) if index not in selected_set
        ]
        next_index = max(
            candidates,
            key=lambda index: (
                min(
                    _hamming_distance(tokens[index], tokens[selected_index])
                    for selected_index in selected
                ),
                rarity_scores[index],
                -index,
            ),
        )
        selected.append(next_index)
        selected_set.add(next_index)

    selected_indices = tuple(selected)
    return CalibrationSelection(
        population_count=population_count,
        selected_count=len(selected_indices),
        selected_profile_indices=selected_indices,
        selected_agent_ids=tuple(
            str(profiles[index].get("id", index)) for index in selected_indices
        ),
        settings=settings,
    )


__all__ = [
    "CalibrationSelection",
    "CalibrationSettings",
    "calibration_profile_count",
    "select_calibration_profiles",
]
