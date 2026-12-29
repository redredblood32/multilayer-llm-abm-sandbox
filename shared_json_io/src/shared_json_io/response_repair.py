"""One local repair pass over a parsed response that failed its stage validator.

Matching is pure and stage-agnostic. Each role owns a ``RepairPolicy`` naming the
registered object locations it may touch; everything else stays opaque, and the
role's own validator remains the only acceptance authority.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import copy
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any


POLICY_VERSION = "response_repair.v1"
MATCH_THRESHOLD = 0.90
MATCH_MARGIN = 0.05
_SNIPPET_LIMIT = 300


def _fold(text: str) -> str:
    return " ".join(text.split()).casefold()


def similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


@dataclass(frozen=True)
class Names:
    """Allowed names at one location, folded once per response context."""

    exact: frozenset[str]
    folded: tuple[tuple[str, str], ...]


def names(allowed: Iterable[str]) -> Names:
    unique = sorted(set(allowed))
    return Names(frozenset(unique), tuple((_fold(name), name) for name in unique))


@dataclass(frozen=True)
class Match:
    target: str
    score: float
    runner_up: float


def best_match(
    name: str,
    allowed: Names,
    *,
    scorer: Callable[[str, str], float] = similarity,
) -> Match | None:
    """Return the sole confident match for an unknown name, or None."""
    if name in allowed.exact or not allowed.folded:
        return None
    folded = _fold(name)
    scored = sorted(
        ((scorer(folded, candidate), target) for candidate, target in allowed.folded),
        key=lambda item: (-item[0], item[1]),
    )
    score, target = scored[0]
    runner_up = scored[1][0] if len(scored) > 1 else 0.0
    # Rounded so 0.95 - 0.90 sits on the inclusive margin, not just under it.
    if score < MATCH_THRESHOLD or round(score - runner_up, 9) < MATCH_MARGIN:
        return None
    return Match(target, score, runner_up)


@dataclass(frozen=True)
class Shape:
    """Registered fields of one object; unlisted fields are never entered."""

    fields: Names
    objects: Mapping[str, Shape] = field(default_factory=dict)
    lists: Mapping[str, Shape] = field(default_factory=dict)
    references: Mapping[str, Names] = field(default_factory=dict)


@dataclass(frozen=True)
class RepairPolicy:
    name: str
    root: Shape
    rules: tuple[Callable[[dict[str, Any], Callable[..., None]], None], ...] = ()


@dataclass(frozen=True)
class RepairOutcome:
    corrections: tuple[dict[str, Any], ...]
    normalized: Any = None
    error: Exception | None = None

    @property
    def valid(self) -> bool:
        return self.error is None


def _snippet(value: Any) -> Any:
    return value[:_SNIPPET_LIMIT] if isinstance(value, str) else value


def _correction(path, rule, original, replacement, match=None) -> dict[str, Any]:
    record = {
        "path": path,
        "rule": rule,
        "original": _snippet(original),
        "replacement": _snippet(replacement),
    }
    if match is not None:
        record["score"] = round(match.score, 4)
        record["runner_up"] = round(match.runner_up, 4)
    return record


def _unique_targets(
    sources: Iterable[Any], allowed: Names
) -> dict[Any, Match]:
    """Keep matches that neither merge two sources nor reach a present name."""
    present = list(sources)
    matches = {
        source: match
        for source in present
        if isinstance(source, str) and (match := best_match(source, allowed))
    }
    targets = [match.target for match in matches.values()]
    return {
        source: match
        for source, match in matches.items()
        if targets.count(match.target) == 1 and match.target not in present
    }


def _rename_fields(value: dict, shape: Shape, path: str, corrections: list) -> None:
    renames = _unique_targets(value, shape.fields)
    if not renames:
        return
    items = list(value.items())
    value.clear()
    for key, item in items:
        match = renames.get(key)
        if match is not None:
            corrections.append(
                _correction(f"{path}/{key}", "field_name", key, match.target, match)
            )
        value[match.target if match is not None else key] = item


@lru_cache(maxsize=128)
def _field_shape(fields: tuple[str, ...]) -> Shape:
    return Shape(names(fields))


def repair_missing_fields(value, fields: tuple[str, ...], path: str, corrections: list):
    """Correct missing keys at this object only; never change the caller's values."""
    if not isinstance(value, dict) or all(key in value for key in fields):
        return value
    candidate = value.copy()
    _rename_fields(candidate, _field_shape(fields), path, corrections)
    return candidate


def _repair_references(value: dict, shape: Shape, path: str, corrections: list) -> None:
    for name, allowed in shape.references.items():
        current = value.get(name)
        if isinstance(current, str):
            match = best_match(current, allowed)
            if match is not None:
                value[name] = match.target
                corrections.append(
                    _correction(f"{path}/{name}", "reference", current, match.target, match)
                )
        elif isinstance(current, list):
            replacements = _unique_targets(current, allowed)
            for index, item in enumerate(current):
                match = replacements.get(item) if isinstance(item, str) else None
                if match is not None:
                    current[index] = match.target
                    corrections.append(
                        _correction(f"{path}/{name}/{index}", "reference", item, match.target, match)
                    )


def _walk(value: dict, shape: Shape, path: str, corrections: list) -> None:
    _rename_fields(value, shape, path, corrections)
    _repair_references(value, shape, path, corrections)
    for name, child in shape.objects.items():
        if isinstance(value.get(name), dict):
            _walk(value[name], child, f"{path}/{name}", corrections)
    for name, child in shape.lists.items():
        if isinstance(value.get(name), list):
            for index, item in enumerate(value[name]):
                if isinstance(item, dict):
                    _walk(item, child, f"{path}/{name}/{index}", corrections)


def repair_after_validation_failure(
    parsed: Mapping[str, Any],
    *,
    initial_error: Exception,
    policy: RepairPolicy,
    validate: Callable[[Any], Any],
) -> RepairOutcome:
    """Revalidate one corrected copy; other exception types propagate."""
    candidate = copy.deepcopy(dict(parsed))
    corrections: list[dict[str, Any]] = []
    _walk(candidate, policy.root, "", corrections)

    def record(path, rule, original, replacement):
        corrections.append(_correction(path, rule, original, replacement))

    for rule in policy.rules:
        rule(candidate, record)
    if not corrections:
        return RepairOutcome((), error=initial_error)
    try:
        normalized = validate(candidate)
    except type(initial_error) as exc:
        return RepairOutcome(tuple(corrections), error=exc)
    return RepairOutcome(tuple(corrections), normalized=normalized)


__all__ = [
    "MATCH_MARGIN",
    "MATCH_THRESHOLD",
    "POLICY_VERSION",
    "Match",
    "Names",
    "RepairOutcome",
    "RepairPolicy",
    "Shape",
    "best_match",
    "names",
    "repair_after_validation_failure",
    "repair_missing_fields",
    "similarity",
]
