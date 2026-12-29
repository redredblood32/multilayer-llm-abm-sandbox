"""Internal row and public JSON identities."""
from dataclasses import dataclass, field
import hashlib
import json
from typing import TypedDict


class DistillationCatalog(TypedDict):
    schema: str
    run_id: str
    decisions: list
    coverage: list
    provenance: dict


class DistillationResult(TypedDict):
    schema: str
    run_id: str
    cards: list
    analysis_by_cohort: dict
    decision_functions: list
    coverage: list
    provenance: dict


def digest(value):
    encoder = json.JSONEncoder(sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    value_hash = hashlib.sha256()
    for chunk in encoder.iterencode(value):
        value_hash.update(chunk.encode())
    return value_hash.hexdigest()


@dataclass
class Answer:
    id: str
    agent: str | int
    person: str | None
    arm: str | None
    choice: str
    profile: dict | None
    history: dict
    shown: dict
    aliases: list
    tokens: list
    expanded: list
    polarity: dict
    parsed: bool
    unmapped: int
    # Only v2 designs attach the independent decision and task context.
    context: tuple = ()


@dataclass
class Decision:
    meta: dict
    rows: list[Answer] = field(default_factory=list)
    missing: list = field(default_factory=list)
