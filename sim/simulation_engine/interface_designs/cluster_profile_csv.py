"""Pure cluster-profile CSV parsing, assignment, and receipt structures.

This module deliberately has no Streamlit dependency so the CSV contract and
the random assignment rules can be tested directly.  Every column header is a
profile variable name and every data row is one complete profile; there is no
agent identity column.
"""

from __future__ import annotations

import csv
import io
import json
import math
import random
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from simulation_engine.contracts.agent_grounding_contract import (
    validate_agent_profile,
)


class ClusterProfileCsvError(ValueError):
    """Raised when a cluster profile CSV cannot be parsed or validated."""

    def __init__(
        self,
        message: str,
        *,
        line: int | None = None,
        column: str | None = None,
    ) -> None:
        self.line = line
        self.column = column
        super().__init__(message)

    @property
    def display_message(self) -> str:
        """Return one actionable message with location detail when known."""

        parts = [str(self)]
        if self.line is not None:
            parts.append(f"Line {self.line}.")
        if self.column:
            parts.append(f"Column: {self.column!r}.")
        return " ".join(parts)


@dataclass(frozen=True, slots=True)
class ProfileAssignment:
    """One child agent paired with a deep-copied source profile."""

    child_id: str
    source_row: int
    profile: dict[str, Any] = field(compare=False)


@dataclass(frozen=True, slots=True)
class ClusterProfileImportReceipt:
    """Everything the Element Setup panel shows after one import."""

    event_id: str
    filename: str
    source_row_count: int
    child_count: int
    distinct_rows_used: int
    repeated_assignments: int
    assignments: tuple[ProfileAssignment, ...]
    column_types: dict[str, tuple[str, ...]]

    @property
    def summary_text(self) -> str:
        message = (
            f"Profiles imported for {self.child_count} "
            f"{'child agent' if self.child_count == 1 else 'child agents'} "
            f"from {self.source_row_count} "
            f"{'CSV row' if self.source_row_count == 1 else 'CSV rows'}."
        )
        if self.repeated_assignments == 1:
            message += " One additional assignment reused a source row."
        elif self.repeated_assignments > 1:
            message += (
                f" {self.repeated_assignments} additional assignments "
                "reused source rows."
            )
        return message


def _normalize_header_name(raw: str) -> str:
    """Apply the validate_agent_profile whitespace rules to one header."""

    return " ".join(str(raw or "").split())


def _json_constant(token: str) -> float:
    # NaN/Infinity literals decode to non-finite floats and are rejected by
    # the finiteness check instead of entering a profile.
    return math.nan if token.strip("-") == "NaN" else math.inf


def _convert_cell(
    raw: str,
    *,
    line: int | None,
    column: str | None,
) -> Any:
    """Infer one typed profile value from a CSV cell."""

    text = str(raw).strip()
    if not text:
        return None
    lowered = text.casefold()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered == "null":
        return None
    try:
        decoded = json.loads(text, parse_constant=_json_constant)
    except ValueError:
        return str(raw)
    # Validate nested JSON too, preserving the offending column in the error.
    try:
        json.dumps(decoded, allow_nan=False)
    except ValueError as exc:
        raise ClusterProfileCsvError(
            "Numeric values must be finite", line=line, column=column
        ) from exc
    return decoded


def _cell_type_label(value: Any) -> str:
    if value is None:
        return "Null"
    if isinstance(value, bool):
        return "Boolean"
    if isinstance(value, int):
        return "Integer"
    if isinstance(value, float):
        return "Decimal"
    if isinstance(value, str):
        return "Text"
    return "JSON"


def profile_column_types(
    profiles: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[str, ...]]:
    """Return each column's observed inferred types in first-seen order."""

    observed: dict[str, dict[str, None]] = {}
    for profile in profiles:
        for name, value in dict(profile).items():
            observed.setdefault(str(name), {})[_cell_type_label(value)] = None
    return {
        name: tuple(types) for name, types in observed.items()
    }


def parse_cluster_profile_csv(content: bytes) -> list[dict[str, Any]]:
    """Parse one CSV file into validated complete profile dictionaries."""

    if not isinstance(content, (bytes, bytearray)):
        raise ClusterProfileCsvError("CSV content must be raw bytes")
    try:
        text = bytes(content).decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ClusterProfileCsvError(
            "The file must be UTF-8 encoded CSV text"
        ) from exc

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        header_cells = next(reader, None)
    except csv.Error as exc:
        raise ClusterProfileCsvError(f"Malformed CSV: {exc}") from exc
    if header_cells is None:
        raise ClusterProfileCsvError("The file is empty", line=1)
    if all(str(cell).strip() == "" for cell in header_cells):
        raise ClusterProfileCsvError(
            "The first row must contain profile variable names", line=1
        )

    headers: list[str] = []
    seen_headers: dict[str, str] = {}
    for cell in header_cells:
        name = _normalize_header_name(cell)
        if not name:
            raise ClusterProfileCsvError(
                "Column names cannot be blank", line=1
            )
        key = name.casefold()
        if key in seen_headers:
            raise ClusterProfileCsvError(
                f"Duplicate column name: {seen_headers[key]} and {name} "
                "resolve to the same profile variable",
                line=1,
                column=name,
            )
        seen_headers[key] = name
        headers.append(name)

    profiles: list[dict[str, Any]] = []
    record_index = 0
    while True:
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise ClusterProfileCsvError(
                f"Malformed CSV: {exc}", line=reader.line_num or 1
            ) from exc
        line = reader.line_num
        record_index += 1
        if not row:
            record_index -= 1
            continue
        if len(row) != len(headers):
            raise ClusterProfileCsvError(
                f"Data row {record_index} has {len(row)} cells but the "
                f"header defines {len(headers)} columns",
                line=line,
            )
        profile: dict[str, Any] = {}
        for name, cell in zip(headers, row):
            profile[name] = _convert_cell(cell, line=line, column=name)
        try:
            profiles.append(validate_agent_profile(profile))
        except ValueError as exc:
            raise ClusterProfileCsvError(
                f"Data row {record_index} is not a valid profile: {exc}",
                line=line,
            ) from exc

    if not profiles:
        raise ClusterProfileCsvError(
            "The file needs at least one data row after the header",
            line=reader.line_num or 1,
        )
    return profiles


def assign_cluster_profiles(
    profiles: Sequence[Mapping[str, Any]],
    child_ids: Sequence[str],
    *,
    rng: random.Random,
) -> list[ProfileAssignment]:
    """Randomly pair complete source rows with the cluster's child agents.

    Distinct source rows are preferred.  When there are fewer rows than
    children, every row is used once before rows repeat, and the completed
    index list is shuffled before it is paired with the sorted child IDs.
    """

    if not profiles:
        raise ValueError("At least one source profile is required")
    sorted_child_ids = sorted(str(child_id) for child_id in child_ids)
    if any(not child_id.strip() for child_id in sorted_child_ids):
        raise ValueError("Child agent IDs cannot be blank")
    if len(set(sorted_child_ids)) != len(sorted_child_ids):
        raise ValueError("Child agent IDs must be unique")
    if not sorted_child_ids:
        raise ValueError("The cluster has no child agents")

    row_count = len(profiles)
    child_count = len(sorted_child_ids)
    if row_count >= child_count:
        indices = rng.sample(range(row_count), child_count)
    else:
        indices = list(range(row_count))
        while len(indices) < child_count:
            indices.append(rng.randrange(row_count))
        rng.shuffle(indices)

    return [
        ProfileAssignment(
            child_id=child_id,
            source_row=index + 1,
            profile=deepcopy(dict(profiles[index])),
        )
        for child_id, index in zip(sorted_child_ids, indices)
    ]


def build_cluster_profile_import_receipt(
    *,
    event_id: str,
    filename: str,
    profiles: Sequence[Mapping[str, Any]],
    assignments: Sequence[ProfileAssignment],
) -> ClusterProfileImportReceipt:
    """Summarize one completed import for display and session storage."""

    distinct_rows = len({assignment.source_row for assignment in assignments})
    return ClusterProfileImportReceipt(
        event_id=str(event_id),
        filename=str(filename or "profiles.csv"),
        source_row_count=len(profiles),
        child_count=len(assignments),
        distinct_rows_used=distinct_rows,
        repeated_assignments=len(assignments) - distinct_rows,
        assignments=tuple(assignments),
        column_types=profile_column_types(profiles),
    )


_EXAMPLE_CSV_COLUMNS = (
    "age",
    "income",
    "employment_status",
    "risk_tolerance",
    "is_manager",
)
_EXAMPLE_CSV_ROWS = (
    (34, 72000, "full_time", 0.65, "false"),
    (51, 95000, "full_time", 0.35, "true"),
    (26, 41000, "part_time", 0.80, "false"),
)


def example_cluster_profile_csv() -> str:
    """Return the downloadable example file with correct CSV escaping."""

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(_EXAMPLE_CSV_COLUMNS)
    writer.writerows(_EXAMPLE_CSV_ROWS)
    return buffer.getvalue()


__all__ = [
    "ClusterProfileCsvError",
    "ClusterProfileImportReceipt",
    "ProfileAssignment",
    "assign_cluster_profiles",
    "build_cluster_profile_import_receipt",
    "example_cluster_profile_csv",
    "parse_cluster_profile_csv",
    "profile_column_types",
]
