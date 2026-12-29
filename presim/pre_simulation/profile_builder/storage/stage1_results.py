"""Analysis artifacts for accepted candidates, independent of final handoffs."""
from __future__ import annotations

from copy import deepcopy
import csv
import io
import json
from typing import Any, Sequence


STAGE1_ARTIFACT_DESCRIPTIONS = {
    "stage1_profiles_csv": "All accepted Stage 1 candidates and their final-selection links.",
    "stage1_profiles_json": "Original Stage 1 candidate content, availability, and provenance (gzip JSON).",
}
POOL_ARTIFACT_KEYS = frozenset({"stage1_profiles_csv", "stage1_profiles_json"})


def candidate_records(
    profiles: Sequence[dict[str, Any]],
    variables: Sequence[str],
    selected_indices: Sequence[int],
    *,
    batch_run_id: str,
    child_run_id: str,
    order_id: str | None,
    agent_type: str,
    first_profile_id: int = 0,
    final_profiles: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Use pool indices, never paths, so duplicate candidates remain distinct."""
    indices = tuple(selected_indices)
    if len(set(indices)) != len(indices) or any(type(i) is not int or i < 0 or i >= len(profiles) for i in indices):
        raise ValueError("Stage 1 selection contains invalid candidate indices")
    if final_profiles is not None and (len(final_profiles) != len(indices) or any(
        tuple(profiles[index]["path"]) != tuple(final["path"])
        for index, final in zip(indices, final_profiles)
    )):
        raise ValueError("Stage 1 selection does not match the final profiles")
    selection = {candidate_index: first_profile_id + offset for offset, candidate_index in enumerate(indices)}
    records = []
    for index, profile in enumerate(profiles):
        path = list(profile["path"])
        if len(path) != len(variables):
            raise ValueError("Stage 1 candidate does not match its categorical variables")
        step = profile.get("step_accepted")
        records.append({
            "candidate_id": f"{child_run_id}:candidate-{index + 1}",
            "batch_run_id": batch_run_id,
            "child_run_id": child_run_id,
            "order_id": order_id,
            "agent_type": agent_type,
            "acceptance_position": index + 1,
            "acceptance_step": int(step) + 1 if step is not None else None,
            "step_accepted": step,
            "selected_for_final": index in selection,
            "final_profile_id": selection.get(index),
            "attributes": dict(zip(variables, path)),
            "path": path,
            "narrative": deepcopy(profile.get("narrative")),
            "raw_response": profile.get("raw_response"),
            "narrative_available": profile.get("narrative") is not None,
            "raw_response_available": profile.get("raw_response") is not None,
            "provenance": {"method": "stage1_boundary_snapshot"},
        })
    return records


def candidate_csv_rows(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    excluded = {"attributes", "path", "narrative", "provenance"}
    metadata = {key for record in records for key in record if key not in excluded} | {"narrative_json", "provenance_method"}
    attributes = {key for record in records for key in record["attributes"]}
    columns = {}
    used = set(metadata)
    for name in sorted(attributes):
        column = name
        if column in metadata:
            column = f"attribute:{name}"
            while column in attributes or column in used:
                column = f"attribute:{column}"
        columns[name] = column
        used.add(column)
    rows = []
    for record in records:
        row = {k: v for k, v in record.items() if k not in excluded}
        # Keep categorical names intact; reserve metadata names explicitly.
        row.update({columns[k]: v for k, v in record["attributes"].items()})
        row["narrative_json"] = json.dumps(record["narrative"], ensure_ascii=False)
        row["provenance_method"] = record["provenance"]["method"]
        rows.append(row)
    return rows


def candidate_csv_bytes(records: Sequence[dict[str, Any]]) -> bytes:
    rows = candidate_csv_rows(records)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def pool_payload(batch_run_id: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": "profile_stage1_pool.v1",
        "batch_run_id": batch_run_id,
        "accepted_count": len(records),
        "selected_count": sum(record["selected_for_final"] for record in records),
        "candidates": records,
    }
