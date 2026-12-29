from __future__ import annotations

from typing import Any


LEFT_COLUMN_X = 180.0
RIGHT_COLUMN_X = 980.0
TOP_MARGIN_Y = 110.0
BOTTOM_MARGIN_Y = 490.0
BASE_CANVAS_HEIGHT = 600
EXTRA_VERTICAL_GAP_Y = 5.0


def _spread_y_positions(count: int) -> list[float]:
    if count <= 0:
        return []
    if count == 1:
        return [(TOP_MARGIN_Y + BOTTOM_MARGIN_Y) / 2.0]
    step = (BOTTOM_MARGIN_Y - TOP_MARGIN_Y) / float(count - 1)
    return [TOP_MARGIN_Y + (step * idx) + (EXTRA_VERTICAL_GAP_Y * idx) for idx in range(count)]


def cross_layer_canvas_height(partition_count: int) -> int:
    """Return the canvas height required for one synthetic partition size."""
    normalized_count = max(0, int(partition_count))
    if normalized_count <= 1:
        return int(BASE_CANVAS_HEIGHT)
    extra_height = EXTRA_VERTICAL_GAP_Y * float(normalized_count - 1)
    return int(max(BASE_CANVAS_HEIGHT, round(BASE_CANVAS_HEIGHT + extra_height)))


def build_cross_layer_node_specs(
    participants: list[dict[str, Any]],
    *,
    label_by_element_id: dict[str, str],
    bottom_layer_key: str,
    top_layer_key: str,
    source_rank_by_element_id: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if not isinstance(participants, list):
        raise ValueError("'participants' must be an array.")

    normalized: list[dict[str, Any]] = []
    role_by_element_id: dict[str, str] = {}
    seen_element_ids: set[str] = set()
    rank_lookup = dict(source_rank_by_element_id or {})

    for idx, participant in enumerate(participants):
        if not isinstance(participant, dict):
            raise ValueError(f"participants[{idx}] must be an object.")

        element_id = str(participant.get("element_id", "")).strip()
        origin_layer_key = str(participant.get("origin_layer_key", "")).strip()
        role = str(participant.get("role", "")).strip().lower()

        if not element_id:
            raise ValueError(f"participants[{idx}] missing required 'element_id'.")
        if not origin_layer_key:
            raise ValueError(f"participants[{idx}] missing required 'origin_layer_key'.")
        if role not in {"bottom", "top"}:
            raise ValueError(
                f"participants[{idx}].role must be 'bottom' or 'top', got '{role}'."
            )
        if element_id in seen_element_ids:
            raise ValueError(f"Duplicate participant element_id '{element_id}'.")

        expected_layer_key = bottom_layer_key if role == "bottom" else top_layer_key
        if origin_layer_key != expected_layer_key:
            raise ValueError(
                f"participants[{idx}] origin_layer_key '{origin_layer_key}' does not match "
                f"the {role} partition layer '{expected_layer_key}'."
            )

        base_label = str(label_by_element_id.get(element_id) or participant.get("label") or element_id)
        normalized.append(
            {
                "element_id": element_id,
                "origin_layer_key": origin_layer_key,
                "role": role,
                "base_label": base_label,
                "display_label": f"{base_label}\n{origin_layer_key} | {role}",
            }
        )
        role_by_element_id[element_id] = role
        seen_element_ids.add(element_id)

    bottom_specs = sorted(
        [item for item in normalized if item["role"] == "bottom"],
        key=lambda item: (
            int(rank_lookup.get(item["element_id"], 10**9)),
            item["base_label"].lower(),
            item["element_id"],
        ),
    )
    top_specs = sorted(
        [item for item in normalized if item["role"] == "top"],
        key=lambda item: (
            int(rank_lookup.get(item["element_id"], 10**9)),
            item["base_label"].lower(),
            item["element_id"],
        ),
    )

    for item, y in zip(bottom_specs, _spread_y_positions(len(bottom_specs))):
        item["x"] = LEFT_COLUMN_X
        item["y"] = y

    for item, y in zip(top_specs, _spread_y_positions(len(top_specs))):
        item["x"] = RIGHT_COLUMN_X
        item["y"] = y

    return bottom_specs + top_specs, role_by_element_id


def validate_cross_layer_edges(
    edge_defs: list[dict[str, Any]],
    *,
    role_by_element_id: dict[str, str],
) -> None:
    if not isinstance(edge_defs, list):
        raise ValueError("'edges' must be an array.")

    for idx, edge_def in enumerate(edge_defs):
        if not isinstance(edge_def, dict):
            raise ValueError(f"edges[{idx}] must be an object.")

        source_id = str(edge_def.get("source_element_id", "")).strip()
        target_id = str(edge_def.get("target_element_id", "")).strip()
        if not source_id or not target_id:
            raise ValueError(
                f"edges[{idx}]: both 'source_element_id' and 'target_element_id' are required."
            )

        source_role = role_by_element_id.get(source_id)
        target_role = role_by_element_id.get(target_id)
        if source_role is None:
            raise ValueError(
                f"edges[{idx}]: source_element_id '{source_id}' is not a declared participant."
            )
        if target_role is None:
            raise ValueError(
                f"edges[{idx}]: target_element_id '{target_id}' is not a declared participant."
            )
        if source_role == target_role:
            raise ValueError(
                f"edges[{idx}] must connect opposite partitions, got {source_role} -> {target_role}."
            )
