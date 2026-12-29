"""Per-layer Agent spawn authoring for the ABM grid.

This module owns the complete spawn-design stage: source-layer discovery,
configuration validation, deterministic placement, preview rendering, and
namespaced Streamlit session state.  It deliberately does not import the main
simulation interface so it can be tested and reused without creating a circular
dependency.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from io import BytesIO
import math
import random
import re
from typing import Any, Callable, Mapping, MutableMapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import streamlit as st

from simulation_engine.interface_designs.configuration_fragment_routing import configuration_action_triggered, configuration_event_kwargs

from simulation_engine.interface_designs.ui_feedback import (
    compact_items,
    metrics_line,
    render_empty_state,
    render_issue,
    render_locked_summary,
    toast_success,
)


SPAWN_STATE_SCHEMA_VERSION = 2
DEFAULT_SPAWN_SEED = 42
DEFAULT_SHAPE_PROBABILITY = 0.70

PATTERN_UNIFORM = "uniform"
PATTERN_LINEAR = "linear"
PATTERN_CIRCULAR_RING = "circular_ring"
# Kept as a public name for callers; the canonical serialized value is new in v2.
PATTERN_CIRCULAR = PATTERN_CIRCULAR_RING
SPAWN_PATTERNS = (PATTERN_UNIFORM, PATTERN_LINEAR, PATTERN_CIRCULAR_RING)

LINE_PRESETS = (
    "north_edge",
    "south_edge",
    "west_edge",
    "east_edge",
    "center_horizontal",
    "center_vertical",
    "diagonal_nw_se",
    "diagonal_ne_sw",
)
CIRCLE_ANCHORS = (
    "north",
    "north_east",
    "east",
    "south_east",
    "south",
    "south_west",
    "west",
    "north_west",
    "center",
)

PATTERN_LABELS = {
    PATTERN_UNIFORM: "Uniform Random",
    PATTERN_LINEAR: "Linear",
    PATTERN_CIRCULAR_RING: "Circular Ring",
}
LINE_PRESET_LABELS = {
    "north_edge": "North edge",
    "south_edge": "South edge",
    "west_edge": "West edge",
    "east_edge": "East edge",
    "center_horizontal": "Center horizontal",
    "center_vertical": "Center vertical",
    "diagonal_nw_se": "NW–SE diagonal",
    "diagonal_ne_sw": "NE–SW diagonal",
}
CIRCLE_ANCHOR_LABELS = {
    "north": "North",
    "north_east": "North East",
    "east": "East",
    "south_east": "South East",
    "south": "South",
    "south_west": "South West",
    "west": "West",
    "north_west": "North West",
    "center": "Center",
}

_LAYER_COLORS = (
    "#0F766E",
    "#2563EB",
    "#DC2626",
    "#7C3AED",
    "#D97706",
    "#0891B2",
    "#65A30D",
    "#DB2777",
)
_STATE_PREFIX = "abm_spawn_"


class SpawnDesignError(ValueError):
    """Raised when layer discovery or spawn generation is invalid."""


def _spawn_error_guidance(error: Any, *, phase: str) -> str:
    """Translate Spawn diagnostics into stable recovery guidance."""

    text = str(error or "").casefold()
    if "capacity" in text:
        return "Increase cell capacity or reduce overlapping placements, then try again."
    if "grid" in text or "subgrid" in text or "position" in text:
        return "Review the grid geometry and layer placement settings, then try again."
    if "artifact" in text or "locked spawn state" in text:
        return "Reload a compatible artifact or unlock and recreate Spawn Design."
    if "duplicate" in text or "agent" in text:
        return "Review the affected agent and layer identifiers, then try again."
    if phase == "preview":
        return "Review the selected layer settings and save each layer before locking Spawn Design."
    return "Review the Spawn Design settings and try again."


@dataclass(frozen=True, slots=True)
class SpawnLayerSpec:
    """One non-synthetic topology layer containing canonical Agents."""

    layer_id: int
    layer_key: str
    layer_label: str
    agent_ids: tuple[str, ...]
    agent_types: tuple[str, ...]

    @property
    def state_key(self) -> str:
        return str(self.layer_id)

    @property
    def display_label(self) -> str:
        detail = self.layer_label or self.layer_key
        base = f"Layer {self.layer_id}"
        if detail and detail.casefold() != base.casefold():
            base = f"{base} — {detail}"
        type_text = ", ".join(self.agent_types) if self.agent_types else "untyped"
        count = len(self.agent_ids)
        noun = "Agent" if count == 1 else "Agents"
        return f"{base} · {count} {noun} · {type_text}"


@dataclass(frozen=True, slots=True)
class SpawnGenerationResult:
    """Validated positions for all configured Agent layers."""

    positions: dict[str, list[int]]
    positions_by_layer: dict[int, dict[str, list[int]]]
    occupancy: dict[tuple[int, int], tuple[str, ...]]
    required_cell_capacity: int
    shape_cells_by_layer: dict[int, tuple[tuple[int, int], ...]]
    shape_agent_ids_by_layer: dict[int, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class SpawnDesignRenderResult:
    """State transition returned to the parent ABM authoring section."""

    locked: bool
    just_locked: bool = False
    just_unlocked: bool = False
    positions: dict[str, list[int]] | None = None
    error: str | None = None


def _natural_sort_key(value: str) -> tuple[Any, ...]:
    return tuple(
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(value))
    )


def _is_synthetic_layer(layer: Any) -> bool:
    return str(getattr(layer, "layer_kind", "") or "").strip() == "cross_layer_synthetic"


def _descriptor_runtime_ids(
    agent_descriptors: Mapping[Any, Any],
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    alias_to_runtime_id: dict[str, str] = {}
    descriptor_by_runtime_id: dict[str, dict[str, Any]] = {}
    for raw_key, raw_descriptor in dict(agent_descriptors or {}).items():
        descriptor = dict(raw_descriptor or {}) if isinstance(raw_descriptor, Mapping) else {}
        key = str(raw_key)
        runtime_id = str(descriptor.get("id", key) or key)
        if runtime_id in descriptor_by_runtime_id:
            raise SpawnDesignError(f"Duplicate Agent runtime ID: {runtime_id}")
        descriptor_by_runtime_id[runtime_id] = descriptor
        alias_to_runtime_id[key] = runtime_id
        alias_to_runtime_id[runtime_id] = runtime_id
    return alias_to_runtime_id, descriptor_by_runtime_id


def collect_spawn_layers(
    layers: Sequence[Any],
    agent_descriptors: Mapping[Any, Any],
) -> list[SpawnLayerSpec]:
    """Collect and validate canonical Agent membership by source layer."""

    alias_to_runtime_id, descriptors = _descriptor_runtime_ids(agent_descriptors)
    layer_specs: list[SpawnLayerSpec] = []
    membership: dict[str, int] = {}
    seen_layer_ids: set[int] = set()

    indexed_layers = [
        (index, layer)
        for index, layer in enumerate(list(layers or []))
        if not _is_synthetic_layer(layer)
    ]
    indexed_layers.sort(
        key=lambda item: (int(getattr(item[1], "layer_id", 0) or 0), item[0])
    )

    for source_index, layer in indexed_layers:
        layer_id = int(getattr(layer, "layer_id", 0) or 0)
        node_agent_ids: set[str] = set()
        for node in list(getattr(layer, "nodes", []) or []):
            node_id = str(getattr(node, "id", "") or "").strip()
            runtime_id = alias_to_runtime_id.get(node_id)
            if runtime_id:
                node_agent_ids.add(runtime_id)
        if not node_agent_ids:
            continue
        if layer_id <= 0:
            raise SpawnDesignError(
                f"Agent layer at source index {source_index} has an invalid layer ID."
            )
        if layer_id in seen_layer_ids:
            raise SpawnDesignError(f"Duplicate Agent layer ID: {layer_id}")
        seen_layer_ids.add(layer_id)

        for agent_id in node_agent_ids:
            previous_layer = membership.get(agent_id)
            if previous_layer is not None and previous_layer != layer_id:
                raise SpawnDesignError(
                    f"Agent {agent_id} appears in both layer {previous_layer} "
                    f"and layer {layer_id}."
                )
            membership[agent_id] = layer_id

        agent_types = sorted(
            {
                str(descriptors[agent_id].get("agent_type", "") or "").strip()
                for agent_id in node_agent_ids
                if str(descriptors[agent_id].get("agent_type", "") or "").strip()
            },
            key=_natural_sort_key,
        )
        layer_specs.append(
            SpawnLayerSpec(
                layer_id=layer_id,
                layer_key=str(getattr(layer, "layer_key", "") or "").strip(),
                layer_label=str(getattr(layer, "layer_label", "") or "").strip(),
                agent_ids=tuple(sorted(node_agent_ids, key=_natural_sort_key)),
                agent_types=tuple(agent_types),
            )
        )

    missing_ids = sorted(set(descriptors) - set(membership), key=_natural_sort_key)
    if missing_ids:
        preview = ", ".join(missing_ids[:5])
        suffix = "" if len(missing_ids) <= 5 else f" and {len(missing_ids) - 5} more"
        raise SpawnDesignError(
            "Agent descriptors are not assigned to a source layer: "
            f"{preview}{suffix}."
        )
    return layer_specs


def normalize_spawn_config(
    raw_config: Mapping[str, Any],
    *,
    grid_size: int | None = None,
) -> dict[str, Any]:
    """Return one canonical, JSON-serializable layer spawn configuration."""

    if not isinstance(raw_config, Mapping):
        raise SpawnDesignError("Spawn configuration must be an object.")
    pattern = str(raw_config.get("pattern", PATTERN_UNIFORM) or "").strip().lower()
    if pattern not in SPAWN_PATTERNS:
        raise SpawnDesignError(f"Unsupported spawn pattern: {pattern!r}")

    if pattern == PATTERN_UNIFORM:
        return {
            "pattern": PATTERN_UNIFORM,
            "strength": 0.0,
            "line_preset": None,
            "circle_anchor": None,
            "radius_cells": None,
        }

    raw_strength = raw_config.get("strength", DEFAULT_SHAPE_PROBABILITY)
    if isinstance(raw_strength, bool):
        raise SpawnDesignError("Shape probability must be a number from 0 to 1.")
    try:
        strength = float(raw_strength)
    except (TypeError, ValueError) as exc:
        raise SpawnDesignError(
            "Shape probability must be a number from 0 to 1."
        ) from exc
    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise SpawnDesignError("Shape probability must be between 0 and 1.")

    line_preset: str | None = None
    circle_anchor: str | None = None
    radius_cells: int | None = None
    if pattern == PATTERN_LINEAR:
        line_preset = str(
            raw_config.get("line_preset", "north_edge") or ""
        ).strip().lower()
        if line_preset not in LINE_PRESETS:
            raise SpawnDesignError(f"Unsupported line preset: {line_preset!r}")
    else:
        circle_anchor = str(
            raw_config.get("circle_anchor", "north") or ""
        ).strip().lower()
        if circle_anchor not in CIRCLE_ANCHORS:
            raise SpawnDesignError(
                f"Unsupported circular-ring location: {circle_anchor!r}"
            )
        raw_radius = raw_config.get(
            "radius_cells",
            default_circle_radius(grid_size) if grid_size is not None else 1,
        )
        if isinstance(raw_radius, bool):
            raise SpawnDesignError("Circular-ring radius must be a whole number.")
        try:
            radius_cells = int(raw_radius)
        except (TypeError, ValueError) as exc:
            raise SpawnDesignError(
                "Circular-ring radius must be a whole number."
            ) from exc
        if radius_cells != raw_radius or radius_cells < 1:
            raise SpawnDesignError("Circular-ring radius must be at least 1 cell.")
        if grid_size is not None and radius_cells > maximum_circle_radius(grid_size):
            raise SpawnDesignError(
                "Circular-ring radius is too large for the current grid."
            )
    return {
        "pattern": pattern,
        "strength": strength,
        "line_preset": line_preset,
        "circle_anchor": circle_anchor,
        "radius_cells": radius_cells,
    }


def default_spawn_config() -> dict[str, Any]:
    return {
        "pattern": PATTERN_UNIFORM,
        "strength": 0.0,
        "line_preset": None,
        "circle_anchor": None,
        "radius_cells": None,
    }


def maximum_circle_radius(grid_size: int) -> int:
    """Largest positive radius whose anchored ring fits inside the square."""

    size = int(grid_size)
    if size < 3:
        raise SpawnDesignError(
            "Circular rings require a grid that is at least 3 × 3 cells."
        )
    return max(1, (size - 1) // 2)


def default_circle_radius(grid_size: int) -> int:
    size = int(grid_size)
    return min(maximum_circle_radius(size), max(1, int(round(size / 4))))


def _circle_center(
    anchor: str,
    *,
    grid_size: int,
    radius_cells: int,
) -> tuple[float, float]:
    limit = float(int(grid_size) - 1)
    radius = float(radius_cells)
    midpoint = limit / 2.0
    centers = {
        "north": (midpoint, radius),
        "north_east": (limit - radius, radius),
        "east": (limit - radius, midpoint),
        "south_east": (limit - radius, limit - radius),
        "south": (midpoint, limit - radius),
        "south_west": (radius, limit - radius),
        "west": (radius, midpoint),
        "north_west": (radius, radius),
        "center": (midpoint, midpoint),
    }
    return centers[anchor]


def build_shape_cells(
    config: Mapping[str, Any],
    *,
    grid_size: int,
) -> tuple[tuple[int, int], ...]:
    """Return deterministic literal cells for one line or circular ring."""

    size = int(grid_size)
    if size <= 0:
        raise SpawnDesignError("Grid size must be positive.")
    normalized = normalize_spawn_config(config, grid_size=size)
    pattern = normalized["pattern"]
    if pattern == PATTERN_UNIFORM:
        return ()
    if pattern == PATTERN_LINEAR:
        preset = normalized["line_preset"]
        midpoint = size // 2
        predicates = {
            "north_edge": lambda x, y: y == 0,
            "south_edge": lambda x, y: y == size - 1,
            "west_edge": lambda x, y: x == 0,
            "east_edge": lambda x, y: x == size - 1,
            "center_horizontal": lambda x, y: y == midpoint,
            "center_vertical": lambda x, y: x == midpoint,
            "diagonal_nw_se": lambda x, y: x == y,
            "diagonal_ne_sw": lambda x, y: x + y == size - 1,
        }
        return tuple(
            (x, y)
            for y in range(size)
            for x in range(size)
            if predicates[preset](x, y)
        )

    radius = int(normalized["radius_cells"])
    center_x, center_y = _circle_center(
        str(normalized["circle_anchor"]),
        grid_size=size,
        radius_cells=radius,
    )
    radial_errors = {
        (x, y): abs(math.hypot(x - center_x, y - center_y) - radius)
        for y in range(size)
        for x in range(size)
    }
    candidates = tuple(
        cell for cell, error in radial_errors.items() if error <= 0.5
    )
    if candidates:
        return candidates
    minimum_error = min(radial_errors.values())
    return tuple(
        cell
        for cell, error in radial_errors.items()
        if math.isclose(error, minimum_error, rel_tol=0.0, abs_tol=1e-12)
    )


def _stable_layer_seed(seed: int, layer_spec: SpawnLayerSpec) -> int:
    material = (
        f"{int(seed)}:{layer_spec.layer_id}:{layer_spec.layer_key}:"
        f"{','.join(layer_spec.agent_ids)}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def validate_initial_positions(
    positions: Mapping[str, Sequence[int]],
    *,
    expected_agent_ids: Sequence[str],
    grid_size: int,
    cell_capacity: int,
) -> None:
    """Validate complete Agent coverage, coordinates, and shared capacity."""

    expected = {str(agent_id) for agent_id in expected_agent_ids}
    actual = {str(agent_id) for agent_id in positions}
    if actual != expected:
        missing = sorted(expected - actual, key=_natural_sort_key)
        extra = sorted(actual - expected, key=_natural_sort_key)
        details: list[str] = []
        if missing:
            details.append("missing " + ", ".join(missing[:5]))
        if extra:
            details.append("unknown " + ", ".join(extra[:5]))
        raise SpawnDesignError(
            "Initial positions do not cover the Agent registry exactly"
            + (": " + "; ".join(details) if details else ".")
        )

    occupancy: dict[tuple[int, int], int] = {}
    for agent_id, raw_position in positions.items():
        if (
            not isinstance(raw_position, Sequence)
            or isinstance(raw_position, (str, bytes))
            or len(raw_position) != 2
        ):
            raise SpawnDesignError(f"Invalid position for {agent_id}: {raw_position!r}")
        if any(isinstance(value, bool) for value in raw_position):
            raise SpawnDesignError(f"Invalid position for {agent_id}: {raw_position!r}")
        try:
            x, y = int(raw_position[0]), int(raw_position[1])
        except (TypeError, ValueError) as exc:
            raise SpawnDesignError(
                f"Invalid position for {agent_id}: {raw_position!r}"
            ) from exc
        if x != raw_position[0] or y != raw_position[1]:
            raise SpawnDesignError(f"Invalid position for {agent_id}: {raw_position!r}")
        if not (0 <= x < int(grid_size) and 0 <= y < int(grid_size)):
            raise SpawnDesignError(
                f"Position for {agent_id} is outside the grid: {[x, y]}"
            )
        cell = (x, y)
        occupancy[cell] = occupancy.get(cell, 0) + 1
        if occupancy[cell] > int(cell_capacity):
            raise SpawnDesignError(f"Cell capacity exceeded at position {cell}.")


def generate_initial_positions(
    layer_specs: Sequence[SpawnLayerSpec],
    layer_configs: Mapping[Any, Mapping[str, Any]],
    *,
    grid_size: int,
    subgrid_size: int,
    cell_capacity: int,
    seed: int,
) -> SpawnGenerationResult:
    """Generate deterministic cell-level geometry on the shared environment."""

    grid_size = int(grid_size)
    subgrid_size = int(subgrid_size)
    cell_capacity = int(cell_capacity)
    seed = int(seed)
    if grid_size <= 0 or subgrid_size <= 0 or grid_size % subgrid_size != 0:
        raise SpawnDesignError("Grid and subgrid geometry is invalid.")
    if cell_capacity <= 0:
        raise SpawnDesignError("Cell capacity must be positive.")

    configs = {str(key): value for key, value in dict(layer_configs or {}).items()}
    normalized_configs: dict[str, dict[str, Any]] = {}
    for layer_spec in layer_specs:
        if layer_spec.state_key not in configs:
            raise SpawnDesignError(
                f"Layer {layer_spec.layer_id} has no saved spawn configuration."
            )
        normalized_configs[layer_spec.state_key] = normalize_spawn_config(
            configs[layer_spec.state_key],
            grid_size=grid_size,
        )

    all_cells = tuple(
        (x, y) for y in range(grid_size) for x in range(grid_size)
    )
    occupancy_lists: dict[tuple[int, int], list[str]] = {
        cell: [] for cell in all_cells
    }
    positions: dict[str, list[int]] = {}
    positions_by_layer: dict[int, dict[str, list[int]]] = {}
    shape_cells_by_layer: dict[int, tuple[tuple[int, int], ...]] = {}
    shape_agent_ids_by_layer: dict[int, tuple[str, ...]] = {}

    for layer_spec in sorted(layer_specs, key=lambda spec: spec.layer_id):
        rng = random.Random(_stable_layer_seed(seed, layer_spec))
        config = normalized_configs[layer_spec.state_key]
        strength = float(config["strength"])
        shape_cells = build_shape_cells(config, grid_size=grid_size)
        shape_count = math.floor(len(layer_spec.agent_ids) * strength + 0.5)

        # At zero probability no shape-selection randomness is consumed. This
        # intentionally makes Linear/Circular at 0% byte-for-byte equivalent
        # to Uniform Random for the same layer and seed.
        shuffled_agent_ids = list(layer_spec.agent_ids)
        if shape_count:
            rng.shuffle(shuffled_agent_ids)
            shape_agent_ids = tuple(shuffled_agent_ids[:shape_count])
        else:
            shape_agent_ids = ()
        shape_agent_set = set(shape_agent_ids)

        layer_positions: dict[str, list[int]] = {}
        if shape_count and not shape_cells:
            raise SpawnDesignError(
                f"Layer {layer_spec.layer_id} has no cells for its selected shape."
            )

        # Strict-shape Agents are balanced across candidate cells. Capacity is
        # measured after all layers are placed and elevated as needed.
        for agent_id in shape_agent_ids:
            minimum_occupancy = min(
                len(occupancy_lists[cell]) for cell in shape_cells
            )
            least_occupied = [
                cell
                for cell in shape_cells
                if len(occupancy_lists[cell]) == minimum_occupancy
            ]
            chosen_cell = rng.choice(least_occupied)
            occupancy_lists[chosen_cell].append(agent_id)
            position = [int(chosen_cell[0]), int(chosen_cell[1])]
            positions[agent_id] = position
            layer_positions[agent_id] = position

        # The remainder is genuinely uniform over every cell. It can land on a
        # guide cell by chance and is deliberately not capacity-filtered.
        for agent_id in layer_spec.agent_ids:
            if agent_id in shape_agent_set:
                continue
            chosen_cell = rng.choice(all_cells)
            occupancy_lists[chosen_cell].append(agent_id)
            position = [int(chosen_cell[0]), int(chosen_cell[1])]
            positions[agent_id] = position
            layer_positions[agent_id] = position

        positions_by_layer[layer_spec.layer_id] = layer_positions
        shape_cells_by_layer[layer_spec.layer_id] = shape_cells
        shape_agent_ids_by_layer[layer_spec.layer_id] = shape_agent_ids

    expected_agent_ids = [
        agent_id for layer_spec in layer_specs for agent_id in layer_spec.agent_ids
    ]
    maximum_generated_occupancy = max(
        (len(agent_ids) for agent_ids in occupancy_lists.values()),
        default=0,
    )
    required_cell_capacity = max(cell_capacity, maximum_generated_occupancy)
    validate_initial_positions(
        positions,
        expected_agent_ids=expected_agent_ids,
        grid_size=grid_size,
        cell_capacity=required_cell_capacity,
    )
    return SpawnGenerationResult(
        positions=positions,
        positions_by_layer=positions_by_layer,
        occupancy={
            cell: tuple(agent_ids)
            for cell, agent_ids in occupancy_lists.items()
            if agent_ids
        },
        required_cell_capacity=required_cell_capacity,
        shape_cells_by_layer=shape_cells_by_layer,
        shape_agent_ids_by_layer=shape_agent_ids_by_layer,
    )


def render_spawn_preview(
    *,
    generation: SpawnGenerationResult,
    layer_specs: Sequence[SpawnLayerSpec],
    grid_size: int,
    subgrid_size: int,
    visible_layer_ids: Sequence[int],
    title: str,
) -> Figure:
    """Render a white ABM grid with deterministic, preview-only dot offsets."""

    visible = {int(layer_id) for layer_id in visible_layer_ids}
    ordered_specs = sorted(layer_specs, key=lambda spec: spec.layer_id)
    color_by_layer = spawn_layer_colors(ordered_specs)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_facecolor("white")
    for spec in ordered_specs:
        if spec.layer_id not in visible:
            continue
        guide_color = color_by_layer[spec.layer_id]
        for x, y in generation.shape_cells_by_layer.get(spec.layer_id, ()):
            ax.add_patch(
                Rectangle(
                    (float(x), float(grid_size - y - 1)),
                    1.0,
                    1.0,
                    facecolor=guide_color,
                    edgecolor=guide_color,
                    linewidth=0.8,
                    alpha=0.14,
                    zorder=0,
                )
            )
    for axis_tick in range(int(grid_size) + 1):
        width = 1.2 if axis_tick % int(subgrid_size) == 0 else 0.35
        color = "#475569" if axis_tick % int(subgrid_size) == 0 else "#CBD5E1"
        ax.axhline(axis_tick, color=color, linewidth=width, zorder=1)
        ax.axvline(axis_tick, color=color, linewidth=width, zorder=1)

    draw_agent_position_overlay(
        ax,
        positions_by_layer=generation.positions_by_layer,
        layer_specs=ordered_specs,
        grid_size=grid_size,
        visible_layer_ids=visible,
    )

    ax.set_xlim(0, int(grid_size))
    ax.set_ylim(0, int(grid_size))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(str(title))
    fig.tight_layout()
    return fig


def spawn_layer_colors(
    layer_specs: Sequence[SpawnLayerSpec],
) -> dict[int, str]:
    """Return the stable preview color assigned to every source Agent layer."""

    return {
        spec.layer_id: _LAYER_COLORS[index % len(_LAYER_COLORS)]
        for index, spec in enumerate(
            sorted(layer_specs, key=lambda spec: spec.layer_id)
        )
    }


def locked_position_rows(
    *,
    layer_specs: Sequence[SpawnLayerSpec],
    positions: Mapping[Any, Sequence[Any]],
) -> tuple[tuple[int, str, int, int], ...]:
    """Return a deterministic, cache-safe representation of locked positions."""

    normalized_positions = {
        str(agent_id): (int(position[0]), int(position[1]))
        for agent_id, position in dict(positions or {}).items()
        if isinstance(position, Sequence)
        and not isinstance(position, (str, bytes))
        and len(position) == 2
    }
    return tuple(
        (
            int(spec.layer_id),
            str(agent_id),
            normalized_positions[str(agent_id)][0],
            normalized_positions[str(agent_id)][1],
        )
        for spec in sorted(layer_specs, key=lambda item: item.layer_id)
        for agent_id in spec.agent_ids
        if str(agent_id) in normalized_positions
    )


def positions_by_layer_from_rows(
    position_rows: Sequence[Sequence[Any]],
) -> dict[int, dict[str, list[int]]]:
    """Expand cache-safe position rows into the preview mapping."""

    positions_by_layer: dict[int, dict[str, list[int]]] = {}
    for row in position_rows:
        if len(row) != 4:
            continue
        layer_id, agent_id, x, y = row
        positions_by_layer.setdefault(int(layer_id), {})[str(agent_id)] = [
            int(x),
            int(y),
        ]
    return positions_by_layer


def draw_agent_position_overlay(
    ax: Any,
    *,
    positions_by_layer: Mapping[Any, Mapping[Any, Sequence[Any]]],
    layer_specs: Sequence[SpawnLayerSpec],
    grid_size: int,
    visible_layer_ids: Sequence[int] | set[int] | None = None,
) -> int:
    """Draw deterministic per-layer Agent dots over an existing ABM grid."""

    ordered_specs = sorted(layer_specs, key=lambda spec: spec.layer_id)
    visible = (
        {int(layer_id) for layer_id in visible_layer_ids}
        if visible_layer_ids is not None
        else {int(spec.layer_id) for spec in ordered_specs}
    )
    color_by_layer = spawn_layer_colors(ordered_specs)
    visible_agents: list[tuple[int, str, list[int]]] = []
    for spec in ordered_specs:
        if spec.layer_id not in visible:
            continue
        raw_layer_positions = dict(
            positions_by_layer.get(spec.layer_id, {}) or {}
        )
        for agent_id in spec.agent_ids:
            raw_position = raw_layer_positions.get(agent_id)
            if (
                not isinstance(raw_position, Sequence)
                or isinstance(raw_position, (str, bytes))
                or len(raw_position) != 2
            ):
                continue
            visible_agents.append(
                (
                    int(spec.layer_id),
                    str(agent_id),
                    [int(raw_position[0]), int(raw_position[1])],
                )
            )

    grouped: dict[tuple[int, int], list[tuple[int, str, list[int]]]] = {}
    for entry in visible_agents:
        grouped.setdefault((entry[2][0], entry[2][1]), []).append(entry)

    point_x: dict[int, list[float]] = {layer_id: [] for layer_id in visible}
    point_y: dict[int, list[float]] = {layer_id: [] for layer_id in visible}
    for cell, occupants in grouped.items():
        ordered = sorted(occupants, key=lambda item: _natural_sort_key(item[1]))
        count = len(ordered)
        for index, (layer_id, _agent_id, _position) in enumerate(ordered):
            if count == 1:
                offset_x = offset_y = 0.0
            else:
                angle = (2.0 * math.pi * index) / count
                radius = min(0.32, 0.12 + 0.025 * count)
                offset_x = radius * math.cos(angle)
                offset_y = radius * math.sin(angle)
            point_x[layer_id].append(float(cell[0]) + 0.5 + offset_x)
            point_y[layer_id].append(
                float(grid_size) - float(cell[1]) - 0.5 + offset_y
            )

    for spec in ordered_specs:
        if spec.layer_id not in visible:
            continue
        ax.scatter(
            point_x.get(spec.layer_id, []),
            point_y.get(spec.layer_id, []),
            s=48,
            c=color_by_layer[spec.layer_id],
            edgecolors="#0F172A",
            linewidths=0.55,
            zorder=3,
        )

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor=color_by_layer[spec.layer_id],
            markeredgecolor="#0F172A",
            label=f"Layer {spec.layer_id} ({len(spec.agent_ids)})",
        )
        for spec in ordered_specs
        if spec.layer_id in visible
    ]
    if handles:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return len(visible_agents)


def ensure_spawn_design_state(
    session_state: MutableMapping[str, Any],
    *,
    layer_specs: Sequence[SpawnLayerSpec] | None = None,
) -> None:
    """Initialize and reconcile the namespaced spawn authoring state."""

    session_state.setdefault("abm_spawn_design_locked", False)
    session_state.setdefault("abm_spawn_seed", DEFAULT_SPAWN_SEED)
    session_state.setdefault("abm_spawn_seed_snapshot", int(session_state["abm_spawn_seed"]))
    session_state.setdefault("abm_spawn_layer_drafts", {})
    session_state.setdefault("abm_spawn_saved_layer_configs", {})
    session_state.setdefault("abm_spawn_initial_positions", {})
    session_state.setdefault("abm_spawn_required_cell_capacity", None)
    session_state.setdefault("abm_spawn_shape_cells_by_layer", {})
    session_state.setdefault("abm_spawn_shape_agent_ids_by_layer", {})
    session_state.setdefault("abm_spawn_preview_scope", "selected")
    session_state.setdefault("abm_spawn_selected_layer_id", None)
    session_state.setdefault("abm_spawn_error", None)

    if layer_specs is None:
        return
    valid_keys = {spec.state_key for spec in layer_specs}
    drafts = {
        str(key): dict(value)
        for key, value in dict(session_state["abm_spawn_layer_drafts"] or {}).items()
        if str(key) in valid_keys and isinstance(value, Mapping)
    }
    saved = {
        str(key): dict(value)
        for key, value in dict(
            session_state["abm_spawn_saved_layer_configs"] or {}
        ).items()
        if str(key) in valid_keys and isinstance(value, Mapping)
    }
    for spec in layer_specs:
        drafts.setdefault(spec.state_key, default_spawn_config())
    session_state["abm_spawn_layer_drafts"] = drafts
    session_state["abm_spawn_saved_layer_configs"] = saved

    valid_layer_ids = {spec.layer_id for spec in layer_specs}
    selected = session_state.get("abm_spawn_selected_layer_id")
    if selected not in valid_layer_ids:
        session_state["abm_spawn_selected_layer_id"] = (
            layer_specs[0].layer_id if layer_specs else None
        )


def reset_spawn_design_state(session_state: MutableMapping[str, Any]) -> None:
    """Remove all spawn UI, draft, lock, and widget state."""

    for key in list(session_state.keys()):
        if str(key).startswith(_STATE_PREFIX):
            session_state.pop(key, None)
    ensure_spawn_design_state(session_state)


def get_locked_initial_positions(
    session_state: Mapping[str, Any],
) -> dict[str, list[int]]:
    if not bool(session_state.get("abm_spawn_design_locked", False)):
        return {}
    return {
        str(agent_id): [int(position[0]), int(position[1])]
        for agent_id, position in dict(
            session_state.get("abm_spawn_initial_positions", {}) or {}
        ).items()
    }


def get_locked_cell_capacity(
    session_state: Mapping[str, Any],
    *,
    fallback: int,
) -> int:
    """Return the frozen generated capacity, or the supplied base capacity."""

    if not bool(session_state.get("abm_spawn_design_locked", False)):
        return int(fallback)
    raw_capacity = session_state.get("abm_spawn_required_cell_capacity")
    if raw_capacity is None:
        raise SpawnDesignError("Locked spawn state is missing required cell capacity.")
    capacity = int(raw_capacity)
    if capacity < int(fallback):
        raise SpawnDesignError(
            "Locked spawn cell capacity is smaller than the ABM base capacity."
        )
    return capacity


def _serialized_shape_cells(
    raw: Mapping[Any, Sequence[Sequence[int]]],
) -> dict[str, list[list[int]]]:
    return {
        str(layer_id): [[int(cell[0]), int(cell[1])] for cell in cells]
        for layer_id, cells in dict(raw or {}).items()
    }


def _serialized_shape_agent_ids(
    raw: Mapping[Any, Sequence[str]],
) -> dict[str, list[str]]:
    return {
        str(layer_id): [str(agent_id) for agent_id in agent_ids]
        for layer_id, agent_ids in dict(raw or {}).items()
    }


def export_spawn_design_state(
    session_state: Mapping[str, Any],
) -> dict[str, Any]:
    """Serialize durable spawn state without transient widget keys."""

    return {
        "schema_version": SPAWN_STATE_SCHEMA_VERSION,
        "locked": bool(session_state.get("abm_spawn_design_locked", False)),
        "seed": int(session_state.get("abm_spawn_seed", DEFAULT_SPAWN_SEED)),
        "layer_drafts": deepcopy(
            dict(session_state.get("abm_spawn_layer_drafts", {}) or {})
        ),
        "saved_layer_configs": deepcopy(
            dict(session_state.get("abm_spawn_saved_layer_configs", {}) or {})
        ),
        "initial_positions": get_locked_initial_positions(session_state),
        "required_cell_capacity": (
            int(session_state["abm_spawn_required_cell_capacity"])
            if bool(session_state.get("abm_spawn_design_locked", False))
            and session_state.get("abm_spawn_required_cell_capacity") is not None
            else None
        ),
        "shape_cells_by_layer": _serialized_shape_cells(
            session_state.get("abm_spawn_shape_cells_by_layer", {}) or {}
        ),
        "shape_agent_ids_by_layer": _serialized_shape_agent_ids(
            session_state.get("abm_spawn_shape_agent_ids_by_layer", {}) or {}
        ),
        "selected_layer_id": session_state.get("abm_spawn_selected_layer_id"),
        "preview_scope": str(
            session_state.get("abm_spawn_preview_scope", "selected") or "selected"
        ),
    }


def restore_spawn_design_state(
    session_state: MutableMapping[str, Any],
    payload: Mapping[str, Any],
) -> None:
    """Restore and validate versioned spawn authoring state."""

    if not isinstance(payload, Mapping):
        raise SpawnDesignError("Artifact is missing spawn design state.")
    if int(payload.get("schema_version", 0) or 0) != SPAWN_STATE_SCHEMA_VERSION:
        raise SpawnDesignError(
            f"Unsupported spawn state schema_version: "
            f"{payload.get('schema_version')}"
        )
    reset_spawn_design_state(session_state)
    seed = int(payload.get("seed", DEFAULT_SPAWN_SEED))
    drafts = {
        str(key): normalize_spawn_config(value)
        for key, value in dict(payload.get("layer_drafts", {}) or {}).items()
    }
    saved = {
        str(key): normalize_spawn_config(value)
        for key, value in dict(payload.get("saved_layer_configs", {}) or {}).items()
    }
    raw_positions = dict(payload.get("initial_positions", {}) or {})
    positions = {
        str(agent_id): [int(position[0]), int(position[1])]
        for agent_id, position in raw_positions.items()
        if isinstance(position, Sequence)
        and not isinstance(position, (str, bytes))
        and len(position) == 2
    }
    locked = bool(payload.get("locked", False))
    if locked and len(positions) != len(raw_positions):
        raise SpawnDesignError("Artifact spawn positions are malformed.")
    raw_required_capacity = payload.get("required_cell_capacity")
    if locked and raw_required_capacity is None:
        raise SpawnDesignError("Artifact is missing spawn required cell capacity.")
    required_capacity = (
        int(raw_required_capacity) if raw_required_capacity is not None else None
    )
    if required_capacity is not None and required_capacity <= 0:
        raise SpawnDesignError("Artifact spawn cell capacity must be positive.")

    raw_shape_cells = dict(payload.get("shape_cells_by_layer", {}) or {})
    shape_cells: dict[int, tuple[tuple[int, int], ...]] = {}
    for raw_layer_id, raw_cells in raw_shape_cells.items():
        layer_id = int(raw_layer_id)
        if not isinstance(raw_cells, Sequence) or isinstance(raw_cells, (str, bytes)):
            raise SpawnDesignError("Artifact spawn guide cells are malformed.")
        normalized_cells: list[tuple[int, int]] = []
        for raw_cell in raw_cells:
            if (
                not isinstance(raw_cell, Sequence)
                or isinstance(raw_cell, (str, bytes))
                or len(raw_cell) != 2
            ):
                raise SpawnDesignError("Artifact spawn guide cells are malformed.")
            normalized_cells.append((int(raw_cell[0]), int(raw_cell[1])))
        shape_cells[layer_id] = tuple(normalized_cells)

    raw_shape_agent_ids = dict(payload.get("shape_agent_ids_by_layer", {}) or {})
    shape_agent_ids = {
        int(layer_id): tuple(str(agent_id) for agent_id in agent_ids)
        for layer_id, agent_ids in raw_shape_agent_ids.items()
        if isinstance(agent_ids, Sequence)
        and not isinstance(agent_ids, (str, bytes))
    }
    if len(shape_agent_ids) != len(raw_shape_agent_ids):
        raise SpawnDesignError("Artifact spawn shape Agent IDs are malformed.")

    session_state["abm_spawn_design_locked"] = locked
    session_state["abm_spawn_seed"] = seed
    session_state["abm_spawn_seed_snapshot"] = seed
    session_state["abm_spawn_layer_drafts"] = drafts
    session_state["abm_spawn_saved_layer_configs"] = saved
    session_state["abm_spawn_initial_positions"] = positions if locked else {}
    session_state["abm_spawn_required_cell_capacity"] = (
        required_capacity if locked else None
    )
    session_state["abm_spawn_shape_cells_by_layer"] = (
        shape_cells if locked else {}
    )
    session_state["abm_spawn_shape_agent_ids_by_layer"] = (
        shape_agent_ids if locked else {}
    )
    session_state["abm_spawn_selected_layer_id"] = payload.get("selected_layer_id")
    scope = str(payload.get("preview_scope", "selected") or "selected")
    session_state["abm_spawn_preview_scope"] = (
        scope if scope in {"selected", "all"} else "selected"
    )
    session_state["abm_spawn_error"] = None


def _invalidate_saved_configs() -> None:
    st.session_state.abm_spawn_saved_layer_configs = {}
    st.session_state.abm_spawn_initial_positions = {}
    st.session_state.abm_spawn_required_cell_capacity = None
    st.session_state.abm_spawn_shape_cells_by_layer = {}
    st.session_state.abm_spawn_shape_agent_ids_by_layer = {}
    st.session_state.abm_spawn_error = None


def _mark_layer_unsaved(layer_key: str) -> None:
    saved = dict(st.session_state.get("abm_spawn_saved_layer_configs", {}) or {})
    saved.pop(str(layer_key), None)
    st.session_state.abm_spawn_saved_layer_configs = saved
    st.session_state.abm_spawn_initial_positions = {}
    st.session_state.abm_spawn_required_cell_capacity = None
    st.session_state.abm_spawn_shape_cells_by_layer = {}
    st.session_state.abm_spawn_shape_agent_ids_by_layer = {}
    st.session_state.abm_spawn_error = None


def _select_layer_preview() -> None:
    st.session_state.abm_spawn_preview_scope = "selected"


def _set_spawn_preview_scope(scope: str) -> None:
    """Set the presentation-only Spawn preview scope before fragment render."""

    st.session_state.abm_spawn_preview_scope = str(scope)


def _generation_for_state(
    *,
    layer_specs: Sequence[SpawnLayerSpec],
    configs: Mapping[Any, Mapping[str, Any]],
    grid_size: int,
    subgrid_size: int,
    cell_capacity: int,
) -> SpawnGenerationResult:
    return generate_initial_positions(
        layer_specs,
        configs,
        grid_size=grid_size,
        subgrid_size=subgrid_size,
        cell_capacity=cell_capacity,
        seed=int(st.session_state.get("abm_spawn_seed", DEFAULT_SPAWN_SEED)),
    )


def _generation_from_locked_positions(
    *,
    layer_specs: Sequence[SpawnLayerSpec],
    positions: Mapping[str, Sequence[int]],
    grid_size: int,
    cell_capacity: int,
    required_cell_capacity: int,
    shape_cells_by_layer: Mapping[Any, Sequence[Sequence[int]]],
    shape_agent_ids_by_layer: Mapping[Any, Sequence[str]],
) -> SpawnGenerationResult:
    if int(required_cell_capacity) < int(cell_capacity):
        raise SpawnDesignError(
            "Locked spawn capacity is smaller than the current ABM base capacity."
        )
    expected_agent_ids = [
        agent_id for layer_spec in layer_specs for agent_id in layer_spec.agent_ids
    ]
    normalized_positions = {
        str(agent_id): [int(position[0]), int(position[1])]
        for agent_id, position in dict(positions or {}).items()
    }
    validate_initial_positions(
        normalized_positions,
        expected_agent_ids=expected_agent_ids,
        grid_size=grid_size,
        cell_capacity=required_cell_capacity,
    )
    positions_by_layer = {
        layer_spec.layer_id: {
            agent_id: normalized_positions[agent_id]
            for agent_id in layer_spec.agent_ids
        }
        for layer_spec in layer_specs
    }
    occupancy: dict[tuple[int, int], list[str]] = {}
    for agent_id, position in normalized_positions.items():
        occupancy.setdefault((position[0], position[1]), []).append(agent_id)
    return SpawnGenerationResult(
        positions=normalized_positions,
        positions_by_layer=positions_by_layer,
        occupancy={
            cell: tuple(sorted(agent_ids, key=_natural_sort_key))
            for cell, agent_ids in occupancy.items()
        },
        required_cell_capacity=int(required_cell_capacity),
        shape_cells_by_layer={
            int(layer_id): tuple(
                (int(cell[0]), int(cell[1])) for cell in cells
            )
            for layer_id, cells in dict(shape_cells_by_layer or {}).items()
        },
        shape_agent_ids_by_layer={
            int(layer_id): tuple(str(agent_id) for agent_id in agent_ids)
            for layer_id, agent_ids in dict(shape_agent_ids_by_layer or {}).items()
        },
    )


def _store_locked_generation(generation: SpawnGenerationResult) -> None:
    st.session_state.abm_spawn_initial_positions = deepcopy(generation.positions)
    st.session_state.abm_spawn_required_cell_capacity = int(
        generation.required_cell_capacity
    )
    st.session_state.abm_spawn_shape_cells_by_layer = deepcopy(
        generation.shape_cells_by_layer
    )
    st.session_state.abm_spawn_shape_agent_ids_by_layer = deepcopy(
        generation.shape_agent_ids_by_layer
    )


def render_spawn_design_section(
    *,
    layers: Sequence[Any],
    agent_descriptors: Mapping[Any, Any],
    grid_size: int,
    subgrid_size: int,
    cell_capacity: int,
    allow_unlock: bool,
    layout: str = "wide",
    configuration_fragment_key: str | None = None,
    preview_renderer: Callable[..., None] | None = None,
    generation_provider: Callable[..., Any] | None = None,
    show_locked_summary: bool = True,
) -> SpawnDesignRenderResult:
    """Render the complete spawn stage and return lock transition information.

    The optional ``preview_renderer`` and ``generation_provider`` arguments are
    presentation-only hooks for the isolated authoring workspace. Unspecified,
    the Original matplotlib preview and native unlocked generation run exactly
    as before. ``generation_provider`` only replaces the unlocked preview
    generation (with the same exact computation arguments); the locked path and
    the Spawn lock action always recompute the authoritative native generation.
    ``preview_renderer`` only replaces PNG construction for the preview; it may
    record view data for a later middle canvas but must not mutate authoring
    state. ``show_locked_summary`` controls only the positioned-Agent/capacity
    summary; it does not change capacity validation or Spawn lock behavior.
    """

    st.subheader("Spawn Design")
    try:
        layer_specs = collect_spawn_layers(layers, agent_descriptors)
    except SpawnDesignError as exc:
        ensure_spawn_design_state(st.session_state)
        render_issue(
            "error",
            "Spawn Design is unavailable",
            _spawn_error_guidance(exc, phase="source"),
        )
        return SpawnDesignRenderResult(
            locked=False,
            positions={},
            error=str(exc),
        )

    ensure_spawn_design_state(st.session_state, layer_specs=layer_specs)
    locked = bool(st.session_state.abm_spawn_design_locked)
    drafts = dict(st.session_state.abm_spawn_layer_drafts)
    saved = dict(st.session_state.abm_spawn_saved_layer_configs)

    if not layer_specs:
        st.badge("No placement required", color="gray")
        render_empty_state("This topology has no agents.")
        if not locked and configuration_action_triggered(
            st.button(
                'Lock Spawn Design',
                key='abm_spawn_lock_btn',
                **configuration_event_kwargs(
                    configuration_fragment_key, 'abm_spawn_lock_btn',
                ),
                width='stretch',
            ),
            'abm_spawn_lock_btn',
        ):
            st.session_state.abm_spawn_design_locked = True
            st.session_state.abm_spawn_initial_positions = {}
            st.session_state.abm_spawn_required_cell_capacity = int(cell_capacity)
            st.session_state.abm_spawn_shape_cells_by_layer = {}
            st.session_state.abm_spawn_shape_agent_ids_by_layer = {}
            return SpawnDesignRenderResult(
                locked=True,
                just_locked=True,
                positions={},
            )
        if locked and configuration_action_triggered(
            st.button(
                'Unlock Spawn Design',
                key='abm_spawn_unlock_btn',
                **configuration_event_kwargs(
                    configuration_fragment_key, 'abm_spawn_unlock_btn',
                ),
                width='stretch',
                disabled=not allow_unlock,
                help=None if allow_unlock else "Unlock ABM Design first.",
            ),
            'abm_spawn_unlock_btn',
            allowed=allow_unlock,
        ):
            st.session_state.abm_spawn_design_locked = False
            st.session_state.abm_spawn_initial_positions = {}
            st.session_state.abm_spawn_required_cell_capacity = None
            st.session_state.abm_spawn_shape_cells_by_layer = {}
            st.session_state.abm_spawn_shape_agent_ids_by_layer = {}
            st.session_state.abm_spawn_error = None
            return SpawnDesignRenderResult(
                locked=False,
                just_unlocked=True,
                positions={},
            )
        return SpawnDesignRenderResult(locked=locked, positions={})

    selected_layer_id = int(st.session_state.abm_spawn_selected_layer_id)
    layer_by_id = {spec.layer_id: spec for spec in layer_specs}
    selected_spec = layer_by_id[selected_layer_id]

    if layout not in {"wide", "stacked"}:
        raise ValueError(f"Unsupported Spawn Design layout: {layout!r}")
    if layout == "stacked":
        controls_col = st.container()
        preview_col = st.container()
    else:
        controls_col, preview_col = st.columns([1, 2], gap="large")
    with controls_col:
        st.selectbox(
            "Layer",
            options=[spec.layer_id for spec in layer_specs],
            format_func=lambda layer_id: layer_by_id[int(layer_id)].display_label,
            key="abm_spawn_selected_layer_id",
            on_change=_select_layer_preview,
            disabled=False,
        )
        selected_layer_id = int(st.session_state.abm_spawn_selected_layer_id)
        selected_spec = layer_by_id[selected_layer_id]
        layer_key = selected_spec.state_key
        draft = normalize_spawn_config(
            drafts.get(layer_key, default_spawn_config()),
            grid_size=grid_size,
        )

        pattern_key = f"abm_spawn_pattern_{layer_key}"
        line_preset_key = f"abm_spawn_line_preset_{layer_key}"
        circle_anchor_key = f"abm_spawn_circle_anchor_{layer_key}"
        radius_key = f"abm_spawn_radius_{layer_key}"
        strength_key = f"abm_spawn_strength_{layer_key}"
        if pattern_key not in st.session_state:
            st.session_state[pattern_key] = draft["pattern"]
        pattern = st.selectbox(
            "Pattern",
            options=list(SPAWN_PATTERNS),
            format_func=lambda value: PATTERN_LABELS[value],
            key=pattern_key,
            disabled=locked,
            on_change=_mark_layer_unsaved,
            args=(layer_key,),
        )

        line_preset: str | None = None
        circle_anchor: str | None = None
        radius_cells: int | None = None
        strength = 0.0
        if pattern == PATTERN_LINEAR:
            draft_line_preset = (
                draft["line_preset"]
                if draft["pattern"] == pattern
                and draft["line_preset"] in LINE_PRESETS
                else "north_edge"
            )
            if (
                line_preset_key not in st.session_state
                or st.session_state.get(line_preset_key) not in LINE_PRESETS
            ):
                st.session_state[line_preset_key] = draft_line_preset
            line_preset = st.selectbox(
                "Line preset",
                options=list(LINE_PRESETS),
                format_func=lambda value: LINE_PRESET_LABELS[value],
                key=line_preset_key,
                disabled=locked,
                on_change=_mark_layer_unsaved,
                args=(layer_key,),
            )
        elif pattern == PATTERN_CIRCULAR_RING:
            draft_anchor = (
                draft["circle_anchor"]
                if draft["pattern"] == pattern
                and draft["circle_anchor"] in CIRCLE_ANCHORS
                else "north"
            )
            if (
                circle_anchor_key not in st.session_state
                or st.session_state.get(circle_anchor_key) not in CIRCLE_ANCHORS
            ):
                st.session_state[circle_anchor_key] = draft_anchor
            circle_anchor = st.selectbox(
                "Location",
                options=list(CIRCLE_ANCHORS),
                format_func=lambda value: CIRCLE_ANCHOR_LABELS[value],
                key=circle_anchor_key,
                disabled=locked,
                on_change=_mark_layer_unsaved,
                args=(layer_key,),
            )
            max_radius = maximum_circle_radius(grid_size)
            draft_radius = (
                int(draft["radius_cells"])
                if draft["pattern"] == pattern
                and draft["radius_cells"] is not None
                else default_circle_radius(grid_size)
            )
            if (
                radius_key not in st.session_state
                or not 1 <= int(st.session_state.get(radius_key, 0)) <= max_radius
            ):
                st.session_state[radius_key] = min(draft_radius, max_radius)
            radius_cells = st.slider(
                "Radius (cells)",
                min_value=1,
                max_value=max_radius,
                step=1,
                key=radius_key,
                disabled=locked,
                on_change=_mark_layer_unsaved,
                args=(layer_key,),
            )

        if pattern != PATTERN_UNIFORM:
            if strength_key not in st.session_state:
                initial_strength = (
                    float(draft["strength"])
                    if draft["pattern"] == pattern
                    else DEFAULT_SHAPE_PROBABILITY
                )
                st.session_state[strength_key] = int(round(initial_strength * 100))
            strength_percent = st.slider(
                "Shape probability",
                min_value=0,
                max_value=100,
                step=1,
                key=strength_key,
                disabled=locked,
                on_change=_mark_layer_unsaved,
                args=(layer_key,),
            )
            strength = float(strength_percent) / 100.0

        current_draft = normalize_spawn_config(
            {
                "pattern": pattern,
                "strength": strength,
                "line_preset": line_preset,
                "circle_anchor": circle_anchor,
                "radius_cells": radius_cells,
            },
            grid_size=grid_size,
        )
        drafts[layer_key] = current_draft
        st.session_state.abm_spawn_layer_drafts = drafts

        st.number_input(
            "Design seed",
            min_value=0,
            step=1,
            key="abm_spawn_seed",
            disabled=locked,
            on_change=_invalidate_saved_configs,
            help=(
                "The same seed and layer settings reproduce the exact placement. "
                "Changing it marks every layer as needing review."
            ),
        )
        st.session_state.abm_spawn_seed_snapshot = int(st.session_state.abm_spawn_seed)
        shape_quota = math.floor(
            len(selected_spec.agent_ids) * float(current_draft["strength"]) + 0.5
        )
        if pattern != PATTERN_UNIFORM:
            st.caption(
                metrics_line(
                    "Target assignment",
                    f"{shape_quota} of {len(selected_spec.agent_ids)} agents",
                )
            )

        if st.button(
            "Save Layer Spawn",
            key=f"abm_spawn_save_layer_{layer_key}",
            width="stretch",
            disabled=locked,
        ):
            saved[layer_key] = deepcopy(current_draft)
            st.session_state.abm_spawn_saved_layer_configs = saved
            st.session_state.abm_spawn_error = None
            toast_success(f"Spawn settings saved for Layer {selected_spec.layer_id}.")

        layers_needing_review: list[str] = []
        for spec in layer_specs:
            config = drafts[spec.state_key]
            is_saved = (
                spec.state_key in saved
                and normalize_spawn_config(
                    saved[spec.state_key], grid_size=grid_size
                )
                == normalize_spawn_config(config, grid_size=grid_size)
            )
            if not is_saved:
                layers_needing_review.append(f"Layer {spec.layer_id}")

        saved_count = sum(
            1
            for spec in layer_specs
            if spec.state_key in saved
            and normalize_spawn_config(saved[spec.state_key], grid_size=grid_size)
            == normalize_spawn_config(
                drafts[spec.state_key], grid_size=grid_size
            )
        )
        st.caption(f"{saved_count}/{len(layer_specs)} layers saved")
        if layers_needing_review:
            st.caption(
                "Needs review · "
                + compact_items(layers_needing_review)
            )
            if len(layers_needing_review) > 5:
                with st.expander("Layer details", expanded=False):
                    for layer_name in layers_needing_review:
                        st.caption(f"{layer_name} · needs review")

    preview_generation: SpawnGenerationResult | None = None
    preview_error: str | None = None
    try:
        if locked:
            preview_generation = _generation_from_locked_positions(
                layer_specs=layer_specs,
                positions=get_locked_initial_positions(st.session_state),
                grid_size=grid_size,
                cell_capacity=cell_capacity,
                required_cell_capacity=get_locked_cell_capacity(
                    st.session_state,
                    fallback=cell_capacity,
                ),
                shape_cells_by_layer=st.session_state.get(
                    "abm_spawn_shape_cells_by_layer", {}
                ),
                shape_agent_ids_by_layer=st.session_state.get(
                    "abm_spawn_shape_agent_ids_by_layer", {}
                ),
            )
        else:
            # Presentation-only hook: the provider receives the exact native
            # computation arguments for deterministic unlocked generation.
            preview_generation = (
                generation_provider(
                    layer_specs=layer_specs,
                    configs=drafts,
                    grid_size=grid_size,
                    subgrid_size=subgrid_size,
                    cell_capacity=cell_capacity,
                )
                if generation_provider is not None
                else _generation_for_state(
                    layer_specs=layer_specs,
                    configs=drafts,
                    grid_size=grid_size,
                    subgrid_size=subgrid_size,
                    cell_capacity=cell_capacity,
                )
            )
    except SpawnDesignError as exc:
        preview_error = str(exc)

    with preview_col:
        selected_view_col, show_all_col = st.columns(2)
        selected_view_col.button(
            "Selected Layer",
            key="abm_spawn_show_selected_btn",
            width="stretch",
            disabled=st.session_state.abm_spawn_preview_scope == "selected",
            on_click=_set_spawn_preview_scope,
            args=("selected",),
        )
        show_all_col.button(
            "Show All",
            key="abm_spawn_show_all_btn",
            width="stretch",
            disabled=st.session_state.abm_spawn_preview_scope == "all",
            on_click=_set_spawn_preview_scope,
            args=("all",),
        )

        if preview_generation is None:
            render_issue(
                "warning",
                "Spawn preview unavailable",
                _spawn_error_guidance(preview_error, phase="preview"),
            )
        else:
            show_all = st.session_state.abm_spawn_preview_scope == "all"
            visible_layer_ids = (
                [spec.layer_id for spec in layer_specs]
                if show_all
                else [selected_spec.layer_id]
            )
            title = (
                "All Agent Layers"
                if show_all
                else f"Layer {selected_spec.layer_id} Spawn"
            )
            if preview_renderer is not None:
                # Presentation-only hook: record view data for a later middle
                # canvas instead of constructing the matplotlib PNG here.
                preview_renderer(
                    generation=preview_generation,
                    layer_specs=layer_specs,
                    grid_size=grid_size,
                    subgrid_size=subgrid_size,
                    visible_layer_ids=visible_layer_ids,
                    title=title,
                )
            else:
                figure = render_spawn_preview(
                    generation=preview_generation,
                    layer_specs=layer_specs,
                    grid_size=grid_size,
                    subgrid_size=subgrid_size,
                    visible_layer_ids=visible_layer_ids,
                    title=title,
                )
                try:
                    buffer = BytesIO()
                    figure.savefig(
                        buffer,
                        format="png",
                        dpi=120,
                        bbox_inches="tight",
                        facecolor="white",
                    )
                    st.image(
                        buffer.getvalue(),
                        width="stretch",
                        caption=(
                            f"{title} · required cell capacity "
                            f"{preview_generation.required_cell_capacity}"
                        ),
                    )
                finally:
                    plt.close(figure)

    st.divider()
    if locked:
        if show_locked_summary:
            render_locked_summary(
                metrics_line(
                    f"{len(st.session_state.abm_spawn_initial_positions)} agents positioned",
                    f"cell capacity {get_locked_cell_capacity(st.session_state, fallback=cell_capacity)}",
                )
            )
        if configuration_action_triggered(
            st.button(
                'Unlock Spawn Design',
                key='abm_spawn_unlock_btn',
                **configuration_event_kwargs(
                    configuration_fragment_key, 'abm_spawn_unlock_btn',
                ),
                width='stretch',
                disabled=not allow_unlock,
                help=None if allow_unlock else "Unlock ABM Design first.",
            ),
            'abm_spawn_unlock_btn',
            allowed=allow_unlock,
        ):
            st.session_state.abm_spawn_design_locked = False
            st.session_state.abm_spawn_initial_positions = {}
            st.session_state.abm_spawn_required_cell_capacity = None
            st.session_state.abm_spawn_shape_cells_by_layer = {}
            st.session_state.abm_spawn_shape_agent_ids_by_layer = {}
            st.session_state.abm_spawn_error = None
            return SpawnDesignRenderResult(
                locked=False,
                just_unlocked=True,
                positions={},
            )
        return SpawnDesignRenderResult(
            locked=True,
            positions=get_locked_initial_positions(st.session_state),
        )

    all_saved = all(
        spec.state_key in saved
        and normalize_spawn_config(saved[spec.state_key], grid_size=grid_size)
        == normalize_spawn_config(drafts[spec.state_key], grid_size=grid_size)
        for spec in layer_specs
    )
    if configuration_action_triggered(
        st.button(
            'Lock Spawn Design',
            key='abm_spawn_lock_btn',
            **configuration_event_kwargs(
                configuration_fragment_key, 'abm_spawn_lock_btn',
            ),
            width='stretch',
            disabled=not all_saved or preview_generation is None,
        ),
        'abm_spawn_lock_btn',
        allowed=not (not all_saved or preview_generation is None),
    ):
        try:
            generation = _generation_for_state(
                layer_specs=layer_specs,
                configs=saved,
                grid_size=grid_size,
                subgrid_size=subgrid_size,
                cell_capacity=cell_capacity,
            )
        except SpawnDesignError as exc:
            st.session_state.abm_spawn_error = str(exc)
            return SpawnDesignRenderResult(
                locked=False,
                positions={},
                error=str(exc),
            )
        _store_locked_generation(generation)
        st.session_state.abm_spawn_design_locked = True
        st.session_state.abm_spawn_error = None
        return SpawnDesignRenderResult(
            locked=True,
            just_locked=True,
            positions=deepcopy(generation.positions),
        )

    error = st.session_state.get("abm_spawn_error")
    if error:
        render_issue(
            "error",
            "Spawn Design could not be locked",
            _spawn_error_guidance(error, phase="lock"),
        )
    return SpawnDesignRenderResult(
        locked=False,
        positions={},
        error=str(error) if error else preview_error,
    )


__all__ = [
    "CIRCLE_ANCHORS",
    "CIRCLE_ANCHOR_LABELS",
    "DEFAULT_SHAPE_PROBABILITY",
    "DEFAULT_SPAWN_SEED",
    "PATTERN_CIRCULAR",
    "PATTERN_CIRCULAR_RING",
    "PATTERN_LINEAR",
    "PATTERN_UNIFORM",
    "LINE_PRESETS",
    "LINE_PRESET_LABELS",
    "SPAWN_STATE_SCHEMA_VERSION",
    "SpawnDesignError",
    "SpawnDesignRenderResult",
    "SpawnGenerationResult",
    "SpawnLayerSpec",
    "build_shape_cells",
    "collect_spawn_layers",
    "default_circle_radius",
    "default_spawn_config",
    "ensure_spawn_design_state",
    "export_spawn_design_state",
    "generate_initial_positions",
    "get_locked_cell_capacity",
    "get_locked_initial_positions",
    "maximum_circle_radius",
    "normalize_spawn_config",
    "render_spawn_design_section",
    "render_spawn_preview",
    "reset_spawn_design_state",
    "restore_spawn_design_state",
    "validate_initial_positions",
]
