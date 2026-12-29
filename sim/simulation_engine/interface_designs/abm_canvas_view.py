"""Pure Plotly ABM grid canvas for the production ABM workspace.

Display-only adapter over the frozen ABM authoring contracts (03-06). The
canvas preserves the production raster identity of ``render_Grid`` — top-left
logical row 0, the exact five-color palette, light cell lattice, ordinary
``#444444`` subgrid borders, thick black selected outlines — while adding the
new direct tile/Agent interaction surface consumed by
``abm_workspace_view``.

Purity contract:

* No spawn/spread algorithms, locks or persistence live here. Authoring state
  remains owned by ``abm_grid_design_section`` / ``abm_spawn_design``.
* ``build_grid_figure`` is pure: it reads its arguments, never mutates them,
  and constructs a fresh ``Figure`` on every call. Session caches are owned by
  the caller (``abm_workspace_view``), not this module.
* Every selectable node carries ``customdata`` of the form
  ``[kind, agent_id, subgrid_id]`` so selection is never inferred from a
  trace index.
* Agent overlay colors are keyed by Agent **type** (never the layer color)
  through a stable hash so a type keeps its color across figures. Shared-cell
  overlap offsets are the production display-only radial jitter from
  ``abm_spawn_design.draw_agent_position_overlay``; stored integer positions
  are untouched.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Iterable, Mapping, Sequence

import plotly.graph_objects as go

from simulation_engine.contracts.abm_colors import (
    ABM_COLOR_ORDER as TILE_PALETTE_ORDER,
    ABM_COLOR_PALETTE as TILE_PALETTE,
)

# --- preserved production identity (render_Grid / contracts 03-06) -----------

FIGURE_WIDTH_PX = 460
FIGURE_HEIGHT_PX = 460

ORDINARY_BORDER_COLOR = "#444444"
ORDINARY_BORDER_WIDTH = 2
CELL_LATTICE_COLOR = "#CCCCCC"
CELL_LATTICE_WIDTH = 1
SELECTED_BORDER_COLOR = "#000000"
SELECTED_BORDER_WIDTH = 3
AGENT_OUTLINE_COLOR = "#0F172A"
# In 'closest' hover Plotly scores a cursor inside a hit bar between
# (hoverdistance - 1.95) / 2 and (hoverdistance - 0.95) / 2, and inside an
# Agent marker at 1 - 3/radius (0.45 for size 11). 3px keeps every bar score
# above 0.45, so Agents win under the cursor and bars decide everywhere else.
HIT_HOVER_DISTANCE_PX = 3

AGENT_TYPE_PALETTE = (
    "#0F766E", "#6366F1", "#DB2777", "#059669", "#7C3AED", "#0891B2",
    "#B45309", "#EC4899", "#65A30D", "#A855F7", "#78350F", "#334155",
    "#0EA5E9", "#CA8A04", "#9F1239", "#15803D", "#4338CA", "#A16207",
    "#BE185D", "#3F6212", "#6D28D9", "#155E75", "#7C2D12", "#1E293B",
)

TILE_KIND = "tile"
AGENT_KIND = "agent"
UNTYPED_AGENT_TYPE = "untyped"

# --- event/state contract (consumed by abm_workspace_view) ------------------

MANUAL_SELECTION_KEY_TEMPLATE = "subgrid_multiselect_{dp_id}"
SEED_SELECTION_KEY = "preview_abm_seed_selection"
INSPECTED_AGENT_KEY = "preview_abm_inspected_agent"

EDITING_CONTEXTS = frozenset({"manual", "seed"})

_SELECTION_MODES = {
    "click": False,     # point clicks only; axes stay fixed
    "box": "select",    # rubber-band box selection
    "lasso": "lasso",
}


# --- pure geometry -----------------------------------------------------------

def validate_grid_geometry(grid_size: int, subgrid_size: int) -> int:
    """Return subgrids per side, rejecting non-positive or indivisible pairs.

    The production options list contains ``(10, 4)`` although that pair fails
    the downstream divisibility validator (contract 03 records the
    discrepancy); this canvas helper deliberately rejects it.
    """
    grid = int(grid_size)
    subgrid = int(subgrid_size)
    if grid <= 0 or subgrid <= 0:
        raise ValueError("Grid and subgrid side lengths must be positive.")
    if grid % subgrid:
        raise ValueError(
            "Subgrid side must divide the grid side exactly "
            f"({grid} x {subgrid} is not a valid geometry)."
        )
    return grid // subgrid


def agent_type_color(agent_type: str) -> str:
    """Stable distinct color for an Agent type (never a layer color)."""
    normalized = str(agent_type or UNTYPED_AGENT_TYPE).strip().casefold()
    digest = hashlib.sha256(normalized.encode("utf-8")).digest()
    index = int.from_bytes(digest[:8], "big") % len(AGENT_TYPE_PALETTE)
    return AGENT_TYPE_PALETTE[index]


def agent_type_colors(types):
    """Resolve palette collisions for a complete type catalog, independent of visible layers."""
    chosen = {}
    used = set()
    for name in sorted(set(str(t).strip() or UNTYPED_AGENT_TYPE for t in types)):
        base = agent_type_color(name)
        start = AGENT_TYPE_PALETTE.index(base)
        color = next((AGENT_TYPE_PALETTE[(start+i)%len(AGENT_TYPE_PALETTE)]
                      for i in range(len(AGENT_TYPE_PALETTE))
                      if AGENT_TYPE_PALETTE[(start+i)%len(AGENT_TYPE_PALETTE)] not in used), None)
        if color is None:
            # More types than the qualitative palette: retain unique hue strings.
            color = f"hsl({len(chosen)*137.508 % 360:.6f},65%,38%)"
        chosen[name] = color
        used.add(color)
    return chosen


def _natural_sort_key(value: str) -> tuple[Any, ...]:
    return tuple(
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(value))
    )


def _normalize_subgrid_ids(raw_value: Any) -> set[int]:
    """Deduplicate integer subgrid IDs; reject strings, bools, fractions."""
    if raw_value is None:
        return set()
    if isinstance(raw_value, (str, bytes, bool)):
        raise ValueError("Subgrid selection must be an iterable of integer IDs.")
    try:
        values = list(raw_value)
    except TypeError as exc:
        raise ValueError(
            "Subgrid selection must be an iterable of integer IDs."
        ) from exc
    normalized: set[int] = set()
    for raw_id in values:
        if isinstance(raw_id, bool):
            raise ValueError("Subgrid IDs must be integers.")
        if isinstance(raw_id, float) and not raw_id.is_integer():
            raise ValueError("Subgrid IDs must be integers.")
        try:
            normalized.add(int(raw_id))
        except (TypeError, ValueError) as exc:
            raise ValueError("Subgrid IDs must be integers.") from exc
    return normalized


def _normalize_subgrid_color_map(raw_value: Any) -> dict[int, str]:
    if not isinstance(raw_value, Mapping):
        return {}
    out: dict[int, str] = {}
    for key, value in raw_value.items():
        try:
            out[int(key)] = str(value)
        except (TypeError, ValueError):
            continue
    return out


def _tile_color_index(color_name: Any) -> int:
    normalized = str(color_name or "white").strip().casefold()
    if normalized not in TILE_PALETTE:
        normalized = "white"
    return TILE_PALETTE_ORDER.index(normalized)


# --- figure construction ------------------------------------------------------

def _subgrid_id_at(x: float, y: float, n: int, subgrid_size: int) -> int:
    """Logical row-major subgrid ID from logical display coordinates."""
    grid = n * subgrid_size
    if not (0.0 <= x < grid) or not (0.0 <= y < grid):
        return -1
    row = int(y // subgrid_size)
    col = int(x // subgrid_size)
    return row * n + col


def _overlay_offsets(entries: Sequence[tuple[int, str, float, float]]) -> dict[str, tuple[float, float]]:
    """Deterministic display-only radial offsets for shared cells.

    Mirrors ``abm_spawn_design.draw_agent_position_overlay``: occupants of one
    cell are ordered by natural Agent ID and spread on a small circle. Stored
    positions are never changed by this display jitter.
    """
    grouped: dict[tuple[float, float], list[tuple[int, str]]] = {}
    for layer_id, agent_id, x, y in entries:
        grouped.setdefault((x, y), []).append((layer_id, agent_id))
    offsets: dict[str, tuple[float, float]] = {}
    for occupants in grouped.values():
        ordered = sorted(occupants, key=lambda item: _natural_sort_key(item[1]))
        count = len(ordered)
        for index, (_layer_id, agent_id) in enumerate(ordered):
            if count == 1:
                offsets[agent_id] = (0.0, 0.0)
            else:
                angle = (2.0 * math.pi * index) / count
                radius = min(0.32, 0.12 + 0.025 * count)
                offsets[agent_id] = (
                    radius * math.cos(angle),
                    radius * math.sin(angle),
                )
    return offsets


def _agent_overlay_points(
    spawn_position_rows: Sequence[Sequence[Any]],
    spawn_layer_specs: Sequence[Any],
    agent_type_by_id: Mapping[str, str] | None,
    n: int,
    subgrid_size: int,
) -> list[dict[str, Any]]:
    """Resolve display points, one per frozen Agent position row."""
    layer_by_id: dict[int, Any] = {}
    for spec in spawn_layer_specs:
        try:
            layer_by_id[int(spec.layer_id)] = spec
        except (TypeError, ValueError):
            continue

    type_map = dict(agent_type_by_id or {})
    entries: list[tuple[int, str, float, float, str]] = []
    for row in spawn_position_rows:
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
            continue
        if len(row) != 4:
            continue
        try:
            layer_id, agent_id, x, y = row
            x = float(int(x))
            y = float(int(y))
        except (TypeError, ValueError):
            continue
        spec = layer_by_id.get(int(layer_id))
        agent_key = str(agent_id)
        if agent_key in type_map:
            agent_type = str(type_map[agent_key]).strip() or UNTYPED_AGENT_TYPE
        elif spec is not None and len(tuple(getattr(spec, "agent_types", ()) or ())) == 1:
            # Single-type layer: every member Agent necessarily has that type.
            agent_type = str(tuple(spec.agent_types)[0]).strip() or UNTYPED_AGENT_TYPE
        else:
            agent_type = UNTYPED_AGENT_TYPE
        entries.append((int(layer_id), agent_key, x, y, agent_type))

    offsets = _overlay_offsets([(layer, agent, x, y) for layer, agent, x, y, _type in entries])
    points: list[dict[str, Any]] = []
    for layer_id, agent_id, x, y, agent_type in sorted(
        entries, key=lambda item: _natural_sort_key(item[1])
    ):
        offset_x, offset_y = offsets.get(agent_id, (0.0, 0.0))
        subgrid_id = _subgrid_id_at(x, y, n, subgrid_size)
        points.append(
            {
                "layer_id": layer_id,
                "agent_id": agent_id,
                "type": agent_type,
                "x": x + 0.5 + offset_x,
                "y": y + 0.5 + offset_y,
                "subgrid_id": subgrid_id,
            }
        )
    return points


def selection_outline_shapes(
    grid_size: int, subgrid_size: int, selected_subgrids: Iterable[int] = ()
) -> list[dict[str, Any]]:
    """Thick black outline rects for selected tiles; fills stay untouched.

    Kept separate from the base figure so a caller can cache everything else
    and overlay only these shapes when the selection changes.
    """
    n = validate_grid_geometry(grid_size, subgrid_size)
    subgrid = int(subgrid_size)
    try:
        selected_ids = _normalize_subgrid_ids(selected_subgrids)
    except ValueError:
        selected_ids = set()
    shapes: list[dict[str, Any]] = []
    for subgrid_id in sorted(selected_ids):
        if not 0 <= subgrid_id < n * n:
            continue
        row = subgrid_id // n
        col = subgrid_id % n
        shapes.append(
            {
                "type": "rect",
                "xref": "x", "yref": "y",
                "x0": col * subgrid, "x1": (col + 1) * subgrid,
                "y0": row * subgrid, "y1": (row + 1) * subgrid,
                "line": {"color": SELECTED_BORDER_COLOR, "width": SELECTED_BORDER_WIDTH},
                "fillcolor": "rgba(0,0,0,0)",
                "layer": "above",
            }
        )
    return shapes


def build_grid_figure(
    *,
    grid_size: int,
    subgrid_size: int,
    colors: Mapping[Any, Any],
    selected_subgrids: Iterable[int] = (),
    spawn_position_rows: Sequence[Sequence[Any]] = (),
    spawn_layer_specs: Sequence[Any] = (),
    inspected_agent: str | None = None,
    selection_mode: str = "Click",
    agent_type_by_id: Mapping[str, str] | None = None,
    shape_cells_by_layer: Mapping[int, Sequence[Sequence[int]]] | None = None,
    shape_colors_by_layer: Mapping[int, str] | None = None,
) -> go.Figure:
    """Build a fresh, pure Plotly ABM grid figure.

    Args:
        grid_size: Total grid side length in cells.
        subgrid_size: Side length of each editable subgrid tile.
        colors: Mapping of ``subgrid_id -> color name`` for the displayed
            decision point; missing or unknown names display white.
        selected_subgrids: Tile IDs highlighted with thick black outlines.
        spawn_position_rows: Frozen ``(layer_id, agent_id, x, y)`` rows with
            logical ``y`` counted from the top.
        spawn_layer_specs: Production ``SpawnLayerSpec`` rows used for legend
            and type resolution.
        inspected_agent: Optional Agent ID emphasized on the canvas.
        selection_mode: ``"Click"`` (default) or ``"Box"``/``"Lasso"``.
        agent_type_by_id: Optional ``agent_id -> agent type`` mapping from the
            production descriptors; preferred over per-layer type inference.
    """
    n = validate_grid_geometry(grid_size, subgrid_size)
    subgrid = int(subgrid_size)
    grid = int(grid_size)
    total_subgrids = n * n

    if str(selection_mode).strip().casefold() not in _SELECTION_MODES:
        raise ValueError(
            "selection_mode must be one of 'Click', 'Box' or 'Lasso'."
        )

    normalized_colors = _normalize_subgrid_color_map(colors)

    fig = go.Figure()

    # Tile fills: one batched heatmap instead of a shape per tile.
    z_values: list[list[int]] = []
    customdata: list[list[list[str]]] = []
    # Explicit edges also give a singleton tile its full width/height;
    # one center alone leaves Plotly to infer a one-cell-wide tile.
    tile_edges = [index * subgrid for index in range(n + 1)]
    for row in range(n):
        z_row: list[int] = []
        data_row: list[list[str]] = []
        for col in range(n):
            subgrid_id = row * n + col
            z_row.append(_tile_color_index(normalized_colors.get(subgrid_id)))
            data_row.append([TILE_KIND, "", str(subgrid_id)])
        z_values.append(z_row)
        customdata.append(data_row)
    colorscale: list[tuple[float, str]] = []
    palette_size = len(TILE_PALETTE_ORDER)
    for index, name in enumerate(TILE_PALETTE_ORDER):
        colorscale.append((index / palette_size, TILE_PALETTE[name]))
        colorscale.append(((index + 1) / palette_size, TILE_PALETTE[name]))
    fig.add_trace(
        go.Heatmap(
            z=z_values,
            x=tile_edges,
            y=tile_edges,
            zmin=-0.5,
            zmax=palette_size - 0.5,
            colorscale=colorscale,
            showscale=False,
            customdata=customdata,
            hoverinfo="skip",
            name="tiles",
        )
    )

    # Native spawn footprints are display guides, separate from lifecycle
    # colors. One sparse heatmap per visible layer preserves the native tint
    # without adding one shape/trace per cell.
    for layer_id, cells in (shape_cells_by_layer or {}).items():
        occupied = {(int(x), int(y)) for x,y in cells}
        color = (shape_colors_by_layer or {}).get(layer_id, "#0F766E")
        fig.add_trace(go.Heatmap(
            x=[x+.5 for x in range(grid)], y=[y+.5 for y in range(grid)],
            z=[[1 if (x,y) in occupied else None for x in range(grid)] for y in range(grid)],
            colorscale=[[0,color],[1,color]], opacity=.14, showscale=False,
            hoverinfo="skip", name=f"spawn-guide-{layer_id}", zmin=0,zmax=1,
        ))

    # Heatmaps do not emit Plotly selection events. One exact one-cell bar per
    # cell makes the whole tile clickable. Bars hit-test by containment;
    # square markers sized for 440px overlapped once the column rendered the
    # chart narrower, and Plotly then gave a tied hit to the down-right
    # neighbour. With HIT_HOVER_DISTANCE_PX a cursor on an Agent marker still
    # resolves to the Agent, everywhere else to exactly the cell under it.
    fig.add_trace(go.Bar(
        x=[x + .5 for y in range(grid) for x in range(grid)],
        y=[1] * (grid * grid),
        base=[y for y in range(grid) for x in range(grid)],
        width=1, name="cell-hit-targets", showlegend=False,
        marker=dict(color="rgba(0,0,0,0.01)", line=dict(width=0)),
        customdata=[[TILE_KIND, "", str((y // subgrid)*n + x // subgrid)] for y in range(grid) for x in range(grid)],
        hovertemplate="Subgrid %{customdata[2]}<extra></extra>",
        selected=dict(marker=dict(opacity=.01)), unselected=dict(marker=dict(opacity=.01)),
    ))

    # Batched lattice and ordinary subgrid borders (segment lists, not shapes).
    lattice_x: list[float | None] = []
    lattice_y: list[float | None] = []
    border_x: list[float | None] = []
    border_y: list[float | None] = []
    for i in range(grid + 1):
        lattice_x.extend([float(i), float(i), None])
        lattice_y.extend([0.0, float(grid), None])
        lattice_x.extend([0.0, float(grid), None])
        lattice_y.extend([float(i), float(i), None])
        if i % subgrid == 0:
            border_x.extend([float(i), float(i), None])
            border_y.extend([0.0, float(grid), None])
            border_x.extend([0.0, float(grid), None])
            border_y.extend([float(i), float(i), None])
    fig.add_trace(
        go.Scatter(
            x=border_x, y=border_y, mode="lines",
            line=dict(color=ORDINARY_BORDER_COLOR, width=ORDINARY_BORDER_WIDTH),
            hoverinfo="skip", showlegend=False, name="subgrid-borders",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=lattice_x, y=lattice_y, mode="lines",
            line=dict(color=CELL_LATTICE_COLOR, width=CELL_LATTICE_WIDTH),
            hoverinfo="skip", showlegend=False, name="cell-lattice",
        )
    )

    # Selected tiles keep their fill and receive thick black outlines.
    shapes = selection_outline_shapes(grid, subgrid, selected_subgrids)

    # Agent overlay: one batched trace per Agent type with stable colors.
    points = _agent_overlay_points(
        spawn_position_rows, spawn_layer_specs, agent_type_by_id, n, subgrid
    )
    by_type: dict[str, list[dict[str, Any]]] = {}
    for point in points:
        by_type.setdefault(point["type"], []).append(point)
    type_colors = agent_type_colors([*by_type, *(agent_type_by_id or {}).values()])
    for agent_type in sorted(by_type, key=_natural_sort_key):
        typed = by_type[agent_type]
        color = type_colors[agent_type]
        inspected_points = [
            point for point in typed
            if inspected_agent is not None
            and str(point["agent_id"]) == str(inspected_agent)
        ]
        regular = [
            point for point in typed
            if inspected_agent is None
            or str(point["agent_id"]) != str(inspected_agent)
        ]
        if regular:
            fig.add_trace(
                go.Scatter(
                    x=[point["x"] for point in regular],
                    y=[point["y"] for point in regular],
                    mode="markers",
                    name=agent_type,
                    marker=dict(
                        color=color, size=11,
                        line=dict(color=AGENT_OUTLINE_COLOR, width=1),
                    ),
                    customdata=[
                        [AGENT_KIND, point["agent_id"], str(point["subgrid_id"])]
                        for point in regular
                    ],
                    hovertemplate=(
                        "Agent %{customdata[1]} · Subgrid %{customdata[2]}"
                        "<extra></extra>"
                    ),
                )
            )
        for point in inspected_points:
            fig.add_trace(
                go.Scatter(
                    x=[point["x"]], y=[point["y"]], mode="markers",
                    name=agent_type, showlegend=False,
                    marker=dict(
                        color=color, size=17,
                        line=dict(color=SELECTED_BORDER_COLOR, width=2),
                    ),
                    customdata=[[AGENT_KIND, point["agent_id"], str(point["subgrid_id"])]],
                    hovertemplate=(
                        "Agent %{customdata[1]} · Subgrid %{customdata[2]}"
                        "<extra></extra>"
                    ),
                )
            )

    # Tile ID labels as one text trace: one annotation per tile (400 at 20x1)
    # made every chart mount noticeably slower. Hover is skipped so clicks
    # still land on the hit targets; customdata keeps box payloads exact.
    label_color = "black"
    fig.add_trace(go.Scatter(
        x=[(sid % n)*subgrid + .12 for sid in range(total_subgrids)],
        y=[(sid // n)*subgrid + .12 for sid in range(total_subgrids)],
        mode="text", name="subgrid-labels", showlegend=False,
        text=[str(sid) for sid in range(total_subgrids)],
        textposition="bottom right",
        textfont=dict(size=max(6,min(10,440/grid*.45)), color=label_color),
        customdata=[[TILE_KIND, "", str(sid)] for sid in range(total_subgrids)],
        hoverinfo="skip",
        selected=dict(textfont=dict(color=label_color)),
        unselected=dict(textfont=dict(color=label_color)),
    ))

    dragmode = _SELECTION_MODES[str(selection_mode).strip().casefold()]
    fig.update_layout(
        width=FIGURE_WIDTH_PX,
        height=FIGURE_HEIGHT_PX,
        margin={"l": 10, "r": 10, "t": 10, "b": 44},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        xaxis=dict(
            range=[0, grid], fixedrange=True, visible=False,
            showgrid=False, zeroline=False,
        ),
        # Reversed axis keeps logical row 0 at the visual top-left.
        yaxis=dict(
            range=[grid, 0], fixedrange=True, visible=False,
            showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1,
        ),
        dragmode=dragmode,
        showlegend=bool(by_type),
        legend=dict(
            orientation="h", yanchor="top", y=-0.06, xanchor="left", x=0,
            font=dict(size=10, color="black"),
        ),
        hovermode="closest",
        hoverdistance=HIT_HOVER_DISTANCE_PX,
        clickmode="event+select",
        shapes=shapes,
        # Plotly's default selectdirection='any' re-classifies narrow drags
        # (one side < min(0.6 * other side, 12px MINSELECT)) into full-plot
        # bands, so a small vertical drag inside one tile selected whole rows
        # (see mocks/integration/abm_drag_fix/BROWSER_REPRO.md). 'd' keeps
        # every box drag an exact rectangle; click/lasso modes ignore it.
        selectdirection="d",
    )
    return fig


# --- selection event parsing ---------------------------------------------------

def _extract_selection_payload(
    event: Any,
) -> tuple[list[Any], Mapping[str, Any] | None]:
    """Normalize Streamlit/plotly selection payloads into points and box."""
    if isinstance(event, Mapping):
        inner = event.get("selection")
        payload = inner if isinstance(inner, Mapping) else event
        points = payload.get("points") or []
        box = payload.get("box")
        if isinstance(box, (list, tuple)):
            box = next((item for item in box if isinstance(item, Mapping)), None)
        if isinstance(box, Mapping) and "x" in box and "y" in box:
            try:
                box = dict(x0=box["x"][0], x1=box["x"][1], y0=box["y"][0], y1=box["y"][1])
            except (TypeError, IndexError, KeyError):
                box = None
        if not isinstance(box, Mapping):
            box = None
        return list(points or []), box
    if isinstance(event, (list, tuple)):
        return list(event), None
    return [], None


def _box_tile_ids(
    box: Mapping[str, Any], n: int, subgrid_size: int, grid: int
) -> set[int]:
    """Tile IDs intersected by the actual box bounds (in logical coordinates)."""
    try:
        x0 = float(box["x0"])
        x1 = float(box["x1"])
        y0 = float(box["y0"])
        y1 = float(box["y1"])
    except (KeyError, TypeError, ValueError):
        return set()
    if not all(math.isfinite(value) for value in (x0, x1, y0, y1)):
        return set()
    low_x, high_x = min(x0, x1), max(x0, x1)
    low_y, high_y = min(y0, y1), max(y0, y1)
    low_x, high_x = max(low_x, 0.0), min(high_x, float(grid))
    low_y, high_y = max(low_y, 0.0), min(high_y, float(grid))
    if low_x >= high_x or low_y >= high_y:
        return set()
    epsilon = 1e-9
    col_start = int(low_x // subgrid_size)
    col_end = int((high_x - epsilon) // subgrid_size)
    row_start = int(low_y // subgrid_size)
    row_end = int((high_y - epsilon) // subgrid_size)
    ids: set[int] = set()
    for row in range(max(0, row_start), min(n - 1, row_end) + 1):
        for col in range(max(0, col_start), min(n - 1, col_end) + 1):
            ids.add(row * n + col)
    return ids


def _point_tile_id(point: Mapping[str, Any], n: int, subgrid_size: int) -> int | None:
    """Tile ID from point customdata first, geometry as fallback."""
    customdata = point.get("customdata")
    if isinstance(customdata, (list, tuple)) and len(customdata) >= 3:
        raw_id = customdata[2]
        try:
            return int(raw_id)
        except (TypeError, ValueError):
            pass
    try:
        x = float(point["x"])
        y = float(point["y"])
    except (KeyError, TypeError, ValueError):
        return None
    subgrid_id = _subgrid_id_at(x, y, n, subgrid_size)
    return subgrid_id if subgrid_id >= 0 else None


def _point_agent_id(point: Mapping[str, Any]) -> str | None:
    customdata = point.get("customdata")
    if not isinstance(customdata, (list, tuple)) or len(customdata) < 2:
        return None
    if str(customdata[0] or "") != AGENT_KIND:
        return None
    agent_id = str(customdata[1] or "").strip()
    return agent_id or None


def selection_from_event(
    event: Any, *, grid_size: int, subgrid_size: int
) -> dict[str, Any]:
    """Normalize a canvas selection event into a pending-event payload.

    Accepts Streamlit ``st.plotly_chart`` selection payloads (``{"selection":
    {"points": [...], "box": {...}}}``) and legacy point lists. Returns
    ``{"selected_ids": sorted deduplicated ints, "agent_id": str | None,
    "is_box": bool}``. A box payload wins for tile IDs (intersected via the
    actual bounds); coincident tile+Agent hits deduplicate to one tile so a
    click toggles it exactly once. Empty selections return empty IDs.
    """
    n = validate_grid_geometry(grid_size, subgrid_size)
    subgrid = int(subgrid_size)
    grid = n * subgrid
    points, box = _extract_selection_payload(event)

    if box is not None:
        ids = _box_tile_ids(box, n, subgrid, grid)
        agent_id = None
        for point in points:
            if isinstance(point, Mapping):
                agent_id = _point_agent_id(point)
                if agent_id:
                    break
        return {"selected_ids": sorted(ids), "agent_id": agent_id, "is_box": True}

    ids: set[int] = set()
    agent_id = None
    for point in points:
        if not isinstance(point, Mapping):
            continue
        tile_id = _point_tile_id(point, n, subgrid)
        if tile_id is not None and 0 <= tile_id < n * n:
            ids.add(tile_id)
        if agent_id is None:
            agent_id = _point_agent_id(point)
    return {"selected_ids": sorted(ids), "agent_id": agent_id, "is_box": False}


# --- pending-event application --------------------------------------------------

def _state_get(state: Any, key: str, default: Any = None) -> Any:
    try:
        if key in state:
            return state[key]
    except TypeError:
        pass
    getter = getattr(state, "get", None)
    if getter is not None:
        return getter(key, default)
    return default


def _normalize_dp_id(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _stored_subgrid_ids(state: Any, key: str, total_subgrids: int) -> set[int]:
    try:
        stored = _normalize_subgrid_ids(_state_get(state, key, []))
    except ValueError:
        stored = set()
    return {subgrid_id for subgrid_id in stored if 0 <= subgrid_id < total_subgrids}


def apply_canvas_event(
    state: Any,
    event: Any,
    *,
    context: str,
    context_token: str,
    dp_id: Any = None,
    total_subgrids: int,
    locked: bool = False,
) -> bool:
    """Apply a pending canvas event to Session State; return whether it changed.

    The pending event must carry ``context_token``/``context``/``dp_id``
    matching the current canvas plus ``selected_ids``/``agent_id``/``is_box``
    from :func:`selection_from_event`. Stale token, context or decision-point
    events are discarded. Locked events update the inspector only. Editing
    contexts are ``manual`` (per-DP key ``subgrid_multiselect_{dp_id}``) and
    ``seed`` (``preview_abm_seed_selection``, UI-selected IDs only); every
    other context (result/inspection) never edits stores. Click toggles; a
    box adds its tiles, or removes them when every one is already selected,
    so Box mode can also deselect. No algorithms or data copies live here.
    """
    if not isinstance(event, Mapping):
        return False
    if event.get("context_token") != context_token:
        return False
    if str(event.get("context")) != str(context):
        return False
    if _normalize_dp_id(event.get("dp_id")) != _normalize_dp_id(dp_id):
        return False

    bounded_total = int(total_subgrids)
    if bounded_total <= 0:
        raise ValueError("total_subgrids must be positive.")

    try:
        selected_ids = _normalize_subgrid_ids(event.get("selected_ids"))
    except ValueError:
        return False
    bounded_ids = {
        subgrid_id
        for subgrid_id in selected_ids
        if 0 <= subgrid_id < bounded_total
    }

    raw_agent_id = event.get("agent_id")
    agent_id = str(raw_agent_id).strip() if raw_agent_id is not None else ""
    is_box = bool(event.get("is_box"))

    changed = False
    if bounded_ids and not is_box:
        inspected = min(bounded_ids)
        if _state_get(state, "preview_abm_inspected_subgrid") != inspected:
            state["preview_abm_inspected_subgrid"] = inspected
            changed = True
    if agent_id and _state_get(state, INSPECTED_AGENT_KEY) != agent_id:
        state[INSPECTED_AGENT_KEY] = agent_id
        changed = True

    if locked:
        return changed

    if str(context) == "seed":
        store_key = SEED_SELECTION_KEY
    elif str(context) == "manual":
        if dp_id is None:
            raise ValueError("Manual canvas events require a decision-point ID.")
        store_key = MANUAL_SELECTION_KEY_TEMPLATE.format(dp_id=dp_id)
    else:
        # Result/inspection contexts never edit authoring stores.
        return changed

    current = _stored_subgrid_ids(state, store_key, bounded_total)
    if is_box:
        if bounded_ids and bounded_ids <= current:
            updated = current - bounded_ids
        else:
            updated = current | bounded_ids
    else:
        updated = current ^ bounded_ids
    if updated != current:
        state[store_key] = sorted(updated)
        changed = True
    return changed
