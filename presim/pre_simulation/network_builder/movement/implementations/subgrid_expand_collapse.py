from __future__ import annotations

import math
from typing import Any


def _derive_subgrid_bounds(
    home_row: int,
    home_col: int,
    grid_size: int,
    subgrid_size: int,
) -> tuple[int, int, int, int]:
    normalized_subgrid_size = max(1, int(subgrid_size))
    row_start = (int(home_row) // normalized_subgrid_size) * normalized_subgrid_size
    col_start = (int(home_col) // normalized_subgrid_size) * normalized_subgrid_size
    row_end = min(int(grid_size) - 1, row_start + normalized_subgrid_size - 1)
    col_end = min(int(grid_size) - 1, col_start + normalized_subgrid_size - 1)
    return (row_start, row_end, col_start, col_end)


def _subgrid_center_xy(
    bounds: tuple[int, int, int, int],
    grid_size: int,
) -> tuple[float, float]:
    row_start, row_end, col_start, col_end = bounds
    center_row = (float(row_start) + float(row_end)) / 2.0
    center_col = (float(col_start) + float(col_end)) / 2.0
    return (center_col, float(grid_size - 1) - center_row)


def _position_to_xy(row_idx: int, col_idx: int, grid_size: int) -> tuple[float, float]:
    return (float(col_idx), float(grid_size - 1 - row_idx))


def _center_trigger_cells(
    bounds: tuple[int, int, int, int],
    grid_size: int,
    radius: float,
) -> tuple[tuple[int, int], ...]:
    center_x, center_y = _subgrid_center_xy(bounds, grid_size)
    row_start, row_end, col_start, col_end = bounds
    cells: list[tuple[int, int]] = []
    for row_idx in range(row_start, row_end + 1):
        for col_idx in range(col_start, col_end + 1):
            pos_x, pos_y = _position_to_xy(row_idx, col_idx, grid_size)
            if math.hypot(pos_x - center_x, pos_y - center_y) <= radius:
                cells.append((row_idx, col_idx))
    return tuple(cells)


class SubgridExpandCollapseRuntime:
    def __init__(
        self,
        agent_type: str,
        params: dict[str, Any],
        agent_ids: list[int],
        initial_positions: dict[int, tuple[int, int]],
    ) -> None:
        self.agent_type = str(agent_type)
        self.params = dict(params)
        self.agent_ids = list(agent_ids)
        self.home_positions = dict(initial_positions)
        self._step_positions: dict[int, tuple[int, int]] = dict(initial_positions)
        self.agent_modes: dict[int, str] = {agent_id: "inbound" for agent_id in self.agent_ids}
        self.center_dwell_steps: dict[int, int] = {agent_id: 0 for agent_id in self.agent_ids}
        self.return_probabilities: dict[int, float] = {agent_id: 0.0 for agent_id in self.agent_ids}

        self._layout_key: tuple[int, int, float] | None = None
        self._subgrid_bounds_by_agent: dict[int, tuple[int, int, int, int]] = {}
        self._center_cells_by_agent: dict[int, tuple[tuple[int, int], ...]] = {}
        self._inbound_targets: dict[int, tuple[int, int]] = {}

    def _ensure_subgrid_layout(self, context: Any) -> None:
        grid_size = int(context.grid_size)
        subgrid_size = max(1, int(context.subgrid_size))
        center_radius = float(self.params["center_radius"])
        layout_key = (grid_size, subgrid_size, center_radius)
        if layout_key == self._layout_key:
            return

        bounds_by_agent: dict[int, tuple[int, int, int, int]] = {}
        center_cells_by_agent: dict[int, tuple[tuple[int, int], ...]] = {}
        for agent_id in self.agent_ids:
            home_row, home_col = self.home_positions[agent_id]
            bounds = _derive_subgrid_bounds(home_row, home_col, grid_size, subgrid_size)
            center_cells = _center_trigger_cells(bounds, grid_size, center_radius)
            if not center_cells:
                raise ValueError(
                    "subgrid_expand_collapse center_radius produces no center trigger cells "
                    f"for agent {agent_id} in bounds {bounds} "
                    f"(grid_size={grid_size}, subgrid_size={subgrid_size}, center_radius={center_radius})."
                )
            bounds_by_agent[agent_id] = bounds
            center_cells_by_agent[agent_id] = center_cells

        self._subgrid_bounds_by_agent = bounds_by_agent
        self._center_cells_by_agent = center_cells_by_agent
        self._layout_key = layout_key
        self._inbound_targets = {}

    def _is_in_center_trigger(self, agent_id: int, row_idx: int, col_idx: int, context: Any) -> bool:
        self._ensure_subgrid_layout(context)
        return (row_idx, col_idx) in self._center_cells_by_agent[agent_id]

    def _assign_inbound_target(self, agent_id: int, context: Any) -> tuple[int, int]:
        target = self._inbound_targets.get(agent_id)
        if target is not None:
            return target
        self._ensure_subgrid_layout(context)
        center_cells = self._center_cells_by_agent[agent_id]
        target = context.rng.choice(center_cells)
        self._inbound_targets[agent_id] = target
        return target

    def _calculate_density(
        self,
        positions: dict[int, tuple[int, int]],
        context: Any,
    ) -> float:
        if not self.agent_ids:
            return 0.0
        self._ensure_subgrid_layout(context)
        inside_count = 0
        for agent_id in self.agent_ids:
            row_idx, col_idx = positions[agent_id]
            if (row_idx, col_idx) in self._center_cells_by_agent[agent_id]:
                inside_count += 1
        return inside_count / len(self.agent_ids)

    @staticmethod
    def _step_toward_target(current: int, target: int) -> int:
        if target > current:
            return 1
        if target < current:
            return -1
        return 0

    def _step_toward_cell(
        self,
        current_row: int,
        current_col: int,
        target_row: int,
        target_col: int,
    ) -> tuple[int, int]:
        return (
            self._step_toward_target(current_row, target_row),
            self._step_toward_target(current_col, target_col),
        )

    def _maybe_restart_inbound_on_home(self, agent_id: int, context: Any) -> None:
        _ = context
        if self._step_positions[agent_id] == self.home_positions[agent_id]:
            self.agent_modes[agent_id] = "inbound"
            self.center_dwell_steps[agent_id] = 0
            self.return_probabilities[agent_id] = 0.0
            self._inbound_targets.pop(agent_id, None)

    def _inbound_delta(self, agent_id: int, context: Any) -> tuple[int, int]:
        self._ensure_subgrid_layout(context)
        row_idx, col_idx = self._step_positions[agent_id]
        if self._is_in_center_trigger(agent_id, row_idx, col_idx, context):
            self.center_dwell_steps[agent_id] += 1
            return_prob = min(
                float(self.params["return_prob_cap"]),
                float(self.params["return_prob_start"])
                + float(self.params["return_prob_ramp"]) * float(self.center_dwell_steps[agent_id]),
            )
            self.return_probabilities[agent_id] = return_prob
            if context.rng.random() < return_prob:
                self.agent_modes[agent_id] = "outbound"
                self.center_dwell_steps[agent_id] = 0
                self.return_probabilities[agent_id] = 0.0
                self._inbound_targets.pop(agent_id, None)
                return self._outbound_delta(agent_id, context)
            return (0, 0)

        self.center_dwell_steps[agent_id] = 0
        self.return_probabilities[agent_id] = 0.0
        target_row, target_col = self._assign_inbound_target(agent_id, context)
        return self._step_toward_cell(row_idx, col_idx, target_row, target_col)

    def _outbound_delta(self, agent_id: int, context: Any) -> tuple[int, int]:
        _ = context
        row_idx, col_idx = self._step_positions[agent_id]
        home_row, home_col = self.home_positions[agent_id]
        return self._step_toward_cell(row_idx, col_idx, home_row, home_col)

    def begin_step(self, context: Any) -> None:
        self._ensure_subgrid_layout(context)
        self._step_positions = {
            agent_id: tuple(context.positions[agent_id])
            for agent_id in self.agent_ids
        }
        for agent_id in self.agent_ids:
            if self.agent_modes.get(agent_id) == "outbound":
                self._maybe_restart_inbound_on_home(agent_id, context)

    def propose_move(self, agent_id: int, context: Any) -> tuple[int, int]:
        mode = self.agent_modes.get(agent_id, "inbound")
        if mode == "outbound":
            return self._outbound_delta(agent_id, context)
        return self._inbound_delta(agent_id, context)

    def export_status(self, context: Any) -> dict[str, Any]:
        live_density = self._calculate_density(
            {agent_id: tuple(context.positions[agent_id]) for agent_id in self.agent_ids},
            context,
        )
        inbound_count = sum(
            1 for agent_id in self.agent_ids if self.agent_modes.get(agent_id, "inbound") == "inbound"
        )
        outbound_count = len(self.agent_ids) - inbound_count
        avg_center_dwell = (
            sum(int(self.center_dwell_steps.get(agent_id, 0)) for agent_id in self.agent_ids) / len(self.agent_ids)
            if self.agent_ids
            else 0.0
        )
        avg_return_probability = (
            sum(float(self.return_probabilities.get(agent_id, 0.0)) for agent_id in self.agent_ids)
            / len(self.agent_ids)
            if self.agent_ids
            else 0.0
        )
        return {
            "module_id": "subgrid_expand_collapse",
            "display_name": "Subgrid Expand Collapse",
            "center_density": live_density,
            "inbound_count": inbound_count,
            "outbound_count": outbound_count,
            "avg_center_dwell": avg_center_dwell,
            "avg_return_probability": avg_return_probability,
            "center_radius": float(self.params["center_radius"]),
        }


def _build_runtime(
    agent_type: str,
    params: dict[str, Any],
    agent_ids: list[int],
    initial_positions: dict[int, tuple[int, int]],
) -> SubgridExpandCollapseRuntime:
    return SubgridExpandCollapseRuntime(agent_type, params, agent_ids, initial_positions)


def _build_preview_overlays(
    agent_type: str,
    params: dict[str, Any],
    agent_ids: list[int],
    initial_positions: dict[int, tuple[int, int]],
    grid_size: int,
    subgrid_size: int,
    color: str,
) -> list[dict[str, Any]]:
    radius = float(params["center_radius"])
    normalized_grid_size = int(grid_size)
    normalized_subgrid_size = max(1, int(subgrid_size))

    unique_bounds: set[tuple[int, int, int, int]] = set()
    for agent_id in agent_ids:
        position = initial_positions.get(int(agent_id))
        if position is None:
            continue
        row_idx, col_idx = position
        unique_bounds.add(
            _derive_subgrid_bounds(
                int(row_idx),
                int(col_idx),
                normalized_grid_size,
                normalized_subgrid_size,
            )
        )

    overlays: list[dict[str, Any]] = []
    sorted_bounds = sorted(unique_bounds)
    for index, bounds in enumerate(sorted_bounds):
        center_x, center_y = _subgrid_center_xy(bounds, normalized_grid_size)
        overlays.append(
            {
                "kind": "circle",
                "center_x": center_x + 0.5,
                "center_y": center_y + 0.5,
                "radius": radius,
                "edgecolor": color,
                "linestyle": "--",
                "linewidth": 1.2,
                "label": (
                    f"{agent_type}: subgrid center radius {radius:.2f}"
                    if index == 0
                    else ""
                ),
            }
        )
    return overlays


def get_module_definition() -> dict[str, Any]:
    return {
        "module_id": "subgrid_expand_collapse",
        "display_name": "Subgrid convergence and return",
        "glyph": "◉",
        "allows_cell_overlap": True,
        "description": (
            "Agents move towards the centre of their home subgrid, remain there "
            "briefly, then return to their starting positions before repeating."
        ),
        "demo_config": {
            "grid_size": 14,
            "subgrid_size": 7,
            "agent_count": 22,
            "steps": 60,
            "seed": 29,
            "fps": 8,
            "dpi": 120,
            "module_params": {
                "center_radius": 0.75,
                "return_prob_start": 0.08,
                "return_prob_ramp": 0.08,
                "return_prob_cap": 0.95,
            },
        },
        "parameter_schema": [
            {
                "key": "center_radius",
                "label": "Center Radius",
                "kind": "float",
                "default": 0.75,
                "min_value": 0.1,
                "max_value": 5.0,
                "step": 0.05,
                "help_text": "Radius of each subgrid midpoint trigger zone measured in grid cells.",
            },
            {
                "key": "return_prob_start",
                "label": "Return Probability Start",
                "kind": "float",
                "default": 0.06,
                "min_value": 0.0,
                "max_value": 1.0,
                "step": 0.01,
                "help_text": "Initial outbound-switch probability once an agent is inside center radius.",
            },
            {
                "key": "return_prob_ramp",
                "label": "Return Probability Ramp",
                "kind": "float",
                "default": 0.06,
                "min_value": 0.0,
                "max_value": 1.0,
                "step": 0.01,
                "help_text": "Per-step increase of return probability while staying inside center radius.",
            },
            {
                "key": "return_prob_cap",
                "label": "Return Probability Cap",
                "kind": "float",
                "default": 0.95,
                "min_value": 0.0,
                "max_value": 1.0,
                "step": 0.01,
                "help_text": "Upper bound for outbound-switch probability.",
            },
        ],
        "build_runtime": _build_runtime,
        "build_preview_overlays": _build_preview_overlays,
    }
