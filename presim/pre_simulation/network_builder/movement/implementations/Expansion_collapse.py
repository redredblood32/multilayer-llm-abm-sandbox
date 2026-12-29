from __future__ import annotations

import math
from typing import Any

_HEADING_INERTIA = 0.35
_MIN_VECTOR_MAGNITUDE = 1e-6
_ANGLE_DIRECTION_MAP: tuple[tuple[int, int], ...] = (
    (0, 1),    # E
    (-1, 1),   # NE
    (-1, 0),   # N
    (-1, -1),  # NW
    (0, -1),   # W
    (1, -1),   # SW
    (1, 0),    # S
    (1, 1),    # SE
)


def _unit_vector(dx: float, dy: float) -> tuple[float, float]:
    magnitude = math.hypot(dx, dy)
    if magnitude == 0:
        return (0.0, 0.0)
    return (dx / magnitude, dy / magnitude)


def _clockwise_tangent(unit_x: float, unit_y: float) -> tuple[float, float]:
    return (unit_y, -unit_x)


def _delta_to_unit_xy(dr: int, dc: int) -> tuple[float, float]:
    return _unit_vector(float(dc), float(-dr))


def _quantize_vector_to_delta(vx: float, vy: float) -> tuple[int, int]:
    if math.hypot(vx, vy) < _MIN_VECTOR_MAGNITUDE:
        return (0, 0)
    angle = math.atan2(vy, vx)
    sector = int(round(angle / (math.pi / 4.0))) % 8
    return _ANGLE_DIRECTION_MAP[sector]


def _grid_center_cells(grid_size: int, radius: float) -> tuple[tuple[int, int], ...]:
    center = (grid_size - 1) / 2.0
    cells: list[tuple[int, int]] = []
    for r in range(grid_size):
        for c in range(grid_size):
            px, py = float(c), float(grid_size - 1 - r)
            if math.hypot(px - center, py - center) <= radius:
                cells.append((r, c))
    return tuple(cells)


class ExpansionCollapseRuntime:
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
        self.previous_heading: dict[int, tuple[int, int] | None] = {
            agent_id: None for agent_id in self.agent_ids
        }
        self._inbound_targets: dict[int, tuple[int, int]] = {}
        self._center_cells_cache: tuple[int, float, tuple[tuple[int, int], ...]] | None = None

    def _grid_center_xy(self, grid_size: int) -> tuple[float, float]:
        center_value = (grid_size - 1) / 2.0
        return (center_value, center_value)

    def _position_to_xy(self, row_idx: int, col_idx: int, grid_size: int) -> tuple[float, float]:
        return (float(col_idx), float(grid_size - 1 - row_idx))

    def _calculate_density(self, positions: dict[int, tuple[int, int]], grid_size: int) -> float:
        if not self.agent_ids:
            return 0.0
        center_x, center_y = self._grid_center_xy(grid_size)
        radius = float(self.params["center_radius"])
        inside_count = 0
        for agent_id in self.agent_ids:
            row_idx, col_idx = positions[agent_id]
            pos_x, pos_y = self._position_to_xy(row_idx, col_idx, grid_size)
            if math.hypot(pos_x - center_x, pos_y - center_y) <= radius:
                inside_count += 1
        return inside_count / len(self.agent_ids)

    def _center_distance(
        self,
        row_idx: int,
        col_idx: int,
        grid_size: int,
    ) -> float:
        center_x, center_y = self._grid_center_xy(grid_size)
        pos_x, pos_y = self._position_to_xy(row_idx, col_idx, grid_size)
        return math.hypot(pos_x - center_x, pos_y - center_y)

    def _home_distance(
        self,
        agent_id: int,
        row_idx: int,
        col_idx: int,
        grid_size: int,
    ) -> float:
        pos_x, pos_y = self._position_to_xy(row_idx, col_idx, grid_size)
        home_row, home_col = self.home_positions[agent_id]
        home_x, home_y = self._position_to_xy(home_row, home_col, grid_size)
        return math.hypot(home_x - pos_x, home_y - pos_y)

    def _get_center_cells(self, grid_size: int) -> tuple[tuple[int, int], ...]:
        radius = float(self.params["center_radius"])
        if self._center_cells_cache is not None:
            cached_gs, cached_r, cached_cells = self._center_cells_cache
            if cached_gs == grid_size and cached_r == radius:
                return cached_cells
        cells = _grid_center_cells(grid_size, radius)
        self._center_cells_cache = (grid_size, radius, cells)
        self._inbound_targets = {}
        return cells

    def _assign_inbound_target(self, agent_id: int, context: Any) -> tuple[int, int]:
        target = self._inbound_targets.get(agent_id)
        if target is not None:
            return target
        center_cells = self._get_center_cells(int(context.grid_size))
        target = context.rng.choice(center_cells)
        self._inbound_targets[agent_id] = target
        return target

    @staticmethod
    def _step_toward_target(current: int, target: int) -> int:
        if target > current:
            return 1
        if target < current:
            return -1
        return 0

    def _maybe_restart_inbound_on_home(self, agent_id: int, context: Any) -> None:
        row_idx, col_idx = self._step_positions[agent_id]
        home_dist = self._home_distance(agent_id, row_idx, col_idx, int(context.grid_size))
        if home_dist <= float(self.params["home_reach_radius"]):
            self.agent_modes[agent_id] = "inbound"
            self.center_dwell_steps[agent_id] = 0
            self.return_probabilities[agent_id] = 0.0
            self.previous_heading[agent_id] = None
            self._inbound_targets.pop(agent_id, None)

    def _blend_with_heading(self, agent_id: int, vx: float, vy: float) -> tuple[float, float]:
        current_x, current_y = _unit_vector(vx, vy)
        prev_delta = self.previous_heading.get(agent_id)
        if prev_delta is None:
            return (current_x, current_y)
        prev_x, prev_y = _delta_to_unit_xy(int(prev_delta[0]), int(prev_delta[1]))
        blended_x = (1.0 - _HEADING_INERTIA) * current_x + _HEADING_INERTIA * prev_x
        blended_y = (1.0 - _HEADING_INERTIA) * current_y + _HEADING_INERTIA * prev_y
        return _unit_vector(blended_x, blended_y)

    def _vector_to_smoothed_delta(self, agent_id: int, vx: float, vy: float) -> tuple[int, int]:
        smoothed_x, smoothed_y = self._blend_with_heading(agent_id, vx, vy)
        dr, dc = _quantize_vector_to_delta(smoothed_x, smoothed_y)
        if dr != 0 or dc != 0:
            self.previous_heading[agent_id] = (dr, dc)
        return (dr, dc)

    def _inbound_delta(self, agent_id: int, context: Any) -> tuple[int, int]:
        grid_size = int(context.grid_size)
        row_idx, col_idx = self._step_positions[agent_id]
        pos_x, pos_y = self._position_to_xy(row_idx, col_idx, grid_size)
        target_row, target_col = self._assign_inbound_target(agent_id, context)
        target_x, target_y = self._position_to_xy(target_row, target_col, grid_size)

        center_unit_x, center_unit_y = _unit_vector(target_x - pos_x, target_y - pos_y)
        tangent_x, tangent_y = _clockwise_tangent(center_unit_x, center_unit_y)

        center_dist = self._center_distance(row_idx, col_idx, grid_size)
        if center_dist <= float(self.params["center_radius"]):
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
                self.previous_heading[agent_id] = None
                self._inbound_targets.pop(agent_id, None)
                return self._outbound_delta(agent_id, context)
        else:
            self.center_dwell_steps[agent_id] = 0
            self.return_probabilities[agent_id] = 0.0

        vx = (
            float(self.params["inbound_center_weight"]) * center_unit_x
            + float(self.params["inbound_tangent_weight"]) * tangent_x
            + float(self.params["inbound_noise_weight"]) * context.rng.gauss(0.0, 1.0)
        )
        vy = (
            float(self.params["inbound_center_weight"]) * center_unit_y
            + float(self.params["inbound_tangent_weight"]) * tangent_y
            + float(self.params["inbound_noise_weight"]) * context.rng.gauss(0.0, 1.0)
        )
        return self._vector_to_smoothed_delta(agent_id, vx, vy)

    def _outbound_delta(self, agent_id: int, context: Any) -> tuple[int, int]:
        grid_size = int(context.grid_size)
        row_idx, col_idx = self._step_positions[agent_id]
        pos_x, pos_y = self._position_to_xy(row_idx, col_idx, grid_size)
        home_row, home_col = self.home_positions[agent_id]
        home_x, home_y = self._position_to_xy(home_row, home_col, grid_size)
        home_unit_x, home_unit_y = _unit_vector(home_x - pos_x, home_y - pos_y)

        vx = (
            float(self.params["outbound_home_weight"]) * home_unit_x
            + float(self.params["outbound_noise_weight"]) * context.rng.gauss(0.0, 1.0)
        )
        vy = (
            float(self.params["outbound_home_weight"]) * home_unit_y
            + float(self.params["outbound_noise_weight"]) * context.rng.gauss(0.0, 1.0)
        )
        dr, dc = self._vector_to_smoothed_delta(agent_id, vx, vy)
        if (dr, dc) == (0, 0):
            home_dist = self._home_distance(agent_id, row_idx, col_idx, grid_size)
            if home_dist > float(self.params["home_reach_radius"]):
                dr = self._step_toward_target(row_idx, home_row)
                dc = self._step_toward_target(col_idx, home_col)
                self.previous_heading[agent_id] = (dr, dc)
        return (dr, dc)

    def begin_step(self, context: Any) -> None:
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
            int(context.grid_size),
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
            "module_id": "expansion_collapse",
            "display_name": "Expansion Collapse",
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
) -> ExpansionCollapseRuntime:
    return ExpansionCollapseRuntime(agent_type, params, agent_ids, initial_positions)


def _build_preview_overlays(
    agent_type: str,
    params: dict[str, Any],
    agent_ids: list[int],
    initial_positions: dict[int, tuple[int, int]],
    grid_size: int,
    subgrid_size: int,
    color: str,
) -> list[dict[str, Any]]:
    _ = agent_ids, initial_positions, subgrid_size
    return [
        {
            "kind": "circle",
            "center_x": grid_size / 2.0,
            "center_y": grid_size / 2.0,
            "radius": float(params["center_radius"]),
            "edgecolor": color,
            "linestyle": "--",
            "linewidth": 1.4,
            "label": f"{agent_type}: center radius {float(params['center_radius']):.1f}",
        }
    ]


def get_module_definition() -> dict[str, Any]:
    return {
        "module_id": "expansion_collapse",
        "display_name": "Centre convergence and return",
        "glyph": "◎",
        "allows_cell_overlap": True,
        "description": (
            "Agents move towards the grid centre, remain there briefly, then "
            "return to their starting positions before repeating."
        ),
        "demo_config": {
            "grid_size": 14,
            "subgrid_size": 14,
            "agent_count": 22,
            "steps": 60,
            "seed": 29,
            "fps": 8,
            "dpi": 120,
            "module_params": {
                "center_radius": 2.6,
                "return_prob_start": 0.08,
                "return_prob_ramp": 0.08,
                "return_prob_cap": 0.95,
                "outbound_noise_weight": 0.02,
            },
        },
        "parameter_schema": [
            {
                "key": "center_radius",
                "label": "Center Radius",
                "kind": "float",
                "default": 2.2,
                "min_value": 0.5,
                "max_value": 10.0,
                "step": 0.1,
                "help_text": "Radius of the central trigger zone measured in grid cells.",
            },
            {
                "key": "inbound_center_weight",
                "label": "Inbound Center Weight",
                "kind": "float",
                "default": 0.16,
                "min_value": 0.0,
                "max_value": 1.0,
                "step": 0.01,
            },
            {
                "key": "inbound_tangent_weight",
                "label": "Inbound Tangent Weight",
                "kind": "float",
                "default": 0.07,
                "min_value": 0.0,
                "max_value": 1.0,
                "step": 0.01,
            },
            {
                "key": "inbound_noise_weight",
                "label": "Inbound Noise Weight",
                "kind": "float",
                "default": 0.03,
                "min_value": 0.0,
                "max_value": 1.0,
                "step": 0.005,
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
            {
                "key": "outbound_home_weight",
                "label": "Outbound Home Weight",
                "kind": "float",
                "default": 0.22,
                "min_value": 0.0,
                "max_value": 1.0,
                "step": 0.01,
            },
            {
                "key": "outbound_noise_weight",
                "label": "Outbound Noise Weight",
                "kind": "float",
                "default": 0.02,
                "min_value": 0.0,
                "max_value": 1.0,
                "step": 0.005,
            },
            {
                "key": "home_reach_radius",
                "label": "Home Reach Radius",
                "kind": "float",
                "default": 0.75,
                "min_value": 0.1,
                "max_value": 2.0,
                "step": 0.05,
                "help_text": "Distance from home cell at which outbound agents reset and restart inbound.",
            },
        ],
        "build_runtime": _build_runtime,
        "build_preview_overlays": _build_preview_overlays,
    }
