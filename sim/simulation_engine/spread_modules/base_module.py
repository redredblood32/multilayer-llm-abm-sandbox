from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


SUPPORTED_RENDER_COLORS = frozenset({"white", "yellow", "orange", "red", "blue"})
SUPPORTED_BIAS_DIRECTIONS = ("N", "E", "S", "W", "none")


@dataclass(frozen=True)
class LayerSpec:
    layer_id: str
    label: str
    render_color: str


@dataclass(frozen=True)
class SpreadParamSpec:
    key: str
    label: str
    kind: str
    default: Any
    min_value: int | float | None = None
    max_value: int | float | None = None
    step: int | float | None = None
    help_text: str = ""
    options: tuple[str, ...] = ()


@dataclass(frozen=True)
class SpreadGridSpec:
    grid_size: int
    subgrid_size: int
    subgrids_per_side: int
    total_subgrids: int


@dataclass(frozen=True)
class SpreadFrame:
    step_index: int
    subgrid_states: dict[int, str]
    subgrid_colors: dict[int, str]
    changed_subgrid_ids: list[int]
    layer_counts: dict[str, int]


@dataclass(frozen=True)
class SpreadRunSummary:
    total_steps: int
    total_frames: int
    total_changed_subgrid_events: int
    ever_changed_subgrid_ids: tuple[int, ...]
    seeded_subgrid_ids: tuple[int, ...]
    final_highest_layer_subgrid_ids: tuple[int, ...]
    final_layer_counts: dict[str, int]
    last_changed_step_index: int | None


@dataclass(frozen=True)
class SpreadRunRequest:
    grid_size: int
    subgrid_size: int
    seed: int | None
    layers: list[LayerSpec]
    initial_seed_subgrid_ids: list[int]
    layer_delays: dict[str, int]
    layer_spread_probabilities: dict[str, float]
    activation_thresholds: dict[str, float]
    steps: int
    bias_direction: str
    bias_strength: float


@dataclass(frozen=True)
class SpreadRunResult:
    module_id: str
    grid_spec: SpreadGridSpec
    layers: list[LayerSpec]
    frames: list[SpreadFrame]
    summary: SpreadRunSummary


@dataclass(frozen=True)
class SpreadModuleSpec:
    module_id: str
    display_name: str
    glyph: str
    description: str
    parameter_schema: tuple[SpreadParamSpec, ...]
    run_module: Callable[[SpreadRunRequest], SpreadRunResult]
