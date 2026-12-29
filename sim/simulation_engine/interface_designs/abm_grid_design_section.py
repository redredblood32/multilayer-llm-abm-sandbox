"""ABM grid-design section for the simulation interface."""

from __future__ import annotations

import base64
import html
import math
from typing import Any, Callable
from uuid import uuid4

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import streamlit as st

from simulation_engine.contracts.abm_colors import ABM_COLOR_ORDER, ABM_COLOR_PALETTE
from simulation_engine.interface_designs.configuration_fragment_routing import (
    configuration_action_triggered,
    configuration_event_kwargs,
    request_configuration_refresh,
    route_configuration_event,
)

from simulation_engine.interface_designs import abm_spawn_design as spawn_design
from simulation_engine.interface_designs.exposure_ui import (
    reset_exposure_design_state,
)
from simulation_engine.interface_designs.lifecycle_config_section import (
    _reset_lifecycle_configuration_state,
)
from simulation_engine.interface_designs.lock_flow import (
    abm_design_unlock_is_blocked,
    grid_unlock_is_blocked,
)
from simulation_engine.interface_designs.sim_loop_config import (
    reset_sim_loop_configuration_state,
)
from simulation_engine.interface_designs.ui_feedback import (
    metrics_line,
    render_empty_state,
    render_issue,
    render_prerequisite,
)
from simulation_engine.spread_modules.integration_helpers import (
    DEFAULT_CRAWL_COLORS,
    DEFAULT_SEED,
    SEED_EDITOR_BASE_STATE,
    _layer_label as spread_layer_label,
    build_demo_request,
    build_layers_for_crawl_colors,
    build_run_input_signature,
    build_spread_config_payload,
    can_run_spread,
    default_initial_seed_subgrid_ids,
    default_transition_delays_for_layers,
    default_transition_spread_probabilities_for_layers,
    default_transition_thresholds_for_layers,
    displayed_hierarchy_text,
    hierarchy_preview_text,
    invalidate_stale_run_artifacts,
    move_crawl_color_in_hierarchy,
    run_spread_demo_with_optional_gif,
    seed_editor_state_options,
    seed_state_from_seed_ids,
    seed_subgrid_ids_from_seed_state,
    set_seed_subgrid_state,
    spread_result_to_dp_color_maps,
    sync_crawl_color_membership,
    total_subgrids_for_geometry,
    transition_keys_for_layers,
)
from simulation_engine.spread_modules.render_result import (
    SpreadFigureDecorator,
    render_figure_to_png_bytes,
    render_spread_frame_figure,
)
from simulation_engine.spread_modules.spread_registry import (
    DEFAULT_SPREAD_MODULE_ID,
    get_spread_module_spec,
    list_spread_module_specs,
    transition_parameter_kinds_for_module,
)

GRID_SUBGRID_PAIRS = [
    (20, 20), (20, 10), (20, 5), (20, 4), (20, 2),(20,1),
    (18, 18), (18, 9), (18, 6), (18, 3), (18, 2), (18, 1),
    (16, 16), (16, 8), (16, 4), (16, 2), (16, 1),
    (15, 15), (15, 5), (15, 3), (15, 1),
    (14, 14), (14, 7), (14, 2), (14, 1),
    (12, 12), (12, 6), (12, 4), (12, 3), (12, 2), (12, 1),
    (10, 10), (10, 5), (10, 4), (10, 2), (10, 1),
    (9, 9), (9, 3), (9, 1),
    (8, 8), (8, 4), (8, 2), (8, 1)
]
AGENT_MEMORY_TOKEN_LIMIT_DEFAULT = 65000
DEFAULT_PUSH_INACTIVE_SNAPSHOTS = True
MANUAL_ABM_MODE = "manual"
SPREAD_MODE_PREFIX = "spread:"
DEFAULT_SPREAD_GIF_FPS = 4
DEFAULT_SPREAD_GIF_DPI = 120


def _spread_error_guidance(error: Any) -> str:
    text = str(error or "").casefold()
    if "crawl" in text or "colour" in text or "color" in text or "activation" in text:
        return "Review the hierarchy colours and transition settings, then run the spread again."
    if "pool" in text or "pick" in text:
        return "Review the pool size and pick settings, then run the spread again."
    if "seed" in text or "subgrid" in text or "grid" in text:
        return "Review the seed and grid settings, then run the spread again."
    return "Review the spread settings and try again."


def _abm_lock_error_guidance(error: Any) -> str:
    text = str(error or "").casefold()
    if "spawn" in text:
        return "Lock Spawn Design before locking ABM Design."
    if "spread" in text:
        return "Run the spread and review its result before locking ABM Design."
    if "capacity" in text:
        return "Increase cell capacity or revise the spawn settings, then try again."
    return "Review the ABM settings and try again."

class render_Grid:
    """Render ABM decision-point subgrid states as matplotlib figures.

    The renderer visualizes one decision point at a time using the color map
    stored in ``st.session_state.dp_colors``. Decision point 1 begins with an
    all-white state, and subsequent decision points inherit the previous point's
    saved colors when created by the UI helpers.

    Notes:
        Subgrid IDs are assigned row-major from the visual top-left region.
        The plotting math inverts Y coordinates so index row 0 appears at the
        top of the rendered figure, matching user expectations in the toolbox.
    """

    COLORS = ABM_COLOR_PALETTE

    def __init__(self):
        """Create a renderer instance with a unique object identifier."""
        self.grid_object_id = uuid4()

    def render_init_state_dp_grid(
        self,
        grid_size,
        subgrid_size,
        colors: dict,
        selected_subgrids=None,
        *,
        spawn_position_rows: tuple[tuple[int, str, int, int], ...] = (),
        spawn_layer_specs: tuple[spawn_design.SpawnLayerSpec, ...] = (),
    ):
        """Render one decision point grid from the provided subgrid colors.

        Args:
            grid_size: Total grid side length in cells.
            subgrid_size: Side length for each editable subgrid.
            colors: Mapping of ``subgrid_id -> color_name`` for the target DP.
            selected_subgrids: Optional iterable of subgrid IDs to highlight.
            spawn_position_rows: Frozen locked Agent positions grouped by layer.
            spawn_layer_specs: Source-layer metadata used for colors and legend.

        Returns:
            A matplotlib ``Figure`` ready for ``st.pyplot`` rendering.
        """
        # ``n`` is the number of subgrids per dimension.
        n = grid_size // subgrid_size
        selected_ids = _normalize_subgrid_ids(selected_subgrids)
        fig, ax = plt.subplots(figsize=(5, 5))
        for sg_id in range(n * n):
            row = sg_id // n
            col = sg_id % n
            x = col * subgrid_size
            # Invert Y so subgrid row 0 is drawn at the top of the canvas.
            y = (n - 1 - row) * subgrid_size
            hex_color = self.COLORS.get(colors.get(sg_id, "white"), "#FFFFFF")
            is_selected = sg_id in selected_ids
            border_width = 2.5 if is_selected else 0.8
            border_color = "#000000" if is_selected else "#444444"
            ax.add_patch(patches.Rectangle(
                (x, y), subgrid_size, subgrid_size,
                facecolor=hex_color, edgecolor=border_color, linewidth=border_width
            ))
            ax.text(x + 0.15, y + subgrid_size - 0.2, str(sg_id),
                    fontsize=7, va="top", ha="left", color="black")
        # Draw light cell lines so users can see the full cell lattice.
        for i in range(grid_size + 1):
            ax.axhline(y=i, color="#CCCCCC", linewidth=0.3)
            ax.axvline(x=i, color="#CCCCCC", linewidth=0.3)
        if spawn_position_rows and spawn_layer_specs:
            spawn_design.draw_agent_position_overlay(
                ax,
                positions_by_layer=spawn_design.positions_by_layer_from_rows(
                    spawn_position_rows
                ),
                layer_specs=spawn_layer_specs,
                grid_size=int(grid_size),
            )
        ax.set_xlim(0, grid_size)
        ax.set_ylim(0, grid_size)
        ax.set_aspect("equal")
        ax.axis("off")
        fig.tight_layout(pad=0)
        return fig


def _coerce_int_keyed_dict(raw_value: Any) -> dict[int, Any]:
    if not isinstance(raw_value, dict):
        return {}
    out: dict[int, Any] = {}
    for key, value in raw_value.items():
        try:
            out[int(key)] = value
        except (TypeError, ValueError):
            continue
    return out


def _normalize_subgrid_color_map(raw_value: Any) -> dict[int, str]:
    if not isinstance(raw_value, dict):
        return {}
    out: dict[int, str] = {}
    for key, value in raw_value.items():
        try:
            out[int(key)] = str(value)
        except (TypeError, ValueError):
            continue
    return out


def _normalize_subgrid_ids(raw_value: Any) -> set[int]:
    """Normalize an iterable of subgrid IDs without applying bounds."""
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


def _spread_seed_preview_color_map(
    total_subgrids: int,
    seeded_subgrid_ids: Any,
    seed_color: str | None,
) -> dict[int, str]:
    """Build the initial spread color map shown before a run is generated."""
    bounded_total = max(0, int(total_subgrids))
    valid_seed_ids = {
        subgrid_id
        for subgrid_id in _normalize_subgrid_ids(seeded_subgrid_ids)
        if 0 <= subgrid_id < bounded_total
    }
    active_color = str(seed_color or "white")
    return {
        subgrid_id: active_color if subgrid_id in valid_seed_ids else "white"
        for subgrid_id in range(bounded_total)
    }


def apply_color_to_subgrids(
    current_colors: dict[int, str],
    selected_subgrids: Any,
    color: str,
    *,
    total_subgrids: int,
) -> dict[int, str]:
    """Return an atomically recolored copy of one decision-point color map."""
    normalized_total = int(total_subgrids)
    if normalized_total <= 0:
        raise ValueError("total_subgrids must be positive.")

    selected_ids = _normalize_subgrid_ids(selected_subgrids)
    if not selected_ids:
        raise ValueError("Select at least one subgrid before applying a color.")

    invalid_ids = sorted(
        subgrid_id
        for subgrid_id in selected_ids
        if subgrid_id < 0 or subgrid_id >= normalized_total
    )
    if invalid_ids:
        raise ValueError(
            "Subgrid IDs outside the current grid: "
            + ", ".join(str(subgrid_id) for subgrid_id in invalid_ids)
        )

    normalized_color = str(color or "").strip().lower()
    if normalized_color not in render_Grid.COLORS:
        raise ValueError(f"Unsupported subgrid color: {color!r}.")

    updated_colors = _normalize_subgrid_color_map(current_colors)
    for subgrid_id in selected_ids:
        updated_colors[subgrid_id] = normalized_color
    return updated_colors


def _valid_manual_subgrid_selection(
    raw_value: Any,
    *,
    total_subgrids: int,
) -> list[int]:
    """Return sorted in-range IDs for restoring a multiselect widget safely."""
    try:
        selected_ids = _normalize_subgrid_ids(raw_value)
    except ValueError:
        return []
    return sorted(
        subgrid_id
        for subgrid_id in selected_ids
        if 0 <= subgrid_id < int(total_subgrids)
    )


def _commit_manual_subgrid_color_selection(
    session_state: Any,
    *,
    dp_id: str,
    selection_key: str,
    color_key: str,
    total_subgrids: int,
) -> int:
    """Apply one manual bulk-color edit and clear selection after success."""
    selected_ids = _normalize_subgrid_ids(
        session_state.get(selection_key, [])
    )
    next_colors = apply_color_to_subgrids(
        dict(session_state["dp_colors"].get(dp_id, {}) or {}),
        selected_ids,
        str(session_state.get(color_key, "white") or "white"),
        total_subgrids=total_subgrids,
    )

    session_state["dp_colors"][dp_id] = next_colors
    session_state["dp_is_saved"][dp_id] = False
    session_state[selection_key] = []
    return len(selected_ids)


def _manual_preview_dp_color_map(dp_id: str, dp_index: int) -> dict[int, str]:
    live_dp_colors = st.session_state.get("dp_colors", {})
    if isinstance(live_dp_colors, dict):
        if dp_id in live_dp_colors:
            return _normalize_subgrid_color_map(live_dp_colors.get(dp_id))
        if str(dp_id) in live_dp_colors:
            return _normalize_subgrid_color_map(live_dp_colors.get(str(dp_id)))

    locked_abm_payload = st.session_state.get("locked_abm_payload")
    locked_dp_colors = (
        locked_abm_payload.get("dp_colors", {})
        if isinstance(locked_abm_payload, dict)
        else {}
    )
    if isinstance(locked_dp_colors, dict):
        for candidate_key in (dp_index, str(dp_index), dp_id, str(dp_id)):
            if candidate_key in locked_dp_colors:
                return _normalize_subgrid_color_map(locked_dp_colors.get(candidate_key))
    return {}


def add_new_tab() -> None:
    """Append a new decision point and inherit colors from the previous point.

    Args:
        None.

    Returns:
        None.

    Side Effects:
        Mutates ``st.session_state.decision_points``, ``dp_colors``, and
        ``dp_is_saved`` for the newly created decision point.
    """
    last_dp = st.session_state.decision_points[-1]
    new_id = str(uuid4())
    next_index = len(st.session_state.decision_points) + 1
    st.session_state.decision_points.append(
        {"id": new_id, "name": f"Decision point {next_index}"}
    )
    # Start from the previous decision-point state so edits are incremental.
    st.session_state.dp_colors[new_id] = dict(st.session_state.dp_colors[last_dp["id"]])
    st.session_state.dp_is_saved[new_id] = False


def remove_last_dp() -> None:
    """Remove the most recent decision point and its associated color state.

    Args:
        None.

    Returns:
        None.

    Side Effects:
        Mutates decision-point collections in ``st.session_state``.
    """
    last_dp = st.session_state.decision_points.pop()
    last_dp_id = str(last_dp["id"])
    st.session_state.dp_colors.pop(last_dp_id, None)
    st.session_state.dp_is_saved.pop(last_dp_id, None)
    for key in (
        f"subgrid_select_{last_dp_id}",
        f"subgrid_multiselect_{last_dp_id}",
        f"color_select_{last_dp_id}",
        f"apply_color_{last_dp_id}",
    ):
        st.session_state.pop(key, None)


def _manual_abm_mode_options() -> list[tuple[str, str]]:
    options = [("Manual design", MANUAL_ABM_MODE)]
    for module_spec in list_spread_module_specs():
        options.append(
            (
                f"Use spread module: {module_spec.display_name}",
                f"{SPREAD_MODE_PREFIX}{module_spec.module_id}",
            )
        )
    return options


def _is_spread_mode(mode_value: str | None) -> bool:
    return str(mode_value or "").startswith(SPREAD_MODE_PREFIX)


def _spread_module_id_from_mode(mode_value: str | None) -> str:
    if not _is_spread_mode(mode_value):
        return DEFAULT_SPREAD_MODULE_ID
    return str(mode_value)[len(SPREAD_MODE_PREFIX):] or DEFAULT_SPREAD_MODULE_ID


def _reset_manual_abm_state() -> None:
    new_dp1_id = str(uuid4())
    st.session_state.decision_points = [{"id": new_dp1_id, "name": "Decision point 1"}]
    st.session_state.dp_colors = {}
    st.session_state.dp_is_saved = {}
    for key in list(st.session_state.keys()):
        if str(key).startswith(
            (
                "subgrid_select_",
                "subgrid_multiselect_",
                "color_select_",
                "apply_color_",
            )
        ):
            st.session_state.pop(key, None)


def _initialize_manual_abm_state(*, grid_size: int, subgrid_size: int) -> None:
    _reset_manual_abm_state()
    total_subgrids = total_subgrids_for_geometry(grid_size, subgrid_size)
    dp1_id = st.session_state.decision_points[0]["id"]
    st.session_state.dp_colors = {dp1_id: {i: "white" for i in range(total_subgrids)}}
    st.session_state.dp_is_saved = {dp1_id: False}


def _reset_spread_abm_state() -> None:
    for key in list(st.session_state.keys()):
        if str(key).startswith("spread_abm_"):
            st.session_state.pop(key, None)


def _initialize_spread_abm_state(*, grid_size: int, subgrid_size: int) -> None:
    _reset_spread_abm_state()
    total_subgrids = total_subgrids_for_geometry(grid_size, subgrid_size)
    default_seed_state = seed_state_from_seed_ids(
        total_subgrids,
        default_initial_seed_subgrid_ids(total_subgrids),
    )
    st.session_state.spread_abm_crawl_colors_ordered = list(DEFAULT_CRAWL_COLORS)
    st.session_state.spread_abm_crawl_colors_widget = list(DEFAULT_CRAWL_COLORS)
    st.session_state.spread_abm_grid_cache = (grid_size, subgrid_size)
    st.session_state.spread_abm_seed_state = default_seed_state
    st.session_state.spread_abm_selected_subgrid = min(
        default_initial_seed_subgrid_ids(total_subgrids)[0] if total_subgrids > 0 else 0,
        max(0, total_subgrids - 1),
    )
    st.session_state.spread_abm_selected_state = (
        DEFAULT_CRAWL_COLORS[0] if DEFAULT_CRAWL_COLORS else SEED_EDITOR_BASE_STATE
    )
    st.session_state.spread_abm_preview_decision_point = 1
    st.session_state.spread_abm_seed_value = DEFAULT_SEED
    st.session_state.spread_abm_gif_fps = DEFAULT_SPREAD_GIF_FPS
    st.session_state.spread_abm_gif_dpi = DEFAULT_SPREAD_GIF_DPI
    st.session_state.spread_abm_last_error = None
    st.session_state.spread_abm_gif_error = None


def _switch_abm_authoring_mode(next_mode: str, *, grid_size: int | None = None, subgrid_size: int | None = None) -> None:
    st.session_state.abm_authoring_mode = next_mode
    st.session_state.abm_design_locked = False
    st.session_state.locked_abm_payload = None
    _reset_abm_downstream_configuration_state()
    if _is_spread_mode(next_mode):
        _reset_manual_abm_state()
        if (
            grid_size
            and subgrid_size
            and st.session_state.get("abm_spawn_design_locked", False)
        ):
            _initialize_spread_abm_state(grid_size=grid_size, subgrid_size=subgrid_size)
        else:
            _reset_spread_abm_state()
    else:
        _reset_spread_abm_state()
        if (
            grid_size
            and subgrid_size
            and st.session_state.get("abm_spawn_design_locked", False)
        ):
            _initialize_manual_abm_state(grid_size=grid_size, subgrid_size=subgrid_size)
        else:
            _reset_manual_abm_state()


def _manual_dp_colors_from_state() -> dict[int, dict[int, str]]:
    dp_colors: dict[int, dict[int, str]] = {}
    for idx, dp_data in enumerate(st.session_state.decision_points):
        dp_id = dp_data["id"]
        if dp_id in st.session_state.dp_colors:
            dp_colors[idx + 1] = {
                int(subgrid_id): str(color_name)
                for subgrid_id, color_name in dict(st.session_state.dp_colors[dp_id]).items()
            }
    return dp_colors


def _cell_capacity_for_agent_count(*, grid_size: int, subgrid_size: int, total_agents: int) -> int:
    cells_per_subgrid = subgrid_size ** 2 if subgrid_size else 1
    if cells_per_subgrid <= 0:
        return 1
    return max(1, math.ceil(total_agents / cells_per_subgrid))


def build_locked_abm_payload(
    *,
    design_mode: str,
    grid_size: int,
    subgrid_size: int,
    total_agents: int,
    dp_colors: dict[int, dict[int, str]],
    initial_positions: dict[str, list[int]] | None = None,
    cell_capacity: int | None = None,
    spread_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_cell_capacity = _cell_capacity_for_agent_count(
        grid_size=int(grid_size),
        subgrid_size=int(subgrid_size),
        total_agents=int(total_agents),
    )
    resolved_cell_capacity = (
        base_cell_capacity if cell_capacity is None else int(cell_capacity)
    )
    if resolved_cell_capacity < base_cell_capacity:
        raise ValueError("Spawn cell capacity cannot be below the ABM base capacity.")
    return {
        "grid_size": int(grid_size),
        "subgrid_size": int(subgrid_size),
        "cell_capacity": resolved_cell_capacity,
        "default_color": "white",
        "initial_positions": {
            str(agent_id): [int(position[0]), int(position[1])]
            for agent_id, position in dict(initial_positions or {}).items()
        },
        "initial_features": [],
        "access_level": {},
        "dp_colors": {
            int(dp_index): {
                int(subgrid_id): str(color_name)
                for subgrid_id, color_name in dict(color_map).items()
            }
            for dp_index, color_map in dict(dp_colors).items()
        },
        "design_mode": str(design_mode),
        "spread_config": dict(spread_config) if spread_config is not None else None,
    }


def _current_locked_abm_payload() -> dict[str, Any]:
    grid_size = int(st.session_state.locked_grid_size)
    subgrid_size = int(st.session_state.locked_subgrid_size)
    total_agents = len(st.session_state.agent_descriptors)
    current_mode = str(st.session_state.get("abm_authoring_mode", MANUAL_ABM_MODE))
    if not st.session_state.get("abm_spawn_design_locked", False):
        raise ValueError("Lock Spawn Design before locking ABM Design.")
    initial_positions = spawn_design.get_locked_initial_positions(st.session_state)
    base_cell_capacity = _cell_capacity_for_agent_count(
        grid_size=grid_size,
        subgrid_size=subgrid_size,
        total_agents=total_agents,
    )
    spawn_cell_capacity = spawn_design.get_locked_cell_capacity(
        st.session_state,
        fallback=base_cell_capacity,
    )
    if total_agents and len(initial_positions) != total_agents:
        raise ValueError(
            "Spawn Design does not contain one explicit position for every Agent."
        )

    if _is_spread_mode(current_mode):
        result = st.session_state.get("spread_abm_result")
        if result is None:
            raise ValueError("Run the spread module before locking ABM Design.")
        return build_locked_abm_payload(
            design_mode="spread",
            grid_size=grid_size,
            subgrid_size=subgrid_size,
            total_agents=total_agents,
            dp_colors=spread_result_to_dp_color_maps(result),
            initial_positions=initial_positions,
            cell_capacity=spawn_cell_capacity,
            spread_config=build_spread_config_payload(
                module_id=_spread_module_id_from_mode(current_mode),
                crawl_colors=st.session_state.get("spread_abm_crawl_colors_ordered", DEFAULT_CRAWL_COLORS),
                initial_seed_subgrid_ids=seed_subgrid_ids_from_seed_state(
                    st.session_state.get("spread_abm_seed_state", {})
                ),
                module_params=st.session_state.get("spread_abm_module_params", {}),
                transition_delays=st.session_state.get("spread_abm_transition_delays", {}),
                transition_spread_probabilities=st.session_state.get("spread_abm_transition_probabilities", {}),
                transition_thresholds=st.session_state.get("spread_abm_transition_thresholds", {}),
            ),
        )

    return build_locked_abm_payload(
        design_mode="manual",
        grid_size=grid_size,
        subgrid_size=subgrid_size,
        total_agents=total_agents,
        dp_colors=_manual_dp_colors_from_state(),
        initial_positions=initial_positions,
        cell_capacity=spawn_cell_capacity,
    )


def _resolved_abm_payload_for_export() -> dict[str, Any]:
    locked_abm_payload = st.session_state.get("locked_abm_payload")
    if locked_abm_payload:
        return dict(locked_abm_payload)

    grid_size = st.session_state.locked_grid_size
    subgrid_size = st.session_state.locked_subgrid_size
    if grid_size is None or subgrid_size is None:
        return {
            "grid_size": None,
            "subgrid_size": None,
            "cell_capacity": 1,
            "default_color": "white",
            "initial_positions": {},
            "initial_features": [],
            "access_level": {},
            "dp_colors": {},
            "design_mode": str(st.session_state.get("abm_authoring_mode", MANUAL_ABM_MODE)),
            "spread_config": None,
        }

    return build_locked_abm_payload(
        design_mode="manual",
        grid_size=int(grid_size),
        subgrid_size=int(subgrid_size),
        total_agents=len(st.session_state.agent_descriptors),
        dp_colors=_manual_dp_colors_from_state(),
        initial_positions=spawn_design.get_locked_initial_positions(
            st.session_state
        ),
        cell_capacity=spawn_design.get_locked_cell_capacity(
            st.session_state,
            fallback=_cell_capacity_for_agent_count(
                grid_size=int(grid_size),
                subgrid_size=int(subgrid_size),
                total_agents=len(st.session_state.agent_descriptors),
            ),
        ),
    )


def _current_spread_abm_run_payload_from_session() -> dict[str, Any]:
    grid_size = int(st.session_state.locked_grid_size)
    subgrid_size = int(st.session_state.locked_subgrid_size)
    module_id = _spread_module_id_from_mode(st.session_state.get("abm_authoring_mode", MANUAL_ABM_MODE))
    ordered_crawl_colors = list(
        st.session_state.get("spread_abm_crawl_colors_ordered", DEFAULT_CRAWL_COLORS)
    )
    current_seed_ids = seed_subgrid_ids_from_seed_state(
        st.session_state.get("spread_abm_seed_state", {})
    )
    module_params = dict(st.session_state.get("spread_abm_module_params", {}))
    transition_delays = dict(st.session_state.get("spread_abm_transition_delays", {}))
    transition_spread_probabilities = dict(
        st.session_state.get("spread_abm_transition_probabilities", {})
    )
    transition_thresholds = dict(st.session_state.get("spread_abm_transition_thresholds", {}))
    seed_value = int(st.session_state.get("spread_abm_seed_value", DEFAULT_SEED))
    gif_fps = int(st.session_state.get("spread_abm_gif_fps", DEFAULT_SPREAD_GIF_FPS))
    gif_dpi = int(st.session_state.get("spread_abm_gif_dpi", DEFAULT_SPREAD_GIF_DPI))
    current_run_signature = build_run_input_signature(
        grid_size=grid_size,
        subgrid_size=subgrid_size,
        seed=seed_value,
        crawl_colors=ordered_crawl_colors,
        initial_seed_subgrid_ids=current_seed_ids,
        module_params=module_params,
        transition_delays=transition_delays,
        transition_spread_probabilities=transition_spread_probabilities,
        transition_thresholds=transition_thresholds,
        gif_fps=gif_fps,
        gif_dpi=gif_dpi,
    )
    return {
        "module_id": module_id,
        "grid_size": grid_size,
        "subgrid_size": subgrid_size,
        "ordered_crawl_colors": ordered_crawl_colors,
        "current_seed_ids": current_seed_ids,
        "module_params": module_params,
        "transition_delays": transition_delays,
        "transition_spread_probabilities": transition_spread_probabilities,
        "transition_thresholds": transition_thresholds,
        "seed_value": seed_value,
        "gif_fps": gif_fps,
        "gif_dpi": gif_dpi,
        "current_run_signature": current_run_signature,
    }


def _current_spread_agent_overlay_inputs() -> tuple[
    tuple[tuple[int, str, int, int], ...],
    tuple[spawn_design.SpawnLayerSpec, ...],
]:
    try:
        layer_specs = tuple(
            spawn_design.collect_spawn_layers(
                list(st.session_state.get("layer_", []) or []),
                dict(st.session_state.get("agent_descriptors", {}) or {}),
            )
        )
    except spawn_design.SpawnDesignError:
        layer_specs = ()
    position_rows = spawn_design.locked_position_rows(
        layer_specs=layer_specs,
        positions=spawn_design.get_locked_initial_positions(st.session_state),
    )
    return position_rows, layer_specs


def _spread_agent_figure_decorator(
    *,
    spawn_position_rows: tuple[tuple[int, str, int, int], ...],
    spawn_layer_specs: tuple[spawn_design.SpawnLayerSpec, ...],
    grid_size: int,
) -> SpreadFigureDecorator | None:
    if not spawn_position_rows or not spawn_layer_specs:
        return None
    positions_by_layer = spawn_design.positions_by_layer_from_rows(
        spawn_position_rows
    )

    def _decorate(figure: Any) -> None:
        if not figure.axes:
            return
        spawn_design.draw_agent_position_overlay(
            figure.axes[0],
            positions_by_layer=positions_by_layer,
            layer_specs=spawn_layer_specs,
            grid_size=int(grid_size),
        )
        figure.tight_layout()

    return _decorate


def _on_run_spread_abm(*, render_animation: bool = True) -> None:
    run_payload = _current_spread_abm_run_payload_from_session()
    did_invalidate_spread_artifacts = invalidate_stale_run_artifacts(
        st.session_state,
        current_signature=run_payload["current_run_signature"],
        result_key="spread_abm_result",
        rendered_gif_key="spread_abm_rendered_gif",
        error_key="spread_abm_last_error",
        signature_key="spread_abm_active_signature",
    )
    if did_invalidate_spread_artifacts:
        st.session_state.pop("spread_abm_gif_error", None)

    st.session_state.spread_abm_active_signature = run_payload["current_run_signature"]
    st.session_state.spread_abm_is_running = True
    try:
        request = build_demo_request(
            module_id=str(run_payload["module_id"]),
            grid_size=int(run_payload["grid_size"]),
            subgrid_size=int(run_payload["subgrid_size"]),
            seed=int(run_payload["seed_value"]),
            crawl_colors=list(run_payload["ordered_crawl_colors"]),
            initial_seed_subgrid_ids=list(run_payload["current_seed_ids"]),
            module_params=dict(run_payload["module_params"]),
            transition_delays=dict(run_payload["transition_delays"]),
            transition_spread_probabilities=dict(run_payload["transition_spread_probabilities"]),
            transition_thresholds=dict(run_payload["transition_thresholds"]),
        )
        spawn_position_rows, spawn_layer_specs = (
            _current_spread_agent_overlay_inputs()
        )
        if render_animation:
            result, rendered_gif, gif_error = run_spread_demo_with_optional_gif(
                request,
                module_id=str(run_payload["module_id"]),
                fps=int(run_payload["gif_fps"]),
                dpi=int(run_payload["gif_dpi"]),
                figure_decorator=_spread_agent_figure_decorator(
                    spawn_position_rows=spawn_position_rows,
                    spawn_layer_specs=spawn_layer_specs,
                    grid_size=int(run_payload["grid_size"]),
                ),
            )
        else:
            # Presentation-only deferred media: the exact same registered
            # computation runs; the preview builds GIF bytes on panel open.
            from simulation_engine.spread_modules.spread_registry import run_spread_module
            result = run_spread_module(str(run_payload["module_id"]), request)
            rendered_gif, gif_error = None, None
        st.session_state.spread_abm_result = result
        st.session_state.spread_abm_last_error = None
        st.session_state.spread_abm_gif_error = gif_error
        if rendered_gif is not None:
            st.session_state.spread_abm_rendered_gif = rendered_gif
        else:
            st.session_state.pop("spread_abm_rendered_gif", None)
        st.session_state.spread_abm_preview_decision_point = 1
    except Exception as exc:
        st.session_state.pop("spread_abm_result", None)
        st.session_state.pop("spread_abm_rendered_gif", None)
        st.session_state.spread_abm_last_error = str(exc)
        st.session_state.pop("spread_abm_gif_error", None)
    finally:
        st.session_state.spread_abm_is_running = False


def _on_lock_abm_design() -> None:
    try:
        st.session_state.locked_abm_payload = _current_locked_abm_payload()
    except Exception as exc:
        st.session_state.abm_lock_error = str(exc)
        return
    st.session_state.pop("abm_lock_error", None)
    _reset_abm_downstream_configuration_state()
    st.session_state.abm_design_locked = True


def _on_unlock_abm_design() -> None:
    st.session_state.abm_design_locked = False
    st.session_state.locked_abm_payload = None
    _reset_abm_downstream_configuration_state()


def _reset_abm_downstream_configuration_state() -> None:
    """Invalidate every unlocked authoring stage that depends on ABM state."""

    _reset_lifecycle_configuration_state()
    reset_exposure_design_state()
    reset_sim_loop_configuration_state()


def _render_spread_param_widget(
    st_module: Any,
    param_spec: Any,
    *,
    widget_key_prefix: str,
    disabled: bool = False,
) -> Any:
    widget_key = f"{widget_key_prefix}_{param_spec.key}"
    help_text = str(param_spec.help_text).strip() or None

    if param_spec.kind == "select":
        options = list(param_spec.options)
        default_index = options.index(param_spec.default) if param_spec.default in options else 0
        return st_module.selectbox(
            str(param_spec.label),
            options=options,
            index=default_index,
            key=widget_key,
            help=help_text,
            disabled=disabled,
        )

    if param_spec.kind == "int":
        if param_spec.min_value is not None and param_spec.max_value is not None:
            return int(
                st_module.slider(
                    str(param_spec.label),
                    min_value=int(param_spec.min_value),
                    max_value=int(param_spec.max_value),
                    value=int(param_spec.default),
                    step=int(param_spec.step or 1),
                    key=widget_key,
                    help=help_text,
                    disabled=disabled,
                )
            )
        return int(
            st_module.number_input(
                str(param_spec.label),
                value=int(param_spec.default),
                step=int(param_spec.step or 1),
                key=widget_key,
                help=help_text,
                disabled=disabled,
            )
        )

    if param_spec.kind == "float":
        if param_spec.min_value is not None and param_spec.max_value is not None:
            return float(
                st_module.slider(
                    str(param_spec.label),
                    min_value=float(param_spec.min_value),
                    max_value=float(param_spec.max_value),
                    value=float(param_spec.default),
                    step=float(param_spec.step or 0.01),
                    key=widget_key,
                    help=help_text,
                    disabled=disabled,
                )
            )
        return float(
            st_module.number_input(
                str(param_spec.label),
                value=float(param_spec.default),
                step=float(param_spec.step or 0.01),
                key=widget_key,
                help=help_text,
                disabled=disabled,
            )
        )

    return st_module.text_input(
        str(param_spec.label),
        value=str(param_spec.default or ""),
        key=widget_key,
        help=help_text,
        disabled=disabled,
    )


def _render_inline_media_bytes(
    media_bytes: bytes,
    *,
    mime_type: str,
    alt_text: str,
) -> None:
    encoded_bytes = base64.b64encode(bytes(media_bytes)).decode("ascii")
    escaped_alt_text = html.escape(str(alt_text), quote=True)
    st.markdown(
        (
            "<div style='width:100%; display:flex; justify-content:center;'>"
            f"<img src='data:{mime_type};base64,{encoded_bytes}' "
            f"alt='{escaped_alt_text}' "
            "style='max-width:100%; height:auto; display:block;' />"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def _render_inline_figure(
    figure: Any,
    *,
    dpi: int = 120,
    alt_text: str,
) -> None:
    _render_inline_media_bytes(
        render_figure_to_png_bytes(figure, dpi=dpi),
        mime_type="image/png",
        alt_text=alt_text,
    )


def _spawn_layer_spec_cache_rows(
    layer_specs: tuple[spawn_design.SpawnLayerSpec, ...],
) -> tuple[tuple[int, str, str, tuple[str, ...], tuple[str, ...]], ...]:
    """Return an immutable, complete cache identity for Spawn overlay layers."""

    return tuple(
        (
            int(spec.layer_id),
            str(spec.layer_key),
            str(spec.layer_label),
            tuple(str(agent_id) for agent_id in spec.agent_ids),
            tuple(str(agent_type) for agent_type in spec.agent_types),
        )
        for spec in layer_specs
    )


@st.cache_data(show_spinner=False, max_entries=128)
def _cached_abm_grid_png(
    *,
    grid_size: int,
    subgrid_size: int,
    color_rows: tuple[tuple[int, str], ...],
    selected_subgrids: tuple[int, ...],
    dpi: int,
    spawn_position_rows: tuple[tuple[int, str, int, int], ...] = (),
    spawn_layer_spec_rows: tuple[
        tuple[int, str, str, tuple[str, ...], tuple[str, ...]], ...
    ] = (),
) -> bytes:
    """Render a content-addressed manual/seed preview as immutable PNG bytes."""

    layer_specs = tuple(
        spawn_design.SpawnLayerSpec(
            layer_id=int(layer_id),
            layer_key=str(layer_key),
            layer_label=str(layer_label),
            agent_ids=tuple(agent_ids),
            agent_types=tuple(agent_types),
        )
        for layer_id, layer_key, layer_label, agent_ids, agent_types
        in spawn_layer_spec_rows
    )
    figure = render_Grid().render_init_state_dp_grid(
        int(grid_size),
        int(subgrid_size),
        {int(subgrid_id): str(color) for subgrid_id, color in color_rows},
        selected_subgrids=selected_subgrids,
        spawn_position_rows=spawn_position_rows,
        spawn_layer_specs=layer_specs,
    )
    try:
        return render_figure_to_png_bytes(figure, dpi=int(dpi))
    finally:
        plt.close(figure)


def _render_cached_abm_grid(
    *,
    grid_size: int,
    subgrid_size: int,
    colors: dict[int, str],
    selected_subgrids: Any,
    spawn_position_rows: tuple[tuple[int, str, int, int], ...],
    spawn_layer_specs: tuple[spawn_design.SpawnLayerSpec, ...],
    alt_text: str,
    dpi: int = 120,
) -> None:
    """Render a cached ABM grid preview without caching mutable state."""

    preview_png = _cached_abm_grid_png(
        grid_size=int(grid_size),
        subgrid_size=int(subgrid_size),
        color_rows=tuple(sorted(_normalize_subgrid_color_map(colors).items())),
        selected_subgrids=tuple(sorted(_normalize_subgrid_ids(selected_subgrids))),
        dpi=int(dpi),
        spawn_position_rows=tuple(spawn_position_rows),
        spawn_layer_spec_rows=_spawn_layer_spec_cache_rows(spawn_layer_specs),
    )
    _render_inline_media_bytes(
        preview_png,
        mime_type="image/png",
        alt_text=alt_text,
    )


@st.cache_data(show_spinner=False)
def _cached_spread_result_png(
    frame,
    grid_spec,
    decision_point: int,
    dpi: int,
    spawn_position_rows: tuple[tuple[int, str, int, int], ...] = (),
    spawn_layer_specs: tuple[spawn_design.SpawnLayerSpec, ...] = (),
) -> bytes:
    fig = render_spread_frame_figure(
        frame, grid_spec, title=f"Decision point {decision_point}",
    )
    try:
        if spawn_position_rows and spawn_layer_specs and fig.axes:
            spawn_design.draw_agent_position_overlay(
                fig.axes[0],
                positions_by_layer=spawn_design.positions_by_layer_from_rows(
                    spawn_position_rows
                ),
                layer_specs=spawn_layer_specs,
                grid_size=int(grid_spec.grid_size),
            )
            fig.tight_layout()
        return render_figure_to_png_bytes(fig, dpi=dpi)
    finally:
        plt.close(fig)


def _render_grid_lock_controls(
    grid_subgrid_size: tuple[int, int],
    simulation_type: str,
    *,
    configuration_fragment_key: str | None = None,
    validate_geometry: bool = False,
) -> None:
    """Render the upstream grid lock inside the Parameters card.

    ``validate_geometry`` is an optional presentation hook for the isolated
    authoring workspace: when set, a lock action refuses grid/subgrid pairs
    that do not divide evenly (for example 10 x 4) and explains why. The
    Original default keeps the native behavior unchanged.
    """

    st.text("lock grid size")
    grid_lock_btn_label = (
        "Unlock grid size and reset ABM design "
        if st.session_state.grid_lock
        else "Lock grid size"
    )
    unlock_blocked = bool(
        st.session_state.grid_lock
        and grid_unlock_is_blocked(st.session_state)
    )
    if not configuration_action_triggered(
        st.button(
            grid_lock_btn_label,
            **configuration_event_kwargs(
                configuration_fragment_key, 'grid_lock_transition',
            ),
            width='stretch',
            disabled=unlock_blocked,
            help=(
                "Unlock Spawn & Colour, Lifecycle & Exposure and Execution first."
                if unlock_blocked else None
            ),
        ),
        'grid_lock_transition',
        allowed=not unlock_blocked,
    ):
        return

    new_lock_state = not st.session_state.grid_lock
    grid_size, subgrid_size = (
        int(grid_subgrid_size[0]),
        int(grid_subgrid_size[1]),
    )
    if new_lock_state and validate_geometry and grid_size % subgrid_size:
        render_issue(
            "warning",
            "Unsupported geometry",
            (
                f"{grid_size} x {subgrid_size} does not divide evenly. Choose "
                "a subgrid side that divides the grid side exactly before "
                "locking the grid."
            ),
        )
        return
    if new_lock_state:
        st.session_state.locked_grid_size = int(grid_subgrid_size[0])
        st.session_state.locked_subgrid_size = int(grid_subgrid_size[1])
        st.session_state.locked_simulation_type = simulation_type
        st.session_state.locked_abm_payload = None
        spawn_design.reset_spawn_design_state(st.session_state)
        _reset_manual_abm_state()
        _reset_spread_abm_state()
    else:
        # Unlocking grid resets all downstream configuration because ABM
        # geometry is an upstream dependency for later locks.
        spawn_design.reset_spawn_design_state(st.session_state)
        _reset_manual_abm_state()
        _reset_spread_abm_state()
        st.session_state.locked_grid_size = None
        st.session_state.locked_subgrid_size = None
        st.session_state.locked_simulation_type = None
        st.session_state.abm_design_locked = False
        st.session_state.locked_abm_payload = None
        _reset_abm_downstream_configuration_state()

    st.session_state.grid_lock = new_lock_state
    request_configuration_refresh(configuration_fragment_key)


@st.fragment
def _render_spread_result_fragment() -> None:
    """Render spread-result presentation controls from fresh Session State."""

    with st.container(border=True, key="spread_abm_result_card"):
        st.subheader("Spread Result")
        result = st.session_state.get("spread_abm_result")
        rendered_gif = st.session_state.get("spread_abm_rendered_gif")
        gif_error = st.session_state.get("spread_abm_gif_error")
        if st.session_state.get("spread_abm_is_running", False):
            with st.spinner("Rendering spread preview…"):
                st.empty()
            return
        if result is None:
            render_empty_state("Run the spread to create decision points and a preview.")
            return

        preview_dp = min(
            max(
                1,
                int(
                    st.session_state.get(
                        "spread_abm_preview_decision_point",
                        1,
                    )
                ),
            ),
            len(result.frames),
        )
        if int(
            st.session_state.get("spread_abm_preview_decision_point", 1)
        ) != preview_dp:
            st.session_state.spread_abm_preview_decision_point = preview_dp

        spawn_position_rows, spawn_layer_specs = (
            _current_spread_agent_overlay_inputs()
        )
        result_preview_col, result_gif_col = st.columns(2, gap="large")
        with result_preview_col:
            if len(result.frames) > 1:
                st.slider(
                    "Preview decision point",
                    min_value=1,
                    max_value=len(result.frames),
                    key="spread_abm_preview_decision_point",
                    disabled=False,
                    help=(
                        "Scrub through the generated decision-point frames "
                        "to inspect the spread at each step."
                    ),
                )
                preview_dp = int(
                    st.session_state.spread_abm_preview_decision_point
                )

            preview_frame = result.frames[preview_dp - 1]
            result_preview_png = _cached_spread_result_png(
                frame=preview_frame,
                grid_spec=result.grid_spec,
                decision_point=preview_dp,
                dpi=120,
                spawn_position_rows=spawn_position_rows,
                spawn_layer_specs=spawn_layer_specs,
            )
            _render_inline_media_bytes(
                result_preview_png,
                mime_type="image/png",
                alt_text=f"Spread decision point {preview_dp}",
            )
            st.caption(
                "Hierarchy · "
                + displayed_hierarchy_text(
                    result=result,
                    current_crawl_colors=st.session_state.get(
                        "spread_abm_crawl_colors_ordered",
                        DEFAULT_CRAWL_COLORS,
                    ),
                )
            )
            st.caption(
                metrics_line(
                    f"{len(result.frames)} frames",
                    "animation available"
                    if rendered_gif is not None
                    else "animation unavailable",
                )
            )
        with result_gif_col:
            st.caption("Animated spread")
            if rendered_gif is not None:
                _render_inline_media_bytes(
                    rendered_gif.gif_bytes,
                    mime_type="image/gif",
                    alt_text="Spread result GIF preview",
                )
            elif gif_error:
                render_issue(
                    "warning",
                    "Animation unavailable",
                    (
                        "The spread result is ready, but its animation could "
                        "not be created. Review the preview settings and rerun."
                    ),
                )
            else:
                render_empty_state(
                    "Spread result ready · no animation was created for this run."
                )


def _render_manual_color_design(
    *,
    grid_size: int,
    subgrid_size: int,
    total_subgrids: int,
    abm_design_locked: bool,
    spawn_position_rows: tuple[tuple[int, str, int, int], ...],
    spawn_layer_specs: tuple[spawn_design.SpawnLayerSpec, ...],
) -> None:
    """Render manual decision-point authoring inside the Color fragment."""

    st.text("Decision points")
    last_dp_id = st.session_state.decision_points[-1]["id"]
    add_btn_disabled = abm_design_locked or (
        not st.session_state.dp_is_saved.get(last_dp_id, False)
    )
    tab_labels = [tab_data["name"] for tab_data in st.session_state.decision_points]
    tabs = st.tabs(tab_labels)

    for dp_index, (tab, tab_data) in enumerate(
        zip(tabs, st.session_state.decision_points),
        start=1,
    ):
        dp_id = tab_data["id"]
        with tab:
            dp_col1 = st.container()
            dp_col2 = st.container()
            with dp_col1:
                st.text("Toolbox")
                selection_key = f"subgrid_multiselect_{dp_id}"
                color_key = f"color_select_{dp_id}"
                normalized_selection = _valid_manual_subgrid_selection(
                    st.session_state.get(selection_key, []),
                    total_subgrids=total_subgrids,
                )
                if (
                    selection_key not in st.session_state
                    or st.session_state.get(selection_key) != normalized_selection
                ):
                    st.session_state[selection_key] = normalized_selection

                selected_subgrids = st.multiselect(
                    "Subgrids",
                    options=list(range(total_subgrids)),
                    key=selection_key,
                    format_func=lambda subgrid_id: f"Subgrid {subgrid_id}",
                    disabled=abm_design_locked,
                    placeholder="Choose one or more subgrids",
                    help=(
                        "Select every subgrid tile to paint. Selected tiles "
                        "are outlined with a thick black border until the "
                        "color is applied."
                    ),
                )
                selected_count = len(selected_subgrids)
                st.caption(
                    f"{selected_count} "
                    f"{'subgrid' if selected_count == 1 else 'subgrids'} selected"
                )

                color_col, apply_col = st.columns(2)
                with color_col:
                    st.selectbox(
                        "Color",
                        options=ABM_COLOR_ORDER,
                        key=color_key,
                        disabled=abm_design_locked,
                        help=(
                            "Choose the color to apply to every selected "
                            "subgrid. White clears previously assigned colors."
                        ),
                    )
                with apply_col:

                    def apply_color(
                        dp_id=dp_id,
                        selection_key=selection_key,
                        color_key=color_key,
                        total_subgrids=total_subgrids,
                    ):
                        _commit_manual_subgrid_color_selection(
                            st.session_state,
                            dp_id=dp_id,
                            selection_key=selection_key,
                            color_key=color_key,
                            total_subgrids=total_subgrids,
                        )

                    st.button(
                        "Apply Color",
                        key=f"apply_color_{dp_id}",
                        on_click=apply_color,
                        width="stretch",
                        disabled=abm_design_locked or not selected_subgrids,
                        help="Apply the chosen color to all selected subgrids.",
                    )

                def save_dp(dp_id=dp_id):
                    st.session_state.dp_is_saved[dp_id] = True

                st.button(
                    "save dp grid",
                    key=f"save_button_{dp_id}",
                    on_click=save_dp,
                    width="stretch",
                    disabled=abm_design_locked,
                )
                st.button(
                    "Add new decision point",
                    key=f"add_dp_button_{dp_id}",
                    on_click=add_new_tab,
                    disabled=add_btn_disabled,
                    width="stretch",
                )

                is_last_dp = dp_id == st.session_state.decision_points[-1]["id"]
                if is_last_dp and len(st.session_state.decision_points) > 1:
                    st.button(
                        "Remove decision point",
                        key=f"remove_button_{dp_id}",
                        on_click=remove_last_dp,
                        width="stretch",
                        disabled=abm_design_locked,
                    )

            with dp_col2:
                _render_cached_abm_grid(
                    grid_size=grid_size,
                    subgrid_size=subgrid_size,
                    colors=_manual_preview_dp_color_map(dp_id, dp_index),
                    selected_subgrids=st.session_state.get(selection_key, []),
                    spawn_position_rows=spawn_position_rows,
                    spawn_layer_specs=spawn_layer_specs,
                    alt_text=f"Manual decision point preview {dp_id}",
                )


def _render_abm_lock_controls(*, configuration_fragment_key: str | None = None) -> None:
    """Render the canonical ABM lock barrier and synchronize the owning workflow."""

    st.divider()
    if not st.session_state.abm_design_locked:
        if configuration_action_triggered(
            st.button(
                'Lock ABM Design',
                width='stretch',
                key='lock_abm_design_btn',
                **configuration_event_kwargs(
                    configuration_fragment_key, 'lock_abm_design_btn',
                ),
            ),
            'lock_abm_design_btn',
        ):
            _on_lock_abm_design()
            if st.session_state.abm_design_locked:
                request_configuration_refresh(configuration_fragment_key)
        if st.session_state.get("abm_lock_error"):
            render_issue(
                "error",
                "ABM Design could not be locked",
                _abm_lock_error_guidance(st.session_state.abm_lock_error),
            )
        return

    inner_lock_active = abm_design_unlock_is_blocked(st.session_state)
    if configuration_action_triggered(
        st.button(
            'Unlock ABM Design',
            width='stretch',
            disabled=inner_lock_active,
            help="Unlock Lifecycle & Exposure and Execution first." if inner_lock_active else None,
            key='unlock_abm_design_btn',
            **configuration_event_kwargs(
                configuration_fragment_key, 'unlock_abm_design_btn',
            ),
        ),
        'unlock_abm_design_btn',
        allowed=not inner_lock_active,
    ):
        _on_unlock_abm_design()
        request_configuration_refresh(configuration_fragment_key)


def _move_spread_hierarchy_selection(direction: str) -> None:
    """Move the current hierarchy color before the Color fragment rerenders."""

    ordered_colors = list(
        st.session_state.get(
            "spread_abm_crawl_colors_ordered",
            DEFAULT_CRAWL_COLORS,
        )
    )
    selected_color = st.session_state.get(
        "spread_abm_hierarchy_selected_color"
    )
    if selected_color not in ordered_colors:
        return
    st.session_state.spread_abm_crawl_colors_ordered = (
        move_crawl_color_in_hierarchy(
            ordered_colors,
            str(selected_color),
            direction=direction,
        )
    )


def _render_spread_color_design(
    *,
    grid_size: int,
    subgrid_size: int,
    total_subgrids: int,
    abm_design_locked: bool,
    spawn_position_rows: tuple[tuple[int, str, int, int], ...],
    spawn_layer_specs: tuple[spawn_design.SpawnLayerSpec, ...],
    seed_editor: Callable[..., None] | None = None,
    result_renderer: Callable[[], None] | None = None,
    run_action: Callable[[], None] | None = None,
    compact: bool = False,
) -> None:
    """Render spread authoring inside the Color fragment.

    The optional ``seed_editor`` / ``result_renderer`` / ``compact`` arguments
    are presentation-only hooks for the isolated authoring workspace. The
    defaults preserve the Original widget layout and control behavior exactly;
    the canonical ``spread_abm_`` Session State remains unchanged either way.
    """

    module_id = _spread_module_id_from_mode(
        st.session_state.abm_authoring_mode
    )
    module_spec = get_spread_module_spec(module_id)
    st.text("Spread design")

    if st.session_state.get("spread_abm_grid_cache") != (
        grid_size,
        subgrid_size,
    ):
        _initialize_spread_abm_state(
            grid_size=grid_size,
            subgrid_size=subgrid_size,
        )
    if "spread_abm_crawl_colors_ordered" not in st.session_state:
        st.session_state.spread_abm_crawl_colors_ordered = list(
            DEFAULT_CRAWL_COLORS
        )
    if "spread_abm_crawl_colors_widget" not in st.session_state:
        st.session_state.spread_abm_crawl_colors_widget = list(
            DEFAULT_CRAWL_COLORS
        )
    if "spread_abm_seed_state" not in st.session_state:
        st.session_state.spread_abm_seed_state = seed_state_from_seed_ids(
            total_subgrids,
            default_initial_seed_subgrid_ids(total_subgrids),
        )

    crawl_widget_key = "spread_abm_crawl_colors_widget"
    if compact:
        # A module switch resets canonical spread state while its controls are
        # unmounted. Use a disposable module-specific widget so an old browser
        # multiselect payload cannot overwrite the newly initialized hierarchy.
        crawl_widget_key = f"preview_abm_crawl_colors_{module_id}"
        if crawl_widget_key not in st.session_state:
            st.session_state[crawl_widget_key] = list(
                st.session_state.spread_abm_crawl_colors_widget
            )
    selected_crawl_colors = st.multiselect(
        "Crawl colors",
        options=ABM_COLOR_ORDER[1:],
        key=crawl_widget_key,
        disabled=abm_design_locked,
        help=(
            "Choose which crawl colors are active. Use the hierarchy controls "
            "below to order them explicitly."
        ),
    )
    if compact:
        st.session_state.spread_abm_crawl_colors_widget = list(selected_crawl_colors)
    ordered_crawl_colors = sync_crawl_color_membership(
        st.session_state.get(
            "spread_abm_crawl_colors_ordered",
            DEFAULT_CRAWL_COLORS,
        ),
        selected_crawl_colors,
    )
    if (
        st.session_state.get("spread_abm_crawl_colors_ordered")
        != ordered_crawl_colors
    ):
        st.session_state.spread_abm_crawl_colors_ordered = ordered_crawl_colors

    if ordered_crawl_colors:
        if (
            st.session_state.get("spread_abm_hierarchy_selected_color")
            not in ordered_crawl_colors
        ):
            st.session_state.spread_abm_hierarchy_selected_color = (
                ordered_crawl_colors[0]
            )
        hierarchy_selected_color = st.selectbox(
            "Hierarchy color",
            options=ordered_crawl_colors,
            format_func=spread_layer_label,
            key="spread_abm_hierarchy_selected_color",
            disabled=abm_design_locked,
            help=(
                "Select a crawl color, then move it up or down to set the "
                "hierarchy."
            ),
        )
        selected_hierarchy_index = ordered_crawl_colors.index(
            hierarchy_selected_color
        )
        move_up_col, move_down_col = st.columns(2)
        move_up_col.button(
            "Move up",
            width="stretch",
            disabled=abm_design_locked or selected_hierarchy_index == 0,
            help="Move the selected crawl color one step earlier in the hierarchy.",
            on_click=_move_spread_hierarchy_selection,
            args=("up",),
        )
        move_down_col.button(
            "Move down",
            width="stretch",
            disabled=(
                abm_design_locked
                or selected_hierarchy_index == len(ordered_crawl_colors) - 1
            ),
            help="Move the selected crawl color one step later in the hierarchy.",
            on_click=_move_spread_hierarchy_selection,
            args=("down",),
        )

    hierarchy_preview = hierarchy_preview_text(ordered_crawl_colors)
    if st.session_state.get("spread_abm_hierarchy_preview") != hierarchy_preview:
        st.session_state.spread_abm_hierarchy_preview = hierarchy_preview
    st.text_input(
        "Hierarchy",
        disabled=True,
        key="spread_abm_hierarchy_preview",
        help=(
            "Read-only preview of the exact crawl order the spread engine "
            "will use for this run."
        ),
    )

    normalized_seed_state = seed_state_from_seed_ids(
        total_subgrids,
        seed_subgrid_ids_from_seed_state(
            st.session_state.spread_abm_seed_state
        ),
    )
    if st.session_state.get("spread_abm_seed_state") != normalized_seed_state:
        st.session_state.spread_abm_seed_state = normalized_seed_state

    if seed_editor is not None:
        # Presentation-only delegation: the editor owns the seed slider/state
        # widgets and preview, reading and writing the canonical native
        # ``spread_abm_seed_state`` without an extra seeded-state model.
        seed_editor(
            total_subgrids=total_subgrids,
            ordered_crawl_colors=ordered_crawl_colors,
            disabled=abm_design_locked,
        )
        current_seed_ids = seed_subgrid_ids_from_seed_state(
            st.session_state.spread_abm_seed_state
        )
    else:
        clamped_subgrid = min(
            int(st.session_state.get("spread_abm_selected_subgrid", 0)),
            max(0, total_subgrids - 1),
        )
        if (
            int(st.session_state.get("spread_abm_selected_subgrid", 0))
            != clamped_subgrid
        ):
            st.session_state.spread_abm_selected_subgrid = clamped_subgrid

        current_seed_layer_id = (
            ordered_crawl_colors[0] if ordered_crawl_colors else None
        )
        valid_seed_states = seed_editor_state_options(ordered_crawl_colors)
        current_selected_subgrid = clamped_subgrid
        default_selected_state = (
            current_seed_layer_id
            if (
                current_seed_layer_id
                and normalized_seed_state.get(current_selected_subgrid, False)
            )
            else SEED_EDITOR_BASE_STATE
        )
        if (
            st.session_state.get("spread_abm_selected_state")
            not in valid_seed_states
        ):
            st.session_state.spread_abm_selected_state = default_selected_state

        def _sync_spread_seed_state_selector() -> None:
            seed_ids = seed_subgrid_ids_from_seed_state(
                st.session_state.spread_abm_seed_state
            )
            seed_state = seed_state_from_seed_ids(total_subgrids, seed_ids)
            st.session_state.spread_abm_seed_state = seed_state
            selected_subgrid = int(st.session_state.spread_abm_selected_subgrid)
            st.session_state.spread_abm_selected_state = (
                current_seed_layer_id
                if (
                    current_seed_layer_id
                    and seed_state.get(selected_subgrid, False)
                )
                else SEED_EDITOR_BASE_STATE
            )

        def _apply_spread_seed_editor_state() -> None:
            st.session_state.spread_abm_seed_state = set_seed_subgrid_state(
                st.session_state.spread_abm_seed_state,
                int(st.session_state.spread_abm_selected_subgrid),
                str(st.session_state.spread_abm_selected_state),
                seed_layer_id=current_seed_layer_id,
            )

        current_seed_ids = seed_subgrid_ids_from_seed_state(
            st.session_state.spread_abm_seed_state
        )
        st.divider()
        st.subheader(
            "Seed Grid",
            help=(
                "Choose the subgrids where spread begins. Each seed starts in "
                "the first hierarchy colour."
            ),
        )
        if total_subgrids > 1:
            st.slider(
                "Subgrid",
                min_value=0,
                max_value=total_subgrids - 1,
                key="spread_abm_selected_subgrid",
                on_change=_sync_spread_seed_state_selector,
                disabled=abm_design_locked,
                help=(
                    "Select which subgrid tile to seed. Seeded subgrids start in "
                    "the first crawl color when the spread begins."
                ),
            )
        else:
            st.text("Subgrid: 0")
        st.selectbox(
            "State",
            options=list(valid_seed_states),
            key="spread_abm_selected_state",
            on_change=_apply_spread_seed_editor_state,
            disabled=abm_design_locked,
            help=(
                "Set this subgrid to an active crawl color or back to the base "
                "state. Active seeds are where the spread originates."
            ),
        )
        st.caption(f"Seeds · {len(current_seed_ids)}")
        st.caption("Seed Grid Preview")
        _render_cached_abm_grid(
            grid_size=grid_size,
            subgrid_size=subgrid_size,
            colors=_spread_seed_preview_color_map(
                total_subgrids,
                current_seed_ids,
                current_seed_layer_id,
            ),
            selected_subgrids=(current_selected_subgrid,),
            spawn_position_rows=spawn_position_rows,
            spawn_layer_specs=spawn_layer_specs,
            alt_text="Spread seed grid preview",
        )

    st.divider()
    st.number_input(
        "Seed (0 = random, same seed = reproducible stochastic spread)",
        min_value=0,
        value=int(
            st.session_state.get("spread_abm_seed_value", DEFAULT_SEED)
        ),
        step=1,
        key="spread_abm_seed_value",
        disabled=abm_design_locked,
        help=(
            "Controls randomness in the spread engine. 0 uses a random seed "
            "each run. Any fixed value produces a reproducible result."
        ),
    )
    st.slider(
        "GIF FPS",
        min_value=1,
        max_value=12,
        value=int(
            st.session_state.get(
                "spread_abm_gif_fps",
                DEFAULT_SPREAD_GIF_FPS,
            )
        ),
        step=1,
        key="spread_abm_gif_fps",
        disabled=abm_design_locked,
        help=(
            "Frames per second for the animated GIF preview. Higher values "
            "play faster."
        ),
    )
    st.slider(
        "GIF DPI",
        min_value=72,
        max_value=180,
        value=int(
            st.session_state.get(
                "spread_abm_gif_dpi",
                DEFAULT_SPREAD_GIF_DPI,
            )
        ),
        step=12,
        key="spread_abm_gif_dpi",
        disabled=abm_design_locked,
        help=(
            "Resolution of the animated GIF preview. Higher values produce "
            "a sharper but larger image."
        ),
    )

    st.caption("Global spread parameters")
    module_params: dict[str, Any] = {}
    for param_spec in module_spec.parameter_schema:
        module_params[str(param_spec.key)] = _render_spread_param_widget(
            st,
            param_spec,
            widget_key_prefix=f"spread_abm_param_{module_id}",
            disabled=abm_design_locked,
        )

    transition_delays: dict[str, int] = {}
    transition_spread_probabilities: dict[str, float] = {}
    transition_thresholds: dict[str, float] = {}
    if ordered_crawl_colors:
        layers_for_controls = build_layers_for_crawl_colors(
            ordered_crawl_colors
        )
        default_delays = default_transition_delays_for_layers(
            layers_for_controls
        )
        default_probabilities = (
            default_transition_spread_probabilities_for_layers(
                layers_for_controls
            )
        )
        default_thresholds = default_transition_thresholds_for_layers(
            layers_for_controls
        )
        st.caption("Transition parameters")
        transition_kinds = transition_parameter_kinds_for_module(module_id) or (
            "delay",
            "probability",
            "threshold",
        )
        transition_names = transition_keys_for_layers(layers_for_controls)
        for index, transition_name in enumerate(transition_names):
            from_layer = layers_for_controls[index]
            to_layer = layers_for_controls[index + 1]
            delay_widget_key = (
                f"spread_abm_transition_delay_{transition_name}"
            )
            probability_widget_key = (
                f"spread_abm_transition_probability_{transition_name}"
            )
            threshold_widget_key = (
                f"spread_abm_transition_threshold_{transition_name}"
            )
            if (
                "delay" in transition_kinds
                and delay_widget_key not in st.session_state
            ):
                st.session_state[delay_widget_key] = default_delays[
                    transition_name
                ]
            if (
                "probability" in transition_kinds
                and probability_widget_key not in st.session_state
            ):
                st.session_state[probability_widget_key] = (
                    default_probabilities[transition_name]
                )
            if (
                "threshold" in transition_kinds
                and threshold_widget_key not in st.session_state
            ):
                st.session_state[threshold_widget_key] = default_thresholds[
                    transition_name
                ]
            # compact stacks the transition widgets vertically for narrow
            # preview layouts; the single column is reused for every widget.
            # The Original default keeps them side by side in indexed columns.
            transition_columns = st.columns(
                1 if compact else len(transition_kinds)
            )
            column_index = 0
            if "delay" in transition_kinds:
                delay_col = transition_columns[column_index]
                if not compact:
                    column_index += 1
                transition_delays[transition_name] = int(
                    delay_col.slider(
                        (
                            "Delay: "
                            f"{spread_layer_label(str(from_layer.layer_id))} -> "
                            f"{spread_layer_label(str(to_layer.layer_id))}"
                        ),
                        min_value=0,
                        max_value=20,
                        step=1,
                        key=delay_widget_key,
                        disabled=abm_design_locked,
                        help=(
                            "Number of ticks before this color transition can "
                            "begin. Delays stagger the progression across the grid."
                        ),
                    )
                )
            if "probability" in transition_kinds:
                probability_col = transition_columns[column_index]
                if not compact:
                    column_index += 1
                transition_spread_probabilities[transition_name] = float(
                    probability_col.slider(
                        (
                            "Spread p: "
                            f"{spread_layer_label(str(from_layer.layer_id))} -> "
                            f"{spread_layer_label(str(to_layer.layer_id))}"
                        ),
                        min_value=0.0,
                        max_value=1.0,
                        step=0.01,
                        key=probability_widget_key,
                        disabled=abm_design_locked,
                        help=(
                            "Probability per tick that an adjacent subgrid "
                            "transitions to this color. Higher values mean faster spread."
                        ),
                    )
                )
            if "threshold" in transition_kinds:
                threshold_col = transition_columns[column_index]
                if not compact:
                    column_index += 1
                transition_thresholds[transition_name] = float(
                    threshold_col.slider(
                        (
                            "Threshold: "
                            f"{spread_layer_label(str(from_layer.layer_id))} -> "
                            f"{spread_layer_label(str(to_layer.layer_id))}"
                        ),
                        min_value=0.0,
                        max_value=8.0,
                        step=0.25,
                        key=threshold_widget_key,
                        disabled=abm_design_locked,
                        help=(
                            "Minimum number of same-color neighbours required "
                            "before a subgrid can transition. Higher values slow the spread."
                        ),
                    )
                )

    next_spread_state = {
        "spread_abm_module_params": dict(module_params),
        "spread_abm_transition_delays": dict(transition_delays),
        "spread_abm_transition_probabilities": dict(
            transition_spread_probabilities
        ),
        "spread_abm_transition_thresholds": dict(transition_thresholds),
    }
    for state_key, next_value in next_spread_state.items():
        if st.session_state.get(state_key) != next_value:
            st.session_state[state_key] = next_value

    if not ordered_crawl_colors:
        render_issue(
            "warning",
            "Hierarchy colour required",
            "Add at least one hierarchy colour before running the spread.",
        )
    elif not current_seed_ids:
        render_empty_state(
            "No seed selected · the first decision point remains white until spread begins."
        )

    st.button(
        "Run spread",
        width="stretch",
        disabled=(
            abm_design_locked or not can_run_spread(ordered_crawl_colors)
        ),
        on_click=run_action or _on_run_spread_abm,
    )
    result = st.session_state.get("spread_abm_result")
    if result is not None:
        st.caption(f"Preview · {len(result.frames)} decision points")
    if st.session_state.get("spread_abm_last_error"):
        render_issue(
            "error",
            "Spread could not be generated",
            _spread_error_guidance(st.session_state.spread_abm_last_error),
        )

    st.divider()
    if result_renderer is not None:
        # Presentation-only delegation replaces the nested result fragment.
        result_renderer()
    else:
        _render_spread_result_fragment()


@st.fragment
def _render_abm_color_card_fragment(*, configuration_fragment_key: str | None = None) -> None:
    """Render Color Design locally from fresh ABM and Spawn state."""

    with st.container(border=True, key="abm_color_card"):
        st.subheader("Color Design")
        if not st.session_state.get("grid_lock", False):
            render_prerequisite("grid size", "Lock the grid size to continue.")
            return
        if not st.session_state.get("abm_spawn_design_locked", False):
            render_prerequisite(
                "Spawn Design",
                "Lock Spawn Design to continue to Color Design.",
            )
            return

        grid_size = int(st.session_state.locked_grid_size)
        subgrid_size = int(st.session_state.locked_subgrid_size)
        total_subgrids = total_subgrids_for_geometry(
            grid_size,
            subgrid_size,
        )
        abm_design_locked = bool(st.session_state.abm_design_locked)
        spawn_position_rows, spawn_layer_specs = (
            _current_spread_agent_overlay_inputs()
        )
        if _is_spread_mode(st.session_state.abm_authoring_mode):
            _render_spread_color_design(
                grid_size=grid_size,
                subgrid_size=subgrid_size,
                total_subgrids=total_subgrids,
                abm_design_locked=abm_design_locked,
                spawn_position_rows=spawn_position_rows,
                spawn_layer_specs=spawn_layer_specs,
            )
        else:
            _render_manual_color_design(
                grid_size=grid_size,
                subgrid_size=subgrid_size,
                total_subgrids=total_subgrids,
                abm_design_locked=abm_design_locked,
                spawn_position_rows=spawn_position_rows,
                spawn_layer_specs=spawn_layer_specs,
            )
        _render_abm_lock_controls(configuration_fragment_key=configuration_fragment_key)


@st.fragment
def _render_abm_spawn_card_fragment(*, configuration_fragment_key: str | None = None) -> None:
    """Render Spawn authoring locally and synchronize lock transitions globally."""

    with st.container(border=True, key="abm_spawn_card"):
        if not st.session_state.get("grid_lock", False):
            st.subheader("Spawn Design")
            render_prerequisite(
                "grid size",
                "Lock the grid size to continue to Spawn Design.",
            )
            return

        grid_size = int(st.session_state.locked_grid_size)
        subgrid_size = int(st.session_state.locked_subgrid_size)
        total_agents = len(st.session_state.get("agent_descriptors", {}) or {})
        cell_capacity = _cell_capacity_for_agent_count(
            grid_size=grid_size,
            subgrid_size=subgrid_size,
            total_agents=total_agents,
        )
        spawn_result = spawn_design.render_spawn_design_section(
            layers=list(st.session_state.get("layer_", []) or []),
            agent_descriptors=dict(
                st.session_state.get("agent_descriptors", {}) or {}
            ),
            grid_size=grid_size,
            subgrid_size=subgrid_size,
            cell_capacity=cell_capacity,
            allow_unlock=(
                not bool(st.session_state.abm_design_locked)
                and not abm_design_unlock_is_blocked(st.session_state)
            ),
            layout="stacked",
            configuration_fragment_key=configuration_fragment_key,
        )
        if spawn_result.just_locked:
            if _is_spread_mode(st.session_state.abm_authoring_mode):
                _initialize_spread_abm_state(
                    grid_size=grid_size,
                    subgrid_size=subgrid_size,
                )
            else:
                _initialize_manual_abm_state(
                    grid_size=grid_size,
                    subgrid_size=subgrid_size,
                )
            st.session_state.abm_design_locked = False
            st.session_state.locked_abm_payload = None
            _reset_abm_downstream_configuration_state()
            request_configuration_refresh(configuration_fragment_key)
        if spawn_result.just_unlocked:
            _reset_manual_abm_state()
            _reset_spread_abm_state()
            st.session_state.abm_design_locked = False
            st.session_state.locked_abm_payload = None
            _reset_abm_downstream_configuration_state()
            request_configuration_refresh(configuration_fragment_key)


def _render_abm_parameters_card(
    *,
    configuration_fragment_key: str | None = None,
    validate_geometry: bool = False,
) -> None:
    """Render Parameters inside the owning ABM workspace fragment.

    ``validate_geometry`` forwards to the grid lock controls; the default
    preserves the Original behavior exactly.
    """

    st.subheader("Parameters")
    mode_options = _manual_abm_mode_options()
    mode_label_to_value = {label: value for label, value in mode_options}
    mode_value_to_label = {value: label for label, value in mode_options}
    current_abm_mode = str(
        st.session_state.get("abm_authoring_mode", MANUAL_ABM_MODE)
    )
    if current_abm_mode not in mode_value_to_label:
        current_abm_mode = MANUAL_ABM_MODE
        st.session_state.abm_authoring_mode = current_abm_mode

    # Newly revealed widgets in a named fragment must also carry the current
    # value as their initial default so the browser's first paint matches state.
    grid_selection = st.session_state.get("grid_subgrid_size", GRID_SUBGRID_PAIRS[0])
    grid_index = GRID_SUBGRID_PAIRS.index(grid_selection) if grid_selection in GRID_SUBGRID_PAIRS else 0
    grid_subgrid_size = st.selectbox(
        "Select grid and subgrid size",
        options=GRID_SUBGRID_PAIRS,
        index=0 if validate_geometry and "grid_subgrid_size" in st.session_state else grid_index,
        format_func=lambda pair: f"{pair[0]} x {pair[1]}",
        disabled=st.session_state.grid_lock,
        key="grid_subgrid_size",
        help=(
            "The grid is the spatial domain of the ABM. Subgrid size "
            "determines how many tiles it is divided into. Example: 12x12 "
            "grid with 3x3 subgrids = 16 tiles."
        ),
    )
    selected_mode_label = st.selectbox(
        "Authoring mode",
        options=[label for label, _ in mode_options],
        index=(0 if validate_geometry and "abm_authoring_mode_label" in st.session_state
               else [value for _, value in mode_options].index(current_abm_mode)),
        disabled=st.session_state.abm_design_locked,
        key="abm_authoring_mode_label",
        on_change=route_configuration_event if configuration_fragment_key else None,
        args=(configuration_fragment_key,) if configuration_fragment_key else None,
        help=(
            "Manual design lets you hand-paint each decision point. Spread "
            "modules generate decision points algorithmically using spatial "
            "contagion dynamics."
        ),
    )
    simulation_type = st.selectbox(
        "Simulation type",
        options=["Bushfires", "Flooding", "Crime"],
        disabled=st.session_state.grid_lock,
        key="simulation_type",
        help=(
            "Scenario label saved with the simulation design for research context."
        ),
    )
    selected_mode_value = mode_label_to_value[selected_mode_label]
    if selected_mode_value != current_abm_mode:
        active_grid_size = (
            int(st.session_state.locked_grid_size)
            if (
                st.session_state.grid_lock
                and st.session_state.locked_grid_size is not None
            )
            else int(grid_subgrid_size[0])
        )
        active_subgrid_size = (
            int(st.session_state.locked_subgrid_size)
            if (
                st.session_state.grid_lock
                and st.session_state.locked_subgrid_size is not None
            )
            else int(grid_subgrid_size[1])
        )
        _switch_abm_authoring_mode(
            selected_mode_value,
            grid_size=active_grid_size,
            subgrid_size=active_subgrid_size,
        )
        request_configuration_refresh(configuration_fragment_key)

    _render_grid_lock_controls(
        grid_subgrid_size, simulation_type,
        configuration_fragment_key=configuration_fragment_key,
        validate_geometry=validate_geometry,
    )


@st.fragment
def render_abm_design_section(*, configuration_fragment_key: str | None = None) -> None:
    """Render the isolated ABM workspace with nested fresh-state card fragments."""

    with st.container(key="abm_workspace"):
        st.divider()
        st.header("ABM Design")
        parameters_col, spawn_col, color_col = st.columns(
            [0.8, 1.15, 1.45],
            gap="large",
        )
        with parameters_col:
            with st.container(border=True, key="abm_parameters_card"):
                _render_abm_parameters_card(configuration_fragment_key=configuration_fragment_key)
        with spawn_col:
            _render_abm_spawn_card_fragment(configuration_fragment_key=configuration_fragment_key)
        with color_col:
            _render_abm_color_card_fragment(configuration_fragment_key=configuration_fragment_key)
