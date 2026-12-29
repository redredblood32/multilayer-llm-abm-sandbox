from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

from simulation_engine.spread_modules.base_module import (
    SUPPORTED_RENDER_COLORS,
    LayerSpec,
    SpreadFrame,
    SpreadGridSpec,
    SpreadRunRequest,
    SpreadRunResult,
)
from simulation_engine.spread_modules.render_result import (
    RenderedSpreadGif,
    SpreadFigureDecorator,
    build_spread_result_gif,
)
from simulation_engine.spread_modules.spread_registry import (
    DEFAULT_SPREAD_MODULE_ID,
    default_params_for_module,
    request_builder_for_module,
    run_spread_module,
)


BASE_LAYER_COLOR = "white"
CRAWL_COLOR_OPTIONS = tuple(
    color for color in ("yellow", "orange", "red", "blue")
    if color in SUPPORTED_RENDER_COLORS and color != BASE_LAYER_COLOR
)
DEFAULT_CRAWL_COLORS = ("yellow", "red", "blue")
DEFAULT_SEED = 9
DEFAULT_SEED_SUBGRID_ID = 4
SEED_EDITOR_BASE_STATE = "base"


def _layer_label(color: str) -> str:
    return str(color).replace("_", " ").title()


def normalize_crawl_colors(crawl_colors: list[str] | tuple[str, ...] | set[str]) -> list[str]:
    normalized: list[str] = []
    for color in crawl_colors:
        normalized_color = str(color).strip().lower()
        if normalized_color == BASE_LAYER_COLOR or normalized_color not in CRAWL_COLOR_OPTIONS:
            continue
        if normalized_color not in normalized:
            normalized.append(normalized_color)
    return normalized


def sync_crawl_color_membership(
    current_order: list[str] | tuple[str, ...],
    widget_selection: list[str] | tuple[str, ...],
) -> list[str]:
    normalized_previous = normalize_crawl_colors(current_order)
    normalized_selection = normalize_crawl_colors(widget_selection)
    ordered = [color for color in normalized_previous if color in normalized_selection]
    ordered.extend(color for color in normalized_selection if color not in ordered)
    return ordered


def move_crawl_color_in_hierarchy(
    crawl_colors: list[str] | tuple[str, ...],
    selected_color: str,
    *,
    direction: str,
) -> list[str]:
    normalized_colors = normalize_crawl_colors(crawl_colors)
    normalized_selected_color = str(selected_color).strip().lower()
    if normalized_selected_color not in normalized_colors:
        return normalized_colors

    if direction == "up":
        step = -1
    elif direction == "down":
        step = 1
    else:
        raise ValueError("direction must be 'up' or 'down'")

    current_index = normalized_colors.index(normalized_selected_color)
    target_index = current_index + step
    if target_index < 0 or target_index >= len(normalized_colors):
        return normalized_colors

    updated_colors = list(normalized_colors)
    updated_colors[current_index], updated_colors[target_index] = (
        updated_colors[target_index],
        updated_colors[current_index],
    )
    return updated_colors


def hierarchy_preview_text(crawl_colors: list[str] | tuple[str, ...]) -> str:
    normalized_colors = normalize_crawl_colors(crawl_colors)
    return " -> ".join(normalized_colors) if normalized_colors else "No crawl colors selected"


def crawl_colors_from_layers(layers: list[LayerSpec]) -> list[str]:
    return normalize_crawl_colors([str(layer.render_color) for layer in layers])


def displayed_hierarchy_text(
    *,
    result: SpreadRunResult | None,
    current_crawl_colors: list[str] | tuple[str, ...],
) -> str:
    if result is not None:
        return hierarchy_preview_text(crawl_colors_from_layers(result.layers))
    return hierarchy_preview_text(current_crawl_colors)


def build_layers_for_crawl_colors(crawl_colors: list[str] | tuple[str, ...]) -> list[LayerSpec]:
    normalized_colors = normalize_crawl_colors(crawl_colors)
    if not normalized_colors:
        raise ValueError("At least one crawl color must be selected")
    return [
        LayerSpec(layer_id=BASE_LAYER_COLOR, label=_layer_label(BASE_LAYER_COLOR), render_color=BASE_LAYER_COLOR),
        *[
            LayerSpec(layer_id=color, label=_layer_label(color), render_color=color)
            for color in normalized_colors
        ],
    ]


def build_preview_layers(crawl_colors: list[str] | tuple[str, ...]) -> list[LayerSpec]:
    normalized_colors = normalize_crawl_colors(crawl_colors)
    if not normalized_colors:
        return [LayerSpec(layer_id=BASE_LAYER_COLOR, label=_layer_label(BASE_LAYER_COLOR), render_color=BASE_LAYER_COLOR)]
    return build_layers_for_crawl_colors(normalized_colors)


def transition_key(from_layer_id: str, to_layer_id: str) -> str:
    return f"{str(from_layer_id)}_to_{str(to_layer_id)}"


def transition_keys_for_layers(layers: list[LayerSpec]) -> list[str]:
    return [
        transition_key(layers[index].layer_id, layers[index + 1].layer_id)
        for index in range(len(layers) - 1)
    ]


def default_transition_delay(transition_index: int) -> int:
    return 1


def default_transition_threshold(transition_index: int) -> float:
    return 1.0 if transition_index == 0 else 0.0


def default_transition_spread_probability(transition_index: int) -> float:
    return 0.70


def default_transition_delays_for_layers(layers: list[LayerSpec]) -> dict[str, int]:
    return {
        transition_key(layers[index].layer_id, layers[index + 1].layer_id): default_transition_delay(index)
        for index in range(len(layers) - 1)
    }


def default_transition_thresholds_for_layers(layers: list[LayerSpec]) -> dict[str, float]:
    return {
        transition_key(layers[index].layer_id, layers[index + 1].layer_id): default_transition_threshold(index)
        for index in range(len(layers) - 1)
    }


def default_transition_spread_probabilities_for_layers(layers: list[LayerSpec]) -> dict[str, float]:
    return {
        transition_key(layers[index].layer_id, layers[index + 1].layer_id): default_transition_spread_probability(index)
        for index in range(len(layers) - 1)
    }


def seed_editor_state_options(crawl_colors: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    normalized_colors = normalize_crawl_colors(crawl_colors)
    if not normalized_colors:
        return (SEED_EDITOR_BASE_STATE,)
    return (SEED_EDITOR_BASE_STATE, normalized_colors[0])


def total_subgrids_for_geometry(grid_size: int, subgrid_size: int) -> int:
    normalized_grid_size = int(grid_size)
    normalized_subgrid_size = int(subgrid_size)
    if normalized_grid_size <= 0 or normalized_subgrid_size <= 0:
        raise ValueError("grid_size and subgrid_size must be positive integers")
    if normalized_grid_size % normalized_subgrid_size != 0:
        raise ValueError("grid_size must be divisible by subgrid_size")
    return (normalized_grid_size // normalized_subgrid_size) ** 2


def default_initial_seed_subgrid_ids(total_subgrids: int) -> list[int]:
    normalized_total = max(0, int(total_subgrids))
    if normalized_total == 0:
        return []
    return [min(DEFAULT_SEED_SUBGRID_ID, normalized_total - 1)]


def seed_state_from_seed_ids(
    total_subgrids: int,
    seed_subgrid_ids: list[int] | tuple[int, ...] | set[int],
) -> dict[int, bool]:
    normalized_total = int(total_subgrids)
    normalized_seed_ids = {int(subgrid_id) for subgrid_id in seed_subgrid_ids}
    return {
        subgrid_id: subgrid_id in normalized_seed_ids
        for subgrid_id in range(normalized_total)
    }


def set_seed_subgrid_state(
    seed_state: dict[int, bool],
    subgrid_id: int,
    state: str,
    *,
    seed_layer_id: str | None,
) -> dict[int, bool]:
    normalized_state = str(state).strip().lower()
    valid_states = {SEED_EDITOR_BASE_STATE}
    if seed_layer_id:
        valid_states.add(str(seed_layer_id).strip().lower())
    if normalized_state not in valid_states:
        raise ValueError(f"Unsupported seed editor state '{state}'. Supported states: {sorted(valid_states)}")
    updated_state = {int(key): bool(value) for key, value in dict(seed_state).items()}
    updated_state[int(subgrid_id)] = seed_layer_id is not None and normalized_state == str(seed_layer_id).lower()
    return updated_state


def seed_subgrid_ids_from_seed_state(seed_state: dict[int, bool]) -> list[int]:
    return sorted(
        int(subgrid_id)
        for subgrid_id, is_seeded in dict(seed_state).items()
        if bool(is_seeded)
    )


def seed_state_to_preview_frame(
    seed_state: dict[int, bool],
    *,
    grid_size: int,
    subgrid_size: int,
    crawl_colors: list[str] | tuple[str, ...],
) -> tuple[SpreadFrame, SpreadGridSpec]:
    total_subgrids = total_subgrids_for_geometry(grid_size, subgrid_size)
    normalized_seed_state = seed_state_from_seed_ids(
        total_subgrids,
        seed_subgrid_ids_from_seed_state(seed_state),
    )
    layers = build_preview_layers(crawl_colors)
    base_layer_id = str(layers[0].layer_id)
    seed_layer_id = str(layers[1].layer_id) if len(layers) > 1 else base_layer_id
    seed_layer_color = str(layers[1].render_color) if len(layers) > 1 else BASE_LAYER_COLOR
    seeded_subgrid_ids = seed_subgrid_ids_from_seed_state(normalized_seed_state)
    subgrid_states = {
        subgrid_id: (seed_layer_id if len(layers) > 1 and normalized_seed_state[subgrid_id] else base_layer_id)
        for subgrid_id in range(total_subgrids)
    }
    subgrid_colors = {
        subgrid_id: (seed_layer_color if len(layers) > 1 and normalized_seed_state[subgrid_id] else BASE_LAYER_COLOR)
        for subgrid_id in range(total_subgrids)
    }
    layer_counts = {str(layer.layer_id): 0 for layer in layers}
    layer_counts[base_layer_id] = total_subgrids - len(seeded_subgrid_ids)
    if len(layers) > 1:
        layer_counts[seed_layer_id] = len(seeded_subgrid_ids)
    grid_spec = SpreadGridSpec(
        grid_size=int(grid_size),
        subgrid_size=int(subgrid_size),
        subgrids_per_side=int(grid_size) // int(subgrid_size),
        total_subgrids=total_subgrids,
    )
    frame = SpreadFrame(
        step_index=0,
        subgrid_states=subgrid_states,
        subgrid_colors=subgrid_colors,
        changed_subgrid_ids=[],
        layer_counts=layer_counts,
    )
    return frame, grid_spec


def normalize_seed_value(seed_value: int | None) -> int | None:
    if seed_value is None:
        return None
    normalized_seed = int(seed_value)
    return normalized_seed if normalized_seed > 0 else None


def can_run_spread(crawl_colors: list[str] | tuple[str, ...]) -> bool:
    return bool(normalize_crawl_colors(crawl_colors))


def _signature_scalar(value: Any) -> bool | int | float | str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    return str(value)


def build_run_input_signature(
    *,
    grid_size: int,
    subgrid_size: int,
    seed: int | None,
    crawl_colors: list[str] | tuple[str, ...],
    initial_seed_subgrid_ids: list[int] | tuple[int, ...] | set[int],
    module_params: dict[str, Any] | None = None,
    transition_delays: dict[str, int] | None = None,
    transition_spread_probabilities: dict[str, float] | None = None,
    transition_thresholds: dict[str, float] | None = None,
    gif_fps: int | None = None,
    gif_dpi: int | None = None,
) -> tuple[Any, ...]:
    return (
        int(grid_size),
        int(subgrid_size),
        normalize_seed_value(seed),
        tuple(normalize_crawl_colors(crawl_colors)),
        tuple(sorted({int(subgrid_id) for subgrid_id in initial_seed_subgrid_ids})),
        tuple(
            sorted(
                (str(key), _signature_scalar(value))
                for key, value in dict(module_params or {}).items()
            )
        ),
        tuple(
            sorted(
                (str(key), int(value))
                for key, value in dict(transition_delays or {}).items()
            )
        ),
        tuple(
            sorted(
                (str(key), float(value))
                for key, value in dict(transition_spread_probabilities or {}).items()
            )
        ),
        tuple(
            sorted(
                (str(key), float(value))
                for key, value in dict(transition_thresholds or {}).items()
            )
        ),
        int(gif_fps) if gif_fps is not None else None,
        int(gif_dpi) if gif_dpi is not None else None,
    )


def invalidate_stale_run_artifacts(
    session_state: MutableMapping[str, Any],
    *,
    current_signature: tuple[Any, ...],
    result_key: str = "spread_demo_result",
    rendered_gif_key: str = "spread_demo_rendered_gif",
    error_key: str = "spread_demo_last_error",
    signature_key: str = "spread_demo_active_signature",
) -> bool:
    active_signature = session_state.get(signature_key)
    if active_signature is None or active_signature == current_signature:
        return False

    session_state.pop(result_key, None)
    session_state.pop(rendered_gif_key, None)
    session_state.pop(error_key, None)
    session_state.pop(signature_key, None)
    return True


def build_demo_request(
    *,
    module_id: str = DEFAULT_SPREAD_MODULE_ID,
    grid_size: int,
    subgrid_size: int,
    seed: int | None,
    crawl_colors: list[str] | tuple[str, ...],
    initial_seed_subgrid_ids: list[int],
    module_params: dict[str, Any] | None = None,
    transition_delays: dict[str, int] | None = None,
    transition_spread_probabilities: dict[str, float] | None = None,
    transition_thresholds: dict[str, float] | None = None,
) -> SpreadRunRequest:
    normalized_crawl_colors = normalize_crawl_colors(crawl_colors)
    layers = build_layers_for_crawl_colors(normalized_crawl_colors)
    static_params = dict(default_params_for_module(module_id))
    static_params.update(dict(module_params or {}))
    normalized_transition_delays = default_transition_delays_for_layers(layers)
    normalized_transition_spread_probabilities = default_transition_spread_probabilities_for_layers(layers)
    normalized_transition_thresholds = default_transition_thresholds_for_layers(layers)
    normalized_transition_delays.update(
        {
            str(key): int(value)
            for key, value in dict(transition_delays or {}).items()
        }
    )
    normalized_transition_spread_probabilities.update(
        {
            str(key): float(value)
            for key, value in dict(transition_spread_probabilities or {}).items()
        }
    )
    normalized_transition_thresholds.update(
        {
            str(key): float(value)
            for key, value in dict(transition_thresholds or {}).items()
        }
    )
    base_request_kwargs: dict[str, Any] = {
        "grid_size": int(grid_size),
        "subgrid_size": int(subgrid_size),
        "seed": normalize_seed_value(seed),
        "layers": layers,
        "initial_seed_subgrid_ids": sorted({int(subgrid_id) for subgrid_id in initial_seed_subgrid_ids}),
        "layer_delays": normalized_transition_delays,
        "layer_spread_probabilities": normalized_transition_spread_probabilities,
        "activation_thresholds": normalized_transition_thresholds,
        "steps": int(static_params["steps"]),
        "bias_direction": str(static_params.get("bias_direction", "none")),
        "bias_strength": float(static_params.get("bias_strength", 0.0)),
    }
    request_builder = request_builder_for_module(module_id)
    if request_builder is not None:
        return request_builder(dict(base_request_kwargs), static_params)
    return SpreadRunRequest(**base_request_kwargs)


def run_spread_demo(
    request: SpreadRunRequest,
    *,
    module_id: str = DEFAULT_SPREAD_MODULE_ID,
    fps: int,
    dpi: int,
    figure_decorator: SpreadFigureDecorator | None = None,
) -> tuple[SpreadRunResult, RenderedSpreadGif]:
    result = run_spread_module(module_id, request)
    rendered_gif = build_spread_result_gif(
        result,
        fps=int(fps),
        dpi=int(dpi),
        figure_decorator=figure_decorator,
    )
    return result, rendered_gif


def run_spread_demo_with_optional_gif(
    request: SpreadRunRequest,
    *,
    module_id: str = DEFAULT_SPREAD_MODULE_ID,
    fps: int,
    dpi: int,
    figure_decorator: SpreadFigureDecorator | None = None,
) -> tuple[SpreadRunResult, RenderedSpreadGif | None, str | None]:
    result = run_spread_module(module_id, request)
    try:
        rendered_gif = build_spread_result_gif(
            result,
            fps=int(fps),
            dpi=int(dpi),
            figure_decorator=figure_decorator,
        )
    except Exception as exc:
        return result, None, str(exc)
    return result, rendered_gif, None


def spread_result_to_dp_color_maps(result: SpreadRunResult) -> dict[int, dict[int, str]]:
    return {
        frame_index + 1: {
            int(subgrid_id): str(color_name)
            for subgrid_id, color_name in dict(frame.subgrid_colors).items()
        }
        for frame_index, frame in enumerate(result.frames)
    }


def build_spread_config_payload(
    *,
    module_id: str,
    crawl_colors: list[str] | tuple[str, ...],
    initial_seed_subgrid_ids: list[int] | tuple[int, ...] | set[int],
    module_params: dict[str, Any] | None = None,
    transition_delays: dict[str, int] | None = None,
    transition_spread_probabilities: dict[str, float] | None = None,
    transition_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    return {
        "module_id": str(module_id),
        "crawl_colors": list(normalize_crawl_colors(crawl_colors)),
        "initial_seed_subgrid_ids": sorted({int(subgrid_id) for subgrid_id in initial_seed_subgrid_ids}),
        "module_params": {
            str(key): value
            for key, value in dict(module_params or {}).items()
        },
        "transition_delays": {
            str(key): int(value)
            for key, value in dict(transition_delays or {}).items()
        },
        "transition_spread_probabilities": {
            str(key): float(value)
            for key, value in dict(transition_spread_probabilities or {}).items()
        },
        "transition_thresholds": {
            str(key): float(value)
            for key, value in dict(transition_thresholds or {}).items()
        },
    }
