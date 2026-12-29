from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from simulation_engine.spread_modules.base_module import (
    SUPPORTED_BIAS_DIRECTIONS,
    SUPPORTED_RENDER_COLORS,
    LayerSpec,
    SpreadFrame,
    SpreadGridSpec,
    SpreadRunRequest,
    SpreadRunResult,
    SpreadRunSummary,
)


BASE_LAYER_COLOR = "white"


@dataclass(frozen=True)
class _TransitionSpec:
    index: int
    from_layer_id: str
    to_layer_id: str
    key: str


@dataclass(frozen=True)
class _ValidatedRequest:
    request: SpreadRunRequest
    grid_spec: SpreadGridSpec
    layers: list[LayerSpec]
    layer_lookup: dict[str, LayerSpec]
    ordered_layer_ids: tuple[str, ...]
    layer_rank: dict[str, int]
    initial_seed_subgrid_ids: tuple[int, ...]
    transitions: tuple[_TransitionSpec, ...]
    layer_delays: dict[str, int]
    layer_spread_probabilities: dict[str, float]
    activation_thresholds: dict[str, float]


def _transition_key(from_layer_id: str, to_layer_id: str) -> str:
    return f"{str(from_layer_id)}_to_{str(to_layer_id)}"


def _build_transitions(layers: list[LayerSpec]) -> tuple[_TransitionSpec, ...]:
    transitions: list[_TransitionSpec] = []
    for index in range(len(layers) - 1):
        from_layer_id = str(layers[index].layer_id)
        to_layer_id = str(layers[index + 1].layer_id)
        transitions.append(
            _TransitionSpec(
                index=index,
                from_layer_id=from_layer_id,
                to_layer_id=to_layer_id,
                key=_transition_key(from_layer_id, to_layer_id),
            )
        )
    return tuple(transitions)


def _validate_request(request: SpreadRunRequest) -> _ValidatedRequest:
    if int(request.grid_size) <= 0:
        raise ValueError("grid_size must be a positive integer")
    if int(request.subgrid_size) <= 0:
        raise ValueError("subgrid_size must be a positive integer")
    if int(request.grid_size) % int(request.subgrid_size) != 0:
        raise ValueError("grid_size must be divisible by subgrid_size")
    if int(request.steps) <= 0:
        raise ValueError("steps must be a positive integer")

    layer_specs = list(request.layers)
    if len(layer_specs) < 2:
        raise ValueError("layers must include the fixed white base plus at least one crawl layer")

    render_colors = [str(layer.render_color) for layer in layer_specs]
    unsupported_colors = sorted({color for color in render_colors if color not in SUPPORTED_RENDER_COLORS})
    if unsupported_colors:
        raise ValueError(
            "Unsupported render colors for spread module: "
            f"{unsupported_colors}. Supported colors: {sorted(SUPPORTED_RENDER_COLORS)}"
        )
    if render_colors[0] != BASE_LAYER_COLOR:
        raise ValueError("The first layer must be the fixed white base layer")
    if render_colors.count(BASE_LAYER_COLOR) != 1:
        raise ValueError("white may only appear once and must be the first layer")
    crawl_colors = render_colors[1:]
    if not crawl_colors:
        raise ValueError("At least one crawl layer must be selected")
    if len(crawl_colors) != len(set(crawl_colors)):
        raise ValueError("crawl colors must be unique")

    layer_ids = [str(layer.layer_id) for layer in layer_specs]
    if len(layer_ids) != len(set(layer_ids)):
        raise ValueError("layer_ids must be unique")

    normalized_bias_direction = str(request.bias_direction)
    if normalized_bias_direction not in SUPPORTED_BIAS_DIRECTIONS:
        raise ValueError(
            "bias_direction must be one of "
            f"{list(SUPPORTED_BIAS_DIRECTIONS)}"
        )

    transitions = _build_transitions(layer_specs)
    expected_transition_keys = {transition.key for transition in transitions}
    layer_delays = {str(key): int(value) for key, value in dict(request.layer_delays).items()}
    layer_spread_probabilities = {
        str(key): float(value)
        for key, value in dict(request.layer_spread_probabilities).items()
    }
    activation_thresholds = {
        str(key): float(value)
        for key, value in dict(request.activation_thresholds).items()
    }

    missing_delay_keys = sorted(expected_transition_keys - set(layer_delays))
    missing_probability_keys = sorted(expected_transition_keys - set(layer_spread_probabilities))
    missing_threshold_keys = sorted(expected_transition_keys - set(activation_thresholds))
    unknown_delay_keys = sorted(set(layer_delays) - expected_transition_keys)
    unknown_probability_keys = sorted(set(layer_spread_probabilities) - expected_transition_keys)
    unknown_threshold_keys = sorted(set(activation_thresholds) - expected_transition_keys)
    if missing_delay_keys:
        raise ValueError(f"layer_delays missing required keys: {missing_delay_keys}")
    if missing_probability_keys:
        raise ValueError(f"layer_spread_probabilities missing required keys: {missing_probability_keys}")
    if missing_threshold_keys:
        raise ValueError(f"activation_thresholds missing required keys: {missing_threshold_keys}")
    if unknown_delay_keys:
        raise ValueError(f"layer_delays include unknown keys: {unknown_delay_keys}")
    if unknown_probability_keys:
        raise ValueError(f"layer_spread_probabilities include unknown keys: {unknown_probability_keys}")
    if unknown_threshold_keys:
        raise ValueError(f"activation_thresholds include unknown keys: {unknown_threshold_keys}")

    invalid_delay_keys = sorted(key for key, value in layer_delays.items() if value < 0)
    invalid_probability_keys = sorted(
        key for key, value in layer_spread_probabilities.items()
        if value < 0.0 or value > 1.0
    )
    invalid_threshold_keys = sorted(key for key, value in activation_thresholds.items() if value < 0.0)
    if invalid_delay_keys:
        raise ValueError(f"layer_delays must be non-negative: {invalid_delay_keys}")
    if invalid_probability_keys:
        raise ValueError(
            "layer_spread_probabilities must be between 0.0 and 1.0: "
            f"{invalid_probability_keys}"
        )
    if invalid_threshold_keys:
        raise ValueError(f"activation_thresholds must be non-negative: {invalid_threshold_keys}")

    total_subgrids = (int(request.grid_size) // int(request.subgrid_size)) ** 2
    initial_seed_subgrid_ids = tuple(
        sorted({int(subgrid_id) for subgrid_id in request.initial_seed_subgrid_ids})
    )
    invalid_seed_ids = sorted(
        subgrid_id
        for subgrid_id in initial_seed_subgrid_ids
        if subgrid_id < 0 or subgrid_id >= total_subgrids
    )
    if invalid_seed_ids:
        raise ValueError(f"initial_seed_subgrid_ids outside grid bounds: {invalid_seed_ids}")

    grid_spec = SpreadGridSpec(
        grid_size=int(request.grid_size),
        subgrid_size=int(request.subgrid_size),
        subgrids_per_side=int(request.grid_size) // int(request.subgrid_size),
        total_subgrids=total_subgrids,
    )
    return _ValidatedRequest(
        request=request,
        grid_spec=grid_spec,
        layers=layer_specs,
        layer_lookup={str(layer.layer_id): layer for layer in layer_specs},
        ordered_layer_ids=tuple(layer_ids),
        layer_rank={layer_id: index for index, layer_id in enumerate(layer_ids)},
        initial_seed_subgrid_ids=initial_seed_subgrid_ids,
        transitions=transitions,
        layer_delays=layer_delays,
        layer_spread_probabilities=layer_spread_probabilities,
        activation_thresholds=activation_thresholds,
    )


def _subgrid_id_to_coord(subgrid_id: int, subgrids_per_side: int) -> tuple[int, int]:
    return divmod(int(subgrid_id), int(subgrids_per_side))


def _neighbor_ids(subgrid_id: int, subgrids_per_side: int) -> tuple[int, ...]:
    row_idx, col_idx = _subgrid_id_to_coord(subgrid_id, subgrids_per_side)
    neighbors: list[int] = []
    for row_delta in (-1, 0, 1):
        for col_delta in (-1, 0, 1):
            if row_delta == 0 and col_delta == 0:
                continue
            next_row = row_idx + row_delta
            next_col = col_idx + col_delta
            if 0 <= next_row < subgrids_per_side and 0 <= next_col < subgrids_per_side:
                neighbors.append(next_row * subgrids_per_side + next_col)
    return tuple(neighbors)


def _is_favored_target_from_neighbor(
    target_subgrid_id: int,
    neighbor_subgrid_id: int,
    *,
    subgrids_per_side: int,
    bias_direction: str,
) -> bool:
    if bias_direction == "none":
        return False

    target_row, target_col = _subgrid_id_to_coord(target_subgrid_id, subgrids_per_side)
    neighbor_row, neighbor_col = _subgrid_id_to_coord(neighbor_subgrid_id, subgrids_per_side)
    if bias_direction == "E":
        return target_col > neighbor_col
    if bias_direction == "W":
        return target_col < neighbor_col
    if bias_direction == "N":
        return target_row < neighbor_row
    if bias_direction == "S":
        return target_row > neighbor_row
    return False


def _weighted_support(
    target_subgrid_id: int,
    *,
    neighbor_ids: tuple[int, ...],
    states: dict[int, str],
    minimum_support_layer_rank: int,
    layer_rank: dict[str, int],
    subgrids_per_side: int,
    bias_direction: str,
    bias_strength: float,
) -> float:
    support = 0.0
    for neighbor_id in neighbor_ids:
        if layer_rank[states[neighbor_id]] < minimum_support_layer_rank:
            continue
        support += 1.0
        if bias_strength > 0.0 and _is_favored_target_from_neighbor(
            target_subgrid_id,
            neighbor_id,
            subgrids_per_side=subgrids_per_side,
            bias_direction=bias_direction,
        ):
            support += bias_strength
    return support


def _count_layers(states: dict[int, str], layers: list[LayerSpec]) -> dict[str, int]:
    counts = {str(layer.layer_id): 0 for layer in layers}
    for layer_id in states.values():
        counts[str(layer_id)] = counts.get(str(layer_id), 0) + 1
    return counts


def _build_frame(
    *,
    step_index: int,
    states: dict[int, str],
    layers: list[LayerSpec],
    layer_lookup: dict[str, LayerSpec],
    changed_subgrid_ids: list[int],
) -> SpreadFrame:
    return SpreadFrame(
        step_index=int(step_index),
        subgrid_states={int(subgrid_id): str(layer_id) for subgrid_id, layer_id in states.items()},
        subgrid_colors={
            int(subgrid_id): str(layer_lookup[str(layer_id)].render_color)
            for subgrid_id, layer_id in states.items()
        },
        changed_subgrid_ids=sorted(int(subgrid_id) for subgrid_id in changed_subgrid_ids),
        layer_counts=_count_layers(states, layers),
    )


def _run_spread_module(request: SpreadRunRequest) -> SpreadRunResult:
    validated = _validate_request(request)
    rng = random.Random(validated.request.seed)
    neighbor_map = {
        subgrid_id: _neighbor_ids(subgrid_id, validated.grid_spec.subgrids_per_side)
        for subgrid_id in range(validated.grid_spec.total_subgrids)
    }

    base_layer_id = validated.ordered_layer_ids[0]
    seed_layer_id = validated.ordered_layer_ids[1]
    highest_layer_id = validated.ordered_layer_ids[-1]
    final_layer_rank = len(validated.ordered_layer_ids) - 1

    states = {
        subgrid_id: base_layer_id
        for subgrid_id in range(validated.grid_spec.total_subgrids)
    }
    for subgrid_id in validated.initial_seed_subgrid_ids:
        states[subgrid_id] = seed_layer_id

    activation_ages = {
        transition.key: {}
        for transition in validated.transitions
    }
    frames = [
        _build_frame(
            step_index=0,
            states=states,
            layers=validated.layers,
            layer_lookup=validated.layer_lookup,
            changed_subgrid_ids=[],
        )
    ]
    ever_changed_subgrid_ids: set[int] = set()
    total_changed_subgrid_events = 0
    last_changed_step_index: int | None = None

    for step_index in range(1, int(validated.request.steps) + 1):
        current_states = dict(states)
        current_activation_ages = {
            transition_key: dict(age_map)
            for transition_key, age_map in activation_ages.items()
        }
        next_states = dict(current_states)
        next_activation_ages = {
            transition.key: {}
            for transition in validated.transitions
        }
        changed_subgrid_ids: list[int] = []
        any_activation_valid = False

        for subgrid_id in range(validated.grid_spec.total_subgrids):
            current_layer_id = current_states[subgrid_id]
            current_layer_rank = validated.layer_rank[current_layer_id]
            if current_layer_rank >= final_layer_rank:
                continue

            transition = validated.transitions[current_layer_rank]
            next_layer_rank = current_layer_rank + 1
            support = _weighted_support(
                subgrid_id,
                neighbor_ids=neighbor_map[subgrid_id],
                states=current_states,
                minimum_support_layer_rank=next_layer_rank,
                layer_rank=validated.layer_rank,
                subgrids_per_side=validated.grid_spec.subgrids_per_side,
                bias_direction=str(validated.request.bias_direction),
                bias_strength=float(validated.request.bias_strength),
            )
            activation_valid = support >= validated.activation_thresholds[transition.key]
            if activation_valid:
                any_activation_valid = True

            current_age = int(current_activation_ages[transition.key].get(subgrid_id, 0))
            if activation_valid and current_age >= validated.layer_delays[transition.key]:
                if rng.random() < validated.layer_spread_probabilities[transition.key]:
                    next_states[subgrid_id] = validated.ordered_layer_ids[next_layer_rank]
                else:
                    next_activation_ages[transition.key][subgrid_id] = current_age + 1
            elif activation_valid:
                next_activation_ages[transition.key][subgrid_id] = current_age + 1

            if next_states[subgrid_id] != current_layer_id:
                changed_subgrid_ids.append(subgrid_id)

        states = next_states
        activation_ages = next_activation_ages
        frames.append(
            _build_frame(
                step_index=step_index,
                states=states,
                layers=validated.layers,
                layer_lookup=validated.layer_lookup,
                changed_subgrid_ids=changed_subgrid_ids,
            )
        )
        if changed_subgrid_ids:
            total_changed_subgrid_events += len(changed_subgrid_ids)
            ever_changed_subgrid_ids.update(changed_subgrid_ids)
            last_changed_step_index = step_index

        if not changed_subgrid_ids and not any_activation_valid:
            break

    final_highest_layer_subgrid_ids = tuple(
        sorted(
            subgrid_id
            for subgrid_id, layer_id in states.items()
            if layer_id == highest_layer_id
        )
    )
    summary = SpreadRunSummary(
        total_steps=len(frames) - 1,
        total_frames=len(frames),
        total_changed_subgrid_events=total_changed_subgrid_events,
        ever_changed_subgrid_ids=tuple(sorted(ever_changed_subgrid_ids)),
        seeded_subgrid_ids=validated.initial_seed_subgrid_ids,
        final_highest_layer_subgrid_ids=final_highest_layer_subgrid_ids,
        final_layer_counts=dict(frames[-1].layer_counts),
        last_changed_step_index=last_changed_step_index,
    )
    return SpreadRunResult(
        module_id="spread_module",
        grid_spec=validated.grid_spec,
        layers=list(validated.layers),
        frames=frames,
        summary=summary,
    )


def get_module_definition() -> dict[str, Any]:
    return {
        "module_id": "spread_module",
        "display_name": "Spread Module",
        "glyph": "~",
        "description": (
            "Forward-only subgrid layering where user-selected crawl colors advance in order "
            "after deterministic activation and delay gates, with probabilistic overtaking."
        ),
        "parameter_schema": [
            {
                "key": "steps",
                "label": "Steps",
                "kind": "int",
                "default": 18,
                "min_value": 1,
                "max_value": 200,
                "step": 1,
                "help_text": "Maximum number of raw simulation ticks to run before stopping.",
            },
            {
                "key": "bias_direction",
                "label": "Bias Direction",
                "kind": "select",
                "default": "E",
                "help_text": "Preferred crawl direction. Favoured targets count supporting neighbours more strongly.",
                "options": ["N", "E", "S", "W", "none"],
            },
            {
                "key": "bias_strength",
                "label": "Bias Strength",
                "kind": "float",
                "default": 0.5,
                "min_value": 0.0,
                "max_value": 2.0,
                "step": 0.05,
                "help_text": "Extra weighted support added for neighbours that align with the chosen crawl direction.",
            },
        ],
        "run_module": _run_spread_module,
    }
