from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from simulation_engine.spread_modules.base_module import (
    SUPPORTED_RENDER_COLORS,
    LayerSpec,
    SpreadFrame,
    SpreadGridSpec,
    SpreadRunRequest,
    SpreadRunResult,
    SpreadRunSummary,
)


BASE_LAYER_COLOR = "white"
PICK_DISTRIBUTIONS = ("uniform", "center_weighted", "edge_weighted")
TRANSITION_PARAMETER_KINDS = ("probability",)
_WEIGHT_SHAPE_SCALE = 6.0


@dataclass(frozen=True)
class RandomActivationRequest(SpreadRunRequest):
    pool_size: int = 0
    pick_distribution: str = "uniform"
    pick_strength: float = 0.5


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
    layer_spread_probabilities: dict[str, float]
    pool_size: int
    pick_distribution: str
    pick_strength: float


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
        raise ValueError("layers must include the fixed white base plus at least one activation layer")

    render_colors = [str(layer.render_color) for layer in layer_specs]
    unsupported_colors = sorted({color for color in render_colors if color not in SUPPORTED_RENDER_COLORS})
    if unsupported_colors:
        raise ValueError(
            "Unsupported render colors for random activation module: "
            f"{unsupported_colors}. Supported colors: {sorted(SUPPORTED_RENDER_COLORS)}"
        )
    if render_colors[0] != BASE_LAYER_COLOR:
        raise ValueError("The first layer must be the fixed white base layer")
    if render_colors.count(BASE_LAYER_COLOR) != 1:
        raise ValueError("white may only appear once and must be the first layer")
    activation_colors = render_colors[1:]
    if not activation_colors:
        raise ValueError("At least one activation layer must be selected")
    if len(activation_colors) != len(set(activation_colors)):
        raise ValueError("activation colors must be unique")

    layer_ids = [str(layer.layer_id) for layer in layer_specs]
    if len(layer_ids) != len(set(layer_ids)):
        raise ValueError("layer_ids must be unique")

    raw_pool_size = getattr(request, "pool_size", 0)
    pool_size = int(raw_pool_size) if raw_pool_size is not None else 0
    if pool_size < 0:
        raise ValueError("pool_size must be non-negative (0 uses every subgrid)")

    raw_pick_distribution = getattr(request, "pick_distribution", "uniform")
    pick_distribution = str(raw_pick_distribution or "uniform")
    if pick_distribution not in PICK_DISTRIBUTIONS:
        raise ValueError(
            "pick_distribution must be one of "
            f"{list(PICK_DISTRIBUTIONS)}"
        )

    raw_pick_strength = getattr(request, "pick_strength", 0.5)
    pick_strength = float(0.5 if raw_pick_strength is None else raw_pick_strength)
    if pick_strength < 0.0 or pick_strength > 1.0:
        raise ValueError("pick_strength must be between 0.0 and 1.0")

    if not isinstance(request.layer_delays, dict):
        raise ValueError("layer_delays must be a dict")
    if not isinstance(request.activation_thresholds, dict):
        raise ValueError("activation_thresholds must be a dict")

    transitions = _build_transitions(layer_specs)
    expected_transition_keys = {transition.key for transition in transitions}
    layer_spread_probabilities = {
        str(key): float(value)
        for key, value in dict(request.layer_spread_probabilities).items()
    }

    missing_probability_keys = sorted(expected_transition_keys - set(layer_spread_probabilities))
    unknown_probability_keys = sorted(set(layer_spread_probabilities) - expected_transition_keys)
    if missing_probability_keys:
        raise ValueError(f"layer_spread_probabilities missing required keys: {missing_probability_keys}")
    if unknown_probability_keys:
        raise ValueError(f"layer_spread_probabilities include unknown keys: {unknown_probability_keys}")

    invalid_probability_keys = sorted(
        key for key, value in layer_spread_probabilities.items()
        if value < 0.0 or value > 1.0
    )
    if invalid_probability_keys:
        raise ValueError(
            "layer_spread_probabilities must be between 0.0 and 1.0: "
            f"{invalid_probability_keys}"
        )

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
        layer_spread_probabilities=layer_spread_probabilities,
        pool_size=pool_size,
        pick_distribution=pick_distribution,
        pick_strength=pick_strength,
    )


def _subgrid_id_to_coord(subgrid_id: int, subgrids_per_side: int) -> tuple[int, int]:
    return divmod(int(subgrid_id), int(subgrids_per_side))


def _build_pick_weights(
    *,
    subgrids_per_side: int,
    total_subgrids: int,
    pick_distribution: str,
    pick_strength: float,
) -> dict[int, float]:
    """Acceptance multiplier in [0, 1] per subgrid; strength 0 is flat for every distribution."""
    if pick_distribution == "uniform":
        return {subgrid_id: 1.0 for subgrid_id in range(total_subgrids)}

    center = (subgrids_per_side - 1) / 2.0
    max_squared_distance = 2.0 * center * center
    strength = min(1.0, max(0.0, float(pick_strength)))
    weights: dict[int, float] = {}
    for subgrid_id in range(total_subgrids):
        row_idx, col_idx = _subgrid_id_to_coord(subgrid_id, subgrids_per_side)
        squared_distance = (row_idx - center) ** 2 + (col_idx - center) ** 2
        if max_squared_distance > 0.0:
            normalized_distance = squared_distance / max_squared_distance
        else:
            normalized_distance = 0.0
        if pick_distribution == "center_weighted":
            shape = math.exp(-_WEIGHT_SHAPE_SCALE * normalized_distance)
        else:
            shape = 1.0 - math.exp(-_WEIGHT_SHAPE_SCALE * normalized_distance)
        weights[subgrid_id] = (1.0 - strength) + strength * shape
    return weights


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


def _run_random_activation(request: SpreadRunRequest) -> SpreadRunResult:
    validated = _validate_request(request)
    rng = random.Random(validated.request.seed)
    total_subgrids = validated.grid_spec.total_subgrids

    if 0 < validated.pool_size < total_subgrids:
        pool_subgrid_ids = tuple(sorted(rng.sample(range(total_subgrids), validated.pool_size)))
    else:
        pool_subgrid_ids = tuple(range(total_subgrids))
    pick_weights = _build_pick_weights(
        subgrids_per_side=validated.grid_spec.subgrids_per_side,
        total_subgrids=total_subgrids,
        pick_distribution=validated.pick_distribution,
        pick_strength=validated.pick_strength,
    )

    base_layer_id = validated.ordered_layer_ids[0]
    seed_layer_id = validated.ordered_layer_ids[1]
    highest_layer_id = validated.ordered_layer_ids[-1]
    final_layer_rank = len(validated.ordered_layer_ids) - 1

    states = {
        subgrid_id: base_layer_id
        for subgrid_id in range(total_subgrids)
    }
    for subgrid_id in validated.initial_seed_subgrid_ids:
        states[subgrid_id] = seed_layer_id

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
        changed_subgrid_ids: list[int] = []
        any_activation_possible = False

        for subgrid_id in pool_subgrid_ids:
            current_layer_id = current_states[subgrid_id]
            current_layer_rank = validated.layer_rank[current_layer_id]
            if current_layer_rank >= final_layer_rank:
                continue

            transition = validated.transitions[current_layer_rank]
            probability = validated.layer_spread_probabilities[transition.key]
            if probability <= 0.0:
                continue
            any_activation_possible = True

            if rng.random() < probability * pick_weights[subgrid_id]:
                states[subgrid_id] = validated.ordered_layer_ids[current_layer_rank + 1]
                changed_subgrid_ids.append(subgrid_id)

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

        if not changed_subgrid_ids and not any_activation_possible:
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
        module_id="random_activation",
        grid_spec=validated.grid_spec,
        layers=list(validated.layers),
        frames=frames,
        summary=summary,
    )


def _build_request(
    base_request_kwargs: dict[str, Any],
    module_params: dict[str, Any],
) -> SpreadRunRequest:
    return RandomActivationRequest(
        **base_request_kwargs,
        pool_size=int(module_params.get("pool_size", 0)),
        pick_distribution=str(module_params.get("pick_distribution", "uniform")),
        pick_strength=float(module_params.get("pick_strength", 0.5)),
    )


def get_module_definition() -> dict[str, Any]:
    return {
        "module_id": "random_activation",
        "display_name": "Random Activation",
        "glyph": "o",
        "description": (
            "Colors activate at random over the white base in a user-defined hierarchy. "
            "A color only activates on subgrids already holding the color directly below "
            "it, inside a seeded candidate pool, with a spatial pick function and one "
            "activation probability per adjacent color pair at each decision point."
        ),
        "parameter_schema": [
            {
                "key": "steps",
                "label": "Steps",
                "kind": "int",
                "default": 24,
                "min_value": 1,
                "max_value": 200,
                "step": 1,
                "help_text": "Maximum number of decision points to run before stopping.",
            },
            {
                "key": "pool_size",
                "label": "Pool Size",
                "kind": "int",
                "default": 0,
                "min_value": 0,
                "max_value": 4096,
                "step": 1,
                "help_text": "Total subgrids to pick from; 0 uses every subgrid in the grid.",
            },
            {
                "key": "pick_distribution",
                "label": "Pick Distribution",
                "kind": "select",
                "default": "uniform",
                "help_text": "Probability function used when picking subgrids.",
                "options": list(PICK_DISTRIBUTIONS),
            },
            {
                "key": "pick_strength",
                "label": "Pick Strength",
                "kind": "float",
                "default": 0.5,
                "min_value": 0.0,
                "max_value": 1.0,
                "step": 0.05,
                "help_text": "How strongly weighted picks concentrate on their favored region; 0 is flat.",
            },
        ],
        "request_builder": _build_request,
        "transition_parameter_kinds": list(TRANSITION_PARAMETER_KINDS),
        "run_module": _run_random_activation,
    }
