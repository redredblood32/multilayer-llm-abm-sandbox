"""Algorithm 1: deterministic overlap-minimising variable-group sampling.

Large candidate spaces are sampled implicitly without materialising them.
The objective is the exact frequency-collision form of mean pairwise overlap;
all optimisation comparisons use integers and floats are presentation only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from math import comb
import random
from typing import Any

from pre_simulation.shared.contracts.profile_variable_contract import (
    canonical_profile_variables,
    normalize_variable_names,
)


SAMPLER_CONTRACT_VERSION = "pathway_sampler.v2"
OBJECTIVE_VERSION = "frequency_collision.v1"
SUPPORTED_CANDIDATE_CAP = 100_000_000  # Legacy API constant; no longer enforced.
EXPLICIT_ENUMERATION_THRESHOLD = 100_000
MAX_SAMPLE_BUDGET = 100
IMPLICIT_CONSTRUCTION_RESTARTS = 32


class Algorithm1ConstructionError(ValueError):
    """Fail-closed implicit construction result with a machine-readable reason."""

    stop_reason = "construction_failed"

    def __init__(self, message: str, *, restart_count: int) -> None:
        super().__init__(message)
        self.restart_count = int(restart_count)


@dataclass(frozen=True)
class SelectionResult:
    """Result and internal diagnostics for one depth-specific sample."""

    depth: int
    budget: int
    candidate_count: int
    selected_groups: list[tuple[str, ...]]
    average_overlap: float
    selected_count: int
    removed_count: int
    survival_rate: float
    removal_rate: float
    initial_average_overlap: float
    final_average_overlap: float
    accepted_swap_count: int
    iteration_trace: list[dict[str, Any]]
    contract_version: str
    objective_version: str
    schema_fingerprint: str
    mode: str
    selected_ranks: list[int]
    variable_frequencies: dict[str, int]
    initial_overlap_units: int
    overlap_units: int
    lower_bound_units: int
    optimality_gap_units: int
    construction_restarts: int
    duplicate_repair_count: int
    stop_reason: str


def extract_profile_variables(profile_or_columns: Any) -> list[str]:
    """Return validated variables; flattened metadata is rejected, not filtered."""
    if profile_or_columns is None:
        return []
    if hasattr(profile_or_columns, "columns"):
        raw_values = list(profile_or_columns.columns)
    elif isinstance(profile_or_columns, Mapping):
        return canonical_profile_variables(profile_or_columns)
    elif isinstance(profile_or_columns, str):
        raw_values = [profile_or_columns]
    else:
        raw_values = list(profile_or_columns)
    return normalize_variable_names(raw_values)


def _sampler_variables(variable_names: Any) -> list[str]:
    return normalize_variable_names(
        extract_profile_variables(variable_names), sort_names=True
    )


def candidate_count_for_depth(variable_count: int, depth: int) -> int:
    """Return ``n choose d`` using exact integers, or zero for invalid depths."""
    n = max(0, int(variable_count))
    d = int(depth)
    if d <= 0 or d > n:
        return 0
    return comb(n, d)


def maximum_supported_depth(
    variable_count: int,
    *,
    candidate_cap: int = SUPPORTED_CANDIDATE_CAP,
) -> int:
    """Return the schema depth ceiling; legacy ``candidate_cap`` is ignored."""
    n = max(0, int(variable_count))
    return n if n >= 2 else 0


def enumerate_depth_groups(
    variable_names: Any, depth: int
) -> list[tuple[str, ...]]:
    """Enumerate a small candidate space; large spaces must use implicit mode."""
    variables = _sampler_variables(variable_names)
    depth = int(depth)
    candidate_count = candidate_count_for_depth(len(variables), depth)
    if candidate_count == 0:
        return []
    if candidate_count > EXPLICIT_ENUMERATION_THRESHOLD:
        raise ValueError(
            "Candidate group space requires implicit Algorithm 1 sampling: "
            f"{candidate_count:,} groups exceeds the explicit enumeration "
            f"threshold of {EXPLICIT_ENUMERATION_THRESHOLD:,}."
        )
    return list(combinations(variables, depth))


def overlap_units(groups: Sequence[Sequence[Any]] | None) -> int:
    """Return ``sum(C(f_v, 2))`` for a selected group collection."""
    frequencies: Counter[Any] = Counter()
    for group in groups or []:
        frequencies.update(set(group))
    return sum(comb(frequency, 2) for frequency in frequencies.values())


def average_internal_overlap(groups: Any, depth: int) -> float:
    """Return exact frequency-collision units in the legacy display scale."""
    selected = [tuple(group) for group in groups or []]
    if len(selected) < 2:
        return 0.0
    denominator = int(depth) * comb(len(selected), 2)
    return overlap_units(selected) / denominator if denominator else 0.0


def overlap_lower_bound_units(variable_count: int, depth: int, count: int) -> int:
    """Return the balanced-frequency lower bound for the overlap objective."""
    n = int(variable_count)
    d = int(depth)
    k = int(count)
    if n <= 0 or d <= 0 or k <= 0:
        return 0
    q, remainder = divmod(k * d, n)
    return remainder * comb(q + 1, 2) + (n - remainder) * comb(q, 2)


def combination_rank(indices: Sequence[int], n: int, depth: int) -> int:
    """Return the zero-based lexicographic rank of one combination."""
    values = tuple(int(value) for value in indices)
    if len(values) != int(depth) or tuple(sorted(values)) != values:
        raise ValueError("Combination indices must be sorted and match depth")
    if values and (values[0] < 0 or values[-1] >= int(n)):
        raise ValueError("Combination index is outside the variable universe")
    rank = 0
    previous = -1
    for position, value in enumerate(values):
        remaining = int(depth) - position - 1
        for candidate in range(previous + 1, value):
            rank += comb(int(n) - candidate - 1, remaining)
        previous = value
    return rank


def combination_unrank(rank: int, n: int, depth: int) -> tuple[int, ...]:
    """Return the lexicographic combination represented by ``rank``."""
    n = int(n)
    depth = int(depth)
    remaining_rank = int(rank)
    candidate_count = candidate_count_for_depth(n, depth)
    if remaining_rank < 0 or remaining_rank >= candidate_count:
        raise ValueError("Combination rank is outside the candidate space")
    output: list[int] = []
    next_value = 0
    for position in range(depth):
        remaining = depth - position - 1
        for value in range(next_value, n):
            block_size = comb(n - value - 1, remaining)
            if remaining_rank < block_size:
                output.append(value)
                next_value = value + 1
                break
            remaining_rank -= block_size
    return tuple(output)


def _schema_fingerprint(variables: Sequence[str]) -> str:
    body = json.dumps(
        {"contract_version": SAMPLER_CONTRACT_VERSION, "variables": list(variables)},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return sha256(body.encode("utf-8")).hexdigest()


def _stable_seed(
    variables: Sequence[str],
    depth: int,
    budget: int,
    schema_fingerprint: str,
) -> int:
    """Build a canonical, delimiter-safe process-stable sampler seed."""
    body = json.dumps(
        {
            "contract_version": SAMPLER_CONTRACT_VERSION,
            "objective_version": OBJECTIVE_VERSION,
            "schema_fingerprint": str(schema_fingerprint),
            "variables": list(variables),
            "depth": int(depth),
            "budget": int(budget),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return int.from_bytes(sha256(body.encode("utf-8")).digest()[:16], "big")


def _average_from_units(units: int, depth: int, count: int) -> float:
    if int(count) < 2:
        return 0.0
    denominator = int(depth) * comb(int(count), 2)
    return int(units) / denominator if denominator else 0.0


def _trace_row(
    iteration: int,
    units: int,
    *,
    depth: int,
    count: int,
    accepted_swap: bool,
    delta_units: int,
    event: str,
) -> dict[str, Any]:
    denominator = int(depth) * comb(int(count), 2) if int(count) >= 2 else 0
    return {
        "iteration": int(iteration),
        "overlap_units": int(units),
        "average_overlap": _average_from_units(units, depth, count),
        "accepted_swap": bool(accepted_swap),
        "delta_units": int(delta_units),
        "delta": (int(delta_units) / denominator if denominator else 0.0),
        "event": str(event),
    }


def _frequencies(
    selected: Sequence[Sequence[int]], variable_count: int
) -> list[int]:
    output = [0] * int(variable_count)
    for group in selected:
        for variable_index in group:
            output[int(variable_index)] += 1
    return output


def _units_from_frequencies(frequencies: Sequence[int]) -> int:
    return sum(comb(int(frequency), 2) for frequency in frequencies)


def _explicit_selection(
    *,
    variable_count: int,
    depth: int,
    count: int,
    candidate_count: int,
    rng: random.Random,
    lower_bound: int,
) -> tuple[list[tuple[int, ...]], int, int, int, list[dict[str, Any]], str]:
    candidates = list(combinations(range(variable_count), depth))
    if count >= candidate_count:
        selected = list(candidates)
        units = _units_from_frequencies(_frequencies(selected, variable_count))
        trace = [
            _trace_row(
                0,
                units,
                depth=depth,
                count=count,
                accepted_swap=False,
                delta_units=0,
                event="all_candidates_selected",
            )
        ]
        return selected, units, units, 0, trace, "all_candidates_selected"

    selected_candidate_indices = rng.sample(range(candidate_count), count)
    selected_set = set(selected_candidate_indices)
    frequencies = _frequencies(
        [candidates[index] for index in selected_candidate_indices], variable_count
    )
    units = _units_from_frequencies(frequencies)
    initial_units = units
    trace = [
        _trace_row(
            0,
            units,
            depth=depth,
            count=count,
            accepted_swap=False,
            delta_units=0,
            event="initial",
        )
    ]
    accepted = 0
    iteration = 1
    while units > lower_bound:
        best_units = units
        chosen: tuple[int, int] | None = None
        tie_count = 0
        for remove_position, remove_index in enumerate(selected_candidate_indices):
            remove_group = candidates[remove_index]
            remove_set = set(remove_group)
            remove_loss = sum(frequencies[value] - 1 for value in remove_group)
            for add_index, add_group in enumerate(candidates):
                if add_index in selected_set:
                    continue
                add_gain = sum(
                    frequencies[value] - (1 if value in remove_set else 0)
                    for value in add_group
                )
                proposal_units = units - remove_loss + add_gain
                if proposal_units >= units:
                    continue
                if proposal_units < best_units:
                    best_units = proposal_units
                    chosen = (remove_position, add_index)
                    tie_count = 1
                elif proposal_units == best_units:
                    tie_count += 1
                    if rng.randrange(tie_count) == 0:
                        chosen = (remove_position, add_index)
        if chosen is None:
            trace.append(
                _trace_row(
                    iteration,
                    units,
                    depth=depth,
                    count=count,
                    accepted_swap=False,
                    delta_units=0,
                    event="one_swap_local_optimum",
                )
            )
            return (
                [candidates[index] for index in selected_candidate_indices],
                initial_units,
                units,
                accepted,
                trace,
                "one_swap_local_optimum",
            )
        remove_position, add_index = chosen
        remove_index = selected_candidate_indices[remove_position]
        remove_group = candidates[remove_index]
        add_group = candidates[add_index]
        for value in remove_group:
            frequencies[value] -= 1
        for value in add_group:
            frequencies[value] += 1
        selected_candidate_indices[remove_position] = add_index
        selected_set.remove(remove_index)
        selected_set.add(add_index)
        delta_units = units - best_units
        units = best_units
        accepted += 1
        trace.append(
            _trace_row(
                iteration,
                units,
                depth=depth,
                count=count,
                accepted_swap=True,
                delta_units=delta_units,
                event="accepted_swap",
            )
        )
        iteration += 1

    trace.append(
        _trace_row(
            iteration,
            units,
            depth=depth,
            count=count,
            accepted_swap=False,
            delta_units=0,
            event="lower_bound_reached",
        )
    )
    return (
        [candidates[index] for index in selected_candidate_indices],
        initial_units,
        units,
        accepted,
        trace,
        "lower_bound_reached",
    )


def _balanced_target_degrees(
    variable_count: int,
    depth: int,
    count: int,
    rng: random.Random,
) -> list[int]:
    quotient, remainder = divmod(count * depth, variable_count)
    order = list(range(variable_count))
    rng.shuffle(order)
    degrees = [quotient] * variable_count
    for variable_index in order[:remainder]:
        degrees[variable_index] += 1
    return degrees


def _construct_balanced_multiedges(
    target_degrees: Sequence[int],
    depth: int,
    count: int,
    rng: random.Random,
) -> list[tuple[int, ...]] | None:
    residual = list(target_degrees)
    edges: list[tuple[int, ...]] = []
    for edge_index in range(count):
        remaining_edges = count - edge_index
        mandatory = [
            index
            for index, degree in enumerate(residual)
            if degree == remaining_edges
        ]
        if len(mandatory) > depth:
            return None
        priority = list(range(len(residual)))
        rng.shuffle(priority)
        priority_rank = {value: rank for rank, value in enumerate(priority)}
        optional = [
            index
            for index, degree in enumerate(residual)
            if degree > 0 and index not in mandatory
        ]
        optional.sort(key=lambda index: (-residual[index], priority_rank[index]))
        chosen = mandatory + optional[: depth - len(mandatory)]
        if len(chosen) != depth:
            return None
        for variable_index in chosen:
            residual[variable_index] -= 1
        if any(
            degree < 0 or degree > remaining_edges - 1 for degree in residual
        ):
            return None
        edges.append(tuple(sorted(chosen)))
    if any(residual):
        return None
    return edges


def _duplicate_excess(edges: Sequence[tuple[int, ...]]) -> int:
    return sum(max(0, count - 1) for count in Counter(edges).values())


def _repair_duplicate_edges(
    edges: Sequence[tuple[int, ...]],
    rng: random.Random,
) -> tuple[list[tuple[int, ...]], int] | None:
    repaired = list(edges)
    repairs = 0
    while True:
        current_excess = _duplicate_excess(repaired)
        if current_excess == 0:
            return repaired, repairs
        counts = Counter(repaired)
        duplicate_indices = [
            index for index, edge in enumerate(repaired) if counts[edge] > 1
        ]
        rng.shuffle(duplicate_indices)
        improved = False
        for left_index in duplicate_indices:
            left = repaired[left_index]
            other_indices = [
                index for index in range(len(repaired)) if index != left_index
            ]
            rng.shuffle(other_indices)
            for right_index in other_indices:
                right = repaired[right_index]
                left_only = list(set(left) - set(right))
                right_only = list(set(right) - set(left))
                rng.shuffle(left_only)
                rng.shuffle(right_only)
                for left_value in left_only:
                    for right_value in right_only:
                        new_left = tuple(
                            sorted((set(left) - {left_value}) | {right_value})
                        )
                        new_right = tuple(
                            sorted((set(right) - {right_value}) | {left_value})
                        )
                        if new_left == new_right:
                            continue
                        trial = list(repaired)
                        trial[left_index] = new_left
                        trial[right_index] = new_right
                        if _duplicate_excess(trial) >= current_excess:
                            continue
                        repaired = trial
                        repairs += 1
                        improved = True
                        break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            return None


def _implicit_selection(
    *,
    variable_count: int,
    depth: int,
    count: int,
    base_seed: int,
    lower_bound: int,
) -> tuple[
    list[tuple[int, ...]],
    int,
    int,
    list[dict[str, Any]],
    int,
    int,
    str,
]:
    for restart in range(IMPLICIT_CONSTRUCTION_RESTARTS):
        rng = random.Random(base_seed + restart)
        target = _balanced_target_degrees(variable_count, depth, count, rng)
        edges = _construct_balanced_multiedges(target, depth, count, rng)
        if edges is None:
            continue
        repair_result = _repair_duplicate_edges(edges, rng)
        if repair_result is None:
            continue
        selected, repair_count = repair_result
        if len(selected) != count or len(set(selected)) != count:
            continue
        frequencies = _frequencies(selected, variable_count)
        if frequencies != target:
            continue
        units = _units_from_frequencies(frequencies)
        if units != lower_bound:
            continue
        trace = [
            _trace_row(
                0,
                units,
                depth=depth,
                count=count,
                accepted_swap=False,
                delta_units=0,
                event="lower_bound_reached",
            )
        ]
        return (
            selected,
            units,
            units,
            trace,
            restart + 1,
            repair_count,
            "lower_bound_reached",
        )
    raise Algorithm1ConstructionError(
        "Implicit Algorithm 1 construction failed after "
        f"{IMPLICIT_CONSTRUCTION_RESTARTS} deterministic restarts; no sample "
        "was published.",
        restart_count=IMPLICIT_CONSTRUCTION_RESTARTS,
    )


def optimise_sample_for_depth(
    variable_names: Any,
    depth: int,
    budget: int,
    *,
    schema_fingerprint: str | None = None,
    force_mode: str | None = None,
) -> SelectionResult:
    """Select a deterministic, structurally spread sample for one depth."""
    variables = _sampler_variables(variable_names)
    depth = int(depth)
    budget = int(budget)
    if budget < 0 or budget > MAX_SAMPLE_BUDGET:
        raise ValueError(
            f"Algorithm 1 sample budget must be between 0 and {MAX_SAMPLE_BUDGET}"
        )
    candidate_count = candidate_count_for_depth(len(variables), depth)
    count = min(budget, candidate_count)
    schema_fingerprint = str(schema_fingerprint or _schema_fingerprint(variables))
    if count == 0:
        return _build_selection_result(
            variables=variables,
            depth=depth,
            budget=budget,
            candidate_count=candidate_count,
            selected_indices=[],
            initial_overlap_units=0,
            overlap_units_value=0,
            lower_bound_units=0,
            accepted_swap_count=0,
            iteration_trace=[
                _trace_row(
                    0,
                    0,
                    depth=depth,
                    count=0,
                    accepted_swap=False,
                    delta_units=0,
                    event="empty_or_single_selection",
                )
            ],
            schema_fingerprint=schema_fingerprint,
            mode="none",
            construction_restarts=0,
            duplicate_repair_count=0,
            stop_reason="empty_or_single_selection",
        )

    lower_bound = overlap_lower_bound_units(len(variables), depth, count)
    seed = _stable_seed(variables, depth, budget, schema_fingerprint)
    mode = (
        str(force_mode)
        if force_mode is not None
        else (
            "explicit"
            if candidate_count <= EXPLICIT_ENUMERATION_THRESHOLD
            else "implicit"
        )
    )
    if mode not in {"explicit", "implicit"}:
        raise ValueError("force_mode must be 'explicit' or 'implicit'")
    if mode == "explicit":
        if candidate_count > EXPLICIT_ENUMERATION_THRESHOLD:
            raise ValueError(
                "Explicit Algorithm 1 mode cannot exceed "
                f"{EXPLICIT_ENUMERATION_THRESHOLD:,} candidates"
            )
        (
            selected,
            initial_units,
            final_units,
            accepted,
            trace,
            stop_reason,
        ) = _explicit_selection(
            variable_count=len(variables),
            depth=depth,
            count=count,
            candidate_count=candidate_count,
            rng=random.Random(seed),
            lower_bound=lower_bound,
        )
        construction_restarts = 0
        repair_count = 0
    else:
        (
            selected,
            initial_units,
            final_units,
            trace,
            construction_restarts,
            repair_count,
            stop_reason,
        ) = _implicit_selection(
            variable_count=len(variables),
            depth=depth,
            count=count,
            base_seed=seed,
            lower_bound=lower_bound,
        )
        accepted = repair_count
    return _build_selection_result(
        variables=variables,
        depth=depth,
        budget=budget,
        candidate_count=candidate_count,
        selected_indices=selected,
        initial_overlap_units=initial_units,
        overlap_units_value=final_units,
        lower_bound_units=lower_bound,
        accepted_swap_count=accepted,
        iteration_trace=trace,
        schema_fingerprint=schema_fingerprint,
        mode=mode,
        construction_restarts=construction_restarts,
        duplicate_repair_count=repair_count,
        stop_reason=stop_reason,
    )


def optimise_samples_for_depths(
    variable_names: Any, max_depth: int, budgets_by_depth: Mapping[Any, Any] | None
) -> dict[int, SelectionResult]:
    """Return validated samples for every supported depth from two upward."""
    variables = _sampler_variables(variable_names)
    max_depth = int(max_depth)
    supported = maximum_supported_depth(len(variables))
    if max_depth > supported:
        raise ValueError(
            f"Maximum depth {max_depth} exceeds the profile variable count "
            f"({len(variables)})."
        )
    budgets = budgets_by_depth or {}
    return {
        depth: optimise_sample_for_depth(
            variables,
            depth,
            int(budgets.get(depth, budgets.get(str(depth), 12))),
        )
        for depth in range(2, max_depth + 1)
    }


def _build_selection_result(
    *,
    variables: Sequence[str],
    depth: int,
    budget: int,
    candidate_count: int,
    selected_indices: Sequence[Sequence[int]],
    initial_overlap_units: int,
    overlap_units_value: int,
    lower_bound_units: int,
    accepted_swap_count: int,
    iteration_trace: Sequence[Mapping[str, Any]],
    schema_fingerprint: str,
    mode: str,
    construction_restarts: int,
    duplicate_repair_count: int,
    stop_reason: str,
) -> SelectionResult:
    ordered_indices = sorted(tuple(group) for group in selected_indices)
    selected_groups = [
        tuple(variables[index] for index in group) for group in ordered_indices
    ]
    selected_count = len(selected_groups)
    frequencies = _frequencies(ordered_indices, len(variables))
    selected_ranks = [
        combination_rank(group, len(variables), int(depth))
        for group in ordered_indices
    ]
    removed_count = max(0, int(candidate_count) - selected_count)
    final_average = _average_from_units(overlap_units_value, depth, selected_count)
    initial_average = _average_from_units(
        initial_overlap_units, depth, selected_count
    )
    return SelectionResult(
        depth=int(depth),
        budget=int(budget),
        candidate_count=int(candidate_count),
        selected_groups=selected_groups,
        average_overlap=final_average,
        selected_count=selected_count,
        removed_count=removed_count,
        survival_rate=(
            selected_count / candidate_count if candidate_count else 0.0
        ),
        removal_rate=(removed_count / candidate_count if candidate_count else 0.0),
        initial_average_overlap=initial_average,
        final_average_overlap=final_average,
        accepted_swap_count=int(accepted_swap_count),
        iteration_trace=[dict(row) for row in iteration_trace],
        contract_version=SAMPLER_CONTRACT_VERSION,
        objective_version=OBJECTIVE_VERSION,
        schema_fingerprint=str(schema_fingerprint),
        mode=str(mode),
        selected_ranks=selected_ranks,
        variable_frequencies={
            variables[index]: int(frequencies[index])
            for index in range(len(variables))
        },
        initial_overlap_units=int(initial_overlap_units),
        overlap_units=int(overlap_units_value),
        lower_bound_units=int(lower_bound_units),
        optimality_gap_units=max(
            0, int(overlap_units_value) - int(lower_bound_units)
        ),
        construction_restarts=int(construction_restarts),
        duplicate_repair_count=int(duplicate_repair_count),
        stop_reason=str(stop_reason),
    )


__all__ = [
    "EXPLICIT_ENUMERATION_THRESHOLD",
    "IMPLICIT_CONSTRUCTION_RESTARTS",
    "MAX_SAMPLE_BUDGET",
    "OBJECTIVE_VERSION",
    "SAMPLER_CONTRACT_VERSION",
    "SUPPORTED_CANDIDATE_CAP",
    "Algorithm1ConstructionError",
    "SelectionResult",
    "average_internal_overlap",
    "candidate_count_for_depth",
    "combination_rank",
    "combination_unrank",
    "enumerate_depth_groups",
    "extract_profile_variables",
    "maximum_supported_depth",
    "optimise_sample_for_depth",
    "optimise_samples_for_depths",
    "overlap_lower_bound_units",
    "overlap_units",
]
