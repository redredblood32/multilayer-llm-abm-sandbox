"""
MMR Selection from Surplus Pool (Conditional Stage 2)
======================================================================

Purpose:
    Activated only when Stage 1 fails to meet fit tolerances at Mt=N and
    subsequently accumulates a surplus pool Mt* > N. Selects the best N
    profiles from the pool using a greedy Maximal Marginal Relevance
    (MMR) objective. No LLM calls — purely local computation over
    already-validated profiles.

    This module exists as a recovery mechanism. The preferred outcome is
    that Stage 1 succeeds directly and this module never runs.

Activation Condition:
    state.termination.needs_mmr is True, meaning:
        - Stage 1 reached Mt = N but failed the success check St.
        - Stage 1 continued generating a surplus pool with Mt* > N.
        - The orchestrator now calls stage_two.select() to curate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isclose, log
from typing import Any, Callable, Sequence

from pre_simulation.profile_builder.domain.config import Config, VariableConfig
from pre_simulation.profile_builder.domain.state import (
    FitMetrics,
    Profile,
    Stage1Output,
    State,
)


ProgressCallback = Callable[[dict[str, Any]], None]


@dataclass(slots=True)
class Stage2SelectorState:
    pool: tuple[Profile, ...]
    relevance: list[float]
    lambda_mmr: float
    gamma_mmr: float
    selected_indices: list[int] = field(default_factory=list)
    selected_profiles: list[Profile] = field(default_factory=list)
    current_counts: dict[tuple[str, str], int] = field(default_factory=dict)
    last_selection_details: dict[str, Any] | None = None
    emitted_started: bool = False
    completed: bool = False


def create_selector_state(state: State, config: Config) -> Stage2SelectorState:
    pool = tuple(state.Gt)
    n_final = config.population.N
    if len(pool) <= n_final:
        raise ValueError(
            f"Stage 2 requires a strict surplus pool larger than N. "
            f"Got pool={len(pool)} and N={n_final}."
        )

    state.stage2_progress_history = []
    return Stage2SelectorState(
        pool=pool,
        relevance=_compute_relevance(pool, config),
        lambda_mmr=config.mmr.lambda_mmr,
        gamma_mmr=config.mmr.gamma_mmr,
        current_counts=_zero_counts(config),
    )


def advance_selector(
    selector_state: Stage2SelectorState,
    state: State,
    config: Config,
) -> dict[str, Any]:
    if selector_state.completed:
        raise RuntimeError("Stage 2 selector is already completed.")

    if not selector_state.emitted_started:
        selector_state.emitted_started = True
        return _record_progress(
            state,
            config,
            pool_size=len(selector_state.pool),
            selected_profiles=selector_state.selected_profiles,
            current_counts=selector_state.current_counts,
            event="started",
            last_selection_details=None,
        )

    if len(selector_state.selected_indices) < config.population.N:
        (
            best_idx,
            best_score,
            best_relevance,
            best_redundancy,
            best_delta_l2,
        ) = _select_next_candidate(selector_state, config)
        selector_state.selected_indices.append(best_idx)
        selector_state.selected_profiles.append(selector_state.pool[best_idx])
        _update_counts(selector_state.current_counts, selector_state.pool[best_idx], config)
        selector_state.last_selection_details = {
            "last_selected_path": list(selector_state.pool[best_idx].path),
            "last_score": float(best_score),
            "last_relevance": float(best_relevance),
            "last_redundancy": float(best_redundancy),
            "last_delta_l2": float(best_delta_l2),
        }
        return _record_progress(
            state,
            config,
            pool_size=len(selector_state.pool),
            selected_profiles=selector_state.selected_profiles,
            current_counts=selector_state.current_counts,
            event="selection",
            last_selection_details=selector_state.last_selection_details,
        )

    snapshot = _record_progress(
        state,
        config,
        pool_size=len(selector_state.pool),
        selected_profiles=selector_state.selected_profiles,
        current_counts=selector_state.current_counts,
        event="completed",
        last_selection_details=selector_state.last_selection_details,
    )
    selector_state.completed = True
    return snapshot


def finalise_selector(
    selector_state: Stage2SelectorState,
    state: State,
    config: Config,
) -> None:
    state.capture_stage1_pool()
    state.selected_candidate_indices = tuple(selector_state.selected_indices)
    fit_metrics = _compute_final_fit_metrics(selector_state.selected_profiles, config)
    state.stage1_output = Stage1Output(
        profiles=tuple(selector_state.selected_profiles),
        fit_metrics=fit_metrics,
        source="stage2_mmr",
        surplus_pool=selector_state.pool,
        pruning_log=tuple(state.pruning_log),
        total_steps=state.t,
        total_llm_calls=state.total_llm_calls,
        stage2_progress_history=tuple(state.stage2_progress_history),
        stage1_pool=state.stage1_pool,
        selected_candidate_indices=state.selected_candidate_indices,
    )
    state.fit_metrics = fit_metrics
    state.termination.needs_mmr = False


def select(
    state: State,
    config: Config,
    progress_callback: ProgressCallback | None = None,
) -> None:
    """
    Run Stage 2 greedy MMR selection over the Stage 1 accepted pool.

    Mutates:
        - state.stage1_output
        - state.fit_metrics
        - state.termination.needs_mmr
    """

    selector_state = create_selector_state(state, config)

    while not selector_state.completed:
        snapshot = advance_selector(selector_state, state, config)
        if progress_callback is not None:
            progress_callback(dict(snapshot))

    finalise_selector(selector_state, state, config)


def _compute_relevance(pool: Sequence[Profile], config: Config) -> list[float]:
    """
    Raw relevance:
        Rel_raw(i) = sum_k log(tau_k(v_ik) + eps)

    Then min-max normalise over the pool.
    """

    eps = config.mmr.log_epsilon
    raw_scores: list[float] = []

    for profile in pool:
        path = _extract_path(profile, config)
        score = 0.0
        for variable_cfg, value in zip(config.population.variables, path):
            value_cfg = _get_value_config(variable_cfg, value)
            score += log(value_cfg.target_proportion + eps)
        raw_scores.append(score)

    lo = min(raw_scores)
    hi = max(raw_scores)
    if isclose(hi, lo, rel_tol=0.0, abs_tol=1e-15):
        return [0.0 for _ in raw_scores]
    return [(score - lo) / (hi - lo) for score in raw_scores]


def _compute_similarity(profile_a: Profile, profile_b: Profile, config: Config) -> float:
    """
    Fraction of variables where two profiles match exactly.
    """

    path_a = _extract_path(profile_a, config)
    path_b = _extract_path(profile_b, config)
    matches = sum(1 for left, right in zip(path_a, path_b) if left == right)
    return matches / max(len(config.population.variables), 1)


def _compute_redundancy(
    candidate: Profile,
    selected_profiles: Sequence[Profile],
    config: Config,
) -> float:
    """
    Red(i | S_m) = max similarity to the already selected set.
    Returns 0 when S_m is empty.
    """

    if not selected_profiles:
        return 0.0
    return max(_compute_similarity(candidate, selected, config) for selected in selected_profiles)


def _compute_delta_l2(
    candidate: Profile,
    current_counts: dict[tuple[str, str], int],
    config: Config,
) -> float:
    """
    Local cheap Stage 2 penalty surrogate from the cheat sheet:

        r_m(k, v) = n_m(k, v) - m * tau_k(v)
        DeltaL2(i | S_m) = sum_k [2 * r_m(k, v_ik) + 1]
    """

    path = _extract_path(candidate, config)
    total = 0.0
    selected_count = _infer_selected_count(current_counts, config)

    for variable_cfg, value in zip(config.population.variables, path):
        value_cfg = _get_value_config(variable_cfg, value)
        key = (variable_cfg.variable, value)
        r_m = current_counts[key] - (selected_count * value_cfg.target_proportion)
        total += (2.0 * r_m) + 1.0

    return total


def _compute_target_counts(config: Config) -> dict[tuple[str, str], int]:
    target_counts: dict[tuple[str, str], int] = {}
    for variable_cfg in config.population.variables:
        for value_cfg in variable_cfg.values:
            target_counts[(variable_cfg.variable, value_cfg.value)] = value_cfg.target_count
    return target_counts


def _compute_final_fit_metrics(
    selected_profiles: Sequence[Profile],
    config: Config,
) -> FitMetrics:
    counts = _zero_counts(config)
    target_counts = _compute_target_counts(config)
    total_categories = sum(len(variable_cfg.values) for variable_cfg in config.population.variables)

    for profile in selected_profiles:
        _update_counts(counts, profile, config)

    n_selected = len(selected_profiles)
    prop_errors: list[float] = []
    count_errors: list[int] = []

    for variable_cfg in config.population.variables:
        for value_cfg in variable_cfg.values:
            key = (variable_cfg.variable, value_cfg.value)
            realised = counts[key] / max(n_selected, 1)
            prop_errors.append(abs(realised - value_cfg.target_proportion))
            count_errors.append(abs(counts[key] - target_counts[key]))

    return FitMetrics(
        e_inf=max(prop_errors) if prop_errors else 0.0,
        e_1=(sum(prop_errors) / max(total_categories, 1)) if prop_errors else 0.0,
        e_count=max(count_errors) if count_errors else 0,
    )


def _compute_live_fit_metrics_from_counts(
    current_counts: dict[tuple[str, str], int],
    selected_count: int,
    config: Config,
) -> FitMetrics:
    prop_errors: list[float] = []
    count_errors: list[int] = []
    total_categories = sum(len(variable_cfg.values) for variable_cfg in config.population.variables)

    for variable_cfg in config.population.variables:
        for value_cfg in variable_cfg.values:
            key = (variable_cfg.variable, value_cfg.value)
            realised = (
                current_counts[key] / float(selected_count)
                if selected_count > 0
                else 0.0
            )
            prop_errors.append(abs(realised - value_cfg.target_proportion))
            count_errors.append(abs(current_counts[key] - value_cfg.target_count))

    return FitMetrics(
        e_inf=max(prop_errors) if prop_errors else 0.0,
        e_1=(sum(prop_errors) / max(total_categories, 1)) if prop_errors else 0.0,
        e_count=max(count_errors) if count_errors else 0,
    )


def _build_stage2_marginals(
    current_counts: dict[tuple[str, str], int],
    selected_count: int,
    config: Config,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    denominator = float(selected_count) if selected_count > 0 else 0.0

    for variable_cfg in config.population.variables:
        for value_cfg in variable_cfg.values:
            key = (variable_cfg.variable, value_cfg.value)
            realised_count = current_counts[key]
            realised_proportion = (
                realised_count / denominator
                if denominator > 0.0
                else 0.0
            )
            rows.append(
                {
                    "variable": variable_cfg.variable,
                    "value": value_cfg.value,
                    "target_proportion": value_cfg.target_proportion,
                    "realised_proportion": realised_proportion,
                    "target_count": value_cfg.target_count,
                    "realised_count": realised_count,
                    "count_gap": value_cfg.target_count - realised_count,
                }
            )

    return rows


def _build_stage2_snapshot(
    *,
    state: State,
    config: Config,
    pool_size: int,
    selected_profiles: Sequence[Profile],
    current_counts: dict[tuple[str, str], int],
    event: str,
    last_selection_details: dict[str, Any] | None,
) -> dict[str, Any]:
    selected_count = len(selected_profiles)
    unique_selected_paths = len({profile.path for profile in selected_profiles})
    fit_metrics = _compute_live_fit_metrics_from_counts(current_counts, selected_count, config)
    snapshot = {
        "phase": "stage2_mmr",
        "event": str(event),
        "selected_count": selected_count,
        "unique_selected_paths": unique_selected_paths,
        "target_size": config.population.N,
        "pool_size": pool_size,
        "remaining_candidates": max(pool_size - selected_count, 0),
        "selection_step": selected_count,
        "fit_metrics": {
            "e_inf": fit_metrics.e_inf,
            "e_1": fit_metrics.e_1,
            "e_count": fit_metrics.e_count,
        },
        "marginals": _build_stage2_marginals(current_counts, selected_count, config),
        "last_selected_path": None,
        "last_score": None,
        "last_relevance": None,
        "last_redundancy": None,
        "last_delta_l2": None,
        "total_llm_calls": state.total_llm_calls,
    }
    if last_selection_details:
        snapshot.update(
            {
                "last_selected_path": list(last_selection_details.get("last_selected_path") or []),
                "last_score": last_selection_details.get("last_score"),
                "last_relevance": last_selection_details.get("last_relevance"),
                "last_redundancy": last_selection_details.get("last_redundancy"),
                "last_delta_l2": last_selection_details.get("last_delta_l2"),
            }
        )
    return snapshot


def _select_next_candidate(
    selector_state: Stage2SelectorState,
    config: Config,
) -> tuple[int, float, float, float, float]:
    best_idx: int | None = None
    best_score = float("-inf")
    best_tie: tuple[float, float, float, int] | None = None
    best_redundancy = 0.0
    best_delta_l2 = 0.0
    best_relevance = 0.0

    for index, candidate in enumerate(selector_state.pool):
        if index in selector_state.selected_indices:
            continue

        redundancy = _compute_redundancy(candidate, selector_state.selected_profiles, config)
        delta_l2 = _compute_delta_l2(candidate, selector_state.current_counts, config)
        score = (
            selector_state.lambda_mmr * selector_state.relevance[index]
            - (1.0 - selector_state.lambda_mmr) * redundancy
            - selector_state.gamma_mmr * delta_l2
        )

        tie = (delta_l2, redundancy, -selector_state.relevance[index], index)

        if best_idx is None:
            best_idx = index
            best_score = score
            best_tie = tie
            best_redundancy = redundancy
            best_delta_l2 = delta_l2
            best_relevance = selector_state.relevance[index]
            continue

        if score > best_score and not isclose(score, best_score, rel_tol=0.0, abs_tol=1e-15):
            best_idx = index
            best_score = score
            best_tie = tie
            best_redundancy = redundancy
            best_delta_l2 = delta_l2
            best_relevance = selector_state.relevance[index]
            continue

        if isclose(score, best_score, rel_tol=0.0, abs_tol=1e-15) and tie < best_tie:
            best_idx = index
            best_score = score
            best_tie = tie
            best_redundancy = redundancy
            best_delta_l2 = delta_l2
            best_relevance = selector_state.relevance[index]

    if best_idx is None:
        raise RuntimeError("Stage 2 failed: no candidate could be selected.")

    return best_idx, best_score, best_relevance, best_redundancy, best_delta_l2


def _record_progress(
    state: State,
    config: Config,
    *,
    pool_size: int,
    selected_profiles: Sequence[Profile],
    current_counts: dict[tuple[str, str], int],
    event: str,
    last_selection_details: dict[str, Any] | None,
) -> dict[str, Any]:
    snapshot = _build_stage2_snapshot(
        state=state,
        config=config,
        pool_size=pool_size,
        selected_profiles=selected_profiles,
        current_counts=current_counts,
        event=event,
        last_selection_details=last_selection_details,
    )
    state.stage2_progress_history.append(snapshot)
    return snapshot


def _emit_progress(
    progress_callback: ProgressCallback | None,
    state: State,
    config: Config,
    *,
    pool_size: int,
    selected_profiles: Sequence[Profile],
    current_counts: dict[tuple[str, str], int],
    event: str,
    last_selection_details: dict[str, Any] | None,
) -> None:
    snapshot = _record_progress(
        state,
        config,
        pool_size=pool_size,
        selected_profiles=selected_profiles,
        current_counts=current_counts,
        event=event,
        last_selection_details=last_selection_details,
    )
    if progress_callback is not None:
        progress_callback(dict(snapshot))


def _zero_counts(config: Config) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    for variable_cfg in config.population.variables:
        for value_cfg in variable_cfg.values:
            counts[(variable_cfg.variable, value_cfg.value)] = 0
    return counts


def _infer_selected_count(
    current_counts: dict[tuple[str, str], int],
    config: Config,
) -> int:
    if not config.population.variables:
        return 0
    first_variable = config.population.variables[0]
    return sum(
        current_counts[(first_variable.variable, value_cfg.value)]
        for value_cfg in first_variable.values
    )


def _update_counts(
    counts: dict[tuple[str, str], int],
    profile: Profile,
    config: Config,
) -> None:
    path = _extract_path(profile, config)
    for variable_cfg, value in zip(config.population.variables, path):
        counts[(variable_cfg.variable, value)] += 1


def _extract_path(profile: Profile, config: Config) -> tuple[str, ...]:
    path = tuple(profile.path)
    expected_len = len(config.population.variables)
    if len(path) != expected_len:
        raise ValueError(
            f"Profile path length mismatch. Expected {expected_len}, got {len(path)}."
        )
    return path


def _get_value_config(variable_cfg: VariableConfig, value: str):
    for value_cfg in variable_cfg.values:
        if value_cfg.value == value:
            return value_cfg
    raise KeyError(
        f"Value {value!r} is not defined for variable {variable_cfg.variable!r}."
    )


__all__ = [
    "Stage2SelectorState",
    "advance_selector",
    "create_selector_state",
    "finalise_selector",
    "select",
    "_compute_relevance",
    "_compute_similarity",
    "_compute_redundancy",
    "_compute_delta_l2",
    "_compute_target_counts",
    "_build_stage2_snapshot",
]
