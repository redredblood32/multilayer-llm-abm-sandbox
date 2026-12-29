"""
engine.py — Pure Mathematical Computation
===========================================

Purpose:
    All formulas from the optimiser specification live here. Every function
    is pure-ish in the sense intended by the docstring: it reads config/state,
    computes diagnostics and distributions, and only mutates the specific
    runtime fields that belong to the maths layer. No LLM calls, no store IO.
"""

from __future__ import annotations

import math
import random
from types import SimpleNamespace
from typing import Any, Iterable

from pre_simulation.profile_builder.domain.config import (
    Config,
    ValueConfig,
    VariableConfig,
)
from pre_simulation.profile_builder.domain.state import FitMetrics, State


def iter_value_configs(config: Config) -> Iterable[tuple[VariableConfig, ValueConfig]]:
    for variable_cfg in config.population.variables:
        for value_cfg in variable_cfg.values:
            yield variable_cfg, value_cfg


def compute_gaps(state: State, config: Config) -> None:
    for variable_cfg, value_cfg in iter_value_configs(config):
        key = (variable_cfg.variable, value_cfg.value)
        target_count = value_cfg.target_count
        realised_count = state.nt.get(key, 0)
        deficit = target_count - realised_count
        normaliser = max(target_count, 1)
        z_value = deficit / normaliser

        state.dt[key] = deficit
        state.zt[key] = z_value
        state.ut[key] = max(z_value, 0.0)
        state.ot[key] = max(-z_value, 0.0)


def compute_value_weights(state: State, config: Config) -> None:
    eta = config.steering.eta
    kappa = config.steering.kappa

    for variable_cfg, value_cfg in iter_value_configs(config):
        key = (variable_cfg.variable, value_cfg.value)
        if state.recovery.in_recovery:
            state.value_weights[key] = 1.0
            continue
        exponent = (eta * state.ut.get(key, 0.0)) - (kappa * state.ot.get(key, 0.0))
        state.value_weights[key] = math.exp(exponent)


def compute_path_weights(state: State, config: Config) -> None:
    state.path_weights.clear()
    state.proposal_probs.clear()

    if not state.At:
        state.weighted_mass_total = 0.0
        state.weighted_mass_sq_total = 0.0
        state.log_weighted_mass_total = float("-inf")
        state.log_weighted_mass_sq_total = float("-inf")
        return

    if hasattr(state.At, "prepare"):
        prepared = prepare_alive_query(state, config, need_support=False, need_masses=True)
        state.log_weighted_mass_total = prepared.log_weighted_mass_total
        state.log_weighted_mass_sq_total = prepared.log_weighted_mass_sq_total
        state.weighted_mass_total = _safe_exp(prepared.log_weighted_mass_total)
        state.weighted_mass_sq_total = _safe_exp(prepared.log_weighted_mass_sq_total)
        return

    log_total = state.At.log_total_weight_mass(state.value_weights, power=1)
    log_sq_total = state.At.log_total_weight_mass(state.value_weights, power=2)
    state.log_weighted_mass_total = log_total
    state.log_weighted_mass_sq_total = log_sq_total
    state.weighted_mass_total = _safe_exp(log_total)
    state.weighted_mass_sq_total = _safe_exp(log_sq_total)


def compute_realised_proportions(state: State, config: Config) -> None:
    if state.Mt <= 0:
        for variable_cfg, value_cfg in iter_value_configs(config):
            state.tau_hat_t[(variable_cfg.variable, value_cfg.value)] = 0.0
        return

    denominator = float(state.Mt)
    for variable_cfg, value_cfg in iter_value_configs(config):
        key = (variable_cfg.variable, value_cfg.value)
        state.tau_hat_t[key] = state.nt.get(key, 0) / denominator


def compute_steering_intensity(state: State, config: Config) -> None:
    if state.Mt <= 0 or state.recovery.in_recovery:
        state.R_t = 0.0
        state.lambda_t = 0.0
        return

    variable_totals: list[float] = []
    for variable_cfg in config.population.variables:
        variable_overfill = 0.0
        for value_cfg in variable_cfg.values:
            key = (variable_cfg.variable, value_cfg.value)
            realised = state.tau_hat_t.get(key, 0.0)
            target = value_cfg.target_proportion
            tolerance = value_cfg.steering_tolerance
            variable_overfill += max(realised - target - tolerance, 0.0)
        variable_totals.append(variable_overfill)

    if not variable_totals:
        state.R_t = 0.0
        state.lambda_t = 0.0
        return

    state.R_t = sum(variable_totals) / len(config.population.variables)
    state.lambda_t = max(0.0, min(1.0, 1.0 - math.exp(-config.steering.alpha * state.R_t)))


def build_sampling_distribution(state: State, config: Config) -> None:
    del config
    state.proposal_probs.clear()


def compute_ess(state: State) -> float:
    if not state.At:
        return 0.0
    if state.log_weighted_mass_total == float("-inf") or state.log_weighted_mass_sq_total == float("-inf"):
        return 0.0

    log_ess = (2.0 * state.log_weighted_mass_total) - state.log_weighted_mass_sq_total
    if not math.isfinite(log_ess):
        return 0.0

    if state.prepared_alive_query is not None and state.prepared_alive_query.root_node_id == state.At._root_node_id:
        alive_count = float(state.prepared_alive_query.alive_count)
    else:
        alive_count = float(state.At.alive_count())
    ess = math.exp(min(log_ess, math.log(max(alive_count, 1.0))))
    return min(ess, alive_count)


def check_degeneracy(state: State, config: Config) -> None:
    if hasattr(state.At, "prepare"):
        prepared = prepare_alive_query(state, config, need_support=False, need_masses=True)
        alive_count = float(prepared.alive_count)
    else:
        alive_count = float(state.At.alive_count())
    if alive_count == 0:
        state.recovery.ess = 0.0
        state.recovery.rho = 0.0
        return

    ess = compute_ess(state)
    rho = ess / alive_count if alive_count else 0.0
    state.recovery.ess = ess
    state.recovery.rho = rho

    if state.recovery.in_recovery:
        state.lambda_t = 0.0
        state.R_t = 0.0
        _set_uniform_distribution(state)
        if state.recovery.recovery_steps_left > 0:
            state.recovery.recovery_steps_left -= 1
        if state.recovery.recovery_steps_left <= 0:
            state.recovery.in_recovery = False
            state.recovery.degeneracy_counter = 0
        return

    if rho < config.degeneracy.rho_min:
        state.recovery.degeneracy_counter += 1
    else:
        state.recovery.degeneracy_counter = 0

    if state.recovery.degeneracy_counter >= config.degeneracy.L_deg:
        state.recovery.in_recovery = True
        state.recovery.recovery_steps_left = config.degeneracy.L_reset
        state.recovery.degeneracy_counter = 0
        state.lambda_t = 0.0
        state.R_t = 0.0
        _set_uniform_distribution(state)


def sample_path(state: State, config: Config) -> tuple[str, ...]:
    if not state.At:
        raise ValueError("Cannot sample from an empty alive set.")

    lambda_t = 0.0 if state.recovery.in_recovery else state.lambda_t
    if hasattr(state.At, "prepare"):
        prepared = prepare_alive_query(state, config, need_support=False, need_masses=True)
        return prepared.sample(lambda_t, random)

    return state.At.sample_proposal(
        lambda_t,
        state.value_weights,
        random,
        beta=config.steering.beta,
    )


def compute_fit_metrics(state: State, config: Config) -> FitMetrics:
    total_values = 0
    max_prop_error = 0.0
    sum_prop_error = 0.0
    max_count_error = 0

    for variable_cfg, value_cfg in iter_value_configs(config):
        key = (variable_cfg.variable, value_cfg.value)
        realised_prop = state.tau_hat_t.get(key, 0.0)
        prop_error = abs(realised_prop - value_cfg.target_proportion)
        count_error = abs(state.nt.get(key, 0) - value_cfg.target_count)

        total_values += 1
        max_prop_error = max(max_prop_error, prop_error)
        sum_prop_error += prop_error
        max_count_error = max(max_count_error, count_error)

    state.B_t = min(state.B_t, max_prop_error)
    return FitMetrics(
        e_inf=max_prop_error,
        e_1=(sum_prop_error / total_values) if total_values else 0.0,
        e_count=max_count_error,
    )


def check_success(state: State, config: Config) -> bool:
    if state.Mt != config.population.N:
        return False
    if state.fit_metrics.e_inf > config.termination.epsilon_inf:
        return False
    if state.fit_metrics.e_1 > config.termination.epsilon_1:
        return False
    if (
        _uses_strict_counts(config)
        and config.termination.delta_inf is not None
        and state.fit_metrics.e_count > config.termination.delta_inf
    ):
        return False
    return True


def check_surplus_ready(state: State, config: Config) -> bool:
    """Return True when a surplus pool is ready to pass into Stage 2."""
    if not state.termination.needs_mmr:
        return False

    if state.Mt <= config.population.N:
        return False

    if state.fit_metrics.e_inf > config.termination.epsilon_inf:
        return False

    if state.fit_metrics.e_1 > config.termination.epsilon_1:
        return False

    return True









def compute_alive_support(state: State, config: Config) -> None:
    if hasattr(state.At, "prepare"):
        prepared = prepare_alive_query(state, config, need_support=True, need_masses=False)
        state.support_t = dict(prepared.support_counts or {})
        return

    del config
    state.support_t = state.At.compute_support_counts()


def prepare_alive_query(
    state: State,
    config: Config,
    *,
    need_support: bool,
    need_masses: bool,
) -> Any:
    query = state.prepared_alive_query
    if (
        query is not None
        and hasattr(state.At, "_root_node_id")
        and query.root_node_id == state.At._root_node_id
        and query.beta == float(config.steering.beta)
        and (not need_masses or getattr(query, "has_masses", False))
        and (not need_support or query.support_counts is not None)
    ):
        return query

    if not hasattr(state.At, "prepare"):
        query = SimpleNamespace(
            root_node_id=id(state.At),
            beta=float(config.steering.beta),
            has_masses=False,
            support_counts=None,
            alive_count=state.At.alive_count(),
        )
        state.prepared_alive_query = query
        return query

    query = state.At.prepare(
        state.value_weights,
        beta=config.steering.beta,
        need_support=need_support,
        need_masses=need_masses,
    )
    state.prepared_alive_query = query
    return query


def check_infeasibility(state: State, config: Config) -> bool:
    if state.Mt >= config.population.N:
        return False

    compute_alive_support(state, config)

    for variable_cfg, value_cfg in iter_value_configs(config):
        key = (variable_cfg.variable, value_cfg.value)
        deficit = state.dt.get(key, 0)
        if (
            value_cfg.final_count_tolerance is not None
            and deficit > value_cfg.final_count_tolerance
            and state.support_t.get(key, 0) <= 0
        ):
            return True

    remaining_slots = config.population.N - state.Mt
    for variable_cfg in config.population.variables:
        overload = 0
        for value_cfg in variable_cfg.values:
            key = (variable_cfg.variable, value_cfg.value)
            if value_cfg.final_count_tolerance is None:
                continue
            overload += max(state.dt.get(key, 0) - value_cfg.final_count_tolerance, 0)
        if overload > remaining_slots:
            return True

    return False


def total_shortage_mass(state: State, config: Config) -> float:
    total = 0.0
    for variable_cfg, value_cfg in iter_value_configs(config):
        key = (variable_cfg.variable, value_cfg.value)
        total += max(float(state.dt.get(key, 0)), 0.0)
    return total


def check_stall(state: State, config: Config) -> bool:
    lookback = config.termination.lookback_L

    state.stall.best_e_inf_history.append(state.B_t)
    state.stall.shortage_history.append(total_shortage_mass(state, config))

    max_len = lookback + 1
    if len(state.stall.best_e_inf_history) > max_len:
        state.stall.best_e_inf_history.pop(0)
    if len(state.stall.shortage_history) > max_len:
        state.stall.shortage_history.pop(0)

    if len(state.stall.best_e_inf_history) < max_len:
        return False

    best_improvement = (
        state.stall.best_e_inf_history[0] - state.stall.best_e_inf_history[-1]
    )
    shortage_improvement = state.stall.shortage_history[0] - state.stall.shortage_history[-1]

    return (
        best_improvement < config.termination.epsilon_stall
        and shortage_improvement < config.termination.epsilon_S
    )


def evaluate_termination(state: State, config: Config) -> None:
    if state.termination.terminated:
        return

    completed_steps = state.t + 1

    if check_success(state, config):
        state.termination.success = True
        state.termination.terminated = True
        state.termination.termination_reason = "success"
        state.termination.t_star = completed_steps
        return

    if state.Mt == config.population.N and state.termination.t_N is None:
        state.termination.t_N = completed_steps
        state.termination.needs_mmr = True
        _reset_stall_tracking(state)
        return

    if check_surplus_ready(state, config):
        state.termination.terminated = True
        state.termination.termination_reason = "surplus_ready"
        state.termination.t_star = completed_steps
        return





    

    if not state.At:
        state.termination.infeasible = True
        state.termination.terminated = True
        state.termination.termination_reason = "alive_set_empty"
        state.termination.t_star = completed_steps
        return

    if completed_steps >= config.termination.T_max:
        state.termination.budget_exhausted = True
        state.termination.terminated = True
        state.termination.termination_reason = "budget"
        state.termination.t_star = completed_steps
        return

    if state.Mt <= config.population.N:
        if _uses_strict_counts(config) and check_infeasibility(state, config):
            state.termination.infeasible = True
            state.termination.terminated = True
            state.termination.termination_reason = "infeasible"
            state.termination.t_star = completed_steps
        return

    if check_stall(state, config):
        state.termination.stalled = True
        state.termination.terminated = True
        state.termination.termination_reason = "stall"
        state.termination.t_star = completed_steps


def _uses_strict_counts(config: Config) -> bool:
    return config.mode == "strict_counts"


def _reset_stall_tracking(state: State) -> None:
    state.stall.best_e_inf_history.clear()
    state.stall.shortage_history.clear()


def _renormalise_distribution(distribution: dict[tuple[str, ...], float]) -> None:
    if not distribution:
        return

    total = sum(distribution.values())
    if total <= 0.0 or not math.isfinite(total):
        uniform_mass = 1.0 / len(distribution)
        for key in distribution:
            distribution[key] = uniform_mass
        return

    for key in distribution:
        distribution[key] /= total


def _set_uniform_distribution(state: State) -> None:
    if not state.At:
        state.path_weights.clear()
        state.proposal_probs.clear()
        state.weighted_mass_total = 0.0
        state.weighted_mass_sq_total = 0.0
        state.log_weighted_mass_total = float("-inf")
        state.log_weighted_mass_sq_total = float("-inf")
        return

    alive_count = float(state.At.alive_count())
    state.path_weights.clear()
    state.proposal_probs.clear()
    state.weighted_mass_total = alive_count
    state.weighted_mass_sq_total = alive_count
    state.log_weighted_mass_total = math.log(max(alive_count, 1.0))
    state.log_weighted_mass_sq_total = math.log(max(alive_count, 1.0))
    for key in list(state.value_weights):
        state.value_weights[key] = 1.0


def _safe_exp(log_value: float) -> float:
    if log_value == float("-inf"):
        return 0.0
    max_log = math.log(float.fromhex("0x1.fffffffffffffp1023"))
    if log_value >= max_log:
        return float("inf")
    return math.exp(log_value)


__all__ = [
    "build_sampling_distribution",
    "check_degeneracy",
    "check_infeasibility",
    "check_stall",
    "check_success",
    "compute_alive_support",
    "compute_ess",
    "compute_fit_metrics",
    "compute_gaps",
    "compute_path_weights",
    "compute_realised_proportions",
    "compute_steering_intensity",
    "compute_value_weights",
    "evaluate_termination",
    "iter_value_configs",
    "sample_path",
    "total_shortage_mass",
]
