"""
Single Step of the Stage 1 Generation Loop
============================================================

Purpose:
    Executes one complete iteration of the Stage 1 generation loop.
    The orchestrator calls this repeatedly. Each call:
    recompute weights -> sample one path -> send to LLM -> process result
    -> check termination.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from typing import Protocol, runtime_checkable

from pre_simulation.profile_builder.domain.config import Config
from pre_simulation.profile_builder.domain.constraint_pathspace import CacheWarmer
from pre_simulation.profile_builder.domain.state import (
    PruningRule,
    Profile,
    Stage1Output,
    State,
)
from pre_simulation.profile_builder.optimization import engine


@runtime_checkable
class EvalResultProtocol(Protocol):
    accepted: bool
    profile: Profile | None
    rule: PruningRule | None
    raw_response: str | None
    from_cache: bool


@runtime_checkable
class AgentProtocol(Protocol):
    def evaluate(self, path: tuple[str, ...], config: Config) -> EvalResultProtocol:
        ...


def step(
    state: State,
    config: Config,
    agent: AgentProtocol,
    cache_warmer: CacheWarmer | None = None,
) -> None:
    """
    Execute one complete Stage-1 optimiser step.

    Mutates `state` in place. Returns nothing.

    If *cache_warmer* is provided, the count-cache DP is pre-computed in
    a background thread while the LLM call blocks on network I/O.
    """
    if state.termination.terminated:
        return

    completed_steps = state.t + 1

    if not state.At:
        state.termination.infeasible = True
        state.termination.terminated = True
        state.termination.termination_reason = "alive_set_empty"
        state.termination.t_star = completed_steps
        return

    if cache_warmer is not None:
        cache_warmer.wait()

    engine.compute_gaps(state, config)
    engine.compute_value_weights(state, config)
    state.prepared_alive_query = None
    engine.compute_path_weights(state, config)
    engine.compute_realised_proportions(state, config)
    engine.compute_steering_intensity(state, config)
    engine.build_sampling_distribution(state, config)
    engine.check_degeneracy(state, config)

    candidate_path = engine.sample_path(state, config)
    result = agent.evaluate(candidate_path, config)
    _update_agent_accounting(state, result)

    if result.accepted:
        _apply_accept(state, config, candidate_path, result)
    else:
        _apply_rejection(state, config, candidate_path, result)
        if cache_warmer is not None:
            cache_warmer.warm_after_rule_added()
    state.prepared_alive_query = None

    engine.compute_gaps(state, config)
    engine.compute_realised_proportions(state, config)
    state.fit_metrics = engine.compute_fit_metrics(state, config)
    engine.evaluate_termination(state, config)
    _package_terminal_output(state)

    state.t += 1


def _apply_accept(
    state: State,
    config: Config,
    candidate_path: tuple[str, ...],
    result: EvalResultProtocol,
) -> None:
    if result.profile is not None:
        profile = result.profile
        if profile.path != candidate_path or profile.step_accepted != state.t:
            profile = replace(profile, path=candidate_path, step_accepted=state.t)
    else:
        # Viability-only mode: create stub profile (no narrative).
        profile = Profile(
            path=candidate_path,
            narrative={},
            raw_response=result.raw_response or "",
            step_accepted=state.t,
        )

    state.Gt.append(profile)
    state.Mt += 1

    for variable_cfg, value in zip(config.population.variables, candidate_path):
        key = (variable_cfg.variable, value)
        state.nt[key] = state.nt.get(key, 0) + 1


def _apply_rejection(
    state: State,
    config: Config,
    candidate_path: tuple[str, ...],
    result: EvalResultProtocol,
) -> None:
    rule = _normalise_rule(result.rule, candidate_path, state.t)
 
    if rule is None or not rule.assignments:
        state.At.discard_path(candidate_path)
        return

    state.pruning_log.append(rule)
    state.At.apply_rule(rule)


def _update_agent_accounting(state: State, result: EvalResultProtocol) -> None:
    if result.from_cache:
        state.cache_hits += 1
    else:
        state.total_llm_calls += 1


def _normalise_rule(
    rule: PruningRule | None,
    candidate_path: tuple[str, ...],
    step_found: int,
) -> PruningRule | None:
    if rule is None:
        return None

    source_path = rule.source_path if rule.source_path is not None else candidate_path
    resolved_step = rule.step_found if rule.step_found is not None else step_found
    return replace(rule, source_path=source_path, step_found=resolved_step)


def _package_terminal_output(state: State) -> None:
    if not state.termination.terminated or state.stage1_output is not None:
        return
    if state.termination.needs_mmr and state.Mt > state.config.population.N:
        return

    source = "stage1_success" if state.termination.success else "stage1_failure"
    state.stage1_output = Stage1Output(
        profiles=tuple(state.Gt),
        fit_metrics=state.fit_metrics,
        source=source,
        surplus_pool=None,
        pruning_log=tuple(state.pruning_log),
        total_steps=state.t + 1,
        total_llm_calls=state.total_llm_calls,
        total_builder_calls=state.total_builder_calls,
        stage2_progress_history=tuple(state.stage2_progress_history) if state.stage2_progress_history else None,
    )


def speculative_step(
    state: State,
    config: Config,
    agent: AgentProtocol,
    executor: ThreadPoolExecutor,
    k: int = 4,
    cache_warmer: CacheWarmer | None = None,
) -> int:
    """Execute up to *k* evaluations in parallel using speculative sampling.

    Samples *k* candidate paths, submits them all to *executor* for LLM
    evaluation simultaneously, and processes results as they arrive.
    Paths invalidated by a rejection rule applied from an earlier result
    are silently discarded.

    Returns the number of results that were actually applied (accepted or
    rejected).  Mutates *state* in place.
    """
    if state.termination.terminated:
        return 0

    completed_steps = state.t + 1

    if not state.At:
        state.termination.infeasible = True
        state.termination.terminated = True
        state.termination.termination_reason = "alive_set_empty"
        state.termination.t_star = completed_steps
        return 0

    if cache_warmer is not None:
        cache_warmer.wait()

    engine.compute_gaps(state, config)
    engine.compute_value_weights(state, config)
    engine.compute_path_weights(state, config)
    engine.compute_realised_proportions(state, config)
    engine.compute_steering_intensity(state, config)
    engine.build_sampling_distribution(state, config)
    engine.check_degeneracy(state, config)

    # --- Sample k distinct candidates ---
    seen: set[tuple[str, ...]] = set()
    candidates: list[tuple[str, ...]] = []
    for _ in range(k * 2):
        if len(candidates) >= k:
            break
        path = engine.sample_path(state, config)
        if path not in seen:
            seen.add(path)
            candidates.append(path)

    if not candidates:
        return 0

    # --- Submit all to executor ---
    futures = {
        executor.submit(agent.evaluate, path, config): path
        for path in candidates
    }

    # --- Process results in completion order ---
    applied = 0
    for future in as_completed(futures):
        path = futures[future]
        try:
            result = future.result()
        except Exception:
            continue

        if not state.At.contains(path):
            continue

        _update_agent_accounting(state, result)

        if result.accepted:
            _apply_accept(state, config, path, result)
        else:
            _apply_rejection(state, config, path, result)
            if cache_warmer is not None:
                cache_warmer.warm_after_rule_added()

        applied += 1
        state.t += 1

    # --- Post-batch bookkeeping ---
    engine.compute_gaps(state, config)
    engine.compute_realised_proportions(state, config)
    state.fit_metrics = engine.compute_fit_metrics(state, config)
    engine.evaluate_termination(state, config)
    _package_terminal_output(state)

    return applied


__all__ = ["step", "speculative_step"]
