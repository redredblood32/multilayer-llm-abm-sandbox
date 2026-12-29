"""
Loop Controller and Run Sequencer
=============================================================

Purpose:
    Thin sequencing layer for the optimiser runtime.
    Manages three phases: Stage 1 (viability), Stage 2 (MMR), and
    the builder phase (narrative generation).
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from pre_simulation.profile_builder.agents.agent import (
    BatchBuildResult,
    BuilderPathRequest,
)
from pre_simulation.profile_builder.llm.llm_model_capabilities_data_sampler import (
    ASYNC_PROVIDERS,
    BUILDER_REQUEST_PROFILE_CAPACITY,
    HOSTED_BUILDER_CONCURRENCY_MAX,
    normalise_builder_concurrency,
)
from pre_simulation.profile_builder.domain.config import Config
from pre_simulation.profile_builder.domain.constraint_pathspace import CacheWarmer
from pre_simulation.profile_builder.domain.state import (
    BuilderSnapshot,
    Profile,
    Stage1Output,
    State,
)
from pre_simulation.profile_builder.optimization import (
    stage_one_optimizer_algo as stage_one,
)
from pre_simulation.profile_builder.optimization import (
    stage_two_optimizer_algo as stage_two,
)


ProgressCallback = Callable[[dict[str, Any]], None]
CancelCheck = Callable[[], bool]
STAGE1_EXTENSION_STEPS = 50


@dataclass(frozen=True, slots=True)
class BuilderRequestGroup:
    path: tuple[str, ...]
    profile_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class BuilderRequestBatch:
    groups: tuple[BuilderRequestGroup, ...]

    @property
    def profile_count(self) -> int:
        return sum(len(group.profile_indices) for group in self.groups)


@dataclass(slots=True)
class BuilderPhaseState:
    """Tracks progress of the Phase-2 profile builder."""

    source_profiles: list[Profile]
    path_groups: dict[tuple[str, ...], list[int]]
    unique_paths_ordered: list[tuple[str, ...]]
    request_batches: list[BuilderRequestBatch]
    current_path_idx: int = 0
    current_batch_idx: int = 0
    profiles_built: int = 0
    total_to_build: int = 0
    builder_calls: int = 0
    errors: list[dict[str, Any]] = field(default_factory=list)
    profiles_built_by_path: dict[tuple[str, ...], int] = field(default_factory=dict)
    completed: bool = False


@dataclass(slots=True)
class RunController:
    config: Config
    state: State
    agent: Any
    store: Any
    builder_agent: Any | None = None
    builder_llm_descriptor: dict[str, Any] = field(default_factory=dict)
    checkpoint_every: int = 50
    phase: str = "stage1"
    stage2_selector: stage_two.Stage2SelectorState | None = None
    builder_state: BuilderPhaseState | None = None
    completed: bool = False
    save_cache_on_cancel: bool = True
    _stage1_source: str | None = None
    _cache_warmer: CacheWarmer | None = None


@dataclass(slots=True)
class RunAdvanceResult:
    event_kind: str
    snapshot: dict[str, Any] | None
    phase: str
    run_complete: bool


def create_run_controller(
    config: Config,
    agent: Any,
    store: Any,
    *,
    builder_agent: Any | None = None,
    builder_llm_descriptor: dict[str, Any] | None = None,
    checkpoint_every: int = 50,
    resume_run_id: str | None = None,
    load_existing_cache: bool = True,
    initial_pruning_rules: list[Any] | tuple[Any, ...] | None = None,
) -> RunController:
    if resume_run_id and initial_pruning_rules:
        raise ValueError("initial_pruning_rules cannot be applied to a resumed run")
    save_cache_on_cancel = bool(resume_run_id) or bool(load_existing_cache)
    state = _initialise_or_resume(
        config,
        agent,
        store,
        resume_run_id,
        load_existing_cache=load_existing_cache,
    )
    if not resume_run_id:
        for rule in initial_pruning_rules or ():
            state.At.apply_rule(rule)
            state.pruning_log.append(rule)
    phase = "stage1"
    completed = False
    selector_state = None

    if state.stage1_output is not None:
        phase = "completed"
        completed = True
    elif state.termination.terminated and state.termination.needs_mmr and state.Mt > config.population.N:
        phase = "stage2"
        selector_state = stage_two.create_selector_state(state, config)

    cache_warmer = CacheWarmer(state.At) if phase == "stage1" else None

    return RunController(
        config=config,
        state=state,
        agent=agent,
        store=store,
        builder_agent=builder_agent,
        builder_llm_descriptor=_normalise_builder_llm_descriptor(
            builder_llm_descriptor
        ),
        checkpoint_every=int(checkpoint_every),
        phase=phase,
        stage2_selector=selector_state,
        builder_state=None,
        completed=completed,
        save_cache_on_cancel=save_cache_on_cancel,
        _cache_warmer=cache_warmer,
    )


def advance_run(
    controller: RunController,
    *,
    cancel_requested: bool = False,
) -> RunAdvanceResult:
    if controller.completed:
        return RunAdvanceResult(
            event_kind="idle",
            snapshot=None,
            phase=controller.phase,
            run_complete=True,
        )

    if cancel_requested:
        _mark_cancelled(controller.state)
        _checkpoint(controller.state, controller.agent, controller.store, step=controller.state.t)
        if controller.save_cache_on_cancel:
            _save_agent_cache(controller.agent, controller.store)
        controller.phase = "cancelled"
        controller.completed = True
        return RunAdvanceResult(
            event_kind="cancelled",
            snapshot=None,
            phase="cancelled",
            run_complete=True,
        )

    if controller.phase == "builder":
        return _advance_builder(controller)

    if controller.phase == "stage2":
        return _advance_stage_two(controller)

    if controller.phase == "awaiting_stage1_extension":
        return RunAdvanceResult(
            event_kind="stage1_extension_required",
            snapshot=controller.state.snapshot(),
            phase=controller.phase,
            run_complete=False,
        )

    if controller.phase == "stage1_finalizing":
        return _finalise_stage_one_termination(controller, controller.state.snapshot())

    return _advance_stage_one(controller)


def resolve_stage1_budget_extension(
    controller: RunController,
    *,
    accepted: bool,
) -> None:
    """Resolve the UI decision at an eligible Stage 1 budget boundary."""
    if controller.phase != "awaiting_stage1_extension":
        raise RuntimeError("Stage 1 is not awaiting an extension decision.")

    if not accepted:
        controller.phase = "stage1_finalizing"
        return

    state = controller.state
    current_termination = controller.config.termination
    extended_termination = replace(
        current_termination,
        T_max=current_termination.T_max + STAGE1_EXTENSION_STEPS,
    )
    extended_config = replace(controller.config, termination=extended_termination)
    controller.config = extended_config
    state.config = extended_config

    state.termination.terminated = False
    state.termination.termination_reason = None
    state.termination.budget_exhausted = False
    state.termination.t_star = None
    state.stage1_output = None

    controller.phase = "stage1"
    controller._cache_warmer = CacheWarmer(state.At)
    _checkpoint(state, controller.agent, controller.store, step=state.t)


def run(
    config: Config,
    agent: Any,
    store: Any,
    progress_callback: ProgressCallback | None = None,
    stage2_progress_callback: ProgressCallback | None = None,
    builder_progress_callback: ProgressCallback | None = None,
    builder_agent: Any | None = None,
    checkpoint_every: int = 50,
    resume_run_id: str | None = None,
    cancel_check: CancelCheck | None = None,
    load_existing_cache: bool = True,
) -> State:
    save_cache_on_cancel = bool(resume_run_id) or bool(load_existing_cache)
    state = _initialise_or_resume(
        config,
        agent,
        store,
        resume_run_id,
        load_existing_cache=load_existing_cache,
    )
    cache_warmer = CacheWarmer(state.At)

    # --- Phase 1: Stage 1 optimisation loop ---
    while not state.termination.terminated:
        if cancel_check is not None and cancel_check():
            _mark_cancelled(state)
            _checkpoint(state, agent, store, step=state.t)
            if save_cache_on_cancel:
                _save_agent_cache(agent, store)
            cache_warmer.shutdown()
            return state

        stage_one.step(state, config, agent, cache_warmer=cache_warmer)

        if progress_callback is not None:
            progress_callback(state.snapshot())

        if checkpoint_every > 0 and state.t > 0 and (state.t % checkpoint_every == 0):
            _checkpoint(state, agent, store, step=state.t)

    cache_warmer.shutdown()

    _preserve_stage1_pool(state, store)

    # --- Phase 1.5: Stage 2 MMR (if needed) ---
    source = "stage1_success" if state.termination.success else "stage1_failure"
    final_profiles = list(state.Gt)
    state.selected_candidate_indices = tuple(range(len(state.Gt)))

    if state.termination.needs_mmr and state.Mt > config.population.N:
        stage_two.select(
            state,
            config,
            progress_callback=stage2_progress_callback,
        )
        source = "stage2_mmr"
        if state.stage1_output is not None:
            final_profiles = list(state.stage1_output.profiles)

    # --- Phase 2: Builder (if builder_agent provided) ---
    if builder_agent is not None and final_profiles:
        bstate = create_builder_state(final_profiles)
        while not bstate.completed:
            if cancel_check is not None and cancel_check():
                _mark_cancelled(state)
                _checkpoint(state, agent, store, step=state.t)
                if save_cache_on_cancel:
                    _save_agent_cache(agent, store)
                break
            snapshot = advance_builder(bstate, builder_agent, config)
            state.total_builder_calls = bstate.builder_calls
            state.builder_errors = list(bstate.errors)
            if builder_progress_callback is not None:
                builder_progress_callback(snapshot)
        # Write enriched profiles back to Gt
        final_profiles = bstate.source_profiles
        if state.termination.termination_reason == "cancelled":
            return state

    # --- Package output ---
    state.stage1_output = Stage1Output(
        profiles=tuple(final_profiles),
        fit_metrics=state.fit_metrics,
        source=source,
        surplus_pool=None,
        pruning_log=tuple(state.pruning_log),
        total_steps=state.t,
        total_llm_calls=state.total_llm_calls,
        total_builder_calls=state.total_builder_calls,
        stage1_pool=state.stage1_pool,
        selected_candidate_indices=state.selected_candidate_indices,
        stage2_progress_history=tuple(state.stage2_progress_history) or None,
    )

    store.save_run(state)
    _save_agent_cache(agent, store)
    return state


# ---------------------------------------------------------------------------
# Builder phase helpers
# ---------------------------------------------------------------------------

def create_builder_state(profiles: list[Profile]) -> BuilderPhaseState:
    """Group profiles by path and prepare the builder iteration state."""
    path_groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for idx, profile in enumerate(profiles):
        path_groups[profile.path].append(idx)
    unique_paths = list(path_groups.keys())
    normalized_groups = dict(path_groups)
    return BuilderPhaseState(
        source_profiles=profiles,
        path_groups=normalized_groups,
        unique_paths_ordered=unique_paths,
        request_batches=_pack_builder_request_batches(
            normalized_groups,
            unique_paths,
        ),
        total_to_build=len(profiles),
        profiles_built_by_path={path: 0 for path in unique_paths},
    )


def _pack_builder_request_batches(
    path_groups: dict[tuple[str, ...], list[int]],
    unique_paths_ordered: list[tuple[str, ...]],
    *,
    capacity: int = BUILDER_REQUEST_PROFILE_CAPACITY,
) -> list[BuilderRequestBatch]:
    """Greedily pack stable path groups into bounded profile-slot requests."""
    capacity = int(capacity)
    if capacity <= 0:
        raise ValueError("Builder request capacity must be positive.")

    batches: list[BuilderRequestBatch] = []
    active_groups: list[BuilderRequestGroup] = []
    remaining_capacity = capacity
    for path in unique_paths_ordered:
        indices = list(path_groups[path])
        offset = 0
        while offset < len(indices):
            take = min(remaining_capacity, len(indices) - offset)
            active_groups.append(
                BuilderRequestGroup(
                    path=path,
                    profile_indices=tuple(indices[offset:offset + take]),
                )
            )
            offset += take
            remaining_capacity -= take
            if remaining_capacity == 0:
                batches.append(BuilderRequestBatch(groups=tuple(active_groups)))
                active_groups = []
                remaining_capacity = capacity

    if active_groups:
        batches.append(BuilderRequestBatch(groups=tuple(active_groups)))
    return batches


def advance_builder(
    bstate: BuilderPhaseState,
    builder_agent: Any,
    config: Config,
) -> dict[str, Any]:
    """Build ALL profiles for the next path in one LLM call. Returns a snapshot dict."""
    if bstate.completed or bstate.current_path_idx >= len(bstate.unique_paths_ordered):
        bstate.completed = True
        return _builder_snapshot_dict(bstate)

    current_path = bstate.unique_paths_ordered[bstate.current_path_idx]
    indices = bstate.path_groups[current_path]
    count = len(indices)

    batch_result = builder_agent.build_profiles(current_path, config, count=count)
    bstate.builder_calls += 1
    _apply_builder_batch_result(bstate, current_path, indices, batch_result)

    bstate.profiles_built += count
    bstate.profiles_built_by_path[current_path] = count
    bstate.current_path_idx += 1

    if bstate.current_path_idx >= len(bstate.unique_paths_ordered):
        bstate.completed = True

    return _builder_snapshot_dict(bstate)


def _normalise_builder_llm_descriptor(
    descriptor: dict[str, Any] | None,
) -> dict[str, Any]:
    normalized = dict(descriptor or {})
    provider = str(normalized.get("provider") or "").strip().lower()
    concurrency = normalise_builder_concurrency(
        provider,
        normalized.get("concurrent_requests"),
    )
    normalized["provider"] = provider
    normalized["concurrent_requests"] = concurrency
    return normalized


def _apply_builder_batch_result(
    bstate: BuilderPhaseState,
    path: tuple[str, ...],
    indices: list[int],
    batch_result: Any,
) -> None:
    narratives = list(getattr(batch_result, "narratives", []) or [])
    errors = list(getattr(batch_result, "errors", []) or [])
    raw_response = str(getattr(batch_result, "raw_response", "") or "")
    for slot, profile_idx in enumerate(indices):
        profile = bstate.source_profiles[profile_idx]
        error = errors[slot] if slot < len(errors) else ""
        if not error and slot < len(narratives):
            profile.narrative = narratives[slot]
            profile.raw_response = raw_response
        else:
            error = str(error or "Builder returned no result for this profile")
            profile.narrative = {"_builder_error": True, "_error_message": error}
            profile.raw_response = raw_response
            bstate.errors.append({"path": path, "slot": slot, "error": error})


async def _build_one_path_async(
    builder_agent: Any,
    path: tuple[str, ...],
    config: Config,
    count: int,
) -> tuple[Any | None, str]:
    try:
        async_builder = getattr(builder_agent, "build_profiles_async", None)
        if callable(async_builder):
            return await async_builder(path, config, count=count), ""
        result = await asyncio.to_thread(
            builder_agent.build_profiles, path, config, count=count
        )
        return result, ""
    except Exception as exc:
        return None, str(exc)


def _split_packed_batch_result(
    batch: BuilderRequestBatch,
    batch_result: Any,
) -> list[tuple[BuilderRequestGroup, BatchBuildResult, str]]:
    narratives = list(getattr(batch_result, "narratives", []) or [])
    errors = list(getattr(batch_result, "errors", []) or [])
    raw_response = str(getattr(batch_result, "raw_response", "") or "")
    grouped_results: list[tuple[BuilderRequestGroup, BatchBuildResult, str]] = []
    offset = 0
    for group in batch.groups:
        group_count = len(group.profile_indices)
        grouped_results.append((
            group,
            BatchBuildResult(
                narratives=narratives[offset:offset + group_count],
                raw_response=raw_response,
                errors=errors[offset:offset + group_count],
            ),
            "",
        ))
        offset += group_count
    return grouped_results


async def _build_request_batch_async(
    builder_agent: Any,
    batch: BuilderRequestBatch,
    config: Config,
) -> tuple[list[tuple[BuilderRequestGroup, Any | None, str]], int]:
    """Run one packed API request, with a compatibility fallback for old agents."""
    packed_builder = getattr(builder_agent, "build_profile_batch_async", None)
    if callable(packed_builder):
        try:
            result = await packed_builder(
                [
                    BuilderPathRequest(path=group.path, count=len(group.profile_indices))
                    for group in batch.groups
                ],
                config,
            )
        except Exception as exc:
            return [
                (group, None, str(exc))
                for group in batch.groups
            ], 1
        return _split_packed_batch_result(batch, result), 1

    grouped_results: list[tuple[BuilderRequestGroup, Any | None, str]] = []
    for group in batch.groups:
        result, error = await _build_one_path_async(
            builder_agent,
            group.path,
            config,
            len(group.profile_indices),
        )
        grouped_results.append((group, result, error))
    return grouped_results, len(batch.groups)


async def advance_builder_async(
    bstate: BuilderPhaseState,
    builder_agent: Any,
    config: Config,
    *,
    concurrent_requests: int,
) -> dict[str, Any]:
    """Build the next ordered wave of packed profile requests concurrently."""
    if bstate.completed or bstate.current_batch_idx >= len(bstate.request_batches):
        bstate.completed = True
        return _builder_snapshot_dict(bstate)

    start = bstate.current_batch_idx
    end = min(
        start + max(1, min(HOSTED_BUILDER_CONCURRENCY_MAX, int(concurrent_requests))),
        len(bstate.request_batches),
    )
    scheduled = bstate.request_batches[start:end]
    results = await asyncio.gather(*(
        _build_request_batch_async(builder_agent, batch, config)
        for batch in scheduled
    ))

    for grouped_results, call_count in results:
        bstate.builder_calls += call_count
        for group, batch_result, task_error in grouped_results:
            indices = list(group.profile_indices)
            if batch_result is None:
                for slot, profile_idx in enumerate(indices):
                    profile = bstate.source_profiles[profile_idx]
                    profile.narrative = {
                        "_builder_error": True,
                        "_error_message": task_error,
                    }
                    profile.raw_response = task_error
                    bstate.errors.append({
                        "path": group.path,
                        "slot": slot,
                        "error": task_error,
                    })
            else:
                _apply_builder_batch_result(
                    bstate,
                    group.path,
                    indices,
                    batch_result,
                )
            bstate.profiles_built += len(indices)
            bstate.profiles_built_by_path[group.path] = (
                bstate.profiles_built_by_path.get(group.path, 0) + len(indices)
            )

    bstate.current_batch_idx = end
    completed_paths = sum(
        bstate.profiles_built_by_path.get(path, 0) >= len(bstate.path_groups[path])
        for path in bstate.unique_paths_ordered
    )
    bstate.current_path_idx = completed_paths
    if end >= len(bstate.request_batches):
        bstate.completed = True
    return _builder_snapshot_dict(bstate)


def _builder_snapshot_dict(bstate: BuilderPhaseState) -> dict[str, Any]:
    current_path = None
    current_path_count = 0
    if not bstate.completed and bstate.current_path_idx < len(bstate.unique_paths_ordered):
        current_path = bstate.unique_paths_ordered[bstate.current_path_idx]
        current_path_count = len(bstate.path_groups[current_path])

    snap = BuilderSnapshot(
        unique_paths=len(bstate.unique_paths_ordered),
        total_profiles=bstate.total_to_build,
        profiles_built=bstate.profiles_built,
        builder_calls=bstate.builder_calls,
        errors=len(bstate.errors),
        current_path=current_path,
        current_path_count=current_path_count,
        paths_completed=bstate.current_path_idx if not bstate.completed
                        else len(bstate.unique_paths_ordered),
        completed=bstate.completed,
    )
    return {
        "phase": "builder_progress",
        "unique_paths": snap.unique_paths,
        "total_profiles": snap.total_profiles,
        "profiles_built": snap.profiles_built,
        "builder_calls": snap.builder_calls,
        "errors": snap.errors,
        "current_path": snap.current_path,
        "current_path_count": snap.current_path_count,
        "paths_completed": snap.paths_completed,
        "completed": snap.completed,
    }


# ---------------------------------------------------------------------------
# Phase advance logic
# ---------------------------------------------------------------------------

def _advance_stage_one(controller: RunController) -> RunAdvanceResult:
    state = controller.state
    snapshot: dict[str, Any] | None = None

    if not state.termination.terminated:
        stage_one.step(state, controller.config, controller.agent, cache_warmer=controller._cache_warmer)
        snapshot = state.snapshot()
        if controller.checkpoint_every > 0 and state.t > 0 and (state.t % controller.checkpoint_every == 0):
            _checkpoint(state, controller.agent, controller.store, step=state.t)
    else:
        snapshot = state.snapshot()

    if not state.termination.terminated:
        return RunAdvanceResult(
            event_kind="stage1_progress",
            snapshot=snapshot,
            phase="stage1",
            run_complete=False,
        )

    # Stage 1 terminated — shut down background warmer while the controller
    # either awaits a user decision or transitions to its next phase.
    if controller._cache_warmer is not None:
        controller._cache_warmer.shutdown()
        controller._cache_warmer = None

    if _stage_one_extension_is_available(state, controller.config):
        controller.phase = "awaiting_stage1_extension"
        return RunAdvanceResult(
            event_kind="stage1_extension_required",
            snapshot=snapshot,
            phase=controller.phase,
            run_complete=False,
        )

    return _finalise_stage_one_termination(controller, snapshot)


def _stage_one_extension_is_available(state: State, config: Config) -> bool:
    if state.termination.termination_reason != "budget":
        return False
    return (
        state.Mt < config.population.N
        or state.fit_metrics.e_inf > config.termination.epsilon_inf
        or state.fit_metrics.e_1 > config.termination.epsilon_1
    )


def _finalise_stage_one_termination(
    controller: RunController,
    snapshot: dict[str, Any] | None,
) -> RunAdvanceResult:
    state = controller.state
    _preserve_stage1_pool(state, controller.store)
    snapshot = state.stage1_terminal_snapshot

    # Stage 1 terminated — decide next phase
    if state.termination.needs_mmr and state.Mt > controller.config.population.N:
        controller.stage2_selector = stage_two.create_selector_state(state, controller.config)
        controller.phase = "stage2"
        controller._stage1_source = "stage2_mmr"
        return RunAdvanceResult(
            event_kind="stage1_progress",
            snapshot=snapshot,
            phase="stage2",
            run_complete=False,
        )

    # No MMR — transition to builder or complete
    source = "stage1_success" if state.termination.success else "stage1_failure"
    controller._stage1_source = source
    return _transition_to_builder_or_complete(controller, snapshot, source)


def _advance_stage_two(controller: RunController) -> RunAdvanceResult:
    selector_state = controller.stage2_selector
    if selector_state is None:
        selector_state = stage_two.create_selector_state(controller.state, controller.config)
        controller.stage2_selector = selector_state

    snapshot = stage_two.advance_selector(selector_state, controller.state, controller.config)
    if not selector_state.completed:
        return RunAdvanceResult(
            event_kind="stage2_progress",
            snapshot=snapshot,
            phase="stage2",
            run_complete=False,
        )

    stage_two.finalise_selector(selector_state, controller.state, controller.config)
    controller._stage1_source = "stage2_mmr"
    return _transition_to_builder_or_complete(controller, snapshot, "stage2_mmr")


def _advance_builder(controller: RunController) -> RunAdvanceResult:
    bstate = controller.builder_state
    if bstate is None or bstate.completed:
        _finalise_builder(controller)
        _complete_run(controller)
        return RunAdvanceResult(
            event_kind="completed",
            snapshot=None,
            phase="completed",
            run_complete=True,
        )

    concurrency = int(
        controller.builder_llm_descriptor.get("concurrent_requests", 1) or 1
    )
    provider = str(
        controller.builder_llm_descriptor.get("provider") or ""
    ).strip().lower()
    if provider in ASYNC_PROVIDERS:
        snapshot = asyncio.run(
            advance_builder_async(
                bstate,
                controller.builder_agent,
                controller.config,
                concurrent_requests=concurrency,
            )
        )
    else:
        snapshot = advance_builder(bstate, controller.builder_agent, controller.config)
    controller.state.total_builder_calls = bstate.builder_calls
    controller.state.builder_errors = list(bstate.errors)

    if bstate.completed:
        _finalise_builder(controller)
        _complete_run(controller)
        return RunAdvanceResult(
            event_kind="completed",
            snapshot=snapshot,
            phase="completed",
            run_complete=True,
        )

    return RunAdvanceResult(
        event_kind="builder_progress",
        snapshot=snapshot,
        phase="builder",
        run_complete=False,
    )


def _transition_to_builder_or_complete(
    controller: RunController,
    snapshot: dict[str, Any] | None,
    source: str,
) -> RunAdvanceResult:
    """After stage1/stage2 ends, either start builder phase or complete."""
    if controller.state.selected_candidate_indices is None:
        controller.state.selected_candidate_indices = tuple(range(len(controller.state.Gt)))
    if controller.builder_agent is not None:
        # Gather profiles to build narratives for
        if controller.state.stage1_output is not None:
            profiles = list(controller.state.stage1_output.profiles)
        else:
            profiles = list(controller.state.Gt)

        controller.builder_state = create_builder_state(profiles)
        controller.phase = "builder"
        return RunAdvanceResult(
            event_kind="builder_started",
            snapshot=snapshot,
            phase="builder",
            run_complete=False,
        )

    # No builder agent — package output and complete immediately
    _package_output(controller.state, source)
    _complete_run(controller)
    return RunAdvanceResult(
        event_kind="completed",
        snapshot=snapshot,
        phase="completed",
        run_complete=True,
    )


def _finalise_builder(controller: RunController) -> None:
    """Create Stage1Output from builder-enriched profiles."""
    bstate = controller.builder_state
    source = controller._stage1_source or "stage1_success"

    if bstate is not None:
        profiles = tuple(bstate.source_profiles)
    elif controller.state.stage1_output is not None:
        profiles = controller.state.stage1_output.profiles
    else:
        profiles = tuple(controller.state.Gt)

    controller.state.stage1_output = Stage1Output(
        profiles=profiles,
        fit_metrics=controller.state.fit_metrics,
        source=source,
        surplus_pool=None,
        pruning_log=tuple(controller.state.pruning_log),
        total_steps=controller.state.t,
        total_llm_calls=controller.state.total_llm_calls,
        total_builder_calls=controller.state.total_builder_calls,
        stage2_progress_history=tuple(controller.state.stage2_progress_history) if controller.state.stage2_progress_history else None,
        stage1_pool=controller.state.stage1_pool,
        selected_candidate_indices=controller.state.selected_candidate_indices,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _initialise_or_resume(
    config: Config,
    agent: Any,
    store: Any,
    resume_run_id: str | None,
    *,
    load_existing_cache: bool = True,
) -> State:
    if resume_run_id:
        checkpoint = store.load_checkpoint(resume_run_id)
        if checkpoint is None:
            raise FileNotFoundError(f"No checkpoint found for run_id '{resume_run_id}'.")

        state, cache_payload = checkpoint
        if state.config != config:
            raise ValueError("Checkpoint config does not match the supplied config.")
        _restore_agent_cache(agent, cache_payload)
        return state

    state = State.initialise(config)
    if load_existing_cache:
        if hasattr(agent, "load_cache") and callable(agent.load_cache):
            agent.load_cache(store)
    else:
        _clear_agent_cache(agent)
    return state


def _clear_agent_cache(agent: Any) -> None:
    cache = getattr(agent, "cache", None)
    if cache is not None:
        if hasattr(cache, "clear") and callable(cache.clear):
            cache.clear()
            return
        if hasattr(cache, "load_dict") and callable(cache.load_dict):
            cache.load_dict({})
            return
    if hasattr(agent, "load_cache_dict") and callable(agent.load_cache_dict):
        agent.load_cache_dict({})


def _restore_agent_cache(agent: Any, cache_payload: Any) -> None:
    cache = getattr(agent, "cache", None)
    if cache is not None and hasattr(cache, "load_dict") and callable(cache.load_dict):
        cache.load_dict(cache_payload if isinstance(cache_payload, dict) else {})
        return

    if hasattr(agent, "load_cache_dict") and callable(agent.load_cache_dict):
        agent.load_cache_dict(cache_payload if isinstance(cache_payload, dict) else {})


def _save_agent_cache(agent: Any, store: Any) -> None:
    if hasattr(agent, "save_cache") and callable(agent.save_cache):
        agent.save_cache(store)


def _checkpoint(state: State, agent: Any, store: Any, step: int) -> None:
    cache_payload = _get_agent_cache_payload(agent)
    store.save_checkpoint(state, cache_payload, step)


def _get_agent_cache_payload(agent: Any) -> dict[Any, Any]:
    if hasattr(agent, "dump_cache_dict") and callable(agent.dump_cache_dict):
        dumped = agent.dump_cache_dict()
        if isinstance(dumped, dict):
            return dumped

    cache = getattr(agent, "cache", None)
    if cache is not None and hasattr(cache, "dump_dict") and callable(cache.dump_dict):
        dumped = cache.dump_dict()
        if isinstance(dumped, dict):
            return dumped
    return {}


def _mark_cancelled(state: State) -> None:
    state.termination.terminated = True
    state.termination.termination_reason = "cancelled"
    state.termination.t_star = state.t


def _complete_run(controller: RunController) -> None:
    controller.store.save_run(controller.state)
    _save_agent_cache(controller.agent, controller.store)
    controller.phase = "completed"
    controller.completed = True


def _package_output(state: State, source: str) -> None:
    """Create Stage1Output from current state (no builder phase)."""
    state.stage1_output = Stage1Output(
        profiles=(state.stage1_output.profiles if source == "stage2_mmr" and state.stage1_output is not None else tuple(state.Gt)),
        fit_metrics=state.fit_metrics,
        source=source,
        surplus_pool=None,
        pruning_log=tuple(state.pruning_log),
        total_steps=state.t,
        total_llm_calls=state.total_llm_calls,
        total_builder_calls=state.total_builder_calls,
        stage1_pool=state.stage1_pool,
        selected_candidate_indices=state.selected_candidate_indices,
        stage2_progress_history=tuple(state.stage2_progress_history) or None,
    )


def _preserve_stage1_pool(state: State, store: Any) -> None:
    state.capture_stage1_pool()
    # Persist at the boundary, independently of periodic runtime checkpoints.
    save_pool = getattr(store, "save_stage1_pool", None)
    if callable(save_pool):
        save_pool(state)


def _package_failure_output(state: State) -> None:
    _package_output(state, "stage1_failure")


__all__ = [
    "BuilderPhaseState",
    "RunAdvanceResult",
    "RunController",
    "STAGE1_EXTENSION_STEPS",
    "advance_builder",
    "advance_builder_async",
    "advance_run",
    "create_builder_state",
    "create_run_controller",
    "resolve_stage1_budget_extension",
    "run",
]
