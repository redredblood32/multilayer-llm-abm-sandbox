"""
state.py — Mutable Run State and Output Containers
====================================================

Purpose:
    The single mutable object that tracks everything about the current run.
    Passed by reference through the system — stage_one mutates it each step,
    the orchestrator reads it for progress and termination, store persists it.

    Also defines the output container dataclasses (Stage1Output) and the
    Profile type that carries both the categorical path and the LLM-generated
    narrative together.

Dataclasses Defined Here:

    Profile:
        The unified output object. Every accepted item in Gt is one of these.
        Fields:
            - path: tuple[str, ...]
                The categorical assignment, e.g. (age=25-34, gender=F, ...).
                Used by engine for counting, by MMR for similarity scoring,
                and by all optimiser math. This is the only field the optimiser
                reads — the narrative is invisible to the math layer.
            - narrative: dict
                The LLM-generated rich profile — name, backstory, behavioural
                details. Schema depends on the domain. Opaque to the optimiser.
            - raw_response: str
                The full LLM response that produced this profile.
                Kept for debugging and auditing.
            - step_accepted: int
                Which optimisation step this profile was accepted at.
                Useful for understanding the run trajectory.

    Stage1Output:
        Frozen container for everything the optimiser produced. Created once
        when optimisation completes (either at Stage 1 success or after
        Stage 2 MMR selection). Never mutated after creation.
        Fields:
            - profiles: list[Profile]
                The final N deliverable profiles — categorical paths with
                narratives already built inline during the optimisation loop.
            - fit_metrics: FitMetrics
                Final E∞ (worst-case proportional error), E1 (average error),
                E(c) (max count deviation).
            - source: str
                "stage1_success" if optimiser met tolerances at Mt=N,
                "stage2_mmr" if MMR recovery was used,
                or "stage1_failure" for an underfilled terminal run.
            - surplus_pool: list[Profile] | None
                If Stage 2 ran, the full surplus pool before MMR selection.
                None if Stage 1 succeeded directly. Useful for auditing.
            - pruning_log: list[Rule]
                All infeasibility rules discovered during the run.
                Valuable domain knowledge.
            - total_steps: int
                Total optimisation steps executed.
            - total_llm_calls: int
                Actual LLM calls made (excluding cache hits). The cost metric.

    State:
        The live mutable run object. Three layers:

        Layer 1 — Live optimisation fields (mutated every step):
            - alive_space: PathSpace — the alive set, starts as Ω, shrinks via pruning.
            - Gt: list[Profile] — all accepted profiles so far. Note: these are
              full Profile objects (path + narrative), not raw paths.
            - nt: dict[str, int] — current count per value nt(v).
            - t: int — step counter.
            - Mt: int — number of accepted profiles, tracked for fast access.
            - lambda_t: float — current steering intensity (0=explore, ~1=steer).
            - weights: ndarray — normalised path weight distribution W̃t.
            - Bt: float — best-so-far maximum marginal error (for stall detection).
            - degeneracy_counter: int — consecutive low-ESS steps.
            - in_recovery: bool — True if steering suppressed during reset.
            - fit_metrics: FitMetrics — latest E∞, E1, E(c).

        Layer 2 — Termination flags:
            - terminated: bool — True when any stopping condition fires.
            - termination_reason: str | None — "success"/"infeasible"/"stall"/"budget".
            - needs_mmr: bool — True if Mt ≥ N but fit check failed.

        Layer 3 — Output container (populated after optimisation):
            - stage1_output: Stage1Output | None — populated when done.

Key Methods:
    - State.initialise(config) → State:
        Builds an implicit A0=Ω, Gt=[], nt=zeroes, t=0, output=None, all flags=False.
    - state.snapshot() → dict:
        Serialisable copy of current progress (step, Mt, E∞, λt, alive set size).
        Used by orchestrator to feed UI progress updates without exposing
        mutable internal references.

Design Rules:
    - The optimiser only ever reads profile.path from items in Gt.
      The narrative fields are carried through but never examined by
      engine, stage_one, or stage_two.
    - Change the narrative schema and zero optimiser code is affected.
    - State is NOT responsible for persistence — that's store.py's job.
    - State is NOT responsible for caching — that lives with agent.py.

Dependencies:
    - config.py (for initialisation)
    - constraint_pathspace.py (the live set of candidate paths)

Mutated By:
    - The Stage 1 optimiser updates counts, Gt, the live set and flags.
    - Stage 2 records the MMR selection in stage1_output.

Read By:
    - The run orchestrator checks termination and reports progress.
    - store.py (persistence)
    - ui.py (display via snapshot)
"""

from __future__ import annotations

from copy import deepcopy

from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .constraint_pathspace import (
    ConstraintPathSpace,
    PreparedConstraintPathQuery,
)


@dataclass(slots=True)
class FitMetrics:
    e_inf: float = 0.0
    e_1: float = 0.0
    e_count: int = 0


@dataclass(frozen=True, slots=True)
class PruningRule:
    """
    Partial infeasible assignment returned by the LLM.
    Stored as ordered (variable, value) pairs for determinism/serialisation.
    """

    assignments: tuple[tuple[str, str], ...]
    source_path: tuple[str, ...] | None = None
    reason: str | None = None
    step_found: int | None = None


@dataclass(slots=True)
class StallState:
    """
    Rolling history used by the hybrid stall rule.
    """

    best_e_inf_history: list[float] = field(default_factory=list)
    shortage_history: list[float] = field(default_factory=list)


@dataclass(slots=True)
class Profile:
    """
    One accepted profile in G_t.
    """

    path: tuple[str, ...]
    narrative: dict[str, Any]
    raw_response: str
    step_accepted: int


@dataclass(slots=True)
class RecoveryState:
    """
    Degeneracy / ESS recovery tracker.
    """

    degeneracy_counter: int = 0
    in_recovery: bool = False
    recovery_steps_left: int = 0
    ess: float = 0.0
    rho: float = 1.0


@dataclass(slots=True)
class TerminationState:
    """
    Run-level stopping flags.
    """

    terminated: bool = False
    termination_reason: str | None = None
    success: bool = False
    infeasible: bool = False
    stalled: bool = False
    budget_exhausted: bool = False
    needs_mmr: bool = False
    t_N: int | None = None
    t_star: int | None = None


@dataclass(frozen=True, slots=True)
class Stage1Output:
    """
    Frozen output package created once optimisation is finished.
    """

    profiles: tuple[Profile, ...]
    fit_metrics: FitMetrics
    source: str
    surplus_pool: tuple[Profile, ...] | None
    pruning_log: tuple[PruningRule, ...]
    total_steps: int
    total_llm_calls: int
    total_builder_calls: int = 0
    stage2_progress_history: tuple[dict[str, Any], ...] | None = None
    stage1_pool: tuple[Profile, ...] | None = None
    selected_candidate_indices: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class StateSnapshot:
    """
    Small serialisable progress view for UI/checkpoint reporting.
    """

    step: int
    accepted_count: int
    target_size: int
    alive_count: int
    lambda_t: float
    R_t: float
    best_e_inf: float
    fit_metrics: FitMetrics
    ess: float
    rho: float
    in_recovery: bool
    terminated: bool
    termination_reason: str | None
    marginals: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class BuilderSnapshot:
    """
    Progress snapshot for the Phase-2 profile builder.
    """

    unique_paths: int
    total_profiles: int
    profiles_built: int
    builder_calls: int
    errors: int
    current_path: tuple[str, ...] | None
    current_path_count: int
    paths_completed: int
    completed: bool


@dataclass(slots=True)
class State:
    """
    The single mutable optimiser state object.
    """

    config: Config
    run_id: str | None = None
    batch_run_id: str | None = None
    order_id: str | None = None
    agent_type: str | None = None

    alive_space: ConstraintPathSpace | None = None
    Gt: list[Profile] = field(default_factory=list)

    nt: dict[tuple[str, str], int] = field(default_factory=dict)
    dt: dict[tuple[str, str], int] = field(default_factory=dict)
    zt: dict[tuple[str, str], float] = field(default_factory=dict)
    ut: dict[tuple[str, str], float] = field(default_factory=dict)
    ot: dict[tuple[str, str], float] = field(default_factory=dict)
    tau_hat_t: dict[tuple[str, str], float] = field(default_factory=dict)
    support_t: dict[tuple[str, str], int] = field(default_factory=dict)
    stall: StallState = field(default_factory=StallState)

    value_weights: dict[tuple[str, str], float] = field(default_factory=dict)
    path_weights: dict[tuple[str, ...], float] = field(default_factory=dict)
    proposal_probs: dict[tuple[str, ...], float] = field(default_factory=dict)
    weighted_mass_total: float = 0.0
    weighted_mass_sq_total: float = 0.0
    log_weighted_mass_total: float = float("-inf")
    log_weighted_mass_sq_total: float = float("-inf")
    prepared_alive_query: PreparedConstraintPathQuery | None = None

    t: int = 0
    Mt: int = 0
    lambda_t: float = 0.0
    R_t: float = 0.0
    B_t: float = float("inf")

    fit_metrics: FitMetrics = field(default_factory=FitMetrics)
    recovery: RecoveryState = field(default_factory=RecoveryState)
    termination: TerminationState = field(default_factory=TerminationState)

    pruning_log: list[PruningRule] = field(default_factory=list)
    total_llm_calls: int = 0
    cache_hits: int = 0
    total_builder_calls: int = 0
    builder_errors: list[dict[str, Any]] = field(default_factory=list)

    stage2_progress_history: list[dict[str, Any]] = field(default_factory=list)
    stage1_output: Stage1Output | None = None
    # Independent copies taken before MMR and the narrative builder mutate Gt.
    stage1_pool: tuple[Profile, ...] | None = None
    selected_candidate_indices: tuple[int, ...] | None = None
    stage1_terminal_snapshot: dict[str, Any] | None = None

    def capture_stage1_pool(self) -> None:
        if self.stage1_pool is None:
            self.stage1_pool = tuple(deepcopy(self.Gt))
            self.stage1_terminal_snapshot = deepcopy(self.snapshot())
            self.stage1_terminal_snapshot["phase"] = "stage1"

    @classmethod
    def initialise(cls, config: Config) -> State:
        """
        Build a fresh mutable optimiser state from an immutable run config.
        """

        nt: dict[tuple[str, str], int] = {}
        dt: dict[tuple[str, str], int] = {}
        zt: dict[tuple[str, str], float] = {}
        ut: dict[tuple[str, str], float] = {}
        ot: dict[tuple[str, str], float] = {}
        tau_hat_t: dict[tuple[str, str], float] = {}
        support_t: dict[tuple[str, str], int] = {}
        value_weights: dict[tuple[str, str], float] = {}

        for variable_cfg in config.population.variables:
            for value_cfg in variable_cfg.values:
                key = (variable_cfg.variable, value_cfg.value)
                nt[key] = 0
                dt[key] = value_cfg.target_count
                zt[key] = float(value_cfg.target_count) / max(value_cfg.target_count, 1)
                ut[key] = max(zt[key], 0.0)
                ot[key] = 0.0
                tau_hat_t[key] = 0.0
                support_t[key] = 0
                value_weights[key] = 1.0

        return cls(
            config=config,
            alive_space=ConstraintPathSpace.from_config(config),
            Gt=[],
            nt=nt,
            dt=dt,
            zt=zt,
            ut=ut,
            ot=ot,
            tau_hat_t=tau_hat_t,
            support_t=support_t,
            stall=StallState(),
            value_weights=value_weights,
            path_weights={},
            proposal_probs={},
            weighted_mass_total=0.0,
            weighted_mass_sq_total=0.0,
            log_weighted_mass_total=float("-inf"),
            log_weighted_mass_sq_total=float("-inf"),
            prepared_alive_query=None,
            t=0,
            Mt=0,
            lambda_t=0.0,
            R_t=0.0,
            B_t=float("inf"),
            fit_metrics=FitMetrics(),
            recovery=RecoveryState(),
            termination=TerminationState(),
            pruning_log=[],
            total_llm_calls=0,
            cache_hits=0,
            total_builder_calls=0,
            builder_errors=[],
            stage2_progress_history=[],
            stage1_output=None,
        )

    def snapshot(self) -> dict[str, Any]:
        """
        Return a serialisable point-in-time progress snapshot.
        """

        snapshot = StateSnapshot(
            step=self.t,
            accepted_count=self.Mt,
            target_size=self.config.population.N,
            alive_count=self.At.alive_count(),
            lambda_t=self.lambda_t,
            R_t=self.R_t,
            best_e_inf=self.B_t if self.B_t != float("inf") else self.fit_metrics.e_inf,
            fit_metrics=FitMetrics(
                e_inf=self.fit_metrics.e_inf,
                e_1=self.fit_metrics.e_1,
                e_count=self.fit_metrics.e_count,
            ),
            ess=self.recovery.ess,
            rho=self.recovery.rho,
            in_recovery=self.recovery.in_recovery,
            terminated=self.termination.terminated,
            termination_reason=self.termination.termination_reason,
            marginals=tuple(self._build_snapshot_marginals()),
        )
        return {
            "step": snapshot.step,
            "accepted_count": snapshot.accepted_count,
            "target_size": snapshot.target_size,
            "alive_count": snapshot.alive_count,
            "lambda_t": snapshot.lambda_t,
            "R_t": snapshot.R_t,
            "best_e_inf": snapshot.best_e_inf,
            "fit_metrics": {
                "e_inf": snapshot.fit_metrics.e_inf,
                "e_1": snapshot.fit_metrics.e_1,
                "e_count": snapshot.fit_metrics.e_count,
            },
            "ess": snapshot.ess,
            "rho": snapshot.rho,
            "in_recovery": snapshot.in_recovery,
            "terminated": snapshot.terminated,
            "termination_reason": snapshot.termination_reason,
            "marginals": [dict(row) for row in snapshot.marginals],
        }

    def _build_snapshot_marginals(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        denominator = float(self.Mt) if self.Mt > 0 else 0.0

        for variable_cfg in self.config.population.variables:
            for value_cfg in variable_cfg.values:
                key = (variable_cfg.variable, value_cfg.value)
                realised_count = self.nt.get(key, 0)
                realised_proportion = (
                    self.tau_hat_t.get(key, realised_count / denominator)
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
                        "support": self.support_t.get(key, 0),
                        "value_weight": self.value_weights.get(key, 1.0),
                    }
                )

        return rows

    @property
    def terminated(self) -> bool:
        return self.termination.terminated

    @property
    def termination_reason(self) -> str | None:
        return self.termination.termination_reason

    @property
    def needs_mmr(self) -> bool:
        return self.termination.needs_mmr

    @property
    def At(self) -> ConstraintPathSpace:
        if self.alive_space is None:
            self.alive_space = ConstraintPathSpace.from_config(self.config)
        return self.alive_space

    @At.setter
    def At(self, value: Any) -> None:
        if isinstance(value, ConstraintPathSpace):
            self.alive_space = value
            self.prepared_alive_query = None
            return
        self.alive_space = ConstraintPathSpace.from_explicit_paths(self.config, value)
        self.prepared_alive_query = None
