"""
config.py — Immutable Run Configuration
========================================

Purpose:
    Defines the frozen parameter set for a single optimiser run.
    Created once by the digestor, never mutated after initialisation.
    Every other module receives this as a read-only argument.

Contains:
    - Population spec: N (target population size), variable definitions Vk
      (each variable's name and its set of possible categorical values),
      target proportions τ(v) per value, integer target counts T(v) per value.

    - Steering params: η (underfit reward strength), κ (overfit penalty strength),
      α (steering trigger sensitivity), per-value tolerance thresholds δ(v)
      for the proportion-based overfit trigger.

    - Termination params: ε∞ (max proportional error tolerance),
      ε1 (average proportional error tolerance), δ∞ (max count deviation tolerance),
      δ_final(v) (per-value count tolerance for infeasibility checks),
      L (stall lookback window), εstall (stall improvement threshold),
      Tmax (step budget).

    - Degeneracy params: ρmin (ESS ratio floor), Ldeg (consecutive low-ESS steps
      before triggering recovery), Lreset (recovery phase duration in steps).

    - MMR params: λMMR (relevance-diversity tradeoff), γMMR (marginal penalty weight).

Design Rules:
    - This file defines the dataclass structure and optionally a load_from_yaml()
      for loading defaults from configs/default.yaml.
    - It does NOT compute anything — the digestor fills it, everything else reads it.
    - All fields are frozen after creation. If a parameter needs to change between
      runs, create a new Config; never mutate an existing one.
    - Integer target counts T(v) are computed by the digestor using
      largest-remainder rounding and stored here as final values.

Dependencies:
    - None. This is a leaf module — it imports nothing from the project.

Consumed By:
    - Every module in the system reads from Config.
    - No module writes to Config after initialisation.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal





@dataclass(frozen=True, slots=True)
class ValueConfig:
    value: str
    target_proportion: float      # τ(v)
    target_count: int             # T(v)
    steering_tolerance: float     # δ(v)
    final_count_tolerance: int | None    # δ_final(v)


@dataclass(frozen=True, slots=True)
class VariableConfig:
    variable: str
    values: tuple[ValueConfig, ...]

@dataclass(frozen=True, slots=True)
class PopulationConfig:
    N: int
    variables: tuple[VariableConfig, ...]

@dataclass(frozen=True, slots=True)
class SteeringConfig:
    eta: float    # η
    kappa: float  # κ
    alpha: float  # α
    beta: float   # β


@dataclass(frozen=True, slots=True)
class TerminationConfig:
    epsilon_inf: float    # ε∞
    epsilon_1: float      # ε1
    delta_inf: int | None # δ∞
    lookback_L: int       # L
    epsilon_stall: float  # εstall
    epsilon_S: float      # εS
    T_max: int            # Tmax    

@dataclass(frozen=True, slots=True)
class DegeneracyConfig:
    rho_min: float  # ρmin
    L_deg: int      # Ldeg
    L_reset: int    # Lreset


@dataclass(frozen=True, slots=True)
class MMRConfig:
    lambda_mmr: float      # λMMR
    gamma_mmr: float       # γMMR
    log_epsilon: float     # ε


@dataclass(frozen=True, slots=True)
class Config:
    population: PopulationConfig
    steering: SteeringConfig
    termination: TerminationConfig
    degeneracy: DegeneracyConfig
    mmr: MMRConfig
    mode: Literal["proportion_first", "strict_counts"] = "proportion_first"
