"""
digestor.py — Input Normalisation and Validation
==================================================

Purpose:
    The cleaning and validation layer between the UI and the optimiser.
    Receives raw user input (messy proportions, ambiguous category names,
    counts vs percentages, duplicates) and produces a validated, immutable
    Config object. Catches all input problems before they reach the system.

Responsibilities:
    - Validate that every variable has at least 2 possible values.
    - Detect whether user provided counts or proportions; convert to
      proportions if counts were given.
    - Normalise proportions so each variable sums to exactly 1.0
      (handles rounding drift, e.g. inputs summing to 1.03).
    - Apply largest-remainder rounding to convert proportions into
      integer target counts T(v) that sum exactly to N.
    - Validate that tolerances are sensible (e.g. ε∞ not smaller than 1/N,
      δ∞ not zero when N is small).
    - Flag impossible configurations early (e.g. target count of 50 for
      a value when N=30, or zero-proportion values that would make
      viability checking trivially fail).
    - Build the full Vk sets (variable definitions) as frozen structures.
    - Return a validated, immutable Config object ready for the optimiser.

Key Functions:
    - process(raw_input) → Config
        Main entry point. Takes whatever the UI collected and returns
        a clean Config or raises with descriptive validation errors.
    - normalise_proportions(raw_props) → dict
        Rescales so each variable's values sum to exactly 1.0.
    - compute_target_counts(proportions, N) → dict
        Largest-remainder rounding: floor all ideal counts, then allocate
        the remaining slots to values with the largest fractional parts
        until each variable's counts sum to N.
    - validate_feasibility(config) → list[str]
        Pre-flight checks that catch structurally impossible configurations
        before the optimiser wastes LLM calls discovering them.

Design Rules:
    - This is a pure transformation layer: raw input in, Config out.
    - It never imports or calls anything from the core optimiser modules.
    - All validation errors should be human-readable strings that the UI
      can display directly — not stack traces or assertion failures.
    - If the user provides both counts and proportions, prefer the explicit
      one and warn about the other.

Dependencies:
    - config.py (produces Config objects)

Consumed By:
    - ui.py calls digestor.process() with raw user input.
    - The run orchestrator receives the resulting Config.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import floor, isfinite
import re
from typing import Any, Literal

from pre_simulation.profile_builder.domain.category_labels import canonical_category_label
from pre_simulation.profile_builder.domain.config import (
    Config,
    DegeneracyConfig,
    MMRConfig,
    PopulationConfig,
    SteeringConfig,
    TerminationConfig,
    ValueConfig,
    VariableConfig,
)


TOP_LEVEL_KEYS = {"population", "parameters"}
TEXT_SPACE_RE = re.compile(r"\s+")
OPTIMIZER_MODES = ("proportion_first", "strict_counts")
DEFAULT_STEERING_BETA = 1.0


@dataclass(frozen=True, slots=True)
class DigestorValidationError(Exception):
    errors: list[str]

    def __post_init__(self) -> None:
        joined = "; ".join(self.errors) if self.errors else "Digestor validation failed."
        Exception.__init__(self, joined)


@dataclass(frozen=True, slots=True)
class _ParsedValueInput:
    value: str
    proportion: float
    steering_tolerance: float | None
    final_count_tolerance: int | None


@dataclass(frozen=True, slots=True)
class _ParsedVariableInput:
    variable: str
    values: tuple[_ParsedValueInput, ...]
    was_renormalised: bool


def process(raw_input: dict[str, Any]) -> Config:
    """
    Parse raw UI-facing input into an immutable Config.
    """
    errors: list[str] = []
    raw_mapping = _expect_mapping(raw_input, "raw_input", errors)
    if raw_mapping is None:
        raise DigestorValidationError(errors)

    _validate_top_level_keys(raw_mapping, errors)

    population_raw = _expect_mapping(raw_mapping.get("population"), "population", errors)
    parameters_raw = _expect_mapping(raw_mapping.get("parameters"), "parameters", errors)
    if population_raw is None or parameters_raw is None:
        raise DigestorValidationError(errors)

    N = _parse_positive_int(population_raw.get("N"), "population.N", errors)
    mode = _parse_optimizer_mode(parameters_raw.get("mode"), "parameters.mode", errors)
    delta_inf = _parse_optional_non_negative_int(
        _nested_get(parameters_raw, "termination", "delta_inf"),
        "parameters.termination.delta_inf",
        errors,
    )
    if mode == "strict_counts" and delta_inf is None:
        errors.append("parameters.termination.delta_inf is required in strict_counts mode.")
    if delta_inf is not None and delta_inf < 1:
        errors.append("parameters.termination.delta_inf must be at least 1.")

    value_defaults = _parse_value_defaults(parameters_raw, mode, delta_inf, errors)
    steering_cfg = _parse_steering_config(parameters_raw, errors)
    termination_cfg = _parse_termination_config(parameters_raw, N, mode, errors)
    degeneracy_cfg = _parse_degeneracy_config(parameters_raw, errors)
    mmr_cfg = _parse_mmr_config(parameters_raw, errors)

    variables_raw = population_raw.get("variables")
    if not isinstance(variables_raw, list):
        errors.append("population.variables must be an ordered list.")
        raise DigestorValidationError(errors)

    parsed_variables = _parse_variables(
        variables_raw=variables_raw,
        N=N,
        value_defaults=value_defaults,
        delta_inf=delta_inf,
        mode=mode,
        errors=errors,
    )

    if errors:
        raise DigestorValidationError(errors)

    population_cfg = PopulationConfig(
        N=N,
        variables=tuple(
            VariableConfig(
                variable=variable.variable,
                values=tuple(
                    ValueConfig(
                        value=value.value,
                        target_proportion=value.proportion,
                        target_count=target_count,
                        steering_tolerance=(
                            value.steering_tolerance
                            if value.steering_tolerance is not None
                            else value_defaults["steering_tolerance"]
                        ),
                        final_count_tolerance=(
                            value.final_count_tolerance
                            if value.final_count_tolerance is not None
                            else value_defaults["final_count_tolerance"]
                        ),
                    )
                    for value, target_count in zip(
                        variable.values,
                        compute_target_counts(
                            [value.proportion for value in variable.values],
                            N,
                        ),
                    )
                ),
            )
            for variable in parsed_variables
        ),
    )

    config = Config(
        population=population_cfg,
        steering=steering_cfg,
        termination=termination_cfg,
        degeneracy=degeneracy_cfg,
        mmr=mmr_cfg,
        mode=mode,
    )

    feasibility_errors = validate_feasibility(config)
    if feasibility_errors:
        raise DigestorValidationError(feasibility_errors)

    return config


def normalise_proportions(raw_props: list[float]) -> list[float]:
    """
    Rescale a variable's target proportions so they sum to exactly 1.0.
    """
    if not raw_props:
        raise ValueError("At least one proportion is required for normalization.")
    if any((not isfinite(value)) or value < 0 for value in raw_props):
        raise ValueError("Proportions must be finite non-negative numbers.")

    total = sum(raw_props)
    if total <= 0:
        raise ValueError("Proportions must sum to a value greater than zero.")

    normalised = [value / total for value in raw_props]
    adjust_idx = max(range(len(normalised)), key=lambda idx: normalised[idx])
    residual = 1.0 - sum(normalised)
    normalised[adjust_idx] += residual
    return normalised


def compute_target_counts(proportions: list[float], N: int) -> list[int]:
    """
    Largest-remainder rounding with stable tie-breaking by original order.
    """
    if N < 1:
        raise ValueError("N must be at least 1.")
    if not proportions:
        raise ValueError("At least one proportion is required.")
    if any((not isfinite(value)) or value < 0 for value in proportions):
        raise ValueError("Proportions must be finite non-negative numbers.")

    ideal_counts = [N * proportion for proportion in proportions]
    floored_counts = [int(floor(value)) for value in ideal_counts]
    remainder_slots = N - sum(floored_counts)

    fractional_parts = [
        (ideal - floored, idx)
        for idx, (ideal, floored) in enumerate(zip(ideal_counts, floored_counts))
    ]
    fractional_parts.sort(key=lambda item: (-item[0], item[1]))

    counts = list(floored_counts)
    for _, idx in fractional_parts[:remainder_slots]:
        counts[idx] += 1

    return counts


def validate_feasibility(config: Config) -> list[str]:
    """
    Return fatal pre-flight issues discovered in a fully built Config.
    """
    errors: list[str] = []
    N = config.population.N

    if N < 1:
        errors.append("population.N must be at least 1.")

    if config.termination.T_max < N:
        errors.append(
            f"termination.T_max ({config.termination.T_max}) must be at least population.N ({N})."
        )

    if config.termination.epsilon_inf < (1.0 / max(N, 1)):
        errors.append(
            f"termination.epsilon_inf ({config.termination.epsilon_inf}) must be at least 1/N ({1.0 / max(N, 1):.6g})."
        )

    if config.mode == "strict_counts" and (
        config.termination.delta_inf is None or config.termination.delta_inf < 1
    ):
        errors.append("termination.delta_inf must be at least 1.")

    if config.steering.eta <= 0:
        errors.append("steering.eta must be greater than 0.")
    if config.steering.kappa <= 0:
        errors.append("steering.kappa must be greater than 0.")
    if config.steering.alpha <= 0:
        errors.append("steering.alpha must be greater than 0.")
    if not (0.0 <= config.steering.beta <= 1.0):
        errors.append("steering.beta must be between 0 and 1 inclusive.")

    if config.termination.epsilon_1 <= 0:
        errors.append("termination.epsilon_1 must be greater than 0.")
    if config.termination.lookback_L < 1:
        errors.append("termination.lookback_L must be at least 1.")
    if config.termination.epsilon_stall < 0:
        errors.append("termination.epsilon_stall must be non-negative.")
    if config.termination.epsilon_S < 0:
        errors.append("termination.epsilon_S must be non-negative.")

    if not (0 < config.degeneracy.rho_min <= 1):
        errors.append("degeneracy.rho_min must be in the interval (0, 1].")
    if config.degeneracy.L_deg < 1:
        errors.append("degeneracy.L_deg must be at least 1.")
    if config.degeneracy.L_reset < 1:
        errors.append("degeneracy.L_reset must be at least 1.")

    if not (0 <= config.mmr.lambda_mmr <= 1):
        errors.append("mmr.lambda_mmr must be between 0 and 1 inclusive.")
    if config.mmr.gamma_mmr <= 0:
        errors.append("mmr.gamma_mmr must be greater than 0.")
    if config.mmr.log_epsilon <= 0:
        errors.append("mmr.log_epsilon must be greater than 0.")

    seen_variables: set[str] = set()
    for variable_cfg in config.population.variables:
        variable_name = variable_cfg.variable.casefold()
        if variable_name in seen_variables:
            errors.append(f"Duplicate variable detected in config: {variable_cfg.variable}")
        seen_variables.add(variable_name)

        if len(variable_cfg.values) < 2:
            errors.append(
                f"Variable '{variable_cfg.variable}' must contain at least 2 values."
            )

        total_prop = sum(value_cfg.target_proportion for value_cfg in variable_cfg.values)
        total_count = sum(value_cfg.target_count for value_cfg in variable_cfg.values)
        if abs(total_prop - 1.0) > 1e-9:
            errors.append(
                f"Target proportions for variable '{variable_cfg.variable}' must sum to 1.0."
            )
        if total_count != N:
            errors.append(
                f"Target counts for variable '{variable_cfg.variable}' must sum to N ({N})."
            )

        seen_values: set[str] = set()
        for value_cfg in variable_cfg.values:
            value_name = value_cfg.value.casefold()
            if value_name in seen_values:
                errors.append(
                    f"Duplicate value detected in variable '{variable_cfg.variable}': {value_cfg.value}"
                )
            seen_values.add(value_name)

            if value_cfg.target_proportion < 0 or not isfinite(value_cfg.target_proportion):
                errors.append(
                    f"Target proportion for '{variable_cfg.variable}={value_cfg.value}' must be a finite non-negative number."
                )
            if value_cfg.target_count < 0:
                errors.append(
                    f"Target count for '{variable_cfg.variable}={value_cfg.value}' must be non-negative."
                )
            if value_cfg.steering_tolerance < 0:
                errors.append(
                    f"Steering tolerance for '{variable_cfg.variable}={value_cfg.value}' must be non-negative."
                )
            if value_cfg.final_count_tolerance is not None and value_cfg.final_count_tolerance < 0:
                errors.append(
                    f"Final count tolerance for '{variable_cfg.variable}={value_cfg.value}' must be non-negative."
                )
            if config.mode == "strict_counts" and value_cfg.final_count_tolerance is None:
                errors.append(
                    f"Final count tolerance for '{variable_cfg.variable}={value_cfg.value}' "
                    "is required in strict_counts mode."
                )
            if (
                config.mode == "strict_counts"
                and value_cfg.final_count_tolerance is not None
                and config.termination.delta_inf is not None
                and value_cfg.final_count_tolerance < config.termination.delta_inf
            ):
                errors.append(
                    f"Final count tolerance for '{variable_cfg.variable}={value_cfg.value}' "
                    f"must be at least termination.delta_inf ({config.termination.delta_inf})."
                )

    return errors


def _validate_top_level_keys(raw_mapping: dict[str, Any], errors: list[str]) -> None:
    extra_keys = sorted(set(raw_mapping) - TOP_LEVEL_KEYS)
    missing_keys = sorted(TOP_LEVEL_KEYS - set(raw_mapping))
    if missing_keys:
        errors.append(
            "raw_input is missing required top-level keys: " + ", ".join(missing_keys)
        )
    if extra_keys:
        errors.append(
            "raw_input contains unsupported top-level keys: " + ", ".join(extra_keys)
        )


def _parse_variables(
    *,
    variables_raw: list[Any],
    N: int | None,
    value_defaults: dict[str, float | int | None],
    delta_inf: int | None,
    mode: Literal["proportion_first", "strict_counts"],
    errors: list[str],
) -> tuple[_ParsedVariableInput, ...]:
    parsed_variables: list[_ParsedVariableInput] = []
    seen_variables: dict[str, str] = {}

    for idx, variable_raw in enumerate(variables_raw):
        context = f"population.variables[{idx}]"
        variable_mapping = _expect_mapping(variable_raw, context, errors)
        if variable_mapping is None:
            continue

        variable_name = _parse_required_text(
            variable_mapping.get("variable"),
            f"{context}.variable",
            errors,
        )
        values_raw = variable_mapping.get("values")
        if not isinstance(values_raw, list):
            errors.append(f"{context}.values must be an ordered list.")
            continue

        if variable_name is not None:
            variable_key = variable_name.casefold()
            if variable_key in seen_variables:
                errors.append(
                    f"Duplicate variable name '{variable_name}' also appears as '{seen_variables[variable_key]}'."
                )
            else:
                seen_variables[variable_key] = variable_name

        parsed_values = _parse_values(
            variable_name=variable_name,
            values_raw=values_raw,
            context=f"{context}.values",
            errors=errors,
        )
        if variable_name is None or parsed_values is None:
            continue

        if len(parsed_values) < 2:
            errors.append(f"{context}.values must contain at least 2 entries.")
            continue

        raw_proportions = [entry["parsed_raw_proportion"] for entry in parsed_values]
        if all(value == 0 for value in raw_proportions):
            errors.append(
                f"All parsed proportions for variable '{variable_name}' are zero; at least one must be positive."
            )
            continue

        normalised_proportions = normalise_proportions(raw_proportions)
        target_counts = (
            compute_target_counts(normalised_proportions, N)
            if N is not None
            else [0] * len(normalised_proportions)
        )

        parsed_value_inputs: list[_ParsedValueInput] = []
        for value_entry, proportion, target_count in zip(
            parsed_values,
            normalised_proportions,
            target_counts,
        ):
            steering_tolerance = value_entry["steering_tolerance"]
            final_count_tolerance = value_entry["final_count_tolerance"]
            resolved_final_tolerance = (
                final_count_tolerance
                if final_count_tolerance is not None
                else value_defaults["final_count_tolerance"]
            )

            if mode == "strict_counts" and resolved_final_tolerance is None:
                errors.append(
                    f"Final count tolerance for '{variable_name}={value_entry['value']}' "
                    "is required in strict_counts mode."
                )

            if (
                delta_inf is not None
                and resolved_final_tolerance is not None
                and resolved_final_tolerance < delta_inf
            ):
                errors.append(
                    f"Final count tolerance for '{variable_name}={value_entry['value']}' "
                    f"must be at least parameters.termination.delta_inf ({delta_inf})."
                )

            if target_count < 0:
                errors.append(
                    f"Derived target count for '{variable_name}={value_entry['value']}' must be non-negative."
                )

            parsed_value_inputs.append(
                _ParsedValueInput(
                    value=value_entry["value"],
                    proportion=proportion,
                    steering_tolerance=steering_tolerance,
                    final_count_tolerance=final_count_tolerance,
                )
            )

        parsed_variables.append(
            _ParsedVariableInput(
                variable=variable_name,
                values=tuple(parsed_value_inputs),
                was_renormalised=abs(sum(raw_proportions) - 1.0) > 1e-9,
            )
        )

    return tuple(parsed_variables)


def _parse_values(
    *,
    variable_name: str | None,
    values_raw: list[Any],
    context: str,
    errors: list[str],
) -> list[dict[str, Any]] | None:
    parsed_entries: list[dict[str, Any]] = []
    seen_values: dict[str, str] = {}
    scale_markers: set[str] = set()

    for idx, value_raw in enumerate(values_raw):
        value_context = f"{context}[{idx}]"
        value_mapping = _expect_mapping(value_raw, value_context, errors)
        if value_mapping is None:
            continue

        value_name = _parse_required_text(value_mapping.get("value"), f"{value_context}.value", errors)
        parsed_proportion, scale_marker = _parse_proportion_scalar(
            value_mapping.get("proportion"),
            f"{value_context}.proportion",
            errors,
        )
        steering_tolerance = _parse_optional_non_negative_float(
            value_mapping.get("steering_tolerance"),
            f"{value_context}.steering_tolerance",
            errors,
        )
        final_count_tolerance = _parse_optional_non_negative_int(
            value_mapping.get("final_count_tolerance"),
            f"{value_context}.final_count_tolerance",
            errors,
        )

        if value_name is not None:
            # Labels equal up to spacing, dash style or case would be
            # indistinguishable to the label-tolerant rule and builder checks.
            value_key = canonical_category_label(value_name)
            if value_key in seen_values:
                variable_label = variable_name or "<unknown>"
                errors.append(
                    f"Duplicate value name '{value_name}' in variable '{variable_label}' "
                    f"(same as '{seen_values[value_key]}')."
                )
            else:
                seen_values[value_key] = value_name

        if scale_marker is not None:
            scale_markers.add(scale_marker)

        parsed_entries.append(
            {
                "value": value_name,
                "parsed_raw_proportion": parsed_proportion,
                "steering_tolerance": steering_tolerance,
                "final_count_tolerance": final_count_tolerance,
            }
        )

    if len(scale_markers) > 1:
        variable_label = variable_name or "<unknown>"
        errors.append(
            f"Variable '{variable_label}' mixes unit-scale and percentage-scale proportions; use one scale per variable."
        )

    if any(entry["value"] is None or entry["parsed_raw_proportion"] is None for entry in parsed_entries):
        return None
    return parsed_entries


def _parse_value_defaults(
    parameters_raw: dict[str, Any],
    mode: Literal["proportion_first", "strict_counts"],
    delta_inf: int | None,
    errors: list[str],
) -> dict[str, float | int | None]:
    value_defaults_raw = _expect_mapping(
        parameters_raw.get("value_defaults"),
        "parameters.value_defaults",
        errors,
    )
    if value_defaults_raw is None:
        return {
            "steering_tolerance": 0.0,
            "final_count_tolerance": None,
        }

    final_count_tolerance = _parse_optional_non_negative_int(
        value_defaults_raw.get("final_count_tolerance"),
        "parameters.value_defaults.final_count_tolerance",
        errors,
    )
    if (
        mode == "strict_counts"
        and delta_inf is not None
        and final_count_tolerance is not None
        and final_count_tolerance < delta_inf
    ):
        errors.append(
            "parameters.value_defaults.final_count_tolerance must be at least "
            f"parameters.termination.delta_inf ({delta_inf})."
        )

    return {
        "steering_tolerance": _parse_non_negative_float(
            value_defaults_raw.get("steering_tolerance"),
            "parameters.value_defaults.steering_tolerance",
            errors,
        ),
        "final_count_tolerance": final_count_tolerance,
    }


def _parse_steering_config(parameters_raw: dict[str, Any], errors: list[str]) -> SteeringConfig:
    steering_raw = _expect_mapping(parameters_raw.get("steering"), "parameters.steering", errors)
    if steering_raw is None:
        return SteeringConfig(eta=0.0, kappa=0.0, alpha=0.0, beta=DEFAULT_STEERING_BETA)

    beta = _parse_non_negative_float(
        steering_raw.get("beta", DEFAULT_STEERING_BETA),
        "parameters.steering.beta",
        errors,
    )
    if beta is not None and beta > 1.0:
        errors.append("parameters.steering.beta must be between 0 and 1 inclusive.")
        beta = None

    return SteeringConfig(
        eta=_parse_positive_float(steering_raw.get("eta"), "parameters.steering.eta", errors),
        kappa=_parse_positive_float(
            steering_raw.get("kappa"),
            "parameters.steering.kappa",
            errors,
        ),
        alpha=_parse_positive_float(
            steering_raw.get("alpha"),
            "parameters.steering.alpha",
            errors,
        ),
        beta=beta if beta is not None else 0.0,
    )


def _parse_termination_config(
    parameters_raw: dict[str, Any],
    N: int | None,
    mode: Literal["proportion_first", "strict_counts"],
    errors: list[str],
) -> TerminationConfig:
    termination_raw = _expect_mapping(
        parameters_raw.get("termination"),
        "parameters.termination",
        errors,
    )
    if termination_raw is None:
        return TerminationConfig(
            epsilon_inf=0.0,
            epsilon_1=0.0,
            delta_inf=None,
            lookback_L=0,
            epsilon_stall=0.0,
            epsilon_S=0.0,
            T_max=0,
        )

    epsilon_inf = _parse_positive_float(
        termination_raw.get("epsilon_inf"),
        "parameters.termination.epsilon_inf",
        errors,
    )
    if N is not None and epsilon_inf is not None and epsilon_inf < (1.0 / N):
        errors.append(
            f"parameters.termination.epsilon_inf ({epsilon_inf}) must be at least 1/N ({1.0 / N:.6g})."
        )

    T_max = _parse_positive_int(
        termination_raw.get("T_max"),
        "parameters.termination.T_max",
        errors,
    )
    if N is not None and T_max is not None and T_max < N:
        errors.append(
            f"parameters.termination.T_max ({T_max}) must be at least population.N ({N})."
        )

    delta_inf = _parse_optional_non_negative_int(
        termination_raw.get("delta_inf"),
        "parameters.termination.delta_inf",
        errors,
    )
    if mode == "strict_counts" and delta_inf is None:
        errors.append("parameters.termination.delta_inf is required in strict_counts mode.")
    if delta_inf is not None and delta_inf < 1:
        errors.append("parameters.termination.delta_inf must be at least 1.")

    return TerminationConfig(
        epsilon_inf=epsilon_inf,
        epsilon_1=_parse_positive_float(
            termination_raw.get("epsilon_1"),
            "parameters.termination.epsilon_1",
            errors,
        ),
        delta_inf=delta_inf,
        lookback_L=_parse_positive_int(
            termination_raw.get("lookback_L"),
            "parameters.termination.lookback_L",
            errors,
        ),
        epsilon_stall=_parse_non_negative_float(
            termination_raw.get("epsilon_stall"),
            "parameters.termination.epsilon_stall",
            errors,
        ),
        epsilon_S=_parse_non_negative_float(
            termination_raw.get("epsilon_S"),
            "parameters.termination.epsilon_S",
            errors,
        ),
        T_max=T_max,
    )


def _parse_optimizer_mode(
    raw_value: Any,
    field_name: str,
    errors: list[str],
) -> Literal["proportion_first", "strict_counts"]:
    if raw_value is None:
        return "proportion_first"
    if not isinstance(raw_value, str):
        errors.append(
            f"{field_name} must be one of: {', '.join(OPTIMIZER_MODES)}."
        )
        return "proportion_first"

    mode = _normalise_text(raw_value).casefold()
    if mode not in OPTIMIZER_MODES:
        errors.append(
            f"{field_name} must be one of: {', '.join(OPTIMIZER_MODES)}."
        )
        return "proportion_first"
    return mode  # type: ignore[return-value]


def _parse_degeneracy_config(parameters_raw: dict[str, Any], errors: list[str]) -> DegeneracyConfig:
    degeneracy_raw = _expect_mapping(
        parameters_raw.get("degeneracy"),
        "parameters.degeneracy",
        errors,
    )
    if degeneracy_raw is None:
        return DegeneracyConfig(rho_min=0.0, L_deg=0, L_reset=0)

    rho_min = _parse_positive_float(
        degeneracy_raw.get("rho_min"),
        "parameters.degeneracy.rho_min",
        errors,
    )
    if rho_min is not None and rho_min > 1:
        errors.append("parameters.degeneracy.rho_min must be less than or equal to 1.")

    return DegeneracyConfig(
        rho_min=rho_min,
        L_deg=_parse_positive_int(
            degeneracy_raw.get("L_deg"),
            "parameters.degeneracy.L_deg",
            errors,
        ),
        L_reset=_parse_positive_int(
            degeneracy_raw.get("L_reset"),
            "parameters.degeneracy.L_reset",
            errors,
        ),
    )


def _parse_mmr_config(parameters_raw: dict[str, Any], errors: list[str]) -> MMRConfig:
    mmr_raw = _expect_mapping(parameters_raw.get("mmr"), "parameters.mmr", errors)
    if mmr_raw is None:
        return MMRConfig(lambda_mmr=0.0, gamma_mmr=0.0, log_epsilon=0.0)

    lambda_mmr = _parse_non_negative_float(
        mmr_raw.get("lambda_mmr"),
        "parameters.mmr.lambda_mmr",
        errors,
    )
    if lambda_mmr is not None and lambda_mmr > 1:
        errors.append("parameters.mmr.lambda_mmr must be less than or equal to 1.")

    return MMRConfig(
        lambda_mmr=lambda_mmr,
        gamma_mmr=_parse_positive_float(
            mmr_raw.get("gamma_mmr"),
            "parameters.mmr.gamma_mmr",
            errors,
        ),
        log_epsilon=_parse_positive_float(
            mmr_raw.get("log_epsilon"),
            "parameters.mmr.log_epsilon",
            errors,
        ),
    )


def _parse_proportion_scalar(
    raw_value: Any,
    field_name: str,
    errors: list[str],
) -> tuple[float | None, str | None]:
    if raw_value is None:
        errors.append(f"{field_name} is required.")
        return None, None
    if isinstance(raw_value, bool):
        errors.append(f"{field_name} must be numeric, not boolean.")
        return None, None

    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            errors.append(f"{field_name} must not be empty.")
            return None, None
        if text.endswith("%"):
            numeric_text = text[:-1].strip()
            parsed_number = _safe_float(numeric_text)
            if parsed_number is None:
                errors.append(f"{field_name} value '{raw_value}' is not a valid percentage.")
                return None, None
            if parsed_number < 0 or parsed_number > 100:
                errors.append(f"{field_name} percentage must be between 0 and 100.")
                return None, None
            return parsed_number / 100.0, "percent"
        parsed_number = _safe_float(text)
    elif isinstance(raw_value, (int, float)):
        parsed_number = float(raw_value)
    else:
        errors.append(
            f"{field_name} must be a number or numeric string such as 0.25, '0.25', 25, or '25%'."
        )
        return None, None

    if parsed_number is None or not isfinite(parsed_number):
        errors.append(f"{field_name} must be a finite numeric value.")
        return None, None
    if parsed_number < 0:
        errors.append(f"{field_name} must be non-negative.")
        return None, None

    if 0 <= parsed_number <= 1:
        return parsed_number, "unit"
    if 1 < parsed_number <= 100:
        return parsed_number / 100.0, "percent"

    errors.append(f"{field_name} must be within [0, 1] or (1, 100] for percentage-style input.")
    return None, None


def _parse_required_text(raw_value: Any, field_name: str, errors: list[str]) -> str | None:
    if not isinstance(raw_value, str):
        errors.append(f"{field_name} must be a non-empty string.")
        return None
    normalized = _normalise_text(raw_value)
    if not normalized:
        errors.append(f"{field_name} must be a non-empty string.")
        return None
    return normalized


def _normalise_text(raw_value: str) -> str:
    return TEXT_SPACE_RE.sub(" ", raw_value.strip())


def _parse_positive_float(raw_value: Any, field_name: str, errors: list[str]) -> float | None:
    parsed = _parse_float(raw_value, field_name, errors)
    if parsed is None:
        return None
    if parsed <= 0:
        errors.append(f"{field_name} must be greater than 0.")
        return None
    return parsed


def _parse_non_negative_float(raw_value: Any, field_name: str, errors: list[str]) -> float | None:
    parsed = _parse_float(raw_value, field_name, errors)
    if parsed is None:
        return None
    if parsed < 0:
        errors.append(f"{field_name} must be non-negative.")
        return None
    return parsed


def _parse_optional_non_negative_float(
    raw_value: Any,
    field_name: str,
    errors: list[str],
) -> float | None:
    if raw_value is None:
        return None
    return _parse_non_negative_float(raw_value, field_name, errors)


def _parse_positive_int(raw_value: Any, field_name: str, errors: list[str]) -> int | None:
    return _parse_non_negative_int(raw_value, field_name, errors, minimum=1)


def _parse_non_negative_int(
    raw_value: Any,
    field_name: str,
    errors: list[str],
    *,
    minimum: int = 0,
) -> int | None:
    parsed = _parse_int(raw_value, field_name, errors)
    if parsed is None:
        return None
    if parsed < minimum:
        comparator = "greater than 0" if minimum == 1 else f"at least {minimum}"
        errors.append(f"{field_name} must be {comparator}.")
        return None
    return parsed


def _parse_optional_non_negative_int(
    raw_value: Any,
    field_name: str,
    errors: list[str],
) -> int | None:
    if raw_value is None:
        return None
    return _parse_non_negative_int(raw_value, field_name, errors)


def _parse_float(raw_value: Any, field_name: str, errors: list[str]) -> float | None:
    if raw_value is None:
        errors.append(f"{field_name} is required.")
        return None
    if isinstance(raw_value, bool):
        errors.append(f"{field_name} must be numeric, not boolean.")
        return None
    parsed = _safe_float(raw_value)
    if parsed is None or not isfinite(parsed):
        errors.append(f"{field_name} must be a finite number.")
        return None
    return parsed


def _parse_int(raw_value: Any, field_name: str, errors: list[str]) -> int | None:
    if raw_value is None:
        errors.append(f"{field_name} is required.")
        return None
    if isinstance(raw_value, bool):
        errors.append(f"{field_name} must be an integer, not boolean.")
        return None

    if isinstance(raw_value, int):
        return raw_value
    if isinstance(raw_value, float):
        if not raw_value.is_integer():
            errors.append(f"{field_name} must be an integer.")
            return None
        return int(raw_value)
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            errors.append(f"{field_name} must not be empty.")
            return None
        try:
            if "." in text or "e" in text.casefold():


                float_value = float(text)
                if not float_value.is_integer():
                    errors.append(f"{field_name} must be an integer.")
                    return None
                return int(float_value)
            return int(text)
        except ValueError:
            errors.append(f"{field_name} must be an integer.")
            return None

    errors.append(f"{field_name} must be an integer.")
    return None


def _safe_float(raw_value: Any) -> float | None:
    try:
        return float(raw_value)
    except (TypeError, ValueError):
        return None


def _expect_mapping(raw_value: Any, field_name: str, errors: list[str]) -> dict[str, Any] | None:
    if not isinstance(raw_value, dict):
        errors.append(f"{field_name} must be a dictionary/object.")
        return None
    return raw_value


def _nested_get(raw_mapping: dict[str, Any], *path: str) -> Any:
    current: Any = raw_mapping
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


__all__ = [
    "DigestorValidationError",
    "compute_target_counts",
    "normalise_proportions",
    "process",
    "validate_feasibility",
]
