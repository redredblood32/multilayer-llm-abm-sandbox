"""Fail-closed binary and multinomial logistic regression for categorical data.

This module deliberately knows nothing about Reflection artifacts.  Its input is
one already-normalized observation frame plus one validated model
specification.  The Reflection adapter owns identity, provenance, and public
schema concerns.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import warnings
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    PerfectSeparationError,
    PerfectSeparationWarning,
)


_INTERCEPT = "__intercept__"
_NOT_FOCAL = "__NOT_FOCAL__"


class _NotTestable(RuntimeError):
    def __init__(self, reason: str, **details: Any) -> None:
        super().__init__(reason)
        self.reason = reason
        self.details = details


@dataclass(frozen=True)
class _Design:
    matrix: pd.DataFrame
    terms: tuple[dict[str, Any], ...]
    indexes_by_variable: dict[str, tuple[int, ...]]
    references: dict[str, Any]


def _canonical_token(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else None
    return value


def _warning_payload(caught: list[Any]) -> list[dict[str, Any]]:
    output: dict[tuple[str, str], dict[str, Any]] = {}
    for item in caught:
        category = item.category
        code = "MODEL_WARNING"
        if issubclass(category, PerfectSeparationWarning):
            code = "PERFECT_SEPARATION_WARNING"
        elif issubclass(category, ConvergenceWarning):
            code = "CONVERGENCE_WARNING"
        message = " ".join(str(item.message).split())[:512]
        output[(code, message)] = {"code": code, "message": message}
    return [output[key] for key in sorted(output)]


def _sorted_levels(series: pd.Series) -> list[Any]:
    by_token: dict[str, Any] = {}
    for value in series.tolist():
        token = _canonical_token(_json_scalar(value))
        by_token.setdefault(token, _json_scalar(value))
    return [by_token[token] for token in sorted(by_token)]


def _lookup_level(levels: list[Any], requested: Any) -> Any:
    token = _canonical_token(requested)
    matches = [level for level in levels if _canonical_token(level) == token]
    if len(matches) != 1:
        raise _NotTestable(
            "REFERENCE_LEVEL_NOT_OBSERVED",
            requested_reference=requested,
            observed_levels=levels,
        )
    return matches[0]


def _build_design(
    frame: pd.DataFrame,
    specification: Mapping[str, Any],
) -> _Design:
    key_predictors = list(specification["key_predictor_ids"])
    controls = list(specification["adjustment_control_ids"])
    roles = {
        **{variable: "key_predictor" for variable in key_predictors},
        **{variable: "adjustment_control" for variable in controls},
    }
    matrix = pd.DataFrame({_INTERCEPT: np.ones(len(frame), dtype=float)})
    terms: list[dict[str, Any]] = [
        {
            "term_index": 0,
            "term_name": _INTERCEPT,
            "variable_id": _INTERCEPT,
            "variable_role": "intercept",
            "reference_level": None,
            "comparison_level": None,
        }
    ]
    indexes_by_variable: dict[str, tuple[int, ...]] = {}
    references: dict[str, Any] = {}
    requested_references = dict(specification["reference_levels"])

    for variable_id in key_predictors + controls:
        levels = _sorted_levels(frame[variable_id])
        if len(levels) < 2:
            raise _NotTestable(
                "ZERO_VARIANCE_PREDICTOR",
                variable_id=variable_id,
                observed_levels=levels,
            )
        if variable_id in requested_references:
            reference = _lookup_level(levels, requested_references[variable_id])
        elif False in levels and all(isinstance(level, bool) for level in levels):
            reference = False
        else:
            raise _NotTestable(
                "REFERENCE_LEVEL_REQUIRED",
                variable_id=variable_id,
                observed_levels=levels,
            )
        references[variable_id] = reference
        reference_token = _canonical_token(reference)
        indexes: list[int] = []
        for level in levels:
            token = _canonical_token(level)
            if token == reference_token:
                continue
            term_name = f"{variable_id}[{token}]"
            matrix[term_name] = (
                frame[variable_id].map(lambda value: _canonical_token(value) == token)
            ).astype(float)
            term_index = len(terms)
            indexes.append(term_index)
            terms.append(
                {
                    "term_index": term_index,
                    "term_name": term_name,
                    "variable_id": variable_id,
                    "variable_role": roles[variable_id],
                    "reference_level": reference,
                    "comparison_level": level,
                }
            )
        indexes_by_variable[variable_id] = tuple(indexes)

    matrix = matrix.astype(float)
    rank = int(np.linalg.matrix_rank(matrix.to_numpy(dtype=float)))
    if rank != matrix.shape[1]:
        raise _NotTestable(
            "RANK_DEFICIENT_DESIGN",
            design_columns=int(matrix.shape[1]),
            design_rank=rank,
        )
    return _Design(
        matrix=matrix,
        terms=tuple(terms),
        indexes_by_variable=indexes_by_variable,
        references=references,
    )


def _support_rows(
    frame: pd.DataFrame,
    specification: Mapping[str, Any],
    minimum_cell_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    variables = list(specification["key_predictor_ids"]) + list(
        specification["adjustment_control_ids"]
    )
    rows: list[dict[str, Any]] = []
    warnings_list: list[dict[str, Any]] = []
    outcome_counts = frame["__action_key__"].value_counts(dropna=False)
    for action_key, count in sorted(
        outcome_counts.items(), key=lambda item: _canonical_token(item[0])
    ):
        rows.append(
            {
                "support_kind": "outcome",
                "variable_id": None,
                "level": None,
                "outcome_key": action_key,
                "count": int(count),
                "minimum_required": int(minimum_cell_count),
                "sparse": int(count) < minimum_cell_count,
                "zero_cell": False,
            }
        )
    for variable_id in variables:
        levels = _sorted_levels(frame[variable_id])
        actions = _sorted_levels(frame["__action_key__"])
        for level in levels:
            level_mask = frame[variable_id].map(
                lambda value: _canonical_token(value) == _canonical_token(level)
            )
            level_count = int(level_mask.sum())
            rows.append(
                {
                    "support_kind": "predictor_level",
                    "variable_id": variable_id,
                    "level": level,
                    "outcome_key": None,
                    "count": level_count,
                    "minimum_required": int(minimum_cell_count),
                    "sparse": level_count < minimum_cell_count,
                    "zero_cell": False,
                }
            )
            for action_key in actions:
                action_mask = frame["__action_key__"].eq(action_key)
                count = int((level_mask & action_mask).sum())
                sparse = count < minimum_cell_count
                rows.append(
                    {
                        "support_kind": "predictor_outcome_cell",
                        "variable_id": variable_id,
                        "level": level,
                        "outcome_key": action_key,
                        "count": count,
                        "minimum_required": int(minimum_cell_count),
                        "sparse": sparse,
                        "zero_cell": count == 0,
                    }
                )
                if sparse:
                    warnings_list.append(
                        {
                            "code": "SPARSE_PREDICTOR_OUTCOME_CELL",
                            "variable_id": variable_id,
                            "level": level,
                            "outcome_key": action_key,
                            "count": count,
                            "minimum_required": int(minimum_cell_count),
                        }
                    )
    return rows, warnings_list


def _parameter_vector(fitted: Any) -> np.ndarray:
    params = fitted.params
    if isinstance(params, pd.DataFrame):
        return np.asarray(params, dtype=float).ravel(order="F")
    return np.asarray(params, dtype=float).reshape(-1)


def _selected_covariance(
    fitted: Any,
    specification: Mapping[str, Any],
    frame: pd.DataFrame,
) -> dict[str, Any]:
    covariance_spec = specification["covariance"]
    covariance_type = covariance_spec["type"]
    denominator_df: int | None = None
    warnings_list: list[dict[str, Any]] = []
    if covariance_type == "model_based":
        covariance = np.asarray(fitted.cov_params(), dtype=float)
        distribution = "normal"
    elif covariance_type in {"hc1", "hc3"}:
        if str(getattr(fitted, "cov_type", "")).casefold() != covariance_type:
            raise RuntimeError("ROBUST_COVARIANCE_NOT_APPLIED")
        covariance = np.asarray(fitted.cov_params(), dtype=float)
        distribution = "normal"
    elif covariance_type == "cluster_cr1":
        groups = frame["__agent_id_token__"].to_numpy()
        cluster_count = int(pd.Series(groups).nunique())
        minimum = int(covariance_spec["minimum_cluster_count"])
        if cluster_count < minimum:
            raise _NotTestable(
                "INSUFFICIENT_CLUSTER_COUNT",
                cluster_count=cluster_count,
                minimum_cluster_count=minimum,
            )
        covariance = np.asarray(
            cov_cluster(fitted, groups, use_correction=True), dtype=float
        )
        distribution = "t"
        denominator_df = cluster_count - 1
        if cluster_count < 50:
            warnings_list.append(
                {
                    "code": "FEW_CLUSTERS",
                    "cluster_field": "agent_id",
                    "cluster_count": cluster_count,
                }
            )
    else:  # pragma: no cover - the Reflection adapter validates this first.
        raise ValueError(f"Unsupported covariance type: {covariance_type}")

    covariance = 0.5 * (covariance + covariance.T)
    parameter_count = len(_parameter_vector(fitted))
    if covariance.shape != (parameter_count, parameter_count):
        raise RuntimeError("INVALID_COVARIANCE_SHAPE")
    if not np.isfinite(covariance).all():
        raise RuntimeError("NONFINITE_COVARIANCE")
    diagonal = np.diag(covariance)
    if (diagonal <= 0).any():
        raise RuntimeError("NONPOSITIVE_INFERENCE_VARIANCE")
    return {
        "type": covariance_type,
        "matrix": covariance,
        "standard_errors": np.sqrt(diagonal),
        "distribution": distribution,
        "denominator_degrees_freedom": denominator_df,
        "warnings": warnings_list,
    }


def _critical_value(confidence_level: float, inference: Mapping[str, Any]) -> float:
    tail = (1.0 - confidence_level) / 2.0
    if inference["distribution"] == "t":
        return float(
            stats.t.ppf(1.0 - tail, inference["denominator_degrees_freedom"])
        )
    return float(stats.norm.ppf(1.0 - tail))


def _two_sided_p(statistic: float, inference: Mapping[str, Any]) -> float:
    if inference["distribution"] == "t":
        return float(
            2.0
            * stats.t.sf(
                abs(statistic), inference["denominator_degrees_freedom"]
            )
        )
    return float(2.0 * stats.norm.sf(abs(statistic)))


def _wald_test(
    params: np.ndarray,
    covariance: np.ndarray,
    indexes: list[int],
    inference: Mapping[str, Any],
) -> dict[str, Any]:
    if not indexes:
        return {"available": False, "reason": "NO_TESTABLE_TERMS"}
    selected_params = params[indexes]
    selected_covariance = covariance[np.ix_(indexes, indexes)]
    rank = int(np.linalg.matrix_rank(selected_covariance))
    if rank != len(indexes):
        return {
            "available": False,
            "reason": "SINGULAR_WALD_COVARIANCE",
            "requested_degrees_freedom": len(indexes),
            "covariance_rank": rank,
        }
    statistic = float(
        selected_params.T @ np.linalg.solve(selected_covariance, selected_params)
    )
    if not np.isfinite(statistic) or statistic < -1e-8:
        return {"available": False, "reason": "INVALID_WALD_STATISTIC"}
    statistic = max(0.0, statistic)
    degrees_freedom = len(indexes)
    if inference["distribution"] == "t":
        f_statistic = statistic / degrees_freedom
        denominator_df = int(inference["denominator_degrees_freedom"])
        return {
            "available": True,
            "test": "cluster_robust_wald_f",
            "wald_statistic": statistic,
            "f_statistic": f_statistic,
            "numerator_degrees_freedom": degrees_freedom,
            "denominator_degrees_freedom": denominator_df,
            "p_value": float(stats.f.sf(f_statistic, degrees_freedom, denominator_df)),
        }
    return {
        "available": True,
        "test": "wald_chi_square",
        "wald_statistic": statistic,
        "degrees_freedom": degrees_freedom,
        "p_value": float(stats.chi2.sf(statistic, degrees_freedom)),
    }


def _coefficient_rows_binary(
    fitted: Any,
    design: _Design,
    specification: Mapping[str, Any],
    inference: Mapping[str, Any],
) -> list[dict[str, Any]]:
    params = _parameter_vector(fitted)
    standard_errors = inference["standard_errors"]
    critical = _critical_value(specification["confidence_level"], inference)
    focal = specification["focal_action_key"]
    output = []
    for term in design.terms:
        index = int(term["term_index"])
        coefficient = float(params[index])
        standard_error = float(standard_errors[index])
        statistic = coefficient / standard_error
        p_value = _two_sided_p(statistic, inference)
        lower = coefficient - critical * standard_error
        upper = coefficient + critical * standard_error
        output.append(
            {
                **term,
                "outcome_key": focal,
                "outcome_reference": _NOT_FOCAL,
                "coefficient": coefficient,
                "standard_error": standard_error,
                "test_statistic": statistic,
                "reference_distribution": inference["distribution"],
                "p_value": p_value,
                "confidence_level": specification["confidence_level"],
                "coefficient_ci_lower": lower,
                "coefficient_ci_upper": upper,
                "odds_ratio": float(np.exp(coefficient)),
                "odds_ratio_ci_lower": float(np.exp(lower)),
                "odds_ratio_ci_upper": float(np.exp(upper)),
                "significant_at_alpha": bool(p_value < specification["alpha"]),
            }
        )
    return output


def _coefficient_rows_multinomial(
    fitted: Any,
    design: _Design,
    specification: Mapping[str, Any],
    inference: Mapping[str, Any],
    outcome_order: list[str],
) -> list[dict[str, Any]]:
    params = _parameter_vector(fitted)
    standard_errors = inference["standard_errors"]
    critical = _critical_value(specification["confidence_level"], inference)
    parameter_count = len(design.terms)
    output = []
    for outcome_offset, outcome_key in enumerate(outcome_order[1:]):
        for term in design.terms:
            term_index = int(term["term_index"])
            index = outcome_offset * parameter_count + term_index
            coefficient = float(params[index])
            standard_error = float(standard_errors[index])
            statistic = coefficient / standard_error
            p_value = _two_sided_p(statistic, inference)
            lower = coefficient - critical * standard_error
            upper = coefficient + critical * standard_error
            output.append(
                {
                    **term,
                    "outcome_key": outcome_key,
                    "outcome_reference": outcome_order[0],
                    "coefficient": coefficient,
                    "standard_error": standard_error,
                    "test_statistic": statistic,
                    "reference_distribution": inference["distribution"],
                    "p_value": p_value,
                    "confidence_level": specification["confidence_level"],
                    "coefficient_ci_lower": lower,
                    "coefficient_ci_upper": upper,
                    "odds_ratio": float(np.exp(coefficient)),
                    "odds_ratio_ci_lower": float(np.exp(lower)),
                    "odds_ratio_ci_upper": float(np.exp(upper)),
                    "significant_at_alpha": bool(p_value < specification["alpha"]),
                }
            )
    return output


def _predictor_test_rows(
    fitted: Any,
    design: _Design,
    specification: Mapping[str, Any],
    inference: Mapping[str, Any],
    outcome_count: int,
) -> list[dict[str, Any]]:
    params = _parameter_vector(fitted)
    covariance = inference["matrix"]
    terms_per_outcome = len(design.terms)
    rows = []
    for variable_id in list(specification["key_predictor_ids"]) + list(
        specification["adjustment_control_ids"]
    ):
        base_indexes = list(design.indexes_by_variable[variable_id])
        indexes = []
        for outcome_offset in range(max(1, outcome_count - 1)):
            indexes.extend(
                outcome_offset * terms_per_outcome + index for index in base_indexes
            )
        result = _wald_test(params, covariance, indexes, inference)
        rows.append(
            {
                "variable_id": variable_id,
                "variable_role": (
                    "key_predictor"
                    if variable_id in specification["key_predictor_ids"]
                    else "adjustment_control"
                ),
                **result,
                "significant_at_alpha": (
                    bool(result["p_value"] < specification["alpha"])
                    if result.get("available")
                    else None
                ),
            }
        )
    all_non_intercept: list[int] = []
    for outcome_offset in range(max(1, outcome_count - 1)):
        all_non_intercept.extend(
            outcome_offset * terms_per_outcome + index
            for index in range(1, terms_per_outcome)
        )
    overall = _wald_test(params, covariance, all_non_intercept, inference)
    rows.append(
        {
            "variable_id": "__all_predictors__",
            "variable_role": "overall",
            **overall,
            "significant_at_alpha": (
                bool(overall["p_value"] < specification["alpha"])
                if overall.get("available")
                else None
            ),
        }
    )
    return rows


def _variance_from_gradient(gradient: np.ndarray, covariance: np.ndarray) -> float:
    variance = float(gradient.T @ covariance @ gradient)
    if not np.isfinite(variance) or variance < -1e-10:
        raise RuntimeError("INVALID_PROBABILITY_CONTRAST_VARIANCE")
    return max(0.0, variance)


def _binary_probability_gradient(matrix: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    return np.mean(
        probabilities[:, None] * (1.0 - probabilities[:, None]) * matrix,
        axis=0,
    )


def _multinomial_probability_gradient(
    matrix: np.ndarray,
    probabilities: np.ndarray,
    outcome_index: int,
) -> np.ndarray:
    blocks = []
    target_probability = probabilities[:, outcome_index]
    for non_reference_index in range(1, probabilities.shape[1]):
        multiplier = target_probability * (
            (1.0 if outcome_index == non_reference_index else 0.0)
            - probabilities[:, non_reference_index]
        )
        blocks.append(np.mean(multiplier[:, None] * matrix, axis=0))
    return np.concatenate(blocks)


def _interval(
    estimate: float,
    standard_error: float,
    critical: float,
    *,
    probability: bool,
) -> tuple[float, float]:
    lower = estimate - critical * standard_error
    upper = estimate + critical * standard_error
    if probability:
        return max(0.0, lower), min(1.0, upper)
    return max(-1.0, lower), min(1.0, upper)


def _probability_contrast_rows_binary(
    fitted: Any,
    design: _Design,
    specification: Mapping[str, Any],
    inference: Mapping[str, Any],
) -> list[dict[str, Any]]:
    output = []
    covariance = inference["matrix"]
    critical = _critical_value(specification["confidence_level"], inference)
    focal = specification["focal_action_key"]
    for variable_id, indexes in design.indexes_by_variable.items():
        if not indexes:
            continue
        columns = [design.terms[index]["term_name"] for index in indexes]
        reference_matrix = design.matrix.copy()
        reference_matrix[columns] = 0.0
        x_reference = reference_matrix.to_numpy(dtype=float)
        p_reference = np.asarray(fitted.predict(reference_matrix), dtype=float)
        gradient_reference = _binary_probability_gradient(x_reference, p_reference)
        average_reference = float(np.mean(p_reference))
        se_reference = float(
            np.sqrt(_variance_from_gradient(gradient_reference, covariance))
        )
        ref_lower, ref_upper = _interval(
            average_reference, se_reference, critical, probability=True
        )
        for index in indexes:
            comparison_matrix = reference_matrix.copy()
            comparison_matrix[design.terms[index]["term_name"]] = 1.0
            x_comparison = comparison_matrix.to_numpy(dtype=float)
            p_comparison = np.asarray(fitted.predict(comparison_matrix), dtype=float)
            gradient_comparison = _binary_probability_gradient(
                x_comparison, p_comparison
            )
            average_comparison = float(np.mean(p_comparison))
            se_comparison = float(
                np.sqrt(_variance_from_gradient(gradient_comparison, covariance))
            )
            comp_lower, comp_upper = _interval(
                average_comparison, se_comparison, critical, probability=True
            )
            change = average_comparison - average_reference
            change_gradient = gradient_comparison - gradient_reference
            change_se = float(
                np.sqrt(_variance_from_gradient(change_gradient, covariance))
            )
            change_lower, change_upper = _interval(
                change, change_se, critical, probability=False
            )
            term = design.terms[index]
            output.append(
                {
                    "variable_id": variable_id,
                    "variable_role": term["variable_role"],
                    "outcome_key": focal,
                    "reference_level": design.references[variable_id],
                    "comparison_level": term["comparison_level"],
                    "probability_reference": average_reference,
                    "probability_reference_standard_error": se_reference,
                    "probability_reference_ci_lower": ref_lower,
                    "probability_reference_ci_upper": ref_upper,
                    "probability_comparison": average_comparison,
                    "probability_comparison_standard_error": se_comparison,
                    "probability_comparison_ci_lower": comp_lower,
                    "probability_comparison_ci_upper": comp_upper,
                    "probability_change": change,
                    "probability_change_standard_error": change_se,
                    "probability_change_ci_lower": change_lower,
                    "probability_change_ci_upper": change_upper,
                    "confidence_level": specification["confidence_level"],
                }
            )
    return output


def _probability_contrast_rows_multinomial(
    fitted: Any,
    design: _Design,
    specification: Mapping[str, Any],
    inference: Mapping[str, Any],
    outcome_order: list[str],
) -> list[dict[str, Any]]:
    output = []
    covariance = inference["matrix"]
    critical = _critical_value(specification["confidence_level"], inference)
    for variable_id, indexes in design.indexes_by_variable.items():
        if not indexes:
            continue
        columns = [design.terms[index]["term_name"] for index in indexes]
        reference_matrix = design.matrix.copy()
        reference_matrix[columns] = 0.0
        x_reference = reference_matrix.to_numpy(dtype=float)
        probabilities_reference = np.asarray(
            fitted.predict(reference_matrix), dtype=float
        )
        for index in indexes:
            comparison_matrix = reference_matrix.copy()
            comparison_matrix[design.terms[index]["term_name"]] = 1.0
            x_comparison = comparison_matrix.to_numpy(dtype=float)
            probabilities_comparison = np.asarray(
                fitted.predict(comparison_matrix), dtype=float
            )
            term = design.terms[index]
            for outcome_index, outcome_key in enumerate(outcome_order):
                average_reference = float(
                    probabilities_reference[:, outcome_index].mean()
                )
                average_comparison = float(
                    probabilities_comparison[:, outcome_index].mean()
                )
                gradient_reference = _multinomial_probability_gradient(
                    x_reference, probabilities_reference, outcome_index
                )
                gradient_comparison = _multinomial_probability_gradient(
                    x_comparison, probabilities_comparison, outcome_index
                )
                se_reference = float(
                    np.sqrt(_variance_from_gradient(gradient_reference, covariance))
                )
                se_comparison = float(
                    np.sqrt(_variance_from_gradient(gradient_comparison, covariance))
                )
                change = average_comparison - average_reference
                change_se = float(
                    np.sqrt(
                        _variance_from_gradient(
                            gradient_comparison - gradient_reference, covariance
                        )
                    )
                )
                ref_lower, ref_upper = _interval(
                    average_reference, se_reference, critical, probability=True
                )
                comp_lower, comp_upper = _interval(
                    average_comparison, se_comparison, critical, probability=True
                )
                change_lower, change_upper = _interval(
                    change, change_se, critical, probability=False
                )
                output.append(
                    {
                        "variable_id": variable_id,
                        "variable_role": term["variable_role"],
                        "outcome_key": outcome_key,
                        "reference_level": design.references[variable_id],
                        "comparison_level": term["comparison_level"],
                        "probability_reference": average_reference,
                        "probability_reference_standard_error": se_reference,
                        "probability_reference_ci_lower": ref_lower,
                        "probability_reference_ci_upper": ref_upper,
                        "probability_comparison": average_comparison,
                        "probability_comparison_standard_error": se_comparison,
                        "probability_comparison_ci_lower": comp_lower,
                        "probability_comparison_ci_upper": comp_upper,
                        "probability_change": change,
                        "probability_change_standard_error": change_se,
                        "probability_change_ci_lower": change_lower,
                        "probability_change_ci_upper": change_upper,
                        "confidence_level": specification["confidence_level"],
                    }
                )
    return output


def _binary_diagnostics(
    y: np.ndarray,
    probabilities: np.ndarray,
    specification: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    threshold = float(specification["classification_threshold"])
    predicted = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(matrix[0, 0]),
        int(matrix[0, 1]),
        int(matrix[1, 0]),
        int(matrix[1, 1]),
    )
    specificity = (
        true_negative / (true_negative + false_positive)
        if true_negative + false_positive
        else 0.0
    )
    metrics = [
        {
            "evaluation_scope": "in_sample",
            "metric_scope": "overall",
            "outcome_key": specification["focal_action_key"],
            "threshold": threshold,
            "accuracy": float(accuracy_score(y, predicted)),
            "sensitivity": float(recall_score(y, predicted, zero_division=0)),
            "specificity": float(specificity),
            "precision": float(precision_score(y, predicted, zero_division=0)),
            "f1_score": float(f1_score(y, predicted, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, probabilities)),
            "support": int(len(y)),
        }
    ]
    confusion = []
    labels = [_NOT_FOCAL, specification["focal_action_key"]]
    for actual_index, actual_key in enumerate(labels):
        for predicted_index, predicted_key in enumerate(labels):
            confusion.append(
                {
                    "evaluation_scope": "in_sample",
                    "actual_outcome_key": actual_key,
                    "predicted_outcome_key": predicted_key,
                    "count": int(matrix[actual_index, predicted_index]),
                }
            )
    fpr, tpr, thresholds = roc_curve(y, probabilities)
    curve = [
        {
            "evaluation_scope": "in_sample",
            "curve": "roc",
            "outcome_key": specification["focal_action_key"],
            "point_index": index,
            "threshold": float(value) if np.isfinite(value) else None,
            "false_positive_rate": float(fpr[index]),
            "true_positive_rate": float(tpr[index]),
        }
        for index, value in enumerate(thresholds)
    ]
    return metrics, confusion, curve


def _multinomial_diagnostics(
    y_codes: np.ndarray,
    probabilities: np.ndarray,
    outcome_order: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    predicted = np.argmax(probabilities, axis=1)
    labels = list(range(len(outcome_order)))
    matrix = confusion_matrix(y_codes, predicted, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_codes, predicted, labels=labels, zero_division=0
    )
    metrics = []
    for index, outcome_key in enumerate(outcome_order):
        metrics.append(
            {
                "evaluation_scope": "in_sample",
                "metric_scope": "class",
                "outcome_key": outcome_key,
                "accuracy": None,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1_score": float(f1[index]),
                "support": int(support[index]),
            }
        )
    metrics.append(
        {
            "evaluation_scope": "in_sample",
            "metric_scope": "macro",
            "outcome_key": None,
            "accuracy": float(accuracy_score(y_codes, predicted)),
            "precision": float(np.mean(precision)),
            "recall": float(np.mean(recall)),
            "f1_score": float(np.mean(f1)),
            "support": int(len(y_codes)),
        }
    )
    confusion = []
    for actual_index, actual_key in enumerate(outcome_order):
        for predicted_index, predicted_key in enumerate(outcome_order):
            confusion.append(
                {
                    "evaluation_scope": "in_sample",
                    "actual_outcome_key": actual_key,
                    "predicted_outcome_key": predicted_key,
                    "count": int(matrix[actual_index, predicted_index]),
                }
            )
    return metrics, confusion, []


def _fit_summary(
    fitted: Any,
    specification: Mapping[str, Any],
    inference: Mapping[str, Any],
    design: _Design,
    frame: pd.DataFrame,
    outcome_order: list[str],
) -> dict[str, Any]:
    retvals = getattr(fitted, "mle_retvals", {})
    outcome_counts = {
        str(key): int(count)
        for key, count in sorted(
            frame["__action_key__"].value_counts().items(),
            key=lambda item: str(item[0]),
        )
    }
    focal = specification.get("focal_action_key")
    return {
        "status": "ok",
        "reason": None,
        "model_family": specification["model_family"],
        "observations": int(len(frame)),
        "distinct_agents": int(frame["__agent_id_token__"].nunique()),
        "outcome_order": outcome_order,
        "observed_outcome_counts": outcome_counts,
        "outcome_reference": (
            _NOT_FOCAL
            if specification["model_family"] == "binary_logit"
            else outcome_order[0]
        ),
        "focal_action_key": focal,
        "focal_event_count": outcome_counts.get(str(focal)) if focal else None,
        "non_focal_event_count": (
            int(len(frame) - outcome_counts.get(str(focal), 0)) if focal else None
        ),
        "design_column_count": int(design.matrix.shape[1]),
        "parameter_count": int(len(_parameter_vector(fitted))),
        "design_columns": design.matrix.columns.tolist(),
        "references_used": design.references,
        "covariance_type": inference["type"],
        "reference_distribution": inference["distribution"],
        "denominator_degrees_freedom": inference[
            "denominator_degrees_freedom"
        ],
        "converged": bool(retvals.get("converged", False)),
        "iterations": retvals.get("iterations"),
        "log_likelihood": float(fitted.llf),
        "null_log_likelihood": float(fitted.llnull),
        "aic": float(fitted.aic),
        "bic": float(fitted.bic),
        "mcfadden_pseudo_r_squared": float(fitted.prsquared),
    }


def _validate_fitted(
    fitted: Any,
    design: _Design,
    specification: Mapping[str, Any],
    model_warnings: list[dict[str, Any]],
    *,
    multinomial: bool,
) -> np.ndarray:
    retvals = getattr(fitted, "mle_retvals", {})
    if retvals.get("converged") is not True:
        raise RuntimeError("NON_CONVERGENCE")
    warning_codes = {row["code"] for row in model_warnings}
    if "CONVERGENCE_WARNING" in warning_codes:
        raise RuntimeError("CONVERGENCE_WARNING")
    if "PERFECT_SEPARATION_WARNING" in warning_codes:
        raise RuntimeError("PERFECT_SEPARATION_WARNING")
    params = _parameter_vector(fitted)
    if not np.isfinite(params).all():
        raise RuntimeError("NONFINITE_COEFFICIENTS")
    maximum = float(np.max(np.abs(params)))
    if maximum >= float(specification["extreme_coefficient_threshold"]):
        raise RuntimeError("EXTREME_COEFFICIENTS")
    predictions = np.asarray(fitted.predict(design.matrix), dtype=float)
    if not np.isfinite(predictions).all():
        raise RuntimeError("NONFINITE_PREDICTIONS")
    if (predictions < -1e-12).any() or (predictions > 1.0 + 1e-12).any():
        raise RuntimeError("INVALID_PROBABILITY_RANGE")
    if multinomial:
        if predictions.ndim != 2 or not np.allclose(
            predictions.sum(axis=1), 1.0, atol=1e-6, rtol=0.0
        ):
            raise RuntimeError("INVALID_MULTINOMIAL_PROBABILITIES")
    return predictions


def _empty_result(status: str, reason: str, **details: Any) -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "details": details,
        "fit_summary": {
            "status": status,
            "reason": reason,
            **details,
        },
        "support": [],
        "coefficients": [],
        "predictor_tests": [],
        "probability_contrasts": [],
        "classification_metrics": [],
        "diagnostic_curve": [],
        "confusion_matrix": [],
        "warnings": [],
    }


def fit_categorical_logit(
    frame: pd.DataFrame,
    specification: Mapping[str, Any],
) -> dict[str, Any]:
    """Fit one validated categorical logistic specification.

    Contract/configuration errors must be handled by the Reflection adapter.
    This function converts sample/support limitations into ``not_testable`` and
    numerical model failures into ``failed`` so a batch can continue.
    """

    minimum_cell_count = int(specification["minimum_cell_count"])
    try:
        support, support_warnings = _support_rows(
            frame, specification, minimum_cell_count
        )
        design = _build_design(frame, specification)
        observed_actions = _sorted_levels(frame["__action_key__"])
        counts = frame["__action_key__"].value_counts().to_dict()
        model_family = specification["model_family"]

        if model_family == "binary_logit":
            focal = specification["focal_action_key"]
            if focal not in observed_actions:
                raise _NotTestable(
                    "FOCAL_ACTION_NOT_OBSERVED", focal_action_key=focal
                )
            y = frame["__action_key__"].eq(focal).astype(int).to_numpy()
            focal_count = int(y.sum())
            non_focal_count = int(len(y) - focal_count)
            if min(focal_count, non_focal_count) < minimum_cell_count:
                raise _NotTestable(
                    "INSUFFICIENT_BINARY_CLASS_SUPPORT",
                    focal_count=focal_count,
                    non_focal_count=non_focal_count,
                    minimum_required=minimum_cell_count,
                )
            parameter_count = int(design.matrix.shape[1])
            if len(frame) <= parameter_count:
                raise _NotTestable(
                    "PARAMETER_SATURATED_MODEL",
                    observations=len(frame),
                    parameter_count=parameter_count,
                )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fit_options = {}
                if specification["covariance"]["type"] in {"hc1", "hc3"}:
                    fit_options["cov_type"] = specification["covariance"][
                        "type"
                    ].upper()
                fitted = sm.Logit(y, design.matrix).fit(
                    disp=False,
                    maxiter=int(specification["max_iterations"]),
                    warn_convergence=True,
                    **fit_options,
                )
            model_warnings = _warning_payload(caught)
            predictions = _validate_fitted(
                fitted,
                design,
                specification,
                model_warnings,
                multinomial=False,
            )
            inference = _selected_covariance(fitted, specification, frame)
            outcome_order = [_NOT_FOCAL, focal]
            coefficients = _coefficient_rows_binary(
                fitted, design, specification, inference
            )
            probability_contrasts = _probability_contrast_rows_binary(
                fitted, design, specification, inference
            )
            metrics, confusion, curve = _binary_diagnostics(
                y, predictions, specification
            )
        elif model_family == "multinomial_logit":
            reference = specification["outcome_reference_action_key"]
            if reference not in observed_actions:
                raise _NotTestable(
                    "OUTCOME_REFERENCE_NOT_OBSERVED",
                    outcome_reference_action_key=reference,
                )
            if len(observed_actions) < 3:
                raise _NotTestable(
                    "MULTINOMIAL_REQUIRES_THREE_OUTCOMES",
                    observed_outcomes=observed_actions,
                )
            insufficient = {
                key: int(count)
                for key, count in counts.items()
                if int(count) < minimum_cell_count
            }
            if insufficient:
                raise _NotTestable(
                    "INSUFFICIENT_MULTINOMIAL_CLASS_SUPPORT",
                    insufficient_outcomes=insufficient,
                    minimum_required=minimum_cell_count,
                )
            outcome_order = [reference] + sorted(
                [key for key in observed_actions if key != reference]
            )
            categorical = pd.Categorical(
                frame["__action_key__"], categories=outcome_order, ordered=False
            )
            y_codes = categorical.codes
            parameter_count = int(design.matrix.shape[1] * (len(outcome_order) - 1))
            if len(frame) <= parameter_count:
                raise _NotTestable(
                    "PARAMETER_SATURATED_MODEL",
                    observations=len(frame),
                    parameter_count=parameter_count,
                )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fit_options = {}
                if specification["covariance"]["type"] in {"hc1", "hc3"}:
                    fit_options["cov_type"] = specification["covariance"][
                        "type"
                    ].upper()
                fitted = sm.MNLogit(y_codes, design.matrix).fit(
                    disp=False,
                    maxiter=int(specification["max_iterations"]),
                    warn_convergence=True,
                    **fit_options,
                )
            model_warnings = _warning_payload(caught)
            predictions = _validate_fitted(
                fitted,
                design,
                specification,
                model_warnings,
                multinomial=True,
            )
            inference = _selected_covariance(fitted, specification, frame)
            coefficients = _coefficient_rows_multinomial(
                fitted, design, specification, inference, outcome_order
            )
            probability_contrasts = _probability_contrast_rows_multinomial(
                fitted, design, specification, inference, outcome_order
            )
            metrics, confusion, curve = _multinomial_diagnostics(
                y_codes, predictions, outcome_order
            )
        else:  # pragma: no cover - validated by the adapter.
            raise ValueError(f"Unsupported model family: {model_family}")

        predictor_tests = _predictor_test_rows(
            fitted,
            design,
            specification,
            inference,
            len(outcome_order),
        )
        fit_summary = _fit_summary(
            fitted,
            specification,
            inference,
            design,
            frame,
            outcome_order,
        )
        return {
            "status": "ok",
            "reason": None,
            "details": {},
            "fit_summary": fit_summary,
            "support": support,
            "coefficients": coefficients,
            "predictor_tests": predictor_tests,
            "probability_contrasts": probability_contrasts,
            "classification_metrics": metrics,
            "diagnostic_curve": curve,
            "confusion_matrix": confusion,
            "warnings": support_warnings
            + model_warnings
            + list(inference["warnings"]),
        }
    except _NotTestable as exc:
        result = _empty_result("not_testable", exc.reason, **exc.details)
        if "support" in locals():
            result["support"] = support
            result["warnings"] = support_warnings
        return result
    except PerfectSeparationError:
        result = _empty_result("failed", "PERFECT_SEPARATION")
        if "support" in locals():
            result["support"] = support
            result["warnings"] = support_warnings
        return result
    except Exception as exc:
        result = _empty_result(
            "failed",
            str(exc) if str(exc).isupper() else "MODEL_ERROR",
            error_type=exc.__class__.__name__,
        )
        if "support" in locals():
            result["support"] = support
            result["warnings"] = support_warnings
        return result


__all__ = ["fit_categorical_logit"]
