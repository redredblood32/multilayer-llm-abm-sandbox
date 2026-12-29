"""
final_result_quality_testing_module.py — Built-in Quality Scoring
==================================================================

Purpose
-------
After the optimiser produces a final set of synthetic profiles, this module
scores how well the realised marginal distribution of each variable matches
its target distribution.  The score is the **Total Variation Distance (TVD)**
between the two discrete distributions.

Theory
------
For a single categorical variable with categories k = 1, …, K:

    TVD  =  ½  Σ_k  | p_k  −  q_k |

where

    p_k  = target proportion for category k
    q_k  = realised (synthetic) proportion for category k

Step 1 — Absolute differences
    Compute  | p_k − q_k |  for every category.

Step 2 — Sum
    Add all absolute differences.

Step 3 — Halve
    Divide the sum by 2.

Why the factor ½
----------------
Because proportions must sum to 1, any surplus in one category is exactly
matched by a deficit elsewhere.  The raw sum of absolute differences
double-counts the mismatch (once as surplus, once as deficit), so dividing
by 2 gives the actual amount of probability mass that is misplaced.

Interpretation
--------------
TVD lives in [0, 1].

    TVD = 0    →  perfect match; every category hits its target exactly.
    TVD = 1    →  complete mismatch; the two distributions put all their
                  mass on non-overlapping categories.

The value tells you the minimum fraction of mass you would have to move
from overrepresented categories to underrepresented categories to recover
the target marginal.  Equivalently, it is the largest possible difference
in probability that the two distributions can assign to the same event.

Reading the number:

    0.02  →   2% of mass misplaced
    0.07  →   7% of mass misplaced
    0.15  →  15% of mass misplaced

TVD is also equal to half the L1 distance between the two probability
vectors, and on discrete distributions it equals the maximum difference
in probability assigned to any single event by the two distributions.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


STAGE1_TARGET_FIT_FIELDS = (
    "agent_type",
    "var_name",
    "value",
    "target",
    "stage_1_achieved",
    "stage_1_tvd",
)
STAGE1_MMR_COMPARISON_FIELDS = (
    "agent_type",
    "var_name",
    "value",
    "target",
    "stage_1_achieved",
    "stage_2_achieved",
    "improvement",
    "stage_1_tvd",
    "stage_2_tvd",
)
POPULATION_LOG_ZERO_FLOOR = 0.00001


def population_count_log(value: Any) -> float:
    """Return ln(count), substituting a small positive floor for zero."""
    count = float(value or 0.0)
    if not math.isfinite(count) or count < 0.0:
        raise ValueError("Population trend counts must be finite and non-negative")
    return math.log(count if count > 0.0 else POPULATION_LOG_ZERO_FLOOR)


def compute_tvd_scores(marginals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute per-variable TVD scores from final marginals.

    Parameters
    ----------
    marginals : list[dict]
        The marginals list produced by ``State.snapshot()`` or stored in the
        run payload.  Each entry must contain at least ``variable``,
        ``target_proportion``, and ``realised_proportion``.

    Returns
    -------
    list[dict]
        One entry per variable with keys ``variable``, ``tvd``, and
        ``description``.  The list preserves the variable ordering from
        the input.
    """
    # ── Group marginal rows by variable (preserving order) ─────────
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in marginals:
        var = row.get("variable", "")
        grouped.setdefault(var, []).append(row)

    # ── Compute TVD per variable ───────────────────────────────────
    scores: list[dict[str, Any]] = []
    for variable, rows in grouped.items():
        abs_sum = sum(
            abs(
                float(r.get("target_proportion", 0.0))
                - float(r.get("realised_proportion", 0.0))
            )
            for r in rows
        )
        tvd = 0.5 * abs_sum
        scores.append(
            {
                "variable": variable,
                "tvd": round(tvd, 6),
                "description": f"{tvd * 100:.1f}% of mass misplaced",
            }
        )

    return scores


def _marginal_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("variable") or ""), str(row.get("value") or "")


def _marginal_index(
    marginals: Sequence[dict[str, Any]],
    *,
    label: str,
) -> dict[tuple[str, str], dict[str, Any]]:
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for raw_row in marginals:
        row = dict(raw_row)
        key = _marginal_key(row)
        if not all(key):
            raise ValueError(f"{label} contains a marginal without variable and value")
        if key in index:
            raise ValueError(
                f"{label} contains duplicate marginal {key[0]}={key[1]}"
            )
        index[key] = row
    return index


def _tvd_lookup(
    marginals: Sequence[dict[str, Any]],
) -> dict[str, float]:
    return {
        str(score["variable"]): float(score["tvd"])
        for score in compute_tvd_scores([dict(row) for row in marginals])
    }


def _proportion(row: dict[str, Any], field: str, *, label: str) -> float:
    value = float(row.get(field, 0.0) or 0.0)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        variable, category = _marginal_key(row)
        raise ValueError(
            f"{label} {field} must be in [0, 1] for "
            f"{variable}={category}"
        )
    return value


def build_stage1_target_fit_rows(
    agent_type: str,
    stage1_marginals: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build ordered, numeric Stage 1 target-fit rows for UI and output."""

    rows = [dict(row) for row in stage1_marginals]
    _marginal_index(rows, label="Stage 1 result")
    for row in rows:
        _proportion(row, "target_proportion", label="Stage 1 result")
        _proportion(row, "realised_proportion", label="Stage 1 result")
    tvd_by_variable = _tvd_lookup(rows)
    return [
        {
            "agent_type": str(agent_type),
            "var_name": str(row.get("variable") or ""),
            "value": str(row.get("value") or ""),
            "target": _proportion(
                row,
                "target_proportion",
                label="Stage 1 result",
            ),
            "stage_1_achieved": _proportion(
                row,
                "realised_proportion",
                label="Stage 1 result",
            ),
            "stage_1_tvd": tvd_by_variable[str(row.get("variable") or "")],
        }
        for row in rows
    ]


def build_stage1_mmr_comparison_rows(
    agent_type: str,
    stage1_marginals: Sequence[dict[str, Any]],
    stage2_marginals: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compare a frozen Stage 1 result with one live or completed MMR result."""

    stage1_rows = [dict(row) for row in stage1_marginals]
    stage2_rows = [dict(row) for row in stage2_marginals]
    stage1 = _marginal_index(stage1_rows, label="Stage 1 result")
    stage2 = _marginal_index(stage2_rows, label="Stage 2 result")
    for row in stage1_rows:
        _proportion(row, "target_proportion", label="Stage 1 result")
        _proportion(row, "realised_proportion", label="Stage 1 result")
    for row in stage2_rows:
        _proportion(row, "target_proportion", label="Stage 2 result")
        _proportion(row, "realised_proportion", label="Stage 2 result")
    if set(stage1) != set(stage2):
        missing = sorted(set(stage1) - set(stage2))
        additional = sorted(set(stage2) - set(stage1))
        raise ValueError(
            "Stage 1 and Stage 2 marginal keys do not match "
            f"(missing={missing!r}, additional={additional!r})"
        )

    stage1_tvd = _tvd_lookup(stage1_rows)
    stage2_tvd = _tvd_lookup(stage2_rows)
    output: list[dict[str, Any]] = []
    for stage1_row in stage1_rows:
        key = _marginal_key(stage1_row)
        stage2_row = stage2[key]
        target = _proportion(
            stage1_row,
            "target_proportion",
            label="Stage 1 result",
        )
        stage2_target = _proportion(
            stage2_row,
            "target_proportion",
            label="Stage 2 result",
        )
        if abs(target - stage2_target) > 1e-12:
            raise ValueError(
                "Stage 1 and Stage 2 targets do not match for "
                f"{key[0]}={key[1]}"
            )
        stage1_achieved = _proportion(
            stage1_row,
            "realised_proportion",
            label="Stage 1 result",
        )
        stage2_achieved = _proportion(
            stage2_row,
            "realised_proportion",
            label="Stage 2 result",
        )
        output.append(
            {
                "agent_type": str(agent_type),
                "var_name": key[0],
                "value": key[1],
                "target": target,
                "stage_1_achieved": stage1_achieved,
                "stage_2_achieved": stage2_achieved,
                "improvement": (
                    abs(stage1_achieved - target)
                    - abs(stage2_achieved - target)
                ),
                "stage_1_tvd": stage1_tvd[key[0]],
                "stage_2_tvd": stage2_tvd[key[0]],
            }
        )
    return output


__all__ = [
    "POPULATION_LOG_ZERO_FLOOR",
    "STAGE1_MMR_COMPARISON_FIELDS",
    "STAGE1_TARGET_FIT_FIELDS",
    "build_stage1_mmr_comparison_rows",
    "build_stage1_target_fit_rows",
    "compute_tvd_scores",
    "population_count_log",
]
