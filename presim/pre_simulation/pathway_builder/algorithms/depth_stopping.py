"""Versioned depth stopping, independent of generation and duplicate removal."""

from numbers import Integral, Real
import math

LEGACY_DEPTH_STOP_RULE = "delta_eff_v1"
NOVELTY_DEPTH_STOP_RULE = "novelty_yield_v1"
DEFAULT_NOVELTY_THRESHOLD = 0.30


class CalibrationReviewError(RuntimeError):
    """A depth review must be retried before its results can be committed."""

    def __init__(self, message, *, diagnostics=None):
        super().__init__(message)
        self.diagnostics = dict(diagnostics or {})


def validate_stopping_settings(rule, threshold, patience):
    if rule not in {LEGACY_DEPTH_STOP_RULE, NOVELTY_DEPTH_STOP_RULE}:
        raise ValueError(f"Unknown depth stopping rule: {rule}")
    if rule == LEGACY_DEPTH_STOP_RULE:
        return
    if (isinstance(threshold, bool) or not isinstance(threshold, Real)
            or not math.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("Novelty yield threshold must be a finite number from 0 to 1.")
    if isinstance(patience, bool) or not isinstance(patience, Integral) or not 1 <= patience <= 10:
        raise ValueError("Consecutive low-yield depths must be an integer from 1 to 10.")


def fresh_stopping_settings(payload):
    """Upgrade a new run's settings; never call this while resuming a run."""
    result = dict(payload or {})
    if result.get("depth_stop_rule") != NOVELTY_DEPTH_STOP_RULE:
        result["novelty_yield_threshold"] = DEFAULT_NOVELTY_THRESHOLD
        result["depth_patience"] = 1
    result["depth_stop_rule"] = NOVELTY_DEPTH_STOP_RULE
    result.setdefault("novelty_yield_threshold", DEFAULT_NOVELTY_THRESHOLD)
    result.setdefault("depth_patience", 1)
    validate_stopping_settings(result["depth_stop_rule"], result["novelty_yield_threshold"], result["depth_patience"])
    return result


def novelty_yield(metrics):
    raw, retained = metrics.get("raw_count"), metrics.get("retained_count")
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in (raw, retained)):
        raise CalibrationReviewError("Depth review counts must be integers. Retry the depth review.")
    if raw <= 0 or not 0 <= retained <= raw:
        raise CalibrationReviewError("Depth review requires 0 <= retained <= generated and generated > 0. Retry the depth review.")
    return retained / raw


def calibration_stop_explanation(controller):
    depth = controller.get("calibrated_depth")
    history = controller.get("depth_permission_by_depth") or {}
    permission = history.get(depth) or history.get(str(depth)) or {}
    return str(permission.get("explanation") or "")


def decide_novelty_permission(*, completed_depth, max_depth, metrics, threshold,
                             patience, permission_history=None, recent_stop_history=None):
    validate_stopping_settings(NOVELTY_DEPTH_STOP_RULE, threshold, patience)
    observed = novelty_yield(metrics)
    low = completed_depth >= 3 and observed < threshold
    streak = 0
    if low:
        streak = 1
        if permission_history is not None:
            history = {int(depth): value for depth, value in permission_history.items()}
            for depth in range(completed_depth - 1, 2, -1):
                previous = history.get(depth, {})
                if (previous.get("depth_stop_rule") != NOVELTY_DEPTH_STOP_RULE
                        or not previous.get("stop_indicator", False)):
                    break
                streak += 1
        else:
            for previous in reversed(recent_stop_history or []):
                if not previous:
                    break
                streak += 1
    triggered = streak >= patience
    ceiling = completed_depth >= max_depth
    reason = ("max_depth_ceiling_reached" if ceiling else
              "depth2_bootstrap" if completed_depth == 2 else
              "novelty_yield_stop" if triggered else "novelty_yield_continue")
    if ceiling:
        explanation = f"Stopped at the configured maximum pathway depth ({completed_depth})."
    elif completed_depth == 2:
        explanation = "Continuing after the required baseline depth."
    else:
        action = "Stopped" if triggered else "Continuing"
        relation = "below" if low else "at or above"
        explanation = (f"{action} after depth {completed_depth}: {metrics['retained_count']} of "
                       f"{metrics['raw_count']} pathways retained ({observed:.1%}), "
                       f"{relation} {threshold:.0%}.")
        if low and patience > 1:
            explanation += f" Consecutive low-yield depths: {streak} of {patience}."
    return dict(completed_depth=completed_depth, next_depth=completed_depth + 1,
                can_continue=not (ceiling or triggered), reason=reason, explanation=explanation,
                metrics=dict(metrics), depth_stop_rule=NOVELTY_DEPTH_STOP_RULE,
                novelty_yield_threshold=float(threshold), observed_yield=observed,
                consecutive_low_yield_count=streak, stop_indicator=low,
                patience_triggered=triggered, low_gain_count=streak, low_gain_limit=patience,
                low_gain_remaining=max(0, patience - streak))
