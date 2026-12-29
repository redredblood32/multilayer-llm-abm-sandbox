"""Pure state machine for staged, human-approved cohort clustering."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from reflection_engine.Reflection_engine_main.processing.som_topology_hierarchical import (
    GROUPING_CANDIDATE_SCHEMA_VERSION,
    SOM_CANDIDATE_SCHEMA_VERSION,
    build_hierarchical_candidate,
    build_som_candidate,
    som_eligibility,
)


CLUSTERING_REVIEW_SCHEMA_VERSION = "reflection_clustering_review.v1"
REVIEW_STATUSES = frozenset(
    {"awaiting_som", "awaiting_grouping", "ready_to_finalize", "complete"}
)


class ClusteringReviewError(ValueError):
    """Raised when a review transition violates the frozen workflow."""


def build_clustering_review(
    *,
    run_id: str,
    numerical_rows: Sequence[Mapping[str, Any]],
    decomposition_hash: str,
) -> dict[str, Any]:
    """Create the initial review state from frozen decomposition vectors."""

    clean_run_id = str(run_id or "").strip()
    clean_hash = str(decomposition_hash or "").strip()
    if not clean_run_id or not clean_hash:
        raise ClusteringReviewError("run_id and decomposition_hash are required")
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in numerical_rows:
        if not isinstance(row, Mapping):
            raise TypeError("numerical_rows must contain objects")
        cohort_id = str(
            row.get("cohort_id") or row.get("comparison_group_id") or ""
        ).strip()
        if not cohort_id:
            raise ClusteringReviewError("Every numerical row requires cohort_id")
        grouped.setdefault(cohort_id, []).append(row)
    cohorts: dict[str, dict[str, Any]] = {}
    for cohort_id in sorted(grouped):
        eligibility = som_eligibility(grouped[cohort_id], cohort_id=cohort_id)
        cohorts[cohort_id] = {
            "cohort_id": cohort_id,
            "eligibility": eligibility,
            "som_candidate": None,
            "confirmed_som_attempt_id": None,
            "grouping_attempts": {},
            "confirmed_grouping_attempt_id": None,
            "grouping_abstention": None,
        }
    review = {
        "schema_version": CLUSTERING_REVIEW_SCHEMA_VERSION,
        "run_id": clean_run_id,
        "revision": 0,
        "decomposition_hash": clean_hash,
        "status": "awaiting_som",
        "cohorts": cohorts,
    }
    return _refresh(review)


def record_som_candidate(
    review: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    expected_revision: int,
) -> dict[str, Any]:
    updated = _transition_copy(review, expected_revision)
    if candidate.get("schema_version") != SOM_CANDIDATE_SCHEMA_VERSION:
        raise ClusteringReviewError("Unsupported SOM candidate schema")
    cohort = _cohort(updated, str(candidate.get("cohort_id") or ""))
    if not cohort["eligibility"].get("eligible"):
        raise ClusteringReviewError("An ineligible cohort cannot receive a SOM")
    previous = cohort.get("som_candidate")
    if (
        isinstance(previous, dict)
        and previous.get("attempt_id") == candidate.get("attempt_id")
        and previous.get("attempt_sha256") != candidate.get("attempt_sha256")
    ):
        raise ClusteringReviewError("Truncated SOM attempt-ID collision")
    if previous is not None and previous.get("attempt_id") != candidate.get(
        "attempt_id"
    ):
        # The formula currently yields one deterministic SOM.  Retain the
        # invalidation behaviour so a future configuration revision stays safe.
        cohort["confirmed_som_attempt_id"] = None
        cohort["confirmed_grouping_attempt_id"] = None
        cohort["grouping_abstention"] = None
        for attempt in cohort["grouping_attempts"].values():
            attempt["audit_status"] = "stale_som"
    cohort["som_candidate"] = _copy(candidate)
    return _commit(updated)


def confirm_som_candidate(
    review: Mapping[str, Any],
    *,
    cohort_id: str,
    attempt_id: str,
    expected_revision: int,
) -> dict[str, Any]:
    updated = _transition_copy(review, expected_revision)
    cohort = _cohort(updated, cohort_id)
    candidate = cohort.get("som_candidate")
    if not isinstance(candidate, dict) or candidate.get("attempt_id") != attempt_id:
        raise ClusteringReviewError("The selected SOM attempt is unavailable")
    cohort["confirmed_som_attempt_id"] = attempt_id
    return _commit(updated)


def record_grouping_candidate(
    review: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    expected_revision: int,
) -> dict[str, Any]:
    updated = _transition_copy(review, expected_revision)
    if updated.get("status") == "awaiting_som":
        raise ClusteringReviewError(
            "All eligible SOM candidates must be confirmed before grouping"
        )
    if candidate.get("schema_version") != GROUPING_CANDIDATE_SCHEMA_VERSION:
        raise ClusteringReviewError("Unsupported grouping candidate schema")
    cohort = _cohort(updated, str(candidate.get("cohort_id") or ""))
    if candidate.get("som_attempt_id") != cohort.get(
        "confirmed_som_attempt_id"
    ):
        raise ClusteringReviewError(
            "Grouping candidate does not use the confirmed SOM"
        )
    attempt = _copy(candidate)
    attempt["audit_status"] = "available"
    attempt_id = str(candidate["attempt_id"])
    existing = cohort["grouping_attempts"].get(attempt_id)
    if (
        isinstance(existing, dict)
        and existing.get("attempt_sha256") != attempt.get("attempt_sha256")
    ):
        raise ClusteringReviewError("Truncated grouping attempt-ID collision")
    cohort["grouping_attempts"][attempt_id] = attempt
    return _commit(updated)


def confirm_grouping_candidate(
    review: Mapping[str, Any],
    *,
    cohort_id: str,
    attempt_id: str,
    expected_revision: int,
) -> dict[str, Any]:
    updated = _transition_copy(review, expected_revision)
    cohort = _cohort(updated, cohort_id)
    attempt = cohort["grouping_attempts"].get(str(attempt_id))
    if not isinstance(attempt, dict):
        raise ClusteringReviewError("The selected grouping attempt is unavailable")
    if attempt.get("audit_status") != "available":
        raise ClusteringReviewError("A stale grouping attempt cannot be confirmed")
    if not attempt.get("confirmable"):
        raise ClusteringReviewError(
            "Grouping attempts with undersized groups cannot be confirmed"
        )
    if attempt.get("som_attempt_id") != cohort.get(
        "confirmed_som_attempt_id"
    ):
        raise ClusteringReviewError("Grouping attempt uses a different SOM")
    cohort["confirmed_grouping_attempt_id"] = str(attempt_id)
    cohort["grouping_abstention"] = None
    return _commit(updated)


def abstain_from_grouping(
    review: Mapping[str, Any],
    *,
    cohort_id: str,
    reason: str,
    expected_revision: int,
) -> dict[str, Any]:
    updated = _transition_copy(review, expected_revision)
    if updated.get("status") == "awaiting_som":
        raise ClusteringReviewError(
            "All eligible SOM candidates must be confirmed before grouping"
        )
    clean_reason = " ".join(str(reason or "").split())
    if not clean_reason:
        raise ClusteringReviewError("A grouping abstention requires a reason")
    cohort = _cohort(updated, cohort_id)
    if not cohort["eligibility"].get("eligible"):
        raise ClusteringReviewError("An ineligible cohort is already non-operational")
    if not cohort.get("confirmed_som_attempt_id"):
        raise ClusteringReviewError("A SOM must be confirmed before abstaining")
    cohort["confirmed_grouping_attempt_id"] = None
    cohort["grouping_abstention"] = {
        "reason": clean_reason,
        "disposition": "no_acceptable_grouping",
    }
    return _commit(updated)


def mark_review_complete(
    review: Mapping[str, Any], *, expected_revision: int
) -> dict[str, Any]:
    updated = _transition_copy(review, expected_revision)
    refreshed = _refresh(updated)
    if refreshed["status"] != "ready_to_finalize":
        raise ClusteringReviewError("Clustering review is not ready to finalize")
    refreshed["status"] = "complete"
    refreshed["revision"] = int(refreshed["revision"]) + 1
    return refreshed


def review_counts(review: Mapping[str, Any]) -> dict[str, int]:
    validated = validate_clustering_review(review)
    cohorts = list(validated["cohorts"].values())
    eligible = [row for row in cohorts if row["eligibility"].get("eligible")]
    return {
        "cohort_count": len(cohorts),
        "eligible_cohort_count": len(eligible),
        "insufficient_cohort_count": len(cohorts) - len(eligible),
        "confirmed_som_count": sum(
            bool(row.get("confirmed_som_attempt_id")) for row in eligible
        ),
        "confirmed_grouping_count": sum(
            bool(row.get("confirmed_grouping_attempt_id")) for row in eligible
        ),
        "grouping_abstention_count": sum(
            bool(row.get("grouping_abstention")) for row in eligible
        ),
    }


def validate_clustering_review(review: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(review, Mapping):
        raise TypeError("clustering_review must be an object")
    value = _copy(review)
    if value.get("schema_version") != CLUSTERING_REVIEW_SCHEMA_VERSION:
        raise ClusteringReviewError("Unsupported clustering review schema")
    if value.get("status") not in REVIEW_STATUSES:
        raise ClusteringReviewError("Unsupported clustering review status")
    if not isinstance(value.get("revision"), int) or value["revision"] < 0:
        raise ClusteringReviewError("Clustering review revision is invalid")
    if not str(value.get("run_id") or "").strip() or not str(
        value.get("decomposition_hash") or ""
    ).strip():
        raise ClusteringReviewError("Clustering review identities are incomplete")
    cohorts = value.get("cohorts")
    if not isinstance(cohorts, dict):
        raise ClusteringReviewError("Clustering review cohorts must be an object")
    for cohort_id, row in cohorts.items():
        if not isinstance(row, dict) or row.get("cohort_id") != cohort_id:
            raise ClusteringReviewError("Clustering review cohort identity mismatch")
        if not isinstance(row.get("eligibility"), dict):
            raise ClusteringReviewError("Clustering review eligibility is missing")
        if not isinstance(row.get("grouping_attempts"), dict):
            raise ClusteringReviewError("Grouping attempts must be an object")
    return value


def validate_review_against_numerical_rows(
    review: Mapping[str, Any],
    numerical_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Rebuild deterministic candidates and reject stale or altered review data."""

    value = validate_clustering_review(review)
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in numerical_rows:
        if not isinstance(row, Mapping):
            raise TypeError("numerical_rows must contain objects")
        cohort_id = str(
            row.get("cohort_id") or row.get("comparison_group_id") or ""
        ).strip()
        if not cohort_id:
            raise ClusteringReviewError("Every numerical row requires cohort_id")
        grouped.setdefault(cohort_id, []).append(row)
    if set(grouped) != set(value["cohorts"]):
        raise ClusteringReviewError(
            "Clustering review cohort coverage differs from decomposition"
        )

    for cohort_id in sorted(grouped):
        state = value["cohorts"][cohort_id]
        expected_eligibility = som_eligibility(
            grouped[cohort_id], cohort_id=cohort_id
        )
        if state["eligibility"] != expected_eligibility:
            raise ClusteringReviewError(
                f"Cohort {cohort_id!r} eligibility or formula sizing changed"
            )
        som = state.get("som_candidate")
        if not expected_eligibility["eligible"]:
            if som is not None or state.get("confirmed_som_attempt_id"):
                raise ClusteringReviewError(
                    f"Ineligible cohort {cohort_id!r} contains a SOM"
                )
            continue
        if som is None:
            if value["status"] != "awaiting_som":
                raise ClusteringReviewError(
                    f"Eligible cohort {cohort_id!r} is missing its SOM"
                )
            continue
        rebuilt_som = build_som_candidate(grouped[cohort_id], cohort_id=cohort_id)
        if som != rebuilt_som:
            raise ClusteringReviewError(
                f"Cohort {cohort_id!r} SOM candidate failed deterministic replay"
            )
        confirmed_som_id = state.get("confirmed_som_attempt_id")
        if confirmed_som_id and confirmed_som_id != som["attempt_id"]:
            raise ClusteringReviewError(
                f"Cohort {cohort_id!r} confirmed a different SOM"
            )
        for attempt_id, attempt in state["grouping_attempts"].items():
            if attempt.get("audit_status") == "stale_som":
                if attempt_id == state.get("confirmed_grouping_attempt_id"):
                    raise ClusteringReviewError("A stale grouping is confirmed")
                continue
            if attempt.get("audit_status") != "available":
                raise ClusteringReviewError("Unsupported grouping audit status")
            rebuilt = build_hierarchical_candidate(
                rebuilt_som,
                n_clusters=int(attempt.get("n_clusters")),
            )
            rebuilt["audit_status"] = "available"
            if attempt_id != rebuilt["attempt_id"] or attempt != rebuilt:
                raise ClusteringReviewError(
                    f"Grouping attempt {attempt_id!r} failed deterministic replay"
                )
        selected = state.get("confirmed_grouping_attempt_id")
        if selected:
            attempt = state["grouping_attempts"].get(selected)
            if not isinstance(attempt, dict) or not attempt.get("confirmable"):
                raise ClusteringReviewError(
                    f"Cohort {cohort_id!r} confirmed an invalid grouping"
                )
        if selected and state.get("grouping_abstention"):
            raise ClusteringReviewError(
                f"Cohort {cohort_id!r} has conflicting dispositions"
            )

    refreshed = _copy(value)
    prior_status = refreshed["status"]
    if prior_status == "complete":
        refreshed["status"] = "ready_to_finalize"
    expected_status = _refresh(refreshed)["status"]
    if prior_status not in {expected_status, "complete"}:
        raise ClusteringReviewError("Clustering review status is stale")
    if prior_status == "complete" and expected_status != "ready_to_finalize":
        raise ClusteringReviewError("Completed review has unresolved cohorts")
    return value


def decomposition_digest(tables: Mapping[str, Any]) -> str:
    """Return the frozen hash used to bind every review to decomposition."""

    encoded = json.dumps(
        tables,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _transition_copy(
    review: Mapping[str, Any], expected_revision: int
) -> dict[str, Any]:
    value = validate_clustering_review(review)
    if value["status"] == "complete":
        raise ClusteringReviewError("A completed review is read-only")
    if int(expected_revision) != int(value["revision"]):
        raise ClusteringReviewError(
            "Clustering review changed since it was loaded; reload and try again"
        )
    return value


def _cohort(review: dict[str, Any], cohort_id: str) -> dict[str, Any]:
    try:
        return review["cohorts"][str(cohort_id)]
    except KeyError as exc:
        raise ClusteringReviewError(
            f"Unknown clustering cohort {cohort_id!r}"
        ) from exc


def _commit(review: dict[str, Any]) -> dict[str, Any]:
    review["revision"] = int(review["revision"]) + 1
    return _refresh(review)


def _refresh(review: dict[str, Any]) -> dict[str, Any]:
    if review.get("status") == "complete":
        return review
    cohorts = list(review["cohorts"].values())
    eligible = [row for row in cohorts if row["eligibility"].get("eligible")]
    if any(not row.get("confirmed_som_attempt_id") for row in eligible):
        review["status"] = "awaiting_som"
    elif any(
        not row.get("confirmed_grouping_attempt_id")
        and not row.get("grouping_abstention")
        for row in eligible
    ):
        review["status"] = "awaiting_grouping"
    else:
        review["status"] = "ready_to_finalize"
    return review


def _copy(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


__all__ = [
    "CLUSTERING_REVIEW_SCHEMA_VERSION",
    "ClusteringReviewError",
    "REVIEW_STATUSES",
    "abstain_from_grouping",
    "build_clustering_review",
    "confirm_grouping_candidate",
    "confirm_som_candidate",
    "decomposition_digest",
    "mark_review_complete",
    "record_grouping_candidate",
    "record_som_candidate",
    "review_counts",
    "validate_clustering_review",
    "validate_review_against_numerical_rows",
]
