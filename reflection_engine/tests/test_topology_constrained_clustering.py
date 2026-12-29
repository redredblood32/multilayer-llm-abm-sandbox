from __future__ import annotations

from copy import deepcopy

import pytest

from reflection_engine.Reflection_engine_main.clustering_review import (
    ClusteringReviewError,
    build_clustering_review,
    confirm_som_candidate,
    record_grouping_candidate,
    record_som_candidate,
)
from reflection_engine.Reflection_engine_main.processing.som_topology_hierarchical import (
    ASSIGNMENT_METHOD,
    CLUSTERING_METHOD,
    build_hierarchical_candidate,
    build_som_candidate,
    formula_som_grid,
)


def _rows(count: int = 8, cohort_id: str = "COH_test") -> list[dict]:
    basis = [
        {"variant_key": "prepared::positive", "index": 0},
        {"variant_key": "risk::mixed", "index": 1},
        {"variant_key": "constant::mixed", "index": 2},
    ]
    rows = []
    for index in range(count):
        rows.append(
            {
                "answer_unit_id": f"answer_{index:02d}",
                "response_id": f"response_{index:02d}",
                "agent_id": f"agent_{index:02d}",
                "cohort_id": cohort_id,
                "comparison_group_id": cohort_id,
                "basis": deepcopy(basis),
                "vector": [
                    float(index % 4),
                    float((index * 3) % 5),
                    1.0,
                ],
                # Outcomes are present in source rows but must not enter either
                # model candidate.
                "answer_key": "OUTCOME_A" if index % 2 else "OUTCOME_B",
            }
        )
    return rows


def _contains_key(value, key: str) -> bool:
    if isinstance(value, dict):
        return key in value or any(_contains_key(item, key) for item in value.values())
    if isinstance(value, list):
        return any(_contains_key(item, key) for item in value)
    return False


@pytest.mark.parametrize(
    ("count", "side"),
    [(4, 3), (5, 3), (6, 3), (7, 4), (8, 4)],
)
def test_formula_som_grid_uses_nearest_square(count: int, side: int) -> None:
    sizing = formula_som_grid(count)
    assert sizing["target_map_units"] == pytest.approx(5 * count**0.5)
    assert sizing["grid_side"] == side
    assert sizing["map_units"] == side * side


def test_formula_tie_prefers_smaller_square(monkeypatch) -> None:
    # sqrt(target)=2.5 makes 2² and 3² equally distant from target=6.5.
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.processing.som_topology_hierarchical.math.sqrt",
        lambda value: 1.3 if value == 1 else 2.5,
    )
    assert formula_som_grid(1)["grid_side"] == 2


def test_som_and_ward_candidates_are_deterministic_and_outcome_blind() -> None:
    rows = _rows()
    source = deepcopy(rows)
    som_progress = []
    first = build_som_candidate(
        rows,
        cohort_id="COH_test",
        progress_callback=som_progress.append,
    )
    second = build_som_candidate(list(reversed(rows)), cohort_id="COH_test")
    with_other_cohort = build_som_candidate(
        rows + _rows(cohort_id="COH_other"), cohort_id="COH_test"
    )

    assert rows == source
    assert first == second
    assert first == with_other_cohort
    assert first["clustering_method"] == CLUSTERING_METHOD
    assert first["sizing"]["map_units"] > len(rows)
    assert first["dropped_constant_features"] == ["constant::mixed"]
    assert len(first["edge_rows"]) == 2 * first["sizing"]["grid_side"] * (
        first["sizing"]["grid_side"] - 1
    )
    node_by_index = {row["node_index"]: row for row in first["node_rows"]}
    for edge in first["edge_rows"]:
        source_node = node_by_index[edge["source_node_index"]]
        target_node = node_by_index[edge["target_node_index"]]
        assert abs(source_node["node_row"] - target_node["node_row"]) + abs(
            source_node["node_col"] - target_node["node_col"]
        ) == 1
    assert len(first["component_plane_rows"]) == len(first["node_rows"]) * len(
        first["feature_names"]
    )
    assert not _contains_key(first, "answer_key")
    assert som_progress == ["validate", "standardize", "train", "diagnostics"]

    grouping_progress = []
    candidate = build_hierarchical_candidate(
        first,
        n_clusters=2,
        progress_callback=grouping_progress.append,
    )
    assert candidate == build_hierarchical_candidate(first, n_clusters=2)
    assert candidate["assignment_method"] == ASSIGNMENT_METHOD
    assert len(candidate["node_rows"]) == first["sizing"]["map_units"]
    assert len(candidate["observation_assignments"]) == len(rows)
    assert not _contains_key(candidate, "answer_key")
    assert grouping_progress == ["connect", "fit", "assign", "diagnostics"]
    assert candidate["confirmable"] == all(
        count >= 2 for count in candidate["observation_group_counts"].values()
    )
    for group in candidate["group_rows"]:
        assert group["node_indices"]
        assert group["cluster_id"] >= 1


def test_review_locks_grouping_until_every_som_is_confirmed() -> None:
    rows = _rows(cohort_id="COH_a") + _rows(cohort_id="COH_b")
    review = build_clustering_review(
        run_id="run_test",
        numerical_rows=rows,
        decomposition_hash="a" * 64,
    )
    som_a = build_som_candidate(rows, cohort_id="COH_a")
    grouping_a = build_hierarchical_candidate(som_a, n_clusters=2)
    with pytest.raises(ClusteringReviewError, match="All eligible SOM"):
        record_grouping_candidate(
            review,
            grouping_a,
            expected_revision=review["revision"],
        )

    for cohort_id in ("COH_a", "COH_b"):
        som = build_som_candidate(rows, cohort_id=cohort_id)
        review = record_som_candidate(
            review, som, expected_revision=review["revision"]
        )
        review = confirm_som_candidate(
            review,
            cohort_id=cohort_id,
            attempt_id=som["attempt_id"],
            expected_revision=review["revision"],
        )
    assert review["status"] == "awaiting_grouping"


def test_review_rejects_truncated_attempt_id_collisions() -> None:
    rows = _rows()
    review = build_clustering_review(
        run_id="run_collision",
        numerical_rows=rows,
        decomposition_hash="b" * 64,
    )
    som = build_som_candidate(rows, cohort_id="COH_test")
    review = record_som_candidate(
        review, som, expected_revision=review["revision"]
    )
    colliding_som = deepcopy(som)
    colliding_som["attempt_sha256"] = "f" * 64
    with pytest.raises(ClusteringReviewError, match="collision"):
        record_som_candidate(
            review,
            colliding_som,
            expected_revision=review["revision"],
        )

    review = confirm_som_candidate(
        review,
        cohort_id="COH_test",
        attempt_id=som["attempt_id"],
        expected_revision=review["revision"],
    )
    grouping = build_hierarchical_candidate(som, n_clusters=2)
    review = record_grouping_candidate(
        review, grouping, expected_revision=review["revision"]
    )
    colliding_grouping = deepcopy(grouping)
    colliding_grouping["attempt_sha256"] = "e" * 64
    with pytest.raises(ClusteringReviewError, match="collision"):
        record_grouping_candidate(
            review,
            colliding_grouping,
            expected_revision=review["revision"],
        )
