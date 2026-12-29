from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reflection_engine.Reflection_engine_main.reflection_run_store import (
    ReflectionRunStore,
)
from reflection_engine.Reflection_engine_main.table_registry import (
    CLUSTER_DATASET_SCHEMA_VERSION,
    CLUSTER_TABLE_CONTRACTS,
    CURRENT_CLUSTERING_METHOD,
    TABLE_SCHEMA_VERSION,
    validate_cluster_table_rows,
)
from reflection_engine.Reflection_engine_main.processing.som_kmeans import (
    BatchSOM,
    _codebook_umap_projection,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
def _required_cluster_row(table_name: str) -> dict[str, object]:
    contract = CLUSTER_TABLE_CONTRACTS[table_name]
    row: dict[str, object] = {field: "current" for field in contract.required}
    row["table_schema_version"] = TABLE_SCHEMA_VERSION
    if "dataset_schema_version" in row:
        row["dataset_schema_version"] = CLUSTER_DATASET_SCHEMA_VERSION
    for field in contract.identities:
        row[field] = f"{field}-1"
    if "cohort_id" in row and "comparison_group_id" in row:
        row["comparison_group_id"] = row["cohort_id"]
    for field in ("answer_slot_ids", "decision_points", "ticks"):
        if field in row:
            row[field] = ["current"]
    for field in (
        "tick",
        "decision_point",
        "agent_index",
        "cluster_id",
        "node_index",
        "node_row",
        "node_col",
        "occupancy",
        "k",
    ):
        if field in row:
            row[field] = 1
    if "vector" in row:
        row["vector"] = [1.0]
    if "sparse_vector" in row:
        row["sparse_vector"] = {"dimension": 1.0}
    return row


def test_all_current_cluster_contracts_accept_empty_tables() -> None:
    for table_name in CLUSTER_TABLE_CONTRACTS:
        validate_cluster_table_rows(table_name, [])


@pytest.mark.parametrize("status", ["clustered", "weak_evidence", "failed"])
def test_current_model_summary_variants_are_accepted(status: str) -> None:
    row = _required_cluster_row("cluster_model_summary_table")
    row.update(
        status=status,
        reason="current status",
        clustering_method=CURRENT_CLUSTERING_METHOD,
        dataset_schema_version=CLUSTER_DATASET_SCHEMA_VERSION,
    )
    validate_cluster_table_rows("cluster_model_summary_table", [row])


def test_current_pre_umap_som_node_contract_is_accepted() -> None:
    row = _required_cluster_row("som_node_table")
    assert "umap_x" not in row and "umap_y" not in row
    validate_cluster_table_rows("som_node_table", [row])


@pytest.mark.parametrize(
    ("mutation", "error_type"),
    [
        (lambda row: row.pop("answer_unit_id"), KeyError),
        (lambda row: row.update(future_cluster_field=True), KeyError),
        (lambda row: row.update(table_schema_version="wrong"), ValueError),
        (lambda row: row.update(answer_unit_id=""), ValueError),
        (
            lambda row: row.update(dataset_schema_version="wrong"),
            ValueError,
        ),
    ],
)
def test_assignment_contract_rejects_non_current_rows(mutation, error_type) -> None:
    row = _required_cluster_row("cluster_assignment_table")
    mutation(row)
    with pytest.raises(error_type):
        validate_cluster_table_rows("cluster_assignment_table", [row])


def test_incorrect_supplied_clustering_method_is_rejected() -> None:
    row = _required_cluster_row("cluster_model_summary_table")
    row["clustering_method"] = "unsupported_method"
    with pytest.raises(ValueError, match=CURRENT_CLUSTERING_METHOD):
        validate_cluster_table_rows("cluster_model_summary_table", [row])


def test_saved_v1_directories_are_rejected_omitted_and_preserved() -> None:
    store = ReflectionRunStore()
    unsupported_run_ids = {"old_a", "old_b", "old_c"}
    run_dirs = {run_id: store.base_dir / f"run_{run_id}" for run_id in unsupported_run_ids}
    for key, folder in run_dirs.items():
        folder.mkdir(parents=True)
        (folder / f"run_{key}_artifact.json").write_text('{"schema_version": "reflection_run_artifact.v1"}')
        (folder / f"run_{key}_uploaded_content.json").write_text('{"execution_json": {}}')

    for run_id in unsupported_run_ids:
        with pytest.raises(ValueError, match="Unsupported reflection artifact"):
            store.load_run(run_id)

    listed = {record.run_id for record in store.list_runs()}
    assert unsupported_run_ids.isdisjoint(listed)
    assert all(path.exists() for path in run_dirs.values())


def test_obsolete_clustering_prototype_is_removed() -> None:
    assert not (PROJECT_ROOT / "reflection_engine" / "som_kmeans_post_sim_prototype").exists()


@pytest.mark.parametrize(
    ("weights", "coordinates", "expected_method"),
    [
        ([[1.0, 2.0]], [[0, 0]], "single_node_fallback"),
        ([[1.0, 2.0], [3.0, 4.0]], [[0, 0], [0, 1]], "two_node_fallback"),
        (
            [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]],
            [[0, 0], [0, 1], [0, 2]],
            "degenerate_codebook_fallback",
        ),
    ],
)
def test_small_or_degenerate_codebooks_have_deterministic_fallbacks(
    weights: list[list[float]],
    coordinates: list[list[int]],
    expected_method: str,
) -> None:
    first = _codebook_umap_projection(
        np.asarray(weights), np.asarray(coordinates), seed=42
    )
    second = _codebook_umap_projection(
        np.asarray(weights), np.asarray(coordinates), seed=42
    )

    assert first[1] == expected_method
    assert first[2] == "fallback"
    assert first[3]
    np.testing.assert_array_equal(first[0], second[0])


def test_node_frame_emits_one_projection_row_per_codebook() -> None:
    som = BatchSOM(
        1,
        2,
        epochs=2,
        sigma_start=None,
        sigma_end=0.65,
        chunk_size=16,
        seed=42,
    ).fit(np.asarray([[0.0, 0.0], [2.0, 2.0]], dtype=float))

    nodes = som.node_frame([1, 2])

    assert len(nodes) == som.n_units == 2
    assert {
        "umap_x",
        "umap_y",
        "umap_method",
        "umap_status",
        "umap_warning",
    }.issubset(nodes.columns)


def test_real_umap_projection_is_deterministic_when_dependency_is_available() -> None:
    if importlib.util.find_spec("umap") is None:
        pytest.skip("umap-learn is not installed")
    weights = np.asarray(
        [[0.0, 0.0], [0.2, 0.1], [1.8, 2.0], [2.1, 1.9], [4.0, 0.2]],
        dtype=float,
    )
    coordinates = np.asarray([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]])

    first = _codebook_umap_projection(weights, coordinates, seed=17)
    second = _codebook_umap_projection(weights, coordinates, seed=17)

    assert first[1:] == ("umap_2d", "ok", "")
    assert second[1:] == ("umap_2d", "ok", "")
    np.testing.assert_allclose(first[0], second[0], rtol=0.0, atol=1e-7)
