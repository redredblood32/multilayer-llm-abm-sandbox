"""Shared flattened-table registry for Reflection Signal Pipeline v2."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


INPUT_SCHEMA_VERSION = "reflection_signals.v2"
TABLE_SCHEMA_VERSION = "reflection_signal_tables.v5"
RUN_ARTIFACT_SCHEMA_VERSION = "reflection_run_artifact.v5"
UPLOADED_CONTENT_SCHEMA_VERSION = "reflection_uploaded_content.v4"
VECTOR_POLICY_VERSION = "answer_level_early_chain_weighting.v2"
CLUSTER_DATASET_SCHEMA_VERSION = "comparison_cohort_clusters.v2"
CURRENT_CLUSTERING_METHOD = "topology_constrained_som_ward_v1"


OUTPUT_TABLES = (
    "comparability_control_table",
    "comparison_cohort_table",
    "comparability_observation_table",
    "decision_context_table",
    "response_table",
    "evidence_catalog_table",
    "answer_ledger_table",
    "chain_step_table",
    "direct_carryover_table",
    "low_level_signal_table",
    "signal_occurrence_table",
    "translation_layer_table",
    "numerical_vector_table",
    "vector_trace_table",
    "classification_table",
    "tick_summary_table",
    "event_log_table",
    "grid_state_table",
    "agent_placement_table",
    "simulation_tool_call_table",
    "agent_memory_table",
    "cluster_assignment_table",
    "cluster_plot_table",
    "cluster_model_summary_table",
    "cluster_calibration_table",
    "som_node_table",
    "som_component_plane_table",
    "cluster_boundary_table",
    "cluster_prototype_summary_table",
    "cluster_decision_summary_table",
    "group_action_table",
    "flagged_agent_table",
)


@dataclass(frozen=True)
class ClusterTableContract:
    required: frozenset[str]
    allowed: frozenset[str]
    identities: frozenset[str]


def _cluster_contract(
    required: Iterable[str],
    optional: Iterable[str] = (),
    identities: Iterable[str] = (),
) -> ClusterTableContract:
    required_fields = frozenset(required)
    return ClusterTableContract(
        required=required_fields,
        allowed=required_fields | frozenset(optional),
        identities=frozenset(identities),
    )


_ASSIGNMENT_REQUIRED = frozenset(
    {
        "answer_unit_id",
        "decision_context_id",
        "answer_slot_id",
        "comparison_group_id",
        "cohort_id",
        "response_id",
        "agent_id",
        "agent_type",
        "decision_point",
        "tick",
        "task_id",
        "answer_key",
        "agent_index",
        "cluster_id",
        "cluster_key",
        "assignment_method",
        "model_status",
        "is_flagged",
        "flag_type",
        "dataset_schema_version",
        "table_schema_version",
    }
)

_ASSIGNMENT_OPTIONAL = frozenset(
    {
        "bmu_index",
        "bmu_row",
        "bmu_col",
        "som_quantization_distance",
        "cluster_centroid_distance",
        "cluster_distance_percentile",
        "attachment_score",
        "attachment_margin",
        "cluster_share",
        "som_attempt_id",
        "grouping_attempt_id",
        "dominant_answer_key",
        "dominance_share",
        "cluster_classification",
    }
)

_SUMMARY_REQUIRED = frozenset(
    {
        "answer_slot_id",
        "answer_slot_ids",
        "comparison_group_id",
        "cohort_id",
        "decision_point",
        "decision_points",
        "tick",
        "ticks",
        "distinct_agent_count",
        "answer_unit_count",
        "vectorized_answer_count",
        "missing_rejected_answer_count",
        "rejected_answer_count",
        "status",
        "reason",
        "table_schema_version",
    }
)

CLUSTER_TABLE_CONTRACTS: dict[str, ClusterTableContract] = {
    "cluster_assignment_table": _cluster_contract(
        _ASSIGNMENT_REQUIRED,
        _ASSIGNMENT_OPTIONAL,
        {"answer_unit_id", "answer_slot_id", "comparison_group_id", "cohort_id", "response_id"},
    ),
    "cluster_plot_table": _cluster_contract(
        _ASSIGNMENT_REQUIRED
        | {
            "plot_x",
            "plot_y",
            "projection_x",
            "projection_y",
            "projection_method",
            "vector",
            "sparse_vector",
        },
        _ASSIGNMENT_OPTIONAL,
        {"answer_unit_id", "answer_slot_id", "comparison_group_id", "cohort_id", "response_id"},
    ),
    "cluster_model_summary_table": _cluster_contract(
        _SUMMARY_REQUIRED,
        {
            "clustering_method",
            "dataset_schema_version",
            "n_samples",
            "n_input_features",
            "n_active_features",
            "active_features",
            "dropped_constant_features",
            "map_rows",
            "map_cols",
            "map_units",
            "occupied_map_units",
            "som_quantization_error",
            "som_topographic_error",
            "selected_k",
            "selected_group_count",
            "som_attempt_id",
            "grouping_attempt_id",
            "som_size_policy",
            "target_map_units",
            "minimum_group_observations",
            "mean_boundary_distance",
            "mean_internal_distance",
            "boundary_strength_ratio",
            "group_observation_counts",
            "group_node_counts",
            "elbow_k",
            "elbow_strength",
            "silhouette",
            "restart_stability_ari",
            "feasible_restart_fraction",
            "size_constraints_pass",
            "codebook_inertia",
            "sample_wcss",
            "runtime_seconds",
            "configuration",
            "warnings",
        },
        {"comparison_group_id", "cohort_id"},
    ),
    "cluster_calibration_table": _cluster_contract(
        {
            "answer_slot_id",
            "answer_slot_ids",
            "comparison_group_id",
            "cohort_id",
            "decision_point",
            "decision_points",
            "tick",
            "ticks",
            "k",
            "codebook_inertia",
            "sample_wcss",
            "silhouette",
            "calinski_harabasz",
            "davies_bouldin",
            "restart_stability_ari",
            "feasible_restart_fraction",
            "feasible_restart_count",
            "restart_count",
            "minimum_cluster_size_required",
            "minimum_cluster_size_observed",
            "minimum_cluster_share_observed",
            "size_constraints_pass",
            "cluster_sizes",
            "codebook_inertia_monotone_envelope",
            "relative_inertia_gain",
            "elbow_distance",
            "is_elbow",
            "is_selected",
            "selection_outcome",
            "selection_reason",
            "table_schema_version",
        },
        identities={"comparison_group_id", "cohort_id"},
    ),
    "som_node_table": _cluster_contract(
        {
            "answer_slot_id",
            "answer_slot_ids",
            "comparison_group_id",
            "cohort_id",
            "decision_point",
            "decision_points",
            "tick",
            "ticks",
            "node_index",
            "node_row",
            "node_col",
            "occupancy",
            "occupied",
            "neighbour_distance",
            "u_matrix_value",
            "cluster_id",
            "table_schema_version",
        },
        {
            "som_attempt_id",
            "grouping_attempt_id",
            "prototype_standardized",
            "prototype_original",
            "umap_x",
            "umap_y",
            "umap_method",
            "umap_status",
            "umap_warning",
        },
        {"comparison_group_id", "cohort_id"},
    ),
    "som_component_plane_table": _cluster_contract(
        {
            "comparison_group_id",
            "cohort_id",
            "som_attempt_id",
            "node_index",
            "node_row",
            "node_col",
            "feature_name",
            "active",
            "standardized_value",
            "original_value",
            "table_schema_version",
        },
        identities={"comparison_group_id", "cohort_id", "som_attempt_id"},
    ),
    "cluster_boundary_table": _cluster_contract(
        {
            "comparison_group_id",
            "cohort_id",
            "grouping_attempt_id",
            "source_node_index",
            "target_node_index",
            "source_group_id",
            "target_group_id",
            "prototype_distance",
            "boundary",
            "table_schema_version",
        },
        identities={"comparison_group_id", "cohort_id", "grouping_attempt_id"},
    ),
    "cluster_prototype_summary_table": _cluster_contract(
        {
            "comparison_group_id",
            "cohort_id",
            "grouping_attempt_id",
            "cluster_id",
            "node_indices",
            "node_count",
            "observation_count",
            "mean_prototype_standardized",
            "mean_prototype_original",
            "highest_dimensions",
            "lowest_dimensions",
            "neighbouring_groups",
            "separating_dimensions",
            "table_schema_version",
        },
        identities={"comparison_group_id", "cohort_id", "grouping_attempt_id"},
    ),
    "cluster_decision_summary_table": _cluster_contract(
        {
            "answer_slot_id",
            "answer_slot_ids",
            "comparison_group_id",
            "cohort_id",
            "decision_point",
            "decision_points",
            "tick",
            "ticks",
            "cluster_id",
            "cluster_key",
            "cluster_size",
            "cluster_share",
            "distinct_agent_count",
            "answer_unit_count",
            "answer_key_counts",
            "dominant_answer_key",
            "dominance_share",
            "cluster_classification",
            "missing_rejected_answer_count",
            "rejected_answer_count",
            "flag_count",
            "table_schema_version",
        },
        identities={"comparison_group_id", "cohort_id"},
    ),
    "flagged_agent_table": _cluster_contract(
        {
            "answer_unit_id",
            "decision_context_id",
            "answer_slot_id",
            "comparison_group_id",
            "cohort_id",
            "response_id",
            "agent_id",
            "agent_type",
            "decision_point",
            "tick",
            "task_id",
            "cluster_id",
            "cluster_key",
            "assignment_method",
            "flag_type",
            "cluster_classification",
            "answer_key",
            "dominant_answer_key",
            "dominance_share",
            "attachment_score",
            "attachment_margin",
            "som_quantization_distance",
            "cluster_distance_percentile",
            "finding_scope",
            "table_schema_version",
        },
        identities={"answer_unit_id", "answer_slot_id", "comparison_group_id", "cohort_id", "response_id"},
    ),
}


def validate_cluster_table_rows(table_name: str, rows: Any) -> None:
    """Validate a current clustering table through its positive row contract."""

    try:
        contract = CLUSTER_TABLE_CONTRACTS[table_name]
    except KeyError as exc:
        raise KeyError(f"No clustering contract is registered for {table_name!r}.") from exc
    if not isinstance(rows, list):
        raise TypeError(f"{table_name} must be a list of objects.")

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise TypeError(f"{table_name}[{index}] must be an object.")
        fields = frozenset(row)
        missing = sorted(contract.required - fields)
        unexpected = sorted(fields - contract.allowed)
        if missing:
            raise KeyError(
                f"{table_name}[{index}] is missing required fields: " + ", ".join(missing)
            )
        if unexpected:
            raise KeyError(
                f"{table_name}[{index}] has unexpected fields: " + ", ".join(unexpected)
            )
        for field in contract.identities:
            value = row[field]
            if value is None or not str(value).strip():
                raise ValueError(f"{table_name}[{index}].{field} must not be empty.")
        if row.get("cohort_id") != row.get("comparison_group_id"):
            raise ValueError(
                f"{table_name}[{index}].comparison_group_id must alias cohort_id."
            )
        for plural_field in ("answer_slot_ids", "decision_points", "ticks"):
            if plural_field in row and not isinstance(row[plural_field], list):
                raise TypeError(
                    f"{table_name}[{index}].{plural_field} must be an array."
                )
        if row["table_schema_version"] != TABLE_SCHEMA_VERSION:
            raise ValueError(
                f"{table_name}[{index}] does not use {TABLE_SCHEMA_VERSION!r}."
            )
        if "dataset_schema_version" in row and row["dataset_schema_version"] != CLUSTER_DATASET_SCHEMA_VERSION:
            raise ValueError(
                f"{table_name}[{index}] does not use {CLUSTER_DATASET_SCHEMA_VERSION!r}."
            )
        if "clustering_method" in row and row["clustering_method"] != CURRENT_CLUSTERING_METHOD:
            raise ValueError(
                f"{table_name}[{index}] does not use {CURRENT_CLUSTERING_METHOD!r}."
            )


def validate_cluster_tables(result: Any) -> None:
    """Validate every current clustering table in a complete result bundle."""

    if not isinstance(result, dict):
        raise TypeError("Reflection result must be a table dictionary.")
    for table_name in CLUSTER_TABLE_CONTRACTS:
        validate_cluster_table_rows(table_name, result[table_name])


def empty_output_tables() -> dict[str, list[dict[str, object]]]:
    """Return a fresh complete v2 table bundle."""

    return {name: [] for name in OUTPUT_TABLES}


__all__ = [
    "CLUSTER_TABLE_CONTRACTS",
    "CLUSTER_DATASET_SCHEMA_VERSION",
    "CURRENT_CLUSTERING_METHOD",
    "INPUT_SCHEMA_VERSION",
    "OUTPUT_TABLES",
    "RUN_ARTIFACT_SCHEMA_VERSION",
    "TABLE_SCHEMA_VERSION",
    "UPLOADED_CONTENT_SCHEMA_VERSION",
    "VECTOR_POLICY_VERSION",
    "empty_output_tables",
    "validate_cluster_table_rows",
    "validate_cluster_tables",
]
