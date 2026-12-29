"""Answer-level cohort clustering and post-assignment outcome audit."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from reflection_engine.Reflection_engine_main.processing.som_kmeans import (
    ASSIGNMENT_METHOD,
    CLUSTERING_METHOD,
    SOMKMeans,
    SOMKMeansConfig,
)
from reflection_engine.Reflection_engine_main.processing.som_topology_hierarchical import (
    ASSIGNMENT_METHOD as TOPOLOGY_ASSIGNMENT_METHOD,
    CLUSTERING_METHOD as TOPOLOGY_CLUSTERING_METHOD,
    GROUPING_CANDIDATE_SCHEMA_VERSION,
    MINIMUM_GROUP_OBSERVATIONS,
    SOM_CANDIDATE_SCHEMA_VERSION,
)
from reflection_engine.Reflection_engine_main.clustering_review import (
    validate_clustering_review,
)
from reflection_engine.Reflection_engine_main.table_registry import (
    CLUSTER_DATASET_SCHEMA_VERSION,
    TABLE_SCHEMA_VERSION,
)
from reflection_engine.Reflection_engine_main.v2_contract import V2RunContext


@dataclass
class AnswerClusterResult:
    assignment_rows: list[dict[str, Any]]
    plot_rows: list[dict[str, Any]]
    model_summary_rows: list[dict[str, Any]]
    calibration_rows: list[dict[str, Any]]
    som_node_rows: list[dict[str, Any]]
    som_component_plane_rows: list[dict[str, Any]]
    boundary_rows: list[dict[str, Any]]
    prototype_summary_rows: list[dict[str, Any]]
    decision_summary_rows: list[dict[str, Any]]
    flagged_answer_rows: list[dict[str, Any]]
    event_rows: list[dict[str, Any]]


def run_answer_level_clustering(
    context: V2RunContext,
    numerical_rows: list[dict[str, Any]],
    *,
    clustering_config: SOMKMeansConfig | None = None,
    partial_dominance_threshold: float = 0.70,
) -> AnswerClusterResult:
    """Fit one independent model per ``comparison_group_id``."""

    if not 0.5 < float(partial_dominance_threshold) <= 1.0:
        raise ValueError("partial_dominance_threshold must be in (0.5, 1]")
    config = clustering_config or SOMKMeansConfig()
    if not isinstance(config, SOMKMeansConfig):
        raise TypeError("clustering_config must be SOMKMeansConfig or None")

    by_group: dict[str, list[dict[str, Any]]] = {}
    for row in numerical_rows:
        by_group.setdefault(str(row["comparison_group_id"]), []).append(row)

    assignments: list[dict[str, Any]] = []
    plots: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    node_rows: list[dict[str, Any]] = []
    decision_summaries: list[dict[str, Any]] = []
    flags: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    response_groups: dict[str, list[Any]] = {}
    for unit in context.answer_units:
        response_groups.setdefault(unit.comparison_group_id, []).append(unit)

    for group_id in sorted(by_group):
        rows = sorted(
            by_group[group_id],
            key=lambda row: (str(row["answer_unit_id"]), str(row["agent_id"])),
        )
        basis = rows[0].get("basis") or []
        feature_names = [str(entry["variant_key"]) for entry in basis]
        matrix = np.asarray([row["vector"] for row in rows], dtype=float)
        answer_slot_ids = sorted({str(row["answer_slot_id"]) for row in rows})
        decision_points = sorted({int(row["decision_point"]) for row in rows})
        ticks = sorted({int(row["tick"]) for row in rows})
        answer_slot_id = (
            answer_slot_ids[0] if len(answer_slot_ids) == 1 else None
        )
        decision_point = (
            decision_points[0] if len(decision_points) == 1 else None
        )
        tick = ticks[0] if len(ticks) == 1 else None
        group_units = response_groups.get(group_id, [])
        rejected_count = sum(unit.status == "rejected" for unit in group_units)
        missing_count = sum(
            unit.status in {"rejected", "outcome_only"}
            or unit.vector_status != "vectorized"
            for unit in group_units
        )

        try:
            model = SOMKMeans(config).fit(matrix, feature_names=feature_names)
            diagnostics = model.assignment_frame(
                matrix,
                active_step=ticks[0] if len(ticks) == 1 else 0,
            )
            group_assignments: list[dict[str, Any]] = []
            for row_index, (source, diagnostic) in enumerate(
                zip(rows, diagnostics.to_dict(orient="records"))
            ):
                cluster_id = diagnostic.get("cluster_id")
                cluster_key = (
                    f"{group_id}::C{int(cluster_id)}"
                    if cluster_id is not None
                    else None
                )
                out = {
                    "answer_unit_id": source["answer_unit_id"],
                    "decision_context_id": source["decision_context_id"],
                    "answer_slot_id": source["answer_slot_id"],
                    "comparison_group_id": group_id,
                    "cohort_id": group_id,
                    "response_id": source["response_id"],
                    "agent_id": source["agent_id"],
                    "agent_type": source.get("agent_type", ""),
                    "decision_point": source["decision_point"],
                    "tick": source["tick"],
                    "task_id": source["task_id"],
                    "answer_key": source["answer_key"],
                    "agent_index": row_index,
                    **diagnostic,
                    "cluster_key": cluster_key,
                    "dataset_schema_version": CLUSTER_DATASET_SCHEMA_VERSION,
                    "table_schema_version": TABLE_SCHEMA_VERSION,
                }
                group_assignments.append(out)

            if model.operational:
                audited, group_decision_summaries, group_flags = (
                    _answer_key_audit(
                        group_assignments,
                        answer_unit_count=len(group_units),
                        missing_count=missing_count,
                        rejected_count=rejected_count,
                        partial_dominance_threshold=float(
                            partial_dominance_threshold
                        ),
                    )
                )
                group_assignments = audited
                decision_summaries.extend(group_decision_summaries)
                flags.extend(group_flags)
            else:
                for row in group_assignments:
                    row.update(
                        {
                            "cluster_id": None,
                            "cluster_key": None,
                            "cluster_share": None,
                            "assignment_method": None,
                            "attachment_score": None,
                            "attachment_margin": None,
                            "cluster_centroid_distance": None,
                            "cluster_distance_percentile": None,
                            "dominant_answer_key": None,
                            "dominance_share": None,
                            "cluster_classification": None,
                            "is_flagged": False,
                            "flag_type": None,
                        }
                    )

            summary = {
                "answer_slot_id": answer_slot_id,
                "answer_slot_ids": answer_slot_ids,
                "comparison_group_id": group_id,
                "cohort_id": group_id,
                "decision_point": decision_point,
                "decision_points": decision_points,
                "tick": tick,
                "ticks": ticks,
                "distinct_agent_count": len(
                    {str(row["agent_id"]) for row in rows}
                ),
                "answer_unit_count": len(group_units),
                "vectorized_answer_count": len(rows),
                "missing_rejected_answer_count": missing_count,
                "rejected_answer_count": rejected_count,
                "dataset_schema_version": CLUSTER_DATASET_SCHEMA_VERSION,
                "table_schema_version": TABLE_SCHEMA_VERSION,
                **model.summary(),
            }
            summaries.append(_json_safe(summary))
            for calibration in model.calibration_frame().to_dict(orient="records"):
                calibration_rows.append(
                    _json_safe(
                        {
                            "answer_slot_id": answer_slot_id,
                            "answer_slot_ids": answer_slot_ids,
                            "comparison_group_id": group_id,
                            "cohort_id": group_id,
                            "decision_point": decision_point,
                            "decision_points": decision_points,
                            "tick": tick,
                            "ticks": ticks,
                            **calibration,
                            "table_schema_version": TABLE_SCHEMA_VERSION,
                        }
                    )
                )
            for node in model.node_frame().to_dict(orient="records"):
                node_rows.append(
                    _json_safe(
                        {
                            "answer_slot_id": answer_slot_id,
                            "answer_slot_ids": answer_slot_ids,
                            "comparison_group_id": group_id,
                            "cohort_id": group_id,
                            "decision_point": decision_point,
                            "decision_points": decision_points,
                            "tick": tick,
                            "ticks": ticks,
                            **node,
                            "table_schema_version": TABLE_SCHEMA_VERSION,
                        }
                    )
                )
            assignments.extend(_json_safe(group_assignments))
            events.append(
                {
                    "answer_slot_id": answer_slot_id,
                    "answer_slot_ids": answer_slot_ids,
                    "comparison_group_id": group_id,
                    "cohort_id": group_id,
                    "decision_point": decision_point,
                    "decision_points": decision_points,
                    "tick": tick,
                    "ticks": ticks,
                    "phase": "som_kmeans_clustering",
                    "status": model.status_,
                    "message": model.reason_,
                    "error": "",
                    "table_schema_version": TABLE_SCHEMA_VERSION,
                }
            )
        except Exception as exc:
            summaries.append(
                {
                    "answer_slot_id": answer_slot_id,
                    "answer_slot_ids": answer_slot_ids,
                    "comparison_group_id": group_id,
                    "cohort_id": group_id,
                    "decision_point": decision_point,
                    "decision_points": decision_points,
                    "tick": tick,
                    "ticks": ticks,
                    "distinct_agent_count": len(
                        {str(row["agent_id"]) for row in rows}
                    ),
                    "answer_unit_count": len(group_units),
                    "vectorized_answer_count": len(rows),
                    "missing_rejected_answer_count": missing_count,
                    "rejected_answer_count": rejected_count,
                    "clustering_method": CLUSTERING_METHOD,
                    "status": "failed",
                    "reason": str(exc),
                    "configuration": asdict(config),
                    "dataset_schema_version": CLUSTER_DATASET_SCHEMA_VERSION,
                    "table_schema_version": TABLE_SCHEMA_VERSION,
                }
            )
            for row_index, source in enumerate(rows):
                assignments.append(
                    {
                        "answer_unit_id": source["answer_unit_id"],
                        "decision_context_id": source[
                            "decision_context_id"
                        ],
                        "answer_slot_id": source["answer_slot_id"],
                        "comparison_group_id": group_id,
                        "cohort_id": group_id,
                        "response_id": source["response_id"],
                        "agent_id": source["agent_id"],
                        "agent_type": source.get("agent_type", ""),
                        "decision_point": source["decision_point"],
                        "tick": source["tick"],
                        "task_id": source["task_id"],
                        "answer_key": source["answer_key"],
                        "agent_index": row_index,
                        "cluster_id": None,
                        "cluster_key": None,
                        "assignment_method": ASSIGNMENT_METHOD,
                        "model_status": "failed",
                        "is_flagged": False,
                        "flag_type": None,
                        "dataset_schema_version": (
                            CLUSTER_DATASET_SCHEMA_VERSION
                        ),
                        "table_schema_version": TABLE_SCHEMA_VERSION,
                    }
                )
            events.append(
                {
                    "answer_slot_id": answer_slot_id,
                    "answer_slot_ids": answer_slot_ids,
                    "comparison_group_id": group_id,
                    "cohort_id": group_id,
                    "decision_point": decision_point,
                    "decision_points": decision_points,
                    "tick": tick,
                    "ticks": ticks,
                    "phase": "som_kmeans_clustering",
                    "status": "failed",
                    "message": "",
                    "error": str(exc),
                    "table_schema_version": TABLE_SCHEMA_VERSION,
                }
            )

    vector_by_answer = {
        str(row["answer_unit_id"]): row for row in numerical_rows
    }
    for assignment in assignments:
        vector = vector_by_answer.get(str(assignment["answer_unit_id"]), {})
        plots.append(
            {
                **assignment,
                "plot_x": assignment.get("bmu_col"),
                "plot_y": assignment.get("bmu_row"),
                "projection_x": assignment.get("bmu_col"),
                "projection_y": assignment.get("bmu_row"),
                "projection_method": "som_grid_coordinates",
                "vector": vector.get("vector", []),
                "sparse_vector": vector.get("sparse_vector", {}),
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
        )

    return AnswerClusterResult(
        assignment_rows=_json_safe(assignments),
        plot_rows=_json_safe(plots),
        model_summary_rows=_json_safe(summaries),
        calibration_rows=_json_safe(calibration_rows),
        som_node_rows=_json_safe(node_rows),
        som_component_plane_rows=[],
        boundary_rows=[],
        prototype_summary_rows=[],
        decision_summary_rows=_json_safe(decision_summaries),
        flagged_answer_rows=_json_safe(flags),
        event_rows=_json_safe(events),
    )


def run_answer_level_topology_clustering(
    context: V2RunContext,
    numerical_rows: list[dict[str, Any]],
    clustering_review: dict[str, Any],
    *,
    partial_dominance_threshold: float = 0.70,
) -> AnswerClusterResult:
    """Materialise only human-approved topology groupings.

    SOM and grouping candidates contain no answer outcomes.  This function is
    the first point at which the frozen node groups are joined back to
    ``answer_key`` for the existing dominance audit.
    """

    if not 0.5 < float(partial_dominance_threshold) <= 1.0:
        raise ValueError("partial_dominance_threshold must be in (0.5, 1]")
    review = validate_clustering_review(clustering_review)
    if review["status"] not in {"ready_to_finalize", "complete"}:
        raise ValueError("clustering_review is not ready to finalize")

    by_group: dict[str, list[dict[str, Any]]] = {}
    for row in numerical_rows:
        group_id = str(row.get("cohort_id") or row.get("comparison_group_id") or "")
        if not group_id:
            raise ValueError("Every numerical row requires cohort_id")
        by_group.setdefault(group_id, []).append(dict(row))
    for rows in by_group.values():
        rows.sort(key=lambda row: str(row["answer_unit_id"]))

    response_groups: dict[str, list[Any]] = {}
    for unit in context.answer_units:
        if unit.cohort_id:
            response_groups.setdefault(str(unit.cohort_id), []).append(unit)

    assignments: list[dict[str, Any]] = []
    plots: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    component_planes: list[dict[str, Any]] = []
    boundaries: list[dict[str, Any]] = []
    prototypes: list[dict[str, Any]] = []
    decision_summaries: list[dict[str, Any]] = []
    flags: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    if set(review["cohorts"]) != set(by_group):
        raise ValueError(
            "clustering review cohorts do not match decomposition numerical cohorts"
        )

    for group_id in sorted(by_group):
        source_rows = by_group[group_id]
        state = review["cohorts"][group_id]
        group_units = response_groups.get(group_id, [])
        metadata = _topology_group_metadata(group_id, source_rows, group_units)
        eligibility = state["eligibility"]
        if not eligibility.get("eligible"):
            summaries.append(
                {
                    **metadata,
                    "status": "insufficient_data",
                    "reason": str(eligibility.get("reason") or ""),
                    "clustering_method": TOPOLOGY_CLUSTERING_METHOD,
                    "dataset_schema_version": CLUSTER_DATASET_SCHEMA_VERSION,
                    "table_schema_version": TABLE_SCHEMA_VERSION,
                }
            )
            continue

        som = state.get("som_candidate")
        if (
            not isinstance(som, dict)
            or som.get("schema_version") != SOM_CANDIDATE_SCHEMA_VERSION
            or som.get("attempt_id") != state.get("confirmed_som_attempt_id")
        ):
            raise ValueError(f"cohort {group_id!r} has no confirmed SOM")

        abstention = state.get("grouping_abstention")
        selected_id = state.get("confirmed_grouping_attempt_id")
        if abstention:
            summaries.append(
                {
                    **metadata,
                    "status": "abstained",
                    "reason": str(abstention.get("reason") or ""),
                    "clustering_method": TOPOLOGY_CLUSTERING_METHOD,
                    "som_attempt_id": som["attempt_id"],
                    "som_size_policy": som["sizing"]["policy"],
                    "target_map_units": som["sizing"]["target_map_units"],
                    "map_rows": som["sizing"]["map_rows"],
                    "map_cols": som["sizing"]["map_cols"],
                    "map_units": som["sizing"]["map_units"],
                    "occupied_map_units": som["diagnostics"]["occupied_map_units"],
                    "som_quantization_error": som["diagnostics"]["som_quantization_error"],
                    "som_topographic_error": som["diagnostics"]["som_topographic_error"],
                    "dataset_schema_version": CLUSTER_DATASET_SCHEMA_VERSION,
                    "table_schema_version": TABLE_SCHEMA_VERSION,
                }
            )
            continue

        candidate = state["grouping_attempts"].get(str(selected_id))
        if (
            not isinstance(candidate, dict)
            or candidate.get("schema_version") != GROUPING_CANDIDATE_SCHEMA_VERSION
            or candidate.get("som_attempt_id") != som.get("attempt_id")
            or not candidate.get("confirmable")
            or candidate.get("audit_status") != "available"
        ):
            raise ValueError(
                f"cohort {group_id!r} has no valid confirmed grouping"
            )

        source_by_id = {
            str(row["answer_unit_id"]): row for row in source_rows
        }
        candidate_by_id = {
            str(row["answer_unit_id"]): row
            for row in candidate["observation_assignments"]
        }
        if set(source_by_id) != set(candidate_by_id):
            raise ValueError(
                f"cohort {group_id!r} grouping observation coverage changed"
            )
        cluster_sizes = {
            int(key): int(value)
            for key, value in candidate["observation_group_counts"].items()
        }
        if any(value < MINIMUM_GROUP_OBSERVATIONS for value in cluster_sizes.values()):
            raise ValueError(f"cohort {group_id!r} has an undersized group")

        distances_by_cluster: dict[int, list[float]] = {}
        for row in candidate_by_id.values():
            distances_by_cluster.setdefault(int(row["cluster_id"]), []).append(
                float(row["som_quantization_distance"])
            )
        group_assignments: list[dict[str, Any]] = []
        for row_index, answer_unit_id in enumerate(sorted(source_by_id)):
            source = source_by_id[answer_unit_id]
            diagnostic = candidate_by_id[answer_unit_id]
            cluster_id = int(diagnostic["cluster_id"])
            distance = float(diagnostic["som_quantization_distance"])
            reference = sorted(distances_by_cluster[cluster_id])
            percentile = sum(value <= distance for value in reference) / len(reference)
            out = {
                "answer_unit_id": source["answer_unit_id"],
                "decision_context_id": source["decision_context_id"],
                "answer_slot_id": source["answer_slot_id"],
                "comparison_group_id": group_id,
                "cohort_id": group_id,
                "response_id": source["response_id"],
                "agent_id": source["agent_id"],
                "agent_type": source.get("agent_type", ""),
                "decision_point": source["decision_point"],
                "tick": source["tick"],
                "task_id": source["task_id"],
                "answer_key": source["answer_key"],
                "agent_index": row_index,
                "cluster_id": cluster_id,
                "cluster_key": f"{group_id}::C{cluster_id}",
                "assignment_method": TOPOLOGY_ASSIGNMENT_METHOD,
                "model_status": "clustered",
                "bmu_index": int(diagnostic["bmu_index"]),
                "bmu_row": int(diagnostic["bmu_row"]),
                "bmu_col": int(diagnostic["bmu_col"]),
                "som_quantization_distance": distance,
                "cluster_distance_percentile": float(percentile),
                "attachment_score": None,
                "attachment_margin": None,
                "cluster_share": cluster_sizes[cluster_id] / len(source_rows),
                "som_attempt_id": som["attempt_id"],
                "grouping_attempt_id": candidate["attempt_id"],
                "is_flagged": False,
                "flag_type": None,
                "dataset_schema_version": CLUSTER_DATASET_SCHEMA_VERSION,
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
            group_assignments.append(out)

        audited, group_decisions, group_flags = _answer_key_audit(
            group_assignments,
            answer_unit_count=len(group_units),
            missing_count=metadata["missing_rejected_answer_count"],
            rejected_count=metadata["rejected_answer_count"],
            partial_dominance_threshold=float(partial_dominance_threshold),
        )
        assignments.extend(_json_safe(audited))
        decision_summaries.extend(_json_safe(group_decisions))
        flags.extend(_json_safe(group_flags))
        vector_by_id = source_by_id
        plots.extend(
            {
                **row,
                "plot_x": row.get("bmu_col"),
                "plot_y": row.get("bmu_row"),
                "projection_x": row.get("bmu_col"),
                "projection_y": row.get("bmu_row"),
                "projection_method": "som_grid_coordinates",
                "vector": vector_by_id[str(row["answer_unit_id"])].get("vector", []),
                "sparse_vector": vector_by_id[str(row["answer_unit_id"])].get(
                    "sparse_vector", {}
                ),
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
            for row in audited
        )

        boundary = candidate["boundary_diagnostics"]
        group_node_counts = {
            str(row["cluster_id"]): int(row["node_count"])
            for row in candidate["group_rows"]
        }
        summaries.append(
            {
                **metadata,
                "status": "clustered",
                "reason": "Human-confirmed topology-constrained Ward grouping.",
                "clustering_method": TOPOLOGY_CLUSTERING_METHOD,
                "som_attempt_id": som["attempt_id"],
                "grouping_attempt_id": candidate["attempt_id"],
                "som_size_policy": som["sizing"]["policy"],
                "target_map_units": som["sizing"]["target_map_units"],
                "map_rows": som["sizing"]["map_rows"],
                "map_cols": som["sizing"]["map_cols"],
                "map_units": som["sizing"]["map_units"],
                "occupied_map_units": som["diagnostics"]["occupied_map_units"],
                "som_quantization_error": som["diagnostics"]["som_quantization_error"],
                "som_topographic_error": som["diagnostics"]["som_topographic_error"],
                "n_samples": len(source_rows),
                "n_input_features": len(som["feature_names"]),
                "n_active_features": len(som["active_feature_names"]),
                "active_features": list(som["active_feature_names"]),
                "dropped_constant_features": list(
                    som["dropped_constant_features"]
                ),
                "selected_group_count": int(candidate["n_clusters"]),
                "selected_k": int(candidate["n_clusters"]),
                "minimum_group_observations": MINIMUM_GROUP_OBSERVATIONS,
                "mean_boundary_distance": boundary["mean_boundary_distance"],
                "mean_internal_distance": boundary["mean_internal_distance"],
                "boundary_strength_ratio": boundary["boundary_strength_ratio"],
                "group_observation_counts": dict(
                    candidate["observation_group_counts"]
                ),
                "group_node_counts": group_node_counts,
                "configuration": {
                    "som": dict(som["configuration"]),
                    "hierarchical": dict(candidate["hierarchy"]),
                },
                "warnings": [],
                "dataset_schema_version": CLUSTER_DATASET_SCHEMA_VERSION,
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
        )
        common = {
            "answer_slot_id": metadata["answer_slot_id"],
            "answer_slot_ids": metadata["answer_slot_ids"],
            "comparison_group_id": group_id,
            "cohort_id": group_id,
            "decision_point": metadata["decision_point"],
            "decision_points": metadata["decision_points"],
            "tick": metadata["tick"],
            "ticks": metadata["ticks"],
        }
        nodes.extend(
            {
                **common,
                **dict(node),
                "som_attempt_id": som["attempt_id"],
                "grouping_attempt_id": candidate["attempt_id"],
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
            for node in candidate["node_rows"]
        )
        component_planes.extend(
            {
                "comparison_group_id": group_id,
                "cohort_id": group_id,
                "som_attempt_id": som["attempt_id"],
                **dict(row),
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
            for row in som["component_plane_rows"]
        )
        for edge_kind in ("boundary_edges", "internal_edges"):
            boundaries.extend(
                {
                    "comparison_group_id": group_id,
                    "cohort_id": group_id,
                    "grouping_attempt_id": candidate["attempt_id"],
                    **dict(row),
                    "boundary": edge_kind == "boundary_edges",
                    "table_schema_version": TABLE_SCHEMA_VERSION,
                }
                for row in boundary[edge_kind]
            )
        prototypes.extend(
            {
                "comparison_group_id": group_id,
                "cohort_id": group_id,
                "grouping_attempt_id": candidate["attempt_id"],
                **dict(row),
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
            for row in candidate["group_rows"]
        )
        events.append(
            {
                **common,
                "phase": "topology_constrained_som_grouping",
                "status": "clustered",
                "message": "Human-confirmed topology-constrained Ward grouping.",
                "error": "",
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
        )

    return AnswerClusterResult(
        assignment_rows=_json_safe(assignments),
        plot_rows=_json_safe(plots),
        model_summary_rows=_json_safe(summaries),
        calibration_rows=[],
        som_node_rows=_json_safe(nodes),
        som_component_plane_rows=_json_safe(component_planes),
        boundary_rows=_json_safe(boundaries),
        prototype_summary_rows=_json_safe(prototypes),
        decision_summary_rows=_json_safe(decision_summaries),
        flagged_answer_rows=_json_safe(flags),
        event_rows=_json_safe(events),
    )


def _topology_group_metadata(
    group_id: str,
    rows: list[dict[str, Any]],
    units: list[Any],
) -> dict[str, Any]:
    vectorized_ids = {str(row["answer_unit_id"]) for row in rows}
    answer_slot_ids = sorted({str(row["answer_slot_id"]) for row in rows})
    decision_points = sorted({int(row["decision_point"]) for row in rows})
    ticks = sorted({int(row["tick"]) for row in rows})
    return {
        "answer_slot_id": answer_slot_ids[0] if len(answer_slot_ids) == 1 else None,
        "answer_slot_ids": answer_slot_ids,
        "comparison_group_id": group_id,
        "cohort_id": group_id,
        "decision_point": decision_points[0] if len(decision_points) == 1 else None,
        "decision_points": decision_points,
        "tick": ticks[0] if len(ticks) == 1 else None,
        "ticks": ticks,
        "distinct_agent_count": len({str(row["agent_id"]) for row in rows}),
        "answer_unit_count": len(units),
        "vectorized_answer_count": len(rows),
        "missing_rejected_answer_count": sum(
            unit.status in {"rejected", "outcome_only"}
            or unit.answer_unit_id not in vectorized_ids
            for unit in units
        ),
        "rejected_answer_count": sum(unit.status == "rejected" for unit in units),
    }


def _answer_key_audit(
    assignments: list[dict[str, Any]],
    *,
    answer_unit_count: int,
    missing_count: int,
    rejected_count: int,
    partial_dominance_threshold: float,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    by_cluster: dict[int, list[dict[str, Any]]] = {}
    for row in assignments:
        cluster_id = row.get("cluster_id")
        if cluster_id is not None:
            by_cluster.setdefault(int(cluster_id), []).append(row)

    summaries: list[dict[str, Any]] = []
    flags: list[dict[str, Any]] = []
    for cluster_id in sorted(by_cluster):
        rows = by_cluster[cluster_id]
        counts: dict[str, int] = {}
        display_by_token: dict[str, Any] = {}
        for row in rows:
            token = _answer_key_token(row.get("answer_key"))
            counts[token] = counts.get(token, 0) + 1
            display_by_token[token] = row.get("answer_key")
        maximum = max(counts.values()) if counts else 0
        winners = sorted(
            token for token, count in counts.items() if count == maximum
        )
        dominant_token = winners[0] if len(winners) == 1 else None
        dominant = (
            display_by_token[dominant_token]
            if dominant_token is not None
            else None
        )
        share = maximum / len(rows) if rows else 0.0
        if len(counts) == 1:
            classification = "full_dominance"
        elif dominant is not None and share >= partial_dominance_threshold:
            classification = "partial_dominance"
        else:
            classification = "insufficient_dominance"

        for row in rows:
            row["dominant_answer_key"] = dominant
            row["dominance_share"] = share
            row["cluster_classification"] = classification
            if classification == "partial_dominance":
                row["is_flagged"] = row.get("answer_key") != dominant
                row["flag_type"] = (
                    "minority_answer_key" if row["is_flagged"] else None
                )
            elif classification == "insufficient_dominance":
                row["is_flagged"] = True
                row["flag_type"] = "inconclusive_answer_key_mix"
            else:
                row["is_flagged"] = False
                row["flag_type"] = None

        answer_key_counts = {
            str(display_by_token[token]): count
            for token, count in sorted(
                counts.items(), key=lambda item: (-item[1], item[0])
            )
        }
        first = rows[0]
        answer_slot_ids = sorted({str(row["answer_slot_id"]) for row in rows})
        decision_points = sorted({int(row["decision_point"]) for row in rows})
        ticks = sorted({int(row["tick"]) for row in rows})
        summaries.append(
            {
                "answer_slot_id": (
                    answer_slot_ids[0] if len(answer_slot_ids) == 1 else None
                ),
                "answer_slot_ids": answer_slot_ids,
                "comparison_group_id": first["comparison_group_id"],
                "cohort_id": first["comparison_group_id"],
                "decision_point": (
                    decision_points[0] if len(decision_points) == 1 else None
                ),
                "decision_points": decision_points,
                "tick": ticks[0] if len(ticks) == 1 else None,
                "ticks": ticks,
                "cluster_id": cluster_id,
                "cluster_key": first["cluster_key"],
                "cluster_size": len(rows),
                "cluster_share": len(rows) / len(assignments),
                "distinct_agent_count": len(
                    {str(row["agent_id"]) for row in rows}
                ),
                "answer_unit_count": answer_unit_count,
                "answer_key_counts": answer_key_counts,
                "dominant_answer_key": dominant,
                "dominance_share": share,
                "cluster_classification": classification,
                "missing_rejected_answer_count": missing_count,
                "rejected_answer_count": rejected_count,
                "flag_count": sum(bool(row["is_flagged"]) for row in rows),
                "table_schema_version": TABLE_SCHEMA_VERSION,
            }
        )
        for row in rows:
            if not row["is_flagged"]:
                continue
            flags.append(
                {
                    "answer_unit_id": row["answer_unit_id"],
                    "decision_context_id": row["decision_context_id"],
                    "answer_slot_id": row["answer_slot_id"],
                    "comparison_group_id": row["comparison_group_id"],
                    "cohort_id": row["comparison_group_id"],
                    "response_id": row["response_id"],
                    "agent_id": row["agent_id"],
                    "agent_type": row.get("agent_type", ""),
                    "decision_point": row["decision_point"],
                    "tick": row["tick"],
                    "task_id": row["task_id"],
                    "cluster_id": row["cluster_id"],
                    "cluster_key": row["cluster_key"],
                    "assignment_method": row["assignment_method"],
                    "flag_type": row["flag_type"],
                    "cluster_classification": row[
                        "cluster_classification"
                    ],
                    "answer_key": row["answer_key"],
                    "dominant_answer_key": row["dominant_answer_key"],
                    "dominance_share": row["dominance_share"],
                    "attachment_score": row.get("attachment_score"),
                    "attachment_margin": row.get("attachment_margin"),
                    "som_quantization_distance": row.get(
                        "som_quantization_distance"
                    ),
                    "cluster_distance_percentile": row.get(
                        "cluster_distance_percentile"
                    ),
                    "finding_scope": "answer_unit",
                    "table_schema_version": TABLE_SCHEMA_VERSION,
                }
            )
    return assignments, summaries, flags


def _answer_key_token(value: Any) -> str:
    import json

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


__all__ = [
    "AnswerClusterResult",
    "run_answer_level_clustering",
    "run_answer_level_topology_clustering",
]
