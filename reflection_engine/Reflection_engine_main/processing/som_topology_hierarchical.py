"""Deterministic SOM candidates and topology-constrained Ward grouping.

The model is deliberately split into two serialisable stages.  A SOM
candidate contains only cohort-local numerical vectors and their provenance;
realised answer outcomes are never copied into either candidate.  A grouping
candidate clusters the SOM prototype vectors while using the rectangular grid
only as a connectivity constraint.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from statistics import mean, median
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.sparse import coo_matrix
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

from reflection_engine.Reflection_engine_main.processing.som_kmeans import (
    BatchSOM,
)


SOM_CANDIDATE_SCHEMA_VERSION = "reflection_som_candidate.v1"
GROUPING_CANDIDATE_SCHEMA_VERSION = "reflection_topology_grouping_candidate.v1"
CLUSTERING_METHOD = "topology_constrained_som_ward_v1"
ASSIGNMENT_METHOD = "som_bmu_topology_group"
SOM_SIZE_POLICY = "nearest_square_to_5_sqrt_n.v1"
MINIMUM_OBSERVATIONS = 4
MINIMUM_GROUP_OBSERVATIONS = 2
EPS = np.finfo(float).eps


class TopologyClusteringError(ValueError):
    """Raised when a staged clustering contract cannot be satisfied."""


@dataclass(frozen=True)
class TopologySOMConfig:
    """Configuration frozen into every deterministic SOM attempt."""

    configuration_version: str = CLUSTERING_METHOD
    seed: int = 42
    som_epochs: int = 60
    sigma_start: float | None = None
    sigma_end: float = 0.65
    chunk_size: int = 2048

    def __post_init__(self) -> None:
        if self.configuration_version != CLUSTERING_METHOD:
            raise ValueError(
                f"configuration_version must be {CLUSTERING_METHOD!r}"
            )
        if self.som_epochs < 1 or self.chunk_size < 1:
            raise ValueError("SOM epochs and chunk size must be positive")
        if not np.isfinite(float(self.sigma_end)) or self.sigma_end <= 0:
            raise ValueError("sigma_end must be a finite positive number")


def formula_som_grid(observation_count: int) -> dict[str, int | float | str]:
    """Return the square nearest to ``5 * sqrt(N)`` with lower-square ties."""

    if isinstance(observation_count, bool) or int(observation_count) < 1:
        raise ValueError("observation_count must be a positive integer")
    count = int(observation_count)
    target = 5.0 * math.sqrt(count)
    root = math.sqrt(target)
    lower = max(2, int(math.floor(root)))
    upper = max(2, int(math.ceil(root)))
    side = min(
        {lower, upper},
        key=lambda value: (abs(value * value - target), value),
    )
    return {
        "policy": SOM_SIZE_POLICY,
        "observation_count": count,
        "target_map_units": target,
        "grid_side": int(side),
        "map_rows": int(side),
        "map_cols": int(side),
        "map_units": int(side * side),
    }


def som_eligibility(
    numerical_rows: Sequence[Mapping[str, Any]],
    *,
    cohort_id: str,
) -> dict[str, Any]:
    """Describe whether one cohort can enter the human-reviewed SOM stage."""

    rows = _cohort_rows(numerical_rows, cohort_id)
    count = len(rows)
    if count < MINIMUM_OBSERVATIONS:
        return {
            "eligible": False,
            "status": "insufficient_data",
            "reason": (
                f"At least {MINIMUM_OBSERVATIONS} observations are required; "
                f"the cohort contains {count}."
            ),
            "observation_count": count,
        }
    matrix, _feature_names = _matrix_and_features(rows)
    unique_count = int(np.unique(matrix, axis=0).shape[0])
    active_count = int(np.sum(np.var(matrix, axis=0) > EPS))
    if unique_count < 2 or active_count < 1:
        return {
            "eligible": False,
            "status": "insufficient_data",
            "reason": "The cohort has fewer than two distinct usable vectors.",
            "observation_count": count,
            "unique_vector_count": unique_count,
            "active_feature_count": active_count,
        }
    return {
        "eligible": True,
        "status": "awaiting_som",
        "reason": "",
        "observation_count": count,
        "unique_vector_count": unique_count,
        "active_feature_count": active_count,
        **formula_som_grid(count),
    }


def build_som_candidate(
    numerical_rows: Sequence[Mapping[str, Any]],
    *,
    cohort_id: str,
    config: TopologySOMConfig | Mapping[str, Any] | None = None,
    progress_callback: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Fit and serialise one deterministic formula-sized cohort SOM."""

    cohort = str(cohort_id or "").strip()
    if not cohort:
        raise TopologyClusteringError("cohort_id must be non-empty text")
    _notify_progress(progress_callback, "validate")
    rows = _cohort_rows(numerical_rows, cohort)
    eligibility = som_eligibility(rows, cohort_id=cohort)
    if not eligibility["eligible"]:
        raise TopologyClusteringError(str(eligibility["reason"]))
    configuration = _som_config(config)
    raw_matrix, feature_names = _matrix_and_features(rows)
    active_mask = np.var(raw_matrix, axis=0) > EPS
    active_names = [
        name for name, active in zip(feature_names, active_mask) if active
    ]
    dropped_names = [
        name for name, active in zip(feature_names, active_mask) if not active
    ]
    _notify_progress(progress_callback, "standardize")
    scaler = StandardScaler()
    standard = scaler.fit_transform(raw_matrix[:, active_mask])
    sizing = formula_som_grid(len(rows))
    side = int(sizing["grid_side"])
    _notify_progress(progress_callback, "train")
    # Some macOS Accelerate builds emit spurious floating-point warnings for
    # small finite matrix multiplications.  Suppress the warnings at this
    # boundary, then fail closed on the actual fitted arrays below.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        som = BatchSOM(
            side,
            side,
            epochs=configuration.som_epochs,
            sigma_start=configuration.sigma_start,
            sigma_end=configuration.sigma_end,
            chunk_size=configuration.chunk_size,
            seed=configuration.seed,
        ).fit(standard)
    if (
        not np.isfinite(som.weights_).all()
        or not np.isfinite(som.quantization_distances_).all()
        or not np.isfinite(float(som.quantization_error_))
        or not np.isfinite(float(som.topographic_error_))
    ):
        raise TopologyClusteringError("SOM fitting produced non-finite values")
    _notify_progress(progress_callback, "diagnostics")

    input_digest = _input_digest(cohort, rows, feature_names)
    attempt_signature = {
        "schema_version": SOM_CANDIDATE_SCHEMA_VERSION,
        "cohort_id": cohort,
        "input_digest": input_digest,
        "configuration": asdict(configuration),
        "sizing": sizing,
    }
    attempt_digest = _digest(attempt_signature)
    attempt_id = f"SOM_{attempt_digest[:24]}"
    edges = _grid_edges(som.coordinates_, som.weights_)
    distances_by_node: dict[int, list[float]] = {
        index: [] for index in range(som.n_units)
    }
    for edge in edges:
        distances_by_node[int(edge["source_node_index"])].append(
            float(edge["prototype_distance"])
        )
        distances_by_node[int(edge["target_node_index"])].append(
            float(edge["prototype_distance"])
        )

    full_original = np.zeros((som.n_units, len(feature_names)), dtype=float)
    full_standard = np.zeros((som.n_units, len(feature_names)), dtype=float)
    full_original[:, active_mask] = scaler.inverse_transform(som.weights_)
    full_standard[:, active_mask] = som.weights_
    if np.any(~active_mask):
        full_original[:, ~active_mask] = raw_matrix[0, ~active_mask]

    node_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []
    for node_index, (node_row, node_col) in enumerate(som.coordinates_):
        neighbour_distances = distances_by_node[node_index]
        u_value = mean(neighbour_distances) if neighbour_distances else 0.0
        node_rows.append(
            {
                "node_index": int(node_index),
                "node_row": int(node_row),
                "node_col": int(node_col),
                "occupancy": int(som.occupancy_[node_index]),
                "occupied": bool(som.occupancy_[node_index] > 0),
                "u_matrix_value": float(u_value),
                "neighbour_distance": float(u_value),
                "prototype_standardized": {
                    name: float(full_standard[node_index, index])
                    for index, name in enumerate(feature_names)
                },
                "prototype_original": {
                    name: float(full_original[node_index, index])
                    for index, name in enumerate(feature_names)
                },
            }
        )
        for feature_index, feature_name in enumerate(feature_names):
            component_rows.append(
                {
                    "node_index": int(node_index),
                    "node_row": int(node_row),
                    "node_col": int(node_col),
                    "feature_name": feature_name,
                    "active": bool(active_mask[feature_index]),
                    "standardized_value": float(
                        full_standard[node_index, feature_index]
                    ),
                    "original_value": float(
                        full_original[node_index, feature_index]
                    ),
                }
            )

    observation_rows = []
    for source, bmu, distance in zip(
        rows, som.bmu_indices_, som.quantization_distances_
    ):
        coordinate = som.coordinates_[int(bmu)]
        observation_rows.append(
            {
                "answer_unit_id": str(source["answer_unit_id"]),
                "response_id": str(source.get("response_id") or ""),
                "agent_id": source.get("agent_id"),
                "bmu_index": int(bmu),
                "bmu_row": int(coordinate[0]),
                "bmu_col": int(coordinate[1]),
                "som_quantization_distance": float(distance),
            }
        )

    return _json_safe(
        {
            "schema_version": SOM_CANDIDATE_SCHEMA_VERSION,
            "attempt_id": attempt_id,
            "attempt_sha256": attempt_digest,
            "clustering_method": CLUSTERING_METHOD,
            "cohort_id": cohort,
            "input_digest": input_digest,
            "status": "ready",
            "configuration": asdict(configuration),
            "sizing": sizing,
            "observation_count": len(rows),
            "feature_names": feature_names,
            "active_feature_names": active_names,
            "dropped_constant_features": dropped_names,
            "standardization": {
                "active_feature_names": active_names,
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
            },
            "diagnostics": {
                "som_quantization_error": float(som.quantization_error_),
                "som_topographic_error": float(som.topographic_error_),
                "occupied_map_units": int(np.sum(som.occupancy_ > 0)),
                "map_units": int(som.n_units),
            },
            "node_rows": node_rows,
            "edge_rows": edges,
            "component_plane_rows": component_rows,
            "observation_bmus": observation_rows,
        }
    )


def build_hierarchical_candidate(
    som_candidate: Mapping[str, Any],
    *,
    n_clusters: int,
    progress_callback: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Group all SOM prototypes with Ward linkage and grid connectivity."""

    _notify_progress(progress_callback, "connect")
    som = _validated_som_candidate(som_candidate)
    count = int(som["observation_count"])
    node_rows = sorted(som["node_rows"], key=lambda row: int(row["node_index"]))
    node_count = len(node_rows)
    if isinstance(n_clusters, bool):
        raise TopologyClusteringError("n_clusters must be an integer")
    k = int(n_clusters)
    maximum = min(node_count, count // MINIMUM_GROUP_OBSERVATIONS)
    if not 2 <= k <= maximum:
        raise TopologyClusteringError(
            f"n_clusters must be between 2 and {maximum} for this cohort"
        )

    active_names = list(som["active_feature_names"])
    prototypes = np.asarray(
        [
            [float(row["prototype_standardized"][name]) for name in active_names]
            for row in node_rows
        ],
        dtype=float,
    )
    connectivity = _connectivity_matrix(node_count, som["edge_rows"])
    _notify_progress(progress_callback, "fit")
    model = AgglomerativeClustering(
        n_clusters=k,
        metric="euclidean",
        linkage="ward",
        connectivity=connectivity,
        compute_distances=True,
    ).fit(prototypes)
    canonical = _canonical_group_labels(model.labels_)
    adjacency = _adjacency(node_count, som["edge_rows"])
    _validate_connected_groups(canonical, adjacency)

    _notify_progress(progress_callback, "assign")
    assignments = []
    observation_counts = {group_id: 0 for group_id in sorted(set(canonical))}
    for row in som["observation_bmus"]:
        group_id = int(canonical[int(row["bmu_index"])])
        observation_counts[group_id] += 1
        assignments.append({**dict(row), "cluster_id": group_id})
    valid = all(
        value >= MINIMUM_GROUP_OBSERVATIONS
        for value in observation_counts.values()
    )
    invalid_groups = [
        group_id
        for group_id, value in sorted(observation_counts.items())
        if value < MINIMUM_GROUP_OBSERVATIONS
    ]
    reason = (
        ""
        if valid
        else "Groups "
        + ", ".join(str(value) for value in invalid_groups)
        + f" contain fewer than {MINIMUM_GROUP_OBSERVATIONS} observations."
    )

    _notify_progress(progress_callback, "diagnostics")
    boundary = _boundary_diagnostics(som["edge_rows"], canonical)
    group_rows = _group_summaries(
        som,
        canonical,
        observation_counts,
        boundary["boundary_edges"],
    )
    nodes_with_groups = [
        {**dict(row), "cluster_id": int(canonical[index])}
        for index, row in enumerate(node_rows)
    ]
    attempt_signature = {
        "schema_version": GROUPING_CANDIDATE_SCHEMA_VERSION,
        "som_attempt_id": som["attempt_id"],
        "som_attempt_sha256": som["attempt_sha256"],
        "n_clusters": k,
        "method": CLUSTERING_METHOD,
        "linkage": "ward",
        "metric": "euclidean",
        "connectivity": "rectangular_four_neighbour",
    }
    attempt_digest = _digest(attempt_signature)
    attempt_id = f"HCG_{attempt_digest[:24]}"
    return _json_safe(
        {
            "schema_version": GROUPING_CANDIDATE_SCHEMA_VERSION,
            "attempt_id": attempt_id,
            "attempt_sha256": attempt_digest,
            "som_attempt_id": som["attempt_id"],
            "cohort_id": som["cohort_id"],
            "input_digest": som["input_digest"],
            "clustering_method": CLUSTERING_METHOD,
            "assignment_method": ASSIGNMENT_METHOD,
            "n_clusters": k,
            "status": "candidate_valid" if valid else "candidate_invalid",
            "confirmable": valid,
            "reason": reason,
            "minimum_group_observations": MINIMUM_GROUP_OBSERVATIONS,
            "observation_group_counts": {
                str(key): int(value)
                for key, value in sorted(observation_counts.items())
            },
            "node_rows": nodes_with_groups,
            "observation_assignments": assignments,
            "group_rows": group_rows,
            "boundary_diagnostics": boundary,
            "hierarchy": {
                "children": np.asarray(model.children_, dtype=int).tolist(),
                "merge_distances": np.asarray(
                    model.distances_, dtype=float
                ).tolist(),
                "linkage": "ward",
                "metric": "euclidean",
                "connectivity": "rectangular_four_neighbour",
            },
        }
    )


def hierarchical_k_values(som_candidate: Mapping[str, Any]) -> list[int]:
    """Return the user-selectable group counts for a valid SOM candidate."""

    som = _validated_som_candidate(som_candidate)
    maximum = min(
        len(som["node_rows"]),
        int(som["observation_count"]) // MINIMUM_GROUP_OBSERVATIONS,
    )
    return list(range(2, maximum + 1))


def _cohort_rows(
    numerical_rows: Sequence[Mapping[str, Any]], cohort_id: str
) -> list[dict[str, Any]]:
    if not isinstance(numerical_rows, Sequence) or isinstance(
        numerical_rows, (str, bytes)
    ):
        raise TypeError("numerical_rows must be a sequence of objects")
    rows = [
        dict(row)
        for row in numerical_rows
        if isinstance(row, Mapping)
        and str(row.get("cohort_id") or row.get("comparison_group_id") or "")
        == str(cohort_id)
    ]
    rows.sort(key=lambda row: str(row.get("answer_unit_id") or ""))
    if not rows:
        raise TopologyClusteringError(
            f"No numerical observations were found for cohort {cohort_id!r}"
        )
    identifiers = [str(row.get("answer_unit_id") or "") for row in rows]
    if any(not value for value in identifiers) or len(set(identifiers)) != len(
        identifiers
    ):
        raise TopologyClusteringError(
            "Cohort numerical rows require unique answer_unit_id values"
        )
    return rows


def _matrix_and_features(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, list[str]]:
    first_basis = rows[0].get("basis")
    if not isinstance(first_basis, list) or not first_basis:
        raise TopologyClusteringError("Cohort rows require a non-empty basis")
    feature_names = [str(row.get("variant_key") or "") for row in first_basis]
    if any(not value for value in feature_names) or len(set(feature_names)) != len(
        feature_names
    ):
        raise TopologyClusteringError("The cohort basis is invalid")
    vectors = []
    for row in rows:
        basis = row.get("basis")
        if not isinstance(basis, list) or [
            str(item.get("variant_key") or "") for item in basis
        ] != feature_names:
            raise TopologyClusteringError(
                "Every cohort observation must use the same ordered basis"
            )
        vector = row.get("vector")
        if not isinstance(vector, list) or len(vector) != len(feature_names):
            raise TopologyClusteringError(
                "Every cohort observation requires a complete numerical vector"
            )
        vectors.append(vector)
    matrix = np.asarray(vectors, dtype=float)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise TopologyClusteringError("Cohort vectors must be finite")
    return matrix, feature_names


def _som_config(
    value: TopologySOMConfig | Mapping[str, Any] | None,
) -> TopologySOMConfig:
    if value is None:
        return TopologySOMConfig()
    if isinstance(value, TopologySOMConfig):
        return value
    if isinstance(value, Mapping):
        return TopologySOMConfig(**dict(value))
    raise TypeError("config must be TopologySOMConfig, an object, or None")


def _input_digest(
    cohort_id: str,
    rows: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str],
) -> str:
    payload = {
        "cohort_id": cohort_id,
        "feature_names": list(feature_names),
        "observations": [
            {
                "answer_unit_id": str(row["answer_unit_id"]),
                "vector": [float(value) for value in row["vector"]],
            }
            for row in rows
        ],
    }
    return _digest(payload)


def _grid_edges(
    coordinates: np.ndarray, weights: np.ndarray
) -> list[dict[str, Any]]:
    by_coordinate = {
        (int(row), int(col)): index
        for index, (row, col) in enumerate(coordinates)
    }
    edges: list[dict[str, Any]] = []
    for source, (row, col) in enumerate(coordinates):
        for neighbour in ((int(row) + 1, int(col)), (int(row), int(col) + 1)):
            target = by_coordinate.get(neighbour)
            if target is None:
                continue
            edges.append(
                {
                    "source_node_index": int(source),
                    "target_node_index": int(target),
                    "prototype_distance": float(
                        np.linalg.norm(weights[source] - weights[target])
                    ),
                }
            )
    return edges


def _connectivity_matrix(
    node_count: int, edge_rows: Sequence[Mapping[str, Any]]
):
    sources: list[int] = []
    targets: list[int] = []
    for edge in edge_rows:
        source = int(edge["source_node_index"])
        target = int(edge["target_node_index"])
        sources.extend((source, target))
        targets.extend((target, source))
    return coo_matrix(
        (np.ones(len(sources), dtype=int), (sources, targets)),
        shape=(node_count, node_count),
    ).tocsr()


def _adjacency(
    node_count: int, edge_rows: Sequence[Mapping[str, Any]]
) -> dict[int, set[int]]:
    result = {index: set() for index in range(node_count)}
    for edge in edge_rows:
        source = int(edge["source_node_index"])
        target = int(edge["target_node_index"])
        result[source].add(target)
        result[target].add(source)
    return result


def _canonical_group_labels(labels: np.ndarray) -> np.ndarray:
    raw = np.asarray(labels, dtype=int)
    groups = sorted(
        (int(np.min(np.flatnonzero(raw == label))), int(label))
        for label in np.unique(raw)
    )
    mapping = {old: index + 1 for index, (_minimum, old) in enumerate(groups)}
    return np.asarray([mapping[int(label)] for label in raw], dtype=int)


def _validate_connected_groups(
    labels: np.ndarray, adjacency: Mapping[int, set[int]]
) -> None:
    for group_id in sorted(set(int(value) for value in labels)):
        expected = {
            index for index, value in enumerate(labels) if int(value) == group_id
        }
        pending = [min(expected)]
        visited: set[int] = set()
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            pending.extend(
                neighbour
                for neighbour in adjacency[node]
                if neighbour in expected and neighbour not in visited
            )
        if visited != expected:
            raise TopologyClusteringError(
                f"Ward result group {group_id} is not connected on the SOM grid"
            )


def _boundary_diagnostics(
    edge_rows: Sequence[Mapping[str, Any]], labels: np.ndarray
) -> dict[str, Any]:
    boundary_edges: list[dict[str, Any]] = []
    internal_edges: list[dict[str, Any]] = []
    for raw in edge_rows:
        row = dict(raw)
        source = int(row["source_node_index"])
        target = int(row["target_node_index"])
        source_group = int(labels[source])
        target_group = int(labels[target])
        row.update(
            source_group_id=source_group,
            target_group_id=target_group,
        )
        if source_group == target_group:
            internal_edges.append(row)
        else:
            boundary_edges.append(row)
    boundary_values = [float(row["prototype_distance"]) for row in boundary_edges]
    internal_values = [float(row["prototype_distance"]) for row in internal_edges]
    boundary_mean = mean(boundary_values) if boundary_values else 0.0
    internal_mean = mean(internal_values) if internal_values else 0.0
    return {
        "boundary_edge_count": len(boundary_edges),
        "internal_edge_count": len(internal_edges),
        "mean_boundary_distance": float(boundary_mean),
        "median_boundary_distance": float(median(boundary_values))
        if boundary_values
        else 0.0,
        "mean_internal_distance": float(internal_mean),
        "median_internal_distance": float(median(internal_values))
        if internal_values
        else 0.0,
        "boundary_strength_ratio": (
            float(boundary_mean / internal_mean)
            if internal_mean > EPS
            else None
        ),
        "boundary_edges": boundary_edges,
        "internal_edges": internal_edges,
    }


def _group_summaries(
    som: Mapping[str, Any],
    labels: np.ndarray,
    observation_counts: Mapping[int, int],
    boundary_edges: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    node_rows = sorted(som["node_rows"], key=lambda row: int(row["node_index"]))
    feature_names = list(som["feature_names"])
    active_names = list(som["active_feature_names"])
    neighbours: dict[int, set[int]] = {
        group_id: set() for group_id in sorted(set(int(value) for value in labels))
    }
    for edge in boundary_edges:
        left = int(edge["source_group_id"])
        right = int(edge["target_group_id"])
        neighbours[left].add(right)
        neighbours[right].add(left)

    standard_means: dict[int, dict[str, float]] = {}
    original_means: dict[int, dict[str, float]] = {}
    for group_id in neighbours:
        indices = [index for index, value in enumerate(labels) if int(value) == group_id]
        standard_means[group_id] = {
            name: float(
                np.mean(
                    [node_rows[index]["prototype_standardized"][name] for index in indices]
                )
            )
            for name in feature_names
        }
        original_means[group_id] = {
            name: float(
                np.mean(
                    [node_rows[index]["prototype_original"][name] for index in indices]
                )
            )
            for name in feature_names
        }

    result = []
    for group_id in sorted(neighbours):
        indices = [index for index, value in enumerate(labels) if int(value) == group_id]
        values = standard_means[group_id]
        active_values = [(name, values[name]) for name in active_names]
        highest = sorted(active_values, key=lambda item: (-item[1], item[0]))[:3]
        lowest = sorted(active_values, key=lambda item: (item[1], item[0]))[:3]
        separations = []
        for neighbour in sorted(neighbours[group_id]):
            differences = sorted(
                (
                    {
                        "feature_name": name,
                        "absolute_standardized_difference": float(
                            abs(values[name] - standard_means[neighbour][name])
                        ),
                    }
                    for name in active_names
                ),
                key=lambda row: (
                    -row["absolute_standardized_difference"],
                    row["feature_name"],
                ),
            )[:5]
            separations.append(
                {"neighbour_group_id": neighbour, "top_differences": differences}
            )
        result.append(
            {
                "cluster_id": group_id,
                "node_indices": indices,
                "node_count": len(indices),
                "observation_count": int(observation_counts[group_id]),
                "mean_prototype_standardized": values,
                "mean_prototype_original": original_means[group_id],
                "highest_dimensions": [
                    {"feature_name": name, "standardized_value": float(value)}
                    for name, value in highest
                ],
                "lowest_dimensions": [
                    {"feature_name": name, "standardized_value": float(value)}
                    for name, value in lowest
                ],
                "neighbouring_groups": sorted(neighbours[group_id]),
                "separating_dimensions": separations,
            }
        )
    return result


def _validated_som_candidate(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("som_candidate must be an object")
    candidate = json.loads(json.dumps(value))
    if candidate.get("schema_version") != SOM_CANDIDATE_SCHEMA_VERSION:
        raise TopologyClusteringError("Unsupported SOM candidate schema")
    if candidate.get("clustering_method") != CLUSTERING_METHOD:
        raise TopologyClusteringError("Unsupported SOM clustering method")
    attempt_digest = _digest(
        {
            "schema_version": SOM_CANDIDATE_SCHEMA_VERSION,
            "cohort_id": candidate.get("cohort_id"),
            "input_digest": candidate.get("input_digest"),
            "configuration": candidate.get("configuration"),
            "sizing": candidate.get("sizing"),
        }
    )
    if candidate.get("attempt_sha256") != attempt_digest or candidate.get(
        "attempt_id"
    ) != f"SOM_{attempt_digest[:24]}":
        raise TopologyClusteringError("SOM attempt identity is invalid")
    nodes = candidate.get("node_rows")
    edges = candidate.get("edge_rows")
    observations = candidate.get("observation_bmus")
    if not isinstance(nodes, list) or not nodes:
        raise TopologyClusteringError("SOM candidate has no nodes")
    if not isinstance(edges, list) or not edges:
        raise TopologyClusteringError("SOM candidate has no connectivity edges")
    if not isinstance(observations, list) or len(observations) != int(
        candidate.get("observation_count", -1)
    ):
        raise TopologyClusteringError("SOM candidate observation coverage is invalid")
    if [int(row["node_index"]) for row in nodes] != list(range(len(nodes))):
        raise TopologyClusteringError("SOM node indices must be contiguous")
    return candidate


def _digest(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _notify_progress(
    callback: Callable[[str], Any] | None,
    stage: str,
) -> None:
    if callback is not None:
        callback(stage)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


__all__ = [
    "ASSIGNMENT_METHOD",
    "CLUSTERING_METHOD",
    "GROUPING_CANDIDATE_SCHEMA_VERSION",
    "MINIMUM_GROUP_OBSERVATIONS",
    "MINIMUM_OBSERVATIONS",
    "SOM_CANDIDATE_SCHEMA_VERSION",
    "SOM_SIZE_POLICY",
    "TopologyClusteringError",
    "TopologySOMConfig",
    "build_hierarchical_candidate",
    "build_som_candidate",
    "formula_som_grid",
    "hierarchical_k_values",
    "som_eligibility",
]
