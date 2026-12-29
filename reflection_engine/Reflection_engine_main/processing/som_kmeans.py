"""Legacy SOM/K-means implementation and shared deterministic BatchSOM.

The staged topology workflow reuses :class:`BatchSOM` but does not call the
K-means selection path in this module. Historical artifacts and focused
regression tests retain the remaining implementation. UMAP is display-only and
cannot alter either historical fitting or the current topology method.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
import os
import tempfile
from time import perf_counter
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


EPS = np.finfo(float).eps
CLUSTERING_METHOD = "som_kmeans_v1"
ASSIGNMENT_METHOD = "som_bmu_kmeans"
OPERATIONAL_STATUSES = frozenset({"clustered"})
VALID_STATUSES = frozenset(
    {"clustered", "weak_evidence", "single_cluster", "insufficient_data", "failed"}
)
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.10


@dataclass(frozen=True)
class SOMKMeansConfig:
    """Versioned configuration for one independently calibrated tick."""

    configuration_version: str = CLUSTERING_METHOD
    seed: int = 42
    map_rows: int | None = None
    map_cols: int | None = None
    map_unit_multiplier: float = 5.0
    max_map_units: int = 225
    som_epochs: int = 60
    sigma_start: float | None = None
    sigma_end: float = 0.65
    chunk_size: int = 2048
    k_max: int = 10
    kmeans_trials: int = 30
    min_cluster_size: int = 2
    min_cluster_share: float = 0.02
    silhouette_sample_size: int = 3000
    efficiency_inertia_tolerance: float = 0.03
    efficiency_silhouette_tolerance: float = 0.02
    efficiency_stability_tolerance: float = 0.05
    minimum_elbow_strength: float = 0.05
    minimum_silhouette: float = 0.20
    minimum_restart_stability: float = 0.80
    minimum_feasible_restart_fraction: float = 0.50

    def __post_init__(self) -> None:
        if self.configuration_version != CLUSTERING_METHOD:
            raise ValueError(f"configuration_version must be {CLUSTERING_METHOD!r}")
        if (self.map_rows is None) != (self.map_cols is None):
            raise ValueError("map_rows and map_cols must be supplied together")
        if self.map_rows is not None and (self.map_rows < 1 or self.map_cols < 1):
            raise ValueError("SOM map dimensions must be positive")
        if self.map_unit_multiplier <= 0 or self.max_map_units < 1:
            raise ValueError("SOM map-unit limits must be positive")
        if self.som_epochs < 1 or self.chunk_size < 1:
            raise ValueError("som_epochs and chunk_size must be positive")
        if self.k_max < 1 or self.kmeans_trials < 1:
            raise ValueError("k_max and kmeans_trials must be positive")
        if self.min_cluster_size < 2:
            raise ValueError("min_cluster_size must be at least two")
        if not 0.0 <= self.min_cluster_share < 1.0:
            raise ValueError("min_cluster_share must be in [0, 1)")
        for name in (
            "minimum_elbow_strength",
            "minimum_feasible_restart_fraction",
        ):
            if not 0.0 <= float(getattr(self, name)) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")


def _as_finite_matrix(X: Any) -> np.ndarray:
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"Expected a two-dimensional matrix, received shape {matrix.shape}")
    if matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError("The matrix must contain at least one row and one feature")
    if not np.isfinite(matrix).all():
        row, column = np.argwhere(~np.isfinite(matrix))[0]
        raise ValueError(
            f"Input contains NaN or infinity at row {int(row)}, column {int(column)}"
        )
    return matrix


def _squared_distances(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    distances = (
        np.einsum("ij,ij->i", X, X)[:, None]
        + np.einsum("ij,ij->i", Y, Y)[None, :]
        - 2.0 * X @ Y.T
    )
    return np.maximum(distances, 0.0)


def _normalised_grid_projection(coordinates: np.ndarray) -> np.ndarray:
    """Return deterministic centred display coordinates for UMAP fallbacks."""

    grid = np.asarray(coordinates, dtype=float)
    projected = np.column_stack([grid[:, 1], -grid[:, 0]])
    projected -= projected.mean(axis=0, keepdims=True)
    extent = float(np.max(np.ptp(projected, axis=0))) if len(projected) else 0.0
    if extent > EPS:
        projected /= extent
    return projected


def _codebook_umap_projection(
    weights: np.ndarray,
    coordinates: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, str, str, str]:
    """Project SOM codebooks without allowing display work to fail clustering."""

    codebooks = np.asarray(weights, dtype=float)
    fallback = _normalised_grid_projection(coordinates)
    node_count = int(codebooks.shape[0])
    if node_count == 1:
        return (
            fallback,
            "single_node_fallback",
            "fallback",
            "UMAP needs at least three SOM nodes; the single node is centred.",
        )
    if node_count == 2:
        return (
            fallback,
            "two_node_fallback",
            "fallback",
            "UMAP needs at least three SOM nodes; the two nodes use a deterministic layout.",
        )
    if np.allclose(codebooks, codebooks[0], rtol=0.0, atol=EPS):
        return (
            fallback,
            "degenerate_codebook_fallback",
            "fallback",
            "All SOM codebook vectors are identical, so UMAP has no geometry to project.",
        )

    try:
        # Some system Python installations keep site-packages read-only. Numba,
        # which UMAP imports, needs an explicit writable cache in that case.
        os.environ.setdefault(
            "NUMBA_CACHE_DIR",
            os.path.join(tempfile.gettempdir(), "reflection_engine_numba_cache"),
        )
        import umap
    except Exception as exc:
        return (
            fallback,
            "missing_umap_dependency_fallback",
            "fallback",
            "UMAP could not be loaded. Install or repair `umap-learn` to enable the "
            f"codebook projection: {exc}",
        )

    try:
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=min(UMAP_N_NEIGHBORS, node_count - 1),
            min_dist=UMAP_MIN_DIST,
            metric="euclidean",
            init="random",
            random_state=int(seed),
            transform_seed=int(seed),
            n_jobs=1,
        )
        projected = np.asarray(reducer.fit_transform(codebooks), dtype=float)
        if projected.shape != (node_count, 2) or not np.isfinite(projected).all():
            raise ValueError("UMAP returned invalid projection coordinates")
        return projected, "umap_2d", "ok", ""
    except Exception as exc:
        return (
            fallback,
            "umap_error_fallback",
            "fallback",
            f"UMAP projection failed; deterministic SOM-grid coordinates are shown instead: {exc}",
        )


def _map_shape(X: np.ndarray, config: SOMKMeansConfig) -> tuple[int, int]:
    """Return a rectangular shape whose area never exceeds min(N, 225)."""

    cap = min(int(X.shape[0]), int(config.max_map_units), 225)
    if config.map_rows is not None:
        rows, cols = int(config.map_rows), int(config.map_cols)
        if rows * cols > cap:
            raise ValueError(
                f"Requested SOM grid has {rows * cols} units; the per-tick cap is {cap}"
            )
        return rows, cols

    target = min(cap, max(1, int(round(config.map_unit_multiplier * np.sqrt(X.shape[0])))))
    aspect = 1.0
    if X.shape[1] >= 2 and X.shape[0] >= 3 and np.any(np.std(X, axis=0) > EPS):
        singular_values = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
        if singular_values.size >= 2 and singular_values[1] > EPS:
            aspect = float(np.clip(singular_values[0] / singular_values[1], 0.5, 2.0))

    best_rows, best_cols = 1, target
    best_score = float("inf")
    for rows in range(1, target + 1):
        for cols in {max(1, target // rows), max(1, int(np.ceil(target / rows)))}:
            area = rows * cols
            if area > target:
                continue
            shape_ratio = rows / cols
            score = (target - area) * 10.0 + abs(np.log(max(shape_ratio, EPS) / aspect))
            if score < best_score:
                best_rows, best_cols, best_score = rows, cols, score
    return int(best_rows), int(best_cols)


class BatchSOM:
    """Rectangular PCA-initialised batch self-organising map."""

    def __init__(
        self,
        rows: int,
        cols: int,
        *,
        epochs: int,
        sigma_start: float | None,
        sigma_end: float,
        chunk_size: int,
        seed: int,
    ) -> None:
        self.rows = int(rows)
        self.cols = int(cols)
        self.epochs = int(epochs)
        self.sigma_start = sigma_start
        self.sigma_end = float(sigma_end)
        self.chunk_size = int(chunk_size)
        self.seed = int(seed)

    @property
    def n_units(self) -> int:
        return self.rows * self.cols

    def _initialise(self, X: np.ndarray) -> np.ndarray:
        mean = X.mean(axis=0)
        centred = X - mean
        if np.allclose(centred, 0.0):
            return np.repeat(mean[None, :], self.n_units, axis=0)

        _, singular_values, components = np.linalg.svd(centred, full_matrices=False)
        scales = singular_values / max(np.sqrt(max(X.shape[0] - 1, 1)), 1.0)
        row_axis = np.linspace(-1.0, 1.0, self.rows) if self.rows > 1 else np.zeros(1)
        col_axis = np.linspace(-1.0, 1.0, self.cols) if self.cols > 1 else np.zeros(1)
        rr, cc = np.meshgrid(row_axis, col_axis, indexing="ij")
        weights = np.repeat(mean[None, :], self.n_units, axis=0)
        if components.shape[0] >= 1:
            weights += rr.reshape(-1, 1) * scales[0] * components[0]
        if components.shape[0] >= 2:
            weights += cc.reshape(-1, 1) * scales[1] * components[1]
        rng = np.random.default_rng(self.seed)
        jitter_scale = max(float(np.mean(np.std(X, axis=0))), 1.0) * 1e-6
        return weights + rng.normal(0.0, jitter_scale, size=weights.shape)

    def _bmus(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        indices: list[np.ndarray] = []
        distances: list[np.ndarray] = []
        for start in range(0, X.shape[0], self.chunk_size):
            chunk = X[start : start + self.chunk_size]
            d2 = _squared_distances(chunk, self.weights_)
            bmu = np.argmin(d2, axis=1)
            indices.append(bmu)
            distances.append(np.sqrt(d2[np.arange(chunk.shape[0]), bmu]))
        return np.concatenate(indices), np.concatenate(distances)

    def fit(self, X: np.ndarray) -> "BatchSOM":
        row_coords, col_coords = np.meshgrid(
            np.arange(self.rows), np.arange(self.cols), indexing="ij"
        )
        self.coordinates_ = np.column_stack([row_coords.ravel(), col_coords.ravel()])
        self.grid_distance_squared_ = _squared_distances(
            self.coordinates_.astype(float), self.coordinates_.astype(float)
        )
        self.weights_ = self._initialise(X)
        sigma0 = max(
            float(self.sigma_start)
            if self.sigma_start is not None
            else max(self.rows, self.cols) / 2.0,
            self.sigma_end,
        )

        for epoch in range(self.epochs):
            progress = epoch / max(self.epochs - 1, 1)
            sigma = sigma0 * (self.sigma_end / sigma0) ** progress
            numerator = np.zeros_like(self.weights_)
            denominator = np.zeros(self.n_units, dtype=float)
            for start in range(0, X.shape[0], self.chunk_size):
                chunk = X[start : start + self.chunk_size]
                bmus = np.argmin(_squared_distances(chunk, self.weights_), axis=1)
                neighbourhood = np.exp(
                    -self.grid_distance_squared_[:, bmus] / (2.0 * sigma**2)
                )
                numerator += neighbourhood @ chunk
                denominator += neighbourhood.sum(axis=1)
            active = denominator > EPS
            self.weights_[active] = numerator[active] / denominator[active, None]

        self.bmu_indices_, self.quantization_distances_ = self._bmus(X)
        self.occupancy_ = np.bincount(self.bmu_indices_, minlength=self.n_units)
        self.quantization_error_ = float(np.mean(self.quantization_distances_))
        self.topographic_error_ = self._topographic_error(X)
        return self

    def _topographic_error(self, X: np.ndarray) -> float:
        if self.n_units < 2:
            return 0.0
        errors = 0
        for start in range(0, X.shape[0], self.chunk_size):
            chunk = X[start : start + self.chunk_size]
            two = np.argpartition(_squared_distances(chunk, self.weights_), kth=1, axis=1)[:, :2]
            delta = self.coordinates_[two[:, 0]] - self.coordinates_[two[:, 1]]
            errors += int(np.sum(np.sqrt(np.sum(delta**2, axis=1)) > np.sqrt(2.0) + EPS))
        return float(errors / X.shape[0])

    def transform(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._bmus(X)

    def node_frame(self, node_cluster_ids: Sequence[Any] | None = None) -> pd.DataFrame:
        inherited = list(node_cluster_ids) if node_cluster_ids is not None else [None] * self.n_units
        projection, method, status, warning = _codebook_umap_projection(
            self.weights_,
            self.coordinates_,
            seed=self.seed,
        )
        rows: list[dict[str, Any]] = []
        for index, (row, col) in enumerate(self.coordinates_):
            neighbours = []
            for other, (other_row, other_col) in enumerate(self.coordinates_):
                if abs(int(row) - int(other_row)) + abs(int(col) - int(other_col)) == 1:
                    neighbours.append(float(np.linalg.norm(self.weights_[index] - self.weights_[other])))
            rows.append(
                {
                    "node_index": int(index),
                    "node_row": int(row),
                    "node_col": int(col),
                    "occupancy": int(self.occupancy_[index]),
                    "occupied": bool(self.occupancy_[index] > 0),
                    "neighbour_distance": float(np.mean(neighbours)) if neighbours else 0.0,
                    "u_matrix_value": float(np.mean(neighbours)) if neighbours else 0.0,
                    "cluster_id": inherited[index],
                    "umap_x": float(projection[index, 0]),
                    "umap_y": float(projection[index, 1]),
                    "umap_method": method,
                    "umap_status": status,
                    "umap_warning": warning,
                }
            )
        return pd.DataFrame(rows)


def _safe_metrics(
    X: np.ndarray, labels: np.ndarray, *, sample_size: int, seed: int
) -> tuple[float, float, float]:
    unique = np.unique(labels)
    if unique.size < 2 or unique.size >= X.shape[0]:
        return float("nan"), float("nan"), float("nan")
    if X.shape[0] > sample_size:
        rng = np.random.default_rng(seed)
        index = np.sort(rng.choice(X.shape[0], sample_size, replace=False))
        X_sil, labels_sil = X[index], labels[index]
    else:
        X_sil, labels_sil = X, labels
    return (
        float(silhouette_score(X_sil, labels_sil)),
        float(calinski_harabasz_score(X, labels)),
        float(davies_bouldin_score(X, labels)),
    )


def _mean_pairwise_ari(label_runs: Sequence[np.ndarray]) -> float:
    values = [adjusted_rand_score(left, right) for left, right in combinations(label_runs, 2)]
    return float(np.mean(values)) if values else 1.0


def _perpendicular_elbow(
    ks: np.ndarray, inertia: np.ndarray
) -> tuple[int, float, np.ndarray]:
    """Return the maximum true perpendicular distance on normalised axes."""

    if ks.size < 3 or np.ptp(inertia) <= EPS:
        return int(ks[0]), 0.0, np.zeros_like(inertia, dtype=float)
    x = (ks - ks.min()) / max(float(np.ptp(ks)), EPS)
    y = (inertia - inertia.min()) / max(float(np.ptp(inertia)), EPS)
    start = np.array([x[0], y[0]], dtype=float)
    end = np.array([x[-1], y[-1]], dtype=float)
    line = end - start
    denominator = max(float(np.linalg.norm(line)), EPS)
    points = np.column_stack([x, y])
    delta = points - start
    distances = np.abs((line[0] * delta[:, 1] - line[1] * delta[:, 0]) / denominator)
    distances[[0, -1]] = 0.0
    index = int(np.argmax(distances))
    return int(ks[index]), float(distances[index]), distances


def _canonical_mapping(
    labels: np.ndarray, centres: np.ndarray
) -> tuple[dict[int, int], np.ndarray]:
    sizes = np.bincount(labels, minlength=centres.shape[0])
    order = sorted(
        range(centres.shape[0]),
        key=lambda label: (-int(sizes[label]), tuple(float(v) for v in centres[label])),
    )
    mapping = {int(old): int(new + 1) for new, old in enumerate(order)}
    canonical_centres = np.asarray([centres[old] for old in order], dtype=float)
    return mapping, canonical_centres


class SOMKMeans:
    """Fit and diagnose one tick-local SOM/K-means model."""

    def __init__(self, config: SOMKMeansConfig | None = None) -> None:
        self.config = config or SOMKMeansConfig()
        self.status_ = "failed"
        self.reason_ = "Estimator has not been fitted."

    def _prepare(self, X: Any, feature_names: Sequence[str] | None) -> np.ndarray:
        matrix = _as_finite_matrix(X)
        self.raw_matrix_ = matrix
        self.n_samples_, self.n_input_features_ = matrix.shape
        self.feature_names_ = list(feature_names or [f"feature_{i}" for i in range(matrix.shape[1])])
        if len(self.feature_names_) != matrix.shape[1]:
            raise ValueError("feature_names length does not match the matrix width")
        mask = np.var(matrix, axis=0) > EPS
        self.active_feature_mask_ = mask
        self.active_feature_names_ = [name for name, keep in zip(self.feature_names_, mask) if keep]
        self.dropped_constant_features_ = [name for name, keep in zip(self.feature_names_, mask) if not keep]
        if not np.any(mask):
            self.scaler_ = None
            self.all_features_constant_ = True
            return np.zeros((matrix.shape[0], 1), dtype=float)
        self.all_features_constant_ = False
        self.scaler_ = StandardScaler()
        return self.scaler_.fit_transform(matrix[:, mask])

    def _standardise(self, X: Any) -> np.ndarray:
        matrix = _as_finite_matrix(X)
        if matrix.shape[1] != self.n_input_features_:
            raise ValueError(f"Expected {self.n_input_features_} features, received {matrix.shape[1]}")
        if self.all_features_constant_:
            return np.zeros((matrix.shape[0], 1), dtype=float)
        return self.scaler_.transform(matrix[:, self.active_feature_mask_])

    def _fit_candidate(
        self,
        X: np.ndarray,
        occupied_weights: np.ndarray,
        occupied_counts: np.ndarray,
        occupied_bmu_lookup: np.ndarray,
        k: int,
        minimum_cluster_size: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        trials: list[dict[str, Any]] = []
        for trial in range(self.config.kmeans_trials):
            model = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=1,
                random_state=self.config.seed + 104729 * k + trial,
                algorithm="lloyd",
            )
            model.fit(occupied_weights, sample_weight=occupied_counts)
            occupied_labels = model.labels_.astype(int)
            sample_labels = occupied_labels[occupied_bmu_lookup]
            sizes = np.bincount(sample_labels, minlength=k)
            feasible = bool(sizes.size == k and sizes.min() >= minimum_cluster_size)
            sample_residual = X - model.cluster_centers_[sample_labels]
            sample_wcss = float(np.einsum("ij,ij->", sample_residual, sample_residual))
            trials.append(
                {
                    "model": model,
                    "sample_labels": sample_labels,
                    "cluster_sizes": sizes,
                    "codebook_inertia": float(model.inertia_),
                    "sample_wcss": sample_wcss,
                    "feasible": feasible,
                }
            )

        feasible_trials = [trial for trial in trials if trial["feasible"]]
        retained_pool = feasible_trials or trials
        retained = min(retained_pool, key=lambda trial: trial["codebook_inertia"])
        labels = retained["sample_labels"]
        silhouette, calinski, davies = _safe_metrics(
            X,
            labels,
            sample_size=self.config.silhouette_sample_size,
            seed=self.config.seed + k,
        )
        row = {
            "k": int(k),
            "codebook_inertia": retained["codebook_inertia"],
            "sample_wcss": retained["sample_wcss"],
            "silhouette": silhouette,
            "calinski_harabasz": calinski,
            "davies_bouldin": davies,
            "restart_stability_ari": _mean_pairwise_ari(
                [trial["sample_labels"] for trial in feasible_trials]
            ),
            "feasible_restart_fraction": float(len(feasible_trials) / self.config.kmeans_trials),
            "feasible_restart_count": int(len(feasible_trials)),
            "restart_count": int(self.config.kmeans_trials),
            "minimum_cluster_size_required": int(minimum_cluster_size),
            "minimum_cluster_size_observed": int(retained["cluster_sizes"].min()),
            "minimum_cluster_share_observed": float(retained["cluster_sizes"].min() / X.shape[0]),
            "size_constraints_pass": bool(retained["feasible"]),
            "cluster_sizes": retained["cluster_sizes"].astype(int).tolist(),
        }
        return row, retained

    def fit(self, X: Any, *, feature_names: Sequence[str] | None = None) -> "SOMKMeans":
        started = perf_counter()
        standard = self._prepare(X, feature_names)
        self.standardised_matrix_ = standard
        self.map_rows_, self.map_cols_ = _map_shape(standard, self.config)
        self.som_ = BatchSOM(
            self.map_rows_,
            self.map_cols_,
            epochs=self.config.som_epochs,
            sigma_start=self.config.sigma_start,
            sigma_end=self.config.sigma_end,
            chunk_size=self.config.chunk_size,
            seed=self.config.seed,
        ).fit(standard)

        occupied_mask = self.som_.occupancy_ > 0
        occupied_indices = np.flatnonzero(occupied_mask)
        occupied_weights = self.som_.weights_[occupied_mask]
        occupied_counts = self.som_.occupancy_[occupied_mask].astype(float)
        index_by_node = {int(node): index for index, node in enumerate(occupied_indices)}
        occupied_bmu_lookup = np.asarray(
            [index_by_node[int(node)] for node in self.som_.bmu_indices_], dtype=int
        )
        unique_vectors = int(np.unique(standard, axis=0).shape[0])
        minimum_cluster_size = max(
            int(self.config.min_cluster_size),
            int(np.ceil(self.config.min_cluster_share * self.n_samples_)),
        )
        maximum_k = min(
            int(self.config.k_max),
            int(occupied_weights.shape[0]),
            unique_vectors,
            int(self.n_samples_ // minimum_cluster_size),
        )
        self.minimum_cluster_size_ = minimum_cluster_size
        self.maximum_k_ = max(1, maximum_k)

        rows: list[dict[str, Any]] = []
        fitted_by_k: dict[int, dict[str, Any]] = {}
        candidate_ks = list(range(1, self.maximum_k_ + 1))
        for k in candidate_ks:
            row, fitted = self._fit_candidate(
                standard,
                occupied_weights,
                occupied_counts,
                occupied_bmu_lookup,
                k,
                minimum_cluster_size,
            )
            rows.append(row)
            fitted_by_k[k] = fitted

        calibration = pd.DataFrame(rows).sort_values("k").reset_index(drop=True)
        raw_inertia = calibration["codebook_inertia"].to_numpy(dtype=float)
        envelope = np.minimum.accumulate(raw_inertia)
        calibration["codebook_inertia_monotone_envelope"] = envelope
        calibration["relative_inertia_gain"] = np.r_[
            np.nan,
            np.maximum((envelope[:-1] - envelope[1:]) / np.maximum(envelope[:-1], EPS), 0.0),
        ]
        elbow_k, elbow_strength, elbow_distance = _perpendicular_elbow(
            calibration["k"].to_numpy(dtype=int), envelope
        )
        calibration["elbow_distance"] = elbow_distance
        calibration["is_elbow"] = calibration["k"].eq(elbow_k)
        self.elbow_k_, self.elbow_strength_ = int(elbow_k), float(elbow_strength)

        if self.n_samples_ < 4:
            selected_k = 1
            status = "insufficient_data"
            reason = "Too few agents to calibrate a meaningful elbow."
        elif self.all_features_constant_ or unique_vectors == 1:
            selected_k = 1
            status = "single_cluster"
            reason = "All active vectors are identical; one descriptive group was retained."
        elif self.maximum_k_ < 3:
            selected_k = 1
            status = "insufficient_data"
            reason = "Too few agents or feasible candidate values to calibrate a meaningful elbow."
        else:
            feasible = calibration[
                (calibration["k"] >= 2)
                & calibration["size_constraints_pass"]
                & calibration["silhouette"].notna()
            ].copy()
            if feasible.empty:
                selected_k = 1
                status = "single_cluster"
                reason = "No feasible multi-cluster candidate satisfied the minimum-size constraints."
            else:
                if elbow_k in feasible["k"].to_numpy(dtype=int):
                    reference = feasible.loc[feasible["k"].eq(elbow_k)].iloc[0]
                else:
                    reference = feasible.assign(
                        _distance=(feasible["k"] - elbow_k).abs()
                    ).sort_values(["_distance", "k"]).iloc[0]
                comparable = feasible[
                    (feasible["k"] <= int(reference["k"]))
                    & (
                        feasible["codebook_inertia_monotone_envelope"]
                        <= float(reference["codebook_inertia_monotone_envelope"])
                        * (1.0 + self.config.efficiency_inertia_tolerance)
                    )
                    & (
                        feasible["silhouette"]
                        >= float(reference["silhouette"])
                        - self.config.efficiency_silhouette_tolerance
                    )
                    & (
                        feasible["restart_stability_ari"]
                        >= float(reference["restart_stability_ari"])
                        - self.config.efficiency_stability_tolerance
                    )
                ]
                selected_k = int(
                    (comparable if not comparable.empty else reference.to_frame().T)
                    .sort_values("k")
                    .iloc[0]["k"]
                )
                selected_row = calibration.loc[calibration["k"].eq(selected_k)].iloc[0]
                gate_failures = []
                for passes, label in (
                    (elbow_strength >= self.config.minimum_elbow_strength, "elbow strength"),
                    (float(selected_row["silhouette"]) >= self.config.minimum_silhouette, "silhouette"),
                    (
                        float(selected_row["restart_stability_ari"])
                        >= self.config.minimum_restart_stability,
                        "restart stability",
                    ),
                    (
                        float(selected_row["feasible_restart_fraction"])
                        >= self.config.minimum_feasible_restart_fraction,
                        "feasible-restart fraction",
                    ),
                    (bool(selected_row["size_constraints_pass"]), "cluster-size constraints"),
                ):
                    if not passes:
                        gate_failures.append(label)
                if gate_failures:
                    status = "weak_evidence"
                    reason = "Grouping was suppressed because these v1 quality gates failed: " + ", ".join(gate_failures) + "."
                else:
                    status = "clustered"
                    reason = (
                        "Selected the feasible codebook-inertia elbow."
                        if selected_k == elbow_k
                        else "Selected the smallest feasible candidate within the configured elbow tolerances."
                    )

        calibration["is_selected"] = calibration["k"].eq(selected_k)
        calibration["selection_outcome"] = np.where(
            calibration["is_selected"], "selected", "rejected"
        )
        calibration["selection_reason"] = np.where(
            calibration["is_selected"], reason, "A different feasible candidate was selected."
        )
        self.calibration_ = calibration
        self.selected_k_ = int(selected_k)
        self.status_, self.reason_ = status, reason

        selected = fitted_by_k[self.selected_k_]
        self.kmeans_ = selected["model"]
        self.raw_training_labels_ = selected["sample_labels"].astype(int)
        self.raw_node_labels_ = self.kmeans_.predict(self.som_.weights_).astype(int)
        mapping, canonical_centres = _canonical_mapping(
            self.raw_training_labels_, self.kmeans_.cluster_centers_
        )
        self.canonical_mapping_ = mapping
        self.cluster_centres_ = canonical_centres
        self.training_cluster_ids_ = np.asarray(
            [mapping[int(label)] for label in self.raw_training_labels_], dtype=int
        )
        self.node_cluster_ids_ = np.asarray(
            [mapping[int(label)] for label in self.raw_node_labels_], dtype=int
        )
        self.runtime_seconds_ = float(perf_counter() - started)
        return self

    @property
    def operational(self) -> bool:
        return self.status_ in OPERATIONAL_STATUSES

    def assignment_frame(self, X: Any, *, active_step: int | None = None) -> pd.DataFrame:
        standard = self._standardise(X)
        bmus, quantization = self.som_.transform(standard)
        raw_labels = self.raw_node_labels_[bmus]
        canonical = np.asarray([self.canonical_mapping_[int(label)] for label in raw_labels])
        bmu_weights = self.som_.weights_[bmus]
        centre_d2 = _squared_distances(bmu_weights, self.cluster_centres_)
        assigned_indices = canonical - 1
        assigned_distance = np.sqrt(centre_d2[np.arange(len(canonical)), assigned_indices])

        if self.selected_k_ > 1:
            positive = centre_d2[centre_d2 > EPS]
            temperature = float(np.median(positive)) if positive.size else 1.0
            logits = -centre_d2 / (2.0 * max(temperature, EPS))
            logits -= logits.max(axis=1, keepdims=True)
            attachment = np.exp(logits)
            attachment /= attachment.sum(axis=1, keepdims=True)
            assigned_score = attachment[np.arange(len(canonical)), assigned_indices]
            alternatives = attachment.copy()
            alternatives[np.arange(len(canonical)), assigned_indices] = -np.inf
            second_score = alternatives.max(axis=1)
            margin = assigned_score - second_score
        else:
            assigned_score = np.ones(len(canonical), dtype=float)
            margin = np.ones(len(canonical), dtype=float)

        percentiles = np.zeros(len(canonical), dtype=float)
        for cluster_id in np.unique(canonical):
            mask = canonical == cluster_id
            reference = np.sort(assigned_distance[mask])
            percentiles[mask] = [
                np.searchsorted(reference, value, side="right") / max(len(reference), 1)
                for value in assigned_distance[mask]
            ]

        operational_ids: list[int | None] = (
            [int(value) for value in canonical] if self.operational else [None] * len(canonical)
        )
        tick = int(active_step) if active_step is not None else None
        return pd.DataFrame(
            {
                "cluster_id": operational_ids,
                "cluster_key": [
                    f"T{tick}-C{value}" if tick is not None and value is not None else None
                    for value in operational_ids
                ],
                "assignment_method": ASSIGNMENT_METHOD,
                "model_status": self.status_,
                "bmu_index": bmus.astype(int),
                "bmu_row": self.som_.coordinates_[bmus, 0].astype(int),
                "bmu_col": self.som_.coordinates_[bmus, 1].astype(int),
                "som_quantization_distance": quantization,
                "cluster_centroid_distance": assigned_distance,
                "cluster_distance_percentile": percentiles,
                "attachment_score": assigned_score,
                "attachment_margin": margin,
                "cluster_share": [
                    float(np.mean(canonical == value)) if self.operational else None
                    for value in canonical
                ],
            }
        )

    def node_frame(self) -> pd.DataFrame:
        node_ids = self.node_cluster_ids_.astype(object) if self.operational else [None] * self.som_.n_units
        return self.som_.node_frame(node_ids)

    def calibration_frame(self) -> pd.DataFrame:
        return self.calibration_.copy()

    def summary(self) -> dict[str, Any]:
        selected = self.calibration_.loc[self.calibration_["is_selected"]].iloc[0]
        return {
            "clustering_method": CLUSTERING_METHOD,
            "status": self.status_,
            "reason": self.reason_,
            "n_samples": int(self.n_samples_),
            "n_input_features": int(self.n_input_features_),
            "n_active_features": int(len(self.active_feature_names_)),
            "active_features": list(self.active_feature_names_),
            "dropped_constant_features": list(self.dropped_constant_features_),
            "map_rows": int(self.map_rows_),
            "map_cols": int(self.map_cols_),
            "map_units": int(self.som_.n_units),
            "occupied_map_units": int(np.sum(self.som_.occupancy_ > 0)),
            "som_quantization_error": float(self.som_.quantization_error_),
            "som_topographic_error": float(self.som_.topographic_error_),
            "selected_k": int(self.selected_k_),
            "elbow_k": int(self.elbow_k_),
            "elbow_strength": float(self.elbow_strength_),
            "silhouette": None if pd.isna(selected["silhouette"]) else float(selected["silhouette"]),
            "restart_stability_ari": float(selected["restart_stability_ari"]),
            "feasible_restart_fraction": float(selected["feasible_restart_fraction"]),
            "size_constraints_pass": bool(selected["size_constraints_pass"]),
            "codebook_inertia": float(selected["codebook_inertia"]),
            "sample_wcss": float(selected["sample_wcss"]),
            "runtime_seconds": float(self.runtime_seconds_),
            "configuration": asdict(self.config),
            "warnings": [],
        }


__all__ = [
    "ASSIGNMENT_METHOD",
    "BatchSOM",
    "CLUSTERING_METHOD",
    "SOMKMeans",
    "SOMKMeansConfig",
    "VALID_STATUSES",
]
