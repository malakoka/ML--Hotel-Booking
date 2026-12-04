"""Estimator configurations for the common-sample clustering comparison."""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, HDBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

from .clustering import BASELINE_K, SEED
from .preprocessing import (CLUSTER_BINARY, CLUSTER_CATEGORICAL, CLUSTER_CYCLIC,
                            CLUSTER_LOG, CLUSTER_NUMERIC, BookingFeatures, numeric_pipeline)

MIXED_NUMERIC_COUNT = len(CLUSTER_NUMERIC + CLUSTER_LOG + CLUSTER_BINARY + CLUSTER_CYCLIC)


def make_mixed_preprocessor():
    """Reuse the numeric transforms and pass imputed category values to K-Prototypes."""
    columns = ColumnTransformer([
        ("plain", numeric_pipeline(scale=True), CLUSTER_NUMERIC),
        ("log", numeric_pipeline(scale=True, log=True), CLUSTER_LOG),
        ("binary", SimpleImputer(strategy="most_frequent", keep_empty_features=True), CLUSTER_BINARY),
        ("cyclic", "passthrough", CLUSTER_CYCLIC),
        ("categorical", SimpleImputer(strategy="constant", fill_value="Unknown"), CLUSTER_CATEGORICAL),
    ], verbose_feature_names_out=False)
    return Pipeline([("features", BookingFeatures(task="clustering")), ("columns", columns)])


def kprototypes(**parameters):
    # Keep the additional dependency optional when comparing only sklearn methods.
    from kmodes.kprototypes import KPrototypes

    return KPrototypes(**parameters)


def neighbor_distances(matrix, min_samples):
    neighbors = NearestNeighbors(n_neighbors=min_samples).fit(matrix)
    distances, _ = neighbors.kneighbors(matrix)  # The explicit query includes the point itself.
    return distances[:, -1]


def dbscan_grid(matrix):
    """Derive positive eps candidates from the training k-neighbor distances."""
    for min_samples in (5, 10, 20):
        distances = neighbor_distances(matrix, min_samples)
        radii = np.unique(np.quantile(distances, (0.50, 0.65, 0.80, 0.90, 0.95)))
        for eps in radii[radii > 0]:
            yield {"eps": float(eps), "min_samples": min_samples}


def prototype_grid(matrix):
    # kmodes' automatic gamma is half the mean standard deviation of numeric columns.
    numeric = matrix[:, :MIXED_NUMERIC_COUNT].astype(float)
    auto_gamma = float(0.5 * numeric.std(axis=0).mean())
    return ParameterGrid({"n_clusters": [2, 3, 4, 6, 8], "n_init": [2],
                          "gamma": [auto_gamma * scale for scale in (0.5, 1.0, 2.0)]})


@dataclass(frozen=True)
class Method:
    estimator: Callable
    baseline: dict
    grid: dict | Callable
    matrix: str = "dense"
    fit_options: dict = field(default_factory=dict)

    def tuning_parameters(self, matrix):
        changes = self.grid(matrix) if callable(self.grid) else ParameterGrid(self.grid)
        seen = {tuple(sorted(self.baseline.items()))}
        for change in changes:
            parameters = self.baseline | change
            key = tuple(sorted(parameters.items()))
            if key not in seen:
                seen.add(key)
                yield parameters


KMEANS_BASELINE = dict(n_clusters=BASELINE_K, init="k-means++", n_init=10, max_iter=300,
                       tol=1e-4, algorithm="lloyd", random_state=SEED)

METHODS = {
    "kmeans": Method(KMeans, KMEANS_BASELINE,
                     {"n_clusters": list(range(2, 13)), "n_init": [50]}, matrix="sparse"),
    "agglomerative": Method(AgglomerativeClustering,
                            {"n_clusters": 3, "linkage": "ward", "metric": "euclidean",
                             "compute_full_tree": True, "compute_distances": True},
                            {"n_clusters": [2, 3, 4, 6, 8], "linkage": ["ward", "average", "complete"]}),
    "dbscan": Method(DBSCAN, {"eps": 0.5, "min_samples": 5, "metric": "euclidean", "n_jobs": 1}, dbscan_grid),
    "gmm": Method(GaussianMixture,
                  {"n_components": 3, "covariance_type": "diag", "reg_covar": 0.001, "n_init": 1,
                   "max_iter": 200, "random_state": SEED},
                  {"n_components": [2, 3, 4, 6, 8], "covariance_type": ["diag", "tied", "full"],
                   "reg_covar": [0.001, 0.01], "n_init": [2]}),
    "kprototypes": Method(kprototypes,
                          {"n_clusters": 3, "gamma": None, "n_init": 1, "init": "Cao", "max_iter": 60,
                           "n_jobs": 1, "random_state": SEED},
                          prototype_grid, matrix="mixed",
                          fit_options={"categorical": list(range(MIXED_NUMERIC_COUNT,
                                                                 MIXED_NUMERIC_COUNT + len(CLUSTER_CATEGORICAL)))}),
    "hdbscan": Method(HDBSCAN,
                      {"min_cluster_size": 50, "min_samples": 10, "cluster_selection_method": "eom",
                       "metric": "euclidean", "n_jobs": 1, "copy": True},
                      {"min_cluster_size": [25, 50, 100, 200], "min_samples": [5, 10, 20],
                       "cluster_selection_method": ["eom", "leaf"]}),
}
