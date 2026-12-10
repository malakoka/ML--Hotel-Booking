"""Training-fitted feature weights for the H2 clustering sensitivity study."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from ..preprocessing import (CLUSTER_BINARY, CLUSTER_CATEGORICAL, CLUSTER_CYCLIC,
                            CLUSTER_LOG, CLUSTER_NUMERIC)

BABY_WEIGHTS = {"full": 1.0, "reduced": 0.25, "removed": 0.0}
MAX_STANDARDIZED_VALUE = 3.0
BLOCK_DISTANCE_LIMIT = 2.0
FEATURE_BLOCKS = {
    "timing": CLUSTER_LOG,
    "party": CLUSTER_NUMERIC + ["ChildrenMissing"],
    "seasonality": CLUSTER_CYCLIC,
    "booking_context": CLUSTER_CATEGORICAL + [name for name in CLUSTER_BINARY if name != "ChildrenMissing"],
}


def column_block(name):
    for block, features in FEATURE_BLOCKS.items():
        if name in features or any(name.startswith(f"{feature}_") for feature in CLUSTER_CATEGORICAL
                                   if feature in features):
            return block
    raise ValueError(f"Unknown clustering column {name!r}.")


@dataclass(frozen=True)
class FeatureWeights:
    """Learn block scales once and keep them fixed across Babies ablations."""

    feature_names: tuple[str, ...]
    blocks: dict[str, float]
    squared_distances: dict[str, float]

    @classmethod
    def fit(cls, reference, feature_names):
        feature_names = tuple(feature_names)
        groups = np.array([column_block(name) for name in feature_names])
        clipped = cls.clip(reference, feature_names)
        squared_distances = {block: float(2 * clipped[:, groups == block].var(axis=0).sum())
                             for block in FEATURE_BLOCKS}
        weights = {block: BLOCK_DISTANCE_LIMIT / max(distance, BLOCK_DISTANCE_LIMIT)
                   for block, distance in squared_distances.items()}
        return cls(feature_names, weights, squared_distances)

    @staticmethod
    def clip(matrix, names):
        result = matrix.toarray() if sparse.issparse(matrix) else np.array(matrix, copy=True)
        indices = [i for i, name in enumerate(names) if name in CLUSTER_LOG + CLUSTER_NUMERIC]
        result[:, indices] = np.clip(result[:, indices].astype(float),
                                     -MAX_STANDARDIZED_VALUE, MAX_STANDARDIZED_VALUE)
        return result

    def transform(self, matrix, *, balanced=False, baby_weight=1.0, mixed_names=None):
        """Scale numeric coordinates by square roots of the squared-distance weights."""
        if not balanced and baby_weight == 1.0:
            return matrix
        names = self.feature_names if mixed_names is None else tuple(mixed_names)
        weights = np.array([self.blocks[column_block(name)] if balanced else 1.0 for name in names])
        weights[names.index("Babies")] *= baby_weight
        scales = np.sqrt(weights)
        if mixed_names is not None:
            # Native categories are weighted via gamma and remain unchanged here.
            result = self.clip(matrix, names) if balanced else np.array(matrix, copy=True)
            numeric = [i for i, name in enumerate(names) if name not in CLUSTER_CATEGORICAL]
            result[:, numeric] = result[:, numeric].astype(float) * scales[numeric]
            return result
        if balanced:
            return sparse.csr_matrix(self.clip(matrix, names) * scales)
        return sparse.csr_matrix(matrix.multiply(scales))
