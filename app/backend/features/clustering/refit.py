"""Refit the locked three-cluster K-Means for the app: python -m app.backend.features.clustering.refit

Used when the packaged final run is unreadable. Same pipeline and settings as
hotel_booking.clustering_final, and the result is checked against the committed profiles.
"""

import json
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from hotel_booking.clustering.benchmark import THREAD_LIMIT
from hotel_booking.clustering.final import H2_ROWS, make_segmentation, read_booking_inputs

from ...core.paths import ROOT

OUT = ROOT / "artifacts/clustering/app"
REFERENCE = ROOT / "outputs/clustering/final/cluster_profiles.csv"
SAMPLE = 8000


def main() -> None:
    started = perf_counter()
    records = read_booking_inputs(ROOT / "data/raw/H2.csv", need_babies=True)
    if len(records) != H2_ROWS:
        sys.exit(f"Expected {H2_ROWS:,} bookings, found {len(records):,}.")

    with threadpool_limits(limits=THREAD_LIMIT):
        model = make_segmentation().fit(records)
        labels = model.predict(records)
        features = model[:-1].transform(records)
        features = features.toarray() if hasattr(features, "toarray") else np.asarray(features)
        pca = PCA(n_components=2, svd_solver="full")
        coordinates = pca.fit_transform(features)

    sizes = {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
    reference = pd.read_csv(REFERENCE).query("configuration == 'selected'")
    expected = {int(r.cluster): int(r.bookings) for r in reference.itertuples()}
    matches = all(abs(sizes.get(k, -1) - v) <= 5 for k, v in expected.items())

    rng = np.random.default_rng(42)
    pick = rng.choice(len(records), size=SAMPLE, replace=False)
    scatter = {
        "explained": pca.explained_variance_ratio_.tolist(),
        "points": [[round(float(coordinates[i, 0]), 3), round(float(coordinates[i, 1]), 3), int(labels[i])] for i in pick],
    }

    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUT / "segmentation.joblib")
    joblib.dump(pca, OUT / "pca.joblib")
    (OUT / "scatter.json").write_text(json.dumps(scatter), encoding="utf-8")
    (OUT / "meta.json").write_text(
        json.dumps({"sizes": sizes, "expected_sizes": expected, "matches_reference": matches,
                    "fit_seconds": round(perf_counter() - started, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"Segmentation refit: {sizes}; matches committed profiles: {matches}")


if __name__ == "__main__":
    main()
