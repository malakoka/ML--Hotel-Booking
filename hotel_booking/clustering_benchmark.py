"""Run the historical and common-sample K-Means clustering benchmarks."""
import argparse
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import scipy
from scipy import sparse
import sklearn
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from .clustering import BASELINE_K, SEED, internal_metrics, read_partition, sample_indices
from .clustering_audit import validate_split
from .data import sha256
from .preprocessing import RAW_INPUTS, BookingFeatures, make_preprocessor

COMMON_FIT_ROWS = 8_000
COMMON_FIT_SEED = 1729
SILHOUETTE_ROWS = 3_000
THREAD_LIMIT = 4
DEFAULT_OUTPUT = Path("tmp/clustering-benchmark")


def load_benchmark_records(root):
    """Check provenance and reconcile only the development features with H2."""
    split_dir = root / "artifacts/split"
    assignments_path = split_dir / "assignments.csv"
    metadata_path = split_dir / "metadata.json"
    assignments = pd.read_csv(assignments_path, dtype={"group_id": str})
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_split(assignments, metadata, assignments_path)

    source_path = root / "data/raw/H2.csv"
    source_hash = sha256(source_path)
    if source_hash != metadata["source_sha256"]:
        raise ValueError("Raw H2 bytes differ from the recorded source.")
    test_mask = assignments.partition.eq("test")
    test_lines = assignments.loc[test_mask, "source_row_id"] + 1  # Header is line 0.
    raw = pd.read_csv(source_path, usecols=RAW_INPUTS, skiprows=test_lines.tolist(),
                      dtype="string", keep_default_na=False)
    raw.index = assignments.loc[~test_mask, "source_row_id"].sort_values().to_numpy()

    partitions = {}
    for part in ("train", "validation"):
        records = read_partition(root, part, assignments).sort_values("source_row_id", ignore_index=True)
        features = BookingFeatures(task="clustering")
        source_features = features.transform(raw.loc[records.source_row_id]).reset_index(drop=True)
        prepared_features = features.transform(records)
        pd.testing.assert_frame_equal(source_features, prepared_features, check_dtype=False)
        partitions[part] = records

    fingerprints = {"data/raw/H2.csv": source_hash,
                    "artifacts/split/assignments.csv": metadata["assignments_sha256"]}
    for path in (metadata_path, root / "data/processed/train.csv", root / "data/processed/validation.csv"):
        fingerprints[path.relative_to(root).as_posix()] = sha256(path)
    return partitions, fingerprints


def unseen_validation(train, validation):
    """Select validation records with no exact training match before encoding."""
    features = BookingFeatures(task="clustering")
    train_signatures = features.transform(train).drop_duplicates()
    validation_signatures = features.transform(validation)
    # pandas matches nulls when merging, so unknown Children can match unknown Children.
    matches = validation_signatures.merge(train_signatures, how="left", indicator=True,
                                         validate="many_to_one", sort=False)
    return validation.iloc[matches["_merge"].eq("left_only").to_numpy()]


def evaluate_labels(matrix, labels, indices):
    """Score assigned rows and account for noise against the original score sample."""
    labels = np.asarray(labels)
    if labels.shape != (matrix.shape[0],) or not np.issubdtype(labels.dtype, np.integer) or (labels < -1).any():
        raise ValueError("Expected one integer label per row, with -1 reserved for noise.")
    assigned = np.flatnonzero(labels >= 0)
    assigned_sample = indices[labels[indices] >= 0]
    sample_positions = np.searchsorted(assigned, assigned_sample)
    clusters, counts = np.unique(labels[assigned], return_counts=True)

    silhouette = db = None
    if 2 <= len(clusters) < len(assigned):
        metrics = internal_metrics(matrix[assigned], labels[assigned], sample_positions)
        silhouette = metrics["silhouette_sample"]
        db = metrics["davies_bouldin_all_rows"]

    # Charge each unassigned sampled row the minimum possible silhouette.
    sample_coverage = len(assigned_sample) / len(indices) if len(indices) else None
    adjusted = None if silhouette is None else sample_coverage * (silhouette + 1) - 1
    return {
        "rows": len(labels),
        "clusters": len(clusters),
        "cluster_sizes": {str(cluster): int(count) for cluster, count in zip(clusters, counts)},
        "noise_rows": len(labels) - len(assigned),
        "coverage": len(assigned) / len(labels) if len(labels) else None,
        "silhouette_sample_rows": len(indices),
        "silhouette_assigned_rows": len(assigned_sample),
        "silhouette_sample": silhouette,
        "coverage_adjusted_silhouette": adjusted,
        "davies_bouldin_assigned_rows": db,
    }


def fit_kmeans_reference(fit_records, validation_views):
    """Fit the Milestone 1 model settings with fresh preprocessing on the fit rows."""
    preprocessor = make_preprocessor("clustering", scaled=True)
    start = perf_counter()
    matrix = sparse.csr_matrix(preprocessor.fit_transform(fit_records))
    preprocessing_fit_seconds = perf_counter() - start
    if not np.isfinite(matrix.data).all():
        raise ValueError("Clustering preprocessing produced nonfinite values.")

    model = KMeans(n_clusters=BASELINE_K, init="k-means++", n_init=10, max_iter=300,
                   tol=1e-4, algorithm="lloyd", random_state=SEED)
    start = perf_counter()
    model.fit(matrix)
    model_fit_seconds = perf_counter() - start

    training_indices = sample_indices(len(fit_records), SILHOUETTE_ROWS, SEED)
    scores = {"fit": evaluate_labels(matrix, model.labels_, training_indices)}
    for name, (records, indices) in validation_views.items():
        transformed = sparse.csr_matrix(preprocessor.transform(records)) if len(records) else matrix[:0]
        labels = model.predict(transformed) if len(records) else model.labels_[:0]
        scores[name] = evaluate_labels(transformed, labels, indices)

    return {
        "algorithm": "kmeans",
        "configuration": "baseline",
        "parameters": model.get_params(),
        "encoded_features": preprocessor.named_steps["columns"].get_feature_names_out().tolist(),
        "preprocessing_fit_seconds": preprocessing_fit_seconds,
        "model_fit_seconds": model_fit_seconds,
        "inertia": float(model.inertia_),
        "iterations": int(model.n_iter_),
        "fit_silhouette_source_row_ids": fit_records.source_row_id.iloc[training_indices].tolist(),
        "scores": scores,
    }


def write_report(report, output):
    """Publish the finished report even when Windows blocks replacing the previous one."""
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "report.json"
    with TemporaryDirectory(dir=output) as temp_dir:
        pending = Path(temp_dir) / destination.name
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        try:
            pending.replace(destination)
        except PermissionError:
            destination = output / f"report-{uuid4().hex}.json"
            pending.replace(destination)
    return destination


def run(root, output):
    root = Path(root).resolve()
    output = Path(output)
    partitions, fingerprints = load_benchmark_records(root)
    train, validation = partitions["train"], partitions["validation"]
    common_fit = train.iloc[sample_indices(len(train), COMMON_FIT_ROWS, COMMON_FIT_SEED)]
    validation_views = {name: (records, sample_indices(len(records), SILHOUETTE_ROWS, SEED + 1))
                        for name, records in (("validation", validation),
                                              ("validation_unseen", unseen_validation(train, validation)))}

    runs = []
    with threadpool_limits(limits=THREAD_LIMIT):
        for scope, records in (("historical", train), ("common_sample", common_fit)):
            print(f"Fit {scope} K-Means reference on {len(records):,} bookings", flush=True)
            runs.append({"fit_scope": scope, **fit_kmeans_reference(records, validation_views)})

    report = {
        "protocol_version": 1,
        "input_sha256": fingerprints,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "thread_limit": THREAD_LIMIT,
        "sampling": {"common_fit_seed": COMMON_FIT_SEED, "fit_silhouette_seed": SEED,
                     "validation_silhouette_seed": SEED + 1, "silhouette_sample_limit": SILHOUETTE_ROWS},
        "common_fit_source_row_ids": common_fit.source_row_id.tolist(),
        "validation_silhouette_source_row_ids": {
            name: records.source_row_id.iloc[indices].tolist()
            for name, (records, indices) in validation_views.items()
        },
        "validation_rows_matching_training": len(validation) - len(validation_views["validation_unseen"][0]),
        "runs": runs,
    }
    try:
        destination = write_report(report, output)
    except PermissionError as error:
        raise PermissionError(f"Cannot save the benchmark report in {output}. "
                              "Choose a writable directory with --output.") from error
    if destination.name != "report.json":
        print("Could not replace report.json. Saved this run with a unique filename.", flush=True)
    print(f"Benchmark report: {destination}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Directory for report.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / args.output
    try:
        run(root, output)
    except FileNotFoundError as error:
        if error.filename and (root / "data") in Path(error.filename).parents:
            parser.exit(1, f"Missing input {error.filename}. Restore H2.csv and run prepare.py first.\n")
        raise
    except PermissionError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
