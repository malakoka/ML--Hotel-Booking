"""Fit, inspect, and apply the locked full-H2 booking segmentation."""
import argparse
from hashlib import sha256 as hash_bytes
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from .clustering import SEED, plt, profile_clusters, sample_indices
from .clustering_benchmark import SILHOUETTE_ROWS, THREAD_LIMIT, evaluate_labels, write_report
from .clustering_methods import KMEANS_BASELINE
from .clustering_stability_metrics import booking_rule_overlaps, stability_summary
from .data import sha256
from .preprocessing import RAW_INPUTS, BookingFeatures, make_preprocessor

DEFAULT_OUTPUT = Path("artifacts/clustering/final")
MODEL_FILE = "segmentation.joblib"
H2_ROWS = 79_330


def make_segmentation(include_babies=False):
    """Give Babies a constant value so it contributes zero distance."""
    steps = []
    if not include_babies:
        steps.append(("omit_babies", FunctionTransformer(pd.DataFrame.assign, kw_args={"Babies": 0})))
    steps.extend([("preprocessing", make_preprocessor("clustering", scaled=True)),
                  ("model", KMeans(**KMEANS_BASELINE))])
    return Pipeline(steps)


def read_booking_inputs(path, *, need_babies=False):
    records = pd.read_csv(path, usecols=lambda name: name in RAW_INPUTS or name == "source_row_id",
                          dtype="string", keep_default_na=False, encoding="utf-8-sig")
    required = set(RAW_INPUTS)
    if not need_babies:
        required.remove("Babies")
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Missing booking input columns: {', '.join(sorted(missing))}.")
    if records.empty:
        raise ValueError("The booking CSV has no records.")
    return records


def load_selection(source, source_hash, metadata):
    """Carry forward the locked settings and record Step 5 scores separately."""
    evidence_bytes = source.read_bytes()
    evidence = json.loads(evidence_bytes)
    expected_hash = metadata["source_sha256"]
    if source_hash != expected_hash or evidence["input_sha256"]["data/raw/H2.csv"] != expected_hash:
        raise ValueError("The H2 fingerprint does not match the shared split and the stability report.")
    if (evidence["screened_candidate"] != "kmeans"
            or evidence["shortlist"]["kmeans"] != ["kmeans", "original_removed"]
            or evidence["reference_parameters"]["kmeans"] != KMEANS_BASELINE):
        raise ValueError("The stability report does not select the locked three-cluster K-Means settings.")

    agreement_bytes = source.with_name("agreement.csv").read_bytes()
    agreement = pd.read_csv(BytesIO(agreement_bytes), dtype={"replicate": str})
    summary, ranking = stability_summary(agreement)
    if ranking.iloc[0].candidate != evidence["screened_candidate"]:
        raise ValueError("The stability agreement table disagrees with the selected candidate.")
    chosen = agreement.loc[agreement.candidate.eq("kmeans") & agreement.challenge.eq("arrival_period")]
    return {"report_sha256": hash_bytes(evidence_bytes).hexdigest(),
            "agreement_sha256": hash_bytes(agreement_bytes).hexdigest(),
            "validation_bookings": len(evidence["probe_source_row_ids"]),
            "validation_silhouette": evidence["reference_scores"]["kmeans"]["silhouette_sample"],
            "stability_summary": summary.to_dict(orient="records"),
            "selected_arrival_ari": dict(zip(chosen.replicate, chosen.ari))}


def plot_segments(coordinates, labels, profiles, indices, explained, path):
    """Show the selected assignments and group sizes in booking units."""
    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained",
                             gridspec_kw={"width_ratios": [1.5, 1]})
    try:
        for cluster in profiles.cluster:
            rows = indices[labels[indices] == cluster]
            axes[0].scatter(coordinates[rows, 0], coordinates[rows, 1], s=8, alpha=0.35,
                            linewidths=0, color=colors(int(cluster)), label=f"Cluster {cluster}", rasterized=True)
        axes[0].set(title=f"PCA view · {len(indices):,} sampled bookings",
                    xlabel=f"PC1 ({explained[0]:.1%} of variance)", ylabel=f"PC2 ({explained[1]:.1%} of variance)")
        axes[0].legend(frameon=False, markerscale=2)
        bars = axes[1].barh(profiles.cluster.map(lambda cluster: f"Cluster {cluster}"), profiles.bookings,
                            color=[colors(int(cluster)) for cluster in profiles.cluster])
        axes[1].bar_label(bars, [f"{n:,}  ({p:.1%})" for n, p in zip(profiles.bookings, profiles.fraction)],
                          padding=4, fontsize=9)
        axes[1].invert_yaxis()
        axes[1].set(title="Selected group sizes · full H2", xlabel="Bookings", xlim=(0, profiles.bookings.max() * 1.36))
        fig.savefig(path, dpi=170)
    finally:
        plt.close(fig)


def fit_segmentations(records):
    """Fit both locked models and score their labels in the same geometries."""
    pipelines, fit_seconds, labels = {}, {}, {}
    for name, include_babies in (("historical_baseline", True), ("selected", False)):
        print(f"Fit {name.replace('_', ' ')} on {len(records):,} H2 bookings", flush=True)
        started = perf_counter()
        pipeline = make_segmentation(include_babies).fit(records)
        fit_seconds[name] = perf_counter() - started
        pipelines[name] = pipeline
        labels[name] = pipeline.predict(records)

    active = sparse.csr_matrix(pipelines["selected"][:-1].transform(records))
    original = sparse.csr_matrix(pipelines["historical_baseline"][:-1].transform(records))
    indices = sample_indices(len(records), SILHOUETTE_ROWS, SEED)
    comparisons = []
    for name, assigned in labels.items():
        scores = evaluate_labels(active, assigned, indices)
        comparisons.append({"configuration": name, "clusters": scores["clusters"],
                            "silhouette_without_babies": scores["silhouette_sample"],
                            "davies_bouldin_without_babies": scores["davies_bouldin_assigned_rows"],
                            "silhouette_with_babies": evaluate_labels(original, assigned, indices)["silhouette_sample"],
                            "largest_cluster_fraction": max(scores["cluster_sizes"].values()) / len(records),
                            "fit_seconds": fit_seconds[name]})
    return pipelines["selected"], active, labels, comparisons, indices


def fit_full_h2(root, output, stability_report):
    raw = root / "data/raw/H2.csv"
    metadata = json.loads((root / "artifacts/split/metadata.json").read_text(encoding="utf-8"))
    source_hash = sha256(raw)
    validation_evidence = load_selection(stability_report, source_hash, metadata)
    records = read_booking_inputs(raw, need_babies=True)
    if len(records) != H2_ROWS:
        raise ValueError(f"Expected {H2_ROWS:,} City Hotel bookings, found {len(records):,}.")

    with threadpool_limits(limits=THREAD_LIMIT):
        model, active, labels, comparisons, indices = fit_segmentations(records)
        pca = PCA(n_components=2, svd_solver="full")
        coordinates = pca.fit_transform(active.toarray())

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="building-", dir=output) as building:
        pending = Path(building)
        joblib.dump(model, pending / MODEL_FILE)
        joblib.dump(pca, pending / "pca.joblib")
        with threadpool_limits(limits=THREAD_LIMIT):
            np.testing.assert_array_equal(joblib.load(pending / MODEL_FILE).predict(records), labels["selected"])
        np.testing.assert_allclose(joblib.load(pending / "pca.joblib").transform(active[:20].toarray()),
                                   coordinates[:20], atol=1e-12)

        profiles, categories = [], []
        for name, assigned in labels.items():
            profile, category = profile_clusters(records, assigned)
            profiles.append(profile.assign(configuration=name))
            categories.append(category.assign(configuration=name))
        selected = profiles[1]
        pd.DataFrame({"source_row_id": np.arange(len(records)), **labels}).to_csv(pending / "assignments.csv", index=False)
        pd.DataFrame(comparisons).to_csv(pending / "comparison.csv", index=False)
        pd.concat(profiles, ignore_index=True).to_csv(pending / "cluster_profiles.csv", index=False)
        pd.concat(categories, ignore_index=True).to_csv(pending / "cluster_categories.csv", index=False)
        engineered = BookingFeatures(task="clustering").transform(records)
        pd.DataFrame(booking_rule_overlaps(engineered, labels["selected"])).to_csv(pending / "rule_overlap.csv", index=False)
        plot_segments(coordinates, labels["selected"], selected, sample_indices(len(records), 10_000, SEED),
                      pca.explained_variance_ratio_, pending / "segmentation_pca.png")
        report = {"scope": "Descriptive clustering of all H2 bookings", "source_sha256": source_hash,
                  "bookings": len(records), "parameters": KMEANS_BASELINE,
                  "selected_babies_squared_distance_weight": 0, "comparison": comparisons,
                  "silhouette_source_row_ids": indices.tolist(),
                  "baseline_vs_selected_ari": float(adjusted_rand_score(labels["historical_baseline"], labels["selected"])),
                  "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
                  "selected_groups": selected[["cluster", "bookings", "fraction", "lead_time_median_days",
                                               "total_nights_median", "adults_mean", "children_mean"]].to_dict(orient="records"),
                  "development_validation": validation_evidence, "verified_reload_rows": len(records),
                  "versions": {"python": platform.python_version(),
                               **{name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "joblib")}},
                  "thread_limit": THREAD_LIMIT}
        write_report(report, pending)
        run_dir = output / f"run-{uuid4().hex[:12]}"
        pending.rename(run_dir)
    return run_dir


def predict_bookings(run_dir, input_path, output_path):
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Choose an output path different from the booking input CSV.")
    records = read_booking_inputs(input_path)
    model = joblib.load(run_dir / MODEL_FILE)
    with threadpool_limits(limits=THREAD_LIMIT):
        clusters = model.predict(records)
    identifiers = records["source_row_id"] if "source_row_id" in records else np.arange(len(records))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as directory:
        temporary = Path(directory) / output_path.name
        pd.DataFrame({"source_row_id": identifiers, "cluster": clusters}).to_csv(temporary, index=False)
        temporary.replace(output_path)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="Fit and package the historical and selected full-H2 solutions")
    fit.add_argument("--stability-report", type=Path, required=True)
    fit.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    show = commands.add_parser("show", help="Read the saved final comparison and selected profiles")
    show.add_argument("--run", type=Path, required=True)
    predict = commands.add_parser("predict", help="Assign bookings with the saved selected model")
    predict.add_argument("--run", type=Path, required=True)
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    try:
        if args.command == "fit":
            directory = fit_full_h2(root, root / args.output, root / args.stability_report)
            print(f"Final clustering run: {directory}", flush=True)
        elif args.command == "show":
            report = json.loads((args.run / "report.json").read_text(encoding="utf-8"))
            keys = ("scope", "bookings", "parameters", "comparison", "selected_groups", "development_validation")
            print(json.dumps({key: report[key] for key in keys}, indent=2))
        else:
            count = predict_bookings(args.run, args.input, args.output)
            print(f"Assigned {count:,} bookings to clusters: {args.output}", flush=True)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
