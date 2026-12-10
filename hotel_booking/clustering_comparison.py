"""Compare baseline and tuned clustering methods on the fixed H2 training sample."""
import argparse
from importlib.metadata import version
from pathlib import Path
import platform
from tempfile import mkdtemp
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import dendrogram
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from .clustering import SEED, plt, sample_indices
from .clustering_benchmark import (COMMON_FIT_ROWS, COMMON_FIT_SEED, SILHOUETTE_ROWS, THREAD_LIMIT,
                                    evaluate_labels, load_benchmark_records, unseen_validation, write_report)
from .clustering_methods import METHODS, make_mixed_preprocessor
from .preprocessing import make_preprocessor

DEFAULT_OUTPUT = Path("tmp/clustering-comparison")


def ranking_key(trial):
    """Prefer coverage-adjusted silhouette, then Davies–Bouldin and fewer groups."""
    scores = trial.get("fit_scores")
    if scores is None or scores["coverage_adjusted_silhouette"] is None or trial.get("converged") is False:
        return None
    return (-scores["coverage_adjusted_silhouette"], scores["davies_bouldin_assigned_rows"], scores["clusters"])


def fit_trial(name, method, parameters, matrix, reference, indices):
    estimator = method.estimator(**parameters)
    trial = {"parameters": parameters}
    started = perf_counter()
    with warnings.catch_warnings(record=True) as fit_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        try:
            labels = estimator.fit_predict(matrix, **method.fit_options)
        except ValueError as error:
            if name != "kprototypes" or "could not initialize" not in str(error):
                raise
            return {**trial, "status": "initialization_failed", "error": str(error),
                    "model_fit_seconds": perf_counter() - started}, None
    trial.update(status="fitted", model_fit_seconds=perf_counter() - started,
                 warnings=[str(warning.message) for warning in fit_warnings],
                 fit_scores=evaluate_labels(reference, labels, indices))
    if hasattr(estimator, "n_iter_"):
        trial["iterations"] = int(estimator.n_iter_)
    if name == "kmeans":
        trial["inertia"] = float(estimator.inertia_)
    elif name == "gmm":
        trial.update(bic=float(estimator.bic(matrix)), converged=bool(estimator.converged_))
    elif name == "kprototypes":
        trial.update(cost=float(estimator.cost_), effective_gamma=float(estimator.gamma))
    return trial, estimator


def search_method(name, method, matrix, reference, indices):
    baseline, baseline_estimator = fit_trial(name, method, method.baseline, matrix, reference, indices)
    baseline_key = ranking_key(baseline)
    tuned_key = tuned_index = tuned_estimator = None
    trials = [baseline]
    for parameters in method.tuning_parameters(matrix):
        trial, estimator = fit_trial(name, method, parameters, matrix, reference, indices)
        trials.append(trial)
        key = ranking_key(trial)
        if key is not None and (tuned_key is None or key < tuned_key):
            tuned_key, tuned_index = key, len(trials) - 1
            tuned_estimator = estimator
    selected_index = tuned_index
    if baseline_key is not None and (tuned_key is None or baseline_key <= tuned_key):
        selected_index = 0
    return {"trials": trials, "baseline_index": 0, "tuned_index": tuned_index,
            "selected_index": selected_index}, baseline_estimator, tuned_estimator


def validation_scores(name, method, estimator, records, reference, preprocessor, views):
    if estimator is None or not hasattr(estimator, "predict"):
        return None
    if method.matrix == "mixed":
        matrix = preprocessor.transform(records)
    else:
        matrix = reference if method.matrix == "sparse" else reference.toarray()
    labels = estimator.predict(matrix, **method.fit_options)
    confidence = estimator.predict_proba(matrix).max(axis=1) if name == "gmm" else None
    results = {}
    for view, rows in views.items():
        indices = sample_indices(len(rows), SILHOUETTE_ROWS, SEED + 1)
        scores = evaluate_labels(reference[rows], labels[rows], indices)
        if confidence is not None and len(rows):
            scores.update(mean_max_posterior=float(confidence[rows].mean()),
                          fraction_max_posterior_below_0_8=float((confidence[rows] < 0.8).mean()))
        results[view] = scores
    return results


def plot_dendrogram(estimator, output):
    """Draw the upper merges of the fitted common-sample hierarchy."""
    leaf_count = estimator.n_leaves_
    sizes = np.zeros(len(estimator.children_), dtype=int)
    for i, (left, right) in enumerate(estimator.children_):
        sizes[i] = ((1 if left < leaf_count else sizes[left - leaf_count])
                    + (1 if right < leaf_count else sizes[right - leaf_count]))
    linkage = np.column_stack((estimator.children_, estimator.distances_, sizes)).astype(float)
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    try:
        dendrogram(linkage, truncate_mode="lastp", p=25, ax=ax, leaf_font_size=8)
        ax.set(title=f"Agglomerative clustering ({estimator.linkage} linkage, {leaf_count:,} bookings)",
               xlabel="Booking or subtree size in parentheses", ylabel="Merge distance")
        fig.savefig(output / "agglomerative_dendrogram.png", dpi=150)
    finally:
        plt.close(fig)


def comparison_rows(results):
    for name, result in results.items():
        for label, index in (("baseline", result["baseline_index"]), ("tuned", result["tuned_index"])):
            row = {"method": name, "configuration": label, "trial_index": index,
                   "selected": index is not None and index == result["selected_index"]}
            if index is None:
                yield {**row, "status": "no_eligible_trial"}
                continue
            trial = result["trials"][index]
            scores = trial.get("fit_scores", {})
            validation = trial.get("validation_scores") or {}
            sizes = scores.get("cluster_sizes", {})
            yield {**row, "status": trial["status"], "clusters": scores.get("clusters"),
                   "coverage": scores.get("coverage"), "silhouette": scores.get("silhouette_sample"),
                   "coverage_adjusted_silhouette": scores.get("coverage_adjusted_silhouette"),
                   "davies_bouldin": scores.get("davies_bouldin_assigned_rows"),
                   "largest_cluster_fraction": max(sizes.values()) / scores["rows"] if sizes else None,
                   "fit_seconds": trial["model_fit_seconds"],
                   "validation_silhouette": validation.get("validation", {}).get("silhouette_sample"),
                   "unseen_validation_silhouette": validation.get("validation_unseen", {}).get("silhouette_sample")}


def run(root, output, method_names=tuple(METHODS)):
    partitions, fingerprints = load_benchmark_records(Path(root).resolve())
    train, validation = partitions["train"], partitions["validation"]
    fit_records = train.iloc[sample_indices(len(train), COMMON_FIT_ROWS, COMMON_FIT_SEED)]
    fit_indices = sample_indices(len(fit_records), SILHOUETTE_ROWS, SEED)
    validation_views = {
        "validation": np.arange(len(validation)),
        "validation_unseen": unseen_validation(train, validation).index.to_numpy(),
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    hierarchy = None
    with threadpool_limits(limits=THREAD_LIMIT):
        started = perf_counter()
        reference_preprocessor = make_preprocessor("clustering", scaled=True)
        reference = sparse.csr_matrix(reference_preprocessor.fit_transform(fit_records))
        preprocessing_seconds = {"reference": perf_counter() - started}
        matrices = {"sparse": reference, "dense": reference.toarray()}
        mixed_preprocessor = None
        if "kprototypes" in method_names:
            started = perf_counter()
            mixed_preprocessor = make_mixed_preprocessor()
            matrices["mixed"] = mixed_preprocessor.fit_transform(fit_records)
            preprocessing_seconds["mixed"] = perf_counter() - started
        validation_reference = sparse.csr_matrix(reference_preprocessor.transform(validation))

        for name in method_names:
            print(f"Benchmark {name} on {len(fit_records):,} bookings", flush=True)
            method = METHODS[name]
            matrix = matrices[method.matrix]
            result, baseline, tuned = search_method(name, method, matrix, reference, fit_indices)
            for index, estimator in ((0, baseline), (result["tuned_index"], tuned)):
                if index is not None:
                    result["trials"][index]["validation_scores"] = validation_scores(
                        name, method, estimator, validation, validation_reference, mixed_preprocessor, validation_views)
            result["fit_representation"] = "native_mixed" if method.matrix == "mixed" else "reference_one_hot"
            result["fit_options"] = method.fit_options
            results[name] = result
            print(f"Completed {len(result['trials'])} {name} trials. Selected index {result['selected_index']}", flush=True)
            if name == "agglomerative":
                hierarchy = baseline if result["selected_index"] == 0 else tuned

    run_dir = Path(mkdtemp(prefix="run-", dir=output))
    if hierarchy is not None:
        plot_dendrogram(hierarchy, run_dir)
    pd.DataFrame(comparison_rows(results)).to_csv(run_dir / "comparison.csv", index=False)
    libraries = ["numpy", "pandas", "scipy", "scikit-learn"] + (["kmodes"] if mixed_preprocessor is not None else [])
    report = {
        "protocol_version": 1,
        "input_sha256": fingerprints,
        "versions": {"python": platform.python_version(), **{library: version(library) for library in libraries}},
        "thread_limit": THREAD_LIMIT,
        "preprocessing_fit_seconds": preprocessing_seconds,
        "reference_features": reference_preprocessor.named_steps["columns"].get_feature_names_out().tolist(),
        "mixed_features": (mixed_preprocessor.named_steps["columns"].get_feature_names_out().tolist()
                           if mixed_preprocessor is not None else None),
        "sampling": {"common_fit_seed": COMMON_FIT_SEED, "fit_silhouette_seed": SEED,
                     "validation_silhouette_seed": SEED + 1, "silhouette_sample_limit": SILHOUETTE_ROWS},
        "common_fit_source_row_ids": fit_records.source_row_id.tolist(),
        "fit_silhouette_source_row_ids": fit_records.source_row_id.iloc[fit_indices].tolist(),
        "validation_silhouette_source_row_ids": {
            name: validation.source_row_id.iloc[rows[sample_indices(len(rows), SILHOUETTE_ROWS, SEED + 1)]].tolist()
            for name, rows in validation_views.items()
        },
        "methods": results,
    }
    return write_report(report, run_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Directory for benchmark runs")
    parser.add_argument("--methods", nargs="+", choices=tuple(METHODS), default=tuple(METHODS))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        path = run(root, root / args.output, tuple(dict.fromkeys(args.methods)))
    except FileNotFoundError as error:
        if error.filename and (root / "data") in Path(error.filename).parents:
            parser.exit(1, f"Missing input {error.filename}. Restore H2.csv and run prepare.py first.\n")
        raise
    except PermissionError as error:
        parser.exit(1, f"{error}\n")
    print(f"Comparison report: {path}", flush=True)


if __name__ == "__main__":
    main()
