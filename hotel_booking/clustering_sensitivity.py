"""Measure how booking feature weights change the Step 3 clustering solutions."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from .clustering import SEED, plt, profile_clusters, sample_indices
from .clustering_benchmark import (COMMON_FIT_ROWS, COMMON_FIT_SEED, SILHOUETTE_ROWS, THREAD_LIMIT,
                                    evaluate_labels, load_benchmark_records, unseen_validation, write_report)
from .clustering_comparison import fit_trial
from .clustering_geometry import BABY_WEIGHTS, BLOCK_DISTANCE_LIMIT, MAX_STANDARDIZED_VALUE, FeatureWeights
from .clustering_methods import METHODS, make_mixed_preprocessor, neighbor_distances
from .preprocessing import BookingFeatures, make_preprocessor

DEFAULT_OUTPUT = Path("tmp/clustering-sensitivity")
VARIANTS = {f"{name}_{baby}": (balanced, weight)
            for name, balanced in (("original", False), ("balanced", True))
            for baby, weight in BABY_WEIGHTS.items()}


def fixed_settings(comparison):
    """Retain every selected solution and the alternate tuned K-Means comparison."""
    for name in METHODS:
        result = comparison["methods"][name]
        trajectories = {name: result["selected_index"]}
        if name == "kmeans" and result["tuned_index"] != result["selected_index"]:
            trajectories["kmeans_tuned"] = result["tuned_index"]
        for label, index in trajectories.items():
            if index is None:
                raise ValueError(f"The comparison report has no eligible configuration for {label}.")
            trial = result["trials"][index]
            parameters = trial["parameters"].copy()
            if name == "kprototypes":
                parameters["gamma"] = trial["effective_gamma"]
            yield label, name, parameters


def match_baby_rule(labels, babies):
    """Find the cluster with greatest Jaccard overlap with Babies > 0."""
    if not babies.any():
        return None
    best = None
    for cluster in np.unique(labels[labels >= 0]):
        mask = labels == cluster
        overlap = int((mask & babies).sum())
        jaccard = overlap / int((mask | babies).sum())
        if best is None or jaccard > best["jaccard"]:
            best = {"cluster": int(cluster), "jaccard": jaccard,
                    "precision": overlap / int(mask.sum()), "recall": overlap / int(babies.sum()),
                    "cluster_rows": int(mask.sum()), "babies_rows": overlap}
    return best


def partition_agreement(reference_labels, labels):
    jointly_assigned = (reference_labels >= 0) & (labels >= 0)
    return {
        "ari_including_noise": float(adjusted_rand_score(reference_labels, labels)),
        "joint_assignment_fraction": float(jointly_assigned.mean()),
        "ari_on_jointly_assigned": (float(adjusted_rand_score(reference_labels[jointly_assigned], labels[jointly_assigned]))
                                    if jointly_assigned.sum() >= 2 else None),
    }


def parameters_for_variant(name, parameters, matrix, weights, balanced, reference_radius, original):
    parameters = parameters.copy()
    if name == "kprototypes" and balanced:
        parameters["gamma"] *= weights.blocks["booking_context"]
    if name == "dbscan" and not original:
        radius = np.quantile(neighbor_distances(matrix, parameters["min_samples"]), 0.95)
        if radius <= 0 or reference_radius <= 0:
            raise ValueError("DBSCAN radius adjustment requires positive training neighbor distances.")
        parameters["eps"] *= float(radius / reference_radius)
    return parameters


def score_validation(estimator, method, variant_matrix, references, views):
    if not hasattr(estimator, "predict"):
        return None
    labels = estimator.predict(variant_matrix, **method.fit_options)
    scores = {}
    for name, rows in views.items():
        sample = sample_indices(len(rows), SILHOUETTE_ROWS, SEED + 1)
        scores[name] = {geometry: evaluate_labels(reference[rows], labels[rows], sample)
                        for geometry, reference in references.items()}
    return scores


def variant_matrices(weights, reference, mixed, mixed_names, balanced, baby_weight):
    weighted = weights.transform(reference, balanced=balanced, baby_weight=baby_weight)
    return {"sparse": weighted, "dense": weighted.toarray(),
            "mixed": weights.transform(mixed, balanced=balanced, baby_weight=baby_weight, mixed_names=mixed_names)}


def summary_row(label, variant, trial):
    row = {"solution": label, "variant": variant, "status": trial["status"]}
    if "fit_scores" not in trial:
        return row
    original = trial["fit_scores"]
    without_babies = trial["fit_without_babies"]
    matches = trial["baby_rule_match"] or {}
    validation = (trial["validation_scores"] or {}).get("validation_unseen", {})
    return {**row, "clusters": original["clusters"], "coverage": original["coverage"],
            "largest_cluster_fraction": max(original["cluster_sizes"].values(), default=0) / original["rows"],
            "adjusted_silhouette_original": original["coverage_adjusted_silhouette"],
            "adjusted_silhouette_without_babies": without_babies["coverage_adjusted_silhouette"],
            "unseen_validation_silhouette_without_babies": validation.get("without_babies", {}).get("silhouette_sample"),
            "baby_rule_jaccard": matches.get("jaccard"),
            "ari_vs_original": trial["agreement_vs_original"]["ari_including_noise"]}


def plot_summary(summary, path):
    measures = [
        ("adjusted_silhouette_without_babies", "Adjusted silhouette without Babies", "RdYlBu", -1, 1),
        ("largest_cluster_fraction", "Largest cluster share", "YlOrRd", 0, 1),
        ("baby_rule_jaccard", "Overlap with Babies > 0 (Jaccard)", "Blues", 0, 1),
    ]
    solution_names = {"agglomerative": "Agglomerative", "dbscan": "DBSCAN", "gmm": "Gaussian mixture",
                      "hdbscan": "HDBSCAN", "kmeans": "K-Means (selected)", "kmeans_tuned": "K-Means (tuned)",
                      "kprototypes": "K-Prototypes"}
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), layout="constrained")
    try:
        for ax, (metric, title, cmap, lower, upper) in zip(axes, measures):
            grid = summary.pivot(index="solution", columns="variant", values=metric).reindex(columns=VARIANTS)
            array = grid.to_numpy(dtype=float)
            heatmap = ax.imshow(array, aspect="auto", cmap=cmap, vmin=lower, vmax=upper)
            value_format = ".1%" if metric == "largest_cluster_fraction" else ".3f"
            for (y, x), value in np.ndenumerate(array):
                label = format(value, value_format) if np.isfinite(value) else "—"
                color = heatmap.cmap(heatmap.norm(value))
                luminance = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
                ax.text(x, y, label, ha="center", va="center", color="white" if luminance < 0.45 else "black")
            ax.set(title=title, yticks=range(len(grid)), yticklabels=grid.index.map(solution_names))
            ax.set_xticks(range(len(grid.columns)), [name.replace("_", " ") for name in grid.columns], rotation=15)
            fig.colorbar(heatmap, ax=ax, shrink=0.85)
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)


def run(root, output, comparison_path):
    comparison_bytes = comparison_path.read_bytes()
    comparison = json.loads(comparison_bytes)
    partitions, fingerprints = load_benchmark_records(root)
    train, validation = partitions["train"], partitions["validation"]
    records = train.iloc[sample_indices(len(train), COMMON_FIT_ROWS, COMMON_FIT_SEED)]
    sample = sample_indices(len(records), SILHOUETTE_ROWS, SEED)
    fit_ids = records.source_row_id.tolist()
    score_ids = records.source_row_id.iloc[sample].tolist()
    if (comparison["input_sha256"] != fingerprints or comparison["common_fit_source_row_ids"] != fit_ids
            or comparison["fit_silhouette_source_row_ids"] != score_ids):
        raise ValueError("The comparison report does not match the input fingerprints and benchmark sample.")
    if set(METHODS) - comparison["methods"].keys():
        raise ValueError("Step 4 requires a comparison report with all six methods.")
    validation_views = {"validation": np.arange(len(validation)),
                        "validation_unseen": unseen_validation(train, validation).index.to_numpy()}
    validation_ids = {
        name: validation.source_row_id.iloc[rows[sample_indices(len(rows), SILHOUETTE_ROWS, SEED + 1)]].tolist()
        for name, rows in validation_views.items()
    }
    if comparison["validation_silhouette_source_row_ids"] != validation_ids:
        raise ValueError("The comparison report does not match the benchmark validation samples.")
    babies = BookingFeatures(task="clustering").transform(records).Babies.gt(0).to_numpy()
    trial_results, profiles = {}, []
    with threadpool_limits(limits=THREAD_LIMIT):
        preprocessor = make_preprocessor("clustering", scaled=True)
        reference = sparse.csr_matrix(preprocessor.fit_transform(records))
        validation_reference = sparse.csr_matrix(preprocessor.transform(validation))
        weights = FeatureWeights.fit(reference, preprocessor.get_feature_names_out())
        without_babies = weights.transform(reference, baby_weight=0)
        validation_references = {"original": validation_reference,
                                 "without_babies": weights.transform(validation_reference, baby_weight=0)}
        mixed_preprocessor = make_mixed_preprocessor()
        mixed = mixed_preprocessor.fit_transform(records)
        mixed_validation = mixed_preprocessor.transform(validation)
        mixed_names = mixed_preprocessor.get_feature_names_out()
        dbscan = comparison["methods"]["dbscan"]
        dbscan_min_samples = dbscan["trials"][dbscan["selected_index"]]["parameters"]["min_samples"]
        reference_radius = float(np.quantile(neighbor_distances(reference.toarray(), dbscan_min_samples), 0.95))

        original_labels = {}
        for variant, (balanced, baby_weight) in VARIANTS.items():
            print(f"Compare fixed clustering settings on {variant}", flush=True)
            matrices = variant_matrices(weights, reference, mixed, mixed_names, balanced, baby_weight)
            validation_matrices = variant_matrices(weights, validation_reference, mixed_validation,
                                                   mixed_names, balanced, baby_weight)
            for label, name, settings in fixed_settings(comparison):
                method = METHODS[name]
                matrix = matrices[method.matrix]
                parameters = parameters_for_variant(name, settings, matrix, weights, balanced,
                                                    reference_radius, variant == "original_full")
                trial, estimator = fit_trial(name, method, parameters, matrix, reference, sample)
                trial_results.setdefault(label, {})[variant] = trial
                if estimator is None:
                    continue
                labels = estimator.labels_ if hasattr(estimator, "labels_") else estimator.predict(matrix)
                if variant == "original_full":
                    original_labels[label] = labels.copy()
                trial["agreement_vs_original"] = (partition_agreement(original_labels[label], labels)
                                                  if label in original_labels else {"ari_including_noise": None})
                trial["fit_without_babies"] = evaluate_labels(without_babies, labels, sample)
                trial["baby_rule_match"] = match_baby_rule(labels, babies)
                trial["validation_scores"] = score_validation(estimator, method, validation_matrices[method.matrix],
                                                              validation_references, validation_views)
                profile, _ = profile_clusters(records, labels)
                profiles.append(profile.assign(solution=label, variant=variant))

    output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=output))
    summary = pd.DataFrame(summary_row(label, variant, trial) for label, trials in trial_results.items()
                           for variant, trial in trials.items())
    summary.to_csv(run_dir / "sensitivity.csv", index=False)
    pd.concat(profiles, ignore_index=True).to_csv(run_dir / "cluster_profiles.csv", index=False)
    plot_summary(summary, run_dir / "sensitivity.png")
    report = {
        "protocol_version": 1, "comparison_report_sha256": sha256(comparison_bytes).hexdigest(), "input_sha256": fingerprints,
        "common_fit_source_row_ids": fit_ids, "fit_silhouette_source_row_ids": score_ids,
        "validation_silhouette_source_row_ids": validation_ids,
        "versions": {"python": platform.python_version(),
                     **{library: version(library) for library in ("numpy", "pandas", "scipy", "scikit-learn", "kmodes")}},
        "babies_positive_rows": int(babies.sum()), "thread_limit": THREAD_LIMIT,
        "balance": {"maximum_absolute_standardized_value": MAX_STANDARDIZED_VALUE,
                    "block_distance_limit": BLOCK_DISTANCE_LIMIT, "squared_distance_weights": weights.blocks,
                    "training_squared_distances_after_clipping": weights.squared_distances},
        "variants": {name: {"balanced": balanced, "babies_squared_distance_weight": weight}
                     for name, (balanced, weight) in VARIANTS.items()},
        "trials": trial_results,
    }
    return write_report(report, run_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-report", type=Path, required=True, help="Report from the six-method comparison")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Directory for sensitivity runs")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        path = run(root, root / args.output, root / args.comparison_report)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Sensitivity report: {path}", flush=True)


if __name__ == "__main__":
    main()
