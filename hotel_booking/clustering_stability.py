"""Test shortlisted clustering settings across seeds, samples, and arrival periods."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from .clustering import SEED, plt, profile_clusters, sample_indices
from .clustering_benchmark import (COMMON_FIT_ROWS, COMMON_FIT_SEED, SILHOUETTE_ROWS, THREAD_LIMIT,
                                    evaluate_labels, load_benchmark_records, write_report)
from .clustering_geometry import FeatureWeights
from .clustering_methods import METHODS, make_mixed_preprocessor
from .clustering_stability_metrics import aligned_jaccards, booking_rule_overlaps, stability_summary
from .data import arrival_dates
from .preprocessing import BookingFeatures, make_preprocessor

DEFAULT_OUTPUT = Path("tmp/clustering-stability")
SEEDS = (7, 21, 84, 123)
RESAMPLE_SEEDS = (101, 102, 103, 104, 105)
ARRIVAL_WINDOWS = (("2016 H1", "2016-01-01", "2016-07-01"),
                   ("2016 H2", "2016-07-01", "2017-01-01"),
                   ("2017 Jan–Aug", "2017-01-01", "2017-09-01"))
SHORTLIST = {"kmeans": ("kmeans", "original_removed"),
             "kprototypes": ("kprototypes", "original_removed"),
             "balanced_kprototypes": ("kprototypes", "balanced_removed")}


def fit_predict_candidates(train, probe, study, seed):
    """Refit preprocessing for this training sample, then predict the same probe rows."""
    encoder = make_preprocessor("clustering", scaled=True)
    reference = sparse.csr_matrix(encoder.fit_transform(train))
    weights = FeatureWeights.fit(reference, encoder.get_feature_names_out())
    evaluation = weights.transform(sparse.csr_matrix(encoder.transform(probe)), baby_weight=0)
    mixed = make_mixed_preprocessor()
    mixed_train = mixed.fit_transform(train)
    mixed_probe = mixed.transform(probe)
    mixed_names = mixed.get_feature_names_out()
    predictions, parameters_used = {}, {}
    for candidate, (method_name, variant) in SHORTLIST.items():
        variants = study["trials"][method_name]
        parameters = {**variants[variant]["parameters"], "random_state": seed}
        method = METHODS[method_name]
        if method_name == "kmeans":
            fit = weights.transform(reference, baby_weight=0)
            scoring = evaluation
        else:
            balanced = variant.startswith("balanced")
            fit = weights.transform(mixed_train, balanced=balanced, baby_weight=0, mixed_names=mixed_names)
            scoring = weights.transform(mixed_probe, balanced=balanced, baby_weight=0, mixed_names=mixed_names)
            if balanced:
                parameters["gamma"] = variants["original_removed"]["parameters"]["gamma"] * weights.blocks["booking_context"]
        model = method.estimator(**parameters)
        model.fit(fit, **method.fit_options)
        predictions[candidate] = model.predict(scoring, **method.fit_options)
        parameters_used[candidate] = parameters
    return predictions, evaluation, parameters_used


def unseen_probe(train, validation):
    """Identify exact overlap using active features, with Babies excluded."""
    transformer = BookingFeatures(task="clustering")
    signature = transformer.transform(train).drop(columns="Babies")
    features = transformer.transform(validation).drop(columns="Babies")
    matches = features.merge(signature.drop_duplicates(), how="left", indicator=True, validate="many_to_one")
    return validation.iloc[matches["_merge"].eq("left_only").to_numpy()]


def grouped_samples(records):
    features = BookingFeatures(task="clustering").transform(records).drop(columns="Babies")
    groups = pd.util.hash_pandas_object(features, index=False)
    for seed in RESAMPLE_SEEDS:
        (indices, _), = GroupShuffleSplit(n_splits=1, train_size=0.8, random_state=seed).split(records, groups=groups)
        yield seed, records.iloc[indices]


def challenges(train, common, probe):
    full_probe = np.arange(len(probe))
    for seed in SEEDS:
        yield "seed", str(seed), seed, common, full_probe
    for seed, records in grouped_samples(common):
        yield "resample", str(seed), SEED, records, full_probe
    train_dates, probe_dates = arrival_dates(train), arrival_dates(probe)
    for label, start, end in ARRIVAL_WINDOWS:
        earlier = train.loc[train_dates.lt(start)]
        indices = sample_indices(len(earlier), COMMON_FIT_ROWS, COMMON_FIT_SEED)
        rows = np.flatnonzero(probe_dates.ge(start) & probe_dates.lt(end))
        if len(indices) < 4 or len(rows) < 3:
            raise ValueError(f"Insufficient training or validation records for {label}.")
        yield "arrival_period", label, SEED, earlier.iloc[indices], rows


def plot_stability(comparisons, path):
    labels = {"kmeans": "K-Means", "kprototypes": "K-Prototypes", "balanced_kprototypes": "Balanced K-Prototypes"}
    colors = {"seed": "#1d6383", "resample": "#91753e", "arrival_period": "#a5405a"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained", sharey=True)
    try:
        for ax, (challenge, color) in zip(axes, colors.items()):
            for i, (candidate, label) in enumerate(labels.items()):
                values = comparisons.loc[comparisons.challenge.eq(challenge) & comparisons.candidate.eq(candidate), "ari"]
                positions = i + np.linspace(-0.12, 0.12, len(values))
                ax.scatter(positions, values, color=color, alpha=0.7, s=25)
                ax.plot([i - 0.22, i + 0.22], [values.median()] * 2, color="black", linewidth=1.6)
            ax.set(title=challenge.replace("_", " ").capitalize(), ylim=(-0.1, 1.04))
            ax.set_xticks(range(len(labels)), labels.values(), rotation=23)
            ax.grid(axis="y", alpha=0.2)
        axes[0].set_ylabel("Adjusted Rand index vs. common-sample fit")
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)


def run(root, output, sensitivity_report):
    source = sensitivity_report.read_bytes()
    study = json.loads(source)
    partitions, fingerprints = load_benchmark_records(root)
    train, validation = partitions["train"], partitions["validation"]
    common = train.iloc[sample_indices(len(train), COMMON_FIT_ROWS, COMMON_FIT_SEED)]
    if study["input_sha256"] != fingerprints or study["common_fit_source_row_ids"] != common.source_row_id.tolist():
        raise ValueError("The sensitivity report does not match the benchmark input fingerprints and fit sample.")
    for name, variant in SHORTLIST.values():
        if study["trials"][name][variant]["status"] != "fitted":
            raise ValueError(f"The sensitivity report has no fitted {name} solution for {variant}.")
    probe = unseen_probe(train, validation)
    all_comparisons, all_matches, profiles, rule_results, schedule = [], [], [], [], []
    with threadpool_limits(limits=THREAD_LIMIT):
        print(f"Fit references and assign {len(probe):,} validation bookings", flush=True)
        reference_labels, evaluation, parameters = fit_predict_candidates(common, probe, study, SEED)
        base_indices = sample_indices(len(probe), SILHOUETTE_ROWS, SEED + 1)
        reference = {name: evaluate_labels(evaluation, labels, base_indices) for name, labels in reference_labels.items()}
        probe_features = BookingFeatures(task="clustering").transform(probe)
        for name, labels in reference_labels.items():
            profile, _ = profile_clusters(probe, labels)
            profiles.append(profile.assign(candidate=name, challenge="reference", replicate="common", reference_cluster=profile.cluster))
            rule_results.extend({"candidate": name, **item} for item in booking_rule_overlaps(probe_features, labels))

        for challenge, label, seed, records, rows in challenges(train, common, probe):
            print(f"{challenge} {label}: fit {len(records):,} bookings and score {len(rows):,}", flush=True)
            view = probe.iloc[rows]
            predictions, geometry, effective = fit_predict_candidates(records, view, study, seed)
            # Compare temporal predictions in an encoding fitted only on earlier training records.
            if challenge != "arrival_period":
                geometry = evaluation[rows]
            score_indices = sample_indices(len(view), SILHOUETTE_ROWS, SEED + 1)
            schedule.append({"challenge": challenge, "replicate": label, "seed": seed,
                             "fit_source_row_ids": records.source_row_id.tolist(),
                             "silhouette_source_row_ids": view.source_row_id.iloc[score_indices].tolist(),
                             "parameters": effective})
            for name, labels in predictions.items():
                anchor = reference_labels[name][rows]
                matches = aligned_jaccards(anchor, labels)
                for match in matches:
                    all_matches.append({"candidate": name, "challenge": challenge, "replicate": label, **match})
                metrics = evaluate_labels(geometry, labels, score_indices)
                all_comparisons.append({"candidate": name, "challenge": challenge, "replicate": label,
                                        "fit_rows": len(records), "evaluation_rows": len(view),
                                        "ari": float(adjusted_rand_score(anchor, labels)),
                                        "worst_cluster_jaccard": min(item["jaccard"] for item in matches),
                                        "silhouette": metrics["silhouette_sample"],
                                        "largest_cluster_fraction": max(metrics["cluster_sizes"].values()) / len(view)})
                if challenge == "arrival_period":
                    profile, _ = profile_clusters(view, labels)
                    alignment = {item["candidate_cluster"]: item["reference_cluster"] for item in matches}
                    profiles.append(profile.assign(candidate=name, challenge=challenge, replicate=label,
                                                   reference_cluster=profile.cluster.map(alignment)))

    comparisons = pd.DataFrame(all_comparisons)
    summary, ranked = stability_summary(comparisons)
    output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=output))
    for name, table in {"agreement": comparisons, "cluster_agreement": pd.DataFrame(all_matches),
                        "summary": summary, "ranking": ranked, "rule_overlap": pd.DataFrame(rule_results),
                        "cluster_profiles": pd.concat(profiles, ignore_index=True)}.items():
        table.to_csv(run_dir / f"{name}.csv", index=False)
    plot_stability(comparisons, run_dir / "stability.png")
    return write_report({"protocol_version": 1, "sensitivity_report_sha256": sha256(source).hexdigest(),
                         "input_sha256": fingerprints, "thread_limit": THREAD_LIMIT,
                         "versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "kmodes")},
                         "reference_fit_source_row_ids": common.source_row_id.tolist(),
                         "probe_source_row_ids": probe.source_row_id.tolist(),
                         "reference_silhouette_source_row_ids": probe.source_row_id.iloc[base_indices].tolist(),
                         "arrival_windows": ARRIVAL_WINDOWS, "shortlist": SHORTLIST, "reference_parameters": parameters,
                         "reference_scores": reference, "schedule": schedule, "screened_candidate": ranked.iloc[0].candidate}, run_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity-report", type=Path, required=True, help="Report from the feature-sensitivity study")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Directory for stability runs")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        path = run(root, root / args.output, root / args.sensitivity_report)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Stability report: {path}", flush=True)


if __name__ == "__main__":
    main()
