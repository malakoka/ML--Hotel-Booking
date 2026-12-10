"""Partition agreement and interpretable booking-rule comparisons."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.cluster import contingency_matrix


def aligned_jaccards(reference, labels):
    """Match labels one-to-one by overlap and retain unmatched reference groups."""
    reference_labels, candidate_labels = np.unique(reference), np.unique(labels)
    counts = contingency_matrix(reference, labels)
    unions = counts.sum(axis=1, keepdims=True) + counts.sum(axis=0, keepdims=True) - counts
    overlaps = counts / unions
    rows, cols = linear_sum_assignment(overlaps, maximize=True)
    mapping = dict(zip(rows, cols))
    return [
        {"reference_cluster": int(cluster),
         "candidate_cluster": int(candidate_labels[mapping[i]]) if i in mapping else None,
         "reference_rows": int(counts[i].sum()),
         "candidate_rows": int(counts[:, mapping[i]].sum()) if i in mapping else 0,
         "jaccard": float(overlaps[i, mapping[i]]) if i in mapping else 0.0}
        for i, cluster in enumerate(reference_labels)
    ]


def booking_rule_overlaps(features, labels):
    """Compare each cluster to predeclared single-variable booking rules."""
    rules = {
        "LeadTime <= 7": features.LeadTime.le(7),
        "LeadTime >= 90": features.LeadTime.ge(90),
        "TotalNights <= 1": features.TotalNights.le(1),
        "TotalNights >= 5": features.TotalNights.ge(5),
        "Adults == 1": features.Adults.eq(1),
        "Children > 0": features.Children.gt(0),
        "Babies > 0": features.Babies.gt(0),
        "MarketSegment == Online TA": features.MarketSegment.eq("Online TA"),
    }
    for cluster in np.unique(labels):
        assigned = labels == cluster
        for rule, values in rules.items():
            mask = values.fillna(False).to_numpy(dtype=bool)
            intersection = int((assigned & mask).sum())
            yield {"cluster": int(cluster), "rule": rule, "cluster_rows": int(assigned.sum()),
                   "rule_rows": int(mask.sum()), "precision": intersection / assigned.sum(),
                   "recall": intersection / mask.sum() if mask.any() else None,
                   "jaccard": intersection / (assigned | mask).sum()}


def stability_summary(comparisons):
    table = comparisons.groupby(["candidate", "challenge"], sort=False).agg(
        median_ari=("ari", "median"), minimum_ari=("ari", "min"),
        median_silhouette=("silhouette", "median"), median_worst_cluster_jaccard=("worst_cluster_jaccard", "median"),
    ).reset_index()
    medians = table.pivot(index="candidate", columns="challenge", values="median_ari")
    medians["robustness"] = medians[["seed", "resample", "arrival_period"]].min(axis=1)
    medians["median_arrival_silhouette"] = table.loc[table.challenge.eq("arrival_period")].set_index(
        "candidate")["median_silhouette"]
    ranked = medians.sort_values(["robustness", "median_arrival_silhouette"], ascending=False, kind="stable")
    return table, ranked.reset_index()
