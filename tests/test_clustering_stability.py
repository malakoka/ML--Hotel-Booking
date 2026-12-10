import unittest

import numpy as np
import pandas as pd

from hotel_booking.clustering.stability import grouped_samples, unseen_probe
from hotel_booking.clustering.stability_metrics import aligned_jaccards, booking_rule_overlaps, stability_summary
from hotel_booking.preprocessing import BookingFeatures
from test_clustering import example_bookings


class ClusteringStabilityTests(unittest.TestCase):
    def test_label_alignment_tracks_unmatched_clusters_and_ignores_label_ids(self):
        reference = np.array([0, 0, 1, 1, 2, 2])
        labels = np.array([7, 7, 5, 5, 5, 5])
        matches = aligned_jaccards(reference, labels)
        self.assertEqual(matches[0]["jaccard"], 1.0)
        self.assertEqual(sorted(match["jaccard"] for match in matches), [0.0, 0.5, 1.0])
        self.assertEqual(sum(match["candidate_cluster"] is None for match in matches), 1)

    def test_probe_and_resamples_group_by_active_features(self):
        train = example_bookings()
        validation = train.iloc[:2].copy()
        validation["Babies"] = 2
        validation.iloc[1, validation.columns.get_loc("LeadTime")] += 10_000
        self.assertEqual(unseen_probe(train, validation).index.tolist(), [1])

        twins = train.assign(Babies=1)
        duplicated = pd.concat([train, twins], ignore_index=True)
        for seed, sample in grouped_samples(duplicated):
            with self.subTest(seed=seed):
                self.assertTrue(sample.source_row_id.value_counts().eq(2).all())
                self.assertLess(len(sample), len(duplicated))

    def test_bookings_rules_report_precision_recall_and_overlap(self):
        records = example_bookings().iloc[:4].copy()
        records["LeadTime"] = [0, 7, 4, 50]
        features = BookingFeatures(task="clustering").transform(records)
        first = next(row for row in booking_rule_overlaps(features, np.array([0, 0, 1, 1]))
                     if row["cluster"] == 0 and row["rule"] == "LeadTime <= 7")
        self.assertEqual(first["precision"], 1.0)
        self.assertAlmostEqual(first["recall"], 2 / 3)
        self.assertAlmostEqual(first["jaccard"], 2 / 3)

    def test_selection_uses_weakest_challenge_median(self):
        rows = [{"candidate": name, "challenge": challenge, "ari": ari,
                 "silhouette": 0.2, "worst_cluster_jaccard": 0.5}
                for name, scores in (("uneven", (1, 1, 0.4)), ("consistent", (0.8, 0.75, 0.65)))
                for challenge, ari in zip(("seed", "resample", "arrival_period"), scores)]
        _, ranking = stability_summary(pd.DataFrame(rows))
        self.assertEqual(ranking.candidate.tolist(), ["consistent", "uneven"])
        self.assertAlmostEqual(ranking.robustness.iloc[0], 0.65)
