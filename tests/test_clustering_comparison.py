import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from hotel_booking.clustering.comparison import comparison_rows, ranking_key, search_method
from hotel_booking.clustering.methods import METHODS, make_mixed_preprocessor
from hotel_booking.preprocessing import make_preprocessor
from test_clustering import example_bookings


class ClusteringComparisonTests(unittest.TestCase):
    def test_mixed_preprocessing_preserves_numeric_transforms_and_native_categories(self):
        records = example_bookings()
        mixed = make_mixed_preprocessor().fit_transform(records)
        reference = sparse.csr_matrix(make_preprocessor("clustering").fit_transform(records))
        categorical = METHODS["kprototypes"].fit_options["categorical"]
        numeric_count = categorical[0]
        np.testing.assert_allclose(mixed[:, :numeric_count].astype(float), reference[:, :numeric_count].toarray())
        self.assertEqual(mixed[0, categorical].tolist(), ["BB", "Direct", "Transient", "A"])

    def test_ineligible_trials_do_not_enter_ranking(self):
        scores = {"coverage_adjusted_silhouette": 0.99, "davies_bouldin_assigned_rows": 0.01, "clusters": 2}
        self.assertIsNone(ranking_key({"fit_scores": scores, "converged": False}))
        self.assertIsNone(ranking_key({"fit_scores": {**scores, "coverage_adjusted_silhouette": None}}))
        self.assertIsNone(ranking_key({"status": "initialization_failed"}))

    def test_best_tuned_trial_stays_visible_when_baseline_wins(self):
        method = METHODS["kmeans"]

        def trial(name, method, params, matrix, reference, indices):
            adjusted = 0.5 if params["n_init"] == 10 else 0.25 - 0.01 * abs(params["n_clusters"] - 4)
            scores = {"coverage_adjusted_silhouette": adjusted, "davies_bouldin_assigned_rows": 1.0,
                      "clusters": params["n_clusters"]}
            return {"parameters": params, "status": "fitted", "fit_scores": scores, "model_fit_seconds": 1}, object()

        with patch("hotel_booking.clustering.comparison.fit_trial", side_effect=trial):
            result, _, _ = search_method("kmeans", method, None, None, None)
        baseline, tuned = comparison_rows({"kmeans": result})
        self.assertTrue(baseline["selected"])
        self.assertFalse(tuned["selected"])
        self.assertEqual(tuned["clusters"], 4)
