import unittest

import numpy as np
from scipy import sparse

from hotel_booking.clustering.geometry import BLOCK_DISTANCE_LIMIT, FeatureWeights
from hotel_booking.clustering.sensitivity import match_baby_rule, parameters_for_variant, partition_agreement


class ClusteringSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.names = ("Adults", "Babies", "LeadTime", "Meal_BB", "Meal_HB")
        self.rows = sparse.csr_matrix([[-2., 0., -1., 1., 0.],
                                       [2., 0., 0., 0., 1.],
                                       [4., 12., 1., 1., 0.]])
        self.weights = FeatureWeights.fit(self.rows, self.names)

    def test_babies_ablations_leave_other_coordinates_fixed(self):
        for balanced in (False, True):
            full = self.weights.transform(self.rows, balanced=balanced).toarray()
            reduced = self.weights.transform(self.rows, balanced=balanced, baby_weight=0.25).toarray()
            removed = self.weights.transform(self.rows, balanced=balanced, baby_weight=0).toarray()
            np.testing.assert_array_equal(reduced[:, [0, 2, 3, 4]], full[:, [0, 2, 3, 4]])
            np.testing.assert_array_equal(removed[:, [0, 2, 3, 4]], full[:, [0, 2, 3, 4]])
            np.testing.assert_allclose(reduced[:, 1] ** 2, full[:, 1] ** 2 * 0.25)
            np.testing.assert_array_equal(removed[:, 1], 0)

    def test_balance_caps_training_block_distance_and_preserves_native_categories(self):
        balanced = self.weights.transform(self.rows, balanced=True).toarray()
        self.assertAlmostEqual(2 * balanced[:, :2].var(axis=0).sum(), BLOCK_DISTANCE_LIMIT)
        mixed = np.empty((3, 4), dtype=object)
        mixed[:, :3] = self.rows.toarray()[:, :3]
        mixed[:, 3] = ["BB", "HB", "BB"]
        transformed = self.weights.transform(mixed, balanced=True, mixed_names=self.names[:3] + ("Meal",))
        np.testing.assert_allclose(transformed[:, :3].astype(float), balanced[:, :3])
        np.testing.assert_array_equal(transformed[:, 3], mixed[:, 3])

    def test_rule_overlap_counts_noise_as_a_missed_booking(self):
        result = match_baby_rule(np.array([7, 7, 7, 2, -1]), np.array([True, True, False, False, True]))
        self.assertEqual(result["cluster"], 7)
        self.assertEqual(result["jaccard"], 0.5)
        self.assertAlmostEqual(result["recall"], 2 / 3)
        self.assertIsNone(match_baby_rule(np.array([0, 1]), np.array([False, False])))

    def test_agreement_tracks_joint_coverage_and_ignores_label_names(self):
        result = partition_agreement(np.array([0, 0, 1, -1]), np.array([6, 6, 5, 5]))
        self.assertEqual(result["joint_assignment_fraction"], 0.75)
        self.assertEqual(result["ari_on_jointly_assigned"], 1.0)
        self.assertLess(result["ari_including_noise"], 1.0)

    def test_dbscan_radius_tracks_units_without_changing_min_samples(self):
        parameters = {"eps": 1.5, "min_samples": 2}
        points = np.array([[0.0], [2.0], [4.0]])
        changed = parameters_for_variant("dbscan", parameters, points, self.weights, True, 1.0, False)
        self.assertEqual(changed, {"eps": 3.0, "min_samples": 2})
        self.assertEqual(parameters["eps"], 1.5)
