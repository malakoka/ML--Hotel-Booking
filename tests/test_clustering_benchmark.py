import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from hotel_booking.clustering import internal_metrics
from hotel_booking.clustering.benchmark import evaluate_labels, unseen_validation, write_report
from test_clustering import example_bookings


class ClusteringBenchmarkTests(unittest.TestCase):
    def test_locked_report_keeps_previous_file_and_saves_completed_run(self):
        replace = Path.replace
        with TemporaryDirectory() as temp_dir:
            output = Path(temp_dir)
            previous = write_report({"runs": ["previous"]}, output)

            def replace_unless_locked(source, destination):
                if destination == previous:
                    raise PermissionError("Previous report is locked")
                return replace(source, destination)

            report = {"runs": ["completed"]}
            with patch.object(Path, "replace", replace_unless_locked):
                saved = write_report(report, output)

            self.assertNotEqual(saved, previous)
            self.assertEqual(json.loads(saved.read_text(encoding="utf-8")), report)
            self.assertEqual(json.loads(previous.read_text(encoding="utf-8")), {"runs": ["previous"]})
            self.assertCountEqual(output.iterdir(), [previous, saved])

    def test_noise_is_excluded_from_metrics_and_charged_against_sample_coverage(self):
        matrix = sparse.csr_matrix([[0.0], [1.0], [100.0], [10.0], [11.0], [-100.0]])
        labels = np.array([0, 0, -1, 1, 1, -1])
        result = evaluate_labels(matrix, labels, np.array([0, 1, 2, 3, 4]))
        kept = labels >= 0
        expected = internal_metrics(matrix[kept], labels[kept], np.arange(4))
        self.assertEqual(result["cluster_sizes"], {"0": 2, "1": 2})
        self.assertEqual(result["noise_rows"], 2)
        self.assertEqual(result["coverage"], 4 / 6)
        self.assertEqual(result["silhouette_assigned_rows"], 4)
        self.assertAlmostEqual(result["silhouette_sample"], expected["silhouette_sample"])
        self.assertAlmostEqual(result["davies_bouldin_assigned_rows"], expected["davies_bouldin_all_rows"])
        self.assertAlmostEqual(result["coverage_adjusted_silhouette"],
                               (4 / 5) * (1 + expected["silhouette_sample"]) - 1)

    def test_one_cluster_and_all_noise_have_undefined_scores(self):
        matrix = sparse.csr_matrix([[0.0], [1.0], [2.0]])
        for labels, coverage in [([-1, -1, -1], 0), ([0, 0, -1], 2 / 3)]:
            with self.subTest(labels=labels):
                result = evaluate_labels(matrix, labels, np.arange(3))
                self.assertEqual(result["coverage"], coverage)
                self.assertIsNone(result["coverage_adjusted_silhouette"])
                self.assertIsNone(result["davies_bouldin_assigned_rows"])

    def test_validation_matches_on_selected_features_and_handles_missing_counts(self):
        train = example_bookings().iloc[:2].copy()
        train["Children"] = float("nan")
        validation = train.iloc[[0, 0, 1]].copy()
        validation["source_row_id"] = [1000, 1001, 1002]
        validation["ADR"] = -999
        validation["IsCanceled"] = 1
        validation.iloc[1, validation.columns.get_loc("LeadTime")] += 1
        self.assertEqual(unseen_validation(train, validation).source_row_id.tolist(), [1001])
