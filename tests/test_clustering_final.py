from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from hotel_booking.clustering_final import MODEL_FILE, make_segmentation, predict_bookings
from test_clustering import example_bookings


class FinalClusteringTests(unittest.TestCase):
    def test_predictions_do_not_depend_on_babies_or_outcomes(self):
        records = example_bookings()
        with threadpool_limits(limits=2):
            model = make_segmentation().fit(records)
            expected = model.predict(records)
            changed = records.assign(Babies="ignored", IsCanceled=-100, ADR=-100, ReservationStatus="changed")
            np.testing.assert_array_equal(model.predict(changed), expected)
            np.testing.assert_array_equal(model.predict(records.drop(columns="Babies")), expected)
            matrix = sparse.csr_matrix(model[:-1].transform(records))
            columns = model.named_steps["preprocessing"].get_feature_names_out().tolist()
            self.assertEqual(matrix[:, columns.index("Babies")].count_nonzero(), 0)

    def test_saved_pipeline_predicts_from_csv_and_preserves_identifiers(self):
        records = example_bookings().drop(columns="Babies")
        with TemporaryDirectory() as directory, threadpool_limits(limits=2):
            root = Path(directory)
            bookings, predictions = root / "bookings.csv", root / "predictions.csv"
            model = make_segmentation().fit(records)
            joblib.dump(model, root / MODEL_FILE)
            input_rows = records.iloc[[8, 0, 8, 3]].assign(source_row_id=["B08", "B00", "B08", "B03"])
            input_rows.to_csv(bookings, index=False)
            self.assertEqual(predict_bookings(root, bookings, predictions), len(input_rows))
            result = pd.read_csv(predictions)
            self.assertEqual(result.source_row_id.tolist(), input_rows.source_row_id.tolist())
            np.testing.assert_array_equal(result.cluster.to_numpy(), model.predict(input_rows))
            with self.assertRaises(ValueError):
                predict_bookings(root, bookings, bookings)
