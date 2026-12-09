import json
import shutil
import tempfile
import unittest
from pathlib import Path

from hotel_booking.classification_predict import (
    ClassificationPredictor,
    ROOT,
)


class ClassificationPredictTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Load the actual trained pipeline once.
        cls.predictor = ClassificationPredictor()

    def setUp(self):

        self.booking = {
            "LeadTime": 45,
            "ArrivalDateYear": 2017,
            "ArrivalDateMonth": "July",
            "ArrivalDateDayOfMonth": 20,
            "StaysInWeekendNights": 1,
            "StaysInWeekNights": 2,
            "Adults": 2,
            "Children": 0,
            "Babies": 0,
            "IsRepeatedGuest": 0,
            "PreviousCancellations": 0,
            "PreviousBookingsNotCanceled": 0,
            "Company": "NoCompany",
            "Meal": "BB",
            "MarketSegment": "Online TA",
            "DistributionChannel": "TA/TO",
            "ReservedRoomType": "A",
            "Agent": "9",
            "CustomerType": "Transient",
        }

    def test_valid_prediction(self):

        result = self.predictor.predict(self.booking)

        probability = result["cancellation_probability"]

        self.assertGreaterEqual(probability, 0)
        self.assertLessEqual(probability, 1)

        self.assertEqual(result["threshold"], 0.5)

        self.assertEqual(
            result["predicted_class"],
            int(probability > result["threshold"]),
        )

        self.assertEqual(
            result["predicted_label"],
            "Canceled" if result["predicted_class"] else "Not canceled",
        )

    def test_prediction_consistency(self):

        first = self.predictor.predict(self.booking)
        second = self.predictor.predict(self.booking)

        self.assertEqual(
            first["predicted_class"],
            second["predicted_class"],
        )

        self.assertAlmostEqual(
            first["cancellation_probability"],
            second["cancellation_probability"],
            places=12,
        )

    def test_missing_field(self):

        del self.booking["LeadTime"]

        with self.assertRaises(ValueError):
            self.predictor.predict(self.booking)

    def test_extra_field(self):

        self.booking["IsCanceled"] = 1

        with self.assertRaises(ValueError):
            self.predictor.predict(self.booking)

    def test_invalid_values(self):

        invalid_values = [
            ("LeadTime", -1),
            ("Adults", 1.5),
            ("IsRepeatedGuest", 2),
            ("ArrivalDateDayOfMonth", 32),
            ("Children", [0, 1]),
        ]

        for field, value in invalid_values:

            with self.subTest(field=field, value=value):

                booking = self.booking.copy()
                booking[field] = value

                with self.assertRaises(ValueError):
                    self.predictor.predict(booking)

    def test_missing_children(self):

        self.booking["Children"] = None

        result = self.predictor.predict(self.booking)

        self.assertIn(result["predicted_class"], [0, 1])

    def test_unseen_category(self):

        self.booking["Agent"] = "UnseenTestAgent"

        result = self.predictor.predict(self.booking)

        self.assertIn(result["predicted_class"], [0, 1])

    # Prepare isolated files for integrity tests.
    def prepare_temporary_files(self, root):

        for relative_path in (
            "outputs/classification/final_configuration.json",
            "artifacts/classification/metadata.json",
        ):

            destination = root / relative_path

            destination.parent.mkdir(parents=True, exist_ok=True)

            shutil.copyfile(
                ROOT / relative_path,
                destination,
            )

    def test_modified_artifact(self):

        with tempfile.TemporaryDirectory() as directory:

            root = Path(directory)

            self.prepare_temporary_files(root)

            model_path = root / "artifacts/classification/final_pipeline.joblib"

            model_path.write_bytes(b"invalid model contents")

            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                ClassificationPredictor(root=root)

    def test_modified_configuration(self):

        with tempfile.TemporaryDirectory() as directory:

            root = Path(directory)

            self.prepare_temporary_files(root)

            config_path = root / "outputs/classification/final_configuration.json"

            config = json.loads(config_path.read_text(encoding="utf-8"))

            config["selected_configuration"]["threshold"] = 0.4

            config_path.write_text(
                json.dumps(config),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "configuration has changed"):
                ClassificationPredictor(root=root)


if __name__ == "__main__":
    unittest.main()
