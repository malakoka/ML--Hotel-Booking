"""Regression tests use synthetic bookings; no H2 or final test data required."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from hotel_booking.preprocessing import BookingFeatures, CATEGORICAL, RAW_INPUTS
from hotel_booking.regression import (MODEL_DIR, evaluate, features, fingerprint,
                                      load_model, load_partition, main, target, train)
from hotel_booking.regression.comparison import digest, run_paths, write_json
from hotel_booking.regression.linear_regression import build_pipeline
from hotel_booking.regression.model_restore import restore_model
from hotel_booking.regression.regression_core import RegressionPredictor, booking_inputs, predict_bookings


def bookings(count=60):
    rows = []
    for i in range(count):
        rows.append(dict(source_row_id=i, LeadTime=i + 1, ArrivalDateYear=2016,
            ArrivalDateMonth="July", ArrivalDateDayOfMonth=i % 28 + 1,
            StaysInWeekendNights=i % 3, StaysInWeekNights=i % 5 + 1,
            Adults=2, Children="NA" if i % 7 == 0 else i % 2, Babies=0,
            IsRepeatedGuest=i % 2, PreviousCancellations=0, PreviousBookingsNotCanceled=0,
            Company="NULL", Meal="BB" if i % 2 else "HB", MarketSegment="Online TA",
            DistributionChannel="TA/TO", ReservedRoomType="A" if i % 2 else "D",
            Agent="NULL" if i % 3 == 0 else "9", CustomerType="Transient",
            ADR=60 + i * 0.8 + (i % 2) * 15, IsCanceled=0, ReservationStatus="Check-Out"))
    return pd.DataFrame(rows)


def fixture(root):
    data = bookings()
    split = root / "artifacts/split"
    split.mkdir(parents=True)
    processed = root / "data/processed"
    processed.mkdir(parents=True)
    groups = pd.util.hash_pandas_object(BookingFeatures().transform(data), index=False).astype(str)
    assignments = pd.DataFrame({"source_row_id": data.source_row_id, "group_id": groups,
                               "partition": ["train"] * 40 + ["validation"] * 20})
    assignments.to_csv(split / "assignments.csv", index=False)
    (split / "metadata.json").write_text(json.dumps({
        "pandas_version": pd.__version__,
        "assignments_sha256": fingerprint(split / "assignments.csv")}), encoding="utf-8")
    data.iloc[:40].to_csv(processed / "train.csv", index=False)
    data.iloc[40:].to_csv(processed / "validation.csv", index=False)


class RegressionTests(unittest.TestCase):
    def test_categories_and_outcome_independence(self):
        data = bookings(10)
        expected = features(data)
        data["ADR"], data["IsCanceled"], data["ReservationStatus"] = -1, 99, "Changed"
        pd.testing.assert_frame_equal(expected, features(data))
        pd.testing.assert_frame_equal(expected, features(data[RAW_INPUTS]))
        self.assertEqual(expected.Agent.iloc[0], "NoAgent")
        self.assertTrue(np.isnan(expected.Children.iloc[0]))
        self.assertTrue(all(expected[c].map(lambda v: isinstance(v, str)).all() for c in CATEGORICAL))

    def test_unknown_categories_and_bad_targets(self):
        data = bookings(5)
        data["Meal"] = None
        self.assertTrue(features(data).Meal.eq("Unknown").all())
        data["ADR"] = np.inf
        with self.assertRaises(ValueError):
            target(data)

    def test_missing_partitions_do_not_create_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "shared split"):
                train(Path(tmp))
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_train_reload_evaluate_and_predict_without_test_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            report = train(root, iterations=20, depth=3, threads=1)
            self.assertTrue(np.isfinite(list(report["validation_metrics"].values())).all())
            self.assertFalse((root / "data/holdout").exists())
            model, _ = load_model(root)
            sample = bookings(4)[RAW_INPUTS]
            sample["Agent"] = "NEW_AGENCY"
            sample.to_csv(root / "input.csv", index=False)
            main(["--root", str(root), "predict", "--input", str(root / "input.csv"),
                  "--output", str(root / "predictions.csv")])
            observed = pd.read_csv(root / "predictions.csv").predicted_ADR
            np.testing.assert_allclose(observed, model.predict(features(sample)))
            self.assertEqual(evaluate(root)["metrics"], report["validation_metrics"])
            self.assertEqual(len(model.get_cat_feature_indices()), len(CATEGORICAL))

    def test_changed_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            path = root / "data/processed/validation.csv"
            changed = pd.read_csv(path)
            changed.loc[0, "LeadTime"] = 9999
            changed.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "booking inputs differ"):
                load_partition(root, "validation")

    def test_cross_partition_groups_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            path = root / "artifacts/split/assignments.csv"
            assignment = pd.read_csv(path, dtype={"group_id": str})
            assignment.loc[40, "group_id"] = assignment.loc[0, "group_id"]
            assignment.to_csv(path, index=False)
            metadata_path = path.with_name("metadata.json")
            metadata = json.loads(metadata_path.read_text())
            metadata["assignments_sha256"] = fingerprint(path)
            metadata_path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "groups crossing"):
                load_partition(root, "train")


class RegressionCoreTests(unittest.TestCase):
    def test_booking_inputs_use_shared_order_and_reject_missing_fields(self):
        records = bookings(4)
        ordered = booking_inputs(records[records.columns[::-1]])
        self.assertEqual(list(ordered.columns), RAW_INPUTS)
        with self.assertRaisesRegex(ValueError, "Missing booking columns: LeadTime"):
            booking_inputs(records.drop(columns="LeadTime"))
        with self.assertRaisesRegex(ValueError, "Provide at least one booking"):
            booking_inputs(records.iloc[:0])

    def test_saved_predictor_accepts_app_inputs_and_loads_once(self):
        records = bookings(12)
        pipeline = build_pipeline().fit(booking_inputs(records), target(records))
        batch = records.iloc[[2, 0]].copy()
        expected = pipeline.predict(booking_inputs(batch))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, artifacts = run_paths(root, "study")
            output.mkdir(parents=True)
            artifacts.mkdir(parents=True)
            path = artifacts / "linear_regression__baseline.joblib"
            joblib.dump(pipeline, path)
            row = {"id": "linear_regression__baseline", "file": path.name, "sha256": digest(path)}
            write_json(output / "selection.json", {"selected": row["id"], "models": [row]})

            with patch("hotel_booking.regression.comparison.joblib.load", wraps=joblib.load) as load:
                predictor = RegressionPredictor(root)
                self.assertEqual(predictor.model_id, row["id"])
                result = predictor.predict(batch)
                self.assertEqual(list(result.index), list(batch.index))
                self.assertEqual(list(result["source_row_id"]), [2, 0])
                np.testing.assert_allclose(result["predicted_ADR"], expected)

                form = batch.iloc[0].to_dict()
                form["ADR"] = 99999
                self.assertAlmostEqual(predictor.predict(form)["predicted_ADR"].iat[0], expected[0])
                with self.assertRaises(ValueError):
                    predictor.predict(dict(form, Adults=-1))
                self.assertEqual(load.call_count, 1)

            csv_path = root / "bookings.csv"
            batch.to_csv(csv_path, index=False)
            prediction = predict_bookings(csv_path, root, model=row["id"])
            np.testing.assert_allclose(prediction["predicted_ADR"], expected)


    def test_frozen_model_restores_from_training_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            (root / "data/processed/validation.csv").unlink()
            train_path = root / "data/processed/train.csv"
            original_bytes = train_path.read_bytes()
            unix_bytes = original_bytes.replace(b"\r\n", b"\n")
            alternate = unix_bytes if unix_bytes != original_bytes else unix_bytes.replace(b"\n", b"\r\n")
            output, artifacts = run_paths(root, "study")
            output.mkdir(parents=True)
            row = {
                "id": "linear_regression__baseline", "model": "linear_regression", "stage": "baseline",
                "changes": {}, "model_parameters": build_pipeline().named_steps["model"].get_params(),
                "file": "linear_regression__baseline.joblib", "sha256": "original-artifact-not-present",
            }
            path = output / "selection.json"
            write_json(path, {"selected": row["id"], "models": [row], "dataset_sha256": {
                "data/processed/train.csv": hashlib.sha256(alternate).hexdigest(),
                "artifacts/split/assignments.csv": digest(root / "artifacts/split/assignments.csv"),
                "artifacts/split/metadata.json": digest(root / "artifacts/split/metadata.json"),
            }})
            frozen = path.read_bytes()

            with self.assertRaisesRegex(FileNotFoundError, "regression restore"):
                RegressionPredictor(root)
            train_path.write_bytes(original_bytes.replace(b"60.0", b"61.0", 1))
            self.assertNotEqual(train_path.read_bytes(), original_bytes)
            with self.assertRaisesRegex(ValueError, "differs from the frozen study"):
                restore_model(root)
            train_path.write_bytes(original_bytes)

            restored = restore_model(root)
            self.assertEqual(restored, artifacts / "restored" / row["file"])
            self.assertEqual(restore_model(root), restored)
            self.assertEqual(path.read_bytes(), frozen)
            self.assertFalse((root / "data/holdout").exists())
            self.assertEqual(len(RegressionPredictor(root).predict(bookings(2))), 2)


if __name__ == "__main__":
    unittest.main()
