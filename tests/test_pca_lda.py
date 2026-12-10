"""PCA/LDA tests use small synthetic bookings; no H2 download is needed."""
import ast
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from hotel_booking.classification import pca_lda

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_FILES = [
    ROOT / "hotel_booking" / "classification" / "pca_lda.py",
    ROOT / "pca_lda.py",
]


def bookings(count=80):
    """Small fake bookings with every RAW_INPUTS column and a 0/1 target."""
    rows = []
    for i in range(count):
        rows.append(dict(source_row_id=i, LeadTime=i * 3 + 1, ArrivalDateYear=2016,
            ArrivalDateMonth="July", ArrivalDateDayOfMonth=i % 28 + 1,
            StaysInWeekendNights=i % 3, StaysInWeekNights=i % 5 + 1, Adults=2,
            Children=i % 2, Babies=0, IsRepeatedGuest=i % 2, PreviousCancellations=0,
            PreviousBookingsNotCanceled=0, Company="NULL",
            Meal="BB" if i % 2 else "HB", MarketSegment="Online TA",
            DistributionChannel="TA/TO", ReservedRoomType="A" if i % 3 else "D",
            Agent="9", CustomerType="Transient", IsCanceled=int(i % 4 == 0 or i > 60),
            group_id=str(i // 2), partition="train"))
    return pd.DataFrame(rows)


def string_constants(path):
    """Every string literal in a Python file (including f-string pieces)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)]


class NoHoldoutAccessTests(unittest.TestCase):
    def test_experiment_never_names_the_holdout_file(self):
        # Catches "data/holdout/test.csv" and also ROOT / "data" / "holdout" / "test.csv"
        # or f"{name}.csv" with name = "test".
        for path in EXPERIMENT_FILES:
            source = path.read_text(encoding="utf-8").lower()
            self.assertNotIn("holdout", source, path.name)
            for text in string_constants(path):
                for word in ["test", "holdout"]:
                    self.assertNotIn(word, text.lower(), f"{path.name}: {text!r}")

    def test_loading_reads_only_train_validation_and_split(self):
        # Runtime check: record every CSV path load_data() opens, however it was built.
        data = bookings()
        opened = []
        real_read_csv = pd.read_csv

        def recording_read_csv(path, *args, **kwargs):
            opened.append(str(path).replace("\\", "/"))
            return real_read_csv(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data" / "processed").mkdir(parents=True)
            (root / "artifacts" / "split").mkdir(parents=True)
            data.iloc[40:].drop(columns=["group_id", "partition"]).to_csv(
                root / "data/processed/validation.csv", index=False)
            split = data[["source_row_id", "group_id"]].assign(
                partition=["train"] * 40 + ["validation"] * 40)
            split.to_csv(root / "artifacts/split/assignments.csv", index=False)
            train = data.iloc[:40].drop(columns=["group_id", "partition"])
            train.to_csv(root / "data/processed/train.csv", index=False)
            with mock.patch.object(pca_lda, "ROOT", root), \
                    mock.patch.object(pca_lda.pd, "read_csv", recording_read_csv):
                pca_lda.load_data()
        names = sorted(Path(p).name for p in opened)
        self.assertEqual(names, ["assignments.csv", "assignments.csv", "train.csv", "validation.csv"])
        self.assertFalse(any("holdout" in p or p.endswith("test.csv") for p in opened))


class SplitCheckTests(unittest.TestCase):
    def test_partition_checks_reject_bad_rows(self):
        good = bookings()
        pca_lda.check_partition(good, "train")
        duplicated = pd.concat([good, good.iloc[:1]])
        missing = good.assign(group_id=good.group_id.where(good.index > 0))
        wrong = good.assign(partition="validation")
        for bad in [duplicated, missing, wrong]:
            with self.assertRaises(ValueError):
                pca_lda.check_partition(bad, "train")

    def test_shared_groups_are_rejected(self):
        data = bookings()
        with self.assertRaises(ValueError):
            pca_lda.check_no_shared_groups(data.iloc[:41], data.iloc[40:])
        pca_lda.check_no_shared_groups(data.iloc[:40], data.iloc[40:])

    def test_folds_score_each_row_once_and_keep_groups_apart(self):
        data = bookings()
        X, y = pca_lda.split_xy(data)
        groups = data.group_id.to_numpy()
        folds = pca_lda.make_folds(X, y, groups)
        pca_lda.check_folds(folds, groups)  # raises if anything is wrong
        self.assertEqual(len(folds), 5)
        with self.assertRaises(ValueError):
            pca_lda.check_folds(folds[:4], groups)  # some rows never scored


class PipelineTests(unittest.TestCase):
    def test_reducer_settings(self):
        pca = pca_lda.make_reducer("pca")
        lda = pca_lda.make_reducer("lda")
        self.assertEqual((pca.n_components, pca.svd_solver), (0.95, "full"))
        self.assertEqual((lda.solver, lda.n_components), ("svd", 1))
        self.assertEqual(pca_lda.make_reducer("original"), "passthrough")

    def test_every_pipeline_is_fresh(self):
        first = pca_lda.make_pipeline("logistic_regression", "pca")
        second = pca_lda.make_pipeline("logistic_regression", "pca")
        self.assertIsNot(first.named_steps["model"], second.named_steps["model"])
        self.assertIsNot(first.named_steps["reducer"], second.named_steps["reducer"])

    def test_all_six_fit_score_and_pickle(self):
        data = bookings()
        X, y = pca_lda.split_xy(data)
        for model_name in pca_lda.MODELS:
            for reducer_name in pca_lda.REDUCERS:
                pipeline = pca_lda.make_pipeline(model_name, reducer_name).fit(X, y)
                scores = pca_lda.score(pipeline, X, y)
                self.assertTrue(all(0 <= value <= 1 for value in scores.values()))
                pca_lda.check_finite(pipeline, X)
                pca_lda.check_target_free(pipeline, data)
                copy = pickle.loads(pickle.dumps(pipeline))
                np.testing.assert_array_equal(copy.predict_proba(X), pipeline.predict_proba(X))
                if reducer_name == "lda":
                    self.assertEqual(pca_lda.classifier_input_count(pipeline, X), 1)


if __name__ == "__main__":
    unittest.main()
