import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.backend.core import booking
from app.backend.main import create_app

ROOT = Path(__file__).resolve().parents[1]
HAS_DATA = (ROOT / "data/raw/H2.csv").exists()


@unittest.skipUnless(HAS_DATA, "requires the prepared H2 dataset")
class BookingContractTests(unittest.TestCase):
    def setUp(self):
        self.defaults = {f["name"]: f["default"] for f in booking.schema()["fields"]}

    def test_schema_covers_every_model_input(self):
        from hotel_booking.preprocessing import RAW_INPUTS

        self.assertEqual([f["name"] for f in booking.schema()["fields"]], list(RAW_INPUTS))

    def test_defaults_validate(self):
        self.assertEqual(set(booking.validate(self.defaults)), set(self.defaults))

    def test_rejects_impossible_date_and_empty_stay(self):
        with self.assertRaisesRegex(ValueError, "date does not exist"):
            booking.validate({**self.defaults, "ArrivalDateMonth": "February", "ArrivalDateDayOfMonth": 30})
        with self.assertRaisesRegex(ValueError, "at least one night"):
            booking.validate({**self.defaults, "StaysInWeekendNights": 0, "StaysInWeekNights": 0})

    def test_rejects_unknown_and_missing_fields(self):
        with self.assertRaises(ValueError):
            booking.validate({**self.defaults, "ADR": 100})
        with self.assertRaises(ValueError):
            booking.validate({k: v for k, v in self.defaults.items() if k != "Meal"})


@unittest.skipUnless(HAS_DATA, "requires the prepared H2 dataset")
class EndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app())
        cls.defaults = {f["name"]: f["default"] for f in cls.client.get("/api/adr/schema").json()["fields"]}

    def post(self, path, booking_values=None):
        return self.client.post(path, json={"booking": booking_values or self.defaults})

    def test_invalid_booking_is_422(self):
        self.assertEqual(self.post("/api/adr/predict", {**self.defaults, "Adults": -1}).status_code, 422)

    def test_adr_prediction_when_model_trained(self):
        response = self.post("/api/adr/predict")
        if response.status_code == 503:
            self.skipTest("ADR model not trained")
        self.assertGreaterEqual(response.json()["adr"], 0)

    def test_every_saved_adr_model_predicts_and_deployed_one_is_frozen_choice(self):
        catalog = self.client.get("/api/adr/models")
        if catalog.status_code == 503:
            self.skipTest("ADR models not trained")
        models = catalog.json()["models"]
        self.assertEqual([m["id"] for m in models if m["deployed"]], ["catboost__tuned"])
        for model in (m for m in models if m["available"]):
            body = self.client.post("/api/adr/predict", json={"booking": self.defaults, "model": model["id"]})
            self.assertEqual(body.status_code, 200, model["id"])
            self.assertGreaterEqual(body.json()["adr"], 0)

    def test_unknown_adr_model_is_rejected(self):
        if self.client.get("/api/adr/models").status_code == 503:
            self.skipTest("ADR models not trained")
        response = self.client.post("/api/adr/predict", json={"booking": self.defaults, "model": "nope"})
        self.assertEqual(response.status_code, 422)

    def test_regression_comparison_marks_one_deployed_model(self):
        rows = self.client.get("/api/comparison/regression").json()["rows"]
        self.assertEqual([f"{r['group']}/{r['variant']}" for r in rows if r["selected"]], ["CatBoost/tuned"])

    def test_cancellation_probability_when_model_ready(self):
        response = self.post("/api/cancellation/predict")
        if response.status_code == 503:
            self.skipTest("Cancellation model not registered")
        body = response.json()
        self.assertTrue(0 <= body["probability"] <= 1)
        self.assertEqual(body["canceled"], body["probability"] > body["threshold"])

    def test_every_comparison_task_answers(self):
        for task in self.client.get("/api/comparison/tasks").json():
            self.assertIn("available", self.client.get(f"/api/comparison/{task['id']}").json())
        self.assertEqual(self.client.get("/api/comparison/nope").status_code, 404)

    def test_clustering_summary_and_figure_allowlist(self):
        self.assertTrue(self.client.get("/api/clustering/summary").json()["available"])
        self.assertEqual(self.client.get("/api/clustering/figure/..%2Fconfig.toml").status_code, 404)

    def test_lab_rejects_unknown_jobs(self):
        self.assertEqual(self.client.post("/api/lab/jobs/rm_rf/run").status_code, 404)

    def test_tuning_tasks_share_one_shape(self):
        for task in self.client.get("/api/tuning/tasks").json():
            body = self.client.get(f"/api/tuning/{task['id']}").json()
            for model in body.get("models", []):
                self.assertTrue({"name", "space", "best", "best_score", "baseline_score", "trials"} <= set(model))
                self.assertTrue(any(t["selected"] for t in model["trials"]))

    def test_leakage_matrix_marks_targets_and_exclusions(self):
        columns = {c["name"]: c["tasks"] for c in self.client.get("/api/leakage/audit").json()["columns"]}
        self.assertEqual(columns["ADR"]["regression"], "target")
        self.assertEqual(columns["IsCanceled"]["classification"], "target")
        self.assertEqual(columns["ReservationStatus"], {"regression": "excluded", "classification": "excluded", "clustering": "excluded"})

    def test_explorer_columns_and_unknown_column(self):
        self.assertEqual(self.client.get("/api/explorer/column/LeadTime").json()["kind"], "number")
        self.assertEqual(self.client.get("/api/explorer/column/Nope").status_code, 404)

    def test_dimensionality_figure_allowlist(self):
        self.assertEqual(self.client.get("/api/dimensionality/figure/..%2Fsummary.json").status_code, 404)

    def test_k_selection_covers_audit_range(self):
        body = self.client.get("/api/clustering/k-selection").json()
        if body["available"]:
            self.assertEqual([r["k"] for r in body["rows"]], list(range(1, 13)))


if __name__ == "__main__":
    unittest.main()
