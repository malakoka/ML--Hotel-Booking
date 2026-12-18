import unittest

from fastapi.testclient import TestClient

from app.backend.core.registry import discover_features
from app.backend.main import create_app


class RegistryTests(unittest.TestCase):
    def test_features_are_discovered_and_ordered(self):
        features, failed = discover_features()
        self.assertEqual(failed, [])
        self.assertIn("overview", [f.id for f in features])
        self.assertEqual([f.order for f in features], sorted(f.order for f in features))

    def test_meta_lists_every_feature_manifest(self):
        client = TestClient(create_app())
        meta = client.get("/api/meta").json()
        self.assertEqual({"id", "title", "icon", "group", "order", "accent", "description"}, set(meta["features"][0]))

    def test_artifact_health_reports_known_statuses(self):
        client = TestClient(create_app())
        artifacts = client.get("/api/health").json()["artifacts"]
        self.assertTrue(artifacts)
        self.assertTrue({a["status"] for a in artifacts} <= {"ready", "missing", "locked"})

    def test_unknown_api_path_is_404(self):
        self.assertEqual(TestClient(create_app()).get("/api/nope").status_code, 404)


if __name__ == "__main__":
    unittest.main()
