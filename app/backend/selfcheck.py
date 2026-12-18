"""Pre-demo self-test: python run_app.py --check. Exercises every feature in-process and reports PASS/WARN/FAIL."""

import logging
import sys
import warnings

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


def run() -> int:
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)

    from fastapi.testclient import TestClient

    from .main import create_app

    client = TestClient(create_app())
    results: list[tuple[str, str, str]] = []

    def record(name: str, status: str, detail: str = "") -> None:
        results.append((status, name, detail))

    def get(path: str):
        return client.get(f"/api{path}")

    meta = get("/meta").json()
    record("Features load", FAIL if meta["failed"] else PASS, ", ".join(f"{f['id']}: {f['error']}" for f in meta["failed"]) or f"{len(meta['features'])} modules")

    for artifact in get("/health").json()["artifacts"]:
        record(f"Artifact: {artifact['label']}", PASS if artifact["status"] == "ready" else WARN,
               "" if artifact["status"] == "ready" else f"{artifact['status']}. {artifact['hint'] or ''}")

    dataset = get("/overview/dataset").json()
    record("Dataset", PASS if dataset.get("available") and dataset.get("source_verified") else FAIL,
           f"{dataset.get('rows', 0):,} rows, source hash {'verified' if dataset.get('source_verified') else 'NOT verified'}")

    fields = get("/adr/schema").json()["fields"]
    booking = {f["name"]: f["default"] for f in fields}

    def predict(label: str, path: str, key: str, extra: dict | None = None) -> None:
        response = client.post(f"/api{path}", json={"booking": booking, **(extra or {})})
        if response.status_code == 200:
            record(label, PASS, f"{key} = {response.json()[key]:.3f}")
        else:
            record(label, FAIL, f"{response.status_code}: {response.json().get('detail')}")

    predict("ADR prediction (deployed model)", "/adr/predict", "adr")
    predict("Cancellation prediction", "/cancellation/predict", "probability")
    predict("Segment finder", "/clustering/segment", "cluster")

    for path, name in (("/comparison", "Comparison"), ("/tuning", "Tuning")):
        for task in get(f"{path}/tasks").json():
            body = get(f"{path}/{task['id']}").json()
            record(f"{name}: {task['title']}", PASS if body.get("available") else WARN, body.get("reason", ""))

    for path, name in (("/clustering/summary", "Clustering summary"), ("/clustering/k-selection", "Choosing k"),
                       ("/dimensionality/summary", "PCA/LDA"), ("/leakage/audit", "Leakage audit"),
                       ("/overview/selected", "Selected models"), ("/explorer/columns", "Data explorer")):
        response = get(path)
        body = response.json()
        ok = response.status_code == 200 and (not isinstance(body, dict) or body.get("available", True))
        record(name, PASS if ok else FAIL)

    width = max(len(name) for _, name, _ in results)
    for status, name, detail in results:
        print(f"[{status}] {name.ljust(width)}  {detail}".rstrip())

    failed = sum(status == FAIL for status, _, _ in results)
    warned = sum(status == WARN for status, _, _ in results)
    print(f"\n{len(results) - failed - warned} passed, {warned} warnings, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run())
