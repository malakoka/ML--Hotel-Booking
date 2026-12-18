"""Adapter for the frozen cancellation classifier; swap the model here without touching the UI."""

import json
import threading

import pandas as pd

from hotel_booking.classification_predict import ClassificationPredictor

from ...core.errors import ArtifactUnavailable
from ...core.paths import ROOT

HINT = "See docs/classification.md (Artifact Setup), then: python -m hotel_booking.classification_predict register"
OUTPUTS = ROOT / "outputs/classification"

_lock = threading.Lock()
_predictor: ClassificationPredictor | None = None


def _load() -> ClassificationPredictor:
    global _predictor
    with _lock:
        if _predictor is None:
            try:
                _predictor = ClassificationPredictor(ROOT)
            except (FileNotFoundError, ValueError) as error:
                raise ArtifactUnavailable(f"The cancellation model is not ready: {error}", HINT) from error
        return _predictor


def reset() -> None:
    global _predictor
    with _lock:
        _predictor = None


def model_info() -> dict:
    config_path = OUTPUTS / "final_configuration.json"
    if not config_path.exists():
        return {"available": False}

    config = json.loads(config_path.read_text(encoding="utf-8"))
    selected = config["selected_configuration"]
    results_path = OUTPUTS / "final_test_results.json"
    test = None
    if results_path.exists():
        for row in json.loads(results_path.read_text(encoding="utf-8"))["results"]:
            if row["model"] == selected["model"] and row["stage"] == selected["stage"]:
                test = {key: row[key] for key in ("accuracy", "precision", "recall", "f1", "roc_auc")}

    importance_path = OUTPUTS / "rf_permutation_importance.csv"
    importance = (
        pd.read_csv(importance_path).head(8).rename(columns={"mean_importance": "importance"}).to_dict(orient="records")
        if importance_path.exists()
        else []
    )

    return {
        "available": True,
        "name": {"rf": "Random Forest", "gnb": "Gaussian Naive Bayes", "logistic": "Logistic Regression"}.get(selected["model"], selected["model"]),
        "stage": selected["stage"],
        "criterion": config["selection_criterion"],
        "threshold": selected["threshold"],
        "cv_f1": selected["cv_f1_mean"],
        "validation": {"f1": selected["validation_f1"], "roc_auc": selected["validation_roc_auc"]},
        "test": test,
        "importance": importance,
    }


def predict(clean: dict) -> dict:
    result = _load().predict(clean)
    probability = result["cancellation_probability"]
    return {
        "canceled": bool(result["predicted_class"]),
        "label": result["predicted_label"],
        "probability": probability,
        "threshold": result["threshold"],
    }
