"""Adapter for the final ADR study, built on the team's shared RegressionPredictor.

A model is served from the first configured run that has its fitted pipeline, either the original
artifact or one rebuilt with `main.py regression restore`.
"""

import threading
from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor, Pool

from hotel_booking.preprocessing import CATEGORICAL
from hotel_booking.regression.regression_core import RegressionPredictor, model_selection

from ...core import regression_reports as reports
from ...core.errors import ArtifactUnavailable
from ...core.paths import ROOT

HINT = "python main.py regression restore"

# Engineered inputs are folded back into the fields a person actually types.
FRIENDLY = {
    "ArrivalMonthSin": "Arrival month",
    "ArrivalMonthCos": "Arrival month",
    "ArrivalWeekdaySin": "Arrival weekday",
    "ArrivalWeekdayCos": "Arrival weekday",
    "HasCompany": "Company",
    "ChildrenMissing": "Children",
}

_lock = threading.Lock()
_predictors: dict[str, RegressionPredictor] = {}


def reset() -> None:
    with _lock:
        _predictors.clear()


def _locate(model_id: str) -> str | None:
    """First configured run that holds a fitted pipeline for this model."""
    for run in reports.settings()["runs"]:
        try:
            artifacts, _, row = model_selection(ROOT, run, model_id)
        except (FileNotFoundError, ValueError):
            continue
        folder = Path(artifacts)
        if (folder / row["file"]).is_file() or (folder / "restored" / row["file"]).is_file():
            return run
    return None


def _frozen_rows() -> dict[str, dict]:
    table = reports.comparison()
    return {} if table is None else {row["id"]: row for row in table.to_dict("records")}


def _label(model: str, stage: str) -> str:
    return f"{reports.NAMES.get(model, model)} ({stage})"


def models() -> dict:
    study = reports.selection()
    if study is None:
        raise ArtifactUnavailable("The regression study reports are missing.", "git checkout origin/main -- outputs/regression/study")

    frozen = _frozen_rows()
    items = []
    for known in frozen.values():
        run = _locate(known["id"])
        items.append({
            "id": known["id"],
            "label": _label(known["model"], known["stage"]),
            "model": known["model"],
            "stage": known["stage"],
            "deployed": known["id"] == study["selected"],
            "available": run is not None,
            "cv_rmse": known["cv_RMSE"],
            "validation_rmse": known["validation_RMSE"],
        })

    ready = [item["id"] for item in items if item["available"]]
    if not ready:
        raise ArtifactUnavailable("No fitted ADR model is available on this machine.", HINT)
    return {"default": study["selected"] if study["selected"] in ready else ready[0], "models": items}


def model_info(model_id: str | None = None) -> dict:
    study = reports.selection()
    choice = model_id or models()["default"]
    known = _frozen_rows().get(choice)
    if known is None:
        raise ValueError(f"Unknown model {choice!r}")

    row = next((m for m in study["models"] if m["id"] == choice), None)
    changes = row["changes"] if row else known["changes"]
    test = {k: known.get(f"test_{k}") for k in ("MAE", "RMSE", "R2")}
    return {
        "id": choice,
        "name": reports.NAMES.get(known["model"], known["model"]),
        "stage": known["stage"],
        "deployed": choice == study["selected"],
        "changes": changes if isinstance(changes, dict) else {},
        "cv": {k: known[f"cv_{k}"] for k in ("MAE", "RMSE", "R2")},
        "validation": {k: known[f"validation_{k}"] for k in ("MAE", "RMSE", "R2")},
        "test": test if test["RMSE"] == test["RMSE"] else None,
        "criterion": study["selection_metric"],
    }


def _predictor(model_id: str) -> RegressionPredictor:
    if model_id not in _frozen_rows():
        raise ValueError(f"Unknown model {model_id!r}")
    with _lock:
        if model_id not in _predictors:
            run = _locate(model_id)
            if run is None:
                raise ArtifactUnavailable(f"Saved model {model_id} is not available on this machine.", f"{HINT} --model {model_id}")
            _predictors[model_id] = RegressionPredictor(root=ROOT, name=run, model=model_id)
        return _predictors[model_id]


def predict(clean: dict, model_id: str | None = None) -> dict:
    choice = model_id or models()["default"]
    predictor = _predictor(choice)
    frame = pd.DataFrame([clean]).astype("string")
    value = float(predictor.predict(frame)["predicted_ADR"].iat[0])

    result = {"model": choice, "adr": max(value, 0.0), "raw": value, "clipped": value < 0,
              "base_value": None, "contributions": []}

    # The shared predictor keeps its fitted pipeline privately; SHAP needs the CatBoost step inside it.
    pipeline = getattr(predictor, "_pipeline", None)
    estimator = pipeline.named_steps.get("model") if pipeline is not None else None
    if isinstance(estimator, CatBoostRegressor):
        engineered = pipeline.named_steps["features"].transform(frame)
        shap = estimator.get_feature_importance(Pool(engineered, cat_features=CATEGORICAL), type="ShapValues")[0]
        merged: dict[str, float] = {}
        for name, amount in zip(engineered.columns, shap[:-1]):
            label = FRIENDLY.get(name, name)
            merged[label] = merged.get(label, 0.0) + float(amount)
        top = sorted(merged.items(), key=lambda item: abs(item[1]), reverse=True)[:8]
        result["base_value"] = float(shap[-1])
        result["contributions"] = [{"feature": name, "impact": amount} for name, amount in top]
    return result
