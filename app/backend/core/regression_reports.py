"""Frozen regression study reports (committed under outputs/regression/<report>)."""

import json

import pandas as pd

from .config import load_config
from .paths import ROOT

NAMES = {"linear_regression": "Linear Regression", "catboost": "CatBoost", "random_forest": "Random Forest", "knn": "K-Nearest Neighbors"}


def settings() -> dict:
    """`runs` are searched in order for fitted pipelines; `report` is the committed frozen study."""
    return {"runs": ["study", "reproduction"], "report": "study", **load_config().get("regression", {})}


def report_dir():
    return ROOT / "outputs/regression" / settings()["report"]


def selection() -> dict | None:
    path = report_dir() / "selection.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def comparison() -> pd.DataFrame | None:
    """Main study table plus the supplementary KNN rows, one row per saved configuration."""
    main = report_dir() / "comparison.csv"
    if not main.exists():
        return None
    table = pd.read_csv(main)
    knn = report_dir() / "knn/comparison.csv"
    if knn.exists():
        table = pd.concat([table, pd.read_csv(knn)], ignore_index=True)
    return table
