"""Adapter for the PCA/LDA experiment outputs."""

import json

import pandas as pd

from ...core.paths import ROOT

FOLDER = ROOT / "outputs/pca_lda"
FIGURES = {
    "pca_variance.png": "PCA explained variance",
    "lda_projection.png": "LDA projection",
    "confusion_matrices.png": "Confusion matrices",
}


def summary() -> dict:
    path = FOLDER / "summary.json"
    if not path.exists():
        return {"available": False, "reason": "outputs/pca_lda not found on this branch."}

    info = json.loads(path.read_text(encoding="utf-8"))
    spectrum = pd.read_csv(FOLDER / "pca_explained_variance.csv")
    comparison = pd.read_csv(FOLDER / "comparison.csv")

    runs = [
        {
            "model": row.model,
            "features": row.features,
            "inputs": int(row.classifier_inputs),
            "cv_f1": row.cv_f1_mean,
            "cv_f1_std": row.cv_f1_std,
            "cv_roc_auc": row.cv_roc_auc_mean,
            "val_f1": row.val_f1,
            "val_roc_auc": row.val_roc_auc,
        }
        for row in comparison.itertuples()
    ]

    return {
        "available": True,
        "train_rows": info["train_rows"],
        "validation_rows": info["validation_rows"],
        "cv": info["cv"],
        "pca": info["pca"],
        "spectrum": [
            {"component": int(r.component), "variance": r.explained_variance_ratio, "cumulative": r.cumulative_explained_variance}
            for r in spectrum.itertuples()
        ],
        "runs": runs,
        "checks": info["checks_passed"],
        "figures": [{"name": n, "label": label} for n, label in FIGURES.items() if (FOLDER / n).exists()],
    }


def figure_path(name: str):
    return FOLDER / name if name in FIGURES and (FOLDER / name).exists() else None
