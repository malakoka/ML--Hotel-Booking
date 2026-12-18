"""One adapter per task, each returning the same table shape.

Shape: {available, columns:[{key,label,fmt,best}], rows:[{group,variant,selected,values}], notes}.
Add a task by writing a function and registering it in TASKS.
"""

import json

import pandas as pd

from ...core import regression_reports as reports
from ...core.files import newest
from ...core.paths import ROOT

OUT = ROOT / "outputs"
FRACTION, SECONDS, NUMBER, COUNT = "pct", "sec", "num", "int"
MODELS = {"gnb": "Gaussian Naive Bayes", "logistic": "Logistic Regression", "rf": "Random Forest"}
PRETTY = {
    "gaussian_nb": "Gaussian Naive Bayes", "logistic_regression": "Logistic Regression",
    "kmeans": "K-Means", "agglomerative": "Agglomerative", "dbscan": "DBSCAN",
    "gmm": "Gaussian Mixture", "kprototypes": "K-Prototypes", "hdbscan": "HDBSCAN",
}


def _name(key):
    return PRETTY.get(key, key.replace("_", " ").title())


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _clean(value):
    return None if value is None or value != value else value


def classification() -> dict:
    folder = OUT / "classification"
    config_path = folder / "final_configuration.json"
    if not config_path.exists():
        return {"available": False, "reason": "outputs/classification not found on this branch."}

    config = _json(config_path)
    chosen = config["selected_configuration"]
    test_rows = {}
    results_path = folder / "final_test_results.json"
    if results_path.exists():
        test_rows = {(r["model"], r["stage"]): r for r in _json(results_path)["results"]}

    rows = []
    for key, name in MODELS.items():
        for stage, cv_name in (("baseline", f"{key}_cv"), ("tuned", f"{key}_tuned_cv")):
            validation = _json(folder / f"{key}_{stage}.json")
            cv = _json(folder / f"{cv_name}.json")
            test = test_rows.get((key, stage), {})
            seconds = validation.get("training_time_seconds", validation.get("tuning_time_seconds"))
            rows.append({
                "group": name,
                "variant": stage,
                "selected": key == chosen["model"] and stage == chosen["stage"],
                "values": {
                    "cv_f1": cv["f1"]["mean"],
                    "val_f1": validation["f1"],
                    "val_roc_auc": validation["roc_auc"],
                    "val_precision": validation["precision"],
                    "val_recall": validation["recall"],
                    "val_accuracy": validation["accuracy"],
                    "test_f1": test.get("f1"),
                    "test_roc_auc": test.get("roc_auc"),
                    "seconds": seconds,
                },
            })

    columns = [
        {"key": "cv_f1", "label": "CV F1", "fmt": FRACTION, "best": "max"},
        {"key": "val_f1", "label": "Val F1", "fmt": FRACTION, "best": "max"},
        {"key": "val_roc_auc", "label": "Val ROC-AUC", "fmt": FRACTION, "best": "max"},
        {"key": "val_precision", "label": "Precision", "fmt": FRACTION, "best": "max"},
        {"key": "val_recall", "label": "Recall", "fmt": FRACTION, "best": "max"},
        {"key": "val_accuracy", "label": "Accuracy", "fmt": FRACTION, "best": "max"},
        {"key": "test_f1", "label": "Test F1", "fmt": FRACTION, "best": "max"},
        {"key": "test_roc_auc", "label": "Test ROC-AUC", "fmt": FRACTION, "best": "max"},
        {"key": "seconds", "label": "Time", "fmt": SECONDS, "best": "min"},
    ]
    return {
        "available": True,
        "title": "Cancellation classification",
        "columns": columns,
        "rows": rows,
        "default_metric": "cv_f1",
        "notes": [f"Selection criterion: {config['selection_criterion']}.",
                  "Test columns come from the one frozen final evaluation, not from tuning."],
    }


def regression() -> dict:
    table = reports.comparison()
    study = reports.selection()
    if table is None or study is None:
        return {"available": False, "reason": "outputs/regression/study not found on this branch."}

    rows = []
    for row in table.to_dict("records"):
        rows.append({
            "group": reports.NAMES.get(row["model"], row["model"]),
            "variant": row["stage"],
            "selected": row["id"] == study["selected"],
            "values": {
                "cv_RMSE": row["cv_RMSE"], "cv_MAE": row["cv_MAE"], "cv_R2": row["cv_R2"],
                "val_RMSE": row["validation_RMSE"], "val_R2": row["validation_R2"],
                "test_RMSE": _clean(row.get("test_RMSE")), "test_MAE": _clean(row.get("test_MAE")),
                "test_R2": _clean(row.get("test_R2")),
                "seconds": row["tuning_seconds"] + row["fit_seconds"],
            },
        })
    return {
        "available": True,
        "title": "ADR regression",
        "columns": [
            {"key": "cv_RMSE", "label": "CV RMSE", "fmt": NUMBER, "best": "min"},
            {"key": "cv_MAE", "label": "CV MAE", "fmt": NUMBER, "best": "min"},
            {"key": "cv_R2", "label": "CV R²", "fmt": NUMBER, "best": "max"},
            {"key": "val_RMSE", "label": "Val RMSE", "fmt": NUMBER, "best": "min"},
            {"key": "val_R2", "label": "Val R²", "fmt": NUMBER, "best": "max"},
            {"key": "test_RMSE", "label": "Test RMSE", "fmt": NUMBER, "best": "min"},
            {"key": "test_MAE", "label": "Test MAE", "fmt": NUMBER, "best": "min"},
            {"key": "test_R2", "label": "Test R²", "fmt": NUMBER, "best": "max"},
            {"key": "seconds", "label": "Time", "fmt": SECONDS, "best": "min"},
        ],
        "rows": rows,
        "default_metric": "cv_RMSE",
        "notes": [
            f"Deployment was frozen on: {study['selection_metric'].lower()}.",
            "The test split was already used by an earlier milestone, so treat test scores as a reused holdout. "
            "Test RMSE is dominated by a small group of bookings with very large errors; read it next to MAE.",
            "K-Nearest Neighbors is a supplementary comparison outside the original deployment choice.",
        ],
        "source": f"outputs/regression/{reports.settings()['report']}",
    }


def clustering() -> dict:
    path = newest("tmp/clustering-comparison/run-*/comparison.csv")
    if path is None:
        return {"available": False, "reason": "Run python -m hotel_booking.clustering_comparison to create it."}

    try:
        table = pd.read_csv(path)
    except PermissionError:
        return {"available": False, "reason": "The comparison run is not readable by this user."}

    rows = []
    for row in table.itertuples():
        if row.status != "fitted":
            continue
        rows.append({
            "group": _name(row.method),
            "variant": row.configuration,
            "selected": bool(row.selected),
            "values": {
                "clusters": int(row.clusters),
                "silhouette": _clean(row.coverage_adjusted_silhouette),
                "davies_bouldin": _clean(row.davies_bouldin),
                "coverage": _clean(row.coverage),
                "largest": _clean(row.largest_cluster_fraction),
                "seconds": _clean(row.fit_seconds),
            },
        })
    return {
        "available": True,
        "title": "Clustering algorithms",
        "columns": [
            {"key": "clusters", "label": "Clusters", "fmt": COUNT, "best": None},
            {"key": "silhouette", "label": "Silhouette*", "fmt": NUMBER, "best": "max"},
            {"key": "davies_bouldin", "label": "Davies-Bouldin", "fmt": NUMBER, "best": "min"},
            {"key": "coverage", "label": "Coverage", "fmt": FRACTION, "best": "max"},
            {"key": "largest", "label": "Largest cluster", "fmt": FRACTION, "best": None},
            {"key": "seconds", "label": "Fit time", "fmt": SECONDS, "best": "min"},
        ],
        "rows": rows,
        "default_metric": "silhouette",
        "notes": ["*Silhouette is coverage-adjusted so methods that label most rows as noise are not rewarded.",
                  "Highlighted rows are each method's best configuration. Unsupervised criteria only; no target labels."],
        "source": path.relative_to(ROOT).as_posix(),
    }


def dimensionality() -> dict:
    path = OUT / "pca_lda/comparison.csv"
    if not path.exists():
        return {"available": False, "reason": "outputs/pca_lda not found on this branch."}

    table = pd.read_csv(path)
    rows = [
        {
            "group": _name(row.model),
            "variant": row.features,
            "selected": False,
            "values": {
                "inputs": int(row.classifier_inputs),
                "cv_f1": row.cv_f1_mean,
                "cv_roc_auc": row.cv_roc_auc_mean,
                "val_f1": row.val_f1,
                "val_roc_auc": row.val_roc_auc,
                "seconds": row.full_fit_seconds,
            },
        }
        for row in table.itertuples()
    ]
    return {
        "available": True,
        "title": "PCA and LDA",
        "columns": [
            {"key": "inputs", "label": "Inputs", "fmt": COUNT, "best": None},
            {"key": "cv_f1", "label": "CV F1", "fmt": FRACTION, "best": "max"},
            {"key": "cv_roc_auc", "label": "CV ROC-AUC", "fmt": FRACTION, "best": "max"},
            {"key": "val_f1", "label": "Val F1", "fmt": FRACTION, "best": "max"},
            {"key": "val_roc_auc", "label": "Val ROC-AUC", "fmt": FRACTION, "best": "max"},
            {"key": "seconds", "label": "Fit time", "fmt": SECONDS, "best": "min"},
        ],
        "rows": rows,
        "default_metric": "cv_f1",
        "notes": ["Original features versus PCA versus LDA, same grouped folds. Reducers are fitted inside each fold."],
    }


TASKS = {
    "classification": ("Classification", classification),
    "regression": ("Regression", regression),
    "clustering": ("Clustering", clustering),
    "dimensionality": ("PCA / LDA", dimensionality),
}
