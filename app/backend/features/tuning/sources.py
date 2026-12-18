"""One adapter per task returning the same tuning shape.

Shape: {available, notes, models:[{id,name,method,metric,space,fixed,best,best_score,baseline_score,
seconds,trials:[{params,score,std,extra,selected}]}]}. Add a task by registering a function in TASKS.
"""

import ast
import json

import pandas as pd

from ...core import regression_reports as reports
from ...core.files import newest
from ...core.paths import ROOT

OUT = ROOT / "outputs/classification"
MODELS = {"gnb": "Gaussian Naive Bayes", "logistic": "Logistic Regression", "rf": "Random Forest"}
CLUSTER_NAMES = {
    "kmeans": "K-Means", "agglomerative": "Agglomerative", "dbscan": "DBSCAN",
    "gmm": "Gaussian Mixture", "kprototypes": "K-Prototypes", "hdbscan": "HDBSCAN",
}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _strip(params: dict) -> dict:
    return {key.removeprefix("model__"): value for key, value in params.items()}


def _short(name: str) -> str:
    return name.rsplit("__", 1)[-1] if name.startswith("preprocessing__") else name.removeprefix("model__")


def classification() -> dict:
    if not (OUT / "rf_tuned.json").exists():
        return {"available": False, "reason": "outputs/classification not found on this branch."}

    models = []
    for key, name in MODELS.items():
        tuned = _json(OUT / f"{key}_tuned.json")
        best = _strip(tuned["best_parameters"])
        trials = [
            {"params": _strip(t["parameters"]), "score": t["mean_cv_f1"], "std": t["std_cv_f1"], "extra": {},
             "selected": _strip(t["parameters"]) == best}
            for t in tuned["search_results"]
        ]
        models.append({
            "id": key,
            "name": name,
            "method": tuned.get("optimization_method", "grid"),
            "metric": f"Mean grouped-CV {tuned['optimization_metric'].upper()}",
            "space": _strip(tuned["search_space"]),
            "fixed": {},
            "best": best,
            "best_score": tuned["best_cv_f1"],
            "baseline_score": _json(OUT / f"{key}_cv.json")["f1"]["mean"],
            "seconds": tuned["tuning_time_seconds"],
            "trials": trials,
        })

    return {
        "available": True,
        "models": models,
        "notes": ["Searches use grouped, stratified 5-fold CV on the training partition; the test set is never used for selection."],
    }


def clustering() -> dict:
    path = newest("tmp/clustering-comparison/run-*/report.json")
    if path is None:
        return {"available": False, "reason": "Run python -m hotel_booking.clustering_comparison to create it."}

    methods = _json(path)["methods"]
    models = []
    for key, method in methods.items():
        trials = [t for t in method["trials"] if t["status"] == "fitted"]
        by_param: dict[str, list] = {}
        for trial in method["trials"]:
            for name, value in trial["parameters"].items():
                by_param.setdefault(name, [])
                if value not in by_param[name]:
                    by_param[name].append(value)
        space = {n: v for n, v in by_param.items() if len(v) > 1}
        fixed = {n: v[0] for n, v in by_param.items() if len(v) == 1}

        selected = method["trials"][method["selected_index"]]
        baseline = method["trials"][method["baseline_index"]]
        score = lambda t: t["fit_scores"]["coverage_adjusted_silhouette"]  # noqa: E731

        models.append({
            "id": key,
            "name": CLUSTER_NAMES.get(key, key),
            "method": "grid",
            "metric": "Coverage-adjusted silhouette (unsupervised)",
            "space": space,
            "fixed": fixed,
            "best": selected["parameters"],
            "best_score": score(selected),
            "baseline_score": score(baseline),
            "seconds": sum(t["model_fit_seconds"] for t in method["trials"]),
            "trials": [
                {
                    "params": t["parameters"],
                    "score": score(t),
                    "std": None,
                    "extra": {
                        "clusters": t["fit_scores"]["clusters"],
                        "davies_bouldin": t["fit_scores"]["davies_bouldin_assigned_rows"],
                        "coverage": t["fit_scores"]["coverage"],
                    },
                    "selected": t is selected,
                }
                for t in trials
            ],
        })

    return {
        "available": True,
        "models": models,
        "notes": ["Only unsupervised criteria choose parameters; no booking outcome is ever used.",
                  "Silhouette is penalised by the share of rows a method leaves unassigned as noise.",
                  f"Source: {path.relative_to(ROOT).as_posix()}"],
    }


def regression() -> dict:
    study = reports.selection()
    table = reports.comparison()
    if study is None or table is None:
        return {"available": False, "reason": "outputs/regression/study not found on this branch."}

    searches = {"linear_regression": "search_linear_regression.csv", "catboost": "search_catboost.csv",
                study["third_model"]: f"search_{study['third_model']}.csv", "knn": "knn/search_knn.csv"}
    models = []
    for key, filename in searches.items():
        path = reports.report_dir() / filename
        tuned_rows = table[(table.model == key) & (table.stage == "tuned")]
        if not path.exists() or tuned_rows.empty:
            continue

        result = pd.read_csv(path)
        tuned = tuned_rows.iloc[0]
        changes = ast.literal_eval(tuned["changes"]) if isinstance(tuned["changes"], str) else {}
        parsed = [{_short(k): v for k, v in ast.literal_eval(p).items()} for p in result["params"]]

        by_param: dict[str, list] = {}
        for params in parsed:
            for name, value in params.items():
                if value not in by_param.setdefault(name, []):
                    by_param[name].append(value)

        best = {_short(k): v for k, v in changes.items()}
        models.append({
            "id": key,
            "name": reports.NAMES.get(key, key),
            "method": "candidate sets",
            "metric": "Mean grouped-CV RMSE (lower is better)",
            "better": "min",
            "space": by_param,
            "fixed": {},
            "best": best or {"(baseline kept)": ""},
            "best_score": float(tuned["cv_RMSE"]),
            "baseline_score": float(result.iloc[0]["mean_test_RMSE"]),
            "seconds": float(tuned["tuning_seconds"]),
            "trials": [
                {"params": params or {"baseline": ""}, "score": float(row.mean_test_RMSE), "std": float(row.std_test_RMSE),
                 "extra": {"MAE": round(float(row.mean_test_MAE), 3), "R2": round(float(row.mean_test_R2), 3)},
                 "selected": params == best}
                for params, row in zip(parsed, result.itertuples())
            ],
        })

    return {
        "available": bool(models),
        "models": models,
        **({} if models else {"reason": "No regression search tables found."}),
        "notes": ["Each family tests its baseline plus a few fixed candidate changes on the same five grouped folds.",
                  "The baseline stays eligible: when no change improves CV RMSE (Random Forest), the tuned row is the best changed setting and scores worse."],
    }


TASKS = {
    "classification": ("Classification", classification),
    "clustering": ("Clustering", clustering),
    "regression": ("Regression", regression),
}
