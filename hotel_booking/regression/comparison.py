"""Reproducible grouped comparison of ADR regression models."""

import hashlib
import json
import platform
import re
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from . import ROOT, features, load_partition, scores, target
from .linear_regression import build_pipeline, load_training_data
from .regression_core import booking_inputs
from ..preprocessing import CATEGORICAL, RAW_INPUTS, make_preprocessor

SEED = 42
SCORING = {"MAE": "neg_mean_absolute_error", "MSE": "neg_mean_squared_error",
           "RMSE": "neg_root_mean_squared_error", "R2": "r2"}
CATEGORY = "preprocessing__columns__categorical__encode__"


def run_paths(root, name):
    """Choose matching locations for a run's reports and fitted pipelines."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Use letters, numbers, underscores or hyphens in the run name.")
    root = Path(root)
    return root / "outputs/regression" / name, root / "artifacts/regression" / name


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def read_selection(root, name):
    output, artifacts = run_paths(root, name)
    path = output / "selection.json"
    return output, artifacts, json.loads(path.read_text(encoding="utf-8"))


def dataset_fingerprints(root):
    paths = ("data/processed/train.csv", "data/processed/validation.csv",
             "artifacts/split/assignments.csv", "artifacts/split/metadata.json")
    return {relative: digest(root / relative) for relative in paths}


def to_dense(matrix):
    """PCA and the tree benchmark use a dense representation of H2."""
    return matrix.toarray() if hasattr(matrix, "toarray") else matrix


def tree_pipeline(estimator):
    preprocessing = make_preprocessor("regression", scaled=False)
    preprocessing.set_params(columns__sparse_threshold=0.0)
    return Pipeline([("preprocessing", preprocessing), ("model", estimator)])


def candidate_pipelines():
    """Starting configurations fixed before inspecting cross-validation results."""
    return {
        "linear_regression": build_pipeline(),
        "catboost": Pipeline([
            ("features", FunctionTransformer(features)),
            ("model", CatBoostRegressor(
                iterations=400, depth=6, learning_rate=0.1, random_seed=SEED,
                cat_features=tuple(CATEGORICAL), thread_count=4, allow_writing_files=False,
                loss_function="RMSE", verbose=False,
            )),
        ]),
        "random_forest": tree_pipeline(RandomForestRegressor(
            n_estimators=64, max_features="sqrt", random_state=SEED, n_jobs=4,
        )),
        "decision_tree": tree_pipeline(DecisionTreeRegressor(random_state=SEED)),
        "knn": Pipeline([
            ("preprocessing", make_preprocessor("regression", scaled=True).set_params(
                columns__sparse_threshold=0.0)),
            ("model", KNeighborsRegressor(n_neighbors=5, weights="uniform",
                                           algorithm="brute", n_jobs=2)),
        ]),
    }


def search_settings(model_name):
    """Explicit candidate sets. An empty dict in the search keeps the baseline."""
    if model_name == "linear_regression":
        return [
            {CATEGORY + "min_frequency": 10},
            {CATEGORY + "min_frequency": 75},
            {CATEGORY + "drop": "first"},
            {CATEGORY + "drop": "first", CATEGORY + "min_frequency": 10},
            {CATEGORY + "drop": "first", CATEGORY + "min_frequency": 75},
            {"model__fit_intercept": False},
        ]
    if model_name == "catboost":
        return [
            {"model__depth": 6, "model__iterations": 600, "model__learning_rate": 0.08},
            {"model__depth": 7, "model__iterations": 500, "model__learning_rate": 0.1},
            {"model__depth": 8, "model__iterations": 400, "model__learning_rate": 0.1},
            {"model__depth": 8, "model__iterations": 600, "model__learning_rate": 0.08,
             "model__l2_leaf_reg": 6.0},
        ]
    if model_name == "knn":
        return [
            {"model__n_neighbors": neighbors, "model__weights": weights}
            for neighbors in (5, 12, 25) for weights in ("uniform", "distance")
            if (neighbors, weights) != (5, "uniform")
        ]
    if model_name == "random_forest":
        return [
            {"model__max_features": 0.35, "model__min_samples_leaf": 2, "model__max_depth": 24},
            {"model__max_features": 0.35, "model__min_samples_leaf": 1, "model__max_depth": 24},
            {"model__max_features": 0.55, "model__min_samples_leaf": 2, "model__max_depth": 24},
            {"model__n_estimators": 96, "model__max_features": "sqrt", "model__min_samples_leaf": 2},
        ]
    return [
        {"model__max_depth": depth, "model__min_samples_leaf": leaf}
        for depth in (8, 14, 22) for leaf in (4, 12)
    ]


def cross_validate(pipeline, candidates, x, y, folds):
    grid = [{key: [value] for key, value in params.items()} for params in candidates]
    search = GridSearchCV(pipeline, grid, scoring=SCORING, cv=folds, refit=False,
                          n_jobs=1, error_score="raise")
    start = perf_counter()
    with threadpool_limits(limits=2):
        search.fit(x, y)
    elapsed = perf_counter() - start
    result = pd.DataFrame(search.cv_results_)
    for metric in ("MAE", "MSE", "RMSE"):
        prefix = f"_test_{metric}"
        for column in result.columns:
            if column.endswith(prefix) and (column.startswith("split") or column.startswith("mean")):
                result[column] = -result[column]
    return result, elapsed


def pca_pipeline():
    """Compare OLS with a fold-fitted PCA retaining 95% of variance."""
    baseline = build_pipeline()
    return Pipeline([
        baseline.steps[0], ("dense", FunctionTransformer(to_dense)),
        ("pca", PCA(n_components=0.95, svd_solver="full")),
        baseline.steps[-1],
    ])


def export_folds(output, folds, groups):
    fold_ids = np.zeros(len(groups), dtype=int)
    for number, (training, scoring) in enumerate(folds, start=1):
        if set(groups.iloc[training]) & set(groups.iloc[scoring]) or fold_ids[scoring].any():
            raise ValueError("Cross-validation folds overlap.")
        fold_ids[scoring] = number
    if not fold_ids.all():
        raise ValueError("Some training records have no scoring fold.")
    pd.DataFrame({"training_row": np.arange(len(groups)), "group_id": groups,
                  "scoring_fold": fold_ids}).to_csv(output / "cv_folds.csv", index=False)


def fit_and_save(pipeline, model_name, stage, params, cv, tuning_seconds,
                 training, validation, artifacts):
    x_train, y_train = training
    x_validation, y_validation = validation
    pipeline.set_params(**params)
    with threadpool_limits(limits=2):
        start = perf_counter()
        pipeline.fit(x_train, y_train)
        fit_seconds = perf_counter() - start
        predictions = pipeline.predict(x_validation)
    identifier = f"{model_name}__{stage}"
    path = artifacts / f"{identifier}.joblib"
    pending = path.with_suffix(".tmp")
    joblib.dump(pipeline, pending, compress=3)
    pending.replace(path)
    probe = x_validation.iloc[:32]
    if not np.allclose(joblib.load(path).predict(probe), predictions[:len(probe)],
                       rtol=1e-7, atol=1e-7):
        raise ValueError(f"Predictions differ after reloading {identifier}.")
    preprocessing = pipeline.named_steps.get("preprocessing")
    reducer = pipeline.named_steps.get("pca")
    if reducer is not None:
        feature_count = int(reducer.n_components_)
    elif preprocessing is not None:
        feature_count = len(preprocessing.named_steps["columns"].get_feature_names_out())
    else:
        feature_count = features(probe).shape[1]
    row = {"id": identifier, "model": model_name, "stage": stage,
           "features": feature_count,
           **{f"cv_{metric}": float(cv[f"mean_test_{metric}"]) for metric in SCORING},
           **{f"cv_{metric}_std": float(cv[f"std_test_{metric}"]) for metric in SCORING},
           **{f"validation_{key}": value for key, value in scores(y_validation, predictions).items()},
           "fit_seconds": fit_seconds, "tuning_seconds": tuning_seconds,
           "changes": params, "model_parameters": pipeline.named_steps["model"].get_params(),
           "file": path.name, "sha256": digest(path)}
    print(f"{identifier} CV RMSE {row['cv_RMSE']:.4f}; validation RMSE {row['validation_RMSE']:.4f}",
          flush=True)
    return row


def search_and_fit(name, baseline, cached, x_train, y_train, folds, validation, output, artifacts):
    if cached is None:
        grid = [{}] + search_settings(name)
        result, elapsed = cross_validate(baseline(), grid, x_train, y_train, folds)
    else:
        initial, screening_seconds = cached
        alternatives, search_seconds = cross_validate(
            baseline(), search_settings(name), x_train, y_train, folds,
        )
        result = pd.concat([initial, alternatives], ignore_index=True)
        elapsed = screening_seconds + search_seconds
    result.to_csv(output / f"search_{name}.csv", index=False)
    alternatives = result.iloc[1:]
    best = alternatives.loc[alternatives["mean_test_RMSE"].idxmin()]
    training = (x_train, y_train)
    base_row = fit_and_save(baseline(), name, "baseline", {}, result.iloc[0], 0.0,
                            training, validation, artifacts)
    tuned_row = fit_and_save(baseline(), name, "tuned", best["params"], best, elapsed,
                             training, validation, artifacts)
    return [base_row, tuned_row]


def train_study(root=ROOT, name="study"):
    """Screen, tune and freeze development results using only train and validation."""
    root = Path(root)
    output, artifacts = run_paths(root, name)
    if (output / "selection.json").exists():
        raise ValueError("This run is already frozen. Choose a different --run to repeat training.")
    output.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    start_data = dataset_fingerprints(root)
    x_train, y_train, groups = load_training_data(root)
    validation_records, _ = load_partition(root, "validation")
    validation = booking_inputs(validation_records), target(validation_records)
    folds = list(GroupKFold(5, shuffle=True, random_state=SEED).split(x_train, y_train, groups))
    export_folds(output, folds, groups)
    print("Training and validation verified. Screening the third regression family.", flush=True)
    screened, screening_rows = {}, []
    for candidate in ("decision_tree", "random_forest"):
        result, elapsed = cross_validate(candidate_pipelines()[candidate], [{}], x_train, y_train, folds)
        screened[candidate] = result, elapsed
        screening_rows.append({"model": candidate,
                               **{f"cv_{metric}": float(result.iloc[0][f"mean_test_{metric}"])
                                  for metric in SCORING},
                               "screening_seconds": elapsed})
        print(f"{candidate} screening CV RMSE {screening_rows[-1]['cv_RMSE']:.4f}", flush=True)
    screening = pd.DataFrame(screening_rows).sort_values("cv_RMSE")
    screening.to_csv(output / "third_model_screening.csv", index=False)
    third = screening.iloc[0]["model"]
    rows = []
    for model_name in ("linear_regression", "catboost", third):
        print(f"Searching {model_name}.", flush=True)
        rows.extend(search_and_fit(model_name, lambda: candidate_pipelines()[model_name],
                                   screened.get(model_name), x_train, y_train, folds,
                                   validation, output, artifacts))
    print("Running the Linear Regression PCA comparison.", flush=True)
    pca_cv, pca_seconds = cross_validate(pca_pipeline(), [{}], x_train, y_train, folds)
    pca = fit_and_save(pca_pipeline(), "linear_regression", "pca", {}, pca_cv.iloc[0], pca_seconds,
                       (x_train, y_train), validation, artifacts)
    selected = min(rows, key=lambda item: item["cv_RMSE"])
    pd.DataFrame([*rows, pca]).drop(columns=["model_parameters", "file", "sha256"]).to_csv(
        output / "development.csv", index=False)
    if dataset_fingerprints(root) != start_data:
        raise ValueError("The development data changed while the study was running.")
    selection = {
        "seed": SEED, "cv": "GroupKFold(5, shuffle=True, random_state=42)",
        "selection_metric": "Lowest mean grouped training CV RMSE among baseline and tuned models",
        "selected": selected["id"], "third_model": third, "screening": screening.to_dict("records"),
        "training_rows": len(x_train), "validation_rows": len(validation[0]),
        "training_groups": int(groups.nunique()), "inputs": list(RAW_INPUTS),
        "dataset_sha256": start_data,
        "versions": {"python": platform.python_version(),
                     **{key: version(key) for key in ("pandas", "numpy", "scipy", "scikit-learn",
                                                     "catboost", "joblib", "matplotlib")}},
        "models": [*rows, pca],
    }
    write_json(output / "selection.json", selection)
    print(f"Frozen deployment choice: {selected['id']}.", flush=True)
    return selection


def load_pipeline(artifacts, row):
    path = artifacts / row["file"]
    if digest(path) != row["sha256"]:
        raise ValueError(f"Saved pipeline differs from the frozen report: {row['id']}")
    return joblib.load(path)
