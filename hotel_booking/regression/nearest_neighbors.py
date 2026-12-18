"""Supplementary K-Nearest Neighbors for the frozen H2 ADR comparison."""

import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from . import ROOT, load_partition, scores, target
from .comparison import (
    SEED, candidate_pipelines, dataset_fingerprints, digest, load_pipeline,
    read_selection, run_paths, search_and_fit, write_json,
)
from .linear_regression import load_training_data
from .regression_core import booking_inputs


def knn_paths(root, name):
    output, artifacts = run_paths(root, name)
    return output / "knn", artifacts / "knn"


def read_knn_selection(root, name):
    output, artifacts = knn_paths(root, name)
    return output, artifacts, json.loads((output / "selection.json").read_text(encoding="utf-8"))


def train_knn(root=ROOT, name="study"):
    """Tune and save the supplementary KNN configurations before reading the holdout."""
    root = Path(root)
    parent, _, original = read_selection(root, name)
    output, artifacts = knn_paths(root, name)
    if (output / "selection.json").exists():
        return read_knn_selection(root, name)[2]

    fingerprints = dataset_fingerprints(root)
    if fingerprints != original["dataset_sha256"]:
        raise ValueError("The development data differs from the original frozen run.")

    x_train, y_train, groups = load_training_data(root)
    validation, _ = load_partition(root, "validation")
    folds = list(GroupKFold(5, shuffle=True, random_state=SEED).split(x_train, y_train, groups))
    stored = pd.read_csv(parent / "cv_folds.csv", dtype={"group_id": "string"})
    actual = np.zeros(len(groups), dtype=int)
    for number, (_, scoring) in enumerate(folds, start=1):
        actual[scoring] = number
    if (not np.array_equal(stored["training_row"], np.arange(len(groups)))
            or not stored["group_id"].equals(groups)
            or not np.array_equal(stored["scoring_fold"], actual)):
        raise ValueError("The reconstructed KNN folds differ from the original study.")

    output.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    rows = search_and_fit("knn", lambda: candidate_pipelines()["knn"], None,
                          x_train, y_train, folds, (booking_inputs(validation), target(validation)),
                          output, artifacts)
    if dataset_fingerprints(root) != fingerprints:
        raise ValueError("The development data changed while KNN was running.")
    pd.DataFrame(rows).drop(columns=["model_parameters", "file", "sha256"]).to_csv(
        output / "development.csv", index=False)
    selection = {
        "purpose": "Supplementary KNN comparison. Excluded from the original deployment selection.",
        "parent_selection_sha256": digest(parent / "selection.json"),
        "parent_cv_folds_sha256": digest(parent / "cv_folds.csv"),
        "deployment_choice": original["selected"], "cv": original["cv"],
        "dataset_sha256": fingerprints,
        "versions": {"python": platform.python_version(),
                     **{package: version(package) for package in original["versions"]
                        if package != "python"}},
        "models": rows,
    }
    write_json(output / "selection.json", selection)
    return selection


def evaluate_knn(root=ROOT, name="study"):
    """Score frozen KNN on the previously used project test partition."""
    root = Path(root)
    parent, _, original = read_selection(root, name)
    output, artifacts, supplementary = read_knn_selection(root, name)
    if (supplementary["parent_selection_sha256"] != digest(parent / "selection.json")
            or supplementary["parent_cv_folds_sha256"] != digest(parent / "cv_folds.csv")
            or supplementary["dataset_sha256"] != dataset_fingerprints(root)):
        raise ValueError("The original study or its data differs from the KNN selection.")
    result_path = output / "final_test.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))

    records, provenance = load_partition(root, "test")
    original_test = parent / "final_test.json"
    if original_test.exists():
        earlier = json.loads(original_test.read_text(encoding="utf-8"))
        if provenance != earlier["test_provenance"]:
            raise ValueError("KNN must use the same test partition as the original study.")

    x, y = booking_inputs(records), target(records)
    tests = []
    for row in supplementary["models"]:
        with threadpool_limits(limits=2):
            prediction = load_pipeline(artifacts, row).predict(x)
        tests.append({
            "id": row["id"],
            **{f"test_{key}": value for key, value in scores(y, prediction).items()},
            "test_mean_residual": float((y - prediction).mean()),
            "test_negative_predictions": int((prediction < 0).sum()),
        })
    comparison = pd.read_csv(output / "development.csv").merge(
        pd.DataFrame(tests), on="id", validate="one_to_one",
    )
    comparison.to_csv(output / "comparison.csv", index=False)
    result = {"deployment_choice": original["selected"], "test_rows": len(y),
              "test_provenance": provenance, "project_holdout_reused": original_test.exists(),
              "models": tests}
    write_json(result_path, result)
    return result
