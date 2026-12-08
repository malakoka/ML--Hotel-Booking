"""PCA and LDA baseline representation comparison for IsCanceled (Section 9).

Run from the repository folder:  python pca_lda.py

Only data/processed/train.csv and data/processed/validation.csv are read.
Adapted from these official scikit-learn examples:
- Pipelining: chaining a PCA and a logistic regression (plot_digits_pipe)
- Comparison of LDA and PCA 2D projection of Iris dataset (plot_pca_vs_lda)
- Importance of Feature Scaling (plot_scaling_importance)
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from .preprocessing import RAW_INPUTS, make_preprocessor

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs" / "pca_lda"
ARTIFACTS = ROOT / "artifacts" / "pca_lda"
TARGET = "IsCanceled"
SEED = 42


# ---------- 1. Data ----------

def read_partition(name):
    """Read one processed partition and attach group_id from the committed split."""
    data = pd.read_csv(ROOT / "data" / "processed" / f"{name}.csv")
    split = pd.read_csv(ROOT / "artifacts" / "split" / "assignments.csv", dtype={"group_id": str})
    # A left merge keeps the row order of the partition file.
    data = data.merge(split, on="source_row_id", how="left", validate="one_to_one")
    check_partition(data, name)
    return data


def check_partition(data, name):
    """Stop early if row IDs, group IDs or partition labels look wrong."""
    if data["source_row_id"].duplicated().any():
        raise ValueError(f"{name}: duplicate source_row_id values")
    if data["group_id"].isna().any():
        raise ValueError(f"{name}: rows without a group_id in assignments.csv")
    if not data["partition"].eq(name).all():
        raise ValueError(f"{name}: rows assigned to another partition")


def check_no_shared_groups(train, validation):
    """The same group (identical inputs) must never be in both partitions."""
    shared = set(train["group_id"]) & set(validation["group_id"])
    if shared:
        raise ValueError(f"{len(shared)} groups appear in both train and validation")


def load_data():
    """Return train and validation tables with group IDs, after all checks."""
    train = read_partition("train")
    validation = read_partition("validation")
    check_no_shared_groups(train, validation)
    return train, validation


def split_xy(data):
    """Model inputs are only RAW_INPUTS; the target is IsCanceled as 0/1."""
    return data[RAW_INPUTS], data[TARGET].astype(int)


# ---------- 2. Cross-validation folds ----------

def make_folds(X, y, groups):
    """Build the 5 grouped, stratified folds once, as a plain list."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(cv.split(X, y, groups))


def check_folds(folds, groups):
    """Every row is scored once, and no group is on both sides of a fold."""
    counts = np.zeros(len(groups), dtype=int)
    for train_idx, score_idx in folds:
        counts[score_idx] += 1
        if set(groups[train_idx]) & set(groups[score_idx]):
            raise ValueError("A group appears in both parts of a CV fold")
    if not (counts == 1).all():
        raise ValueError("Some training rows are not scored exactly once in CV")


def save_folds(folds, data):
    """Save which fold scores each training row."""
    fold_number = np.zeros(len(data), dtype=int)
    for number, (_, score_idx) in enumerate(folds, start=1):
        fold_number[score_idx] = number
    table = pd.DataFrame({"source_row_id": data["source_row_id"],
                          "group_id": data["group_id"], "fold": fold_number})
    table.to_csv(OUTPUTS / "cv_folds.csv", index=False)


# ---------- 3. Pipelines ----------

def to_dense(X):
    """PCA (full SVD), LDA and GaussianNB need a dense array, not a sparse matrix.

    This is a module-level function so saved pipelines can be loaded again later.
    """
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def make_reducer(name):
    """'original' keeps all encoded features; otherwise PCA or LDA."""
    if name == "original":
        return "passthrough"
    if name == "pca":
        # Keep the fewest components that explain at least 95% of the variance.
        return PCA(n_components=0.95, svd_solver="full", random_state=SEED)
    if name == "lda":
        # Two classes allow at most 2 - 1 = 1 discriminant direction.
        return LinearDiscriminantAnalysis(solver="svd", n_components=1)
    raise ValueError(name)


def make_model(name):
    """The same fixed settings are used for all three representations."""
    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=SEED)
    if name == "gaussian_nb":
        return GaussianNB()
    raise ValueError(name)


def make_pipeline(model_name, reducer_name):
    """A brand-new pipeline: preprocessing -> dense -> reducer -> classifier."""
    return Pipeline([
        ("preprocessing", make_preprocessor("classification", scaled=True)),
        ("dense", FunctionTransformer(to_dense)),
        ("reducer", make_reducer(reducer_name)),
        ("model", make_model(model_name)),
    ])


# ---------- 4. Scoring ----------

def score(pipeline, X, y):
    """Class 1 (canceled) is the positive class."""
    if list(pipeline.classes_) != [0, 1]:
        raise ValueError(f"Unexpected class order {pipeline.classes_}")
    predicted = pipeline.predict(X)
    probability = pipeline.predict_proba(X)[:, 1]  # column 1 = canceled
    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted),
        "f1": f1_score(y, predicted),
        "roc_auc": roc_auc_score(y, probability),
    }


def classifier_input_count(pipeline, X):
    """Number of columns the classifier actually receives."""
    before_model = pipeline[:-1].transform(X.iloc[:5])
    return before_model.shape[1]


def check_fold_only_fit(pipeline, fold_size):
    """The fitted preprocessing and reducer must have seen only the fold's rows."""
    columns = pipeline.named_steps["preprocessing"].named_steps["columns"]
    scaler = columns.named_transformers_["plain"].named_steps["scale"]
    if scaler.n_samples_seen_.max() != fold_size:
        raise ValueError("Preprocessing was fitted on rows outside the fold")
    reducer = pipeline.named_steps["reducer"]
    if hasattr(reducer, "n_samples_") and reducer.n_samples_ != fold_size:
        raise ValueError("PCA was fitted on rows outside the fold")


def cross_validate_one(model_name, reducer_name, X, y, folds):
    """Fit a fresh pipeline on each fold's training rows; score the held-out rows."""
    scores, n_components = [], []
    for train_idx, score_idx in folds:
        pipeline = make_pipeline(model_name, reducer_name)
        pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
        check_fold_only_fit(pipeline, len(train_idx))
        scores.append(score(pipeline, X.iloc[score_idx], y.iloc[score_idx]))
        n_components.append(classifier_input_count(pipeline, X))
    return pd.DataFrame(scores), n_components


def fit_full(model_name, reducer_name, X, y):
    """Refit on the whole training partition and time it."""
    pipeline = make_pipeline(model_name, reducer_name)
    start = time.perf_counter()
    pipeline.fit(X, y)
    return pipeline, time.perf_counter() - start
