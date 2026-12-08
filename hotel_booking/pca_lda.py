"""PCA and LDA baseline representation comparison for IsCanceled (Section 9).

Run from the repository folder:  python pca_lda.py

Only data/processed/train.csv and data/processed/validation.csv are read.
Adapted from these official scikit-learn examples:
- Pipelining: chaining a PCA and a logistic regression (plot_digits_pipe)
- Comparison of LDA and PCA 2D projection of Iris dataset (plot_pca_vs_lda)
- Importance of Feature Scaling (plot_scaling_importance)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .preprocessing import RAW_INPUTS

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

