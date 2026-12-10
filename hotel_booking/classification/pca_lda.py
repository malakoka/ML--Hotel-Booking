"""PCA and LDA baseline representation comparison for IsCanceled (Section 9).

Run from the repository folder:  python pca_lda.py

Only data/processed/train.csv and data/processed/validation.csv are read.
Adapted from these official scikit-learn examples:
- Pipelining: chaining a PCA and a logistic regression (plot_digits_pipe)
- Comparison of LDA and PCA 2D projection of Iris dataset (plot_pca_vs_lda)
- Importance of Feature Scaling (plot_scaling_importance)
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import joblib

import matplotlib
matplotlib.use("Agg")  # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ..preprocessing import RAW_INPUTS, make_preprocessor

ROOT = Path(__file__).resolve().parents[2]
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


# ---------- 5. PCA variance and LDA projection ----------

def pca_spectrum(X_train):
    """Fit PCA with all components on the full training partition (like plot_digits_pipe)."""
    prepare = Pipeline([("preprocessing", make_preprocessor("classification", scaled=True)),
                        ("dense", FunctionTransformer(to_dense))])
    encoded = prepare.fit_transform(X_train)
    pca = PCA(svd_solver="full", random_state=SEED).fit(encoded)
    ratio = pca.explained_variance_ratio_
    table = pd.DataFrame({"component": np.arange(1, len(ratio) + 1),
                          "explained_variance_ratio": ratio,
                          "cumulative_explained_variance": np.cumsum(ratio)})
    table.to_csv(OUTPUTS / "pca_explained_variance.csv", index=False)
    return table


def plot_pca_spectrum(table, k):
    """Per-component and cumulative explained variance, with the 95% line and k."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(table["component"], table["explained_variance_ratio"], label="Each component")
    ax.plot(table["component"], table["cumulative_explained_variance"], color="black",
            label="Cumulative")
    ax.axhline(0.95, linestyle=":", color="gray", label="95% threshold")
    ax.axvline(k, linestyle="--", color="red", label=f"k = {k} components")
    ax.set(xlabel="Principal component", ylabel="Explained variance ratio",
           title="PCA explained variance (training partition)", ylim=(0, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUTS / "pca_variance.png", dpi=150)
    plt.close(fig)


def plot_lda_projection(pipeline, X_train, y_train, X_val, y_val):
    """Histograms of the single LDA direction (like plot_pca_vs_lda, but 1-D).

    The LDA was fitted on training rows only; validation is just transformed.
    """
    project = pipeline[:-1]  # preprocessing -> dense -> LDA, without the classifier
    sides = [("Training", project.transform(X_train)[:, 0], y_train),
             ("Validation", project.transform(X_val)[:, 0], y_val)]
    all_values = np.concatenate([values for _, values, _ in sides])
    bins = np.histogram_bin_edges(all_values, bins=60)  # same bins everywhere
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
    for ax, (title, values, y) in zip(axes, sides):
        ax.hist(values[y.to_numpy() == 0], bins=bins, density=True, alpha=0.6,
                label="Not canceled (0)")
        ax.hist(values[y.to_numpy() == 1], bins=bins, density=True, alpha=0.6,
                label="Canceled (1)")
        ax.set(title=f"{title} bookings", xlabel="LDA component 1",
               ylabel="Density within each class")
        ax.legend()
    fig.suptitle("LDA projection fitted on the training partition")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "lda_projection.png", dpi=150)
    plt.close(fig)


# ---------- 6. Results tables and confusion matrices ----------

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def result_row(model_name, reducer_name, cv_scores, cv_counts, val_scores,
               n_inputs, fit_seconds, cv_seconds):
    """One row of the comparison table."""
    row = {"model": model_name, "features": reducer_name,
           "classifier_inputs": n_inputs,
           "cv_classifier_inputs": f"{min(cv_counts)}-{max(cv_counts)}",
           "full_fit_seconds": round(fit_seconds, 2), "cv_seconds": round(cv_seconds, 2)}
    for metric in METRICS:
        row[f"cv_{metric}_mean"] = cv_scores[metric].mean()
        row[f"cv_{metric}_std"] = cv_scores[metric].std(ddof=1)
    for metric in METRICS:
        row[f"val_{metric}"] = val_scores[metric]
    return row


def save_tables(rows):
    """Save the six-row comparison as CSV and Markdown."""
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUTS / "comparison.csv", index=False)
    lines = ["| Model | Features | Inputs | " + " | ".join(f"CV {m}" for m in METRICS)
             + " | " + " | ".join(f"Val {m}" for m in METRICS) + " | Fit s |",
             "|" + "---|" * (4 + 2 * len(METRICS))]
    for _, r in table.iterrows():
        cv = [f"{r[f'cv_{m}_mean']:.4f} ± {r[f'cv_{m}_std']:.4f}" for m in METRICS]
        val = [f"{r[f'val_{m}']:.4f}" for m in METRICS]
        lines.append(f"| {r['model']} | {r['features']} | {r['classifier_inputs']} | "
                     + " | ".join(cv + val) + f" | {r['full_fit_seconds']} |")
    (OUTPUTS / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table


def plot_confusion_matrices(matrices):
    """2 x 3 grid of validation confusion matrices with labelled axes."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for ax, (title, matrix) in zip(axes.ravel(), matrices):
        ConfusionMatrixDisplay(matrix, display_labels=["Not canceled (0)", "Canceled (1)"]).plot(
            ax=ax, colorbar=False, values_format="d")
        ax.set(title=title, xlabel="Predicted label", ylabel="True label")
    fig.suptitle("Validation confusion matrices")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "confusion_matrices.png", dpi=150)
    plt.close(fig)


# ---------- 7. Saving and safety checks ----------

def check_finite(pipeline, X):
    """Transformed values going into the classifier must be real numbers."""
    if not np.isfinite(pipeline[:-1].transform(X)).all():
        raise ValueError("Non-finite values after preprocessing/reduction")


def check_target_free(pipeline, validation):
    """Predictions must not change when the target and outcome columns are absent."""
    with_everything = pipeline.predict(validation)
    inputs_only = pipeline.predict(validation[RAW_INPUTS])
    if not np.array_equal(with_everything, inputs_only):
        raise ValueError("Predictions depend on non-input columns")


RELOAD_SCRIPT = """
import sys, joblib, numpy as np, pandas as pd
pipeline = joblib.load(sys.argv[1])
X = pd.read_csv(sys.argv[2])
np.save(sys.argv[3], pipeline.predict_proba(X)[:, 1])
"""


def check_reload(path, pipeline, X_sample):
    """Load the saved pipeline in a new Python process and compare predictions."""
    work = ARTIFACTS / "reload_check"
    work.mkdir(parents=True, exist_ok=True)
    X_sample.to_csv(work / "sample.csv", index=False)
    subprocess.run([sys.executable, "-c", RELOAD_SCRIPT, str(path),
                    str(work / "sample.csv"), str(work / "reloaded.npy")],
                   check=True, cwd=ROOT)
    reloaded = np.load(work / "reloaded.npy")
    original = pipeline.predict_proba(X_sample)[:, 1]
    if not np.array_equal(reloaded, original):
        raise ValueError(f"Reloaded pipeline differs: {path.name}")


def save_pipeline(pipeline, model_name, reducer_name):
    path = ARTIFACTS / f"{model_name}__{reducer_name}.joblib"
    joblib.dump(pipeline, path)
    return path


# ---------- 8. Main experiment ----------

MODELS = ["logistic_regression", "gaussian_nb"]
REDUCERS = ["original", "pca", "lda"]


def describe_pca(pipeline):
    """Encoded feature count, kept components and their total variance."""
    pca = pipeline.named_steps["reducer"]
    return {"encoded_features": int(pca.n_features_in_),
            "components": int(pca.n_components_),
            "explained_variance": float(pca.explained_variance_ratio_.sum())}


def run():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    print("[1/5] Load train and validation; check the split.")
    train, validation = load_data()
    X_train, y_train = split_xy(train)
    X_val, y_val = split_xy(validation)

    print("[2/5] Build one list of 5 grouped CV folds.")
    groups = train["group_id"].to_numpy()
    folds = make_folds(X_train, y_train, groups)
    check_folds(folds, groups)
    save_folds(folds, train)

    print("[3/5] Cross-validate and refit 6 configurations.")
    rows, matrices, fitted = [], [], {}
    for model_name in MODELS:
        for reducer_name in REDUCERS:
            print(f"      {model_name} + {reducer_name}")
            start = time.perf_counter()
            cv_scores, cv_counts = cross_validate_one(model_name, reducer_name,
                                                      X_train, y_train, folds)
            cv_seconds = time.perf_counter() - start
            pipeline, fit_seconds = fit_full(model_name, reducer_name, X_train, y_train)
            check_finite(pipeline, X_val)
            check_target_free(pipeline, validation)
            path = save_pipeline(pipeline, model_name, reducer_name)
            check_reload(path, pipeline, X_val.iloc[:2000])
            val_scores = score(pipeline, X_val, y_val)
            n_inputs = classifier_input_count(pipeline, X_train)
            rows.append(result_row(model_name, reducer_name, cv_scores, cv_counts,
                                   val_scores, n_inputs, fit_seconds, cv_seconds))
            matrices.append((f"{model_name} + {reducer_name}",
                             confusion_matrix(y_val, pipeline.predict(X_val), labels=[0, 1])))
            fitted[(model_name, reducer_name)] = pipeline

    print("[4/5] Save tables, PCA spectrum and LDA projection.")
    table = save_tables(rows)
    plot_confusion_matrices(matrices)
    pca_info = describe_pca(fitted[("logistic_regression", "pca")])
    spectrum = pca_spectrum(X_train)
    plot_pca_spectrum(spectrum, pca_info["components"])
    plot_lda_projection(fitted[("logistic_regression", "lda")], X_train, y_train, X_val, y_val)

    print("[5/5] Write summary.")
    summary = {"train_rows": len(train), "validation_rows": len(validation),
               "train_groups": int(train["group_id"].nunique()),
               "pca": pca_info, "positive_class": 1, "cv": "StratifiedGroupKFold(5, shuffle, 42)",
               "checks_passed": ["no duplicate row IDs", "no missing group IDs",
                                 "correct partition labels", "no shared train/validation groups",
                                 "each training row scored once in CV", "groups disjoint in every fold",
                                 "fitted steps saw only fold rows", "finite transformed values",
                                 "predictions from target-free inputs",
                                 "identical predictions after reload in a new process"]}
    (OUTPUTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(table[["model", "features", "classifier_inputs", "cv_f1_mean", "val_f1",
                 "val_roc_auc"]].to_string(index=False))
    print(f"PCA keeps {pca_info['components']} of {pca_info['encoded_features']} encoded "
          f"features ({pca_info['explained_variance']:.2%} of variance).")
    return table, pca_info
