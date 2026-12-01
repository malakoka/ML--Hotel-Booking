from pathlib import Path  # To locate dataset files
import json
import argparse
from time import perf_counter
import pandas as pd  # to read CSV files
import numpy as np
import matplotlib.pyplot as plt  # for comparison plots
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate,
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    accuracy_score,
    f1_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.preprocessing import FunctionTransformer
from scipy.sparse import issparse

from .preprocessing import (
    RAW_INPUTS,
)  # the 19 permitted features alredy defined by preprocessing
from .preprocessing import make_preprocessor

# Finds the main project folder, parent directory
ROOT = Path(__file__).resolve().parents[1]

# Directory for classification experiment results.
OUTPUT_DIR = ROOT / "outputs" / "classification"


# ------Reusable classification functions----------


# Converts sparse feature matrices to dense arrays required by GaussianNB.
def to_dense(X):
    return X.toarray() if issparse(X) else X


# Combines preprocessing, feature conversion, and classification into one pipeline.
def build_pipeline(model=None):
    if model is None:
        model = GaussianNB()

    steps = [("preprocessing", make_preprocessor("classification", scaled=True))]

    if isinstance(model, GaussianNB):
        steps.append(("to_dense", FunctionTransformer(to_dense)))

    steps.append(("model", model))

    return Pipeline(steps)


# Loads the requested dataset partition and separates features from target labels.
def load_partition(partition: str):
    """Load booking features and classification labels."""

    if partition not in ("train", "validation"):
        raise ValueError(f"Invalid partition: {partition}")

    data = pd.read_csv(ROOT / "data" / "processed" / f"{partition}.csv")

    X = data[RAW_INPUTS]
    y = data["IsCanceled"].astype(int)

    return X, y


# Load group identifiers aligned with the training records.
def load_training_groups():
    row_ids = pd.read_csv(
        ROOT / "data" / "processed" / "train.csv",
        usecols=["source_row_id"],
    )["source_row_id"]

    assignments = pd.read_csv(
        ROOT / "artifacts" / "split" / "assignments.csv",
        dtype={"group_id": str},
    )

    train_assignments = assignments.loc[assignments["partition"] == "train"]

    group_lookup = train_assignments.set_index("source_row_id")["group_id"]

    groups = row_ids.map(group_lookup)

    if groups.isna().any():
        raise ValueError("Missing training group assignments.")

    return groups


# Create grouped cross-validation folds.
def create_cv_splits(X, y, groups):
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    return list(splitter.split(X, y, groups))


# Builds and trains the classification pipeline using the training dataset.
def train_model(X_train, y_train, model=None):
    """Build and fit the classification pipeline."""
    pipeline = build_pipeline(model)
    pipeline.fit(X_train, y_train)
    return pipeline


# Evaluates a trained classifier on labeled, unseen data.
def evaluate_model(pipeline, X, y):
    y_pred = pipeline.predict(X)
    y_prob = pipeline.predict_proba(X)[:, 1]
    results = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y, y_prob),
        "confusion_matrix": confusion_matrix(y, y_pred, labels=[0, 1]).tolist(),
    }

    return results


# Evaluate a classifier across the cross-validation folds.
def evaluate_cross_validation(model, X, y, splits):

    pipeline = build_pipeline(model)

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "balanced_accuracy",
        "matthews_corrcoef",
    ]

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=splits,
        scoring=metrics,
        n_jobs=1,
        error_score="raise",
    )

    results = {}

    for metric in metrics:
        values = scores[f"test_{metric}"]

        results[metric] = {
            "fold_scores": values.tolist(),
            "mean": float(values.mean()),
            "std": float(values.std()),
        }

    return results


# Optimize classifier hyperparameters using grid search.
def tune_with_grid_search(model, param_grid, X, y, splits):
    search = GridSearchCV(
        estimator=build_pipeline(model),
        param_grid=param_grid,
        scoring="f1",
        cv=splits,
        n_jobs=1,
        refit=True,
        error_score="raise",
        verbose=1,
    )

    search.fit(X, y)

    return search


# Optimize classifier hyperparameters using randomized search.
def tune_with_random_search(model, param_grid, X, y, splits):
    search = RandomizedSearchCV(
        estimator=build_pipeline(model),
        param_distributions=param_grid,
        n_iter=20,
        scoring="f1",
        cv=splits,
        random_state=42,
        n_jobs=1,
        refit=True,
        error_score="raise",
        verbose=1,
    )

    search.fit(X, y)

    return search


# Saves classification evaluation results to a JSON file.
def save_results(results, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_DIR / filename, "w", encoding="utf-8", newline="\n") as file:
        json.dump(results, file, indent=4)
        file.write("\n")


# Display baseline classification performance.
def show_baseline_comparison():

    model_names = {
        "gnb": "Gaussian Naive Bayes",
        "logistic": "Logistic Regression",
        "rf": "Random Forest",
    }

    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    results = {}

    for name, label in model_names.items():
        with open(OUTPUT_DIR / f"{name}_baseline.json", encoding="utf-8") as file:
            results[label] = json.load(file)

    comparison = pd.DataFrame.from_dict(results, orient="index")

    ax = comparison[metrics].T.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8,
    )

    ax.set_title("Baseline Classification Performance")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.15)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=9)

    plt.tight_layout()
    plt.show()


# Compare baseline and tuned classification performance.
def compare_models():
    rows = []

    for name in ["gnb", "logistic", "rf"]:

        with open(OUTPUT_DIR / f"{name}_cv.json") as file:
            cv_results = json.load(file)

        for stage in ["baseline", "tuned"]:

            with open(OUTPUT_DIR / f"{name}_{stage}.json") as file:
                results = json.load(file)

            cv_f1 = (
                cv_results["f1"]["mean"]
                if stage == "baseline"
                else results["best_cv_f1"]
            )

            rows.append(
                {
                    "model": name,
                    "stage": stage,
                    "accuracy": results["accuracy"],
                    "precision": results["precision"],
                    "recall": results["recall"],
                    "f1": results["f1"],
                    "roc_auc": results["roc_auc"],
                    "cv_f1": cv_f1,
                }
            )

    comparison = pd.DataFrame(rows)

    print(comparison.round(4).to_string(index=False))
    comparison = pd.DataFrame(rows)

    print(comparison.round(4).to_string(index=False))

    return comparison


# Compare cross-validation results across all configurations.
def compare_cv_results():

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "balanced_accuracy",
        "matthews_corrcoef",
    ]

    rows = []

    for name in ["gnb", "logistic", "rf"]:

        for stage in ["baseline", "tuned"]:

            filename = (
                f"{name}_cv.json" if stage == "baseline" else f"{name}_tuned_cv.json"
            )

            with open(OUTPUT_DIR / filename) as file:
                results = json.load(file)

            row = {"model": name, "stage": stage}

            for metric in metrics:
                mean = results[metric]["mean"]
                std = results[metric]["std"]

                row[metric] = f"{mean:.4f} +/- {std:.4f}"

            rows.append(row)

    comparison = pd.DataFrame(rows)

    print(comparison.to_string(index=False))

    return comparison


# Select the final classifier based on cross-validation F1.
def select_final_model():

    comparison = compare_models()

    ranked = comparison.sort_values(
        ["cv_f1", "f1"],
        ascending=False,
    )

    best = ranked.iloc[0]

    print("\nSelected classifier:")
    print(f"Model: {best['model']}")
    print(f"Stage: {best['stage']}")
    print(f"Mean CV F1: {best['cv_f1']:.4f}")
    print(f"Validation F1: {best['f1']:.4f}")

    return best["model"], best["stage"]


# Visualize baseline and tuned classification performance.
def show_tuned_comparison():
    comparison = compare_models()

    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    for metric, ax in zip(metrics, axes.flat):

        data = comparison.pivot(
            index="model",
            columns="stage",
            values=metric,
        )

        data.plot(kind="bar", ax=ax, rot=0)

        ax.set_title(metric.replace("_", " ").upper())
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.15)
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.3)

        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=9)

    axes.flat[-1].axis("off")

    fig.suptitle("Baseline vs. Tuned Classification Performance")
    plt.tight_layout()
    plt.show()


# Display baseline and tuned confusion matrices.
def show_confusion_matrices():

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    for col, name in enumerate(["gnb", "logistic", "rf"]):

        for row, stage in enumerate(["baseline", "tuned"]):

            with open(OUTPUT_DIR / f"{name}_{stage}.json") as file:
                results = json.load(file)

            display = ConfusionMatrixDisplay(
                confusion_matrix=np.array(results["confusion_matrix"]),
                display_labels=["Not canceled", "Canceled"],
            )

            display.plot(
                ax=axes[row, col],
                cmap="Blues",
                colorbar=False,
                values_format="d",
            )

            axes[row, col].set_title(f"{name.upper()} - {stage.capitalize()}")

    fig.suptitle("Classification Confusion Matrices")
    plt.tight_layout()
    plt.show()


# Compare ROC curves for baseline and tuned classifiers.
def show_roc_curves():

    X_train, y_train = load_partition("train")
    X_valid, y_valid = load_partition("validation")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    for ax, stage in zip(axes, ["baseline", "tuned"]):

        for name, model in get_baseline_models().items():

            pipeline = build_pipeline(model)

            if stage == "tuned":
                with open(OUTPUT_DIR / f"{name}_tuned.json") as file:
                    results = json.load(file)

                pipeline.set_params(**results["best_parameters"])

            pipeline.fit(X_train, y_train)

            RocCurveDisplay.from_estimator(
                pipeline,
                X_valid,
                y_valid,
                name=name.upper(),
                ax=ax,
            )

        ax.plot([0, 1], [0, 1], "k--", label="Random classifier")
        ax.set_title(f"{stage.capitalize()} ROC Curves")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")

    fig.suptitle("Classification ROC Curve Comparison")
    plt.tight_layout()
    plt.show()


# Visualize hyperparameter search results for each classifier.
def show_tuning_results():

    def load_search(name):
        with open(OUTPUT_DIR / f"{name}_tuned.json") as file:
            results = json.load(file)

        return results, pd.DataFrame(results["search_results"])

    # ---------- Gaussian Naive Bayes ----------

    results, data = load_search("gnb")

    data["var_smoothing"] = data["parameters"].map(lambda p: p["model__var_smoothing"])

    data = data.sort_values("var_smoothing")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.errorbar(
        data["var_smoothing"],
        data["mean_cv_f1"],
        yerr=data["std_cv_f1"],
        marker="o",
        capsize=4,
    )

    ax.scatter(
        results["best_parameters"]["model__var_smoothing"],
        results["best_cv_f1"],
        color="seagreen",
        marker="*",
        s=180,
        zorder=5,
        label="Best configuration",
    )

    ax.set_xscale("log")
    ax.set_xlabel("Variance smoothing")
    ax.set_ylabel("Mean CV F1-score")
    ax.set_title("Gaussian Naive Bayes — Variance Smoothing")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    # ---------- Logistic Regression ----------

    results, data = load_search("logistic")

    data["C"] = data["parameters"].map(lambda p: p["model__C"])

    data["class_weight"] = data["parameters"].map(
        lambda p: str(p["model__class_weight"])
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    for weight in ["None", "balanced"]:

        subset = data[data["class_weight"] == weight]
        subset = subset.sort_values("C")

        ax.errorbar(
            subset["C"],
            subset["mean_cv_f1"],
            yerr=subset["std_cv_f1"],
            marker="o",
            capsize=4,
            label=f"Class weight: {weight}",
        )

    ax.scatter(
        results["best_parameters"]["model__C"],
        results["best_cv_f1"],
        color="seagreen",
        marker="*",
        s=180,
        zorder=5,
        label="Best configuration",
    )

    ax.set_xscale("log")
    ax.set_xlabel("Regularization parameter C")
    ax.set_ylabel("Mean CV F1-score")
    ax.set_title("Logistic Regression — Hyperparameter Search")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    # ---------- Random Forest ----------

    results, data = load_search("rf")

    parameters = {
        "n_estimators": "Number of trees",
        "max_depth": "Maximum tree depth",
        "min_samples_leaf": "Minimum samples per leaf",
        "max_features": "Maximum features per split",
        "class_weight": "Class weighting",
    }

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(14, 8),
        sharey=True,
    )

    for ax, (parameter, label) in zip(axes.flat, parameters.items()):

        key = f"model__{parameter}"

        values = data["parameters"].map(lambda p: str(p[key]))

        categories = [str(v) for v in results["search_space"][key]]

        for i, category in enumerate(categories):

            subset = data[values == category]

            if subset.empty:
                continue

            offsets = (
                np.linspace(-0.15, 0.15, len(subset))
                if len(subset) > 1
                else np.zeros(1)
            )

            x = i + offsets

            ax.scatter(
                x,
                subset["mean_cv_f1"],
                color="steelblue",
                alpha=0.7,
            )

            best = (
                subset["parameters"]
                .map(lambda p: p == results["best_parameters"])
                .to_numpy(dtype=bool)
            )

            ax.scatter(
                x[best],
                subset.loc[best, "mean_cv_f1"],
                color="seagreen",
                marker="*",
                s=150,
                zorder=5,
            )

        ax.set_xticks(range(len(categories)))
        ax.set_xticklabels(categories)
        ax.set_title(label)
        ax.set_ylabel("Mean CV F1-score")
        ax.grid(axis="y", alpha=0.3)

    axes.flat[-1].axis("off")

    fig.suptitle(
        "Random Forest — Hyperparameter Search\n"
        "Green star: Best tested configuration"
    )

    fig.tight_layout()

    plt.show()


# Baseline classifiers and their initial configurations.
def get_baseline_models():
    return {
        "gnb": GaussianNB(),
        "logistic": LogisticRegression(max_iter=1000),
        "rf": RandomForestClassifier(random_state=42, n_jobs=-1),
    }


# Hyperparameter search space for Gaussian Naive Bayes.
def get_gnb_search_space():
    return {"model__var_smoothing": [10.0**i for i in range(-9, 1)]}


# Hyperparameter search space for Logistic Regression.
def get_logistic_search_space():
    return {
        "model__C": [0.001, 0.01, 0.1, 1, 10, 100],
        "model__class_weight": [None, "balanced"],
    }


# Hyperparameter search space for Random Forest.
def get_rf_search_space():
    return {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [10, 20, 30, None],
        "model__min_samples_leaf": [1, 2, 5, 10],
        "model__max_features": ["sqrt", "log2", 0.3],
        "model__class_weight": [None, "balanced"],
    }


# Controls the classification workflow: data loading, training, prediction, and evaluation.
def run_baselines():
    # Load training data
    X_train, y_train = load_partition("train")

    print("X shape:", X_train.shape)
    print("y shape:", y_train.shape)
    print(y_train.value_counts(normalize=True))

    # Load validation data.
    X_valid, y_valid = load_partition("validation")

    # Train and evaluate all baseline classifiers.
    for name, model in get_baseline_models().items():

        print(f"\n{name.upper()} baseline:")

        start_time = perf_counter()

        pipeline = train_model(X_train, y_train, model)

        training_time = perf_counter() - start_time

        results = evaluate_model(pipeline, X_valid, y_valid)

        for metric, value in results.items():
            print(f"{metric}: {value}")

        print(f"Training time: {training_time:.3f} seconds")

        results["training_time_seconds"] = training_time
        results["model_parameters"] = model.get_params(deep=False)

        save_results(results, f"{name}_baseline.json")


# Run cross-validation for all baseline classifiers.
def run_cross_validation():
    X, y = load_partition("train")
    groups = load_training_groups()
    splits = create_cv_splits(X, y, groups)

    for name, model in get_baseline_models().items():

        print(f"\n{name.upper()} cross-validation:")

        results = evaluate_cross_validation(model, X, y, splits)

        for metric, result in results.items():
            print(f"{metric}: {result['mean']:.4f} " f"+/- {result['std']:.4f}")

        save_results(results, f"{name}_cv.json")


# Evaluate the selected tuned configurations across CV folds.
def run_tuned_cross_validation():

    X, y = load_partition("train")
    groups = load_training_groups()
    splits = create_cv_splits(X, y, groups)

    for name, model in get_baseline_models().items():

        with open(OUTPUT_DIR / f"{name}_tuned.json") as file:
            tuning_results = json.load(file)

        parameters = {
            key.removeprefix("model__"): value
            for key, value in tuning_results["best_parameters"].items()
        }

        model.set_params(**parameters)

        print(f"\n{name.upper()} tuned cross-validation:")

        results = evaluate_cross_validation(model, X, y, splits)

        for metric, result in results.items():
            print(f"{metric}: {result['mean']:.4f} " f"+/- {result['std']:.4f}")

        save_results(results, f"{name}_tuned_cv.json")


# Run Gaussian Naive Bayes hyperparameter optimization.
def run_tuning(name, model, param_grid, method="grid"):
    X, y = load_partition("train")
    groups = load_training_groups()
    splits = create_cv_splits(X, y, groups)

    start_time = perf_counter()

    if method == "grid":
        search = tune_with_grid_search(model, param_grid, X, y, splits)

    elif method == "random":
        search = tune_with_random_search(model, param_grid, X, y, splits)

    else:
        raise ValueError(f"Unknown search method: {method}")

    tuning_time = perf_counter() - start_time

    print("Best parameters:", search.best_params_)
    print("Best CV F1-score:", search.best_score_)
    print(f"Tuning time: {tuning_time:.3f} seconds")
    # Evaluate the optimized model on the original validation set.
    X_valid, y_valid = load_partition("validation")

    results = evaluate_model(search.best_estimator_, X_valid, y_valid)

    print(f"\nTuned {name.upper()}:")

    for metric, value in results.items():
        print(f"{metric}: {value}")
        # Record optimization results and configuration.
    results["best_parameters"] = search.best_params_
    results["best_cv_f1"] = float(search.best_score_)
    results["search_space"] = param_grid
    results["tuning_time_seconds"] = tuning_time
    results["optimization_metric"] = "f1"
    results["optimization_method"] = method

    results["search_results"] = [
        {
            "parameters": params,
            "mean_cv_f1": float(mean),
            "std_cv_f1": float(std),
        }
        for params, mean, std in zip(
            search.cv_results_["params"],
            search.cv_results_["mean_test_score"],
            search.cv_results_["std_test_score"],
        )
    ]

    save_results(results, f"{name}_tuned.json")


# Command-line interface for classification experiments.
def main():
    parser = argparse.ArgumentParser(
        description="Hotel booking cancellation classification"
    )

    parser.add_argument(
        "command",
        choices=[
            "baseline",
            "plot",
            "cv",
            "tune-gnb",
            "tune-logistic",
            "tune-rf",
            "compare",
            "plot-tuned",
            "plot-cm",
            "plot-roc",
            "plot-search",
            "select",
            "cv-tuned",
            "compare-cv",
        ],
        nargs="?",
        default="baseline",
        help="Classification experiment to execute",
    )

    args = parser.parse_args()

    if args.command == "baseline":
        run_baselines()

    elif args.command == "plot":
        show_baseline_comparison()

    elif args.command == "cv":
        run_cross_validation()
    elif args.command == "tune-gnb":
        run_tuning(
            "gnb",
            get_baseline_models()["gnb"],
            get_gnb_search_space(),
        )

    elif args.command == "tune-logistic":
        run_tuning(
            "logistic",
            get_baseline_models()["logistic"],
            get_logistic_search_space(),
        )

    elif args.command == "tune-rf":
        run_tuning(
            "rf",
            get_baseline_models()["rf"],
            get_rf_search_space(),
            method="random",
        )
    elif args.command == "compare":
        compare_models()
    elif args.command == "plot-tuned":
        show_tuned_comparison()
    elif args.command == "plot-cm":
        show_confusion_matrices()
    elif args.command == "plot-roc":
        show_roc_curves()
    elif args.command == "plot-search":
        show_tuning_results()
    elif args.command == "select":
        select_final_model()
    elif args.command == "cv-tuned":
        run_tuned_cross_validation()
    elif args.command == "compare-cv":
        compare_cv_results()


if __name__ == "__main__":
    main()
