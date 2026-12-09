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
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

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


# Reconstruct a previously evaluated model configuration.
def build_configured_pipeline(name, stage):

    models = get_baseline_models()

    if name not in models:
        raise ValueError(f"Unknown classifier: {name}")

    if stage not in ["baseline", "tuned"]:
        raise ValueError(f"Unknown model stage: {stage}")

    pipeline = build_pipeline(models[name])

    if stage == "tuned":

        with open(
            OUTPUT_DIR / f"{name}_tuned.json",
            encoding="utf-8",
        ) as file:
            results = json.load(file)

        pipeline.set_params(**results["best_parameters"])

    return pipeline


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


# Measure predictive reliance on raw booking features.
def permutation_feature_importance(pipeline, X, y, n_repeats=5, random_state=42):
    date_columns = [
        "ArrivalDateYear",
        "ArrivalDateMonth",
        "ArrivalDateDayOfMonth",
    ]

    # Keep related calendar fields together.
    feature_groups = {"ArrivalDate": date_columns}

    feature_groups.update(
        {column: [column] for column in X.columns if column not in date_columns}
    )

    baseline_f1 = f1_score(y, pipeline.predict(X), zero_division=0)

    rng = np.random.default_rng(random_state)

    orders = [rng.permutation(len(X)) for _ in range(n_repeats)]

    rows = []

    for name, columns in feature_groups.items():
        drops = []

        for order in orders:
            X_permuted = X.copy()

            for column in columns:
                X_permuted[column] = X[column].iloc[order].array

            score = f1_score(
                y,
                pipeline.predict(X_permuted),
                zero_division=0,
            )

            drops.append(baseline_f1 - score)

        rows.append(
            {
                "feature": name,
                "mean_importance": float(np.mean(drops)),
                "std_importance": float(np.std(drops)),
                "repeat_importances": drops,
            }
        )

    importance = (
        pd.DataFrame(rows)
        .sort_values("mean_importance", ascending=False)
        .reset_index(drop=True)
    )

    return baseline_f1, importance


# Run feature importance analysis on the tuned Random Forest.
def run_feature_importance():

    X_train, y_train = load_partition("train")
    X_valid, y_valid = load_partition("validation")

    pipeline = build_configured_pipeline("rf", "tuned")

    print("Fitting tuned Random Forest...")
    pipeline.fit(X_train, y_train)

    print("Calculating permutation feature importance...")

    baseline_f1, importance = permutation_feature_importance(
        pipeline,
        X_valid,
        y_valid,
        n_repeats=5,
        random_state=42,
    )

    print(f"\nReference validation F1: {baseline_f1:.4f}")

    summary = importance.drop(columns="repeat_importances")

    print(summary.to_string(index=False))

    # Save complete experimental evidence.
    save_results(
        {
            "model": "rf",
            "stage": "tuned",
            "evaluation_partition": "validation",
            "scoring": "f1",
            "training_rows": len(X_train),
            "validation_rows": len(X_valid),
            "n_repeats": 5,
            "random_state": 42,
            "baseline_f1": float(baseline_f1),
            "grouped_features": {
                "ArrivalDate": [
                    "ArrivalDateYear",
                    "ArrivalDateMonth",
                    "ArrivalDateDayOfMonth",
                ]
            },
            "importance": importance.to_dict(orient="records"),
        },
        "rf_permutation_importance.json",
    )

    summary.to_csv(
        OUTPUT_DIR / "rf_permutation_importance.csv",
        index=False,
    )

    # Generate report-ready visualization.
    plot_data = importance.sort_values("mean_importance")

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(
        plot_data["feature"],
        plot_data["mean_importance"],
        xerr=plot_data["std_importance"],
        capsize=3,
    )

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Mean decrease in validation F1")
    ax.set_ylabel("Booking feature")
    ax.set_title("Random Forest — Permutation Feature Importance")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "rf_permutation_importance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)


# Analyze probability reliability and decision thresholds.
def run_probability_analysis():

    X_train, y_train = load_partition("train")
    X_valid, y_valid = load_partition("validation")

    pipeline = build_configured_pipeline("rf", "tuned")

    print("Fitting tuned Random Forest...")
    pipeline.fit(X_train, y_train)

    # Extract cancellation probabilities.
    positive_index = list(pipeline.classes_).index(1)

    probabilities = pipeline.predict_proba(X_valid)[:, positive_index]

    # Probability reliability.
    brier = brier_score_loss(y_valid, probabilities)

    # Compare against a constant probability reference.
    prevalence = float(y_train.mean())

    reference_brier = brier_score_loss(
        y_valid,
        np.full(len(y_valid), prevalence),
    )

    observed, predicted = calibration_curve(
        y_valid,
        probabilities,
        n_bins=10,
        strategy="uniform",
    )

    # Evaluate alternative decision thresholds.
    rows = []

    for threshold in np.arange(5, 100, 5) / 100:

        predictions = (probabilities > threshold).astype(int)

        rows.append(
            {
                "threshold": float(threshold),
                "precision": precision_score(y_valid, predictions, zero_division=0),
                "recall": recall_score(y_valid, predictions, zero_division=0),
                "f1": f1_score(y_valid, predictions, zero_division=0),
            }
        )

    results = pd.DataFrame(rows)

    default = next(row for row in rows if row["threshold"] == 0.5)

    best = max(
        rows,
        key=lambda row: (
            row["f1"],
            -abs(row["threshold"] - 0.5),
        ),
    )

    print(f"\nBrier score: {brier:.4f}")
    print(f"Reference Brier score: {reference_brier:.4f}")

    print("\nThreshold comparison:")
    print(results.to_string(index=False))

    print("\nDefault threshold:", default)
    print("Best tested threshold:", best)
    print(f"F1 improvement: {best['f1'] - default['f1']:.4f}")

    # Save numerical evidence.
    save_results(
        {
            "model": "rf",
            "stage": "tuned",
            "evaluation_partition": "validation",
            "brier_score": float(brier),
            "reference_brier_score": float(reference_brier),
            "reference_probability": prevalence,
            "calibration_bins": 10,
            "calibration_strategy": "uniform",
            "mean_predicted_probability": predicted.tolist(),
            "observed_positive_fraction": observed.tolist(),
            "default_threshold": default,
            "best_tested_threshold": best,
            "threshold_results": rows,
        },
        "rf_probability_analysis.json",
    )

    results.to_csv(
        OUTPUT_DIR / "rf_threshold_analysis.csv",
        index=False,
    )

    # Reliability diagram.
    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot([0, 1], [0, 1], "--", label="Perfect calibration")
    ax.plot(predicted, observed, "o-", label="Random Forest")

    ax.set(
        xlabel="Mean predicted cancellation probability",
        ylabel="Observed cancellation frequency",
        title="Random Forest — Reliability Diagram",
        xlim=(0, 1),
        ylim=(0, 1),
    )

    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "rf_calibration_curve.png",
        dpi=300,
    )

    plt.close(fig)

    # Threshold-performance curves.
    fig, ax = plt.subplots(figsize=(9, 6))

    for metric in ["precision", "recall", "f1"]:
        ax.plot(
            results["threshold"],
            results[metric],
            label=metric.upper(),
        )

    ax.axvline(
        0.5,
        linestyle="--",
        color="gray",
        label="Default threshold",
    )

    ax.axvline(
        best["threshold"],
        linestyle=":",
        color="black",
        label="Best tested threshold",
    )

    ax.set(
        xlabel="Decision threshold",
        ylabel="Score",
        title="Random Forest — Threshold Analysis",
        ylim=(0, 1.05),
    )

    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "rf_threshold_analysis.png",
        dpi=300,
    )

    plt.close(fig)


# Evaluate classification errors across booking segments.
def run_error_analysis():

    X_train, y_train = load_partition("train")
    X_valid, y_valid = load_partition("validation")

    pipeline = build_configured_pipeline("rf", "tuned")

    print("Fitting tuned Random Forest...")
    pipeline.fit(X_train, y_train)

    positive_index = list(pipeline.classes_).index(1)
    probabilities = pipeline.predict_proba(X_valid)[:, positive_index]

    # Define analysis segments.
    segments = {
        "Overall": pd.Series("All bookings", index=X_valid.index),
        "MarketSegment": X_valid["MarketSegment"],
        "CustomerType": X_valid["CustomerType"],
        "LeadTime": pd.cut(
            X_valid["LeadTime"],
            bins=[-np.inf, 7, 30, 90, 180, np.inf],
            labels=["0-7", "8-30", "31-90", "91-180", "181+"],
        ),
    }

    # Undefined metrics remain unavailable.
    def ratio(a, b):
        return float(a / b) if b else None

    rows = []

    for threshold in (0.50, 0.40):

        predictions = (probabilities > threshold).astype(int)

        for dimension, values in segments.items():

            data = pd.DataFrame(
                {
                    "segment": values.astype("string").fillna("Missing").to_numpy(),
                    "actual": y_valid.to_numpy(),
                    "predicted": predictions,
                }
            )

            for segment, group in data.groupby("segment"):

                tn, fp, fn, tp = map(
                    int,
                    confusion_matrix(
                        group["actual"],
                        group["predicted"],
                        labels=[0, 1],
                    ).ravel(),
                )

                rows.append(
                    {
                        "threshold": threshold,
                        "dimension": dimension,
                        "segment": str(segment),
                        "samples": len(group),
                        "cancellations": tp + fn,
                        "prevalence": ratio(tp + fn, len(group)),
                        "tn": tn,
                        "fp": fp,
                        "fn": fn,
                        "tp": tp,
                        "precision": ratio(tp, tp + fp),
                        "recall": ratio(tp, tp + fn),
                        "f1": ratio(2 * tp, 2 * tp + fp + fn),
                        "fpr": ratio(fp, fp + tn),
                    }
                )

    results = pd.DataFrame(rows)

    # Verify that no validation bookings were lost.
    counts = results.groupby(["threshold", "dimension"])["samples"].sum()

    if not counts.eq(len(y_valid)).all():
        raise ValueError("Incomplete segment coverage.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        OUTPUT_DIR / "rf_error_analysis.csv",
        index=False,
    )

    print("\nBooking-segment error analysis:")

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nSegment coverage verification: PASS")
    print("Results saved to rf_error_analysis.csv")


# Assess the stability of the proposed decision threshold.
def run_threshold_stability():

    X, y = load_partition("train")
    groups = load_training_groups()
    splits = create_cv_splits(X, y, groups)

    thresholds = (0.50, 0.40)
    rows = []
    scored = np.zeros(len(y), dtype=int)

    for fold, (train_idx, valid_idx) in enumerate(splits, 1):

        print(f"Evaluating fold {fold}/{len(splits)}...")

        # Verify group isolation.
        if set(groups.iloc[train_idx]) & set(groups.iloc[valid_idx]):
            raise ValueError("Group leakage detected.")

        scored[valid_idx] += 1

        pipeline = build_configured_pipeline("rf", "tuned")

        pipeline.fit(
            X.iloc[train_idx],
            y.iloc[train_idx],
        )

        actual = y.iloc[valid_idx]

        positive_index = list(pipeline.classes_).index(1)

        probabilities = pipeline.predict_proba(X.iloc[valid_idx])[:, positive_index]

        # Compare both thresholds using identical probabilities.
        for threshold in thresholds:

            predictions = (probabilities > threshold).astype(int)

            tn, fp, fn, tp = map(
                int,
                confusion_matrix(actual, predictions, labels=[0, 1]).ravel(),
            )

            rows.append(
                {
                    "fold": fold,
                    "threshold": threshold,
                    "accuracy": accuracy_score(actual, predictions),
                    "precision": precision_score(actual, predictions, zero_division=0),
                    "recall": recall_score(actual, predictions, zero_division=0),
                    "f1": f1_score(actual, predictions, zero_division=0),
                    "fpr": fp / (fp + tn),
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                }
            )

    # Verify complete out-of-fold evaluation.
    if not np.all(scored == 1):
        raise ValueError("Invalid CV evaluation coverage.")

    results = pd.DataFrame(rows)

    print("\nFold-level results:")
    print(results.to_string(index=False))

    # Calculate mean performance and variability.
    summary = (
        results.groupby("threshold")
        .agg(
            mean_f1=("f1", "mean"),
            std_f1=("f1", lambda x: np.std(x, ddof=0)),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_accuracy=("accuracy", "mean"),
            mean_fpr=("fpr", "mean"),
        )
        .reset_index()
    )

    print("\nCross-validation summary:")
    print(summary.to_string(index=False))

    # Paired F1 comparison.
    paired = results.pivot(index="fold", columns="threshold", values="f1")

    improvement = paired[0.40] - paired[0.50]
    improved_folds = int((improvement > 0).sum())

    print("\nF1 improvement per fold:")
    print(improvement.to_string())

    print(f"\nMean F1 improvement: {improvement.mean():.6f}")
    print(f"Improved folds: {improved_folds}/{len(splits)}")

    # Compare against the original tuned CV experiment.
    with open(
        OUTPUT_DIR / "rf_tuned_cv.json",
        encoding="utf-8",
    ) as file:
        previous = json.load(file)

    previous_scores = np.array(previous["f1"]["fold_scores"])
    current_scores = paired[0.50].to_numpy()

    reproduced = bool(
        np.allclose(
            previous_scores,
            current_scores,
            atol=1e-8,
            rtol=0,
        )
    )

    print("\nOriginal CV reproduction:", "PASS" if reproduced else "FAIL")

    print("Group isolation and CV coverage: PASS")

    # Save experimental evidence.
    save_results(
        {
            "model": "rf",
            "stage": "tuned",
            "evaluation": "grouped_training_cv",
            "n_splits": len(splits),
            "random_state": 42,
            "thresholds": list(thresholds),
            "fold_results": rows,
            "summary": summary.to_dict(orient="records"),
            "f1_improvements": improvement.tolist(),
            "mean_f1_improvement": float(improvement.mean()),
            "improved_folds": improved_folds,
            "original_cv_reproduced": reproduced,
            "coverage_verified": True,
        },
        "rf_threshold_stability.json",
    )

    results.to_csv(
        OUTPUT_DIR / "rf_threshold_stability.csv",
        index=False,
    )


# Freeze configurations before accessing the final test set.
def freeze_configuration():

    from importlib.metadata import version

    filename = "final_configuration.json"

    if (OUTPUT_DIR / filename).exists():
        raise FileExistsError("Classification configuration is already frozen.")

    configurations = []

    # Freeze all six classification configurations.
    for name in get_baseline_models():

        for stage in ("baseline", "tuned"):

            pipeline = build_configured_pipeline(name, stage)

            cv_filename = (
                f"{name}_cv.json" if stage == "baseline" else f"{name}_tuned_cv.json"
            )

            with open(
                OUTPUT_DIR / cv_filename,
                encoding="utf-8",
            ) as file:
                cv = json.load(file)

            with open(
                OUTPUT_DIR / f"{name}_{stage}.json",
                encoding="utf-8",
            ) as file:
                validation = json.load(file)

            configurations.append(
                {
                    "model": name,
                    "stage": stage,
                    "model_parameters": pipeline.named_steps["model"].get_params(
                        deep=False
                    ),
                    "threshold": 0.50,
                    "cv_f1_mean": cv["f1"]["mean"],
                    "cv_f1_std": cv["f1"]["std"],
                    "validation_f1": validation["f1"],
                    "validation_roc_auc": validation["roc_auc"],
                }
            )

    # Verify the selected classifier against development results.
    best = max(
        configurations,
        key=lambda c: (
            c["cv_f1_mean"],
            c["validation_f1"],
        ),
    )

    if (best["model"], best["stage"]) != ("rf", "tuned"):
        raise ValueError("Unexpected model selection result.")

    with open(
        OUTPUT_DIR / "rf_threshold_stability.json",
        encoding="utf-8",
    ) as file:
        stability = json.load(file)

    if not (stability["original_cv_reproduced"] and stability["coverage_verified"]):
        raise ValueError("Threshold stability verification failed.")

    with open(
        ROOT / "artifacts" / "split" / "metadata.json",
        encoding="utf-8",
    ) as file:
        split_metadata = json.load(file)

    configuration = {
        "status": "frozen",
        "target": "IsCanceled",
        "positive_class": 1,
        "raw_features": list(RAW_INPUTS),
        "preprocessing": {
            "task": "classification",
            "scaled": True,
        },
        "selection_criterion": (
            "Highest mean grouped CV F1, " "validation F1 as tie-breaker"
        ),
        "selected_configuration": best,
        "comparison_configurations": configurations,
        "threshold_decision": {
            "selected": 0.50,
            "alternative": 0.40,
            "mean_cv_f1_improvement": stability["mean_f1_improvement"],
            "improved_folds": stability["improved_folds"],
            "reason": (
                "Marginal F1 improvement does not justify "
                "the increased false positive rate and "
                "reduced precision and accuracy."
            ),
        },
        "dataset": {
            "source_sha256": split_metadata["source_sha256"],
            "assignments_sha256": split_metadata["assignments_sha256"],
            "partition_rows": split_metadata["rows"],
        },
        "environment": {
            package: version(package)
            for package in (
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "joblib",
            )
        },
        "final_evaluation": {
            "fit_partitions": ["train", "validation"],
            "evaluation_partition": "test",
            "evaluate_all_configurations": True,
            "further_model_selection": False,
        },
    }

    save_results(configuration, filename)

    print("\nFinal classification configuration:")
    print(json.dumps(best, indent=4))

    print("\nFrozen configurations:", len(configurations))
    print("Selected threshold: 0.50")
    print("Configuration freeze: PASS")
    print("Saved to:", OUTPUT_DIR / filename)


# Fit frozen configurations and evaluate the reserved test set.
def run_final_evaluation():

    from importlib.metadata import version
    from joblib import dump
    from .data import sha256

    freeze_path = OUTPUT_DIR / "final_configuration.json"
    results_path = OUTPUT_DIR / "final_test_results.json"

    if results_path.exists():
        raise FileExistsError("Final evaluation already completed.")

    with open(freeze_path, encoding="utf-8") as file:
        config = json.load(file)

    # Verify the frozen configuration.
    if config["status"] != "frozen":
        raise ValueError("Configuration is not frozen.")

    if config["raw_features"] != list(RAW_INPUTS):
        raise ValueError("Input features have changed.")

    # Verify the dataset and split fingerprints.
    dataset = config["dataset"]

    assignments_path = ROOT / "artifacts/split/assignments.csv"

    if sha256(assignments_path) != dataset["assignments_sha256"]:
        raise ValueError("Split assignments have changed.")

    if sha256(ROOT / "data/raw/H2.csv") != dataset["source_sha256"]:
        raise ValueError("Source dataset has changed.")

    for package, expected in config["environment"].items():
        if version(package) != expected:
            raise ValueError(f"Environment mismatch: {package}")

    # Combine training and validation for final fitting.
    X_train, y_train = load_partition("train")
    X_valid, y_valid = load_partition("validation")

    X_fit = pd.concat([X_train, X_valid], ignore_index=True)
    y_fit = pd.concat([y_train, y_valid], ignore_index=True)

    expected_rows = dataset["partition_rows"]

    if (
        len(X_train) != expected_rows["train"]
        or len(X_valid) != expected_rows["validation"]
    ):
        raise ValueError("Development partition size mismatch.")

    # Access the reserved test partition.
    test = pd.read_csv(ROOT / "data/holdout/test.csv")

    assignments = pd.read_csv(assignments_path)

    expected_ids = assignments.loc[
        assignments["partition"] == "test",
        "source_row_id",
    ]

    if (
        len(test) != expected_rows["test"]
        or test["source_row_id"].duplicated().any()
        or set(test["source_row_id"]) != set(expected_ids)
    ):
        raise ValueError("Test partition membership mismatch.")

    X_test = test[RAW_INPUTS]
    y_test = test["IsCanceled"].astype(int)

    print("Final fitting samples:", len(X_fit))
    print("Held-out test samples:", len(X_test))

    selected = config["selected_configuration"]

    results = []
    fig, ax = plt.subplots(figsize=(8, 6))

    # Evaluate every frozen configuration.
    for entry in config["comparison_configurations"]:

        name = entry["model"]
        stage = entry["stage"]
        threshold = entry["threshold"]

        print(f"\nFitting {name.upper()} - {stage}...")

        model = get_baseline_models()[name]
        model.set_params(**entry["model_parameters"])

        pipeline = build_pipeline(model)
        pipeline.fit(X_fit, y_fit)

        positive_index = list(pipeline.classes_).index(1)

        probabilities = pipeline.predict_proba(X_test)[:, positive_index]

        predictions = (probabilities > threshold).astype(int)

        metrics = {
            "model": name,
            "stage": stage,
            "threshold": threshold,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities),
            "confusion_matrix": confusion_matrix(
                y_test, predictions, labels=[0, 1]
            ).tolist(),
        }

        results.append(metrics)

        print(json.dumps(metrics, indent=4))

        RocCurveDisplay.from_predictions(
            y_test,
            probabilities,
            name=f"{name.upper()} ({stage})",
            ax=ax,
        )

        # Save only the previously selected deployment pipeline.
        if name == selected["model"] and stage == selected["stage"]:
            artifact_dir = ROOT / "artifacts/classification"
            artifact_dir.mkdir(parents=True, exist_ok=True)

            dump(
                pipeline,
                artifact_dir / "final_pipeline.joblib",
            )

    # Save the final ROC comparison.
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_title("Classification ROC Curves - Held-out Test")
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "final_test_roc.png",
        dpi=300,
    )

    plt.close(fig)

    # Save final evaluation evidence.
    save_results(
        {
            "configuration_sha256": sha256(freeze_path),
            "fit_partitions": ["train", "validation"],
            "evaluation_partition": "test",
            "fit_samples": len(X_fit),
            "test_samples": len(X_test),
            "selected_model": selected["model"],
            "selected_stage": selected["stage"],
            "selected_threshold": selected["threshold"],
            "results": results,
        },
        "final_test_results.json",
    )

    summary = pd.DataFrame(results).drop(columns=["confusion_matrix"])

    print("\nFinal held-out test results:")
    print(summary.to_string(index=False))

    print("\nFinal evaluation: COMPLETE")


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
            "feature-importance",
            "probability-analysis",
            "error-analysis",
            "threshold-stability",
            "freeze",
            "final-test",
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
    elif args.command == "feature-importance":
        run_feature_importance()
    elif args.command == "probability-analysis":
        run_probability_analysis()
    elif args.command == "error-analysis":
        run_error_analysis()
    elif args.command == "threshold-stability":
        run_threshold_stability()
    elif args.command == "freeze":
        freeze_configuration()
    elif args.command == "final-test":
        run_final_evaluation()


if __name__ == "__main__":
    main()
