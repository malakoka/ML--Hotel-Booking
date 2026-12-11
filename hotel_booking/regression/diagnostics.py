"""Training-only data checks and final ADR regression diagnostics."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import ROOT, load_partition, read_records, scores, target
from .comparison import dataset_fingerprints, digest, load_pipeline, read_selection, run_paths, write_json
from ..data import ARTICLE_URL, MONTHS, NUMERIC, SCHEMA, canonicalize, quality_flags
from ..preprocessing import EXCLUSIONS, RAW_INPUTS

LATE_INPUTS = {
    "IsCanceled", "ReservationStatus", "ReservationStatusDate", "AssignedRoomType",
    "BookingChanges", "DepositType", "DaysInWaitingList",
}
UNCERTAIN_INPUTS = {"Country", "RequiredCarParkingSpaces", "TotalOfSpecialRequests"}
CALENDAR_INPUTS = {"ArrivalDateMonth", "ArrivalDateDayOfMonth"}


def feature_audit():
    rows = []
    for name, (kind, meaning) in SCHEMA.items():
        if name == "ADR":
            decision, timing, risk = "Target", "Recorded rate", "Direct target"
        elif name in LATE_INPUTS:
            decision, timing, risk = "Exclude", "Later or outcome-dependent", "Post-booking information"
        elif name in UNCERTAIN_INPUTS:
            decision, timing, risk = "Exclude", "Unverified at booking", "May be recorded or revised later"
        elif name in EXCLUSIONS:
            decision, timing, risk = "Exclude", "Planned calendar", "Redundant with the date used by the model"
        elif name == "Company":
            decision, timing, risk = "Derive HasCompany", "If company affiliation is known at booking", "Later payer assignment"
        elif name in CALENDAR_INPUTS:
            decision, timing, risk = "Derive cyclical calendar fields", "Planned arrival date", "Later amendments"
        else:
            decision, timing, risk = "Include", "Assumed known at booking", "Later amendments or metadata assignment"
        reason = EXCLUSIONS.get(name, {
            "ADR": "Recorded nightly rate predicted as a continuous outcome.",
            "ArrivalDateMonth": "Cyclical encodings preserve the December to January boundary.",
            "ArrivalDateDayOfMonth": "Used with year and month to derive the planned weekday.",
            "Company": "Retain company affiliation without high-cardinality company IDs.",
            "Agent": "Encode agency as a category. The absence of an agency is a valid value.",
        }.get(name, "Team booking-time whitelist and shared feature schema."))
        rows.append({"column": name, "type": kind, "meaning": meaning, "decision": decision,
                     "availability": timing, "reason": reason, "potential_leakage": risk})
    return pd.DataFrame(rows)


def training_audit(root=ROOT, name="study"):
    """Write feature decisions and plots from the training partition only."""
    root = Path(root)
    output, _ = run_paths(root, name)
    metadata = json.loads((root / "artifacts/split/metadata.json").read_text(encoding="utf-8"))
    source_digest = digest(root / "data/raw/H2.csv")
    if source_digest != metadata["source_sha256"]:
        raise ValueError("H2.csv differs from the source used to create the team's split.")
    output.mkdir(parents=True, exist_ok=True)
    records, _ = load_partition(root, "train")
    data = canonicalize(records[list(SCHEMA)])
    adr = data["ADR"]
    flags = quality_flags(data)
    features = feature_audit()
    features.to_csv(output / "feature_audit.csv", index=False)
    pd.DataFrame({"column": data.columns, "dtype": data.dtypes.astype(str).values,
                  "missing": data.isna().sum().values, "unique": data.nunique().values}).to_csv(
                      output / "training_columns.csv", index=False)
    numerical = data[NUMERIC]
    numeric_summary = numerical.describe().T.assign(skew=numerical.skew())
    iqr = numeric_summary["75%"] - numeric_summary["25%"]
    lower, upper = numeric_summary["25%"] - 1.5 * iqr, numeric_summary["75%"] + 1.5 * iqr
    numeric_summary["outside_iqr_limits"] = (numerical.lt(lower) | numerical.gt(upper)).sum()
    numeric_summary.to_csv(output / "training_numeric_summary.csv")
    correlation = data[NUMERIC].corr()
    correlation.to_csv(output / "training_correlations.csv")
    for column in data.columns.difference(NUMERIC, sort=False):
        data[column].value_counts(dropna=False).rename("count").to_csv(
            output / f"training_counts_{column}.csv", header=True)

    q1, q3 = adr.quantile([0.25, 0.75])
    limits = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    summary = {
        "training_rows": len(data), "original_columns": len(SCHEMA),
        "h2_source_sha256": source_digest, "partition_rows": metadata["rows"],
        "duplicate_full_records_beyond_first": int(data.duplicated().sum()),
        "adr": {"min": float(adr.min()), "median": float(adr.median()), "max": float(adr.max()),
                "skew": float(adr.skew()), "zero": int(adr.eq(0).sum()),
                "iqr_limits": [float(value) for value in limits],
                "outside_iqr_limits": int((adr.lt(limits[0]) | adr.gt(limits[1])).sum())},
        "quality_flags": {key: int(value) for key, value in flags.sum().items()},
        "source": ARTICLE_URL,
    }
    write_json(output / "training_audit.json", summary)
    training_plots(data, correlation, output)
    return summary


def training_plots(data, correlation, output):
    adr = data["ADR"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    percentile = adr.quantile(.99)
    axes[0].hist(adr[adr.le(percentile)], bins=40, color="#277087")
    axes[0].set(xlabel="ADR (through the 99th percentile)", ylabel="Training bookings")
    axes[1].boxplot(adr, orientation="horizontal", flierprops={"markersize": 2})
    axes[1].set(xlabel="ADR (full training range)", yticks=[])
    fig.savefig(output / "training_adr.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6.6), layout="constrained")
    heatmap = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    positions = np.arange(len(correlation))
    ax.set(xticks=positions, yticks=positions, yticklabels=correlation.index)
    ax.set_xticklabels(correlation.columns, rotation=70, ha="right", fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    fig.colorbar(heatmap, ax=ax, label="Pearson correlation")
    fig.savefig(output / "training_correlations.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
    illustrative = data.assign(Guests=data[["Adults", "Children", "Babies"]].sum(axis=1, min_count=3),
                               Nights=data["StaysInWeekendNights"] + data["StaysInWeekNights"],
                               LeadTimeBand=pd.cut(data["LeadTime"], [-1, 7, 30, 90, 180, np.inf]))
    for ax, field in zip(axes.flat, ("LeadTimeBand", "ArrivalDateMonth", "ReservedRoomType",
                                    "MarketSegment", "Guests", "Nights")):
        grouped = illustrative.groupby(field, observed=True)["ADR"].median()
        if field == "ArrivalDateMonth":
            grouped = grouped.reindex(MONTHS.keys()).dropna()
        if field in ("Guests", "Nights"):
            ax.scatter(grouped.index, grouped, color="#277087")
        else:
            positions = np.arange(len(grouped))
            ax.scatter(positions, grouped, color="#277087")
            ax.set_xticks(positions, grouped.index.astype(str), rotation=35, ha="right", fontsize=7)
        ax.set(ylabel="Median training ADR", xlabel=field)
    fig.savefig(output / "training_adr_relationships.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for ax, field in zip(axes.flat, ("LeadTime", "Nights", "Guests", "Agent",
                                    "MarketSegment", "ReservedRoomType")):
        if field in ("LeadTime", "Nights", "Guests"):
            ax.hist(illustrative[field].dropna(), bins=35, log=True, color="#277087")
        else:
            top = data[field].fillna("Unknown").value_counts().head(10)
            ax.bar(np.arange(len(top)), top, color="#277087")
            ax.set_yscale("log")
            ax.set_xticks(np.arange(len(top)), top.index, rotation=35, ha="right")
        ax.set(xlabel=field, ylabel="Training bookings (log scale)")
    fig.savefig(output / "training_input_distributions.png", dpi=150)
    plt.close(fig)


def residual_plots(actual, predicted, row, output):
    residual = actual - predicted
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    axes[0].scatter(actual, predicted, color="#267087", alpha=.22, s=6)
    bounds = (min(actual.min(), predicted.min()), max(actual.max(), predicted.max()))
    axes[0].plot(bounds, bounds, ls="--", color="#444444")
    axes[0].set(xlabel="Recorded ADR", ylabel="Predicted ADR")
    axes[1].scatter(predicted, residual, color="#267087", alpha=.22, s=6)
    axes[1].axhline(0, color="#444444", ls="--")
    axes[1].set(xlabel="Predicted ADR", ylabel="Recorded minus predicted ADR")
    axes[2].hist(residual, bins=80, color="#267087", log=True)
    axes[2].set(xlabel="Residual", ylabel="Test bookings (log scale)")
    fig.suptitle(row["id"].replace("__", " ").replace("_", " "))
    fig.savefig(output / f"diagnostics_{row['id']}.png", dpi=150)
    plt.close(fig)
    bands = pd.DataFrame({"predicted": predicted, "residual": residual})
    bands["prediction_band"] = pd.qcut(bands["predicted"], 4, duplicates="drop")
    bands["squared_error"] = bands["residual"] ** 2
    return bands.groupby("prediction_band", observed=True).agg(
        bookings=("residual", "size"), mean_residual=("residual", "mean"),
        residual_std=("residual", "std"), mse=("squared_error", "mean"),
    ).reset_index()


def linear_plots(artifacts, by_id, output):
    pipeline = load_pipeline(artifacts, by_id["linear_regression__baseline"])
    names = pipeline.named_steps["preprocessing"].named_steps["columns"].get_feature_names_out()
    coefficient = pipeline.named_steps["model"].coef_
    pd.DataFrame({"feature": names, "coefficient": coefficient}).to_csv(
        output / "linear_coefficients.csv", index=False)
    largest = np.argsort(np.abs(coefficient))[-15:]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.barh(names[largest], coefficient[largest],
            color=np.where(coefficient[largest] < 0, "#a84b3a", "#277087"))
    ax.set(xlabel="Change in predicted ADR per transformed unit",
           title="Linear baseline: largest absolute coefficients")
    fig.savefig(output / "linear_coefficients.png", dpi=150)
    plt.close(fig)

    component = load_pipeline(artifacts, by_id["linear_regression__pca"]).named_steps["pca"]
    variance = pd.DataFrame({"component": np.arange(1, component.n_components_ + 1),
                             "explained_variance": component.explained_variance_ratio_})
    variance["cumulative"] = variance["explained_variance"].cumsum()
    variance.to_csv(output / "linear_pca_variance.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    ax.plot(variance["component"], variance["cumulative"], color="#277087")
    ax.axhline(.95, color="#444444", ls="--")
    ax.set(xlabel="Retained components", ylabel="Cumulative explained variance")
    fig.savefig(output / "linear_pca_variance.png", dpi=150)
    plt.close(fig)
    return float(pipeline.named_steps["model"].intercept_), float(variance["cumulative"].iloc[-1])


def evaluate_study(root=ROOT, name="study"):
    """Evaluate all frozen configurations in one pass without choosing a new model."""
    root = Path(root)
    output, artifacts, selection = read_selection(root, name)
    result_path = output / "final_test.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    if dataset_fingerprints(root) != selection["dataset_sha256"]:
        raise ValueError("The shared split or development files differ from the frozen run.")
    records, provenance = load_partition(root, "test")
    x, y = records[RAW_INPUTS], target(records)
    tests = []
    for row in selection["models"]:
        with threadpool_limits(limits=2):
            predicted = load_pipeline(artifacts, row).predict(x)
        errors = y - predicted
        metrics = scores(y, predicted)
        tests.append({"id": row["id"], **{f"test_{key}": value for key, value in metrics.items()},
                      "test_mean_residual": float(errors.mean()),
                      "test_negative_predictions": int(np.sum(predicted < 0))})
        if row["id"] in {selection["selected"], "linear_regression__baseline"}:
            bands = residual_plots(y, predicted, row, output)
            bands.to_csv(output / f"residual_bands_{row['id']}.csv", index=False)
        if row["id"] == selection["selected"]:
            predictions = pd.DataFrame({"source_row_id": records["source_row_id"], "actual_ADR": y,
                                        "predicted_ADR": predicted, "residual": errors,
                                        "absolute_error": np.abs(errors)})
            predictions.to_csv(output / "selected_test_predictions.csv", index=False)
            predictions.nlargest(15, "absolute_error").to_csv(output / "largest_test_errors.csv", index=False)
    by_id = {row["id"]: row for row in selection["models"]}
    intercept, explained = linear_plots(artifacts, by_id, output)
    joined = pd.read_csv(output / "development.csv").merge(pd.DataFrame(tests), on="id",
                                                           validate="one_to_one")
    joined.to_csv(output / "comparison.csv", index=False)
    plot_comparison(joined, output)
    result = {"selected": selection["selected"], "test_rows": len(y), "test_provenance": provenance,
              "linear_baseline_intercept": intercept, "linear_pca_explained_variance": explained,
              "models": tests}
    write_report(output, selection, result, joined)
    write_json(result_path, result)
    return result


def plot_comparison(table, output):
    fig, ax = plt.subplots(figsize=(8.7, 4.1), layout="constrained")
    position = np.arange(len(table))
    ax.barh(position - .18, table["cv_RMSE"], height=.34, label="Grouped CV", color="#527589")
    ax.barh(position + .18, table["test_RMSE"], height=.34, label="Final test", color="#b67140")
    labels = table["id"].str.replace("__", " ", regex=False).str.replace("_", " ", regex=False)
    ax.set(yticks=position, yticklabels=labels, xlabel="RMSE in ADR units")
    ax.invert_yaxis()
    ax.legend()
    fig.savefig(output / "model_comparison.png", dpi=150)
    plt.close(fig)


def write_report(output, selection, final, table):
    selected = table.set_index("id").loc[selection["selected"]]
    baseline = table.set_index("id").loc["linear_regression__baseline"]
    pca = table.set_index("id").loc["linear_regression__pca"]
    labels = {"linear_regression": "Linear Regression", "catboost": "CatBoost",
              "random_forest": "Random Forest", "decision_tree": "Decision Tree"}
    lines = [
        "# H2 Average Daily Rate regression results",
        "",
        f"Used {selection['training_rows']:,} training and {selection['validation_rows']:,} validation bookings, "
        f"then evaluated all frozen configurations on {final['test_rows']:,} test bookings.",
        "Selection used mean RMSE on the same five group-disjoint training folds. The separate "
        "validation and test scores show performance outside those folds.",
        "",
        "| Model | Configuration | CV RMSE | Validation RMSE | Test MAE | Test MSE | Test RMSE | Test R² |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table.to_dict("records"):
        lines.append(f"| {labels[row['model']]} | {row['stage']} | {row['cv_RMSE']:.2f} "
                     f"| {row['validation_RMSE']:.2f} | {row['test_MAE']:.2f} "
                     f"| {row['test_MSE']:.2f} | {row['test_RMSE']:.2f} | {row['test_R2']:.3f} |")
    best_test = table.loc[table["test_RMSE"].idxmin()]
    lines.extend([
        "",
        f"The deployment choice is **{labels[selected['model']]} ({selected['stage']})** "
        f"with CV RMSE {selected['cv_RMSE']:.2f}. Its test RMSE is {selected['test_RMSE']:.2f}. "
        f"The mean test residual (actual minus predicted ADR) is {selected['test_mean_residual']:.2f}.",
        f"{labels[best_test['model']]} ({best_test['stage']}) had the lowest observed test RMSE "
        f"at {best_test['test_RMSE']:.2f}. The deployment choice was frozen before looking at the test results.",
        f"The independent PCA comparison retained {int(pca['features'])} components and "
        f"{final['linear_pca_explained_variance']:.2%} of training variance. Its CV RMSE was "
        f"{pca['cv_RMSE']:.2f} versus {baseline['cv_RMSE']:.2f} for the original linear baseline.",
        "",
        "## Tuning results",
        "",
    ])
    for model, group in table[table["stage"] != "pca"].groupby("model", sort=False):
        measured = group.set_index("stage")
        base = measured.loc["baseline"]
        tuned = measured.loc["tuned"]
        difference = tuned["cv_RMSE"] - base["cv_RMSE"]
        direction = "an increase" if difference > 0 else "a reduction"
        lines.append(f"- {labels[model]} moved from CV RMSE {base['cv_RMSE']:.2f} to "
                     f"{tuned['cv_RMSE']:.2f}, {direction} of {abs(difference):.2f}. "
                     f"The search took {tuned['tuning_seconds']:.1f} seconds.")
    bands = pd.read_csv(output / f"residual_bands_{selection['selected']}.csv")
    narrowest = bands.loc[bands["residual_std"].idxmin()]
    widest = bands.loc[bands["residual_std"].idxmax()]
    extreme = pd.read_csv(output / "largest_test_errors.csv").iloc[0]
    predictions = pd.read_csv(output / "selected_test_predictions.csv")
    pairs = (
        predictions.assign(squared_error=predictions["residual"] ** 2)
        .groupby(["actual_ADR", "predicted_ADR"], as_index=False)
        .agg(bookings=("residual", "size"), squared_error=("squared_error", "sum"))
    )
    largest_pair = pairs.loc[pairs["squared_error"].idxmax()]
    share = largest_pair["squared_error"] / pairs["squared_error"].sum()
    lines.extend([
        "",
        "## Error diagnostics",
        "",
        f"Residual standard deviation ranges from {narrowest['residual_std']:.2f} "
        f"to {widest['residual_std']:.2f} across predicted-rate quartiles. The widest "
        f"spread is in {widest['prediction_band']}. The largest test error for the "
        f"selected model is {extreme['absolute_error']:.2f} ADR units.",
        f"A set of {int(largest_pair['bookings'])} test bookings with recorded ADR "
        f"{largest_pair['actual_ADR']:.2f} and predicted ADR {largest_pair['predicted_ADR']:.2f} "
        f"accounts for {share:.1%} of the selected model's squared test error.",
        f"The deployed configuration produced {int(selected['test_negative_predictions'])} "
        f"negative predictions. The linear baseline produced {int(baseline['test_negative_predictions'])}. "
        "The reported metrics use the models' original predictions.",
        f"The fitted linear baseline intercept is {final['linear_baseline_intercept']:.3f}. "
        "Interpret the coefficients in the transformed feature space, bearing in mind dependencies "
        "between indicator columns and correlated booking information.",
        "",
        "The figures and tables in this directory include per-fold search results, absolute errors, "
        "coefficient estimates, residuals and explained variance. The experiment methods and "
        "leakage decisions are described in the [ADR regression guide](../../../docs/regression.md).",
        "",
    ])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def predict_bookings(path, root=ROOT, name="study", model=None):
    """Predict ADR in input row order from a verified saved model."""
    _, artifacts, selection = read_selection(root, name)
    choice = model or selection["selected"]
    by_id = {row["id"]: row for row in selection["models"]}
    if choice.startswith("knn__"):
        from .nearest_neighbors import read_knn_selection

        _, artifacts, supplementary = read_knn_selection(root, name)
        by_id = {row["id"]: row for row in supplementary["models"]}
    if choice not in by_id:
        raise ValueError(f"Unknown saved model {choice!r}. Available: {', '.join(by_id)}")
    records = read_records(path)
    missing = [column for column in RAW_INPUTS if column not in records]
    if missing:
        raise ValueError(f"Missing booking columns: {', '.join(missing)}")
    if records.empty:
        raise ValueError("Provide at least one booking.")
    predicted = load_pipeline(artifacts, by_id[choice]).predict(records[RAW_INPUTS])
    result = pd.DataFrame({"predicted_ADR": predicted})
    if "source_row_id" in records:
        result.insert(0, "source_row_id", records["source_row_id"])
    return result
