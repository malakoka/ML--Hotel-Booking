"""Project entry points for the ADR comparison and saved-model inference."""

import json
from pathlib import Path

from . import ROOT


def configure(parser):
    parser.add_argument("--run", default="study", help="Name for the reports and fitted models")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("inspect", help="Read only the training partition and show the OLS setup")
    commands.add_parser("audit", help="Export the feature audit and training data summaries")
    commands.add_parser("train", help="Run grouped model screening, baselines, tuning and PCA")
    commands.add_parser("evaluate", help="Evaluate the frozen run on the shared final test set")
    commands.add_parser("train-knn", help="Tune KNN on the original study's grouped folds")
    commands.add_parser("evaluate-knn", help="Score the frozen KNN supplement on the shared test set")
    commands.add_parser("compare", help="Show the development and available final test results")
    restore = commands.add_parser("restore", help="Recreate a saved pipeline from its frozen settings")
    restore.add_argument("--model", help="Saved configuration ID. Defaults to the frozen deployment choice")
    predict = commands.add_parser("predict", help="Load a saved model and predict ADR from a CSV")
    predict.add_argument("--input", type=Path, required=True, help="CSV with the original booking columns")
    predict.add_argument("--output", type=Path, help="Write predictions to a new CSV")
    predict.add_argument("--model", help="Saved configuration ID. Defaults to the frozen deployment choice")


def dispatch(args, root=ROOT):
    from .comparison import read_selection, train_study

    if args.action == "inspect":
        from .linear_regression import main as inspect
        inspect(["--root", str(root)])
        return
    if args.action == "train":
        train_study(root, args.run)
        return

    if args.action == "train-knn":
        from .nearest_neighbors import train_knn

        study = train_knn(root, args.run)
        print(f"KNN baseline and tuned configurations saved. Deployment choice: {study['deployment_choice']}.")
        return
    if args.action == "evaluate-knn":
        from .nearest_neighbors import evaluate_knn

        print(json.dumps(evaluate_knn(root, args.run), indent=2))
        return

    if args.action == "restore":
        from .model_restore import restore_model

        print(f"Saved pipeline available at {restore_model(root, args.run, args.model)}.")
        return

    if args.action == "predict":
        from .regression_core import predict_bookings

        if args.output and args.output.exists():
            raise ValueError("Choose a new output path for the predictions.")
        predictions = predict_bookings(args.input, root, args.run, args.model)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8", newline="") as handle:
                predictions.to_csv(handle, index=False)
            print(f"Wrote {len(predictions)} ADR predictions to {args.output}.")
        else:
            print(predictions.to_csv(index=False, lineterminator="\n"), end="")
        return

    if args.action in {"audit", "evaluate"}:
        from .diagnostics import evaluate_study, training_audit

        result = training_audit(root, args.run) if args.action == "audit" else evaluate_study(root, args.run)
        print(json.dumps(result, indent=2))
    else:
        import pandas as pd

        output, _, selection = read_selection(root, args.run)
        result = output / "comparison.csv"
        table = pd.read_csv(result if result.exists() else output / "development.csv")
        knn_output = output / "knn"
        if (knn_output / "selection.json").exists():
            knn_result = knn_output / "comparison.csv"
            knn = pd.read_csv(knn_result if knn_result.exists() else knn_output / "development.csv")
            table = pd.concat([table, knn], ignore_index=True)
        columns = ["id", "cv_RMSE", "validation_RMSE", "test_MAE", "test_MSE", "test_RMSE", "test_R2"]
        print(table[[key for key in columns if key in table]].round(4).to_string(index=False))
        print(f"Deployment choice: {selection['selected']} (grouped training CV RMSE)")
