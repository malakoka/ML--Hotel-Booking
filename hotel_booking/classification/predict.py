"""Load the trained classification model and predict booking cancellations."""

import argparse
import json
from pathlib import Path
from importlib.metadata import version

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted

from ..data import sha256
from ..preprocessing import RAW_INPUTS

ROOT = Path(__file__).resolve().parents[2]


# Load and verify the frozen configuration.
def read_configuration(root):

    path = root / "outputs/classification/final_configuration.json"

    config = json.loads(path.read_text(encoding="utf-8"))

    if config["status"] != "frozen":
        raise ValueError("Classification configuration is not frozen.")

    if config["raw_features"] != list(RAW_INPUTS):
        raise ValueError("Input feature schema mismatch.")

    for package, expected in config["environment"].items():
        if version(package) != expected:
            raise ValueError(f"Environment mismatch: {package}")

    return config, path


# Verify that the trained pipeline matches the frozen configuration.
def validate_pipeline(pipeline, config):

    model = pipeline.named_steps["model"]

    if not isinstance(model, RandomForestClassifier):
        raise ValueError("Unexpected classifier type.")

    check_is_fitted(model)

    if list(pipeline.feature_names_in_) != config["raw_features"]:
        raise ValueError("Model feature schema mismatch.")

    selected = config["selected_configuration"]

    if model.get_params(deep=False) != selected["model_parameters"]:
        raise ValueError("Model hyperparameters mismatch.")

    if list(pipeline.classes_) != [0, 1]:
        raise ValueError("Unexpected classifier classes.")

    if config["positive_class"] != 1:
        raise ValueError("Unexpected positive class.")

    if not 0 <= selected["threshold"] <= 1:
        raise ValueError("Invalid decision threshold.")


# Record the trained artifact's fingerprints.
def register_artifact(root=ROOT):

    config, config_path = read_configuration(root)

    directory = root / "artifacts/classification"

    model_path = directory / "final_pipeline.joblib"
    metadata_path = directory / "metadata.json"

    if metadata_path.exists():
        raise FileExistsError("Artifact already registered.")

    results_path = root / "outputs/classification/final_test_results.json"

    results = json.loads(results_path.read_text(encoding="utf-8"))

    if results["configuration_sha256"] != sha256(config_path):
        raise ValueError("Final evaluation configuration mismatch.")

    validate_pipeline(joblib.load(model_path), config)

    metadata = {
        "model_sha256": sha256(model_path),
        "configuration_sha256": sha256(config_path),
    }

    with metadata_path.open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)
        file.write("\n")

    print("Artifact registration: PASS")


# Load the trained pipeline once and reuse it.
class ClassificationPredictor:

    def __init__(self, root=ROOT):

        config, config_path = read_configuration(root)

        directory = root / "artifacts/classification"
        model_path = directory / "final_pipeline.joblib"

        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))

        if metadata["configuration_sha256"] != sha256(config_path):
            raise ValueError("Frozen configuration has changed.")

        if metadata["model_sha256"] != sha256(model_path):
            raise ValueError("Saved model fingerprint mismatch.")

        self.pipeline = joblib.load(model_path)

        validate_pipeline(self.pipeline, config)

        self.threshold = config["selected_configuration"]["threshold"]

        self.positive_index = list(self.pipeline.classes_).index(
            config["positive_class"]
        )

    # Predict cancellation for one booking.
    def predict(self, booking):

        if not isinstance(booking, dict):
            raise TypeError("Booking must be a dictionary.")

        missing = set(RAW_INPUTS) - booking.keys()
        extra = booking.keys() - set(RAW_INPUTS)

        if missing or extra:
            raise ValueError(
                f"Missing fields: {sorted(missing)}; "
                f"Unexpected fields: {sorted(extra)}"
            )

        if not all(pd.api.types.is_scalar(value) for value in booking.values()):
            raise ValueError("Booking fields must be scalar values.")

        X = pd.DataFrame([booking], columns=RAW_INPUTS)

        probability = float(self.pipeline.predict_proba(X)[0, self.positive_index])

        predicted = int(probability > self.threshold)

        return {
            "predicted_class": predicted,
            "predicted_label": ("Canceled" if predicted else "Not canceled"),
            "cancellation_probability": probability,
            "threshold": self.threshold,
        }


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("command", choices=["register"])

    args = parser.parse_args()

    if args.command == "register":
        register_artifact()


if __name__ == "__main__":
    main()
