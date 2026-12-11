"""Shared booking inputs and saved ADR prediction for the app and model workflows."""

from collections.abc import Mapping

import pandas as pd

from . import ROOT, read_records
from ..preprocessing import RAW_INPUTS


def booking_inputs(records: pd.DataFrame) -> pd.DataFrame:
    """Validate the raw columns and return them in the model's input order."""
    if not isinstance(records, pd.DataFrame):
        raise TypeError("Booking records must be a pandas DataFrame.")
    if not records.columns.is_unique:
        raise ValueError("Booking column names must be unique.")
    missing = [field for field in RAW_INPUTS if field not in records]
    if missing:
        raise ValueError(f"Missing booking columns: {', '.join(missing)}")
    if records.empty:
        raise ValueError("Provide at least one booking.")
    return records.loc[:, RAW_INPUTS]


def model_selection(root, name, model):
    """Find an entry in the frozen primary or supplementary study."""
    from .comparison import read_selection

    _, artifacts, selection = read_selection(root, name)
    choice = model or selection["selected"]
    models = {row["id"]: row for row in selection["models"]}
    if choice.startswith("knn__"):
        from .nearest_neighbors import read_knn_selection

        _, artifacts, selection = read_knn_selection(root, name)
        models = {row["id"]: row for row in selection["models"]}
    if choice not in models:
        raise ValueError(f"Unknown saved model {choice!r}. Available: {', '.join(models)}")
    return artifacts, selection, models[choice]


class RegressionPredictor:
    """Load a verified regression pipeline once for repeated ADR predictions."""

    def __init__(self, root=ROOT, name="study", model=None):
        from .comparison import load_pipeline

        artifacts, _, row = model_selection(root, name, model)
        self.model_id = row["id"]
        if (artifacts / row["file"]).is_file():
            self._pipeline = load_pipeline(artifacts, row)
        else:
            from .model_restore import load_restored_pipeline

            self._pipeline = load_restored_pipeline(artifacts, row)

    def predict(self, bookings: Mapping[str, object] | pd.DataFrame) -> pd.DataFrame:
        """Accept a booking mapping or DataFrame and return one ADR per row."""
        records = pd.DataFrame([dict(bookings)]) if isinstance(bookings, Mapping) else bookings
        inputs = booking_inputs(records)
        predictions = self._pipeline.predict(inputs)
        result = pd.DataFrame({"predicted_ADR": predictions}, index=inputs.index)
        if "source_row_id" in records:
            result.insert(0, "source_row_id", records["source_row_id"])
        return result


def predict_bookings(path, root=ROOT, name="study", model=None):
    """Read a booking CSV and predict with the requested saved pipeline."""
    records = read_records(path)
    return RegressionPredictor(root=root, name=name, model=model).predict(records)
