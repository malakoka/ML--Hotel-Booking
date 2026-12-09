# Hotel Booking Classification

## Objective

Predict hotel booking cancellation (`IsCanceled`) using
19 raw booking features.

- Class 0: Not canceled.
- Class 1: Canceled.

## Final Model

Tuned Random Forest Classifier.

| Parameter | Value |
|---|---|
| Number of trees | 200 |
| Maximum depth | 20 |
| Minimum samples per leaf | 1 |
| Maximum features | sqrt |
| Class weight | balanced |
| Criterion | gini |
| Random state | 42 |
| Decision threshold | 0.50 |

The classifier was selected using grouped five-fold
cross-validation and validation performance.

The default decision threshold was retained following
threshold stability and booking-segment error analyses.

## Final Test Performance

The final pipeline was fitted on 67,817 training and
validation bookings and evaluated on 11,513 held-out bookings.

| Metric | Result |
|---|---:|
| Accuracy | 0.7644 |
| Precision | 0.6956 |
| Recall | 0.7599 |
| F1 | 0.7263 |
| ROC-AUC | 0.8502 |

## Project Files

| File | Responsibility |
|---|---|
| hotel_booking/classification.py | Training, tuning, analysis and evaluation |
| hotel_booking/classification_predict.py | Model loading and prediction |
| hotel_booking/preprocessing.py | Shared feature generation and preprocessing |
| tests/test_classification.py | Classification tests |
| tests/test_classification_predict.py | Prediction and integrity tests |
| outputs/classification/ | Experimental results and figures |

## Required Artifacts

The prediction interface requires:

- `artifacts/classification/final_pipeline.joblib`
- `artifacts/classification/metadata.json`
- `outputs/classification/final_configuration.json`

The fitted model and artifact metadata are generated locally
and are excluded from Git.

Use the pinned dependencies in `requirements.txt`.
The final model was evaluated using Python 3.14.7.

## GUI Integration

Initialize the predictor once when the application starts.

```python
from hotel_booking.classification_predict import ClassificationPredictor

predictor = ClassificationPredictor()
```

For each booking, construct a dictionary containing
all 19 required raw input fields.

```python
booking = {
    "LeadTime": 45,
    "ArrivalDateYear": 2017,
    "ArrivalDateMonth": "July",
    "ArrivalDateDayOfMonth": 20,
    "StaysInWeekendNights": 1,
    "StaysInWeekNights": 2,
    "Adults": 2,
    "Children": 0,
    "Babies": 0,
    "IsRepeatedGuest": 0,
    "PreviousCancellations": 0,
    "PreviousBookingsNotCanceled": 0,
    "Company": "NoCompany",
    "Meal": "BB",
    "MarketSegment": "Online TA",
    "DistributionChannel": "TA/TO",
    "ReservedRoomType": "A",
    "Agent": "9",
    "CustomerType": "Transient",
}

result = predictor.predict(booking)
```

Example verified output:

```python
{
    "predicted_class": 1,
    "predicted_label": "Canceled",
    "cancellation_probability": 0.5283997467139475,
    "threshold": 0.5,
}
```

Reuse the same predictor for subsequent bookings.
Do not reload or retrain the model for each prediction.

## Input Requirements

- Supply all 19 required fields.
- Quantities must be non-negative whole numbers when present.
- Arrival date must be valid.
- IsRepeatedGuest must be 0 or 1.
- Children may be None when genuinely unknown.
- Use NoCompany when no company is associated.
- Use NoAgent when no travel agency is associated.
- Supply categorical values using the original dataset terminology.
- Do not include IsCanceled, ADR or other excluded fields.

Missing numerical values and unseen categories are handled
by the existing fitted preprocessing pipeline where permitted.

The GUI must not independently encode, scale or transform inputs.

Catch ValueError for invalid booking inputs and display an
appropriate validation message.

## Prediction Pipeline

Raw booking inputs
-> Input validation
-> Fitted preprocessing
-> Random Forest
-> Estimated cancellation probability
-> Decision threshold
-> Predicted class

The probability should be displayed as an estimated cancellation
probability, not a guaranteed calibrated risk.

## Artifact Setup

If the evaluated model is available from the classification
developer, copy final_pipeline.joblib and metadata.json into
artifacts/classification/.

Otherwise, regenerate the selected model using the frozen
configuration and shared dataset as described below.

First install the pinned dependencies and prepare the original
H2 dataset using the repository README instructions.

Do not create a new dataset split.

Run the following from the repository root in PowerShell.
Only use this procedure if the local model and metadata
do not already exist.

```powershell
@'
import json
import joblib
import pandas as pd

from hotel_booking.classification import (
    build_pipeline,
    get_baseline_models,
    load_partition,
)
from hotel_booking.classification_predict import (
    ROOT,
    read_configuration,
    validate_pipeline,
)
from hotel_booking.data import sha256

config, config_path = read_configuration(ROOT)
selected = config["selected_configuration"]
dataset = config["dataset"]

results_path = ROOT / "outputs/classification/final_test_results.json"
results = json.loads(results_path.read_text(encoding="utf-8"))

assert results["configuration_sha256"] == sha256(config_path)

assert sha256(ROOT / "data/raw/H2.csv") == dataset["source_sha256"]

assert sha256(
    ROOT / "artifacts/split/assignments.csv"
) == dataset["assignments_sha256"]

directory = ROOT / "artifacts/classification"
model_path = directory / "final_pipeline.joblib"

if model_path.exists() or (directory / "metadata.json").exists():
    raise FileExistsError("Classification artifact already exists.")

X_train, y_train = load_partition("train")
X_valid, y_valid = load_partition("validation")

assert len(X_train) == dataset["partition_rows"]["train"]
assert len(X_valid) == dataset["partition_rows"]["validation"]

X = pd.concat([X_train, X_valid], ignore_index=True)
y = pd.concat([y_train, y_valid], ignore_index=True)

model = get_baseline_models()[selected["model"]]
model.set_params(**selected["model_parameters"])

pipeline = build_pipeline(model)
pipeline.fit(X, y)

validate_pipeline(pipeline, config)

directory.mkdir(parents=True, exist_ok=True)
joblib.dump(pipeline, model_path)

print("Frozen classification model regenerated.")
'@ | .\.venv\Scripts\python.exe -
```

Register the generated artifact:

```powershell
.\.venv\Scripts\python.exe -m hotel_booking.classification_predict register
```

This procedure regenerates only the selected model without
repeating hyperparameter searches or changing the recorded
held-out test results.

A regenerated artifact should be checked against the recorded
test metrics before deployment.

Do not load untrusted Joblib files.

## Verification

Run the classification tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_classification*.py" -v
```

Completed verification:

- Original grouped CV reproduction: PASS.
- Threshold stability analysis: PASS.
- Configuration freeze: PASS.
- Held-out test evaluation: COMPLETE.
- Model serialization: PASS.
- Artifact registration: PASS.
- Saved model test-metric reproduction: PASS.
- Prediction integration tests: 9/9 PASS.

## Limitations

Evaluation demonstrates generalization to held-out H2 bookings,
not necessarily to other hotels or future time periods.

The historical dataset does not establish the availability of
every admitted feature at the original booking time.

GUI integration must preserve the documented input contract.

## Status

Classification development, evaluation, prediction implementation
and prediction-interface verification are complete.

GUI integration is pending application-level verification.