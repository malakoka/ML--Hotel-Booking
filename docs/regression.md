# ADR regression

This study predicts the recorded Average Daily Rate in City Hotel H2. See the
[dataset paper](https://doi.org/10.1016/j.dib.2018.11.126) for the source fields.
The prediction scenario is early booking, before the outcome is known. The
published snapshot frequently reflects the day before arrival, meaning later
edits may already be present. Use the results as an evaluation on this
historical dataset. Real booking-time deployment needs data captured at
booking creation.

## Run predictions from a fresh checkout

Set up the virtual environment and place the original City Hotel H2 file at
`data/raw/H2.csv` as described in the [README](../README.md). In PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py analyze
.\.venv\Scripts\python.exe main.py regression restore
.\.venv\Scripts\python.exe main.py regression predict --input docs/adr_example.csv
```

`restore` fits the frozen, tuned CatBoost configuration once on the recorded
training partition and stores the resulting pipeline under the ignored
`artifacts/regression/study/restored/` directory. It leaves the published
metrics and selection record intact. The CLI and app reuse the pipeline on
later requests. To restore another configuration, pass its ID from
`regression compare` using `--model` with both `restore` and `predict`.

## Reproduce the run

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py analyze
.\.venv\Scripts\python.exe main.py regression --run reproduction audit
.\.venv\Scripts\python.exe main.py regression --run reproduction train
.\.venv\Scripts\python.exe main.py regression --run reproduction compare
.\.venv\Scripts\python.exe main.py regression --run reproduction evaluate
.\.venv\Scripts\python.exe main.py regression --run reproduction compare
.\.venv\Scripts\python.exe main.py regression --run reproduction predict --input docs/adr_example.csv
```

The published `study` reports are already frozen. The commands above use
`--run reproduction` to save fresh results and fitted pipelines locally. Use a
different run name to repeat an already completed experiment. The evaluation
command displays saved results if that run has already been evaluated. Saved
pipelines are ignored by Git. Keep them locally for demonstration and exclude
them from the submission ZIP.

The CLI uses the original 19 booking fields. It reports missing or invalid
inputs and preserves CSV row order. Pass `--output predictions.csv` to save
the predictions to a new file. `--model` selects a saved configuration by the
ID shown in the comparison, e.g. `linear_regression__baseline`. The default
loads the model selected before final evaluation and makes predictions without
fitting anything.

## Use the predictor in the app

Create one predictor per saved model at app startup and reuse it for requests.
It accepts a dictionary for one booking or a DataFrame for a batch. Pass the
19 original booking fields. The saved pipeline handles preprocessing, and the
predictor returns one `predicted_ADR` per row in the original order.

```python
import pandas as pd
from hotel_booking.regression.regression_core import RegressionPredictor

predictor = RegressionPredictor()
booking = pd.read_csv("docs/adr_example.csv").iloc[0].to_dict()
adr = predictor.predict(booking)["predicted_ADR"].iat[0]
```

Supply `name="reproduction"` (or your chosen run name) when loading locally generated
pipelines from that run. An explicit `model="knn__tuned"` selects the saved KNN
instead of the default. See the [example booking](adr_example.csv) for the
input fields.

## Data, features and leakage audit

- Use H2 only. Keep the team's 55,930 training, 11,887 validation, and 11,513 test
  bookings. Identical input fingerprints are grouped, and no group crosses a
  partition. This randomized grouped split assesses same-era H2 bookings.
- Use the same seeded five GroupKFold folds for screening, tuning, and the PCA
  comparison. All learned transformations and models are fitted within the
  training side of each fold. Use validation as an independent development
  check and choose the deployment candidate on mean training-fold RMSE.
- The feature audit covers all 31 original columns. Use planned arrival,
  lead time, booked nights and guests, previous guest history, reserved room,
  meal, market/channel, customer type, travel agency, and a company-presence
  indicator. Agent and Company are assumed available at booking. Later
  amendments, paying-company assignments, and rate-related transaction
  information highlight the limits of the simulation.
  Stay length is also the denominator in recorded ADR. Only booked nights
  available at the prediction time are legitimate inputs for a live system.
- Exclude cancellation, final reservation status and date, assigned room,
  changes, waiting days, payment-derived DepositType, parking and special
  requests with uncertain timing, and Country, which can first be confirmed
  at check-in. Arrival week number is omitted as redundant with the date
  representation. ADR is the target. Source row ID and group ID are for
  joins and folds only.
- The training audit records counts, cardinalities, missingness, distributions,
  correlations, and review flags. Four child counts are missing in training.
  Shared preprocessing handles missing numeric values with medians and uses
  different codes for unknown or inapplicable categories. Keep 816 zero ADRs and
  the extreme ADR of 5,400 in the experiment. Preserve repeated booking records
  and prevent cross-partition leakage by grouping their input fingerprints.
  Training ADR has skew of 29.44. The IQR rule flags 2,460 training targets;
  these are review flags. The maximum ADR occurs in scoring fold 3. The other
  four folds have maxima between 318.50 and 451.50, so compare per-fold errors
  and MAE as well as mean RMSE.
- The previous CatBoost milestone recorded held-out results in Git. The
  current study freezes its own selection before reading the test partition.
  This is a reused project holdout, so describe its scores accordingly.

## Regression comparisons

| Family | Baseline | Candidate settings |
|---|---|---|
| Ordinary least squares | Default LinearRegression with an intercept and shared scaled preprocessing | Intercept on/off, one-hot reference category, and rare-category minimum frequencies of 10, 25 or 75 |
| CatBoost | Native categorical features, 400 trees, depth 6, learning rate 0.1 | Four fixed combinations of depth 6–8, 400–600 trees, learning rate 0.08–0.1, and leaf regularization |
| Third family | Select the lower grouped CV RMSE of Decision Tree and Random Forest baselines | Tune the selected family. The Random Forest search varies feature fraction, depth, minimum leaf size, and tree count. The Decision Tree search varies depth and leaf size. |

The new CatBoost baseline uses a fixed tree count inside each fold. The historical
benchmark used validation-based early stopping. These setups differ. In this run,
16 baseline validation errors above 500 ADR accounted for 76.9% of its squared
validation error. The tuned configuration had one such error and lower validation
RMSE. This illustrates how a small number of bookings can move that metric.

The search includes the baseline for reference. The tuned row shows the best changed
configuration. The baseline stays eligible for deployment if the changes score worse. Check each `search_*.csv` for the
exact parameter settings, per-fold metrics, timing, and variability. Compare
MAE, MSE, RMSE and R² for grouped CV, validation, and final test. RMSE emphasizes
large errors. MAE provides a second view when the target contains extreme
observations.

The linear pipeline uses median imputation, log transforms on selected counts,
scaling, and one-hot encoding. CatBoost uses the same deterministic booking
features with native categories and missing-value handling. The forest uses
the shared unscaled one-hot features because threshold splits do not require
scaling. The OLS PCA experiment applies full-SVD PCA after the shared
preprocessing, keeps at least 95% of variance inside each fold, and uses the
same partitions. It is a separate representation experiment. The team
compares both Logistic Regression and Gaussian Naive Bayes with and without
PCA in [the classification experiment](pca_lda.md).

## What to inspect

- `feature_audit.csv`, `training_audit.json`, and the training plots support the
  feature and target decisions.
- `third_model_screening.csv`, `search_*.csv`, and `cv_folds.csv` reproduce
  the model selection. `selection.json` records the exact versions, frozen
  parameters and file fingerprints.
- `comparison.csv` and `final_test.json` contain the final metrics.
  `selected_test_predictions.csv` and `largest_test_errors.csv` support error
  review. Residual bands summarize variation across predicted ADR.
- `linear_coefficients.csv` has coefficients in transformed units. A scaled log
  feature represents a standard deviation in the log-transformed value, and
  full one-hot encoding with an intercept makes some coefficient allocations
  non-unique. Read category coefficients relative to the coding and avoid
  interpreting them as causal effects.
- The PCA variance table, coefficient plot, actual-versus-predicted plot,
  residual plot and histogram are suitable for the regression section of the
  report. See [the run results](../outputs/regression/study/report.md) for the
  measured comparison and interpretation.

## Supplementary K-Nearest Neighbors

KNN is a fourth regressor that estimates ADR from bookings with similar encoded
inputs. It uses the shared scaled and one-hot preprocessing because Euclidean
distance depends on the feature units. The baseline averages five neighbors
equally. The grid compares 5, 12, and 25 neighbors with uniform or inverse-distance
weights, using the original five group-disjoint training folds. Validation
remains a separate development check.

```powershell
.\.venv\Scripts\python.exe main.py regression --run reproduction train-knn
.\.venv\Scripts\python.exe main.py regression --run reproduction evaluate-knn
.\.venv\Scripts\python.exe main.py regression --run reproduction compare
.\.venv\Scripts\python.exe main.py regression --run reproduction predict --model knn__tuned --input docs/adr_example.csv
```

The KNN settings are frozen before opening the test file. Because the original
study already evaluated this project holdout, treat the added KNN test scores as
a supplementary comparison. The earlier CatBoost deployment decision remains
frozen. KNN outputs are in [its comparison table](../outputs/regression/study/knn/comparison.csv).
Its artifacts retain transformed training examples and stay local under
`artifacts/regression/study/knn/`, outside the submission ZIP.

The best changed configuration uses **12 neighbors with distance weighting**. It lowered mean grouped CV RMSE from 32.73 to 31.21. The reused test partition gave RMSE 42.83 and R² -0.139. The negative test R² means that its squared error exceeded that of predicting the test-set mean.
