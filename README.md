# City Hotel (H2): preprocessing and exploratory analysis

## Application

A local web application wraps every result (prediction, comparison, tuning, clustering, PCA/LDA, leakage audit):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe run_app.py
```

Setup on a new machine, the pre-demo check (`run_app.py --check`) and how to extend it are in [docs/app.md](docs/app.md).

## Final clustering and inference

The final segmentation is K-Means with three clusters, seed 42, ten restarts,
and zero distance weight for Babies. The fit command applies this configuration
and the historical three-cluster baseline to all 79,330 H2 bookings. Use the
stability report from [Step 5](docs/clustering_stability.md), with its
agreement table in the same directory.

```powershell
$stabilityReport = 'tmp/clustering-stability/<run-id>/report.json'
.\.venv\Scripts\python.exe -m hotel_booking.clustering.final fit --stability-report $stabilityReport

$finalRun = 'artifacts/clustering/final/<run-id>'
.\.venv\Scripts\python.exe -m hotel_booking.clustering.final show --run $finalRun
.\.venv\Scripts\python.exe -m hotel_booking.clustering.final predict --run $finalRun --input data/raw/H2.csv --output tmp/h2-final-predictions.csv
```

Use the run directory printed by fit when setting the final run path. For new
bookings, supply a CSV with the source column names in the preprocessing
whitelist. The selected model can assign a cluster without the Babies column.
Outcome columns are ignored. The predictions preserve input order and use
source_row_id when the input supplies it. The locally generated directory
contains the saved preprocessing and model, the display PCA, both sets of
booking assignments, and the full report. The report records the Step 5
validation evidence separately from the descriptive H2 fit. All full-H2
assignments were reproduced after reloading the pipeline.

| Selected cluster | Bookings | Share | Median lead time | Median stay |
|---|---:|---:|---:|---:|
| 0 | 5,083 | 6.4% | 64 days | 3 nights |
| 1 | 51,680 | 65.1% | 110 days | 3 nights |
| 2 | 22,567 | 28.4% | 13 days | 2 nights |

The two full-H2 fits agree closely (ARI 0.9976). Both have a silhouette of
0.1997 on the same 3,000-row sample in the baby-free scoring geometry.
Cluster 0 closely follows the rule Children > 0 (Jaccard 0.9955). The two
larger groups show distinct lead-time and stay profiles and only partially
overlap with any single rule tested. The PCA figure shows 37.3% of the
encoded variance and serves as a visualization of the fitted assignments.

[Baseline comparison](outputs/clustering/final/comparison.csv) · [Profiles](outputs/clustering/final/cluster_profiles.csv) · [Rule overlap](outputs/clustering/final/rule_overlap.csv) · [PCA figure](outputs/clustering/final/segmentation_pca.png)

## Milestone 2 clustering comparison

After installing `requirements.txt` and preparing H2, run the six baseline
and tuning comparisons from the repository root.

```powershell
.\.venv\Scripts\python.exe -m hotel_booking.clustering.comparison
```

The command prints the run directory containing the comparison table, complete
trial report, and dendrogram. See [the clustering benchmark](docs/clustering_benchmark.md)
for the search grids, scoring protocol, and single-method commands.

Use the comparison report as input to the [Step 4 feature-sensitivity study](docs/clustering_sensitivity.md).
It tests how feature weighting and removing `Babies` change the benchmark solutions.

## Milestone 1 clustering contribution

The initial K-Means experiment is runnable with:

```powershell
.\.venv\Scripts\python.exe cluster.py
```

Run `prepare.py` first to generate the data and shared split. The clustering
runner fits on training rows only, preserves a reference k=3 run, reviews k=2..6
using unsupervised training criteria, and performs one validation check. It does
not open the supervised test file. Results and a report section are written to
`outputs/clustering/milestone1/`; fitted pipelines stay in `artifacts/clustering/`.
The research comparison, assumptions and beginner instructions are in
`docs/clustering_walkthrough.md`. This is an initial experiment; the three
algorithms and systematic optimization are later work.

### Pre-push scientific audit

```powershell
.\.venv\Scripts\python.exe audit_clustering.py
```

This separate audit reviews k=1..12 with five initialization seeds, three
silhouette samples for the seed-42 fits, and three 80% training-subset checks
for k=3/4. It verifies the raw source, shared split, processed training features,
historical scores and saved predictions. It writes `outputs/clustering/audit/`
and preserves the original baseline and fitted models. Read
`docs/clustering_audit.md` for findings and official scikit-learn examples.

**k=3 is the historical preliminary baseline, not a proven elbow or uniquely
correct count.** The elbow hint depends on the searched range. At n_init=10,
k=3 is more consistent across initialization seeds; at n_init=50, k=4
consistently beats k=3 on both internal metrics in this targeted comparison.
Keep both results visible. The original k=4 solution separates 267 bookings
with babies, so the old 1% size preference can exclude meaningful small groups.
Milestone 2 must revisit feature weighting, other algorithms and practical
usefulness before a final choice.

This checkout originally had no generated records or split assignments, so
preparation regenerated them using the existing fixed seeds and pinned libraries.
Share the resulting split files with the team before combining experiments.
Python 3.13 is also supported by the pinned dependencies used for this run.

This repository prepares the City Hotel dataset for the CSE382 machine learning
project. It verifies the original data, creates grouped train/validation/test
partitions, generates EDA tables and plots, and fits reusable preprocessing
pipelines. The ADR regression study compares Linear Regression, CatBoost, Random
Forest, and supplementary K-Nearest Neighbors using grouped cross-validation,
final evaluation, and saved-model prediction.

Repository: https://github.com/malakoka/ML--Hotel-Booking

## Setup and run on Windows / PowerShell

Run these commands from the repository folder. The original preparation recorded
Python 3.14.0; the clustering contribution was reproduced and tested on Python
3.13.14. The commands below use Python 3.13, which is installed on this computer.
`requirements.txt` pins the project's analysis and modeling dependencies.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path data/raw | Out-Null
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv' -OutFile 'data/raw/H2.csv'
.\.venv\Scripts\python.exe prepare.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

If an existing environment works, skip its creation. If the original H2.csv is
already available, place it at data/raw/H2.csv and skip the download command.
Do not replace it with a combined H1/H2 dataset or a differently cleaned version.

Expected source: 79,330 records and 31 original columns.
Expected SHA-256:
`6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4`.
The committed split metadata verifies the source fingerprint and pandas version.
Variable definitions: https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/

## Code and generated results

- prepare.py starts hotel_booking/workflow.py.
- hotel_booking/data.py defines the source schema, parsing and quality flags.
- hotel_booking/preprocessing.py supplies reusable feature and preprocessing factories.
- The classification, clustering, and regression packages under hotel_booking/ contain task-specific code.
- tests/test_preprocessing.py checks parsing, partition integrity and transformations.
- eda.py is the earlier terminal inspection script; prepare.py is the complete workflow.
- H2_Preprocessing_EDA_Report.pdf explains the existing preprocessing and EDA.
- outputs/eda/ contains plots, audit tables and the recorded run summary.
- artifacts/split/ contains committed source-row/group assignments and metadata.
- data/processed/ contains regenerated canonical records, train/validation records
  and numerical matrices.
- data/holdout/ contains reserved test records and transformed test inputs.
- artifacts/preprocessing/ contains regenerated fitted preprocessing and PCA objects.

Preparation creates missing output directories. Tests require preparation to run
first because they load generated objects and the local raw dataset. Prediction
tests also require the [classification artifact setup](docs/classification.md#artifact-setup).

## PCA and LDA baseline comparison (Section 9)

```powershell
.\.venv\Scripts\python.exe pca_lda.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_pca_lda.py" -v
```

Compares Logistic Regression and GaussianNB on IsCanceled using the original
encoded features, PCA (95% variance, 20 of 124 components) and LDA (1 component),
with the same grouped 5-fold CV and a separate validation score. It reads only
train and validation records. Tables and figures are written to `outputs/pca_lda/`,
and the six fitted pipelines to `artifacts/pca_lda/` (Git-ignored, so regenerate
them before the discussion). Method, results, interpretation and the adapted
scikit-learn examples are in `docs/pca_lda.md`. These are untuned baseline
representation comparisons.

## Shared partitions and model development
### Gaussian Naive Bayes classification

Predicts booking cancellations using a reusable classification
pipeline with shared preprocessing and Gaussian Naive Bayes.

Run after data preparation:

```powershell
python -m hotel_booking.classification
```

Run classification tests:

```powershell
python -m unittest discover -s tests -p "test_classification.py" -v
```

Baseline validation results are saved to
`outputs/classification/gnb_baseline.json`.

The refactored pipeline reproduces the Milestone 1 results.

### ADR regression study

Run `python main.py regression --help` for the regression commands. See the
[ADR regression guide](docs/regression.md) and [comparison results](outputs/regression/study/report.md).

### CatBoost ADR benchmark (Milestone 1)

CatBoost is included in the shared `requirements.txt`. Run the regression tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_regression.py -v
```

The regression tests use synthetic bookings and require no downloaded dataset.
Actual training requires `data/processed/train.csv`, `validation.csv`, and the
team's `artifacts/split/assignments.csv` and `metadata.json`. The shared split files
were restored from `clustering-milestone1` commit
`5ceff9390e9f15c83cc81f60e05c1a9276a52ad7` in Malak's repository. Its preprocessing
code is identical to the code on `main`. The original H2 CSV was downloaded from
the source above, its SHA-256 verified, and `prepare.py` regenerated the data
using those existing assignments. Regression commands never create a new split.

The restored assignments are byte-identical to the GitHub blob. The upstream
metadata fingerprint referred to a CRLF copy; `prepare.py` refreshed that
fingerprint for the checked-out LF bytes without changing any row assignments.
The shared split files now use LF line endings, enforced by `.gitattributes`, so
Windows and Unix checkouts retain the same assignments fingerprint. Existing
clustering reports preserve the fingerprints recorded during their original run.

```powershell
.\.venv\Scripts\python.exe -m hotel_booking.regression train
.\.venv\Scripts\python.exe -m hotel_booking.regression evaluate
.\.venv\Scripts\python.exe -m hotel_booking.regression predict --input bookings.csv --output predictions.csv
```

Prediction CSVs use the original input column names listed in
`hotel_booking.preprocessing.RAW_INPUTS`; neither ADR nor cancellation outcomes
are required. Output rows preserve input order and contain `predicted_ADR`.

This is one fixed baseline configuration, not a completed hyperparameter search:
500 iterations maximum, depth 6, learning rate 0.1, seed 42 and four CPU threads.
Validation RMSE selects the iteration using early stopping (patience 50).
Options `--iterations`, `--depth`, `--learning-rate`, `--patience` and `--threads`
allow explicit experiments. Re-running training replaces this model and its
reports; preserve previous reports separately when comparing experiments.

The existing deterministic feature whitelist is reused. Categories stay as strings
instead of being one-hot encoded. Missing categories become `Unknown`; numerical
missing values use CatBoost's native missing-value handling instead of median
imputation. This deliberate preprocessing variant uses no scaling. The existing
preprocessing pipelines for other models remain available.

Training writes a reusable native model and metadata to
`artifacts/regression/catboost/` (Git-ignored), and validation MAE/MSE/RMSE/R2,
mean/median dummy baselines, predictions, feature importance and runtime to
`outputs/regression/catboost/`. The saved model is loaded for inference, never
retrained. Shared split membership, input groups and fingerprints are validated.
No final-test CSV is read by training. Only after completing model selection run:

```powershell
.\.venv\Scripts\python.exe -m hotel_booking.regression evaluate --split test
```

This command belongs to the historical CatBoost benchmark. The ADR regression
study above provides grouped comparison, tuning, PCA and frozen final test evaluation.

#### First real-data baseline (2026-11-03)

Training used 55,930 bookings and validation used 11,887 bookings. Early stopping
selected 133 trees from the maximum of 500. Saved-model validation reproduced
the training report's scores:

| Metric | CatBoost | Training-mean baseline |
| --- | ---: | ---: |
| MAE | 12.5967 | 29.6235 |
| RMSE | 19.3730 | 39.3306 |
| R2 | 0.7573 | -0.0005 |

MAE and RMSE are in ADR units. These are development validation results, not
final-test scores. All 15 preprocessing and regression tests passed. The 11,513
test bookings were reserved and were not scored. Full metrics and row predictions
are in `outputs/regression/catboost/`; the saved model is in
`artifacts/regression/catboost/model.cbm`.

Use the committed split: 55,930 training rows, 11,887 validation rows and 11,513
test rows. It assigns identical admitted supervised-input groups to one partition.
Group fractions target approximately 70/15/15; row percentages need not be exact.
Do not independently resplit data for each task or delete assignments to bypass
a source/version mismatch.

For regression use ADR as the target; for classification use IsCanceled.
Start model cross-validation from the original-column training records in
data/processed/train.csv. Combine a fresh preprocessor with the model so each CV
training fold learns its own preprocessing settings:

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from hotel_booking.preprocessing import make_preprocessor

model = Pipeline([
    ("preprocessing", make_preprocessor("classification", scaled=True)),
    ("model", LogisticRegression(max_iter=1000)),
])
```

For regression, request make_preprocessor("regression", scaled=True) and attach
a regressor. For clustering, use make_preprocessor("clustering", scaled=True)
and the documented outcome-free inputs.

When adding supervised CV, use group-aware folds with group_id values from
artifacts/split/assignments.csv, joined to training records by source_row_id.
Do not feed source_row_id or group_id to a model. Do not cross-validate matrices
already transformed using the full training partition. Keep validation for
development checks and the supervised test set for final evaluation.

## Decisions and limitations

Agent/Company NULL values are represented as NoAgent/NoCompany. Genuine unknown
Children values are median-imputed inside fitted pipelines with a missingness
indicator. Country is preserved for EDA and omitted from the conservative model
inputs. Repeated and unusual records are retained with documented flags unless
structurally invalid.

Early-booking prediction is a simulation: the supplied snapshots cannot establish
the creation-time availability of every admitted field. The grouped random split
estimates same-era performance, not future-period or new-customer performance.
Earlier source-wide diagnostics were already viewed, so the reserved test set
must not be described as historically pristine. Consult the report and summary
for the complete limitations and feature decisions.

## Git and milestone submission

Commit code, documentation, dependencies, EDA results, and the shared split files.
The local environment, raw/processed records, holdout data, fitted objects and
caches are ignored and regenerated locally. Split assignments are not fitted
model/pipeline objects.

Exclude fitted preprocessing/model files from the milestone ZIP; retain exact
regeneration commands. Keep saved objects locally for the final discussion.
Add team members, their GitHub accounts, actual contributions and baseline model
results to the milestone progress report. Record the submitted code commit SHA
in the submission README when preparing the milestone package; no submitted SHA
has been assigned here yet.
