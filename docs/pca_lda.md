# PCA and LDA: baseline representation comparison (Section 9)

These are **baseline representation comparisons**. Each classifier keeps one
fixed, untuned setting across its three runs, so the differences come from the
feature representation alone. They are not the tuned classification results.
Connect them to the team's separate tuning work before choosing a final model.

## How to run

```powershell
.\.venv\Scripts\python.exe prepare.py          # only if data/processed/ is missing
.\.venv\Scripts\python.exe pca_lda.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_pca_lda.py" -v
```

`pca_lda.py` creates its output folders. It writes tables and figures to
`outputs/pca_lda/` and the six fitted pipelines to `artifacts/pca_lda/`. That
folder is Git-ignored, so the pipelines stay out of the ZIP. Regenerate them
with the command above before the discussion. A run takes about 1.5 minutes.

## Data and leakage controls

- The script reads only `data/processed/train.csv` (55,930 rows) and
  `data/processed/validation.csv` (11,887 rows). It never reads the reserved
  test file. `tests/test_pca_lda.py` fails if the experiment code names that file,
  either as a literal string or as a path built from pieces at run time.
- `group_id` comes from `artifacts/split/assignments.csv`. It is joined by
  `source_row_id` with a left merge, which keeps the row order. The script stops
  if it finds a duplicate row ID, a missing group ID, a row labelled with
  another partition, or a group that appears in both train and validation.
- Cross-validation uses `StratifiedGroupKFold(n_splits=5, shuffle=True,
  random_state=42)` on the training rows only. It is built once as a list and
  the same list is used for all six configurations. The script checks that every
  training row is scored exactly once and that no group falls on both sides of
  any fold. `outputs/pca_lda/cv_folds.csv` stores `source_row_id`, `group_id`
  and the fold number.
- Each fold fit starts from the original `RAW_INPUTS` columns and uses a new
  pipeline:
  `make_preprocessor("classification", scaled=True)` → `to_dense` → reducer
  (`passthrough`, PCA or LDA) → a fresh classifier. The script checks that the
  fitted scaler, and PCA where used, saw only the fold's training rows. After CV,
  each configuration is refitted on the full training partition and scored
  once on validation.
- Further checks: transformed values are finite, predictions are identical with
  and without the target and outcome columns present, and every saved pipeline
  gives identical predictions after being reloaded in a new Python process.
- `random_state=42` is set for LogisticRegression, PCA and the folds.
  GaussianNB and LDA have no random state.

## What goes into PCA and LDA

The existing classification preprocessor turns the 19 raw inputs into **124
encoded columns**:

| Block | Columns | Treatment |
|---|---|---|
| Plain numeric (4) | ArrivalDateYear, Adults, Children, Babies | median impute, standardize |
| Log numeric (5) | LeadTime, StaysInWeekendNights, StaysInWeekNights, PreviousCancellations, PreviousBookingsNotCanceled | median impute, log1p, standardize |
| Binary (3) | IsRepeatedGuest, HasCompany, ChildrenMissing | most-frequent impute, kept as 0/1 (not scaled) |
| Cyclic (4) | month and weekday sin/cos | passed through unchanged (already in [-1, 1]) |
| Categorical (6 → 108) | Meal, MarketSegment, DistributionChannel, ReservedRoomType, Agent, CustomerType | "Unknown" impute, one-hot with rare levels (fewer than 25) grouped |

The output is a sparse matrix. `to_dense` turns it into a normal array, because
full-SVD PCA, LDA and GaussianNB need dense input. `to_dense` lives in
`hotel_booking/classification/pca_lda.py`, so saved pipelines can be loaded again in a fresh process.

## PCA: explained variance and the number of components

`PCA(n_components=0.95, svd_solver="full", random_state=42)` keeps the fewest
components whose cumulative explained variance reaches 95%. This is a
variance-retention rule: we keep 95% of the spread in the encoded training data
and drop the 5% spread over the remaining directions. It is the rule documented
in the scikit-learn PCA reference and the same threshold the repository's
exploratory PCA uses. The full spectrum is in
`outputs/pca_lda/pca_explained_variance.csv` and `pca_variance.png`.

Fitted on the full training partition: **124 encoded features → 20 components,
retaining 95.01% of the variance.** Inside the CV folds, each fold chose 20 or 21
components on its own.

Each standardized numeric column has variance 1. Each one-hot column has a
variance of at most 0.25. As a result, the 9 numeric columns hold about 80% of
the total variance and the 108 one-hot columns about 20%. The leading components
are therefore built mostly from numeric fields (PC1: year, adults, previous
cancellations; PC2: lead time). High variance does not mean useful for predicting
cancellations, so the categorical information can be underweighted.

## LDA

`LinearDiscriminantAnalysis(solver="svd", n_components=1)` is used as a
transformer inside the pipeline. LDA can produce at most
min(number of classes − 1, number of features) directions. Its directions are
built from the differences between class means, and with 2 class means there is
only one difference, so a binary cancellation target allows **one discriminant
direction**. Unlike PCA, LDA uses the training labels to find that direction. It
is still fitted only on each fold's training rows (and on the training partition
for the final fit), never on scored rows.

`outputs/pca_lda/lda_projection.png` shows the one LDA value for training
(left) and validation (right) bookings. Both use the same training-fitted
transformation and the same histogram bins, and each class is normalized to
density 1. Canceled bookings sit mostly to the right. A clearly separated
canceled hump lies around +1.5 to +3, and the main humps overlap between about −1
and +1. Validation looks like training, which suggests the direction is not overfitted.

## Results (six-row comparison)

Positive class = 1 (canceled). ROC-AUC uses `predict_proba(X)[:, 1]` after
checking `classes_ == [0, 1]`. Precision uses `zero_division=0`. CV values are the
mean ± sample standard deviation over 5 folds. Validation values come from one fit
on the full training partition. Inputs = columns given to the classifier.

| Model | Features | Inputs | CV accuracy | CV precision | CV recall | CV F1 | CV ROC-AUC | Val accuracy | Val precision | Val recall | Val F1 | Val ROC-AUC | Fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | original | 124 | 0.7581 ± 0.0075 | 0.7538 ± 0.0185 | 0.6253 ± 0.0109 | 0.6834 ± 0.0070 | 0.8304 ± 0.0047 | 0.7432 | 0.7383 | 0.6067 | 0.6661 | 0.8209 | 3.21 |
| Logistic Regression | PCA | 20 | 0.7312 ± 0.0125 | 0.7220 ± 0.0213 | 0.5796 ± 0.0140 | 0.6429 ± 0.0153 | 0.7906 ± 0.0110 | 0.7136 | 0.7112 | 0.5414 | 0.6148 | 0.7714 | 1.44 |
| Logistic Regression | LDA | 1 | 0.7567 ± 0.0075 | 0.7352 ± 0.0152 | 0.6525 ± 0.0166 | 0.6912 ± 0.0095 | 0.8262 ± 0.0066 | 0.7434 | 0.7264 | 0.6291 | 0.6742 | 0.8185 | 1.62 |
| GaussianNB | original | 124 | 0.6083 ± 0.0070 | 0.6924 ± 0.0431 | 0.1115 ± 0.0184 | 0.1916 ± 0.0278 | 0.7177 ± 0.0211 | 0.6212 | 0.7332 | 0.1611 | 0.2641 | 0.7201 | 1.19 |
| GaussianNB | PCA | 20 | 0.6265 ± 0.0137 | 0.5358 ± 0.0113 | 0.7895 ± 0.0158 | 0.6383 ± 0.0120 | 0.7458 ± 0.0114 | 0.6243 | 0.5371 | 0.7951 | 0.6411 | 0.7277 | 1.31 |
| GaussianNB | LDA | 1 | 0.7559 ± 0.0092 | 0.7926 ± 0.0216 | 0.5630 ± 0.0148 | 0.6582 ± 0.0123 | 0.8250 ± 0.0068 | 0.7529 | 0.7992 | 0.5537 | 0.6542 | 0.8182 | 1.47 |

The same numbers are in `outputs/pca_lda/comparison.csv` and `comparison.md`.
Validation confusion matrices (true label on the vertical axis, predicted label on
the horizontal) are in `confusion_matrices.png`. Fit times are for the full-training
fit on one machine and only show rough relative cost.

## Interpretation

**Logistic Regression.** PCA hurts. CV ROC-AUC drops from 0.830 to 0.791 and F1
from 0.683 to 0.643, with the same pattern on validation. A likely reason is
explained above: the 95% rule keeps the high-variance numeric directions and drops
low-variance one-hot directions such as market segment and agent, which carry
cancellation signal. LDA, with one feature, almost matches the original features
(CV ROC-AUC 0.826 vs 0.830; F1 slightly higher at 0.691 because recall rises). This
is not surprising: Logistic Regression and LDA both build a linear score, so
collapsing the inputs onto one linear direction loses little for a linear model.

**GaussianNB.** On the original 124 features GaussianNB performs poorly
(recall 0.11, F1 0.19). It predicts "not canceled" for most bookings. Both
reductions help a lot: PCA raises F1 to 0.638 (mainly by raising recall to 0.79,
which lowers precision to 0.54), and LDA gives the best GaussianNB result (CV
ROC-AUC 0.825, F1 0.658).

A possible explanation, offered as a hypothesis and not a proven cause:
GaussianNB assumes the features are independent *within each class* and that
each one is Gaussian. The original space has many correlated columns and over
a hundred 0/1 one-hot columns, which fit neither assumption well. PCA produces
components that are uncorrelated *overall* in the training data. That does not
guarantee independence within each class, so PCA can only reduce, not remove,
the violation. The gain also coincides with a large shift in the decision
threshold (recall up, precision down), so part of it may come from different
probability calibration rather than better ranking. ROC-AUC rises only from 0.718
to 0.746. With LDA there is a single feature, so there are no feature pairs and
the independence assumption no longer matters. That LDA feature was also built
from the training labels to separate the classes, which is a large advantage on
its own. Both effects are mixed together, and this experiment cannot separate them.

**Overall.** On these untuned baselines, the single supervised LDA direction
matches the original features for Logistic Regression and is the best
representation for GaussianNB. Unsupervised PCA at 95% variance hurts Logistic
Regression and helps GaussianNB mostly by changing its operating point.

## Limitations

- These are untuned baselines. Tuning (for example a smaller PCA variance target,
  a component count chosen by CV as in the scikit-learn pipelining example, or
  Logistic Regression's C) may change the ranking.
- PCA runs on a mix of standardized numeric, unscaled binary/cyclic and one-hot
  columns. The 95% rule is a variance rule and does not consider the target. A
  different scaling of the one-hot block would give different components.
- Validation is one development split. The reserved test set was not used, and
  must be kept for the final selection.
- The grouped random split estimates same-era performance. It is not a
  future-period evaluation (see the main README).

## Official scikit-learn examples adapted

- [Pipelining: chaining a PCA and a logistic regression](https://scikit-learn.org/stable/auto_examples/compose/plot_digits_pipe.html):
  PCA inside a Pipeline before the classifier, and the explained-variance spectrum plot.
- [Comparison of LDA and PCA 2D projection of Iris dataset](https://scikit-learn.org/stable/auto_examples/decomposition/plot_pca_vs_lda.html):
  `LinearDiscriminantAnalysis(...).fit(X, y).transform(X)` plotted by class
  (one dimension here because the target has two classes).
- [Importance of Feature Scaling](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_scaling_importance.html):
  the same classifier in pipelines with and without an extra step, compared on
  held-out data. It also shows why features are scaled before PCA.
- References: [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
  (`n_components` between 0 and 1 with `svd_solver="full"`) and
  [LDA user guide, section 1.2.1](https://scikit-learn.org/stable/modules/lda_qda.html)
  (output dimension is less than the number of classes).
