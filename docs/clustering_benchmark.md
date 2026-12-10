# Clustering benchmark

From the repository root on `Clustering-Final`, use the verified H2 download and
run `prepare.py` once before running the benchmark.

```powershell
.\.venv\Scripts\python.exe -m hotel_booking.clustering_benchmark
```

The command writes `tmp/clustering-benchmark/report.json` and prints the saved
path. If the previous report cannot be replaced, the command saves the completed
run as `report-<id>.json` in the same directory. Use `--output <directory>` to
retain a run at a different path. The report records input hashes, library
versions, model parameters, preprocessing and model fit times, cluster sizes,
metrics, and the sampled source-row IDs. The benchmark uses its own report path.
The historical `cluster.py` and `audit_clustering.py` entry points remain available.

## Reference runs

| Fit scope | Rows | Purpose |
|---|---:|---|
| Historical | All 55,930 training bookings | Reproduce Milestone 1 K-Means with `k=3`, 10 restarts, and seed 42. |
| Common sample | 8,000 training bookings sampled without replacement using seed 1729 | Establish the same-settings K-Means baseline for the algorithm comparison. |

The 8,000-row fit keeps repeated hierarchy and density trials practical. Use the
common-sample run for comparisons with other methods on those rows.

The runner verifies the raw H2 and split fingerprints, checks prepared development
features against the corresponding source rows, and sorts by source-row ID before
sampling. It uses the existing clustering feature whitelist and fits the existing
encoder and scaler on the fit rows for each scope. ADR, cancellation, and final
status fields are outside that whitelist. The supervised test CSV is outside the
benchmark, and test rows are skipped when parsing the raw source for the check.
The historical fit uses 33 encoded columns. The common-sample fit can have a
different column count because rare levels are grouped using its fit rows.

For methods that can assign new bookings, report two validation views. The first
contains all validation bookings. The second contains bookings with an exact
combination of engineered clustering features absent from the **entire** training
partition, measured before learned imputation, scaling, and one-hot encoding.
These views use the same row IDs for every method. A hierarchy or density model
without a prediction rule has training results and can be checked for stability
on overlapping resamples.

## Scoring and selection

1. Record the declared baseline and every tuning trial on the same common fit
   rows in each comparison. Use one fixed, training-fitted reference encoding to
   score candidate labels within that comparison, even if the model itself uses
   another representation or distance. Reserve the two validation views for
   checking shortlisted settings after training selection.
2. Calculate silhouette on up to 3,000 fixed rows and Davies–Bouldin on all
   assigned rows in each evaluation view. Record the number of clusters, size
   of each cluster, and assignment coverage. Label `-1` denotes noise. Drop that
   label from cluster-only metrics and leave undefined scores empty in the report.
3. For screening, rank defined trials by coverage-adjusted sample silhouette,
   calculated as `assigned_fraction * (1 + assigned_silhouette) - 1`. This gives
   each unassigned sampled row the minimum possible score while preserving the
   ordinary score when coverage is complete. Break ties by lower Davies–Bouldin,
   then fewer clusters. Keep the original silhouette and coverage visible so a
   density method's trade-off is reviewable. Inertia and mixture BIC are
   diagnostics for the method and representation that produced them.
4. Before choosing the final model, check shortlisted solutions across seeds,
   resamples, and arrival periods. Review the profiles in booking units and
   check whether small groups persist or repeat a simple booking rule. After
   locking the configuration, fit the scalable methods to the full H2 dataset
   in a separate descriptive run.

## Reference results

| Fit scope | Fit silhouette | Fit Davies–Bouldin | Validation silhouette | Unseen validation silhouette |
|---|---:|---:|---:|---:|
| Historical | 0.197657 | 1.812537 | 0.200427 | 0.195979 |
| Common sample | 0.345451 | 1.004884 | 0.355995 | 0.359907 |

The historical fit reproduced the committed metrics. Of the 11,887 validation
bookings, 9,720 had unseen feature combinations. The common-sample fit used 32
encoded columns and placed 7,429 of its 8,000 bookings in one cluster. The two
fit scopes use different rows and encodings, so the comparison across algorithms
starts from the common sample and inspects cluster sizes alongside the scores.

## Six-method comparison

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-clustering.txt
.\.venv\Scripts\python.exe -m hotel_booking.clustering_comparison
```

The command compares all six methods. For a targeted run, pass `--methods`
followed by one or more of `kmeans`, `agglomerative`, `dbscan`, `gmm`,
`kprototypes`, and `hdbscan`. Each run writes `comparison.csv`, `report.json`,
and an agglomerative dendrogram when applicable to a new directory under
`tmp/clustering-comparison`. `--output <directory>` changes the parent directory.

| Method | Baseline | Tuning grid |
|---|---|---|
| K-Means | `k=3`, 10 restarts | `k=2–12` with 50 restarts |
| Agglomerative | Ward linkage, `k=3` | Ward, average, and complete linkage with `k ∈ {2, 3, 4, 6, 8}` |
| DBSCAN | `eps=0.5`, `min_samples=5` | `min_samples ∈ {5, 10, 20}` and the 50th, 65th, 80th, 90th, and 95th percentiles of its training neighbor distance, discarding zero and duplicate radii per setting |
| Gaussian mixture | 3 components, diagonal covariance, `reg_covar=0.001`, 1 restart | 2, 3, 4, 6, or 8 components, diagonal, tied, or full covariance, `reg_covar ∈ {0.001, 0.01}`, 2 restarts |
| K-Prototypes | `k=3`, automatic `gamma`, Cao initialization, 1 restart | `k ∈ {2, 3, 4, 6, 8}`, automatic `gamma` scaled by 0.5, 1, or 2, 2 restarts |
| HDBSCAN | `min_cluster_size=50`, `min_samples=10`, excess-of-mass selection | `min_cluster_size ∈ {25, 50, 100, 200}`, `min_samples ∈ {5, 10, 20}`, excess-of-mass or leaf selection |

The fit sample and score samples match the reference run. All methods use the
same reference encoding for evaluation. K-Prototypes fits the numeric columns
with the same transforms and receives imputed category names directly. DBSCAN
neighbor distances include the query booking itself, consistent with its
`min_samples` convention. The report includes every actual configuration and
its fit time. The comparison lists each fixed baseline, the best eligible tuning
trial, and which of the two settings screens higher. Initialization failures,
undefined scores, and unconverged mixture fits remain in the report and are
excluded from selection. The Gaussian mixture report records BIC, mean maximum
posterior probability, and the fraction of validation bookings with maximum
posterior below 0.8. [Scikit-learn clustering guide](https://scikit-learn.org/stable/modules/clustering.html) · [K-Prototypes implementation](https://github.com/nicodv/kmodes)

Validation scores are recorded for the baseline and best eligible tuning trial
for K-Means, Gaussian mixture, and K-Prototypes. Agglomerative, DBSCAN, and
scikit-learn HDBSCAN report training scores. The dendrogram uses the selected
agglomerative fit and truncates the tree to 25 leaves. These results screen
settings on one sample before the separate stability and full-H2 stages.

### H2 comparison results

The full run completed 114 trials. It reproduced the earlier common-sample
K-Means baseline and reused its fit and scoring row IDs.

| Method | Baseline adjusted silhouette | Best tuning trial adjusted silhouette | Tuned coverage | Tuned clusters | Largest tuned cluster |
|---|---:|---:|---:|---:|---:|
| K-Means | 0.3455 | 0.2086 | 100.0% | 4 | 64.4% |
| Agglomerative | 0.3455 | 0.7730 | 100.0% | 2 | 99.6% |
| DBSCAN | -0.2175 | 0.1867 | 98.1% | 3 | 92.3% |
| Gaussian mixture | 0.1953 | 0.3488 | 100.0% | 2 | 93.3% |
| K-Prototypes | 0.1113 | 0.2068 | 100.0% | 4 | 63.1% |
| HDBSCAN | -0.0203 | -0.0174 | 84.6% | 31 | 7.5% |

The tuned Ward hierarchy achieved the highest numerical score by splitting the
sample into all 35 bookings with babies and the other 7,965 bookings. The simple
rule `Babies > 0` reproduces that split. K-Prototypes produced four less
concentrated clusters with full coverage and an unseen-validation silhouette of
0.2052. K-Means retained its `k=3` baseline under the screening rule even though
the `k=4` tuning trial distributed the sample more evenly. DBSCAN tuning raised
coverage from 52.5% to 98.1% and reduced the number of clusters from 347 to 3.
