# Step 5 clustering stability

Run from the repository root and pass the `report.json` from the feature-sensitivity study.

```powershell
.\.venv\Scripts\python.exe -m hotel_booking.clustering.stability --sensitivity-report '<path-to-sensitivity-report.json>'
```

The shortlist contains the three-cluster K-Means and four-cluster K-Prototypes
solutions with `Babies` removed, plus balanced four-cluster K-Prototypes with
`Babies` removed. The configuration comes from the Step 4 report. The runner
verifies the input hashes and the fixed training sample. It fits preprocessing
from scratch on each fit sample, including the block weights used by balanced
K-Prototypes. Balanced K-Prototypes adjusts its original `gamma` by the
booking-context weight learned on that fit sample.

## Agreement checks

The reference for each candidate is its fit on the common 8,000 bookings with
seed 42. Models assign a fixed validation population with exact copies of
active training feature combinations removed. The duplicate check gives
`Babies` zero influence, matching all three models. The supervised holdout is
outside this study.

| Challenge | Design |
|---|---|
| Initialization | Four additional seeds on the exact same common training rows. |
| Training sample | Five 80% subsamples of common-sample feature groups. Identical active feature combinations enter or leave together. The seed and model settings stay fixed. |
| Arrival period | Refit on up to 8,000 training bookings with arrivals before each of three evaluation windows. Assign the fixed validation records arriving in that window. |

The arrival windows are January–June 2016, July–December 2016, and
January–August 2017. Arrival date gives a chronological check by booking
arrival. The common reference includes bookings from the whole development
period, so agreement with it measures recurrence of the reference partition.
Temporal silhouette uses an encoding fitted on the earlier booking sample.
Seed and subsample silhouettes use the fixed common reference encoding. Both
encodings give `Babies` zero distance weight.

Report adjusted Rand index (ARI) across all evaluated bookings. Match groups
one-to-one by maximizing Jaccard overlap, then report the worst group per fit
so a disappearing smaller group can be detected. The screening score is the
lowest of the median ARIs from the three challenges. Higher median temporal
silhouette breaks ties. Profiles and rule overlaps provide a practical review
before the final full-H2 fit.

## Outputs

Each run writes `agreement.csv`, `cluster_agreement.csv`, `summary.csv`,
`ranking.csv`, `cluster_profiles.csv`, `rule_overlap.csv`, `stability.png`, and
`report.json` in a new directory under `tmp/clustering-stability`. Cluster
profiles include the common reference and the chronological refits. The rule
table shows precision, recall, and Jaccard overlap for fixed rules about lead
time, stay length, party size, and online travel-agency bookings. The JSON
records the sampled row IDs and effective fit settings.

## H2 results

The study evaluated 9,688 validation bookings with unseen active feature
combinations. It completed 39 fits, including the three common-sample
references.

| Candidate | Median seed ARI | Median resample ARI | Median arrival ARI | Screening score |
|---|---:|---:|---:|---:|
| K-Means | 0.9973 | 0.9904 | 0.8361 | **0.8361** |
| Balanced K-Prototypes | 0.5930 | 0.9568 | 0.6986 | 0.5930 |
| K-Prototypes | 0.3481 | 0.9937 | 0.5836 | 0.3481 |

Carry forward the three-cluster K-Means setup with `Babies` removed. Its
arrival-window ARIs were 0.5864, 0.8361, and 0.9473 in chronological order.
The first window shows that group assignments can shift materially when the
model has only the earliest booking history. K-Prototypes was slightly more
consistent across resamples, and its assignment agreement varied much more
across initialization seeds.

In the K-Means reference, the two larger groups contained 2,368 and 6,629
bookings, with respective median lead times of 17 and 120 days. Their closest
single rules in the fixed menu had Jaccard overlaps of 0.552 and 0.539. The
691-booking group closely matched `Children > 0`, with Jaccard 0.999. Treat
that group as a recognizable family-booking segment when interpreting the
full-H2 analysis, and use the other group profiles to assess what clustering
adds beyond the simple rules.
