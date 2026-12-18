# Hotel Intelligence Console (application guide)

A local web application that wraps every result of the CSE382 City Hotel (H2) project: data exploration,
ADR regression, cancellation classification, clustering, PCA/LDA, tuning and the leakage audit. It satisfies the
"End-to-End Application" requirement: browse results, load or train models, compare models, predict from a
booking form, and inspect the selected models.

It is a thin layer over the `hotel_booking` package. It never re-implements model code and it never reads the
supervised test split except through results the team already committed.

## Contents

1. [Run it](#run-it)
2. [Pages](#pages)
3. [Fresh checkout setup](#fresh-checkout-setup)
4. [Pre-demo check](#pre-demo-check)
5. [Architecture](#architecture)
6. [Configuration](#configuration)
7. [Changing or adding a feature](#changing-or-adding-a-feature)
8. [HTTP API](#http-api)
9. [Tests](#tests)
10. [Known limitations](#known-limitations)
11. [Troubleshooting](#troubleshooting)

## Run it

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe run_app.py
```

The app opens at <http://127.0.0.1:8000>. Options:

| Option | Effect |
|---|---|
| `--port 8001` | Use another port. If the port is busy the launcher picks the next free one and prints it. |
| `--no-browser` | Do not open the browser. |
| `--dev` | Reload the backend when Python files change. |
| `--check` | Test every feature and artifact, print PASS/WARN/FAIL, then exit. See [Pre-demo check](#pre-demo-check). |

Stop the server with `Ctrl+C`. Node.js is not needed to run the app, only to rebuild the interface.

## Pages

| Page | What it does |
|---|---|
| **Overview** | Dataset facts (79,330 bookings, source SHA-256 verified), the selected model for each task, bookings and cancellations by month, market segments, the shared split and artifact health. |
| **Data Explorer** | Distribution of any of the 31 columns with cancellation rate or mean ADR overlaid. Columns kept out of the models are flagged with the reason. |
| **ADR Predictor** | Enter a booking and get an ADR estimate. A picker selects any saved regression model; the deployed model is the default. CatBoost models also show which inputs moved the estimate. Shows cross-validation, validation and test scores for the chosen model. |
| **Cancellation Predictor** | Probability of cancellation from the frozen Random Forest, a gauge with the decision threshold, the model's scores and its main drivers. |
| **Model Comparison** | Baseline versus tuned results for regression, classification, clustering and PCA/LDA, as a chart and a table with the best value per column highlighted. |
| **Hyperparameter Tuning** | For each model: the search space, the best configuration, every trial and the baseline. Covers classification, clustering and regression. |
| **Clustering Studio** | The three final segments, an interactive map of 8,000 sampled bookings, the k-selection evidence (silhouette, elbow, Davies-Bouldin, stability), a segment finder for a new booking, and the saved figures. |
| **PCA and LDA** | Explained variance, original versus PCA versus LDA scores, figures and integrity checks. |
| **Leakage Audit** | Every column against regression, classification and clustering (used, excluded, target, not selected), with the reason, plus the safeguards the pipelines follow. |
| **Model Lab** | Run the allowed maintenance jobs (restore or train models, refit the segmentation) with live logs, and see which local artifacts are ready. |

`Ctrl+K` opens a command palette to jump between pages. The sun/moon button switches theme.

## Fresh checkout setup

Trained models and fitted pipelines are not stored in Git (project rule), so a new machine needs them generated
once. Run from the repository root.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
# Place the original H2.csv at data/raw/H2.csv (README: "Setup and run"), then:
.\.venv\Scripts\python.exe prepare.py

# ADR model: refits only the deployed configuration on the training partition
.\.venv\Scripts\python.exe main.py regression restore

# Cancellation model: follow docs/classification.md ("Artifact Setup"), then
.\.venv\Scripts\python.exe -m hotel_booking.classification_predict register

# Segment finder and cluster map
.\.venv\Scripts\python.exe -m app.backend.features.clustering.refit

# Web interface (once, requires Node.js 18+)
cd app\frontend
npm install
npm run build
```

The Model Lab page can run the ADR restore and the segmentation refit for you. Extra ADR models appear in the picker
after `main.py regression restore --model <id>` (for example `random_forest__tuned`), or after the full
`main.py regression --run reproduction train` (about 20 minutes). The app looks in each run listed under
`[regression] runs` in `app/config.toml` and uses the first one that has the model.

The interface build (`app/frontend/dist`) is not committed. Without it the API still works but the page is blank;
`run_app.py` prints a reminder.

## Pre-demo check

```powershell
.\.venv\Scripts\python.exe run_app.py --check
```

This loads every feature, runs a prediction through each predictor, and reads every results page in-process. Expected
on a ready machine: no failures. One warning is normal if the packaged final clustering run is unreadable
(see [Known limitations](#known-limitations)); the app does not need it. Do this before the live discussion.

## Architecture

```mermaid
flowchart LR
  UI[React interface] -->|/api| API[FastAPI]
  API --> REG[Feature registry]
  REG --> F[Feature packages]
  F --> A[Adapters]
  A --> ML[hotel_booking, outputs, artifacts]
```

```
run_app.py                     launcher (--check, --dev, port handling)
app/
  config.toml                  feature switches, artifact health list, Model Lab jobs, regression runs, segment names
  backend/
    main.py                    builds the FastAPI app, mounts feature routers, serves the built interface
    selfcheck.py               the --check implementation
    core/                      registry, config, artifact health, job runner, booking schema, shared data helpers
    features/<id>/             one folder per feature: __init__.py (manifest), router.py, service.py
  frontend/
    src/core/                  shell: sidebar, header, command palette, theme, API client, module registry
    src/features/<id>/         one folder per page: index.ts (descriptor) and the page component
    src/shared/                BookingForm and ArtifactList, reused by several pages
    src/ui/                    design kit and chart wrapper
```

Design rules that keep it modular:

- **Features are plugins.** The backend imports every package under `features/`; the frontend finds every
  `features/*/index.ts`. The sidebar, route and command palette entry come from the backend manifest, so nothing else
  needs editing.
- **Adapters isolate the ML code.** Each feature's `service.py` is the only place that knows how the repository stores
  its models and reports. If the ML code or file layout changes, fix the adapter.
- **A broken feature does not take the app down.** Import failures are reported at startup and on `/api/meta`, and a
  page crash is caught by an error boundary.
- **Missing artifacts give guidance, not errors.** Services raise a "not available" response that includes the
  command that creates the file.
- **The booking form is generated from a schema.** `app/backend/core/booking.py` defines the 19 input fields and their
  validation once; both predictors and the segment finder use it.
- **Jobs are an allowlist.** The Model Lab runs only the commands listed in `config.toml`, with fixed arguments.
  Nothing from the browser reaches a command line, and no job reads the test split.

## Configuration

Everything configurable lives in `app/config.toml`.

| Section | Purpose |
|---|---|
| `[app]` | Title, subtitle, repository link. |
| `[features.<id>]` | `enabled = false` hides a feature; its folder is never imported. |
| `[regression]` | `runs`: runs searched for fitted ADR pipelines, in order. `report`: the committed study shown in tables. |
| `[clustering.segments.N]` | Human name and description for each cluster number. Edit if the segmentation is refit. |
| `[[artifacts]]` | Files checked for the health badge. `path` may contain globs. |
| `[[jobs]]` | Model Lab commands: `id`, `label`, `task`, `description`, `args`, and `reloads` (features whose cached models are dropped after a successful run). |

## Changing or adding a feature

**Swap or add a model for an existing task.** Change the adapter (`service.py` or `sources.py`) of the affected
features. The ADR picker already lists every model found in the study, so a new regression model shows up after its
results are in `outputs/regression/<report>/comparison.csv` and its pipeline is saved.

**Add a table to Model Comparison or Tuning.** Write one function returning the standard shape and register it in
`TASKS` in `features/comparison/sources.py` or `features/tuning/sources.py`. The page renders any registered task.

**Add a new page.**

1. Backend: create `app/backend/features/<id>/` with `__init__.py` exporting
   `feature = Feature(id, title, icon, group, order, accent, description, router=router)`, plus `router.py` and
   `service.py`.
2. Frontend: create `app/frontend/src/features/<id>/index.ts`
   exporting `{ id: "<id>", page: () => import("./<Name>Page") }` and the page component.
3. Rebuild the interface (`npm run build`). The page appears in the sidebar by `group` and `order`.

`icon` is a Lucide icon name; `accent` is one of `violet`, `cyan`, `emerald`, `amber`, `rose`, `sky`.

## HTTP API

Interactive documentation is served at `/api/docs`. Main routes:

| Route | Purpose |
|---|---|
| `GET /api/meta`, `GET /api/health` | Feature manifests and failures; artifact health. |
| `GET /api/overview/dataset`, `/selected`, `/artifacts` | Dataset summary, selected models, artifact list. |
| `GET /api/explorer/columns`, `/column/{name}` | Column list; one column's distribution. |
| `GET /api/adr/schema`, `/models`, `/model?id=`; `POST /api/adr/predict` | Booking form schema, saved models, one model's scores, prediction (`{booking, model?}`). |
| `GET /api/cancellation/schema`, `/model`; `POST /api/cancellation/predict` | Same for cancellation. |
| `GET /api/comparison/tasks`, `/{task}`; `GET /api/tuning/tasks`, `/{task}` | Result tables. |
| `GET /api/clustering/summary`, `/scatter`, `/k-selection`, `/figures`, `/figure/{name}`; `POST /api/clustering/segment` | Clustering data and the segment finder. |
| `GET /api/dimensionality/summary`, `/figure/{name}` | PCA/LDA. |
| `GET /api/leakage/audit` | Leakage matrix and safeguards. |
| `GET /api/lab/jobs`, `/jobs/{id}`, `/artifacts`; `POST /api/lab/jobs/{id}/run` | Job list, status and logs, start a job. |

A booking is an object with exactly the 19 input fields (see `GET /api/adr/schema`). Invalid input returns `422`
with the reason; a missing model returns `503` with the command that creates it.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_app_registry tests.test_app_features
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Prediction tests skip themselves when a model has not been generated on the machine.

## Known limitations

- **Locked clustering artifacts.** On the development machine the folders `artifacts/clustering/final/run-*` and some
  `tmp/clustering-*` runs were created with access rights the current user cannot read. The app skips them, shows
  "Locked" in the artifact list, and serves the segment finder from its own refit, whose cluster sizes
  (5,083 / 51,680 / 22,567) match the committed final profiles. Taking ownership from an elevated PowerShell
  (`takeown /F <folder> /R /D Y`) or regenerating those runs removes the warning.
- **Clustering comparison and tuning read `tmp/`.** Those tables come from the newest readable
  `tmp/clustering-comparison/run-*`, which Git ignores. Regenerate with
  `python -m hotel_booking.clustering.comparison` if it is missing.
- **Reused test split.** The regression and classification test scores come from a holdout the project already used
  earlier. The app labels them accordingly and never recomputes them. The deployed regression model (CatBoost, tuned)
  was chosen on cross-validation RMSE; the tuned Random Forest scores lower on the test split (20.57 versus 33.57).
- **Windows-first.** Commands and paths are written for PowerShell on Windows.
- **Frozen environments.** The classification predictor verifies package versions against its frozen configuration, so
  run the app in the project `.venv`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Blank page or "Backend unreachable" | Start with `run_app.py` from the repository root. Build the interface if `app/frontend/dist` is missing. |
| "Port 8000 is busy" | An older server is still running. The launcher uses the next port; close the old one when convenient. |
| A predictor shows "Not available on this machine yet" | Run the command shown in the message, or the matching Model Lab job. |
| Cancellation predictor says the model is not ready | Version mismatch or unregistered artifact: reinstall `requirements.txt` and repeat the steps in `docs/classification.md`. |
| ADR picker lists a model as "not restored" | `main.py regression restore --model <id>`. |
| Segment finder or cluster map unavailable | Model Lab, "Refit segmentation". |
| `--check` reports a FAIL | The line names the feature and the reason; fix that artifact and run it again. |
