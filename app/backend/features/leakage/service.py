"""Column-by-task usage matrix built from the preprocessing constants, so it follows the code."""

import json

import pandas as pd

from hotel_booking import preprocessing as pre
from hotel_booking.data import SCHEMA

from ...core import regression_reports as reports
from ...core.paths import ROOT

# Engineered clustering inputs and the raw columns they come from.
DERIVED = {
    "TotalNights": ["StaysInWeekendNights", "StaysInWeekNights"],
    "HasCompany": ["Company"],
    "ChildrenMissing": ["Children"],
    "ArrivalMonthSin": ["ArrivalDateMonth"],
    "ArrivalMonthCos": ["ArrivalDateMonth"],
}
TARGETS = {"IsCanceled": "classification", "ADR": "regression"}


def _clustering_sources() -> set[str]:
    engineered = pre.CLUSTER_LOG + pre.CLUSTER_NUMERIC + pre.CLUSTER_BINARY + pre.CLUSTER_CATEGORICAL + pre.CLUSTER_CYCLIC
    sources: set[str] = set()
    for name in engineered:
        sources.update(DERIVED.get(name, [name]))
    return sources


def _json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _feature_audit() -> dict[str, dict]:
    """Per-column availability notes recorded by the regression study, if present."""
    path = ROOT / "outputs/regression/study/feature_audit.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path).fillna("")
    return {
        row.column: {"availability": row.availability, "risk": row.potential_leakage, "meaning": row.meaning}
        for row in table.itertuples()
    }


def audit() -> dict:
    supervised = set(pre.RAW_INPUTS)
    clustering = _clustering_sources()
    detail = _feature_audit()
    columns = []

    for name in SCHEMA:
        reason = pre.EXCLUSIONS.get(name, "")
        row = {"name": name, "reason": reason, "audit": detail.get(name), "tasks": {}}
        for task in ("regression", "classification", "clustering"):
            if TARGETS.get(name) == task:
                state = "target"
            elif name in pre.EXCLUSIONS:
                state = "excluded"
            elif task == "clustering":
                state = "used" if name in clustering else "unused"
            else:
                state = "used" if name in supervised else "unused"
            row["tasks"][task] = state
        columns.append(row)

    split = _json(ROOT / "artifacts/split/metadata.json")
    final = _json(ROOT / "outputs/classification/final_test_results.json")
    reduction = _json(ROOT / "outputs/pca_lda/summary.json")
    regression = reports.selection()

    safeguards = []
    if split:
        safeguards.append({
            "title": "One shared, grouped split",
            "detail": f"Rows with identical admitted inputs share a partition ({split['grouping']}). "
                      f"Seed {split['seed']}; train/validation/test rows {split['rows']['train']:,}/"
                      f"{split['rows']['validation']:,}/{split['rows']['test']:,}.",
        })
    if reduction:
        safeguards.append({
            "title": "Reducers fitted inside each fold",
            "detail": f"PCA/LDA experiments use {reduction['cv']} and passed {len(reduction['checks_passed'])} integrity checks, "
                      "including 'fitted steps saw only fold rows' and 'predictions from target-free inputs'.",
        })
    if final:
        safeguards.append({
            "title": "Test set scored once, after freezing",
            "detail": f"The classification final evaluation fit on {', '.join(final['fit_partitions'])} ({final['fit_samples']:,} rows) "
                      f"and scored {final['test_samples']:,} held-out rows with a configuration fixed by hash beforehand.",
        })
    if regression:
        safeguards.append({
            "title": "Regression frozen before the test split",
            "detail": f"The deployed model was chosen on: {regression['selection_metric'].lower()} ({regression['cv']}); "
                      "final test scores were read only afterwards.",
        })
    safeguards.append({
        "title": "Clustering is outcome-free",
        "detail": "Targets and final outcomes never enter segment discovery or parameter choice; only unsupervised criteria are used.",
    })
    safeguards.append({
        "title": "Prediction inputs are whitelisted",
        "detail": f"Both predictors accept exactly {len(pre.RAW_INPUTS)} booking-time fields; the app rejects any other field.",
    })

    return {"columns": columns, "safeguards": safeguards}
