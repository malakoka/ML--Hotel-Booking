"""Adapter: the only overview file that knows how the ML repository stores its data."""

import json
from functools import lru_cache

import pandas as pd

from hotel_booking.data import ARTICLE_URL, SOURCE_URL, arrival_dates, sha256

from ...core import regression_reports as reports
from ...core.data import RAW, canonical
from ...core.paths import ROOT

SPLIT_METADATA = ROOT / "artifacts/split/metadata.json"


def _number(value):
    return None if value != value else round(float(value), 2)


@lru_cache(maxsize=1)
def dataset_summary() -> dict:
    if not RAW.exists():
        return {"available": False, "reason": "data/raw/H2.csv not found", "source_url": SOURCE_URL}

    data = canonical()
    split = json.loads(SPLIT_METADATA.read_text(encoding="utf-8")) if SPLIT_METADATA.exists() else None

    columns = [
        {
            "name": name,
            "kind": "number" if str(dtype).startswith("float") else "text",
            "missing": int(data[name].isna().sum()),
            "unique": int(data[name].nunique()),
        }
        for name, dtype in data.dtypes.items()
    ]

    dates = arrival_dates(data)
    monthly = (
        data.assign(month=dates.dt.to_period("M").astype(str))
        .groupby("month")
        .agg(bookings=("IsCanceled", "size"), cancel_rate=("IsCanceled", "mean"), adr=("ADR", "mean"))
        .reset_index()
    )

    segments = data["MarketSegment"].value_counts()
    adr = data["ADR"]

    return {
        "available": True,
        "rows": int(len(data)),
        "columns": columns,
        "source_url": SOURCE_URL,
        "article_url": ARTICLE_URL,
        "source_verified": bool(split) and sha256(RAW) == split["source_sha256"],
        "cancel_rate": round(float(data["IsCanceled"].mean()), 4),
        "adr": {
            "mean": _number(adr.mean()),
            "median": _number(adr.median()),
            "min": _number(adr.min()),
            "max": _number(adr.max()),
        },
        "period": {"from": str(dates.min().date()), "to": str(dates.max().date())},
        "split": split and {"rows": split["rows"], "groups": split["groups"], "seed": split["seed"]},
        "monthly": [
            {
                "month": row.month,
                "bookings": int(row.bookings),
                "cancel_rate": round(float(row.cancel_rate), 4),
                "adr": _number(row.adr),
            }
            for row in monthly.itertuples()
        ],
        "segments": [{"name": name.strip(), "bookings": int(count)} for name, count in segments.items()],
    }


def selected_models() -> list[dict]:
    """Headline result of each task's final model, read from the committed reports."""
    tiles = []

    study, table = reports.selection(), reports.comparison()
    if study and table is not None:
        row = table[table.id == study["selected"]].iloc[0]
        tiles.append({
            "task": "ADR regression", "icon": "Banknote", "accent": "cyan", "link": "/adr",
            "model": f"{reports.NAMES.get(row.model, row.model)} ({row.stage})",
            "headline": {"label": "CV RMSE", "value": f"{row.cv_RMSE:.2f}"},
            "facts": [("CV MAE", f"{row.cv_MAE:.2f}"), ("Validation RMSE", f"{row.validation_RMSE:.2f}"),
                      ("Test RMSE", f"{row.test_RMSE:.2f}")],
            "note": "Chosen on grouped-CV RMSE before the test split was read.",
        })

    config = ROOT / "outputs/classification/final_configuration.json"
    if config.exists():
        chosen = json.loads(config.read_text(encoding="utf-8"))["selected_configuration"]
        final = ROOT / "outputs/classification/final_test_results.json"
        test = {}
        if final.exists():
            test = next((r for r in json.loads(final.read_text(encoding="utf-8"))["results"]
                         if r["model"] == chosen["model"] and r["stage"] == chosen["stage"]), {})
        names = {"rf": "Random Forest", "gnb": "Gaussian Naive Bayes", "logistic": "Logistic Regression"}
        tiles.append({
            "task": "Cancellation", "icon": "CalendarX2", "accent": "rose", "link": "/cancellation",
            "model": f"{names.get(chosen['model'], chosen['model'])} ({chosen['stage']})",
            "headline": {"label": "CV F1", "value": f"{chosen['cv_f1_mean'] * 100:.1f}%"},
            "facts": [("Validation ROC-AUC", f"{chosen['validation_roc_auc'] * 100:.1f}%"),
                      ("Test F1", f"{test['f1'] * 100:.1f}%" if test else "n/a"),
                      ("Threshold", str(chosen["threshold"]))],
            "note": "Chosen on mean grouped-CV F1; the configuration was frozen before testing.",
        })

    comparison = ROOT / "outputs/clustering/final/comparison.csv"
    if comparison.exists():
        row = pd.read_csv(comparison).query("configuration == 'selected'").iloc[0]
        tiles.append({
            "task": "Segmentation", "icon": "Orbit", "accent": "emerald", "link": "/clustering",
            "model": f"K-Means, k={int(row.clusters)}",
            "headline": {"label": "Silhouette", "value": f"{row.silhouette_without_babies:.3f}"},
            "facts": [("Davies-Bouldin", f"{row.davies_bouldin_without_babies:.2f}"),
                      ("Largest segment", f"{row.largest_cluster_fraction * 100:.0f}%"), ("Bookings", "79,330")],
            "note": "Descriptive fit on all H2 bookings with no outcome labels.",
        })
    return tiles
