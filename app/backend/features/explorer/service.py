"""Per-column distributions with cancellation rate and mean ADR, computed from the canonical H2 records."""

import numpy as np
import pandas as pd

from hotel_booking.preprocessing import EXCLUSIONS

from ...core.data import canonical

TARGETS = {"IsCanceled", "ADR"}
CATEGORY_LIMIT = 15
BINS = 30


def _kind(series: pd.Series) -> str:
    if series.dtype == object:
        return "category"
    return "category" if series.nunique() <= 12 else "number"


def _label(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _range(left: float, right: float, cap: float) -> str:
    if cap > 30:
        return f"{left:.0f}–{right:.0f}"
    return f"{left:.1f}–{right:.1f}"


def columns() -> list[dict]:
    data = canonical()
    return [
        {
            "name": name,
            "kind": _kind(data[name]),
            "missing": int(data[name].isna().sum()),
            "target": name in TARGETS,
            "note": EXCLUSIONS.get(name, "") if name not in TARGETS else "Prediction target",
        }
        for name in data.columns
    ]


def column(name: str) -> dict | None:
    data = canonical()
    if name not in data.columns:
        return None

    series = data[name]
    kind = _kind(series)
    frame = pd.DataFrame({"value": series, "IsCanceled": data.IsCanceled, "ADR": data.ADR})

    if kind == "category":
        frame["value"] = frame["value"].map(_label).str.strip()
        counts = frame.groupby("value").agg(count=("value", "size"), cancel=("IsCanceled", "mean"), adr=("ADR", "mean"))
        counts = counts.sort_values("count", ascending=False)
        top = counts.head(CATEGORY_LIMIT)
        return {
            "name": name,
            "kind": kind,
            "unique": int(series.nunique()),
            "missing": int(series.isna().sum()),
            "shown": len(top),
            "bins": [
                {"label": str(label), "count": int(row["count"]), "cancel_rate": round(float(row.cancel), 4), "adr": round(float(row.adr), 2)}
                for label, row in top.iterrows()
            ],
        }

    values = series.dropna()
    # Heavy right tails (lead time, ADR) would flatten the chart, so cap at the 99.5th percentile.
    cap = float(values.quantile(0.995))
    clipped = frame[frame.value.notna() & (frame.value <= cap)]
    lowest = float(clipped.value.min())

    if (clipped.value % 1 == 0).all() and cap - lowest <= 40:
        # Whole-number columns read better with one bar per value than with fractional bins.
        grouped = clipped.groupby("value").agg(count=("value", "size"), cancel=("IsCanceled", "mean"), adr=("ADR", "mean"))
        labels = [str(int(v)) for v in grouped.index]
    else:
        edges = np.linspace(lowest, cap, BINS + 1)
        clipped = clipped.assign(bucket=pd.cut(clipped.value, edges, include_lowest=True))
        grouped = clipped.groupby("bucket", observed=True).agg(count=("value", "size"), cancel=("IsCanceled", "mean"), adr=("ADR", "mean"))
        labels = [_range(max(i.left, lowest), i.right, cap) for i in grouped.index]

    return {
        "name": name,
        "kind": kind,
        "unique": int(series.nunique()),
        "missing": int(series.isna().sum()),
        "stats": {
            "mean": round(float(values.mean()), 2),
            "median": round(float(values.median()), 2),
            "std": round(float(values.std()), 2),
            "min": float(values.min()),
            "max": float(values.max()),
        },
        "capped_at": round(cap, 2),
        "excluded_above": int((values > cap).sum()),
        "bins": [
            {
                "label": label,
                "count": int(row["count"]),
                "cancel_rate": round(float(row.cancel), 4),
                "adr": round(float(row.adr), 2),
            }
            for label, (_, row) in zip(labels, grouped.iterrows())
        ],
    }
