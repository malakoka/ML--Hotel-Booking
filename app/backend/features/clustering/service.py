"""Adapter for the final K-Means segmentation: committed reports, figures and a segment finder."""

import json
import threading

import joblib
import pandas as pd

from ...core.config import load_config
from ...core.errors import ArtifactUnavailable
from ...core.files import newest
from ...core.paths import ROOT

FINAL = ROOT / "outputs/clustering/final"
APP_ARTIFACTS = ROOT / "artifacts/clustering/app"
HINT = "python -m app.backend.features.clustering.refit"

PROFILE_COLUMNS = [
    "cluster", "bookings", "fraction", "lead_time_median_days", "total_nights_median", "adults_mean",
    "children_mean", "repeated_guest_fraction", "company_fraction", "MarketSegment_mode",
    "MarketSegment_mode_fraction", "CustomerType_mode", "Meal_mode", "ReservedRoomType_mode",
]

_lock = threading.Lock()
_model = None


def _labels() -> dict[int, dict]:
    raw = load_config().get("clustering", {}).get("segments", {})
    return {int(k): v for k, v in raw.items()}


def _table(name: str) -> pd.DataFrame | None:
    path = FINAL / name
    return pd.read_csv(path) if path.exists() else None


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records"))


def summary() -> dict:
    profiles, comparison, overlap = _table("cluster_profiles.csv"), _table("comparison.csv"), _table("rule_overlap.csv")
    if profiles is None:
        return {"available": False, "reason": "outputs/clustering/final not found on this branch."}

    selected = profiles[profiles.configuration == "selected"][PROFILE_COLUMNS]
    labels = _labels()
    segments = []
    for row in _records(selected):
        info = labels.get(int(row["cluster"]), {})
        rules = []
        if overlap is not None:
            top = overlap[overlap.cluster == row["cluster"]].sort_values("jaccard", ascending=False).head(2)
            rules = _records(top[["rule", "precision", "recall", "jaccard"]])
        segments.append({**row, "name": info.get("name", f"Cluster {row['cluster']}"),
                         "blurb": info.get("blurb", ""), "rules": rules})

    return {
        "available": True,
        "segments": segments,
        "comparison": comparison is not None and _records(comparison) or [],
        "total": int(selected.bookings.sum()),
    }


def k_selection() -> dict:
    audit = ROOT / "outputs/clustering/audit"
    if not (audit / "k_summary.csv").exists():
        return {"available": False, "reason": "outputs/clustering/audit not found."}

    table = pd.read_csv(audit / "k_summary.csv")
    info = json.loads((audit / "summary.json").read_text(encoding="utf-8"))
    subsample = pd.read_csv(audit / "subsample_stability.csv").groupby("k").ari_against_full_training_reference.mean()

    rows = [
        {
            "k": int(r.k),
            "inertia": r.inertia_median,
            "silhouette": None if pd.isna(r.silhouette_median) else r.silhouette_median,
            "silhouette_min": None if pd.isna(r.silhouette_min) else r.silhouette_min,
            "silhouette_max": None if pd.isna(r.silhouette_max) else r.silhouette_max,
            "davies_bouldin": None if pd.isna(r.db_median) else r.db_median,
            "init_ari": None if pd.isna(r.pairwise_initialization_ari_mean) else r.pairwise_initialization_ari_mean,
            "smallest_cluster": r.min_cluster_fraction_min,
            "subsample_ari": float(subsample[int(r.k)]) if int(r.k) in subsample.index else None,
        }
        for r in table.itertuples()
    ]
    return {
        "available": True,
        "rows": rows,
        "training_rows": info["training_rows"],
        "seeds": len(info["fit_seeds"]),
        "elbow_hints": info["elbow_range_hints"],
        "limitations": info["limitations"],
    }


def scatter() -> dict:
    path = APP_ARTIFACTS / "scatter.json"
    if not path.exists():
        raise ArtifactUnavailable("The interactive cluster map has not been generated yet.", HINT)
    return json.loads(path.read_text(encoding="utf-8"))


def figures() -> list[dict]:
    items = []
    for name, label in (("segmentation_pca.png", "Selected segmentation (PCA view)"),):
        if (FINAL / name).exists():
            items.append({"name": name, "label": label})
    if _dendrogram():
        items.append({"name": "dendrogram.png", "label": "Agglomerative dendrogram"})
    return items


def _dendrogram():
    return newest("tmp/clustering-comparison/run-*/agglomerative_dendrogram.png")


def figure_path(name: str):
    if name == "segmentation_pca.png":
        path = FINAL / name
        return path if path.exists() else None
    if name == "dendrogram.png":
        return _dendrogram()
    return None


def _load():
    global _model
    with _lock:
        if _model is None:
            if not (APP_ARTIFACTS / "segmentation.joblib").exists():
                raise ArtifactUnavailable("No segmentation model is available on this machine.", HINT)
            _model = (
                joblib.load(APP_ARTIFACTS / "segmentation.joblib"),
                joblib.load(APP_ARTIFACTS / "pca.joblib"),
            )
        return _model


def reset() -> None:
    global _model
    with _lock:
        _model = None


def segment(clean: dict) -> dict:
    model, pca = _load()
    frame = pd.DataFrame([clean]).astype("string")
    cluster = int(model.predict(frame)[0])

    features = model[:-1].transform(frame)
    features = features.toarray() if hasattr(features, "toarray") else features
    x, y = pca.transform(features)[0]

    info = _labels().get(cluster, {})
    return {
        "cluster": cluster,
        "name": info.get("name", f"Cluster {cluster}"),
        "blurb": info.get("blurb", ""),
        "x": float(x),
        "y": float(y),
    }
