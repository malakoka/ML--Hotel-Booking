"""Recreate a frozen ADR pipeline locally when its original artifact is absent."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import ROOT, load_partition, target
from .comparison import candidate_pipelines, digest, load_pipeline, pca_pipeline, write_json
from .regression_core import booking_inputs, model_selection


def _configuration_digest(row):
    canonical = json.dumps(row, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _matches_recorded_bytes(path, expected):
    if digest(path) == expected:
        return True
    # The original run was on Windows. Allow only equivalent line endings.
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    return expected in {
        hashlib.sha256(lf).hexdigest(),
        hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest(),
    }


def load_restored_pipeline(artifacts, row):
    directory = artifacts / "restored"
    model_path = directory / row["file"]
    metadata_path = model_path.with_suffix(".json")
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Saved pipeline is missing: {artifacts / row['file']}. "
            "Run main.py regression restore with the same run and model."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["configuration_sha256"] != _configuration_digest(row):
        raise ValueError(f"The restored model configuration differs from the frozen study: {row['id']}")
    return load_pipeline(directory, {**row, "sha256": metadata["pipeline_sha256"]})


def restore_model(root=ROOT, name="study", model=None):
    """Refit just the requested configuration on the original training partition."""
    root = Path(root)
    artifacts, selection, row = model_selection(root, name, model)
    path = artifacts / row["file"]
    if path.is_file():
        if digest(path) != row["sha256"]:
            raise ValueError(f"Saved pipeline differs from the frozen study: {row['id']}")
        return path

    restored = artifacts / "restored" / row["file"]
    metadata = restored.with_suffix(".json")
    if metadata.is_file():
        load_restored_pipeline(artifacts, row)
        return restored

    for relative in ("data/processed/train.csv", "artifacts/split/assignments.csv",
                     "artifacts/split/metadata.json"):
        if not _matches_recorded_bytes(root / relative, selection["dataset_sha256"][relative]):
            raise ValueError(f"{relative} differs from the frozen study. Run main.py analyze on the original H2 source.")

    records, _ = load_partition(root, "train")
    inputs, outcome = booking_inputs(records), target(records)
    pipeline = pca_pipeline() if row["stage"] == "pca" else candidate_pipelines()[row["model"]]
    params = {f"model__{key}": value for key, value in row["model_parameters"].items()}
    pipeline.set_params(**(row["changes"] | params))
    print(f"Restoring {row['id']} from {len(inputs):,} training bookings.", flush=True)
    restored.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2), TemporaryDirectory(dir=restored.parent) as temp:
        pipeline.fit(inputs, outcome)
        pending = Path(temp) / restored.name
        joblib.dump(pipeline, pending, compress=3)
        probe = inputs.iloc[:16]
        if not np.allclose(joblib.load(pending).predict(probe), pipeline.predict(probe)):
            raise ValueError(f"The restored model failed its reload check: {row['id']}")
        pending_metadata = pending.with_suffix(".json")
        write_json(pending_metadata, {"configuration_sha256": _configuration_digest(row),
                                      "pipeline_sha256": digest(pending)})
        pending.replace(restored)
        pending_metadata.replace(metadata)
    return restored
