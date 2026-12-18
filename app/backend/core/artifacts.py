"""Availability checks for locally generated (git-ignored) model artifacts."""

import os
from datetime import datetime

from .config import load_config
from .paths import ROOT


def _check(spec: dict) -> dict:
    matches = sorted(ROOT.glob(spec["path"]))
    readable = []
    locked = 0

    for match in matches:
        try:
            if match.is_dir():
                os.listdir(match)
            readable.append(match)
        except PermissionError:
            locked += 1

    if readable:
        newest = max(readable, key=lambda item: item.stat().st_mtime)
        status = "ready"
        detail = newest.relative_to(ROOT).as_posix()
        updated = datetime.fromtimestamp(newest.stat().st_mtime).isoformat(timespec="seconds")
    elif locked:
        status, detail, updated = "locked", f"{locked} match(es) not readable by this user", None
    else:
        status, detail, updated = "missing", spec["path"], None

    return {
        "id": spec["id"],
        "label": spec["label"],
        "task": spec["task"],
        "status": status,
        "detail": detail,
        "updated": updated,
        "hint": spec.get("hint"),
    }


def artifact_status() -> list[dict]:
    return [_check(spec) for spec in load_config().get("artifacts", [])]
