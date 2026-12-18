"""Run allowlisted maintenance commands (from config.toml) as background subprocesses."""

import subprocess
import sys
import threading
from collections import deque
from datetime import datetime

from .config import load_config
from .paths import ROOT

MAX_LINES = 400
_runs: dict[str, dict] = {}
_lock = threading.Lock()


def _specs() -> dict[str, dict]:
    return {spec["id"]: spec for spec in load_config().get("jobs", [])}


def _public(spec: dict, run: dict | None) -> dict:
    return {
        "id": spec["id"],
        "label": spec["label"],
        "task": spec["task"],
        "description": spec.get("description", ""),
        "command": "python " + " ".join(spec["args"]),
        "status": run["status"] if run else "idle",
        "started": run["started"] if run else None,
        "finished": run["finished"] if run else None,
        "exit_code": run["exit_code"] if run else None,
        "log": list(run["log"]) if run else [],
    }


def list_jobs() -> list[dict]:
    with _lock:
        return [_public(spec, _runs.get(key)) for key, spec in _specs().items()]


def get_job(job_id: str) -> dict | None:
    spec = _specs().get(job_id)
    if spec is None:
        return None
    with _lock:
        return _public(spec, _runs.get(job_id))


def _pump(job_id: str, process: subprocess.Popen, on_success) -> None:
    run = _runs[job_id]
    for line in process.stdout:
        run["log"].append(line.rstrip())
    code = process.wait()
    run["exit_code"], run["finished"] = code, datetime.now().isoformat(timespec="seconds")
    run["status"] = "succeeded" if code == 0 else "failed"
    if code == 0:
        on_success()


def start_job(job_id: str, on_success=lambda: None) -> dict | None:
    """Start a configured job; returns None for unknown ids. Never accepts caller-supplied arguments."""
    spec = _specs().get(job_id)
    if spec is None:
        return None

    with _lock:
        current = _runs.get(job_id)
        if current and current["status"] == "running":
            return _public(spec, current)
        _runs[job_id] = {
            "status": "running",
            "started": datetime.now().isoformat(timespec="seconds"),
            "finished": None,
            "exit_code": None,
            "log": deque(maxlen=MAX_LINES),
        }
        process = subprocess.Popen(
            [sys.executable, *spec["args"]],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        threading.Thread(target=_pump, args=(job_id, process, on_success), daemon=True).start()
        return _public(spec, _runs[job_id])
