from pathlib import Path

from .paths import ROOT


def newest(pattern: str) -> Path | None:
    """Most recently modified readable match; unreadable (locked) matches are skipped."""
    best, best_time = None, -1.0
    for path in ROOT.glob(pattern):
        try:
            modified = path.stat().st_mtime
        except PermissionError:
            continue
        if modified > best_time:
            best, best_time = path, modified
    return best
