"""Feature plugin registry: every package under app/backend/features exports `feature`."""

import importlib
import logging
import pkgutil
from dataclasses import dataclass, field
from typing import Callable

from fastapi import APIRouter

from .config import feature_enabled

log = logging.getLogger("app.registry")


@dataclass(frozen=True)
class Feature:
    id: str
    title: str
    icon: str  # lucide icon name, resolved by the frontend
    group: str  # sidebar section
    order: int
    accent: str = "violet"  # design-token name, resolved by the frontend
    description: str = ""
    router: APIRouter | None = field(default=None, compare=False)
    # Drops cached models so the next request loads freshly trained artifacts.
    reset: Callable[[], None] | None = field(default=None, compare=False)

    def manifest(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "icon": self.icon,
            "group": self.group,
            "order": self.order,
            "accent": self.accent,
            "description": self.description,
        }


def discover_features() -> tuple[list[Feature], list[dict]]:
    """Import every enabled feature package; a broken one is reported, not fatal."""
    from .. import features as package

    loaded: list[Feature] = []
    failed: list[dict] = []

    for info in pkgutil.iter_modules(package.__path__):
        if not info.ispkg or not feature_enabled(info.name):
            continue
        try:
            module = importlib.import_module(f"{package.__name__}.{info.name}")
            loaded.append(module.feature)
        except Exception as error:  # noqa: BLE001 - isolate plugin failures
            log.exception("Feature %s failed to load", info.name)
            failed.append({"id": info.name, "error": f"{type(error).__name__}: {error}"})

    return sorted(loaded, key=lambda item: item.order), failed
