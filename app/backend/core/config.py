import tomllib
from functools import lru_cache

from .paths import CONFIG_PATH


@lru_cache(maxsize=1)
def load_config() -> dict:
    with CONFIG_PATH.open("rb") as file:
        return tomllib.load(file)


def feature_enabled(feature_id: str) -> bool:
    return load_config().get("features", {}).get(feature_id, {}).get("enabled", True)
