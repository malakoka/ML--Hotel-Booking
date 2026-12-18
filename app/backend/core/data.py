"""Shared cached access to the original H2 records."""

from functools import lru_cache

from hotel_booking.data import read_source

from .paths import ROOT

RAW = ROOT / "data/raw/H2.csv"


@lru_cache(maxsize=1)
def canonical():
    """Canonical H2 records; raises FileNotFoundError when the dataset is absent."""
    return read_source(RAW)[1]
