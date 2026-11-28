"""Shared paths, the canonical schema and data loading for Project B."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data" / "nyc311_2023_sample.parquet"
RESULTS = ROOT / "results"

# The contract every batch is checked against.
SCHEMA = {
    "unique_key": "int",
    "created_date": "datetime",
    "closed_date": "datetime",
    "agency": "str",
    "agency_name": "str",
    "complaint_type": "str",
    "descriptor": "str",
    "location_type": "str",
    "incident_zip": "zip",
    "incident_address": "str",
    "city": "str",
    "status": "str",
    "resolution_description": "str",
    "resolution_action_updated_date": "datetime",
    "community_board": "str",
    "borough": "str",
    "latitude": "float",
    "longitude": "float",
    "open_data_channel_type": "str",
    "address_type": "str",
}
DATE_COLS = [c for c, t in SCHEMA.items() if t == "datetime"]
ISO_FORMAT = "%Y-%m-%dT%H:%M:%S.%f"  # what the API delivers, e.g. 2023-12-31T23:59:42.000
NUMERIC_COLS = ["latitude", "longitude"]


@lru_cache(maxsize=1)
def load_sample() -> pd.DataFrame:
    """Raw sample as delivered: every column a string, None = missing."""
    return pd.read_parquet(DATA)


def typed(df: pd.DataFrame) -> pd.DataFrame:
    """Batch in its canonical in-memory form: floats for coordinates, strings elsewhere.

    The ingestion layer delivers coordinates as numbers; the injector's 'type change' problem
    turns some of them back into strings, which a schema check must catch.
    """
    out = df.copy()
    for c in NUMERIC_COLS:
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out
