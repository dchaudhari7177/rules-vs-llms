"""Download the NYC 311 2023 sample used by Project B.

Source: NYC Open Data, 311 Service Requests from 2010 to Present (dataset erm2-nwe9),
filtered to requests created in calendar year 2023 (3,224,723 rows).

The full year is ~3.2M rows; this machine profiles the full year with
server-side aggregate queries (``profile.py``) and pulls a 6% systematic sample
for the detectors: every request whose unique_key ends in 07, 17, 31, 58, 83 or 94.
unique_key is assigned sequentially, so its last two digits are independent of
agency, complaint and date. The sample is saved as Parquet and committed, so
every number downstream is reproducible even if NYC edits records later.

Run:  python -m project_b.data.download
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
WHERE_2023 = "created_date between '2023-01-01T00:00:00' and '2023-12-31T23:59:59'"
SUFFIXES = ("07", "17", "31", "58", "83", "94")
COLUMNS = [
    "unique_key", "created_date", "closed_date", "agency", "agency_name", "complaint_type", "descriptor",
    "location_type", "incident_zip", "incident_address", "city", "status", "resolution_description",
    "resolution_action_updated_date", "community_board", "borough", "latitude", "longitude",
    "open_data_channel_type", "address_type",
]
OUT = Path(__file__).resolve().parent / "nyc311_2023_sample.parquet"
PAGE = 50000


def fetch() -> pd.DataFrame:
    where = WHERE_2023 + " AND (" + " OR ".join(f"unique_key like '%{s}'" for s in SUFFIXES) + ")"
    frames, offset = [], 0
    while True:
        params = {"$select": ",".join(COLUMNS), "$where": where, "$order": "unique_key", "$limit": PAGE, "$offset": offset}
        for attempt in range(5):
            r = requests.get(API, params=params, timeout=300)
            if r.ok:
                break
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        page = pd.read_csv(io.StringIO(r.text), dtype=str, keep_default_na=False)
        frames.append(page)
        print(f"  offset {offset}: {len(page)} rows", file=sys.stderr)
        if len(page) < PAGE:
            break
        offset += PAGE
    df = pd.concat(frames, ignore_index=True)
    return df


def main() -> None:
    df = fetch()
    # Keep everything as raw strings: empty string = missing. Typing happens in the detectors,
    # because "numbers arriving as strings" is one of the problems we must detect.
    df = df.replace({"": None})
    df.to_parquet(OUT, index=False, compression="zstd")
    print(f"wrote {len(df):,} rows, {OUT.stat().st_size / 1e6:.1f} MB -> {OUT.name}")


if __name__ == "__main__":
    main()
