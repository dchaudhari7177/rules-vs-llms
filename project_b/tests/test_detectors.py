"""Fast checks on a tiny synthetic batch: each rule fires on its fault and stays quiet on clean rows."""

import numpy as np
import pandas as pd
import pytest

from project_b.common import SCHEMA
from project_b.detectors import rules
from project_b.injector import inject


def _batch(n=200, seed=0):
    rng = np.random.default_rng(seed)
    created = pd.Timestamp("2023-08-01") + pd.to_timedelta(rng.integers(0, 86400 * 20, n), unit="s")
    df = pd.DataFrame({c: [f"{c}-{i}" for i in range(n)] for c in SCHEMA})
    df["unique_key"] = [str(60000000 + i) for i in range(n)]
    df["created_date"] = [t.strftime("%Y-%m-%dT%H:%M:%S.000") for t in created]
    df["closed_date"] = [(t + pd.Timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%S.000") for t in created]
    df["resolution_action_updated_date"] = df["closed_date"]
    df["agency"] = rng.choice(["NYPD", "DSNY", "HPD"], n)
    df["complaint_type"] = "Noise - Residential"
    df["descriptor"] = "Loud Music/Party"
    df["status"] = "Closed"
    df["resolution_description"] = "The Police Department responded to the complaint and took action to fix the condition."
    df["borough"] = "BROOKLYN"
    df["incident_zip"] = "11201"
    df["latitude"] = rng.uniform(40.6, 40.7, n)
    df["longitude"] = rng.uniform(-74.0, -73.9, n)
    return df


REF = {"zip_borough": {"11201": "BROOKLYN", "10001": "MANHATTAN"}, "zips_by_borough": {"BROOKLYN": ["11201"], "MANHATTAN": ["10001"]},
       "descriptors_by_type": {"Noise - Residential": ["Loud Music/Party"], "Illegal Parking": ["Blocked Hydrant"]},
       "valid_pairs": {("Noise - Residential", "Loud Music/Party"), ("Illegal Parking", "Blocked Hydrant")}}


@pytest.mark.parametrize("problem,det", [("a", rules.SchemaColumns), ("b", rules.NumericType), ("c", rules.DateFormat),
                                         ("d", rules.CoordinateRange), ("e", rules.ExactDuplicates), ("h", rules.ClosedBeforeCreated),
                                         ("i", rules.ZipBoroughLookup), ("j", rules.AllowedPairs), ("k", rules.StatusKeywords)])
def test_rule_fires_on_fault_and_not_on_clean(problem, det):
    clean = _batch()
    d = det().fit(None, REF)
    assert not d.detect(clean).batch_alert
    inj = inject(clean, problem, 0.05, seed=1, ref=REF)
    res = d.detect(inj.batch)
    assert res.batch_alert
    if res.row_flags is not None and not inj.batch_level:
        assert (res.row_flags.reindex(inj.row_labels.index, fill_value=False) & inj.row_labels).sum() >= 0.8 * inj.row_labels.sum()


def test_pii_regex_finds_phones_and_emails_only():
    b = _batch()
    b.loc[3, "resolution_description"] += " Call back at 718-555-0142."
    b.loc[4, "resolution_description"] += " Contact jane.doe@gmail.com."
    b.loc[5, "resolution_description"] += " Spoke with Priya Patel."
    flags = rules.PIIRegex().detect(b).row_flags
    assert flags[3] and flags[4] and not flags[5]  # names are out of reach for a regex - by design
