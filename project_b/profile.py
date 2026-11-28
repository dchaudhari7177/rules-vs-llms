"""Task 1: profile the raw 2023 data for quality problems that already exist.

Two passes:
  * full year (3.2M rows): server-side SoQL counts against the NYC Open Data API, with three example
    unique_keys per problem. Cached in results/b_profile_full.json (``--refresh`` re-queries).
  * 6% sample: checks SoQL cannot express (duplicates, ZIP/borough agreement, mojibake, PII in free
    text, complaint/descriptor rarity). Counts are scaled to the year with the sampling fraction.

Run:  python -m project_b.profile [--refresh]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import requests

from project_b.common import load_sample, RESULTS

API = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
Y = "created_date between '2023-01-01T00:00:00' and '2023-12-31T23:59:59'"
BBOX = "(latitude < 40.49 OR latitude > 40.92 OR longitude < -74.27 OR longitude > -73.68)"
FULL_CHECKS = {
    "rows_2023": "",
    "closed_before_created": "closed_date < created_date",
    "closed_equals_created": "closed_date = created_date",
    "closed_date_missing": "closed_date IS NULL",
    "closed_status_without_closed_date": "status = 'Closed' AND closed_date IS NULL",
    "open_status_with_closed_date": "status IN ('Open', 'In Progress', 'Assigned', 'Pending', 'Started') AND closed_date IS NOT NULL",
    "closed_without_resolution_text": "status = 'Closed' AND resolution_description IS NULL",
    "resolution_update_before_created": "resolution_action_updated_date < created_date",
    "closed_after_2025": "closed_date > '2025-12-31T23:59:59'",
    "created_exactly_midnight": "date_extract_hh(created_date) = 0 AND date_extract_mm(created_date) = 0 AND date_extract_ss(created_date) = 0",
    "latitude_missing": "latitude IS NULL",
    "coordinates_outside_nyc": f"latitude IS NOT NULL AND {BBOX}",
    "zip_missing": "incident_zip IS NULL",
    "zip_not_5_digits": "incident_zip IS NOT NULL AND incident_zip NOT LIKE '_____'",
    "borough_unspecified": "borough = 'Unspecified' OR borough IS NULL",
    "address_missing": "incident_address IS NULL",
}


def _soql(params: dict) -> list:
    r = requests.get(API, params=params, timeout=300)
    r.raise_for_status()
    return r.json()


def profile_full(refresh: bool = False) -> dict:
    path = RESULTS / "b_profile_full.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for name, cond in FULL_CHECKS.items():
        where = f"{Y} AND ({cond})" if cond else Y
        try:
            count = int(_soql({"$select": "count(*)", "$where": where})[0]["count"])
            examples = [] if not cond else _soql({
                "$select": "unique_key,created_date,closed_date,agency,complaint_type,status,incident_zip,borough,latitude,longitude",
                "$where": where, "$limit": 3})
            out[name] = {"count": count, "where": cond, "examples": examples}
        except Exception as exc:  # keep going; record the failure honestly
            out[name] = {"error": str(exc)[:300], "where": cond}
        print(f"  {name}: {out[name].get('count', out[name].get('error'))}", file=sys.stderr)
    # null spike candidates: share of missing coordinates by agency over the full year
    try:
        tot = _soql({"$select": "agency,count(*) AS n", "$where": Y, "$group": "agency", "$limit": 100})
        miss = _soql({"$select": "agency,count(*) AS n", "$where": f"{Y} AND latitude IS NULL", "$group": "agency", "$limit": 100})
        m = {r["agency"]: int(r["n"]) for r in miss}
        out["latitude_missing_by_agency"] = sorted(
            [{"agency": r["agency"], "rows": int(r["n"]), "missing": m.get(r["agency"], 0),
              "rate": round(m.get(r["agency"], 0) / int(r["n"]), 4)} for r in tot], key=lambda x: -x["rate"])
    except Exception as exc:
        out["latitude_missing_by_agency"] = {"error": str(exc)[:300]}
    RESULTS.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


PHONE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
MOJIBAKE = re.compile(r"Ã.|Â|â€")


def profile_sample() -> dict:
    df = load_sample()
    n = len(df)
    frac = n / 3224723
    out: dict = {"sample_rows": n, "sampling_fraction": round(frac, 5)}

    def rec(name, mask, cols, note=""):
        k = int(mask.sum())
        ex = df.loc[mask, cols].head(3).to_dict("records")
        out[name] = {"sample_count": k, "est_full_year": int(round(k / frac)), "sample_rate": round(k / n, 5),
                     "note": note, "examples": ex}

    key_cols = [c for c in df.columns if c != "unique_key"]
    rec("exact_duplicate_rows_ignoring_key", df.duplicated(subset=key_cols, keep="first"),
        ["unique_key", "created_date", "complaint_type", "incident_address"],
        "identical in every column except unique_key: the same request filed twice")
    near = df.duplicated(subset=["created_date", "complaint_type", "incident_address"], keep="first") & df["incident_address"].notna()
    rec("same_time_type_address", near, ["unique_key", "created_date", "complaint_type", "incident_address", "descriptor"],
        "same second, complaint type and address (near-duplicates)")

    ref = (df.dropna(subset=["incident_zip", "borough"]).query("borough != 'Unspecified'")
           .groupby("incident_zip")["borough"].agg(lambda s: s.value_counts().index[0]))
    modal = df["incident_zip"].map(ref)
    mism = modal.notna() & df["borough"].notna() & (df["borough"] != "Unspecified") & (df["borough"] != modal)
    rec("zip_borough_disagrees_with_modal", mism, ["unique_key", "incident_zip", "borough", "city"],
        "borough differs from the borough most requests with that ZIP report (some ZIPs straddle boroughs)")

    text = df["resolution_description"].fillna("") + " " + df["descriptor"].fillna("")
    rec("mojibake_in_text", text.str.contains(MOJIBAKE), ["unique_key", "agency", "resolution_description"],
        "UTF-8 decoded as Latin-1, e.g. 'Â' before a space")
    rec("phone_like_in_text", text.str.contains(PHONE), ["unique_key", "agency", "resolution_description"],
        "mostly agency hotline numbers, not personal data; see examples")
    rec("email_in_text", text.str.contains(EMAIL), ["unique_key", "agency", "resolution_description"])

    pairs = df.groupby(["complaint_type", "descriptor"], dropna=False).size()
    singletons = pairs[pairs == 1]
    out["complaint_types"] = int(df["complaint_type"].nunique())
    out["complaint_descriptor_pairs"] = int(len(pairs))
    out["pairs_seen_once"] = int(len(singletons))
    ct_case = df["complaint_type"].dropna()
    variants = ct_case.groupby(ct_case.str.lower().str.strip()).nunique()
    out["complaint_type_case_variants"] = {k: sorted(ct_case[ct_case.str.lower().str.strip() == k].unique().tolist())
                                           for k in variants[variants > 1].index[:10]}
    created = pd.to_datetime(df["created_date"], errors="coerce")
    closed = pd.to_datetime(df["closed_date"], errors="coerce")
    dur_h = (closed - created).dt.total_seconds() / 3600
    out["duration_hours_quantiles"] = {str(q): round(float(dur_h.quantile(q)), 2) for q in (0.01, 0.25, 0.5, 0.75, 0.99)}
    out["status_values"] = df["status"].value_counts(dropna=False).head(10).to_dict()
    out["city_spellings_for_borough_queens_top"] = df.loc[df["borough"] == "QUEENS", "city"].value_counts().head(8).to_dict()
    return out


def main() -> None:
    refresh = "--refresh" in sys.argv
    result = {"full_year": profile_full(refresh), "sample": profile_sample()}
    (RESULTS / "b_profile.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    full = result["full_year"]
    for k, v in full.items():
        if isinstance(v, dict) and "count" in v:
            print(f"{k:40s} {v['count']:>10,}")
    for k, v in result["sample"].items():
        if isinstance(v, dict) and "sample_count" in v:
            print(f"[sample] {k:32s} {v['sample_count']:>7,}  (~{v['est_full_year']:,}/yr)")


if __name__ == "__main__":
    main()
