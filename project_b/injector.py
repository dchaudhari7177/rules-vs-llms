"""Task 2: inject the 12 problem types into clean batches at a controlled rate.

Every injection returns the corrupted batch plus ground truth:
  * ``row_labels``  boolean Series, True for rows the problem touched (or added)
  * ``batch_level`` True for problems that are a property of the whole batch (schema,
    a format switch, a null spike); detection is then scored per batch.

Reference vs evaluation data: detectors learn from January-June 2023; clean
batches are drawn from July-December 2023, so nothing is learned from the rows
being tested. "Clean" means the row passes the real-data filters in
``clean_rows`` (documented in RESULTS_B.md), so a false alarm on a clean batch
is a genuine false alarm, not a real 2023 problem.
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass

import numpy as np
import pandas as pd

from project_b.common import ISO_FORMAT, load_sample, typed

PROBLEMS = {
    "a": "renamed_or_dropped_column",
    "b": "column_type_change",
    "c": "date_format_switch",
    "d": "lat_lon_swapped",
    "e": "exact_duplicates",
    "f": "near_duplicates",
    "g": "null_spike_one_agency",
    "h": "closed_before_created",
    "i": "zip_borough_mismatch",
    "j": "complaint_descriptor_mismatch",
    "k": "resolution_contradicts_status",
    "l": "pii_in_free_text",
}
BATCH_LEVEL = {"a", "c", "g"}

OPEN_STATUSES = ["Open", "In Progress", "Assigned", "Pending"]

# Names used to plant PII. Deliberately mixed origins: the statistical name detector uses a
# different lexicon (NYC baby names), so names it has never seen are part of the test.
PII_NAMES = ["John Smith", "Maria Gonzalez", "Priya Patel", "Wei Chen", "Aisha Mohammed", "David Cohen",
             "Keisha Johnson", "Dmitri Volkov", "Fatima Diallo", "Kenji Watanabe", "Sean O'Brien",
             "Lakshmi Narayanan", "Carlos Rivera", "Olga Petrova", "Tyrone Williams", "Mei Lin Wong"]
PII_TEMPLATES = {
    "phone": ["Caller can be reached at {phone}.", "Complainant asked for a callback on {phone}.",
              "Tenant contact number {phone} provided.", "Call back at {phone} after 5pm."],
    "email": ["Complainant email {email} for follow-up.", "Updates requested at {email}.",
              "Contact {email} regarding access."],
    "name": ["Spoke with {name} at the location.", "Complainant {name} was not home.",
             "{name} reported the condition persists.", "Inspector met {name}, the building super."],
}

CLOSED_PHRASES = [  # texts that only make sense once a request is finished
    "The Police Department responded to the complaint and took action to fix the condition.",
    "The Department of Sanitation has completed the requested service.",
    "The Department of Transportation inspected the condition and repaired it.",
    "This complaint has been resolved and closed.",
]


@dataclass
class Injected:
    batch: pd.DataFrame
    row_labels: pd.Series
    batch_level: bool
    problem: str
    detail: str


def clean_rows(df: pd.DataFrame, valid_pairs: set | None = None, zip_borough: dict | None = None) -> pd.DataFrame:
    """Rows free of the real 2023 problems that overlap the 12 injected types."""
    t = typed(df)
    created = pd.to_datetime(t["created_date"], format=ISO_FORMAT, errors="coerce")
    closed = pd.to_datetime(t["closed_date"], format=ISO_FORMAT, errors="coerce")
    ok = created.notna() & closed.notna() & (closed >= created)
    ok &= t["latitude"].between(40.49, 40.92) & t["longitude"].between(-74.27, -73.68)
    ok &= t["incident_zip"].fillna("").str.fullmatch(r"\d{5}") & t["borough"].notna() & (t["borough"] != "Unspecified")
    ok &= t["status"].eq("Closed") & t["resolution_description"].notna()
    ok &= t["complaint_type"].notna() & t["descriptor"].notna() & t["agency"].notna()
    # Agency hotline numbers/emails in resolution text are kept on purpose: they are normal 2023 data
    # (~3% of rows) and a PII detector must not alarm on them.
    if zip_borough is not None:
        ok &= t["incident_zip"].map(zip_borough).eq(t["borough"])
    if valid_pairs is not None:
        ok &= pd.Series([p in valid_pairs for p in zip(t["complaint_type"], t["descriptor"])], index=t.index)
    keycols = [c for c in t.columns if c != "unique_key"]
    ok &= ~t.duplicated(subset=keycols, keep="first")
    ok &= ~t.duplicated(subset=["created_date", "complaint_type", "incident_address"], keep="first") | t["incident_address"].isna()
    return df.loc[ok]


def split_reference(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_sample() if df is None else df
    month = df["created_date"].str.slice(5, 7).astype(int)
    return df[month <= 6].reset_index(drop=True), df[month > 6].reset_index(drop=True)


def make_batches(pool: pd.DataFrame, n_batches: int, size: int, seed: int) -> list[pd.DataFrame]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_batches):
        idx = rng.choice(len(pool), size=size, replace=False)
        out.append(typed(pool.iloc[np.sort(idx)].reset_index(drop=True)))
    return out


def _pick(rng: random.Random, n: int, rate: float) -> list[int]:
    k = max(1, int(round(n * rate)))
    return sorted(rng.sample(range(n), k))


def _us_date(s: str) -> str:
    ts = pd.Timestamp(s)
    return ts.strftime("%m/%d/%Y %I:%M:%S %p")


def inject(batch: pd.DataFrame, problem: str, rate: float, seed: int, ref: dict) -> Injected:
    """``ref`` carries reference lookups (zip->borough, complaint->descriptors) for realistic corruption."""
    rng = random.Random(f"{problem}-{seed}")
    b = batch.copy()
    n = len(b)
    labels = pd.Series(False, index=b.index)
    detail = ""

    if problem == "a":
        col = rng.choice(["created_date", "closed_date", "complaint_type", "descriptor", "incident_zip", "borough",
                          "latitude", "status", "agency", "resolution_description"])
        if rng.random() < 0.5:
            new = rng.choice([col.upper(), col.replace("_", " ").title(), col + "_v2", "".join(w.title() for w in col.split("_"))])
            b = b.rename(columns={col: new})
            detail = f"renamed {col} -> {new}"
        else:
            b = b.drop(columns=[col])
            detail = f"dropped {col}"
        labels[:] = True
    elif problem == "b":
        col = rng.choice(["latitude", "longitude"])
        rows = _pick(rng, n, max(rate, 0.05))
        b[col] = b[col].astype(object)
        for r in rows:
            b.at[r, col] = rng.choice([f"{b.at[r, col]:.6f}", f" {b.at[r, col]}", str(b.at[r, col])])
        labels.iloc[rows] = True
        detail = f"{len(rows)} {col} values arrive as strings"
    elif problem == "c":
        cut = int(n * rng.uniform(0.3, 0.7))
        for col in ("created_date", "closed_date"):
            b.loc[cut:, col] = [(_us_date(v) if isinstance(v, str) else v) for v in b.loc[cut:, col]]
        labels.iloc[cut:] = True
        detail = f"dates switch to MM/DD/YYYY hh:mm:ss AM from row {cut}"
    elif problem == "d":
        rows = _pick(rng, n, rate)
        lat = b.loc[rows, "latitude"].copy()
        b.loc[rows, "latitude"] = b.loc[rows, "longitude"].values
        b.loc[rows, "longitude"] = lat.values
        labels.iloc[rows] = True
        detail = f"{len(rows)} rows with latitude/longitude swapped"
    elif problem in ("e", "f"):
        rows = _pick(rng, n, rate)
        dups = b.iloc[rows].copy()
        if problem == "f":
            next_key = int(b["unique_key"].astype("int64").max()) + 1
            for i, idx in enumerate(dups.index):
                kind = rng.choice(["time", "text", "both"])
                dups.at[idx, "unique_key"] = str(next_key + i)
                if kind in ("time", "both"):
                    ts = pd.Timestamp(dups.at[idx, "created_date"]) + pd.Timedelta(seconds=rng.randint(1, 180))
                    dups.at[idx, "created_date"] = ts.strftime(ISO_FORMAT)[:-3]
                if kind in ("text", "both"):
                    txt = str(dups.at[idx, "resolution_description"])
                    dups.at[idx, "resolution_description"] = rng.choice([
                        txt.upper(), txt + " ", txt.replace(" the ", " teh ", 1), txt.rstrip(".") + "..",
                        "  ".join(txt.split(" ", 3))])
        b = pd.concat([b, dups], ignore_index=True)
        labels = pd.Series([False] * n + [True] * len(dups))
        detail = f"{len(dups)} {'exact' if problem == 'e' else 'near'}-duplicate rows appended"
    elif problem == "g":
        counts = b["agency"].value_counts()
        agency = rng.choice(list(counts[counts >= max(20, 0.03 * n)].index))
        col = rng.choice(["incident_zip", "latitude", "descriptor", "incident_address", "resolution_description"])
        mask = b["agency"].eq(agency)
        idx = b.index[mask]
        chosen = rng.sample(list(idx), int(len(idx) * rng.uniform(0.5, 1.0)))
        b.loc[chosen, col] = None if col != "latitude" else np.nan
        if col == "latitude":
            b.loc[chosen, "longitude"] = np.nan
        labels.loc[chosen] = True
        detail = f"{col} nulled for {len(chosen)}/{len(idx)} {agency} rows"
    elif problem == "h":
        rows = _pick(rng, n, rate)
        for r in rows:
            created = pd.Timestamp(b.at[r, "created_date"])
            b.at[r, "closed_date"] = (created - pd.Timedelta(minutes=rng.randint(10, 60 * 24 * 30))).strftime(ISO_FORMAT)[:-3]
        labels.iloc[rows] = True
        detail = f"{len(rows)} rows closed before created"
    elif problem == "i":
        rows = _pick(rng, n, rate)
        zips_by_boro = ref["zips_by_borough"]
        for r in rows:
            other = rng.choice([x for x in zips_by_boro if x != b.at[r, "borough"]])
            b.at[r, "incident_zip"] = rng.choice(zips_by_boro[other])
        labels.iloc[rows] = True
        detail = f"{len(rows)} ZIPs moved to another borough"
    elif problem == "j":
        rows = _pick(rng, n, rate)
        by_type = ref["descriptors_by_type"]
        types = list(by_type)
        for r in rows:
            ct = b.at[r, "complaint_type"]
            while True:  # a descriptor that belongs to another type and is NOT valid for this one
                other = rng.choice([t for t in types if t != ct])
                cands = [d for d in by_type[other] if (ct, d) not in ref["valid_pairs"]]
                if cands:
                    break
            b.at[r, "descriptor"] = rng.choice(cands)
        labels.iloc[rows] = True
        detail = f"{len(rows)} descriptors taken from a different complaint type"
    elif problem == "k":
        rows = _pick(rng, n, rate)
        for r in rows:
            if rng.random() < 0.7:  # finished-work text, but status says still open
                b.at[r, "status"] = rng.choice(OPEN_STATUSES)
            else:  # status closed, but the text says nothing has happened yet
                b.at[r, "resolution_description"] = rng.choice([
                    "The complaint has been received and will be inspected within 30 days.",
                    "Your request is still being reviewed by the agency. No action has been taken yet.",
                    "An inspector will be assigned to this complaint.",
                ])
        labels.iloc[rows] = True
        detail = f"{len(rows)} rows whose resolution text contradicts status"
    elif problem == "l":
        rows = _pick(rng, n, rate)
        for r in rows:
            kind = rng.choice(["phone", "email", "name"])
            name = rng.choice(PII_NAMES)
            phone = f"{rng.choice(['718', '347', '646', '917', '212'])}{rng.choice(['-', '.', ' ', ''])}" \
                    f"{rng.randint(200, 999)}-{rng.randint(1000, 9999)}"
            email = name.lower().replace(" ", rng.choice([".", "_", ""])).replace("'", "") + "@" + \
                rng.choice(["gmail.com", "yahoo.com", "aol.com", "outlook.com"])
            sentence = rng.choice(PII_TEMPLATES[kind]).format(phone=phone, email=email, name=name)
            b.at[r, "resolution_description"] = f"{b.at[r, 'resolution_description']} {sentence}"
        labels.iloc[rows] = True
        detail = f"{len(rows)} resolution texts with a phone, email or name"
    else:
        raise ValueError(problem)
    return Injected(b, labels, problem in BATCH_LEVEL, problem, detail)


def reference_lookups(ref_df: pd.DataFrame) -> dict:
    zb = (ref_df.dropna(subset=["incident_zip", "borough"]).query("borough != 'Unspecified'")
          .groupby("incident_zip")["borough"].agg(lambda s: s.value_counts().index[0]))
    zb = zb[zb.index.str.fullmatch(r"\d{5}")]
    zips_by_borough = {boro: sorted(z.index) for boro, z in zb.groupby(zb)}
    pairs = ref_df.dropna(subset=["complaint_type", "descriptor"]).groupby(["complaint_type", "descriptor"]).size()
    pairs = pairs[pairs >= 3]
    descriptors_by_type = {}
    for (ct, desc), _ in pairs.items():
        descriptors_by_type.setdefault(ct, []).append(desc)
    return {"zip_borough": zb.to_dict(), "zips_by_borough": zips_by_borough,
            "descriptors_by_type": descriptors_by_type, "valid_pairs": set(pairs.index)}
