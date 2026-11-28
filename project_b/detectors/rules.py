"""Family (a): declarative rules and schema checks. One per problem type.

Rules encode a fact about valid data ("closed_date >= created_date", "a ZIP belongs
to one borough", "latitude is a number in NYC's range"). They are cheap,
deterministic, and every alert states the rule, the column, the row and the value.
Some rules need a reference table (ZIP->borough, allowed complaint/descriptor
pairs); those tables are built once from January-June 2023 and are reviewable.
"""

from __future__ import annotations

import re

import pandas as pd

from project_b.common import ISO_FORMAT, NUMERIC_COLS, SCHEMA
from project_b.detectors.base import Detector, Result, flags_result

ISO_RE = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,3})?$"
LAT, LON = (40.49, 40.92), (-74.27, -73.68)
PHONE = re.compile(r"(?<![\d-])(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?![\d-])")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}")
OPEN = {"Open", "In Progress", "Assigned", "Pending", "Started", "Unspecified"}
DONE_WORDS = re.compile(r"\b(?:resolved|closed|completed|took action|repaired|fixed|no evidence|observed|"
                        r"determined|has been addressed|was inspected|issued a)\b", re.I)
PENDING_WORDS = re.compile(r"\b(?:will be (?:inspected|assigned|reviewed)|being reviewed|has been received|"
                           r"no action has been taken|will inspect|an inspector will)\b", re.I)


def _dt(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format=ISO_FORMAT, errors="coerce")


class SchemaColumns(Detector):
    problem, family, name = "a", "rule", "schema: required columns"

    def detect(self, batch):
        missing = [c for c in SCHEMA if c not in batch.columns]
        extra = [c for c in batch.columns if c not in SCHEMA]
        alerts = []
        if missing:
            alerts.append(f"Schema violation: required column(s) {missing} missing"
                          + (f"; unexpected column(s) {extra} present" if extra else ""))
        elif extra:
            alerts.append(f"Schema violation: unexpected column(s) {extra}")
        return Result(batch_alert=bool(alerts), alerts=alerts)


class NumericType(Detector):
    problem, family, name = "b", "rule", "schema: numeric columns hold numbers"

    def detect(self, batch):
        flags = pd.Series(False, index=batch.index)
        cols = [c for c in NUMERIC_COLS if c in batch.columns]
        bad_col = {}
        for c in cols:
            m = batch[c].map(lambda v: isinstance(v, str))
            flags |= m
            if m.any():
                bad_col[c] = m
        def msg(i):
            c = next(c for c, m in bad_col.items() if m[i])
            return f"Row {i}: {c} = {batch.at[i, c]!r} is a string; schema requires a float"
        return flags_result(flags, msg)


class DateFormat(Detector):
    problem, family, name = "c", "rule", "schema: ISO-8601 timestamps"

    def detect(self, batch):
        flags = pd.Series(False, index=batch.index)
        for c in ("created_date", "closed_date"):
            if c in batch.columns:
                s = batch[c]
                flags |= s.notna() & ~s.astype(str).str.match(ISO_RE)
        first = flags.idxmax() if flags.any() else None
        res = flags_result(flags, lambda i: f"Row {i}: created_date {batch.at[i, 'created_date']!r} is not ISO-8601 "
                                            f"(expected e.g. 2023-07-01T12:00:00.000)", max_alerts=2)
        if first is not None:
            res.alerts.insert(0, f"{int(flags.sum())} rows from row {first} on use a non-ISO date format")
        return res


class CoordinateRange(Detector):
    problem, family, name = "d", "rule", "range: coordinates inside NYC"

    def detect(self, batch):
        if not {"latitude", "longitude"} <= set(batch.columns):
            return Result(False)
        lat = pd.to_numeric(batch["latitude"], errors="coerce")
        lon = pd.to_numeric(batch["longitude"], errors="coerce")
        bad = lat.notna() & lon.notna() & ~(lat.between(*LAT) & lon.between(*LON))
        swapped = lat.between(*LON) & lon.between(*LAT)
        return flags_result(bad, lambda i: f"Row {i}: latitude {lat[i]:.5f}, longitude {lon[i]:.5f} outside NYC "
                            f"(lat {LAT}, lon {LON})" + ("; values look swapped" if swapped[i] else ""))


class ExactDuplicates(Detector):
    problem, family, name = "e", "rule", "uniqueness: identical rows"

    def detect(self, batch):
        flags = batch.astype(str).duplicated(keep="first")
        first_seen = {}
        hashes = pd.util.hash_pandas_object(batch.astype(str), index=False)
        for i, h in hashes.items():
            first_seen.setdefault(h, i)
        return flags_result(flags, lambda i: f"Row {i} is identical to row {first_seen[hashes[i]]} "
                                             f"(unique_key {batch.at[i, 'unique_key']})")


class NearDuplicateKey(Detector):
    problem, family, name = "f", "rule", "uniqueness: same complaint+address within 5 min"

    def detect(self, batch):
        need = {"complaint_type", "descriptor", "incident_address", "created_date"}
        if not need <= set(batch.columns):
            return Result(False)
        t = _dt(batch["created_date"])
        exact = batch.astype(str).duplicated(keep="first")
        d = batch.assign(_t=t).loc[~exact & batch["incident_address"].notna() & t.notna()]
        d = d.sort_values(["complaint_type", "descriptor", "incident_address", "_t"])
        same = (d[["complaint_type", "descriptor", "incident_address"]] == d[["complaint_type", "descriptor", "incident_address"]].shift()).all(axis=1)
        gap = d["_t"].diff().dt.total_seconds()
        hit = same & (gap <= 300)
        prev = pd.Series(d.index, index=d.index).shift()
        flags = pd.Series(False, index=batch.index)
        flags[hit[hit].index] = True
        return flags_result(flags, lambda i: f"Row {i}: same complaint, descriptor and address as row {int(prev[i])} "
                                             f"{int(gap[i])} s earlier ({batch.at[i, 'incident_address']})")


class AgencyNullRate(Detector):
    problem, family, name = "g", "rule", "completeness: per-agency null rate <= 20%"
    COLS = ["incident_zip", "latitude", "descriptor", "incident_address", "resolution_description"]

    def detect(self, batch):
        if "agency" not in batch.columns:
            return Result(False)
        alerts, flags = [], pd.Series(False, index=batch.index)
        for agency, grp in batch.groupby("agency"):
            if len(grp) < 20:
                continue
            for c in self.COLS:
                if c in grp.columns:
                    rate = grp[c].isna().mean()
                    if rate > 0.20:
                        alerts.append(f"{agency}: {c} is null in {rate:.0%} of {len(grp)} rows (limit 20%)")
                        flags[grp.index[grp[c].isna()]] = True
        return Result(bool(alerts), flags, alerts)


class ClosedBeforeCreated(Detector):
    problem, family, name = "h", "rule", "order: closed_date >= created_date"

    def detect(self, batch):
        if not {"created_date", "closed_date"} <= set(batch.columns):
            return Result(False)
        c, d = _dt(batch["created_date"]), _dt(batch["closed_date"])
        bad = c.notna() & d.notna() & (d < c)
        return flags_result(bad, lambda i: f"Row {i}: closed_date {batch.at[i, 'closed_date']} is before "
                                           f"created_date {batch.at[i, 'created_date']}")


class ZipBoroughLookup(Detector):
    problem, family, name = "i", "rule", "reference: ZIP belongs to borough"

    def fit(self, ref, lookups):
        self.map = lookups["zip_borough"]
        return self

    def detect(self, batch):
        if not {"incident_zip", "borough"} <= set(batch.columns):
            return Result(False)
        expected = batch["incident_zip"].map(self.map)
        bad = expected.notna() & batch["borough"].notna() & (batch["borough"] != "Unspecified") & (expected != batch["borough"])
        return flags_result(bad, lambda i: f"Row {i}: ZIP {batch.at[i, 'incident_zip']} is in {expected[i]} "
                                           f"but borough says {batch.at[i, 'borough']}")


class AllowedPairs(Detector):
    problem, family, name = "j", "rule", "reference: allowed complaint/descriptor pairs"

    def fit(self, ref, lookups):
        self.pairs = lookups["valid_pairs"]
        return self

    def detect(self, batch):
        if not {"complaint_type", "descriptor"} <= set(batch.columns):
            return Result(False)
        bad = pd.Series([(ct, d) not in self.pairs for ct, d in zip(batch["complaint_type"], batch["descriptor"])],
                        index=batch.index) & batch["descriptor"].notna()
        return flags_result(bad, lambda i: f"Row {i}: descriptor {batch.at[i, 'descriptor']!r} is not an allowed "
                                           f"descriptor for complaint type {batch.at[i, 'complaint_type']!r}")


class StatusKeywords(Detector):
    problem, family, name = "k", "rule", "keywords: resolution text vs status"

    def detect(self, batch):
        if not {"status", "resolution_description"} <= set(batch.columns):
            return Result(False)
        txt = batch["resolution_description"].fillna("")
        done = txt.str.contains(DONE_WORDS)
        pending = txt.str.contains(PENDING_WORDS)
        open_ = batch["status"].isin(OPEN)
        bad = (open_ & done & ~pending) | (batch["status"].eq("Closed") & pending & ~done)
        return flags_result(bad, lambda i: f"Row {i}: status {batch.at[i, 'status']!r} but resolution says "
                                           f"{txt[i][:90]!r}")


TOLL_FREE = ("800", "888", "877", "866", "855", "844", "833")


def contact_key(s: str) -> str:
    return re.sub(r"\D", "", s)[-10:] if "@" not in s else s.lower()


def is_public_contact(s: str, allow: set[str]) -> bool:
    """Agency boilerplate seen in reference data, or a toll-free number (never a private line)."""
    k = contact_key(s)
    return k in allow or ("@" not in s and k[:3] in TOLL_FREE)


def boilerplate_contacts(ref: pd.DataFrame, min_rows: int = 3) -> set[str]:
    """Phone numbers and emails that recur across reference rows: agency hotlines, not personal data."""
    counts: dict[str, int] = {}
    for v in ref["resolution_description"].dropna():
        for m in set(PHONE.findall(v)) | set(EMAIL.findall(v)):
            k = contact_key(m)
            counts[k] = counts.get(k, 0) + 1
    return {k for k, n in counts.items() if n >= min_rows}


class PIIRegex(Detector):
    problem, family, name = "l", "rule", "regex: phones/emails not on the agency-hotline allowlist"
    TEXT = ["resolution_description", "descriptor", "incident_address"]

    def fit(self, ref, lookups):
        self.allow = boilerplate_contacts(ref) if ref is not None else set()
        return self

    def detect(self, batch):
        allow = getattr(self, "allow", set())
        flags = pd.Series(False, index=batch.index)
        found = {}
        for c in self.TEXT:
            if c not in batch.columns:
                continue
            s = batch[c].fillna("")
            for i, v in s.items():
                for m in list(PHONE.finditer(v)) + list(EMAIL.finditer(v)):
                    if not is_public_contact(m.group(0), allow):
                        flags[i] = True
                        found.setdefault(i, (c, m.group(0)))
                        break
        return flags_result(flags, lambda i: f"Row {i}: {found[i][0]} contains personal data {found[i][1]!r}")


ALL = [SchemaColumns, NumericType, DateFormat, CoordinateRange, ExactDuplicates, NearDuplicateKey, AgencyNullRate,
       ClosedBeforeCreated, ZipBoroughLookup, AllowedPairs, StatusKeywords, PIIRegex]
