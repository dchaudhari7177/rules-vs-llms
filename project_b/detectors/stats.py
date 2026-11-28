"""Family (b): statistical / ML detectors. One per problem type.

These learn what normal looks like from January-June 2023 and alert on
departures, without a hand-written rule for the specific fault. Their alerts
explain themselves with a score and a threshold rather than a rule.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from project_b.common import ISO_FORMAT, typed
from project_b.detectors.base import Detector, Result, flags_result

NAMES_FILE = Path(__file__).resolve().parent.parent / "data" / "nyc_baby_first_names.txt"


def _shape(v) -> str:
    """Format signature of a value: digits -> 9, letters -> A. '2023-07-01T10:00:00.000' -> '9999-99-99A99:99:99.999'."""
    return re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", str(v)))


def _profile(s: pd.Series) -> np.ndarray:
    v = s.dropna()
    st = v.astype(str)
    num = pd.to_numeric(v, errors="coerce").notna().mean() if len(v) else 0
    return np.array([s.isna().mean(), num, min(st.str.len().mean() / 100, 2) if len(v) else 0,
                     v.nunique() / max(len(v), 1), st.str.count(r"\d").mean() / max(st.str.len().mean(), 1) if len(v) else 0])


class ColumnProfiles(Detector):
    problem, family, name = "a", "stat", "profile matching of columns"

    def fit(self, ref, lookups):
        r = typed(ref.sample(min(len(ref), 5000), random_state=0))
        self.ref = {c: _profile(r[c]) for c in r.columns}
        return self

    def detect(self, batch):
        prof = {c: _profile(batch[c]) for c in batch.columns}
        alerts = []
        for c, p in self.ref.items():
            if c in prof and np.abs(prof[c] - p).max() < 0.35:
                continue
            best = min(prof, key=lambda b: np.abs(prof[b] - p).sum()) if prof else None
            dist = np.abs(prof[best] - p).sum() if best else 9
            if c not in prof:
                if best and best not in self.ref and dist < 0.5:
                    alerts.append(f"Expected column {c!r} not found; column {best!r} has a matching profile "
                                  f"(distance {dist:.2f}) - probably renamed")
                else:
                    alerts.append(f"Expected column {c!r} not found and no column has a similar profile - probably dropped")
        return Result(bool(alerts), alerts=alerts)


class MajorityType(Detector):
    problem, family, name = "b", "stat", "type inference: values unlike the column's majority type"

    def fit(self, ref, lookups):
        r = typed(ref.head(5000))
        self.numeric = [c for c in r.columns if pd.api.types.is_numeric_dtype(r[c])]
        return self

    def detect(self, batch):
        flags = pd.Series(False, index=batch.index)
        where = {}
        for c in self.numeric:
            if c not in batch.columns:
                continue
            types = batch[c].dropna().map(lambda v: type(v).__name__)
            if types.empty:
                continue
            major = types.value_counts().index[0]
            odd = types[types != major]
            if len(odd) and len(odd) / len(types) < 0.5:
                flags[odd.index] = True
                for i in odd.index:
                    where.setdefault(i, (c, major))
        return flags_result(flags, lambda i: f"Row {i}: {where[i][0]} is a {type(batch.at[i, where[i][0]]).__name__}, "
                                             f"unlike {where[i][1]} for most of the column")


class FormatChangePoint(Detector):
    problem, family, name = "c", "stat", "change point in value-format signature"

    def fit(self, ref, lookups):
        self.ref_shape = ref["created_date"].dropna().map(_shape).value_counts().index[0]
        return self

    def detect(self, batch):
        if "created_date" not in batch.columns:
            return Result(False)
        x = (batch["created_date"].map(_shape) != self.ref_shape).astype(float).values
        n = len(x)
        if n < 20 or x.sum() == 0:
            return Result(False, pd.Series(False, index=batch.index))
        # best single change point by mean shift (CUSUM); require a large, sustained shift
        csum = np.cumsum(x)
        best_k, best_gain = None, 0.0
        for k in range(10, n - 10):
            left, right = csum[k - 1] / k, (csum[-1] - csum[k - 1]) / (n - k)
            gain = (right - left) * math.sqrt(k * (n - k) / n)
            if gain > best_gain:
                best_k, best_gain = k, gain
        if best_k is None or best_gain < 5 or (csum[-1] - csum[best_k - 1]) / (n - best_k) < 0.8:
            return Result(False, pd.Series(False, index=batch.index))
        flags = pd.Series(False, index=batch.index)
        flags.iloc[best_k:] = x[best_k:] > 0
        new_shape = _shape(batch["created_date"].iloc[best_k])
        return Result(True, flags, [f"created_date format changes at row {best_k}: {self.ref_shape!r} -> {new_shape!r} "
                                    f"(CUSUM shift score {best_gain:.1f}, threshold 5)"])


class GeoOutlier(Detector):
    problem, family, name = "d", "stat", "Mahalanobis distance from the reference point cloud"

    def fit(self, ref, lookups):
        r = typed(ref)[["latitude", "longitude"]].dropna()
        self.mu = r.mean().values
        self.inv = np.linalg.inv(np.cov(r.values.T))
        d = self._dist(r.values)
        self.threshold = float(np.quantile(d, 0.9999)) * 1.5
        return self

    def _dist(self, xy):
        diff = xy - self.mu
        return np.sqrt(np.einsum("ij,jk,ik->i", diff, self.inv, diff))

    def detect(self, batch):
        if not {"latitude", "longitude"} <= set(batch.columns):
            return Result(False)
        xy = batch[["latitude", "longitude"]].apply(pd.to_numeric, errors="coerce")
        ok = xy.notna().all(axis=1)
        d = pd.Series(0.0, index=batch.index)
        d[ok] = self._dist(xy[ok].values)
        flags = d > self.threshold
        return flags_result(flags, lambda i: f"Row {i}: ({xy.at[i, 'latitude']:.4f}, {xy.at[i, 'longitude']:.4f}) is "
                                             f"{d[i]:,.0f} SDs from the usual NYC point cloud (threshold {self.threshold:.1f})")


class DuplicateRateTest(Detector):
    problem, family, name = "e", "stat", "duplicate-rate binomial test vs reference"

    def fit(self, ref, lookups):
        self.base = max(ref.duplicated(keep="first").mean(), 1e-5)
        return self

    def detect(self, batch):
        flags = batch.astype(str).duplicated(keep="first")
        k, n = int(flags.sum()), len(batch)
        if k == 0:
            return Result(False, flags)
        # one-sided binomial tail via normal approximation with continuity correction
        z = (k - 0.5 - n * self.base) / math.sqrt(n * self.base * (1 - self.base))
        alert = z > 4
        return Result(alert, flags if alert else flags & False,
                      [f"{k} duplicate rows ({k / n:.2%}) vs reference rate {self.base:.3%}; z = {z:.1f} (threshold 4)"] if alert else [])


class NearDuplicateSimilarity(Detector):
    problem, family, name = "f", "stat", "TF-IDF similarity within 10 minutes, same ZIP"

    def detect(self, batch):
        need = {"incident_zip", "created_date", "complaint_type", "descriptor", "incident_address", "resolution_description"}
        if not need <= set(batch.columns):
            return Result(False)
        exact = batch.astype(str).duplicated(keep="first")
        t = pd.to_datetime(batch["created_date"], format=ISO_FORMAT, errors="coerce")
        text = (batch["complaint_type"].fillna("") + " | " + batch["descriptor"].fillna("") + " | " +
                batch["incident_address"].fillna("") + " | " + batch["resolution_description"].fillna("")).str.lower()
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=1).fit(text)
        flags = pd.Series(False, index=batch.index)
        partner, score = {}, {}
        for _, grp in batch[~exact & t.notna()].groupby("incident_zip"):
            if len(grp) < 2:
                continue
            idx = grp.index[np.argsort(t[grp.index].values)]
            m = vec.transform(text[idx])
            sims = (m @ m.T).toarray()
            tt = t[idx].values
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    if (tt[b] - tt[a]) / np.timedelta64(1, "s") > 600:
                        break
                    if sims[a, b] >= 0.9:
                        flags[idx[b]] = True
                        partner[idx[b]], score[idx[b]] = idx[a], sims[a, b]
        return flags_result(flags, lambda i: f"Row {i} is {score[i]:.0%} similar to row {partner[i]} at the same ZIP "
                                             f"within 10 minutes (threshold 90%)")


class AgencyNullBinomial(Detector):
    problem, family, name = "g", "stat", "per-agency null rate vs reference (binomial z-test)"
    COLS = ["incident_zip", "latitude", "descriptor", "incident_address", "resolution_description"]

    def fit(self, ref, lookups):
        r = typed(ref)
        self.base = {(a, c): max(g[c].isna().mean(), 0.002) for a, g in r.groupby("agency") for c in self.COLS}
        return self

    def detect(self, batch):
        if "agency" not in batch.columns:
            return Result(False)
        alerts, flags = [], pd.Series(False, index=batch.index)
        for agency, grp in batch.groupby("agency"):
            n = len(grp)
            if n < 10:
                continue
            for c in self.COLS:
                if c not in grp.columns:
                    continue
                p = self.base.get((agency, c), 0.01)
                k = int(grp[c].isna().sum())
                z = (k - n * p) / math.sqrt(n * p * (1 - p))
                if z > 6 and k / n > p + 0.10:
                    alerts.append(f"{agency}: {c} null in {k}/{n} rows ({k / n:.0%}) vs reference {p:.1%}; z = {z:.0f}")
                    flags[grp.index[grp[c].isna()]] = True
        return Result(bool(alerts), flags, alerts)


class DurationOutlier(Detector):
    problem, family, name = "h", "stat", "resolution duration below reference distribution"

    def fit(self, ref, lookups):
        r = ref.dropna(subset=["created_date", "closed_date"])
        d = (pd.to_datetime(r["closed_date"], format=ISO_FORMAT, errors="coerce") -
             pd.to_datetime(r["created_date"], format=ISO_FORMAT, errors="coerce")).dt.total_seconds() / 3600
        # the reference itself holds real closed-before-created rows, so use a robust low quantile
        self.low = float(d.quantile(0.002))
        return self

    def detect(self, batch):
        if not {"created_date", "closed_date"} <= set(batch.columns):
            return Result(False)
        d = (pd.to_datetime(batch["closed_date"], format=ISO_FORMAT, errors="coerce") -
             pd.to_datetime(batch["created_date"], format=ISO_FORMAT, errors="coerce")).dt.total_seconds() / 3600
        flags = d < min(self.low, 0)
        return flags_result(flags, lambda i: f"Row {i}: resolution took {d[i]:.1f} h, below the reference 0.2% "
                                             f"quantile ({self.low:.2f} h)")


class ZipBoroughProbability(Detector):
    problem, family, name = "i", "stat", "P(borough | ZIP) from reference counts"

    def fit(self, ref, lookups):
        r = ref.dropna(subset=["incident_zip", "borough"]).query("borough != 'Unspecified'")
        counts = r.groupby(["incident_zip", "borough"]).size()
        totals = counts.groupby(level=0).sum()
        self.p = (counts / totals).to_dict()
        self.totals = totals.to_dict()
        return self

    def detect(self, batch):
        if not {"incident_zip", "borough"} <= set(batch.columns):
            return Result(False)
        prob = pd.Series([self.p.get((z, b), 0.0) if self.totals.get(z, 0) >= 5 else 1.0
                          for z, b in zip(batch["incident_zip"], batch["borough"])], index=batch.index)
        flags = (prob < 0.01) & batch["borough"].ne("Unspecified") & batch["borough"].notna()
        return flags_result(flags, lambda i: f"Row {i}: P(borough={batch.at[i, 'borough']} | ZIP {batch.at[i, 'incident_zip']}) "
                                             f"= {prob[i]:.3f} in reference data (threshold 0.01)")


class DescriptorProbability(Detector):
    problem, family, name = "j", "stat", "P(descriptor | complaint type), smoothed"

    def fit(self, ref, lookups):
        r = ref.dropna(subset=["complaint_type", "descriptor"])
        counts = r.groupby(["complaint_type", "descriptor"]).size()
        self.counts = counts.to_dict()
        self.totals = counts.groupby(level=0).sum().to_dict()
        self.k = counts.groupby(level=0).size().to_dict()
        return self

    def detect(self, batch):
        if not {"complaint_type", "descriptor"} <= set(batch.columns):
            return Result(False)
        def p(ct, d):
            tot = self.totals.get(ct, 0)
            if tot < 20:
                return 1.0  # too little history to judge
            return (self.counts.get((ct, d), 0) + 0.1) / (tot + 0.1 * (self.k.get(ct, 1) + 1))
        prob = pd.Series([p(ct, d) for ct, d in zip(batch["complaint_type"], batch["descriptor"])], index=batch.index)
        flags = (prob < 0.0005) & batch["descriptor"].notna()
        return flags_result(flags, lambda i: f"Row {i}: P(descriptor={batch.at[i, 'descriptor']!r} | "
                                             f"{batch.at[i, 'complaint_type']!r}) = {prob[i]:.5f} (threshold 0.0005)")


class StatusTextClassifier(Detector):
    problem, family, name = "k", "stat", "TF-IDF + logistic regression: status from resolution text"

    def fit(self, ref, lookups):
        r = ref.dropna(subset=["resolution_description", "status"])
        y = r["status"].eq("Closed").astype(int)
        # balance: keep all non-closed rows and a sample of closed ones
        idx = list(y[y == 0].index) + list(y[y == 1].sample(min(int((y == 1).sum()), 20 * int((y == 0).sum()) + 1000), random_state=0).index)
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True)
        X = self.vec.fit_transform(r.loc[idx, "resolution_description"])
        self.clf = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced").fit(X, y[idx])
        return self

    def detect(self, batch):
        if not {"status", "resolution_description"} <= set(batch.columns):
            return Result(False)
        has = batch["resolution_description"].notna()
        p_closed = pd.Series(np.nan, index=batch.index)
        if has.any():
            p_closed[has] = self.clf.predict_proba(self.vec.transform(batch.loc[has, "resolution_description"]))[:, 1]
        closed = batch["status"].eq("Closed")
        p_actual = np.where(closed, p_closed, 1 - p_closed)
        flags = pd.Series(p_actual < 0.03, index=batch.index) & has
        return flags_result(flags, lambda i: f"Row {i}: status {batch.at[i, 'status']!r} has probability "
                                             f"{p_actual[batch.index.get_loc(i)]:.3f} given the resolution text (threshold 0.03)")


class PIIStatistical(Detector):
    problem, family, name = "l", "stat", "name lexicon + digit-run/@ anomaly vs reference text"
    TEXT = "resolution_description"

    def fit(self, ref, lookups):
        names = [l.strip() for l in NAMES_FILE.read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
        # a first name is only evidence if it is rare in normal 311 text (drops "Will", "Grant", "Hope"...)
        ref_text = " ".join(ref[self.TEXT].dropna().sample(min(20000, ref[self.TEXT].notna().sum()), random_state=0))
        common = {w for w in re.findall(r"\b[A-Z][a-z]+\b", ref_text)}
        self.names = {n for n in names if n not in common}
        # strings that recur across many reference texts are agency boilerplate (hotlines, emails, sentences);
        # remove them before measuring how unusual a text is
        from project_b.detectors.rules import boilerplate_contacts
        self.allow = boilerplate_contacts(ref)
        r = ref[self.TEXT].dropna().map(self._digit_run)
        self.max_digits = int(r.quantile(0.999))
        return self

    def _digit_run(self, s: str) -> int:
        from project_b.detectors.rules import PHONE, is_public_contact
        for m in PHONE.findall(s):
            if is_public_contact(m, getattr(self, "allow", set())):
                s = s.replace(m, " ")
        return max((len(m) for m in re.findall(r"\d+", re.sub(r"[\s().-]", "", s))), default=0)

    def detect(self, batch):
        if self.TEXT not in batch.columns:
            return Result(False)
        from project_b.detectors.rules import EMAIL, contact_key
        why = {}
        for i, s in batch[self.TEXT].fillna("").items():
            run = self._digit_run(s)
            emails = [e for e in EMAIL.findall(s) if contact_key(e) not in self.allow]
            if run >= max(self.max_digits + 1, 10):
                why[i] = f"a {run}-digit run not seen in reference text (reference 99.9th pct: {self.max_digits})"
            elif emails:
                why[i] = f"an email address {emails[0]!r} that is not agency boilerplate"
            else:
                for m in re.finditer(r"\b([A-Z][a-z]+)\s+([A-Z][a-z']+(?:\s[A-Z][a-z]+)?)\b", s):
                    if m.group(1) in self.names:
                        why[i] = f"a likely person name {m.group(0)!r} (first name in NYC name list, rare in 311 text)"
                        break
        flags = pd.Series(batch.index.isin(list(why)), index=batch.index)
        return flags_result(flags, lambda i: f"Row {i}: resolution text contains {why[i]}")


ALL = [ColumnProfiles, MajorityType, FormatChangePoint, GeoOutlier, DuplicateRateTest, NearDuplicateSimilarity,
       AgencyNullBinomial, DurationOutlier, ZipBoroughProbability, DescriptorProbability, StatusTextClassifier, PIIStatistical]
