"""Task 5: the hybrid data-quality pipeline.

Stage 1  rules on every row          cheap, deterministic, explainable
Stage 2  statistics once per batch   catches what has no crisp rule
Stage 3  LLM only on flagged rows    confirms candidates where text meaning matters

Which detector serves each problem is set in STAGES and justified by the
measurements in RESULTS_B.md / DECISION_MATRIX.md. A batch whose schema
check fails is quarantined: the remaining checks would run on the wrong
columns, so we stop and alert instead.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import pandas as pd

from common.llm import generate
from project_b.detectors import rules, stats
from project_b.detectors.llm_review import DEFINITIONS, SYSTEM, rows_to_lines
from project_b.injector import PROBLEMS

# problem -> (stage, detector class, confirm with LLM?)
STAGES = {
    "a": ("rule", rules.SchemaColumns, False),
    "b": ("rule", rules.NumericType, False),
    "c": ("rule", rules.DateFormat, False),
    "d": ("rule", rules.CoordinateRange, False),
    "e": ("rule", rules.ExactDuplicates, False),
    "f": ("stat", stats.NearDuplicateSimilarity, False),
    "g": ("stat", stats.AgencyNullBinomial, False),
    "h": ("rule", rules.ClosedBeforeCreated, False),
    "i": ("stat", stats.ZipBoroughProbability, False),
    "j": ("rule", rules.AllowedPairs, False),
    "k": ("stat", stats.StatusTextClassifier, True),
    "l": ("hybrid", None, True),  # regex for phones/emails (no LLM) + name candidates confirmed by LLM
}

CONFIRM_SCHEMA = {
    "type": "object",
    "properties": {"verdicts": {"type": "array", "items": {"type": "object", "properties": {
        "row_id": {"type": "integer"}, "has_problem": {"type": "boolean"}, "explanation": {"type": "string"}},
        "required": ["row_id", "has_problem", "explanation"]}}},
    "required": ["verdicts"],
}


@dataclass
class PipelineResult:
    quarantined: bool
    flags: dict = field(default_factory=dict)  # problem -> boolean Series
    alerts: dict = field(default_factory=dict)  # problem -> list[str]
    llm_calls: int = 0
    llm_rows: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    llm_latency_ms: float = 0.0


class HybridPipeline:
    def __init__(self, ref: pd.DataFrame, lookups: dict, use_llm: bool = True, model: str | None = None):
        self.dets = {p: cls().fit(ref, lookups) for p, (_, cls, _) in STAGES.items() if cls is not None}
        self.pii_regex = rules.PIIRegex().fit(ref, lookups)
        self.pii_names = stats.PIIStatistical().fit(ref, lookups)
        self.use_llm, self.model = use_llm, model

    def _confirm(self, batch, ids, problem, tag, res: PipelineResult):
        """Ask the LLM to confirm or reject candidate rows for one problem type."""
        keep = set()
        for start in range(0, len(ids), 40):
            chunk = ids[start:start + 40]
            prompt = (f"{DEFINITIONS}\n\nAn automated check flagged the rows below as possibly having the problem "
                      f"'{PROBLEMS[problem]}'. For each row decide whether it really has THIS problem. Explain in one "
                      f"sentence naming the field and value.\n\nROWS\n{rows_to_lines(batch, chunk)}")
            resp = generate(prompt, namespace=f"b_llm_confirm/{tag}", system=SYSTEM, schema=CONFIRM_SCHEMA,
                            temperature=0.0, model=self.model)
            res.llm_calls += 1
            res.llm_rows += len(chunk)
            res.cost_usd += resp.cost_usd
            res.llm_latency_ms += resp.latency_ms
            for v in resp.json().get("verdicts", []):
                if v.get("has_problem") and v.get("row_id") in chunk:
                    keep.add(v["row_id"])
                    res.alerts.setdefault(problem, []).append(f"Row {v['row_id']} (LLM-confirmed): {v['explanation']}")
        return keep

    def run(self, batch: pd.DataFrame, tag: str = "") -> PipelineResult:
        t0 = time.perf_counter()
        res = PipelineResult(quarantined=False)
        schema = self.dets["a"].detect(batch)
        if schema.batch_alert:
            res.quarantined = True
            res.alerts["a"] = schema.alerts
            res.seconds = time.perf_counter() - t0
            return res
        for p, (stage, _, confirm) in STAGES.items():
            if p in ("a", "l"):
                continue
            r = self.dets[p].detect(batch)
            flags = r.row_flags if r.row_flags is not None else pd.Series(r.batch_alert, index=batch.index)
            if confirm and self.use_llm and flags.any():
                ids = [int(i) for i in flags[flags].index]
                keep = self._confirm(batch, ids, p, f"{tag}-{p}", res)
                flags = pd.Series(batch.index.isin(list(keep)), index=batch.index)
            else:
                res.alerts[p] = r.alerts
            res.flags[p] = flags
        # PII: regex is decisive for phones/emails; name candidates from the lexicon go to the LLM
        rx = self.pii_regex.detect(batch)
        nm = self.pii_names.detect(batch)
        res.alerts["l"] = list(rx.alerts)
        cand = nm.row_flags & ~rx.row_flags
        name_hits = pd.Series(False, index=batch.index)
        if self.use_llm and cand.any():
            keep = self._confirm(batch, [int(i) for i in cand[cand].index], "l", f"{tag}-l", res)
            name_hits = pd.Series(batch.index.isin(list(keep)), index=batch.index)
        res.flags["l"] = rx.row_flags | name_hits
        res.seconds = time.perf_counter() - t0
        return res
