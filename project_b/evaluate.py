"""Task 4: measure every detector on every problem type.

Protocol (fixed seeds, so the numbers are reproducible):
  * fit each detector on January-June 2023 (reference)
  * N_CLEAN clean batches and, per problem, N_BAD corrupted batches of BATCH rows from July-December
  * row-level problems are injected into RATE of the rows

Metrics per (problem, detector):
  batch_detection   share of corrupted batches with an alert
  batch_false_alarm share of clean batches with an alert
  row_recall        flagged corrupted rows / corrupted rows        (row-level problems)
  row_precision     corrupted rows among flagged rows, in corrupted batches
  row_fpr           flagged rows / rows, in clean batches
  rows_per_s        throughput on this laptop (detect() only)
  usd_per_m_rows    LLM tokens at paid-tier prices; CPU time at an assumed $0.05 per vCPU-hour
  explain           0-3: alert names the column, the row, and the violated expectation/threshold
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from project_b.common import RESULTS, SCHEMA
from project_b.injector import PROBLEMS, BATCH_LEVEL, clean_rows, inject, make_batches, reference_lookups, split_reference

BATCH, N_CLEAN, N_BAD, RATE, N_RAW = 2000, 10, 10, 0.02, 5
CPU_USD_PER_HOUR = 0.05


@dataclass
class Setup:
    ref: pd.DataFrame
    lookups: dict
    clean: list[pd.DataFrame]
    bad: dict  # problem -> list[Injected]
    raw: list[pd.DataFrame]  # unfiltered July-December batches: real-world alert volume


_SETUP: Setup | None = None


def setup() -> Setup:
    global _SETUP
    if _SETUP is None:
        ref, ev = split_reference()
        lookups = reference_lookups(ref)
        pool = clean_rows(ev, lookups["valid_pairs"], lookups["zip_borough"]).reset_index(drop=True)
        clean = make_batches(pool, N_CLEAN, BATCH, seed=1)
        bad = {p: [inject(b, p, RATE, seed=100 + k, ref=lookups) for k, b in enumerate(make_batches(pool, N_BAD, BATCH, seed=2))]
               for p in PROBLEMS}
        raw = make_batches(ev.reset_index(drop=True), N_RAW, BATCH, seed=4)
        _SETUP = Setup(ref, lookups, clean, bad, raw)
    return _SETUP


COLS = set(SCHEMA)


def explain_score(alerts: list[str]) -> float:
    """0-3 per alert, averaged: names a column, points at a row, states the expectation or threshold."""
    if not alerts:
        return float("nan")
    scores = []
    for a in alerts:
        if a.startswith("..."):
            continue
        s = 0
        s += any(c in a for c in COLS) or bool(re.search(r"column", a, re.I))
        s += bool(re.search(r"\brows?\s+\d+|\brow_id\b|unique_key", a, re.I))
        s += bool(re.search(r"threshold|expected|limit|should|requires|but|vs|not an allowed|outside|before|is in|"
                            r"is not|contradict|instead of|does not match", a, re.I))
        scores.append(s)
    return float(np.mean(scores)) if scores else float("nan")


def measure(det, problem: str, s: Setup | None = None, n_bad: int | None = None, n_clean: int | None = None) -> dict:
    s = s or setup()
    bad = s.bad[problem][: n_bad or N_BAD]
    clean = s.clean[: n_clean or N_CLEAN]
    t_cpu, rows = 0.0, 0
    det_hits, fa_hits = 0, 0
    tp = fn = fp_bad = 0
    fp_clean = clean_rows_n = 0
    llm = {"calls": 0, "cost": 0.0, "in": 0, "out": 0, "lat": 0.0}
    alerts_all = []
    for inj in bad:
        t0 = time.perf_counter()
        r = det.detect(inj.batch)
        t_cpu += time.perf_counter() - t0
        rows += len(inj.batch)
        det_hits += r.batch_alert
        alerts_all += r.alerts[:3]
        for k, v in (("calls", r.llm_calls), ("cost", r.cost_usd), ("in", r.input_tokens), ("out", r.output_tokens), ("lat", r.llm_latency_ms)):
            llm[k] += v
        if r.row_flags is not None and problem not in BATCH_LEVEL - {"g"}:
            f = r.row_flags.reindex(inj.row_labels.index, fill_value=False)
            tp += int((f & inj.row_labels).sum())
            fn += int((~f & inj.row_labels).sum())
            fp_bad += int((f & ~inj.row_labels).sum())
    for b in clean:
        t0 = time.perf_counter()
        r = det.detect(b)
        t_cpu += time.perf_counter() - t0
        rows += len(b)
        fa_hits += r.batch_alert
        for k, v in (("calls", r.llm_calls), ("cost", r.cost_usd), ("in", r.input_tokens), ("out", r.output_tokens), ("lat", r.llm_latency_ms)):
            llm[k] += v
        if r.row_flags is not None:
            fp_clean += int(r.row_flags.sum())
            clean_rows_n += len(b)
    raw_alert = raw_flag = raw_rows = 0
    for b in s.raw:
        r = det.detect(b)
        raw_alert += r.batch_alert
        if r.row_flags is not None:
            raw_flag += int(r.row_flags.sum())
            raw_rows += len(b)
    rows_reviewed = getattr(det, "rows_reviewed", None)
    llm_rows = rows_reviewed() if callable(rows_reviewed) else rows
    cpu_cost_per_m = t_cpu / 3600 * CPU_USD_PER_HOUR * 1e6 / rows
    llm_cost_per_m = llm["cost"] / llm_rows * 1e6 if llm["calls"] else 0.0
    out = {
        "problem": problem, "problem_name": PROBLEMS[problem], "family": det.family, "detector": det.name,
        "batch_detection": det_hits / len(bad), "batch_false_alarm": fa_hits / len(clean),
        "row_recall": tp / (tp + fn) if tp + fn else None,
        "row_precision": tp / (tp + fp_bad) if tp + fp_bad else None,
        "row_fpr": fp_clean / clean_rows_n if clean_rows_n else None,
        "rows_per_s": rows / (t_cpu + llm["lat"] / 1000) if (t_cpu + llm["lat"]) else None,
        "usd_per_m_rows": round(cpu_cost_per_m + llm_cost_per_m, 4),
        "llm_calls": llm["calls"],
        "raw_batch_alert": raw_alert / len(s.raw),
        "raw_row_flag_rate": raw_flag / raw_rows if raw_rows else None,
        "explain": explain_score(alerts_all),
        "example_alert": next((a for a in alerts_all if not a.startswith("...")), ""),
    }
    return out


def run_family(module, s: Setup | None = None) -> list[dict]:
    s = s or setup()
    out = []
    for cls in module.ALL:
        det = cls().fit(s.ref, s.lookups)
        out.append(measure(det, det.problem, s))
    return out


def main() -> None:
    from project_b.detectors import rules, stats

    s = setup()
    rows = run_family(rules, s) + run_family(stats, s)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "b_detectors_rules_stats.json").write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    df = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df[["problem", "family", "batch_detection", "batch_false_alarm", "row_recall", "row_precision",
                  "row_fpr", "raw_batch_alert", "raw_row_flag_rate", "explain"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
