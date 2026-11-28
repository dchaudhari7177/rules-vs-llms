"""Task 3c/4: measure LLM review on the same injected batches as the other families.

The free tier cannot review 40,000 rows per problem, so the LLM sees samples:
  row-level problems: per batch, ROW_BAD corrupted rows + ROW_CLEAN uncorrupted rows (shuffled, one chunk),
                      over LLM_BATCHES batches; plus CLEAN_CHUNKS chunks drawn from clean batches.
  batch-level problems (a, c, g): LLM_BATCHES corrupted batches and LLM_BATCHES clean batches, one call each.

Recall is measured on corrupted rows and the false-positive rate on clean rows; neither depends on how
many bad rows we put in the chunk. Precision and batch-level alarm rates at the real 2% prevalence are
then derived from those two rates (formulas in RESULTS_B.md).
"""

from __future__ import annotations

import json
import random

import numpy as np
import pandas as pd

from common.llm import PRICING, DEFAULT_MODEL
from project_b.common import RESULTS
from project_b.detectors.llm_review import CHUNK, review_batch, review_rows
from project_b.evaluate import BATCH, RATE, explain_score, setup
from project_b.injector import PROBLEMS

ROW_PROBLEMS = ["b", "d", "e", "f", "h", "i", "j", "k", "l"]
BATCH_PROBLEMS = ["a", "c", "g"]
LLM_BATCHES, ROW_BAD, ROW_CLEAN, CLEAN_CHUNKS = 2, 20, 20, 4


def _originals(inj, dup_ids):
    """For appended duplicates, the earlier row each one copies, so the pair sits in the same chunk."""
    b = inj.batch
    key = ["complaint_type", "descriptor", "incident_address", "agency"]
    out = []
    n_orig = int((~inj.row_labels).sum())
    for i in dup_ids:
        m = (b.loc[: n_orig - 1, key] == b.loc[i, key]).all(axis=1)
        if m.any():
            out.append(int(m.idxmax()))
    return out


def run(model: str | None = None) -> dict:
    s = setup()
    model = model or DEFAULT_MODEL
    rng = random.Random(7)
    results, examples = {}, {}
    tokens_in = tokens_out = rows_reviewed = 0
    latency_ms = 0.0
    calls = 0

    # clean-only chunks: false positives per problem type
    fp_by_type = {p: 0 for p in PROBLEMS}
    clean_rows_seen = 0
    for k in range(CLEAN_CHUNKS):
        b = s.clean[k]
        ids = sorted(rng.sample(range(len(b)), CHUNK))
        issues, resp = review_rows(b, ids, tag=f"clean{k}", model=model)
        calls += 1; tokens_in += resp.input_tokens; tokens_out += resp.output_tokens
        latency_ms += resp.latency_ms; rows_reviewed += len(ids)
        clean_rows_seen += len(ids)
        flagged = {}
        for it in issues:
            flagged.setdefault(it["problem"], set()).add(it["row_id"])
        for p, name in PROBLEMS.items():
            fp_by_type[p] += len(flagged.get(name, set()) & set(ids))

    for p in ROW_PROBLEMS:
        name = PROBLEMS[p]
        tp = fn = fp = n_clean = 0
        any_tp = any_fp = 0
        alerts = []
        for k in range(LLM_BATCHES):
            inj = s.bad[p][k]
            bad_ids = [int(i) for i in inj.row_labels[inj.row_labels].index]
            bad_ids = sorted(rng.sample(bad_ids, min(ROW_BAD, len(bad_ids))))
            extra = _originals(inj, bad_ids) if p in ("e", "f") else []
            pool = [i for i in range(len(inj.batch)) if not inj.row_labels.iloc[i] and i not in extra]
            clean_ids = extra + rng.sample(pool, ROW_CLEAN - min(len(extra), ROW_CLEAN))
            ids = bad_ids + clean_ids
            rng.shuffle(ids)
            issues, resp = review_rows(inj.batch, ids, tag=f"{p}{k}", model=model)
            calls += 1; tokens_in += resp.input_tokens; tokens_out += resp.output_tokens
            latency_ms += resp.latency_ms; rows_reviewed += len(ids)
            hit = {it["row_id"] for it in issues if it["problem"] == name}
            hit_any = {it["row_id"] for it in issues}
            any_tp += len(hit_any & set(bad_ids)); any_fp += len(hit_any & set(clean_ids))
            tp += len(hit & set(bad_ids)); fn += len(set(bad_ids) - hit)
            fp += len(hit & set(clean_ids)); n_clean += len(clean_ids)
            alerts += [f"Row {it['row_id']}: {it['explanation']}" for it in issues if it["problem"] == name][:3]
        recall = tp / (tp + fn) if tp + fn else None
        fpr = (fp + fp_by_type[p]) / (n_clean + clean_rows_seen)
        results[p] = {"recall": recall, "fpr": fpr, "explain": explain_score(alerts), "example": alerts[0] if alerts else "",
                      "recall_any_type": any_tp / (tp + fn) if tp + fn else None,
                      "fpr_any_type": any_fp / n_clean if n_clean else None}

    for p in BATCH_PROBLEMS:
        name = PROBLEMS[p]
        det = fa = 0
        alerts = []
        for k in range(LLM_BATCHES):
            issues, resp = review_batch(s.bad[p][k].batch, s.ref, tag=f"{p}{k}", model=model)
            calls += 1; tokens_in += resp.input_tokens; tokens_out += resp.output_tokens; latency_ms += resp.latency_ms
            got = [it for it in issues if it["problem"] == name]
            det += bool(got)
            alerts += [it["explanation"] for it in got][:2]
        for k in range(LLM_BATCHES):
            issues, resp = review_batch(s.clean[k], s.ref, tag=f"clean{k}", model=model)
            if p == BATCH_PROBLEMS[0]:  # same call for every problem: count its tokens once
                calls += 1; tokens_in += resp.input_tokens; tokens_out += resp.output_tokens; latency_ms += resp.latency_ms
            fa += any(it["problem"] == name for it in issues)
        results[p] = {"batch_detection": det / LLM_BATCHES, "batch_false_alarm": fa / LLM_BATCHES,
                      "explain": explain_score(alerts), "example": alerts[0] if alerts else ""}

    price_in, price_out = PRICING.get(model, PRICING["gemini-2.5-flash"])
    row_calls_tokens = (tokens_in, tokens_out)
    per_row_usd = None
    if rows_reviewed:
        # token totals include batch calls; isolate row-review cost by the share of calls that were row reviews
        row_calls = CLEAN_CHUNKS + LLM_BATCHES * len(ROW_PROBLEMS)
        share = row_calls / calls
        per_row_usd = (tokens_in * share * price_in + tokens_out * share * price_out) / 1e6 / rows_reviewed
    summary = {"model": model, "calls": calls, "rows_reviewed": rows_reviewed, "input_tokens": tokens_in,
               "output_tokens": tokens_out, "usd_per_m_rows_row_review": per_row_usd * 1e6 if per_row_usd else None,
               "rows_per_s_sequential": rows_reviewed / (latency_ms / 1000) if latency_ms else None,
               "clean_chunk_fp_by_type": {PROBLEMS[p]: v for p, v in fp_by_type.items()}, "clean_rows_seen": clean_rows_seen}

    # derived: what full per-row review of a 2,000-row batch at 2% prevalence would look like
    for p in ROW_PROBLEMS:
        r = results[p]
        rec, fpr = r["recall"] or 0.0, r["fpr"]
        bad_rows = BATCH * RATE
        r["precision_at_2pct"] = (rec * bad_rows) / (rec * bad_rows + fpr * BATCH) if (rec or fpr) else None
        r["batch_detection_full_review"] = 1 - (1 - rec) ** bad_rows
        r["batch_false_alarm_full_review"] = 1 - (1 - fpr) ** BATCH
    out = {"summary": summary, "per_problem": results}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "b_detectors_llm.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run()
    print(json.dumps(res["summary"], indent=1))
    for p, r in res["per_problem"].items():
        print(p, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "example"})
