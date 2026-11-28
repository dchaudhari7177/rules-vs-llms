"""Run every Project B measurement and write results/b_results.json.

Includes the end-to-end hybrid pipeline evaluation (Task 5): mixed batches where all nine row-level
problems are injected together (MIX_RATE each), some with a batch-level fault on top, plus clean
batches to count alert volume and LLM spend when nothing is wrong.
"""

from __future__ import annotations

import json
import time

import pandas as pd

from common.llm import ReplayMiss
from project_b import evaluate as ev
from project_b.injector import PROBLEMS, inject, make_batches, clean_rows
from project_b.pipeline import HybridPipeline
from results_util import RESULTS

MIX_RATE, N_MIX, N_MIX_CLEAN = 0.005, 6, 6
ROW_ORDER = ["h", "i", "j", "k", "l", "d", "b"]
EXTRA = [None, "g", "c", None, "g", None]  # batch-level fault added to mixed batch k


def mixed_batches(s):
    pool = clean_rows(ev.split_reference()[1], s.lookups["valid_pairs"], s.lookups["zip_borough"]).reset_index(drop=True)
    out = []
    for k, b in enumerate(make_batches(pool, N_MIX, ev.BATCH, seed=3)):
        labels = {}
        for p in ROW_ORDER + ([EXTRA[k]] if EXTRA[k] else []) + ["e", "f"]:
            inj = inject(b, p, MIX_RATE, seed=500 + k, ref=s.lookups)
            for q in labels:
                labels[q] = labels[q].reindex(inj.batch.index, fill_value=False)
            labels[p] = inj.row_labels.reindex(inj.batch.index, fill_value=False)
            b = inj.batch
        out.append((b, labels))
    return out


def eval_pipeline(use_llm: bool = True) -> dict:
    s = ev.setup()
    pipe = HybridPipeline(s.ref, s.lookups, use_llm=use_llm)
    tp = {p: 0 for p in PROBLEMS}
    pos = {p: 0 for p in PROBLEMS}
    batch_hit = {p: [0, 0] for p in ("c", "g")}
    flagged_bad = flagged_total = 0
    rows = calls = llm_rows = 0
    cost = secs = lat = 0.0
    for k, (b, labels) in enumerate(mixed_batches(s)):
        r = pipe.run(b, tag=f"mix{k}")
        rows += len(b); calls += r.llm_calls; llm_rows += r.llm_rows; cost += r.cost_usd; secs += r.seconds
        lat += r.llm_latency_ms
        any_flag = pd.Series(False, index=b.index)
        for p, lab in labels.items():
            f = r.flags.get(p, pd.Series(False, index=b.index)).reindex(b.index, fill_value=False)
            if p in batch_hit:
                batch_hit[p][0] += bool(f.any()); batch_hit[p][1] += 1
            tp[p] += int((f & lab).sum()); pos[p] += int(lab.sum())
        for f in r.flags.values():
            any_flag |= f.reindex(b.index, fill_value=False)
        bad = pd.concat(labels.values(), axis=1).any(axis=1)
        flagged_total += int(any_flag.sum()); flagged_bad += int((any_flag & bad).sum())
    # quarantine: schema break must stop the batch
    quarantined = sum(pipe.run(inj.batch, tag=f"schema{k}").quarantined for k, inj in enumerate(s.bad["a"][:4]))
    clean_alerts, clean_flagged = [], 0
    for k, b in enumerate(s.clean[:N_MIX_CLEAN]):
        r = pipe.run(b, tag=f"clean{k}")
        rows += len(b); calls += r.llm_calls; llm_rows += r.llm_rows; cost += r.cost_usd; secs += r.seconds
        lat += r.llm_latency_ms
        n_alerting = sum(bool(f.any()) for f in r.flags.values())
        clean_alerts.append(n_alerting)
        clean_flagged += int(sum(f.sum() for f in r.flags.values()))
    per_problem = {PROBLEMS[p]: (tp[p] / pos[p] if pos[p] else None) for p in PROBLEMS if p not in ("a", "c", "g")}
    return {
        "use_llm": use_llm,
        "row_recall_by_problem": per_problem,
        "batch_detection": {PROBLEMS[p]: f"{v[0]}/{v[1]}" for p, v in batch_hit.items()},
        "schema_break_quarantined": f"{quarantined}/4",
        "precision_of_flags_in_mixed_batches": flagged_bad / flagged_total if flagged_total else None,
        "clean_batches_with_any_alert": f"{sum(a > 0 for a in clean_alerts)}/{len(clean_alerts)}",
        "checks_alerting_per_clean_batch": clean_alerts,
        "flagged_rows_per_clean_batch": clean_flagged / N_MIX_CLEAN,
        "rows": rows, "llm_calls": calls, "llm_rows": llm_rows, "llm_share_of_rows": llm_rows / rows,
        "usd_total": cost, "usd_per_m_rows_llm": cost / rows * 1e6,
        # replay mode: secs is pure CPU (cached LLM answers are instant); add the recorded LLM latency
        "cpu_seconds": secs, "rows_per_s_cpu": rows / secs,
        "rows_per_s_end_to_end": rows / (secs + lat / 1000),
    }


def run() -> dict:
    from project_b import profile
    from project_b.detectors import rules, stats

    t0 = time.time()
    out = {"profile": json.loads((RESULTS / "b_profile.json").read_text()) if (RESULTS / "b_profile.json").exists() else None}
    if out["profile"] is None:
        profile.main()
        out["profile"] = json.loads((RESULTS / "b_profile.json").read_text())
    s = ev.setup()
    out["rules"] = ev.run_family(rules, s)
    out["stats"] = ev.run_family(stats, s)
    try:
        from project_b.evaluate_llm import run as run_llm
        out["llm"] = run_llm()
    except (ReplayMiss, RuntimeError) as exc:
        out["llm"] = {"not_recorded": str(exc)[:300]}
    out["pipeline_no_llm"] = eval_pipeline(use_llm=False)
    try:
        out["pipeline"] = eval_pipeline(use_llm=True)
    except (ReplayMiss, RuntimeError) as exc:
        out["pipeline"] = {"not_recorded": str(exc)[:300]}
    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "b_results.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run()
    print(json.dumps({k: v for k, v in res.items() if k not in ("profile", "rules", "stats")}, indent=1, default=str)[:5000])
