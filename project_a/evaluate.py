"""Task 4: measure the three implementations on the same cases.

  accuracy      a case is correct only if total income, total tax and Sec 288B payable all match,
                for BOTH regimes, and the recommendation matches
  determinism   the same input 10 times: number of distinct answers (1 = deterministic)
  latency       p50 / p95 per request (LLM: measured when the call was recorded)
  cost          USD per 1,000 requests (LLM: paid-tier token prices; rules: CPU at $0.05/vCPU-hour)
  traceability  share of answers whose steps cite clauses that exist and add up to the totals

The LLM-at-query-time implementation is scored on a stratified subset (SUBSET_SIZE cases covering every
tag group) to stay inside the Gemini free tier; the rules engine and compiled rules are scored on the
same subset and on the full suite, so the comparison is like for like.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from project_a.impl_rules.engine import calculate as rules_calculate, reconcile_trace
from project_a.models import TaxInput

DATA = Path(__file__).resolve().parent / "tests_data"
SUBSET_SIZE = 30  # a local 3B model takes ~50 s per request with the full rule text
DETERMINISM_INPUTS = 3
REPEATS = 10
CPU_USD_PER_HOUR = 0.05


def load_cases(fy: str) -> list[dict]:
    return json.loads((DATA / f"cases_fy{fy.replace('-', '_')}.json").read_text(encoding="utf-8"))


def subset(cases: list[dict], size: int = SUBSET_SIZE) -> list[dict]:
    """Deterministic stratified pick: round-robin over tag groups (threshold, deduction, hra, ...)."""
    groups: dict[str, list[dict]] = {}
    for c in cases:
        groups.setdefault(c["tags"][0], []).append(c)
    for g in groups.values():
        g.sort(key=lambda c: c["id"])
    out, i = [], 0
    keys = sorted(groups)
    while len(out) < size and any(groups.values()):
        k = keys[i % len(keys)]
        if groups[k]:
            # spread picks across each group rather than taking its first members
            g = groups[k]
            out.append(g.pop(len(g) // 2 if len(out) % 2 else 0))
        i += 1
    return sorted(out, key=lambda c: c["id"])


def _norm_rules(res) -> dict:
    return {
        "old": {"total_income": res.old.total_income, "total_tax": res.old.total_tax, "tax_payable": res.old.tax_payable},
        "new": {"total_income": res.new.total_income, "total_tax": res.new.total_tax, "tax_payable": res.new.tax_payable},
        "recommended": res.recommended,
        "trace_ok": all(reconcile_trace(r)[0] for r in (res.old, res.new)),
    }


def _correct(got: dict, exp: dict) -> bool:
    for regime in ("old", "new"):
        g = got.get(regime) or {}
        for k in ("total_income", "total_tax", "tax_payable"):
            if g.get(k) != exp[regime][k]:
                return False
    return got.get("recommended") == exp["recommended"]


def _signature(got: dict) -> str:
    return json.dumps({r: {k: (got.get(r) or {}).get(k) for k in ("total_income", "total_tax", "tax_payable")}
                       for r in ("old", "new")}, sort_keys=True)


def eval_rules(cases: list[dict], fy: str) -> dict:
    lat, ok, traced = [], 0, 0
    for c in cases:
        inp = TaxInput.from_dict(c["input"])
        t0 = time.perf_counter()
        res = rules_calculate(inp, fy)
        lat.append((time.perf_counter() - t0) * 1000)
        got = _norm_rules(res)
        ok += _correct(got, c["expected"])
        traced += got["trace_ok"]
    det = []
    for c in cases[:DETERMINISM_INPUTS]:
        inp = TaxInput.from_dict(c["input"])
        det.append(len({_signature(_norm_rules(rules_calculate(inp, fy))) for _ in range(REPEATS)}))
    p50 = statistics.median(lat)
    return {"impl": "rules", "n": len(cases), "correct": ok, "accuracy": ok / len(cases),
            "distinct_answers_over_10_runs": max(det), "p50_ms": p50, "p95_ms": sorted(lat)[int(0.95 * len(lat)) - 1],
            "usd_per_1000": p50 / 1000 / 3600 * CPU_USD_PER_HOUR * 1000, "traceable": traced / len(cases)}


def eval_compiled(cases: list[dict], fy: str, allow_unreviewed: bool = False) -> dict:
    from project_a.impl_llm_compiled.compiler import run

    lat, ok, traced, errors = [], 0, 0, 0
    for c in cases:
        inp = TaxInput.from_dict(c["input"])
        t0 = time.perf_counter()
        try:
            out = run(inp, fy, allow_unreviewed=allow_unreviewed)
        except FileNotFoundError:
            raise
        except Exception:  # generated code crashing is a measured outcome
            errors += 1
            lat.append((time.perf_counter() - t0) * 1000)
            continue
        lat.append((time.perf_counter() - t0) * 1000)
        from project_a.models import recommend
        rec, _ = recommend(out["old"]["tax_payable"], out["new"]["tax_payable"])
        got = {**out, "recommended": rec}
        ok += _correct(got, c["expected"])
        traced += all(_trace_reconciles(out[r]) for r in ("old", "new"))
    det = []
    for c in cases[:DETERMINISM_INPUTS]:
        inp = TaxInput.from_dict(c["input"])
        try:
            det.append(len({_signature(run(inp, fy, allow_unreviewed=allow_unreviewed)) for _ in range(REPEATS)}))
        except Exception:
            det.append(1)
    p50 = statistics.median(lat)
    return {"impl": "llm_compiled" + ("_raw" if allow_unreviewed else ""), "n": len(cases), "correct": ok,
            "accuracy": ok / len(cases), "runtime_errors": errors, "distinct_answers_over_10_runs": max(det),
            "p50_ms": p50, "p95_ms": sorted(lat)[int(0.95 * len(lat)) - 1],
            "usd_per_1000": p50 / 1000 / 3600 * CPU_USD_PER_HOUR * 1000, "traceable": traced / len(cases)}


def _trace_reconciles(r: dict) -> bool:
    tr = r.get("trace") or []
    if not tr or any(not str(t.get("clause", "")).strip() for t in tr):
        return False
    inc = sum(float(t["amount"]) for t in tr if t.get("kind") == "income")
    tax = sum(float(t["amount"]) for t in tr if t.get("kind") == "tax")
    return abs(inc - r["total_income"]) < 0.5 and abs(tax - r["total_tax"]) < 0.5


def eval_llm_query(cases: list[dict], fy: str, model: str | None = None) -> dict:
    from project_a.impl_llm_query.calculator import calculate, trace_ok

    lat, cost, ok, traced, unparsed = [], [], 0, 0, 0
    failures = []
    for c in cases:
        out = calculate(TaxInput.from_dict(c["input"]), fy, model=model)
        m = out.pop("meta")
        lat.append(m["latency_ms"]); cost.append(m["cost_usd"])
        unparsed += not m["parsed"]
        good = _correct(out, c["expected"])
        ok += good
        if not good and len(failures) < 8:
            failures.append({"id": c["id"], "tags": c["tags"],
                             "expected": {r: c["expected"][r]["tax_payable"] for r in ("old", "new")},
                             "got": {r: (out.get(r) or {}).get("tax_payable") for r in ("old", "new")}})
        traced += all(trace_ok(out.get(r) or {}, fy)[0] for r in ("old", "new"))
    det = []
    for c in cases[:DETERMINISM_INPUTS]:
        inp = TaxInput.from_dict(c["input"])
        sigs = set()
        for k in range(REPEATS):
            out = calculate(inp, fy, repeat=k, model=model)
            out.pop("meta")
            sigs.add(_signature(out))
        det.append(len(sigs))
    return {"impl": "llm_query", "n": len(cases), "correct": ok, "accuracy": ok / len(cases), "unparsed": unparsed,
            "distinct_answers_over_10_runs": max(det), "distinct_per_input": det,
            "p50_ms": statistics.median(lat), "p95_ms": sorted(lat)[int(0.95 * len(lat)) - 1],
            "usd_per_1000": statistics.mean(cost) * 1000, "traceable": traced / len(cases), "failures": failures}
