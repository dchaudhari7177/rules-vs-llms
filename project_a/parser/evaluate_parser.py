"""Score an extractor on the 50 plain-language descriptions.

Outcome classes per description, end to end (extractor -> policy -> engine):
  correct          right action, and when computing, the same tax as the gold facts give
  silent_wrong     computed a tax that differs from the gold answer (the dangerous one)
  guessed          computed when it should have asked or refused
  over_asked       asked when the gold facts were enough
  wrong_question   asked/refused, but the gold action was the other of the two
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from project_a.impl_rules.engine import calculate
from project_a.models import AMOUNT_FIELDS
from project_a.models import TaxInput
from project_a.parser.policy import Decision, Extraction, decide

DESCRIPTIONS = json.loads((Path(__file__).resolve().parent.parent / "tests_data" / "descriptions.json").read_text(encoding="utf-8"))
COMPARED = AMOUNT_FIELDS + ("age", "metro", "parents_senior")


def _norm(fields: dict) -> dict:
    out = {}
    for k in COMPARED:
        v = fields.get(k)
        if k in AMOUNT_FIELDS and v == 0:
            v = None  # "no investments" and silence mean the same thing to the calculator
        if v is not None:
            out[k] = v
    return out


def llm_decides(ex: Extraction) -> Decision:
    """The 'LLM decides everything' variant: trust the model's own compute/ask call, fill gaps with defaults."""
    action = getattr(ex, "llm_action", None) or "compute"
    if action != "compute":
        return Decision(action)
    f = ex.fields
    age = f.get("age") or {"senior": 65, "super_senior": 85}.get(ex.age_band or "", 30)
    kw = {k: v for k, v in f.items() if k in COMPARED and v is not None and k != "age"}
    try:
        return Decision("compute", tax_input=TaxInput(**{"gross_salary": 0, **kw, "age": age}))
    except ValueError:
        return Decision("clarify")


def _answer(ex: Extraction, decide_fn=decide):
    dec = decide_fn(ex)
    if dec.action != "compute":
        return dec, None
    res = calculate(dec.tax_input)
    return dec, (res.recommended, res.old.tax_payable, res.new.tax_payable)


def evaluate(extract: Callable[[str], Extraction], name: str, decide_fn=decide, descriptions=None) -> dict:
    rows = []
    t_total = cost = 0.0
    for d in (descriptions or DESCRIPTIONS):
        t0 = time.perf_counter()
        try:
            ex = extract(d["text"])
            error = ""
        except Exception as exc:  # an extractor crash is a result, not a harness failure
            ex, error = Extraction(salary_basis="ambiguous"), f"{type(exc).__name__}: {exc}"
        meta = getattr(ex, "meta", None)
        # For an LLM extractor use the latency measured when the call was recorded, not the cache read.
        t_total += meta["latency_ms"] / 1000 if meta else time.perf_counter() - t0
        cost += meta["cost_usd"] if meta else 0.0
        gold = Extraction.from_gold(d["gold"])
        dec, got = _answer(ex, decide_fn)
        _, want = _answer(gold)
        exp = d["expected_action"]
        if dec.action == "compute" and exp == "compute":
            outcome = "correct" if got == want else "silent_wrong"
        elif dec.action == "compute":
            outcome = "guessed"
        elif exp == "compute":
            outcome = "over_asked"
        else:
            outcome = "correct" if dec.action == exp else "wrong_question"
        g, e = _norm(gold.fields), _norm(ex.fields)
        rows.append({
            "id": d["id"], "style": d["style"], "expected": exp, "action": dec.action, "outcome": outcome,
            "fields_exact": g == e, "field_diffs": {k: (g.get(k), e.get(k)) for k in set(g) | set(e) if g.get(k) != e.get(k)},
            "flags_ok": (ex.salary_basis, ex.contradiction, ex.out_of_scope) == (gold.salary_basis, gold.contradiction, gold.out_of_scope),
            "ask_about": dec.ask_about, "error": error,
        })
    n = len(rows)
    summary = {
        "extractor": name,
        "n": n,
        "end_to_end_correct": sum(r["outcome"] == "correct" for r in rows),
        "silent_wrong": sum(r["outcome"] == "silent_wrong" for r in rows),
        "guessed_instead_of_asking": sum(r["outcome"] == "guessed" for r in rows),
        "over_asked": sum(r["outcome"] == "over_asked" for r in rows),
        "wrong_question": sum(r["outcome"] == "wrong_question" for r in rows),
        "fields_exact": sum(r["fields_exact"] for r in rows),
        "flags_exact": sum(r["flags_ok"] for r in rows),
        "errors": sum(bool(r["error"]) for r in rows),
        "mean_latency_ms": round(1000 * t_total / n, 2),
        "cost_per_1000_usd": round(1000 * cost / n, 4),
    }
    for style in ("hinglish", "formal", "contradictory", "incomplete"):
        sub = [r for r in rows if style in r["style"]]
        summary[f"correct_{style}"] = f"{sum(r['outcome'] == 'correct' for r in sub)}/{len(sub)}"
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    from project_a.parser.rule_parser import parse

    res = evaluate(parse, "regex")
    print(json.dumps(res["summary"], indent=1))
    for r in res["rows"]:
        if r["outcome"] != "correct" or not r["fields_exact"]:
            print(r["id"], r["outcome"], r["field_diffs"], r["ask_about"])
