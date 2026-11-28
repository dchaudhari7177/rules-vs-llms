"""Compare an implementation with values read off the official e-Filing calculator.

``tests_data/official_checks.json`` holds 116 values captured on 2026-11-28
(66 from the Basic calculator, 50 from the Advanced calculator, both FYs).

Advanced checks must match exactly. Basic checks must match exactly OR be
explained by one of the Basic calculator's documented limits; an explanation
only counts when re-computing with that limit reproduces the official figure
to the rupee (see ``_basic_emulation``). Anything else is a real mismatch.

Run:  python -m project_a.official_checks
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from project_a.models import TaxInput
from project_a.oracle import NEW_2024, NEW_2025, OLD_60_79, OLD_80_PLUS, OLD_BELOW_60, P, _progressive

DATA = Path(__file__).resolve().parent / "tests_data" / "official_checks.json"
STD = {"old": 50000, "new": 75000}
REBATE = {("2024-25", "old"): (500000, 12500), ("2024-25", "new"): (700000, 25000),
          ("2025-26", "old"): (500000, 12500), ("2025-26", "new"): (1200000, 60000)}


def load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def _basic_emulation(fy: str, regime: str, age: int, ti: int) -> int:
    """What the Basic calculator shows: no 288A rounding, no 87A marginal relief,
    surcharge marginal relief only at Rs 50 lakh, paise dropped."""
    if regime == "new":
        bands = NEW_2024 if fy == "2024-25" else NEW_2025
        sur = [(20000000, 25), (10000000, 15), (5000000, 10)]
    else:
        bands = OLD_80_PLUS if age >= 80 else OLD_60_79 if age >= 60 else OLD_BELOW_60
        sur = [(50000000, 37), (20000000, 25), (10000000, 15), (5000000, 10)]
    tax = _progressive(ti, bands) / P
    limit, cap = REBATE[(fy, regime)]
    if ti <= limit:
        tax -= min(tax, cap)
    s = 0.0
    for thr, pct in sur:
        if ti > thr:
            s = tax * pct / 100
            if thr == 5000000:
                ceiling = _progressive(thr, bands) / P + (ti - thr)
                s = min(s, ceiling - tax)
            break
    return int(round((tax + s) * 1.04, 6))


def compare(calc: Callable[[TaxInput, str], dict], fys=("2024-25", "2025-26")) -> dict:
    """``calc(inp, fy)`` returns {'old': {'total_income', 'total_tax'}, 'new': {...}}."""
    doc = load()
    rows = []
    for chk in doc["checks"]:
        if chk["fy"] not in fys:
            continue
        for regime in ("old", "new"):
            ti = chk["taxable_income"]
            inp = TaxInput(gross_salary=ti + STD[regime], age=chk["age"])
            got = calc(inp, chk["fy"])[regime]["total_tax"]
            official = chk["official"][f"{regime}_tax"]
            status = "match" if got == official else (
                "explained" if _basic_emulation(chk["fy"], regime, chk["age"], ti) == official else "MISMATCH")
            rows.append({"calculator": "Basic", "fy": chk["fy"], "regime": regime, "age": chk["age"],
                         "taxable_income": ti, "official": official, "ours": got, "status": status})
    for chk in doc["advanced_checks"]:
        if chk["fy"] not in fys:
            continue
        regime = chk["regime"]
        out = calc(TaxInput(**chk["input"]), chk["fy"])[regime]
        ok = out["total_tax"] == chk["official"]["total_tax"] and out["total_income"] == chk["official"]["total_income"]
        rows.append({"calculator": "Advanced", "fy": chk["fy"], "regime": regime, "age": chk["input"]["age"],
                     "gross_salary": chk["input"]["gross_salary"], "official": chk["official"]["total_tax"],
                     "ours": out["total_tax"], "status": "match" if ok else "MISMATCH"})
    summary = {s: sum(r["status"] == s for r in rows) for s in ("match", "explained", "MISMATCH")}
    return {"summary": summary, "rows": rows}


def engine_calc(inp: TaxInput, fy: str) -> dict:
    from project_a.impl_rules.engine import calculate
    res = calculate(inp, fy)
    return {r: {"total_income": getattr(res, r).total_income, "total_tax": getattr(res, r).total_tax} for r in ("old", "new")}


def oracle_calc(inp: TaxInput, fy: str) -> dict:
    from project_a.oracle import oracle_tax
    return oracle_tax(inp, fy)


if __name__ == "__main__":
    for name, fn in (("oracle", oracle_calc), ("rules engine", engine_calc)):
        try:
            res = compare(fn)
        except LookupError as exc:  # engine without FY 2025-26 config yet
            res = compare(fn, fys=("2024-25",))
            print(f"[{name}] FY 2025-26 skipped: {exc}")
        print(name, res["summary"])
        for r in res["rows"]:
            if r["status"] != "match":
                print("   ", r)
