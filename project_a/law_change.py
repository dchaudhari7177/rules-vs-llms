"""Task 5: what breaks, loudly or silently, when the law changes to FY 2025-26.

For the rules engine we simulate the realistic ways a Budget update goes wrong
and count how many FY 2025-26 test cases each would get wrong:

  stale        FY 2024-25 numbers used for FY 2025-26 (someone forgot the update)
  slabs_only   new slabs, old 87A rebate (7L / 25,000)
  rebate_only  new 87A rebate, old slabs
  no_relief    everything new except 87A marginal relief switched off
  full         the actual change

A wrong answer with no error is *silent*. The engine itself refuses an FY it
has no config for (a loud failure); the rows below show what the test suite
catches if someone bypasses that guard with a wrong config.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from project_a.impl_rules.engine import compute_regime, load_law
from project_a.models import TaxInput

CASES = json.loads((Path(__file__).resolve().parent / "tests_data" / "cases_fy2025_26.json").read_text(encoding="utf-8"))


def _wrong(law: dict) -> tuple[int, int]:
    wrong_cases = wrong_regimes = 0
    for c in CASES:
        inp = TaxInput.from_dict(c["input"])
        bad = 0
        for regime in ("old", "new"):
            got = compute_regime(inp, law, regime)
            if got.total_tax != c["expected"][regime]["total_tax"]:
                bad += 1
        wrong_cases += bad > 0
        wrong_regimes += bad
    return wrong_cases, wrong_regimes


def rules_mutations() -> list[dict]:
    old, new = load_law("2024-25"), load_law("2025-26")
    variants = {"stale": copy.deepcopy(old)}
    v = copy.deepcopy(new); v["rebate_87a"]["new"] = copy.deepcopy(old["rebate_87a"]["new"]); variants["slabs_only"] = v
    v = copy.deepcopy(new); v["slabs"]["new"] = copy.deepcopy(old["slabs"]["new"]); variants["rebate_only"] = v
    v = copy.deepcopy(new); v["rebate_87a"]["new"]["marginal_relief"] = False; variants["no_relief"] = v
    variants["full"] = new
    out = []
    for name, law in variants.items():
        cases, regimes = _wrong(law)
        out.append({"variant": name, "wrong_cases": cases, "of": len(CASES), "raises_error": False,
                    "caught_by_suite": cases > 0 if name != "full" else None})
    return out


if __name__ == "__main__":
    for row in rules_mutations():
        print(row)
