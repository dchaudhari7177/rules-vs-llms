"""Generate the Project A test suite (Task 1).

Expected values come from ``oracle.py`` (an independent implementation), never
from the engine under test. The builder also runs the engine and refuses to
write the file if the two disagree on any case, so a disagreement is a bug to
investigate, not something that silently becomes the "expected" answer.

Run:  python -m project_a.build_cases
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from project_a.impl_rules.engine import calculate
from project_a.models import TaxInput, recommend
from project_a.oracle import oracle_tax

OUT_DIR = Path(__file__).resolve().parent / "tests_data"

STD = {"old": 50000, "new": 75000}

# Taxable-income thresholds that matter for each FY. For each one we test
# just below, at, and just above. Steps of 10 matter because Sec 288A rounds
# total income to the nearest 10; steps of 4/5 test that rounding itself.
NEW_THRESHOLDS = {
    "2024-25": [300000, 700000, 722220, 1000000, 1200000, 1500000, 5000000, 10000000, 20000000, 50000000],
    "2025-26": [400000, 800000, 1200000, 1270590, 1600000, 2000000, 2400000, 5000000, 10000000, 20000000, 50000000],
}
OLD_THRESHOLDS = [250000, 300000, 500000, 1000000, 5000000, 10000000, 20000000, 50000000]
OFFSETS = [-10, -5, 0, 4, 5, 10, 1000]
# Marginal-relief zones above each surcharge threshold.
SURCHARGE_ZONES = [5000000, 10000000, 20000000, 50000000]
RELIEF_OFFSETS = [25000, 150000, 400000]


def _case(cid: str, tags: list[str], fy: str, **inp) -> dict:
    ti = TaxInput(**inp)
    exp = oracle_tax(ti, fy)
    rec, savings = recommend(exp["old"]["tax_payable"], exp["new"]["tax_payable"])
    return {
        "id": cid,
        "fy": fy,
        "tags": tags,
        "input": ti.to_dict(),
        "expected": {**exp, "recommended": rec, "savings": savings},
        "source": "oracle",
    }


def build(fy: str) -> list[dict]:
    cases: list[dict] = []
    n = 0

    def add(tags, **inp):
        nonlocal n
        n += 1
        cases.append(_case(f"{fy}-{n:03d}", tags, fy, **inp))

    # 1. New-regime slab / rebate / surcharge thresholds (gross = taxable income + std deduction).
    for t in NEW_THRESHOLDS[fy]:
        for off in OFFSETS:
            add(["threshold", "new_regime", f"ti={t}", f"offset={off}"], gross_salary=t + off + STD["new"])

    # 2. Old-regime thresholds, for the three age bands (only the relevant ones per band).
    for age, band in ((30, "below_60"), (65, "60_to_79"), (85, "80_plus")):
        for t in OLD_THRESHOLDS:
            if band == "below_60" and t == 300000:
                continue
            if band == "60_to_79" and t == 250000:
                continue
            if band == "80_plus" and t in (250000, 300000):
                continue
            for off in (-10, 0, 10):
                add(["threshold", "old_regime", band, f"ti={t}", f"offset={off}"], age=age, gross_salary=t + off + STD["old"])

    # 3. Surcharge marginal-relief zones, both regimes.
    for t in SURCHARGE_ZONES:
        for off in RELIEF_OFFSETS:
            add(["surcharge", "marginal_relief", f"ti~{t}+{off}"], gross_salary=t + off + STD["new"])
            add(["surcharge", "marginal_relief", "old_regime", f"ti~{t}+{off}"], gross_salary=t + off + STD["old"])

    # 4. Deduction caps (old regime) around each limit.
    base = 1200000
    for v in (149999, 150000, 150001, 300000):
        add(["deduction", "80C", f"80C={v}"], gross_salary=base, sec80c=v)
    for v in (49999, 50000, 50001):
        add(["deduction", "80CCD(1B)", f"nps={v}"], gross_salary=base, sec80ccd1b=v)
    for age in (30, 60, 59):
        for v in (24999, 25000, 25001, 50001):
            add(["deduction", "80D_self", f"age={age}", f"premium={v}"], age=age, gross_salary=base, sec80d_self=v)
    for senior in (False, True):
        for v in (25000, 25001, 50000, 50001):
            add(["deduction", "80D_parents", f"senior={senior}", f"premium={v}"], gross_salary=base,
                sec80d_parents=v, parents_senior=senior)
    for v in (199999, 200000, 200001, 350000):
        add(["deduction", "home_loan", f"interest={v}"], gross_salary=base, home_loan_interest=v)
    add(["deduction", "all_maxed"], gross_salary=2500000, sec80c=150000, sec80ccd1b=50000, sec80d_self=25000,
        sec80d_parents=50000, parents_senior=True, home_loan_interest=200000)
    add(["deduction", "exceeds_gti"], gross_salary=300000, sec80c=150000, sec80ccd1b=50000, sec80d_self=25000,
        sec80d_parents=50000, parents_senior=True, home_loan_interest=200000)

    # 5. HRA: make each Rule 2A limb the binding one, metro and non-metro.
    for metro in (True, False):
        # actual HRA binding
        add(["hra", "limb=actual", f"metro={metro}"], gross_salary=1200000, basic_da=600000, hra_received=150000,
            rent_paid=400000, metro=metro)
        # rent - 10% salary binding
        add(["hra", "limb=rent_minus_10pct", f"metro={metro}"], gross_salary=1200000, basic_da=600000,
            hra_received=300000, rent_paid=180000, metro=metro)
        # % of salary binding
        add(["hra", "limb=pct_of_salary", f"metro={metro}"], gross_salary=1200000, basic_da=400000,
            hra_received=300000, rent_paid=500000, metro=metro)
        # rent below 10% of salary -> zero exemption
        add(["hra", "rent_below_10pct", f"metro={metro}"], gross_salary=1200000, basic_da=600000,
            hra_received=200000, rent_paid=50000, metro=metro)
    add(["hra", "no_rent"], gross_salary=1200000, basic_da=600000, hra_received=200000, rent_paid=0, metro=True)
    add(["hra", "rent_no_hra"], gross_salary=1200000, basic_da=600000, hra_received=0, rent_paid=300000, metro=True)
    add(["hra", "odd_amounts_rounding"], gross_salary=987654, basic_da=333333, hra_received=123457, rent_paid=155555,
        metro=False)

    # 6. Degenerate salaries.
    for g in (0, 1, 49999, 50000, 74999, 75000, 75001):
        add(["edge", "tiny_salary", f"gross={g}"], gross_salary=g)

    # 7. Seeded realistic profiles.
    rng = random.Random(f"profiles-{fy}")
    while len(cases) < 255:
        gross = rng.choice([rng.randrange(300000, 2500000, 1000), rng.randrange(2500000, 12000000, 5000),
                            rng.randrange(400000, 1500000, 7)])
        basic = int(gross * rng.uniform(0.35, 0.5))
        has_rent = rng.random() < 0.6
        hra_r = int(basic * rng.uniform(0.3, 0.5)) if has_rent else 0
        add(["profile", "random"],
            gross_salary=gross,
            age=rng.choice([25, 32, 41, 58, 61, 67, 82]),
            basic_da=basic,
            hra_received=hra_r,
            rent_paid=rng.randrange(60000, 900000, 500) if has_rent else 0,
            metro=rng.random() < 0.5,
            sec80c=rng.choice([0, 50000, 100000, 150000, 150000, 180000, rng.randrange(0, 200000)]),
            sec80ccd1b=rng.choice([0, 0, 25000, 50000, 60000]),
            sec80d_self=rng.choice([0, 12000, 25000, 30000]),
            sec80d_parents=rng.choice([0, 0, 20000, 45000, 55000]),
            parents_senior=rng.random() < 0.5,
            home_loan_interest=rng.choice([0, 0, 150000, 200000, 200000, 260000]))
    return cases


def check_against_engine(cases: list[dict]) -> list[str]:
    problems = []
    for c in cases:
        res = calculate(TaxInput.from_dict(c["input"]), c["fy"])
        for regime in ("old", "new"):
            got = getattr(res, regime)
            exp = c["expected"][regime]
            for key in ("total_income", "total_tax", "tax_payable"):
                if getattr(got, key) != exp[key]:
                    problems.append(f"{c['id']} {regime}.{key}: engine {getattr(got, key)} vs oracle {exp[key]}")
    return problems


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    for fy in ("2024-25", "2025-26"):
        cases = build(fy)
        ids = [c["id"] for c in cases]
        assert len(ids) == len(set(ids))
        if fy == "2024-25":  # the FY 2025-26 engine is added in Task 5
            problems = check_against_engine(cases)
            if problems:
                raise SystemExit("engine/oracle disagreement:\n" + "\n".join(problems[:30]))
        path = OUT_DIR / f"cases_fy{fy.replace('-', '_')}.json"
        path.write_text(json.dumps(cases, indent=1), encoding="utf-8")
        print(f"wrote {len(cases)} cases -> {path.relative_to(OUT_DIR.parent.parent)}")


if __name__ == "__main__":
    main()
