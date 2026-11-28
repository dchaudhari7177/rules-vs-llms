"""Implementation (a): hand-coded rules.

The *logic* (how a salary becomes tax) lives here; the *numbers* (slabs, caps,
rates, thresholds) and the clause each number comes from live in
``project_a/law/fy*.json``. A Budget that only moves numbers is a config change;
a Budget that adds a new kind of rule is a code change plus a config change.

Every amount added or subtracted is written to a trace line that names its
clause, and ``reconcile_trace`` proves those lines add up to the answer.
"""

from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path

from project_a.models import RegimeResult, TaxInput, TaxResult, TraceLine, recommend

LAW_DIR = Path(__file__).resolve().parent.parent / "law"
D = Decimal


class UnsupportedFinancialYear(LookupError):
    """Raised instead of silently applying another year's law."""


@lru_cache(maxsize=None)
def load_law(fy: str) -> dict:
    path = LAW_DIR / f"fy{fy.replace('-', '_')}.json"
    if not path.exists():
        available = sorted(p.stem for p in LAW_DIR.glob("fy*.json"))
        raise UnsupportedFinancialYear(f"No law config for FY {fy}; available: {available}")
    law = json.loads(path.read_text(encoding="utf-8"))
    if law["fy"] != fy:
        raise UnsupportedFinancialYear(f"{path.name} declares FY {law['fy']}, not {fy}")
    return law


def round_half_up(value: Decimal, nearest: int = 1) -> int:
    """Round to the nearest multiple of ``nearest``; halves go up (Sec 288A/288B)."""
    step = D(nearest)
    return int((D(value) / step).quantize(D(1), rounding=ROUND_HALF_UP) * step)


def _fmt(x: Decimal | int) -> str:
    return f"{D(x):,.2f}".rstrip("0").rstrip(".")


def slab_tax(income: int, slabs: list) -> tuple[Decimal, list[tuple[int, int | None, Decimal, Decimal]]]:
    """Progressive tax on ``income``. Returns (tax, [(lower, upper, rate, tax_in_band)])."""
    tax = D(0)
    parts = []
    lower = 0
    for upper, rate in slabs:
        rate = D(rate)
        top = income if upper is None else min(income, upper)
        if top > lower:
            band_tax = D(top - lower) * rate
            tax += band_tax
            parts.append((lower, upper, rate, band_tax))
        if upper is None or income <= upper:
            break
        lower = upper
    return tax, parts


def _slabs_for(law: dict, regime: str, age: int) -> list:
    table = law["slabs"][regime]
    if regime == "new":
        return table["all_ages"]
    if age >= law["super_senior_age"]:
        return table["80_plus"]
    if age >= law["senior_age"]:
        return table["60_to_79"]
    return table["below_60"]


def _rebate(law: dict, regime: str, total_income: int, tax: Decimal) -> tuple[Decimal, str]:
    rule = law["rebate_87a"][regime]
    limit = rule["income_limit"]
    if total_income <= limit:
        return min(tax, D(rule["max_rebate"])), f"total income {total_income:,} <= {limit:,}"
    if rule["marginal_relief"]:
        excess = D(total_income - limit)
        if tax > excess:
            return tax - excess, f"marginal relief: tax limited to income above {limit:,} ({_fmt(excess)})"
    return D(0), ""


def _surcharge(law: dict, regime: str, slabs: list, total_income: int, tax: Decimal) -> tuple[Decimal, Decimal, str]:
    """Surcharge after marginal relief. Returns (surcharge, relief, note)."""
    bands = law["surcharge"][regime]
    threshold, rate, prev_rate = None, D(0), D(0)
    for i, (t, r) in enumerate(bands):
        if total_income > t:
            threshold, rate = t, D(r)
            prev_rate = D(bands[i - 1][1]) if i > 0 else D(0)
    if threshold is None:
        return D(0), D(0), ""
    gross = tax * rate
    tax_at_threshold, _ = slab_tax(threshold, slabs)
    cap = tax_at_threshold * (1 + prev_rate) + D(total_income - threshold)
    if tax + gross > cap:
        relief = tax + gross - cap
        return gross - relief, relief, (
            f"{rate:.0%} of {_fmt(tax)} = {_fmt(gross)}, less marginal relief {_fmt(relief)} "
            f"(tax+surcharge may not exceed tax at {threshold:,} plus income above it)"
        )
    return gross, D(0), f"{rate:.0%} of {_fmt(tax)} (income above {threshold:,})"


def compute_regime(inp: TaxInput, law: dict, regime: str) -> RegimeResult:
    trace: list[TraceLine] = []

    def add(clause: str, desc: str, amount, kind: str) -> None:
        trace.append(TraceLine(clause, desc, float(amount), kind))

    add("Sec 15 / Sec 17(1)", "Gross salary", inp.gross_salary, "income")

    # HRA exemption: least of three limbs (Rule 2A). Old regime only.
    hra_exempt = 0
    hra = law["hra"]
    if regime in hra["allowed_in"] and inp.hra_received > 0 and inp.rent_paid > 0:
        pct = D(hra["metro_pct"] if inp.metro else hra["non_metro_pct"])
        limbs = {
            "actual HRA received": D(inp.hra_received),
            "rent paid minus 10% of salary": D(inp.rent_paid) - D(hra["rent_excess_over_pct_of_salary"]) * inp.basic_da,
            f"{pct:.0%} of salary ({'metro' if inp.metro else 'non-metro'})": pct * inp.basic_da,
        }
        binding = min(limbs, key=lambda k: limbs[k])
        hra_exempt = max(0, round_half_up(limbs[binding]))
        if hra_exempt:
            add(hra["clause"], f"HRA exemption = least of {', '.join(f'{k} {_fmt(v)}' for k, v in limbs.items())}; "
                f"binding: {binding}", -hra_exempt, "income")

    sd_rule = law["standard_deduction"][regime]
    std = min(sd_rule["amount"], inp.gross_salary - hra_exempt)
    if std:
        add(sd_rule["clause"], f"Standard deduction (lower of {sd_rule['amount']:,} and salary)", -std, "income")
    salary_income = inp.gross_salary - hra_exempt - std

    hp = law["house_property"]
    hp_loss = 0
    if regime in hp["allowed_in"] and inp.home_loan_interest:
        hp_loss = min(inp.home_loan_interest, hp["self_occupied_interest_cap"], salary_income)
        add(hp["clause"], f"Interest on self-occupied house loan, capped at {hp['self_occupied_interest_cap']:,}"
            + (" and at salary income" if hp_loss == salary_income else ""), -hp_loss, "income")
    gti = salary_income - hp_loss

    # Chapter VI-A deductions, each capped, total capped at GTI (Sec 80A(2)).
    ded_rules = law["deductions"]
    senior_self = inp.age >= law["senior_age"]
    claims = {
        "80C": (inp.sec80c, ded_rules["80C"]["cap"]),
        "80CCD(1B)": (inp.sec80ccd1b, ded_rules["80CCD(1B)"]["cap"]),
        "80D_self": (inp.sec80d_self, ded_rules["80D_self"]["cap_if_senior" if senior_self else "cap"]),
        "80D_parents": (inp.sec80d_parents, ded_rules["80D_parents"]["cap_if_senior" if inp.parents_senior else "cap"]),
    }
    deductions: dict[str, int] = {}
    room = gti
    for name, (claimed, cap) in claims.items():
        if regime not in ded_rules[name]["allowed_in"] or not claimed:
            continue
        allowed = min(claimed, cap, room)
        if allowed:
            deductions[name] = allowed
            room -= allowed
            note = f"claimed {claimed:,}, cap {cap:,}" + (", limited to remaining GTI (Sec 80A(2))" if allowed < min(claimed, cap) else "")
            add(ded_rules[name]["clause"], f"Deduction {name} ({note})", -allowed, "income")

    pre_round = gti - sum(deductions.values())
    rnd = law["rounding"]["total_income"]
    total_income = round_half_up(D(pre_round), rnd["nearest"])
    if total_income != pre_round:
        add(rnd["clause"], f"Round total income {pre_round:,} to nearest {rnd['nearest']}", total_income - pre_round, "income")

    slabs = _slabs_for(law, regime, inp.age)
    tax, parts = slab_tax(total_income, slabs)
    slab_clause = law["slabs"][regime]["clause"]
    for lower, upper, rate, band_tax in parts:
        if band_tax:
            band = f"{lower + 1:,} - {upper:,}" if upper else f"above {lower:,}"
            add(slab_clause, f"Slab {band} @ {rate:.0%}", band_tax, "tax")

    rebate, why = _rebate(law, regime, total_income, tax)
    if rebate:
        add(law["rebate_87a"][regime]["clause"], f"Rebate u/s 87A ({why})", -rebate, "tax")
    # Each component is carried in whole rupees, paise dropped, which is what the
    # official e-Filing calculator does (verified against it, see official_checks.py).
    whole = law["rounding"]["components"]
    exact_after_rebate = tax - rebate
    after_rebate = D(int(exact_after_rebate))
    if after_rebate != exact_after_rebate:
        add(whole["clause"], f"Drop paise from tax after rebate ({_fmt(exact_after_rebate)})",
            after_rebate - exact_after_rebate, "tax")

    surcharge, relief, note = _surcharge(law, regime, slabs, total_income, after_rebate)
    surcharge = D(int(surcharge))
    if surcharge:
        add(law["surcharge"]["clause"], f"Surcharge: {note} (whole rupees)", surcharge, "tax")

    cess_rate = D(law["cess"]["rate"])
    cess = D(int((after_rebate + surcharge) * cess_rate))
    if cess:
        add(law["cess"]["clause"], f"Health & education cess @ {cess_rate:.0%} of {_fmt(after_rebate + surcharge)} "
            "(whole rupees)", cess, "tax")

    total = after_rebate + surcharge + cess
    payable = round_half_up(total, law["rounding"]["tax"]["nearest"])
    if payable != total:
        add(law["rounding"]["tax"]["clause"], f"Round tax {_fmt(total)} to nearest {law['rounding']['tax']['nearest']}",
            D(payable) - total, "rounding")

    return RegimeResult(
        regime=regime,
        gross_salary=inp.gross_salary,
        hra_exemption=hra_exempt,
        standard_deduction=std,
        income_from_salary=salary_income,
        house_property_loss=hp_loss,
        gross_total_income=gti,
        deductions=deductions,
        total_income=total_income,
        tax_on_income=float(tax),
        rebate_87a=float(rebate),
        surcharge=float(surcharge),
        cess=float(cess),
        total_tax=int(total),
        tax_payable=payable,
        trace=trace,
    )


def explain(old: RegimeResult, new: RegimeResult, recommended: str, savings: int) -> str:
    """Deterministic plain-English reason built only from computed numbers."""
    if recommended == "either":
        return f"Both regimes give the same tax of Rs {old.tax_payable:,}."
    win, lose = (old, new) if recommended == "old" else (new, old)
    reasons = []
    if recommended == "old":
        claimed = old.hra_exemption + old.house_property_loss + sum(old.deductions.values())
        reasons.append(
            f"your exemptions and deductions under the old regime ({claimed:,}, plus a 50,000 standard deduction) "
            f"cut taxable income to {old.total_income:,}, versus {new.total_income:,} under the new regime"
        )
    else:
        reasons.append(
            f"the new regime's lower slab rates and 75,000 standard deduction outweigh the "
            f"{old.hra_exemption + old.house_property_loss + sum(old.deductions.values()):,} of old-regime "
            f"exemptions and deductions you would give up"
        )
        if new.rebate_87a:
            reasons.append(f"a Section 87A rebate of {new.rebate_87a:,.0f} applies")
    return (
        f"Choose the {recommended} regime: tax Rs {win.tax_payable:,} vs Rs {lose.tax_payable:,}, "
        f"saving Rs {savings:,}, because " + " and ".join(reasons) + "."
    )


def calculate(inp: TaxInput, fy: str = "2024-25") -> TaxResult:
    law = load_law(fy)
    old = compute_regime(inp, law, "old")
    new = compute_regime(inp, law, "new")
    rec, savings = recommend(old.tax_payable, new.tax_payable)
    return TaxResult(fy=fy, old=old, new=new, recommended=rec, savings=savings,
                     explanation=explain(old, new, rec, savings), meta={"implementation": "rules"})


def reconcile_trace(result: RegimeResult, tolerance: float = 0.005) -> tuple[bool, str]:
    """Check that every rupee in the answer is accounted for by a cited trace line."""
    if any(not t.clause.strip() for t in result.trace):
        return False, "a trace line has no clause"
    income = sum(t.amount for t in result.trace if t.kind == "income")
    if abs(income - result.total_income) > tolerance:
        return False, f"income lines sum to {income}, total income is {result.total_income}"
    tax = sum(t.amount for t in result.trace if t.kind == "tax")
    if abs(tax - result.total_tax) > tolerance:
        return False, f"tax lines sum to {tax}, total tax is {result.total_tax}"
    rounded = sum(t.amount for t in result.trace if t.kind in ("tax", "rounding"))
    if abs(rounded - result.tax_payable) > tolerance:
        return False, f"tax + rounding lines sum to {rounded}, payable is {result.tax_payable}"
    return True, "ok"
