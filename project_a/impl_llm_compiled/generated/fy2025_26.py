# FY 2025-26: the reviewed FY 2024-25 module patched by hand from the rule-text diff (new-regime slabs and
# the 87A rebate). The raw re-compilation of rule_text/fy2025_26.md is fy2025_26_raw.py; see ../REVIEW.md.
# Every change from the raw output is listed in ../REVIEW.md. The step order and variable names of the
# raw module were kept; the numbers, the regime handling and the slab/surcharge/relief logic were not.
# Runs with no LLM: standard library only, exact Decimal arithmetic.
from decimal import Decimal as D

LAW = {
    "std_deduction": {"old": 50000, "new": 75000},                      # S16-ia
    "hra_pct": {"metro": D("0.50"), "other": D("0.40")},                 # S10-13A
    "hra_rent_excess": D("0.10"),                                        # S10-13A
    "home_loan_cap": 200000,                                             # S24b
    "cap_80c": 150000,                                                   # S80C
    "cap_80ccd1b": 50000,                                                # S80CCD1B
    "cap_80d": {"normal": 25000, "senior": 50000},                       # S80D-self / S80D-parents
    "slabs_old": {                                                       # RATES-OLD
        "below_60": [(250000, D("0")), (500000, D("0.05")), (1000000, D("0.20")), (None, D("0.30"))],
        "60_to_79": [(300000, D("0")), (500000, D("0.05")), (1000000, D("0.20")), (None, D("0.30"))],
        "80_plus": [(500000, D("0")), (1000000, D("0.20")), (None, D("0.30"))],
    },
    "slabs_new": [(400000, D("0")), (800000, D("0.05")), (1200000, D("0.10")), (1600000, D("0.15")),
                  (2000000, D("0.20")), (2400000, D("0.25")), (None, D("0.30"))],  # RATES-NEW (Finance Act 2025)
    "rebate": {"old": (500000, 12500, False), "new": (1200000, 60000, True)},  # S87A-old / S87A-new (Finance Act 2025)
    "surcharge": {"old": [(5000000, D("0.10")), (10000000, D("0.15")), (20000000, D("0.25")), (50000000, D("0.37"))],
                  "new": [(5000000, D("0.10")), (10000000, D("0.15")), (20000000, D("0.25"))]},  # SURCHARGE
    "cess": D("0.04"),                                                   # CESS
}


def _slab_tax(income, slabs):
    tax, lower = D(0), 0
    for upper, rate in slabs:
        top = income if upper is None else min(income, upper)
        if top > lower:
            tax += D(top - lower) * rate
        if upper is None or income <= upper:
            break
        lower = upper
    return tax


def _round10(x):
    q, r = divmod(int(x), 10)
    return (q + (1 if r >= 5 else 0)) * 10


def _regime(inp, regime):
    trace = []
    gross_salary = inp["gross_salary"]
    trace.append({"clause": "S17", "description": "Gross salary", "kind": "income", "amount": gross_salary})

    hra_exemption = 0
    if regime == "old" and inp["hra_received"] > 0 and inp["rent_paid"] > 0:
        pct = LAW["hra_pct"]["metro" if inp["metro"] else "other"]
        salary = D(inp["basic_da"])
        least = min(D(inp["hra_received"]), D(inp["rent_paid"]) - LAW["hra_rent_excess"] * salary, pct * salary)
        hra_exemption = max(0, int(least + D("0.5")))
        if hra_exemption:
            trace.append({"clause": "S10-13A", "description": "HRA exemption", "kind": "income", "amount": -hra_exemption})

    standard_deduction = min(LAW["std_deduction"][regime], gross_salary - hra_exemption)
    if standard_deduction:
        trace.append({"clause": "S16-ia", "description": "Standard deduction", "kind": "income", "amount": -standard_deduction})
    income_from_salary = gross_salary - hra_exemption - standard_deduction

    house_property_loss = min(inp["home_loan_interest"], LAW["home_loan_cap"], income_from_salary) if regime == "old" else 0
    if house_property_loss:
        trace.append({"clause": "S24b", "description": "Self-occupied home-loan interest", "kind": "income", "amount": -house_property_loss})
    gross_total_income = income_from_salary - house_property_loss

    chapter_vi_a = 0
    if regime == "old":
        cap_self = LAW["cap_80d"]["senior" if inp["age"] >= 60 else "normal"]
        cap_par = LAW["cap_80d"]["senior" if inp["parents_senior"] else "normal"]
        room = gross_total_income
        for clause, claimed, cap in (("S80C", inp["sec80c"], LAW["cap_80c"]), ("S80CCD1B", inp["sec80ccd1b"], LAW["cap_80ccd1b"]),
                                     ("S80D-self", inp["sec80d_self"], cap_self), ("S80D-parents", inp["sec80d_parents"], cap_par)):
            allowed = min(claimed, cap, room)
            if allowed:
                trace.append({"clause": clause, "description": f"Deduction {clause}", "kind": "income", "amount": -allowed})
                room -= allowed
                chapter_vi_a += allowed

    raw_total = gross_total_income - chapter_vi_a
    total_income = _round10(raw_total)
    if total_income != raw_total:
        trace.append({"clause": "S288A", "description": "Round total income", "kind": "income", "amount": total_income - raw_total})

    if regime == "old":
        band = "80_plus" if inp["age"] >= 80 else "60_to_79" if inp["age"] >= 60 else "below_60"
        slabs = LAW["slabs_old"][band]
    else:
        slabs = LAW["slabs_new"]
    tax = _slab_tax(total_income, slabs)
    trace.append({"clause": "RATES-OLD" if regime == "old" else "RATES-NEW", "description": "Tax at slab rates", "kind": "tax", "amount": float(tax)})

    limit, cap, relief = LAW["rebate"][regime]
    rebate = D(0)
    if total_income <= limit:
        rebate = min(tax, D(cap))
    elif relief and tax > total_income - limit:
        rebate = tax - (total_income - limit)
    if rebate:
        trace.append({"clause": "S87A-old" if regime == "old" else "S87A-new", "description": "Rebate u/s 87A", "kind": "tax", "amount": -float(rebate)})
    after = tax - rebate
    whole = D(int(after))
    if whole != after:
        trace.append({"clause": "WHOLE-RUPEE", "description": "Drop paise", "kind": "tax", "amount": float(whole - after)})

    surcharge = D(0)
    bands = LAW["surcharge"][regime]
    for i, (thr, rate) in enumerate(bands):
        if total_income > thr:
            prev = bands[i - 1][1] if i else D(0)
            at_thr = _slab_tax(thr, slabs)
            surcharge = min(whole * rate, at_thr * (1 + prev) + (total_income - thr) - whole)
    surcharge = D(int(surcharge))
    if surcharge:
        trace.append({"clause": "SURCHARGE", "description": "Surcharge after marginal relief", "kind": "tax", "amount": float(surcharge)})
    cess = D(int((whole + surcharge) * LAW["cess"]))
    if cess:
        trace.append({"clause": "CESS", "description": "Health and education cess", "kind": "tax", "amount": float(cess)})
    total_tax = int(whole + surcharge + cess)
    return {"total_income": total_income, "total_tax": total_tax, "tax_payable": _round10(total_tax), "trace": trace}


def compute(inp: dict) -> dict:
    return {"old": _regime(inp, "old"), "new": _regime(inp, "new")}
