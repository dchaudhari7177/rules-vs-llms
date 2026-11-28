"""Independent reference calculator used ONLY to generate expected values.

It is deliberately written differently from ``impl_rules/engine.py``:
no config file, no Decimal, every constant inlined, slab arithmetic in integer
paise (floats only for surcharge/cess fractions, rounded with a noise guard). If the engine and the oracle agree on every case, a shared bug would
need the same mistake made twice in two styles; the 30+ official-calculator
checks in ``tests_data/official_checks.json`` guard against that too.
"""

from __future__ import annotations

from project_a.models import TaxInput

P = 100  # paise per rupee


def _round_to(paise: int, rupees: int) -> int:
    """Round a paise amount to the nearest multiple of `rupees`, halves up. Returns rupees."""
    unit = rupees * P
    q, r = divmod(paise, unit)
    if 2 * r >= unit:
        q += 1
    return q * rupees


def _progressive(income: int, bands: list[tuple[int, int]]) -> int:
    """bands: [(upper_limit_rupees or 0 for 'no limit', rate_percent)]. Returns paise."""
    tax = 0
    prev = 0
    for upper, pct in bands:
        if upper and income > upper:
            tax += (upper - prev) * pct * P // 100
            prev = upper
        else:
            tax += (income - prev) * pct * P // 100 if income > prev else 0
            break
    return tax


OLD_BELOW_60 = [(250000, 0), (500000, 5), (1000000, 20), (0, 30)]
OLD_60_79 = [(300000, 0), (500000, 5), (1000000, 20), (0, 30)]
OLD_80_PLUS = [(500000, 0), (1000000, 20), (0, 30)]
NEW_2024 = [(300000, 0), (700000, 5), (1000000, 10), (1200000, 15), (1500000, 20), (0, 30)]
NEW_2025 = [(400000, 0), (800000, 5), (1200000, 10), (1600000, 15), (2000000, 20), (2400000, 25), (0, 30)]

SURCHARGE_OLD = [(50000000, 37), (20000000, 25), (10000000, 15), (5000000, 10)]
SURCHARGE_NEW = [(20000000, 25), (10000000, 15), (5000000, 10)]


def _surcharge_paise(ti: int, tax_p: int, bands_fn, sur: list[tuple[int, int]]) -> int:
    for idx, (thr, pct) in enumerate(sur):
        if ti > thr:
            lower_pct = sur[idx + 1][1] if idx + 1 < len(sur) else 0
            s = tax_p * pct // 100 if (tax_p * pct) % 100 == 0 else tax_p * pct / 100
            at_thr = bands_fn(thr)
            cap = at_thr + at_thr * lower_pct / 100 + (ti - thr) * P
            if tax_p + s > cap:
                s = cap - tax_p
            return s
    return 0


def oracle_tax(inp: TaxInput, fy: str = "2024-25") -> dict:
    """Return {'old': {...}, 'new': {...}} with total_income, total_tax, tax_payable."""
    if fy not in ("2024-25", "2025-26"):
        raise ValueError(fy)
    out = {}
    for regime in ("old", "new"):
        salary = inp.gross_salary
        if regime == "old":
            hra = 0
            if inp.hra_received and inp.rent_paid:
                pct = 50 if inp.metro else 40
                hra = min(inp.hra_received * P, inp.rent_paid * P - inp.basic_da * 10, inp.basic_da * pct)
                hra = max(0, _round_to(hra, 1)) if hra > 0 else 0
            salary -= hra
            salary -= min(50000, salary)
            salary -= min(inp.home_loan_interest, 200000, salary)
            senior = inp.age >= 60
            cap_self = 50000 if senior else 25000
            cap_par = 50000 if inp.parents_senior else 25000
            ded = min(inp.sec80c, 150000) + min(inp.sec80ccd1b, 50000) \
                + min(inp.sec80d_self, cap_self) + min(inp.sec80d_parents, cap_par)
            ti_raw = max(0, salary - ded)
            bands = OLD_80_PLUS if inp.age >= 80 else OLD_60_79 if senior else OLD_BELOW_60
            sur = SURCHARGE_OLD
            reb_limit, reb_max, mr = 500000, 12500, False
        else:
            salary -= min(75000, salary)
            ti_raw = salary
            bands = NEW_2024 if fy == "2024-25" else NEW_2025
            sur = SURCHARGE_NEW
            reb_limit, reb_max, mr = (700000, 25000, True) if fy == "2024-25" else (1200000, 60000, True)

        ti = _round_to(ti_raw * P, 10)
        tax = _progressive(ti, bands)
        if ti <= reb_limit:
            tax -= min(tax, reb_max * P)
        elif mr and tax > (ti - reb_limit) * P:
            tax = (ti - reb_limit) * P
        tax = tax // P * P  # whole rupees, paise dropped (e-Filing calculator convention)
        s = int(_surcharge_paise(ti, tax, lambda x, b=bands: _progressive(x, b), sur)) // P * P
        cess = (tax + s) * 4 // 100 // P * P
        total = tax + s + cess
        out[regime] = {
            "total_income": ti,
            "total_tax": int(round(total / P, 6)),  # drop paise, like the official calculator
            "tax_payable": _round_half_up_float(total / P / 10) * 10,
        }
    return out


def _round_half_up_float(x: float) -> int:
    # paise arithmetic leaves at most 4 decimal places; guard float noise first.
    x = round(x, 6)
    whole = int(x)
    return whole + (1 if x - whole >= 0.5 else 0)
