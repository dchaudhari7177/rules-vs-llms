import json
from pathlib import Path

import pytest

from project_a.impl_rules.engine import UnsupportedFinancialYear, calculate, reconcile_trace
from project_a.models import TaxInput

DATA = Path(__file__).resolve().parent.parent / "tests_data"
CASES = json.loads((DATA / "cases_fy2024_25.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_rupee_exact_against_oracle(case):
    res = calculate(TaxInput.from_dict(case["input"]), case["fy"])
    for regime in ("old", "new"):
        got, exp = getattr(res, regime), case["expected"][regime]
        assert (got.total_income, got.total_tax, got.tax_payable) == (
            exp["total_income"], exp["total_tax"], exp["tax_payable"]), regime
    assert res.recommended == case["expected"]["recommended"]


@pytest.mark.parametrize("case", CASES[::7], ids=[c["id"] for c in CASES[::7]])
def test_every_rupee_traces_to_a_clause(case):
    res = calculate(TaxInput.from_dict(case["input"]), case["fy"])
    for regime in (res.old, res.new):
        ok, why = reconcile_trace(regime)
        assert ok, why


def test_unknown_year_is_an_error_not_a_silent_fallback():
    with pytest.raises(UnsupportedFinancialYear):
        calculate(TaxInput(gross_salary=1_000_000), "2030-31")


def test_hand_worked_examples():
    # 12,75,000 gross, nothing else: new regime TI 12,00,000.
    # 3-7L 5% = 20,000; 7-10L 10% = 30,000; 10-12L 15% = 30,000 -> 80,000 + 4% cess = 83,200
    assert calculate(TaxInput(gross_salary=1_275_000)).new.tax_payable == 83_200
    # 7,80,000 gross -> TI 7,05,000; slab tax 20,500; 87A marginal relief caps it at 5,000; +cess = 5,200
    assert calculate(TaxInput(gross_salary=780_000)).new.tax_payable == 5_200
    # Old regime, 5,50,000 gross -> TI 5,00,000 -> tax 12,500 fully rebated u/s 87A
    assert calculate(TaxInput(gross_salary=550_000)).old.tax_payable == 0
    # Old regime 52L gross -> TI 51.5L: surcharge marginal relief caps tax+surcharge at
    # tax(50L) 13,12,500 + 1,50,000 = 14,62,500; +4% cess = 15,21,000
    assert calculate(TaxInput(gross_salary=5_200_000)).old.tax_payable == 1_521_000


def test_input_validation():
    with pytest.raises(ValueError):
        TaxInput(gross_salary=-1)
    with pytest.raises(ValueError):
        TaxInput(gross_salary=100, hra_received=200)


def test_matches_official_calculator():
    from project_a.official_checks import compare, engine_calc, oracle_calc

    assert compare(oracle_calc)["summary"]["MISMATCH"] == 0
    engine = compare(engine_calc, fys=("2024-25",))["summary"]
    assert engine["MISMATCH"] == 0 and engine["match"] >= 30
