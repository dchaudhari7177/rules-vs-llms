"""Shared input/output types for every Project A implementation.

All three calculators (hand-coded rules, LLM at query time, LLM-compiled rules)
take a ``TaxInput`` and return a ``TaxResult``. Keeping one contract means the
same test suite and the same evaluator measure all of them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

# Fields that are rupee amounts (annual, non-negative integers).
AMOUNT_FIELDS = (
    "gross_salary",
    "basic_da",
    "hra_received",
    "rent_paid",
    "sec80c",
    "sec80ccd1b",
    "sec80d_self",
    "sec80d_parents",
    "home_loan_interest",
)


@dataclass(frozen=True)
class TaxInput:
    """Everything the calculator needs. All amounts are annual rupees.

    gross_salary       taxable salary before any exemption, *including* HRA received
    basic_da           basic pay + dearness allowance (the 'salary' in Rule 2A, for HRA)
    hra_received       house-rent allowance actually received
    rent_paid          rent actually paid in the year
    metro              lives in Delhi, Mumbai, Kolkata or Chennai (Rule 2A: 50% vs 40%)
    sec80c             investments/payments qualifying under 80C (before the cap)
    sec80ccd1b         own NPS contribution claimed under 80CCD(1B) (before the cap)
    sec80d_self        health-insurance premium for self/spouse/children
    sec80d_parents     health-insurance premium for parents
    parents_senior     at least one insured parent is 60+
    home_loan_interest interest on a loan for a self-occupied house (Sec 24(b))
    age                taxpayer's age on the last day of the FY
    """

    gross_salary: int
    age: int = 30
    basic_da: int = 0
    hra_received: int = 0
    rent_paid: int = 0
    metro: bool = False
    sec80c: int = 0
    sec80ccd1b: int = 0
    sec80d_self: int = 0
    sec80d_parents: int = 0
    parents_senior: bool = False
    home_loan_interest: int = 0

    def __post_init__(self) -> None:
        for name in AMOUNT_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if not isinstance(self.age, int) or not 18 <= self.age <= 120:
            raise ValueError(f"age must be an integer between 18 and 120, got {self.age!r}")
        if self.hra_received > self.gross_salary:
            raise ValueError("hra_received cannot exceed gross_salary")
        if self.basic_da > self.gross_salary:
            raise ValueError("basic_da cannot exceed gross_salary")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaxInput":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown input fields: {sorted(unknown)}")
        return cls(**data)


@dataclass
class TraceLine:
    """One step of the computation, tied to the clause that authorises it.

    ``kind`` says which ledger the amount belongs to: "income" lines must sum to
    total income, "tax" lines must sum to the exact tax before rounding. The
    traceability check in the evaluator relies on that reconciliation.
    """

    clause: str
    description: str
    amount: float
    kind: str = "tax"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RegimeResult:
    regime: str  # "old" | "new"
    gross_salary: int
    hra_exemption: int
    standard_deduction: int
    income_from_salary: int
    house_property_loss: int
    gross_total_income: int
    deductions: dict[str, int]
    total_income: int  # after Sec 288A rounding
    tax_on_income: float
    rebate_87a: float
    surcharge: float
    cess: float
    total_tax: int  # whole rupees, paise dropped (official calculator convention), before Sec 288B
    tax_payable: int  # after Sec 288B rounding to the nearest ten
    trace: list[TraceLine] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["trace"] = [t.to_dict() for t in self.trace]
        return out


@dataclass
class TaxResult:
    fy: str
    old: RegimeResult
    new: RegimeResult
    recommended: str  # "old" | "new" | "either"
    savings: int
    explanation: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fy": self.fy,
            "old": self.old.to_dict(),
            "new": self.new.to_dict(),
            "recommended": self.recommended,
            "savings": self.savings,
            "explanation": self.explanation,
            "meta": self.meta,
        }


def recommend(old_tax: int, new_tax: int) -> tuple[str, int]:
    """Pick the regime with the lower final tax. Ties go to 'either'."""
    if old_tax < new_tax:
        return "old", new_tax - old_tax
    if new_tax < old_tax:
        return "new", old_tax - new_tax
    return "either", 0
