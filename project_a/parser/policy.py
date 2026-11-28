"""When to compute and when to ask: a deterministic policy on top of any extractor.

An extractor (regex or LLM) turns text into an ``Extraction``. This module
decides what to do with it. The rule is: *ask only when the answer depends on
what we don't know.* For every unknown we enumerate the plausible values, run
the rules engine on each combination, and ask only if the recommended regime
or the tax under it changes. Unknowns that cannot change the answer become
stated assumptions instead of questions.

Hard stops that always ask: missing/ambiguous salary, CTC or take-home figures
(they cannot be converted to gross salary exactly), contradictions. Income
outside salary is refused as out of scope.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

from project_a.impl_rules.engine import calculate, load_law
from project_a.models import TaxInput

AMOUNT_UNKNOWN_RANGE = {  # (low, high) used when a deduction is mentioned without an amount
    "sec80c": (0, 150000),
    "sec80ccd1b": (0, 50000),
    "sec80d_self": (0, 50000),
    "sec80d_parents": (0, 50000),
    "home_loan_interest": (0, 200000),
}
HRA_FIELDS = ("rent_paid", "hra_received", "basic_da")

QUESTIONS = {
    "gross_salary": "What is your total annual gross salary (before tax and before your own PF deduction, not CTC or take-home)?",
    "age": "How old will you be on 31 March of the financial year?",
    "metro": "Which city do you live in? (Delhi, Mumbai, Kolkata and Chennai get a higher HRA exemption.)",
    "parents_senior": "Is at least one of the parents covered by the health policy aged 60 or above?",
    "rent_paid": "How much rent do you pay in a year?",
    "hra_received": "How much HRA does your employer pay you in a year?",
    "basic_da": "What is your annual basic salary plus dearness allowance?",
    "sec80c": "How much did you invest or pay under Section 80C this year (PPF, ELSS, LIC, EPF, tuition fees, home-loan principal), up to 1.5 lakh?",
    "sec80ccd1b": "How much did you put into NPS on your own (Section 80CCD(1B)), up to 50,000?",
    "sec80d_self": "How much health-insurance premium did you pay for yourself, spouse and children?",
    "sec80d_parents": "How much health-insurance premium did you pay for your parents?",
    "home_loan_interest": "How much interest did you pay this year on the home loan for the house you live in?",
}


@dataclass
class Extraction:
    fields: dict[str, Any] = field(default_factory=dict)
    unquantified: list[str] = field(default_factory=list)
    salary_basis: str = "gross"  # gross | ctc | take_home | ambiguous
    contradiction: bool = False
    contradiction_note: str = ""
    out_of_scope: bool = False
    age_band: str | None = None  # None | "senior" | "super_senior"

    @classmethod
    def from_gold(cls, gold: dict) -> "Extraction":
        return cls(fields=dict(gold["fields"]), unquantified=list(gold["unquantified"]),
                   salary_basis=gold["salary_basis"], contradiction=gold["contradiction"],
                   out_of_scope=gold["out_of_scope"], age_band=gold.get("age_band"))


@dataclass
class Decision:
    action: str  # compute | clarify | out_of_scope
    ask_about: list[str] = field(default_factory=list)
    question: str = ""
    tax_input: TaxInput | None = None
    assumptions: list[str] = field(default_factory=list)
    scenarios_evaluated: int = 0


def _age_candidates(ex: Extraction) -> list[int]:
    if ex.fields.get("age") is not None:
        return [ex.fields["age"]]
    return {"senior": [65, 85], "super_senior": [85]}.get(ex.age_band or "", [30, 65, 85])


def _hra_scenarios(ex: Extraction, metro: bool) -> list[dict]:
    """HRA inputs to try. Known values are kept; unknown ones span 'no exemption' to 'largest plausible'."""
    f = ex.fields
    known = {k: f[k] for k in HRA_FIELDS if f.get(k) is not None}
    mentioned = [k for k in HRA_FIELDS if k in ex.unquantified]
    if len(known) == 3:
        return [known]
    if not mentioned and not known.get("rent_paid"):
        return [{}]  # nothing about rent at all: no HRA exemption
    if known.get("hra_received") == 0:
        return [known]  # user said they get no HRA
    gross = f["gross_salary"]
    pct = 0.5 if metro else 0.4
    basic = known.get("basic_da", int(gross * 0.5))  # assumption: basic + DA at most half of gross
    hra = known.get("hra_received", int(basic * pct))
    rent = known.get("rent_paid", hra + basic // 10)
    return [{"rent_paid": known.get("rent_paid", 0), "hra_received": 0, "basic_da": basic},
            {"rent_paid": rent, "hra_received": min(hra, gross), "basic_da": min(basic, gross)}]


def decide(ex: Extraction, fy: str = "2024-25") -> Decision:
    load_law(fy)  # fail loudly on an unsupported year
    if ex.out_of_scope:
        return Decision("out_of_scope", question=(
            "I can only compute tax on salary income. Capital gains, business/freelance and rental income are "
            "outside this calculator. Shall I compute the tax on your salary alone?"))
    if ex.contradiction:
        return Decision("clarify", ask_about=["contradiction"], question=(
            "Your message seems to contain conflicting details" + (f" ({ex.contradiction_note})" if ex.contradiction_note else "")
            + ". Could you confirm the correct figure?"))
    if ex.fields.get("gross_salary") is None or ex.salary_basis != "gross":
        why = {"ctc": " You gave a CTC figure, which includes employer costs that are not taxable salary.",
               "take_home": " You gave a take-home figure, which is after tax and deductions.",
               "ambiguous": " The figure you gave was ambiguous (unit, period or range)."}.get(ex.salary_basis, "")
        return Decision("clarify", ask_about=["gross_salary"], question=QUESTIONS["gross_salary"] + why)

    f = ex.fields
    # Extracted values must form a valid input on their own (e.g. HRA cannot exceed salary). An extractor
    # can mis-scale a figure ("1.5 lakh" -> 15 lakh); that is a reason to ask, never to compute.
    try:
        TaxInput(gross_salary=f["gross_salary"], age=f.get("age") or 30,
                 **{k: f[k] for k in ("basic_da", "hra_received", "rent_paid", "sec80c", "sec80ccd1b", "sec80d_self",
                                      "sec80d_parents", "home_loan_interest") if f.get(k) is not None})
    except (ValueError, TypeError) as exc:
        return Decision("clarify", ask_about=["invalid_values"],
                        question=f"Some figures don't fit together ({exc}). Could you confirm your salary, HRA and basic pay?")
    dims: dict[str, list] = {"age": _age_candidates(ex)}
    any_hra = any(f.get(k) for k in HRA_FIELDS) or any(k in ex.unquantified for k in HRA_FIELDS)
    dims["metro"] = [f["metro"]] if f.get("metro") is not None else ([False, True] if any_hra else [False])
    parents = f.get("sec80d_parents") or "sec80d_parents" in ex.unquantified
    dims["parents_senior"] = [f["parents_senior"]] if f.get("parents_senior") is not None else (
        [False, True] if parents else [False])
    for name, (lo, hi) in AMOUNT_UNKNOWN_RANGE.items():
        dims[name] = [lo, hi] if (name in ex.unquantified and f.get(name) is None) else [f.get(name) or 0]

    outcomes: dict[tuple, list[dict]] = {}
    count = 0
    names = list(dims)
    for combo in itertools.product(*dims.values()):
        values = dict(zip(names, combo))
        for hra in _hra_scenarios(ex, values["metro"]):
            inp = TaxInput(gross_salary=f["gross_salary"], **values, **hra)
            res = calculate(inp, fy)
            rec_tax = res.new.tax_payable if res.recommended in ("new", "either") else res.old.tax_payable
            outcomes.setdefault((res.recommended, rec_tax), []).append({**values, **hra})
            count += 1

    unknown_dims = [n for n in names if len(dims[n]) > 1]
    hra_unknown = len(_hra_scenarios(ex, dims["metro"][0])) > 1
    if len(outcomes) > 1:
        varying = [n for n in unknown_dims if len({o[n] for group in outcomes.values() for o in group}) > 1
                   and _matters(outcomes, n)]
        if hra_unknown and _matters_hra(outcomes):
            varying += [k for k in HRA_FIELDS if f.get(k) is None]
        varying = varying or unknown_dims + ([k for k in HRA_FIELDS if f.get(k) is None] if hra_unknown else [])
        return Decision("clarify", ask_about=varying, question=" ".join(QUESTIONS[v] for v in varying),
                        scenarios_evaluated=count)

    first = next(iter(outcomes.values()))[0]
    assumptions = []
    if "age" in unknown_dims:
        assumptions.append("age not given; the recommendation and tax are the same for every age band")
    for n in unknown_dims:
        if n != "age":
            assumptions.append(f"{n} not given; it does not change the recommendation or the tax")
    if hra_unknown:
        assumptions.append("rent/HRA details not given; even the largest plausible HRA exemption does not change the answer")
    inp = TaxInput(gross_salary=f["gross_salary"], **first)
    return Decision("compute", tax_input=inp, assumptions=assumptions, scenarios_evaluated=count)


def _matters(outcomes: dict, dim: str) -> bool:
    """True if two scenarios that differ only in ``dim`` land on different outcomes."""
    seen: dict[tuple, tuple] = {}
    for outcome, group in outcomes.items():
        for o in group:
            key = tuple(sorted((k, v) for k, v in o.items() if k != dim))
            if key in seen and seen[key] != outcome:
                return True
            seen.setdefault(key, outcome)
    return False


def _matters_hra(outcomes: dict) -> bool:
    seen: dict[tuple, tuple] = {}
    for outcome, group in outcomes.items():
        for o in group:
            key = tuple(sorted((k, v) for k, v in o.items() if k not in HRA_FIELDS))
            if key in seen and seen[key] != outcome:
                return True
            seen.setdefault(key, outcome)
    return False
