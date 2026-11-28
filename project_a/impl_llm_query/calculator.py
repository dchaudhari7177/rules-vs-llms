"""Implementation (b): an LLM reads the rule text on every request and computes the tax.

The prompt carries the full rule text for the requested FY (``rule_text/``) and
the structured input. Gemini must answer in a fixed JSON schema: for each
regime, clause-cited steps tagged "income" or "tax", the total income, the
total tax and the Sec 288B payable figure. Nothing is post-corrected: the
numbers we score are the numbers the model produced.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from common.llm import LLMResponse, generate
from project_a.models import TaxInput

RULE_DIR = Path(__file__).resolve().parent.parent / "rule_text"

STEP = {
    "type": "object",
    "properties": {
        "clause": {"type": "string", "description": "clause ID from the rule text, e.g. S80C"},
        "description": {"type": "string"},
        "kind": {"type": "string", "enum": ["income", "tax"]},
        "amount": {"type": "number", "description": "signed: negative for deductions, exemptions, rebates"},
    },
    "required": ["clause", "description", "kind", "amount"],
}
REGIME = {
    "type": "object",
    "properties": {
        "steps": {"type": "array", "items": STEP},
        "total_income": {"type": "integer"},
        "total_tax": {"type": "integer"},
        "tax_payable": {"type": "integer"},
    },
    "required": ["steps", "total_income", "total_tax", "tax_payable"],
}
SCHEMA = {
    "type": "object",
    "properties": {"old": REGIME, "new": REGIME, "recommended": {"type": "string", "enum": ["old", "new", "either"]}},
    "required": ["old", "new", "recommended"],
}

SYSTEM = (
    "You are an Indian income-tax calculator for salaried resident individuals. Use ONLY the rules given in the "
    "prompt, not your own knowledge of tax law. Compute both regimes exactly, to the rupee, step by step."
)

PROMPT = """RULES
=====
{rules}

TAXPAYER (annual rupees)
========================
{taxpayer}

Field meanings: gross_salary includes HRA received; basic_da is basic pay + dearness allowance; rent_paid is
annual rent; metro is true for Delhi/Mumbai/Kolkata/Chennai; sec80c, sec80ccd1b, sec80d_self, sec80d_parents
and home_loan_interest are amounts paid BEFORE applying any limit; parents_senior is true if a parent is 60+.

TASK
====
Compute the tax under the old regime and the new regime. For each regime list every step that changes
income ("income" steps, starting with gross salary as a positive amount, then negative exemptions and
deductions, then any Sec 288A rounding adjustment) and every step that makes up the tax ("tax" steps:
one per slab, rebate as a negative amount, surcharge, cess, and any paise dropped as a negative amount).
Cite the clause ID for every step. The income steps must add up to total_income and the tax steps must add up
to total_tax. tax_payable is total_tax rounded per S288B. recommended is the regime with the lower
tax_payable ("either" if equal)."""


def rule_text(fy: str) -> str:
    path = RULE_DIR / f"fy{fy.replace('-', '_')}.md"
    if not path.exists():
        raise LookupError(f"no rule text for FY {fy}")
    return path.read_text(encoding="utf-8")


def clause_ids(fy: str) -> set[str]:
    return set(re.findall(r"\[([A-Z0-9][A-Za-z0-9\-]*)\]", rule_text(fy)))


def calculate(inp: TaxInput, fy: str = "2024-25", repeat: int = 0, model: str | None = None) -> dict:
    prompt = PROMPT.format(rules=rule_text(fy), taxpayer=json.dumps(inp.to_dict(), indent=1))
    resp: LLMResponse = generate(prompt, namespace=f"a_llm_query/fy{fy}", system=SYSTEM, schema=SCHEMA,
                                 temperature=0.0, repeat=repeat, model=model)
    try:
        data = resp.json()
        ok = True
    except (json.JSONDecodeError, ValueError):
        data, ok = {}, False
    data["meta"] = {"latency_ms": resp.latency_ms, "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens,
                    "cost_usd": resp.cost_usd, "cached": resp.cached, "parsed": ok, "model": resp.model}
    return data


def trace_ok(regime: dict, fy: str) -> tuple[bool, str]:
    """Same test as the rules engine: cited clauses exist, and the steps reconcile to the totals."""
    ids = clause_ids(fy)
    steps = regime.get("steps") or []
    if not steps:
        return False, "no steps"
    bad = [s.get("clause") for s in steps if str(s.get("clause", "")).strip("[] ") not in ids]
    if bad:
        return False, f"unknown clauses {bad[:3]}"
    inc = sum(s["amount"] for s in steps if s.get("kind") == "income")
    tax = sum(s["amount"] for s in steps if s.get("kind") == "tax")
    if abs(inc - regime.get("total_income", -1)) > 0.5:
        return False, f"income steps sum {inc} != total_income {regime.get('total_income')}"
    if abs(tax - regime.get("total_tax", -1)) > 0.5:
        return False, f"tax steps sum {tax} != total_tax {regime.get('total_tax')}"
    return True, "ok"
