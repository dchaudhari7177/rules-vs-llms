"""Run every Project A measurement and write results/a_results.json.

LLM parts replay from llm_cache/ (see common/llm.py). Anything not recorded is
reported as "not recorded" instead of crashing, so the deterministic numbers
always reproduce.
"""

from __future__ import annotations

import json
import time

from common.llm import ReplayMiss
from project_a import evaluate as ev
from project_a.law_change import rules_mutations
from project_a.official_checks import compare, engine_calc
from project_a.parser.evaluate_parser import evaluate as eval_parser, llm_decides
from project_a.parser.rule_parser import parse as regex_parse
from results_util import RESULTS


def _try(fn, *a, **k):
    try:
        return fn(*a, **k)
    except (ReplayMiss, LookupError, RuntimeError, FileNotFoundError) as exc:
        return {"not_recorded": f"{type(exc).__name__}: {exc}"[:300]}


def compiled_calc(fy, allow_unreviewed=False):
    from project_a.impl_llm_compiled.compiler import run
    from project_a.models import recommend

    def calc(inp, _fy):
        out = run(inp, fy, allow_unreviewed=allow_unreviewed)
        return out
    return calc


def run() -> dict:
    t0 = time.time()
    out: dict = {}
    for fy in ("2024-25", "2025-26"):
        cases = ev.load_cases(fy)
        sub = ev.subset(cases)
        r = {
            "rules_full": _try(ev.eval_rules, cases, fy),
            "rules_subset": _try(ev.eval_rules, sub, fy),
            "compiled_full": _try(ev.eval_compiled, cases, fy),
            "compiled_subset": _try(ev.eval_compiled, sub, fy),
            "compiled_raw_full": _try(ev.eval_compiled, cases, fy, allow_unreviewed=True),
            "llm_query_subset": _try(ev.eval_llm_query, sub, fy),
            "official_rules": _try(lambda: compare(engine_calc, fys=(fy,))["summary"]),
            "official_compiled": _try(lambda: compare(compiled_calc(fy), fys=(fy,))["summary"]),
        }
        out[fy] = r
    # Task 5 silent-failure probes for the LLM implementations: FY 2025-26 questions answered with
    # the FY 2024-25 artefacts (stale rule text / stale compiled module).
    cases26 = ev.load_cases("2025-26")
    sub26 = ev.subset(cases26)
    out["law_change"] = {
        "rules_mutations": rules_mutations(),
        "compiled_stale_module_on_fy2025_26": _try(_stale_compiled, cases26),
        "llm_query_stale_text_on_fy2025_26": _try(_stale_llm, sub26),
    }
    out["parser"] = {
        "regex+policy": eval_parser(regex_parse, "regex + policy")["summary"],
    }
    try:
        from project_a.parser.llm_parser import parse as llm_parse
        out["parser"]["llm+policy"] = eval_parser(llm_parse, "LLM extraction + policy")["summary"]
        out["parser"]["llm_only"] = eval_parser(llm_parse, "LLM extraction + LLM decides", decide_fn=llm_decides)["summary"]
        out["parser"]["llm_determinism"] = _parser_determinism()
    except (ReplayMiss, RuntimeError) as exc:
        out["parser"]["llm"] = {"not_recorded": str(exc)[:300]}
    try:
        from project_a.parser.heldout import evaluate_heldout
        out["parser_heldout"] = evaluate_heldout()
    except (ReplayMiss, RuntimeError, ImportError) as exc:
        out["parser_heldout"] = {"not_recorded": str(exc)[:300]}
    out["seconds"] = round(time.time() - t0, 1)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "a_results.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out


def _stale_compiled(cases):
    """The reviewed FY 2024-25 module answering FY 2025-26 cases: it has no notion of the year."""
    from project_a.impl_llm_compiled.compiler import run
    from project_a.models import TaxInput, recommend

    wrong = 0
    for c in cases:
        out = run(TaxInput.from_dict(c["input"]), "2024-25")
        rec, _ = recommend(out["old"]["tax_payable"], out["new"]["tax_payable"])
        wrong += not ev._correct({**out, "recommended": rec}, c["expected"])
    return {"wrong_cases": wrong, "of": len(cases), "raises_error": False}


def _stale_llm(cases):
    """LLM given the FY 2024-25 rule text but asked about FY 2025-26 (what happens if the text is not updated)."""
    from project_a.impl_llm_query.calculator import calculate
    from project_a.models import TaxInput

    wrong = 0
    for c in cases:
        out = calculate(TaxInput.from_dict(c["input"]), "2024-25")
        out.pop("meta")
        wrong += not ev._correct(out, c["expected"])
    return {"wrong_cases": wrong, "of": len(cases), "raises_error": False}


def _parser_determinism():
    """Ten repeats of the LLM extractor on five descriptions: distinct extractions per description."""
    from project_a.parser.evaluate_parser import DESCRIPTIONS
    from project_a.parser.llm_parser import parse

    picks = [d for d in DESCRIPTIONS if d["id"] in ("d07", "d12", "d29", "d38", "d47")]
    out = {}
    for d in picks:
        sigs = set()
        for k in range(10):
            ex = parse(d["text"], repeat=k)
            sigs.add(json.dumps([sorted(ex.fields.items()), ex.salary_basis, ex.contradiction, sorted(ex.unquantified)],
                                default=str))
        out[d["id"]] = len(sigs)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=str)[:6000])
