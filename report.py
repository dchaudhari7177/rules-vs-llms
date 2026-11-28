"""Turn results/*.json into the tables inside RESULTS_A.md and RESULTS_B.md (AUTO blocks)."""

from __future__ import annotations

import json

from results_util import RESULTS, ROOT, fill, table

pct = lambda v: f"{100 * v:.1f}%"
pct0 = lambda v: f"{100 * v:.0f}%"
ms = lambda v: f"{v:.2f} ms" if v < 100 else f"{v / 1000:.1f} s"
usd = lambda v: f"${v:.4f}" if v < 1 else f"${v:,.2f}"


def _nr(d):
    return isinstance(d, dict) and "not_recorded" in d


def report_a() -> None:
    a = json.loads((RESULTS / "a_results.json").read_text(encoding="utf-8"))
    blocks = {}
    for fy in ("2024-25", "2025-26"):
        r = a[fy]
        rows = []
        for key, label in (("rules_full", "(a) hand-coded rules"), ("compiled_full", "(c) LLM-compiled, reviewed"),
                           ("compiled_raw_full", "(c) LLM-compiled, raw (unreviewed)"),
                           ("rules_subset", "(a) hand-coded rules"), ("compiled_subset", "(c) LLM-compiled, reviewed"),
                           ("llm_query_subset", "(b) LLM at query time")):
            m = r.get(key, {})
            if _nr(m) or not m:
                rows.append({"impl": label, "n": "not recorded"})
                continue
            rows.append({"impl": label, "n": m["n"], "acc": f"{m['correct']}/{m['n']} ({pct(m['accuracy'])})",
                         "det": m["distinct_answers_over_10_runs"], "p50": m["p50_ms"], "p95": m["p95_ms"],
                         "cost": m["usd_per_1000"], "trace": m["traceable"]})
        blocks[f"a_comparison_{fy.replace('-', '_')}"] = table(rows, [
            ("impl", "Implementation"), ("n", "Cases"), ("acc", "Rupee-exact (both regimes + recommendation)"),
            ("det", "Distinct answers in 10 runs"), ("p50", "p50 latency"), ("p95", "p95 latency"),
            ("cost", "USD / 1,000 requests"), ("trace", "Every rupee traced to a clause")],
            {"p50": ms, "p95": ms, "cost": usd, "trace": pct0})
        off = []
        for key, label in (("official_rules", "(a) hand-coded rules"), ("official_compiled", "(c) LLM-compiled, reviewed")):
            m = r.get(key, {})
            off.append({"impl": label, **({} if _nr(m) else m)})
        blocks[f"a_official_{fy.replace('-', '_')}"] = table(off, [("impl", "Implementation"), ("match", "Exact match"),
                                                                   ("explained", "Explained by calculator limit"),
                                                                   ("MISMATCH", "Unexplained mismatch")])
    p = a["parser"]
    prow = []
    for key in ("regex+policy", "llm+policy", "llm_only"):
        m = p.get(key)
        if not m or _nr(m):
            continue
        prow.append({"x": m["extractor"], **m})
    cols = [("x", "Extractor + decision"), ("end_to_end_correct", "Correct (of 50)"), ("silent_wrong", "Silent wrong tax"),
            ("guessed_instead_of_asking", "Guessed instead of asking"), ("over_asked", "Asked unnecessarily"),
            ("fields_exact", "All fields exact"), ("correct_hinglish", "Hinglish correct"),
            ("mean_latency_ms", "Mean latency (ms)"), ("cost_per_1000_usd", "USD / 1,000")]
    blocks["a_parser"] = table(prow, cols)
    h = a.get("parser_heldout", {})
    hrow = [{"x": m["extractor"], **m} for k, m in h.items() if isinstance(m, dict) and "extractor" in m]
    blocks["a_parser_heldout"] = table(hrow, [(c, t.replace("of 50", "of 15")) for c, t in cols]) if hrow else "_not recorded_"
    det = p.get("llm_determinism")
    blocks["a_parser_det"] = (f"LLM extraction, 10 repeats at temperature 0 on five descriptions: distinct extractions per "
                              f"description = {det}." if det else "_not recorded_")
    lc = a["law_change"]
    blocks["a_mutations"] = table(lc["rules_mutations"], [("variant", "Rules config variant"), ("wrong_cases", "Wrong FY 2025-26 cases"),
                                                          ("of", "of"), ("raises_error", "Raises an error?")])
    stale = []
    for key, label in (("compiled_stale_module_on_fy2025_26", "(c) FY 2024-25 compiled module asked FY 2025-26 questions"),
                       ("llm_query_stale_text_on_fy2025_26", "(b) LLM given FY 2024-25 rule text, FY 2025-26 cases")):
        m = lc.get(key, {})
        stale.append({"what": label, **({"wrong_cases": "not recorded"} if _nr(m) else m)})
    blocks["a_stale"] = table(stale, [("what", "Stale artefact"), ("wrong_cases", "Wrong cases"), ("of", "of"),
                                      ("raises_error", "Raises an error?")])
    fill(ROOT / "RESULTS_A.md", blocks)


def report_b() -> None:
    b = json.loads((RESULTS / "b_results.json").read_text(encoding="utf-8"))
    blocks = {}
    full = b["profile"]["full_year"]
    prow = [{"check": k, "count": v["count"], "rate": v["count"] / full["rows_2023"]["count"],
             "example": (v.get("examples") or [{}])[0].get("unique_key", "")}
            for k, v in full.items() if isinstance(v, dict) and "count" in v and k != "rows_2023"]
    blocks["b_profile_full"] = (f"Rows created in 2023: **{full['rows_2023']['count']:,}**\n\n" +
                                table(prow, [("check", "Problem (full year, server-side count)"), ("count", "Rows"),
                                             ("rate", "Share"), ("example", "Example unique_key")],
                                      {"count": lambda v: f"{v:,}", "rate": lambda v: f"{100 * v:.2f}%"}))
    smp = b["profile"]["sample"]
    srow = [{"check": k, **v} for k, v in smp.items() if isinstance(v, dict) and "sample_count" in v]
    blocks["b_profile_sample"] = (f"Sample: {smp['sample_rows']:,} rows ({100 * smp['sampling_fraction']:.1f}% of 2023).\n\n" +
                                  table(srow, [("check", "Problem (sample-based)"), ("sample_count", "Rows in sample"),
                                               ("est_full_year", "Est. full year"), ("note", "Note")],
                                        {"est_full_year": lambda v: f"~{v:,}"}))
    llm = b.get("llm", {})
    llm_pp = llm.get("per_problem", {}) if not _nr(llm) else {}
    llm_cost = (llm.get("summary") or {}).get("usd_per_m_rows_row_review")
    llm_tput = (llm.get("summary") or {}).get("rows_per_s_sequential")
    rows = []
    for fam in ("rules", "stats"):
        for m in b[fam]:
            rows.append({"p": f"{m['problem']}. {m['problem_name']}", "fam": m["family"], "bd": m["batch_detection"],
                         "fa": m["batch_false_alarm"], "rr": m["row_recall"], "rp": m["row_precision"],
                         "fpr": m["row_fpr"], "cost": m["usd_per_m_rows"], "tput": m["rows_per_s"], "ex": m["explain"]})
    from project_b.injector import PROBLEMS
    for p, m in llm_pp.items():
        if "recall" in m:
            rows.append({"p": f"{p}. {PROBLEMS[p]}", "fam": "llm (row review)", "bd": m["batch_detection_full_review"],
                         "fa": m["batch_false_alarm_full_review"], "rr": m["recall"], "rp": m["precision_at_2pct"],
                         "fpr": m["fpr"], "cost": llm_cost, "tput": llm_tput, "ex": m["explain"]})
        else:
            rows.append({"p": f"{p}. {PROBLEMS[p]}", "fam": "llm (batch review)", "bd": m["batch_detection"],
                         "fa": m["batch_false_alarm"], "ex": m["explain"]})
    rows.sort(key=lambda r: (r["p"], r["fam"]))
    f3 = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    blocks["b_detectors"] = table(rows, [("p", "Problem"), ("fam", "Family"), ("bd", "Batch detection"),
                                         ("fa", "Batch false alarm"), ("rr", "Row recall"), ("rp", "Row precision"),
                                         ("fpr", "Row FPR (clean)"), ("cost", "USD / 1M rows"), ("tput", "Rows / s"),
                                         ("ex", "Explains (0-3)")],
                                  {"bd": pct0, "fa": pct0, "rr": pct, "rp": pct, "fpr": lambda v: f"{100 * v:.3f}%",
                                   "cost": lambda v: f"${v:,.2f}", "tput": lambda v: f"{v:,.0f}", "ex": lambda v: f"{v:.1f}"})
    det = []
    for p, m in llm_pp.items():
        if "recall" in m:
            det.append({"p": f"{p}. {PROBLEMS[p]}", "rs": m["recall"], "ra": m.get("recall_any_type"), "fs": m["fpr"],
                        "fa": m.get("fpr_any_type")})
    s_ = llm.get("summary") or {}
    blocks["b_llm_detail"] = (table(det, [("p", "Problem"), ("rs", "Recall, right label"), ("ra", "Recall, any label"),
                                          ("fs", "FPR, right label"), ("fa", "FPR, any label")],
                                    {"rs": pct, "ra": pct, "fs": pct, "fa": pct}) +
                              "\n\n" +
                              f"Model {s_.get('model')}: {s_.get('calls')} calls, {s_.get('rows_reviewed')} rows reviewed, "
                              f"{s_.get('input_tokens'):,} input / {s_.get('output_tokens'):,} output tokens "
                              f"(≈{s_.get('input_tokens', 0) / max(s_.get('rows_reviewed', 1), 1):.0f} input tokens per row), "
                              f"{s_.get('rows_per_s_sequential', 0):.2f} rows/s on this laptop, "
                              f"${s_.get('usd_per_m_rows_row_review', 0):,.0f} per million rows at Gemini 2.5 Flash prices."
                              if det else "_not recorded_")
    ex = []
    for fam in ("rules", "stats"):
        for m in b[fam]:
            ex.append({"p": m["problem"], "fam": m["family"], "a": m["example_alert"][:160]})
    for p, m in llm_pp.items():
        ex.append({"p": p, "fam": "llm", "a": (m.get("example") or "")[:160]})
    ex.sort(key=lambda r: (r["p"], r["fam"]))
    blocks["b_examples"] = table(ex, [("p", "Problem"), ("fam", "Family"), ("a", "Example alert (verbatim)")])
    for key in ("pipeline_no_llm", "pipeline"):
        m = b.get(key, {})
        if _nr(m) or not m:
            blocks[key] = "_not recorded_"
            continue
        rec = [{"p": k, "r": v} for k, v in m["row_recall_by_problem"].items()]
        blocks[key] = (table(rec, [("p", "Problem (row-level, mixed batches)"), ("r", "Recall")], {"r": pct}) + "\n\n" +
                       "\n".join(f"- **{k.replace('_', ' ')}**: {v}" for k, v in m.items() if k != "row_recall_by_problem"))
    fill(ROOT / "RESULTS_B.md", blocks)


if __name__ == "__main__":
    report_a()
    report_b()
