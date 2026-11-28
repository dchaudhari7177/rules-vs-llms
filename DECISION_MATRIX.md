# Decision matrix

One row per component or check: rule, statistical, LLM or hybrid, with the measurement that decides it.
All numbers come from `python run_all.py` (tables in `RESULTS_A.md` / `RESULTS_B.md`).

LLM figures are from local models (qwen2.5:3b; 7B for compilation) because the Gemini key had zero quota.
Costs are priced at Gemini 2.5 Flash rates for the same tokens. Where the verdict would plausibly change
with a frontier model, the row says so; where it would not (determinism, traceability, silent failures,
cost), it says that too.

## Project A — income-tax engine

| Component | Choice | Measurement that justifies it | Trade-off stated honestly |
|---|---|---|---|
| Tax computation | **Rule** (hand-coded engine) | 255/255 rupee-exact (FY 2024-25), 255/255 (FY 2025-26); 0 unexplained mismatches against 116 official-calculator values; 1 distinct answer in 10 runs; ~0.07 ms/request; 100% of answers trace every rupee to a clause. LLM at query time: 0/30 rupee-exact in each FY (11–14 of 60 regime figures exact, nearly all ₹0 cases), 2 distinct answers in 10 runs, ~25–85 s/request, ≈ $3 per 1,000 requests, ~0–3% traceable. | A new *kind* of rule (not just new numbers) needs a code change and a reviewer who reads tax law. A stronger LLM would raise accuracy, but determinism and clause traceability are properties of the design, not of the model. |
| Law parameters (slabs, caps, rebate, surcharge) | **Rule (versioned config)** | FY 2025-26 applied as a config diff with no code change, in 12 s; the suite catches every partial update (stale 219/255 wrong, slabs-only 80, rebate-only 190, missing 87A relief 6) | Config only covers what the engine already models; a structurally new provision is engineering work. |
| Year selection | **Rule (guard)** | an FY with no config raises `UnsupportedFinancialYear`; the LLM given stale text answered FY 2025-26 questions confidently, 30/30 wrong with no error wrong; the stale compiled module got 219/255 FY 2025-26 cases wrong, with no error. A compiled module does not know which year it encodes. | Someone must add next year's config before users can ask about it; that is the point. |
| LLM-compiled rules (c) | **Not in production; at most an authoring aid** | raw 7B output 4/255 correct with no error (silent); FY 2025-26 re-compile crashed on 255/255; the 3B output crashed; review = rewriting 117 of 122 lines. After review it equals (a): 255/255, deterministic, traceable. | With a frontier model the review shrinks, but it cannot be skipped: the only thing that caught a 98%-wrong module that runs cleanly was the test suite. |
| Plain-language extraction | **Hybrid: regex first, LLM only as a fallback, always validated and echoed back** | regex: 44/50 on the 50 it was tuned on, 11/15 on the 15 held out (guessed or silently wrong on new phrasing). LLM extraction + policy: 21/50 (17 silent wrong taxes, 11 guesses) / 5/15. LLM extraction determinism: 1 distinct extraction in 10 runs for each of 5 descriptions. | An LLM call costs ≈ $0.0006 and ~8.5 s per description; regex is free and instant. Use the LLM only for text, never for numbers that skip validation. |
| Compute-or-ask decision | **Rule** (decision-relevance policy using the engine) | asks only when an unknown changes the regime or the tax; caught my own wrong gold label (d12). LLM deciding instead: 19/50 on the 50 (guessed 13, over-asked 0). | The policy needs explicit bounds for unknowns (e.g. basic ≤ 50% of gross); those are documented assumptions. |
| Contradiction / out-of-scope detection | **Hybrid** | flags come from the extractor (regex or LLM); the policy always asks on a contradiction and refuses non-salary income | an extractor that misses a contradiction leads to a guess; both extractors were scored on this (contradictory: see the "correct" columns) |
| Explanation text | **Rule** (template from the trace) | every sentence is built from computed numbers; nothing to hallucinate | less fluent; an LLM may rephrase the finished text with the numbers locked. |
| Rounding conventions | **Rule, verified externally** | the official calculator showed it drops paise per component; both my implementations had rounded half-up and agreed with each other | only an external oracle catches a shared misunderstanding. |

## Project B — data-quality checks (NYC 311)

Per-problem numbers are from 10 corrupted and 10 clean batches of 2,000 rows, with problems injected
into 2% of rows; "raw" means unfiltered real 2023 batches.

| Problem / component | Choice | Measurement that justifies it | Trade-off |
|---|---|---|---|
| a. renamed/dropped column | **Rule** (schema contract) → quarantine | 100% detection, 0% false alarms; LLM batch review 0/2 | 120 customers need a contract each; statistical profile matching proposes the mapping at onboarding |
| b. type change | **Rule** | 100% / 0%, 3/3 explanation; LLM 0% recall (right label), flagged 52.5% of clean rows | none |
| c. date format switch | **Rule** (ISO check), stats change point as a schema-free backup | both 100% / 0%; LLM batch review 0/2 | the rule needs a declared format; the change point needs none (useful for new customers) |
| d. lat/lon swapped | **Rule** (NYC bounding box) | 100% / 0%; LLM 10% recall, 1.5% FPR | a per-customer geography is required |
| e. exact duplicates | **Rule** (row hash) | 100% / 0%; LLM 0% | cross-batch duplicates need a hash store at scale |
| f. near duplicates | **Statistical** (TF-IDF within ZIP and 10 min) in the pipeline; the rule key is cheaper | rule 96.5% recall, stats 94.5%; both ~0% FPR; LLM 0% | stats is the CPU bottleneck (2.2k rows/s); MinHash/LSH at scale |
| g. null spike in one agency | **Statistical** (binomial vs each agency's history) | rule (fixed 20%) fired on **100%** of clean batches; stats 100% detection, **0%** false alarms, 0% on raw batches; LLM 2/2 but 50% false alarms | needs per-agency history; rules-only for new customers |
| h. closed before created | **Rule** | 100% / 0%; its raw-data alerts are real 2023 errors; LLM 0% recall, 3.5% FPR ("18:20 is earlier than 12:11") | none |
| i. ZIP ↔ borough | **Statistical** P(borough \| ZIP) | rule 100% recall but 60% of raw batches alert (ZIPs straddle boroughs); stats 90.5% recall, 0% raw alerts; LLM 0% | stats misses ZIPs with little history |
| j. complaint ↔ descriptor | **Rule** (allowed pairs) in the pipeline, stats probability as the noise-tuned option | rule 100% recall, stats 95.8%; raw-row flag rate 1.8% vs 0.5%; LLM 0% | the whitelist needs refreshing as agencies add descriptors |
| k. resolution contradicts status | **Statistical** (text classifier) | keyword rule 68% recall / 73% precision, alerts on every clean batch; classifier 60% / 98%, 0.02% FPR; LLM row review 0%; LLM confirmation in the pipeline cut recall 53% → 0% | weakest check overall; best next step is per-template labels (568 distinct texts) |
| l. PII in free text | **Hybrid** (regex + learned hotline allowlist for phones/emails, name lexicon for names) | regex 66.5% recall, 100% precision; lexicon 76% recall; a naive regex would fire on ~3.4% of real rows (hotlines); LLM 0% (right label), 10% (any label) | names not in the lexicon are missed; this is where a stronger LLM is most likely to pay off, behind the gate |
| LLM stage in the pipeline | **Off** (code kept behind an acceptance gate) | on flagged rows only it cost $0.28 per million rows, but lost every true status/text candidate and added no names | re-enable per check when a model keeps ≥90% of candidates and removes ≥50% of false ones |
| LLM full row review | **Rejected** | ≈ $88 per million rows (≈ $4,400 a day at 50 M rows), 0.34 rows/s locally, worse than rules/stats on every type | none worth the cost on these numbers |
| Text judgements at scale | **LLM-compiled lookup, reviewed** (proposed) | 190,592 texts are only 568 distinct strings; judging distinct (status, text) pairs once is ~330× cheaper than per row | needs a review step, as in Project A's (c) |
