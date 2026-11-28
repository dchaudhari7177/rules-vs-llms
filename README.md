# Rules vs LLMs: take-home

Two systems, each built three ways, measured, and then combined where the measurements say so.

| | |
|---|---|
| **Project A**: income-tax engine (India, salaried, FY 2024-25 → FY 2025-26) | [`project_a/`](project_a), results in [`RESULTS_A.md`](RESULTS_A.md) |
| **Project B**: data-quality layer for NYC 311 (2023) | [`project_b/`](project_b), results in [`RESULTS_B.md`](RESULTS_B.md) |
| Every rule-vs-LLM choice and the number behind it | [`DECISION_MATRIX.md`](DECISION_MATRIX.md) |
| AI tools used, and where the AI was wrong | [`AI_USAGE.md`](AI_USAGE.md) |

## Reproduce every number

```bash
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs the unit tests, every Project A and Project B measurement, and rewrites the tables inside
`RESULTS_A.md` / `RESULTS_B.md` (the `AUTO` blocks) from `results/*.json`. It needs no API key and no network:
- **Gemini calls:** every call the experiments made was recorded in `llm_cache/` (response text, token
  counts, latency, prompt hash) and is replayed.
- **NYC 311 data:** the 6% sample is committed as Parquet, and the full-year profile counts are cached.

To re-run against the live services:

```bash
echo GEMINI_API_KEY=... > .env
python run_all.py --record                 # calls Gemini only for prompts not yet recorded
LLM_MODE=live python run_all.py            # re-records every call (new, non-identical numbers)
python -m project_b.profile --refresh      # re-queries the NYC Open Data API (3.2M rows, server-side)
python -m project_b.data.download          # re-downloads the sample
```

Python 3.10+. Takes about 3 minutes on a laptop in replay mode.

## Layout

```
project_a/
  law/fy2024_25.json, fy2025_26.json   (a) the law as config: every number with its clause
  impl_rules/engine.py                 (a) hand-coded rules engine, clause-cited trace for every rupee
  rule_text/fy*.md                     clause-tagged rule text read by (b) and compiled by (c)
  impl_llm_query/calculator.py         (b) LLM reads the rule text on every request
  impl_llm_compiled/                   (c) LLM compiles the rule text once -> reviewed Python module
  oracle.py                            independent reference used to generate expected values
  build_cases.py, tests_data/          255 + 255 cases, 116 official-calculator checks, 50 + 15 descriptions
  parser/                              regex and LLM extractors + the clarification policy
  official_checks.py, law_change.py, evaluate.py, run.py
project_b/
  data/                                6% sample of 2023 + NYC baby-name lexicon, download script
  profile.py                           Task 1: full-year (server-side) + sample profiling
  injector.py                          Task 2: 12 problem types with row-level ground truth
  detectors/rules.py, stats.py, llm_review.py   Task 3: three families, one detector per problem each
  evaluate.py, evaluate_llm.py         Task 4: detection, false alarms, cost, throughput, explanation
  pipeline.py, run.py                  Task 5: hybrid pipeline and its end-to-end evaluation
common/llm.py                          Gemini client with recorded-response replay
run_all.py, report.py                  one command -> every number
```
