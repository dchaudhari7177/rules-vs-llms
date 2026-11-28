# AI usage

## Tools used, and for what

| Tool | Used for |
|---|---|
| Claude Code (Claude Opus) | Pair-programming the whole repo: engine, oracle, test generators, parsers, detectors, injector, evaluation harnesses, and first drafts of these write-ups. Also drove the e-Filing calculator in a browser to capture the 116 official values. |
| Ollama: `qwen2.5:3b`, `qwen2.5:7b` (local) | The system under test, not a coding aid: (b) LLM at query time, (c) LLM-compiled rules (7B), the LLM extractor for plain-language input, and LLM review in Project B. Every call is recorded in `llm_cache/`. Gemini was the intended model, but the available key had a generation quota of 0 on every model, so the measurements were made locally; see README. Costs are still quoted at Gemini 2.5 Flash prices for the same tokens. |

Every design decision was made by me and checked against measurements: rules vs LLM per component, the
clarification policy, what counts as "clean", and the metrics. I can explain and change every line. The
places where I overrode the AI are below.

## Where the AI was wrong, and how it was caught

**1. Rounding convention (caught by the official calculator).**
- **What the AI wrote:** the first engine rounded the final tax half-up to the rupee, a reasonable reading of
  "correct to the rupee". The independently written oracle did the same, so the two agreed with each other
  and all 255 tests passed.
- **How it was caught:** checking against the official e-Filing calculator. At ₹9,99,990 (old regime) the
  calculator shows ₹1,16,997 where the engine gave ₹1,16,998, so the calculator drops paise. After that fix,
  one FY 2025-26 case was still off by ₹1 (₹73,412 vs official ₹73,411): the calculator drops paise from the
  tax and from the cess *separately*.
- **Lesson:** two implementations written from the same understanding share that understanding's mistakes.
  Only the external oracle caught it. Without the 30+ official checks the assignment asks for, this would
  have shipped.

**2. A wrong gold label (caught by the policy engine).**
- **What happened:** description d12 is "Earning 14 LPA in Chennai, I pay rent and get HRA". The AI labelled
  it "must ask for rent/HRA", which sounds right.
- **How it was caught:** the deterministic policy computed that even the largest plausible HRA exemption
  leaves the new regime cheaper, so no question is needed. The label was corrected and the change noted in
  `make_descriptions.py`.

**3. The Basic calculator is not the law (caught by cross-checking two official calculators).**
- **What happened:** the Basic calculator disagreed with the engine on several high-income cases, and the AI
  initially read that as a possible engine bug.
- **How it was caught:** the same incomes on the **Advanced** calculator matched the engine exactly. The Basic
  one applies surcharge marginal relief only at ₹50 L, and its own note says to use the Advanced calculator
  for marginal relief. `official_checks.py` now accepts a Basic-calculator difference only when re-computing
  with that documented limit reproduces the official figure to the rupee.

**4. Browser automation mislabelled ages (caught by reading the page state).**
- **What happened:** the first scripted batch of senior-citizen checks silently ran as below-60. The
  age-button selector matched a label that "80 and above" lacks.
- **How it was caught:** reading back `aria-checked` on the buttons showed the click never registered. The
  affected rows were re-run, and the readback now runs with every capture.

**5. A regex bug that looked like a modelling problem (caught by the per-row diff).**
- **What happened:** the regex extractor split clauses on ".", so "1.5 lakh" became "5 lakh". That alone
  turned 11 descriptions wrong.
- **How it was caught:** `evaluate_parser` prints the field-level diff per description.
- **What was fixed, and what wasn't:** only generic bugs (decimals, "Rs.", dashes, hyphenated ages). Gaps
  that are genuinely regex's limits were left in, and a held-out set guards against having tuned to the
  test.

**6. The LLMs under test were wrong in ways worth recording** (these are results, not tooling errors):
- the 7B compiler produced a module that runs cleanly and is 98% wrong;
- the 3B extractor invented a basic salary and an NPS contribution for users who mentioned neither;
- the 3B reviewer insisted 18:20 is earlier than 12:11.

Each was caught by the same thing: a deterministic check against ground truth (the test suite, the gold
extraction, the injected labels). That is the main argument of this submission.
