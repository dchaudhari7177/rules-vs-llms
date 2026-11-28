# Review log: LLM-compiled rules

The compiler prompt (`compiler.py`) asked for one module with a `compute(inp) -> {"old": R, "new": R}`
function. Every number had to sit in a `LAW` dict with its clause next to it, using exact arithmetic and a
clause-cited trace that reconciles. Raw outputs are kept verbatim as `generated/*_raw*.py`. The approved
copy that runs in production is `generated/fy2024_25.py` / `fy2025_26.py`.

## FY 2024-25

| Artefact | Model | Tokens in/out | Compile time | Raw result on the 255 cases |
|---|---|---|---|---|
| `fy2024_25_raw_qwen3b.py` | qwen2.5:3b | 2,096 / 2,186 | 63 s | crashes on every case (`KeyError: 'default_regime'`) |
| `fy2024_25_raw.py` | qwen2.5:7b | 2,096 / 2,668 | 902 s | **runs without error, 4/255 correct (1.6%)**: a silent failure |

Problems found in the 7B output, and what the review changed:

1. **Regime never switched.** It tests `'old' in inp`, which is never true, so both regimes were computed
   with new-regime rules. Fix: compute each regime separately and return both.
2. **`LAW` is unusable.** Its keys are numbers, with duplicate keys silently overwriting each other, and its
   values are prose strings. Fix: numbers with clause comments, as the prompt required.
3. **Slabs are not progressive.** Each band returns a fixed amount, and the thresholds are 10× too large
   (2,500,000 for 2,50,000). Fix: proper progressive band computation.
4. **HRA uses gross salary** instead of basic+DA (Rule 2A). Fix: use `basic_da`.
5. **Deductions wrong.** One conditional expression,
   `a + b + c + d if parents_senior else e + f`, binds the `if` to the whole sum. So when `parents_senior`
   is false, 80C and 80CCD(1B) vanish. The senior caps were also swapped, and the taxpayer's own senior cap
   ignored. Fix: one capped term per deduction.
6. **Missing limits.** No limit of home-loan interest to salary income, and no Sec 80A(2) cap on deductions.
   Fix: added both.
7. **Rebate wrong.** In the old regime it was applied even above ₹5 L. In the new regime the marginal relief
   gave `min(tax, income-7L)` as the rebate instead of `tax - (income-7L)`. Fix: corrected both.
8. **Surcharge invented.** Fixed rupee amounts were used instead of rates; no marginal relief; no 25% cap
   in the new regime. Fix: rates per regime plus marginal relief at each threshold.
9. **Rounding wrong.** Total tax was rounded to ₹10 (Sec 288B) and that figure called total tax; no
   whole-rupee step; `Decimal(0.04)` built from a float. Fix: drop paise per component, then Sec 288B for
   payable.
10. **Trace does not reconcile.** It mixes kinds and subtracts total income from itself. Fix: one signed line
    per step.

Diff raw → reviewed: 117 lines added, 112 removed, out of 122. **The review was a rewrite that kept the
step order and variable names.** The reviewed module then scored 255/255 and 0 unexplained mismatches
against the official calculator.

## FY 2025-26 (Task 5)

Two routes were measured:
- **Patch the reviewed module** from the rule-text diff (new-regime slabs, 12 L / 60,000 rebate): 2 lines
  changed, 4 s to edit and verify. Result: 255/255, 0 official mismatches.
- **Re-compile** `rule_text/fy2025_26.md` with qwen2.5:7b → `fy2025_26_raw.py`: 2,124 / 2,264 tokens,
  727 s. Result: it **crashes on all 255 cases** (`KeyError: 3000000`; it looks up slab limits as keys of a
  `LAW` dict that holds clause names). It also mixes the 1.2 crore / 12 lakh scales (`12000000` for the
  rebate limit). This time the failure was loud, but only by luck. The FY 2024-25 compile from the same
  prompt ran cleanly and was 98% wrong.

A reviewer would take the first route: it is one reviewed diff instead of re-reviewing a whole new module.

## What this says about approach (c)

Compiling once moves the LLM out of the request path. The runtime then has the same accuracy, determinism,
latency and traceability as hand-written rules, because after review it *is* hand-written rules. Its value
depends entirely on how much of the generated code survives review. With a local 3B or 7B model almost
nothing did, so here (c) cost more than writing (a) directly: rewriting plus reviewing someone else's
structure. A stronger model would change the size of the review, not the need for it, because raw output
that runs without error and is 98% wrong can only be caught by the test suite.
