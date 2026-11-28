"""Held-out descriptions, written AFTER the regex parser and the LLM prompt were frozen.

The regex extractor was debugged against the 50 main descriptions, so its score there is
optimistic. These 15 were never used to change either extractor; the gap between the two
scores is the honest measure of how each approach generalises to new phrasing.
"""

from __future__ import annotations

from project_a.tests_data.make_descriptions import D, add

_START = len(D)
add("h01", ["hinglish", "monthly"], "Har mahine 1.4 lakh aata hai salary me (gross), ghar ka rent 30k, HRA 35k monthly, basic 70k monthly, Pune. Umar 29.",
    {"gross_salary": 1680000, "rent_paid": 360000, "hra_received": 420000, "basic_da": 840000, "metro": False, "age": 29}, "compute")
add("h02", ["formal"], "Annual gross remuneration INR 31.5 lakh; aged 44; PPF and ELSS together Rs 1.2 lakh; self-occupied flat loan interest Rs 2.3 lakh; Kolkata resident.",
    {"gross_salary": 3150000, "age": 44, "sec80c": 120000, "home_loan_interest": 230000, "metro": True}, "compute")
add("h03", ["casual", "incomplete"], "fresher, joined in july, they told me 4.5 lpa. am i taxed?",
    {"gross_salary": 450000}, "compute")
add("h04", ["ambiguous"], "I get around 70-75k a month I think, age 26, no savings",
    {"age": 26}, "clarify", ask=["gross_salary"], basis="ambiguous")
add("h05", ["take_home"], "Net pay credited to my account is 2.1 lakh every month. 39 years, Chennai.",
    {"age": 39, "metro": True}, "clarify", ask=["gross_salary"], basis="take_home")
add("h06", ["contradictory"], "Age 33. My parents are not on any health policy. I pay 32,000 premium for my parents' mediclaim. Salary 14 lakh.",
    {"age": 33, "gross_salary": 1400000}, "clarify", ask=["sec80d_parents"], contradiction=True)
add("h07", ["out_of_scope"], "Salary 18L and also some dividend and interest from FDs, about 60k. Age 41.",
    {"gross_salary": 1800000, "age": 41}, "out_of_scope", oos=True)
add("h08", ["hinglish", "senior"], "Main 63 saal ka hoon, abhi bhi naukri karta hoon, salary 9 lakh, mediclaim 40 hazaar apna aur biwi ka.",
    {"age": 63, "gross_salary": 900000, "sec80d_self": 40000}, "compute")
add("h09", ["formal", "high_income"], "Total salary for FY: ₹2,05,00,000. Age 49. NPS (own) ₹50,000. No other deductions.",
    {"gross_salary": 20500000, "age": 49, "sec80ccd1b": 50000}, "compute")
add("h10", ["incomplete"], "13.5 LPA, 30 yrs old, living in Mumbai on rent, company gives HRA.",
    {"gross_salary": 1350000, "age": 30, "metro": True}, "compute", unq=["rent_paid", "hra_received", "basic_da"])
add("h11", ["typos"], "my anual sallary is 11,40,000 , i am 37 , lic premum 22000 , helth insurence 15000",
    {"gross_salary": 1140000, "age": 37, "sec80c": 22000, "sec80d_self": 15000}, "compute")
add("h12", ["ctc"], "Offer letter says CTC 18 LPA with 1.5 L variable. Age 27.",
    {"age": 27}, "clarify", ask=["gross_salary"], basis="ctc")
add("h13", ["hinglish"], "Salary 20 lakh, Delhi, rent 40k mahina, HRA 4 lakh saal, basic 8 lakh, 80C 1.5 lakh, NPS 50k, umar 34.",
    {"gross_salary": 2000000, "metro": True, "rent_paid": 480000, "hra_received": 400000, "basic_da": 800000, "sec80c": 150000, "sec80ccd1b": 50000, "age": 34}, "compute")
add("h14", ["incomplete"], "Earning 16 lakh, 36, Bengaluru. Paying for parents' health insurance, both are over 65, and my own.",
    {"gross_salary": 1600000, "age": 36, "metro": False, "parents_senior": True}, "compute", unq=["sec80d_self", "sec80d_parents"])
add("h15", ["terse"], "12.75L gross, 31, nothing else",
    {"gross_salary": 1275000, "age": 31}, "compute")
HELDOUT = D[_START:]
del D[_START:]


def evaluate_heldout() -> dict:
    from project_a.parser.evaluate_parser import evaluate, llm_decides
    from project_a.parser.rule_parser import parse as regex_parse

    out = {"regex+policy": evaluate(regex_parse, "regex + policy", descriptions=HELDOUT)["summary"]}
    from project_a.parser.llm_parser import parse as llm_parse
    out["llm+policy"] = evaluate(llm_parse, "LLM + policy", descriptions=HELDOUT)["summary"]
    out["llm_only"] = evaluate(llm_parse, "LLM decides", decide_fn=llm_decides, descriptions=HELDOUT)["summary"]
    return out
