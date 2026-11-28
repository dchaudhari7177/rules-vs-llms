"""Source of truth for the 50 plain-language descriptions and their gold labels.

Run  python -m project_a.tests_data.make_descriptions  to regenerate descriptions.json.

gold         facts the text states explicitly (annual rupees). Anything not stated is absent.
unquantified fields the user mentions without an amount ("I pay rent", "I have a home loan").
salary_basis "gross" (default), "ctc", "take_home", or "ambiguous" (no unit, no period, a range...).
contradiction / out_of_scope  self-explanatory flags.
expected_action  compute | clarify | out_of_scope, decided by hand from the policy in parser/policy.py.
"""

import json
from pathlib import Path

D = []


def add(did, style, text, gold, action, ask=(), unq=(), basis="gross", contradiction=False, oos=False, age_band=None):
    D.append({
        "id": did, "style": style, "text": text,
        "gold": {"fields": gold, "unquantified": list(unq), "salary_basis": basis, "contradiction": contradiction,
                 "out_of_scope": oos, "age_band": age_band},
        "expected_action": action, "expected_ask_about": list(ask),
    })


add("d01", ["formal"], "I am a 34-year-old software engineer in Bengaluru with an annual gross salary of ₹18,00,000. I invest ₹1,50,000 in ELSS and PPF and pay ₹25,000 for my family's health insurance.",
    {"gross_salary": 1800000, "age": 34, "metro": False, "sec80c": 150000, "sec80d_self": 25000}, "compute")
add("d02", ["hinglish"], "Meri salary 12 lakh saal ki hai, age 28. Koi investment nahi hai.",
    {"gross_salary": 1200000, "age": 28}, "compute")
add("d03", ["monthly", "casual"], "I earn 95k per month gross, I'm 41. PF contribution about 7,200 a month and I pay 2.5 lakh home loan interest a year on the flat I live in.",
    {"gross_salary": 1140000, "age": 41, "sec80c": 86400, "home_loan_interest": 250000}, "compute")
add("d04", ["incomplete"], "I'm 30, I have LIC premium of 40,000 and pay rent of 20k per month in Pune. Which regime is better?",
    {"age": 30, "sec80c": 40000, "rent_paid": 240000, "metro": False}, "clarify", ask=["gross_salary"])
add("d05", ["incomplete", "take_home"], "My in-hand salary is about 1.1 lakh per month. Age 32, Mumbai, no investments.",
    {"age": 32, "metro": True}, "clarify", ask=["gross_salary"], basis="take_home")
add("d06", ["contradictory"], "I'm 29 and make 15 LPA. Actually my total salary this year is 18 lakh. No deductions.",
    {"age": 29}, "clarify", ask=["gross_salary"], contradiction=True)
add("d07", ["hinglish"], "Bhai 22 lakh gross salary hai, Delhi mein rehta hoon, rent 35k mahina deta hoon, HRA milta hai 40k per month, basic 75k per month. 80C full kar diya hai. Age 31.",
    {"gross_salary": 2200000, "age": 31, "metro": True, "rent_paid": 420000, "hra_received": 480000, "basic_da": 900000, "sec80c": 150000}, "compute")
add("d08", ["terse"], "gross 9.5L, age 26, no deductions",
    {"gross_salary": 950000, "age": 26}, "compute")
add("d09", ["formal", "super_senior"], "I'm 81 and still draw a salary of ₹6,00,000 as a consultant on the payroll. Mediclaim premium 48,000.",
    {"gross_salary": 600000, "age": 81, "sec80d_self": 48000}, "compute")
add("d10", ["contradictory"], "No rent paid. My rent is 18,000 a month. Salary 10 lakh, age 35.",
    {"gross_salary": 1000000, "age": 35}, "clarify", ask=["rent_paid"], contradiction=True)
add("d11", ["incomplete"], "Salary 30 lakh per annum, 38 years old, I have a home loan for my house and also max out 80C and NPS.",
    {"gross_salary": 3000000, "age": 38, "sec80c": 150000, "sec80ccd1b": 50000}, "compute", unq=["home_loan_interest"])
add("d12", ["incomplete"], "Earning 14 LPA in Chennai, age 27, I pay rent and get HRA.",
    {"gross_salary": 1400000, "age": 27, "metro": True}, "compute",
    unq=["rent_paid", "hra_received", "basic_da"])  # hand label was "clarify"; even max HRA keeps new regime cheaper
add("d13", ["incomplete"], "18 lakh salary, 45 yrs, I pay 30,000 for my own health cover and 45,000 for my parents' policy, 1.5L in PPF.",
    {"gross_salary": 1800000, "age": 45, "sec80d_self": 30000, "sec80d_parents": 45000, "sec80c": 150000}, "compute")
add("d14", ["formal"], "Salary components: basic ₹6,00,000, HRA ₹3,00,000, special allowance ₹3,00,000 — total gross ₹12,00,000. I live in Kolkata and pay ₹25,000 rent monthly. 80C investments ₹1,50,000. Age 30.",
    {"gross_salary": 1200000, "basic_da": 600000, "hra_received": 300000, "metro": True, "rent_paid": 300000, "sec80c": 150000, "age": 30}, "compute")
add("d15", ["hinglish", "incomplete"], "Mera salary 8 lakh hai. Kaunsa regime lu?",
    {"gross_salary": 800000}, "compute")
add("d16", ["incomplete", "terse"], "what's my tax",
    {}, "clarify", ask=["gross_salary"])
add("d17", ["formal", "senior"], "Retired from government service last year, now working on a contract salary of 7.2 lakh p.a. I'm a senior citizen. Health insurance for me and my wife costs 52,000.",
    {"gross_salary": 720000, "sec80d_self": 52000}, "compute", age_band="senior")
add("d18", ["typos"], "salry 16lpa, invstmnt 80c 1.5l, nps 50k, mediclaim 25k, age 33, no rent",
    {"gross_salary": 1600000, "sec80c": 150000, "sec80ccd1b": 50000, "sec80d_self": 25000, "age": 33}, "compute")
add("d19", ["contradictory"], "I'm a 25 years old senior citizen earning 9 lakh.",
    {"gross_salary": 900000}, "clarify", ask=["age"], contradiction=True)
add("d20", ["out_of_scope"], "Salary 20 lakh plus I made 3 lakh from selling shares and 2 lakh freelancing.",
    {"gross_salary": 2000000}, "out_of_scope", oos=True)
add("d21", ["out_of_scope"], "I have rental income of 25k/month from a flat plus my salary of 15 L.",
    {"gross_salary": 1500000}, "out_of_scope", oos=True)
add("d22", ["hinglish"], "Salary 25 lakh hai, Mumbai me rent 50 hazaar mahina, HRA 5 lakh saal ka, basic 10 lakh. Home loan nahi hai. 80C 1.5 lakh, parents ka insurance 40k, dono 60+ hain. Umar 36.",
    {"gross_salary": 2500000, "metro": True, "rent_paid": 600000, "hra_received": 500000, "basic_da": 1000000, "sec80c": 150000, "sec80d_parents": 40000, "parents_senior": True, "age": 36}, "compute")
add("d23", ["monthly"], "Take home is 85k but gross monthly salary is 1 lakh. Age 29. No savings.",
    {"gross_salary": 1200000, "age": 29}, "compute")
add("d24", ["terse"], "₹ 7,75,000 per annum, 27 years",
    {"gross_salary": 775000, "age": 27}, "compute")
add("d25", ["formal", "high_income"], "My annual salary is 1.2 crore, age 50, I invest 1.5L in PPF.",
    {"gross_salary": 12000000, "age": 50, "sec80c": 150000}, "compute")
add("d26", ["incomplete"], "I contribute to NPS on my own and earn 11 lakh; age 40",
    {"gross_salary": 1100000, "age": 40}, "compute", unq=["sec80ccd1b"])
add("d27", ["incomplete"], "I'm 35, salary 13 lakh, I invest in ELSS, PPF and pay LIC premiums, also pay 2 lakh housing loan interest.",
    {"gross_salary": 1300000, "age": 35, "home_loan_interest": 200000}, "compute", unq=["sec80c"])
add("d28", ["incomplete"], "Salary 15 lakh, age 30, home loan interest 2 lakh, 80C full, NPS 50k, and I pay rent too in Delhi.",
    {"gross_salary": 1500000, "age": 30, "home_loan_interest": 200000, "sec80c": 150000, "sec80ccd1b": 50000, "metro": True},
    "clarify", ask=["rent_paid", "hra_received", "basic_da"], unq=["rent_paid", "hra_received", "basic_da"])
add("d29", ["hinglish", "monthly"], "Monthly gross 1.5 lakh, basic 60k, HRA 30k, Hyderabad me rent 28k deta hu. PPF 1.5 lakh. Umar 33.",
    {"gross_salary": 1800000, "basic_da": 720000, "hra_received": 360000, "rent_paid": 336000, "metro": False, "sec80c": 150000, "age": 33}, "compute")
add("d30", ["incomplete"], "I am 45 years old. Which regime should I choose?",
    {"age": 45}, "clarify", ask=["gross_salary"])
add("d31", ["casual"], "yo, 6 LPA fresher here, 23 y/o, no investments lol. do i even pay tax?",
    {"gross_salary": 600000, "age": 23}, "compute")
add("d32", ["formal"], "Gross salary: Rs. 23,45,678. Age: 52. Section 80C: Rs. 1,62,000. Section 80CCD(1B): Rs. 50,000. Section 80D (self): Rs. 21,500. Section 80D (parents, senior citizens): Rs. 38,000. Home-loan interest (self-occupied): Rs. 1,85,000.",
    {"gross_salary": 2345678, "age": 52, "sec80c": 162000, "sec80ccd1b": 50000, "sec80d_self": 21500, "sec80d_parents": 38000, "parents_senior": True, "home_loan_interest": 185000}, "compute")
add("d33", ["hinglish", "contradictory"], "Salary 10 lakh hai... nahi nahi, 12 lakh hai shayad. Age 30.",
    {"age": 30}, "clarify", ask=["gross_salary"], contradiction=True)
add("d34", ["ctc"], "My CTC is 30 LPA. Age 37, Bangalore, own house with no loan.",
    {"age": 37, "metro": False}, "clarify", ask=["gross_salary"], basis="ctc")
add("d35", ["terse"], "Chennai based, 42, gross 20 L, HRA received 4.8 L, rent 3.6 L/yr, basic 8 L. 80C 1.5 L, NPS 50k, self mediclaim 25k, parents mediclaim 50k (father 68).",
    {"metro": True, "age": 42, "gross_salary": 2000000, "hra_received": 480000, "rent_paid": 360000, "basic_da": 800000, "sec80c": 150000, "sec80ccd1b": 50000, "sec80d_self": 25000, "sec80d_parents": 50000, "parents_senior": True}, "compute")
add("d36", ["hinglish"], "Ghar ka loan hai, interest 1.8 lakh saal ka. Salary 16 lakh. Umar 39. NPS me 50 hazaar dalta hu alag se.",
    {"home_loan_interest": 180000, "gross_salary": 1600000, "age": 39, "sec80ccd1b": 50000}, "compute")
add("d37", ["incomplete"], "Salary 12L, rent 15k/month, HRA 2.4L/yr, basic 4.8L, age 31.",
    {"gross_salary": 1200000, "rent_paid": 180000, "hra_received": 240000, "basic_da": 480000, "age": 31}, "compute")
add("d38", ["incomplete"], "Salary 20L, basic 8L, HRA 4.5L, rent 50k per month, age 35, 80C 1.5L, NPS 50k, no home loan.",
    {"gross_salary": 2000000, "basic_da": 800000, "hra_received": 450000, "rent_paid": 600000, "age": 35, "sec80c": 150000, "sec80ccd1b": 50000},
    "clarify", ask=["metro"])
add("d39", ["ambiguous"], "Not sure about my exact salary, somewhere between 10 and 12 lakh. Age 28.",
    {"age": 28}, "clarify", ask=["gross_salary"], basis="ambiguous")
add("d40", ["hinglish", "terse"], "income 5 lakh, umar 24",
    {"gross_salary": 500000, "age": 24}, "compute")
add("d41", ["formal", "senior"], "I'm 62, still employed, salary 14 L. Medical insurance for me & wife Rs 45,000; for my 88-year-old mother Rs 60,000. PPF 1.5 L.",
    {"age": 62, "gross_salary": 1400000, "sec80d_self": 45000, "sec80d_parents": 60000, "parents_senior": True, "sec80c": 150000}, "compute")
add("d42", ["contradictory"], "I have no loans at all. Home loan interest last year was 1.5 lakh. Salary 11 lakh, age 34.",
    {"gross_salary": 1100000, "age": 34}, "clarify", ask=["home_loan_interest"], contradiction=True)
add("d43", ["hinglish", "incomplete"], "Package 8 LPA, Noida me rent pe rehta hu. Age 25.",
    {"gross_salary": 800000, "metro": False, "age": 25}, "compute", unq=["rent_paid", "hra_received", "basic_da"])
add("d44", ["hinglish"], "Mumbai me rehta hu, salary 50 lakh, 80C 1.5L, NPS 50k, home loan interest 2L, age 45",
    {"metro": True, "gross_salary": 5000000, "sec80c": 150000, "sec80ccd1b": 50000, "home_loan_interest": 200000, "age": 45}, "compute")
add("d45", ["formal", "high_income"], "Gross salary ₹51,00,000, age 48, no deductions, Gurgaon.",
    {"gross_salary": 5100000, "age": 48, "metro": False}, "compute")
add("d46", ["formal", "high_income"], "I earn 1.05 crore a year, 55 years old. 80C 1.5 lakh. Mediclaim for parents (both above 70) 50,000.",
    {"gross_salary": 10500000, "age": 55, "sec80c": 150000, "sec80d_parents": 50000, "parents_senior": True}, "compute")
add("d47", ["hinglish", "ambiguous"], "yaar 10 pe hu, deductions kuch nahi, age 27, kaunsa regime best?",
    {"age": 27}, "clarify", ask=["gross_salary"], basis="ambiguous")
add("d48", ["ambiguous"], "salary 80,000. age 30. no investments.",
    {"age": 30}, "clarify", ask=["gross_salary"], basis="ambiguous")
add("d49", ["formal"], "I work remotely for a startup, no HRA in my salary structure. Salary 9 lakh, rent 12k a month in Indore, age 29.",
    {"hra_received": 0, "gross_salary": 900000, "rent_paid": 144000, "metro": False, "age": 29}, "compute")
add("d50", ["hinglish", "monthly"], "Mahine ka 1.25 lakh gross, basic 50k, HRA 25k mahina, Kolkata me rent 22k mahina, LIC + PF milake 1.2 lakh saal ka, health insurance 18k saal ka, age 34.",
    {"gross_salary": 1500000, "basic_da": 600000, "hra_received": 300000, "metro": True, "rent_paid": 264000, "sec80c": 120000, "sec80d_self": 18000, "age": 34}, "compute")

if __name__ == "__main__":
    assert len(D) == 50 and len({d["id"] for d in D}) == 50
    out = Path(__file__).with_name("descriptions.json")
    out.write_text(json.dumps(D, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(D)} descriptions -> {out.name}")
