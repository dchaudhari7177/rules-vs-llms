"""Regex/keyword extractor: the all-rules baseline for plain-language input.

Splits the text into clauses, finds amounts (₹1,50,000 / 12 lakh / 1.5L /
16lpa / 95k / 1.2 crore / 50 hazaar, per month or per year) and attaches each
amount to the field whose keyword appears in the same clause. It is fast,
free and deterministic; the evaluation shows where it breaks (Hinglish word
order, numbers far from their keyword, implicit facts).
"""

from __future__ import annotations

import re

from project_a.parser.policy import Extraction

METROS = ("delhi", "new delhi", "mumbai", "bombay", "kolkata", "calcutta", "chennai", "madras")
NON_METROS = ("bengaluru", "bangalore", "pune", "hyderabad", "noida", "gurgaon", "gurugram", "indore", "ahmedabad",
              "jaipur", "lucknow", "kochi", "chandigarh", "nagpur", "surat", "bhopal", "coimbatore")

UNIT = {"cr": 10_000_000, "crore": 10_000_000, "crores": 10_000_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000,
        "l": 100_000, "lpa": 100_000, "k": 1_000, "thousand": 1_000, "hazaar": 1_000, "hazar": 1_000, "hajar": 1_000}
AMOUNT = re.compile(
    r"(?:₹|rs\.?|inr)?\s*(\d[\d,]*(?:\.\d+)?)\s*(crores?|cr|lakhs?|lac|lpa|l|k|thousand|hazaa?r|hajar)?\b"
    r"(\s*(?:per month|a month|/month|/mo|monthly|pm|p\.m\.|mahina|mahine|mahina ka|per mahina))?", re.I)
MONTHLY_CLAUSE = re.compile(r"\b(per month|a month|/month|monthly|mahina|mahine|mahine ka|month)\b", re.I)

FIELD_KEYWORDS = [  # order matters: first match in a clause wins
    ("sec80d_parents", r"(parent|mother|father|mom|dad).*(insur|mediclaim|policy|health)|(insur|mediclaim|policy|health).*(parent|mother|father)"),
    ("sec80d_self", r"health insurance|mediclaim|medical insurance|health cover|80d"),
    ("home_loan_interest", r"home[- ]?loan|housing loan|ghar ka loan|loan.*interest|interest.*loan"),
    ("sec80ccd1b", r"\bnps\b|80ccd"),
    ("sec80c", r"80c\b|\bppf\b|\belss\b|\blic\b|\bepf\b|\bpf\b|provident"),
    ("basic_da", r"\bbasic\b"),
    ("hra_received", r"\bhra\b"),
    ("rent_paid", r"\brent\b"),
    ("gross_salary", r"salary|salry|earn|income|package|gross|ctc|lpa|per annum|p\.a\.|in-hand|in hand|take home|\bmake\b"),
]
OUT_OF_SCOPE = re.compile(r"shares|stocks|capital gain|freelanc|business income|rental income|from a flat|crypto", re.I)


YEARLY_CLAUSE = re.compile(r"saal|year|annum|p\.a|/yr|yearly", re.I)


def _amounts(clause: str, sentence_monthly: bool = False) -> list[int]:
    out = []
    for m in AMOUNT.finditer(clause):
        num, unit, monthly = m.group(1), (m.group(2) or "").lower(), m.group(3)
        try:
            value = float(num.replace(",", ""))
        except ValueError:
            continue
        if not unit and value < 100 and not re.search(r"lakh|lpa|crore", clause, re.I):
            continue  # ages, percentages, section numbers
        value *= UNIT.get(unit, 1)
        clause_monthly = MONTHLY_CLAUSE.search(clause) and not YEARLY_CLAUSE.search(clause)
        if monthly or clause_monthly or (sentence_monthly and not YEARLY_CLAUSE.search(clause)):
            value *= 12
        out.append(int(round(value)))
    return out


def parse(text: str) -> Extraction:
    ex = Extraction()
    text = re.sub(r"\b(rs|inr)\.", r"\1 ", text, flags=re.I)  # "Rs." is not a sentence end
    low = text.lower()
    f = ex.fields

    if OUT_OF_SCOPE.search(low):
        ex.out_of_scope = True

    age = re.search(r"\b(?:age|aged|umar|i'?m|i am)\s*:?\s*(\d{2})\b|\b(\d{2})[- ]?\s*(?:years?|yrs|y/o|year[- ]old)", low)
    if age:
        f["age"] = int(age.group(1) or age.group(2))
    if re.search(r"super senior", low):
        ex.age_band = "super_senior"
    elif re.search(r"senior citizen", low) and not re.search(r"parent|mother|father", low):
        ex.age_band = "senior"
        if f.get("age") is not None and f["age"] < 60:
            ex.contradiction, ex.contradiction_note = True, "age below 60 but described as a senior citizen"

    for city in METROS:
        if re.search(rf"\b{city}\b", low):
            f["metro"] = True
    for city in NON_METROS:
        if re.search(rf"\b{city}\b", low):
            f["metro"] = False

    if re.search(r"parents?.*(60\+|senior|above [67]\d|\b[6-9]\d\b)|(mother|father)\D{0,20}\b([6-9]\d)\b|\b([6-9]\d)[- ]year[- ]old (mother|father)", low):
        f["parents_senior"] = True

    salary_values = []
    clauses = []  # (clause, the sentence opens with a per-month marker)
    for sentence in re.split(r"(?<!\d)\.|\.(?!\d)|[;\n!?]", text):
        parts = re.split(r",(?!\d)|\band\b|\baur\b|\bplus\b|\bbut\b|—|–| - ", sentence)
        lead_monthly = bool(parts and MONTHLY_CLAUSE.search(parts[0]) and not YEARLY_CLAUSE.search(parts[0]))
        clauses += [(p, lead_monthly) for p in parts]
    for clause, sentence_monthly in clauses:
        cl = clause.lower()
        for name, pattern in FIELD_KEYWORDS:
            if not re.search(pattern, cl):
                continue
            amounts = _amounts(clause, sentence_monthly)
            negated = re.search(r"\bno\b|\bnahi\b|\bnone\b|\bwithout\b", cl)
            full = re.search(r"\bfull\b|\bmax", cl)
            if name == "gross_salary":
                if re.search(r"in-hand|in hand|take home", cl) and not re.search(r"gross", cl):
                    ex.salary_basis = "take_home" if ex.salary_basis == "gross" else ex.salary_basis
                    break
                if "ctc" in cl:
                    ex.salary_basis = "ctc"
                salary_values += amounts
            elif amounts:
                f[name] = amounts[0]
            elif negated:
                f[name] = 0
            elif full and name in ("sec80c", "sec80ccd1b"):
                f[name] = 150000 if name == "sec80c" else 50000
            elif name not in f:
                ex.unquantified.append(name)
            break

    # "max out 80C and NPS" splits on "and": the NPS clause has no 'max' of its own.
    if re.search(r"max(?:ed)? out 80c and nps|80c (?:and|&) nps (?:full|maxed)", low):
        f.setdefault("sec80c", 150000)
        f["sec80ccd1b"] = 50000
        if "sec80ccd1b" in ex.unquantified:
            ex.unquantified.remove("sec80ccd1b")

    distinct = sorted(set(salary_values))
    if len(distinct) == 1:
        f["gross_salary"] = distinct[0]
    elif len(distinct) > 1:
        ex.contradiction, ex.contradiction_note = True, f"several salary figures: {distinct}"
    if re.search(r"between \S+ and|somewhere|shayad|not sure", low):
        ex.salary_basis = "ambiguous"
        f.pop("gross_salary", None)
    if f.get("gross_salary") is not None and f["gross_salary"] < 100000 and ex.salary_basis == "gross":
        ex.salary_basis = "ambiguous"  # e.g. "salary 80,000" - per month or per year?

    for name in ("rent_paid", "home_loan_interest"):
        if re.search(rf"no {name.split('_')[0]}\b|no loans?\b", low) and f.get(name):
            ex.contradiction, ex.contradiction_note = True, f"says no {name.split('_')[0]} but gives an amount"
    ex.unquantified = sorted(set(u for u in ex.unquantified if f.get(u) is None))
    if "rent_paid" in ex.unquantified and "hra_received" in ex.unquantified:
        ex.unquantified = sorted(set(ex.unquantified) | {"basic_da"})
    return ex
