"""LLM extractor: Gemini turns free text into the same ``Extraction`` the regex parser produces.

The model only *extracts* stated facts and flags (take-home/CTC, contradiction,
out of scope, mentioned-without-amount). Whether to compute or ask is decided
by the deterministic policy in ``policy.py``. For comparison the model is also
asked for its own compute/ask judgement (``llm_action``); ``evaluate_parser``
scores that "LLM decides everything" variant separately.
"""

from __future__ import annotations

from common.llm import generate
from project_a.parser.policy import Extraction

FIELDS = ["gross_salary", "age", "basic_da", "hra_received", "rent_paid", "sec80c", "sec80ccd1b", "sec80d_self",
          "sec80d_parents", "home_loan_interest"]
_int = {"type": "integer", "nullable": True}
_bool = {"type": "boolean", "nullable": True}

SCHEMA = {
    "type": "object",
    "properties": {
        **{f: _int for f in FIELDS},
        "metro": _bool,
        "parents_senior": _bool,
        "unquantified": {"type": "array", "items": {"type": "string", "enum": FIELDS[1:]}},
        "salary_basis": {"type": "string", "enum": ["gross", "ctc", "take_home", "ambiguous"]},
        "contradiction": {"type": "boolean"},
        "contradiction_note": {"type": "string"},
        "out_of_scope": {"type": "boolean"},
        "age_band": {"type": "string", "enum": ["none", "senior", "super_senior"]},
        "llm_action": {"type": "string", "enum": ["compute", "clarify", "out_of_scope"]},
        "llm_question": {"type": "string"},
    },
    "required": FIELDS + ["metro", "parents_senior", "unquantified", "salary_basis", "contradiction",
                          "out_of_scope", "age_band", "llm_action"],
}

SYSTEM = ("You extract facts for an Indian salary income-tax calculator from what a user wrote. "
          "Users write in English, Hindi-English (Hinglish), with typos, monthly or yearly figures. "
          "Extract ONLY what is stated; never guess a number that is not given.")

PROMPT = """User message:
\"\"\"{text}\"\"\"

Return the facts as JSON. Rules:
- All amounts are ANNUAL rupees as integers. 1 lakh = 100000, 1 crore = 10000000, 1k = 1000, "hazaar" = 1000,
  "LPA"/"L"/"lakh per annum" = lakh per year. A per-month amount ("per month", "a month", "mahina", "mahine ka")
  is multiplied by 12. "saal ka" means per year.
- gross_salary: total gross salary per year. Put null if not stated, if only CTC or only take-home/in-hand pay is
  given, or if the figure is ambiguous (no unit, unclear period, a range, or the user is unsure).
- salary_basis: "gross" if a gross/total salary or a plain salary/LPA/package figure is given; "ctc" if the figure
  is explicitly called CTC; "take_home" if only in-hand/take-home pay is given; "ambiguous" if the salary figure has
  no unit or period, is a range, or the user is unsure. If no salary is mentioned at all use "gross".
- age: the taxpayer's age if a number is given, else null. age_band: "senior" if they call themselves a senior
  citizen without an exact age, "super_senior" for 80+ without an exact age, else "none".
- basic_da: basic pay (+DA) per year. hra_received: HRA received per year (0 if they say they get no HRA).
  rent_paid: rent paid per year (0 if they say they pay no rent).
- metro: true if they live in Delhi, Mumbai, Kolkata or Chennai; false if they name any other city
  (Bengaluru, Pune, Hyderabad, Noida, Gurgaon, ...); null if no city is named.
- sec80c: 80C investments (PPF, ELSS, LIC, EPF/PF, tuition fees...). "80C full"/"maxed" = 150000.
  sec80ccd1b: own NPS contribution ("maxed" = 50000). sec80d_self: health insurance for self/spouse/children.
  sec80d_parents: health insurance for parents. parents_senior: true if a parent is 60 or older, null if unknown.
  home_loan_interest: interest on a home loan for the house they live in. Use 0 when the user explicitly says
  they have none ("no investments", "no loan"); null when not mentioned.
- unquantified: fields the user MENTIONS having but gives no amount for (e.g. "I pay rent" -> rent_paid,
  hra_received, basic_da if HRA/basic are not given; "I have a home loan" -> home_loan_interest).
- contradiction: true if the message states conflicting facts (two different salaries, "no rent" and a rent
  amount, an age that conflicts with "senior citizen", "no loans" and loan interest...). Explain in contradiction_note.
- out_of_scope: true if they also have income other than salary (capital gains/shares, business, freelancing,
  rental income, etc.).
- llm_action / llm_question: your own judgement - "compute" if there is enough information to compute the tax
  exactly, "clarify" (with the question to ask) if not, "out_of_scope" if other income is involved."""


def parse(text: str, repeat: int = 0, model: str | None = None) -> Extraction:
    resp = generate(PROMPT.format(text=text), namespace="a_parser", system=SYSTEM, schema=SCHEMA,
                    temperature=0.0, repeat=repeat, model=model)
    data = resp.json()
    fields = {k: data.get(k) for k in FIELDS + ["metro", "parents_senior"] if data.get(k) is not None}
    ex = Extraction(
        fields=fields,
        unquantified=[u for u in data.get("unquantified", []) if fields.get(u) is None],
        salary_basis=data.get("salary_basis", "gross"),
        contradiction=bool(data.get("contradiction")),
        contradiction_note=data.get("contradiction_note", ""),
        out_of_scope=bool(data.get("out_of_scope")),
        age_band=None if data.get("age_band") in (None, "none") else data["age_band"],
    )
    ex.llm_action = data.get("llm_action")  # type: ignore[attr-defined]
    ex.llm_question = data.get("llm_question", "")  # type: ignore[attr-defined]
    ex.meta = {"latency_ms": resp.latency_ms, "input_tokens": resp.input_tokens,  # type: ignore[attr-defined]
               "output_tokens": resp.output_tokens, "cost_usd": resp.cost_usd, "cached": resp.cached}
    return ex
