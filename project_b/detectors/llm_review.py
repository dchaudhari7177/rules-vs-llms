"""Family (c): LLM review, per row (in chunks) and on batch samples.

Row review: rows are sent as JSON lines (numbers stay numbers, strings stay
quoted, so a type change is visible) in chunks of CHUNK rows, with one generic
prompt that describes all 12 problem types. The model returns the row ids it
thinks are bad, a problem type and an explanation.

Batch review: the model sees the reference column list, a few reference rows,
and a sample of the new batch (first, middle and last rows) and lists
batch-level problems.

Calls go through common.llm, so results replay from llm_cache/ without the API.
"""

from __future__ import annotations

import json
import math

import pandas as pd

from common.llm import generate
from project_b.injector import PROBLEMS

CHUNK = 40
ROW_COLS = ["unique_key", "created_date", "closed_date", "agency", "complaint_type", "descriptor", "status",
            "resolution_description", "incident_zip", "borough", "incident_address", "latitude", "longitude"]
NAMES = list(PROBLEMS.values())

DEFINITIONS = """Problem types:
- renamed_or_dropped_column: a column expected in the schema is missing or appears under a different name
- column_type_change: a value has the wrong type, e.g. a number delivered as a quoted string
- date_format_switch: timestamps change format part-way through the data (e.g. ISO to MM/DD/YYYY)
- lat_lon_swapped: latitude and longitude are swapped (NYC latitude is ~40.5-40.9, longitude ~-74.3 to -73.7)
- exact_duplicates: a row identical to another row, including unique_key
- near_duplicates: the same request twice with a different unique_key and a slightly altered time or text
- null_spike_one_agency: one agency's rows suddenly have a field missing far more than usual
- closed_before_created: closed_date earlier than created_date
- zip_borough_mismatch: incident_zip is not in the stated borough
- complaint_descriptor_mismatch: descriptor does not fit the complaint_type
- resolution_contradicts_status: resolution_description says the work is finished while status is open, or says
  nothing has happened yet while status is Closed
- pii_in_free_text: a person's phone number, email address or name inside a free-text field (agency hotlines like
  311 or 1-800 numbers are not personal data)"""

ROW_SCHEMA = {
    "type": "object",
    "properties": {"issues": {"type": "array", "items": {"type": "object", "properties": {
        "row_id": {"type": "integer"}, "problem": {"type": "string", "enum": NAMES},
        "explanation": {"type": "string"}}, "required": ["row_id", "problem", "explanation"]}}},
    "required": ["issues"],
}
BATCH_SCHEMA = {
    "type": "object",
    "properties": {"issues": {"type": "array", "items": {"type": "object", "properties": {
        "problem": {"type": "string", "enum": NAMES}, "explanation": {"type": "string"},
        "row_ids": {"type": "array", "items": {"type": "integer"}}}, "required": ["problem", "explanation"]}}},
    "required": ["issues"],
}
SYSTEM = ("You are a meticulous data-quality reviewer for NYC 311 service-request data feeding a finance "
          "dashboard. Flag only clear problems; false alarms are costly.")


def _jsonable(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, str):
        return v[:300]
    if hasattr(v, "item"):
        return v.item()
    return v


def rows_to_lines(df: pd.DataFrame, ids) -> str:
    cols = [c for c in df.columns if c in ROW_COLS or c not in ROW_COLS and c.lower().replace(" ", "_") in ROW_COLS]
    lines = []
    for rid in ids:
        rec = {"row_id": int(rid)}
        rec.update({c: _jsonable(df.at[rid, c]) for c in cols})
        lines.append(json.dumps(rec, ensure_ascii=False))
    return "\n".join(lines)


def review_rows(df: pd.DataFrame, ids, tag: str, model: str | None = None):
    prompt = (f"{DEFINITIONS}\n\nReview each row below (one JSON object per line). List every row that has one of "
              f"these problems, with the problem type and a one-sentence explanation naming the field and value. "
              f"Return an empty list if none.\n\nROWS\n{rows_to_lines(df, ids)}")
    resp = generate(prompt, namespace=f"b_llm_rows/{tag}", system=SYSTEM, schema=ROW_SCHEMA, temperature=0.0,
                    model=model)
    try:
        issues = resp.json().get("issues", [])
    except (json.JSONDecodeError, ValueError):
        issues = []
    return issues, resp


def review_batch(batch: pd.DataFrame, ref: pd.DataFrame, tag: str, model: str | None = None, n_rows: int = 30):
    n = len(batch)
    take = sorted(set(list(range(0, 10)) + list(range(n // 2 - 5, n // 2 + 5)) + list(range(n - 10, n))))[:n_rows]
    ref_lines = rows_to_lines(ref.reset_index(drop=True), range(5))
    null_by_agency = (batch.isna().groupby(batch["agency"]).mean().round(2) if "agency" in batch.columns
                      else batch.isna().mean().round(2).to_frame("all").T)
    prompt = (f"{DEFINITIONS}\n\nYesterday's batch (reference) had these columns: {list(ref.columns)}\n"
              f"Five reference rows:\n{ref_lines}\n\nToday's batch has {n} rows and columns: {list(batch.columns)}\n"
              f"Python types of today's latitude values: "
              f"{batch['latitude'].map(lambda v: type(v).__name__).value_counts().to_dict() if 'latitude' in batch.columns else 'n/a'}\n"
              f"Share of missing values by agency (today):\n{null_by_agency.to_string()}\n\n"
              f"Sample of today's rows (first, middle and last):\n{rows_to_lines(batch, take)}\n\n"
              f"List the data-quality problems in TODAY's batch as a whole. Return an empty list if it looks fine.")
    resp = generate(prompt, namespace=f"b_llm_batch/{tag}", system=SYSTEM, schema=BATCH_SCHEMA, temperature=0.0,
                    model=model)
    try:
        issues = resp.json().get("issues", [])
    except (json.JSONDecodeError, ValueError):
        issues = []
    return issues, resp
