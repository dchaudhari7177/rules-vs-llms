"""Common detector interface so every family is measured the same way."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Result:
    batch_alert: bool
    row_flags: pd.Series | None = None  # aligned to the batch index; None for batch-only detectors
    alerts: list[str] = field(default_factory=list)  # human-readable explanations
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    llm_latency_ms: float = 0.0


class Detector:
    problem: str = ""
    family: str = ""  # rule | stat | llm
    name: str = ""

    def fit(self, ref: pd.DataFrame, lookups: dict) -> "Detector":
        return self

    def detect(self, batch: pd.DataFrame) -> Result:
        raise NotImplementedError


def flags_result(flags: pd.Series, make_msg, max_alerts: int = 5) -> Result:
    """Turn a row mask into a Result with one explanation per flagged row (first few)."""
    flags = flags.fillna(False).astype(bool)
    idx = list(flags[flags].index)
    alerts = [make_msg(i) for i in idx[:max_alerts]]
    if len(idx) > max_alerts:
        alerts.append(f"... and {len(idx) - max_alerts} more rows")
    return Result(batch_alert=bool(idx), row_flags=flags, alerts=alerts)
