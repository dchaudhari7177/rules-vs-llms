"""One Gemini client for both projects, with a recorded-response cache.

Why a cache: the assignment asks that one command reproduces every number.
LLM output is not reproducible on demand (it is non-deterministic and the
free tier is rate-limited), so every real call is written to
``llm_cache/<namespace>/<key>.json`` with its prompt hash, response text,
token usage and measured latency. ``LLM_MODE`` controls behaviour:

  replay  (default) use recorded responses only; a missing one is an error
  record  use a recorded response if present, otherwise call Gemini and record it
  live    always call Gemini and overwrite the recording

Determinism runs pass ``repeat`` so ten repeats are ten separate recordings.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "llm_cache"
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

# USD per 1M tokens on the paid tier (thinking tokens bill as output). The free
# tier costs $0 but is capped; we report the paid-tier equivalent so the
# 100,000-user projection is honest. Source: ai.google.dev/gemini-api/docs/pricing
PRICING = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
}


class ReplayMiss(RuntimeError):
    """A response was needed in replay mode but none is recorded."""


def _load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int  # includes thinking tokens
    latency_ms: float
    model: str
    cached: bool

    @property
    def cost_usd(self) -> float:
        inp, out = PRICING.get(self.model, PRICING["gemini-2.5-flash"])
        return (self.input_tokens * inp + self.output_tokens * out) / 1_000_000

    def json(self) -> Any:
        text = self.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        return json.loads(text)


def _key(model: str, prompt: str, system: str, schema: Any, temperature: float, repeat: int) -> str:
    blob = json.dumps([model, system, prompt, schema, temperature, repeat], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


_last_call = [0.0]


def generate(prompt: str, *, namespace: str, system: str = "", schema: dict | None = None,
             temperature: float = 0.0, repeat: int = 0, model: str | None = None,
             min_interval_s: float | None = None, max_output_tokens: int = 8192) -> LLMResponse:
    model = model or DEFAULT_MODEL
    mode = os.environ.get("LLM_MODE", "replay")
    key = _key(model, prompt, system, schema, temperature, repeat)
    path = CACHE / namespace / f"{key}.json"
    if mode != "live" and path.exists():
        rec = json.loads(path.read_text(encoding="utf-8"))
        return LLMResponse(rec["text"], rec["input_tokens"], rec["output_tokens"], rec["latency_ms"], rec["model"], True)
    if mode == "replay":
        raise ReplayMiss(f"no recorded response for {namespace}/{key}; run with LLM_MODE=record and a GEMINI_API_KEY")

    _load_env()
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set (put it in .env)")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system or None,
        response_mime_type="application/json" if schema is not None else None,
        response_schema=schema if schema else None,
        max_output_tokens=max_output_tokens,
    )
    interval = min_interval_s if min_interval_s is not None else float(os.environ.get("LLM_MIN_INTERVAL", "6.5"))
    for attempt in range(8):
        wait = _last_call[0] + interval - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(model=model, contents=prompt, config=config)
        except Exception as exc:  # 429 / 503 from the free tier: back off and retry
            msg = str(exc)
            if any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "INTERNAL")) and attempt < 7:
                time.sleep(min(90, 10 * 2 ** attempt))
                continue
            raise
        latency = (time.perf_counter() - t0) * 1000
        usage = resp.usage_metadata
        out_tokens = (usage.candidates_token_count or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
        rec = {"model": model, "namespace": namespace, "key": key, "repeat": repeat, "temperature": temperature,
               "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "text": resp.text or "",
               "input_tokens": usage.prompt_token_count or 0, "output_tokens": out_tokens,
               "latency_ms": round(latency, 1), "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
        return LLMResponse(rec["text"], rec["input_tokens"], out_tokens, rec["latency_ms"], model, False)
    raise RuntimeError("Gemini call failed after retries")
