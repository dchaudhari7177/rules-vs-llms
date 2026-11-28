"""Shared helpers for the report: results directory and AUTO-block replacement in markdown."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def fill(md_path: Path, blocks: dict[str, str]) -> None:
    """Replace <!-- AUTO:name --> ... <!-- /AUTO:name --> sections with fresh content."""
    text = md_path.read_text(encoding="utf-8")
    for name, body in blocks.items():
        pat = re.compile(rf"(<!-- AUTO:{name} -->)(.*?)(<!-- /AUTO:{name} -->)", re.S)
        if not pat.search(text):
            raise KeyError(f"{md_path.name} has no AUTO block {name!r}")
        text = pat.sub(lambda m: f"{m.group(1)}\n{body.strip()}\n{m.group(3)}", text)
    md_path.write_text(text, encoding="utf-8")


def table(rows: list[dict], cols: list[tuple[str, str]], fmt: dict | None = None) -> str:
    fmt = fmt or {}
    head = "| " + " | ".join(h for _, h in cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    lines = []
    for r in rows:
        cells = []
        for key, _ in cols:
            v = r.get(key)
            f = fmt.get(key)
            if v is None:
                cells.append("–")
            elif f:
                cells.append(f(v))
            elif isinstance(v, float):
                cells.append(f"{v:.3g}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(lines)
