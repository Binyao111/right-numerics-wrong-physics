"""Extract the solver code from a model response."""
from __future__ import annotations

import re

_FENCE = re.compile(r"```[ \t]*(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>")[-1]
    if "<think>" in text:  # unterminated reasoning: no answer was produced
        return ""
    return text


def extract_code(text: str) -> str | None:
    body = strip_thinking(text)
    blocks = _FENCE.findall(body)
    with_solve = [b for b in blocks if re.search(r"def\s+solve\s*\(", b)]
    if with_solve:
        return with_solve[-1].strip() + "\n"
    if not blocks:
        # unterminated fence (e.g. truncated) or bare code
        m = re.search(r"```[ \t]*(?:python|py)?[ \t]*\n(.*)$", body, re.S)
        cand = m.group(1) if m else body
        if re.search(r"def\s+solve\s*\(", cand):
            return cand.strip() + "\n"
    return None
