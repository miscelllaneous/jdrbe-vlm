"""Shared utilities for per-cell (model×lang×mode×seed) directory traversal."""
from __future__ import annotations

import re
from pathlib import Path

from src.data import load_answers as _load_answers
from src.scorer import compare_answers, extract_answer

CELL_RE = re.compile(
    r"^(?P<model>.+)_(?P<lang>jp|en|enjp|self)_(?P<mode>think|nothink)_seed(?P<seed>\d+)$"
)

EXCLUDE_MODELS = frozenset({
    "alibaba-qwen3.5-397b-a17b",
    "lingshu-medical-32b",
    "microsoft-phi4-rv-15b",
    "stepfun-step3-fp8",
})

REASONING_DEFAULT = frozenset({"microsoft-phi4-rv-15b-mergefix", "stepfun-step3-vl-10b"})

ADOPT_MODELS = frozenset({
    "cohere-aya-vision-8b", "lgai-exaone-4.5-33b",
    "alibaba-qwen3.5-4b", "alibaba-qwen3.5-9b", "alibaba-qwen3.5-27b",
    "alibaba-qwen3.5-35b-a3b", "alibaba-qwen3.5-122b-a10b",
    "alibaba-qwen3.5-397b-a17b-bf16-vllm",
    "alibaba-qwen3.6-27b", "alibaba-qwen3.6-35b-a3b",
    "google-gemma4-26b-a4b", "google-gemma4-31b", "google-gemma4-e4b",
    "openbmb-minicpm-v-4.5",
    "opengvlab-internvl3.5-8b", "opengvlab-internvl3.5-14b",
    "moonshot-kimi-k2.6", "stepfun-step3-vl-10b",
})

load_answers = _load_answers


def eff_mode(model: str, mode: str) -> str:
    return "think" if (model in REASONING_DEFAULT and mode == "nothink") else mode


def bh_adjust(ps: list[float]) -> list[float]:
    m = len(ps)
    if m == 0:
        return []
    idx = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    prev = 1.0
    for k in range(m - 1, -1, -1):
        i = idx[k]
        prev = min(prev, ps[i] * m / (k + 1))
        adj[i] = min(prev, 1.0)
    return adj


def score_cell(sub_dir: Path, answers: dict[tuple[int, int], str | None]) -> dict | None:
    """Score one cell (one seed). Returns counts or None if no outputs."""
    scorable = correct = ext_fail = present = 0
    for (year, num), gt in answers.items():
        f = sub_dir / str(year) / f"{num}.txt"
        if not f.exists():
            if gt is not None:
                scorable += 1
                ext_fail += 1
            continue
        present += 1
        if gt is None:
            continue
        scorable += 1
        extracted = extract_answer(f.read_text(errors="replace"))
        if extracted is None:
            ext_fail += 1
        elif compare_answers(gt, extracted):
            correct += 1
    if present == 0:
        return None
    valid = scorable - ext_fail
    return {
        "present": present,
        "scorable": scorable,
        "correct": correct,
        "ext_fail": ext_fail,
        "valid": valid,
        "accuracy": correct / scorable if scorable else 0.0,
        "valid_rate": valid / scorable if scorable else 0.0,
    }
