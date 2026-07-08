from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class QuestionResult:
    year: int
    num: int
    ground_truth: str | None  # None = NA
    extracted: str | None  # None = extraction failed
    correct: bool | None  # None = NA or extraction failed


_FALLBACK_LETTER_RE = re.compile(
    r"^\s*([a-e])(?![a-z])(?:[\s,.\-:]+([a-e])(?![a-z]))?",
    re.IGNORECASE,
)

# GLM-4.5V / GLM-4.6V wrap their final answer in these special tokens.
_BOX_RE = re.compile(r"<\|begin_of_box\|>(.*?)<\|end_of_box\|>", re.DOTALL)

# <answer>...</answer> tag (Nemotron jp_think pattern)
_ANSWER_TAG_RE = re.compile(
    r"<answer>\s*\**\s*([a-e])(?![a-z])(?:[,\s、と]+\**?\s*([a-e])(?![a-z]))?\s*\**\s*</answer>",
    re.IGNORECASE,
)

# "The correct answer(s) is/are <bold?>X<bold?>" / "正答[:：]X" patterns
_NL_ANSWER_RES = [
    re.compile(
        r"correct\s+answers?\s+(?:is|are)\s+\**\s*([a-e])(?![a-z])"
        r"(?:[,\s]+(?:and\s+)?\**?\s*([a-e])(?![a-z]))?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:正答|正解|答え|解答)\s*(?:は|：|:)\s*\**\s*([a-e])(?![a-z])"
        r"(?:[,\s、と]+\**?\s*([a-e])(?![a-z]))?",
        re.IGNORECASE,
    ),
]


def _format_pair(first: str, second: str | None) -> str:
    if second:
        return f"{first.lower()},{second.lower()}"
    return first.lower()


def extract_answer(text: str) -> str | None:
    """Extract answer from model output.

    Priority (early hits win):
      1. ``ANSWER: x`` (canonical, scanned line by line in reverse).
      1b. GLM ``<|begin_of_box|>x<|end_of_box|>`` answer marker (GLM-4.5V/4.6V).
      2. ``<answer>x</answer>`` tag (Nemotron Omni jp_think output).
      3. Letter immediately after the last ``</think>`` tag.
      4. Natural-language patterns: ``the correct answer is X`` / ``正答: X``.
      5. Whole-text leading letter (when output is a short bare ``e`` / ``e\\tlabel``).
    """
    # 1. ANSWER:
    for line in reversed(text.strip().split("\n")):
        line = line.replace("*", "").replace("#", "").strip()
        idx = line.upper().find("ANSWER:")
        if idx != -1:
            after = line[idx + len("ANSWER:"):]
            # IGNORECASE first letter so uppercase finals ("ANSWER: C") are
            # caught. The 2nd answer is allowed ONLY after a comma: a bare
            # space-separated capital would otherwise greedily grab the
            # initial of a trailing diagnosis label, as some models emit
            # "ANSWER: <letter> <label>" ("ANSWER: c <label>" -> "c", NOT "c<initial>").
            m = re.search(r"([a-e])(?:\s*,\s*([a-e]))?", after, re.IGNORECASE)
            if m:
                second = m.group(2)
                return (m.group(1) + ("," + second if second else "")).lower()

    # 1b. GLM <|begin_of_box|>...<|end_of_box|>. The model wraps its final
    #     answer in these special tokens; the inner payload may be a bare
    #     letter ("e", "a, b") or carry an "ANSWER:" prefix. Last box wins.
    boxes = _BOX_RE.findall(text)
    if boxes:
        inner = boxes[-1].replace("*", "").strip()
        idx = inner.upper().find("ANSWER:")
        if idx != -1:
            inner = inner[idx + len("ANSWER:"):].strip()
        m = _FALLBACK_LETTER_RE.match(inner)
        if m:
            return _format_pair(m.group(1), m.group(2))

    # 2. <answer>...</answer>
    m = _ANSWER_TAG_RE.search(text)
    if m:
        return _format_pair(m.group(1), m.group(2))

    # 3. </think>X
    end_think = text.rfind("</think>")
    if end_think != -1:
        tail = text[end_think + len("</think>"):].strip()
        m = _FALLBACK_LETTER_RE.match(tail)
        if m:
            return _format_pair(m.group(1), m.group(2))

    # 4. natural language phrases
    for pat in _NL_ANSWER_RES:
        m = pat.search(text)
        if m:
            return _format_pair(m.group(1), m.group(2))

    # 5. short leading-letter fallback (extended threshold)
    stripped = text.strip()
    if 1 <= len(stripped) <= 200:
        m = _FALLBACK_LETTER_RE.match(stripped)
        if m:
            return _format_pair(m.group(1), m.group(2))

    return None


def compare_answers(ground_truth: str, extracted: str) -> bool:
    """Compare answers, treating order of multiple answers as irrelevant."""
    gt_set = set(ground_truth.replace(" ", "").split(","))
    ex_set = set(extracted.replace(" ", "").split(","))
    return gt_set == ex_set


def score_results(results: list[QuestionResult]) -> dict:
    """Compute scoring summary from a list of QuestionResults."""
    total = len(results)
    scorable = [r for r in results if r.ground_truth is not None]
    correct = sum(1 for r in scorable if r.correct is True)
    extraction_failures = sum(1 for r in scorable if r.extracted is None)

    per_year: dict[int, dict] = {}
    for r in results:
        if r.year not in per_year:
            per_year[r.year] = {"total": 0, "scorable": 0, "correct": 0}
        per_year[r.year]["total"] += 1
        if r.ground_truth is not None:
            per_year[r.year]["scorable"] += 1
            if r.correct is True:
                per_year[r.year]["correct"] += 1

    for year_data in per_year.values():
        s = year_data["scorable"]
        year_data["accuracy"] = year_data["correct"] / s if s > 0 else 0.0

    scorable_count = len(scorable)
    return {
        "total": total,
        "scorable": scorable_count,
        "correct": correct,
        "accuracy": correct / scorable_count if scorable_count > 0 else 0.0,
        "extraction_failures": extraction_failures,
        "per_year": per_year,
    }
