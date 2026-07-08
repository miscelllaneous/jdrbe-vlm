"""Analyze model outputs: accuracy, token counts, per-year breakdown.

Usage:
    uv run python -m src analyze                     # all models → results/
    uv run python -m src analyze outputs/Model/vision  # single model
    uv run python -m src analyze --tokenizer Qwen/Qwen3.5-27B
    uv run python -m src analyze --config config/model.yaml
"""

from __future__ import annotations

import csv
import os
import statistics
from dataclasses import dataclass
from pathlib import Path

from src.data import load_answers
from src.paths import ANSWERS_CSV, OUTPUTS_DIR
from src.scorer import compare_answers, extract_answer


@dataclass
class OutputStats:
    year: int
    num: int
    ground_truth: str | None
    extracted: str | None
    correct: bool | None
    char_count: int
    token_count: int | None = None
    think_char_count: int = 0
    think_token_count: int | None = None
    post_char_count: int = 0
    post_token_count: int | None = None


def split_think(text: str) -> tuple[str, str]:
    """Split text into (think_segment, post_segment).

    Three cases:
    1. Standard ``<think>...</think>...`` — both tags present
    2. Truncated ``<think>...`` — open only (max_tokens cut the close tag)
    3. Chat-template prepended ``...</think>...`` — close only. Common for
       qwen3.6, kimi-k2.6, minicpm-v-4.5, step3-vl-10b, exaone-4.5; the model
       starts mid-reasoning because ``<think>`` was injected by the template.
    """
    open_tag = "<think>"
    close_tag = "</think>"
    open_idx = text.find(open_tag)
    close_idx = text.find(close_tag)

    if open_idx >= 0 and (close_idx < 0 or open_idx < close_idx):
        after_open = open_idx + len(open_tag)
        if close_idx < 0:
            return text[after_open:], ""
        return text[after_open:close_idx], text[close_idx + len(close_tag) :]

    if close_idx >= 0:
        return text[:close_idx], text[close_idx + len(close_tag) :]

    return "", text


def collect_stats(
    output_dir: Path,
    answers: dict[tuple[int, int], str | None],
    tokenizer=None,
) -> list[OutputStats]:
    """Collect per-question stats from output files."""
    results = []
    for (year, num), answer in sorted(answers.items()):
        out_path = output_dir / str(year) / f"{num}.txt"
        if not out_path.exists():
            for sub in output_dir.iterdir():
                if sub.is_dir():
                    candidate = sub / str(year) / f"{num}.txt"
                    if candidate.exists():
                        out_path = candidate
                        break
        if not out_path.exists():
            results.append(
                OutputStats(
                    year=year,
                    num=num,
                    ground_truth=answer,
                    extracted=None,
                    correct=False if answer is not None else None,
                    char_count=0,
                    token_count=0 if tokenizer is not None else None,
                    think_char_count=0,
                    think_token_count=0 if tokenizer is not None else None,
                    post_char_count=0,
                    post_token_count=0 if tokenizer is not None else None,
                )
            )
            continue

        text = out_path.read_text()
        extracted = extract_answer(text)
        correct = None
        if answer is not None and extracted is not None:
            correct = compare_answers(answer, extracted)

        think_text, post_text = split_think(text)

        token_count = None
        think_token_count = None
        post_token_count = None
        if tokenizer is not None:
            token_count = len(tokenizer.encode(text))
            think_token_count = len(tokenizer.encode(think_text)) if think_text else 0
            post_token_count = len(tokenizer.encode(post_text)) if post_text else 0

        results.append(
            OutputStats(
                year=year,
                num=num,
                ground_truth=answer,
                extracted=extracted,
                correct=correct,
                char_count=len(text),
                token_count=token_count,
                think_char_count=len(think_text),
                think_token_count=think_token_count,
                post_char_count=len(post_text),
                post_token_count=post_token_count,
            )
        )
    return results


def _safe_stdev(values: list[int | float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _summarize(stats: list[OutputStats], use_tokens: bool) -> dict:
    """Build a summary dict from stats."""
    get_val = (lambda s: s.token_count) if use_tokens else (lambda s: s.char_count)
    get_think = (
        (lambda s: s.think_token_count)
        if use_tokens
        else (lambda s: s.think_char_count)
    )
    get_post = (
        (lambda s: s.post_token_count) if use_tokens else (lambda s: s.post_char_count)
    )
    scorable = [s for s in stats if s.ground_truth is not None]
    correct = [s for s in scorable if s.correct is True]
    wrong = [s for s in scorable if s.correct is False]
    ext_fail = [s for s in scorable if s.extracted is None]
    n_scorable = len(scorable)

    all_vals = [get_val(s) for s in stats if get_val(s) is not None]
    correct_vals = [get_val(s) for s in correct if get_val(s) is not None]
    wrong_vals = [get_val(s) for s in wrong if get_val(s) is not None]
    think_vals = [get_think(s) for s in stats if get_think(s) is not None]
    post_vals = [get_post(s) for s in stats if get_post(s) is not None]
    has_think = any(v > 0 for v in think_vals)

    per_year = {}
    for y in sorted(set(s.year for s in stats)):
        y_scorable = [s for s in scorable if s.year == y]
        y_correct = sum(1 for s in y_scorable if s.correct is True)
        y_n = len(y_scorable)
        per_year[y] = {
            "correct": y_correct,
            "scorable": y_n,
            "accuracy": y_correct / y_n if y_n else 0,
        }

    return {
        "total": len(stats),
        "scorable": n_scorable,
        "correct": len(correct),
        "accuracy": len(correct) / n_scorable if n_scorable else 0,
        "ext_fail": len(ext_fail),
        "per_year": per_year,
        "unit": "tok" if use_tokens else "chr",
        "mean_all": statistics.mean(all_vals) if all_vals else 0,
        "median_all": statistics.median(all_vals) if all_vals else 0,
        "stdev_all": _safe_stdev(all_vals) if all_vals else 0,
        "mean_correct": statistics.mean(correct_vals) if correct_vals else 0,
        "median_correct": statistics.median(correct_vals) if correct_vals else 0,
        "stdev_correct": _safe_stdev(correct_vals) if correct_vals else 0,
        "mean_wrong": statistics.mean(wrong_vals) if wrong_vals else 0,
        "median_wrong": statistics.median(wrong_vals) if wrong_vals else 0,
        "stdev_wrong": _safe_stdev(wrong_vals) if wrong_vals else 0,
        "has_think": has_think,
        "mean_think": statistics.mean(think_vals) if think_vals else 0,
        "median_think": statistics.median(think_vals) if think_vals else 0,
        "stdev_think": _safe_stdev(think_vals) if think_vals else 0,
        "mean_post": statistics.mean(post_vals) if post_vals else 0,
        "median_post": statistics.median(post_vals) if post_vals else 0,
        "stdev_post": _safe_stdev(post_vals) if post_vals else 0,
    }


def print_report(model_name: str, summary: dict) -> None:
    """Print a detailed report for a single model."""
    s = summary
    print(f"\n{'=' * 60}")
    print(f"  {model_name}")
    print(f"{'=' * 60}")
    print(f"  Accuracy: {s['correct']}/{s['scorable']} ({s['accuracy']:.1%})")
    for y, yd in sorted(s["per_year"].items()):
        print(f"    {y}: {yd['correct']}/{yd['scorable']} ({yd['accuracy']:.1%})")
    if s["ext_fail"]:
        print(f"  Extraction failures: {s['ext_fail']}")

    unit = "tokens" if s["unit"] == "tok" else "chars"
    print(f"\n  Output {unit}:")
    print(
        f"    All     mean={s['mean_all']:,.0f}  median={s['median_all']:,.0f}  stdev={s['stdev_all']:,.0f}"
    )
    if s["mean_correct"]:
        print(
            f"    Correct mean={s['mean_correct']:,.0f}  median={s['median_correct']:,.0f}  stdev={s['stdev_correct']:,.0f}"
        )
    if s["mean_wrong"]:
        print(
            f"    Wrong   mean={s['mean_wrong']:,.0f}  median={s['median_wrong']:,.0f}  stdev={s['stdev_wrong']:,.0f}"
        )
    if s["has_think"]:
        print(
            f"    Think   mean={s['mean_think']:,.0f}  median={s['median_think']:,.0f}  stdev={s['stdev_think']:,.0f}"
        )
        print(
            f"    Post    mean={s['mean_post']:,.0f}  median={s['median_post']:,.0f}  stdev={s['stdev_post']:,.0f}"
        )


def _process_one_cell(args: tuple) -> tuple[dict | None, list[dict]]:
    """Process a single (model_dir, mode_dir) cell. Designed for ProcessPoolExecutor."""
    mode_dir_str, model_name, mode, answers, use_tokenize, all_years = args
    mode_dir = Path(mode_dir_str)
    outputs_dir = mode_dir.parent.parent

    model_tokenizer = None
    if use_tokenize:
        project_root = outputs_dir.parent
        candidates = [
            mode_dir / "config.yaml",
            project_root / "config" / mode / f"{model_name}.yaml",
        ]
        for cand in candidates:
            tok_name = _read_model_name_from_config(cand)
            if tok_name:
                model_tokenizer = _load_tokenizer(tok_name)
                break

    stats = collect_stats(mode_dir, answers, model_tokenizer)
    if not stats:
        return None, []

    has_tokens = stats[0].token_count is not None
    summary = _summarize(stats, has_tokens)

    detail = []
    for s in stats:
        detail.append(
            {
                "model": model_name,
                "mode": mode,
                "year": s.year,
                "num": s.num,
                "ground_truth": s.ground_truth,
                "extracted": s.extracted,
                "correct": s.correct,
                "char_count": s.char_count,
                "token_count": s.token_count,
                "think_char_count": s.think_char_count,
                "think_token_count": s.think_token_count,
                "post_char_count": s.post_char_count,
                "post_token_count": s.post_token_count,
            }
        )

    row = {
        "model": model_name,
        "mode": mode,
        "correct": summary["correct"],
        "scorable": summary["scorable"],
        "accuracy": summary["accuracy"],
        "ext_fail": summary["ext_fail"],
        "mean_all": summary["mean_all"],
        "median_all": summary["median_all"],
        "stdev_all": summary["stdev_all"],
        "mean_correct": summary["mean_correct"],
        "mean_wrong": summary["mean_wrong"],
        "has_think": summary["has_think"],
        "mean_think": summary["mean_think"],
        "median_think": summary["median_think"],
        "stdev_think": summary["stdev_think"],
        "mean_post": summary["mean_post"],
        "median_post": summary["median_post"],
        "stdev_post": summary["stdev_post"],
        "unit": summary["unit"],
    }
    for y in all_years:
        yd = summary["per_year"].get(y, {})
        row[f"correct_{y}"] = yd.get("correct", "")
        row[f"scorable_{y}"] = yd.get("scorable", "")
        row[f"accuracy_{y}"] = yd.get("accuracy", "")

    return row, detail


def analyze_all(
    outputs_dir: Path,
    results_dir: Path,
    answers: dict[tuple[int, int], str | None],
    tokenizer=None,
    anonym: bool = False,
) -> None:
    """Analyze all models, print table, and save CSVs."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    results_dir.mkdir(parents=True, exist_ok=True)
    all_years = sorted(set(y for y, _ in answers.keys()))
    use_tokenize = tokenizer is not None or bool(os.environ.get("ANALYZE_TOKENIZE"))

    # Build work items
    work = []
    for model_dir in sorted(outputs_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        for mode_dir in sorted(model_dir.iterdir()):
            if not mode_dir.is_dir():
                continue
            work.append(
                (
                    str(mode_dir),
                    model_dir.name,
                    mode_dir.name,
                    answers,
                    use_tokenize,
                    all_years,
                )
            )

    n_workers = min(len(work), multiprocessing.cpu_count())
    print(f"Analyzing {len(work)} cells with {n_workers} workers...")

    rows = []
    detail_rows = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for i, (row, detail) in enumerate(pool.map(_process_one_cell, work)):
            if row is not None:
                rows.append(row)
                detail_rows.extend(detail)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(work)} done")

    if not rows:
        print("No outputs found.")
        return

    # Print table
    header = (
        f"{'Model':<40} {'Mode':<8} {'Correct':>7} {'Scor.':>5} "
        f"{'Acc.':>7} {'Fail':>4} {'Mean':>8} {'Med.':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        u = r["unit"][0]
        print(
            f"{r['model']:<40} {r['mode']:<8} {r['correct']:>7} {r['scorable']:>5} "
            f"{r['accuracy']:>6.1%} {r['ext_fail']:>4} "
            f"{r['mean_all']:>7,.0f}{u} {r['median_all']:>7,.0f}{u}"
        )

    # Save summary CSV (split OSS vs commercial API models)
    fieldnames = list(rows[0].keys())
    commercial_prefixes = ("gpt-", "claude-", "gemini-", "o1-", "o3-", "o4-")
    oss_rows = [r for r in rows if not r["model"].startswith(commercial_prefixes)]
    commercial_rows = [r for r in rows if r["model"].startswith(commercial_prefixes)]

    summary_path = results_dir / "summary.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(oss_rows)
    print(f"\nSaved: {summary_path} ({len(oss_rows)} OSS models)")

    if commercial_rows:
        commercial_path = results_dir / "summary_commercial.csv"
        with open(commercial_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(commercial_rows)
        print(f"Saved: {commercial_path} ({len(commercial_rows)} commercial models)")

    if anonym:
        print("Skipped: detail.csv (anonym モード — 答えキー非出力)")
    else:
        detail_path = results_dir / "detail.csv"
        detail_fields = list(detail_rows[0].keys())
        with open(detail_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=detail_fields)
            writer.writeheader()
            writer.writerows(detail_rows)
        print(f"Saved: {detail_path}")

    matrix_path = results_dir / "question_correctness_matrix.csv"
    matrix_fields = [
        "model",
        "mode",
        "year",
        "num",
        "correct",
        "scorable",
        "ext_fail",
        "char_count",
        "token_count",
        "think_char_count",
        "think_token_count",
        "post_char_count",
        "post_token_count",
    ]
    with open(matrix_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=matrix_fields)
        writer.writeheader()
        for d in detail_rows:
            scorable = 1 if d["ground_truth"] is not None else 0
            ext_fail = 1 if (scorable and d["extracted"] is None) else 0
            writer.writerow(
                {
                    "model": d["model"],
                    "mode": d["mode"],
                    "year": d["year"],
                    "num": d["num"],
                    "correct": d["correct"],
                    "scorable": scorable,
                    "ext_fail": ext_fail,
                    "char_count": d["char_count"],
                    "token_count": d["token_count"],
                    "think_char_count": d["think_char_count"],
                    "think_token_count": d["think_token_count"],
                    "post_char_count": d["post_char_count"],
                    "post_token_count": d["post_token_count"],
                }
            )
    print(f"Saved: {matrix_path} (de-identified, {len(detail_rows)} rows)")


_tokenizer_cache: dict[str, object] = {}

_TOKENIZER_OVERRIDE = {
    "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8": "unsloth/Llama-4-Scout-17B-16E-Instruct",
    "meta-llama/Llama-4-Scout-17B-16E-Instruct": "unsloth/Llama-4-Scout-17B-16E-Instruct",
    "stepfun-ai/step3": "deepseek-ai/DeepSeek-V3",
    "stepfun-ai/step3-fp8": "deepseek-ai/DeepSeek-V3",
}


def _load_tokenizer(name: str | None):
    """Load tokenizer by HF name. Uses MODEL_DIR for local resolution."""
    if not name:
        return None
    name = _TOKENIZER_OVERRIDE.get(name, name)
    if name in _tokenizer_cache:
        return _tokenizer_cache[name]
    from transformers import AutoTokenizer

    from src.models import resolve_model_path

    resolved = resolve_model_path(name)
    tok = None
    try:
        tok = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True)
    except Exception as e:
        # Fallback 1: retry without trust_remote_code (custom model code can break
        # tokenizer init even though the tokenizer itself is standard, e.g.
        # Phi-4-multimodal's longrope rope_parameters KeyError).
        try:
            tok = AutoTokenizer.from_pretrained(resolved)
        except Exception:
            # Fallback 2: load the fast tokenizer file directly, bypassing model config.
            import os as _os

            bases = [_os.environ.get("MODEL_DIR", "")]
            cand_dirs = [resolved, name]
            for base in bases:
                if base:
                    cand_dirs += [
                        str(Path(base) / name),
                        str(Path(base) / Path(name).name),
                    ]
            for d in cand_dirs:
                tj = Path(d) / "tokenizer.json"
                if tj.exists():
                    try:
                        from transformers import PreTrainedTokenizerFast

                        tok = PreTrainedTokenizerFast(tokenizer_file=str(tj))
                        print(f"  [tokenizer] {name}: tokenizer.json fallback ({d})")
                        break
                    except Exception:
                        continue
            # Fallback 3: tiktoken .model file (e.g. Kimi-K2.6)
            if tok is None:
                for d in cand_dirs:
                    tm = Path(d) / "tiktoken.model"
                    if tm.exists():
                        try:
                            import base64

                            import tiktoken

                            ranks = {}
                            with open(tm, "rb") as fh:
                                for line in fh:
                                    parts = line.split()
                                    if len(parts) == 2:
                                        ranks[base64.b64decode(parts[0])] = int(
                                            parts[1]
                                        )
                            tok = tiktoken.Encoding(
                                name=Path(d).name,
                                pat_str=r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                                mergeable_ranks=ranks,
                                special_tokens={},
                            )
                            print(
                                f"  [tokenizer] {name}: tiktoken.model fallback ({d})"
                            )
                            break
                        except Exception:
                            continue
            if tok is None:
                print(
                    f"  [tokenizer] failed for {name}: {type(e).__name__}: {str(e)[:120]}"
                )
    _tokenizer_cache[name] = tok
    return tok


def _read_model_name_from_config(config_path: Path) -> str | None:
    """Read tokenizer or server.model_name from a config snapshot YAML."""
    import yaml

    try:
        with open(config_path) as f:
            config = yaml.safe_load(f)
    except Exception:
        return None
    return config.get("tokenizer") or config.get("server", {}).get("model_name")


def main(args) -> None:
    import yaml

    project_root = Path(__file__).resolve().parent.parent
    answers = load_answers(ANSWERS_CSV)
    results_dir = project_root / "results"

    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
        model_name = config["model"]
        mode = config.get("mode", "vision")
        output_dir = OUTPUTS_DIR / model_name / mode
        tokenizer_name = args.tokenizer or config.get("tokenizer")
        tokenizer = _load_tokenizer(tokenizer_name)
        if output_dir.exists():
            stats = collect_stats(output_dir, answers, tokenizer)
            if stats:
                summary = _summarize(stats, tokenizer is not None)
                print_report(model_name, summary)
            else:
                print(f"No outputs found in {output_dir}")
        else:
            print(f"Output directory not found: {output_dir}")
    elif args.output_dir:
        output_dir = Path(args.output_dir)
        model_name = (
            output_dir.parent.name
            if output_dir.name in ("vision", "text")
            else output_dir.name
        )
        tokenizer = _load_tokenizer(args.tokenizer)
        stats = collect_stats(output_dir, answers, tokenizer)
        if stats:
            summary = _summarize(stats, tokenizer is not None)
            print_report(model_name, summary)
        else:
            print(f"No outputs found in {output_dir}")
    else:
        tokenizer = _load_tokenizer(args.tokenizer)
        analyze_all(
            OUTPUTS_DIR,
            results_dir,
            answers,
            tokenizer,
            anonym=getattr(args, "anonym", False),
        )
