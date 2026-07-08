"""
Usage:
    uv run python -m src run config/model.yaml
    uv run python -m src score outputs/ModelName/vision
    uv run python -m src score-all
    uv run python -m src analyze [output_dir] [--tokenizer MODEL]
    uv run python -m src translate --translator-name gpt-5.4 \
        --azure-endpoint https://ENDPOINT.openai.azure.com/ --azure-deployment gpt-54
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from src.analyze import main as analyze_main
from src.data import load_answers
from src.paths import ANSWERS_CSV, OUTPUTS_DIR, PROJECT_ROOT
from src.runner import load_config, run
from src.scorer import (
    QuestionResult,
    compare_answers,
    extract_answer,
    score_results,
)
from src.translate import main as translate_main


def cmd_run(args: argparse.Namespace) -> None:
    config = load_config(Path(args.config))
    summary = run(config)
    print(
        f"\nResults: {summary['correct']}/{summary['scorable']} "
        f"({summary['accuracy']:.1%})"
    )
    for year, ys in sorted(summary["per_year"].items()):
        print(f"  {year}: {ys['correct']}/{ys['scorable']} ({ys['accuracy']:.1%})")
    if summary["extraction_failures"] > 0:
        print(f"  Extraction failures: {summary['extraction_failures']}")


def cmd_score(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    answers = load_answers(ANSWERS_CSV)

    results: list[QuestionResult] = []
    for (year, num), answer in sorted(answers.items()):
        out_path = output_dir / str(year) / f"{num}.txt"
        if not out_path.exists():
            continue
        text = out_path.read_text()
        extracted = extract_answer(text)
        if answer is None:
            correct = None
        elif extracted is None:
            correct = None
        else:
            correct = compare_answers(answer, extracted)
        results.append(QuestionResult(year, num, answer, extracted, correct))

    if not results:
        print(f"No outputs found in {output_dir}")
        sys.exit(1)

    summary = score_results(results)
    print(
        f"Results: {summary['correct']}/{summary['scorable']} "
        f"({summary['accuracy']:.1%})"
    )
    for year, ys in sorted(summary["per_year"].items()):
        print(f"  {year}: {ys['correct']}/{ys['scorable']} ({ys['accuracy']:.1%})")
    if summary["extraction_failures"] > 0:
        print(f"  Extraction failures: {summary['extraction_failures']}")

    # Save CSV
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    model_mode = output_dir.parent.name + "_" + output_dir.name
    csv_path = results_dir / f"{model_mode}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["year", "num", "ground_truth", "extracted", "correct"])
        for r in results:
            writer.writerow([r.year, r.num, r.ground_truth, r.extracted, r.correct])
    print(f"Saved: {csv_path}")


def cmd_score_all(args: argparse.Namespace) -> None:
    outputs_dir = OUTPUTS_DIR
    answers = load_answers(ANSWERS_CSV)

    print(f"{'Model':<35} {'Mode':<8} {'Correct':>7} {'Scorable':>8} {'Accuracy':>8}")
    print("-" * 70)

    for model_dir in sorted(outputs_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        for mode_dir in sorted(model_dir.iterdir()):
            if not mode_dir.is_dir():
                continue

            results: list[QuestionResult] = []
            for (year, num), answer in sorted(answers.items()):
                # Search in mode_dir and subdirectories
                out_path = mode_dir / str(year) / f"{num}.txt"
                if not out_path.exists():
                    # Check one level deeper (legacy Qj/Qjv structure)
                    for sub in mode_dir.iterdir():
                        if sub.is_dir():
                            candidate = sub / str(year) / f"{num}.txt"
                            if candidate.exists():
                                out_path = candidate
                                break
                if not out_path.exists():
                    continue

                text = out_path.read_text()
                extracted = extract_answer(text)
                if answer is None:
                    correct = None
                elif extracted is None:
                    correct = None
                else:
                    correct = compare_answers(answer, extracted)
                results.append(QuestionResult(year, num, answer, extracted, correct))

            if not results:
                continue

            summary = score_results(results)
            print(
                f"{model_dir.name:<35} {mode_dir.name:<8} "
                f"{summary['correct']:>7} {summary['scorable']:>8} "
                f"{summary['accuracy']:>7.1%}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="VLM radiology exam evaluation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = subparsers.add_parser("run", help="Run evaluation with a config YAML")
    p_run.add_argument("config", help="Path to config YAML")

    # score
    p_score = subparsers.add_parser("score", help="Score existing outputs")
    p_score.add_argument("output_dir", help="Path to model output directory")

    # score-all
    subparsers.add_parser("score-all", help="Score all models and show comparison")

    # analyze
    p_analyze = subparsers.add_parser(
        "analyze", help="Analyze outputs with token/char stats"
    )
    p_analyze.add_argument(
        "output_dir",
        nargs="?",
        default=None,
        help="Path to model output dir (omit for all models)",
    )
    p_analyze.add_argument(
        "--config",
        "-c",
        default=None,
        help="Config YAML (reads model name, tokenizer from config)",
    )
    p_analyze.add_argument(
        "--tokenizer",
        default=None,
        help="HuggingFace tokenizer (e.g. Qwen/Qwen3.5-27B). "
        "With --config, defaults to server.model_name",
    )
    p_analyze.add_argument("--anonym", action="store_true")

    # translate (Azure OpenAI / gpt-5.4)
    p_translate = subparsers.add_parser(
        "translate", help="Translate questions to English (Azure OpenAI)"
    )
    p_translate.add_argument(
        "--translator-name",
        required=True,
        help="Name for output directory (e.g. gpt-5.4)",
    )
    p_translate.add_argument("--azure-endpoint", required=True)
    p_translate.add_argument("--azure-deployment", required=True)
    p_translate.add_argument("--azure-api-version", default="2024-12-01-preview")
    p_translate.add_argument(
        "--years", type=int, nargs="*", default=[2021, 2023, 2024, 2025]
    )
    p_translate.add_argument("--workers", type=int, default=16)
    p_translate.add_argument("--skip-if-exists", action="store_true")

    args = parser.parse_args()
    if args.command == "run":
        cmd_run(args)
    elif args.command == "score":
        cmd_score(args)
    elif args.command == "score-all":
        cmd_score_all(args)
    elif args.command == "analyze":
        analyze_main(args)
    elif args.command == "translate":
        translate_main(args)


if __name__ == "__main__":
    main()
