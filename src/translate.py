"""Translate Japanese radiology exam questions to English with Azure OpenAI.

Every English-condition stem used in this study was produced with gpt-5.4 via
Azure OpenAI; that is the only translator path kept here. (Development also
trialed a local vLLM translator, but it produced no reported result and is
omitted from the release.)

Usage:
    uv run python -m src translate \
        --azure-endpoint https://your-endpoint.openai.azure.com/ \
        --azure-deployment gpt-54 --translator-name gpt-5.4

    --years 2024 2025          # specific years (default: all)
    --workers 32               # parallel requests (default: 16)
    --skip-if-exists           # skip already translated files
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from openai import AzureOpenAI

from src.paths import DATA_DIR

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_DIR = DATA_DIR / "questions"

SYSTEM_PROMPT = (
    "You are a professional translator specializing in diagnostic radiology. "
    "Translate the given Japanese radiology specialist exam question into English. "
    "Preserve the original formatting exactly: keep option labels (a, b, c, d, e) "
    "and line breaks. Do not add explanations or notes. Output only the translation."
)


def make_client(args: argparse.Namespace) -> tuple:
    """Return (client, deployment_name, translator_name) for Azure OpenAI."""
    api_key = os.environ.get("AZURE_OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("Set AZURE_OPENAI_API_KEY environment variable")
    client = AzureOpenAI(
        api_version=args.azure_api_version,
        azure_endpoint=args.azure_endpoint,
        api_key=api_key,
    )
    return client, args.azure_deployment, args.translator_name


def translate_one(client, model: str, question_text: str) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question_text},
        ],
        temperature=0.0,
        max_completion_tokens=4096,
    )
    return response.choices[0].message.content


def main(args=None):
    """Run translation. Accepts pre-parsed args from CLI or __main__.py."""
    if args is None:
        parser = argparse.ArgumentParser(
            description="Translate exam questions to English (Azure OpenAI)")
        parser.add_argument("--translator-name", required=True,
                            help="Name for output directory (e.g. gpt-5.4)")
        parser.add_argument("--azure-endpoint", required=True)
        parser.add_argument("--azure-deployment", required=True)
        parser.add_argument("--azure-api-version", default="2024-12-01-preview")
        parser.add_argument("--years", type=int, nargs="*", default=[2021, 2023, 2024, 2025])
        parser.add_argument("--workers", type=int, default=16)
        parser.add_argument("--skip-if-exists", action="store_true")
        args = parser.parse_args()

    client, model, translator_name = make_client(args)

    out_base = DATA_DIR / "questions_en" / translator_name

    # Collect tasks
    tasks = []
    for year in args.years:
        year_dir = QUESTIONS_DIR / str(year)
        for txt in sorted(year_dir.glob("*.txt")):
            num = txt.stem
            out_path = out_base / str(year) / f"{num}.txt"
            if args.skip_if_exists and out_path.exists():
                continue
            tasks.append((year, num, txt, out_path))

    print(f"Translator: {translator_name} | Questions: {len(tasks)} | Workers: {args.workers}")

    completed = 0
    errors = 0

    def process(year, num, src_path, out_path):
        text = src_path.read_text().strip()
        translated = translate_one(client, model, text)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(translated)
        return year, num

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process, y, n, s, o): (y, n)
            for y, n, s, o in tasks
        }
        for future in as_completed(futures):
            y, n = futures[future]
            try:
                future.result()
                completed += 1
                if completed % 20 == 0 or completed == len(tasks):
                    print(f"  Progress: {completed}/{len(tasks)}")
            except Exception as e:
                errors += 1
                print(f"  ERROR {y}/{n}: {e}")

    print(f"Done: {completed} translated, {errors} errors")


if __name__ == "__main__":
    main()
