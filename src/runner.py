from __future__ import annotations

import csv
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import yaml

from src.client import ClientConfig, query
from src.data import Question, load_questions
from src.models import resolve_model_path
from src.scorer import QuestionResult, compare_answers, extract_answer, score_results
from src.paths import DATA_DIR, OUTPUTS_DIR

logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> dict:
    """Load experiment config from YAML."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def _is_valid_cache(path: Path) -> bool:
    """Strengthened skip_if_exists check.

    A cached file counts as usable only when it exists, is non-empty,
    and does not start with the ``ERROR:`` sentinel produced on failed
    queries. Empty / errored entries are re-run on the next pass.
    """
    if not path.exists():
        return False
    try:
        text = path.read_text()
    except Exception:
        return False
    if not text:
        return False
    return not text.lstrip().startswith("ERROR:")


def _process_question(
    q: Question,
    client_config: ClientConfig,
    system_prompt: str,
    out_path: Path,
    skip_if_exists: bool,
) -> tuple[Question, str]:
    """Process a single question.

    The English conditions are evaluated from pre-translated stems on
    disk (``questions_subdir``), so no in-loop translation is performed
    here; the question text is sent to the model as-is.
    """
    if skip_if_exists and _is_valid_cache(out_path):
        return q, out_path.read_text()

    question_text = q.text
    try:
        response_text = query(
            config=client_config,
            system_prompt=system_prompt,
            question_text=question_text,
            image_paths=q.image_paths,
        )
    except Exception as e:
        logger.error("Error on year=%d num=%d: %s", q.year, q.num, e)
        response_text = f"ERROR: {e}"

    if not response_text:
        logger.warning("Empty response on year=%d num=%d", q.year, q.num)
        response_text = "ERROR: empty response from model"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(response_text)
    return q, response_text


def run(
    config: dict,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    results_dir: Path | None = None,
    log_dir: Path | None = None,
) -> dict:
    """Run the full evaluation pipeline with parallel requests.

    Returns the scoring summary dict.
    """
    project_root = Path(__file__).resolve().parent.parent
    if data_dir is None:
        data_dir = DATA_DIR
    if output_dir is None:
        output_dir = OUTPUTS_DIR
    if results_dir is None:
        results_dir = project_root / "results"
    if log_dir is None:
        log_dir = project_root / "logs"

    model_name = config["model"]
    mode = config["mode"]
    years = config["years"]
    skip_if_exists = config.get("skip_if_exists", True)
    n_workers = config.get("n_workers", 8)

    # Setup logging
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{model_name}_{timestamp}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.setLevel(logging.INFO)

    # Load data
    system_prompt = Path(config["prompt"]).read_text().strip()
    questions_subdir = config.get("questions_subdir", "questions")
    question_ids = config.get("question_ids")
    questions = load_questions(data_dir, years=years, mode=mode,
                               questions_subdir=questions_subdir,
                               question_ids=question_ids)
    limit = config.get("limit_questions")
    if limit:
        questions = questions[:int(limit)]

    # Setup client config
    server = config["server"]
    params = config.get("parameters", {})
    backend = server.get("backend", "openai")

    # Merge any explicit `extra_body` block with `parameters.seed` so that
    # the seed reaches vLLM / SGLang via OpenAI's `extra_body` channel.
    extra_body = dict(config.get("extra_body") or {})
    seed = params.get("seed")
    if seed is not None:
        extra_body["seed"] = seed

    client_config = ClientConfig(
        base_url=server.get("base_url", ""),
        model_name=resolve_model_path(server["model_name"]),
        temperature=params.get("temperature", 0.0),
        max_tokens=params.get("max_tokens", 4096),
        top_p=params.get("top_p"),
        top_k=params.get("top_k"),
        extra_body=extra_body,
        presence_penalty=params.get("presence_penalty", 0.0),
        frequency_penalty=params.get("frequency_penalty", 0.0),
        backend=backend,
        azure_endpoint=server.get("azure_endpoint", ""),
        azure_api_version=server.get("azure_api_version", "2024-12-01-preview"),
        merge_system_into_user=config.get("merge_system_into_user", False),
        assistant_prefill=config.get("assistant_prefill", ""),
    )

    # Output directory
    model_output_dir = output_dir / model_name / mode

    # Prepare tasks
    tasks: list[tuple[Question, Path]] = []
    for q in questions:
        out_path = model_output_dir / str(q.year) / f"{q.num}.txt"
        tasks.append((q, out_path))

    to_query = [t for t in tasks if not (skip_if_exists and _is_valid_cache(t[1]))]
    cached = [t for t in tasks if skip_if_exists and _is_valid_cache(t[1])]

    logger.info(
        "Starting evaluation: model=%s mode=%s years=%s questions=%d "
        "(cached=%d, to_query=%d, n_workers=%d, seed=%s)",
        model_name, mode, years, len(questions),
        len(cached), len(to_query), n_workers, seed,
    )

    # Collect results: first add cached
    response_map: dict[tuple[int, int], str] = {}
    for q, p in cached:
        response_map[(q.year, q.num)] = p.read_text()

    # Run queries in parallel
    completed = 0
    total = len(to_query)
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(
                _process_question,
                q,
                client_config,
                system_prompt,
                p,
                False,
            ): q
            for q, p in to_query
        }
        for future in as_completed(futures):
            q, response_text = future.result()
            response_map[(q.year, q.num)] = response_text
            completed += 1
            if completed % 10 == 0 or completed == total:
                logger.info("Progress: %d/%d", completed, total)

    # Score all in order
    results: list[QuestionResult] = []
    for q, _ in tasks:
        response_text = response_map[(q.year, q.num)]
        extracted = extract_answer(response_text)
        if q.answer is None:
            correct = None
        elif extracted is None:
            correct = None
        else:
            correct = compare_answers(q.answer, extracted)
        results.append(QuestionResult(q.year, q.num, q.answer, extracted, correct))

    # Save config snapshot
    config_snapshot = model_output_dir / "config.yaml"
    config_snapshot.parent.mkdir(parents=True, exist_ok=True)
    with open(config_snapshot, "w") as f:
        yaml.dump(config, f, allow_unicode=True)

    # Score and save results
    summary = score_results(results)
    logger.info(
        "Done: scorable=%d correct=%d accuracy=%.1f%%",
        summary["scorable"], summary["correct"], summary["accuracy"] * 100,
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{model_name}_{mode}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["year", "num", "ground_truth", "extracted", "correct"])
        for r in results:
            writer.writerow([r.year, r.num, r.ground_truth, r.extracted, r.correct])

    # Cleanup logger handler
    logger.removeHandler(file_handler)
    file_handler.close()

    return summary
