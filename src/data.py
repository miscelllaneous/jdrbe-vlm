from __future__ import annotations

import csv
import glob
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Question:
    year: int
    num: int
    text: str
    image_paths: list[Path] = field(default_factory=list)
    answer: str | None = None  # None = NA (exclude from scoring)


def load_answers(answers_csv: Path) -> dict[tuple[int, int], str | None]:
    """Load curated answers. Returns {(year, question_no): answer_or_None}."""
    result = {}
    with open(answers_csv, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            year = int(row["year"])
            num = int(row["question_no"])
            answer = row["answer"].strip()
            result[(year, num)] = None if answer == "NA" else answer
    return result


def load_image_paths(data_dir: Path, year: int, question_num: int) -> list[Path]:
    """Load image file paths for a given question using the CSV mapping."""
    csv_path = data_dir / "images" / f"{year}.csv"
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["question_index"]) == question_num:
                first = int(row["first_image_index"])
                count = int(row["number_of_images"])
                break
        else:
            return []

    if count == 0:
        return []

    images_dir = data_dir / "images" / str(year)
    paths = []
    for i in range(first, first + count):
        matches = glob.glob(str(images_dir / f"image{i}.*"))
        if matches:
            paths.append(Path(matches[0]))
    return paths


def load_questions(
    data_dir: Path,
    years: list[int],
    mode: str,
    questions_subdir: str = "questions",
    question_ids: list[str] | None = None,
) -> list[Question]:
    """Load questions for evaluation.

    Args:
        data_dir: Path to data/ directory
        years: List of exam years to include
        mode: "vision" or "text"
        questions_subdir: Subdirectory under data_dir for question texts
                          (e.g. "questions", "questions_en/gpt-5.4")
        question_ids: Optional whitelist of "YEAR/NUM" strings (e.g. ["2024/42", "2025/1"]).
                      When set, only matching questions are returned.
    """
    answers = load_answers(data_dir / "answers.csv")

    id_set: set[tuple[int, int]] | None = None
    if question_ids:
        id_set = set()
        for qid in question_ids:
            y_str, n_str = qid.split("/")
            id_set.add((int(y_str), int(n_str)))

    questions = []
    for year in years:
        year_answers = {num: ans for (y, num), ans in answers.items() if y == year}
        for num in sorted(year_answers):
            if id_set is not None and (year, num) not in id_set:
                continue

            text_path = data_dir / questions_subdir / str(year) / f"{num}.txt"
            text = text_path.read_text().strip()

            if mode == "vision":
                image_paths = load_image_paths(data_dir, year, num)
            else:
                image_paths = []

            questions.append(
                Question(
                    year=year,
                    num=num,
                    text=text,
                    image_paths=image_paths,
                    answer=year_answers[num],
                )
            )

    return questions
