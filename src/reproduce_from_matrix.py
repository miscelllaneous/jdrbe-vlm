"""Reproduce core statistics from the de-identified per-question matrix.

Input : results/question_correctness_matrix.csv   (no exam text, no answer key)
Output: results/metrics_per_seed.from_matrix.csv
        results/metrics_aggregate.from_matrix.csv

(Significance testing lives in src/stats_bootstrap.py, which also runs from the
matrix alone.)

Why this works without outputs/:
  The matrix `model` column embeds the full cell name {base}_{lang}_{think|nothink}_seed{N};
  `mode` is vision|text. `correct` is True/False/blank, and `scorable` (gt != NA) /
  `ext_fail` (extraction empty) were added at de-identification time so the blank-correct
  rows stay separable (NA question vs extraction failure). Every published number is a
  function of these per-question booleans, so re-scoring raw responses is unnecessary.

EXCLUDE_MODELS is re-applied HERE because the matrix is the unfiltered full grid
(detail.csv from analyze.py does not apply it): it drops the incomplete 397b /
step3-fp8 / old phi4-rv / lingshu cells. The per-seed and aggregate metrics use the
raw think/nothink labels (mirrors src/metrics.py — keep in sync).

Usage:  python -m src.reproduce_from_matrix
"""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

from src.cell_utils import CELL_RE, EXCLUDE_MODELS

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "results" / "question_correctness_matrix.csv"
RESULTS = ROOT / "results"


def load_rows() -> list[dict]:
    """Parse the matrix, keep canonical cells only. One dict per (cell, subdir, question)."""
    rows = []
    with open(MATRIX, newline="") as f:
        for r in csv.DictReader(f):
            m = CELL_RE.match(r["model"])
            if not m or m["model"] in EXCLUDE_MODELS:
                continue
            rows.append({
                "base": m["model"], "lang": m["lang"], "mode": m["mode"], "seed": int(m["seed"]),
                "subdir": r["mode"], "year": r["year"], "num": r["num"],
                "correct": r["correct"] == "True",
                "scorable": r["scorable"] == "1",
                "ext_fail": r["ext_fail"] == "1",
            })
    return rows


def write(path: Path, cols: list[str], rows: list[dict], keyf) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(rows, key=keyf):
            w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in cols})
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


# ---------- per-seed & aggregate accuracy / valid-rate (subdir=vision) ----------
def per_seed_and_aggregate(rows: list[dict]) -> None:
    g: dict[tuple, dict] = {}
    for r in rows:
        if r["subdir"] != "vision" or not r["scorable"]:
            continue
        d = g.setdefault((r["base"], r["lang"], r["mode"], r["seed"]),
                         {"scorable": 0, "correct": 0, "ext_fail": 0})
        d["scorable"] += 1
        d["correct"] += r["correct"]
        d["ext_fail"] += r["ext_fail"]

    per_seed = []
    for (model, lang, mode, seed), d in g.items():
        sc, cor, ef = d["scorable"], d["correct"], d["ext_fail"]
        per_seed.append({
            "model": model, "lang": lang, "mode": mode, "seed": seed,
            "scorable": sc, "correct": cor, "ext_fail": ef, "valid": sc - ef,
            "accuracy": cor / sc if sc else 0.0,
            "valid_rate": (sc - ef) / sc if sc else 0.0,
        })
    write(RESULTS / "metrics_per_seed.from_matrix.csv",
          ["model", "lang", "mode", "seed", "scorable", "correct", "ext_fail",
           "valid", "accuracy", "valid_rate"],
          per_seed, lambda r: (r["model"], r["lang"], r["mode"], r["seed"]))

    groups: dict[tuple, list] = {}
    for r in per_seed:
        groups.setdefault((r["model"], r["lang"], r["mode"]), []).append(r)
    agg = []
    for (model, lang, mode), rs in groups.items():
        accs = [r["accuracy"] for r in rs]
        vrs = [r["valid_rate"] for r in rs]
        n = len(rs)
        agg.append({
            "model": model, "lang": lang, "mode": mode, "n_seed": n,
            "scorable": rs[0]["scorable"],
            "acc_mean": statistics.mean(accs),
            "acc_std": statistics.stdev(accs) if n > 1 else 0.0,
            "acc_min": min(accs), "acc_max": max(accs),
            "valid_rate_mean": statistics.mean(vrs),
            "valid_rate_std": statistics.stdev(vrs) if n > 1 else 0.0,
            "ext_fail_mean": statistics.mean([r["ext_fail"] for r in rs]),
        })
    write(RESULTS / "metrics_aggregate.from_matrix.csv",
          ["model", "lang", "mode", "n_seed", "scorable", "acc_mean", "acc_std",
           "acc_min", "acc_max", "valid_rate_mean", "valid_rate_std", "ext_fail_mean"],
          agg, lambda r: (r["model"], r["lang"], r["mode"]))


def main() -> None:
    rows = load_rows()
    print(f"matrix rows (canonical cells): {len(rows)}")
    per_seed_and_aggregate(rows)


if __name__ == "__main__":
    main()
