"""Rank stability on the newest examination (reviewer BR, major comment 2b).

Compares model accuracy on the 2025 questions with accuracy on the 2021, 2023, and
2024 questions (disjoint sets), for vision input, by language condition and
reasoning mode. Reports Spearman and Kendall rank correlations with a bootstrap CI
obtained by resampling questions within each of the two sets.

Input : results/question_correctness_matrix.csv
Output: results/rank_stability_2025.csv   (per-model accuracy)
        results/rank_stability_2025_summary.txt

Usage (from the repository root):
    uv run python -m src.rank_stability_2025
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from numpy.random import default_rng
from scipy.stats import kendalltau, spearmanr

from src import stats_bootstrap as sb

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
OUT_CSV = OUT_DIR / "rank_stability_2025.csv"
OUT_TXT = OUT_DIR / "rank_stability_2025_summary.txt"
NBOOT = 10_000
SEED = 20261002


def per_question_scores(cell: dict, years: set[str]) -> np.ndarray:
    """Run-averaged correctness of each question in the given years."""
    return np.array([np.mean([float(v) for v in runs.values()])
                     for (year, _), runs in sorted(cell.items()) if year in years])


def main() -> None:
    data = sb.load_matrix(sb.MATRIX)
    rng = default_rng(SEED)
    rows: list[dict] = []
    lines: list[str] = []
    say = lines.append

    for lang in ("jp", "en", "enjp"):
        for mode in ("think", "nothink"):
            models = sorted(m for (m, l, md, sub) in data
                            if l == lang and md == mode and sub == "vision"
                            and (lang == "en" or m in sb.ADOPT))
            if len(models) < 3:
                continue
            new = [per_question_scores(data[(m, lang, mode, "vision")], {"2025"}) for m in models]
            old = [per_question_scores(data[(m, lang, mode, "vision")], {"2021", "2023", "2024"})
                   for m in models]
            n_new, n_old = {len(x) for x in new}, {len(x) for x in old}
            assert len(n_new) == 1 and len(n_old) == 1, (lang, mode, n_new, n_old)
            new_m, old_m = np.vstack(new), np.vstack(old)      # (models, questions)
            acc_new, acc_old = new_m.mean(axis=1), old_m.mean(axis=1)
            rho = spearmanr(acc_new, acc_old).statistic
            tau = kendalltau(acc_new, acc_old).statistic

            boot = np.empty(NBOOT)
            for b in range(NBOOT):
                i = rng.integers(0, new_m.shape[1], new_m.shape[1])
                j = rng.integers(0, old_m.shape[1], old_m.shape[1])
                boot[b] = spearmanr(new_m[:, i].mean(axis=1), old_m[:, j].mean(axis=1)).statistic
            lo, hi = np.percentile(boot, [2.5, 97.5])

            top_new = {models[k] for k in np.argsort(-acc_new)[:5]}
            top_old = {models[k] for k in np.argsort(-acc_old)[:5]}
            diff = 100 * (acc_new - acc_old)
            say(f"{lang:5s} {mode:8s} models={len(models):2d}  n2025={new_m.shape[1]}  "
                f"n_other={old_m.shape[1]}  Spearman={rho:.3f} (95% CI {lo:.3f}-{hi:.3f})  "
                f"Kendall={tau:.3f}  top-5 overlap={len(top_new & top_old)}/5  "
                f"mean(acc2025-acc_other)={diff.mean():+.2f} pp "
                f"(range {diff.min():+.2f} to {diff.max():+.2f})")
            order_new = {models[k]: r + 1 for r, k in enumerate(np.argsort(-acc_new))}
            order_old = {models[k]: r + 1 for r, k in enumerate(np.argsort(-acc_old))}
            for k, m in enumerate(models):
                rows.append({"lang": lang, "mode": mode, "model": m,
                             "acc_2025": round(100 * acc_new[k], 2), "rank_2025": order_new[m],
                             "acc_2021_2024": round(100 * acc_old[k], 2), "rank_2021_2024": order_old[m]})

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    OUT_TXT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {OUT_CSV.relative_to(ROOT)} and {OUT_TXT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
