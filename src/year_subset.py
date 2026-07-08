"""年次サブセット正答率（per model×lang×mode×year）。正解率のみ・補遺用。

2025サブセット(human_subset_2025)を全年次に一般化。正準スコアラ・3seed平均。
年次 = 2021/2023/2024/2025（2022は試験除外）＋ all(全327)。出力: results/year_subset_accuracy.csv

Requires data/answers.csv and outputs/ (not included in the public repository).
"""
from __future__ import annotations
import csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cell_utils import load_answers, score_cell, CELL_RE, EXCLUDE_MODELS
from src.paths import ANSWERS_CSV, OUTPUTS_DIR, RESULTS_DIR


def main():
    ans = load_answers(ANSWERS_CSV)
    YEARS = sorted({y for (y, _) in ans})
    subsets = {str(y): {k: v for k, v in ans.items() if k[0] == y} for y in YEARS}
    subsets["all"] = ans

    groups = {}
    for cell in sorted(OUTPUTS_DIR.glob("*_seed*")):
        if not cell.is_dir():
            continue
        m = CELL_RE.match(cell.name)
        if not m or m["model"] in EXCLUDE_MODELS:
            continue
        sub = cell / "vision"
        if not sub.is_dir():
            continue
        for yr, amap in subsets.items():
            s = score_cell(sub, amap)
            if s is None:
                continue
            groups.setdefault((m["model"], m["lang"], m["mode"], yr), []).append(s)

    rows = []
    for (model, lang, mode, yr), ss in groups.items():
        nseed = len(ss)
        mc = sum(x["correct"] for x in ss) / nseed
        msc = sum(x["scorable"] for x in ss) / nseed
        rows.append({"model": model, "lang": lang, "mode": mode, "year": yr,
                     "n": round(msc), "acc": round(mc / msc, 4) if msc else 0.0,
                     "n_seed": nseed})

    out = RESULTS_DIR / "year_subset_accuracy.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "lang", "mode", "year", "n", "acc", "n_seed"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["model"], r["lang"], r["mode"], r["year"])):
            w.writerow(r)
    print(f"years: {YEARS}  | per-year n:", {y: sum(1 for v in subsets[str(y)].values() if v is not None) for y in YEARS})
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
