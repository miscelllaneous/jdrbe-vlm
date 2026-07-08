"""2025 subset accuracy with Wilson confidence intervals.

Requires data/answers.csv and outputs/ (not included in the public repository).
"""
from __future__ import annotations
import csv, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cell_utils import load_answers, score_cell, CELL_RE, EXCLUDE_MODELS
from src.paths import ANSWERS_CSV, OUTPUTS_DIR

ROOT = Path(__file__).resolve().parents[1]


def wilson(c, n, z=1.96):
    if n == 0: return (0.0, 0.0, 0.0)
    p = c / n
    d = 1 + z*z/n
    center = (p + z*z/(2*n)) / d
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return p, max(0, center-half), min(1, center+half)


def main():
    ans = load_answers(ANSWERS_CSV)
    ans2025 = {k: v for k, v in ans.items() if k[0] == 2025}
    n_scorable = sum(1 for v in ans2025.values() if v is not None)

    groups = {}
    for cell in sorted(OUTPUTS_DIR.glob("*_seed*")):
        if not cell.is_dir(): continue
        m = CELL_RE.match(cell.name)
        if not m or m["model"] in EXCLUDE_MODELS: continue
        sub = cell/"vision"
        if not sub.is_dir(): continue
        s = score_cell(sub, ans2025)
        if s is None: continue
        groups.setdefault((m["model"], m["lang"], m["mode"]), []).append(s)

    rows = []
    for (model, lang, mode), ss in groups.items():
        nseed = len(ss)
        mc = sum(x["correct"] for x in ss)/nseed
        msc = sum(x["scorable"] for x in ss)/nseed
        p, lo, hi = wilson(mc, msc)
        rows.append({"model": model, "lang": lang, "mode": mode, "n_seed": nseed,
                     "n2025": round(msc), "acc2025": round(p, 4),
                     "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})

    out = ROOT/"results"/"human_subset_2025.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model","lang","mode","n_seed","n2025","acc2025","ci_lo","ci_hi"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: -r["acc2025"]):
            w.writerow(r)
    print(f"2025 scorable questions: {n_scorable}")
    print(f"wrote {out} ({len(rows)} rows)")
    jp = sorted([r for r in rows if r["lang"]=="jp" and r["mode"]=="think"], key=lambda r:-r["acc2025"])[:8]
    print("\n-- jp/think top8 (2025 subset, %, Wilson95CI) --")
    for r in jp:
        print(f"  {r['model']:42s} {100*r['acc2025']:5.1f}  [{100*r['ci_lo']:.1f}, {100*r['ci_hi']:.1f}]  n={r['n2025']}")


if __name__ == "__main__":
    main()
