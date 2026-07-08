"""
指標 (設問単位、scorable = ground_truth が NA でない設問のみ):
  - accuracy      = correct / scorable                 … 正答率
  - valid_rate    = (scorable - ext_fail) / scorable   … valid 解答率 (ANSWER 抽出成功率)
  - ext_fail      = scorable のうち extract_answer が None (=無効解答)

出力 (subdir=vision は無印、それ以外は _{subdir} を付与):
  results/metrics_per_seed.csv   … 1 行 = 1 cell (seed 個別)
  results/metrics_aggregate.csv  … 1 行 = (model,lang,mode); 3 seed の mean / std

Usage:
    python -m src.metrics
    python -m src.metrics --subdir text   # 画像なし(text-mode) ablation
    python -m src.metrics --outputs outputs --glob '*_seed*'
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from src.cell_utils import CELL_RE, EXCLUDE_MODELS, load_answers, score_cell
from src.paths import OUTPUTS_DIR, ANSWERS_CSV


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=None,
                    help="cell 群の親ディレクトリ。未指定なら .env の OUTPUTS_DIR / 既定の <repo>/outputs")
    ap.add_argument("--glob", default="*_seed*")
    ap.add_argument("--results", default="results")
    ap.add_argument("--subdir", default="vision",
                    help="cell 配下のサブディレクトリ (vision|text)。text で画像なし ablation を採点")
    args = ap.parse_args()
    # vision は従来通り無印、それ以外 (text) は出力 CSV にサフィックスを付与
    suffix = "" if args.subdir == "vision" else f"_{args.subdir}"

    root = Path(__file__).resolve().parents[1]
    answers = load_answers(ANSWERS_CSV)
    if args.outputs is None:
        outputs = OUTPUTS_DIR
    else:
        p = Path(args.outputs).expanduser()
        outputs = p if p.is_absolute() else root / p
    results_dir = root / args.results
    results_dir.mkdir(parents=True, exist_ok=True)

    per_seed: list[dict] = []
    for cell in sorted(outputs.glob(args.glob)):
        if not cell.is_dir():
            continue
        m = CELL_RE.match(cell.name)
        if not m:
            continue
        if m["model"] in EXCLUDE_MODELS:
            continue
        sub = cell / args.subdir
        if not sub.is_dir():
            continue
        s = score_cell(sub, answers)
        if s is None:
            continue
        per_seed.append({
            "model": m["model"], "lang": m["lang"], "mode": m["mode"],
            "seed": int(m["seed"]), **s,
        })

    # --- per-seed CSV ---
    cols = ["model", "lang", "mode", "seed", "present", "scorable",
            "correct", "ext_fail", "valid", "accuracy", "valid_rate"]
    p1 = results_dir / f"metrics_per_seed{suffix}.csv"
    with open(p1, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(per_seed, key=lambda r: (r["model"], r["lang"], r["mode"], r["seed"])):
            w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in cols})

    # --- aggregate over seeds: mean / std ---
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in per_seed:
        groups.setdefault((r["model"], r["lang"], r["mode"]), []).append(r)

    agg_rows = []
    for (model, lang, mode), rs in groups.items():
        accs = [r["accuracy"] for r in rs]
        vrs = [r["valid_rate"] for r in rs]
        n = len(rs)
        agg_rows.append({
            "model": model, "lang": lang, "mode": mode, "n_seed": n,
            "scorable": rs[0]["scorable"],
            "acc_mean": statistics.mean(accs),
            "acc_std": statistics.stdev(accs) if n > 1 else 0.0,
            "acc_min": min(accs), "acc_max": max(accs),
            "valid_rate_mean": statistics.mean(vrs),
            "valid_rate_std": statistics.stdev(vrs) if n > 1 else 0.0,
            "ext_fail_mean": statistics.mean([r["ext_fail"] for r in rs]),
        })

    acols = ["model", "lang", "mode", "n_seed", "scorable",
             "acc_mean", "acc_std", "acc_min", "acc_max",
             "valid_rate_mean", "valid_rate_std", "ext_fail_mean"]
    p2 = results_dir / f"metrics_aggregate{suffix}.csv"
    with open(p2, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=acols)
        w.writeheader()
        for r in sorted(agg_rows, key=lambda r: (r["model"], r["lang"], r["mode"])):
            w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in acols})

    n_multi = sum(1 for rs in groups.values() if len(rs) >= 3)
    print(f"cells scored : {len(per_seed)}")
    print(f"groups       : {len(groups)}  (3-seed: {n_multi})")
    print(f"wrote        : {p1.relative_to(root)}")
    print(f"             : {p2.relative_to(root)}")


if __name__ == "__main__":
    main()
