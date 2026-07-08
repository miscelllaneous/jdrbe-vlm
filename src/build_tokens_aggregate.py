"""Build tokens_aggregate.csv from metrics_aggregate.csv + summary.csv.

Input : results/metrics_aggregate.csv  (3-seed accuracy)
        results/summary.csv            (per-cell token stats)
Output: results/tokens_aggregate.csv

Usage:  python -m src.build_tokens_aggregate
"""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

REASONING_DEFAULT = {"stepfun-step3-fp8", "microsoft-phi4-rv-15b-mergefix"}

CELL_RE_PAT = __import__("re").compile(
    r"^(?P<model>.+)_(?P<lang>jp|en|enjp|self)_(?P<mode>think|nothink)_seed(?P<seed>\d+)$"
)


def _relabel(model: str, mode: str) -> str:
    return "think" if model in REASONING_DEFAULT and mode == "nothink" else mode


def main() -> None:
    agg_path = RESULTS / "metrics_aggregate.csv"
    summary_path = RESULTS / "summary.csv"

    agg = {}
    with open(agg_path, newline="") as f:
        for r in csv.DictReader(f):
            mode = _relabel(r["model"], r["mode"])
            key = (r["model"], r["lang"], mode)
            agg[key] = {
                "n_seed": r["n_seed"], "scorable": r["scorable"],
                "acc_mean": r["acc_mean"], "acc_std": r["acc_std"],
                "valid_rate_mean": r["valid_rate_mean"],
                "ext_fail_mean": r["ext_fail_mean"],
            }

    tok_groups: dict[tuple, list[dict]] = {}
    with open(summary_path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("mode", "vision") != "vision":
                continue
            m = CELL_RE_PAT.match(r["model"])
            if not m:
                continue
            model, lang, mode = m["model"], m["lang"], _relabel(m["model"], m["mode"])
            tok_groups.setdefault((model, lang, mode), []).append(r)

    rows = []
    for key, a in agg.items():
        model, lang, mode = key
        tg = tok_groups.get(key, [])
        if tg:
            mean_all = statistics.mean(float(r["mean_all"]) for r in tg)
            mean_think = statistics.mean(float(r["mean_think"]) for r in tg)
            mean_post = statistics.mean(float(r["mean_post"]) for r in tg)
            units = [r["unit"] for r in tg if r.get("unit")]
            unit = max(set(units), key=units.count) if units else ""
        else:
            mean_all = mean_think = mean_post = 0.0
            unit = ""
        rows.append({
            "model": model, "lang": lang, "mode": mode,
            "n_seed": a["n_seed"], "scorable": a["scorable"],
            "acc_mean": round(float(a["acc_mean"]), 4),
            "acc_std": round(float(a["acc_std"]), 4),
            "valid_rate_mean": round(float(a["valid_rate_mean"]), 4),
            "ext_fail_mean": round(float(a["ext_fail_mean"]), 4),
            "mean_all": round(mean_all, 4),
            "mean_think": round(mean_think, 4),
            "mean_post": round(mean_post, 4),
            "unit": unit,
        })

    cols = ["model", "lang", "mode", "n_seed", "scorable",
            "acc_mean", "acc_std", "valid_rate_mean", "ext_fail_mean",
            "mean_all", "mean_think", "mean_post", "unit"]
    out = RESULTS / "tokens_aggregate.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["model"], r["lang"], r["mode"])):
            w.writerow(r)
    print(f"wrote {out.relative_to(ROOT)} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
