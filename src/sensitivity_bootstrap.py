"""Sensitivity analysis for the number of runs (reviewer BE, major comment 4).

The reported CIs resample questions only, with each question's delta averaged over
runs (src/stats_bootstrap.py). This script recomputes every within-model
contrast with resampling schemes that also resample the runs, and compares CI widths:

  single  : questions only (the reported scheme)
  nested  : questions, then runs within each resampled question
  crossed : questions and whole runs (the same run draw for all questions)

It also reports the effect estimated from each run alone.

Input : results/question_correctness_matrix.csv, results/stats_paired_bootstrap.csv
Output: results/sensitivity_bootstrap.csv
        results/sensitivity_bootstrap_summary.txt

Usage (from the repository root):
    uv run python -m src.sensitivity_bootstrap
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from numpy.random import SeedSequence, default_rng

from src import stats_bootstrap as sb

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
OUT_CSV = OUT_DIR / "sensitivity_bootstrap.csv"
OUT_TXT = OUT_DIR / "sensitivity_bootstrap_summary.txt"
REPORTED = ROOT / "results" / "stats_paired_bootstrap.csv"
NBOOT = 10_000
SEED = 20261002


def collect(data: dict) -> list:
    """Same contrasts as stats_bootstrap.collect_contrasts, keeping run-level deltas."""
    specs: list = []
    models = sorted({k[0] for k in data})

    def add(bh_fam, fam, model, a_key, b_key, has_jp):
        if has_jp and model not in sb.ADOPT:
            return
        A, B = data.get(a_key), data.get(b_key)
        if not A or not B or not (set(A) & set(B)):
            return
        packed = sb.build_deltas(A, B)
        if packed is None:
            return
        D, kq, dq = packed
        specs.append({"axis": sb.AXIS[bh_fam], "family": fam, "model": model,
                      "D": D, "kq": kq, "dq": dq})

    for model in models:
        for lang in ("jp", "en", "enjp"):
            for mode in ("think", "nothink"):
                add(f"image_{mode}", f"image_{lang}_{mode}", model,
                    (model, lang, mode, "vision"), (model, lang, mode, "text"),
                    lang in ("jp", "enjp"))
            add("reasoning", f"reasoning_{lang}", model,
                (model, lang, "think", "vision"), (model, lang, "nothink", "vision"),
                lang in ("jp", "enjp"))
        for mode in ("think", "nothink"):
            for other in ("en", "enjp"):
                add(f"lang_{mode}", f"lang_{other}-jp_{mode}", model,
                    (model, other, mode, "vision"), (model, "jp", mode, "vision"), True)
    return specs


def analyse(spec: dict, seedseq) -> dict:
    rng = default_rng(seedseq)
    D, kq, dq = spec["D"], spec["kq"], spec["dq"]
    n, kmax = D.shape
    T = float(dq.mean())
    qi = rng.integers(0, n, size=(NBOOT, n))

    # single: questions only
    tb1 = dq[qi].mean(axis=1)
    s_lo, s_hi = np.percentile(tb1, [2.5, 97.5])
    b_lo, b_hi = sb.bca_ci(T, tb1, dq)

    # nested: runs resampled independently within each resampled question
    kk = kq[qi]                                            # (NBOOT, n)
    ri = np.floor(rng.random((NBOOT, n, kmax)) * kk[..., None]).astype(np.int64)
    vals = D[qi[..., None], ri]                            # (NBOOT, n, kmax)
    mask = np.arange(kmax)[None, None, :] < kk[..., None]
    tb2 = ((vals * mask).sum(axis=2) / kk).mean(axis=1)
    n_lo, n_hi = np.percentile(tb2, [2.5, 97.5])
    nb_lo, nb_hi = sb.bca_ci(T, tb2, dq)

    # crossed: whole runs resampled (only when every question has the same k > 1)
    uniform = bool(np.all(kq == kmax)) and kmax > 1
    c_lo = c_hi = float("nan")
    per_run = [float("nan")] * 3
    if uniform:
        rr = rng.integers(0, kmax, size=(NBOOT, kmax))     # run draw shared by all questions
        run_means = D[qi[..., None], rr[:, None, :]]       # (NBOOT, n, kmax)
        tb3 = run_means.mean(axis=(1, 2))
        c_lo, c_hi = np.percentile(tb3, [2.5, 97.5])
        per_run = [float(D[:, s].mean()) for s in range(kmax)] + [float("nan")] * (3 - kmax)

    # Run-effect diagnostic: if runs are independent across questions, the variance of
    # the run means equals the mean within-question variance divided by n (ratio ~ 1).
    run_var_ratio = ""
    if uniform:
        expected = float(D.var(axis=1, ddof=1).mean()) / n
        observed = float(D.mean(axis=0).var(ddof=1))
        run_var_ratio = round(observed / expected, 4) if expected > 0 else ""

    pp = lambda x: round(100 * float(x), 4)  # noqa: E731
    return {
        "run_var_ratio": run_var_ratio,
        "axis": spec["axis"], "family": spec["family"], "model": spec["model"],
        "n_q": n, "k": int(kmax), "uniform_k": int(uniform), "eff_pp": pp(T),
        "single_pct_lo": pp(s_lo), "single_pct_hi": pp(s_hi),
        "single_bca_lo": pp(b_lo), "single_bca_hi": pp(b_hi),
        "nested_pct_lo": pp(n_lo), "nested_pct_hi": pp(n_hi),
        "nested_bca_lo": pp(nb_lo), "nested_bca_hi": pp(nb_hi),
        "crossed_pct_lo": pp(c_lo) if uniform else "", "crossed_pct_hi": pp(c_hi) if uniform else "",
        "run0_pp": pp(per_run[0]) if uniform else "", "run1_pp": pp(per_run[1]) if uniform else "",
        "run2_pp": pp(per_run[2]) if uniform and kmax > 2 else "",
    }


def main() -> None:
    data = sb.load_matrix(sb.MATRIX)
    specs = collect(data)
    seeds = SeedSequence(SEED).spawn(len(specs))
    rows = [analyse(s, seeds[i]) for i, s in enumerate(specs)]

    reported = {(r["family"], r["model"]): r for r in csv.DictReader(open(REPORTED))}
    for r in rows:
        rep = reported.get((r["family"], r["model"]))
        r["reported_lo"] = rep["ci_lo_pp"] if rep else ""
        r["reported_hi"] = rep["ci_hi_pp"] if rep else ""
        r["reported_eff"] = rep["eff_pp"] if rep else ""
        r["sig_bh"] = rep["sig_bh"] if rep else ""

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines: list[str] = []
    say = lines.append
    say(f"contrasts: {len(rows)}  (NBOOT={NBOOT:,}, seed={SEED})")
    miss = [r for r in rows if r["reported_eff"] == ""]
    say(f"contrasts not found in reported CSV: {len(miss)}")
    d_eff = max(abs(r["eff_pp"] - float(r["reported_eff"])) for r in rows if r["reported_eff"] != "")
    d_ci = max(max(abs(r["single_bca_lo"] - float(r["reported_lo"])),
                   abs(r["single_bca_hi"] - float(r["reported_hi"])))
               for r in rows if r["reported_eff"] != "")
    say(f"max |effect - reported effect| = {d_eff:.4f} pp")
    say(f"max |single-level BCa bound - reported bound| = {d_ci:.4f} pp (different bootstrap draws)")

    def width(r, a):
        return r[f"{a}_hi"] - r[f"{a}_lo"]

    multi = [r for r in rows if r["k"] > 1]
    det = [r for r in rows if r["k"] == 1]
    say(f"\ncontrasts with >1 run: {len(multi)}; single-run (deterministic) contrasts: {len(det)}")

    for name, a, b, sub in (
        ("nested / single (percentile)", "nested_pct", "single_pct", multi),
        ("nested / single (BCa)", "nested_bca", "single_bca", multi),
        ("crossed / single (percentile)", "crossed_pct", "single_pct",
         [r for r in multi if r["uniform_k"]]),
    ):
        ratio = np.array([width(r, a) / width(r, b) for r in sub])
        say(f"\nCI width ratio, {name}: n={len(sub)}")
        say(f"  median {np.median(ratio):.3f}  mean {ratio.mean():.3f}  "
            f"min {ratio.min():.3f}  max {ratio.max():.3f}  "
            f"5th-95th pct {np.percentile(ratio, 5):.3f}-{np.percentile(ratio, 95):.3f}")

    def excl0(r, a):
        return r[f"{a}_lo"] > 0 or r[f"{a}_hi"] < 0

    say("\nCI excludes 0 (contrasts with >1 run):")
    for a in ("single_bca", "single_pct", "nested_pct", "nested_bca"):
        say(f"  {a:12s}: {sum(excl0(r, a) for r in multi)} of {len(multi)}")
    uni = [r for r in multi if r["uniform_k"]]
    say(f"  crossed_pct : {sum(excl0(r, 'crossed_pct') for r in uni)} of {len(uni)}")

    sig = [r for r in multi if r["sig_bh"] == "1"]
    say(f"\nBH-significant contrasts with >1 run: {len(sig)}")
    for a in ("nested_pct", "nested_bca"):
        lost = [r for r in sig if not excl0(r, a)]
        say(f"  of these, {a} CI includes 0: {len(lost)}")
        for r in lost:
            say(f"    {r['family']:24s} {r['model']:38s} eff {r['eff_pp']:+.2f} "
                f"[{r[a + '_lo']:+.2f}, {r[a + '_hi']:+.2f}]")
    lost = [r for r in sig if r["uniform_k"] and not excl0(r, "crossed_pct")]
    say(f"  of these, crossed_pct CI includes 0: {len(lost)}")
    for r in lost:
        say(f"    {r['family']:24s} {r['model']:38s} eff {r['eff_pp']:+.2f} "
            f"[{r['crossed_pct_lo']:+.2f}, {r['crossed_pct_hi']:+.2f}]")

    three = [r for r in rows if r["uniform_k"] and r["k"] == 3]
    say(f"\nsingle-run estimates (contrasts with 3 runs): {len(three)}")
    spread = np.array([max(r["run0_pp"], r["run1_pp"], r["run2_pp"])
                       - min(r["run0_pp"], r["run1_pp"], r["run2_pp"]) for r in three])
    say(f"  range across the 3 runs: median {np.median(spread):.2f} pp, max {spread.max():.2f} pp")
    inside = sum(all(float(r["reported_lo"]) <= r[f"run{s}_pp"] <= float(r["reported_hi"])
                     for s in range(3)) for r in three)
    say(f"  all 3 single-run estimates inside the reported 95% CI: {inside} of {len(three)}")
    sig3 = [r for r in three if r["sig_bh"] == "1"]
    same = sum(all(np.sign(r[f"run{s}_pp"]) == np.sign(r["eff_pp"]) for s in range(3)) for r in sig3)
    say(f"  BH-significant contrasts whose 3 single-run estimates share the sign of the mean: "
        f"{same} of {len(sig3)}")

    rv = np.array([r["run_var_ratio"] for r in rows if r["run_var_ratio"] != ""], float)
    say(f"\nrun-effect diagnostic (observed / expected variance of run means): n={rv.size}")
    say(f"  mean {rv.mean():.3f}  median {np.median(rv):.3f}  "
        f"(independent runs: mean 1.0; median {np.log(2):.3f} for k=3)")
    say(f"  share above the 95th percentile expected under independence (ratio > 2.996): "
        f"{np.mean(rv > 2.996):.3f}")

    OUT_TXT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {OUT_CSV.relative_to(ROOT)} and {OUT_TXT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
